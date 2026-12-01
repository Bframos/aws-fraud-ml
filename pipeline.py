"""Definição do SageMaker Pipeline de deteção de fraude.

Passos:  Preprocess -> Train -> Evaluate -> [PR-AUC teste >= limiar?] -> RegisterModel (Approved)
Se o limiar não for atingido, o pipeline termina com sucesso mas nada é registado.
"""
import os

from sagemaker import image_uris
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.properties import PropertyFile
from sagemaker.model import Model
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.steps import CacheConfig, ProcessingStep, TrainingStep
from sagemaker.xgboost.estimator import XGBoost

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_NAME = "fraud-detection-pipeline"
MODEL_GROUP = "fraud-detection"


def build_pipeline(sess, role, bucket, proc_instance="ml.t3.xlarge", train_instance="ml.g6.xlarge",
                   min_pr_auc=0.90, approval_status="Approved"):
    region = sess.boto_region_name
    cache = CacheConfig(enable_caching=True, expire_after="P7D")  # reutiliza passos iguais

    # parâmetros que se podem mudar em cada execução sem redefinir o pipeline
    p_min = ParameterFloat("MinPrAuc", default_value=min_pr_auc)
    p_val_start = ParameterString("ValStart", default_value="2020-05-01")

    # 1) Preprocess ---------------------------------------------------------------------
    sk = SKLearnProcessor(framework_version="1.2-1", role=role, instance_type=proc_instance,
                          instance_count=1, base_job_name="fraud-preprocess",
                          sagemaker_session=sess)
    step_pre = ProcessingStep(
        name="Preprocess",
        step_args=sk.run(
            code=os.path.join(HERE, "src", "preprocess.py"),
            inputs=[ProcessingInput(source=f"s3://{bucket}/raw/sparkov",
                                    destination="/opt/ml/processing/input")],
            outputs=[ProcessingOutput(output_name="features",
                                      source="/opt/ml/processing/output")],
            arguments=["--val-start", p_val_start]),
        cache_config=cache)
    feats = step_pre.properties.ProcessingOutputConfig.Outputs["features"].S3Output.S3Uri

    # 2) Train --------------------------------------------------------------------------
    est = XGBoost(
        entry_point="train.py", source_dir=os.path.join(HERE, "src"),
        framework_version="1.7-1", role=role, instance_type=train_instance, instance_count=1,
        output_path=f"s3://{bucket}/models/pipeline", base_job_name="fraud-xgb",
        hyperparameters={"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6,
                         "subsample": 0.8, "colsample_bytree": 0.8, "early_stopping_rounds": 30},
        sagemaker_session=sess)
    step_train = TrainingStep(
        name="Train",
        step_args=est.fit({
            "train": TrainingInput(Join(on="/", values=[feats, "train"])),
            "validation": TrainingInput(Join(on="/", values=[feats, "val"])),
            "test": TrainingInput(Join(on="/", values=[feats, "test"]))}),
        cache_config=cache)
    model_data = step_train.properties.ModelArtifacts.S3ModelArtifacts

    # 3) Evaluate (mesmo contentor do XGBoost, para carregar o modelo na versão certa) ---
    xgb_image = image_uris.retrieve("xgboost", region=region, version="1.7-1")
    ev = ScriptProcessor(image_uri=xgb_image, command=["python3"], role=role,
                         instance_type=proc_instance, instance_count=1,
                         base_job_name="fraud-evaluate", sagemaker_session=sess)
    report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    step_eval = ProcessingStep(
        name="Evaluate",
        step_args=ev.run(
            code=os.path.join(HERE, "src", "evaluate.py"),
            inputs=[ProcessingInput(source=model_data, destination="/opt/ml/processing/model"),
                    ProcessingInput(source=Join(on="/", values=[feats, "test"]),
                                    destination="/opt/ml/processing/test")],
            outputs=[ProcessingOutput(output_name="evaluation",
                                      source="/opt/ml/processing/evaluation")]),
        property_files=[report])
    eval_uri = Join(on="/", values=[
        step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri,
        "evaluation.json"])

    # 4) Registo no Model Registry ------------------------------------------------------
    model = Model(image_uri=est.training_image_uri(), model_data=model_data, role=role,
                  sagemaker_session=sess)
    step_reg = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["text/csv"], response_types=["text/csv"],
            inference_instances=["ml.m5.large", "ml.t2.medium"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_GROUP,
            approval_status=approval_status,
            model_metrics=ModelMetrics(model_statistics=MetricsSource(
                s3_uri=eval_uri, content_type="application/json"))))

    # 5) Condição de qualidade ----------------------------------------------------------
    cond = ConditionGreaterThanOrEqualTo(
        left=JsonGet(step_name=step_eval.name, property_file=report,
                     json_path="metrics.test_pr_auc"),
        right=p_min)
    step_cond = ConditionStep(name="CheckPrAuc", conditions=[cond],
                              if_steps=[step_reg], else_steps=[])

    return Pipeline(name=PIPELINE_NAME, parameters=[p_min, p_val_start],
                    steps=[step_pre, step_train, step_eval, step_cond], sagemaker_session=sess)
