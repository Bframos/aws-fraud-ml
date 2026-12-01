"""Lança os jobs da Fase 2 no SageMaker (Processing + Training).

Uso (no notebook, no CloudShell ou no teu PC, com credenciais AWS):
    pip install "sagemaker>=2.230,<3"
    export SAGEMAKER_ROLE_ARN=arn:aws:iam::<conta>:role/<papel-do-sagemaker>   # se não estiveres no Studio
    python run_jobs.py --bucket O-TEU-BUCKET --stage all        # process + train
    python run_jobs.py --bucket O-TEU-BUCKET --stage process    # só features
    python run_jobs.py --bucket O-TEU-BUCKET --stage train      # só treino (usa as features já criadas)
"""
import argparse
import os

import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.xgboost.estimator import XGBoost

HERE = os.path.dirname(os.path.abspath(__file__))


def get_role():
    # 1) variável de ambiente tem prioridade; 2) papel do Studio; nunca aceita o utilizador root
    role = os.environ.get("SAGEMAKER_ROLE_ARN")
    if not role:
        try:
            role = sagemaker.get_execution_role()
        except Exception:
            role = None
    if not role or ":role/" not in role:
        raise SystemExit(
            f"O papel '{role}' não é um papel IAM válido. Define SAGEMAKER_ROLE_ARN com o ARN "
            "que contém ':role/' (por exemplo, o do AmazonSageMakerAdminIAMExecutionRole).")
    print("papel:", role.split(":role/")[-1])
    return role


def run_processing(sess, role, bucket, instance):
    proc = SKLearnProcessor(framework_version="1.2-1", role=role, instance_type=instance,
                            instance_count=1, base_job_name="fraud-preprocess",
                            sagemaker_session=sess)
    proc.run(
        code=os.path.join(HERE, "src", "preprocess.py"),
        inputs=[ProcessingInput(source=f"s3://{bucket}/raw/sparkov",
                                destination="/opt/ml/processing/input")],
        outputs=[ProcessingOutput(output_name="features", source="/opt/ml/processing/output",
                                  destination=f"s3://{bucket}/processed/phase2")],
        wait=True, logs=True)
    print("features em", f"s3://{bucket}/processed/phase2/{{train,val,test}}/")


def run_training(sess, role, bucket, instance):
    base = f"s3://{bucket}/processed/phase2"
    est = XGBoost(
        entry_point="train.py", source_dir=os.path.join(HERE, "src"),
        framework_version="1.7-1", role=role, instance_type=instance, instance_count=1,
        output_path=f"s3://{bucket}/models/phase2", base_job_name="fraud-xgb",
        hyperparameters={"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6,
                         "subsample": 0.8, "colsample_bytree": 0.8, "early_stopping_rounds": 30},
        sagemaker_session=sess)
    est.fit({"train": TrainingInput(f"{base}/train"),
             "validation": TrainingInput(f"{base}/val"),
             "test": TrainingInput(f"{base}/test")}, wait=True, logs=True)
    print("modelo em", est.model_data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--stage", choices=["all", "process", "train"], default="all")
    p.add_argument("--proc-instance", default="ml.t3.xlarge",
                   help="instância do job de Processing (ml.t3.* tem quota em contas novas)")
    p.add_argument("--train-instance", default="ml.g5.xlarge",
                   help="instância do job de Training (usa CPU mesmo em instâncias GPU)")
    a = p.parse_args()

    sess = sagemaker.Session()
    role = get_role()
    if a.stage in ("all", "process"):
        run_processing(sess, role, a.bucket, a.proc_instance)
    if a.stage in ("all", "train"):
        run_training(sess, role, a.bucket, a.train_instance)


if __name__ == "__main__":
    main()
