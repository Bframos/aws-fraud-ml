"""Cria/atualiza e executa o SageMaker Pipeline de deteção de fraude.

    pip install "sagemaker>=2.230,<3"
    export SAGEMAKER_ROLE_ARN=arn:aws:iam::<conta>:role/<papel>
    python run_pipeline.py --bucket O-TEU-BUCKET                 # cria/atualiza e executa
    python run_pipeline.py --bucket O-TEU-BUCKET --min-pr-auc 0.99   # força chumbar na condição
    python run_pipeline.py --bucket O-TEU-BUCKET --no-wait       # não espera pelo fim
"""
import argparse
import json

import boto3
from sagemaker.workflow.pipeline_context import PipelineSession

from pipeline import MODEL_GROUP, build_pipeline
from run_jobs import get_role


def ensure_model_group(sm):
    try:
        sm.describe_model_package_group(ModelPackageGroupName=MODEL_GROUP)
    except sm.exceptions.ClientError:
        sm.create_model_package_group(
            ModelPackageGroupName=MODEL_GROUP,
            ModelPackageGroupDescription="Modelos de deteção de fraude (Sparkov)")
        print("grupo criado no Model Registry:", MODEL_GROUP)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--proc-instance", default="ml.t3.xlarge")
    p.add_argument("--train-instance", default="ml.g6.xlarge")
    p.add_argument("--min-pr-auc", type=float, default=0.90)
    p.add_argument("--no-wait", action="store_true")
    a = p.parse_args()

    sess = PipelineSession(default_bucket=a.bucket)
    role = get_role()
    sm = boto3.client("sagemaker", region_name=sess.boto_region_name)
    ensure_model_group(sm)

    pipe = build_pipeline(sess, role, a.bucket, a.proc_instance, a.train_instance, a.min_pr_auc)
    pipe.upsert(role_arn=role)
    ex = pipe.start()
    print("execução:", ex.arn)
    if a.no_wait:
        return
    ex.wait(delay=30, max_attempts=240)
    for s in ex.list_steps():
        print(f"{s['StepName']:<14} {s['StepStatus']}")
    pkgs = sm.list_model_packages(ModelPackageGroupName=MODEL_GROUP, SortBy="CreationTime",
                                  SortOrder="Descending", MaxResults=1)["ModelPackageSummaryList"]
    if pkgs:
        print("última versão no registo:", json.dumps(
            {k: str(pkgs[0][k]) for k in ("ModelPackageVersion", "ModelApprovalStatus",
                                          "ModelPackageArn")}, indent=2))


if __name__ == "__main__":
    main()
