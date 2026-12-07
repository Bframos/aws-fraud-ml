"""Cria (ou apaga) o endpoint de inferência a partir da última versão APROVADA no Model Registry.

    python deploy_endpoint.py --mode serverless          # paga só quando é invocado (recomendado para testar)
    python deploy_endpoint.py --mode realtime --instance ml.m5.large   # paga por hora enquanto existir
    python deploy_endpoint.py --mode realtime --capture  # + guarda pedidos/respostas no S3 (monitorização, Fase 7)
    python deploy_endpoint.py --destroy                  # apaga TODOS os endpoints do projeto (serverless e real-time)
    python deploy_endpoint.py --destroy --name fraud-endpoint-rt   # só um

Nomes: serverless -> fraud-endpoint, realtime -> fraud-endpoint-rt (podem existir os dois ao mesmo tempo).
"""
import argparse
import os

import boto3
import sagemaker
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.xgboost.model import XGBoostModel

from run_jobs import get_role

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"serverless": "fraud-endpoint", "realtime": "fraud-endpoint-rt"}
GROUP = "fraud-detection"


def latest_approved(sm):
    pk = sm.list_model_packages(ModelPackageGroupName=GROUP, ModelApprovalStatus="Approved",
                                SortBy="CreationTime", SortOrder="Descending",
                                MaxResults=1)["ModelPackageSummaryList"]
    if not pk:
        raise SystemExit("não há nenhuma versão Approved no grupo " + GROUP)
    d = sm.describe_model_package(ModelPackageName=pk[0]["ModelPackageArn"])
    return pk[0]["ModelPackageVersion"], d["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]


def destroy(sm, name):
    try:
        cfg = sm.describe_endpoint(EndpointName=name)["EndpointConfigName"]
    except sm.exceptions.ClientError:
        print(f"{name}: não existe")
        return
    model = sm.describe_endpoint_config(EndpointConfigName=cfg)["ProductionVariants"][0]["ModelName"]
    sm.delete_endpoint(EndpointName=name)
    sm.delete_endpoint_config(EndpointConfigName=cfg)
    sm.delete_model(ModelName=model)
    print(f"{name}: apagados endpoint, configuração e modelo")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["serverless", "realtime"], default="serverless")
    p.add_argument("--instance", default="ml.m5.large")
    p.add_argument("--count", type=int, default=1, help="nº de instâncias (só realtime; usa 2 para o canary)")
    p.add_argument("--memory", type=int, default=2048, help="MB (só serverless)")
    p.add_argument("--max-concurrency", type=int, default=5, help="só serverless")
    p.add_argument("--name", default=None, help="nome do endpoint (omissão: depende do modo)")
    p.add_argument("--capture", action="store_true",
                   help="guarda no S3 100%% dos pedidos e respostas (Fase 7: monitorização)")
    p.add_argument("--bucket", default="sparkov-dt", help="onde guardar a captura (com --capture)")
    p.add_argument("--destroy", action="store_true")
    a = p.parse_args()

    sess = sagemaker.Session()
    sm = boto3.client("sagemaker", region_name=sess.boto_region_name)
    if a.destroy:
        for n in ([a.name] if a.name else NAMES.values()):
            destroy(sm, n)
        return
    name = a.name or NAMES[a.mode]
    try:
        sm.describe_endpoint(EndpointName=name)
        raise SystemExit(f"o endpoint {name} já existe; corre com --destroy --name {name} primeiro")
    except sm.exceptions.ClientError:
        pass

    version, model_data = latest_approved(sm)
    print(f"versão {version} do registo -> {model_data}")
    model = XGBoostModel(model_data=model_data, role=get_role(), framework_version="1.7-1",
                         entry_point="inference.py", source_dir=os.path.join(HERE, "serving"),
                         sagemaker_session=sess)
    capture = None
    if a.capture:
        from sagemaker.model_monitor import DataCaptureConfig
        capture = DataCaptureConfig(enable_capture=True, sampling_percentage=100,
                                    destination_s3_uri=f"s3://{a.bucket}/monitoring/capture/{name}")
        print("captura de dados ligada ->", capture.destination_s3_uri)
    if a.mode == "serverless":
        model.deploy(endpoint_name=name, serverless_inference_config=ServerlessInferenceConfig(
            memory_size_in_mb=a.memory, max_concurrency=a.max_concurrency), data_capture_config=capture)
    else:
        model.deploy(endpoint_name=name, initial_instance_count=a.count, instance_type=a.instance,
                     data_capture_config=capture)
    print("endpoint pronto:", name)


if __name__ == "__main__":
    main()
