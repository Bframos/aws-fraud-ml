"""Promove uma versão do Model Registry para o endpoint real-time, com canary e rollback automático.

    python canary_deploy.py                                  # última versão Approved
    python canary_deploy.py --version 2                      # uma versão concreta
    python canary_deploy.py --version 3 --simulate-latency-ms 1500   # versão "má" (para ver o rollback)
    python canary_deploy.py --dry-run                        # só mostra o que faria

Como funciona: cria um modelo e uma configuração de endpoint novos (mesmo nome de variante) e chama
update_endpoint com um DeploymentConfig. O SageMaker lança a frota nova (verde), manda-lhe uma parte do
tráfego durante a janela de observação e vigia os alarmes do CloudWatch. Se algum disparar, o tráfego volta
à frota antiga. Se nenhum disparar, passa o resto e apaga a frota antiga.

Sai com código 0 se promoveu, 1 se houve rollback, 2 noutros casos (erro, timeout).
O endpoint tem de existir (deploy_endpoint.py --mode realtime) e o canary só funciona em endpoints real-time.
"""
import argparse
import os
import sys
import time

import boto3

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = "fraud-detection"
VARIANT = "AllTraffic"  # o nome da variante tem de ser igual na configuração nova e na antiga
DEFAULT_ALARMS = ["fraud-endpoint-5xx", "fraud-endpoint-latency-p95"]


def build_deployment_config(canary_percent, wait, termination_wait, timeout, alarms):
    """DeploymentConfig do update_endpoint (canary + rollback automático por alarmes)."""
    if not 1 <= canary_percent <= 50:
        raise ValueError("o canary tem de ser entre 1 e 50 % da capacidade da frota verde")
    if not alarms:
        raise ValueError("sem alarmes não há rollback automático")
    if not 0 <= wait <= 3600 or not 0 <= termination_wait <= 3600:
        raise ValueError("as esperas têm de estar entre 0 e 3600 s")
    if not 600 <= timeout <= 14400:
        raise ValueError("o timeout máximo tem de estar entre 600 e 14400 s")
    return {
        "BlueGreenUpdatePolicy": {
            "TrafficRoutingConfiguration": {
                "Type": "CANARY",
                "CanarySize": {"Type": "CAPACITY_PERCENT", "Value": canary_percent},
                "WaitIntervalInSeconds": wait,
            },
            "TerminationWaitInSeconds": termination_wait,
            "MaximumExecutionTimeoutInSeconds": timeout,
        },
        "AutoRollbackConfiguration": {"Alarms": [{"AlarmName": a} for a in alarms]},
    }


def pick_package(sm, version=None):
    """Versão pedida (qualquer estado, com aviso) ou a última Approved."""
    token = None
    while True:
        kw = {"ModelPackageGroupName": GROUP, "SortBy": "CreationTime", "SortOrder": "Descending"}
        if token:
            kw["NextToken"] = token
        r = sm.list_model_packages(**kw)
        for p in r["ModelPackageSummaryList"]:
            if version is None and p.get("ModelApprovalStatus") == "Approved":
                return p
            if version is not None and p["ModelPackageVersion"] == version:
                return p
        token = r.get("NextToken")
        if not token:
            break
    raise SystemExit(f"não encontrei {'a versão ' + str(version) if version else 'nenhuma versão Approved'} em {GROUP}")


def outcome(desc, new_cfg, old_cfg, seen_updating):
    """running | promoted | rolled_back | failed:<estado>"""
    status, cfg = desc["EndpointStatus"], desc["EndpointConfigName"]
    if status == "Updating":
        return "running"
    if status == "InService":
        if cfg == new_cfg:
            return "promoted"
        if cfg == old_cfg:
            return "rolled_back" if seen_updating else "running"  # ainda não arrancou
    return f"failed:{status}"


def wait_for_result(sm, endpoint, new_cfg, old_cfg, poll=15, max_wait=18000, sleep=time.sleep, log=print):
    seen, t0 = False, time.time()
    while time.time() - t0 < max_wait:
        d = sm.describe_endpoint(EndpointName=endpoint)
        seen = seen or d["EndpointStatus"] == "Updating"
        res = outcome(d, new_cfg, old_cfg, seen)
        log(f"  estado={d['EndpointStatus']:<10} config={d['EndpointConfigName']}")
        if res != "running":
            return res, d
        sleep(poll)
    return "failed:timeout", sm.describe_endpoint(EndpointName=endpoint)


def create_model(sess, name, role, model_data, instance_type, bucket, env):
    """Cria o modelo no SageMaker com o inference.py dentro (o SDK reempacota o model.tar.gz)."""
    from sagemaker.xgboost.model import XGBoostModel
    m = XGBoostModel(model_data=model_data, role=role, framework_version="1.7-1", entry_point="inference.py",
                     source_dir=os.path.join(HERE, "serving"), sagemaker_session=sess, env=env or None,
                     code_location=f"s3://{bucket}/endpoint-code")
    sess.create_model(name, role, m.prepare_container_def(instance_type=instance_type))


def safe(fn, **kw):
    try:
        fn(**kw)
    except Exception as e:  # noqa: BLE001
        print("  (ignorado)", type(e).__name__, str(e)[:80])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="fraud-endpoint-rt")
    p.add_argument("--bucket", default="sparkov-dt", help="bucket onde guardar o código reempacotado")
    p.add_argument("--version", type=int, default=None, help="versão do registo (omissão: última Approved)")
    p.add_argument("--canary-percent", type=int, default=50, help="1-50; com 2 instâncias, 50 = uma instância")
    p.add_argument("--wait", type=int, default=300, help="janela de observação do canary (s)")
    p.add_argument("--termination-wait", type=int, default=120, help="espera antes de apagar a frota antiga (s)")
    p.add_argument("--timeout", type=int, default=1800, help="tempo máximo do deploy (s)")
    p.add_argument("--alarms", nargs="+", default=DEFAULT_ALARMS)
    p.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    p.add_argument("--simulate-latency-ms", type=int, default=0, help="falha simulada para testar o rollback")
    p.add_argument("--force", action="store_true", help="promover mesmo que a versão já esteja no endpoint")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    sm = boto3.client("sagemaker")
    cfg_deploy = build_deployment_config(a.canary_percent, a.wait, a.termination_wait, a.timeout, a.alarms)

    d = sm.describe_endpoint(EndpointName=a.endpoint)
    if d["EndpointStatus"] != "InService":
        raise SystemExit(f"o endpoint está em {d['EndpointStatus']}; espera por InService")
    old_cfg = d["EndpointConfigName"]
    old_cfg_desc = sm.describe_endpoint_config(EndpointConfigName=old_cfg)
    old_var = old_cfg_desc["ProductionVariants"][0]
    old_model = old_var["ModelName"]
    if old_var["VariantName"] != VARIANT:
        raise SystemExit(f"a variante atual chama-se {old_var['VariantName']}; tem de ser {VARIANT}")

    pk = pick_package(sm, a.version)
    version = pk["ModelPackageVersion"]
    if pk.get("ModelApprovalStatus") != "Approved":
        raise SystemExit(f"a versão {version} está em estado {pk.get('ModelApprovalStatus')}; só se promovem versões Approved")
    model_data = sm.describe_model_package(ModelPackageName=pk["ModelPackageArn"])[
        "InferenceSpecification"]["Containers"][0]["ModelDataUrl"]

    stamp = time.strftime("%Y%m%d%H%M%S")
    marker = f"-v{version}-"
    if marker in old_model and not a.force and not a.simulate_latency_ms:
        raise SystemExit(f"a versão {version} já está no endpoint ({old_model}); usa --force para repetir")
    new_model, new_cfg = f"fraud-model-v{version}-{stamp}", f"fraud-cfg-v{version}-{stamp}"

    print(f"endpoint {a.endpoint}: {old_model} -> versão {version} ({model_data})")
    print(f"frota: {old_var['InitialInstanceCount']} x {old_var['InstanceType']}; canary {a.canary_percent}% "
          f"durante {a.wait}s; alarmes {a.alarms}")
    if a.simulate_latency_ms:
        print(f"ATENÇÃO: falha simulada de {a.simulate_latency_ms} ms por pedido")
    if a.dry_run:
        print("dry-run: nada foi alterado")
        return 0

    import sagemaker
    sess = sagemaker.Session()
    role = a.role_arn or "arn:aws:iam::%s:role/service-role/AmazonSageMakerAdminIAMExecutionRole" % \
        boto3.client("sts").get_caller_identity()["Account"]
    env = {"FAULT_DELAY_MS": str(a.simulate_latency_ms)} if a.simulate_latency_ms else {}
    create_model(sess, new_model, role, model_data, old_var["InstanceType"], a.bucket, env)
    cfg_kwargs = {}
    if old_cfg_desc.get("DataCaptureConfig"):  # mantém a captura de dados (Fase 7) na versão nova
        cfg_kwargs["DataCaptureConfig"] = old_cfg_desc["DataCaptureConfig"]
    sm.create_endpoint_config(EndpointConfigName=new_cfg, ProductionVariants=[{
        "VariantName": VARIANT, "ModelName": new_model, "InstanceType": old_var["InstanceType"],
        "InitialInstanceCount": old_var["InitialInstanceCount"], "InitialVariantWeight": 1.0}], **cfg_kwargs)
    sm.update_endpoint(EndpointName=a.endpoint, EndpointConfigName=new_cfg, DeploymentConfig=cfg_deploy)
    print("update_endpoint lançado; a acompanhar (o tráfego tem de passar pelo endpoint durante a observação)...")

    res, desc = wait_for_result(sm, a.endpoint, new_cfg, old_cfg)
    if res == "promoted":
        print(f"PROMOVIDO: o endpoint serve agora a versão {version}")
        safe(sm.delete_endpoint_config, EndpointConfigName=old_cfg)
        safe(sm.delete_model, ModelName=old_model)
        return 0
    print(f"{res.upper()}: {desc.get('FailureReason', 'sem motivo reportado')}")
    if res == "rolled_back":
        print("o tráfego voltou à versão anterior; a configuração nova foi descartada")
        safe(sm.delete_endpoint_config, EndpointConfigName=new_cfg)
        safe(sm.delete_model, ModelName=new_model)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
