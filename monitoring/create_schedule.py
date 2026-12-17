"""Cria (ou apaga) a monitorização agendada do endpoint com o SageMaker Model Monitor (data quality).

NOTA: o Model Monitor está em "maintenance mode" para clientes novos; em contas novas o CreateDataQualityJobDefinition
é recusado (testado em dezembro de 2026). Nesse caso a deteção de deriva fica a cargo de lambda_monitor.py.

De hora a hora, um job compara os pedidos capturados com o baseline (constraints.json) e escreve um relatório de
violações em s3://BUCKET/monitoring/reports/. As métricas por feature vão para o CloudWatch.

    python monitoring/create_schedule.py --endpoint fraud-endpoint-rt
    python monitoring/create_schedule.py --endpoint fraud-endpoint-rt --delete
"""
import argparse
import os

from common import BASELINE, BUCKET, MON, ROOT

SCHEDULE = "fraud-data-quality"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="fraud-endpoint-rt")
    p.add_argument("--cron", default="cron(0 * ? * * *)", help="omissão: de hora a hora (mínimo permitido)")
    p.add_argument("--instance", default="ml.t3.xlarge", help="instância do job (t3 tem quota em contas novas)")
    p.add_argument("--delete", action="store_true")
    a = p.parse_args()

    import boto3
    sm = boto3.client("sagemaker")
    if a.delete:
        try:
            sm.delete_monitoring_schedule(MonitoringScheduleName=SCHEDULE)
            print("agendamento apagado")
        except sm.exceptions.ClientError as e:
            print("nada a apagar:", e.response["Error"]["Message"])
        return

    from sagemaker.model_monitor import CronExpressionGenerator, DefaultModelMonitor
    from sagemaker.model_monitor.model_monitoring import EndpointInput
    from run_jobs import get_role
    mon = DefaultModelMonitor(role=get_role(), instance_count=1, instance_type=a.instance,
                              volume_size_in_gb=10, max_runtime_in_seconds=1800)
    # o script vai para o S3 e o monitor usa-o para "achatar" cada pedido capturado
    mon.create_monitoring_schedule(
        monitor_schedule_name=SCHEDULE,
        endpoint_input=EndpointInput(endpoint_name=a.endpoint, destination="/opt/ml/processing/input",
                                     inference_attribute=None),
        record_preprocessor_script=os.path.join(ROOT, "monitoring", "preprocessor.py"),
        output_s3_uri=f"s3://{BUCKET}/{MON}/reports",
        statistics=f"s3://{BUCKET}/{BASELINE}/results/statistics.json",
        constraints=f"s3://{BUCKET}/{BASELINE}/results/constraints.json",
        schedule_cron_expression=a.cron,
        enable_cloudwatch_metrics=True)
    print(f"agendamento {SCHEDULE} criado ({a.cron}); primeiro relatório na próxima hora certa")


if __name__ == "__main__":
    main()
