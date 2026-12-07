"""Baseline da monitorização, a partir dos dados de TREINO (não precisa de endpoint).

  1. calcula o baseline próprio (decis/categorias para o PSI)  -> s3://BUCKET/monitoring/baseline/psi_baseline.json
  2. grava uma amostra de treino em CSV e corre o Model Monitor `suggest_baseline` (job de Processing),
     que gera statistics.json e constraints.json              -> s3://BUCKET/monitoring/baseline/results/

    python monitoring/make_baseline.py                 # as duas partes
    python monitoring/make_baseline.py --skip-monitor  # só o baseline próprio (grátis)
"""
import argparse

from common import (BASELINE, BUCKET, FEATURES_PREFIX, MON, feature_names, put_json, read_parquet_prefix, s3)
from drift import build_baseline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=200_000)
    p.add_argument("--skip-monitor", action="store_true")
    p.add_argument("--instance", default="ml.t3.xlarge", help="instância do job de Processing")
    a = p.parse_args()

    df = read_parquet_prefix(BUCKET, f"{FEATURES_PREFIX}/train/")
    feats = feature_names(df)
    df = df.sample(min(a.sample, len(df)), random_state=0)
    print(f"treino: amostra de {len(df)} linhas, {len(feats)} features")

    put_json(BUCKET, f"{BASELINE}/psi_baseline.json", {"features": feats, "baseline": build_baseline(df, feats)})
    print(f"baseline PSI -> s3://{BUCKET}/{BASELINE}/psi_baseline.json")
    if a.skip_monitor:
        return

    csv = df[feats].to_csv(index=False).encode()
    s3().put_object(Bucket=BUCKET, Key=f"{BASELINE}/train_sample.csv", Body=csv)

    from sagemaker.model_monitor import DefaultModelMonitor
    from sagemaker.model_monitor.dataset_format import DatasetFormat
    from run_jobs import get_role
    mon = DefaultModelMonitor(role=get_role(), instance_count=1, instance_type=a.instance,
                              volume_size_in_gb=10, max_runtime_in_seconds=1800)
    mon.suggest_baseline(baseline_dataset=f"s3://{BUCKET}/{BASELINE}/train_sample.csv",
                         dataset_format=DatasetFormat.csv(header=True),
                         output_s3_uri=f"s3://{BUCKET}/{BASELINE}/results", wait=True, logs=False)
    print(f"statistics.json e constraints.json em s3://{BUCKET}/{BASELINE}/results/")


if __name__ == "__main__":
    main()
