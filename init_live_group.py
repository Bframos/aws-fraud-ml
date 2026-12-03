"""Carrega no grupo `fraud-card-features-live` o estado dos cartões num instante de corte,
para o Lambda NÃO ver transações do futuro.

O grupo em si é criado pelo Terraform (infra/streaming). Este script só o enche.

    python init_live_group.py --bucket sparkov-dt --cutoff-ts 1602460800

Para repetir a simulação a partir do corte (grupo vazio outra vez):
    terraform -chdir=infra/streaming apply -replace=aws_sagemaker_feature_group.live
    python init_live_group.py --bucket sparkov-dt --cutoff-ts 1602460800
"""
import argparse
import json
import os
import sys
import time

import boto3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from ingest_features import load_events, snapshot, to_feature_store_dtypes  # noqa: E402

LIVE = "fraud-card-features-live"


def put_all(df, workers=8):
    from botocore.config import Config
    from concurrent.futures import ThreadPoolExecutor
    rt = boto3.client("sagemaker-featurestore-runtime", config=Config(
        retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=workers * 2))
    rows, done, t0 = df.to_dict("records"), [0], time.time()

    def put(r):
        rt.put_record(FeatureGroupName=LIVE, Record=[{"FeatureName": k, "ValueAsString": str(v)}
                                                     for k, v in r.items()])
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  {done[0]}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(put, rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--features-prefix", default="processed/phase2")
    p.add_argument("--cutoff-ts", type=int, default=None, help="epoch (s); omissão = fim dos dados - 7 dias")
    a = p.parse_args()

    try:
        status = boto3.client("sagemaker").describe_feature_group(FeatureGroupName=LIVE)["FeatureGroupStatus"]
    except Exception as e:  # noqa: BLE001
        sys.exit(f"O grupo {LIVE} não existe ({str(e)[:60]}). Cria-o com: terraform -chdir=infra/streaming apply")
    if status != "Created":
        sys.exit(f"O grupo {LIVE} está em estado {status}; espera por 'Created'.")

    cfg = json.loads(boto3.client("s3").get_object(Bucket=a.bucket, Key="feature-store/config.json")["Body"].read())
    cutoff = a.cutoff_ts or cfg["last_event_ts"] - 7 * 86400
    snap = to_feature_store_dtypes(snapshot(load_events(a.bucket, a.features_prefix), cutoff))
    print(f"estado em {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(cutoff))} UTC: {len(snap)} cartões")
    put_all(snap)
    boto3.client("s3").put_object(Bucket=a.bucket, Key="feature-store/live_cutoff.json",
                                  Body=json.dumps({"cutoff_ts": cutoff}).encode())
    print("grupo", LIVE, "carregado; corte guardado em s3://%s/feature-store/live_cutoff.json" % a.bucket)


if __name__ == "__main__":
    main()
