"""Constantes e utilitários S3 partilhados pelos scripts de monitorização (Fase 7)."""
import io
import json
import os
import sys

import boto3
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BUCKET = "sparkov-dt"
FEATURES_PREFIX = "processed/phase2"
MON = "monitoring"
CAPTURE = f"{MON}/capture"
BASELINE = f"{MON}/baseline"
GROUND_TRUTH = f"{MON}/groundtruth"
NAMESPACE = "Fraud/Monitoring"
DROP = ["cc_num", "trans_num", "trans_date_trans_time", "is_fraud"]


def s3():
    return boto3.client("s3")


def read_parquet_prefix(bucket, prefix, max_files=50):
    """Lê todos os .parquet de um prefixo S3 e junta num DataFrame."""
    c = s3()
    keys = [o["Key"] for p in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in p.get("Contents", []) if o["Key"].endswith(".parquet")][:max_files]
    if not keys:
        raise SystemExit(f"sem ficheiros parquet em s3://{bucket}/{prefix}")
    return pd.concat([pd.read_parquet(io.BytesIO(c.get_object(Bucket=bucket, Key=k)["Body"].read()))
                      for k in keys], ignore_index=True)


def feature_names(df):
    return [c for c in df.columns if c not in DROP]


def list_keys(bucket, prefix):
    c = s3()
    return [o["Key"] for p in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in p.get("Contents", [])]


def read_lines(bucket, key):
    return s3().get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8").splitlines()


def put_json(bucket, key, obj):
    s3().put_object(Bucket=bucket, Key=key, Body=json.dumps(obj, indent=2).encode(), ContentType="application/json")


def get_json(bucket, key):
    return json.loads(s3().get_object(Bucket=bucket, Key=key)["Body"].read())


def put_metrics(metrics, endpoint, namespace=NAMESPACE):
    """Publica métricas próprias no CloudWatch (dimensão EndpointName)."""
    data = [{"MetricName": k, "Value": float(v), "Unit": "None",
             "Dimensions": [{"Name": "EndpointName", "Value": endpoint}]}
            for k, v in metrics.items() if v == v]  # ignora NaN
    if data:
        boto3.client("cloudwatch").put_metric_data(Namespace=namespace, MetricData=data)
