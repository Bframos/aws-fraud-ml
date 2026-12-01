"""Compara as features que o Lambda calculou (DynamoDB) com as do treino (preprocess) e resume as decisões.

    python check_skew.py --bucket sparkov-dt
"""
import argparse
import json
import tempfile
import os

import boto3
import numpy as np
import pandas as pd

COLS = ["amt", "log_amt", "age", "hour", "dow", "is_night", "dist_km", "secs_since_last", "amt_prev_mean",
        "amt_ratio", "n_1h", "sum_1h", "n_24h", "sum_24h", "n_7d", "sum_7d"]


def scan(table):
    items, kw = [], {}
    while True:
        r = table.scan(**kw)
        items += r["Items"]
        if "LastEvaluatedKey" not in r:
            return items
        kw["ExclusiveStartKey"] = r["LastEvaluatedKey"]


def compare(items, ref):
    ref = ref.set_index("trans_num")
    rows = []
    for it in items:
        if it["trans_num"] not in ref.index:
            continue
        f, r = json.loads(it["features"]), ref.loc[it["trans_num"]]
        rows.append({c: abs(float(f[c]) - float(r[c])) for c in COLS})
    d = pd.DataFrame(rows)
    return d, (d > 1e-6).sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--table", default="fraud-decisions")
    a = p.parse_args()
    items = scan(boto3.resource("dynamodb").Table(a.table))
    print(len(items), "decisões na DynamoDB")
    if not items:
        return
    tmp = os.path.join(tempfile.mkdtemp(), "test.parquet")
    boto3.client("s3").download_file(a.bucket, "processed/phase2/test/data.parquet", tmp)
    ref = pd.read_parquet(tmp)
    diff, bad = compare(items, ref)
    print(f"\nSKEW: {len(diff)} transações comparadas com o preprocess")
    print("colunas com diferenças (> 1e-6):", bad[bad > 0].to_dict() or "nenhuma")
    if len(diff):
        print("maior diferença por coluna:", diff.max().round(6).to_dict() if (bad > 0).any() else "~0")

    df = pd.DataFrame([{"decision": i["decision"], "label": i.get("label"), "p": float(i["fraud_probability"]),
                        "ms": float(i["model_ms"]), "new": i["new_card"]} for i in items])
    print("\nDECISÕES:", df.decision.value_counts().to_dict(), "| cartões novos:", int(df.new.sum()))
    lab = df.dropna(subset=["label"])
    if lab.label.sum() > 0:
        tp = ((lab.decision == "FRAUD") & (lab.label == 1)).sum()
        print(f"fraudes reais: {int(lab.label.sum())} | apanhadas: {tp} | "
              f"falsos alarmes: {int(((lab.decision == 'FRAUD') & (lab.label == 0)).sum())}")
    print(f"latência do modelo (ms): média {df.ms.mean():.0f}, p95 {np.percentile(df.ms, 95):.0f}")


if __name__ == "__main__":
    main()
