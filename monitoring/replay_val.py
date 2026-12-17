"""Envia ao endpoint transações REAIS do conjunto de validação (não valores inventados), para a monitorização.

  --mode normal   dados tal como estão (a distribuição do treino -> PSI baixo)
  --mode drift    deriva SIMULADA: valores 3x, distâncias 4x, tudo de madrugada (-> PSI alto)

Cada pedido leva InferenceId = trans_num e os rótulos verdadeiros ficam num ficheiro à parte no S3
(s3://BUCKET/monitoring/groundtruth/), como se chegassem mais tarde (no mundo real, quando o cliente reclama).

    python monitoring/replay_val.py --endpoint fraud-endpoint-rt --n 2000 --mode normal
    python monitoring/replay_val.py --endpoint fraud-endpoint-rt --n 2000 --mode drift
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
import numpy as np

from common import BUCKET, FEATURES_PREFIX, GROUND_TRUTH, feature_names, put_json, read_parquet_prefix


def apply_drift(df, rng):
    """Deriva simulada e reprodutível. Recalcula as features derivadas para ficarem coerentes."""
    d = df.copy()
    d["amt"] = d["amt"] * 3
    d["log_amt"] = np.log1p(d["amt"])
    d["amt_ratio"] = d["amt"] / d["amt_prev_mean"]
    d["dist_km"] = d["dist_km"] * 4
    d["hour"] = rng.integers(0, 5, len(d))
    d["is_night"] = 1
    return d


def to_instance(row, feats):
    out = {}
    for f in feats:
        v = row[f]
        out[f] = v if isinstance(v, str) else (int(v) if float(v).is_integer() and f in INT else float(v))
    return out


INT = {"city_pop", "hour", "dow", "is_night", "n_1h", "n_24h", "n_7d"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="fraud-endpoint-rt")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--mode", choices=["normal", "drift"], default="normal")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    seed = a.seed + (1 if a.mode == "drift" else 0)  # transações diferentes em cada modo (inference_id únicos)
    rng = np.random.default_rng(seed)
    val = read_parquet_prefix(BUCKET, f"{FEATURES_PREFIX}/val/")
    feats = feature_names(val)
    # garante algumas fraudes na amostra (senão a qualidade não é mensurável): ~1% de fraudes (a taxa real é 0,5%), o resto aleatório
    fr, ok = val[val.is_fraud == 1], val[val.is_fraud == 0]
    n_fr = min(len(fr), max(15, a.n // 100))
    sample = np.concatenate([fr.sample(n_fr, random_state=seed).index, ok.sample(a.n - n_fr, random_state=seed).index])
    rng.shuffle(sample)
    df = val.loc[sample].reset_index(drop=True)
    if a.mode == "drift":
        df = apply_drift(df, rng)
    print(f"{len(df)} pedidos ({a.mode}), {int(df.is_fraud.sum())} fraudes na amostra")

    rt = boto3.client("sagemaker-runtime")
    errors = []

    def send(i):
        row = df.iloc[i]
        try:
            rt.invoke_endpoint(EndpointName=a.endpoint, ContentType="application/json", Accept="application/json",
                               InferenceId=str(row["trans_num"]),
                               Body=json.dumps({"instances": [to_instance(row, feats)]}))["Body"].read()
        except Exception as e:  # noqa: BLE001
            errors.append(type(e).__name__)

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(send, range(len(df))))
    print(f"enviados em {time.time() - t0:.0f}s, {len(errors)} erros {sorted(set(errors))}")

    run = time.strftime("%Y%m%d-%H%M%S") + "-" + a.mode
    put_json(BUCKET, f"{GROUND_TRUTH}/{run}.json",
             {"mode": a.mode, "labels": {str(t): int(y) for t, y in zip(df.trans_num, df.is_fraud)}})
    print(f"rótulos -> s3://{BUCKET}/{GROUND_TRUTH}/{run}.json")


if __name__ == "__main__":
    main()
