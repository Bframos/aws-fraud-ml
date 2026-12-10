"""Viés nos dados de treino (pre-training), calculado localmente com as fórmulas do Clarify (ver bias.py).

Pergunta: a taxa de fraude difere entre grupos? Facets: gender (F vs M) e age (>= 60 vs resto).
Isto mede viés nos DADOS (etiquetas), não no modelo.

    python monitoring/bias_check.py
"""
import argparse
import json
import os

from bias import pre_training_bias
from common import BUCKET, FEATURES_PREFIX, MON, ROOT, put_json, read_parquet_prefix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--age", type=float, default=60)
    a = p.parse_args()

    df = read_parquet_prefix(BUCKET, f"{FEATURES_PREFIX}/train/")
    out = {"gender (d = F)": pre_training_bias(df, "is_fraud", df["gender"].astype(str) == "F"),
           f"age (d = idade >= {a.age:g})": pre_training_bias(df, "is_fraud", df["age"] >= a.age)}
    print(f"{len(df)} linhas de treino\n")
    for facet, m in out.items():
        print(f"{facet}\n  grupo d: {m['n_d']} linhas, fraude {m['fraud_rate_d']:.4%} | "
              f"resto: {m['n_a']} linhas, fraude {m['fraud_rate_a']:.4%}")
        print(f"  CI={m['CI']:+.3f}  DPL={m['DPL']:+.5f}  DI={m['DI']:.2f}  KL={m['KL']:.5f}  JS={m['JS']:.5f}\n")
    put_json(BUCKET, f"{MON}/bias_report.json", out)
    try:  # cópia local é opcional (a CloudShell tem só 1 GB); a oficial está no S3
        with open(os.path.join(ROOT, "monitoring", "bias_report.json"), "w") as f:
            json.dump(out, f, indent=2)
    except OSError as e:
        print("(sem espaço para a cópia local:", e, ")")
    print("relatório -> monitoring/bias_report.json e s3")


if __name__ == "__main__":
    main()
