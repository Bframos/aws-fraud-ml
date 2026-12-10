"""Análise offline do modelo aprovado (não precisa de endpoint): importância das features e limiar de decisão.

  1. SHAP: contribuição média de cada feature para a decisão (TreeSHAP do XGBoost, em amostra do teste)
  2. Limiar: escolhe-se no conjunto de VALIDAÇÃO o limiar que minimiza o custo (falso positivo = custo fixo de
     revisão; fraude não detetada = valor da transação) e mede-se no TESTE, que o escolha nunca viu.

    pip install xgboost==1.7.6 --target /tmp/pylibs      # no CloudShell, se faltar
    python monitoring/offline_analysis.py --fp-cost 5
"""
import argparse
import json
import os
import tarfile
import tempfile

import boto3
import numpy as np
import pandas as pd

from common import BUCKET, FEATURES_PREFIX, MON, ROOT, put_json, read_parquet_prefix
from drift import best_threshold, quality

GROUP = "fraud-detection"


def load_model(version=None):
    sm = boto3.client("sagemaker")
    kw = dict(ModelPackageGroupName=GROUP, ModelApprovalStatus="Approved", SortBy="CreationTime",
              SortOrder="Descending", MaxResults=10)
    pk = sm.list_model_packages(**kw)["ModelPackageSummaryList"]
    pk = [x for x in pk if version is None or x["ModelPackageVersion"] == version]
    if not pk:
        raise SystemExit("sem versão Approved no registo")
    url = sm.describe_model_package(ModelPackageName=pk[0]["ModelPackageArn"])[
        "InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    bucket, key = url.replace("s3://", "").split("/", 1)
    tmp = tempfile.mkdtemp()
    boto3.client("s3").download_file(bucket, key, os.path.join(tmp, "m.tar.gz"))
    with tarfile.open(os.path.join(tmp, "m.tar.gz")) as t:
        t.extractall(tmp)  # noqa: S202 (tar gerado por nós)
    return pk[0]["ModelPackageVersion"], tmp


def prepare(df, meta):
    d = df.copy()
    for c, levels in meta["categories"].items():
        d[c] = pd.Categorical(d[c].astype(str), categories=levels)
    return d[meta["features"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=int, default=None)
    p.add_argument("--fp-cost", type=float, default=5.0, help="custo (€) de rever um alerta falso")
    p.add_argument("--shap-rows", type=int, default=20000)
    a = p.parse_args()

    import xgboost as xgb
    version, mdir = load_model(a.version)
    meta = json.load(open(os.path.join(mdir, "model_meta.json")))
    booster = xgb.Booster()
    booster.load_model(os.path.join(mdir, "model.json"))
    it = (0, int(meta["best_iteration"]) + 1)

    def score(df):
        return booster.predict(xgb.DMatrix(prepare(df, meta), enable_categorical=True), iteration_range=it)

    val = read_parquet_prefix(BUCKET, f"{FEATURES_PREFIX}/val/")
    test = read_parquet_prefix(BUCKET, f"{FEATURES_PREFIX}/test/")
    print(f"modelo v{version} | validação {len(val)} ({int(val.is_fraud.sum())} fraudes) | "
          f"teste {len(test)} ({int(test.is_fraud.sum())} fraudes)")

    # 1) SHAP
    samp = pd.concat([test[test.is_fraud == 1], test[test.is_fraud == 0].sample(a.shap_rows, random_state=0)])
    contrib = booster.predict(xgb.DMatrix(prepare(samp, meta), enable_categorical=True),
                              pred_contribs=True, iteration_range=it)[:, :-1]  # a última coluna é o bias
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=meta["features"]).sort_values(ascending=False)
    print("\nImportância (média de |SHAP|, escala log-odds):")
    for f, v in imp.head(10).items():
        print(f"  {f:<18}{v:7.3f}  {'█' * int(40 * v / imp.iloc[0])}")

    # 2) limiar
    sv, st = score(val), score(test)
    t_best, c_val = best_threshold(sv, val.is_fraud, val.amt, a.fp_cost)
    print(f"\nLimiar escolhido na validação (custo mínimo, FP={a.fp_cost}€): {t_best:.2f}")
    rows = {}
    for name, t in (("0.50 (atual)", 0.5), (f"{t_best:.2f} (otimizado)", t_best)):
        q = quality(st, test.is_fraud, t)
        cost = a.fp_cost * q["fp"] + float(test.amt[(st < t) & (test.is_fraud == 1)].sum())
        rows[name] = {**q, "cost_eur": cost}
        print(f"  teste, limiar {name:<18} precision={q['precision']:.3f} recall={q['recall']:.3f} "
              f"FP={q['fp']} FN={q['fn']} custo={cost:,.0f}€")

    out = {"model_version": version, "fp_cost": a.fp_cost, "best_threshold": t_best,
           "shap_top": {k: float(v) for k, v in imp.head(15).items()}, "test": rows}
    put_json(BUCKET, f"{MON}/offline_report.json", out)
    try:  # cópia local é opcional (a CloudShell tem só 1 GB); a oficial está no S3
        with open(os.path.join(ROOT, "monitoring", "offline_report.json"), "w") as f:
            json.dump(out, f, indent=2)
    except OSError as e:
        print("(sem espaço para a cópia local:", e, ")")
    print("\nrelatório -> monitoring/offline_report.json e s3")


if __name__ == "__main__":
    main()
