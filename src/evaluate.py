"""Passo de avaliação do Pipeline (SageMaker Processing).

Entradas:
  /opt/ml/processing/model/model.tar.gz   modelo gerado pelo Training
  /opt/ml/processing/test/                Parquet do conjunto de teste
Saída:
  /opt/ml/processing/evaluation/evaluation.json   {"metrics": {...}}
O ConditionStep do pipeline lê "metrics.test_pr_auc" deste ficheiro.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tarfile
import tempfile

try:
    import pyarrow  # noqa: F401
except ImportError:  # o contentor do XGBoost não traz pyarrow (o train.py usa requirements.txt)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pyarrow"])

import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/opt/ml/processing/model")
    p.add_argument("--test-dir", default="/opt/ml/processing/test")
    p.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    a = p.parse_args()

    tmp = tempfile.mkdtemp()
    with tarfile.open(os.path.join(a.model_dir, "model.tar.gz")) as tar:
        tar.extractall(tmp)  # noqa: S202 (tar gerado por nós)
    meta = json.load(open(os.path.join(tmp, "model_meta.json")))
    booster = xgb.Booster()
    booster.load_model(os.path.join(tmp, "model.json"))

    files = sorted(glob.glob(os.path.join(a.test_dir, "**", "*.parquet"), recursive=True))
    te = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for c, levels in meta["categories"].items():
        te[c] = pd.Categorical(te[c].astype(str), categories=levels)
    feats = meta["features"]

    # só até à melhor iteração (early stopping), como no predict_proba do treino
    scores = booster.predict(xgb.DMatrix(te[feats], enable_categorical=True),
                             iteration_range=(0, int(meta["best_iteration"]) + 1))
    y = te["is_fraud"].values
    prec, rec, _ = precision_recall_curve(y, scores)
    ok = prec >= 0.90
    metrics = {
        "test_pr_auc": float(average_precision_score(y, scores)),
        "test_roc_auc": float(roc_auc_score(y, scores)),
        "test_recall_at_p90": float(rec[ok].max()) if ok.any() else 0.0,
        "n_test": int(len(te)),
        "n_fraud": int(y.sum()),
    }
    print(json.dumps(metrics, indent=2))
    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "evaluation.json"), "w") as f:
        json.dump({"metrics": metrics}, f, indent=2)


if __name__ == "__main__":
    main()
