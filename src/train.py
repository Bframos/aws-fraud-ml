"""SageMaker Training (script mode): XGBoost para deteção de fraude.

Canais de entrada: train, validation, test (Parquet gerado pelo preprocess.py).
Saída: model.json, model_meta.json e metrics.json em SM_MODEL_DIR (vão para model.tar.gz).
As métricas também são escritas no log, no formato "nome: valor", para o SageMaker as capturar.
"""
import argparse
import glob
import json
import os

import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

CATS = ["category", "gender", "state"]
DROP = ["cc_num", "trans_num", "trans_date_trans_time", "is_fraud"]


def load(channel_dir):
    files = sorted(glob.glob(os.path.join(channel_dir, "**", "*.parquet"), recursive=True))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_estimators", type=int, default=300)
    p.add_argument("--learning_rate", type=float, default=0.1)
    p.add_argument("--max_depth", type=int, default=6)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample_bytree", type=float, default=0.8)
    p.add_argument("--early_stopping_rounds", type=int, default=30)
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN"))
    p.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION"))
    p.add_argument("--test", default=os.environ.get("SM_CHANNEL_TEST"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    a, _ = p.parse_known_args()

    tr, va, te = load(a.train), load(a.validation), load(a.test)

    # categorias iguais nos três conjuntos
    levels = {c: sorted(pd.concat([tr[c], va[c], te[c]]).astype(str).unique().tolist()) for c in CATS}
    for d in (tr, va, te):
        for c in CATS:
            d[c] = pd.Categorical(d[c].astype(str), categories=levels[c])
    feats = [c for c in tr.columns if c not in DROP]

    spw = float((len(tr) - tr.is_fraud.sum()) / max(tr.is_fraud.sum(), 1))
    print(f"treino={len(tr)} val={len(va)} test={len(te)} scale_pos_weight={spw:.1f}")

    model = xgb.XGBClassifier(
        tree_method="hist", enable_categorical=True, n_estimators=a.n_estimators,
        learning_rate=a.learning_rate, max_depth=a.max_depth, subsample=a.subsample,
        colsample_bytree=a.colsample_bytree, scale_pos_weight=spw, eval_metric="aucpr",
        early_stopping_rounds=a.early_stopping_rounds, n_jobs=-1)
    model.fit(tr[feats], tr.is_fraud, eval_set=[(va[feats], va.is_fraud)], verbose=25)

    metrics = {}
    for name, d in (("val", va), ("test", te)):
        pr = model.predict_proba(d[feats])[:, 1]
        prec, rec, _ = precision_recall_curve(d.is_fraud, pr)
        r90 = float(rec[prec >= 0.90].max()) if (prec >= 0.90).any() else 0.0
        metrics[f"{name}_pr_auc"] = float(average_precision_score(d.is_fraud, pr))
        metrics[f"{name}_roc_auc"] = float(roc_auc_score(d.is_fraud, pr))
        metrics[f"{name}_recall_at_p90"] = r90
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    os.makedirs(a.model_dir, exist_ok=True)
    model.get_booster().save_model(os.path.join(a.model_dir, "model.json"))
    with open(os.path.join(a.model_dir, "model_meta.json"), "w") as f:
        json.dump({"features": feats, "categories": levels, "scale_pos_weight": spw,
                   "best_iteration": int(model.best_iteration)}, f, indent=2)
    with open(os.path.join(a.model_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
