"""Código de inferência do endpoint (contentor XGBoost 1.7-1 do SageMaker).

Pedido : POST application/json  {"instances": [{<feature>: valor, ...}, ...]}
Resposta: {"fraud_probability": [p1, p2, ...]}
O modelo é o model.tar.gz do Training (model.json + model_meta.json).
"""
import json
import os
import time

import pandas as pd
import xgboost as xgb


def model_fn(model_dir):
    with open(os.path.join(model_dir, "model_meta.json")) as f:
        meta = json.load(f)
    booster = xgb.Booster()
    booster.load_model(os.path.join(model_dir, "model.json"))
    return {"booster": booster, "meta": meta}


def input_fn(body, content_type):
    if content_type != "application/json":
        raise ValueError(f"content-type não suportado: {content_type}")
    data = json.loads(body)
    return pd.DataFrame(data["instances"] if isinstance(data, dict) else data)


def predict_fn(df, model):
    # Falha simulada, só para demonstrar o rollback do canary: FAULT_DELAY_MS=1500 acrescenta 1,5 s a cada pedido.
    # Em produção a variável não existe e isto não faz nada.
    delay = float(os.environ.get("FAULT_DELAY_MS", "0"))
    if delay > 0:
        time.sleep(delay / 1000)
    meta = model["meta"]
    missing = [c for c in meta["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"faltam features: {missing}")
    for col, levels in meta["categories"].items():
        df[col] = pd.Categorical(df[col].astype(str), categories=levels)
    dm = xgb.DMatrix(df[meta["features"]], enable_categorical=True)
    # só até à melhor iteração (early stopping), como no treino e na avaliação
    return model["booster"].predict(dm, iteration_range=(0, int(meta["best_iteration"]) + 1))


def output_fn(prediction, accept):
    return json.dumps({"fraud_probability": [float(p) for p in prediction]}), "application/json"
