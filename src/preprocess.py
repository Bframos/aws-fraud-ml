"""SageMaker Processing: CSV brutos do Sparkov -> features em Parquet (train/val/test).

Entrada : <input-dir>/fraudTrain.csv e fraudTest.csv
Saída   : <output-dir>/{train,val,test}/data.parquet e <output-dir>/report/summary.json
"""
import argparse
import json
import os
import subprocess
import sys
from importlib import metadata

LIBS = "/tmp/pylibs"


def bootstrap():
    """O contentor de sklearn tem o pandas 1.1.3 fixado e atualizá-lo por cima estraga o ambiente.
    Por isso instalamos as bibliotecas modernas numa pasta isolada (--target) e voltamos a
    correr este mesmo script com essa pasta à frente no PYTHONPATH."""
    if os.environ.get("FRAUD_BOOTSTRAPPED") == "1":
        return
    try:
        old_pandas = int(metadata.version("pandas").split(".")[0]) < 2
    except metadata.PackageNotFoundError:
        old_pandas = True
    try:
        metadata.version("pyarrow")
        no_arrow = False
    except metadata.PackageNotFoundError:
        no_arrow = True
    if not (old_pandas or no_arrow):
        return
    print("a instalar bibliotecas modernas em", LIBS, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location",
                           "--target", LIBS, "pandas==2.2.3", "numpy>=1.22.4,<2",
                           "python-dateutil>=2.8.2,<3", "pyarrow"])
    env = dict(os.environ, FRAUD_BOOTSTRAPPED="1",
               PYTHONPATH=LIBS + os.pathsep + os.environ.get("PYTHONPATH", ""))
    sys.exit(subprocess.call([sys.executable] + sys.argv, env=env))


bootstrap()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

print("pandas", pd.__version__, "| numpy", np.__version__, flush=True)

KEEP = ["trans_num", "cc_num", "trans_date_trans_time", "set", "is_fraud",
        "amt", "log_amt", "category", "gender", "state", "city_pop", "age", "hour", "dow",
        "is_night", "dist_km", "secs_since_last", "amt_prev_mean", "amt_ratio",
        "n_1h", "sum_1h", "n_24h", "sum_24h", "n_7d", "sum_7d"]


def haversine(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, [a1, o1, a2, o2])
    x = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(x))


def build_features(df, val_start):
    # junta treino e teste para o histórico do cartão ser contínuo
    df = df.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)
    t = df["trans_date_trans_time"]

    df["hour"] = t.dt.hour
    df["dow"] = t.dt.dayofweek
    df["is_night"] = df.hour.isin([22, 23, 0, 1, 2, 3]).astype(int)
    df["log_amt"] = np.log1p(df.amt)
    df["age"] = ((t - pd.to_datetime(df.dob)).dt.days / 365.25).round(1)
    df["dist_km"] = haversine(df.lat, df.long, df.merch_lat, df.merch_long)

    # histórico por cartão, só com o passado
    g = df.groupby("cc_num")
    df["secs_since_last"] = g["unix_time"].diff().fillna(1e7)
    n_prev = g.cumcount()
    df["amt_prev_mean"] = ((g["amt"].cumsum() - df.amt) / n_prev.replace(0, np.nan)).fillna(df.amt.median())
    df["amt_ratio"] = df.amt / df.amt_prev_mean

    s = df.set_index("trans_date_trans_time")
    for w in ["1h", "24h", "7D"]:
        r = s.groupby("cc_num")["amt"].rolling(w, closed="left")
        df[f"n_{w.lower()}"] = r.count().fillna(0).values
        df[f"sum_{w.lower()}"] = r.sum().fillna(0).values

    df["set"] = np.where(df.split == "test", "test",
                         np.where(df.trans_date_trans_time >= val_start, "val", "train"))
    return df[KEEP]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="/opt/ml/processing/input")
    p.add_argument("--output-dir", default="/opt/ml/processing/output")
    p.add_argument("--val-start", default="2020-05-01")
    a = p.parse_args()

    def read(f):
        # sem index_col (falhava no pandas antigo); a 1.ª coluna sem nome é o índice do Kaggle
        d = pd.read_csv(os.path.join(a.input_dir, f),
                        usecols=lambda c: not str(c).startswith("Unnamed"))
        d["trans_date_trans_time"] = pd.to_datetime(d["trans_date_trans_time"])
        return d

    df = pd.concat([read("fraudTrain.csv").assign(split="train"),
                    read("fraudTest.csv").assign(split="test")], ignore_index=True)
    print("linhas lidas:", len(df))

    out = build_features(df, a.val_start)

    summary = {}
    for name, d in out.groupby("set"):
        folder = os.path.join(a.output_dir, name)
        os.makedirs(folder, exist_ok=True)
        d.drop(columns=["set"]).to_parquet(os.path.join(folder, "data.parquet"), index=False)
        summary[name] = {"rows": int(len(d)), "frauds": int(d.is_fraud.sum()),
                         "fraud_rate": round(float(d.is_fraud.mean()), 6)}
    os.makedirs(os.path.join(a.output_dir, "report"), exist_ok=True)
    with open(os.path.join(a.output_dir, "report", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
