"""Prova que card_features (online) dá os mesmos números que o preprocess (treino)."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from card_features import history_features, new_state, state_from_record, to_record, update_state  # noqa: E402
from preprocess import build_features  # noqa: E402

rng = np.random.default_rng(0)
rows = []
for card in range(40):
    base = pd.Timestamp("2020-03-01") + pd.Timedelta(hours=int(rng.integers(0, 100)))
    t = base
    for _ in range(int(rng.integers(1, 60))):
        # saltos de 0 s (empates), 1 h exata, 24 h exatas, 7 d exatos e aleatórios -> testa fronteiras
        t = t + pd.Timedelta(seconds=int(rng.choice([0, 3600, 86400, 604800, rng.integers(60, 200000)])))
        rows.append(dict(cc_num=card, trans_date_trans_time=t, amt=round(float(rng.gamma(2, 40)), 2)))
df = pd.DataFrame(rows).sort_values(["cc_num", "trans_date_trans_time"], kind="stable")
df = df.reset_index(drop=True)
df["unix_time"] = df.trans_date_trans_time.astype("int64") // 10**9 if df.trans_date_trans_time.dtype == "datetime64[ns]" \
    else df.trans_date_trans_time.map(lambda x: int(x.timestamp()))
df = df.assign(dob="1980-01-01", lat=38.7, long=-9.1, merch_lat=38.8, merch_long=-9.2, split="train",
               is_fraud=0, trans_num=range(len(df)), category="x", gender="F", state="PT", city_pop=1000)
median = float(df.amt.median())

ref = build_features(df.copy(), "2020-05-01")
ref = ref.sort_values("trans_num").reset_index(drop=True)

# online: percorre as transações por ordem, calcula e depois atualiza o estado (com ida e volta ao "Feature Store")
got = []
states = {}
for r in df.sort_values("unix_time", kind="stable").itertuples():
    rec = states.get(r.cc_num)
    st = state_from_record([{"FeatureName": k, "ValueAsString": str(v)} for k, v in to_record(
        r.cc_num, rec, 0).items()]) if rec else new_state()
    f = history_features(st, r.unix_time, r.amt, median)
    f["trans_num"] = r.trans_num
    got.append(f)
    states[r.cc_num] = update_state(st, r.unix_time, r.amt)
got = pd.DataFrame(got).sort_values("trans_num").reset_index(drop=True)

cols = ["secs_since_last", "amt_prev_mean", "amt_ratio", "n_1h", "sum_1h", "n_24h", "sum_24h", "n_7d", "sum_7d"]
bad = {}
for c in cols:
    ok = np.isclose(ref[c].astype(float), got[c].astype(float), rtol=1e-9, atol=1e-6)
    if not ok.all():
        bad[c] = int((~ok).sum())
print("linhas:", len(df), "| colunas diferentes:", bad or "nenhuma")
assert not bad, bad
print("OK: online == treino")
