"""full_features (Lambda) == colunas do preprocess.build_features (treino), transação a transação."""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from card_features import full_features, new_state, update_state, to_epoch, parse_time  # noqa: E402
from preprocess import build_features  # noqa: E402

rng = np.random.default_rng(3)
rows = []
for card in range(30):
    t = pd.Timestamp("2020-06-01") + pd.Timedelta(seconds=int(rng.integers(0, 10**6)))
    dob = pd.Timestamp("1950-01-01") + pd.Timedelta(days=int(rng.integers(0, 15000)))
    lat, lon = rng.uniform(25, 48), rng.uniform(-120, -70)
    cat, gen, st, pop = rng.choice(["food", "gas", "shop"]), rng.choice(["F", "M"]), rng.choice(["NY", "TX", "CA"]), int(rng.integers(100, 10**6))
    for _ in range(int(rng.integers(2, 50))):
        t += pd.Timedelta(seconds=int(rng.choice([0, 3600, 86400, rng.integers(60, 300000)])))
        rows.append(dict(cc_num=card, trans_date_trans_time=t, amt=round(float(rng.gamma(2, 40)), 2),
                         dob=dob.strftime("%Y-%m-%d"), lat=lat, long=lon,
                         merch_lat=lat + rng.normal(0, 0.5), merch_long=lon + rng.normal(0, 0.5),
                         category=cat, gender=gen, state=st, city_pop=pop))
df = pd.DataFrame(rows).sort_values(["cc_num", "trans_date_trans_time"], kind="stable").reset_index(drop=True)
df["unix_time"] = df.trans_date_trans_time.map(lambda x: int(x.timestamp()))
df = df.assign(split="train", is_fraud=0, trans_num=range(len(df)))
median = float(df.amt.median())
ref = build_features(df.copy(), "2020-07-01").sort_values("trans_num").reset_index(drop=True)

got, states = [], {}
for r in df.sort_values("unix_time", kind="stable").itertuples():
    tx = dict(trans_date_trans_time=r.trans_date_trans_time.strftime("%Y-%m-%d %H:%M:%S"), amt=r.amt, dob=r.dob,
              lat=r.lat, long=r.long, merch_lat=r.merch_lat, merch_long=r.merch_long, category=r.category,
              gender=r.gender, state=r.state, city_pop=r.city_pop)
    st = states.get(r.cc_num, new_state())
    f = full_features(tx, st, median); f["trans_num"] = r.trans_num
    got.append(f)
    states[r.cc_num] = update_state(st, to_epoch(parse_time(tx["trans_date_trans_time"])), r.amt)
got = pd.DataFrame(got).sort_values("trans_num").reset_index(drop=True)

num = ["amt", "log_amt", "city_pop", "age", "hour", "dow", "is_night", "dist_km", "secs_since_last", "amt_prev_mean",
       "amt_ratio", "n_1h", "sum_1h", "n_24h", "sum_24h", "n_7d", "sum_7d"]
bad = {c: int((~np.isclose(ref[c].astype(float), got[c].astype(float), rtol=1e-9, atol=1e-6)).sum()) for c in num}
bad = {k: v for k, v in bad.items() if v}
for c in ["category", "gender", "state"]:
    if not (ref[c].astype(str) == got[c].astype(str)).all():
        bad[c] = "diferente"
print("linhas:", len(df), "| colunas diferentes:", bad or "nenhuma")
assert not bad, bad
print("OK: Lambda (full_features) == preprocess")
