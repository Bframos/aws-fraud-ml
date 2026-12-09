"""Fase 7, testes locais (sem AWS): PSI, leitura da captura, qualidade, limiar de custo, pré-processador, deriva simulada."""
import base64, json, os, sys, types
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "monitoring"))
sys.path.insert(0, ROOT)
import drift as d
import preprocessor
import replay_val
import bias

rng = np.random.default_rng(0)
N = 20000
train = pd.DataFrame({"amt": rng.gamma(2, 40, N), "hour": rng.integers(0, 24, N),
                      "category": rng.choice(["food", "gas", "shop"], N, p=[.5, .3, .2])})
feats = list(train.columns)
base = d.build_baseline(train, feats)

# 1) PSI: mesma distribuição -> estável; deriva -> significativa; categoria nova conta
same = pd.DataFrame({"amt": rng.gamma(2, 40, 3000), "hour": rng.integers(0, 24, 3000),
                     "category": rng.choice(["food", "gas", "shop"], 3000, p=[.5, .3, .2])})
rep = dict(d.drift_report(base, same))
assert all(v < 0.05 for v in rep.values()), rep
shifted = same.assign(amt=same.amt * 3, hour=rng.integers(0, 5, 3000))
rep2 = dict(d.drift_report(base, shifted))
assert rep2["amt"] > 0.25 and rep2["hour"] > 0.25 and rep2["category"] < 0.05, rep2
newcat = same.assign(category="crypto")
assert d.drift_report(base, newcat)[0][0] == "category" and dict(d.drift_report(base, newcat))["category"] > 0.25
assert d.verdict(0.05) == "estável" and d.verdict(0.2) == "moderada" and d.verdict(0.3) == "significativa"
assert json.loads(json.dumps(base))  # serializável para o S3

# 2) captura: JSON e BASE64, linha estragada é ignorada
inp = {"instances": [{"amt": 10.0, "hour": 3, "category": "gas"}]}
out = {"fraud_probability": [0.97]}
def line(enc, iid):
    f = (lambda o: json.dumps(o)) if enc == "JSON" else (lambda o: base64.b64encode(json.dumps(o).encode()).decode())
    return json.dumps({"captureData": {"endpointInput": {"encoding": enc, "data": f(inp)},
                                       "endpointOutput": {"encoding": enc, "data": f(out)}},
                       "eventMetadata": {"inferenceId": iid}})
df = d.captured_frame([line("JSON", "a"), line("BASE64", "b"), "", json.dumps({"captureData": {}})])
assert len(df) == 2 and set(df.inference_id) == {"a", "b"} and df.fraud_probability.iloc[0] == 0.97, df

# 3) qualidade e limiar por custo
y = np.array([1] * 10 + [0] * 990)
s = np.concatenate([rng.uniform(0.6, 1, 8), rng.uniform(0.1, 0.4, 2), rng.uniform(0, 0.3, 980), rng.uniform(0.5, 0.9, 10)])
q = d.quality(s, y, 0.5)
assert q["tp"] == 8 and q["fn"] == 2 and q["fp"] == 10 and abs(q["recall"] - 0.8) < 1e-9, q
amt = np.where(y == 1, 500.0, 50.0)
t, cost = d.best_threshold(s, y, amt, fp_cost=5.0)
c05 = 5 * 10 + 500 * 2
assert cost <= c05 and 0 < t < 1, (t, cost, c05)
# se falhar uma fraude custa muito mais do que rever, o limiar tem de baixar
t_lo, _ = d.best_threshold(s, y, np.where(y == 1, 1e6, 50.0), fp_cost=5.0)
assert t_lo <= t

# 4) pré-processador (o objeto que o Model Monitor passa tem .endpoint_input.data)
rec = types.SimpleNamespace(endpoint_input=types.SimpleNamespace(data=json.dumps(inp), encoding="JSON"),
                            endpoint_output=types.SimpleNamespace(data=json.dumps(out)))
assert preprocessor.preprocess_handler(rec) == inp["instances"][0]

# 5) deriva simulada é coerente e reprodutível; instâncias com tipos certos
v = pd.DataFrame({"amt": [10.0, 20.0], "log_amt": np.log1p([10.0, 20.0]), "amt_prev_mean": [10.0, 40.0],
                  "amt_ratio": [1.0, .5], "dist_km": [5.0, 10.0], "hour": [12, 14], "is_night": [0, 0]})
dr = replay_val.apply_drift(v, np.random.default_rng(1))
assert (dr.amt == v.amt * 3).all() and np.allclose(dr.amt_ratio, dr.amt / dr.amt_prev_mean)
assert (dr.dist_km == v.dist_km * 4).all() and dr.hour.max() <= 4 and (dr.is_night == 1).all()
row = pd.Series({"amt": 3.0, "hour": 4.0, "category": "gas", "city_pop": 500.0})
inst = replay_val.to_instance(row, ["amt", "hour", "category", "city_pop"])
assert inst == {"amt": 3.0, "hour": 4, "category": "gas", "city_pop": 500} and isinstance(inst["hour"], int)
json.dumps(inst)
# 6) métricas de viés (fórmulas do Clarify)
b = pd.DataFrame({"y": [1] * 10 + [0] * 90 + [1] * 5 + [0] * 195, "d": [True] * 100 + [False] * 200})
m = bias.pre_training_bias(b, "y", b["d"])
assert m["n_d"] == 100 and m["n_a"] == 200 and abs(m["CI"] - (200 - 100) / 300) < 1e-12
assert abs(m["fraud_rate_d"] - 0.10) < 1e-12 and abs(m["fraud_rate_a"] - 0.025) < 1e-12
assert abs(m["DPL"] - (0.025 - 0.10)) < 1e-12 and abs(m["DI"] - 4.0) < 1e-12 and m["KL"] > 0 and m["JS"] > 0
same = bias.pre_training_bias(b.assign(y=[1, 0] * 150), "y", b["d"])
assert abs(same["DPL"]) < 1e-12 and abs(same["JS"]) < 1e-12 and abs(same["DI"] - 1) < 1e-12
print("OK: monitorização")
