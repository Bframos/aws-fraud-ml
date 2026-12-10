"""Lambda de monitorização: iguala o drift.py (pandas), respeita as amostras mínimas e publica as métricas certas."""
import datetime as dt, io, json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "monitoring"))
import drift as d
import lambda_monitor as lm

NOW = dt.datetime(2026, 12, 10, 15, 30, tzinfo=dt.timezone.utc)
rng = np.random.default_rng(1)


def frame(n, shift=False):
    amt = rng.gamma(2, 40, n) * (3 if shift else 1)
    return pd.DataFrame({"amt": amt, "hour": rng.integers(0, 5 if shift else 24, n),
                         "category": rng.choice(["food", "gas", "shop"], n, p=[.5, .3, .2])})


class FakeS3:
    def __init__(self): self.objs = {}
    def put(self, key, body, when=NOW - dt.timedelta(minutes=10)):
        self.objs[key] = (body if isinstance(body, bytes) else body.encode(), when)
    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        return {"Contents": [{"Key": k, "LastModified": w} for k, (b, w) in sorted(self.objs.items()) if k.startswith(Prefix)],
                "IsTruncated": False}
    def get_object(self, Bucket, Key): return {"Body": io.BytesIO(self.objs[Key][0])}


class FakeCW:
    def __init__(self): self.calls = []
    def put_metric_data(self, Namespace, MetricData): self.calls.append((Namespace, {m["MetricName"]: m["Value"] for m in MetricData}))


def capture_line(row, iid, prob):
    inp = {"instances": [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}]}
    return json.dumps({"captureData": {"endpointInput": {"encoding": "JSON", "data": json.dumps(inp)},
                                       "endpointOutput": {"encoding": "JSON", "data": json.dumps({"fraud_probability": [prob]})}},
                       "eventMetadata": {"inferenceId": iid}})


train = frame(20000)
base = d.build_baseline(train, list(train.columns))
key_hour = f"monitoring/capture/fraud-endpoint-rt/AllTraffic/{NOW:%Y/%m/%d/%H}/00-00-abc.jsonl"

# 1) PSI puro == PSI com pandas, nas mesmas linhas
df = frame(800, shift=True)
lines = [capture_line(r, f"t{i}", 0.1) for i, r in enumerate(df.to_dict("records"))]
rows = lm.captured_rows(lines)
a, b = dict(d.drift_report(base, df)), dict(lm.drift_report(base, rows))
assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-9 for k in a), (a, b)

# 2) drift: poucos pedidos -> não publica; muitos com deriva -> PSIMax alto
s3, cw = FakeS3(), FakeCW()
s3.put("monitoring/baseline/psi_baseline.json", json.dumps({"baseline": base}))
s3.put(key_hour, "\n".join(lines[:50]))
r = lm.run_drift(s3, cw, "fraud-endpoint-rt", 60, 300, now=NOW)
assert r["status"] == "skipped" and not cw.calls
s3.put(key_hour, "\n".join(lines))
r = lm.run_drift(s3, cw, "fraud-endpoint-rt", 60, 300, now=NOW)
assert r["status"] == "published" and cw.calls[0][0] == "Fraud/Monitoring"
assert cw.calls[0][1]["PSIMax"] > 0.25 and cw.calls[0][1]["RequestsAnalyzed"] == 800
# ficheiros antigos (fora da janela) não contam
s3.put(key_hour, "\n".join(lines), when=NOW - dt.timedelta(hours=3))
assert lm.run_drift(s3, FakeCW(), "fraud-endpoint-rt", 60, 300, now=NOW)["status"] == "skipped"
# tráfego normal: PSIMax baixo
ok = frame(800)
s3.put(key_hour, "\n".join(capture_line(r_, f"n{i}", 0.1) for i, r_ in enumerate(ok.to_dict("records"))))
cw2 = FakeCW(); lm.run_drift(s3, cw2, "fraud-endpoint-rt", 60, 300, now=NOW)
assert cw2.calls[0][1]["PSIMax"] < 0.1, cw2.calls

# 3) qualidade: igual ao sklearn e ao drift.quality; amostra pequena -> skipped
from sklearn.metrics import average_precision_score
sc = rng.uniform(0, 1, 500); y = (rng.uniform(0, 1, 500) < sc * 0.2).astype(int)
assert abs(lm.average_precision(list(sc), list(y)) - average_precision_score(y, sc)) < 1e-9
sc2 = np.round(sc, 1)  # empates
assert abs(lm.average_precision(list(sc2), list(y)) - average_precision_score(y, sc2)) < 1e-9
q1, q2 = lm.quality(list(sc), list(y), 0.5), d.quality(sc, y, 0.5)
assert all(abs(q1[k] - q2[k]) < 1e-9 for k in ("precision", "recall", "pr_auc")) and q1["tp"] == q2["tp"]

s3q, cwq = FakeS3(), FakeCW()
rows_q = [{"amt": 1.0}] * 400
s3q.put("monitoring/capture/fraud-endpoint-rt/AllTraffic/2026/12/10/15/x.jsonl",
        "\n".join(capture_line({"amt": 1.0}, f"q{i}", float(sc[i % 500])) for i in range(400)))
s3q.put("monitoring/groundtruth/run.json", json.dumps({"labels": {f"q{i}": int(y[i % 500]) for i in range(400)}}))
res = lm.run_quality(s3q, cwq, "fraud-endpoint-rt", 0.5, 7, 200, 10, now=NOW)
assert res["status"] == "published" and set(cwq.calls[0][1]) == {"Recall", "Precision", "PRAUC"}, res
res = lm.run_quality(s3q, FakeCW(), "fraud-endpoint-rt", 0.5, 7, 5000, 10, now=NOW)
assert res["status"] == "skipped"
print("OK: lambda de monitorização")
