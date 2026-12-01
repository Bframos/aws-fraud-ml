"""Lambda com serviços AWS falsos: repete transações e confirma que as features == preprocess."""
import base64, json, os, sys
from decimal import Decimal
from unittest import mock
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.update(AWS_DEFAULT_REGION="eu-west-3", AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="x",
                  FEATURE_GROUP="g", ENDPOINT_NAME="e", TABLE="t", AMT_MEDIAN="47.45", THRESHOLD="0.5")
from preprocess import build_features  # noqa: E402

FS, DB, CALLS = {}, {}, []
class FakeFS:
    def get_record(self, FeatureGroupName, RecordIdentifierValueAsString):
        r = FS.get(RecordIdentifierValueAsString)
        return {"Record": r} if r else {}
    def put_record(self, FeatureGroupName, Record):
        FS[next(x["ValueAsString"] for x in Record if x["FeatureName"] == "cc_num")] = Record
class FakeSM:
    def invoke_endpoint(self, **kw):
        CALLS.append(json.loads(kw["Body"]))
        class B:  # corpo da resposta
            def read(self): return json.dumps({"fraud_probability": [0.9 if len(CALLS) % 7 == 0 else 0.01]}).encode()
        return {"Body": B()}
class FakeTable:
    def get_item(self, Key): return {"Item": DB[Key["trans_num"]]} if Key["trans_num"] in DB else {}
    def put_item(self, Item): DB[Item["trans_num"]] = Item
class FakeRes:
    def Table(self, n): return FakeTable()
def client(name, **kw): return FakeFS() if "featurestore" in name else FakeSM()
with mock.patch("boto3.client", side_effect=client), mock.patch("boto3.resource", return_value=FakeRes()):
    import lambda_handler as lh

# dados falsos (com a estrutura do Sparkov)
rng = np.random.default_rng(5); rows = []
for card in range(15):
    t = pd.Timestamp("2020-12-25") + pd.Timedelta(seconds=int(rng.integers(0, 10**5)))
    lat, lon = rng.uniform(25, 48), rng.uniform(-120, -70)
    for _ in range(int(rng.integers(2, 25))):
        t += pd.Timedelta(seconds=int(rng.choice([0, 3600, rng.integers(60, 200000)])))
        rows.append(dict(cc_num=4_000_000_000_000_000 + card, trans_date_trans_time=t, amt=round(float(rng.gamma(2, 40)), 2),
                         dob="1980-05-05", lat=lat, long=lon, merch_lat=lat + .3, merch_long=lon - .2, category="food",
                         gender="F", state="NY", city_pop=5000, is_fraud=int(rng.random() < .05)))
df = pd.DataFrame(rows).sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
df["trans_num"] = [f"tn{i}" for i in range(len(df))]
df["unix_time"] = df.trans_date_trans_time.map(lambda x: int(x.timestamp()))
ref = build_features(df.assign(split="train"), "2021-01-01").set_index("trans_num")  # estado inicial vazio = histórico = só o replay
# o mediano do preprocess é calculado no próprio df; usamos o mesmo no Lambda
lh.AMT_MEDIAN = float(df.amt.median())

def ev(tx):
    tx = {k: (v.strftime("%Y-%m-%d %H:%M:%S") if hasattr(v, "strftime") else (v.item() if hasattr(v, "item") else v)) for k, v in tx.items()}
    return {"kinesis": {"data": base64.b64encode(json.dumps(tx).encode()).decode(), "sequenceNumber": tx["trans_num"]}}
recs = [ev(r) for r in df.to_dict("records")]
out = lh.handler({"Records": recs}, None)
assert out == {"batchItemFailures": []}, out
n = len(DB)
out = lh.handler({"Records": recs}, None)           # reenvio do mesmo lote: tem de ser ignorado
assert len(CALLS) == n and len(DB) == n, "reprocessou transações repetidas"
print("transações:", n, "| 2.º envio ignorado (idempotente)")

cols = ["amt", "log_amt", "age", "hour", "dow", "is_night", "dist_km", "secs_since_last", "amt_prev_mean", "amt_ratio",
        "n_1h", "sum_1h", "n_24h", "sum_24h", "n_7d", "sum_7d"]
bad = 0
for tn, item in DB.items():
    f = json.loads(item["features"])
    for c in cols:
        if not np.isclose(float(ref.loc[tn, c]), f[c], rtol=1e-9, atol=1e-6): bad += 1; print(tn, c, ref.loc[tn, c], f[c])
assert bad == 0
print("OK: features do Lambda == preprocess;", sum(1 for i in DB.values() if i["decision"] == "FRAUD"), "marcadas como fraude (simulado);",
      "cartões novos:", sum(1 for i in DB.values() if i["new_card"]))

# falha a meio do lote -> devolve a falhada e as seguintes
bad_recs = [ev({**df.iloc[0].to_dict(), "trans_num": "x1", "cc_num": 9}), {"kinesis": {"data": "e30=", "sequenceNumber": "boom"}}, recs[0]]
r = lh.handler({"Records": bad_recs}, None)
print("falhas devolvidas:", [x["itemIdentifier"] for x in r["batchItemFailures"]])
assert [x["itemIdentifier"] for x in r["batchItemFailures"]] == ["boom", recs[0]["kinesis"]["sequenceNumber"]]
