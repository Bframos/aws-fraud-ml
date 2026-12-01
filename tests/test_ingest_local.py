"""Testa localmente (sem AWS) a construção dos snapshots e as definições do Feature Group."""
import os, sys, json
import numpy as np, pandas as pd
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.update(AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="x", AWS_DEFAULT_REGION="eu-west-3")
import ingest_features as ing
from card_features import state_from_record, history_features, update_state, new_state

rng = np.random.default_rng(1)
rows = []
for card in range(5):
    t = 1_600_000_000
    for _ in range(300):
        t += int(rng.integers(600, 90000)); rows.append((f"{4_000_000_000_000_000+card}", t, float(rng.gamma(2, 40))))
df = pd.DataFrame(rows, columns=["cc_num", "ts", "amt"])
cut = int(df.ts.max())
snap = ing.snapshot(df, cut)
# o snapshot tem de coincidir com o estado calculado evento a evento
for _, r in snap.iterrows():
    st = new_state()
    for t, a in df[df.cc_num == r.cc_num][["ts", "amt"]].itertuples(index=False):
        st = update_state(st, t, a)
    got = state_from_record([{"FeatureName": k, "ValueAsString": str(v)} for k, v in r.items()])
    assert got["n_total"] == st["n_total"] and abs(got["sum_total"] - st["sum_total"]) < 1e-6
    nxt = cut + 1234  # uma transação futura qualquer
    f1 = history_features(got, nxt, 50.0, 70.0); f2 = history_features(st, nxt, 50.0, 70.0)
    assert all(abs(f1[k] - f2[k]) < 1e-6 for k in f1), (f1, f2)
print("snapshot dá as mesmas features que o estado evento a evento")
out = ing.to_feature_store_dtypes(snap)
from sagemaker.feature_store.feature_group import FeatureGroup
fg = FeatureGroup(name="x", sagemaker_session=mock.Mock())
fg.load_feature_definitions(data_frame=out)
print({d.feature_name: d.feature_type.value for d in fg.feature_definitions})
print("tamanho máx. do recent_tx (bytes):", out.recent_tx.str.len().max(), "(limite do Feature Store: 350 KB)")
