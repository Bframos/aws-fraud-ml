"""Funções puras de monitorização: PSI (deriva de dados), leitura da captura do endpoint e qualidade do modelo.

Sem dependências de AWS (só numpy/pandas), para poderem ser testadas localmente.

PSI (Population Stability Index): compara a distribuição de uma feature nos dados de treino (baseline) com a dos
pedidos reais.   < 0.10 estável | 0.10-0.25 deriva moderada | > 0.25 deriva significativa.
"""
import base64
import json

import numpy as np
import pandas as pd

EPS = 1e-4
CATS = ["category", "gender", "state"]


def build_baseline(df, features, cats=CATS, bins=10):
    """Guarda, por feature, os limites dos decis (numéricas) ou as proporções por categoria."""
    out = {}
    for f in features:
        if f in cats:
            vc = df[f].astype(str).value_counts(normalize=True)
            out[f] = {"type": "cat", "props": {k: float(v) for k, v in vc.items()}}
        else:
            x = df[f].astype(float).to_numpy()
            edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
            counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
            out[f] = {"type": "num", "edges": [float(e) for e in edges],
                      "props": [float(c / counts.sum()) for c in counts]}
    return out


def psi_from_props(expected, actual):
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def feature_psi(baseline_f, values):
    values = pd.Series(values)
    if baseline_f["type"] == "cat":
        keys = list(baseline_f["props"].keys())
        v = values.astype(str)
        actual = [float((v == k).mean()) for k in keys] + [float((~v.isin(keys)).mean())]  # categoria nova
        expected = list(baseline_f["props"].values()) + [0.0]
        return psi_from_props(expected, actual)
    edges = np.asarray(baseline_f["edges"])
    x = values.astype(float).to_numpy()
    counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
    return psi_from_props(baseline_f["props"], counts / max(counts.sum(), 1))


def drift_report(baseline, df):
    """PSI por feature, ordenado do maior para o menor."""
    rows = [(f, feature_psi(b, df[f])) for f, b in baseline.items() if f in df.columns]
    return sorted(rows, key=lambda r: -r[1])


def verdict(psi):
    return "significativa" if psi > 0.25 else "moderada" if psi > 0.10 else "estável"


# ---- captura de dados do endpoint (JSON Lines no S3) -----------------------------------------------
def _decode(block):
    data = block.get("data", "")
    if block.get("encoding", "").upper() == "BASE64":
        data = base64.b64decode(data).decode("utf-8")
    return data


def parse_capture_line(line):
    """Uma linha da captura -> (inference_id, [dicts de features], [probabilidades]). None se não for legível."""
    rec = json.loads(line)
    cd = rec["captureData"]
    try:
        feats = json.loads(_decode(cd["endpointInput"]))["instances"]
        probs = json.loads(_decode(cd["endpointOutput"]))["fraud_probability"]
    except (KeyError, ValueError, TypeError):
        return None
    return rec.get("eventMetadata", {}).get("inferenceId"), feats, probs


def captured_frame(lines):
    """Várias linhas -> DataFrame com as features, 'fraud_probability' e 'inference_id'."""
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        parsed = parse_capture_line(ln)
        if parsed is None:
            continue
        iid, feats, probs = parsed
        for i, f in enumerate(feats):
            r = dict(f)
            r["fraud_probability"] = probs[i] if i < len(probs) else np.nan
            r["inference_id"] = iid
            rows.append(r)
    return pd.DataFrame(rows)


# ---- qualidade do modelo (precisa dos rótulos, que chegam tarde) -----------------------------------
def quality(scores, labels, threshold=0.5):
    from sklearn.metrics import average_precision_score
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    pred = s >= threshold
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    out = {"n": int(len(y)), "frauds": int(y.sum()), "tp": tp, "fp": fp, "fn": fn,
           "precision": tp / (tp + fp) if tp + fp else float("nan"),
           "recall": tp / (tp + fn) if tp + fn else float("nan")}
    out["pr_auc"] = float(average_precision_score(y, s)) if y.sum() else float("nan")
    return out


def best_threshold(scores, labels, amounts, fp_cost=5.0, grid=None):
    """Limiar que minimiza o custo: cada falso positivo custa `fp_cost` (revisão) e cada fraude
    não detetada custa o valor da transação."""
    s, y, a = (np.asarray(v, dtype=float) for v in (scores, labels, amounts))
    grid = np.linspace(0.02, 0.98, 49) if grid is None else grid
    best = None
    for t in grid:
        pred = s >= t
        cost = float(fp_cost * (pred & (y == 0)).sum() + a[(~pred) & (y == 1)].sum())
        if best is None or cost < best[1]:
            best = (float(t), cost)
    return best
