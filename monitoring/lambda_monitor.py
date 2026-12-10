"""Monitorização automática (AWS Lambda, Python puro: a Lambda não traz pandas/numpy).

Chamada por regras agendadas do EventBridge (infra/monitoring):
  {"task": "drift",   "endpoint": "fraud-endpoint-rt", "minutes": 60, "min_requests": 300}   de hora a hora
  {"task": "quality", "endpoint": "fraud-endpoint-rt", "threshold": 0.5, "days": 7}          uma vez por dia

drift   : PSI de cada feature (pedidos capturados na última hora vs baseline do treino) -> métricas PSIMax, ...
quality : junta previsões capturadas com os rótulos que já chegaram -> métricas Recall, Precision, PRAUC
Se não houver amostra suficiente, NÃO publica nada ("skipped"): o alarme fica quieto em vez de reagir a ruído.
As fórmulas são as mesmas de monitoring/drift.py (o teste compara as duas implementações).
"""
import base64
import bisect
import datetime as dt
import json
import math
import os
from collections import Counter

import boto3

BUCKET = os.environ.get("BUCKET", "sparkov-dt")
CAPTURE = "monitoring/capture"
BASELINE_KEY = "monitoring/baseline/psi_baseline.json"
GROUND_TRUTH = "monitoring/groundtruth"
NAMESPACE = "Fraud/Monitoring"
VARIANT = "AllTraffic"
EPS = 1e-4


# ---- PSI -------------------------------------------------------------------------------------------
def psi_from_props(expected, actual):
    e = [max(x, EPS) for x in expected]
    a = [max(x, EPS) for x in actual]
    se, sa = sum(e), sum(a)
    e, a = [x / se for x in e], [x / sa for x in a]
    return sum((ai - ei) * math.log(ai / ei) for ai, ei in zip(a, e))


def feature_psi(b, values):
    n = len(values)
    if b["type"] == "cat":
        keys = list(b["props"].keys())
        cnt = Counter(str(v) for v in values)
        known = set(keys)
        actual = [cnt[k] / n for k in keys] + [sum(c for k, c in cnt.items() if k not in known) / n]
        expected = list(b["props"].values()) + [0.0]
    else:
        edges = b["edges"]
        counts = [0] * (len(edges) + 1)
        for v in values:
            counts[bisect.bisect_right(edges, float(v))] += 1
        actual, expected = [c / n for c in counts], b["props"]
    return psi_from_props(expected, actual)


def drift_report(baseline, rows):
    out = []
    for f, b in baseline.items():
        vals = [r[f] for r in rows if r.get(f) is not None]
        if vals:
            out.append((f, feature_psi(b, vals)))
    return sorted(out, key=lambda r: -r[1])


# ---- captura ---------------------------------------------------------------------------------------
def _decode(block):
    data = block.get("data", "")
    if str(block.get("encoding", "")).upper() == "BASE64":
        data = base64.b64decode(data).decode("utf-8")
    return data


def parse_capture_line(line):
    rec = json.loads(line)
    cd = rec["captureData"]
    try:
        feats = json.loads(_decode(cd["endpointInput"]))["instances"]
        probs = json.loads(_decode(cd["endpointOutput"]))["fraud_probability"]
    except (KeyError, ValueError, TypeError):
        return None
    return rec.get("eventMetadata", {}).get("inferenceId"), feats, probs


def captured_rows(lines):
    rows = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            parsed = parse_capture_line(ln)
        except (ValueError, KeyError, TypeError):
            continue
        if parsed is None:
            continue
        iid, feats, probs = parsed
        for i, f in enumerate(feats):
            r = dict(f)
            r["fraud_probability"] = probs[i] if i < len(probs) else None
            r["inference_id"] = iid
            rows.append(r)
    return rows


def hour_prefixes(endpoint, since, now):
    t = since.replace(minute=0, second=0, microsecond=0)
    out = []
    while t <= now:
        out.append(f"{CAPTURE}/{endpoint}/{VARIANT}/{t:%Y/%m/%d/%H}/")
        t += dt.timedelta(hours=1)
    return out


def list_keys(s3, prefix):
    kw = {"Bucket": BUCKET, "Prefix": prefix}
    while True:
        r = s3.list_objects_v2(**kw)
        for o in r.get("Contents", []):
            yield o
        if not r.get("IsTruncated"):
            return
        kw["ContinuationToken"] = r["NextContinuationToken"]


def read_capture(s3, endpoint, since, now):
    lines = []
    for p in hour_prefixes(endpoint, since, now):
        for o in list_keys(s3, p):
            if o["LastModified"] >= since:
                lines += s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read().decode("utf-8").splitlines()
    return captured_rows(lines)


# ---- qualidade -------------------------------------------------------------------------------------
def average_precision(scores, labels):
    pos = sum(labels)
    if not pos:
        return float("nan")
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    tp = fp = 0
    ap = prev_recall = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            tp, fp = (tp + 1, fp) if pairs[j][1] else (tp, fp + 1)
            j += 1
        recall, precision = tp / pos, tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall, i = recall, j
    return ap


def quality(scores, labels, threshold):
    pred = [s >= threshold for s in scores]
    tp = sum(1 for p, y in zip(pred, labels) if p and y)
    fp = sum(1 for p, y in zip(pred, labels) if p and not y)
    fn = sum(1 for p, y in zip(pred, labels) if not p and y)
    return {"n": len(labels), "frauds": int(sum(labels)), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "pr_auc": average_precision(scores, labels)}


# ---- tarefas ---------------------------------------------------------------------------------------
def put_metrics(cw, metrics, endpoint):
    data = [{"MetricName": k, "Value": float(v), "Unit": "None",
             "Dimensions": [{"Name": "EndpointName", "Value": endpoint}]}
            for k, v in metrics.items() if v == v]
    if data:
        cw.put_metric_data(Namespace=NAMESPACE, MetricData=data)


def run_drift(s3, cw, endpoint, minutes=60, min_requests=300, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    since = now - dt.timedelta(minutes=minutes)
    rows = read_capture(s3, endpoint, since, now)
    if len(rows) < min_requests:
        return {"status": "skipped", "reason": f"{len(rows)} pedidos < mínimo {min_requests}", "n": len(rows)}
    base = json.loads(s3.get_object(Bucket=BUCKET, Key=BASELINE_KEY)["Body"].read())["baseline"]
    rep = drift_report(base, rows)
    vals = [v for _, v in rep]
    m = {"PSIMax": max(vals), "PSIMean": sum(vals) / len(vals),
         "FeaturesDrifted": sum(v > 0.25 for v in vals), "RequestsAnalyzed": len(rows)}
    put_metrics(cw, m, endpoint)
    return {"status": "published", "metrics": m, "top": rep[:5]}


def run_quality(s3, cw, endpoint, threshold=0.5, days=7, min_labeled=200, min_frauds=10, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    labels = {}
    for o in list_keys(s3, GROUND_TRUTH + "/"):
        labels.update(json.loads(s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read())["labels"])
    rows = read_capture(s3, endpoint, now - dt.timedelta(days=days), now)
    seen, scores, ys = set(), [], []
    for r in rows:
        iid = r["inference_id"]
        if iid in labels and iid not in seen and r["fraud_probability"] is not None:
            seen.add(iid)
            scores.append(float(r["fraud_probability"]))
            ys.append(int(labels[iid]))
    if len(ys) < min_labeled or sum(ys) < min_frauds:
        return {"status": "skipped", "reason": f"{len(ys)} previsões com rótulo, {sum(ys)} fraudes "
                f"(mínimo {min_labeled} e {min_frauds})"}
    q = quality(scores, ys, threshold)
    put_metrics(cw, {"Recall": q["recall"], "Precision": q["precision"], "PRAUC": q["pr_auc"]}, endpoint)
    return {"status": "published", "quality": q}


def handler(event, context=None):
    s3, cw = boto3.client("s3"), boto3.client("cloudwatch")
    task, endpoint = event.get("task", "drift"), event.get("endpoint", "fraud-endpoint-rt")
    if task == "drift":
        res = run_drift(s3, cw, endpoint, int(event.get("minutes", 60)), int(event.get("min_requests", 300)))
    elif task == "quality":
        res = run_quality(s3, cw, endpoint, float(event.get("threshold", 0.5)), int(event.get("days", 7)),
                          int(event.get("min_labeled", 200)), int(event.get("min_frauds", 10)))
    else:
        raise ValueError(f"tarefa desconhecida: {task}")
    print(json.dumps({"task": task, "endpoint": endpoint, **res}, default=str))
    return res
