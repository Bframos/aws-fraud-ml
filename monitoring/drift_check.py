"""Deteta deriva de dados (PSI) nos pedidos capturados do endpoint e publica métricas no CloudWatch.

    python monitoring/drift_check.py --endpoint fraud-endpoint-rt --minutes 30
Publica Fraud/Monitoring: PSIMax, PSIMean, FeaturesDrifted (PSI>0.25), RequestsAnalyzed.
Código de saída 1 se PSIMax > --threshold (útil em automatização).
"""
import argparse
import datetime as dt
import sys

from common import BASELINE, BUCKET, CAPTURE, get_json, put_metrics, read_lines, s3
from drift import captured_frame, drift_report, verdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="fraud-endpoint-rt")
    p.add_argument("--minutes", type=int, default=60, help="só ficheiros capturados nos últimos N minutos")
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--no-publish", action="store_true")
    a = p.parse_args()

    base = get_json(BUCKET, f"{BASELINE}/psi_baseline.json")
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=a.minutes)
    c = s3()
    keys = [o["Key"] for pg in c.get_paginator("list_objects_v2").paginate(
        Bucket=BUCKET, Prefix=f"{CAPTURE}/{a.endpoint}/") for o in pg.get("Contents", [])
        if o["LastModified"] >= since]
    lines = [ln for k in keys for ln in read_lines(BUCKET, k)]
    df = captured_frame(lines)
    if df.empty:
        raise SystemExit(f"sem pedidos capturados nos últimos {a.minutes} min (ficheiros: {len(keys)})")
    rep = drift_report(base["baseline"], df)
    print(f"{len(df)} pedidos analisados ({len(keys)} ficheiros)\n")
    print(f"{'feature':<18}{'PSI':>8}  deriva")
    for f, v in rep:
        print(f"{f:<18}{v:8.3f}  {verdict(v)}")
    vals = [v for _, v in rep]
    m = {"PSIMax": max(vals), "PSIMean": sum(vals) / len(vals),
         "FeaturesDrifted": sum(v > 0.25 for v in vals), "RequestsAnalyzed": len(df)}
    print("\n", {k: round(v, 3) for k, v in m.items()})
    if not a.no_publish:
        put_metrics(m, a.endpoint)
        print("métricas publicadas no CloudWatch (namespace Fraud/Monitoring)")
    sys.exit(1 if m["PSIMax"] > a.threshold else 0)


if __name__ == "__main__":
    main()
