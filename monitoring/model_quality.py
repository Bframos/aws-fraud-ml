"""Qualidade do modelo em produção: junta as previsões capturadas com os rótulos que chegaram depois.

    python monitoring/model_quality.py --endpoint fraud-endpoint-rt --threshold 0.5
Publica Fraud/Monitoring: Recall, Precision, PRAUC (quando há rótulos para as previsões).
"""
import argparse

from common import BUCKET, CAPTURE, GROUND_TRUTH, get_json, list_keys, put_metrics, read_lines
from drift import captured_frame, quality


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="fraud-endpoint-rt")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-publish", action="store_true")
    a = p.parse_args()

    labels = {}
    for k in list_keys(BUCKET, GROUND_TRUTH + "/"):
        labels.update(get_json(BUCKET, k)["labels"])
    lines = [ln for k in list_keys(BUCKET, f"{CAPTURE}/{a.endpoint}/") for ln in read_lines(BUCKET, k)]
    df = captured_frame(lines)
    if df.empty or not labels:
        raise SystemExit(f"sem dados: {len(df)} pedidos capturados, {len(labels)} rótulos")
    df["label"] = df["inference_id"].map(labels)
    df = df.dropna(subset=["label"]).drop_duplicates("inference_id")
    q = quality(df["fraud_probability"], df["label"], a.threshold)
    print(f"{q['n']} previsões com rótulo, {q['frauds']} fraudes | limiar {a.threshold}")
    print(f"TP={q['tp']} FP={q['fp']} FN={q['fn']}  precision={q['precision']:.3f}  "
          f"recall={q['recall']:.3f}  PR-AUC={q['pr_auc']:.3f}")
    if not a.no_publish:
        put_metrics({"Recall": q["recall"], "Precision": q["precision"], "PRAUC": q["pr_auc"]}, a.endpoint)
        print("métricas publicadas no CloudWatch")


if __name__ == "__main__":
    main()
