"""Envia tráfego sintético ao endpoint durante N segundos, para o canary ter métricas a vigiar.

    python send_traffic.py --endpoint fraud-endpoint-rt --seconds 900 --rps 4
"""
import argparse
import time

import boto3
import numpy as np

from benchmark_endpoints import invoke, make_payload, pct


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="fraud-endpoint-rt")
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--rps", type=float, default=4.0, help="pedidos por segundo (sequenciais)")
    a = p.parse_args()
    rt, rng = boto3.client("sagemaker-runtime"), np.random.default_rng(0)
    lat, errs, t0, k = [], 0, time.time(), 0
    while time.time() - t0 < a.seconds:
        try:
            lat.append(invoke(rt, a.endpoint, make_payload(rng)))
        except Exception as e:  # noqa: BLE001
            errs += 1
            print("erro:", type(e).__name__, str(e)[:100])
        k += 1
        if k % 50 == 0:
            print(f"{time.time() - t0:5.0f}s  pedidos={k} erros={errs} p50={pct(lat[-50:], 50):.0f}ms p95={pct(lat[-50:], 95):.0f}ms",
                  flush=True)
        time.sleep(max(0.0, t0 + k / a.rps - time.time()))
    print(f"fim: {k} pedidos, {errs} erros, p95={pct(lat, 95):.0f} ms")


if __name__ == "__main__":
    main()
