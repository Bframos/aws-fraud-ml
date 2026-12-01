"""Compara endpoints (serverless vs real-time): latência, débito, erros e custo.

    python benchmark_endpoints.py                                  # fraud-endpoint e fraud-endpoint-rt
    python benchmark_endpoints.py --rt-price-hour 0.13 --sls-price-gb-s 0.00004   # com custo (preços da tua região!)

Nota: a latência é medida no cliente (CloudShell -> endpoint), por isso inclui a rede.
Para medir o ARRANQUE A FRIO do serverless, deixa-o parado uns 15-20 min antes de correr: o 1.º pedido é o frio.
"""
import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CATEGORIES = ["grocery_pos", "gas_transport", "home", "shopping_pos", "kids_pets", "shopping_net", "entertainment",
              "food_dining", "personal_care", "health_fitness", "misc_pos", "misc_net", "grocery_net", "travel"]
STATES = ["NY", "TX", "CA", "PA", "FL", "OH", "IL", "MI", "MO", "VA"]


def make_payload(rng):
    amt = float(np.round(rng.gamma(2, 40), 2))
    prev = float(np.round(rng.uniform(20, 120), 2))
    n24 = int(rng.integers(0, 6))
    return {"instances": [{
        "amt": amt, "log_amt": float(np.log1p(amt)), "category": str(rng.choice(CATEGORIES)),
        "gender": str(rng.choice(["F", "M"])), "state": str(rng.choice(STATES)),
        "city_pop": int(rng.integers(100, 2_000_000)), "age": float(rng.integers(18, 85)),
        "hour": int(rng.integers(0, 24)), "dow": int(rng.integers(0, 7)), "is_night": int(rng.random() < 0.25),
        "dist_km": float(rng.uniform(1, 150)), "secs_since_last": float(rng.integers(60, 200000)),
        "amt_prev_mean": prev, "amt_ratio": amt / prev,
        "n_1h": int(rng.integers(0, 3)), "sum_1h": float(rng.uniform(0, 200)),
        "n_24h": n24, "sum_24h": float(n24 * rng.uniform(20, 100)),
        "n_7d": n24 * 4, "sum_7d": float(n24 * 4 * rng.uniform(20, 100))}]}


def pct(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


def invoke(rt, name, payload):
    t0 = time.perf_counter()
    rt.invoke_endpoint(EndpointName=name, ContentType="application/json", Accept="application/json",
                       Body=json.dumps(payload))["Body"].read()
    return (time.perf_counter() - t0) * 1000


def sequential(rt, name, n, rng):
    lat, errs = [], 0
    for _ in range(n):
        try:
            lat.append(invoke(rt, name, make_payload(rng)))
        except Exception:  # noqa: BLE001
            errs += 1
    return lat, errs


def concurrent(rt, name, threads, seconds, seed):
    lat, errs, lock, stop = [], {}, threading.Lock(), time.time() + seconds

    def worker(i):
        rng = np.random.default_rng(seed + i)
        while time.time() < stop:
            try:
                ms = invoke(rt, name, make_payload(rng))
                with lock:
                    lat.append(ms)
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)
                with lock:
                    errs[code] = errs.get(code, 0) + 1

    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(worker, range(threads)))
    return lat, errs, time.time() - t0


def benchmark(rt, name, n, threads, seconds):
    rng = np.random.default_rng(0)
    first = None
    for _ in range(3):                                     # 1.º pedido (frio, se estava parado); repete se falhar
        try:
            first = invoke(rt, name, make_payload(rng))
            break
        except Exception:  # noqa: BLE001
            time.sleep(2)
    for _ in range(10):                                    # aquecimento (erros ignorados)
        try:
            invoke(rt, name, make_payload(rng))
        except Exception:  # noqa: BLE001
            pass
    seq, seq_err = sequential(rt, name, n, rng)
    con, con_err, dur = concurrent(rt, name, threads, seconds, 100)
    return {"endpoint": name, "first_request_ms": first,
            "seq": {"n": len(seq), "errors": seq_err, "mean_ms": statistics.fmean(seq) if seq else None,
                    "p50_ms": pct(seq, 50), "p95_ms": pct(seq, 95), "p99_ms": pct(seq, 99)},
            "conc": {"threads": threads, "seconds": round(dur, 1), "ok": len(con), "errors": con_err,
                     "req_per_s": len(con) / dur, "mean_ms": statistics.fmean(con) if con else None,
                     "p95_ms": pct(con, 95)}}


def costs(results, rt_price_hour, sls_price_gb_s, sls_mem_gb):
    """Custo do serverless por 1000 pedidos e ponto de equilíbrio com o real-time (pedidos/hora)."""
    out = {}
    sls = next((r for r in results if "rt" not in r["endpoint"]), None)
    if sls and sls_price_gb_s and sls["seq"]["mean_ms"]:
        per_1000 = 1000 * (sls["seq"]["mean_ms"] / 1000) * sls_mem_gb * sls_price_gb_s
        out["serverless_per_1000_usd"] = per_1000
        if rt_price_hour:
            out["break_even_req_per_hour"] = rt_price_hour / (per_1000 / 1000)
    if rt_price_hour:
        out["realtime_per_hour_usd"] = rt_price_hour
        out["realtime_per_day_usd"] = rt_price_hour * 24
        rt = next((r for r in results if "rt" in r["endpoint"]), None)
        if rt:
            out["realtime_per_1000_at_full_load_usd"] = rt_price_hour / (rt["conc"]["req_per_s"] * 3600) * 1000
    return out


def report(results, cost):
    print(f"\n{'endpoint':<20}{'1.º pedido':>12}{'média':>9}{'p50':>8}{'p95':>8}{'p99':>8}{'req/s':>9}{'erros':>8}")
    for r in results:
        s, c = r["seq"], r["conc"]
        print(f"{r['endpoint']:<20}{(r['first_request_ms'] if r['first_request_ms'] is not None else float('nan')):>10.0f}ms{s['mean_ms']:>7.0f}ms{s['p50_ms']:>6.0f}ms"
              f"{s['p95_ms']:>6.0f}ms{s['p99_ms']:>6.0f}ms{c['req_per_s']:>9.1f}{sum(c['errors'].values()) + s['errors']:>8}")
    for r in results:
        if r["conc"]["errors"]:
            print(f"  erros em {r['endpoint']} (concorrência):", r["conc"]["errors"])
    if cost:
        print("\nCUSTO:")
        for k, v in cost.items():
            print(f"  {k}: {v:,.4f}" if v < 1000 else f"  {k}: {v:,.0f}")
    else:
        print("\n(sem custo: passa --rt-price-hour e --sls-price-gb-s com os preços da tua região)")


def main():
    import boto3
    from botocore.config import Config
    p = argparse.ArgumentParser()
    p.add_argument("--endpoints", nargs="+", default=["fraud-endpoint", "fraud-endpoint-rt"])
    p.add_argument("--n", type=int, default=200, help="pedidos em sequência")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seconds", type=int, default=30, help="duração do teste de concorrência")
    p.add_argument("--rt-price-hour", type=float, default=None, help="USD/hora da instância real-time")
    p.add_argument("--sls-price-gb-s", type=float, default=None, help="USD por GB-segundo do serverless")
    p.add_argument("--sls-memory-gb", type=float, default=2.0)
    p.add_argument("--out", default="benchmark_results.json")
    a = p.parse_args()

    rt = boto3.client("sagemaker-runtime", config=Config(retries={"max_attempts": 1},
                                                         max_pool_connections=a.threads * 2))
    results = []
    for name in a.endpoints:
        print("a medir", name, "...", flush=True)
        results.append(benchmark(rt, name, a.n, a.threads, a.seconds))
    cost = costs(results, a.rt_price_hour, a.sls_price_gb_s, a.sls_memory_gb)
    report(results, cost)
    json.dump({"results": results, "cost": cost}, open(a.out, "w"), indent=2)
    print("guardado em", a.out)


if __name__ == "__main__":
    main()
