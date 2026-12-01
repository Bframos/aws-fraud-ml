"""Benchmark contra um cliente falso: valida pedidos, estatísticas, erros e custos."""
import io, json, os, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import benchmark_endpoints as bm

class Err(Exception):
    response = {"Error": {"Code": "ThrottlingException"}}

class FakeRT:
    def __init__(self): self.calls = []
    def invoke_endpoint(self, EndpointName, ContentType, Accept, Body):
        body = json.loads(Body); assert len(body["instances"][0]) == 20      # as 20 features
        self.calls.append(EndpointName)
        time.sleep(0.002 if "rt" in EndpointName else 0.004)
        if "rt" not in EndpointName and random.random() < 0.05: raise Err()  # serverless às vezes limita
        return {"Body": io.BytesIO(b'{"fraud_probability":[0.1]}')}

rt = FakeRT()
res = [bm.benchmark(rt, n, 40, 4, 1) for n in ("fraud-endpoint", "fraud-endpoint-rt")]
cost = bm.costs(res, rt_price_hour=0.12, sls_price_gb_s=0.00004, sls_mem_gb=2.0)
bm.report(res, cost)
assert all(r["seq"]["n"] >= 30 and r["conc"]["ok"] > 10 for r in res)
assert res[1]["seq"]["mean_ms"] < res[0]["seq"]["mean_ms"]
assert cost["break_even_req_per_hour"] > 0 and "serverless_per_1000_usd" in cost
print("OK: benchmark")
