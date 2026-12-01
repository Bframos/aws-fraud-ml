"""Reenvia transações reais (fraudTest.csv) para o Kinesis, por ordem de tempo, DEPOIS do corte do grupo live.

    python replay_transactions.py --bucket sparkov-dt --limit 3000
"""
import argparse
import json
import os
import sys
import time

import boto3
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from card_features import parse_time, to_epoch  # noqa: E402

FIELDS = ["trans_num", "cc_num", "trans_date_trans_time", "amt", "category", "gender", "state", "city_pop",
          "lat", "long", "merch_lat", "merch_long", "dob", "is_fraud"]


def build_events(df, cutoff_ts, limit):
    df = df.copy()
    df["ts"] = df.trans_date_trans_time.map(lambda s: to_epoch(parse_time(str(s))))
    df = df[df.ts > cutoff_ts].sort_values(["ts"], kind="stable").head(limit)
    return [{k: (str(r[k]) if k in ("cc_num", "trans_date_trans_time") else (r[k].item() if hasattr(r[k], "item") else r[k]))
             for k in FIELDS} for r in df.to_dict("records")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--stream", default="fraud-transactions")
    a = p.parse_args()
    s3 = boto3.client("s3")
    cutoff = json.loads(s3.get_object(Bucket=a.bucket, Key="feature-store/live_cutoff.json")["Body"].read())["cutoff_ts"]
    s3.download_file(a.bucket, "raw/sparkov/fraudTest.csv", "/tmp/fraudTest.csv")
    events = build_events(pd.read_csv("/tmp/fraudTest.csv", usecols=FIELDS), cutoff, a.limit)
    print(f"{len(events)} transações depois de {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(cutoff))} UTC; a enviar...")
    kin, seq, t0 = boto3.client("kinesis"), None, time.time()
    for i, ev in enumerate(events, 1):
        kw = dict(StreamName=a.stream, Data=json.dumps(ev).encode(), PartitionKey=ev["cc_num"])
        if seq:
            kw["SequenceNumberForOrdering"] = seq
        seq = kin.put_record(**kw)["SequenceNumber"]
        if i % 500 == 0:
            print(f"  {i}/{len(events)} ({time.time() - t0:.0f}s)", flush=True)
    print("enviadas. Vê o resultado com: python check_skew.py --bucket", a.bucket)


if __name__ == "__main__":
    main()
