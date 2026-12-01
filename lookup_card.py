"""Simula o que o Lambda fará: vai ao online store buscar o estado do cartão e calcula as features.

    python lookup_card.py --bucket sparkov-dt --cc-num 4613314721966 --amt 120.5
    python lookup_card.py --bucket sparkov-dt --cc-num 1 --amt 50      # cartão novo -> valores de "sem histórico"
"""
import argparse
import os
import sys
import json
import time

import boto3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from card_features import history_features, state_from_record

p = argparse.ArgumentParser()
p.add_argument("--bucket", required=True)
p.add_argument("--cc-num", required=True)
p.add_argument("--amt", type=float, required=True)
p.add_argument("--ts", type=float, default=None, help="epoch (s) da transação; omissão = agora")
a = p.parse_args()

cfg = json.loads(boto3.client("s3").get_object(Bucket=a.bucket, Key="feature-store/config.json")["Body"].read())
rt = boto3.client("sagemaker-featurestore-runtime")
t0 = time.time()
resp = rt.get_record(FeatureGroupName=cfg["feature_group"], RecordIdentifierValueAsString=str(a.cc_num))
ms = (time.time() - t0) * 1000
record = resp.get("Record", [])
print(f"get_record: {ms:.0f} ms | {'cartão encontrado' if record else 'cartão NOVO (sem registo)'}")
ts = a.ts if a.ts is not None else time.time()
print(json.dumps(history_features(state_from_record(record), ts, a.amt, cfg["amt_median"]), indent=2))
