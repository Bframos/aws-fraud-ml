"""Lambda da Fase 4: Kinesis -> features (Feature Store) -> endpoint -> DynamoDB.

Por transação:
  1. se a transação já foi processada (trans_num na DynamoDB), salta (Kinesis entrega "pelo menos uma vez");
  2. lê o estado do cartão no online store e calcula as features com card_features (o mesmo código do treino);
  3. chama o endpoint e decide (probabilidade >= THRESHOLD);
  4. atualiza o estado do cartão no Feature Store e grava a decisão na DynamoDB.
Se uma transação falhar, devolve-a e as seguintes do lote (para manter a ordem por cartão).
"""
import base64
import json
import os
import time
from decimal import Decimal

import boto3

from card_features import full_features, state_from_record, to_epoch, parse_time, to_record, update_state

GROUP = os.environ["FEATURE_GROUP"]
ENDPOINT = os.environ["ENDPOINT_NAME"]
THRESHOLD = float(os.environ.get("THRESHOLD", "0.5"))
AMT_MEDIAN = float(os.environ["AMT_MEDIAN"])

fs = boto3.client("sagemaker-featurestore-runtime")
smr = boto3.client("sagemaker-runtime")
table = boto3.resource("dynamodb").Table(os.environ["TABLE"])


def process(tx):
    if "Item" in table.get_item(Key={"trans_num": tx["trans_num"]}):
        return  # já processada
    ts = to_epoch(parse_time(tx["trans_date_trans_time"]))
    cc = str(tx["cc_num"])

    rec = fs.get_record(FeatureGroupName=GROUP, RecordIdentifierValueAsString=cc).get("Record", [])
    state = state_from_record(rec)
    feats = full_features(tx, state, AMT_MEDIAN)

    t0 = time.time()
    resp = smr.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                               Accept="application/json", Body=json.dumps({"instances": [feats]}))
    prob = json.loads(resp["Body"].read())["fraud_probability"][0]
    model_ms = (time.time() - t0) * 1000

    fs.put_record(FeatureGroupName=GROUP, Record=[
        {"FeatureName": k, "ValueAsString": str(v)}
        for k, v in to_record(cc, update_state(state, ts, feats["amt"]), ts).items()])

    table.put_item(Item={
        "trans_num": tx["trans_num"], "cc_num": cc, "trans_time": tx["trans_date_trans_time"],
        "amt": Decimal(str(feats["amt"])), "fraud_probability": Decimal(str(round(prob, 6))),
        "decision": "FRAUD" if prob >= THRESHOLD else "OK",
        "label": int(tx["is_fraud"]) if "is_fraud" in tx else None,  # só para avaliar depois; o modelo não o vê
        "new_card": state["last_ts"] is None, "model_ms": Decimal(str(round(model_ms, 1))),
        "features": json.dumps(feats)})


def handler(event, context):
    failures = []
    for i, r in enumerate(event["Records"]):
        try:
            process(json.loads(base64.b64decode(r["kinesis"]["data"])))
        except Exception as e:  # noqa: BLE001
            print("erro na transação", r["kinesis"]["sequenceNumber"], repr(e))
            failures = [x["kinesis"]["sequenceNumber"] for x in event["Records"][i:]]
            break
    return {"batchItemFailures": [{"itemIdentifier": s} for s in failures]}
