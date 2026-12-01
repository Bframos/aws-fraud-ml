"""Cria (ou apaga) o Kinesis + DynamoDB + Lambda da Fase 4.

    python deploy_stream.py --bucket sparkov-dt              # cria tudo
    python deploy_stream.py --destroy                        # apaga tudo (o Kinesis cobra por hora!)
"""
import argparse
import io
import json
import os
import time
import zipfile

import boto3

HERE = os.path.dirname(os.path.abspath(__file__))
STREAM, TABLE, ROLE, FUNC = "fraud-transactions", "fraud-decisions", "fraud-stream-lambda-role", "fraud-scoring"
LIVE_GROUP, ENDPOINT = "fraud-card-features-live", "fraud-endpoint"


def build_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(HERE, "lambda_handler.py"), "lambda_handler.py")
        z.write(os.path.join(HERE, "src", "card_features.py"), "card_features.py")
    return buf.getvalue()


def create(a):
    sess = boto3.session.Session()
    region = sess.region_name
    iam, kin, ddb, lam = (sess.client(s) for s in ("iam", "kinesis", "dynamodb", "lambda"))
    acct = sess.client("sts").get_caller_identity()["Account"]
    cfg = json.loads(sess.client("s3").get_object(Bucket=a.bucket, Key="feature-store/config.json")["Body"].read())

    # DynamoDB (decisões)
    try:
        ddb.create_table(TableName=TABLE, BillingMode="PAY_PER_REQUEST",
                         AttributeDefinitions=[{"AttributeName": "trans_num", "AttributeType": "S"}],
                         KeySchema=[{"AttributeName": "trans_num", "KeyType": "HASH"}])
        ddb.get_waiter("table_exists").wait(TableName=TABLE)
        print("DynamoDB:", TABLE)
    except ddb.exceptions.ResourceInUseException:
        print("DynamoDB já existe")

    # Kinesis
    try:
        kin.create_stream(StreamName=STREAM, ShardCount=1)
        kin.get_waiter("stream_exists").wait(StreamName=STREAM)
        print("Kinesis:", STREAM, "(1 shard)")
    except kin.exceptions.ResourceInUseException:
        print("Kinesis já existe")
    stream_arn = kin.describe_stream_summary(StreamName=STREAM)["StreamDescriptionSummary"]["StreamARN"]

    # IAM
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "sts:AssumeRole",
             "Principal": {"Service": "lambda.amazonaws.com"}}]}
    try:
        iam.create_role(RoleName=ROLE, AssumeRolePolicyDocument=json.dumps(trust))
        print("papel:", ROLE)
    except iam.exceptions.EntityAlreadyExistsException:
        pass
    iam.attach_role_policy(RoleName=ROLE, PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaKinesisExecutionRole")
    iam.put_role_policy(RoleName=ROLE, PolicyName="fraud-scoring", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": "sagemaker:InvokeEndpoint",
             "Resource": f"arn:aws:sagemaker:{region}:{acct}:endpoint/{ENDPOINT}"},
            {"Effect": "Allow", "Action": ["sagemaker:GetRecord", "sagemaker:PutRecord"],
             "Resource": f"arn:aws:sagemaker:{region}:{acct}:feature-group/{LIVE_GROUP}"},
            {"Effect": "Allow", "Action": ["dynamodb:GetItem", "dynamodb:PutItem"],
             "Resource": f"arn:aws:dynamodb:{region}:{acct}:table/{TABLE}"}]}))
    role_arn = f"arn:aws:iam::{acct}:role/{ROLE}"

    # Lambda
    env = {"FEATURE_GROUP": LIVE_GROUP, "ENDPOINT_NAME": ENDPOINT, "TABLE": TABLE,
           "THRESHOLD": str(a.threshold), "AMT_MEDIAN": str(cfg["amt_median"])}
    code = build_zip()
    for i in range(12):  # o papel novo demora uns segundos a propagar
        try:
            lam.create_function(FunctionName=FUNC, Runtime="python3.12", Role=role_arn, Handler="lambda_handler.handler",
                                Code={"ZipFile": code}, Timeout=60, MemorySize=256, Environment={"Variables": env})
            break
        except lam.exceptions.ResourceConflictException:
            lam.update_function_code(FunctionName=FUNC, ZipFile=code)
            lam.get_waiter("function_updated_v2").wait(FunctionName=FUNC)
            lam.update_function_configuration(FunctionName=FUNC, Environment={"Variables": env})
            break
        except lam.exceptions.InvalidParameterValueException as e:
            if "cannot be assumed" not in str(e) or i == 11:
                raise
            time.sleep(5)
    lam.get_waiter("function_active_v2").wait(FunctionName=FUNC)
    lam.get_waiter("function_updated_v2").wait(FunctionName=FUNC)
    print("Lambda:", FUNC)

    if not lam.list_event_source_mappings(FunctionName=FUNC, EventSourceArn=stream_arn)["EventSourceMappings"]:
        lam.create_event_source_mapping(
            EventSourceArn=stream_arn, FunctionName=FUNC, StartingPosition="LATEST", BatchSize=25,
            MaximumBatchingWindowInSeconds=1, ParallelizationFactor=2, MaximumRetryAttempts=5,
            FunctionResponseTypes=["ReportBatchItemFailures"])
        print("Kinesis -> Lambda ligado")
    print("pronto. Envia transações com: python replay_transactions.py --bucket", a.bucket)


def destroy():
    sess = boto3.session.Session()
    iam, kin, ddb, lam = (sess.client(s) for s in ("iam", "kinesis", "dynamodb", "lambda"))

    def safe(fn, **kw):
        try:
            fn(**kw)
        except Exception as e:  # noqa: BLE001
            print("  (ignorado)", type(e).__name__)
    try:
        for m in lam.list_event_source_mappings(FunctionName=FUNC)["EventSourceMappings"]:
            safe(lam.delete_event_source_mapping, UUID=m["UUID"])
    except Exception as e:  # noqa: BLE001
        print("  (sem mapeamentos)", type(e).__name__)
    safe(lam.delete_function, FunctionName=FUNC)
    safe(kin.delete_stream, StreamName=STREAM, EnforceConsumerDeletion=True)
    safe(ddb.delete_table, TableName=TABLE)
    safe(iam.delete_role_policy, RoleName=ROLE, PolicyName="fraud-scoring")
    safe(iam.detach_role_policy, RoleName=ROLE, PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaKinesisExecutionRole")
    safe(iam.delete_role, RoleName=ROLE)
    print("apagados: Lambda, Kinesis, DynamoDB e papel")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bucket")
    p.add_argument("--threshold", type=float, default=0.5, help="probabilidade a partir da qual é fraude")
    p.add_argument("--destroy", action="store_true")
    a = p.parse_args()
    if a.destroy:
        destroy()
    elif not a.bucket:
        p.error("--bucket é obrigatório")
    else:
        create(a)
