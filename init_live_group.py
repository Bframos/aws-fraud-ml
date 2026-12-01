"""Cria o grupo `fraud-card-features-live` (só online) para a simulação e inicializa-o com o estado
dos cartões num instante de corte, para o Lambda NÃO ver transações do futuro.

    python init_live_group.py --bucket sparkov-dt            # corte por omissão = 7 dias antes do fim dos dados
    python init_live_group.py --bucket sparkov-dt --reset    # apaga e recria (para repetir a simulação)
    python init_live_group.py --destroy
"""
import argparse
import json
import sys
import os
import time

import boto3
import sagemaker
from sagemaker.feature_store.feature_group import FeatureGroup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from ingest_features import load_events, snapshot, to_feature_store_dtypes  # noqa: E402
from run_jobs import get_role  # noqa: E402

LIVE = "fraud-card-features-live"


def delete_group(sess):
    fg = FeatureGroup(name=LIVE, sagemaker_session=sess)
    try:
        fg.delete()
    except Exception as e:  # noqa: BLE001
        print("sem grupo para apagar:", str(e)[:80])
        return
    for _ in range(60):
        try:
            fg.describe()
            time.sleep(5)
        except Exception:  # noqa: BLE001
            print("grupo apagado")
            return


def put_all(df, workers=8):
    from botocore.config import Config
    from concurrent.futures import ThreadPoolExecutor
    rt = boto3.client("sagemaker-featurestore-runtime", config=Config(
        retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=workers * 2))
    rows, done, t0 = df.to_dict("records"), [0], time.time()

    def put(r):
        rt.put_record(FeatureGroupName=LIVE, Record=[{"FeatureName": k, "ValueAsString": str(v)}
                                                     for k, v in r.items()])
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  {done[0]}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(put, rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--features-prefix", default="processed/phase2")
    p.add_argument("--cutoff-ts", type=int, default=None, help="epoch (s); omissão = fim dos dados - 7 dias")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--destroy", action="store_true")
    a = p.parse_args()
    sess = sagemaker.Session()
    if a.destroy or a.reset:
        delete_group(sess)
        if a.destroy:
            return

    cfg = json.loads(boto3.client("s3").get_object(Bucket=a.bucket, Key="feature-store/config.json")["Body"].read())
    cutoff = a.cutoff_ts or cfg["last_event_ts"] - 7 * 86400
    snap = to_feature_store_dtypes(snapshot(load_events(a.bucket, a.features_prefix), cutoff))
    print(f"estado em {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(cutoff))} UTC: {len(snap)} cartões")

    fg = FeatureGroup(name=LIVE, sagemaker_session=sess)
    try:
        fg.describe()
        print("grupo já existe (usa --reset para recomeçar do corte)")
    except Exception:  # noqa: BLE001
        fg.load_feature_definitions(data_frame=snap)
        fg.create(s3_uri=False, record_identifier_name="cc_num", event_time_feature_name="event_time",
                  role_arn=get_role(), enable_online_store=True, description="Estado vivo para a simulação")
        while fg.describe()["FeatureGroupStatus"] == "Creating":
            time.sleep(5)
    put_all(snap)
    json.dump({"cutoff_ts": cutoff}, open("/tmp/live_cutoff.json", "w"))
    boto3.client("s3").put_object(Bucket=a.bucket, Key="feature-store/live_cutoff.json",
                                  Body=json.dumps({"cutoff_ts": cutoff}).encode())
    print("grupo", LIVE, "pronto; corte guardado em s3://%s/feature-store/live_cutoff.json" % a.bucket)


if __name__ == "__main__":
    main()
