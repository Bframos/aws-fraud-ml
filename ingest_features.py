"""Cria o Feature Group (online + offline) e carrega o estado dos cartões.

    pip install "sagemaker>=2.230,<3" pandas pyarrow
    export SAGEMAKER_ROLE_ARN=arn:aws:iam::<conta>:role/<papel>
    export AWS_DEFAULT_REGION=eu-west-3
    python ingest_features.py --bucket sparkov-dt

Lê as features já processadas (processed/phase2/{train,val,test}), reconstrói o estado de cada cartão
em vários instantes (um "snapshot" por semana, últimas --weeks semanas) e escreve-os no Feature Store:
  - offline store (S3): fica o histórico de snapshots, para consultas point-in-time;
  - online store: fica sempre o snapshot mais recente de cada cartão.
"""
import argparse
import sys
import glob
import json
import os
import tempfile
import time

import boto3
import pandas as pd
import sagemaker
from sagemaker.feature_store.feature_group import FeatureGroup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from card_features import HORIZON, to_record
from run_jobs import get_role

GROUP = "fraud-card-features"


def load_events(bucket, prefix):
    """Descarrega o Parquet processado e devolve cc_num, ts (epoch s), amt."""
    s3 = boto3.client("s3")
    tmp = tempfile.mkdtemp()
    parts = []
    for name in ("train", "val", "test"):
        key = f"{prefix}/{name}/data.parquet"
        dest = os.path.join(tmp, f"{name}.parquet")
        s3.download_file(bucket, key, dest)
        parts.append(pd.read_parquet(dest, columns=["cc_num", "trans_date_trans_time", "amt"]))
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = df.trans_date_trans_time.map(lambda x: int(x.timestamp()))
    return df.sort_values(["cc_num", "ts"], kind="stable")[["cc_num", "ts", "amt"]]


def snapshot(df, cutoff):
    """Estado de cada cartão com as transações até `cutoff` (inclusive)."""
    sub = df[df.ts <= cutoff]
    agg = sub.groupby("cc_num").agg(last_ts=("ts", "max"), n_total=("ts", "size"),
                                    sum_total=("amt", "sum"))
    recent = sub[sub.ts >= cutoff - HORIZON]
    rec = {cc: [[int(t), float(x)] for t, x in zip(g.ts, g.amt)] for cc, g in recent.groupby("cc_num")}
    rows = []
    for cc, r in agg.iterrows():
        state = {"last_ts": r.last_ts, "n_total": r.n_total, "sum_total": r.sum_total,
                 "recent": rec.get(cc, [])}
        rows.append(to_record(cc, state, cutoff))
    return pd.DataFrame(rows)


def to_feature_store_dtypes(df):
    df = df.copy()
    for c in ("cc_num", "recent_tx"):
        df[c] = df[c].astype("string")
    df["n_total"] = df["n_total"].astype("int64")
    return df


def ensure_group(sess, role, bucket, sample):
    fg = FeatureGroup(name=GROUP, sagemaker_session=sess)
    try:
        fg.describe()
        print("feature group já existe:", GROUP)
        return fg
    except Exception:
        pass
    fg.load_feature_definitions(data_frame=sample)
    fg.create(s3_uri=f"s3://{bucket}/feature-store", record_identifier_name="cc_num",
              event_time_feature_name="event_time", role_arn=role,
              enable_online_store=True,
              description="Estado por cartão (janelas 1h/24h/7d) - fraude Sparkov")
    while fg.describe()["FeatureGroupStatus"] == "Creating":
        print("a criar o feature group...")
        time.sleep(10)
    status = fg.describe()["FeatureGroupStatus"]
    if status != "Created":
        raise SystemExit(f"feature group em estado {status}: {fg.describe().get('FailureReason')}")
    return fg


def ingest_with_retry(fg, df, tries=4):
    """Repete só as linhas que falharam (escrever o mesmo registo duas vezes é inofensivo)."""
    from sagemaker.feature_store.feature_group import IngestionError
    from sagemaker.feature_store.inputs import FeatureValue
    for i in range(1, tries + 1):
        try:
            fg.ingest(data_frame=df, max_workers=4, wait=True)
            return
        except IngestionError as e:
            bad = sorted(e.failed_rows)
            print(f"tentativa {i}: falharam {len(bad)} linhas {bad[:10]}")
            try:  # escreve uma à mão para ver o erro verdadeiro
                row = df.iloc[bad[0]]
                fg.put_record(record=[FeatureValue(feature_name=c, value_as_string=str(row[c]))
                                      for c in df.columns])
                print("  (a linha %d passou à mão: erro passageiro)" % bad[0])
            except Exception as ex:
                print("  erro real:", repr(ex)[:400])
            df = df.iloc[bad].reset_index(drop=True)
            time.sleep(5 * i)
    raise SystemExit("há linhas que continuam a falhar; cola-me o 'erro real' acima")


def put_snapshot(df, workers=8):
    """Escreve cada cartão com put_record (online + offline), 1 cliente partilhado, com progresso."""
    import time as _t
    from concurrent.futures import ThreadPoolExecutor
    from botocore.config import Config
    rt = boto3.client("sagemaker-featurestore-runtime", config=Config(
        retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=workers * 2))
    rows = df.to_dict("records")
    t0, done = _t.time(), [0]

    def put(r):
        rt.put_record(FeatureGroupName=GROUP,
                      Record=[{"FeatureName": k, "ValueAsString": str(v)} for k, v in r.items()])
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  {done[0]}/{len(rows)} ({_t.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(put, rows))  # propaga qualquer erro



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True)
    p.add_argument("--features-prefix", default="processed/phase2")
    p.add_argument("--weeks", type=int, default=8, help="nº de snapshots semanais (offline)")
    a = p.parse_args()

    sess = sagemaker.Session()
    role = get_role()
    df = load_events(a.bucket, a.features_prefix)
    median = float(df.amt.median())  # tem de ser a mesma usada no preprocess (treino+teste juntos)
    last = int(df.ts.max())
    cutoffs = [last - k * 7 * 86400 for k in range(a.weeks - 1, -1, -1)]
    print(f"{df.cc_num.nunique()} cartões, {len(df)} transações, {len(cutoffs)} snapshots")

    first = to_feature_store_dtypes(snapshot(df, cutoffs[-1]))
    fg = ensure_group(sess, role, a.bucket, first)

    for c in cutoffs:  # do mais antigo para o mais recente: o online fica com o último
        snap = to_feature_store_dtypes(snapshot(df, c))
        put_snapshot(snap)
        print(f"snapshot {pd.to_datetime(c, unit='s')}: {len(snap)} cartões escritos")

    cfg = {"feature_group": GROUP, "amt_median": median, "last_event_ts": last}
    boto3.client("s3").put_object(Bucket=a.bucket, Key="feature-store/config.json",
                                  Body=json.dumps(cfg).encode())
    print("config em s3://%s/feature-store/config.json:" % a.bucket, cfg)
    print("offline store: os ficheiros demoram uns 15 min a aparecer em S3")


if __name__ == "__main__":
    main()
