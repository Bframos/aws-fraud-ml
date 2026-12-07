"""SageMaker Clarify: viés nos DADOS antes do treino (pre-training bias). Não precisa de modelo nem de endpoint.

Pergunta: a taxa de fraude/etiquetas é muito diferente entre homens e mulheres (facet = gender)?
Métricas como CI (class imbalance), DPL (diferença nas proporções de etiquetas), KL, JS...
Resultado em s3://BUCKET/monitoring/clarify/ (report.html, analysis.json).

    python monitoring/clarify_bias.py
"""
import argparse

from common import BUCKET, FEATURES_PREFIX, MON, feature_names, read_parquet_prefix, s3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=100_000)
    p.add_argument("--instance", default="ml.t3.xlarge")
    a = p.parse_args()

    df = read_parquet_prefix(BUCKET, f"{FEATURES_PREFIX}/train/")
    df = df.sample(min(a.sample, len(df)), random_state=0)
    cols = ["is_fraud"] + feature_names(df)  # etiqueta na 1.ª coluna
    s3().put_object(Bucket=BUCKET, Key=f"{MON}/clarify/input/train_sample.csv", Body=df[cols].to_csv(index=False).encode())

    import sagemaker
    from sagemaker import clarify
    from run_jobs import get_role
    sess = sagemaker.Session()
    proc = clarify.SageMakerClarifyProcessor(role=get_role(), instance_count=1, instance_type=a.instance,
                                             sagemaker_session=sess)
    data = clarify.DataConfig(s3_data_input_path=f"s3://{BUCKET}/{MON}/clarify/input/train_sample.csv",
                              s3_output_path=f"s3://{BUCKET}/{MON}/clarify/output", label="is_fraud",
                              headers=cols, dataset_type="text/csv")
    bias = clarify.BiasConfig(label_values_or_threshold=[1], facet_name="gender", facet_values_or_threshold=["F"])
    proc.run_pre_training_bias(data_config=data, data_bias_config=bias, methods="all", wait=True, logs=False)
    print(f"relatório em s3://{BUCKET}/{MON}/clarify/output/ (report.html)")


if __name__ == "__main__":
    main()
