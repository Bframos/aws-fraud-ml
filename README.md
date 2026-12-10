# aws-fraud-ml: deteção de fraude em cartões em tempo real na AWS

> **Nota:** o dataset Sparkov é **sintético** (gerado por simulação), por isso as métricas aqui reportadas não representam fraude real.

Conteúdo
- `src/preprocess.py`: cria as features a partir de `raw/sparkov/` (job de Processing).
- `src/train.py`: treina o XGBoost (job de Training, script mode). Grava `model.json`,
  `model_meta.json` (features e categorias) e `metrics.json` em `model.tar.gz`.
- `src/requirements.txt`: pacotes extra para o contentor de treino.
- `run_jobs.py`: lança os dois jobs com o SageMaker Python SDK v2.

Como correr
1. Garante que `s3://<bucket>/raw/sparkov/` tem `fraudTrain.csv` e `fraudTest.csv`.
2. `pip install "sagemaker>=2.230,<3"`
3. Fora do Studio: `export SAGEMAKER_ROLE_ARN=arn:aws:iam::<conta>:role/<papel>`
4. `python run_jobs.py --bucket <bucket> --stage all`

Resultados
- Features: `s3://<bucket>/processed/phase2/{train,val,test}/data.parquet` e `report/summary.json`
- Modelo: `s3://<bucket>/models/phase2/<nome-do-job>/output/model.tar.gz`

Instâncias (as quotas por defeito em contas novas podem ser 0, vê com `aws service-quotas list-service-quotas`):
- Processing: `--proc-instance ml.t3.xlarge` (por defeito)
- Training: `--train-instance ml.g5.xlarge` (por defeito; o código treina em CPU, a GPU é só o que a quota permite)
Quando tiveres quota de `ml.m5.xlarge`, usa `--train-instance ml.m5.xlarge`, que é mais barata.

Nota: a divisão é por tempo (treino até 30/04/2020, validação de 01/05/2020 a 21/06/2020, teste depois).

Nota: o contentor de sklearn tem o pandas 1.1.3 fixado. O `preprocess.py` instala pandas 2.x e pyarrow numa pasta isolada (/tmp/pylibs) e volta a correr-se com ela, sem alterar o ambiente do contentor (precisa de internet, ativa por defeito nos jobs).

## Pipeline (SageMaker Pipelines + Model Registry)

```
Preprocess -> Train -> Evaluate -> CheckPrAuc (test PR-AUC >= MinPrAuc?) -> RegisterModel (Approved)
```

```bash
pip install "sagemaker>=2.230,<3"
export SAGEMAKER_ROLE_ARN=arn:aws:iam::<conta>:role/<papel-sagemaker>
export AWS_DEFAULT_REGION=eu-west-3
python run_pipeline.py --bucket O-TEU-BUCKET                    # executa; regista se PR-AUC >= 0.90
python run_pipeline.py --bucket O-TEU-BUCKET --min-pr-auc 0.99  # teste: chumba na condição, nada é registado
```

- Aprovação automática: o modelo que passa o limiar fica `Approved` no grupo `fraud-detection`.
- Os passos Preprocess e Train usam cache (7 dias): voltar a correr sem mexer nos scripts salta-os.
- O registo guarda a imagem do XGBoost + `model.tar.gz` + `evaluation.json` como métricas.
- Nota: o servidor de inferência do contentor XGBoost ainda não está afinado para o nosso
  `model.json` + `model_meta.json`; isso resolve-se na Fase 5 (deploy) com um `inference.py`.

## Feature Store (Fase 3)

Um feature group `fraud-card-features` (chave `cc_num`, online + offline) guarda o **estado de cada cartão**:
última transação, total e soma de montantes e as transações dos últimos 7 dias. As janelas (1h/24h/7d)
são recalculadas na hora por `src/card_features.py`, o mesmo código que o Lambda usará na Fase 4.

```bash
pip install "sagemaker>=2.230,<3" pandas pyarrow
python ingest_features.py --bucket O-TEU-BUCKET                       # cria o grupo e carrega 8 snapshots semanais
python lookup_card.py --bucket O-TEU-BUCKET --cc-num <cartão> --amt 120   # simula o Lambda
python lookup_card.py --bucket O-TEU-BUCKET --cc-num 1 --amt 50           # cartão novo
python tests/test_card_features.py                                    # prova: online == preprocess (local)
```
Cartão novo: `secs_since_last=1e7`, `amt_prev_mean`=mediana global, contagens e somas a 0 (igual ao treino).

## Fase 4: streaming em tempo real

```
replay_transactions.py -> Kinesis (fraud-transactions) -> Lambda (fraud-scoring)
        Lambda: estado do cartão (Feature Store live) -> features (card_features) -> endpoint -> DynamoDB (fraud-decisions)
```

```bash
python deploy_endpoint.py --mode serverless                  # endpoint com a última versão Approved do registo
cd infra/streaming && terraform init && terraform apply      # Kinesis, DynamoDB, Lambda, IAM, DLQ e grupo live (vazio)
cd ../..
python init_live_group.py --bucket O-TEU-BUCKET --cutoff-ts 1602460800   # enche o grupo com o estado ao corte
python replay_transactions.py --bucket O-TEU-BUCKET --limit 3000   # transações depois do corte, por ordem
python check_skew.py --bucket O-TEU-BUCKET                   # features online vs treino, decisões, latência

# repetir a simulação: repor o grupo vazio, voltar a carregá-lo e esvaziar a tabela de decisões
terraform -chdir=infra/streaming apply -replace=aws_sagemaker_feature_group.live

# no fim (o Kinesis cobra por hora; o endpoint real-time também):
terraform -chdir=infra/streaming destroy
python deploy_endpoint.py --destroy
```
A infraestrutura de streaming está descrita em `infra/streaming/main.tf` (Terraform). O grupo do Feature Store é criado
por ele, e `init_live_group.py` só carrega o conteúdo. As falhas de processamento do Kinesis vão para a fila SQS
`fraud-scoring-dlq` (metadados do lote: shard e sequence numbers).
Testes locais: `tests/test_static_features.py`, `tests/test_card_features.py`, `tests/test_lambda_local.py`.
O corte evita que o Lambda veja o futuro: o grupo live só tem a história até ao corte, e o replay só envia o que vem depois.

## Fase 5: real-time vs serverless

```bash
python deploy_endpoint.py --mode realtime --instance ml.m5.large     # fraud-endpoint-rt (cobra por hora!)
# (deixa o serverless parado 15-20 min para medir o arranque a frio)
python benchmark_endpoints.py --rt-price-hour <USD/h> --sls-price-gb-s <USD/GB-s>
python deploy_endpoint.py --destroy --name fraud-endpoint-rt         # apaga só o real-time
```
Mede, por endpoint: 1.º pedido (arranque a frio), média/p50/p95/p99 em sequência, débito e erros com N threads, e o custo
(serverless por 1000 pedidos e ponto de equilíbrio com o real-time, em pedidos/hora). Preços: página de preços do SageMaker,
região Europa (Paris). Teste local: `tests/test_benchmark_local.py`.

## Fase 6: CI/CD e canary

- **CI** (`.github/workflows/ci.yml`): testes locais, `terraform fmt`/`validate` e `plan` com OIDC (papel só de leitura).
- **Infraestrutura** (Terraform): `infra/bootstrap` (OIDC e papéis, aplicado à mão por um humano) e `infra/streaming`
  (Kinesis, Lambda, DynamoDB, SQS, Feature Store live e alarmes; aplicado pelo workflow *Deploy streaming*).
- **Canary** (`canary_deploy.py`): promove uma versão do Model Registry para o endpoint real-time com troca gradual de tráfego
  (blue/green com canary do SageMaker) e rollback automático se um alarme do CloudWatch disparar (erros 5xx ou latência p95).

```bash
python deploy_endpoint.py --mode realtime --instance ml.m5.large --count 2   # frota azul (versão atual)
python run_pipeline.py --bucket O-TEU-BUCKET                                 # regista uma versão nova no Registry
python send_traffic.py --seconds 900 --rps 4 &                               # tráfego para os alarmes terem dados
python canary_deploy.py --version 2                                          # promove (ou faz rollback)
python canary_deploy.py --version 3 --simulate-latency-ms 1500               # versão "má": o alarme dispara e volta atrás
```
O canary só funciona em endpoints real-time (não em serverless). A falha simulada (`FAULT_DELAY_MS`) serve só para demonstrar o rollback.
Teste local: `tests/test_canary_local.py`.

## Fase 7: monitorização, deriva e retreino

Código em `monitoring/`. Teste local: `tests/test_monitoring_local.py`.

| Peça | Script | Precisa de endpoint? |
|---|---|---|
| Baseline (decis/categorias + Model Monitor `suggest_baseline`) | `make_baseline.py` | não |
| Viés nos dados (métricas do Clarify calculadas à mão: CI, DPL, DI, KL, JS; facets `gender` e `age`) | `bias_check.py` | não |
| Importância das features (SHAP) e limiar de decisão por custo | `offline_analysis.py` | não |
| Captura de pedidos/respostas no S3 | `deploy_endpoint.py --capture` | sim |
| Tráfego real do conjunto de validação (normal ou com deriva simulada) | `replay_val.py` | sim |
| Deriva de dados (PSI) -> métricas CloudWatch | `drift_check.py` | sim (lê a captura) |
| Qualidade em produção (recall/precision com rótulos tardios) | `model_quality.py` | sim (lê a captura) |
| Monitorização agendada do SageMaker Model Monitor (data quality) | `create_schedule.py` | sim |
| Verificação automática: Lambda `fraud-monitor` (deriva de hora a hora, qualidade por dia; mínimo de pedidos) | `lambda_monitor.py` + `infra/monitoring` | corre sempre; só publica se houver dados |
| Alarme de deriva -> EventBridge -> Pipeline de retreino | `infra/monitoring` (Terraform) | não |

```bash
python monitoring/make_baseline.py
python monitoring/bias_check.py
python monitoring/offline_analysis.py --fp-cost 5
python deploy_endpoint.py --mode realtime --count 1 --capture
python monitoring/create_schedule.py --endpoint fraud-endpoint-rt
python monitoring/replay_val.py --n 2000 --mode normal
python monitoring/drift_check.py --minutes 30               # PSI baixo
python monitoring/replay_val.py --n 2000 --mode drift
python monitoring/drift_check.py --minutes 5                # PSI alto -> alarme -> retreino
python monitoring/model_quality.py
```
Os scripts `drift_check.py` e `model_quality.py` servem para forçar uma verificação imediata; a Lambda faz o mesmo sozinha
(Python puro, porque a Lambda não traz pandas; o teste `tests/test_lambda_monitor_local.py` garante os mesmos valores).
A deriva é SIMULADA (valores 3x, distâncias 4x, tudo de madrugada): o Sparkov é sintético e não deriva sozinho.
O alarme só arranca o retreino; promover o modelo novo continua a ser decisão do canary/aprovação.
