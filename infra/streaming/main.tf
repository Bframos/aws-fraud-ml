terraform {
  required_version = ">= 1.10"
  required_providers {
    aws     = { source = "hashicorp/aws", version = "~> 5.90" }
    archive = { source = "hashicorp/archive", version = "~> 2.7" }
  }
  backend "s3" {
    bucket       = "fraud-tfstate-400640167389"
    key          = "streaming/terraform.tfstate"
    region       = "eu-west-3"
    use_lockfile = true
  }
}

provider "aws" {
  region = "eu-west-3"
}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

variable "endpoint_name" {
  description = "Endpoint SageMaker que o Lambda invoca (real-time, para o canary)"
  type        = string
  default     = "fraud-endpoint-rt"
}

variable "feature_group" {
  description = "Feature group online com o estado por cartão"
  type        = string
  default     = "fraud-card-features-live"
}

variable "threshold" {
  description = "Probabilidade a partir da qual a transação é marcada como fraude"
  type        = number
  default     = 0.5
}

variable "sagemaker_role_arn" {
  description = "Papel de execução do SageMaker (usado pelo Feature Store)"
  type        = string
  default     = "arn:aws:iam::400640167389:role/service-role/AmazonSageMakerAdminIAMExecutionRole"
}

variable "amt_median" {
  description = "Mediana global do valor das transações (feature-store/config.json)"
  type        = number
  default     = 47.45
}

# ---------- Feature Store: estado vivo por cartão (só online) ----------
# O Terraform cria o grupo vazio; o conteúdo carrega-se com init_live_group.py.
resource "aws_sagemaker_feature_group" "live" {
  feature_group_name             = var.feature_group
  record_identifier_feature_name = "cc_num"
  event_time_feature_name        = "event_time"
  role_arn                       = var.sagemaker_role_arn
  description                    = "Estado vivo por cartão para a simulação (só online)"

  feature_definition {
    feature_name = "cc_num"
    feature_type = "String"
  }
  feature_definition {
    feature_name = "event_time"
    feature_type = "Fractional"
  }
  feature_definition {
    feature_name = "last_ts"
    feature_type = "Fractional"
  }
  feature_definition {
    feature_name = "n_total"
    feature_type = "Integral"
  }
  feature_definition {
    feature_name = "sum_total"
    feature_type = "Fractional"
  }
  feature_definition {
    feature_name = "recent_tx"
    feature_type = "String"
  }

  online_store_config {
    enable_online_store = true
  }
}

# ---------- SQS: destino das falhas do Kinesis (DLQ) ----------
resource "aws_sqs_queue" "dlq" {
  name                      = "fraud-scoring-dlq"
  message_retention_seconds = 1209600
}

# ---------- CloudWatch: alarmes que disparam o rollback do canary ----------
# ModelLatency vem em MICROSSEGUNDOS (500000 = 500 ms).
resource "aws_cloudwatch_metric_alarm" "endpoint_5xx" {
  alarm_name          = "fraud-endpoint-5xx"
  alarm_description   = "Erros 5xx do endpoint: gatilho de rollback do canary"
  namespace           = "AWS/SageMaker"
  metric_name         = "Invocation5XXErrors"
  dimensions          = { EndpointName = var.endpoint_name, VariantName = "AllTraffic" }
  statistic           = "Sum"
  period              = 60
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
}

resource "aws_cloudwatch_metric_alarm" "endpoint_latency" {
  alarm_name          = "fraud-endpoint-latency-p95"
  alarm_description   = "Latência p95 do modelo acima de 500 ms: gatilho de rollback do canary"
  namespace           = "AWS/SageMaker"
  metric_name         = "ModelLatency"
  dimensions          = { EndpointName = var.endpoint_name, VariantName = "AllTraffic" }
  extended_statistic  = "p95"
  period              = 60
  evaluation_periods  = 1
  threshold           = 500000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
}

# ---------- DynamoDB: decisões ----------
resource "aws_dynamodb_table" "decisions" {
  name         = "fraud-decisions"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "trans_num"

  attribute {
    name = "trans_num"
    type = "S"
  }
}

# ---------- Kinesis: transações ----------
resource "aws_kinesis_stream" "transactions" {
  name        = "fraud-transactions"
  shard_count = 1

  stream_mode_details {
    stream_mode = "PROVISIONED"
  }
}

# ---------- IAM do Lambda ----------
data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "lambda_perms" {
  statement {
    actions   = ["sagemaker:InvokeEndpoint"]
    resources = ["arn:aws:sagemaker:${data.aws_region.current.name}:${data.aws_caller_identity.current.account_id}:endpoint/${var.endpoint_name}"]
  }
  statement {
    actions   = ["sagemaker:GetRecord", "sagemaker:PutRecord"]
    resources = [aws_sagemaker_feature_group.live.arn]
  }
  statement {
    actions   = ["dynamodb:GetItem", "dynamodb:PutItem"]
    resources = [aws_dynamodb_table.decisions.arn]
  }
  statement {
    actions   = ["sqs:SendMessage"]
    resources = [aws_sqs_queue.dlq.arn]
  }
}

resource "aws_iam_role" "lambda" {
  name               = "fraud-stream-lambda-role"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy_attachment" "lambda_kinesis" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaKinesisExecutionRole"
}

resource "aws_iam_role_policy" "lambda_scoring" {
  name   = "fraud-scoring"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda_perms.json
}

# ---------- Lambda ----------
data "archive_file" "lambda" {
  type        = "zip"
  output_path = "${path.module}/build/fraud-scoring.zip"

  source {
    content  = file("${path.module}/../../lambda_handler.py")
    filename = "lambda_handler.py"
  }
  source {
    content  = file("${path.module}/../../src/card_features.py")
    filename = "card_features.py"
  }
}

resource "aws_lambda_function" "scoring" {
  function_name    = "fraud-scoring"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.12"
  handler          = "lambda_handler.handler"
  filename         = data.archive_file.lambda.output_path
  source_code_hash = data.archive_file.lambda.output_base64sha256
  timeout          = 60
  memory_size      = 256

  environment {
    variables = {
      FEATURE_GROUP = var.feature_group
      ENDPOINT_NAME = var.endpoint_name
      TABLE         = aws_dynamodb_table.decisions.name
      THRESHOLD     = tostring(var.threshold)
      AMT_MEDIAN    = tostring(var.amt_median)
    }
  }

  depends_on = [aws_iam_role_policy_attachment.lambda_kinesis, aws_iam_role_policy.lambda_scoring]
}

# ---------- Kinesis -> Lambda ----------
resource "aws_lambda_event_source_mapping" "kinesis" {
  event_source_arn                   = aws_kinesis_stream.transactions.arn
  function_name                      = aws_lambda_function.scoring.arn
  starting_position                  = "LATEST"
  batch_size                         = 25
  maximum_batching_window_in_seconds = 1
  parallelization_factor             = 2
  maximum_retry_attempts             = 5
  function_response_types            = ["ReportBatchItemFailures"]

  destination_config {
    on_failure {
      destination_arn = aws_sqs_queue.dlq.arn
    }
  }

  depends_on = [aws_iam_role_policy.lambda_scoring]
}

output "stream_name" {
  value = aws_kinesis_stream.transactions.name
}

output "table_name" {
  value = aws_dynamodb_table.decisions.name
}

output "dlq_url" {
  value = aws_sqs_queue.dlq.url
}

output "alarm_names" {
  value = [aws_cloudwatch_metric_alarm.endpoint_5xx.alarm_name, aws_cloudwatch_metric_alarm.endpoint_latency.alarm_name]
}

output "lambda_name" {
  value = aws_lambda_function.scoring.function_name
}
