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
  description = "Endpoint SageMaker que o Lambda invoca"
  type        = string
  default     = "fraud-endpoint"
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

variable "amt_median" {
  description = "Mediana global do valor das transações (feature-store/config.json)"
  type        = number
  default     = 47.45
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
    resources = ["arn:aws:sagemaker:${data.aws_region.current.name}:${data.aws_caller_identity.current.account_id}:feature-group/${var.feature_group}"]
  }
  statement {
    actions   = ["dynamodb:GetItem", "dynamodb:PutItem"]
    resources = [aws_dynamodb_table.decisions.arn]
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
}

output "stream_name" {
  value = aws_kinesis_stream.transactions.name
}

output "table_name" {
  value = aws_dynamodb_table.decisions.name
}

output "lambda_name" {
  value = aws_lambda_function.scoring.function_name
}
