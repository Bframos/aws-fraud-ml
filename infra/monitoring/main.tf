# Fase 7: monitorização automática, alarmes e retreino.
#   Lambda "fraud-monitor" (de hora a hora: deriva; uma vez por dia: qualidade) publica métricas Fraud/Monitoring
#   alarme "fraud-data-drift" (PSIMax > 0.25) -> regra do EventBridge -> arranca o SageMaker Pipeline de retreino.
# Estado próprio (monitoring/), aplicado a partir da CloudShell: o papel do GitHub Actions não tem permissões de
# EventBridge/IAM para isto (decisão deliberada: quem decide o que corre automaticamente é uma pessoa).
terraform {
  required_version = ">= 1.10"

  backend "s3" {
    bucket       = "fraud-tfstate-400640167389"
    key          = "monitoring/terraform.tfstate"
    region       = "eu-west-3"
    use_lockfile = true
  }

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.90"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.7"
    }
  }
}

provider "aws" {
  region = "eu-west-3"
}

variable "endpoint_name" {
  type    = string
  default = "fraud-endpoint-rt"
}

variable "pipeline_name" {
  type    = string
  default = "fraud-detection-pipeline"
}

variable "psi_threshold" {
  type    = number
  default = 0.25
}

variable "min_recall" {
  type    = number
  default = 0.5
}

variable "min_requests" {
  type        = number
  default     = 300
  description = "pedidos mínimos na janela para calcular o PSI (abaixo disto não publica nada)"
}

variable "decision_threshold" {
  type        = number
  default     = 0.5
  description = "limiar usado para calcular recall/precision em produção (o mesmo do endpoint)"
}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  pipeline_arn = "arn:aws:sagemaker:${data.aws_region.current.name}:${data.aws_caller_identity.current.account_id}:pipeline/${var.pipeline_name}"
}

resource "aws_cloudwatch_metric_alarm" "data_drift" {
  alarm_name          = "fraud-data-drift"
  alarm_description   = "PSI máximo das features acima do limiar (drift de dados)"
  namespace           = "Fraud/Monitoring"
  metric_name         = "PSIMax"
  dimensions          = { EndpointName = var.endpoint_name }
  statistic           = "Maximum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = var.psi_threshold
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
}

resource "aws_cloudwatch_metric_alarm" "recall_low" {
  alarm_name          = "fraud-recall-low"
  alarm_description   = "Recall em produção abaixo do mínimo (os rótulos chegam tarde, por isso só avisa)"
  namespace           = "Fraud/Monitoring"
  metric_name         = "Recall"
  dimensions          = { EndpointName = var.endpoint_name }
  statistic           = "Minimum"
  period              = 86400
  evaluation_periods  = 1
  threshold           = var.min_recall
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"
}

data "aws_iam_policy_document" "events_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "start_pipeline" {
  statement {
    actions   = ["sagemaker:StartPipelineExecution"]
    resources = [local.pipeline_arn]
  }
}

resource "aws_iam_role" "events_retrain" {
  name               = "fraud-events-retrain"
  assume_role_policy = data.aws_iam_policy_document.events_trust.json
}

resource "aws_iam_role_policy" "events_retrain" {
  name   = "start-pipeline"
  role   = aws_iam_role.events_retrain.id
  policy = data.aws_iam_policy_document.start_pipeline.json
}

resource "aws_cloudwatch_event_rule" "drift_retrain" {
  name        = "fraud-drift-retrain"
  description = "Alarme de deriva em ALARM -> retreino"
  event_pattern = jsonencode({
    source        = ["aws.cloudwatch"]
    "detail-type" = ["CloudWatch Alarm State Change"]
    detail = {
      alarmName = [aws_cloudwatch_metric_alarm.data_drift.alarm_name]
      state     = { value = ["ALARM"] }
    }
  })
}

resource "aws_cloudwatch_event_target" "start_pipeline" {
  rule     = aws_cloudwatch_event_rule.drift_retrain.name
  arn      = local.pipeline_arn
  role_arn = aws_iam_role.events_retrain.arn

  sagemaker_pipeline_target {}
}

output "alarm_names" {
  value = [aws_cloudwatch_metric_alarm.data_drift.alarm_name, aws_cloudwatch_metric_alarm.recall_low.alarm_name]
}

output "rule_name" {
  value = aws_cloudwatch_event_rule.drift_retrain.name
}

data "archive_file" "monitor" {
  type        = "zip"
  source_file = "${path.module}/../../monitoring/lambda_monitor.py"
  output_path = "${path.module}/build/fraud-monitor.zip"
}

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "monitor" {
  statement {
    sid       = "ReadMonitoringData"
    actions   = ["s3:GetObject"]
    resources = ["arn:aws:s3:::sparkov-dt/monitoring/*"]
  }

  statement {
    sid       = "ListMonitoringData"
    actions   = ["s3:ListBucket"]
    resources = ["arn:aws:s3:::sparkov-dt"]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["monitoring/*"]
    }
  }

  statement {
    sid       = "PublishOwnMetrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]

    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["Fraud/Monitoring"]
    }
  }
}

resource "aws_iam_role" "monitor" {
  name               = "fraud-monitor-lambda"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy_attachment" "monitor_logs" {
  role       = aws_iam_role.monitor.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role_policy" "monitor" {
  name   = "monitoring-data"
  role   = aws_iam_role.monitor.id
  policy = data.aws_iam_policy_document.monitor.json
}

resource "aws_cloudwatch_log_group" "monitor" {
  name              = "/aws/lambda/fraud-monitor"
  retention_in_days = 14
}

resource "aws_lambda_function" "monitor" {
  function_name    = "fraud-monitor"
  role             = aws_iam_role.monitor.arn
  runtime          = "python3.12"
  handler          = "lambda_monitor.handler"
  filename         = data.archive_file.monitor.output_path
  source_code_hash = data.archive_file.monitor.output_base64sha256
  timeout          = 300
  memory_size      = 256

  environment {
    variables = { BUCKET = "sparkov-dt" }
  }

  depends_on = [aws_cloudwatch_log_group.monitor, aws_iam_role_policy_attachment.monitor_logs]
}

resource "aws_cloudwatch_event_rule" "monitor_drift" {
  name                = "fraud-monitor-drift-hourly"
  description         = "De hora a hora: PSI dos pedidos capturados na última hora"
  schedule_expression = "rate(1 hour)"
}

resource "aws_cloudwatch_event_target" "monitor_drift" {
  rule = aws_cloudwatch_event_rule.monitor_drift.name
  arn  = aws_lambda_function.monitor.arn
  input = jsonencode({
    task         = "drift"
    endpoint     = var.endpoint_name
    minutes      = 60
    min_requests = var.min_requests
  })
}

resource "aws_cloudwatch_event_rule" "monitor_quality" {
  name                = "fraud-monitor-quality-daily"
  description         = "Uma vez por dia: recall e precision com os rótulos que já chegaram"
  schedule_expression = "rate(1 day)"
}

resource "aws_cloudwatch_event_target" "monitor_quality" {
  rule = aws_cloudwatch_event_rule.monitor_quality.name
  arn  = aws_lambda_function.monitor.arn
  input = jsonencode({
    task      = "quality"
    endpoint  = var.endpoint_name
    threshold = var.decision_threshold
    days      = 7
  })
}

resource "aws_lambda_permission" "monitor_drift" {
  statement_id  = "AllowDriftRule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.monitor.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.monitor_drift.arn
}

resource "aws_lambda_permission" "monitor_quality" {
  statement_id  = "AllowQualityRule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.monitor.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.monitor_quality.arn
}

output "monitor_lambda" {
  value = aws_lambda_function.monitor.function_name
}
