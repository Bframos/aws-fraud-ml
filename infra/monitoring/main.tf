# Fase 7: alarmes de deriva/qualidade e retreino automático.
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
  period              = 300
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
  period              = 300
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
