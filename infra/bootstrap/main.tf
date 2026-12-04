terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.90" }
  }
  backend "s3" {
    bucket       = "fraud-tfstate-400640167389"
    key          = "bootstrap/terraform.tfstate"
    region       = "eu-west-3"
    use_lockfile = true
  }
}

provider "aws" {
  region = "eu-west-3"
}

# O GitHub emite o "sub" do token com os IDs numéricos da conta e do repositório
# (formato imutável, resiste a renomeações): utilizador@ID/repositório@ID.
variable "github_repo_sub" {
  description = "Repositório autorizado a assumir os papéis, no formato do sub do token OIDC"
  type        = string
  default     = "Bframos@76444543/aws-fraud-ml@1479472747"
}

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

# CI: só leitura; pode ser assumido por pull requests e branches deste repositório.
data "aws_iam_policy_document" "trust_ci" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringLike"
      variable = "token.actions.githubusercontent.com:sub"
      values = [
        "repo:${var.github_repo_sub}:pull_request",
        "repo:${var.github_repo_sub}:ref:refs/heads/*",
      ]
    }
  }
}

# Deploy: só a partir da branch main.
data "aws_iam_policy_document" "trust_deploy" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_repo_sub}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "ci" {
  name               = "fraud-gha-ci"
  assume_role_policy = data.aws_iam_policy_document.trust_ci.json
}

resource "aws_iam_role_policy_attachment" "ci_readonly" {
  role       = aws_iam_role.ci.name
  policy_arn = "arn:aws:iam::aws:policy/ReadOnlyAccess"
}

resource "aws_iam_role" "deploy" {
  name               = "fraud-gha-deploy"
  assume_role_policy = data.aws_iam_policy_document.trust_deploy.json
}

# As permissões do papel de deploy são mínimas e limitadas aos recursos fraud-* do streaming.

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  account      = data.aws_caller_identity.current.account_id
  region       = data.aws_region.current.name
  state_bucket = "fraud-tfstate-400640167389"
  data_bucket  = "sparkov-dt"
  lambda_role  = "arn:aws:iam::${local.account}:role/fraud-stream-lambda-role"
  sm_role      = "arn:aws:iam::${local.account}:role/service-role/AmazonSageMakerAdminIAMExecutionRole"
}

# Permissões mínimas do deploy do streaming (infra/streaming): só os recursos fraud-*.
data "aws_iam_policy_document" "deploy_streaming" {
  statement {
    sid       = "DynamoDecisions"
    actions   = ["dynamodb:*"]
    resources = ["arn:aws:dynamodb:${local.region}:${local.account}:table/fraud-decisions"]
  }
  statement {
    sid       = "KinesisStream"
    actions   = ["kinesis:*"]
    resources = ["arn:aws:kinesis:${local.region}:${local.account}:stream/fraud-transactions"]
  }
  statement {
    sid       = "SqsDlq"
    actions   = ["sqs:*"]
    resources = ["arn:aws:sqs:${local.region}:${local.account}:fraud-scoring-dlq"]
  }
  statement {
    sid       = "LambdaFunction"
    actions   = ["lambda:*"]
    resources = ["arn:aws:lambda:${local.region}:${local.account}:function:fraud-scoring", "arn:aws:lambda:${local.region}:${local.account}:function:fraud-scoring:*"]
  }
  statement {
    sid = "LambdaEventSourceMapping"
    actions = [
      "lambda:CreateEventSourceMapping",
      "lambda:UpdateEventSourceMapping",
      "lambda:DeleteEventSourceMapping",
      "lambda:GetEventSourceMapping",
      "lambda:ListEventSourceMappings",
      "lambda:ListTags",
      "lambda:TagResource",
      "lambda:UntagResource",
    ]
    resources = ["*"]
  }
  statement {
    sid = "LambdaRoleManage"
    actions = [
      "iam:CreateRole",
      "iam:DeleteRole",
      "iam:GetRole",
      "iam:UpdateRole",
      "iam:UpdateAssumeRolePolicy",
      "iam:TagRole",
      "iam:UntagRole",
      "iam:ListRolePolicies",
      "iam:ListRoleTags",
      "iam:ListAttachedRolePolicies",
      "iam:ListInstanceProfilesForRole",
      "iam:PutRolePolicy",
      "iam:GetRolePolicy",
      "iam:DeleteRolePolicy",
    ]
    resources = [local.lambda_role]
  }
  statement {
    sid       = "LambdaRoleAttachOnlyKinesisPolicy"
    actions   = ["iam:AttachRolePolicy", "iam:DetachRolePolicy"]
    resources = [local.lambda_role]
    condition {
      test     = "ArnEquals"
      variable = "iam:PolicyARN"
      values   = ["arn:aws:iam::aws:policy/service-role/AWSLambdaKinesisExecutionRole"]
    }
  }
  statement {
    sid       = "PassLambdaRoleToLambda"
    actions   = ["iam:PassRole"]
    resources = [local.lambda_role]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["lambda.amazonaws.com"]
    }
  }
  statement {
    sid       = "PassSageMakerRoleToSageMaker"
    actions   = ["iam:PassRole"]
    resources = [local.sm_role]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["sagemaker.amazonaws.com"]
    }
  }
  statement {
    sid = "FeatureGroupLive"
    actions = [
      "sagemaker:CreateFeatureGroup",
      "sagemaker:DeleteFeatureGroup",
      "sagemaker:DescribeFeatureGroup",
      "sagemaker:UpdateFeatureGroup",
      "sagemaker:AddTags",
      "sagemaker:DeleteTags",
      "sagemaker:ListTags",
    ]
    resources = ["arn:aws:sagemaker:${local.region}:${local.account}:feature-group/fraud-card-features-live"]
  }
  statement {
    sid = "CloudWatchAlarmsManage"
    actions = [
      "cloudwatch:PutMetricAlarm",
      "cloudwatch:DeleteAlarms",
      "cloudwatch:ListTagsForResource",
      "cloudwatch:TagResource",
      "cloudwatch:UntagResource",
    ]
    resources = ["arn:aws:cloudwatch:${local.region}:${local.account}:alarm:fraud-*"]
  }
  statement {
    sid       = "CloudWatchAlarmsRead"
    actions   = ["cloudwatch:DescribeAlarms"]
    resources = ["*"]
  }
  statement {
    sid = "SageMakerEndpointUpdate"
    actions = [
      "sagemaker:CreateModel",
      "sagemaker:DeleteModel",
      "sagemaker:DescribeModel",
      "sagemaker:CreateEndpointConfig",
      "sagemaker:DeleteEndpointConfig",
      "sagemaker:DescribeEndpointConfig",
      "sagemaker:UpdateEndpoint",
      "sagemaker:DescribeEndpoint",
      "sagemaker:InvokeEndpoint",
      "sagemaker:AddTags",
      "sagemaker:ListTags",
    ]
    resources = [
      "arn:aws:sagemaker:${local.region}:${local.account}:model/fraud-*",
      "arn:aws:sagemaker:${local.region}:${local.account}:endpoint-config/fraud-*",
      "arn:aws:sagemaker:${local.region}:${local.account}:endpoint/fraud-*",
    ]
  }
  statement {
    sid       = "ModelRegistryRead"
    actions   = ["sagemaker:DescribeModelPackage"]
    resources = ["arn:aws:sagemaker:${local.region}:${local.account}:model-package/fraud-detection/*"]
  }
  statement {
    sid       = "ModelRegistryList"
    actions   = ["sagemaker:ListModelPackages"]
    resources = ["*"]
  }
  statement {
    sid       = "EndpointCodeUpload"
    actions   = ["s3:PutObject", "s3:GetObject"]
    resources = ["arn:aws:s3:::${local.data_bucket}/endpoint-code/*"]
  }
  statement {
    sid       = "TerraformStateObjects"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["arn:aws:s3:::${local.state_bucket}/streaming/*"]
  }
  statement {
    sid       = "TerraformStateList"
    actions   = ["s3:ListBucket"]
    resources = ["arn:aws:s3:::${local.state_bucket}"]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["streaming/*"]
    }
  }
}

resource "aws_iam_role_policy" "deploy_streaming" {
  name   = "deploy-streaming"
  role   = aws_iam_role.deploy.id
  policy = data.aws_iam_policy_document.deploy_streaming.json
}


output "ci_role_arn" {
  value = aws_iam_role.ci.arn
}

output "deploy_role_arn" {
  value = aws_iam_role.deploy.arn
}
