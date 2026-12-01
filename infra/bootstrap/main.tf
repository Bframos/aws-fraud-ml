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

# As permissões do papel de deploy ficam vazias de propósito.
# Acrescentam-se nas fases seguintes, apenas com o que o Terraform precisar.

output "ci_role_arn" {
  value = aws_iam_role.ci.arn
}

output "deploy_role_arn" {
  value = aws_iam_role.deploy.arn
}
