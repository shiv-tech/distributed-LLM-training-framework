terraform {
  required_version = ">= 1.6, < 2.0"
  required_providers {
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.17"
    }
  }
}

variable "kubeconfig" {
  type        = string
  description = "Path to a kubeconfig for an existing GPU cluster."
}

variable "namespace" {
  type    = string
  default = "default"
}

variable "image" {
  type = object({
    repository = string
    tag        = string
  })
}

variable "claim" {
  type        = string
  description = "Existing ReadWriteMany PVC in the target namespace."
}

variable "job_name" {
  type        = string
  description = "Unique run name. Reuse only to resume the same experiment."
}

provider "helm" {
  kubernetes {
    config_path = pathexpand(var.kubeconfig)
  }
}

resource "helm_release" "train" {
  name      = var.job_name
  namespace = var.namespace
  chart     = "${path.module}/../helm/titantrain"
  wait      = false
  values = [yamlencode({
    image           = var.image
    checkpointClaim = var.claim
    runName         = var.job_name
  })]
}
