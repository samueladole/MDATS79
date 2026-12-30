terraform {
  required_version = ">= 1.9"

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 5.16"
    }
  }
}

provider "azurerm" {
  features {}

  # The subscription to create everything in: `az account show --query id -o tsv`.
  subscription_id = var.subscription_id
}
