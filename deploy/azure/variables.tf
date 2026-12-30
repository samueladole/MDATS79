# Set the required ones in terraform.tfvars (copy terraform.tfvars.example).

variable "subscription_id" {
  description = "Azure subscription ID: az account show --query id -o tsv"
  type        = string
}

variable "dns_label" {
  description = "Unique name for the public address: <dns_label>.<location>.cloudapp.azure.com"
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{1,61}[a-z0-9]$", var.dns_label))
    error_message = "Use 3-63 lowercase letters, digits and hyphens, starting with a letter."
  }
}

variable "ssh_allowed_cidr" {
  description = "Your IP address as a /32, the only address allowed to SSH in, e.g. 203.0.113.7/32"
  type        = string

  validation {
    condition     = can(cidrhost(var.ssh_allowed_cidr, 0))
    error_message = "Give an IPv4 range such as 203.0.113.7/32."
  }
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "uksouth"
}

variable "resource_group_name" {
  description = "Resource group that holds everything; deleting it deletes the deployment"
  type        = string
  default     = "rg-ragscope"
}

variable "vm_name" {
  description = "Name of the VM, also used as a prefix for its network resources"
  type        = string
  default     = "ragscope-vm"
}

variable "vm_size" {
  description = "4 vCPU, 16 GB, not burstable. Check quota first: az vm list-usage --location <region> -o table"
  type        = string
  default     = "Standard_D4as_v7"
}

variable "disk_controller_type" {
  description = "NVMe for the v6 and v7 sizes, which support nothing else; SCSI for older sizes"
  type        = string
  default     = "NVMe"
}

variable "os_disk_size_gb" {
  description = "OS disk size; holds Docker, the images, the models and the data"
  type        = number
  default     = 64
}

variable "admin_username" {
  description = "Login name on the VM"
  type        = string
  default     = "azureuser"
}

variable "ssh_public_key_path" {
  description = "Public half of your SSH key; create one with: ssh-keygen -t ed25519"
  type        = string
  default     = "~/.ssh/id_ed25519.pub"
}

variable "auto_shutdown_time" {
  description = "Daily shutdown time, HHMM in auto_shutdown_timezone. Empty string: no auto-shutdown"
  type        = string
  default     = "2200"
}

variable "auto_shutdown_timezone" {
  description = "Windows time zone name for the shutdown, e.g. UTC or GMT Standard Time (UK, with summer time)"
  type        = string
  default     = "UTC"
}
