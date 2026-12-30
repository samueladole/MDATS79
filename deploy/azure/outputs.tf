output "fqdn" {
  description = "The dashboard's address: put this in RAGSCOPE_DOMAIN"
  value       = azurerm_public_ip.main.fqdn
}

output "public_ip" {
  description = "The VM's public IP address"
  value       = azurerm_public_ip.main.ip_address
}

output "ssh_command" {
  description = "Connect to the VM"
  value       = "ssh ${var.admin_username}@${azurerm_public_ip.main.fqdn}"
}

output "deallocate_command" {
  description = "Switch the VM off and stop compute billing"
  value       = "az vm deallocate -g ${azurerm_resource_group.main.name} -n ${azurerm_linux_virtual_machine.main.name}"
}
