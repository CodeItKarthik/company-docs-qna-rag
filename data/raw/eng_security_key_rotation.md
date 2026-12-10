---
allowed_roles: ["employee", "executive"]
department: "engineering"
---
# Secrets Management and Key Rotation Policy

## Rotation Cadence
Production database credentials, TLS certificates, and service-to-service API tokens must be rotated every 90 days via HashiCorp Vault. Hardcoding secrets in Git repositories is strictly prohibited.
