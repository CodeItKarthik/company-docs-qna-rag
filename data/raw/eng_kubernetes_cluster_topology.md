---
allowed_roles: ["employee", "executive"]
department: "engineering"
---
# Kubernetes Production Cluster Topology

## Node Pools
Production workloads run on AWS EKS v1.30 across three Availability Zones (`us-east-1a`, `us-east-1b`, `us-east-1c`) using dedicated GPU node pools for embedding and inference services.
