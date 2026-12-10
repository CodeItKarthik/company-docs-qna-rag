---
allowed_roles: ["employee", "executive"]
department: "engineering"
---
# Database Backup and Disaster Recovery Plan

## Recovery Objectives
Our primary PostgreSQL cluster enforces a Recovery Point Objective (RPO) of 5 minutes via continuous WAL archiving and a Recovery Time Objective (RTO) of 30 minutes across multi-region read replicas.
