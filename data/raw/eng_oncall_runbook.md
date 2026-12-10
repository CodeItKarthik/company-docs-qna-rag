---
allowed_roles: ["intern", "employee", "executive"]
department: "engineering"
---
# Production On-Call Incident Runbook

## Severity Levels and SLA Response Times

| Severity | Definition | Initial Response SLA | Escalation Path |
| :--- | :--- | :--- | :--- |
| SEV-1 | Complete production outage or data loss | 15 minutes | Page VP Engineering immediately |
| SEV-2 | Degraded core API performance (>5% errors) | 30 minutes | Notify Engineering Manager |
| SEV-3 | Non-critical bug with workaround | 4 business hours | Log Jira ticket in triage queue |

## Post-Mortem Requirement
Every SEV-1 and SEV-2 incident requires a blameless post-mortem document published within 48 hours of resolution.
