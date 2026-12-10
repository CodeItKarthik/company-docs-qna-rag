---
allowed_roles: ["intern", "employee", "executive"]
department: "engineering"
---
# Core Gateway API Architecture and Rate Limits

## Default Rate Quotas
External enterprise API keys are rate-limited to 1,200 requests per minute per tenant using a Redis token-bucket limiter. Burst traffic up to 2,000 RPM is permitted for 10 seconds.

## Authentication
All external endpoints require OAuth 2.0 Bearer tokens with RS256 signature verification.
