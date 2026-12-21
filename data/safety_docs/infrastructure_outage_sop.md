# SOP-004: Production Infrastructure & Cloud Outage Procedure

## Scope
Applies to production service unavailability, database primary failure, elevated 5xx error rates, DDoS attacks, or cloud region degradation.

## Severity Classification
- **CRITICAL**: Complete customer-facing outage, primary database corruption/failover failure, or payment/auth pipeline down.
- **HIGH**: Partial regional degradation (>20% traffic impacted), replication lag >60s, or core microservice crash-looping.
- **MEDIUM**: Non-critical batch job failure, staging environment outage, or elevated latency without SLA breach.

## Immediate Response Steps
1. **Verify & Triage**: Confirm impact via observability dashboards (latency, error rate, saturation) and check recent deployments or config changes.
2. **Mitigate Traffic**: Enable rate limiting, shed non-essential load, or roll back the latest release if correlated with deployment.
3. **Human Approval Gate (Critical Actions)**: Executing multi-region DNS failover, dropping/restoring production database snapshots, or halting customer billing pipelines requires SRE Incident Commander approval.
4. **Communicate Status**: Post initial status page update within 15 minutes for P1 outages and schedule 30-minute stakeholder updates.
5. **Post-Incident Review**: Assign ticket to Site Reliability Engineering (SRE) and complete blameless postmortem within 48 hours.
