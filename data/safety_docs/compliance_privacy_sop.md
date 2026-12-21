# SOP-005: Compliance, Privacy & Regulatory Incident Procedure

## Scope
Applies to accidental exposure of Personally Identifiable Information (PII), Protected Health Information (PHI), payment card data (PCI), or audit/regulatory control failures.

## Severity Classification
- **CRITICAL**: Confirmed external exposure of unencrypted PII/PHI/PCI records affecting >100 individuals or regulatory breach under GDPR/HIPAA.
- **HIGH**: Internal misrouting of sensitive customer records or unencrypted backup discovered on unauthorized storage.
- **MEDIUM**: Missing audit log retention window or minor vendor compliance documentation gap.

## Immediate Response Steps
1. **Contain Exposure**: Disable public links, revoke external access permissions, and purge cached copies where technically feasible.
2. **Assess Scope**: Identify exact data fields exposed, number of affected data subjects, and jurisdictions involved.
3. **Human Approval Gate (Critical Actions)**: Issuing formal breach notifications to regulators (e.g., 72-hour GDPR window) or affected customers requires Legal & Data Protection Officer (DPO) approval.
4. **Legal Hold**: Preserve all access logs, email threads, and system snapshots under legal hold.
5. **Escalate & Ticket**: Assign to Governance, Risk & Compliance (GRC) & Legal team with mandatory executive briefing.
