# SOP-001: Cybersecurity & Data Breach Response Procedure

## Scope
Applies to suspected unauthorized access, credential compromise, malware/ransomware infections, suspicious lateral movement, or confirmed data exfiltration across corporate and production systems.

## Severity Classification
- **CRITICAL**: Active ransomware, confirmed PII/customer data exfiltration, compromised root/admin credentials, or multi-host lateral movement.
- **HIGH**: Single-host malware detection, brute-force intrusion attempt with partial access, or exposed production API secrets.
- **MEDIUM**: Phishing email reported with click but no credential entry, or isolated policy violation.

## Immediate Response Steps
1. **Isolate Affected Assets**: Quarantine compromised hosts from the corporate and production networks without powering off volatile memory.
2. **Revoke Credentials**: Immediately rotate compromised API keys, service tokens, and user sessions.
3. **Preserve Forensic Evidence**: Capture memory dumps, firewall logs, and IAM audit trails before remediation.
4. **Human Approval Gate (Critical Actions)**: Any production network-wide isolation, mass user session revocation, or external regulatory disclosure requires explicit Security Lead approval.
5. **Escalate & Ticket**: Assign to Security Operations Center (SOC) with P1/P2 SLA and notify CISO within 30 minutes for Critical incidents.
