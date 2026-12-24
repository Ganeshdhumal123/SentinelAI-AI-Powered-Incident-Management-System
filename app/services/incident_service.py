"""Service layer orchestrating IncidentRepository, SafetyRAGPipeline, and IncidentAgent."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Optional

from app.agent.incident_agent import IncidentAgent
from app.core.logging import get_logger
from app.db.repository import IncidentRepository
from app.models.schemas import (
    AIAnalysisResult,
    AnalyticsSummary,
    ApprovalActionRequest,
    ApprovalDecision,
    ApprovalState,
    AuditLogEntry,
    IncidentCategory,
    IncidentCreate,
    IncidentRecord,
    IncidentStatus,
    IncidentStatusUpdate,
    RAGQueryResponse,
    SOPDocumentCreate,
    SOPDocumentSummary,
    SeverityLevel,
    TicketRecord,
)
from app.rag.pipeline import SafetyRAGPipeline
from app.services.notifications import NotificationService

_VALID_STATUS_TRANSITIONS: dict[IncidentStatus, set[IncidentStatus]] = {
    IncidentStatus.TICKET_CREATED: {
        IncidentStatus.IN_PROGRESS,
        IncidentStatus.RESOLVED,
        IncidentStatus.CLOSED,
    },
    IncidentStatus.IN_PROGRESS: {
        IncidentStatus.RESOLVED,
        IncidentStatus.CLOSED,
    },
    IncidentStatus.RESOLVED: {
        IncidentStatus.IN_PROGRESS,
        IncidentStatus.CLOSED,
    },
    IncidentStatus.CLOSED: {
        IncidentStatus.IN_PROGRESS,
    },
}


class IncidentService:
    """Coordinates incident lifecycle, AI triage, RAG retrieval, and HITL approvals."""

    def __init__(
        self,
        repository: IncidentRepository,
        rag_pipeline: SafetyRAGPipeline,
        agent: IncidentAgent,
        notifications: Optional[NotificationService] = None,
    ) -> None:
        self.repo = repository
        self.rag = rag_pipeline
        self.agent = agent
        self.notifications = notifications or NotificationService(repository.settings)
        self.logger = get_logger(__name__, repository.settings.log_level)

    async def submit_incident(self, payload: IncidentCreate) -> IncidentRecord:
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        record = IncidentRecord(
            incident_id=incident_id,
            title=payload.title,
            description=payload.description,
            reporter=payload.reporter,
            location=payload.location or "Unspecified",
            affected_system=payload.affected_system,
            metadata=payload.metadata,
            status=IncidentStatus.ANALYZING,
            audit_log=[
                AuditLogEntry(
                    actor=payload.reporter,
                    action="incident_submitted",
                    details=f"Incident '{payload.title}' submitted for AI triage.",
                )
            ],
        )
        await self.repo.create_incident(record)

        # Offload blocking LangGraph + ChromaDB + LLM execution with a strict timeout
        timeout_sec = self.repo.settings.ai_timeout_seconds
        try:
            agent_result = await asyncio.wait_for(
                asyncio.to_thread(
                    self.agent.run_initial_analysis,
                    {
                        "incident_id": incident_id,
                        "title": payload.title,
                        "description": payload.description,
                        "location": record.location,
                        "affected_system": payload.affected_system,
                    },
                ),
                timeout=timeout_sec,
            )
            analysis = AIAnalysisResult.model_validate(agent_result["analysis"])
            record.analysis = analysis
            record.audit_log.append(
                AuditLogEntry(
                    actor="SentinelAI-Agent",
                    action="ai_analysis_completed",
                    details=(
                        f"Classified as {analysis.category.value} "
                        f"(severity={analysis.severity.value}, confidence={analysis.confidence:.2f})."
                    ),
                )
            )
        except (asyncio.TimeoutError, Exception) as exc:
            reason = (
                f"AI analysis exceeded {timeout_sec}s time limit"
                if isinstance(exc, asyncio.TimeoutError)
                else f"AI analysis error ({exc})"
            )
            self.logger.warning("Escalating %s to human review: %s", incident_id, reason)
            analysis = AIAnalysisResult(
                category=IncidentCategory.OPERATIONAL,
                severity=SeverityLevel.HIGH,
                confidence=0.0,
                summary=f"Escalated to human review: {reason}.",
                reasoning=reason,
                recommended_actions=[
                    "Review incident details manually",
                    "Consult Safety SOPs (RAG) tab if needed",
                    "Approve to create ticket or reject if invalid",
                ],
                requires_human_approval=True,
                critical_action_proposed=f"Manual triage required ({reason}).",
                assigned_team="Incident Response Team",
                retrieved_procedures=[],
            )
            agent_result = {"ticket": None}
            record.analysis = analysis
            record.audit_log.append(
                AuditLogEntry(
                    actor="SentinelAI-Watchdog",
                    action="ai_escalated_to_human",
                    details=reason,
                )
            )

        if analysis.requires_human_approval:
            record.status = IncidentStatus.AWAITING_APPROVAL
            record.approval = ApprovalState(
                required=True,
                status=ApprovalDecision.PENDING,
                proposed_action=analysis.critical_action_proposed,
            )
            record.audit_log.append(
                AuditLogEntry(
                    actor="SentinelAI-Agent",
                    action="human_approval_requested",
                    details=f"Paused for human approval: {analysis.critical_action_proposed}",
                )
            )
        else:
            ticket = TicketRecord.model_validate(agent_result["ticket"])
            record.ticket = ticket
            record.status = IncidentStatus.TICKET_CREATED
            await self.repo.create_ticket(ticket)
            record.audit_log.append(
                AuditLogEntry(
                    actor="SentinelAI-Agent",
                    action="ticket_created",
                    details=f"Created ticket {ticket.ticket_id} assigned to {ticket.assigned_team}.",
                )
            )

        self.logger.info(
            "Processed incident %s -> status=%s severity=%s",
            incident_id,
            record.status.value,
            analysis.severity.value,
        )
        saved = await self.repo.save_incident(record)
        if analysis.requires_human_approval:
            await self.notifications.notify(
                event_type="CRITICAL_APPROVAL_REQUIRED",
                severity=analysis.severity.value,
                incident_id=incident_id,
                title=payload.title,
                message=f"Human approval needed: {analysis.critical_action_proposed}",
            )
        elif record.ticket is not None:
            await self.notifications.notify(
                event_type="TICKET_CREATED",
                severity=analysis.severity.value,
                incident_id=incident_id,
                title=payload.title,
                message=f"Ticket {record.ticket.ticket_id} assigned to {record.ticket.assigned_team}.",
            )
        return saved

    async def process_approval(
        self, incident_id: str, payload: ApprovalActionRequest
    ) -> Optional[IncidentRecord]:
        record = await self.repo.get_incident(incident_id)
        if record is None:
            return None

        if record.status != IncidentStatus.AWAITING_APPROVAL:
            raise ValueError(
                f"Incident {incident_id} is in status '{record.status.value}', not awaiting approval."
            )
        if payload.decision not in {ApprovalDecision.APPROVED, ApprovalDecision.REJECTED}:
            raise ValueError("Decision must be 'approved' or 'rejected'.")

        ticket_data: Optional[dict] = None
        try:
            resumed = await asyncio.to_thread(
                self.agent.resume_after_approval,
                incident_id=incident_id,
                decision=payload.decision,
                reviewer=payload.reviewer,
                comment=payload.comment,
            )
            ticket_data = resumed.get("ticket")
        except Exception as exc:
            self.logger.warning(
                "LangGraph resume fallback triggered for %s (%s)", incident_id, exc
            )
            if payload.decision == ApprovalDecision.APPROVED and record.analysis:
                priority_map = {
                    SeverityLevel.CRITICAL: "P1 - Critical",
                    SeverityLevel.HIGH: "P2 - High",
                    SeverityLevel.MEDIUM: "P3 - Medium",
                    SeverityLevel.LOW: "P4 - Low",
                }
                ticket_data = TicketRecord(
                    ticket_id=f"TKT-{uuid.uuid4().hex[:8].upper()}",
                    incident_id=incident_id,
                    title=f"[{record.analysis.severity.value.upper()}] {record.title}",
                    priority=priority_map[record.analysis.severity],
                    assigned_team=record.analysis.assigned_team,
                    status="open",
                    recommended_actions=record.analysis.recommended_actions,
                ).model_dump(mode="python")

        record.approval = ApprovalState(
            required=True,
            status=payload.decision,
            proposed_action=record.approval.proposed_action,
            reviewer=payload.reviewer,
            comment=payload.comment,
            reviewed_at=datetime.now(timezone.utc),
        )

        if payload.decision == ApprovalDecision.APPROVED and ticket_data:
            ticket = TicketRecord.model_validate(ticket_data)
            record.ticket = ticket
            record.status = IncidentStatus.TICKET_CREATED
            await self.repo.create_ticket(ticket)
            record.audit_log.append(
                AuditLogEntry(
                    actor=payload.reviewer,
                    action="critical_action_approved",
                    details=(
                        f"Approved critical action. Ticket {ticket.ticket_id} created "
                        f"and assigned to {ticket.assigned_team}."
                    ),
                )
            )
        else:
            record.status = IncidentStatus.REJECTED
            record.audit_log.append(
                AuditLogEntry(
                    actor=payload.reviewer,
                    action="critical_action_rejected",
                    details=payload.comment or "Critical action rejected by reviewer.",
                )
            )

        saved = await self.repo.save_incident(record)
        await self.notifications.notify(
            event_type="APPROVAL_DECISION",
            severity=record.analysis.severity.value if record.analysis else "unknown",
            incident_id=incident_id,
            title=record.title,
            message=f"{payload.decision.value.upper()} by {payload.reviewer}",
        )
        return saved

    async def update_status(
        self, incident_id: str, payload: IncidentStatusUpdate
    ) -> Optional[IncidentRecord]:
        record = await self.repo.get_incident(incident_id)
        if record is None:
            return None

        allowed = _VALID_STATUS_TRANSITIONS.get(record.status, set())
        if payload.status != record.status and payload.status not in allowed:
            raise ValueError(
                f"Invalid status transition from '{record.status.value}' to '{payload.status.value}'."
            )

        old_status = record.status.value
        record.status = payload.status
        if record.ticket:
            if payload.status in {IncidentStatus.RESOLVED, IncidentStatus.CLOSED}:
                record.ticket.status = payload.status.value
            elif payload.status == IncidentStatus.IN_PROGRESS:
                record.ticket.status = "in_progress"
            await self.repo.create_ticket(record.ticket)

        record.audit_log.append(
            AuditLogEntry(
                actor=payload.updated_by,
                action="status_updated",
                details=f"Status changed from '{old_status}' to '{payload.status.value}'. "
                + (payload.notes or ""),
            )
        )
        return await self.repo.save_incident(record)

    async def query_rag(self, query: str, top_k: int = 4) -> RAGQueryResponse:
        procedures = await asyncio.to_thread(self.rag.retrieve, query, top_k)
        guidance = await asyncio.to_thread(
            self.rag.synthesize_guidance, query, procedures
        )
        return RAGQueryResponse(
            query=query,
            procedures=procedures,
            synthesized_guidance=guidance,
        )

    async def list_sops(self) -> list[SOPDocumentSummary]:
        return await asyncio.to_thread(self.rag.list_documents)

    async def add_sop(self, payload: SOPDocumentCreate) -> SOPDocumentSummary:
        return await asyncio.to_thread(
            self.rag.add_document, payload.filename, payload.title, payload.content
        )

    async def reindex_sops(self) -> int:
        return await asyncio.to_thread(self.rag.ingest_documents, True)

    async def get_analytics(self) -> AnalyticsSummary:
        sops = await self.list_sops()
        return await self.repo.get_analytics(sop_documents=len(sops))

    async def recover_stuck_analyzing(self) -> int:
        """Escalate any orphaned 'analyzing' incidents from prior crashes to human review."""
        stuck = await self.repo.list_incidents(status=IncidentStatus.ANALYZING, limit=200)
        for rec in stuck:
            rec.status = IncidentStatus.AWAITING_APPROVAL
            rec.approval = ApprovalState(
                required=True,
                status=ApprovalDecision.PENDING,
                proposed_action="Previous AI analysis did not complete; manual human review required.",
            )
            if rec.analysis is None:
                rec.analysis = AIAnalysisResult(
                    category=IncidentCategory.OPERATIONAL,
                    severity=SeverityLevel.HIGH,
                    confidence=0.0,
                    summary="Escalated to human review after incomplete AI analysis.",
                    reasoning="Recovered from 'analyzing' state on startup.",
                    requires_human_approval=True,
                    critical_action_proposed=rec.approval.proposed_action,
                )
            rec.audit_log.append(
                AuditLogEntry(
                    actor="SentinelAI-Watchdog",
                    action="recovered_to_human_review",
                    details="Incident was stuck in 'analyzing' and was escalated to human approval.",
                )
            )
            await self.repo.save_incident(rec)
        return len(stuck)
