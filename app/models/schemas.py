"""Pydantic schemas for incidents, AI analysis, RAG procedures, tickets, and approvals."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class IncidentCategory(str, Enum):
    SECURITY = "security"
    DATA_BREACH = "data_breach"
    INFRASTRUCTURE = "infrastructure"
    SAFETY_HAZARD = "safety_hazard"
    CHEMICAL_SPILL = "chemical_spill"
    COMPLIANCE = "compliance"
    OPERATIONAL = "operational"


class SeverityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentStatus(str, Enum):
    SUBMITTED = "submitted"
    ANALYZING = "analyzing"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    TICKET_CREATED = "ticket_created"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"


class ApprovalDecision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class IncidentCreate(BaseModel):
    """Payload to submit a new incident."""

    title: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=10, max_length=5000)
    reporter: str = Field(..., min_length=2, max_length=120)
    location: Optional[str] = Field(default="Unspecified", max_length=200)
    affected_system: Optional[str] = Field(default=None, max_length=200)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IncidentStatusUpdate(BaseModel):
    """Payload to update an incident's operational status."""

    status: IncidentStatus
    updated_by: str = Field(..., min_length=2, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=1000)


class ApprovalActionRequest(BaseModel):
    """Human-in-the-loop decision payload for critical actions."""

    decision: ApprovalDecision = Field(..., description="approved or rejected")
    reviewer: str = Field(..., min_length=2, max_length=120)
    comment: Optional[str] = Field(default=None, max_length=1000)


class RetrievedProcedure(BaseModel):
    """A safety procedure snippet retrieved from ChromaDB."""

    source: str
    title: str
    content: str
    relevance_score: float = 0.0


class AIAnalysisResult(BaseModel):
    """Structured output produced by the LangGraph + Gemini agent."""

    category: IncidentCategory
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    reasoning: str
    recommended_actions: list[str] = Field(default_factory=list)
    requires_human_approval: bool = False
    critical_action_proposed: Optional[str] = None
    assigned_team: str = "Incident Response Team"
    retrieved_procedures: list[RetrievedProcedure] = Field(default_factory=list)


class TicketRecord(BaseModel):
    """Automated ticket created for an incident."""

    ticket_id: str
    incident_id: str
    title: str
    priority: str
    assigned_team: str
    status: str = "open"
    recommended_actions: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuditLogEntry(BaseModel):
    """Immutable audit trail entry for incident lifecycle events."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    actor: str
    action: str
    details: str


class ApprovalState(BaseModel):
    """Human approval tracking for critical actions."""

    required: bool = False
    status: ApprovalDecision = ApprovalDecision.PENDING
    proposed_action: Optional[str] = None
    reviewer: Optional[str] = None
    comment: Optional[str] = None
    reviewed_at: Optional[datetime] = None


class IncidentRecord(BaseModel):
    """Complete incident document stored in MongoDB."""

    incident_id: str
    title: str
    description: str
    reporter: str
    location: str = "Unspecified"
    affected_system: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: IncidentStatus = IncidentStatus.SUBMITTED
    analysis: Optional[AIAnalysisResult] = None
    approval: ApprovalState = Field(default_factory=ApprovalState)
    ticket: Optional[TicketRecord] = None
    audit_log: list[AuditLogEntry] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RAGQueryRequest(BaseModel):
    """Direct query against the safety procedures RAG pipeline."""

    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


class RAGQueryResponse(BaseModel):
    """Response from the safety procedures RAG pipeline."""

    query: str
    procedures: list[RetrievedProcedure]
    synthesized_guidance: str


class SOPDocumentCreate(BaseModel):
    """Payload to add a new safety SOP document to the RAG knowledge base."""

    filename: str = Field(..., min_length=3, max_length=100, description="Slug or .md filename")
    title: str = Field(..., min_length=3, max_length=200)
    content: str = Field(..., min_length=20, max_length=50000)


class SOPDocumentSummary(BaseModel):
    """Metadata summary of an indexed safety SOP document."""

    filename: str
    title: str
    size_bytes: int


class AnalyticsSummary(BaseModel):
    """Aggregated operational metrics across incidents, tickets, and SOPs."""

    total_incidents: int
    awaiting_approval: int
    tickets_created: int
    resolved_or_closed: int
    rejected: int
    sop_documents: int
    by_severity: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)
    by_status: dict[str, int] = Field(default_factory=dict)
    avg_ai_confidence: float = 0.0
