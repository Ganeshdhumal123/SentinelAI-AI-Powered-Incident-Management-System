"""FastAPI REST API routes for SentinelAI."""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.core.security import (
    AuthenticatedUser,
    LoginRequest,
    TokenResponse,
    UserRole,
    authenticate_user,
    create_access_token,
    get_current_user,
    require_roles,
)
from app.models.schemas import (
    AnalyticsSummary,
    ApprovalActionRequest,
    IncidentCategory,
    IncidentCreate,
    IncidentRecord,
    IncidentStatus,
    IncidentStatusUpdate,
    RAGQueryRequest,
    RAGQueryResponse,
    SOPDocumentCreate,
    SOPDocumentSummary,
    TicketRecord,
)
from app.services.incident_service import IncidentService
from app.services.notifications import NotificationEvent

router = APIRouter(prefix="/api", tags=["SentinelAI"])


def get_service(request: Request) -> IncidentService:
    return request.app.state.incident_service


@router.post("/auth/login", response_model=TokenResponse)
async def login(payload: LoginRequest, request: Request) -> TokenResponse:
    """Authenticate and issue a signed JWT bearer token."""
    user = authenticate_user(payload.email, payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    settings = request.app.state.incident_service.repo.settings
    token = create_access_token(user, settings.jwt_secret)
    return TokenResponse(access_token=token, user=user)


@router.get("/auth/me", response_model=AuthenticatedUser)
async def current_user(
    user: AuthenticatedUser = Depends(get_current_user),
) -> AuthenticatedUser:
    """Return the currently authenticated user profile."""
    return user


@router.get("/notifications", response_model=list[NotificationEvent])
async def list_notifications(
    limit: int = Query(default=30, ge=1, le=100),
    service: IncidentService = Depends(get_service),
) -> list[NotificationEvent]:
    """List recent incident alert notifications."""
    return service.notifications.list_recent(limit=limit)


@router.get("/health")
async def health_check(request: Request) -> dict:
    service: IncidentService = request.app.state.incident_service
    return {
        "status": "healthy",
        "app": service.repo.settings.app_name,
        "database_backend": service.repo.backend_name,
        "llm_mode": "gemini" if service.repo.settings.google_api_key.strip() else "local-fallback",
        "embedding_provider": service.rag.embedding_provider,
    }


@router.get("/analytics", response_model=AnalyticsSummary)
async def get_analytics(
    service: IncidentService = Depends(get_service),
) -> AnalyticsSummary:
    """Return aggregated incident, ticket, and SOP metrics."""
    return await service.get_analytics()


@router.post(
    "/incidents",
    response_model=IncidentRecord,
    status_code=status.HTTP_201_CREATED,
)
async def submit_incident(
    payload: IncidentCreate,
    service: IncidentService = Depends(get_service),
) -> IncidentRecord:
    """Submit a new incident for RAG-augmented AI triage and ticket creation."""
    return await service.submit_incident(payload)


@router.get("/incidents", response_model=list[IncidentRecord])
async def list_incidents(
    incident_status: Optional[IncidentStatus] = Query(default=None, alias="status"),
    severity: Optional[str] = Query(default=None),
    category: Optional[IncidentCategory] = Query(default=None),
    q: Optional[str] = Query(default=None, description="Search incident ID, title, description, or reporter"),
    limit: int = Query(default=50, ge=1, le=200),
    service: IncidentService = Depends(get_service),
) -> list[IncidentRecord]:
    """List incidents with optional status, severity, category, and keyword filters."""
    return await service.repo.list_incidents(
        status=incident_status,
        severity=severity,
        category=category,
        search=q,
        limit=limit,
    )


@router.get("/incidents/{incident_id}", response_model=IncidentRecord)
async def get_incident(
    incident_id: str,
    service: IncidentService = Depends(get_service),
) -> IncidentRecord:
    """Fetch a single incident by ID."""
    record = await service.repo.get_incident(incident_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found.")
    return record


@router.post("/incidents/{incident_id}/approve", response_model=IncidentRecord)
async def approve_or_reject_incident(
    incident_id: str,
    payload: ApprovalActionRequest,
    user: AuthenticatedUser = Depends(require_roles(UserRole.COMMANDER, UserRole.ADMIN)),
    service: IncidentService = Depends(get_service),
) -> IncidentRecord:
    """Approve or reject a critical action (requires Commander or Admin role)."""
    if not payload.reviewer.strip():
        payload.reviewer = user.name
    try:
        record = await service.process_approval(incident_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if record is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found.")
    return record


@router.patch("/incidents/{incident_id}/status", response_model=IncidentRecord)
async def update_incident_status(
    incident_id: str,
    payload: IncidentStatusUpdate,
    _user: AuthenticatedUser = Depends(
        require_roles(UserRole.OPERATOR, UserRole.COMMANDER, UserRole.ADMIN)
    ),
    service: IncidentService = Depends(get_service),
) -> IncidentRecord:
    """Update an incident's operational status."""
    try:
        record = await service.update_status(incident_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if record is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found.")
    return record


@router.get("/tickets", response_model=list[TicketRecord])
async def list_tickets(
    limit: int = Query(default=50, ge=1, le=200),
    service: IncidentService = Depends(get_service),
) -> list[TicketRecord]:
    """List automated incident tickets."""
    return await service.repo.list_tickets(limit=limit)


@router.get("/rag/documents", response_model=list[SOPDocumentSummary])
async def list_safety_documents(
    service: IncidentService = Depends(get_service),
) -> list[SOPDocumentSummary]:
    """List all safety SOP documents indexed in ChromaDB."""
    return await service.list_sops()


@router.post(
    "/rag/documents",
    response_model=SOPDocumentSummary,
    status_code=status.HTTP_201_CREATED,
)
async def upload_safety_document(
    payload: SOPDocumentCreate,
    _user: AuthenticatedUser = Depends(
        require_roles(UserRole.OPERATOR, UserRole.COMMANDER, UserRole.ADMIN)
    ),
    service: IncidentService = Depends(get_service),
) -> SOPDocumentSummary:
    """Add a new safety SOP document and re-index ChromaDB."""
    return await service.add_sop(payload)


@router.post("/rag/query", response_model=RAGQueryResponse)
async def query_safety_procedures(
    payload: RAGQueryRequest,
    service: IncidentService = Depends(get_service),
) -> RAGQueryResponse:
    """Query the ChromaDB safety procedures knowledge base directly."""
    return await service.query_rag(payload.query, top_k=payload.top_k)


@router.post("/rag/reindex")
async def reindex_safety_docs(
    _user: AuthenticatedUser = Depends(
        require_roles(UserRole.OPERATOR, UserRole.COMMANDER, UserRole.ADMIN)
    ),
    service: IncidentService = Depends(get_service),
) -> dict:
    """Re-ingest safety SOP documents into ChromaDB."""
    count = await service.reindex_sops()
    return {"status": "reindexed", "chunks_indexed": count}
