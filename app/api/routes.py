"""FastAPI REST API routes for SentinelAI."""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.models.schemas import (
    ApprovalActionRequest,
    IncidentCreate,
    IncidentRecord,
    IncidentStatus,
    IncidentStatusUpdate,
    RAGQueryRequest,
    RAGQueryResponse,
    TicketRecord,
)
from app.services.incident_service import IncidentService

router = APIRouter(prefix="/api", tags=["SentinelAI"])


def get_service(request: Request) -> IncidentService:
    return request.app.state.incident_service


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
    limit: int = Query(default=50, ge=1, le=200),
    service: IncidentService = Depends(get_service),
) -> list[IncidentRecord]:
    """List incidents with optional status and severity filters."""
    return await service.repo.list_incidents(
        status=incident_status, severity=severity, limit=limit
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
    service: IncidentService = Depends(get_service),
) -> IncidentRecord:
    """Approve or reject a critical action for an incident awaiting human review."""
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
    service: IncidentService = Depends(get_service),
) -> IncidentRecord:
    """Update an incident's operational status."""
    record = await service.update_status(incident_id, payload)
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


@router.post("/rag/query", response_model=RAGQueryResponse)
async def query_safety_procedures(
    payload: RAGQueryRequest,
    service: IncidentService = Depends(get_service),
) -> RAGQueryResponse:
    """Query the ChromaDB safety procedures knowledge base directly."""
    return await service.query_rag(payload.query, top_k=payload.top_k)


@router.post("/rag/reindex")
async def reindex_safety_docs(
    service: IncidentService = Depends(get_service),
) -> dict:
    """Re-ingest safety SOP documents into ChromaDB."""
    count = service.rag.ingest_documents(force_reindex=True)
    return {"status": "reindexed", "chunks_indexed": count}
