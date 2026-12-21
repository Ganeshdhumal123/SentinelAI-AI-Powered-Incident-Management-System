"""End-to-end tests for SentinelAI RAG pipeline, LangGraph HITL agent, and FastAPI APIs."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.rag.pipeline import SafetyRAGPipeline


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        use_in_memory_db=True,
        google_api_key="",
        chroma_persist_dir=str(tmp_path / "chroma_db"),
        safety_docs_dir=str(Path(__file__).resolve().parent.parent / "data" / "safety_docs"),
        rag_top_k=3,
    )


@pytest.fixture()
def client(test_settings: Settings):
    app = create_app(custom_settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client


def test_rag_ingest_and_retrieve(test_settings: Settings):
    rag = SafetyRAGPipeline(test_settings)
    count = rag.ingest_documents(force_reindex=True)
    assert count >= 5

    chem_results = rag.retrieve("acid chemical spill in laboratory floor drain", top_k=2)
    assert len(chem_results) >= 1
    assert any("chemical" in r.source.lower() for r in chem_results)

    cyber_results = rag.retrieve("ransomware credential compromise lateral movement", top_k=2)
    assert len(cyber_results) >= 1
    assert any("cybersecurity" in r.source.lower() for r in cyber_results)


def test_health_endpoint(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["database_backend"] == "in-memory"


def test_low_severity_incident_auto_creates_ticket(client: TestClient):
    res = client.post(
        "/api/incidents",
        json={
            "title": "Minor phishing email reported",
            "description": "An employee received a suspicious phishing email and reported it without clicking.",
            "reporter": "Jane Doe",
            "location": "HQ Floor 3",
            "affected_system": "corporate-email",
        },
    )
    assert res.status_code == 201
    data = res.json()
    assert data["status"] == "ticket_created"
    assert data["analysis"]["requires_human_approval"] is False
    assert data["ticket"] is not None
    assert data["ticket"]["ticket_id"].startswith("TKT-")


def test_critical_incident_hitl_approval_flow(client: TestClient):
    # 1. Submit critical incident -> should pause for human approval
    submit_res = client.post(
        "/api/incidents",
        json={
            "title": "Active ransomware and data exfiltration on prod-db",
            "description": "Critical ransomware encryption detected on production database with suspected PII exfiltration.",
            "reporter": "SOC Analyst",
            "location": "US-East",
            "affected_system": "prod-db-01",
        },
    )
    assert submit_res.status_code == 201
    incident = submit_res.json()
    inc_id = incident["incident_id"]

    assert incident["status"] == "awaiting_approval"
    assert incident["analysis"]["severity"] == "critical"
    assert incident["analysis"]["requires_human_approval"] is True
    assert incident["ticket"] is None

    # 2. Approve critical action -> resumes LangGraph and creates ticket
    approve_res = client.post(
        f"/api/incidents/{inc_id}/approve",
        json={
            "decision": "approved",
            "reviewer": "CISO",
            "comment": "Authorized immediate host quarantine and credential rotation.",
        },
    )
    assert approve_res.status_code == 200
    approved = approve_res.json()
    assert approved["status"] == "ticket_created"
    assert approved["approval"]["status"] == "approved"
    assert approved["ticket"] is not None
    assert approved["ticket"]["priority"].startswith("P1")

    # 3. Update status to resolved
    status_res = client.patch(
        f"/api/incidents/{inc_id}/status",
        json={"status": "resolved", "updated_by": "SOC Lead", "notes": "Contained and restored."},
    )
    assert status_res.status_code == 200
    resolved = status_res.json()
    assert resolved["status"] == "resolved"
    assert resolved["ticket"]["status"] == "resolved"


def test_critical_incident_rejection_flow(client: TestClient):
    submit_res = client.post(
        "/api/incidents",
        json={
            "title": "Toxic chemical spill near loading dock",
            "description": "Critical toxic solvent spill exceeding 10 liters near warehouse floor drain.",
            "reporter": "Safety Officer",
            "location": "Warehouse B",
        },
    )
    assert submit_res.status_code == 201
    inc_id = submit_res.json()["incident_id"]
    assert submit_res.json()["status"] == "awaiting_approval"

    reject_res = client.post(
        f"/api/incidents/{inc_id}/approve",
        json={
            "decision": "rejected",
            "reviewer": "EHS Director",
            "comment": "False alarm drill confirmed by floor supervisor.",
        },
    )
    assert reject_res.status_code == 200
    rejected = reject_res.json()
    assert rejected["status"] == "rejected"
    assert rejected["ticket"] is None


def test_rag_query_endpoint(client: TestClient):
    res = client.post(
        "/api/rag/query",
        json={"query": "What should we do during a production database outage?", "top_k": 3},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["procedures"]) >= 1
    assert data["synthesized_guidance"]
