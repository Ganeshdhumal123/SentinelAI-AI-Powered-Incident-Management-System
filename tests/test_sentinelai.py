"""End-to-end tests for SentinelAI RAG pipeline, LangGraph HITL agent, RBAC, notifications, and FastAPI APIs."""

from __future__ import annotations

import shutil
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.agent.incident_agent import IncidentAgent
from app.core.config import Settings
from app.db.repository import IncidentRepository
from app.main import create_app
from app.models.schemas import ApprovalDecision, IncidentRecord
from app.rag.pipeline import SafetyRAGPipeline


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    docs_copy = tmp_path / "safety_docs"
    src_docs = Path(__file__).resolve().parent.parent / "data" / "safety_docs"
    shutil.copytree(src_docs, docs_copy)
    return Settings(
        use_in_memory_db=True,
        auth_enabled=True,
        jwt_secret="test-jwt-secret",
        google_api_key="",
        chroma_persist_dir=str(tmp_path / "chroma_db"),
        safety_docs_dir=str(docs_copy),
        rag_top_k=3,
    )


@pytest.fixture()
def client(test_settings: Settings):
    app = create_app(custom_settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client


def _auth_headers(client: TestClient, email: str, password: str) -> dict[str, str]:
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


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


def test_critical_incident_hitl_approval_rbac_and_notifications(client: TestClient):
    commander_headers = _auth_headers(client, "commander@sentinelai.local", "commander123")
    reporter_headers = _auth_headers(client, "reporter@sentinelai.local", "reporter123")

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

    # Notification should be recorded for awaiting approval
    notif_res = client.get("/api/notifications")
    assert notif_res.status_code == 200
    assert any(
        n["incident_id"] == inc_id and n["event_type"] == "CRITICAL_APPROVAL_REQUIRED"
        for n in notif_res.json()
    )

    # RBAC: Unauthenticated -> 401; Reporter -> 403
    assert (
        client.post(
            f"/api/incidents/{inc_id}/approve",
            json={"decision": "approved", "reviewer": "Anon"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            f"/api/incidents/{inc_id}/approve",
            headers=reporter_headers,
            json={"decision": "approved", "reviewer": "Reporter"},
        ).status_code
        == 403
    )

    # Cannot jump directly from awaiting_approval to resolved without approval
    bad_transition = client.patch(
        f"/api/incidents/{inc_id}/status",
        headers=commander_headers,
        json={"status": "resolved", "updated_by": "SOC Lead"},
    )
    assert bad_transition.status_code == 400

    # Approve critical action as Commander -> resumes LangGraph and creates ticket
    approve_res = client.post(
        f"/api/incidents/{inc_id}/approve",
        headers=commander_headers,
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

    # Update status to resolved
    status_res = client.patch(
        f"/api/incidents/{inc_id}/status",
        headers=commander_headers,
        json={"status": "resolved", "updated_by": "SOC Lead", "notes": "Contained and restored."},
    )
    assert status_res.status_code == 200
    resolved = status_res.json()
    assert resolved["status"] == "resolved"
    assert resolved["ticket"]["status"] == "resolved"


def test_critical_incident_rejection_flow(client: TestClient):
    commander_headers = _auth_headers(client, "commander@sentinelai.local", "commander123")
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
        headers=commander_headers,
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


def test_rag_query_and_dynamic_sop_upload(client: TestClient):
    operator_headers = _auth_headers(client, "operator@sentinelai.local", "operator123")
    docs_res = client.get("/api/rag/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()) == 5

    upload_res = client.post(
        "/api/rag/documents",
        headers=operator_headers,
        json={
            "filename": "drone_battery_sop.md",
            "title": "SOP-006: Lithium Battery Thermal Runaway Procedure",
            "content": "## Immediate Steps\n1. Submerge overheating lithium battery pack in sand bucket.\n2. Evacuate smoke zone.",
        },
    )
    assert upload_res.status_code == 201
    assert upload_res.json()["filename"] == "drone_battery_sop.md"

    res = client.post(
        "/api/rag/query",
        json={"query": "lithium battery thermal runaway sand bucket", "top_k": 3},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["procedures"]) >= 1
    assert any(p["source"] == "drone_battery_sop.md" for p in data["procedures"])


def test_analytics_and_search_filters(client: TestClient):
    client.post(
        "/api/incidents",
        json={
            "title": "Minor phishing email in marketing",
            "description": "Phishing email reported by marketing team member with no click.",
            "reporter": "Sam Lee",
            "location": "Remote",
        },
    )
    client.post(
        "/api/incidents",
        json={
            "title": "Production outage on payment gateway",
            "description": "Critical complete outage affecting all checkout transactions.",
            "reporter": "SRE OnCall",
            "location": "EU-West",
        },
    )

    analytics_res = client.get("/api/analytics")
    assert analytics_res.status_code == 200
    stats = analytics_res.json()
    assert stats["total_incidents"] == 2
    assert stats["awaiting_approval"] == 1
    assert stats["tickets_created"] == 1
    assert stats["sop_documents"] == 5

    search_res = client.get("/api/incidents", params={"q": "payment gateway"})
    assert search_res.status_code == 200
    assert len(search_res.json()) == 1
    assert "payment gateway" in search_res.json()[0]["title"].lower()


async def test_local_json_persistence_across_restarts(tmp_path: Path):
    store_file = tmp_path / "local_store.json"
    settings = Settings(
        use_in_memory_db=False,
        mongodb_uri="mongodb://127.0.0.1:29999",
        local_db_path=str(store_file),
    )

    repo1 = IncidentRepository(settings)
    await repo1.connect()
    assert repo1.backend_name == "local-json"
    await repo1.create_incident(
        IncidentRecord(
            incident_id="INC-PERSIST1",
            title="Test Persistence",
            description="Verifying local JSON fallback persists across restarts.",
            reporter="Tester",
        )
    )
    await repo1.close()

    repo2 = IncidentRepository(settings)
    await repo2.connect()
    loaded = await repo2.get_incident("INC-PERSIST1")
    assert loaded is not None
    assert loaded.title == "Test Persistence"
    await repo2.close()


def test_persistent_langgraph_checkpointer_across_agent_restarts(tmp_path: Path):
    docs_copy = tmp_path / "safety_docs"
    shutil.copytree(Path(__file__).resolve().parent.parent / "data" / "safety_docs", docs_copy)
    settings = Settings(
        use_in_memory_db=False,
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        safety_docs_dir=str(docs_copy),
    )
    rag = SafetyRAGPipeline(settings)

    # Agent 1 pauses on critical incident
    agent1 = IncidentAgent(settings, rag)
    agent1.run_initial_analysis(
        {
            "incident_id": "INC-CKPT1",
            "title": "Critical database ransomware",
            "description": "Critical ransomware encryption on production server.",
            "location": "US-East",
            "affected_system": "db-01",
        }
    )

    # Agent 2 (new instance simulating server restart) resumes the exact LangGraph checkpoint
    agent2 = IncidentAgent(settings, rag)
    resumed = agent2.resume_after_approval(
        incident_id="INC-CKPT1",
        decision=ApprovalDecision.APPROVED,
        reviewer="CISO",
        comment="Resumed after restart",
    )
    assert resumed["final_status"] == "ticket_created"
    assert resumed["ticket"] is not None


def test_ai_timeout_escalates_to_human_approval(tmp_path: Path):
    import time

    docs_copy = tmp_path / "safety_docs"
    shutil.copytree(Path(__file__).resolve().parent.parent / "data" / "safety_docs", docs_copy)
    settings = Settings(
        use_in_memory_db=True,
        auth_enabled=True,
        ai_timeout_seconds=0.1,
        chroma_persist_dir=str(tmp_path / "chroma"),
        safety_docs_dir=str(docs_copy),
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as tc:
        # Simulate slow AI agent exceeding ai_timeout_seconds=0.1s
        def slow_agent(_state):
            time.sleep(0.5)
            return {}

        app.state.incident_service.agent.run_initial_analysis = slow_agent
        res = tc.post(
            "/api/incidents",
            json={
                "title": "Slow AI timeout test",
                "description": "Testing that slow AI analysis escalates to human approval.",
                "reporter": "Tester",
            },
        )
        assert res.status_code == 201
        body = res.json()
        assert body["status"] == "awaiting_approval"
        assert body["approval"]["required"] is True
        assert "time limit" in body["analysis"]["summary"].lower()

