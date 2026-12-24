# SentinelAI – AI-Powered Incident Management System

SentinelAI is an AI-powered incident management platform for submitting, analyzing, and tracking operational, security, infrastructure, and workplace safety incidents.

It combines **Google Gemini** and **LangGraph** for agentic triage and **human-in-the-loop (HITL)** critical action approvals, a **LangChain + ChromaDB** Retrieval-Augmented Generation (RAG) pipeline over safety SOPs, and a **FastAPI + MongoDB** backend with a live web dashboard.

## Architecture

```mermaid
flowchart LR
    U[User / Dashboard] -->|POST /api/incidents| API[FastAPI REST API]
    API --> LG[LangGraph Agent]
    LG --> RAG[LangChain + ChromaDB RAG]
    RAG -->|Safety SOPs| LG
    LG -->|Gemini LLM Triage| DEC{High / Critical?}
    DEC -->|No| TKT[Auto-Create Ticket]
    DEC -->|Yes| HITL[Human Approval Gate]
    HITL -->|Approved| TKT
    HITL -->|Rejected| REJ[Mark Rejected]
    TKT --> DB[(MongoDB)]
    REJ --> DB
```

## Key Features
- **Agentic Incident Triage (LangGraph + Gemini)**: Automatically classifies incident category, assesses severity (`low`, `medium`, `high`, `critical`), assigns the responsible team, and recommends response steps.
- **Safety SOP RAG Pipeline (LangChain + ChromaDB)**: Indexes safety & incident response documents (`data/safety_docs/`) and retrieves relevant procedures for every incident and direct `/api/rag/query` lookups.
- **Human-in-the-Loop (HITL) Gate**: Uses LangGraph `interrupt()` checkpoints to pause `high` and `critical` incidents until a human reviewer approves or rejects the proposed critical action.
- **FastAPI + MongoDB**: Async REST APIs with full incident lifecycle tracking, automated ticket creation, and immutable audit logs (with automatic in-memory fallback for local testing without MongoDB).
- **Interactive Dashboard**: Built-in web UI at `/` for submitting incidents, reviewing RAG SOPs, approving/rejecting critical actions, and searching the knowledge base.

## Project Structure

```text
sentinelai/
├── app/
│   ├── agent/          # LangGraph state machine & Gemini triage agent
│   ├── api/            # FastAPI REST endpoints
│   ├── core/           # Pydantic settings & configuration
│   ├── db/             # Async MongoDB repository (+ in-memory fallback)
│   ├── models/         # Pydantic schemas for incidents, tickets, approvals
│   ├── rag/            # LangChain + ChromaDB ingestion & retrieval pipeline
│   ├── services/       # Business logic orchestration
│   └── main.py         # FastAPI app entrypoint
├── data/safety_docs/   # Markdown SOP playbooks indexed into ChromaDB
├── frontend/           # Single-page incident command center UI
├── tests/              # Pytest end-to-end test suite
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Quick Start

### 1. Local Python Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` to enable live Gemini LLM classification & embeddings (if omitted, SentinelAI runs in deterministic local fallback mode so you can test all flows offline).

Run the server:
```bash
uvicorn app.main:app --reload
```
Open:
- Dashboard: `http://localhost:8000/`
- Swagger API Docs: `http://localhost:8000/docs`

### 2. Docker Compose (FastAPI + MongoDB)
```bash
docker compose up --build
```

### 3. Run Tests
```bash
pytest -v
```

## REST API Endpoints
- `GET /api/health` – Service health, DB backend, and LLM/RAG mode
- `GET /api/analytics` – Aggregated incident, ticket, SOP, and AI confidence metrics
- `POST /api/incidents` – Submit an incident for AI triage & RAG retrieval
- `GET /api/incidents` – List incidents (filterable by `status`, `severity`, `category`, and keyword `q`)
- `GET /api/incidents/{incident_id}` – Get full incident details, SOPs, and audit log
- `POST /api/incidents/{incident_id}/approve` – Approve or reject a critical action (`approved` / `rejected`)
- `PATCH /api/incidents/{incident_id}/status` – Update incident status (`in_progress`, `resolved`, `closed`) with lifecycle validation
- `GET /api/tickets` – List generated tickets
- `GET /api/rag/documents` – List indexed safety SOP documents
- `POST /api/rag/documents` – Upload a new safety SOP document and re-index ChromaDB
- `POST /api/rag/query` – Query safety SOPs directly via ChromaDB hybrid search
- `POST /api/rag/reindex` – Force re-ingestion of `data/safety_docs/`
