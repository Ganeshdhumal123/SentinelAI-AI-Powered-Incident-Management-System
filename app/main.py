"""FastAPI application entrypoint for SentinelAI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent.incident_agent import IncidentAgent
from app.api.routes import router as api_router
from app.core.config import Settings, get_settings
from app.db.repository import IncidentRepository
from app.rag.pipeline import SafetyRAGPipeline
from app.services.incident_service import IncidentService
from app.services.notifications import NotificationService

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Application factory for SentinelAI."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repo = IncidentRepository(settings)
        await repo.connect()

        rag = SafetyRAGPipeline(settings)
        rag.ingest_documents(force_reindex=False)

        agent = IncidentAgent(settings, rag)
        notifications = NotificationService(settings)
        service = IncidentService(repo, rag, agent, notifications)
        await service.recover_stuck_analyzing()
        app.state.incident_service = service
        try:
            yield
        finally:
            await repo.close()

    app = FastAPI(
        title="SentinelAI – AI-Powered Incident Management System",
        description=(
            "Submit, analyze, and track incidents with Gemini LLM + LangGraph, "
            "ChromaDB + LangChain RAG, FastAPI, MongoDB, and human-in-the-loop approvals."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_dashboard():
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()
