"""Application configuration loaded from environment variables."""

import os
from functools import lru_cache
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central settings for SentinelAI."""

    app_name: str = "SentinelAI"
    app_env: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    # Google Gemini LLM & Embeddings
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "models/text-embedding-004"
    ai_timeout_seconds: float = 15.0

    # MongoDB & Local Persistence Fallback
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "sentinelai"
    use_in_memory_db: bool = False
    local_db_path: str = "./data/local_store.json"
    checkpoint_db_path: str = "./data/langgraph_checkpoints.db"

    # Auth & RBAC
    auth_enabled: bool = True
    jwt_secret: str = "sentinelai-dev-secret-change-in-production"

    # Notifications
    alert_webhook_url: str = ""

    # ChromaDB & RAG
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "safety_procedures"
    safety_docs_dir: str = "./data/safety_docs"
    rag_top_k: int = 4

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _adjust_paths_for_vercel(self) -> "Settings":
        if os.environ.get("VERCEL"):
            if self.chroma_persist_dir.startswith("./"):
                self.chroma_persist_dir = "/tmp/chroma_db"
            if self.local_db_path.startswith("./"):
                self.local_db_path = "/tmp/local_store.json"
            if self.checkpoint_db_path.startswith("./"):
                self.checkpoint_db_path = "/tmp/langgraph_checkpoints.db"
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
