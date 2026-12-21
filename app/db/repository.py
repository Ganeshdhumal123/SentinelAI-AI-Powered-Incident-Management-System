"""MongoDB repository with an in-memory fallback for testing and local dev."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import Settings
from app.models.schemas import (
    AuditLogEntry,
    IncidentRecord,
    IncidentStatus,
    TicketRecord,
)


class IncidentRepository:
    """Async repository for incidents and tickets backed by MongoDB or in-memory store."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Optional[AsyncIOMotorClient] = None
        self._db: Optional[AsyncIOMotorDatabase] = None
        self._in_memory_incidents: dict[str, dict] = {}
        self._in_memory_tickets: dict[str, dict] = {}
        self._use_memory = settings.use_in_memory_db

    async def connect(self) -> None:
        """Initialize MongoDB connection unless in-memory mode is enabled."""
        if self._use_memory:
            return
        try:
            self._client = AsyncIOMotorClient(
                self.settings.mongodb_uri,
                serverSelectionTimeoutMS=3000,
            )
            await self._client.admin.command("ping")
            self._db = self._client[self.settings.mongodb_db_name]
            await self._db["incidents"].create_index("incident_id", unique=True)
            await self._db["incidents"].create_index("status")
            await self._db["tickets"].create_index("ticket_id", unique=True)
        except Exception:
            # Fall back to in-memory storage if MongoDB is unreachable in local dev
            self._use_memory = True
            self._client = None
            self._db = None

    async def close(self) -> None:
        """Close MongoDB client connection."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None

    @property
    def backend_name(self) -> str:
        return "in-memory" if self._use_memory else "mongodb"

    async def create_incident(self, incident: IncidentRecord) -> IncidentRecord:
        doc = incident.model_dump(mode="python")
        if self._use_memory or self._db is None:
            self._in_memory_incidents[incident.incident_id] = doc
        else:
            await self._db["incidents"].insert_one(doc)
        return incident

    async def get_incident(self, incident_id: str) -> Optional[IncidentRecord]:
        if self._use_memory or self._db is None:
            doc = self._in_memory_incidents.get(incident_id)
        else:
            doc = await self._db["incidents"].find_one(
                {"incident_id": incident_id}, {"_id": 0}
            )
        return IncidentRecord.model_validate(doc) if doc else None

    async def list_incidents(
        self,
        status: Optional[IncidentStatus] = None,
        severity: Optional[str] = None,
        limit: int = 50,
    ) -> list[IncidentRecord]:
        query: dict = {}
        if status is not None:
            query["status"] = status.value
        if severity is not None:
            query["analysis.severity"] = severity

        if self._use_memory or self._db is None:
            docs = list(self._in_memory_incidents.values())
            if status is not None:
                docs = [d for d in docs if d.get("status") == status.value]
            if severity is not None:
                docs = [
                    d
                    for d in docs
                    if (d.get("analysis") or {}).get("severity") == severity
                ]
            docs.sort(key=lambda d: d["created_at"], reverse=True)
            return [IncidentRecord.model_validate(d) for d in docs[:limit]]

        cursor = (
            self._db["incidents"]
            .find(query, {"_id": 0})
            .sort("created_at", -1)
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
        return [IncidentRecord.model_validate(d) for d in docs]

    async def save_incident(self, incident: IncidentRecord) -> IncidentRecord:
        incident.updated_at = datetime.now(timezone.utc)
        doc = incident.model_dump(mode="python")
        if self._use_memory or self._db is None:
            self._in_memory_incidents[incident.incident_id] = doc
        else:
            await self._db["incidents"].replace_one(
                {"incident_id": incident.incident_id},
                doc,
                upsert=True,
            )
        return incident

    async def create_ticket(self, ticket: TicketRecord) -> TicketRecord:
        doc = ticket.model_dump(mode="python")
        if self._use_memory or self._db is None:
            self._in_memory_tickets[ticket.ticket_id] = doc
        else:
            await self._db["tickets"].replace_one(
                {"ticket_id": ticket.ticket_id},
                doc,
                upsert=True,
            )
        return ticket

    async def list_tickets(self, limit: int = 50) -> list[TicketRecord]:
        if self._use_memory or self._db is None:
            docs = list(self._in_memory_tickets.values())
            docs.sort(key=lambda d: d["created_at"], reverse=True)
            return [TicketRecord.model_validate(d) for d in docs[:limit]]

        cursor = (
            self._db["tickets"]
            .find({}, {"_id": 0})
            .sort("created_at", -1)
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
        return [TicketRecord.model_validate(d) for d in docs]

    async def append_audit_log(
        self, incident_id: str, actor: str, action: str, details: str
    ) -> Optional[IncidentRecord]:
        incident = await self.get_incident(incident_id)
        if incident is None:
            return None
        incident.audit_log.append(
            AuditLogEntry(actor=actor, action=action, details=details)
        )
        return await self.save_incident(incident)
