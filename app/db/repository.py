"""MongoDB repository with persistent local JSON and in-memory fallbacks."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import Settings
from app.core.logging import get_logger
from app.models.schemas import (
    AnalyticsSummary,
    AuditLogEntry,
    IncidentCategory,
    IncidentRecord,
    IncidentStatus,
    TicketRecord,
)


class IncidentRepository:
    """Async repository backed by MongoDB, local JSON persistence, or in-memory store."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.logger = get_logger(__name__, settings.log_level)
        self._client: Optional[AsyncIOMotorClient] = None
        self._db: Optional[AsyncIOMotorDatabase] = None
        self._in_memory_incidents: dict[str, dict] = {}
        self._in_memory_tickets: dict[str, dict] = {}
        self._use_memory = settings.use_in_memory_db
        self._use_local_json = False
        self._local_lock = asyncio.Lock()

    async def connect(self) -> None:
        """Initialize MongoDB connection or fall back to persistent local JSON / memory."""
        if self._use_memory:
            self.logger.info("Repository initialized in pure in-memory mode.")
            return
        try:
            self._client = AsyncIOMotorClient(
                self.settings.mongodb_uri,
                serverSelectionTimeoutMS=2500,
            )
            await self._client.admin.command("ping")
            self._db = self._client[self.settings.mongodb_db_name]
            await self._db["incidents"].create_index("incident_id", unique=True)
            await self._db["incidents"].create_index("status")
            await self._db["tickets"].create_index("ticket_id", unique=True)
            self.logger.info(
                "Connected to MongoDB database '%s'.", self.settings.mongodb_db_name
            )
        except Exception as exc:
            self._client = None
            self._db = None
            if self.settings.local_db_path.strip():
                self._use_local_json = True
                self._load_local_store()
                self.logger.warning(
                    "MongoDB unreachable (%s). Using persistent local JSON store at '%s'.",
                    exc,
                    self.settings.local_db_path,
                )
            else:
                self._use_memory = True
                self.logger.warning(
                    "MongoDB unreachable (%s). Falling back to in-memory storage.", exc
                )

    async def close(self) -> None:
        """Close MongoDB client connection."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None

    @property
    def backend_name(self) -> str:
        if self._db is not None and not self._use_memory and not self._use_local_json:
            return "mongodb"
        if self._use_local_json:
            return "local-json"
        return "in-memory"

    def _load_local_store(self) -> None:
        path = Path(self.settings.local_db_path)
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            for item in raw.get("incidents", []):
                rec = IncidentRecord.model_validate(item)
                self._in_memory_incidents[rec.incident_id] = rec.model_dump(mode="python")
            for item in raw.get("tickets", []):
                tkt = TicketRecord.model_validate(item)
                self._in_memory_tickets[tkt.ticket_id] = tkt.model_dump(mode="python")
        except Exception as exc:
            self.logger.warning("Failed to load local store '%s': %s", path, exc)

    async def _flush_local_store(self) -> None:
        if not self._use_local_json:
            return
        path = Path(self.settings.local_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        async with self._local_lock:
            payload = {
                "incidents": [
                    IncidentRecord.model_validate(d).model_dump(mode="json")
                    for d in self._in_memory_incidents.values()
                ],
                "tickets": [
                    TicketRecord.model_validate(d).model_dump(mode="json")
                    for d in self._in_memory_tickets.values()
                ],
            }
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_path.replace(path)

    async def create_incident(self, incident: IncidentRecord) -> IncidentRecord:
        doc = incident.model_dump(mode="python")
        if self._db is None or self._use_memory or self._use_local_json:
            self._in_memory_incidents[incident.incident_id] = doc
            await self._flush_local_store()
        else:
            await self._db["incidents"].insert_one(doc)
        return incident

    async def get_incident(self, incident_id: str) -> Optional[IncidentRecord]:
        if self._db is None or self._use_memory or self._use_local_json:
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
        category: Optional[IncidentCategory] = None,
        search: Optional[str] = None,
        limit: int = 50,
    ) -> list[IncidentRecord]:
        if self._db is None or self._use_memory or self._use_local_json:
            docs = list(self._in_memory_incidents.values())
            if status is not None:
                docs = [d for d in docs if d.get("status") == status.value]
            if severity is not None:
                docs = [
                    d
                    for d in docs
                    if (d.get("analysis") or {}).get("severity") == severity
                ]
            if category is not None:
                docs = [
                    d
                    for d in docs
                    if (d.get("analysis") or {}).get("category") == category.value
                ]
            if search and search.strip():
                needle = search.strip().lower()
                docs = [
                    d
                    for d in docs
                    if needle in (d.get("incident_id") or "").lower()
                    or needle in (d.get("title") or "").lower()
                    or needle in (d.get("description") or "").lower()
                    or needle in (d.get("reporter") or "").lower()
                    or needle in (d.get("location") or "").lower()
                ]
            docs.sort(key=lambda d: d["created_at"], reverse=True)
            return [IncidentRecord.model_validate(d) for d in docs[:limit]]

        query: dict = {}
        if status is not None:
            query["status"] = status.value
        if severity is not None:
            query["analysis.severity"] = severity
        if category is not None:
            query["analysis.category"] = category.value
        if search and search.strip():
            pattern = {"$regex": search.strip(), "$options": "i"}
            query["$or"] = [
                {"incident_id": pattern},
                {"title": pattern},
                {"description": pattern},
                {"reporter": pattern},
                {"location": pattern},
            ]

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
        if self._db is None or self._use_memory or self._use_local_json:
            self._in_memory_incidents[incident.incident_id] = doc
            await self._flush_local_store()
        else:
            await self._db["incidents"].replace_one(
                {"incident_id": incident.incident_id},
                doc,
                upsert=True,
            )
        return incident

    async def create_ticket(self, ticket: TicketRecord) -> TicketRecord:
        doc = ticket.model_dump(mode="python")
        if self._db is None or self._use_memory or self._use_local_json:
            self._in_memory_tickets[ticket.ticket_id] = doc
            await self._flush_local_store()
        else:
            await self._db["tickets"].replace_one(
                {"ticket_id": ticket.ticket_id},
                doc,
                upsert=True,
            )
        return ticket

    async def list_tickets(self, limit: int = 50) -> list[TicketRecord]:
        if self._db is None or self._use_memory or self._use_local_json:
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

    async def get_analytics(self, sop_documents: int) -> AnalyticsSummary:
        incidents = await self.list_incidents(limit=1000)
        by_status: Counter[str] = Counter()
        by_severity: Counter[str] = Counter()
        by_category: Counter[str] = Counter()
        confidences: list[float] = []
        tickets_created = 0

        for inc in incidents:
            by_status[inc.status.value] += 1
            if inc.ticket is not None:
                tickets_created += 1
            if inc.analysis is not None:
                by_severity[inc.analysis.severity.value] += 1
                by_category[inc.analysis.category.value] += 1
                confidences.append(inc.analysis.confidence)

        avg_conf = round(sum(confidences) / len(confidences), 3) if confidences else 0.0
        return AnalyticsSummary(
            total_incidents=len(incidents),
            awaiting_approval=by_status[IncidentStatus.AWAITING_APPROVAL.value],
            tickets_created=tickets_created,
            resolved_or_closed=(
                by_status[IncidentStatus.RESOLVED.value]
                + by_status[IncidentStatus.CLOSED.value]
            ),
            rejected=by_status[IncidentStatus.REJECTED.value],
            sop_documents=sop_documents,
            by_severity=dict(by_severity),
            by_category=dict(by_category),
            by_status=dict(by_status),
            avg_ai_confidence=avg_conf,
        )
