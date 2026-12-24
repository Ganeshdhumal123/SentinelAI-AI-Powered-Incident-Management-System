"""Async notification and webhook dispatcher (Slack / Teams / generic JSON)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import get_logger


class NotificationEvent(BaseModel):
    """Recorded alert event for auditing and UI display."""

    notification_id: str
    event_type: str
    severity: str
    incident_id: str
    title: str
    message: str
    delivered_to_webhook: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class NotificationService:
    """Dispatches incident alerts to an external webhook and stores recent history."""

    def __init__(self, settings: Settings, max_history: int = 100) -> None:
        self.settings = settings
        self.logger = get_logger(__name__, settings.log_level)
        self._history: list[NotificationEvent] = []
        self._max_history = max_history

    async def notify(
        self,
        event_type: str,
        severity: str,
        incident_id: str,
        title: str,
        message: str,
        extra: dict[str, Any] | None = None,
    ) -> NotificationEvent:
        delivered = False
        webhook_url = self.settings.alert_webhook_url.strip()

        if webhook_url:
            payload = {
                "text": f"[SentinelAI | {severity.upper()}] {event_type}: {title} ({incident_id}) — {message}",
                "event_type": event_type,
                "severity": severity,
                "incident_id": incident_id,
                "title": title,
                "message": message,
                "extra": extra or {},
            }
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.post(webhook_url, json=payload)
                    delivered = 200 <= resp.status_code < 300
            except Exception as exc:
                self.logger.warning("Webhook delivery failed for %s: %s", incident_id, exc)

        event = NotificationEvent(
            notification_id=f"NTF-{uuid.uuid4().hex[:8].upper()}",
            event_type=event_type,
            severity=severity,
            incident_id=incident_id,
            title=title,
            message=message,
            delivered_to_webhook=delivered,
        )
        self._history.insert(0, event)
        if len(self._history) > self._max_history:
            self._history = self._history[: self._max_history]

        self.logger.info(
            "Alert [%s] %s (%s) webhook_delivered=%s",
            event_type,
            incident_id,
            severity,
            delivered,
        )
        return event

    def list_recent(self, limit: int = 30) -> list[NotificationEvent]:
        return self._history[:limit]
