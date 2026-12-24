"""Persistent SQLite-backed LangGraph checkpointer for HITL survival across restarts."""

from __future__ import annotations

import pickle
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver


def _to_plain_dict(obj: Any) -> Any:
    if isinstance(obj, defaultdict) or isinstance(obj, dict):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    return obj


class PersistentSQLiteMemorySaver(MemorySaver):
    """Extends LangGraph MemorySaver by persisting storage, writes, and blobs to SQLite."""

    def __init__(self, db_path: str) -> None:
        super().__init__()
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        self._load_snapshot()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, timeout=15.0, check_same_thread=False)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_snapshot (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    snapshot_blob BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def _load_snapshot(self) -> None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT snapshot_blob FROM lg_snapshot WHERE id = 1"
            ).fetchone()
            if not row:
                return
            data = pickle.loads(row[0])
            for thread_id, namespaces in data.get("storage", {}).items():
                for ns, checkpoints in namespaces.items():
                    self.storage[thread_id][ns].update(checkpoints)
            for key, writes in data.get("writes", {}).items():
                self.writes[key].update(writes)
            if hasattr(self, "blobs"):
                self.blobs.update(data.get("blobs", {}))

    def _save_snapshot(self) -> None:
        with self._lock:
            payload = {
                "storage": _to_plain_dict(self.storage),
                "writes": _to_plain_dict(self.writes),
                "blobs": _to_plain_dict(getattr(self, "blobs", {})),
            }
            snapshot_blob = pickle.dumps(payload)
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO lg_snapshot (id, snapshot_blob)
                    VALUES (1, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        snapshot_blob = excluded.snapshot_blob
                    """,
                    (snapshot_blob,),
                )
                conn.commit()

    def put(self, config, checkpoint, metadata, new_versions):
        result = super().put(config, checkpoint, metadata, new_versions)
        self._save_snapshot()
        return result

    def put_writes(self, config, writes, task_id: str, task_path: str = ""):
        super().put_writes(config, writes, task_id, task_path)
        self._save_snapshot()
