"""Immutable audit logging service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from maccluster_common.security import redact_secrets
from maccluster_protocol import AuditEventOut
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ..database.models import AuditEventRecord
from ..database.session import Database, ensure_utc


def _sanitize_details(details: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in details.items():
        if any(s in k.lower() for s in ("token", "secret", "password", "credential")):
            cleaned[k] = "[REDACTED]"
        elif isinstance(v, str):
            cleaned[k] = redact_secrets(v)
        elif isinstance(v, dict):
            cleaned[k] = _sanitize_details(v)
        else:
            cleaned[k] = v
    return cleaned


class AuditService:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        details: dict[str, Any] | None = None,
        session: Session | None = None,
    ) -> None:
        row = AuditEventRecord(
            ts=datetime.now(UTC),
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details=_sanitize_details(details or {}),
        )
        if session is not None:
            session.add(row)
        else:
            with self.db.session() as sess:
                sess.add(row)

    def list_recent(self, limit: int = 100) -> list[AuditEventOut]:
        with self.db.session() as sess:
            rows = sess.scalars(
                select(AuditEventRecord).order_by(desc(AuditEventRecord.event_id)).limit(limit)
            ).all()
            return [
                AuditEventOut(
                    event_id=r.event_id,
                    ts=ensure_utc(r.ts) or datetime.now(UTC),
                    actor=r.actor,
                    action=r.action,
                    resource_type=r.resource_type,
                    resource_id=r.resource_id,
                    details=r.details or {},
                )
                for r in rows
            ]
