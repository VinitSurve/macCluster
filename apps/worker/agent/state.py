"""Persistent worker identity, credentials, and durable result spool."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from maccluster_common.fs import atomic_write_text, ensure_dir
from maccluster_common.logging import get_logger
from maccluster_common.security import write_secret_file
from maccluster_protocol import JobResultSubmission

logger = get_logger(__name__)


@dataclass
class WorkerIdentity:
    node_id: str
    worker_token: str
    coordinator_url: str
    display_name: str


class WorkerStateStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = ensure_dir(data_dir)
        self.identity_file = self.data_dir / "node_id"
        self.cred_file = self.data_dir / "credentials.json"
        self.cache_dir = ensure_dir(self.data_dir / "cache")
        self.spool_dir = ensure_dir(self.data_dir / "spool")

    def get_or_create_node_id(self) -> str:
        if self.identity_file.is_file():
            existing = self.identity_file.read_text(encoding="utf-8").strip()
            if len(existing) >= 8:
                return existing
        node_id = f"node-{uuid.uuid4().hex}"
        atomic_write_text(self.identity_file, node_id + "\n")
        return node_id

    def save_credentials(self, identity: WorkerIdentity) -> None:
        payload = json.dumps(
            {
                "node_id": identity.node_id,
                "worker_token": identity.worker_token,
                "coordinator_url": identity.coordinator_url.rstrip("/"),
                "display_name": identity.display_name,
            },
            indent=2,
        )
        write_secret_file(self.cred_file, payload)

    def load_credentials(self) -> WorkerIdentity | None:
        if not self.cred_file.is_file():
            return None
        try:
            data = json.loads(self.cred_file.read_text(encoding="utf-8"))
            return WorkerIdentity(
                node_id=str(data["node_id"]),
                worker_token=str(data["worker_token"]),
                coordinator_url=str(data["coordinator_url"]).rstrip("/"),
                display_name=str(data["display_name"]),
            )
        except Exception:
            return None

    # ── Durable Result Spool (upload recovery) ───────────────────────────────

    def spool_result(self, job_id: str, submission: JobResultSubmission) -> Path:
        target = self.spool_dir / f"{job_id}__{submission.attempt_id}.json"
        atomic_write_text(
            target,
            json.dumps({"job_id": job_id, "submission": submission.model_dump(mode="json")}),
        )
        return target

    def list_spooled_results(self) -> list[tuple[Path, str, JobResultSubmission]]:
        items: list[tuple[Path, str, JobResultSubmission]] = []
        for p in sorted(self.spool_dir.glob("*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    (
                        p,
                        str(raw["job_id"]),
                        JobResultSubmission.model_validate(raw["submission"]),
                    )
                )
            except Exception as exc:
                logger.warning("Skipping unreadable spool file %s: %s", p.name, exc)
                continue
        return items
