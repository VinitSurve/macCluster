"""Coordinator training run service and bounded TLS activation/gradient tensor relay."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, select

from ..database.models import TrainingRunRecord, TrainingStageMetricRecord
from ..database.session import Database, ensure_utc
from .audit_service import AuditService


@dataclass
class RelayTensor:
    payload: bytes
    shape: str
    dtype: str
    sha256: str
    from_stage: int
    created_at: float


class TensorRelayHub:
    """Bounded in-memory relay for pipeline activation (`fwd`) and gradient (`bwd`) tensors.

    Tensors are removed immediately upon consumption by the receiving stage so coordinator
    memory footprint stays minimal (~1-4 MB per active micro-batch).
    """

    def __init__(self, max_bytes_total: int = 256 * 1024 * 1024) -> None:
        self._max_bytes_total = max_bytes_total
        self._store: dict[tuple[str, int, str, int], RelayTensor] = {}
        self._waiters: dict[tuple[str, int, str, int], asyncio.Event] = {}
        self._lock = asyncio.Lock()

    def _used_bytes(self) -> int:
        return sum(len(t.payload) for t in self._store.values())

    async def put(
        self,
        run_id: str,
        step: int,
        direction: str,
        from_stage: int,
        payload: bytes,
        shape: str,
        dtype: str,
    ) -> str:
        digest = hashlib.sha256(payload).hexdigest()
        key = (run_id, step, direction, from_stage)
        async with self._lock:
            if self._used_bytes() + len(payload) > self._max_bytes_total:
                raise MemoryError("Tensor relay buffer capacity exceeded")
            self._store[key] = RelayTensor(
                payload=payload,
                shape=shape,
                dtype=dtype,
                sha256=digest,
                from_stage=from_stage,
                created_at=asyncio.get_running_loop().time(),
            )
            ev = self._waiters.get(key)
            if ev is not None:
                ev.set()
        return digest

    async def take(
        self,
        run_id: str,
        step: int,
        direction: str,
        from_stage: int,
        timeout_sec: float = 120.0,
    ) -> RelayTensor | None:
        key = (run_id, step, direction, from_stage)
        async with self._lock:
            existing = self._store.pop(key, None)
            if existing is not None:
                self._waiters.pop(key, None)
                return existing
            ev = self._waiters.setdefault(key, asyncio.Event())

        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout_sec)
        except TimeoutError:
            return None

        async with self._lock:
            self._waiters.pop(key, None)
            return self._store.pop(key, None)

    async def purge_run(self, run_id: str) -> None:
        async with self._lock:
            for k in [k for k in self._store if k[0] == run_id]:
                self._store.pop(k, None)
            for k in [k for k in self._waiters if k[0] == run_id]:
                ev = self._waiters.pop(k, None)
                if ev is not None:
                    ev.set()


class TrainingService:
    def __init__(self, db: Database, audit: AuditService) -> None:
        self.db = db
        self.audit = audit
        self.relay = TensorRelayHub()

    def create_run(
        self,
        title: str,
        mode: str,
        model_name: str,
        config_json: dict[str, Any],
        dataset_sha256: str | None,
        total_steps: int,
        actor: str,
    ) -> dict[str, Any]:
        run_id = f"trn_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC)
        with self.db.session() as sess:
            row = TrainingRunRecord(
                run_id=run_id,
                title=title,
                mode=mode,
                model_name=model_name,
                status="running",
                dataset_sha256=dataset_sha256,
                config_json=config_json,
                current_step=0,
                total_steps=total_steps,
                train_losses=[],
                val_losses=[],
                checkpoint_hashes={},
                summary_json={},
                created_at=now,
                started_at=now,
            )
            sess.add(row)
            sess.flush()
            self.audit.record(
                actor=actor,
                action="training_run.created",
                resource_type="training_run",
                resource_id=run_id,
                details={"mode": mode, "model": model_name, "steps": total_steps},
                session=sess,
            )
            return self._to_dict(row, [])

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.session() as sess:
            rows = sess.scalars(
                select(TrainingRunRecord).order_by(desc(TrainingRunRecord.created_at)).limit(limit)
            ).all()
            return [self._to_dict(r, []) for r in rows]

    def get_run(self, run_id: str, include_metrics: bool = True) -> dict[str, Any] | None:
        with self.db.session() as sess:
            row = sess.get(TrainingRunRecord, run_id)
            if row is None:
                return None
            metrics: list[TrainingStageMetricRecord] = []
            if include_metrics:
                metrics = list(
                    sess.scalars(
                        select(TrainingStageMetricRecord)
                        .where(TrainingStageMetricRecord.run_id == run_id)
                        .order_by(TrainingStageMetricRecord.step, TrainingStageMetricRecord.stage_idx)
                    ).all()
                )
            return self._to_dict(row, metrics)

    def stage_owner(self, run_id: str, stage_idx: int) -> str | None:
        with self.db.session() as sess:
            row = sess.get(TrainingRunRecord, run_id)
            if row is None:
                return None
            stages = (row.config_json or {}).get("stages") or []
            for st in stages:
                if int(st.get("stage_idx", -1)) == stage_idx:
                    return str(st.get("node_id") or "")
            return None

    def record_stage_metric(self, run_id: str, payload: dict[str, Any]) -> None:
        with self.db.session() as sess:
            sess.add(
                TrainingStageMetricRecord(
                    run_id=run_id,
                    step=int(payload["step"]),
                    stage_idx=int(payload["stage_idx"]),
                    node_id=str(payload["node_id"]),
                    direction=str(payload["direction"]),
                    compute_ms=float(payload.get("compute_ms", 0.0)),
                    comm_ms=float(payload.get("comm_ms", 0.0)),
                    bytes_sent=int(payload.get("bytes_sent", 0)),
                    bytes_recv=int(payload.get("bytes_recv", 0)),
                    rss_mb=float(payload.get("rss_mb", 0.0)),
                    cpu_percent=float(payload.get("cpu_percent", 0.0)),
                    thermal_pressure=payload.get("thermal_pressure"),
                    ts=datetime.now(UTC),
                )
            )

    def record_loss(self, run_id: str, kind: str, step: int, loss: float, tok_per_sec: float | None = None) -> None:
        with self.db.session() as sess:
            row = sess.get(TrainingRunRecord, run_id)
            if row is None:
                raise KeyError("Training run not found")
            entry: dict[str, Any] = {"step": step, "loss": round(loss, 6), "ts": datetime.now(UTC).isoformat()}
            if tok_per_sec is not None:
                entry["tokens_per_sec"] = round(tok_per_sec, 3)
            if kind == "val":
                vals = list(row.val_losses or [])
                vals.append(entry)
                row.val_losses = vals
            else:
                trains = list(row.train_losses or [])
                trains.append(entry)
                row.train_losses = trains
                row.current_step = max(row.current_step, step + 1)

    def record_checkpoint(self, run_id: str, stage_idx: int, sha256: str) -> None:
        with self.db.session() as sess:
            row = sess.get(TrainingRunRecord, run_id)
            if row is None:
                raise KeyError("Training run not found")
            ckpts = dict(row.checkpoint_hashes or {})
            ckpts[f"stage_{stage_idx}"] = sha256
            row.checkpoint_hashes = ckpts

    def finalize_run(
        self, run_id: str, status: str, summary: dict[str, Any] | None = None, error_message: str | None = None
    ) -> dict[str, Any] | None:
        with self.db.session() as sess:
            row = sess.get(TrainingRunRecord, run_id)
            if row is None:
                return None
            row.status = status
            if summary:
                merged = dict(row.summary_json or {})
                merged.update(summary)
                row.summary_json = merged
            if error_message:
                row.error_message = error_message
            if status in {"completed", "failed", "cancelled"}:
                row.completed_at = datetime.now(UTC)
            return self._to_dict(row, [])

    def _to_dict(self, r: TrainingRunRecord, metrics: list[TrainingStageMetricRecord]) -> dict[str, Any]:
        started_utc = ensure_utc(r.started_at)
        completed_utc = ensure_utc(r.completed_at)
        return {
            "run_id": r.run_id,
            "title": r.title,
            "mode": r.mode,
            "model_name": r.model_name,
            "status": r.status,
            "dataset_sha256": r.dataset_sha256,
            "config": r.config_json or {},
            "current_step": r.current_step,
            "total_steps": r.total_steps,
            "train_losses": list(r.train_losses or []),
            "val_losses": list(r.val_losses or []),
            "checkpoint_hashes": dict(r.checkpoint_hashes or {}),
            "summary": dict(r.summary_json or {}),
            "error_message": r.error_message,
            "created_at": (ensure_utc(r.created_at) or datetime.now(UTC)).isoformat(),
            "started_at": started_utc.isoformat() if started_utc is not None else None,
            "completed_at": completed_utc.isoformat() if completed_utc is not None else None,
            "stage_metrics": [
                {
                    "step": m.step,
                    "stage_idx": m.stage_idx,
                    "node_id": m.node_id,
                    "direction": m.direction,
                    "compute_ms": m.compute_ms,
                    "comm_ms": m.comm_ms,
                    "bytes_sent": m.bytes_sent,
                    "bytes_recv": m.bytes_recv,
                    "rss_mb": m.rss_mb,
                    "cpu_percent": m.cpu_percent,
                    "thermal_pressure": m.thermal_pressure,
                }
                for m in metrics
            ],
        }
