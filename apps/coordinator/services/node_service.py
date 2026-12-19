"""Node enrollment, heartbeat monitoring, status transitions, and metric history."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from maccluster_common.constants import (
    ENROLLMENT_TOKEN_PREFIX,
    PROTOCOL_VERSION,
    VERSION,
    WORKER_TOKEN_PREFIX,
)
from maccluster_common.security import generate_token, hash_secret
from maccluster_protocol import (
    DiskInfo,
    EnrollmentTokenCreate,
    EnrollmentTokenCreated,
    EnrollmentTokenInfo,
    GPUInfo,
    HeartbeatRequest,
    HeartbeatResponse,
    LocalModelInfo,
    MetricSample,
    NodeDetail,
    NodeRegisterRequest,
    NodeRegisterResponse,
    NodeStatus,
    NodeSummary,
    NodeUpdateRequest,
    RuntimeCapability,
)
from sqlalchemy import and_, delete, desc, select

from ..database.models import EnrollmentToken, JobRecord, MetricSampleRecord, NodeRecord
from ..database.session import Database, ensure_utc
from ..scheduler.engine import CandidateNode
from .audit_service import AuditService
from .settings_service import SettingsService


class NodeService:
    def __init__(
        self,
        db: Database,
        settings: SettingsService,
        audit: AuditService,
    ) -> None:
        self.db = db
        self.settings = settings
        self.audit = audit

    # ── Enrollment Tokens ────────────────────────────────────────────────────

    def create_enrollment_token(
        self, req: EnrollmentTokenCreate, actor: str
    ) -> EnrollmentTokenCreated:
        raw = generate_token(ENROLLMENT_TOKEN_PREFIX, nbytes=24)
        now = datetime.now(UTC)
        exp = now + timedelta(minutes=req.expires_in_minutes)
        token_id = f"enr_{uuid.uuid4().hex[:12]}"
        with self.db.session() as sess:
            row = EnrollmentToken(
                token_id=token_id,
                label=req.label,
                token_hash=hash_secret(raw),
                created_at=now,
                expires_at=exp,
                max_uses=req.max_uses,
                uses_count=0,
                revoked=False,
            )
            sess.add(row)
            self.audit.record(
                actor=actor,
                action="enrollment_token.created",
                resource_type="enrollment_token",
                resource_id=token_id,
                details={"label": req.label, "max_uses": req.max_uses, "expires_at": exp.isoformat()},
                session=sess,
            )
        return EnrollmentTokenCreated(
            token_id=token_id,
            token=raw,
            label=req.label,
            created_at=now,
            expires_at=exp,
            max_uses=req.max_uses,
            uses_count=0,
            revoked=False,
            active=True,
        )

    def list_enrollment_tokens(self) -> list[EnrollmentTokenInfo]:
        now = datetime.now(UTC)
        with self.db.session() as sess:
            rows = sess.scalars(
                select(EnrollmentToken).order_by(desc(EnrollmentToken.created_at))
            ).all()
            out: list[EnrollmentTokenInfo] = []
            for r in rows:
                exp = ensure_utc(r.expires_at) or now
                active = (not r.revoked) and r.uses_count < r.max_uses and exp > now
                out.append(
                    EnrollmentTokenInfo(
                        token_id=r.token_id,
                        label=r.label,
                        created_at=ensure_utc(r.created_at) or now,
                        expires_at=exp,
                        max_uses=r.max_uses,
                        uses_count=r.uses_count,
                        revoked=r.revoked,
                        active=active,
                    )
                )
            return out

    def revoke_enrollment_token(self, token_id: str, actor: str) -> bool:
        with self.db.session() as sess:
            row = sess.get(EnrollmentToken, token_id)
            if row is None:
                return False
            row.revoked = True
            self.audit.record(
                actor=actor,
                action="enrollment_token.revoked",
                resource_type="enrollment_token",
                resource_id=token_id,
                session=sess,
            )
            return True

    # ── Registration & Heartbeat ─────────────────────────────────────────────

    def register_node(self, req: NodeRegisterRequest) -> NodeRegisterResponse:
        now = datetime.now(UTC)
        enr_hash = hash_secret(req.enrollment_token)
        s = self.settings.get()
        worker_token = generate_token(WORKER_TOKEN_PREFIX, nbytes=32)

        with self.db.session() as sess:
            tok = sess.scalar(
                select(EnrollmentToken).where(EnrollmentToken.token_hash == enr_hash)
            )
            if tok is None or tok.revoked:
                self.audit.record(
                    actor="unauthenticated",
                    action="node.register_rejected",
                    resource_type="node",
                    resource_id=req.node_id,
                    details={"reason": "invalid_or_revoked_enrollment_token"},
                    session=sess,
                )
                raise PermissionError("Invalid or revoked enrollment token")
            exp = ensure_utc(tok.expires_at) or now
            if exp <= now:
                raise PermissionError("Enrollment token has expired")
            if tok.uses_count >= tok.max_uses:
                raise PermissionError("Enrollment token has reached its usage limit")

            tok.uses_count += 1
            hw = req.hardware
            disk_total = sum(d.total_bytes for d in hw.disks)
            disk_avail = sum(d.available_bytes for d in hw.disks)
            ram_pct = (
                round(((hw.total_ram_bytes - hw.available_ram_bytes) / hw.total_ram_bytes) * 100.0, 2)
                if hw.total_ram_bytes > 0
                else 0.0
            )

            existing = sess.get(NodeRecord, req.node_id)
            if existing is None:
                node = NodeRecord(
                    node_id=req.node_id,
                    display_name=req.display_name,
                    hostname=hw.hostname,
                    token_hash=hash_secret(worker_token),
                    os_name=hw.os_name.lower(),
                    os_version=hw.os_version,
                    cpu_model=hw.cpu_model,
                    cpu_arch=hw.cpu_arch.lower(),
                    physical_cores=hw.physical_cores,
                    logical_cores=hw.logical_cores,
                    total_ram_bytes=hw.total_ram_bytes,
                    available_ram_bytes=hw.available_ram_bytes,
                    reserved_ram_bytes=0,
                    cpu_percent=0.0,
                    ram_percent=ram_pct,
                    disk_total_bytes=disk_total,
                    disk_available_bytes=disk_avail,
                    cache_available_bytes=req.cache_available_bytes,
                    gpus=[g.model_dump() for g in hw.gpus],
                    disks=[d.model_dump() for d in hw.disks],
                    runtimes=[r.model_dump() for r in hw.runtimes],
                    supported_task_types=sorted(set(req.supported_task_types)),
                    local_models=[m.model_dump() for m in req.local_models],
                    cached_artifact_hashes=sorted(set(req.cached_artifact_hashes)),
                    labels=req.labels,
                    max_concurrent_jobs=req.max_concurrent_jobs,
                    scheduling_enabled=True,
                    status=NodeStatus.IDLE.value,
                    revoked=False,
                    agent_version=req.agent_version,
                    last_heartbeat=now,
                    enrolled_at=now,
                    updated_at=now,
                )
                sess.add(node)
                action = "node.enrolled"
            else:
                # Re-enrollment rotates credential and clears revoked flag
                existing.display_name = req.display_name
                existing.hostname = hw.hostname
                existing.token_hash = hash_secret(worker_token)
                existing.os_name = hw.os_name.lower()
                existing.os_version = hw.os_version
                existing.cpu_model = hw.cpu_model
                existing.cpu_arch = hw.cpu_arch.lower()
                existing.physical_cores = hw.physical_cores
                existing.logical_cores = hw.logical_cores
                existing.total_ram_bytes = hw.total_ram_bytes
                existing.available_ram_bytes = hw.available_ram_bytes
                existing.ram_percent = ram_pct
                existing.disk_total_bytes = disk_total
                existing.disk_available_bytes = disk_avail
                existing.cache_available_bytes = req.cache_available_bytes
                existing.gpus = [g.model_dump() for g in hw.gpus]
                existing.disks = [d.model_dump() for d in hw.disks]
                existing.runtimes = [r.model_dump() for r in hw.runtimes]
                existing.supported_task_types = sorted(set(req.supported_task_types))
                existing.local_models = [m.model_dump() for m in req.local_models]
                existing.cached_artifact_hashes = sorted(set(req.cached_artifact_hashes))
                existing.labels = req.labels
                existing.max_concurrent_jobs = req.max_concurrent_jobs
                existing.revoked = False
                existing.status = NodeStatus.IDLE.value
                existing.agent_version = req.agent_version
                existing.last_heartbeat = now
                existing.updated_at = now
                action = "node.re_enrolled"

            self.audit.record(
                actor=f"enrollment:{tok.token_id}",
                action=action,
                resource_type="node",
                resource_id=req.node_id,
                details={
                    "display_name": req.display_name,
                    "os": hw.os_name,
                    "arch": hw.cpu_arch,
                    "cores": hw.logical_cores,
                },
                session=sess,
            )

        return NodeRegisterResponse(
            node_id=req.node_id,
            worker_token=worker_token,
            heartbeat_interval_sec=s.heartbeat_interval_sec,
            degraded_after_sec=s.degraded_after_sec,
            offline_after_sec=s.offline_after_sec,
            coordinator_version=VERSION,
            protocol_version=PROTOCOL_VERSION,
        )

    def process_heartbeat(self, node_id: str, hb: HeartbeatRequest) -> HeartbeatResponse:
        now = datetime.now(UTC)
        s = self.settings.get()
        with self.db.session() as sess:
            node = sess.get(NodeRecord, node_id)
            if node is None or node.revoked:
                raise PermissionError("Node not found or revoked")

            node.cpu_percent = hb.cpu_percent
            node.available_ram_bytes = hb.available_ram_bytes
            node.total_ram_bytes = hb.total_ram_bytes
            node.ram_percent = hb.ram_percent
            node.disk_available_bytes = hb.disk_available_bytes
            node.disk_total_bytes = hb.disk_total_bytes
            node.active_job_ids = list(hb.active_job_ids)
            node.load_avg_1m = hb.load_avg_1m
            if hb.runtimes:
                node.runtimes = [r.model_dump() for r in hb.runtimes]
            node.local_models = [m.model_dump() for m in hb.local_models]
            node.cached_artifact_hashes = sorted(set(hb.cached_artifact_hashes))
            node.cache_used_bytes = hb.cache_used_bytes
            node.cache_available_bytes = hb.cache_available_bytes
            node.last_heartbeat = now
            node.updated_at = now

            if not node.scheduling_enabled:
                node.status = NodeStatus.UNAVAILABLE.value
            elif len(hb.active_job_ids) > 0:
                node.status = NodeStatus.BUSY.value
            else:
                node.status = NodeStatus.IDLE.value

            sess.add(
                MetricSampleRecord(
                    ts=now,
                    node_id=node_id,
                    cpu_percent=hb.cpu_percent,
                    ram_percent=hb.ram_percent,
                    available_ram_bytes=hb.available_ram_bytes,
                    total_ram_bytes=hb.total_ram_bytes,
                    disk_available_bytes=hb.disk_available_bytes,
                    active_job_count=len(hb.active_job_ids),
                )
            )

            cancel_ids = list(
                sess.scalars(
                    select(JobRecord.job_id).where(
                        and_(
                            JobRecord.assigned_node_id == node_id,
                            JobRecord.cancel_requested.is_(True),
                            JobRecord.status.in_(["assigned", "running"]),
                        )
                    )
                ).all()
            )
            status_out = NodeStatus(node.status)

        return HeartbeatResponse(
            ok=True,
            server_time=now,
            status=status_out,
            heartbeat_interval_sec=s.heartbeat_interval_sec,
            cancel_job_ids=cancel_ids,
        )

    # ── Status Monitor Sweep ─────────────────────────────────────────────────

    def sweep_node_health(self) -> list[dict[str, str]]:
        """Transition nodes smoothly online/idle/busy -> degraded -> offline on missed heartbeats."""
        now = datetime.now(UTC)
        s = self.settings.get()
        changes: list[dict[str, str]] = []
        with self.db.session() as sess:
            nodes = sess.scalars(select(NodeRecord)).all()
            for node in nodes:
                if node.revoked:
                    target = NodeStatus.UNAVAILABLE.value
                else:
                    last_hb = ensure_utc(node.last_heartbeat)
                    if last_hb is None:
                        target = NodeStatus.OFFLINE.value
                    else:
                        age = (now - last_hb).total_seconds()
                        if age >= s.offline_after_sec:
                            target = NodeStatus.OFFLINE.value
                        elif age >= s.degraded_after_sec:
                            target = NodeStatus.DEGRADED.value
                        elif not node.scheduling_enabled:
                            target = NodeStatus.UNAVAILABLE.value
                        elif node.active_job_ids:
                            target = NodeStatus.BUSY.value
                        else:
                            target = NodeStatus.IDLE.value
                if node.status != target:
                    prev = node.status
                    node.status = target
                    node.updated_at = now
                    changes.append({"node_id": node.node_id, "from": prev, "to": target})
                    self.audit.record(
                        actor="coordinator",
                        action="node.status_changed",
                        resource_type="node",
                        resource_id=node.node_id,
                        details={"from": prev, "to": target},
                        session=sess,
                    )
        return changes

    def prune_metrics(self, retention_hours: int) -> int:
        cutoff = datetime.now(UTC) - timedelta(hours=retention_hours)
        with self.db.session() as sess:
            result = sess.execute(
                delete(MetricSampleRecord).where(MetricSampleRecord.ts < cutoff)
            )
            rowcount = getattr(result, "rowcount", 0)
            return int(rowcount or 0)

    # ── Queries & Updates ────────────────────────────────────────────────────

    def _to_summary(self, r: NodeRecord, now: datetime) -> NodeSummary:
        last_hb = ensure_utc(r.last_heartbeat)
        age = (now - last_hb).total_seconds() if last_hb else None
        return NodeSummary(
            node_id=r.node_id,
            display_name=r.display_name,
            hostname=r.hostname,
            os_name=r.os_name,
            os_version=r.os_version,
            cpu_model=r.cpu_model,
            cpu_arch=r.cpu_arch,
            physical_cores=r.physical_cores,
            logical_cores=r.logical_cores,
            total_ram_bytes=r.total_ram_bytes,
            available_ram_bytes=r.available_ram_bytes,
            reserved_ram_bytes=r.reserved_ram_bytes,
            cpu_percent=round(r.cpu_percent, 2),
            ram_percent=round(r.ram_percent, 2),
            disk_available_bytes=r.disk_available_bytes,
            disk_total_bytes=r.disk_total_bytes,
            gpus=[GPUInfo.model_validate(g) for g in (r.gpus or [])],
            runtimes=[RuntimeCapability.model_validate(rt) for rt in (r.runtimes or [])],
            supported_task_types=list(r.supported_task_types or []),
            local_models=[LocalModelInfo.model_validate(m) for m in (r.local_models or [])],
            cached_artifact_hashes=list(r.cached_artifact_hashes or []),
            status=NodeStatus(r.status),
            scheduling_enabled=r.scheduling_enabled,
            revoked=r.revoked,
            active_job_count=len(r.active_job_ids or []),
            max_concurrent_jobs=r.max_concurrent_jobs,
            agent_version=r.agent_version,
            last_heartbeat=last_hb,
            seconds_since_heartbeat=round(age, 1) if age is not None else None,
        )

    def list_nodes(self) -> list[NodeSummary]:
        now = datetime.now(UTC)
        with self.db.session() as sess:
            rows = sess.scalars(select(NodeRecord).order_by(NodeRecord.display_name)).all()
            return [self._to_summary(r, now) for r in rows]

    def get_node(self, node_id: str) -> NodeDetail | None:
        now = datetime.now(UTC)
        with self.db.session() as sess:
            r = sess.get(NodeRecord, node_id)
            if r is None:
                return None
            base = self._to_summary(r, now)
            return NodeDetail(
                **base.model_dump(),
                disks=[DiskInfo.model_validate(d) for d in (r.disks or [])],
                labels=dict(r.labels or {}),
                cache_used_bytes=r.cache_used_bytes,
                cache_available_bytes=r.cache_available_bytes,
                load_avg_1m=r.load_avg_1m,
                active_job_ids=list(r.active_job_ids or []),
                enrolled_at=ensure_utc(r.enrolled_at) or now,
                updated_at=ensure_utc(r.updated_at) or now,
            )

    def update_node(self, node_id: str, req: NodeUpdateRequest, actor: str) -> NodeDetail | None:
        with self.db.session() as sess:
            r = sess.get(NodeRecord, node_id)
            if r is None:
                return None
            changes: dict[str, object] = {}
            if req.display_name is not None:
                r.display_name = req.display_name
                changes["display_name"] = req.display_name
            if req.scheduling_enabled is not None:
                r.scheduling_enabled = req.scheduling_enabled
                changes["scheduling_enabled"] = req.scheduling_enabled
                if not req.scheduling_enabled and r.status in ("online", "idle"):
                    r.status = NodeStatus.UNAVAILABLE.value
                elif req.scheduling_enabled and r.status == NodeStatus.UNAVAILABLE.value and not r.revoked:
                    r.status = NodeStatus.IDLE.value
            if req.max_concurrent_jobs is not None:
                r.max_concurrent_jobs = req.max_concurrent_jobs
                changes["max_concurrent_jobs"] = req.max_concurrent_jobs
            if req.labels is not None:
                r.labels = req.labels
                changes["labels"] = req.labels
            r.updated_at = datetime.now(UTC)
            self.audit.record(
                actor=actor,
                action="node.updated",
                resource_type="node",
                resource_id=node_id,
                details=changes,
                session=sess,
            )
        return self.get_node(node_id)

    def revoke_node(self, node_id: str, actor: str) -> bool:
        with self.db.session() as sess:
            r = sess.get(NodeRecord, node_id)
            if r is None:
                return False
            r.revoked = True
            r.scheduling_enabled = False
            r.status = NodeStatus.UNAVAILABLE.value
            r.token_hash = hash_secret(generate_token("revoked_", nbytes=24))
            r.updated_at = datetime.now(UTC)
            self.audit.record(
                actor=actor,
                action="node.revoked",
                resource_type="node",
                resource_id=node_id,
                session=sess,
            )
            return True

    def get_metrics(self, node_id: str, limit: int = 120) -> list[MetricSample]:
        with self.db.session() as sess:
            rows = sess.scalars(
                select(MetricSampleRecord)
                .where(MetricSampleRecord.node_id == node_id)
                .order_by(desc(MetricSampleRecord.ts))
                .limit(limit)
            ).all()
            return [
                MetricSample(
                    ts=ensure_utc(r.ts) or datetime.now(UTC),
                    node_id=r.node_id,
                    cpu_percent=r.cpu_percent,
                    ram_percent=r.ram_percent,
                    available_ram_bytes=r.available_ram_bytes,
                    total_ram_bytes=r.total_ram_bytes,
                    disk_available_bytes=r.disk_available_bytes,
                    active_job_count=r.active_job_count,
                )
                for r in reversed(rows)
            ]

    def get_candidate_nodes(self) -> list[CandidateNode]:
        with self.db.session() as sess:
            rows = sess.scalars(select(NodeRecord)).all()
            out: list[CandidateNode] = []
            for r in rows:
                gpus = r.gpus or []
                runtimes = frozenset(
                    str(rt.get("name", "")).lower()
                    for rt in (r.runtimes or [])
                    if rt.get("available")
                )
                models = frozenset(
                    str(m.get("name", "")) for m in (r.local_models or []) if m.get("name")
                )
                out.append(
                    CandidateNode(
                        node_id=r.node_id,
                        display_name=r.display_name,
                        os_name=r.os_name,
                        cpu_arch=r.cpu_arch,
                        logical_cores=r.logical_cores,
                        total_ram_bytes=r.total_ram_bytes,
                        available_ram_bytes=r.available_ram_bytes,
                        reserved_ram_bytes=r.reserved_ram_bytes,
                        cpu_percent=r.cpu_percent,
                        disk_available_bytes=r.disk_available_bytes,
                        has_gpu=len(gpus) > 0,
                        supports_cuda=any(bool(g.get("supports_cuda")) for g in gpus),
                        supports_metal=any(bool(g.get("supports_metal")) for g in gpus),
                        runtimes_available=runtimes,
                        supported_task_types=frozenset(r.supported_task_types or []),
                        local_model_names=models,
                        cached_artifact_hashes=frozenset(r.cached_artifact_hashes or []),
                        status=NodeStatus(r.status),
                        scheduling_enabled=r.scheduling_enabled,
                        revoked=r.revoked,
                        active_job_count=len(r.active_job_ids or []),
                        max_concurrent_jobs=r.max_concurrent_jobs,
                    )
                )
            return out
