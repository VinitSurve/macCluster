"""Durable job engine: validation, atomic scheduling, reservations, idempotency, retries, and recovery."""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime, timedelta

from maccluster_protocol import (
    TERMINAL_JOB_STATUSES,
    JobAssignment,
    JobCreateRequest,
    JobDetail,
    JobLogEntry,
    JobPriority,
    JobProgressUpdate,
    JobResourceRequirements,
    JobResultSubmission,
    JobStatus,
    JobSummary,
    SchedulerExplanation,
    can_transition_job,
)
from maccluster_protocol.enums import PRIORITY_RANK
from maccluster_workloads import WorkloadRegistry
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ..database.models import ArtifactRecord, JobRecord, NodeRecord
from ..database.session import Database, ensure_utc
from ..scheduler.engine import MIB, evaluate_placement
from .audit_service import AuditService
from .node_service import NodeService
from .settings_service import SettingsService


class JobService:
    def __init__(
        self,
        db: Database,
        settings: SettingsService,
        nodes: NodeService,
        audit: AuditService,
        workloads: WorkloadRegistry,
    ) -> None:
        self.db = db
        self.settings = settings
        self.nodes = nodes
        self.audit = audit
        self.workloads = workloads
        # Serializes atomic scheduling/reservation transitions across concurrent worker polls
        self._schedule_lock = threading.Lock()

    def _append_log(self, job: JobRecord, message: str, level: str = "INFO") -> None:
        logs = list(job.logs or [])
        logs.append({"ts": datetime.now(UTC).isoformat(), "level": level, "message": message})
        job.logs = logs[-200:]  # cap per-job log entries

    def _release_reservation(self, sess: Session, job: JobRecord) -> None:
        if job.assigned_node_id and job.reserved_ram_bytes > 0:
            node = sess.get(NodeRecord, job.assigned_node_id)
            if node is not None:
                node.reserved_ram_bytes = max(0, node.reserved_ram_bytes - job.reserved_ram_bytes)
                if job.job_id in (node.active_job_ids or []):
                    node.active_job_ids = [jid for jid in node.active_job_ids if jid != job.job_id]
        job.reserved_ram_bytes = 0

    def _artifact_sizes(self, hashes: list[str]) -> dict[str, int]:
        if not hashes:
            return {}
        with self.db.session() as sess:
            rows = sess.scalars(select(ArtifactRecord).where(ArtifactRecord.sha256.in_(hashes))).all()
            return {r.sha256: r.size_bytes for r in rows}

    def dry_run(self, task_type: str, resources: JobResourceRequirements) -> SchedulerExplanation:
        candidates = self.nodes.get_candidate_nodes()
        policy = self.settings.scheduler_policy()
        sizes = self._artifact_sizes(resources.required_artifact_hashes)
        return evaluate_placement(task_type, resources, candidates, policy, sizes)

    def create_job(self, req: JobCreateRequest, actor: str) -> JobDetail:
        handler = self.workloads.require(req.task_type)
        validated_params = handler.validate_parameters(req.parameters)

        # Ensure ai_inference jobs carry model/runtime requirement for scheduler gating
        resources = req.resources.model_copy(deep=True)
        if req.task_type == "ai_inference":
            if not resources.required_runtime:
                resources.required_runtime = handler.spec.requires_runtime or "ollama"
            if not resources.required_model and validated_params.get("model"):
                resources.required_model = str(validated_params["model"])

        # Enforce idempotency key deduplication
        if req.idempotency_key:
            with self.db.session() as sess:
                existing = sess.scalar(
                    select(JobRecord).where(JobRecord.idempotency_key == req.idempotency_key)
                )
                if existing is not None:
                    return self._to_detail(existing, sess)

        now = datetime.now(UTC)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        title = req.title or f"{handler.spec.display_name} ({job_id[-6:]})"

        # Compute initial placement preview (actual reservation happens at claim time)
        preview = self.dry_run(req.task_type, resources)

        with self.db.session() as sess:
            row = JobRecord(
                job_id=job_id,
                idempotency_key=req.idempotency_key,
                task_type=req.task_type,
                title=title,
                status=JobStatus.QUEUED.value,
                priority=req.priority.value,
                priority_rank=PRIORITY_RANK[req.priority],
                parameters=validated_params,
                resources=resources.model_dump(),
                estimated_ram_mb=resources.estimated_ram_mb,
                is_idempotent=req.is_idempotent,
                timeout_sec=req.timeout_sec,
                max_retries=req.max_retries,
                retry_count=0,
                progress=0.0,
                cancel_requested=False,
                scheduler_explanation=preview.model_dump(mode="json"),
                created_by=actor,
                created_at=now,
            )
            self._append_log(row, f"Job queued by {actor}. {preview.summary}")
            sess.add(row)
            sess.flush()
            self.audit.record(
                actor=actor,
                action="job.created",
                resource_type="job",
                resource_id=job_id,
                details={"task_type": req.task_type, "ram_mb": resources.estimated_ram_mb},
                session=sess,
            )
            return self._to_detail(row, sess)

    def poll_next_job(self, worker_node_id: str) -> JobAssignment | None:
        """Atomically select and reserve the highest-priority queued job best suited for worker."""
        with self._schedule_lock:
            now = datetime.now(UTC)
            s = self.settings.get()
            policy = self.settings.scheduler_policy()
            candidates = self.nodes.get_candidate_nodes()
            worker_cand = next((c for c in candidates if c.node_id == worker_node_id), None)
            if worker_cand is None or worker_cand.revoked or not worker_cand.scheduling_enabled:
                return None

            with self.db.session() as sess:
                queued = sess.scalars(
                    select(JobRecord)
                    .where(JobRecord.status == JobStatus.QUEUED.value)
                    .order_by(desc(JobRecord.priority_rank), JobRecord.created_at)
                    .limit(50)
                ).all()
                if not queued:
                    return None

                all_hashes: list[str] = []
                for job in queued:
                    all_hashes.extend(job.resources.get("required_artifact_hashes", []))
                artifact_sizes: dict[str, int] = {}
                if all_hashes:
                    rows = sess.scalars(
                        select(ArtifactRecord).where(ArtifactRecord.sha256.in_(set(all_hashes)))
                    ).all()
                    artifact_sizes = {r.sha256: r.size_bytes for r in rows}

                for job in queued:
                    res = JobResourceRequirements.model_validate(job.resources)
                    explanation = evaluate_placement(
                        job.task_type, res, candidates, policy, artifact_sizes
                    )
                    # Claim if this worker is selected OR if it's eligible and no strictly better online worker is ahead
                    worker_score = next(
                        (c for c in explanation.candidates if c.node_id == worker_node_id), None
                    )
                    if worker_score is None or not worker_score.eligible:
                        continue
                    best_score = explanation.candidates[0]
                    # Respect strong placement preference: allow claim if top pick, or within 0.08 tolerance
                    # (so multiple concurrent jobs spread quickly instead of starving while a busy node polls later)
                    if (
                        explanation.selected_node_id != worker_node_id
                        and (best_score.total_score - worker_score.total_score) > 0.08
                    ):
                        continue

                    attempt_id = f"att_{uuid.uuid4().hex[:10]}"
                    lease_exp = now + timedelta(seconds=max(s.job_lease_timeout_sec, job.timeout_sec + 30))
                    reserve_bytes = res.estimated_ram_mb * MIB

                    job.status = JobStatus.ASSIGNED.value
                    job.assigned_node_id = worker_node_id
                    job.attempt_id = attempt_id
                    job.reserved_ram_bytes = reserve_bytes
                    job.lease_expires_at = lease_exp
                    job.started_at = now
                    job.progress = 0.02
                    job.scheduler_explanation = explanation.model_dump(mode="json")
                    self._append_log(
                        job,
                        f"Assigned to {worker_cand.display_name} ({worker_node_id[:12]}), "
                        f"attempt={attempt_id}, reserved={res.estimated_ram_mb} MB RAM.",
                    )

                    node = sess.get(NodeRecord, worker_node_id)
                    if node is not None:
                        node.reserved_ram_bytes += reserve_bytes
                        active = list(node.active_job_ids or [])
                        if job.job_id not in active:
                            active.append(job.job_id)
                        node.active_job_ids = active

                    self.audit.record(
                        actor=f"worker:{worker_node_id}",
                        action="job.assigned",
                        resource_type="job",
                        resource_id=job.job_id,
                        details={"attempt_id": attempt_id, "score": worker_score.total_score},
                        session=sess,
                    )

                    # Refresh candidate view isn't needed since we return immediately
                    return JobAssignment(
                        job_id=job.job_id,
                        attempt_id=attempt_id,
                        task_type=job.task_type,
                        parameters=job.parameters,
                        resources=res,
                        timeout_sec=job.timeout_sec,
                        lease_expires_at=lease_exp,
                        is_idempotent=job.is_idempotent,
                    )
        return None

    def update_progress(
        self, job_id: str, worker_node_id: str, update: JobProgressUpdate
    ) -> dict[str, object]:
        now = datetime.now(UTC)
        with self.db.session() as sess:
            job = sess.get(JobRecord, job_id)
            if job is None:
                raise KeyError("Job not found")
            if job.assigned_node_id != worker_node_id or job.attempt_id != update.attempt_id:
                raise PermissionError("Attempt mismatch or job reassigned")
            current = JobStatus(job.status)
            if current in TERMINAL_JOB_STATUSES:
                return {"ok": False, "status": job.status, "cancel_requested": job.cancel_requested}
            if current == JobStatus.ASSIGNED and can_transition_job(current, JobStatus.RUNNING):
                job.status = JobStatus.RUNNING.value
            job.progress = max(job.progress, update.progress)
            if update.message:
                self._append_log(job, update.message)
            job.lease_expires_at = now + timedelta(
                seconds=max(self.settings.get().job_lease_timeout_sec, 60)
            )
            return {
                "ok": True,
                "status": job.status,
                "cancel_requested": job.cancel_requested,
            }

    def submit_result(
        self, job_id: str, worker_node_id: str, submission: JobResultSubmission
    ) -> JobDetail:
        """Idempotently record a job result; duplicate submissions for same attempt return cleanly."""
        now = datetime.now(UTC)
        with self.db.session() as sess:
            job = sess.get(JobRecord, job_id)
            if job is None:
                raise KeyError("Job not found")

            # Idempotent duplicate check
            if (
                job.attempt_id == submission.attempt_id
                and JobStatus(job.status) in TERMINAL_JOB_STATUSES
            ):
                return self._to_detail(job, sess)

            if job.assigned_node_id != worker_node_id or job.attempt_id != submission.attempt_id:
                raise PermissionError("Stale attempt or wrong worker for job result")

            self._release_reservation(sess, job)
            for entry in submission.logs[-50:]:
                self._append_log(job, entry.message, entry.level)

            started = ensure_utc(job.started_at)
            dur = submission.duration_sec
            if dur is None and started is not None:
                dur = max(0.0, (now - started).total_seconds())
            job.duration_sec = round(dur, 4) if dur is not None else None
            job.completed_at = now
            job.lease_expires_at = None

            if job.cancel_requested:
                job.status = JobStatus.CANCELLED.value
                job.error_message = "Job cancelled"
                self._append_log(job, "Job finalized as cancelled.", "WARN")
            elif submission.success:
                job.status = JobStatus.COMPLETED.value
                job.progress = 1.0
                job.result = submission.result
                job.output_artifact_hashes = list(submission.output_artifact_hashes)
                job.error_message = None
                self._append_log(job, f"Job completed in {job.duration_sec:.3f}s.")
            else:
                if job.is_idempotent and job.retry_count < job.max_retries:
                    job.retry_count += 1
                    job.status = JobStatus.QUEUED.value
                    job.assigned_node_id = None
                    job.attempt_id = None
                    job.completed_at = None
                    job.progress = 0.0
                    job.error_message = submission.error_message
                    self._append_log(
                        job,
                        f"Attempt failed ({submission.error_message}); re-queued "
                        f"({job.retry_count}/{job.max_retries}).",
                        "WARN",
                    )
                else:
                    job.status = JobStatus.FAILED.value
                    job.error_message = submission.error_message or "Worker reported failure"
                    self._append_log(job, f"Job failed: {job.error_message}", "ERROR")

            self.audit.record(
                actor=f"worker:{worker_node_id}",
                action=f"job.{job.status}",
                resource_type="job",
                resource_id=job_id,
                details={"attempt_id": submission.attempt_id, "duration_sec": job.duration_sec},
                session=sess,
            )
            return self._to_detail(job, sess)

    def cancel_job(self, job_id: str, actor: str) -> JobDetail | None:
        now = datetime.now(UTC)
        with self.db.session() as sess:
            job = sess.get(JobRecord, job_id)
            if job is None:
                return None
            current = JobStatus(job.status)
            if current in TERMINAL_JOB_STATUSES:
                return self._to_detail(job, sess)
            job.cancel_requested = True
            if current == JobStatus.QUEUED:
                job.status = JobStatus.CANCELLED.value
                job.completed_at = now
                job.error_message = f"Cancelled by {actor}"
                self._append_log(job, f"Cancelled while queued by {actor}.", "WARN")
            else:
                self._append_log(job, f"Cancellation requested by {actor}.", "WARN")
            self.audit.record(
                actor=actor,
                action="job.cancel_requested",
                resource_type="job",
                resource_id=job_id,
                session=sess,
            )
            return self._to_detail(job, sess)

    def retry_job(self, job_id: str, actor: str) -> JobDetail | None:
        with self.db.session() as sess:
            job = sess.get(JobRecord, job_id)
            if job is None:
                return None
            current = JobStatus(job.status)
            if not can_transition_job(current, JobStatus.QUEUED):
                raise ValueError(f"Cannot retry job in status {current.value!r}")
            self._release_reservation(sess, job)
            job.status = JobStatus.QUEUED.value
            job.assigned_node_id = None
            job.attempt_id = None
            job.cancel_requested = False
            job.progress = 0.0
            job.error_message = None
            job.completed_at = None
            job.started_at = None
            job.duration_sec = None
            job.retry_count += 1
            self._append_log(job, f"Manually retried by {actor} (retry #{job.retry_count}).")
            self.audit.record(
                actor=actor,
                action="job.retried",
                resource_type="job",
                resource_id=job_id,
                session=sess,
            )
            return self._to_detail(job, sess)

    def recover_expired_leases(self, offline_node_ids: set[str] | None = None) -> int:
        """Re-queue idempotent jobs or fail non-idempotent jobs whose worker disconnected or lease expired."""
        now = datetime.now(UTC)
        offline_node_ids = offline_node_ids or set()
        affected = 0
        with self.db.session() as sess:
            active_jobs = sess.scalars(
                select(JobRecord).where(JobRecord.status.in_(["assigned", "running"]))
            ).all()
            for job in active_jobs:
                lease_exp = ensure_utc(job.lease_expires_at)
                node_offline = job.assigned_node_id in offline_node_ids
                expired = lease_exp is not None and lease_exp <= now
                if not node_offline and not expired:
                    continue

                reason = (
                    f"Assigned worker {job.assigned_node_id} went offline"
                    if node_offline
                    else "Job lease expired (coordinator restart or worker disconnect)"
                )
                self._release_reservation(sess, job)
                if job.cancel_requested:
                    job.status = JobStatus.CANCELLED.value
                    job.completed_at = now
                    job.error_message = "Cancelled"
                elif job.is_idempotent and job.retry_count < job.max_retries:
                    job.retry_count += 1
                    job.status = JobStatus.QUEUED.value
                    job.assigned_node_id = None
                    job.attempt_id = None
                    job.lease_expires_at = None
                    job.progress = 0.0
                    job.error_message = reason
                    self._append_log(
                        job,
                        f"{reason}; re-queued idempotent job ({job.retry_count}/{job.max_retries}).",
                        "WARN",
                    )
                else:
                    job.status = JobStatus.TIMED_OUT.value if expired else JobStatus.FAILED.value
                    job.completed_at = now
                    job.lease_expires_at = None
                    job.error_message = (
                        f"{reason}; not retried "
                        f"({'non-idempotent' if not job.is_idempotent else 'retry limit reached'})."
                    )
                    self._append_log(job, job.error_message, "ERROR")

                self.audit.record(
                    actor="coordinator",
                    action="job.recovered",
                    resource_type="job",
                    resource_id=job.job_id,
                    details={"new_status": job.status, "reason": reason},
                    session=sess,
                )
                affected += 1
        return affected

    def list_jobs(self, status_filter: str | None = None, limit: int = 100) -> list[JobSummary]:
        with self.db.session() as sess:
            stmt = select(JobRecord).order_by(desc(JobRecord.created_at)).limit(limit)
            if status_filter:
                stmt = stmt.where(JobRecord.status == status_filter)
            rows = sess.scalars(stmt).all()
            node_names = {
                n.node_id: n.display_name for n in sess.scalars(select(NodeRecord)).all()
            }
            return [
                JobSummary(
                    job_id=r.job_id,
                    task_type=r.task_type,
                    title=r.title,
                    status=JobStatus(r.status),
                    priority=JobPriority(r.priority),
                    assigned_node_id=r.assigned_node_id,
                    assigned_node_name=node_names.get(r.assigned_node_id or ""),
                    progress=r.progress,
                    retry_count=r.retry_count,
                    max_retries=r.max_retries,
                    estimated_ram_mb=r.estimated_ram_mb,
                    created_at=ensure_utc(r.created_at) or datetime.now(UTC),
                    started_at=ensure_utc(r.started_at),
                    completed_at=ensure_utc(r.completed_at),
                    duration_sec=r.duration_sec,
                    error_message=r.error_message,
                )
                for r in rows
            ]

    def get_job(self, job_id: str) -> JobDetail | None:
        with self.db.session() as sess:
            r = sess.get(JobRecord, job_id)
            if r is None:
                return None
            return self._to_detail(r, sess)

    def _to_detail(self, r: JobRecord, sess: Session) -> JobDetail:
        node_name: str | None = None
        if r.assigned_node_id:
            node = sess.get(NodeRecord, r.assigned_node_id)
            node_name = node.display_name if node else None
        expl = (
            SchedulerExplanation.model_validate(r.scheduler_explanation)
            if r.scheduler_explanation
            else None
        )
        return JobDetail(
            job_id=r.job_id,
            task_type=r.task_type,
            title=r.title,
            status=JobStatus(r.status),
            priority=JobPriority(r.priority),
            assigned_node_id=r.assigned_node_id,
            assigned_node_name=node_name,
            progress=r.progress,
            retry_count=r.retry_count,
            max_retries=r.max_retries,
            estimated_ram_mb=r.estimated_ram_mb,
            created_at=ensure_utc(r.created_at) or datetime.now(UTC),
            started_at=ensure_utc(r.started_at),
            completed_at=ensure_utc(r.completed_at),
            duration_sec=r.duration_sec,
            error_message=r.error_message,
            parameters=dict(r.parameters or {}),
            resources=JobResourceRequirements.model_validate(r.resources or {}),
            is_idempotent=r.is_idempotent,
            timeout_sec=r.timeout_sec,
            attempt_id=r.attempt_id,
            scheduler_explanation=expl,
            result=r.result,
            output_artifact_hashes=list(r.output_artifact_hashes or []),
            logs=[JobLogEntry.model_validate(le) for le in (r.logs or [])],
            created_by=r.created_by,
        )
