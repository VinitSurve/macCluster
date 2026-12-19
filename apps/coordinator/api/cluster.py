"""Cluster overview, workloads, audit log, and settings endpoints."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from maccluster_common.constants import VERSION
from maccluster_protocol import (
    AuditEventOut,
    ClusterOverview,
    ErrorCode,
    NodeStatus,
    SettingsPayload,
    WorkloadSpec,
)
from sqlalchemy import select

from ..core.security import AuthPrincipal, require_admin
from ..database.models import JobRecord
from ..database.session import ensure_utc

router = APIRouter(tags=["cluster"])


@router.get("/cluster/overview", response_model=ClusterOverview)
def cluster_overview(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> ClusterOverview:
    ctx = request.app.state.ctx
    nodes = ctx.nodes.list_nodes()
    online_set = {NodeStatus.ONLINE, NodeStatus.IDLE, NodeStatus.BUSY}
    online = [n for n in nodes if n.status in online_set and not n.revoked]
    degraded = [n for n in nodes if n.status == NodeStatus.DEGRADED and not n.revoked]
    offline = [n for n in nodes if n.status in {NodeStatus.OFFLINE, NodeStatus.UNAVAILABLE} or n.revoked]

    now = datetime.now(UTC)
    one_hour_ago = now - timedelta(hours=1)
    with ctx.db.session() as sess:
        jobs = sess.scalars(select(JobRecord)).all()
        queued = sum(1 for j in jobs if j.status == "queued")
        running = sum(1 for j in jobs if j.status in {"assigned", "running"})
        completed = sum(1 for j in jobs if j.status == "completed")
        failed = sum(1 for j in jobs if j.status in {"failed", "timed_out"})
        cancelled = sum(1 for j in jobs if j.status == "cancelled")
        completed_recent = sum(
            1
            for j in jobs
            if j.status == "completed"
            and j.completed_at is not None
            and (ensure_utc(j.completed_at) or now) >= one_hour_ago
        )

    if not nodes:
        cluster_status = "empty"
    elif online and not degraded:
        cluster_status = "healthy"
    elif online or degraded:
        cluster_status = "degraded"
    else:
        cluster_status = "offline"

    s = ctx.settings.get()
    ai_ok, _, raw_models = ctx.ai_provider.check_health()
    model_names = {str(m.get("name", "")).lower() for m in raw_models}
    default_model_avail = s.default_model.lower() in model_names or any(
        n.split(":")[0] == s.default_model.lower() for n in model_names
    )

    return ClusterOverview(
        cluster_status=cluster_status,
        total_nodes=len(nodes),
        online_nodes=len(online),
        degraded_nodes=len(degraded),
        offline_nodes=len(offline),
        total_logical_cores=sum(n.logical_cores for n in nodes if not n.revoked),
        total_physical_cores=sum(
            (n.physical_cores or n.logical_cores) for n in nodes if not n.revoked
        ),
        total_physical_ram_bytes=sum(n.total_ram_bytes for n in nodes if not n.revoked),
        available_ram_bytes_online=sum(n.available_ram_bytes for n in online),
        reserved_ram_bytes_online=sum(n.reserved_ram_bytes for n in online),
        gpu_nodes=sum(1 for n in nodes if not n.revoked and len(n.gpus) > 0),
        cuda_capable_nodes=sum(
            1 for n in nodes if not n.revoked and any(g.supports_cuda for g in n.gpus)
        ),
        metal_capable_nodes=sum(
            1 for n in nodes if not n.revoked and any(g.supports_metal for g in n.gpus)
        ),
        queued_jobs=queued,
        running_jobs=running,
        completed_jobs=completed,
        failed_jobs=failed,
        cancelled_jobs=cancelled,
        throughput_jobs_per_min=round(completed_recent / 60.0, 3),
        ai_provider=ctx.ai_provider.name,
        ai_available=ai_ok,
        default_model=s.default_model,
        default_model_available=default_model_avail,
        server_time=now,
        version=VERSION,
    )


@router.get("/workloads", response_model=list[WorkloadSpec])
def list_workloads(request: Request) -> list[WorkloadSpec]:
    return request.app.state.ctx.workloads.list_specs()


@router.get("/audit", response_model=list[AuditEventOut])
def list_audit_events(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    _principal: AuthPrincipal = Depends(require_admin),
) -> list[AuditEventOut]:
    return request.app.state.ctx.audit.list_recent(limit=limit)


@router.get("/settings", response_model=SettingsPayload)
def get_settings(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> SettingsPayload:
    return request.app.state.ctx.settings.get()


@router.put("/settings", response_model=SettingsPayload)
def update_settings(
    payload: SettingsPayload,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> SettingsPayload:
    ctx = request.app.state.ctx
    try:
        updated = ctx.settings.update(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc
    ctx.refresh_ai_provider()
    ctx.audit.record(
        actor=principal.actor,
        action="settings.updated",
        resource_type="settings",
        resource_id="cluster_settings",
        details={"ai_provider": updated.ai_provider, "default_model": updated.default_model},
    )
    return updated
