"""Scheduler dry-run and explanation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from maccluster_protocol import ErrorCode, SchedulerDryRunRequest, SchedulerExplanation

from ..core.security import AuthPrincipal, require_admin

router = APIRouter(prefix="/scheduler", tags=["scheduler"])


@router.post("/dry-run", response_model=SchedulerExplanation)
def dry_run_schedule(
    req: SchedulerDryRunRequest,
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> SchedulerExplanation:
    ctx = request.app.state.ctx
    if ctx.workloads.get(req.task_type) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": ErrorCode.VALIDATION_ERROR,
                "message": f"Unknown workload type {req.task_type!r}",
            },
        )
    return ctx.jobs.dry_run(req.task_type, req.resources)
