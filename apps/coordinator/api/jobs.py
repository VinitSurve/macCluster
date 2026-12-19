"""Job submission, polling, progress, result upload, cancellation, and retry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from maccluster_protocol import (
    ErrorCode,
    JobAssignment,
    JobCreateRequest,
    JobDetail,
    JobProgressUpdate,
    JobResultSubmission,
    JobSummary,
)
from pydantic import ValidationError

from ..core.security import AuthPrincipal, require_admin, require_worker

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("", response_model=JobDetail, status_code=status.HTTP_201_CREATED)
async def create_job(
    req: JobCreateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> JobDetail:
    ctx = request.app.state.ctx
    try:
        job = ctx.jobs.create_job(req, actor=principal.actor)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc
    await ctx.ws_hub.broadcast("job.created", {"job_id": job.job_id, "task_type": job.task_type})
    return job


@router.get("", response_model=list[JobSummary])
def list_jobs(
    request: Request,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    _principal: AuthPrincipal = Depends(require_admin),
) -> list[JobSummary]:
    return request.app.state.ctx.jobs.list_jobs(status_filter=status_filter, limit=limit)


@router.post("/poll", response_model=JobAssignment | None)
async def poll_job(
    request: Request,
    response: Response,
    principal: AuthPrincipal = Depends(require_worker),
) -> JobAssignment | None:
    ctx = request.app.state.ctx
    assert principal.node_id is not None
    assignment = ctx.jobs.poll_next_job(principal.node_id)
    if assignment is None:
        response.status_code = status.HTTP_204_NO_CONTENT
        return None
    await ctx.ws_hub.broadcast(
        "job.assigned",
        {"job_id": assignment.job_id, "node_id": principal.node_id},
    )
    return assignment


@router.get("/{job_id}", response_model=JobDetail)
def get_job(
    job_id: str,
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> JobDetail:
    job = request.app.state.ctx.jobs.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Job not found"},
        )
    return job


@router.post("/{job_id}/progress")
async def update_progress(
    job_id: str,
    update: JobProgressUpdate,
    request: Request,
    principal: AuthPrincipal = Depends(require_worker),
) -> dict[str, object]:
    ctx = request.app.state.ctx
    assert principal.node_id is not None
    try:
        res = ctx.jobs.update_progress(job_id, principal.node_id, update)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": str(exc)},
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": ErrorCode.CONFLICT, "message": str(exc)},
        ) from exc
    await ctx.ws_hub.broadcast(
        "job.progress",
        {"job_id": job_id, "progress": update.progress, "status": res["status"]},
    )
    return res


@router.post("/{job_id}/result", response_model=JobDetail)
async def submit_result(
    job_id: str,
    submission: JobResultSubmission,
    request: Request,
    principal: AuthPrincipal = Depends(require_worker),
) -> JobDetail:
    ctx = request.app.state.ctx
    assert principal.node_id is not None
    try:
        job = ctx.jobs.submit_result(job_id, principal.node_id, submission)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": str(exc)},
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": ErrorCode.CONFLICT, "message": str(exc)},
        ) from exc
    await ctx.ws_hub.broadcast(
        "job.finished",
        {"job_id": job_id, "status": job.status.value, "node_id": principal.node_id},
    )
    return job


@router.post("/{job_id}/cancel", response_model=JobDetail)
async def cancel_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> JobDetail:
    ctx = request.app.state.ctx
    job = ctx.jobs.cancel_job(job_id, actor=principal.actor)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Job not found"},
        )
    await ctx.ws_hub.broadcast("job.cancelled", {"job_id": job_id, "status": job.status.value})
    return job


@router.post("/{job_id}/retry", response_model=JobDetail)
async def retry_job(
    job_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> JobDetail:
    ctx = request.app.state.ctx
    try:
        job = ctx.jobs.retry_job(job_id, actor=principal.actor)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": ErrorCode.INVALID_STATE_TRANSITION, "message": str(exc)},
        ) from exc
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Job not found"},
        )
    await ctx.ws_hub.broadcast("job.retried", {"job_id": job_id})
    return job
