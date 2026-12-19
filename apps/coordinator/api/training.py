"""Authenticated pipeline-parallel training API & TLS tensor relay endpoints."""

from __future__ import annotations

import hashlib
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from maccluster_protocol import ErrorCode, RoleScope
from pydantic import BaseModel, Field

from ..core.security import AuthPrincipal, get_principal, require_admin

router = APIRouter(prefix="/training", tags=["training"])


class TrainingRunCreate(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    mode: str = Field(default="pipeline_parallel", pattern="^(single_node|pipeline_parallel)$")
    model_name: str = Field(default="qwen3:8b", min_length=1, max_length=128)
    dataset_sha256: str | None = None
    total_steps: int = Field(default=10, ge=1, le=10000)
    config: dict[str, Any] = Field(default_factory=dict)


class StageMetricIn(BaseModel):
    step: int = Field(ge=0)
    stage_idx: int = Field(ge=0)
    direction: str = Field(pattern="^(fwd|bwd|val)$")
    compute_ms: float = Field(ge=0.0)
    comm_ms: float = Field(default=0.0, ge=0.0)
    bytes_sent: int = Field(default=0, ge=0)
    bytes_recv: int = Field(default=0, ge=0)
    rss_mb: float = Field(default=0.0, ge=0.0)
    cpu_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    thermal_pressure: str | None = None


class StepLossIn(BaseModel):
    kind: str = Field(default="train", pattern="^(train|val)$")
    step: int = Field(ge=0)
    loss: float
    tokens_per_sec: float | None = None


class CheckpointIn(BaseModel):
    stage_idx: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class FinalizeIn(BaseModel):
    status: str = Field(pattern="^(running|completed|failed|cancelled)$")
    summary: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


@router.post("/runs", status_code=status.HTTP_201_CREATED)
def create_training_run(
    req: TrainingRunCreate,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, Any]:
    return request.app.state.ctx.training.create_run(
        title=req.title,
        mode=req.mode,
        model_name=req.model_name,
        config_json=req.config,
        dataset_sha256=req.dataset_sha256,
        total_steps=req.total_steps,
        actor=principal.actor,
    )


@router.get("/runs")
def list_training_runs(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> list[dict[str, Any]]:
    return request.app.state.ctx.training.list_runs()


@router.get("/runs/{run_id}")
def get_training_run(
    run_id: str,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, Any]:
    run = request.app.state.ctx.training.get_run(run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Training run not found"},
        )
    return run


@router.post("/runs/{run_id}/tensors/{step}/{direction}/{from_stage}")
async def upload_relay_tensor(
    run_id: str,
    step: int,
    direction: str,
    from_stage: int,
    request: Request,
    principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, Any]:
    if direction not in ("fwd", "bwd"):
        raise HTTPException(status_code=400, detail="direction must be fwd or bwd")
    ctx = request.app.state.ctx
    # Authorization: only admin OR the worker assigned to `from_stage` may push this tensor
    if principal.role == RoleScope.WORKER:
        owner = ctx.training.stage_owner(run_id, from_stage)
        if owner and owner != principal.node_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"code": ErrorCode.FORBIDDEN, "message": f"Worker does not own stage {from_stage}"},
            )
    payload = await request.body()
    expected_sha = request.headers.get("x-tensor-sha256")
    actual_sha = hashlib.sha256(payload).hexdigest()
    if expected_sha and expected_sha.lower() != actual_sha:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": ErrorCode.INTEGRITY_ERROR, "message": "Tensor SHA-256 mismatch"},
        )
    shape = request.headers.get("x-tensor-shape", "")
    dtype = request.headers.get("x-tensor-dtype", "float16")
    try:
        await ctx.training.relay.put(run_id, step, direction, from_stage, payload, shape, dtype)
    except MemoryError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    return {"ok": True, "sha256": actual_sha, "bytes": len(payload)}


@router.get("/runs/{run_id}/tensors/{step}/{direction}/{from_stage}")
async def fetch_relay_tensor(
    run_id: str,
    step: int,
    direction: str,
    from_stage: int,
    request: Request,
    timeout_sec: float = Query(default=120.0, ge=1.0, le=300.0),
    principal: AuthPrincipal = Depends(get_principal),
) -> Response:
    if direction not in ("fwd", "bwd"):
        raise HTTPException(status_code=400, detail="direction must be fwd or bwd")
    ctx = request.app.state.ctx
    dst_stage = from_stage + 1 if direction == "fwd" else from_stage - 1
    if principal.role == RoleScope.WORKER:
        owner = ctx.training.stage_owner(run_id, dst_stage)
        if owner and owner != principal.node_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"code": ErrorCode.FORBIDDEN, "message": f"Worker does not own stage {dst_stage}"},
            )
    item = await ctx.training.relay.take(run_id, step, direction, from_stage, timeout_sec=timeout_sec)
    if item is None:
        raise HTTPException(status_code=status.HTTP_408_REQUEST_TIMEOUT, detail="Timed out waiting for upstream/downstream tensor")
    return Response(
        content=item.payload,
        media_type="application/octet-stream",
        headers={
            "X-Tensor-Shape": item.shape,
            "X-Tensor-Dtype": item.dtype,
            "X-Tensor-SHA256": item.sha256,
        },
    )


@router.post("/runs/{run_id}/stage-metrics")
def post_stage_metric(
    run_id: str,
    body: StageMetricIn,
    request: Request,
    principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, bool]:
    ctx = request.app.state.ctx
    node_id = principal.node_id or "coordinator"
    ctx.training.record_stage_metric(run_id, {**body.model_dump(), "node_id": node_id})
    return {"ok": True}


@router.post("/runs/{run_id}/loss")
async def post_loss(
    run_id: str,
    body: StepLossIn,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, bool]:
    ctx = request.app.state.ctx
    ctx.training.record_loss(run_id, body.kind, body.step, body.loss, body.tokens_per_sec)
    await ctx.ws_hub.broadcast("training.loss", {"run_id": run_id, "kind": body.kind, "step": body.step, "loss": body.loss})
    return {"ok": True}


@router.post("/runs/{run_id}/checkpoint")
def post_checkpoint(
    run_id: str,
    body: CheckpointIn,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, bool]:
    request.app.state.ctx.training.record_checkpoint(run_id, body.stage_idx, body.sha256)
    return {"ok": True}


@router.post("/runs/{run_id}/status")
async def set_run_status(
    run_id: str,
    body: FinalizeIn,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, Any]:
    ctx = request.app.state.ctx
    res = ctx.training.finalize_run(run_id, body.status, body.summary, body.error_message)
    if res is None:
        raise HTTPException(status_code=404, detail="Training run not found")
    if body.status in ("completed", "failed", "cancelled"):
        await ctx.training.relay.purge_run(run_id)
    await ctx.ws_hub.broadcast("training.status", {"run_id": run_id, "status": body.status})
    return res
