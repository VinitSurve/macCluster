"""Node enrollment, registration, heartbeat, inventory, and administration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from maccluster_protocol import (
    EnrollmentTokenCreate,
    EnrollmentTokenCreated,
    EnrollmentTokenInfo,
    ErrorCode,
    HeartbeatRequest,
    HeartbeatResponse,
    MetricSample,
    NodeDetail,
    NodeRegisterRequest,
    NodeRegisterResponse,
    NodeSummary,
    NodeUpdateRequest,
)

from ..core.security import AuthPrincipal, require_admin, require_worker

router = APIRouter(prefix="/nodes", tags=["nodes"])


@router.post(
    "/enrollment-tokens",
    response_model=EnrollmentTokenCreated,
    status_code=status.HTTP_201_CREATED,
)
def create_enrollment_token(
    req: EnrollmentTokenCreate,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> EnrollmentTokenCreated:
    return request.app.state.ctx.nodes.create_enrollment_token(req, actor=principal.actor)


@router.get("/enrollment-tokens", response_model=list[EnrollmentTokenInfo])
def list_enrollment_tokens(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> list[EnrollmentTokenInfo]:
    return request.app.state.ctx.nodes.list_enrollment_tokens()


@router.delete("/enrollment-tokens/{token_id}")
def revoke_enrollment_token(
    token_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, bool]:
    ok = request.app.state.ctx.nodes.revoke_enrollment_token(token_id, actor=principal.actor)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Enrollment token not found"},
        )
    return {"revoked": True}


@router.post("/register", response_model=NodeRegisterResponse, status_code=status.HTTP_201_CREATED)
async def register_node(req: NodeRegisterRequest, request: Request) -> NodeRegisterResponse:
    ctx = request.app.state.ctx
    try:
        resp = ctx.nodes.register_node(req)
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": ErrorCode.UNAUTHORIZED, "message": str(exc)},
        ) from exc
    await ctx.ws_hub.broadcast(
        "node.registered", {"node_id": req.node_id, "display_name": req.display_name}
    )
    return resp


@router.post("/heartbeat", response_model=HeartbeatResponse)
async def heartbeat(
    hb: HeartbeatRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_worker),
) -> HeartbeatResponse:
    ctx = request.app.state.ctx
    assert principal.node_id is not None
    try:
        resp = ctx.nodes.process_heartbeat(principal.node_id, hb)
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": ErrorCode.UNAUTHORIZED, "message": str(exc)},
        ) from exc
    await ctx.ws_hub.broadcast(
        "node.heartbeat",
        {
            "node_id": principal.node_id,
            "status": resp.status.value,
            "cpu_percent": hb.cpu_percent,
            "ram_percent": hb.ram_percent,
            "active_jobs": len(hb.active_job_ids),
        },
    )
    return resp


@router.get("", response_model=list[NodeSummary])
def list_nodes(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> list[NodeSummary]:
    return request.app.state.ctx.nodes.list_nodes()


@router.get("/{node_id}", response_model=NodeDetail)
def get_node(
    node_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> NodeDetail:
    _ = principal
    node = request.app.state.ctx.nodes.get_node(node_id)
    if node is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Node not found"},
        )
    return node


@router.patch("/{node_id}", response_model=NodeDetail)
async def update_node(
    node_id: str,
    req: NodeUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> NodeDetail:
    ctx = request.app.state.ctx
    node = ctx.nodes.update_node(node_id, req, actor=principal.actor)
    if node is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Node not found"},
        )
    await ctx.ws_hub.broadcast("node.updated", {"node_id": node_id, "status": node.status.value})
    return node


@router.post("/{node_id}/revoke")
async def revoke_node(
    node_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, bool]:
    ctx = request.app.state.ctx
    ok = ctx.nodes.revoke_node(node_id, actor=principal.actor)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Node not found"},
        )
    # Requeue/recover any active jobs assigned to the revoked node
    ctx.jobs.recover_expired_leases(offline_node_ids={node_id})
    await ctx.ws_hub.broadcast("node.revoked", {"node_id": node_id})
    return {"revoked": True}


@router.get("/{node_id}/metrics", response_model=list[MetricSample])
def node_metrics(
    node_id: str,
    request: Request,
    limit: int = Query(default=120, ge=1, le=1000),
    _principal: AuthPrincipal = Depends(require_admin),
) -> list[MetricSample]:
    ctx = request.app.state.ctx
    if ctx.nodes.get_node(node_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Node not found"},
        )
    return ctx.nodes.get_metrics(node_id, limit=limit)
