"""Health and readiness endpoints."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Request
from maccluster_common.constants import PROTOCOL_VERSION, VERSION

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    ctx = request.app.state.ctx
    return {
        "status": "ok",
        "version": VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "tls_enabled": ctx.config.tls_enabled,
        "server_time": datetime.now(UTC).isoformat(),
    }


@router.get("/ready")
def ready(request: Request) -> dict[str, object]:
    ctx = request.app.state.ctx
    # Verify DB read works
    node_count = len(ctx.nodes.list_nodes())
    return {
        "ready": True,
        "registered_nodes": node_count,
        "ws_clients": ctx.ws_hub.count(),
    }
