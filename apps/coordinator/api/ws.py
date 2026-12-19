"""Authenticated WebSocket endpoint for live dashboard updates."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from maccluster_protocol import RoleScope

from ..core.security import resolve_token_principal

router = APIRouter(tags=["websocket"])


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    ctx = ws.app.state.ctx
    await ws.accept()

    # Authenticate via header/cookie OR first JSON auth frame (avoids leaking secrets in query URLs)
    token: str | None = None
    auth_header = ws.headers.get("authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    if not token:
        token = ws.cookies.get("maccluster_session")

    principal = resolve_token_principal(ctx.db, token)
    if principal is None:
        try:
            msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
            if isinstance(msg, dict) and msg.get("type") == "auth":
                principal = resolve_token_principal(ctx.db, str(msg.get("token", "")))
        except Exception:
            principal = None

    if principal is None or principal.role != RoleScope.ADMIN:
        await ws.close(code=4401, reason="Unauthorized")
        return

    await ctx.ws_hub.register(ws)
    try:
        await ws.send_json(
            {
                "event": "connected",
                "ts": datetime.now(UTC).isoformat(),
                "data": {"actor": principal.actor},
            }
        )
        while True:
            # Keepalive / ignore unexpected client messages
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_json({"event": "pong", "ts": datetime.now(UTC).isoformat(), "data": {}})
    except WebSocketDisconnect:
        pass
    finally:
        await ctx.ws_hub.unregister(ws)
