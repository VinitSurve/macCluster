"""WebSocket hub broadcasting live cluster, node, job, and metric events."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from fastapi import WebSocket
from maccluster_common.logging import get_logger
from maccluster_protocol import WSEvent

logger = get_logger(__name__)


class WebSocketHub:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def register(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.add(ws)

    async def unregister(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(ws)

    async def broadcast(self, event: str, data: dict[str, Any]) -> None:
        envelope = WSEvent(event=event, ts=datetime.now(UTC), data=data).model_dump(mode="json")
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(envelope)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)

    def count(self) -> int:
        return len(self._connections)
