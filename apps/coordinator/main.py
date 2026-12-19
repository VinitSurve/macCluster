"""FastAPI application factory and background lifecycle for MacCluster AI coordinator."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from maccluster_common.constants import API_PREFIX, VERSION
from maccluster_common.logging import configure_logging, get_logger
from maccluster_protocol import ErrorCode, ErrorResponse, NodeStatus
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from .api import artifacts, cluster, health, inference, jobs, models, nodes, scheduler, training, ws
from .context import CoordinatorContext
from .core.config import CoordinatorConfig
from .core.security import SlidingWindowRateLimiter, bootstrap_admin_credential
from .services.ollama_service import ModelProvider

logger = get_logger(__name__)


class _SecurityAndLimitsMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any, config: CoordinatorConfig) -> None:
        super().__init__(app)
        self.config = config
        self.limiter = SlidingWindowRateLimiter(config.rate_limit_per_min)

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        req_id = uuid.uuid4().hex[:10]
        request.state.request_id = req_id
        path = request.url.path

        # Rate limit API routes (exempt lightweight health/static assets)
        if path.startswith(API_PREFIX) and not path.endswith(("/health", "/ready")):
            client_ip = request.client.host if request.client else "unknown"
            # Exempt artifact uploads/downloads from tight counting if needed; still bounded
            if not self.limiter.allow(client_ip):
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content=ErrorResponse(
                        code=ErrorCode.RATE_LIMITED,
                        message="Rate limit exceeded",
                        request_id=req_id,
                    ).model_dump(),
                )

        # Enforce JSON body size limit (multipart artifact uploads use streaming max_artifact_bytes)
        content_type = request.headers.get("content-type", "")
        content_length = request.headers.get("content-length")
        if (
            content_length
            and content_length.isdigit()
            and "multipart/form-data" not in content_type.lower()
            and int(content_length) > self.config.max_json_body_bytes
        ):
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content=ErrorResponse(
                    code=ErrorCode.PAYLOAD_TOO_LARGE,
                    message=f"Request body exceeds {self.config.max_json_body_bytes} bytes",
                    request_id=req_id,
                ).model_dump(),
            )

        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response


async def _monitor_loop(ctx: CoordinatorContext, stop_event: asyncio.Event) -> None:
    tick = 0
    while not stop_event.is_set():
        try:
            changes = ctx.nodes.sweep_node_health()
            offline_ids = {
                c["node_id"] for c in changes if c["to"] == NodeStatus.OFFLINE.value
            }
            for ch in changes:
                await ctx.ws_hub.broadcast("node.status_changed", ch)
            recovered = ctx.jobs.recover_expired_leases(offline_node_ids=offline_ids)
            if recovered:
                await ctx.ws_hub.broadcast("jobs.recovered", {"count": recovered})
            tick += 1
            if tick % 100 == 0:
                ctx.nodes.prune_metrics(ctx.config.metric_retention_hours)
        except Exception:
            logger.exception("Error in coordinator background monitor loop")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=ctx.config.monitor_interval_sec)


def create_app(
    config: CoordinatorConfig | None = None,
    ai_provider: ModelProvider | None = None,
    start_monitor: bool = True,
) -> FastAPI:
    cfg = config or CoordinatorConfig.from_env()
    configure_logging(cfg.log_level, json_format=cfg.log_json)

    ctx = CoordinatorContext.build(cfg, ai_provider=ai_provider)
    bootstrap_admin_credential(ctx.db, cfg)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.ctx = ctx
        # Recover any stale/expired leases after a coordinator restart
        recovered = ctx.jobs.recover_expired_leases()
        if recovered:
            logger.info("Recovered %d job(s) with expired leases on startup", recovered)

        # Sync existing local Ollama models metadata (non-destructive, zero downloads)
        ok, ver, raw_models = ctx.ai_provider.check_health()
        if ok:
            added = ctx.artifacts.sync_discovered_ollama_models(raw_models)
            logger.info(
                "Local AI provider %r online (v%s, %d models discovered, %d newly registered)",
                ctx.ai_provider.name,
                ver or "?",
                len(raw_models),
                added,
            )
        else:
            logger.info(
                "Local AI provider %r unavailable; operating in offline mode for core cluster functions.",
                ctx.ai_provider.name,
            )

        stop_event = asyncio.Event()
        task: asyncio.Task[None] | None = None
        if start_monitor:
            task = asyncio.create_task(_monitor_loop(ctx, stop_event))
        try:
            yield
        finally:
            stop_event.set()
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            ctx.db.dispose()

    app = FastAPI(
        title="MacCluster AI Coordinator",
        version=VERSION,
        description="Cross-platform heterogeneous distributed AI computing platform API.",
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=f"{API_PREFIX}/docs",
        lifespan=lifespan,
    )
    app.state.ctx = ctx

    app.add_middleware(_SecurityAndLimitsMiddleware, config=cfg)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def _http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            body = ErrorResponse(
                code=ErrorCode(exc.detail["code"]),
                message=str(exc.detail.get("message", "")),
                details=exc.detail.get("details", {}),
                request_id=req_id,
            )
        else:
            code = ErrorCode.NOT_FOUND if exc.status_code == 404 else ErrorCode.INTERNAL_ERROR
            if exc.status_code == 401:
                code = ErrorCode.UNAUTHORIZED
            elif exc.status_code == 403:
                code = ErrorCode.FORBIDDEN
            body = ErrorResponse(code=code, message=str(exc.detail), request_id=req_id)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(), headers=exc.headers)

    app.include_router(health.router, prefix=API_PREFIX)
    app.include_router(cluster.router, prefix=API_PREFIX)
    app.include_router(nodes.router, prefix=API_PREFIX)
    app.include_router(jobs.router, prefix=API_PREFIX)
    app.include_router(scheduler.router, prefix=API_PREFIX)
    app.include_router(artifacts.router, prefix=API_PREFIX)
    app.include_router(models.router, prefix=API_PREFIX)
    app.include_router(inference.router, prefix=API_PREFIX)
    app.include_router(training.router, prefix=API_PREFIX)
    app.include_router(ws.router)

    # Serve built React dashboard (SPA) if present
    dist = cfg.dashboard_dist_dir
    if dist and dist.is_dir():
        index_file = dist / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> Response:
            if full_path.startswith(("api/", "ws")):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (dist / full_path).resolve()
            if (
                full_path
                and dist.resolve() in candidate.parents
                and candidate.is_file()
            ):
                return FileResponse(candidate)
            if index_file.is_file():
                return FileResponse(index_file)
            raise HTTPException(status_code=404, detail="Dashboard not built")
    else:

        @app.get("/", include_in_schema=False)
        async def root_info() -> dict[str, object]:
            return {
                "service": "MacCluster AI Coordinator",
                "version": VERSION,
                "docs": f"{API_PREFIX}/docs",
                "dashboard": "Build apps/dashboard to serve UI at /",
            }

    return app
