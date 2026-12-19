"""Logical model registry and physical variant management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from maccluster_protocol import (
    ErrorCode,
    ModelRecordCreate,
    ModelRecordOut,
    ModelVariantCreate,
    ModelVariantOut,
)

from ..core.security import AuthPrincipal, get_principal, require_admin

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelRecordOut])
def list_models(
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> list[ModelRecordOut]:
    return request.app.state.ctx.artifacts.list_models()


@router.post("", response_model=ModelRecordOut, status_code=status.HTTP_201_CREATED)
def create_model(
    req: ModelRecordCreate,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> ModelRecordOut:
    try:
        return request.app.state.ctx.artifacts.create_model(req, actor=principal.actor)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": ErrorCode.CONFLICT, "message": str(exc)},
        ) from exc


@router.post("/{model_id}/variants", response_model=ModelVariantOut, status_code=status.HTTP_201_CREATED)
def add_model_variant(
    model_id: str,
    req: ModelVariantCreate,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> ModelVariantOut:
    try:
        return request.app.state.ctx.artifacts.add_variant(model_id, req, actor=principal.actor)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc


@router.post("/sync-local")
def sync_local_ollama_models(
    request: Request,
    _principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, object]:
    ctx = request.app.state.ctx
    ok, version, raw_models = ctx.ai_provider.check_health()
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": ErrorCode.BACKEND_UNAVAILABLE,
                "message": "Local AI provider (Ollama) is not reachable.",
            },
        )
    added = ctx.artifacts.sync_discovered_ollama_models(raw_models)
    return {"ollama_version": version, "discovered": len(raw_models), "registered_new": added}
