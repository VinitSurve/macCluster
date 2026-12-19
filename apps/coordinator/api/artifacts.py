"""Content-addressed artifact upload, verification, and resumable download endpoints."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from maccluster_artifacts import InsufficientStorageError, IntegrityError
from maccluster_protocol import ArtifactMetadata, ArtifactType, ErrorCode

from ..core.security import AuthPrincipal, get_principal, require_admin

router = APIRouter(prefix="/artifacts", tags=["artifacts"])

_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


async def _iter_upload(file: UploadFile, chunk_size: int = 1024 * 1024) -> AsyncIterator[bytes]:
    while chunk := await file.read(chunk_size):
        yield chunk


@router.post("", response_model=ArtifactMetadata, status_code=status.HTTP_201_CREATED)
async def upload_artifact(
    request: Request,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    artifact_type: ArtifactType = Form(default=ArtifactType.DATASET),
    model_format: str | None = Form(default=None),
    expected_sha256: str | None = Form(default=None),
    metadata_json: str = Form(default="{}"),
    principal: AuthPrincipal = Depends(get_principal),
) -> ArtifactMetadata:
    ctx = request.app.state.ctx
    try:
        meta_dict = json.loads(metadata_json) if metadata_json else {}
        if not isinstance(meta_dict, dict):
            raise ValueError("metadata_json must be a JSON object")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc

    try:
        artifact = await ctx.artifacts.store_upload(
            name=name or file.filename or "artifact",
            artifact_type=artifact_type,
            chunks=_iter_upload(file),
            actor=principal.actor,
            content_type=file.content_type or "application/octet-stream",
            model_format=model_format,
            expected_sha256=expected_sha256,
            metadata=meta_dict,
        )
    except IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": ErrorCode.INTEGRITY_ERROR, "message": str(exc)},
        ) from exc
    except InsufficientStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail={"code": ErrorCode.INSUFFICIENT_STORAGE, "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={"code": ErrorCode.PAYLOAD_TOO_LARGE, "message": str(exc)},
        ) from exc

    await ctx.ws_hub.broadcast("artifact.uploaded", {"sha256": artifact.sha256, "name": artifact.name})
    return artifact


@router.get("", response_model=list[ArtifactMetadata])
def list_artifacts(
    request: Request,
    artifact_type: str | None = Query(default=None),
    _principal: AuthPrincipal = Depends(get_principal),
) -> list[ArtifactMetadata]:
    return request.app.state.ctx.artifacts.list_artifacts(artifact_type=artifact_type)


@router.get("/{sha256}", response_model=ArtifactMetadata)
def get_artifact_metadata(
    sha256: str,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> ArtifactMetadata:
    art = request.app.state.ctx.artifacts.get_artifact(sha256)
    if art is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Artifact not found"},
        )
    return art


@router.post("/{sha256}/verify")
def verify_artifact(
    sha256: str,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> dict[str, object]:
    ctx = request.app.state.ctx
    try:
        ok = ctx.artifacts.verify_artifact(sha256)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc
    if not ok and ctx.artifacts.get_artifact(sha256) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Artifact not found"},
        )
    return {"sha256": sha256.lower(), "integrity_ok": ok}


@router.get("/{sha256}/download")
def download_artifact(
    sha256: str,
    request: Request,
    _principal: AuthPrincipal = Depends(get_principal),
) -> StreamingResponse:
    ctx = request.app.state.ctx
    meta = ctx.artifacts.get_artifact(sha256)
    if meta is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Artifact not found"},
        )
    try:
        blob_path = ctx.artifacts.blob_path(sha256)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": ErrorCode.VALIDATION_ERROR, "message": str(exc)},
        ) from exc
    if not blob_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Artifact blob missing on disk"},
        )

    total_size = blob_path.stat().st_size
    range_header = request.headers.get("range")
    start = 0
    end = max(0, total_size - 1)
    status_code = status.HTTP_200_OK
    headers = {
        "Accept-Ranges": "bytes",
        "ETag": f'"{meta.sha256}"',
        "X-MacCluster-SHA256": meta.sha256,
        "Content-Disposition": f'attachment; filename="{meta.name}"',
    }

    if range_header and total_size > 0:
        match = _RANGE_RE.match(range_header.strip())
        if not match:
            raise HTTPException(status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE)
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else total_size - 1
        if start >= total_size or end < start:
            raise HTTPException(status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE)
        end = min(end, total_size - 1)
        status_code = status.HTTP_206_PARTIAL_CONTENT
        headers["Content-Range"] = f"bytes {start}-{end}/{total_size}"

    content_len = 0 if total_size == 0 else (end - start + 1)
    headers["Content-Length"] = str(content_len)
    stream = ctx.store.iter_range(meta.sha256, start=start, end=end) if content_len > 0 else iter(())
    return StreamingResponse(
        stream, status_code=status_code, media_type=meta.content_type, headers=headers
    )


@router.delete("/{sha256}")
def delete_artifact(
    sha256: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_admin),
) -> dict[str, bool]:
    ok = request.app.state.ctx.artifacts.delete_artifact(sha256, actor=principal.actor)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": ErrorCode.NOT_FOUND, "message": "Artifact not found"},
        )
    return {"deleted": True}
