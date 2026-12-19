"""File hashing, validation, and chunked artifact verification workload."""

from __future__ import annotations

import base64
import hashlib
import time
from typing import Any

from maccluster_protocol import WorkloadSpec
from pydantic import BaseModel, Field

from ..registry import ExecutionContext


class FileProcessingParams(BaseModel):
    artifact_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    expected_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    inline_text: str | None = Field(default=None, max_length=2_000_000)
    inline_base64: str | None = Field(default=None, max_length=3_000_000)
    chunk_size_bytes: int = Field(default=65536, ge=1024, le=4_194_304)
    verify_utf8: bool = False


class FileProcessingHandler:
    spec = WorkloadSpec(
        task_type="file_processing",
        display_name="File Processing & Verification",
        description="Chunked SHA-256 hashing, integrity verification, and byte/line validation for artifacts or payloads.",
        default_ram_mb=192,
        default_timeout_sec=120,
        is_idempotent=True,
        parameter_schema=FileProcessingParams.model_json_schema(),
    )

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]:
        params = FileProcessingParams.model_validate(parameters)
        sources = [params.artifact_sha256, params.inline_text, params.inline_base64]
        if sum(x is not None for x in sources) != 1:
            raise ValueError("Provide exactly one of artifact_sha256, inline_text, or inline_base64")
        return params.model_dump()

    def execute(self, ctx: ExecutionContext) -> dict[str, Any]:
        params = FileProcessingParams.model_validate(ctx.parameters)
        t0 = time.perf_counter()
        hasher = hashlib.sha256()
        total_bytes = 0
        line_count = 0
        chunks = 0
        utf8_valid: bool | None = None

        ctx.report_progress(0.1, "Starting file verification")

        if params.artifact_sha256 is not None:
            if ctx.get_artifact_path is None:
                raise RuntimeError("Worker artifact resolver not available")
            local_path = ctx.get_artifact_path(params.artifact_sha256)
            expected: str | None = (params.expected_sha256 or params.artifact_sha256).lower()
            source = f"artifact:{params.artifact_sha256[:12]}"
            file_size = max(1, local_path.stat().st_size)
            with local_path.open("rb") as fh:
                while chunk := fh.read(params.chunk_size_bytes):
                    ctx.check_cancelled()
                    hasher.update(chunk)
                    total_bytes += len(chunk)
                    line_count += chunk.count(b"\n")
                    chunks += 1
                    ctx.report_progress(min(0.95, 0.1 + 0.85 * (total_bytes / file_size)))
            if params.verify_utf8:
                try:
                    local_path.read_bytes().decode("utf-8")
                    utf8_valid = True
                except UnicodeDecodeError:
                    utf8_valid = False
        else:
            if params.inline_text is not None:
                raw = params.inline_text.encode("utf-8")
                source = "inline_text"
                utf8_valid = True
            else:
                raw = base64.b64decode(params.inline_base64 or "", validate=True)
                source = "inline_base64"
                if params.verify_utf8:
                    try:
                        raw.decode("utf-8")
                        utf8_valid = True
                    except UnicodeDecodeError:
                        utf8_valid = False
            expected = params.expected_sha256.lower() if params.expected_sha256 else None
            for offset in range(0, len(raw), params.chunk_size_bytes):
                ctx.check_cancelled()
                chunk = raw[offset : offset + params.chunk_size_bytes]
                hasher.update(chunk)
                total_bytes += len(chunk)
                line_count += chunk.count(b"\n")
                chunks += 1

        actual = hasher.hexdigest()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        integrity_ok = True if expected is None else (actual == expected)
        ctx.report_progress(1.0, "Verification complete" if integrity_ok else "Checksum mismatch")
        return {
            "source": source,
            "sha256": actual,
            "expected_sha256": expected,
            "integrity_ok": integrity_ok,
            "size_bytes": total_bytes,
            "line_count": line_count,
            "chunks_processed": chunks,
            "utf8_valid": utf8_valid,
            "elapsed_sec": round(elapsed, 6),
            "throughput_mb_per_sec": round((total_bytes / (1024 * 1024)) / elapsed, 3),
        }
