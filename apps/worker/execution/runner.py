"""Constrained workload handler executor with cancellation and artifact integration."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from maccluster_protocol import JobAssignment, JobLogEntry, JobResultSubmission
from maccluster_workloads import ExecutionContext, JobCancelledError, WorkloadRegistry

from ..backends.ollama_backend import OllamaWorkerBackend
from ..cache.manager import WorkerArtifactCache


class _CancelFlag:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


class WorkloadExecutor:
    def __init__(
        self,
        registry: WorkloadRegistry,
        cache: WorkerArtifactCache,
        coordinator_url: str,
        worker_token: str,
        ollama_backend: OllamaWorkerBackend,
        verify_ca: str | bool = True,
    ) -> None:
        self.registry = registry
        self.cache = cache
        self.coordinator_url = coordinator_url.rstrip("/")
        self.worker_token = worker_token
        self.ollama_backend = ollama_backend
        self.verify_ca = verify_ca
        self._cancels: dict[str, _CancelFlag] = {}
        self._lock = threading.Lock()

    def request_cancel(self, job_id: str) -> None:
        with self._lock:
            flag = self._cancels.get(job_id)
            if flag is not None:
                flag.cancel()

    def _upload_output_artifact(self, filename: str, payload: bytes, content_type: str) -> str:
        digest = self.cache.put_bytes(payload)
        url = f"{self.coordinator_url}/api/v1/artifacts"
        headers = {"Authorization": f"Bearer {self.worker_token}"}
        with httpx.Client(timeout=120.0, verify=self.verify_ca) as client:
            resp = client.post(
                url,
                headers=headers,
                data={
                    "name": filename,
                    "artifact_type": "job_output",
                    "expected_sha256": digest,
                },
                files={"file": (filename, payload, content_type)},
            )
            resp.raise_for_status()
        return digest

    def run_job(
        self,
        assignment: JobAssignment,
        progress_cb: Callable[[float, str | None], None],
    ) -> JobResultSubmission:
        flag = _CancelFlag()
        with self._lock:
            self._cancels[assignment.job_id] = flag

        t0 = time.perf_counter()
        output_hashes: list[str] = []
        logs: list[JobLogEntry] = []

        def _get_artifact(sha256: str) -> Path:
            return self.cache.ensure_cached(
                sha256=sha256,
                coordinator_url=self.coordinator_url,
                worker_token=self.worker_token,
                verify_ca=self.verify_ca,
            )

        def _save_output(filename: str, payload: bytes, content_type: str) -> str:
            h = self._upload_output_artifact(filename, payload, content_type)
            output_hashes.append(h)
            return h

        try:
            # Prefetch any declared required artifacts before invoking handler
            for req_hash in assignment.resources.required_artifact_hashes:
                if flag.is_cancelled():
                    raise JobCancelledError("Cancelled during artifact fetch")
                _get_artifact(req_hash)

            handler = self.registry.require(assignment.task_type)
            validated = handler.validate_parameters(assignment.parameters)
            inference_backend = (
                self.ollama_backend
                if assignment.task_type == "ai_inference" and self.ollama_backend.is_available()
                else None
            )
            ctx = ExecutionContext(
                job_id=assignment.job_id,
                attempt_id=assignment.attempt_id,
                parameters=validated,
                report_progress=progress_cb,
                cancellation=flag,
                get_artifact_path=_get_artifact,
                save_output_artifact=_save_output,
                inference_backend=inference_backend,
            )
            result: dict[str, Any] = handler.execute(ctx)
            for msg in ctx.logs:
                logs.append(JobLogEntry(ts=datetime.now(UTC), level="INFO", message=msg))
            elapsed = round(time.perf_counter() - t0, 4)
            return JobResultSubmission(
                attempt_id=assignment.attempt_id,
                success=True,
                result=result,
                output_artifact_hashes=output_hashes,
                logs=logs,
                duration_sec=elapsed,
            )
        except JobCancelledError as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            logs.append(JobLogEntry(ts=datetime.now(UTC), level="WARN", message=str(exc)))
            return JobResultSubmission(
                attempt_id=assignment.attempt_id,
                success=False,
                error_message="Job cancelled",
                logs=logs,
                duration_sec=elapsed,
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            logs.append(JobLogEntry(ts=datetime.now(UTC), level="ERROR", message=str(exc)))
            return JobResultSubmission(
                attempt_id=assignment.attempt_id,
                success=False,
                error_message=f"{type(exc).__name__}: {exc}",
                logs=logs,
                duration_sec=elapsed,
            )
        finally:
            with self._lock:
                self._cancels.pop(assignment.job_id, None)
