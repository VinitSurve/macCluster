"""Plugin-style workload handler registry for MacCluster AI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from maccluster_protocol import WorkloadSpec


class CancellationCheck(Protocol):
    def is_cancelled(self) -> bool: ...


class ProgressCallback(Protocol):
    def __call__(self, progress: float, message: str | None = None) -> None: ...


@dataclass
class ExecutionContext:
    job_id: str
    attempt_id: str
    parameters: dict[str, Any]
    report_progress: ProgressCallback
    cancellation: CancellationCheck
    get_artifact_path: Callable[[str], Any] | None = None
    save_output_artifact: Callable[[str, bytes, str], str] | None = None
    inference_backend: Any | None = None
    logs: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        self.logs.append(message)

    def check_cancelled(self) -> None:
        if self.cancellation.is_cancelled():
            raise JobCancelledError(f"Job {self.job_id} was cancelled")


class JobCancelledError(Exception):
    """Raised when a running handler observes a cancellation signal."""


class WorkloadHandler(Protocol):
    spec: WorkloadSpec

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]: ...

    def execute(self, ctx: ExecutionContext) -> dict[str, Any]: ...


class WorkloadRegistry:
    """Authoritative registry of allowed, validated workload handlers."""

    def __init__(self) -> None:
        self._handlers: dict[str, WorkloadHandler] = {}

    def register(self, handler: WorkloadHandler) -> None:
        task_type = handler.spec.task_type
        if task_type in self._handlers:
            raise ValueError(f"Workload already registered: {task_type}")
        self._handlers[task_type] = handler

    def get(self, task_type: str) -> WorkloadHandler | None:
        return self._handlers.get(task_type)

    def require(self, task_type: str) -> WorkloadHandler:
        handler = self.get(task_type)
        if handler is None:
            raise KeyError(
                f"Unknown or disallowed workload type {task_type!r}. "
                f"Allowed: {sorted(self._handlers)}"
            )
        return handler

    def list_specs(self) -> list[WorkloadSpec]:
        return [h.spec for h in sorted(self._handlers.values(), key=lambda x: x.spec.task_type)]

    def task_types(self) -> list[str]:
        return sorted(self._handlers)


def build_default_registry() -> WorkloadRegistry:
    from .benchmark.handler import CpuBenchmarkHandler
    from .data_processing.handler import DataProcessingHandler
    from .file_processing.handler import FileProcessingHandler
    from .inference.handler import AiInferenceHandler
    from .matrix.handler import MatrixMultiplyHandler

    registry = WorkloadRegistry()
    registry.register(CpuBenchmarkHandler())
    registry.register(MatrixMultiplyHandler())
    registry.register(DataProcessingHandler())
    registry.register(FileProcessingHandler())
    registry.register(AiInferenceHandler())
    return registry
