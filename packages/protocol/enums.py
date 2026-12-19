"""Canonical enums and job state transition rules."""

from __future__ import annotations

from enum import StrEnum


class NodeStatus(StrEnum):
    ONLINE = "online"
    IDLE = "idle"
    BUSY = "busy"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    UNAVAILABLE = "unavailable"


class JobStatus(StrEnum):
    QUEUED = "queued"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class JobPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


PRIORITY_RANK: dict[JobPriority, int] = {
    JobPriority.LOW: 1,
    JobPriority.NORMAL: 2,
    JobPriority.HIGH: 3,
    JobPriority.CRITICAL: 4,
}


class ArtifactType(StrEnum):
    MODEL = "model"
    DATASET = "dataset"
    CHECKPOINT = "checkpoint"
    JOB_OUTPUT = "job_output"
    LOG = "log"
    RESULT = "result"


class ModelFormat(StrEnum):
    GGUF = "gguf"
    MLX = "mlx"
    ONNX = "onnx"
    SAFETENSORS = "safetensors"
    OTHER = "other"


class RoleScope(StrEnum):
    ADMIN = "admin"
    WORKER = "worker"


class RuntimeName(StrEnum):
    CPU = "cpu"
    OLLAMA = "ollama"
    LLAMA_CPP = "llama_cpp"
    MLX = "mlx"
    ONNX_RUNTIME = "onnx_runtime"


TERMINAL_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.TIMED_OUT}
)

VALID_JOB_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.ASSIGNED, JobStatus.CANCELLED, JobStatus.FAILED}),
    JobStatus.ASSIGNED: frozenset(
        {JobStatus.RUNNING, JobStatus.QUEUED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.TIMED_OUT}
    ),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.QUEUED,  # retry of idempotent workload
            JobStatus.CANCELLED,
            JobStatus.TIMED_OUT,
        }
    ),
    JobStatus.COMPLETED: frozenset(),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),  # explicit retry action
    JobStatus.CANCELLED: frozenset({JobStatus.QUEUED}),  # explicit retry action
    JobStatus.TIMED_OUT: frozenset({JobStatus.QUEUED}),  # explicit retry action
}


def can_transition_job(current: JobStatus, target: JobStatus) -> bool:
    return target in VALID_JOB_TRANSITIONS.get(current, frozenset())
