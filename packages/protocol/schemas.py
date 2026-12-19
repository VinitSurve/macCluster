"""Pydantic v2 schemas shared by coordinator, workers, workloads, and tests."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .enums import ArtifactType, JobPriority, JobStatus, ModelFormat, NodeStatus, RuntimeName

# ── Hardware & Runtime Discovery ─────────────────────────────────────────────


class GPUInfo(BaseModel):
    name: str
    vendor: str = "unknown"
    vram_bytes: int | None = Field(default=None, ge=0)
    is_integrated: bool = False
    supports_cuda: bool = False
    supports_metal: bool = False
    supports_rocm: bool = False
    driver_version: str | None = None
    notes: str | None = None


class DiskInfo(BaseModel):
    mount_point: str
    total_bytes: int = Field(ge=0)
    available_bytes: int = Field(ge=0)
    used_bytes: int = Field(ge=0)


class RuntimeCapability(BaseModel):
    name: RuntimeName | str
    available: bool
    version: str | None = None
    endpoint: str | None = None
    supported_formats: list[ModelFormat | str] = Field(default_factory=list)
    notes: str | None = None


class LocalModelInfo(BaseModel):
    name: str
    runtime: str = "ollama"
    digest: str | None = None
    size_bytes: int = Field(default=0, ge=0)
    model_format: str | None = None
    family: str | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    capabilities: list[str] = Field(default_factory=list)


class HardwareInfo(BaseModel):
    hostname: str
    os_name: str  # macos | windows | linux
    os_version: str
    cpu_model: str
    cpu_arch: str  # arm64 | x86_64 | ...
    physical_cores: int | None = Field(default=None, ge=1)
    logical_cores: int = Field(ge=1)
    total_ram_bytes: int = Field(ge=0)
    available_ram_bytes: int = Field(ge=0)
    gpus: list[GPUInfo] = Field(default_factory=list)
    disks: list[DiskInfo] = Field(default_factory=list)
    runtimes: list[RuntimeCapability] = Field(default_factory=list)


# ── Node Registration, Heartbeats & Inventory ────────────────────────────────


class NodeRegisterRequest(BaseModel):
    node_id: str = Field(min_length=8, max_length=128)
    enrollment_token: str = Field(min_length=12, max_length=256)
    display_name: str = Field(min_length=1, max_length=120)
    agent_version: str = Field(min_length=1, max_length=32)
    protocol_version: str = "1.0"
    hardware: HardwareInfo
    supported_task_types: list[str] = Field(default_factory=list)
    local_models: list[LocalModelInfo] = Field(default_factory=list)
    cached_artifact_hashes: list[str] = Field(default_factory=list)
    max_concurrent_jobs: int = Field(default=2, ge=1, le=64)
    cache_available_bytes: int = Field(default=0, ge=0)
    labels: dict[str, str] = Field(default_factory=dict)


class NodeRegisterResponse(BaseModel):
    node_id: str
    worker_token: str
    heartbeat_interval_sec: float
    degraded_after_sec: float
    offline_after_sec: float
    coordinator_version: str
    protocol_version: str


class HeartbeatRequest(BaseModel):
    cpu_percent: float = Field(ge=0.0, le=100.0)
    available_ram_bytes: int = Field(ge=0)
    total_ram_bytes: int = Field(ge=0)
    ram_percent: float = Field(ge=0.0, le=100.0)
    disk_available_bytes: int = Field(ge=0)
    disk_total_bytes: int = Field(ge=0)
    active_job_ids: list[str] = Field(default_factory=list)
    load_avg_1m: float | None = Field(default=None, ge=0.0)
    runtimes: list[RuntimeCapability] = Field(default_factory=list)
    local_models: list[LocalModelInfo] = Field(default_factory=list)
    cached_artifact_hashes: list[str] = Field(default_factory=list)
    cache_used_bytes: int = Field(default=0, ge=0)
    cache_available_bytes: int = Field(default=0, ge=0)


class HeartbeatResponse(BaseModel):
    ok: bool = True
    server_time: datetime
    status: NodeStatus
    heartbeat_interval_sec: float
    cancel_job_ids: list[str] = Field(default_factory=list)


class NodeUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    scheduling_enabled: bool | None = None
    max_concurrent_jobs: int | None = Field(default=None, ge=1, le=64)
    labels: dict[str, str] | None = None


class NodeSummary(BaseModel):
    node_id: str
    display_name: str
    hostname: str
    os_name: str
    os_version: str
    cpu_model: str
    cpu_arch: str
    physical_cores: int | None
    logical_cores: int
    total_ram_bytes: int
    available_ram_bytes: int
    reserved_ram_bytes: int = 0
    cpu_percent: float = 0.0
    ram_percent: float = 0.0
    disk_available_bytes: int = 0
    disk_total_bytes: int = 0
    gpus: list[GPUInfo] = Field(default_factory=list)
    runtimes: list[RuntimeCapability] = Field(default_factory=list)
    supported_task_types: list[str] = Field(default_factory=list)
    local_models: list[LocalModelInfo] = Field(default_factory=list)
    cached_artifact_hashes: list[str] = Field(default_factory=list)
    status: NodeStatus
    scheduling_enabled: bool
    revoked: bool
    active_job_count: int = 0
    max_concurrent_jobs: int = 2
    agent_version: str
    last_heartbeat: datetime | None = None
    seconds_since_heartbeat: float | None = None


class NodeDetail(NodeSummary):
    disks: list[DiskInfo] = Field(default_factory=list)
    labels: dict[str, str] = Field(default_factory=dict)
    cache_used_bytes: int = 0
    cache_available_bytes: int = 0
    load_avg_1m: float | None = None
    active_job_ids: list[str] = Field(default_factory=list)
    enrolled_at: datetime
    updated_at: datetime


# ── Enrollment Tokens ────────────────────────────────────────────────────────


class EnrollmentTokenCreate(BaseModel):
    label: str = Field(default="worker", min_length=1, max_length=100)
    expires_in_minutes: int = Field(default=60, ge=1, le=10080)
    max_uses: int = Field(default=1, ge=1, le=100)


class EnrollmentTokenInfo(BaseModel):
    token_id: str
    label: str
    created_at: datetime
    expires_at: datetime
    max_uses: int
    uses_count: int
    revoked: bool
    active: bool


class EnrollmentTokenCreated(EnrollmentTokenInfo):
    token: str


# ── Workload Specs & Jobs ────────────────────────────────────────────────────


class WorkloadSpec(BaseModel):
    task_type: str
    display_name: str
    description: str
    default_ram_mb: int = Field(ge=64)
    default_timeout_sec: int = Field(ge=5)
    is_idempotent: bool = True
    requires_runtime: str | None = None
    parameter_schema: dict[str, Any] = Field(default_factory=dict)


class JobResourceRequirements(BaseModel):
    estimated_ram_mb: int = Field(default=256, ge=16, le=262144)
    min_cpu_cores: int = Field(default=1, ge=1, le=512)
    min_disk_mb: int = Field(default=64, ge=0, le=10_000_000)
    required_os: str | None = None
    required_arch: str | None = None
    required_runtime: str | None = None
    requires_gpu: bool = False
    requires_cuda: bool = False
    requires_metal: bool = False
    required_model: str | None = None
    required_artifact_hashes: list[str] = Field(default_factory=list)
    preferred_node_id: str | None = None


class JobCreateRequest(BaseModel):
    task_type: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=160)
    parameters: dict[str, Any] = Field(default_factory=dict)
    priority: JobPriority = JobPriority.NORMAL
    resources: JobResourceRequirements = Field(default_factory=JobResourceRequirements)
    max_retries: int = Field(default=2, ge=0, le=5)
    timeout_sec: int = Field(default=300, ge=5, le=86400)
    is_idempotent: bool = True
    idempotency_key: str | None = Field(default=None, max_length=128)

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, v: str) -> str:
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("task_type must be alphanumeric with underscores or hyphens")
        return v


class JobLogEntry(BaseModel):
    ts: datetime
    level: str = "INFO"
    message: str


class JobSummary(BaseModel):
    job_id: str
    task_type: str
    title: str
    status: JobStatus
    priority: JobPriority
    assigned_node_id: str | None = None
    assigned_node_name: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    retry_count: int = 0
    max_retries: int = 2
    estimated_ram_mb: int = 256
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_sec: float | None = None
    error_message: str | None = None


class JobDetail(JobSummary):
    parameters: dict[str, Any] = Field(default_factory=dict)
    resources: JobResourceRequirements
    is_idempotent: bool = True
    timeout_sec: int = 300
    attempt_id: str | None = None
    scheduler_explanation: SchedulerExplanation | None = None
    result: dict[str, Any] | None = None
    output_artifact_hashes: list[str] = Field(default_factory=list)
    logs: list[JobLogEntry] = Field(default_factory=list)
    created_by: str = "admin"


class JobAssignment(BaseModel):
    job_id: str
    attempt_id: str
    task_type: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    resources: JobResourceRequirements
    timeout_sec: int
    lease_expires_at: datetime
    is_idempotent: bool = True


class JobProgressUpdate(BaseModel):
    attempt_id: str
    progress: float = Field(ge=0.0, le=1.0)
    message: str | None = Field(default=None, max_length=1000)


class JobResultSubmission(BaseModel):
    attempt_id: str
    success: bool
    result: dict[str, Any] | None = None
    error_message: str | None = Field(default=None, max_length=4000)
    output_artifact_hashes: list[str] = Field(default_factory=list)
    logs: list[JobLogEntry] = Field(default_factory=list)
    duration_sec: float | None = Field(default=None, ge=0.0)


# ── Scheduler ────────────────────────────────────────────────────────────────


class SchedulerWeights(BaseModel):
    memory_headroom: float = Field(default=0.28, ge=0.0, le=1.0)
    cpu_headroom: float = Field(default=0.22, ge=0.0, le=1.0)
    model_cache_hit: float = Field(default=0.20, ge=0.0, le=1.0)
    artifact_cache_hit: float = Field(default=0.10, ge=0.0, le=1.0)
    cpu_capacity: float = Field(default=0.08, ge=0.0, le=1.0)
    gpu_compatibility: float = Field(default=0.06, ge=0.0, le=1.0)
    queue_depth_penalty: float = Field(default=0.06, ge=0.0, le=1.0)


class NodeScoreDetail(BaseModel):
    node_id: str
    display_name: str
    eligible: bool
    total_score: float = 0.0
    rejection_reasons: list[str] = Field(default_factory=list)
    factor_scores: dict[str, float] = Field(default_factory=dict)
    effective_free_ram_mb: float = 0.0
    safety_margin_mb: float = 0.0
    reserved_ram_mb: float = 0.0
    model_cache_hit: bool = False
    artifact_cache_hit_ratio: float = 0.0
    estimated_transfer_mb: float = 0.0


class SchedulerExplanation(BaseModel):
    task_type: str
    selected_node_id: str | None = None
    selected_node_name: str | None = None
    summary: str
    safety_margin_mb: int
    safety_ratio: float
    candidates: list[NodeScoreDetail] = Field(default_factory=list)
    decided_at: datetime


class SchedulerDryRunRequest(BaseModel):
    task_type: str
    resources: JobResourceRequirements = Field(default_factory=JobResourceRequirements)
    priority: JobPriority = JobPriority.NORMAL


# ── Models & Artifacts ───────────────────────────────────────────────────────


class ArtifactCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    artifact_type: ArtifactType
    model_format: ModelFormat | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactMetadata(BaseModel):
    sha256: str = Field(min_length=64, max_length=64)
    name: str
    artifact_type: ArtifactType
    size_bytes: int = Field(ge=0)
    content_type: str = "application/octet-stream"
    model_format: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    verified_at: datetime | None = None
    present_on_nodes: list[str] = Field(default_factory=list)


class ModelRecordCreate(BaseModel):
    logical_name: str = Field(min_length=1, max_length=128)
    family: str | None = None
    parameter_size: str | None = None
    description: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    recommended_ram_mb: int = Field(default=6144, ge=128)


class ModelVariantCreate(BaseModel):
    variant_name: str = Field(min_length=1, max_length=128)
    model_format: ModelFormat
    runtime: str
    quantization: str | None = None
    context_length: int | None = None
    artifact_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    size_bytes: int = Field(default=0, ge=0)
    min_ram_mb: int = Field(default=4096, ge=128)


class ModelVariantOut(ModelVariantCreate):
    variant_id: str
    model_id: str
    available_on_nodes: list[str] = Field(default_factory=list)


class ModelRecordOut(ModelRecordCreate):
    model_id: str
    created_at: datetime
    variants: list[ModelVariantOut] = Field(default_factory=list)


# ── AI Inference & Planning ──────────────────────────────────────────────────


class InferenceRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=32000)
    model: str | None = None
    system: str | None = Field(default=None, max_length=8000)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    think: bool = False
    dispatch_to_cluster: bool = True


class InferenceResponse(BaseModel):
    model: str
    provider: str
    node_id: str | None = None
    job_id: str | None = None
    response_text: str
    thinking_text: str | None = None
    duration_ms: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    tokens_per_sec: float | None = None
    offline_mode: bool = False
    error: str | None = None


class AIPlanRequest(BaseModel):
    description: str = Field(min_length=3, max_length=4000)
    model: str | None = None


class AIPlanResponse(BaseModel):
    provider: str
    model: str
    offline_fallback: bool
    proposed_job: JobCreateRequest
    reasoning: str
    scheduler_validation: SchedulerExplanation
    safety_notes: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class AITroubleshootRequest(BaseModel):
    job_id: str | None = None
    node_id: str | None = None
    question: str | None = Field(default=None, max_length=2000)


class AITroubleshootResponse(BaseModel):
    provider: str
    model: str
    offline_fallback: bool
    explanation: str
    suggested_actions: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


# ── Metrics, Audit, Overview, Settings, WS ───────────────────────────────────


class MetricSample(BaseModel):
    ts: datetime
    node_id: str
    cpu_percent: float
    ram_percent: float
    available_ram_bytes: int
    total_ram_bytes: int
    disk_available_bytes: int
    active_job_count: int


class AuditEventOut(BaseModel):
    event_id: int
    ts: datetime
    actor: str
    action: str
    resource_type: str
    resource_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class SettingsPayload(BaseModel):
    heartbeat_interval_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    degraded_after_sec: float = Field(default=15.0, ge=5.0, le=300.0)
    offline_after_sec: float = Field(default=35.0, ge=10.0, le=600.0)
    job_lease_timeout_sec: int = Field(default=120, ge=15, le=3600)
    memory_safety_margin_mb: int = Field(default=2048, ge=128, le=65536)
    memory_safety_ratio: float = Field(default=0.15, ge=0.05, le=0.5)
    min_disk_free_mb: int = Field(default=1024, ge=64, le=100000)
    ai_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    default_model: str = "qwen3:8b"
    scheduler_weights: SchedulerWeights = Field(default_factory=SchedulerWeights)


class ClusterOverview(BaseModel):
    cluster_status: str  # healthy | degraded | offline | empty
    total_nodes: int
    online_nodes: int
    degraded_nodes: int
    offline_nodes: int
    total_logical_cores: int
    total_physical_cores: int
    total_physical_ram_bytes: int
    available_ram_bytes_online: int
    reserved_ram_bytes_online: int
    ram_pooling_note: str = (
        "Independent physical RAM across separate machines — NOT unified contiguous memory."
    )
    gpu_nodes: int
    cuda_capable_nodes: int
    metal_capable_nodes: int
    queued_jobs: int
    running_jobs: int
    completed_jobs: int
    failed_jobs: int
    cancelled_jobs: int
    throughput_jobs_per_min: float
    ai_provider: str
    ai_available: bool
    default_model: str
    default_model_available: bool
    server_time: datetime
    version: str


class WSEvent(BaseModel):
    event: str
    ts: datetime
    data: dict[str, Any] = Field(default_factory=dict)
