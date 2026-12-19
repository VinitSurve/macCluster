export type NodeStatus = 'online' | 'idle' | 'busy' | 'degraded' | 'offline' | 'unavailable';
export type JobStatus = 'queued' | 'assigned' | 'running' | 'completed' | 'failed' | 'cancelled' | 'timed_out';
export type JobPriority = 'low' | 'normal' | 'high' | 'critical';

export interface GPUInfo {
  name: string;
  vendor: string;
  vram_bytes: number | null;
  is_integrated: boolean;
  supports_cuda: boolean;
  supports_metal: boolean;
  supports_rocm: boolean;
  driver_version: string | null;
  notes: string | null;
}

export interface RuntimeCapability {
  name: string;
  available: boolean;
  version: string | null;
  endpoint: string | null;
  supported_formats: string[];
  notes: string | null;
}

export interface LocalModelInfo {
  name: string;
  runtime: string;
  digest: string | null;
  size_bytes: number;
  model_format: string | null;
  family: string | null;
  parameter_size: string | null;
  quantization: string | null;
  context_length: number | null;
  capabilities: string[];
}

export interface NodeSummary {
  node_id: string;
  display_name: string;
  hostname: string;
  os_name: string;
  os_version: string;
  cpu_model: string;
  cpu_arch: string;
  physical_cores: number | null;
  logical_cores: number;
  total_ram_bytes: number;
  available_ram_bytes: number;
  reserved_ram_bytes: number;
  cpu_percent: number;
  ram_percent: number;
  disk_available_bytes: number;
  disk_total_bytes: number;
  gpus: GPUInfo[];
  runtimes: RuntimeCapability[];
  supported_task_types: string[];
  local_models: LocalModelInfo[];
  cached_artifact_hashes: string[];
  status: NodeStatus;
  scheduling_enabled: boolean;
  revoked: boolean;
  active_job_count: number;
  max_concurrent_jobs: number;
  agent_version: string;
  last_heartbeat: string | null;
  seconds_since_heartbeat: number | null;
}

export interface MetricSample {
  ts: string;
  node_id: string;
  cpu_percent: number;
  ram_percent: number;
  available_ram_bytes: number;
  total_ram_bytes: number;
  disk_available_bytes: number;
  active_job_count: number;
}

export interface ClusterOverview {
  cluster_status: string;
  total_nodes: number;
  online_nodes: number;
  degraded_nodes: number;
  offline_nodes: number;
  total_logical_cores: number;
  total_physical_cores: number;
  total_physical_ram_bytes: number;
  available_ram_bytes_online: number;
  reserved_ram_bytes_online: number;
  ram_pooling_note: string;
  gpu_nodes: number;
  cuda_capable_nodes: number;
  metal_capable_nodes: number;
  queued_jobs: number;
  running_jobs: number;
  completed_jobs: number;
  failed_jobs: number;
  cancelled_jobs: number;
  throughput_jobs_per_min: number;
  ai_provider: string;
  ai_available: boolean;
  default_model: string;
  default_model_available: boolean;
  server_time: string;
  version: string;
}

export interface NodeScoreDetail {
  node_id: string;
  display_name: string;
  eligible: boolean;
  total_score: number;
  rejection_reasons: string[];
  factor_scores: Record<string, number>;
  effective_free_ram_mb: number;
  safety_margin_mb: number;
  reserved_ram_mb: number;
  model_cache_hit: boolean;
  artifact_cache_hit_ratio: number;
  estimated_transfer_mb: number;
}

export interface SchedulerExplanation {
  task_type: string;
  selected_node_id: string | null;
  selected_node_name: string | null;
  summary: string;
  safety_margin_mb: number;
  safety_ratio: number;
  candidates: NodeScoreDetail[];
  decided_at: string;
}

export interface JobSummary {
  job_id: string;
  task_type: string;
  title: string;
  status: JobStatus;
  priority: JobPriority;
  assigned_node_id: string | null;
  assigned_node_name: string | null;
  progress: number;
  retry_count: number;
  max_retries: number;
  estimated_ram_mb: number;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  duration_sec: number | null;
  error_message: string | null;
}

export interface JobLogEntry {
  ts: string;
  level: string;
  message: string;
}

export interface JobDetail extends JobSummary {
  parameters: Record<string, unknown>;
  resources: Record<string, unknown>;
  is_idempotent: boolean;
  timeout_sec: number;
  attempt_id: string | null;
  scheduler_explanation: SchedulerExplanation | null;
  result: Record<string, unknown> | null;
  output_artifact_hashes: string[];
  logs: JobLogEntry[];
  created_by: string;
}

export interface WorkloadSpec {
  task_type: string;
  display_name: string;
  description: string;
  default_ram_mb: number;
  default_timeout_sec: number;
  is_idempotent: boolean;
  requires_runtime: string | null;
  parameter_schema: Record<string, unknown>;
}

export interface ArtifactMetadata {
  sha256: string;
  name: string;
  artifact_type: string;
  size_bytes: number;
  content_type: string;
  model_format: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
  verified_at: string | null;
  present_on_nodes: string[];
}

export interface ModelVariantOut {
  variant_id: string;
  model_id: string;
  variant_name: string;
  model_format: string;
  runtime: string;
  quantization: string | null;
  context_length: number | null;
  artifact_sha256: string | null;
  size_bytes: number;
  min_ram_mb: number;
  available_on_nodes: string[];
}

export interface ModelRecordOut {
  model_id: string;
  logical_name: string;
  family: string | null;
  parameter_size: string | null;
  description: string | null;
  capabilities: string[];
  recommended_ram_mb: number;
  created_at: string;
  variants: ModelVariantOut[];
}

export interface EnrollmentTokenCreated {
  token_id: string;
  token: string;
  label: string;
  created_at: string;
  expires_at: string;
  max_uses: number;
  uses_count: number;
  revoked: boolean;
  active: boolean;
}

export interface SchedulerWeights {
  memory_headroom: number;
  cpu_headroom: number;
  model_cache_hit: number;
  artifact_cache_hit: number;
  cpu_capacity: number;
  gpu_compatibility: number;
  queue_depth_penalty: number;
}

export interface SettingsPayload {
  heartbeat_interval_sec: number;
  degraded_after_sec: number;
  offline_after_sec: number;
  job_lease_timeout_sec: number;
  memory_safety_margin_mb: number;
  memory_safety_ratio: number;
  min_disk_free_mb: number;
  ai_provider: string;
  ollama_base_url: string;
  default_model: string;
  scheduler_weights: SchedulerWeights;
}

export interface AuditEventOut {
  event_id: number;
  ts: string;
  actor: string;
  action: string;
  resource_type: string;
  resource_id: string | null;
  details: Record<string, unknown>;
}

export interface AIStatus {
  provider: string;
  base_url: string;
  available: boolean;
  version: string | null;
  default_model: string;
  default_model_available: boolean;
  models: string[];
  offline_mode: boolean;
}

export interface InferenceResponse {
  model: string;
  provider: string;
  node_id: string | null;
  job_id: string | null;
  response_text: string;
  thinking_text: string | null;
  duration_ms: number;
  prompt_eval_count: number | null;
  eval_count: number | null;
  tokens_per_sec: number | null;
  offline_mode: boolean;
  error: string | null;
}

export interface AIPlanResponse {
  provider: string;
  model: string;
  offline_fallback: boolean;
  proposed_job: {
    task_type: string;
    title: string;
    priority: JobPriority;
    parameters: Record<string, unknown>;
    resources: Record<string, unknown>;
  };
  reasoning: string;
  scheduler_validation: SchedulerExplanation;
  safety_notes: string[];
  latency_ms: number;
}

export interface AITroubleshootResponse {
  provider: string;
  model: string;
  offline_fallback: boolean;
  explanation: string;
  suggested_actions: string[];
  latency_ms: number;
}
