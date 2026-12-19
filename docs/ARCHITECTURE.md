# Architecture — MacCluster AI

## Design Principles

1. **Clear plane separation:** Control Plane (coordinator), Execution Plane (outbound workers), Storage Plane (SQLite metadata + content-addressed binary blobs), Presentation Layer (React SPA).
2. **Coordinator is authoritative:** Workers never read or write the coordinator's SQLite database directly.
3. **Independent RAM pools:** Physical memory is tracked, reserved, and safety-gated strictly per node. No misleading "48 GB unified RAM" claim.
4. **Constrained execution:** Workers only execute explicitly registered Pydantic-validated workload handlers. Arbitrary Python/shell execution is disallowed.
5. **Offline-first & local-only AI:** Core cluster functions operate identically with Ollama stopped or disabled. No mandatory external APIs.

## Deployment Diagram

```mermaid
flowchart TB
    subgraph LAN["Trusted Home / Lab LAN (No Public Port Forwarding)"]
        subgraph Mac["Node 01 — MacBook Air M5 (macOS arm64, 16 GB)"]
            C["Coordinator :8780 (FastAPI + Dashboard)"]
            SQL["~/.maccluster/coordinator/maccluster.db (WAL)"]
            BLOB["~/.maccluster/coordinator/artifacts/ (SHA-256)"]
            OLL["Ollama 127.0.0.1:11434 (qwen3:8b, loopback only)"]
            MW["Mac Worker Agent (optional compute)"]
        end
        subgraph W10["Node 02 — Windows 10 Desktop (i5-8400, 16 GB, Intel UHD 630)"]
            W10A["Windows Worker Agent (CPU-first)"]
            W10C["Local LRU Artifact Cache + Result Spool"]
        end
        subgraph W11["Node 03 — Windows 11 Laptop (16 GB, auto-detected)"]
            W11A["Windows Worker Agent"]
            W11C["Local LRU Artifact Cache + Result Spool"]
        end
    end

    C --- SQL
    C --- BLOB
    C --- OLL
    MW -- "Outbound HTTP(S)" --> C
    W10A -- "Outbound HTTP(S)" --> C
    W11A -- "Outbound HTTP(S)" --> C
    W10A --- W10C
    W11A --- W11C
```

## Job Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> assigned: worker poll + atomic RAM reservation
    queued --> cancelled: admin cancel
    assigned --> running: progress update
    assigned --> queued: idempotent disconnect recovery
    assigned --> cancelled: cancel flag
    running --> completed: idempotent result upload
    running --> failed: non-retryable / retries exhausted
    running --> queued: idempotent failure/disconnect retry
    running --> cancelled: cancel acknowledged
    running --> timed_out: lease expired (non-idempotent)
    failed --> queued: manual admin retry
    cancelled --> queued: manual admin retry
    timed_out --> queued: manual admin retry
```

## Scheduler Pipeline

1. **Hard eligibility gates** (reject immediately with explicit reason):
   - Revoked / disabled / non-online (`degraded`, `offline`, `unavailable`)
   - Task type not supported by worker
   - At `max_concurrent_jobs`
   - OS / architecture / minimum cores mismatch
   - GPU / CUDA / Metal / runtime mismatch
   - Per-node RAM safety gate: `available_ram - reserved_ram - max(safety_margin_mb, total_ram * safety_ratio) >= job.estimated_ram_mb`
   - Disk free gate including missing artifacts
   - Required local model unavailable for `ai_inference`
2. **Weighted soft scoring** (configurable in Settings and persisted in SQLite):
   - `memory_headroom` (0.28)
   - `cpu_headroom` (0.22)
   - `model_cache_hit` (0.20)
   - `artifact_cache_hit` (0.10, with transfer overhead penalty)
   - `cpu_capacity` (0.08)
   - `gpu_compatibility` (0.06)
   - `queue_depth_penalty` (0.06)
   - Optional `preferred_node_bonus` (+0.15)
3. **Atomic reservation** inside a lock-serialized SQLite transaction prevents concurrent job polling from double-booking a worker's RAM.

## Failure Recovery Guarantees

- **Brief network blip:** `online -> degraded` (default 15s) -> `offline` (default 35s) prevents flapping.
- **Worker disconnect during upload:** Results are written atomically to `~/.maccluster/worker/spool/` *before* HTTP upload and flushed on reconnect with exponential backoff.
- **Duplicate upload:** Result submission is idempotent on `(job_id, attempt_id)`.
- **Coordinator restart:** On startup, expired leases are recovered (idempotent jobs re-queued up to `max_retries`; non-idempotent jobs marked `timed_out`/`failed` rather than retried blindly).
