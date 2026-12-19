# MacCluster AI

**Cross-platform, heterogeneous distributed AI computing platform** that unites macOS, Windows, and Linux computers into a centrally coordinated compute cluster with resource-aware scheduling, local AI inference via Ollama (`qwen3:8b`), content-addressed artifact management, and a live observability dashboard.

> **Important memory distinction:** Three 16 GB machines provide ~48 GB of **independent physical RAM pools**, NOT a single unified 48 GB address space. MacCluster enforces per-node memory safety margins and atomic reservations so jobs never oversubscribe a worker's RAM.

---

## Architecture

```mermaid
flowchart LR
    subgraph Control["Control Plane (Node 01 — macOS Coordinator)"]
        API["FastAPI v1 + WebSocket Hub"]
        SCHED["Deterministic Resource-Aware Scheduler"]
        DB["SQLite WAL Metadata DB (Local SSD)"]
        ART["Content-Addressed Store (SHA-256)"]
        AI["Local AI Adapter (Ollama qwen3:8b)"]
        UI["React + TypeScript Dashboard"]
    end

    subgraph Workers["Execution Plane (Outbound-Only Workers)"]
        W1["Node 01: MacBook Air M5\narm64 · 10c · 16GB · Metal 4 · Ollama"]
        W2["Node 02: Windows 10 Desktop\nx86_64 · i5-8400 · 6c · Intel UHD 630"]
        W3["Node 03: Windows 11 Laptop\nAuto-detected hardware"]
    end

    W1 -- "Bearer mcw_ · Heartbeat / Poll / Result" --> API
    W2 -- "Outbound HTTP(S) · No inbound ports" --> API
    W3 -- "Outbound HTTP(S) · No inbound ports" --> API
    API --> SCHED
    API --> DB
    API --> ART
    API --> AI
    UI <--> API
```

---

## Key Features

- **Cross-Platform Worker Agent** (`apps/worker`): Outbound-only HTTPS/HTTP communication, automatic hardware/GPU/runtime discovery (macOS Metal, Windows CIM/Intel/NVIDIA, Linux), persistent identity, revocable per-node tokens, graceful shutdown, and a durable local **result spool** so completed results survive network drops.
- **Deterministic Resource-Aware Scheduler** (`apps/coordinator/scheduler`): Hard eligibility gates (OS, arch, CPU cores, CUDA/Metal honesty, runtime, local model availability, independent per-node RAM safety margin + reservations, disk headroom) + configurable weighted scoring + **dry-run placement simulator**.
- **Constrained Workload Framework** (`workloads/`): Plugin-style validated handlers — `cpu_benchmark`, `matrix_multiply`, `data_processing` (chunked CSV filter/aggregate), `file_processing` (chunked SHA-256 verification), and `ai_inference` (local Ollama only). **No arbitrary Python/shell execution.**
- **Local AI Studio (`qwen3:8b`)**: Natural-language job planner (strictly validated against the workload allowlist and deterministic scheduler), direct/cluster inference, troubleshooting assistant, cluster executive summaries, and clean offline fallback. Zero mandatory cloud API keys; never auto-pulls models.
- **Unified Artifact & Model Registry** (`packages/artifact_manager`): Content-addressed SHA-256 storage, streaming uploads, HTTP `Range` resumable downloads, integrity verification, logical model vs physical variant separation, and worker LRU cache with atomic `os.replace` installation.
- **Live React Dashboard** (`apps/dashboard`): Dark-mode observability UI with Overview, Nodes, Jobs, Scheduler Dry-Run, AI Studio, Models & Artifacts, Live Monitoring, and Settings powered by TanStack Query, Recharts, and authenticated WebSockets.
- **Security by Default**: Loopback-only default bind, explicit `--allow-insecure-lan` opt-in or LAN TLS (`gen_tls_cert.py`), CSPRNG hashed admin & worker tokens, single-use/expiring enrollment tokens, RBAC scopes (`admin` vs `worker`), audit log, rate limits, payload limits, security headers, and automatic secret redaction in logs.

---

## Quickstart (Local Development on macOS)

### Prerequisites

- Python `3.13.18` + `uv`
- Node.js `22+` + `npm`
- Optional: local [Ollama](https://ollama.com) with `qwen3:8b` already installed (core cluster works offline if unavailable)

### 1. Install Dependencies & Build Dashboard

```bash
uv sync --dev
cd apps/dashboard && npm ci && npm run build && cd ../..
```

### 2. Start the Coordinator (Loopback Default)

```bash
./deployment/scripts/dev.sh
```

On first boot, MacCluster generates a random admin token, stores **only its SHA-256 hash** in SQLite (`~/.maccluster/coordinator/maccluster.db`), and writes the raw token once to:

```
~/.maccluster/coordinator/admin.token  (mode 0600)
```

Open `http://127.0.0.1:8780` in your browser and sign in with the token from that file.

### 3. Enroll & Start a Worker (Node 01 — Mac)

Generate an enrollment token in **Nodes → New Enrollment Token** (or via API), then:

```bash
MACCLUSTER_ENROLLMENT_TOKEN="mce_..." \
  uv run maccluster-worker --coordinator-url http://127.0.0.1:8780 enroll

./deployment/macos/start-worker.sh
```

---

## Multi-Node LAN Deployment (Mac + Windows 10 + Windows 11)

1. **Optional (Recommended) LAN TLS Certificates** (runs with zero `openssl` dependency):
   ```bash
   uv run python deployment/scripts/gen_tls_cert.py --ip <MAC_LAN_IP>
   ```
   Copy **only** `~/.maccluster/certs/ca.crt` to each Windows worker (never share `*.key`).

2. **Start Coordinator in LAN Mode**:
   ```bash
   # With TLS (recommended):
   LAN_MODE=1 TLS_DIR=~/.maccluster/certs ./deployment/macos/start-coordinator.sh

   # Trusted isolated LAN HTTP only:
   LAN_MODE=1 ./deployment/macos/start-coordinator.sh
   ```
   If macOS Application Firewall prompts, allow incoming connections for the coordinator process rather than disabling the firewall globally.

3. **Set Up Windows Workers**: See [docs/WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md) for full PowerShell instructions (`setup.ps1`, `register-worker.ps1`, `start-worker.ps1`, `stop-worker.ps1`, `logs-worker.ps1`, `update-worker.ps1`, `uninstall-worker.ps1`).

---

## Repository Structure

```
MacCluster/
├── apps/
│   ├── coordinator/    # FastAPI control plane, SQLite WAL + Alembic, scheduler, services
│   ├── worker/         # Cross-platform agent, hardware discovery, cache, Ollama backend
│   └── dashboard/      # React 19 + Vite + TypeScript + Tailwind v4 + Recharts UI
├── packages/
│   ├── common/         # Constants, atomic FS, secret-redacting structured logging, crypto
│   ├── protocol/       # Shared Pydantic v2 schemas, enums, job state machine, errors
│   └── artifact_manager/ # Content-addressed SHA-256 blob store
├── workloads/          # benchmark, matrix, data_processing, file_processing, inference
├── deployment/
│   ├── macos/          # Coordinator & worker launch scripts
│   ├── windows/        # PowerShell worker lifecycle scripts
│   └── scripts/        # dev.sh, gen_tls_cert.py, run_live_acceptance.py
├── tests/              # unit, integration, security, cross_platform, performance
├── docs/               # Audit, architecture, API, security, benchmarks, status
└── .github/workflows/  # Cross-OS CI (Ubuntu/macOS/Windows + dashboard build)
```

---

## Testing & Quality Checks

```bash
uv run ruff check .
uv run mypy apps/coordinator apps/worker packages workloads
uv run pytest -v
cd apps/dashboard && npm run typecheck && npm run build
```

Live end-to-end acceptance + benchmark suite (real coordinator + worker processes + local `qwen3:8b`):

```bash
uv run python deployment/scripts/run_live_acceptance.py
```

---

## Documentation Index

- [docs/ENVIRONMENT_AUDIT.md](docs/ENVIRONMENT_AUDIT.md) — Hardware, tooling, Ollama, and LAN audit
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Control/execution/storage plane design & diagrams
- [docs/WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md) — Windows 10 & 11 setup, lifecycle & Win10 EOL notes
- [docs/API_GUIDE.md](docs/API_GUIDE.md) — REST v1 & authenticated WebSocket usage guide
- [docs/DISTRIBUTED_INFERENCE_AND_FRAMEWORKS.md](docs/DISTRIBUTED_INFERENCE_AND_FRAMEWORKS.md) — Strategy A/B/C, backend sharding honesty & Dask evaluation
- [docs/SECURITY.md](docs/SECURITY.md) — Threat model, authentication, TLS, secret handling
- [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md) — Real measured hardware benchmarks & limitations
- [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — Evidence-based phase tracker

---

## Known Limitations

- Separate Ollama instances cannot shard a single model's layers across heterogeneous macOS ARM64 + Windows x86_64 machines over LAN; MacCluster implements task-level distribution (Strategy A) and model-aware placement (Strategy B).
- Intel UHD Graphics 630 on Windows 10 desktop has no CUDA or Metal capability and is scheduled strictly as CPU-first.
- Remote Windows 10/11 acceptance runs require SSH/WinRM access or direct execution of the PowerShell setup scripts on those machines.
