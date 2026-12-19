# Benchmark Results — MacCluster AI

**Date:** 2026-12-19
**Reproduce:** `uv run python deployment/scripts/run_live_acceptance.py`
**Measured On:** Node 01 only — MacBook Air M5 (Apple M5, 10 cores, 16 GiB unified memory, ~3.05 GiB available during test, macOS 27.2.1 `arm64`, Ollama `0.40.19`)
**Pending Hardware:** Node 02 (Windows 10 desktop `i5-8400`) and Node 03 (Windows 11 laptop) — awaiting remote access (SSH/WinRM or direct script execution). **No numbers are fabricated or extrapolated for unmeasured machines.**

---

## 1. Raw Measurements — Node 01 (Live Coordinator + Live Worker Daemon)

### CPU Benchmark (`400,000` mixed int + float iterations)

| Config | Executor | Total Job Duration (s) | Kernel Wall Time (s) | Iterations/s | Effective Ops/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 worker | `in_process` | `0.0854` | `0.0616` | `6,498,500` | `12,997,000` |
| 4 workers | `process_pool` | `0.2072` | `0.1851` | `2,160,989` | `4,321,977` |
| 10 workers | `process_pool` | `0.2848` | `0.2655` | `1,506,688` | `3,013,375` |

> **Honest observation (overhead dominates tiny workloads):** At `400,000` iterations, the entire task takes only `61.6 ms` on 1 core. Spawning 4–10 Python worker processes on macOS adds `~125–205 ms` of IPC/spawn overhead, making multi-process execution **slower** than 1 worker for sub-second workloads. Multi-process and multi-node distribution only pays off when per-chunk compute substantially exceeds spawn + network scheduling latency (e.g., `>= 10M` iterations or larger matrix/batch workloads).

### Matrix Multiplication (`stdlib` pure Python, transposed B, `repeats=2`)

| Size | Total Job Duration (s) | Avg Time / Mul (s) | Throughput (GFLOP/s) | Deterministic Checksum |
| --- | ---: | ---: | ---: | ---: |
| `64 × 64` | `0.0481` | `0.0065` | `0.0803` | `262129.803077` |
| `128 × 128` | `0.1118` | `0.0347` | `0.1210` | `532339.960940` |

*(Optional `numpy` fast path is automatically detected if installed on a worker; default stays pure-Python to keep worker installs minimal.)*

### Data Processing (Chunked CSV Filter & Group-By)

- Input: 249 rows (200 data + 49 repeated header rows accurately counted as `invalid_numeric`), 5 chunks of 50 rows
- Output CSV uploaded back to coordinator content-addressed store (`sha256: 2043c08a0391...`)
- Kernel elapsed: **`0.0395 s`** (**`6,309.89 rows/s`**)
- Total job round-trip: **`0.0505 s`**

### Artifact Transfer & Chunked SHA-256 Verification (2 MiB Random Binary, Loopback)

- Coordinator upload (`POST /api/v1/artifacts`): **`5.89 ms`**
- Worker download + chunked SHA-256 verify (`32 × 64 KiB` chunks): **`0.1351 s`** (**`14.801 MB/s`**)
- Integrity result: **`integrity_ok: true`** (exact SHA-256 match)

### Local AI Inference & Planning (`qwen3:8b`, Q4_K_M, Ollama `0.40.19`)

| Workload | Duration (ms) | Prompt Eval Tokens | Output Tokens | Generation Speed | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Direct generation (`think=false`) | `5,498.8` | `35` | `14` | **`23.21 tok/s`** | Includes cold model load into Apple Silicon unified memory |
| NL Job Planner (`think=false`) | `7,213.3` | — | — | — | `offline_fallback=false`; correctly proposed `matrix_multiply`, validated by deterministic scheduler |

### Scheduler Overhead (`tests/performance/test_scheduler_perf.py`)

- 50 synthetic nodes × 200 placement evaluations: passed `< 5.0 ms/eval` assertion (`pytest` total suite runtime `0.59s`).

---

## 2. Node Comparison Matrix

| Node | CPU Benchmark | Matmul 128×128 | Qwen3:8B Inference | Status |
| --- | --- | --- | --- | --- |
| **Node 01 — MacBook Air M5** | `6.50M iter/s` (1w) | `0.121 GFLOP/s` | `23.21 tok/s` | **Measured** |
| **Node 02 — Windows 10 (i5-8400)** | Pending | Pending | Pending | Awaiting remote access |
| **Node 03 — Windows 11 Laptop** | Pending | Pending | Pending | Awaiting remote access |
| **3-Node Combined** | Pending | Pending | Pending | Awaiting remote access |

## 3. Limitations

- Loopback HTTP measurements exclude real Wi-Fi/Ethernet LAN latency and Windows Defender scanning overhead; re-run `run_live_acceptance.py` and multi-node jobs once Node 02 and Node 03 are connected.
- macOS desktop memory pressure left `~3.05 GiB` unallocated during the run; `qwen3:8b` ran cleanly through Ollama's memory management, while the deterministic scheduler honestly reflects `~841 MB` safe free headroom under strict safety margins.
