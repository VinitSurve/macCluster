# Benchmark Results — MacCluster AI (Real 3-Node Measurements)

**Date:** 2026-12-19
**Cluster:**
- **Node 01 — `MacBook-Air-M5`**: Apple M5 (`10p/10l`), `16.00 GB` unified RAM, macOS `27.2.1` `arm64`, Wi-Fi `192.168.0.100`, Ollama `0.40.19`
- **Node 02 — `Win10-Desktop-i5-8400`**: Intel Core i5-8400 (`6p/6l`), `15.88 GB` RAM, Windows 10 Pro `10.0.19045` `x86_64`, Ethernet `192.168.0.108`
- **Node 03 — `Win11-Laptop-i5-13500H`**: 13th Gen Intel Core i5-13500H (`12p/16l`), `15.63 GB` RAM, Windows 11 Home `10.0.26300` `x86_64`, Wi-Fi `192.168.0.102`

All measurements were executed live over verified LAN TLS (`https://192.168.0.100:8780`). **No synthetic or extrapolated numbers.**

---

## 1. Per-Node Kernel Performance (Identical Workloads)

*(Initial pre-`7afcb27` run shows raw kernel time separately from total worker duration; see Section 2 for the Windows latency fix.)*

| Workload | MacBook Air M5 | Win10 i5-8400 | Win11 i5-13500H | Cross-Arch Checksum Match |
| --- | ---: | ---: | ---: | --- |
| `cpu_benchmark` `1w` (`2M` mixed iters) | `0.241s` (`8.28M iter/s`) | `0.883s` (`2.26M iter/s`) | `0.378s` (`5.28M iter/s`) | — |
| `cpu_benchmark` `4w` (`2M` mixed iters) | `0.269s` (`7.44M iter/s`) | `0.841s` (`2.38M iter/s`) | `0.742s` (`2.70M iter/s`) | — |
| `matrix_multiply` `128×128` (`repeats=3`, stdlib) | `0.087s` (`0.144 GFLOP/s`) | `0.216s` (`0.058 GFLOP/s`) | `0.133s` (`0.094 GFLOP/s`) | **`798509.488072`** (all 3 identical) |
| `matrix_multiply` `192×192` (`repeats=1`, stdlib) | `0.145s` (`0.097 GFLOP/s`) | `0.237s` (`0.060 GFLOP/s`) | `0.137s` (`0.104 GFLOP/s`) | **`401303.905984`** (all 3 identical) |
| `data_processing` CSV (`2,000` rows + upload) | `0.067s` (`29,778 rows/s`) | `0.677s` (`2,955 rows/s`) | `0.667s` (`3,001 rows/s`) | `2,000` rows matched on all 3 |

*(Honest note: for `cpu_benchmark` `2M` iterations, `ProcessPoolExecutor` spawn overhead on Windows 11 and macOS slightly exceeded the 4-way split benefit, making `1w` faster than `4w` for sub-second runs. On older 6-core Win10, `4w` edged out `1w` slightly: `0.841s` vs `0.883s`.)*

---

## 2. Real Engineering Fix Caught by Benchmarking (`7afcb27`)

In the first 3-node run, Windows `worker_dur` was consistently **`~2.1s` slower than kernel time** on every non-AI job because `executor.run_job()` called `ollama_backend.is_available()` unconditionally, hitting Windows' ~2.0s TCP loopback connection-refused delay on `127.0.0.1:11434`.

Fix (`7afcb27`): probe Ollama **only** when `task_type == "ai_inference"`.

### Before vs After — `matrix_multiply 192×192` Total Worker Duration

| Node | Kernel Time | Pre-`7afcb27` Worker Dur | Post-`7afcb27` Worker Dur | Latency Improvement |
| --- | ---: | ---: | ---: | ---: |
| **Win10-Desktop-i5-8400** | `0.236s` | `2.397s` | **`0.380s`** | **`6.3×` faster** |
| **Win11-Laptop-i5-13500H** | `0.140s` | `2.347s` | **`0.311s`** | **`7.5×` faster** |

---

## 3. Concurrent 9-Job Scaling Bursts (Mac-Only vs All 3 Nodes)

Identical 9-job `matrix_multiply` bursts (`max_concurrent=2` per node):

| Burst Workload | Mac M5 Only | All 3 Nodes | Speedup vs Mac-Only | Actual Job Distribution |
| --- | ---: | ---: | ---: | --- |
| `9 × 160×160` (`repeats=3`, **pre-`7afcb27`**) | `3.301s` | `4.856s` | `0.68×` *(slower due to probe bug)* | Mac `5`, Win10 `2`, Win11 `2` |
| `9 × 160×160` (`repeats=3`, **post-`7afcb27`**) | `4.178s` | **`3.115s`** | **`1.34×`** | Win11 `6`, Win10 `2`, Mac `1` |
| `9 × 224×224` (`repeats=2`, **post-`7afcb27`**) | `5.116s` | **`3.614s`** | **`1.42×`** | Mac `4`, Win11 `3`, Win10 `2` |
| `9 × 256×256` (`repeats=2`, **post-`7afcb27`**) | `6.668s` | **`4.139s`** | **`1.61×`** | Win11 `4`, Mac `3`, Win10 `2` |

---

## 4. Artifact Transfer & SHA-256 Verification (2 MiB Random Binary over LAN TLS)

| Node | Link | Total Job Duration (pre-`7afcb27`) | Integrity Verified | Verify Throughput |
| --- | --- | ---: | --- | ---: |
| **MacBook-Air-M5** | Loopback/Wi-Fi | `0.212s` | **`true`** | `11.415 MB/s` |
| **Win10-Desktop-i5-8400** | Ethernet | `4.146s` *(incl. ~2.1s pre-fix probe)* | **`true`** | `1.255 MB/s` |
| **Win11-Laptop-i5-13500H** | Wi-Fi | `4.596s` *(incl. ~2.1s pre-fix probe)* | **`true`** | `1.102 MB/s` |

*(Re-run with `7afcb27` will remove ~2.1s from Windows transfer job overhead; verify throughput on Windows also reflects chunked disk read + Windows Defender scanning of newly written blobs.)*

---

## 5. Local AI Inference (`qwen3:8b`, Q4_K_M, Node 01 Ollama `0.40.19`)

| Run | Duration (ms) | Output Tokens | Speed | Notes |
| --- | ---: | ---: | ---: | --- |
| Live suite cold run (`think=false`) | `5,498.8` | `14` | `23.21 tok/s` | Cold model load into unified RAM |
| 3-node session prompt #1 (`think=false`) | `4,515.4` | `42` | `24.59 tok/s` | Explains independent RAM pools |
| 3-node session prompt #2 (`think=false`) | **`1,532.1`** | `33` | **`24.87 tok/s`** | Warm model resident in memory |
| NL Job Planner (`think=false`) | `7,213.3` | — | — | Validated `matrix_multiply` plan (`offline_fallback=false`) |

---

## 6. Observed Limitations

- Pure-Python `stdlib` `matrix_multiply` is intentionally used for dependency-free cross-platform baseline comparison; installing optional `numpy` on workers unlocks order-of-magnitude higher BLAS GFLOP/s.
- Polling 9 jobs every `0.25s` from one IP triggered the coordinator's `600 req/min` rate limiter (`429`) — expected security behavior; batched `GET /api/v1/jobs?limit=100` avoids unnecessary load.
- Windows `Get-CimInstance` hardware discovery during each heartbeat takes ~2–3s on Windows, keeping heartbeat age slightly above the 5s interval (well within `degraded_after_sec=15s`).
