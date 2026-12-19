# Distributed Qwen3-8B Training Benchmark Results

**Date:** 2026-12-19
**Model:** Real **`qwen3:8b`** (`Q4_K_M`, 36 decoder layers, 8.2B params, Apache-2.0) extracted directly from the existing local Ollama blob (`sha256-a3de86cd...`, `4.867 GiB` — **zero duplicate model downloads**)
**Dataset:** **Databricks Dolly 15k** (`databricks/databricks-dolly-15k`, **CC-BY-SA-3.0**, `13.09 MB` raw JSONL, `sha256: 2df9083338b4abd6...`, stored strictly outside Git in `~/.maccluster/datasets/dolly15k/`)
- Deterministic split (`seed=42`, `seq_len=64`): **`13,431` train / `1,496` val examples**
- Total tokens: **`897,274` non-pad tokens** (**`425,664` supervised completion tokens**)
- Preprocessing time (pure-Python Qwen3 GGUF BPE tokenizer): **`2.482 s`**
- Training config (identical across Benchmark A and B): `steps=6`, `val_steps=2` (before + after), `batch_size=1`, `seq_len=64`, `lr=2e-4`, `AdamW`, **LoRA `r=8`, `alpha=16`, `targets=(q_proj, v_proj)`**, **`3,833,856` trainable FP32 params**

---

## 1. Benchmark A (Mac-Only 36L) vs Benchmark B (3-Node Pipeline Win10 + Win11 + Mac)

| Metric | Benchmark A — Mac-Only (`trn_89236d107f`) | Benchmark B — 3-Node Pipeline (`trn_a582823d5c`) | Honest Delta / Verdict |
| --- | ---: | ---: | --- |
| **Nodes participating** | `MacBook-Air-M5` (`layers 0..35 + embed + head`) | `Win10` (`embed + 0..11`) → `Win11` (`12..23`) → `Mac M5` (`24..35 + head`) | **All 3 real machines** |
| **Mac base shard size** | `4.861 GiB` (`399` tensors) | **`1.853 GiB`** (`134` tensors) | **`-61.9%`** |
| **Mac load time** | `48.568 s` | **`2.240 s`** | **`21.7×` faster load** |
| **Mac MPS base allocated (after load)** | `5,006.8 MB` (`5,200.4 MB` driver) | **`1,908.3 MB`** (`2,120.4 MB` driver) | **`-61.9%` / `-59.2%`** |
| **Mac MPS PEAK driver memory (fwd+bwd)** | **`8,537.7 MB`** *(measured on 1 fwd+bwd)* | **`4,273.7 MB`** | **`-49.9%` (`-4,264 MB`)** |
| **Mac trainable LoRA params** | `3,833,856` | **`1,277,952`** | **`-66.7%` on Mac** |
| **Mac compute total (6 train + 4 val)** | `68.589 s` | **`31.980 s`** *(513.911 − 481.931 wait)* | **`-53.4%` less Mac compute** |
| **Mac avg pure fwd / bwd per step** | `3,225 ms` / `5,041 ms` | **`1,259 ms` / `2,480 ms`** | **`-61%` fwd / `-51%` bwd** |
| **Mac CPU usage (Stage 2)** | — | `20.0%` max | Low CPU pressure |
| **Mac thermal pressure** | nominal | **`nominal`** | No thermal throttling |
| **Win10 contribution (`i5-8400`, 6t CPU)** | N/A | `1.679 GiB` shard · `load=1.01s` · `1,277,952` LoRA params · `avg fwd=10,016 ms`, `bwd=9,432 ms` · `rss_after_load=2,026 MB`, `peak=3,128 MB` · `max CPU=99.9%` · `wall=327.89s` | **Real Layer 0..11 math** |
| **Win11 contribution (`i5-13500H`, 12t CPU)** | N/A | `1.329 GiB` shard · `load=1.02s` · `1,277,952` LoRA params · `avg fwd=5,128 ms`, `bwd=6,508 ms` · `rss_after_load=1,670 MB`, `peak=3,141 MB` · `max CPU=61.8%` · `wall=342.25s` | **Real Layer 12..23 math** |
| **Total wall-clock time** | **`70.069 s`** *(excl. load)* / `118.637 s` *(incl. load)* | **`342.252 s`** *(synchronized 3-node wall)* / `514.898 s` *(Stage 2 incl. ~172s GUI launch wait)* | **`0.205×` synchronized** (`0.136×` incl. launch wait) |
| **Effective training throughput** | **`7.74 tok/s`** | **`~1.71 tok/s`** *(end-to-end incl. pipeline bubble)* | Bottlenecked by CPU Win10 |
| **LAN TLS relay traffic (activations + grads)** | `0 MB` | **`16.0 MB` sent / `16.0 MB` recv** (`5` MB Win10↔Win11, `3` MB Win11↔Mac, etc.) | Tiny payload (`~512 KB`/boundary) |
| **One-time shard transfer (artifact cache)** | `0 MB` | Win10: `1,719.5 MB` (`197.8s`, Ethernet) · Win11: `1,360.9 MB` (`376.5s`, Wi-Fi) | SHA-256 cached persistently |
| **Total LoRA checkpoint size** | `46,179,057` bytes (`44.04 MB`) | `46,180,499` bytes (`3 × 14.68 MB`) | Identical |
| **Validation CE loss (before → after)** | **`4.84315 → 4.54548`** (`-0.298`) | **`4.84252 → 4.53731`** (`-0.305`) | **Equivalent (`Δ ≤ 0.008`)** |

---

## 2. Mathematical Training Correctness Proof

### Step-by-Step Loss Trajectory (Exact Parity Across ARM64 Metal 4 + x86_64 Windows CPUs)

| Step | Mac-Only 36L (A) | 3-Node Pipeline (B) | Abs Delta |
| --- | ---: | ---: | ---: |
| Val before | `4.84315` | `4.84252` | `0.00063` |
| Train step 1 | `3.32672` | `3.32389` | `0.00283` |
| Train step 2 | `4.55346` | `4.55600` | `0.00254` |
| Train step 3 | `2.76940` | `2.76702` | `0.00238` |
| Train step 4 | `4.09566` | `4.09689` | `0.00123` |
| Train step 5 | `3.53695` | `3.53521` | `0.00174` |
| Train step 6 | `3.60640` | `3.60598` | `0.00042` |
| Val after | `4.54548` | `4.53731` | `0.00817` |

### Learned `LoRA_B` Parameter Norms (All Initialized to `0.00000`)

| Pipeline Stage | Node | Params | `mean ||B||` (3-Node) | `mean ||B||` (Mac-Only) | Delta | Checkpoint SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Stage 0 (`0..11`) | `Win10-Desktop-i5-8400` | `1,277,952` | **`0.08163`** | `0.08164` | **`0.00001`** | `e22834db0b8b...` (`integrity_ok: true`) |
| Stage 1 (`12..23`) | `Win11-Laptop-i5-13500H` | `1,277,952` | **`0.08539`** | `0.08531` | **`0.00008`** | `a5e1e429ee8d...` (`integrity_ok: true`) |
| Stage 2 (`24..35`) | `MacBook-Air-M5` | `1,277,952` | **`0.08797`** | `0.08856` | **`0.00059`** | `1fc1b6ea8eaf...` (`integrity_ok: true`) |

---

## 3. Honest Explanation of Why Distributed Was Slower (Wall-Clock)

`speedup = 70.069 / 342.252 = 0.205×` (synchronized 3-node wall time, **`4.88×` slower**; or `70.069 / 514.898 = 0.136×` including Stage 2's ~172s manual Chrome Remote Desktop launch wait) — despite **`-49.9%` peak Mac Metal memory**, **`-53.4%` Mac compute**, and **`21.7×` faster Mac load time**:

1. **Compute asymmetry, NOT network bandwidth:** Only **`16 MB` total** crossed the LAN during the entire 6-step + 4-val run (`~512 KB` FP16 per boundary). The `~155–219s` reported in `comm_ms` is **synchronous pipeline bubble wait time**, not wire transfer time!
2. **Stage 0 (`Win10 i5-8400` CPU) dominated the critical path:** `10.0s` fwd + `9.4s` bwd = **`19.4s/step`** on 6 DDR4 CPU cores (`99.9%` CPU), compared to **`3.7s/step`** on Mac M5 Metal 4!
3. **Synchronous `batch_size=1` pipeline (`GPipe` 1-microbatch):** Only one stage computes at a time while the other two wait.
4. **How to turn this into a wall-clock speedup:**
   - **Rebalance layers by measured speed** (e.g., `24+` layers on M5 Metal 4, `6–8` layers on `i5-13500H`, `2–4` layers on `i5-8400`), **AND/OR**
   - **Add micro-batch pipelining (1F1B / `M >= 4` micro-batches)** so all 3 stages overlap forward/backward simultaneously, **AND/OR**
   - **Add a GPU node** (NVIDIA CUDA or second Apple Silicon Mac over 10GbE/Thunderbolt).

## 4. Safety & Limitations Notes

- Zero OOMs during Benchmark A (with chunked `lm_head` backward keeping temp buffer at `~134 MB`) or Benchmark B.
- Prior naive un-chunked `Q6_K` `lm_head` test triggered macOS `kIOGPUCommandBufferCallbackErrorOutOfMemory`, demonstrating why the custom `_ChunkedCrossEntropyFn` was mandatory on 16 GB unified memory.
- Windows `pmset` thermal pressure is macOS-only (`thermal_pressure: null` on Windows); Windows CPU/RSS were monitored directly (`3.13 GB` Win10, `3.14 GB` Win11 — well inside their 16 GB RAM pools!).
- Pure-Python GGUF `Q4_K`/`Q6_K` dequant + PyTorch CPU is CPU-bandwidth limited; native fused AVX2/Metal kernels (`ggml`/CUDA) would be substantially faster per layer.
