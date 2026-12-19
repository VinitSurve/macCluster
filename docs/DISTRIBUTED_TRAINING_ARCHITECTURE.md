# Distributed Qwen3-8B Training Architecture & Feasibility Analysis

**Date:** 2026-12-19
**Cluster:**
- Node 01 (`MacBook-Air-M5`): Apple M5 (`10p/10l`), `16.00 GB` unified RAM, Metal 4 (8 GPU cores), `201.6 GB` free SSD, Ollama `0.40.19` (`qwen3:8b` `Q4_K_M` GGUF blob = `4.867 GiB` already on disk)
- Node 02 (`Win10-Desktop-i5-8400`): Intel i5-8400 (`6p/6l`), `15.88 GB` RAM (`10.19 GB` avail), Intel UHD 630 (CPU-only), `534.8 GB` free disk, Ethernet
- Node 03 (`Win11-Laptop-i5-13500H`): 13th Gen i5-13500H (`12p/16l`), `15.63 GB` RAM (`6.94 GB` avail), Intel Iris Xe (CPU-only), `190.5 GB` free disk, Wi-Fi

---

## 1. Honest Feasibility Matrix

| Approach | Works for Qwen3-8B Across Mac + Win10 + Win11? | Memory Per Node | Verdict & Exact Reason |
| --- | --- | --- | --- |
| **Ollama API** | **No** | — | Inference only; zero backward pass or parameter-update API. |
| **Full Fine-Tuning (`FP16`/`BF16` + AdamW)** | **No** | `~131 GB` total (`16.4` weights + `16.4` grads + `98.4` AdamW) | Exceeds combined 47.51 GB RAM of all 3 machines even if pooled (which it is not). |
| **PyTorch DDP / Gloo (Data Parallel)** | **No (8B BF16)** | `16.4+ GB` weights alone | Standard `AutoModelForCausalLM` cannot load 4-bit `bitsandbytes` on CPU/MPS. OOM on every 16 GB node. Also `torch.distributed` Gloo does not support macOS MPS. |
| **DeepSpeed / ZeRO** | **No** | — | Linux/CUDA-first; unsupported across macOS Metal + Windows CPU. |
| **MLX (`mlx-lm` / `mlx.distributed`)** | **Mac-only** | `~6.5–8 GB` (4-bit LoRA) | Apple Silicon only; **zero Windows/x86_64 runtime support**. Cannot enlist Win10/Win11. |
| **llama.cpp (`llama-finetune`)** | **Single-node only** | `~6–7 GB` | No cross-machine heterogeneous pipeline/gradient training engine. |
| **Custom Pipeline-Parallel QLoRA (`PyTorch` + real `qwen3:8b` GGUF v3 Q4_K/Q6_K shards)** | **YES** | **Win10: `~2.2 GB` · Win11: `~1.9 GB` · Mac: `~2.6 GB`** | **Selected architecture.** Uses the EXISTING local `qwen3:8b` `Q4_K_M` blob (zero duplicate 16 GB download), splits the 36 real transformer layers across all 3 physical machines, runs genuine forward activations + cross-entropy loss + backward gradients + per-stage AdamW LoRA updates over MacCluster's authenticated LAN TLS channel. |

### Honest Trade-Offs (Expected Before Benchmarking)

1. **Memory & thermal relief on Mac (REAL):** Mac-only holds `embed + 36 layers + lm_head` (`4.87 GiB` base shard + activations). With 3-node pipeline parallelism (`0..11 | 12..23 | 24..35`), Mac holds only `12 layers + lm_head` (`~1.96 GiB` base shard — **~60% less frozen base weight RAM** on Mac!).
2. **Real Windows computation (REAL):** Windows 10 executes layers `0..11` (+ token embedding) forward & backward with real LoRA gradient updates; Windows 11 executes layers `12..23` forward & backward with real LoRA gradient updates. Removing either Windows node halts the pipeline because those weights live on that node.
3. **Wall-clock speedup honesty:** On CPU-only x86_64 Windows (`i5-8400` / `i5-13500H`) vs Apple M5 Metal 4 / high-bandwidth unified RAM, Windows CPUs are expected to be slower per layer than Apple M5. We will **measure and report exact per-stage timings, network transfer bytes, and total wall-clock time** — never claiming a speedup unless `mac_only_time / distributed_time > 1.0` with matching loss trajectories.
4. **Why NOT data parallelism for Qwen3-8B here?** In data parallelism, every node runs all 36 layers (`4.87 GiB` + activations) and syncs LoRA gradients; with `100×` slower Windows CPUs than M5 GPU, synchronous All-Reduce stalls Mac waiting on the slowest CPU, AND Mac's memory is *not* reduced at all. Pipeline parallelism actually **reduces Mac RAM/compute** and matches heterogeneous `3 × 16 GB` memory pools.

---

## 2. Exact Verified `qwen3:8b` GGUF v3 Layout (Existing Local Blob)

Source: `~/.ollama/models/blobs/sha256-a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f` (`5,225,374,496` bytes, Apache-2.0, GGUF v3, `399` tensors).

- `qwen3.block_count`: `36`
- `qwen3.embedding_length`: `4096`
- `qwen3.feed_forward_length`: `12288`
- `qwen3.attention.head_count`: `32` Q heads / `8` KV heads (GQA 4:1)
- `qwen3.attention.key_length` / `value_length`: `128` (+ **QK-Norm** `attn_q_norm`, `attn_k_norm`)
- `qwen3.rope.freq_base`: `1,000,000.0`
- `qwen3.attention.layer_norm_rms_epsilon`: `1e-6`
- Vocab: `151,936` tokens (`gpt2`/`qwen2` BPE, `151,387` merges embedded directly in GGUF header)
- Quantization types: `Q4_K` (199 tensors), `F32` (145 tensors), `F16` (36 tensors), `Q6_K` (19 tensors)
- Exact shard sizes (`12 / 12 / 12` split):
  - **Stage 0 (`Win10-Desktop-i5-8400`)**: `token_embd.weight` (`350 MB`) + `blk.0..blk.11` (`1.45 GB`) ≈ **`1.80 GB`**
  - **Stage 1 (`Win11-Laptop-i5-13500H`)**: `blk.12..blk.23` (`1.45 GB`) ≈ **`1.45 GB`**
  - **Stage 2 (`MacBook-Air-M5`)**: `blk.24..blk.35` (`1.45 GB`) + `output_norm` + `output.weight` (`511 MB`) ≈ **`1.96 GB`**

---

## 3. Pipeline-Parallel QLoRA Execution Flow

```mermaid
sequenceDiagram
    participant C as Coordinator (https://192.168.0.100:8780)
    participant W10 as Stage 0: Win10 (embed + blk 0..11)
    participant W11 as Stage 1: Win11 (blk 12..23)
    participant MAC as Stage 2: Mac M5 (blk 24..35 + lm_head)

    Note over C,MAC: One-time SHA-256 shard pull via existing artifact store
    W10->>C: GET /artifacts/{shard0_sha}/download (Range resumable)
    W11->>C: GET /artifacts/{shard1_sha}/download (Range resumable)

    loop Each Training Step t
        W10->>W10: Forward embed + layers 0..11 (Q4_K/Q6_K + LoRA)
        W10->>C: POST /training/runs/{id}/tensors (fwd s0->s1, FP16)
        W11->>C: GET fwd tensor s0->s1
        W11->>W11: Forward layers 12..23 (Q4_K/Q6_K + LoRA)
        W11->>C: POST /training/runs/{id}/tensors (fwd s1->s2, FP16)
        MAC->>C: GET fwd tensor s1->s2
        MAC->>MAC: Forward layers 24..35 + lm_head + CE Loss
        MAC->>MAC: loss.backward() + AdamW step on LoRA 24..35
        MAC->>C: POST /training/runs/{id}/tensors (bwd s2->s1, FP16)
        W11->>C: GET bwd tensor s2->s1
        W11->>W11: hidden.backward(grad) + AdamW step on LoRA 12..23
        W11->>C: POST /training/runs/{id}/tensors (bwd s1->s0, FP16)
        W10->>C: GET bwd tensor s1->s0
        W10->>W10: hidden.backward(grad) + AdamW step on LoRA 0..11
        W10->>C: POST stage metrics + periodic LoRA checkpoint SHA-256
    end
```

### Key Safety & Correctness Properties

1. **Zero new ports or firewall changes:** All tensor relays (`FP16` binary, `~512 KB` per boundary at `B=1, T=64`) travel over MacCluster's existing authenticated LAN TLS endpoint (`8780`) with per-node `mcw_` bearer auth and strict run/stage ownership checks.
2. **Memory-safe quantized linear autograd (`QuantizedLoRALinear`):** Base weights stay packed (`Q4_K`/`Q6_K`/`F16`/`F32`) in RAM; only **one** weight matrix is dequantized transiently inside forward/backward and freed immediately after `matmul`. Peak temporary buffer is `<= 200 MB` (or chunked for `output.weight`).
3. **Checkpoint & resume:** Each stage saves its compact LoRA `A/B` adapter weights + AdamW state (`~10–30 MB`) as a SHA-256 artifact registered with the coordinator so interrupted runs can resume cleanly from the last completed step.
4. **Numerical equivalence verification:** Automated unit tests verify exact gradient equivalence against plain FP32 `nn.Linear + LoRA`, exact pipeline-split equivalence vs single-node execution, and identical loss curve checks on real Qwen3-8B weights.

---

## 4. Recommended Future Hardware/Stack Upgrade Path (If Speedup Is the Goal)

To achieve **faster wall-clock Qwen3-8B training** than a single Apple M5:
- Adding a **CUDA GPU** (e.g., RTX 3090/4090 24 GB) or a **second Apple Silicon Mac** (`mlx.distributed` over Thunderbolt/RDMA/10GbE) unlocks true homogeneous GPU speedup where compute-per-node matches network latency.
- On the current heterogeneous Mac M5 + dual CPU-only Windows cluster, MacCluster delivers **real memory offloading**, **real cross-machine gradient backpropagation**, and **reusable distributed training infrastructure** while staying completely honest about CPU-vs-GPU throughput.
