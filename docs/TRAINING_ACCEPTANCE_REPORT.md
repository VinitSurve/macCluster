# Distributed Qwen3-8B Training Acceptance Report

**Date:** 2026-12-19
**Benchmark A (Mac-only):** `trn_89236d107f` (`completed`)
**Benchmark B (3-Node Pipeline):** `trn_a582823d5c` (`completed`)
**Automated Math Tests:** `uv run pytest tests/unit/test_training_math.py -v` → **4/4 passed** (exact `<1e-4` `Q4_K`/`Q6_K` dequant vs `gguf` reference, exact `<1e-5` LoRA autograd & 3-stage pipeline gradient equality)
**Full Test Suite:** `uv run pytest -v` → **29/29 passed** · `ruff check` **0 errors** · Dashboard `tsc` + `vite build` **0 errors**

---

## Final Acceptance Criteria Checklist

| Requirement | Status | Measured Evidence |
| --- | --- | --- |
| Genuine Qwen3-8B training/fine-tuning workload | **PASS** | Real `qwen3:8b` `Q4_K_M` GGUF v3 weights (`399` tensors, zero duplicate downloads), `3,833,856` trainable LoRA params on Databricks Dolly 15k (`CC-BY-SA-3.0`, `897,274` non-pad tokens) |
| Zero-shot model & tokenizer fidelity check | **PASS** | `['The', ' capital', ' of', ' France', ' is']` → exact IDs `[785, 6722, 315, 9625, 374]`, Stage 0→1→2 predicted **`' Paris'` #1** (`22.41` logit) |
| Measured Mac-only baseline (Benchmark A) | **PASS** | `val_loss: 4.84315 → 4.54548`, `70.07s` wall (`48.57s` load), peak MPS driver **`8,537.7 MB`**, ckpt `44.04 MB` |
| Genuine 3-node multi-machine training (Benchmark B) | **PASS** | `Win10` (`embed+0..11`) → `Win11` (`12..23`) → `Mac M5` (`24..35+head`) via authenticated LAN TLS tensor relay (`8780`, zero new ports, zero disabled firewalls) |
| Actual Windows 10 & 11 computation contributing | **PASS** | Win10 (`99.9%` CPU, `3,128 MB` RSS, `10.0s` fwd / `9.4s` bwd) & Win11 (`61.8%` CPU, `3,141 MB` RSS, `5.1s` fwd / `6.5s` bwd) |
| Training state & checkpoint parity verification | **PASS** | Loss delta `0.0004–0.0028` across all 6 steps; `LoRA_B` norms `0.08163` vs `0.08164` (Stage 0), `0.08539` vs `0.08531` (Stage 1), `0.08797` vs `0.08856` (Stage 2); all 3 checkpoints verified `integrity_ok: true` |
| Mac memory, compute & thermal reduction | **PASS** | Peak MPS driver **`-49.9%`** (`8,538 → 4,274 MB`), loaded base **`-61.9%`**, Mac compute **`-53.4%`** (`68.59 → 31.98s`), load **`21.7×` faster** (`48.57 → 2.24s`), thermal `nominal` |
| Honest wall-clock speedup / slowdown report | **PASS** | `0.136×` (`514.90s` vs `70.07s`) honestly reported as **slower** due to synchronous `batch=1` pipeline stalling on CPU-only Windows (`19.4s/step` Win10 vs `3.7s/step` M5 Metal 4) |
| Security, TLS, & clean repo constraints | **PASS** | Single-use worker auth, stage ownership checks on relay endpoints, SHA-256 on shards/tensors/checkpoints, datasets & weights strictly outside Git |
| Dashboard training UI | **PASS** | Live **Training** tab (`apps/dashboard/src/pages/Training.tsx`) showing loss curves, stage compute/comm/bytes/RSS/thermal, and checkpoint SHA-256s |

## Remaining Honest Trade-Offs / Next Steps

- Wall-clock speedup requires asymmetric layer partitioning (more layers on M5 Metal 4), micro-batch pipelining (1F1B), or adding GPU compute on worker nodes.
- Current training run executes `pipeline_worker.py` via direct CLI/coordinator API orchestration; wrapping stage dispatch into the scheduler job queue for one-click launch from the dashboard UI is a clean next milestone.
