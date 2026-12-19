# Distributed Inference Strategies & Framework Evaluation

## 1. Inference Distribution Strategies

| Strategy | Status in MacCluster v0.1 | Reality & Trade-Offs |
| --- | --- | --- |
| **Strategy A — Independent Inference Jobs** | **Implemented** | Multiple independent inference prompts are scheduled concurrently across any nodes with compatible runtimes and sufficient free RAM. Task-level parallelism, zero inter-node tensor sync latency. |
| **Strategy B — Model-Aware Placement** | **Implemented** | Scheduler inspects each node's actual installed model list (`local_models`), runtime availability (`ollama`), quantization/format metadata, and RAM safety margins before placing `ai_inference` jobs. |
| **Strategy C — Cross-Machine Layer/Tensor Sharding** | **Documented / Not Implemented** | See evaluation below. We deliberately do NOT fake sharding by splitting prompts across workers or claiming separate Ollama servers pool memory. |

## 2. Backend Evaluation for Actual Hardware

| Runtime / Backend | macOS M5 (arm64) | Win10 i5-8400 (Intel UHD 630) | Cross-Machine Sharding? | Recommendation |
| --- | --- | --- | --- | --- |
| **Ollama (`0.40.19`)** | Excellent (Metal 4 acceleration, `qwen3:8b` already installed) | CPU-only viable for small models (2B–4B Q4) | **No** — separate Ollama servers do not shard one model | **Primary default** for Strategy A & B |
| **llama.cpp (`rpc-server`)** | Supported (Metal) | Supported (CPU, no CUDA) | Experimental RPC layer offload | Possible future optional plugin; **bottlenecked by Wi-Fi/1GbE latency** for interactive token generation across 16 GB nodes |
| **MLX (`mlx-lm` / `mlx.distributed`)** | Excellent (Apple Silicon only) | **Unsupported** (not a Windows/x86_64 runtime) | Apple Silicon-to-Apple Silicon only | Mac-only optional accelerator; never advertise for Windows |
| **ONNX Runtime** | Supported (CPU / CoreML EP) | Supported (CPU / DirectML EP) | No built-in multi-host LLM sharding | Suitable future backend for small embedding/classification artifacts |

The worker backend contract exposes `ShardingSupportReport` (`apps/worker/backends/ollama_backend.py`) so future genuine RPC backends can declare `supports_cross_machine_sharding=True` honestly when verified.

## 3. Distributed Task Framework Evaluation (Dask / Ray / Celery)

- **Why MacCluster uses its own protocol & scheduler first:**
  1. Zero heavy third-party orchestration daemon required on 16 GB Windows 10/11 machines.
  2. Strict security control: Dask workers support arbitrary pickled Python execution by default, which violates MacCluster's constrained-handler security requirement.
  3. Full control over enrollment tokens, revocable per-node credentials, independent RAM safety margins, and explainable dry-run scheduling.
- **Future Adapter Path:** Dask (or Ray on homogeneous Linux/GPU pools) can later be wrapped behind an opt-in workload adapter for trusted batch analytics pipelines **without** rewriting the coordinator, scheduler, or security model.
