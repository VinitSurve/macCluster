# Release Notes — MacCluster AI v0.1.0

Initial production-structured release of **MacCluster AI**, built and verified on Node 01 (Apple Silicon MacBook Air M5, macOS 27.2.1, Ollama `qwen3:8b`).

## Highlights

- Modular control plane (`apps/coordinator`), cross-platform worker agent (`apps/worker`), shared protocol (`packages/protocol`), content-addressed artifact store (`packages/artifact_manager`), and React 19 dashboard (`apps/dashboard`).
- Deterministic resource-aware scheduler with per-node independent RAM reservations, safety margins, dry-run explanations, and CUDA/Metal/CPU honesty.
- Five validated workload handlers: `cpu_benchmark`, `matrix_multiply`, `data_processing`, `file_processing`, `ai_inference`.
- Local `qwen3:8b` integration via Ollama (zero mandatory cloud APIs, zero auto-downloads, deterministic guardrails, clean offline mode).
- Durable worker result spool, heartbeat health transitions, coordinator restart recovery, and idempotent result submission.
- Native macOS shell scripts, 7 syntax-validated Windows PowerShell lifecycle scripts, LAN TLS cert generator, and cross-OS GitHub Actions CI.

## Pending Remote Hardware Verification

Live deployment and multi-node acceptance testing on Node 02 (Windows 10 desktop) and Node 03 (Windows 11 laptop) await remote access (SSH/WinRM) or direct execution of `deployment/windows/*.ps1` on those machines. See `docs/ACCEPTANCE_TEST_REPORT.md` and `docs/PROJECT_STATUS.md`.
