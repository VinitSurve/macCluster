# Security Posture & Threat Model — MacCluster AI

## Controls Implemented

1. **No Hardcoded Credentials:** Initial admin token is CSPRNG-generated (32 bytes URL-safe), stored ONLY as a SHA-256 hash in SQLite, and written once to `~/.maccluster/coordinator/admin.token` (`0600`).
2. **Enrollment & Revocable Per-Node Tokens:** Admin creates short-lived, usage-bounded enrollment tokens (`mce_...`). Registration issues a unique per-node worker token (`mcw_...`), hashed in SQLite. Revoking a node immediately rotates its hash and triggers recovery of assigned jobs.
3. **Scoped RBAC:** `worker` tokens cannot invoke admin routes (`403 Forbidden`). Unauthenticated requests return `401 Unauthorized`.
4. **Constrained Execution Plane:** Workers execute strictly allowlisted workload handlers validated via Pydantic. Arbitrary Python/shell execution is absent and rejected.
5. **Transport Security:** Default coordinator bind is `127.0.0.1` only. Binding to `0.0.0.0` requires either `--tls-cert/--tls-key` (generated via `deployment/scripts/gen_tls_cert.py`) or explicit `--allow-insecure-lan`. Workers pin `ca.crt` cleanly via `--ca-cert`.
6. **WebSocket Auth Without URL Leaks:** `/ws` authenticates via `Authorization` header, session cookie, or first JSON frame `{type: "auth", token: "..."}` — never query parameters.
7. **Input, Path, and Resource Limits:** Sliding-window rate limiting (`429`), JSON body-size cap (`413`), streaming artifact size cap, `safe_join()` path-traversal guard, SHA-256 integrity checks before atomic `os.replace`, and security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`).
8. **Log & Audit Secret Redaction:** `packages/common/logging.py` runs multi-pass regex redaction for `Bearer ...`, `mca_`/`mcw_`/`mce_` tokens, and `key=value` secrets; `AuditService` redacts sensitive keys recursively.
9. **Local-Only AI:** Ollama binds to `127.0.0.1:11434` by default. Prompts are never sent to cloud APIs. AI planner output cannot bypass the workload allowlist, auth, or RAM safety gates.

## Known Operational Risks

- **Public GitHub Repository:** Never commit `.env`, `*.token`, `*.key`, `*.pem`, `*.db`, logs, or model binaries (covered by `.gitignore`).
- **Windows 10 EOL:** Keep on trusted private LAN only; see `docs/WINDOWS_DEPLOYMENT.md`.
- **Single-Host Coordinator:** Rate limiting is currently in-memory per process (appropriate for single-coordinator initial release).
