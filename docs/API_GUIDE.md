# API Guide — MacCluster AI (v1)

Base URL: `http://127.0.0.1:8780/api/v1` (OpenAPI interactive docs at `/api/v1/docs`)

## Authentication

- **Admin scope** (`mca_...`): Required for cluster overview, node management, enrollment tokens, job submission/cancellation/retry, scheduler dry-run, AI endpoints, settings, and audit logs.
- **Worker scope** (`mcw_...`): Issued uniquely per enrolled node. Bound to that `node_id` for heartbeats, job polling, progress updates, result submission, and artifact transfer.
- Pass via header: `Authorization: Bearer <token>`.

## Core Endpoints

| Method | Path | Scope | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | public | Liveness & version |
| `GET` | `/ready` | public | DB readiness |
| `GET` | `/cluster/overview` | admin | Aggregate stats (labels independent RAM clearly) |
| `GET` | `/workloads` | public | Allowed workload specs & JSON schemas |
| `POST` | `/nodes/enrollment-tokens` | admin | Create expiring single/bounded-use token |
| `POST` | `/nodes/register` | enrollment token | Enroll node & issue revocable `mcw_` token |
| `POST` | `/nodes/heartbeat` | worker | Report live CPU/RAM/disk/models/cache |
| `GET` | `/nodes` | admin | List all registered nodes |
| `PATCH` | `/nodes/{node_id}` | admin | Rename, drain/enable scheduling, adjust concurrency |
| `POST` | `/nodes/{node_id}/revoke` | admin | Revoke credential & recover assigned jobs |
| `GET` | `/nodes/{node_id}/metrics` | admin | Historical telemetry samples |
| `POST` | `/jobs` | admin | Submit validated workload job (`idempotency_key` supported) |
| `POST` | `/jobs/poll` | worker | Atomically claim best-matching job (204 if none) |
| `POST` | `/jobs/{job_id}/progress` | worker | Update progress & renew lease |
| `POST` | `/jobs/{job_id}/result` | worker | Idempotent result submission |
| `POST` | `/jobs/{job_id}/cancel` | admin | Cancel queued or signal running job |
| `POST` | `/jobs/{job_id}/retry` | admin | Manually retry failed/cancelled/timed-out job |
| `POST` | `/scheduler/dry-run` | admin | Simulate placement with full gate/score breakdown |
| `POST` | `/artifacts` | any auth | Streaming multipart upload with SHA-256 verification |
| `GET` | `/artifacts/{sha256}/download` | any auth | Resumable download (`Range: bytes=start-end`) |
| `POST` | `/artifacts/{sha256}/verify` | any auth | Re-verify blob checksum on disk |
| `GET`/`POST` | `/models`, `/models/sync-local` | admin | Logical model registry & Ollama sync |
| `GET` | `/ai/status` | admin | Local Ollama health & models |
| `POST` | `/inference` | admin | Direct or cluster-dispatched local AI inference |
| `POST` | `/ai/plan` | admin | Qwen3:8B NL job plan + deterministic scheduler check |
| `POST` | `/ai/troubleshoot` | admin | AI troubleshooting explanation |
| `POST` | `/ai/summary` | admin | Executive cluster health summary |
| `GET`/`PUT` | `/settings` | admin | Persist heartbeat, safety margins, weights, AI config |
| `GET` | `/audit` | admin | Immutable security/lifecycle audit events |

## WebSocket Live Stream

Endpoint: `ws://<host>:<port>/ws` (or `wss://`).

Authenticate either via `Authorization: Bearer <admin_token>` header OR immediately after connecting by sending:

```json
{"type": "auth", "token": "mca_..."}
```

(No tokens in query strings to avoid leaking secrets in proxy/access logs.)
