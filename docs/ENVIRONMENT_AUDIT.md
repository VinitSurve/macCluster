# Environment Audit — MacCluster AI

**Audit Date:** 2026-12-19
**Phase:** Phase 0 — Environment & Repository Audit
**Workspace:** `/Users/vinit/Vinit/MacCluster`
**Repository:** `https://github.com/VinitSurve/macCluster` (currently empty, `size: 0`, default branch `main`, public)

---

## 1. Node 01 — Coordinator / Master (Verified Locally)

| Property | Detected Value |
| --- | --- |
| Computer Name | `Vinit’s MacBook Air (2)` |
| Local Hostname | `Vinits-MacBook-Air.local` |
| Operating System | macOS 27.2.1 (Build `26B131`) |
| Kernel / Arch | Darwin 27.2.0 (`RELEASE_ARM64_T8142`), `arm64` |
| CPU | Apple M5 — 10 cores (4 Super + 6 Efficiency), 10 logical CPUs |
| Memory | 16 GiB (17,179,869,184 bytes) unified memory |
| GPU | Apple M5 built-in 8-core GPU (`Vendor: Apple 0x106b`), Metal 4 |
| Root Storage | `/dev/disk3s1s1` — 460 GiB total, ~13 GiB system volume used, **194 GiB available** |
| Primary LAN Interface | `en0` — `192.168.0.100/24` (broadcast `192.168.0.255`) |
| Default Gateway | `192.168.0.1` |
| macOS Firewall | **Enabled** (`socketfilterfw` State = 1) |

### Note on RAM Accounting

Total cluster hardware (~48 GB across three machines) represents **three separate physical memory pools** — NOT a single unified 48 GB address space. Scheduler enforcement treats each node's available RAM independently with configurable safety margins and job reservations.

---

## 2. Installed Tooling on Node 01

| Tool | Version / Path | Notes |
| --- | --- | --- |
| `uv` | `0.13.7` (Homebrew) | Primary Python env & lockfile manager |
| Project `.venv` Python | `3.13.18` | Matches `.python-version` (`3.13.18`) |
| System Python | `3.14.7` | Not used for project runtime |
| Node.js | `v24.21.0` | Ready for React/Vite dashboard |
| npm | `11.19.0` | Ready for dashboard workspace |
| Git | `2.54.0` (Apple Git-157) | Ready |
| GitHub CLI (`gh`) | Authenticated as `VinitSurve` | Token scopes: `gist`, `read:org`, `repo`, `workflow` |
| PowerShell (`pwsh`) | `7.6.9` (`/opt/homebrew/bin/pwsh`) | Available for local syntax validation of Windows scripts |
| `ruff` | Not installed globally | Will add to `dev` dependency group via `uv` |
| `pytest` | Installed globally under Python 3.14 | Will add to project `dev` dependency group inside `.venv` |
| `tailscale` | Not installed | Not required for LAN deployment |
| RDP/WinRM CLI tools | Not installed (`rdesktop`, `xfreerdp`, `winrm`, `ansible` absent) | See Section 5 |

### Existing `.venv` Dependencies (Pre-audit)

- `fastapi >= 0.168.3` (`0.168.3` installed)
- `uvicorn[standard] >= 0.58.0` (`0.58.0` installed, includes `uvloop`, `watchfiles`, `websockets 17.4`, `httptools`)
- `pydantic >= 2.14.4` (`2.14.4` installed)
- `httpx >= 0.29.0` (`0.29.0` installed)
- `psutil >= 7.2.2` (`7.2.2` installed)
- Transitive: `python-dotenv 1.2.4`, `pyyaml 6.0.5`, `anyio 4.16.0`, `starlette 1.11.1`

---

## 3. Existing Local AI Runtime (Ollama)

- Binary: `/usr/local/bin/ollama` — version **`0.40.19`**
- Process: running (`/Applications/Ollama.app/Contents/Resources/ollama serve`, PID `2114`)
- Bind address: **`127.0.0.1:11434`** (loopback only — NOT exposed to LAN, safe default)
- Loaded models currently in memory (`ollama ps`): none (idle)
- Models already installed locally (NO new models will be downloaded):

| Model | Size | Format | Family | Params | Quant | Context | Runner | Capabilities |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`qwen3:8b`** *(primary)* | 5.23 GB | `gguf` | `qwen3` | 8.2B | `Q4_K_M` | 40,960 | `ggml` | `completion`, `tools`, `thinking` |
| `qwen3:4b` | 2.50 GB | `gguf` | `qwen3` | 4.0B | `Q4_K_M` | 262,144 | `ggml` | `completion`, `tools`, `thinking` |
| `llama3.2:latest` | 2.02 GB | `gguf` | `llama` | 3.2B | `Q4_K_M` | 131,072 | `ggml` | `completion`, `tools` |
| `glm-ocr:latest` | 2.66 GB | `gguf` | `glm4` | 891.14M | `F16` | 131,072 | `llamacpp` | `completion`, `vision`, `tools` |

Key observation: `qwen3:8b` is Q4_K_M (5.23 GB on disk; ~6–7.5 GB active RAM with modest context). With 16 GB unified memory on the M5 Air, scheduler safety margins must account for macOS + running services + model load footprint. `qwen3:8b` supports `thinking` — the coordinator's Ollama adapter should allow disabling thinking (`think: false`) for fast structured planning while keeping thinking optional in the AI Studio.

---

## 4. Repository State (Pre-implementation)

- Branch: `main` (no commits yet)
- Remote: none configured initially (added `origin` -> `https://github.com/VinitSurve/macCluster.git`)
- GitHub remote check: repository exists, **empty** (`size: 0`), **public** (`private: false`). Extra care required to never commit secrets, tokens, private keys, virtual environments, DB files, or model binaries.
- Untracked existing files:
  - `.python-version` (`3.13.18`)
  - `pyproject.toml`
  - `uv.lock`
- Existing empty directories:
  - `apps/coordinator`, `apps/worker`, `packages/protocol`, `tests/unit`, `tests/integration`, `docs`

---

## 5. LAN & Remote Windows Nodes Findings

### Observed ARP / LAN Neighbors on `192.168.0.0/24`

| IP Address | Ping (ICMP) | NetBIOS (`smbutil status`) | TCP `22` (SSH) | TCP `5985` (WinRM) | Notes |
| --- | --- | --- | --- | --- | --- |
| `192.168.0.100` | — | — | — | — | Node 01 (this Mac) |
| `192.168.0.108` | Timeout (blocked) | **`DESKTOP-T10IA5E`** (`WORKGROUP`) | Closed/filtered | Closed/filtered | Likely Windows node (unverified specs) |
| `192.168.0.102` | Timeout (blocked) | Timeout | Closed/filtered | Closed/filtered | Unknown device on LAN (unverified) |

### SSH / Remote Access Audit

- `~/.ssh/config`: only `Include /Users/vinit/.colima/ssh_config` (no Windows hosts defined).
- `~/.ssh/known_hosts`: only `github.com`.
- mDNS (`dns-sd -B _ssh._tcp` / `_smb._tcp`): no SSH/SMB services advertised.
- Installed remote desktop apps: no Microsoft Windows App / RDP client / AnyDesk / RustDesk / Tailscale present. `Chrome Remote Desktop Host Uninstaller.app` is present (no active client session accessible via CLI).

### Setup Operations Blocked / Requiring User Input

Because neither Windows machine currently exposes SSH (`22`), WinRM (`5985`), or an authenticated CLI remote session from this Mac, Node 02 (Windows 10 desktop) and Node 03 (Windows 11 laptop) **could not be inspected or deployed automatically yet**. Specifically needed to complete remote deployment and live 3-node acceptance testing:

1. Confirmation of which IP/hostname corresponds to Node 02 (Win 10 desktop) and Node 03 (Win 11 laptop), and
2. Either:
   - Enabling OpenSSH Server (`sshd`) on both Windows machines + providing username & SSH key/auth method, **or**
   - Running the generated one-line PowerShell bootstrap scripts (`deployment/windows/setup.ps1` + `start-worker.ps1`) directly on each Windows machine pointing to the coordinator LAN URL (`http://<mac-lan-ip>:8780` or HTTPS with generated CA cert) with an enrollment token generated from the coordinator.

Per engineering policy, Node 02 and Node 03 hardware specs are **NOT assumed or fabricated** in code or reports; they will be populated by automatic hardware discovery once those agents register.

---

## 6. Listening Ports & Conflict Check (Node 01)

| Port | Bind | Process | Conflict? |
| --- | --- | --- | --- |
| `5432` | `127.0.0.1` / `[::1]` | `postgres` | No |
| `9222` | `127.0.0.1` | `Google` | No |
| `11434` | `127.0.0.1` | `ollama` | Expected (used as local AI backend) |
| `49152` | `*` | `rapportd` | No |
| `49323`–`49677` | `127.0.0.1` | Local apps | No |

### Proposed Deployment Configuration

- Coordinator API + built dashboard + WebSocket: **`8780`** (default bind `127.0.0.1` for local dev; `0.0.0.0` only when explicitly configured for LAN multi-node mode, with optional TLS on `8443` or `8780`).
- Vite dashboard dev server: **`5173`** (proxies `/api` and `/ws` to `http://127.0.0.1:8780`).
- Data directory (local SSD only, never network-mounted): `~/.maccluster/coordinator/` (configurable via `MACCLUSTER_DATA_DIR`).
  - SQLite DB: `~/.maccluster/coordinator/maccluster.db` (WAL mode)
  - Artifacts: `~/.maccluster/coordinator/artifacts/`
  - Admin token (first run, `0600`): `~/.maccluster/coordinator/admin.token`
- Worker state directory: `~/.maccluster/worker/` (configurable via `MACCLUSTER_WORKER_DATA_DIR`).
  - Persistent `node_id` & revocable credential (`0600` on POSIX, user-ACL protected on Windows)
  - Local content-addressed cache: `~/.maccluster/worker/cache/`
  - Durable result spool: `~/.maccluster/worker/spool/`
- Local macOS firewall note: when accepting outbound worker connections from Windows machines on the LAN, macOS Application Firewall may prompt once to allow incoming connections for Python/`uvicorn` on port `8780` (do NOT disable the firewall globally).

---

## 7. Detected Limitations

1. **Public GitHub repository**: Keep all secrets, tokens, certs, DB files, logs, and datasets strictly out of Git.
2. **Remote Windows access unavailable at audit time**: Need SSH/WinRM access or direct execution of `deployment/windows/` scripts on both Windows machines.
3. **Node 02 GPU limitation**: Intel UHD Graphics 630 has no CUDA or Metal support; Windows 10 worker must be scheduled as CPU-first.
4. **Ollama model sharding**: Separate Ollama instances cannot shard one model's layers across heterogeneous macOS ARM64 + Windows x86_64 nodes over Wi-Fi/LAN. Strategy A (independent inference jobs) and Strategy B (model-aware placement) are supported; Strategy C (cross-machine sharding) is documented as experimental/unavailable on this stack.
5. **macOS Firewall**: Enabled (`State = 1`); incoming LAN worker connections require allowing the coordinator binary rather than disabling the firewall.
6. **PowerShell/Windows 10 EOL note**: Windows 10 desktop security posture will be documented in `docs/WINDOWS_DEPLOYMENT.md` (run workers on trusted LAN, outbound-only, TLS recommended, least-privilege user account).
