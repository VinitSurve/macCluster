# Windows 10 & Windows 11 Worker Deployment Guide

MacCluster AI workers run natively in **user space** on Windows 10 and Windows 11 (`x86_64` and `ARM64`). No Docker, Administrator rights, inbound port forwarding, or firewall disabling is required because workers **only initiate outbound connections** to the Mac coordinator.

---

## Prerequisites

- Windows 10 (64-bit) or Windows 11
- Network connectivity to the Mac coordinator on the same LAN (`http://<MAC_LAN_IP>:8780` or `https://<MAC_LAN_IP>:8780`)
- Git (to clone `https://github.com/VinitSurve/macCluster`)
- PowerShell 5.1+ or PowerShell 7+
- `uv` (installed automatically by `setup.ps1` if missing)

---

## Step-by-Step Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/VinitSurve/macCluster.git
cd macCluster
```

### 2. Install Worker Environment

```powershell
.\deployment\windows\setup.ps1
```

This script:
- Installs `uv` in user space if not present
- Installs Python 3.13 via `uv` and syncs runtime dependencies (`--no-dev`)
- Creates `%USERPROFILE%\.maccluster\worker\logs`
- Runs automatic hardware discovery (`discover`) so you can verify actual CPU, RAM, disk, and GPU reporting (Intel UHD Graphics 630 will be accurately listed as CPU-first, CUDA=false).

### 3. Enroll This Machine

In the Mac dashboard, open **Nodes → New Enrollment Token** and copy the generated `mce_...` token.

If the coordinator uses TLS with a self-signed LAN CA, copy ONLY `ca.crt` to this Windows PC and pass `-CaCert`.

```powershell
.\deployment\windows\register-worker.ps1 `
  -CoordinatorUrl "http://<MAC_LAN_IP>:8780" `
  -EnrollmentToken "mce_..." `
  -DisplayName "Win10-Desktop"
```

### 4. Start the Worker

Foreground (for initial testing):
```powershell
.\deployment\windows\start-worker.ps1
```

Background (writes logs to `%USERPROFILE%\.maccluster\worker\logs\worker.log`):
```powershell
.\deployment\windows\start-worker.ps1 -Background
```

### 5. Lifecycle Commands

| Action | Command |
| --- | --- |
| View logs | `.\deployment\windows\logs-worker.ps1 -Tail 100` |
| Follow logs | `.\deployment\windows\logs-worker.ps1 -Follow` |
| Stop background worker | `.\deployment\windows\stop-worker.ps1` |
| Update code & deps | `.\deployment\windows\update-worker.ps1` |
| Uninstall local state/cache | `.\deployment\windows\uninstall-worker.ps1` |

---

## Windows 10 Support & Security Notes

- **Windows 10 End-of-Support Consideration:** Standard Windows 10 consumer servicing reached EOL in October 2025. Keep Windows 10 desktops strictly on a trusted, firewalled private LAN segment, enroll under a standard (non-Administrator) Windows user account, enable TLS between worker and coordinator (`gen_tls_cert.py` + `-CaCert`), and avoid exposing coordinator or worker services to the public internet.
- **Firewall:** Do **not** disable Windows Defender Firewall. Workers make outbound TCP connections only.
- **Credential Storage:** Worker bearer credentials are stored in `%USERPROFILE%\.maccluster\worker\credentials.json`. Keep your user profile protected; revoke compromised nodes immediately from the coordinator dashboard (**Nodes → Revoke**).
