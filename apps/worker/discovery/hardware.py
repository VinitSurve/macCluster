"""Cross-platform hardware, GPU, disk, and inference runtime discovery."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import socket
import subprocess
from pathlib import Path

import httpx
import psutil
from maccluster_common.constants import DEFAULT_OLLAMA_URL
from maccluster_common.logging import get_logger
from maccluster_protocol import (
    DiskInfo,
    GPUInfo,
    HardwareInfo,
    LocalModelInfo,
    ModelFormat,
    RuntimeCapability,
    RuntimeName,
)

logger = get_logger(__name__)


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception as exc:
        logger.debug("Discovery command %r failed: %s", cmd[0], exc)
    return None


def _normalize_os() -> tuple[str, str]:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        ver = _run_cmd(["sw_vers", "-productVersion"]) or platform.mac_ver()[0] or platform.release()
        return "macos", ver
    if sys_name == "windows":
        return "windows", platform.version() or platform.release()
    return "linux", platform.release()


def _normalize_arch() -> str:
    machine = platform.machine().lower()
    if machine in {"arm64", "aarch64"}:
        return "arm64"
    if machine in {"amd64", "x86_64", "x64"}:
        return "x86_64"
    return machine or "unknown"


def _detect_cpu_model(os_name: str) -> str:
    if os_name == "macos":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    elif os_name == "windows":
        out = _run_cmd(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ],
            timeout=8.0,
        )
        if out:
            return out.strip()
    elif os_name == "linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_gpus_macos() -> list[GPUInfo]:
    out = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    if not out:
        return []
    try:
        data = json.loads(out)
        items = data.get("SPDisplaysDataType", [])
    except Exception:
        return []
    gpus: list[GPUInfo] = []
    for item in items:
        name = str(item.get("sppci_model") or item.get("_name") or "Unknown GPU")
        vendor_raw = str(item.get("spdisplays_vendor") or "")
        metal_raw = str(
            item.get("spdisplays_mtlgpufamilysupport") or item.get("spdisplays_metal") or ""
        )
        cores = item.get("sppci_cores")
        is_apple = "apple" in name.lower() or "apple" in vendor_raw.lower()
        note_parts: list[str] = []
        if cores:
            note_parts.append(f"{cores} GPU cores")
        if metal_raw:
            note_parts.append(metal_raw.replace("spdisplays_", ""))
        if is_apple:
            note_parts.append("unified memory")
        gpus.append(
            GPUInfo(
                name=name,
                vendor="Apple" if is_apple else (vendor_raw or "unknown"),
                vram_bytes=None,  # Apple Silicon uses unified memory shared with system RAM
                is_integrated=is_apple,
                supports_cuda=False,
                supports_metal=("metal" in metal_raw.lower()) or is_apple,
                supports_rocm=False,
                notes="; ".join(note_parts) or None,
            )
        )
    return gpus


def _detect_nvidia_smi() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    gpus: list[GPUInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            vram_bytes = int(float(parts[1]) * 1024 * 1024)
        except ValueError:
            vram_bytes = None
        gpus.append(
            GPUInfo(
                name=parts[0],
                vendor="NVIDIA",
                vram_bytes=vram_bytes,
                is_integrated=False,
                supports_cuda=True,
                supports_metal=False,
                supports_rocm=False,
                driver_version=parts[2] if len(parts) >= 3 else None,
            )
        )
    return gpus


def _detect_gpus_windows() -> list[GPUInfo]:
    nvidia = _detect_nvidia_smi()
    out = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterCompatibility,AdapterRAM,DriverVersion | "
            "ConvertTo-Json -Compress",
        ],
        timeout=8.0,
    )
    if not out:
        return nvidia
    try:
        parsed = json.loads(out)
        items = parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        return nvidia

    nvidia_names = {g.name.lower() for g in nvidia}
    gpus = list(nvidia)
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "Unknown GPU").strip()
        if name.lower() in nvidia_names:
            continue
        compat = str(item.get("AdapterCompatibility") or "").strip()
        low = f"{name} {compat}".lower()
        vendor = "Intel" if "intel" in low else ("AMD" if "amd" in low or "radeon" in low else ("NVIDIA" if "nvidia" in low else compat or "unknown"))
        is_integrated = vendor == "Intel" or "uhd" in low or "iris" in low or "vega" in low
        raw_ram = item.get("AdapterRAM")
        vram = int(raw_ram) if isinstance(raw_ram, (int, float)) and raw_ram > 0 else None
        # Never claim Intel UHD or unverified GPUs support CUDA or Metal
        gpus.append(
            GPUInfo(
                name=name,
                vendor=vendor,
                vram_bytes=vram,
                is_integrated=is_integrated,
                supports_cuda=False,
                supports_metal=False,
                supports_rocm=False,
                driver_version=str(item.get("DriverVersion") or "") or None,
                notes="CPU-first; no CUDA/Metal runtime detected" if is_integrated else None,
            )
        )
    return gpus


def _detect_gpus_linux() -> list[GPUInfo]:
    nvidia = _detect_nvidia_smi()
    if nvidia:
        return nvidia
    if shutil.which("lspci"):
        out = _run_cmd(["lspci"])
        if out:
            found: list[GPUInfo] = []
            for line in out.splitlines():
                if any(k in line for k in ("VGA compatible controller", "3D controller", "Display controller")):
                    desc = line.split(":", 2)[-1].strip()
                    low = desc.lower()
                    vendor = "Intel" if "intel" in low else ("AMD" if "amd" in low else ("NVIDIA" if "nvidia" in low else "unknown"))
                    found.append(
                        GPUInfo(
                            name=desc,
                            vendor=vendor,
                            is_integrated=vendor == "Intel",
                            supports_cuda=False,
                            supports_metal=False,
                            supports_rocm=False,
                        )
                    )
            return found
    return []


def detect_gpus(os_name: str) -> list[GPUInfo]:
    try:
        if os_name == "macos":
            return _detect_gpus_macos()
        if os_name == "windows":
            return _detect_gpus_windows()
        return _detect_gpus_linux()
    except Exception as exc:
        logger.debug("GPU discovery error: %s", exc)
        return []


def detect_disks(target_path: Path | None = None) -> list[DiskInfo]:
    disks: list[DiskInfo] = []
    seen: set[str] = set()
    seen_totals_free: set[tuple[int, int]] = set()
    probe_mounts = [str(target_path.resolve())] if target_path else []
    macos_helper_prefixes = (
        "/System/",
        "/dev",
        "/proc",
        "/sys",
        "/run",
        "/Volumes/Recovery",
        "/Volumes/Preboot",
        "/Volumes/VM",
        "/Volumes/Update",
    )
    try:
        for part in psutil.disk_partitions(all=False):
            if os.name == "posix" and part.mountpoint.startswith(macos_helper_prefixes):
                continue
            if "cdrom" in part.opts.lower():
                continue
            if part.mountpoint in seen:
                continue
            try:
                usage = psutil.disk_usage(part.mountpoint)
            except (PermissionError, OSError):
                continue
            # Deduplicate APFS container siblings sharing identical total/free capacity
            container_sig = (int(usage.total), int(usage.free))
            if os.name == "posix" and container_sig in seen_totals_free:
                continue
            seen.add(part.mountpoint)
            seen_totals_free.add(container_sig)
            disks.append(
                DiskInfo(
                    mount_point=part.mountpoint,
                    total_bytes=int(usage.total),
                    available_bytes=int(usage.free),
                    used_bytes=int(usage.used),
                )
            )
    except Exception as exc:
        logger.debug("Disk partition enumeration failed: %s", exc)

    if not disks:
        fallback = probe_mounts[0] if probe_mounts else str(Path.home())
        try:
            usage = psutil.disk_usage(fallback)
            disks.append(
                DiskInfo(
                    mount_point=fallback,
                    total_bytes=int(usage.total),
                    available_bytes=int(usage.free),
                    used_bytes=int(usage.used),
                )
            )
        except OSError:
            pass
    return disks


def probe_ollama(ollama_url: str = DEFAULT_OLLAMA_URL) -> tuple[RuntimeCapability, list[LocalModelInfo]]:
    url = ollama_url.rstrip("/")
    try:
        with httpx.Client(timeout=2.5) as client:
            ver_resp = client.get(f"{url}/api/version")
            version = ver_resp.json().get("version") if ver_resp.status_code == 200 else None
            tags_resp = client.get(f"{url}/api/tags")
            tags_resp.raise_for_status()
            raw_models = tags_resp.json().get("models", [])
        models: list[LocalModelInfo] = []
        for item in raw_models:
            details = item.get("details") or {}
            models.append(
                LocalModelInfo(
                    name=str(item.get("name", "")),
                    runtime="ollama",
                    digest=item.get("digest"),
                    size_bytes=int(item.get("size") or 0),
                    model_format=details.get("format"),
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                    quantization=details.get("quantization_level"),
                    context_length=details.get("context_length"),
                    capabilities=list(item.get("capabilities") or []),
                )
            )
        return (
            RuntimeCapability(
                name=RuntimeName.OLLAMA,
                available=True,
                version=version,
                endpoint=url,
                supported_formats=[ModelFormat.GGUF],
                notes=f"{len(models)} local model(s) detected",
            ),
            models,
        )
    except Exception:
        return (
            RuntimeCapability(
                name=RuntimeName.OLLAMA,
                available=False,
                endpoint=url,
                supported_formats=[ModelFormat.GGUF],
                notes="Ollama not reachable locally",
            ),
            [],
        )


def detect_runtimes(
    os_name: str,
    cpu_arch: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> tuple[list[RuntimeCapability], list[LocalModelInfo]]:
    runtimes: list[RuntimeCapability] = [
        RuntimeCapability(
            name=RuntimeName.CPU,
            available=True,
            version=platform.python_version(),
            notes="Cross-platform Python worker execution runtime",
        )
    ]
    ollama_cap, local_models = probe_ollama(ollama_url)
    runtimes.append(ollama_cap)

    # MLX is Apple Silicon only — NEVER report on Windows/x86_64
    if os_name == "macos" and cpu_arch == "arm64":
        mlx_avail = importlib.util.find_spec("mlx") is not None
        runtimes.append(
            RuntimeCapability(
                name=RuntimeName.MLX,
                available=mlx_avail,
                supported_formats=[ModelFormat.MLX],
                notes="Apple Silicon only" if mlx_avail else "Not installed (optional)",
            )
        )

    ort_avail = importlib.util.find_spec("onnxruntime") is not None
    runtimes.append(
        RuntimeCapability(
            name=RuntimeName.ONNX_RUNTIME,
            available=ort_avail,
            supported_formats=[ModelFormat.ONNX],
            notes="Installed" if ort_avail else "Not installed (optional)",
        )
    )

    llama_bin = shutil.which("llama-server") or shutil.which("llama-cli")
    runtimes.append(
        RuntimeCapability(
            name=RuntimeName.LLAMA_CPP,
            available=llama_bin is not None,
            supported_formats=[ModelFormat.GGUF],
            notes=llama_bin or "Not installed (optional)",
        )
    )
    return runtimes, local_models


def discover_hardware(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    data_dir: Path | None = None,
) -> tuple[HardwareInfo, list[LocalModelInfo]]:
    os_name, os_version = _normalize_os()
    cpu_arch = _normalize_arch()
    vm = psutil.virtual_memory()
    runtimes, local_models = detect_runtimes(os_name, cpu_arch, ollama_url=ollama_url)
    hw = HardwareInfo(
        hostname=socket.gethostname(),
        os_name=os_name,
        os_version=os_version,
        cpu_model=_detect_cpu_model(os_name),
        cpu_arch=cpu_arch,
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True) or 1,
        total_ram_bytes=int(vm.total),
        available_ram_bytes=int(vm.available),
        gpus=detect_gpus(os_name),
        disks=detect_disks(data_dir),
        runtimes=runtimes,
    )
    return hw, local_models
