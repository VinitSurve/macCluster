"""Cross-platform hardware discovery schema and Windows parser tests."""

from __future__ import annotations

import json
import platform
from unittest.mock import patch

from maccluster_worker.discovery.hardware import (
    _detect_gpus_windows,
    detect_runtimes,
    discover_hardware,
)


def test_real_host_discovery_is_honest_and_deduplicated() -> None:
    hw, _models = discover_hardware()
    assert hw.logical_cores >= 1
    assert hw.total_ram_bytes > 0
    assert hw.available_ram_bytes <= hw.total_ram_bytes
    if platform.system() == "Darwin":
        assert hw.os_name == "macos"
        assert all("/Volumes/Recovery" not in d.mount_point for d in hw.disks)
        if hw.cpu_arch == "arm64":
            if hw.gpus:
                assert any(g.supports_metal for g in hw.gpus)
            assert all(not g.supports_cuda for g in hw.gpus)


def test_windows_intel_uhd_never_claims_cuda() -> None:
    fake_json = json.dumps(
        {
            "Name": "Intel(R) UHD Graphics 630",
            "AdapterCompatibility": "Intel Corporation",
            "AdapterRAM": 1073741824,
            "DriverVersion": "31.0.101.2125",
        }
    )
    with (
        patch("maccluster_worker.discovery.hardware._detect_nvidia_smi", return_value=[]),
        patch("maccluster_worker.discovery.hardware._run_cmd", return_value=fake_json),
    ):
        gpus = _detect_gpus_windows()
    assert len(gpus) == 1
    assert gpus[0].vendor == "Intel"
    assert gpus[0].is_integrated is True
    assert gpus[0].supports_cuda is False
    assert gpus[0].supports_metal is False


def test_windows_never_reports_mlx_runtime() -> None:
    runtimes, _ = detect_runtimes("windows", "x86_64", ollama_url="http://127.0.0.1:19999")
    names = {r.name for r in runtimes}
    assert "mlx" not in names
    assert "cpu" in names
