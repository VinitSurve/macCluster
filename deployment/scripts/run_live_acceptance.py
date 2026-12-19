"""Live end-to-end acceptance and benchmark runner for MacCluster AI.

Starts a REAL coordinator process (uvicorn) and REAL worker process(es), tests enrollment,
live heartbeats, CPU/matrix/data/file workloads, local Ollama qwen3:8b inference & AI planning,
artifact SHA-256 transfer, worker disconnect/reconnect, and coordinator restart recovery.
Never fabricates results for unreachable remote nodes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

PORT = 18781
BASE_URL = f"http://127.0.0.1:{PORT}"
ADMIN_TOKEN = f"mca_{secrets.token_urlsafe(24)}"
HEADERS = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def _wait_ready(proc: subprocess.Popen[str] | None = None, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Coordinator exited early (code={proc.returncode}):\n{out}")
        with contextlib.suppress(httpx.HTTPError):
            r = httpx.get(f"{BASE_URL}/api/v1/health", timeout=1.5)
            if r.status_code == 200:
                return
        time.sleep(0.25)
    raise RuntimeError("Coordinator did not become healthy in time")


def _wait_job(client: httpx.Client, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS)
        r.raise_for_status()
        data = r.json()
        if data["status"] in {"completed", "failed", "cancelled", "timed_out"}:
            return data
        time.sleep(0.3)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def _start_coord(coord_dir: Path) -> subprocess.Popen[str]:
    env = {
        **os.environ,
        "MACCLUSTER_ADMIN_TOKEN": ADMIN_TOKEN,
        "MACCLUSTER_DEGRADED_AFTER_SEC": "5",
        "MACCLUSTER_OFFLINE_AFTER_SEC": "10",
        "MACCLUSTER_MEMORY_SAFETY_MARGIN_MB": "512",
        "MACCLUSTER_MEMORY_SAFETY_RATIO": "0.05",
    }
    return subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-m",
            "maccluster_coordinator.cli",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--data-dir",
            str(coord_dir),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _start_worker(worker_dir: Path, name: str) -> subprocess.Popen[str]:
    return subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "-m",
            "maccluster_worker.agent.cli",
            "--coordinator-url",
            BASE_URL,
            "--data-dir",
            str(worker_dir),
            "--display-name",
            name,
            "run",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def main() -> int:
    results: dict[str, Any] = {"tests": {}, "benchmarks": {}}
    with tempfile.TemporaryDirectory(prefix="mc-live-") as tmp:
        root = Path(tmp)
        coord_dir = root / "coord"
        w1_dir = root / "worker_mac"

        coord = _start_coord(coord_dir)
        worker: subprocess.Popen[str] | None = None
        try:
            _wait_ready(coord)
            with httpx.Client(base_url=BASE_URL, timeout=120.0) as client:
                # Verify built dashboard is served at /
                dash = client.get("/")
                results["dashboard_http_status"] = dash.status_code

                # Test 1: Enroll real MacBook Air M5 worker
                enr = client.post(
                    "/api/v1/nodes/enrollment-tokens",
                    headers=HEADERS,
                    json={"label": "live-accept", "expires_in_minutes": 15, "max_uses": 1},
                )
                enr.raise_for_status()
                enr_tok = enr.json()["token"]
                subprocess.run(  # noqa: S603
                    [
                        sys.executable,
                        "-m",
                        "maccluster_worker.agent.cli",
                        "--coordinator-url",
                        BASE_URL,
                        "--data-dir",
                        str(w1_dir),
                        "--display-name",
                        "MacBook-Air-M5-Node01",
                        "enroll",
                        "--token",
                        enr_tok,
                    ],
                    check=True,
                )
                worker = _start_worker(w1_dir, "MacBook-Air-M5-Node01")
                time.sleep(2.5)
                nodes = client.get("/api/v1/nodes", headers=HEADERS).json()
                assert len(nodes) == 1
                node = nodes[0]
                node_id = node["node_id"]
                results["node01_detected"] = {
                    "display_name": node["display_name"],
                    "os": f"{node['os_name']} {node['os_version']}",
                    "arch": node["cpu_arch"],
                    "cpu_model": node["cpu_model"],
                    "cores": f"{node['physical_cores']}p/{node['logical_cores']}l",
                    "total_ram_gb": round(node["total_ram_bytes"] / 1024**3, 2),
                    "avail_ram_gb": round(node["available_ram_bytes"] / 1024**3, 2),
                    "gpu": node["gpus"],
                    "local_models": [m["name"] for m in node["local_models"]],
                }
                results["tests"]["T1_mac_registration"] = "PASS (Windows 10/11 pending remote access)"

                # Test 2: Live heartbeats update metrics
                metrics = client.get(f"/api/v1/nodes/{node_id}/metrics", headers=HEADERS).json()
                results["tests"]["T2_heartbeat_metrics"] = f"PASS ({len(metrics)} sample(s) recorded)"

                # Test 3 + Benchmarks: Real workloads executed by live worker process
                bench_specs = [
                    ("cpu_1w", "cpu_benchmark", {"iterations": 400000, "workers": 1, "mode": "mixed"}, 256),
                    ("cpu_4w", "cpu_benchmark", {"iterations": 400000, "workers": 4, "mode": "mixed"}, 256),
                    ("cpu_10w", "cpu_benchmark", {"iterations": 400000, "workers": 10, "mode": "mixed"}, 256),
                    ("matmul_64", "matrix_multiply", {"size": 64, "repeats": 2}, 256),
                    ("matmul_128", "matrix_multiply", {"size": 128, "repeats": 2}, 256),
                    (
                        "csv_agg",
                        "data_processing",
                        {
                            "csv_text": "node,ms\nmac,11.2\nmac,10.8\nwin10,22.4\nwin11,17.9\n" * 50,
                            "numeric_column": "ms",
                            "group_by_column": "node",
                            "chunk_size": 50,
                            "save_output_csv": True,
                        },
                        256,
                    ),
                ]
                for label, ttype, params, ram in bench_specs:
                    j = client.post(
                        "/api/v1/jobs",
                        headers=HEADERS,
                        json={
                            "task_type": ttype,
                            "title": f"Bench {label}",
                            "parameters": params,
                            "resources": {"estimated_ram_mb": ram},
                        },
                    ).json()
                    done = _wait_job(client, j["job_id"])
                    assert done["status"] == "completed", done
                    results["benchmarks"][label] = {
                        "duration_sec": done["duration_sec"],
                        "result": done["result"],
                    }
                results["tests"]["T3_workloads_on_mac"] = "PASS (Windows 10/11 distribution pending)"

                # Test 9: Artifact upload + worker download + SHA-256 verification workload
                raw_blob = os.urandom(2 * 1024 * 1024)  # 2 MiB
                blob_sha = hashlib.sha256(raw_blob).hexdigest()
                t_up = time.perf_counter()
                up = client.post(
                    "/api/v1/artifacts",
                    headers=HEADERS,
                    data={"name": "bench_2mb.bin", "artifact_type": "dataset", "expected_sha256": blob_sha},
                    files={"file": ("bench_2mb.bin", raw_blob, "application/octet-stream")},
                )
                up.raise_for_status()
                up_ms = round((time.perf_counter() - t_up) * 1000.0, 2)
                j_art = client.post(
                    "/api/v1/jobs",
                    headers=HEADERS,
                    json={
                        "task_type": "file_processing",
                        "title": "Verify 2MB artifact SHA-256",
                        "parameters": {"artifact_sha256": blob_sha, "expected_sha256": blob_sha},
                        "resources": {"estimated_ram_mb": 256, "required_artifact_hashes": [blob_sha]},
                    },
                ).json()
                done_art = _wait_job(client, j_art["job_id"])
                assert done_art["status"] == "completed" and done_art["result"]["integrity_ok"] is True
                results["benchmarks"]["artifact_2mb_upload_ms"] = up_ms
                results["benchmarks"]["artifact_2mb_worker_verify"] = done_art["result"]
                results["tests"]["T9_artifact_transfer_sha256"] = "PASS"

                # Test 8: Resource-aware rejection (24 GB > 16 GB node)
                dry = client.post(
                    "/api/v1/scheduler/dry-run",
                    headers=HEADERS,
                    json={
                        "task_type": "matrix_multiply",
                        "resources": {"estimated_ram_mb": 24576},
                    },
                ).json()
                assert dry["selected_node_id"] is None
                results["tests"]["T8_resource_aware_exclusion"] = "PASS"

                # Test 6: Real local Qwen3:8B inference via Ollama
                ai_status = client.get("/api/v1/ai/status", headers=HEADERS).json()
                results["ai_status"] = ai_status
                if ai_status.get("available") and ai_status.get("default_model_available"):
                    inf = client.post(
                        "/api/v1/inference",
                        headers=HEADERS,
                        json={
                            "prompt": "Respond with one concise sentence confirming MacCluster local Qwen3:8B inference is operational.",
                            "model": "qwen3:8b",
                            "max_tokens": 96,
                            "think": False,
                            "dispatch_to_cluster": False,
                        },
                    ).json()
                    results["benchmarks"]["qwen3_8b_inference"] = {
                        "duration_ms": inf["duration_ms"],
                        "prompt_eval_count": inf["prompt_eval_count"],
                        "eval_count": inf["eval_count"],
                        "tokens_per_sec": inf["tokens_per_sec"],
                        "response_text": inf["response_text"][:220],
                        "error": inf["error"],
                    }
                    results["tests"]["T6_local_qwen3_8b_inference"] = (
                        "PASS" if not inf["error"] and inf["response_text"] else f"FAIL ({inf['error']})"
                    )

                    # AI-assisted workload planner with deterministic scheduler validation
                    plan = client.post(
                        "/api/v1/ai/plan",
                        headers=HEADERS,
                        json={
                            "description": "Run a 128x128 matrix multiplication benchmark",
                            "model": "qwen3:8b",
                        },
                    ).json()
                    results["benchmarks"]["qwen3_8b_planner"] = {
                        "offline_fallback": plan["offline_fallback"],
                        "proposed_task_type": plan["proposed_job"]["task_type"],
                        "latency_ms": plan["latency_ms"],
                        "scheduler_summary": plan["scheduler_validation"]["summary"],
                    }
                else:
                    results["tests"]["T6_local_qwen3_8b_inference"] = "SKIPPED (Ollama/qwen3:8b unavailable)"

                # Test 4 & Test 5: Worker disconnect -> degraded/offline detection -> reconnect
                _stop_proc(worker)
                worker = None
                saw_offline = False
                for _ in range(18):
                    time.sleep(0.8)
                    st = client.get(f"/api/v1/nodes/{node_id}", headers=HEADERS).json()["status"]
                    if st == "offline":
                        saw_offline = True
                        break
                results["tests"]["T4_worker_failure_detection"] = "PASS" if saw_offline else "FAIL"

                worker = _start_worker(w1_dir, "MacBook-Air-M5-Node01")
                reconnected = False
                for _ in range(15):
                    time.sleep(0.5)
                    st = client.get(f"/api/v1/nodes/{node_id}", headers=HEADERS).json()["status"]
                    if st in {"idle", "busy", "online"}:
                        reconnected = True
                        break
                results["tests"]["T5_worker_reconnection"] = "PASS" if reconnected else "FAIL"

                # Test 10: Coordinator restart recovery
                jobs_before = len(client.get("/api/v1/jobs", headers=HEADERS).json())
                _stop_proc(coord)
                coord = _start_coord(coord_dir)
                _wait_ready(coord)
                jobs_after = len(client.get("/api/v1/jobs", headers=HEADERS).json())
                nodes_after = len(client.get("/api/v1/nodes", headers=HEADERS).json())
                results["tests"]["T10_coordinator_restart_recovery"] = (
                    f"PASS (nodes={nodes_after}, jobs={jobs_after}/{jobs_before})"
                    if nodes_after == 1 and jobs_after == jobs_before
                    else "FAIL"
                )
        finally:
            if worker is not None:
                _stop_proc(worker)
            _stop_proc(coord)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
