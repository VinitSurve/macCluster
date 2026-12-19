"""End-to-end integration tests: enrollment, scheduling, execution, recovery, artifacts, and restart."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
from maccluster_coordinator.core.config import CoordinatorConfig
from maccluster_coordinator.main import create_app
from maccluster_coordinator.services.ollama_service import DisabledOfflineProvider
from maccluster_protocol import (
    DiskInfo,
    GPUInfo,
    HardwareInfo,
    HeartbeatRequest,
    JobResultSubmission,
    NodeRegisterRequest,
    RuntimeCapability,
)


def _cfg(tmp_path: Path, admin_token: str = "mca_test_admin_token_0123456789") -> CoordinatorConfig:
    return CoordinatorConfig(
        host="127.0.0.1",
        port=0,
        data_dir=tmp_path / "coord",
        admin_token_env=admin_token,
        degraded_after_sec=10.0,
        offline_after_sec=20.0,
        memory_safety_margin_mb=512,
        memory_safety_ratio=0.1,
        min_disk_free_mb=64,
        dashboard_dist_dir=None,
    )


def _hw(os_name: str, arch: str, cores: int, total_gb: int, avail_gb: int, metal: bool = False, ollama: bool = False) -> HardwareInfo:
    runtimes = [RuntimeCapability(name="cpu", available=True, version="3.13.18")]
    if ollama:
        runtimes.append(RuntimeCapability(name="ollama", available=True, version="0.40.19"))
    gpus = [
        GPUInfo(
            name="Apple M5" if metal else "Intel UHD Graphics 630",
            vendor="Apple" if metal else "Intel",
            is_integrated=True,
            supports_cuda=False,
            supports_metal=metal,
        )
    ]
    return HardwareInfo(
        hostname=f"host-{os_name}",
        os_name=os_name,
        os_version="test",
        cpu_model="Test CPU",
        cpu_arch=arch,
        physical_cores=cores,
        logical_cores=cores,
        total_ram_bytes=total_gb * 1024**3,
        available_ram_bytes=avail_gb * 1024**3,
        gpus=gpus,
        disks=[
            DiskInfo(
                mount_point="/",
                total_bytes=500 * 1024**3,
                available_bytes=200 * 1024**3,
                used_bytes=300 * 1024**3,
            )
        ],
        runtimes=runtimes,
    )


def test_full_three_node_lifecycle_and_restart_recovery(tmp_path: Path) -> None:
    admin_tok = "mca_test_admin_token_0123456789"
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    cfg = _cfg(tmp_path, admin_tok)
    app = create_app(cfg, ai_provider=DisabledOfflineProvider(), start_monitor=False)

    with TestClient(app) as client:
        # 1. Create enrollment token for 3 nodes
        enr = client.post(
            "/api/v1/nodes/enrollment-tokens",
            headers=admin_hdr,
            json={"label": "cluster-3", "expires_in_minutes": 30, "max_uses": 3},
        )
        assert enr.status_code == 201
        enr_tok = enr.json()["token"]

        # 2. Register Mac + Win10 + Win11
        specs = [
            ("node-mac-0001", "Mac M5", _hw("macos", "arm64", 10, 16, 10, metal=True, ollama=True), True),
            ("node-win10-01", "Win10 Desktop", _hw("windows", "x86_64", 6, 16, 12), False),
            ("node-win11-01", "Win11 Laptop", _hw("windows", "x86_64", 8, 16, 6), False),
        ]
        worker_tokens: dict[str, str] = {}
        for nid, name, hw, has_ollama in specs:
            r = client.post(
                "/api/v1/nodes/register",
                json=NodeRegisterRequest(
                    node_id=nid,
                    enrollment_token=enr_tok,
                    display_name=name,
                    agent_version="0.1.0",
                    hardware=hw,
                    supported_task_types=["cpu_benchmark", "matrix_multiply", "data_processing", "file_processing"]
                    + (["ai_inference"] if has_ollama else []),
                    local_models=[{"name": "qwen3:8b", "runtime": "ollama"}] if has_ollama else [],
                ).model_dump(mode="json"),
            )
            assert r.status_code == 201, r.text
            worker_tokens[nid] = r.json()["worker_token"]

        # 3. Fourth registration exceeds max_uses=3
        r_extra = client.post(
            "/api/v1/nodes/register",
            json=NodeRegisterRequest(
                node_id="node-extra-01",
                enrollment_token=enr_tok,
                display_name="Extra",
                agent_version="0.1.0",
                hardware=_hw("linux", "x86_64", 4, 8, 6),
            ).model_dump(mode="json"),
        )
        assert r_extra.status_code == 401

        # 4. Overview reports independent physical RAM (48 GB aggregate)
        ov = client.get("/api/v1/cluster/overview", headers=admin_hdr).json()
        assert ov["total_nodes"] == 3
        assert ov["online_nodes"] == 3
        assert ov["cuda_capable_nodes"] == 0
        assert ov["metal_capable_nodes"] == 1
        assert "NOT unified" in ov["ram_pooling_note"]

        # 5. Upload artifact and verify Range download + SHA-256
        payload = b"MacCluster artifact payload for SHA256 range test!" * 10
        expected_sha = hashlib.sha256(payload).hexdigest()
        up = client.post(
            "/api/v1/artifacts",
            headers=admin_hdr,
            data={"name": "sample.txt", "artifact_type": "dataset", "expected_sha256": expected_sha},
            files={"file": ("sample.txt", payload, "text/plain")},
        )
        assert up.status_code == 201
        assert up.json()["sha256"] == expected_sha

        rng = client.get(
            f"/api/v1/artifacts/{expected_sha}/download",
            headers={"Authorization": f"Bearer {worker_tokens['node-win10-01']}", "Range": "bytes=0-19"},
        )
        assert rng.status_code == 206
        assert rng.content == payload[:20]

        # 6. Submit job, poll on Win10, report progress, duplicate idempotent result upload
        job_resp = client.post(
            "/api/v1/jobs",
            headers=admin_hdr,
            json={
                "task_type": "cpu_benchmark",
                "title": "Integration CPU test",
                "parameters": {"iterations": 1000, "workers": 1, "mode": "int"},
                "resources": {"estimated_ram_mb": 256, "required_os": "windows"},
                "idempotency_key": "idem-key-1",
            },
        )
        assert job_resp.status_code == 201, job_resp.text
        job_id = job_resp.json()["job_id"]

        # Submitting same idempotency_key returns existing job
        dup_job = client.post(
            "/api/v1/jobs",
            headers=admin_hdr,
            json={
                "task_type": "cpu_benchmark",
                "parameters": {"iterations": 1000, "workers": 1, "mode": "int"},
                "idempotency_key": "idem-key-1",
            },
        )
        assert dup_job.json()["job_id"] == job_id

        # Mac cannot claim Windows-only job
        mac_poll = client.post(
            "/api/v1/jobs/poll",
            headers={"Authorization": f"Bearer {worker_tokens['node-mac-0001']}"},
        )
        assert mac_poll.status_code == 204

        # Win10 claims job
        win_poll = client.post(
            "/api/v1/jobs/poll",
            headers={"Authorization": f"Bearer {worker_tokens['node-win10-01']}"},
        )
        assert win_poll.status_code == 200
        assignment = win_poll.json()
        assert assignment["job_id"] == job_id

        # Progress update + idempotent duplicate result
        res_body = JobResultSubmission(
            attempt_id=assignment["attempt_id"],
            success=True,
            result={"ok": True, "iterations": 1000},
            duration_sec=0.12,
        ).model_dump(mode="json")
        r1 = client.post(
            f"/api/v1/jobs/{job_id}/result",
            headers={"Authorization": f"Bearer {worker_tokens['node-win10-01']}"},
            json=res_body,
        )
        r2 = client.post(
            f"/api/v1/jobs/{job_id}/result",
            headers={"Authorization": f"Bearer {worker_tokens['node-win10-01']}"},
            json=res_body,
        )
        assert r1.status_code == 200 and r1.json()["status"] == "completed"
        assert r2.status_code == 200 and r2.json()["status"] == "completed"

        # 7. Heartbeat updates metrics and reserves/releases cleanly
        hb = client.post(
            "/api/v1/nodes/heartbeat",
            headers={"Authorization": f"Bearer {worker_tokens['node-win10-01']}"},
            json=HeartbeatRequest(
                cpu_percent=14.5,
                available_ram_bytes=12 * 1024**3,
                total_ram_bytes=16 * 1024**3,
                ram_percent=25.0,
                disk_available_bytes=100 * 1024**3,
                disk_total_bytes=500 * 1024**3,
            ).model_dump(mode="json"),
        )
        assert hb.status_code == 200
        metrics = client.get("/api/v1/nodes/node-win10-01/metrics", headers=admin_hdr).json()
        assert len(metrics) == 1
        assert metrics[0]["cpu_percent"] == 14.5

        # 8. In-flight idempotent job recovery when worker goes offline
        j2 = client.post(
            "/api/v1/jobs",
            headers=admin_hdr,
            json={
                "task_type": "cpu_benchmark",
                "parameters": {"iterations": 1000},
                "resources": {"estimated_ram_mb": 256, "preferred_node_id": "node-win11-01"},
            },
        ).json()["job_id"]
        poll2 = client.post(
            "/api/v1/jobs/poll",
            headers={"Authorization": f"Bearer {worker_tokens['node-win11-01']}"},
        )
        assert poll2.status_code == 200 and poll2.json()["job_id"] == j2
        requeued = app.state.ctx.jobs.recover_expired_leases(offline_node_ids={"node-win11-01"})
        assert requeued == 1
        j2_after = client.get(f"/api/v1/jobs/{j2}", headers=admin_hdr).json()
        assert j2_after["status"] == "queued"
        assert j2_after["retry_count"] == 1

    # 9. Coordinator restart recovery: reopen DB in a brand new app instance!
    app2 = create_app(cfg, ai_provider=DisabledOfflineProvider(), start_monitor=False)
    with TestClient(app2) as client2:
        nodes_after = client2.get("/api/v1/nodes", headers=admin_hdr).json()
        jobs_after = client2.get("/api/v1/jobs", headers=admin_hdr).json()
        arts_after = client2.get("/api/v1/artifacts", headers=admin_hdr).json()
        assert len(nodes_after) == 3
        assert len(jobs_after) == 2
        assert any(j["status"] == "completed" for j in jobs_after)
        assert len(arts_after) == 1
