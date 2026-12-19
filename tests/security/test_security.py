"""Security regression tests: auth, RBAC scopes, revocation, redaction, limits, headers."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from maccluster_common.security import redact_secrets
from maccluster_coordinator.core.config import CoordinatorConfig
from maccluster_coordinator.main import create_app
from maccluster_coordinator.services.ollama_service import DisabledOfflineProvider
from maccluster_protocol import HardwareInfo, NodeRegisterRequest


def test_secret_redaction_filter() -> None:
    sample = "Authorization: Bearer abcdefghijklmnopqrstuvwx token=supersecret mca_1234567890abcdef"
    redacted = redact_secrets(sample)
    assert "abcdefghijklmnopqrstuvwx" not in redacted
    assert "supersecret" not in redacted
    assert "1234567890abcdef" not in redacted
    assert "[REDACTED]" in redacted


def test_rbac_revocation_headers_and_body_limits(tmp_path: Path) -> None:
    admin_tok = "mca_sec_admin_token_9876543210abcdef"
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    cfg = CoordinatorConfig(
        host="127.0.0.1",
        port=0,
        data_dir=tmp_path / "sec",
        admin_token_env=admin_tok,
        max_json_body_bytes=4096,
        rate_limit_per_min=20,
        dashboard_dist_dir=None,
    )
    app = create_app(cfg, ai_provider=DisabledOfflineProvider(), start_monitor=False)

    with TestClient(app) as client:
        # Unauthenticated rejected
        r0 = client.get("/api/v1/cluster/overview")
        assert r0.status_code == 401
        assert r0.headers["x-content-type-options"] == "nosniff"
        assert r0.headers["x-frame-options"] == "DENY"

        # Enroll worker
        enr_tok = client.post(
            "/api/v1/nodes/enrollment-tokens",
            headers=admin_hdr,
            json={"label": "sec-test", "expires_in_minutes": 10, "max_uses": 1},
        ).json()["token"]
        reg = client.post(
            "/api/v1/nodes/register",
            json=NodeRegisterRequest(
                node_id="node-sec-0001",
                enrollment_token=enr_tok,
                display_name="SecWorker",
                agent_version="0.1.0",
                hardware=HardwareInfo(
                    hostname="sec",
                    os_name="windows",
                    os_version="10",
                    cpu_model="i5-8400",
                    cpu_arch="x86_64",
                    logical_cores=6,
                    total_ram_bytes=16 * 1024**3,
                    available_ram_bytes=12 * 1024**3,
                ),
            ).model_dump(mode="json"),
        )
        assert reg.status_code == 201
        worker_hdr = {"Authorization": f"Bearer {reg.json()['worker_token']}"}

        # Worker cannot invoke admin endpoints
        assert client.get("/api/v1/nodes", headers=worker_hdr).status_code == 403
        assert client.post("/api/v1/jobs", headers=worker_hdr, json={"task_type": "cpu_benchmark"}).status_code == 403

        # Revoke worker -> immediately loses access
        assert client.post("/api/v1/nodes/node-sec-0001/revoke", headers=admin_hdr).status_code == 200
        assert client.post("/api/v1/jobs/poll", headers=worker_hdr).status_code == 401

        # Reject oversized JSON payload
        big_payload = '{"task_type":"file_processing","parameters":{"inline_text":"' + ("x" * 5000) + '"}}'
        r_big = client.post(
            "/api/v1/jobs",
            headers={**admin_hdr, "Content-Type": "application/json"},
            content=big_payload,
        )
        assert r_big.status_code == 413

        # Reject disallowed arbitrary command workload
        r_bad = client.post(
            "/api/v1/jobs",
            headers=admin_hdr,
            json={"task_type": "exec_shell", "parameters": {"cmd": "id"}},
        )
        assert r_bad.status_code == 400
