"""Unit tests for the deterministic resource-aware scheduler."""

from __future__ import annotations

from maccluster_coordinator.scheduler.engine import (
    MIB,
    CandidateNode,
    SchedulerPolicy,
    evaluate_placement,
)
from maccluster_protocol import JobResourceRequirements, NodeStatus


def _three_node_cluster() -> list[CandidateNode]:
    return [
        CandidateNode(
            node_id="node-mac-m5",
            display_name="MacBook Air M5",
            os_name="macos",
            cpu_arch="arm64",
            logical_cores=10,
            total_ram_bytes=16 * 1024 * MIB,
            available_ram_bytes=11 * 1024 * MIB,
            reserved_ram_bytes=0,
            cpu_percent=12.0,
            disk_available_bytes=180 * 1024 * MIB,
            has_gpu=True,
            supports_cuda=False,
            supports_metal=True,
            runtimes_available=frozenset({"cpu", "ollama"}),
            supported_task_types=frozenset(
                {"cpu_benchmark", "matrix_multiply", "data_processing", "file_processing", "ai_inference"}
            ),
            local_model_names=frozenset({"qwen3:8b", "qwen3:4b"}),
            cached_artifact_hashes=frozenset({"a" * 64}),
            status=NodeStatus.IDLE,
            scheduling_enabled=True,
            revoked=False,
            active_job_count=0,
            max_concurrent_jobs=2,
        ),
        CandidateNode(
            node_id="node-win10-i5",
            display_name="Win10 Desktop i5-8400",
            os_name="windows",
            cpu_arch="x86_64",
            logical_cores=6,
            total_ram_bytes=16 * 1024 * MIB,
            available_ram_bytes=12 * 1024 * MIB,
            reserved_ram_bytes=0,
            cpu_percent=8.0,
            disk_available_bytes=100 * 1024 * MIB,
            has_gpu=True,
            supports_cuda=False,  # Intel UHD Graphics 630 — NO CUDA
            supports_metal=False,
            runtimes_available=frozenset({"cpu"}),
            supported_task_types=frozenset(
                {"cpu_benchmark", "matrix_multiply", "data_processing", "file_processing"}
            ),
            local_model_names=frozenset(),
            cached_artifact_hashes=frozenset(),
            status=NodeStatus.IDLE,
            scheduling_enabled=True,
            revoked=False,
            active_job_count=0,
            max_concurrent_jobs=2,
        ),
        CandidateNode(
            node_id="node-win11-lap",
            display_name="Win11 Laptop",
            os_name="windows",
            cpu_arch="x86_64",
            logical_cores=8,
            total_ram_bytes=16 * 1024 * MIB,
            available_ram_bytes=5 * 1024 * MIB,
            reserved_ram_bytes=0,
            cpu_percent=45.0,
            disk_available_bytes=60 * 1024 * MIB,
            has_gpu=True,
            supports_cuda=False,
            supports_metal=False,
            runtimes_available=frozenset({"cpu"}),
            supported_task_types=frozenset(
                {"cpu_benchmark", "matrix_multiply", "data_processing", "file_processing"}
            ),
            local_model_names=frozenset(),
            cached_artifact_hashes=frozenset({"a" * 64}),
            status=NodeStatus.IDLE,
            scheduling_enabled=True,
            revoked=False,
            active_job_count=0,
            max_concurrent_jobs=2,
        ),
    ]


def test_never_pools_ram_across_three_16gb_nodes() -> None:
    nodes = _three_node_cluster()
    # 24 GB job must be REJECTED even though aggregate RAM is 48 GB!
    expl = evaluate_placement(
        "matrix_multiply",
        JobResourceRequirements(estimated_ram_mb=24576),
        nodes,
        SchedulerPolicy(),
    )
    assert expl.selected_node_id is None
    assert all(not c.eligible for c in expl.candidates)
    assert all("Insufficient safe RAM" in " ".join(c.rejection_reasons) for c in expl.candidates)


def test_memory_safety_margin_excludes_low_ram_laptop() -> None:
    nodes = _three_node_cluster()
    # Laptop has 5120 MB avail, safety margin max(2048, 15% of 16384 = 2457) -> ~2662 MB safe free
    expl = evaluate_placement(
        "matrix_multiply",
        JobResourceRequirements(estimated_ram_mb=4096),
        nodes,
        SchedulerPolicy(memory_safety_margin_mb=2048, memory_safety_ratio=0.15),
    )
    lap = next(c for c in expl.candidates if c.node_id == "node-win11-lap")
    assert not lap.eligible
    assert expl.selected_node_id in {"node-mac-m5", "node-win10-i5"}


def test_reservation_prevents_double_booking_ram() -> None:
    nodes = _three_node_cluster()
    # Reserve 7 GB on Mac M5 leaving only ~1.6 GB safe free after 2.4 GB margin
    mac_reserved = CandidateNode(
        **{**nodes[0].__dict__, "reserved_ram_bytes": 7 * 1024 * MIB, "active_job_count": 1}
    )
    expl = evaluate_placement(
        "matrix_multiply",
        JobResourceRequirements(estimated_ram_mb=3072),
        [mac_reserved, nodes[1], nodes[2]],
        SchedulerPolicy(),
    )
    mac_detail = next(c for c in expl.candidates if c.node_id == "node-mac-m5")
    assert not mac_detail.eligible
    assert expl.selected_node_id == "node-win10-i5"


def test_cuda_rejected_on_intel_uhd_and_apple_metal() -> None:
    expl = evaluate_placement(
        "matrix_multiply",
        JobResourceRequirements(estimated_ram_mb=512, requires_cuda=True),
        _three_node_cluster(),
        SchedulerPolicy(),
    )
    assert expl.selected_node_id is None
    assert all("CUDA" in " ".join(c.rejection_reasons) for c in expl.candidates)


def test_metal_selects_only_apple_silicon() -> None:
    expl = evaluate_placement(
        "matrix_multiply",
        JobResourceRequirements(estimated_ram_mb=512, requires_metal=True),
        _three_node_cluster(),
        SchedulerPolicy(),
    )
    assert expl.selected_node_id == "node-mac-m5"
    assert sum(1 for c in expl.candidates if c.eligible) == 1


def test_model_aware_inference_placement() -> None:
    expl = evaluate_placement(
        "ai_inference",
        JobResourceRequirements(
            estimated_ram_mb=6144,
            required_runtime="ollama",
            required_model="qwen3:8b",
        ),
        _three_node_cluster(),
        SchedulerPolicy(),
    )
    assert expl.selected_node_id == "node-mac-m5"
    mac = next(c for c in expl.candidates if c.node_id == "node-mac-m5")
    assert mac.model_cache_hit is True


def test_artifact_cache_hit_and_transfer_overhead() -> None:
    h = "a" * 64
    expl = evaluate_placement(
        "data_processing",
        JobResourceRequirements(estimated_ram_mb=512, required_artifact_hashes=[h]),
        _three_node_cluster(),
        SchedulerPolicy(),
        artifact_sizes={h: 2 * 1024 * MIB},
    )
    mac = next(c for c in expl.candidates if c.node_id == "node-mac-m5")
    win = next(c for c in expl.candidates if c.node_id == "node-win10-i5")
    assert mac.artifact_cache_hit_ratio == 1.0
    assert mac.estimated_transfer_mb == 0.0
    assert win.artifact_cache_hit_ratio == 0.0
    assert win.estimated_transfer_mb > 1000.0
    assert expl.selected_node_id == "node-mac-m5"


def test_unhealthy_and_disabled_nodes_excluded() -> None:
    nodes = _three_node_cluster()
    mutated = [
        CandidateNode(**{**nodes[0].__dict__, "status": NodeStatus.DEGRADED}),
        CandidateNode(**{**nodes[1].__dict__, "scheduling_enabled": False}),
        CandidateNode(**{**nodes[2].__dict__, "status": NodeStatus.OFFLINE}),
    ]
    expl = evaluate_placement(
        "cpu_benchmark", JobResourceRequirements(estimated_ram_mb=128), mutated, SchedulerPolicy()
    )
    assert expl.selected_node_id is None
