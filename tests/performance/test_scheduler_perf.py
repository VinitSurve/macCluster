"""Performance microbenchmark for scheduler evaluation overhead."""

from __future__ import annotations

import time

from maccluster_coordinator.scheduler.engine import (
    MIB,
    CandidateNode,
    SchedulerPolicy,
    evaluate_placement,
)
from maccluster_protocol import JobResourceRequirements, NodeStatus


def test_scheduler_50_nodes_under_5ms_avg() -> None:
    nodes = [
        CandidateNode(
            node_id=f"node-{i:03d}",
            display_name=f"Node {i}",
            os_name="windows" if i % 3 else "macos",
            cpu_arch="x86_64" if i % 3 else "arm64",
            logical_cores=6 + (i % 8),
            total_ram_bytes=16 * 1024 * MIB,
            available_ram_bytes=(6 + (i % 8)) * 1024 * MIB,
            reserved_ram_bytes=0,
            cpu_percent=float((i * 7) % 80),
            disk_available_bytes=100 * 1024 * MIB,
            has_gpu=True,
            supports_cuda=False,
            supports_metal=(i % 3 == 0),
            runtimes_available=frozenset({"cpu", "ollama"} if i % 3 == 0 else {"cpu"}),
            supported_task_types=frozenset({"cpu_benchmark", "matrix_multiply", "ai_inference"}),
            local_model_names=frozenset({"qwen3:8b"} if i % 3 == 0 else set()),
            cached_artifact_hashes=frozenset(),
            status=NodeStatus.IDLE,
            scheduling_enabled=True,
            revoked=False,
            active_job_count=i % 2,
            max_concurrent_jobs=4,
        )
        for i in range(50)
    ]
    req = JobResourceRequirements(estimated_ram_mb=1024)
    policy = SchedulerPolicy()
    t0 = time.perf_counter()
    for _ in range(200):
        expl = evaluate_placement("matrix_multiply", req, nodes, policy)
        assert expl.selected_node_id is not None
    avg_ms = ((time.perf_counter() - t0) / 200) * 1000.0
    assert avg_ms < 5.0, f"Scheduler too slow: {avg_ms:.3f} ms/eval"
