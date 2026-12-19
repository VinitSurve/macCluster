"""Deterministic resource-aware scoring scheduler (independent per-node RAM pools)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from maccluster_protocol import (
    JobResourceRequirements,
    NodeScoreDetail,
    NodeStatus,
    SchedulerExplanation,
    SchedulerWeights,
)

MIB = 1024 * 1024
SCHEDULABLE_STATUSES = {NodeStatus.ONLINE, NodeStatus.IDLE, NodeStatus.BUSY}


@dataclass(frozen=True)
class CandidateNode:
    node_id: str
    display_name: str
    os_name: str
    cpu_arch: str
    logical_cores: int
    total_ram_bytes: int
    available_ram_bytes: int
    reserved_ram_bytes: int
    cpu_percent: float
    disk_available_bytes: int
    has_gpu: bool
    supports_cuda: bool
    supports_metal: bool
    runtimes_available: frozenset[str]
    supported_task_types: frozenset[str]
    local_model_names: frozenset[str]
    cached_artifact_hashes: frozenset[str]
    status: NodeStatus
    scheduling_enabled: bool
    revoked: bool
    active_job_count: int
    max_concurrent_jobs: int


@dataclass(frozen=True)
class SchedulerPolicy:
    memory_safety_margin_mb: int = 2048
    memory_safety_ratio: float = 0.15
    min_disk_free_mb: int = 1024
    weights: SchedulerWeights = field(default_factory=SchedulerWeights)


def _model_matches(required_model: str, local_models: frozenset[str]) -> bool:
    req = required_model.strip().lower()
    for name in local_models:
        low = name.lower()
        if low == req or low.split(":")[0] == req:
            return True
    return False


def evaluate_placement(
    task_type: str,
    resources: JobResourceRequirements,
    nodes: list[CandidateNode],
    policy: SchedulerPolicy,
    artifact_sizes: dict[str, int] | None = None,
) -> SchedulerExplanation:
    """Evaluate every candidate node against hard safety gates and weighted scoring."""
    artifact_sizes = artifact_sizes or {}
    w = policy.weights
    required_ram_mb = float(resources.estimated_ram_mb)
    details: list[NodeScoreDetail] = []

    max_cores = max((n.logical_cores for n in nodes), default=1) or 1
    total_artifact_bytes = sum(artifact_sizes.get(h, 0) for h in resources.required_artifact_hashes)

    for node in nodes:
        reasons: list[str] = []

        # ── Hard Eligibility Gates ───────────────────────────────────────────
        if node.revoked:
            reasons.append("Node enrollment is revoked")
        if not node.scheduling_enabled:
            reasons.append("Scheduling disabled on node")
        if node.status not in SCHEDULABLE_STATUSES:
            reasons.append(f"Node status is {node.status.value!r} (not schedulable)")
        if node.supported_task_types and task_type not in node.supported_task_types:
            reasons.append(f"Task type {task_type!r} not supported by worker")
        if node.active_job_count >= node.max_concurrent_jobs:
            reasons.append(
                f"At concurrency limit ({node.active_job_count}/{node.max_concurrent_jobs})"
            )
        if resources.required_os and node.os_name.lower() != resources.required_os.lower():
            reasons.append(f"OS mismatch (need {resources.required_os}, got {node.os_name})")
        if resources.required_arch and node.cpu_arch.lower() != resources.required_arch.lower():
            reasons.append(f"Arch mismatch (need {resources.required_arch}, got {node.cpu_arch})")
        if node.logical_cores < resources.min_cpu_cores:
            reasons.append(
                f"Insufficient CPU cores (need {resources.min_cpu_cores}, have {node.logical_cores})"
            )
        if resources.requires_gpu and not node.has_gpu:
            reasons.append("Requires GPU, none detected")
        if resources.requires_cuda and not node.supports_cuda:
            reasons.append("Requires CUDA GPU, not supported by node hardware")
        if resources.requires_metal and not node.supports_metal:
            reasons.append("Requires Apple Metal GPU, not supported by node hardware")
        if (
            resources.required_runtime
            and resources.required_runtime.lower() not in node.runtimes_available
        ):
            reasons.append(f"Required runtime {resources.required_runtime!r} unavailable")

        # Per-node independent RAM safety gate (NEVER pool RAM across nodes)
        safety_margin_bytes = max(
            policy.memory_safety_margin_mb * MIB,
            int(node.total_ram_bytes * policy.memory_safety_ratio),
        )
        effective_free_bytes = (
            node.available_ram_bytes - node.reserved_ram_bytes - safety_margin_bytes
        )
        effective_free_mb = effective_free_bytes / MIB
        safety_margin_mb = safety_margin_bytes / MIB
        reserved_mb = node.reserved_ram_bytes / MIB

        if effective_free_mb < required_ram_mb:
            reasons.append(
                f"Insufficient safe RAM (need {required_ram_mb:.0f} MB, "
                f"effective free {max(0.0, effective_free_mb):.0f} MB after "
                f"{reserved_mb:.0f} MB reserved + {safety_margin_mb:.0f} MB margin)"
            )

        # Disk gate (including missing artifacts to be downloaded)
        missing_artifact_bytes = sum(
            artifact_sizes.get(h, 0)
            for h in resources.required_artifact_hashes
            if h not in node.cached_artifact_hashes
        )
        required_disk_bytes = (
            max(resources.min_disk_mb, policy.min_disk_free_mb) * MIB + missing_artifact_bytes
        )
        if node.disk_available_bytes < required_disk_bytes:
            reasons.append(
                f"Insufficient disk space (need {required_disk_bytes / MIB:.0f} MB, "
                f"have {node.disk_available_bytes / MIB:.0f} MB)"
            )

        # Model availability check for inference jobs
        model_hit = False
        if resources.required_model:
            model_hit = _model_matches(resources.required_model, node.local_model_names)
            if not model_hit and task_type == "ai_inference":
                reasons.append(f"Required model {resources.required_model!r} not available on node")

        # Artifact cache ratio
        if resources.required_artifact_hashes:
            hits = sum(
                1 for h in resources.required_artifact_hashes if h in node.cached_artifact_hashes
            )
            artifact_hit_ratio = hits / len(resources.required_artifact_hashes)
        else:
            artifact_hit_ratio = 1.0

        est_transfer_mb = missing_artifact_bytes / MIB

        if reasons:
            details.append(
                NodeScoreDetail(
                    node_id=node.node_id,
                    display_name=node.display_name,
                    eligible=False,
                    total_score=0.0,
                    rejection_reasons=reasons,
                    effective_free_ram_mb=round(effective_free_mb, 1),
                    safety_margin_mb=round(safety_margin_mb, 1),
                    reserved_ram_mb=round(reserved_mb, 1),
                    model_cache_hit=model_hit,
                    artifact_cache_hit_ratio=round(artifact_hit_ratio, 3),
                    estimated_transfer_mb=round(est_transfer_mb, 2),
                )
            )
            continue

        # ── Weighted Soft Scoring (0.0 .. 1.0 normalized per factor) ────────
        ram_headroom = max(0.0, min(1.0, (effective_free_mb - required_ram_mb) / max(node.total_ram_bytes / MIB, 1.0) + 0.25))
        cpu_headroom = max(0.0, min(1.0, (100.0 - node.cpu_percent) / 100.0))
        model_score = 1.0 if model_hit else (0.5 if not resources.required_model else 0.0)
        artifact_score = artifact_hit_ratio
        if total_artifact_bytes > 0 and missing_artifact_bytes > 0:
            transfer_penalty = min(0.5, missing_artifact_bytes / max(total_artifact_bytes, 1) * 0.5)
            artifact_score = max(0.0, artifact_score - transfer_penalty)
        capacity_score = node.logical_cores / max_cores
        gpu_score = (
            1.0
            if (node.supports_metal or node.supports_cuda)
            else (0.4 if node.has_gpu else 0.1)
        )
        queue_load = node.active_job_count / max(node.max_concurrent_jobs, 1)
        queue_score = max(0.0, 1.0 - queue_load)

        factors = {
            "memory_headroom": round(w.memory_headroom * ram_headroom, 4),
            "cpu_headroom": round(w.cpu_headroom * cpu_headroom, 4),
            "model_cache_hit": round(w.model_cache_hit * model_score, 4),
            "artifact_cache_hit": round(w.artifact_cache_hit * artifact_score, 4),
            "cpu_capacity": round(w.cpu_capacity * capacity_score, 4),
            "gpu_compatibility": round(w.gpu_compatibility * gpu_score, 4),
            "queue_balance": round(w.queue_depth_penalty * queue_score, 4),
        }
        total = sum(factors.values())
        if resources.preferred_node_id and node.node_id == resources.preferred_node_id:
            total += 0.15
            factors["preferred_node_bonus"] = 0.15

        details.append(
            NodeScoreDetail(
                node_id=node.node_id,
                display_name=node.display_name,
                eligible=True,
                total_score=round(total, 4),
                factor_scores=factors,
                effective_free_ram_mb=round(effective_free_mb, 1),
                safety_margin_mb=round(safety_margin_mb, 1),
                reserved_ram_mb=round(reserved_mb, 1),
                model_cache_hit=model_hit,
                artifact_cache_hit_ratio=round(artifact_hit_ratio, 3),
                estimated_transfer_mb=round(est_transfer_mb, 2),
            )
        )

    # Sort: eligible first by descending score, tie-break deterministically by node_id
    details.sort(key=lambda d: (not d.eligible, -d.total_score, d.node_id))
    winner = details[0] if details and details[0].eligible else None

    if winner is not None:
        summary = (
            f"Selected {winner.display_name} ({winner.node_id[:12]}) with score "
            f"{winner.total_score:.3f} (safe free RAM: {winner.effective_free_ram_mb:.0f} MB, "
            f"model_hit={winner.model_cache_hit})."
        )
    elif not nodes:
        summary = "No registered nodes available in cluster."
    else:
        summary = (
            f"No eligible node for {task_type!r} requiring {resources.estimated_ram_mb} MB RAM. "
            f"Evaluated {len(nodes)} node(s); all rejected by safety/capability gates."
        )

    return SchedulerExplanation(
        task_type=task_type,
        selected_node_id=winner.node_id if winner else None,
        selected_node_name=winner.display_name if winner else None,
        summary=summary,
        safety_margin_mb=policy.memory_safety_margin_mb,
        safety_ratio=policy.memory_safety_ratio,
        candidates=details,
        decided_at=datetime.now(UTC),
    )
