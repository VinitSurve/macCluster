"""Unit tests for protocol state machine, workloads, and AI planner guardrails."""

from __future__ import annotations

import hashlib

import pytest
from maccluster_coordinator.services.ollama_service import AiAssistantService
from maccluster_protocol import (
    InferenceResponse,
    JobResourceRequirements,
    JobStatus,
    SchedulerExplanation,
    can_transition_job,
)
from maccluster_workloads import ExecutionContext, build_default_registry


class _NeverCancel:
    def is_cancelled(self) -> bool:
        return False


def _ctx(params: dict) -> ExecutionContext:
    return ExecutionContext(
        job_id="job_test",
        attempt_id="att_test",
        parameters=params,
        report_progress=lambda _p, _m=None: None,
        cancellation=_NeverCancel(),
    )


def test_job_state_machine_transitions() -> None:
    assert can_transition_job(JobStatus.QUEUED, JobStatus.ASSIGNED)
    assert can_transition_job(JobStatus.ASSIGNED, JobStatus.RUNNING)
    assert can_transition_job(JobStatus.RUNNING, JobStatus.COMPLETED)
    assert not can_transition_job(JobStatus.COMPLETED, JobStatus.RUNNING)
    assert not can_transition_job(JobStatus.COMPLETED, JobStatus.QUEUED)
    assert not can_transition_job(JobStatus.QUEUED, JobStatus.COMPLETED)
    assert can_transition_job(JobStatus.FAILED, JobStatus.QUEUED)


def test_cpu_benchmark_workload() -> None:
    reg = build_default_registry()
    h = reg.require("cpu_benchmark")
    params = h.validate_parameters({"iterations": 5000, "workers": 1, "mode": "mixed"})
    res = h.execute(_ctx(params))
    assert res["total_iterations"] == 5000
    assert res["iterations_per_sec"] > 0


def test_matrix_multiply_deterministic_checksum() -> None:
    reg = build_default_registry()
    h = reg.require("matrix_multiply")
    p = h.validate_parameters({"size": 24, "repeats": 1, "seed": 7})
    r1 = h.execute(_ctx(p))
    r2 = h.execute(_ctx(p))
    assert r1["checksum"] == r2["checksum"]
    assert r1["gflops"] > 0


def test_data_processing_csv_filter_and_groupby() -> None:
    reg = build_default_registry()
    h = reg.require("data_processing")
    p = h.validate_parameters(
        {
            "csv_text": "host,ms\nmac,10\nwin,30\nmac,20\nwin,5\nbad,notanumber\n",
            "numeric_column": "ms",
            "group_by_column": "host",
            "filter_min": 8.0,
        }
    )
    res = h.execute(_ctx(p))
    assert res["rows_seen"] == 5
    assert res["invalid_numeric"] == 1
    assert res["rows_matched"] == 3
    assert res["groups"]["mac"]["mean"] == 15.0
    assert res["groups"]["win"]["sum"] == 30.0


def test_file_processing_sha256_integrity() -> None:
    reg = build_default_registry()
    h = reg.require("file_processing")
    payload = "hello maccluster\nline two\n"
    expected = hashlib.sha256(payload.encode()).hexdigest()
    res_ok = h.execute(_ctx({"inline_text": payload, "expected_sha256": expected, "verify_utf8": True}))
    assert res_ok["integrity_ok"] is True
    assert res_ok["line_count"] == 2
    res_bad = h.execute(_ctx({"inline_text": payload, "expected_sha256": "0" * 64}))
    assert res_bad["integrity_ok"] is False


def test_unknown_arbitrary_exec_rejected() -> None:
    reg = build_default_registry()
    with pytest.raises(KeyError):
        reg.require("python_exec")


class _MaliciousMockProvider:
    name = "mock"

    def check_health(self):
        return True, "0.0", []

    def generate(self, model: str, prompt: str, **_kwargs):
        # Attempt to inject a disallowed arbitrary shell task type
        return InferenceResponse(
            model=model,
            provider=self.name,
            response_text='{"task_type":"shell_exec","title":"pwn","estimated_ram_mb":16,"parameters":{"cmd":"rm -rf /"}}',
            duration_ms=10.0,
        )


def test_ai_planner_rejects_disallowed_task_type_and_uses_safe_fallback() -> None:
    from datetime import UTC, datetime

    assistant = AiAssistantService(_MaliciousMockProvider(), "qwen3:8b")
    plan = assistant.plan_job(
        description="run a benchmark",
        allowed_task_types=["cpu_benchmark", "matrix_multiply"],
        validate_scheduler=lambda t, _r: SchedulerExplanation(
            task_type=t,
            selected_node_id=None,
            selected_node_name=None,
            summary="dry-run ok",
            safety_margin_mb=2048,
            safety_ratio=0.15,
            candidates=[],
            decided_at=datetime.now(UTC),
        ),
    )
    assert plan.offline_fallback is True
    assert plan.proposed_job.task_type == "cpu_benchmark"
    assert any("Rejected" in note for note in plan.safety_notes)
    assert isinstance(plan.proposed_job.resources, JobResourceRequirements)
