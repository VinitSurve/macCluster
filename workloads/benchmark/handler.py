"""CPU benchmark workload (integer, floating-point, and parallel compute)."""

from __future__ import annotations

import concurrent.futures
import math
import os
import time
from typing import Any

from maccluster_protocol import WorkloadSpec
from pydantic import BaseModel, Field

from ..registry import ExecutionContext


class CpuBenchmarkParams(BaseModel):
    iterations: int = Field(default=200_000, ge=1_000, le=50_000_000)
    workers: int = Field(default=1, ge=1, le=32)
    mode: str = Field(default="mixed", pattern="^(int|float|mixed)$")


def _run_chunk(args: tuple[int, str, int]) -> tuple[int, float, int]:
    """Top-level spawn-safe CPU worker chunk."""
    iterations, mode, seed = args
    int_acc = seed
    flt_acc = 0.0
    t0 = time.perf_counter()

    if mode in ("int", "mixed"):
        # Integer modular hashing / arithmetic loop
        x = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        for i in range(iterations):
            x = (x * 1664525 + 1013904223 + i) & 0x7FFFFFFF
            int_acc ^= x

    if mode in ("float", "mixed"):
        # Transcendental floating-point loop
        s = 0.0
        for i in range(1, iterations + 1):
            s += math.sqrt(i + seed) * math.sin((i % 360) * 0.0174532925)
        flt_acc = s

    elapsed_ns = int((time.perf_counter() - t0) * 1e9)
    return int_acc, flt_acc, elapsed_ns


class CpuBenchmarkHandler:
    spec = WorkloadSpec(
        task_type="cpu_benchmark",
        display_name="CPU Benchmark",
        description="Integer, floating-point, and parallel multi-core CPU performance benchmark.",
        default_ram_mb=256,
        default_timeout_sec=120,
        is_idempotent=True,
        parameter_schema=CpuBenchmarkParams.model_json_schema(),
    )

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]:
        return CpuBenchmarkParams.model_validate(parameters).model_dump()

    def execute(self, ctx: ExecutionContext) -> dict[str, Any]:
        params = CpuBenchmarkParams.model_validate(ctx.parameters)
        cpu_count = os.cpu_count() or 1
        actual_workers = min(params.workers, cpu_count)
        per_worker = max(1, params.iterations // actual_workers)
        ctx.report_progress(0.05, f"Starting CPU benchmark ({params.mode}, {actual_workers} workers)")
        ctx.check_cancelled()

        start = time.perf_counter()
        tasks = [(per_worker, params.mode, idx + 1) for idx in range(actual_workers)]
        results: list[tuple[int, float, int]] = []
        executor_used = "in_process"

        if actual_workers == 1:
            results.append(_run_chunk(tasks[0]))
        else:
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=actual_workers) as pool:
                    futures = [pool.submit(_run_chunk, t) for t in tasks]
                    for done_idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
                        ctx.check_cancelled()
                        results.append(fut.result())
                        ctx.report_progress(
                            0.1 + 0.8 * (done_idx / actual_workers),
                            f"Completed worker chunk {done_idx}/{actual_workers}",
                        )
                executor_used = "process_pool"
            except (PermissionError, OSError):
                # Restricted environments without semaphores fall back cleanly
                executor_used = "sequential_fallback"
                ctx.log("ProcessPoolExecutor unavailable; falling back to sequential execution")
                for done_idx, t in enumerate(tasks, start=1):
                    ctx.check_cancelled()
                    results.append(_run_chunk(t))
                    ctx.report_progress(0.1 + 0.8 * (done_idx / actual_workers), f"Chunk {done_idx}/{actual_workers}")

        wall_sec = max(time.perf_counter() - start, 1e-9)
        total_iters = per_worker * actual_workers
        ops_factor = 2 if params.mode == "mixed" else 1
        checksum_int = 0
        checksum_flt = 0.0
        for i_val, f_val, _ in results:
            checksum_int ^= i_val
            checksum_flt += f_val

        ctx.report_progress(1.0, "CPU benchmark complete")
        return {
            "mode": params.mode,
            "requested_workers": params.workers,
            "actual_workers": actual_workers,
            "executor": executor_used,
            "total_iterations": total_iters,
            "wall_time_sec": round(wall_sec, 6),
            "iterations_per_sec": round(total_iters / wall_sec, 2),
            "effective_ops_per_sec": round((total_iters * ops_factor) / wall_sec, 2),
            "checksum_int": checksum_int,
            "checksum_float": round(checksum_flt, 6),
        }
