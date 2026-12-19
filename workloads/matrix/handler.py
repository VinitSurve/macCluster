"""Matrix multiplication workload (pure Python baseline + optional NumPy fast path)."""

from __future__ import annotations

import importlib
import time
from typing import Any

from maccluster_protocol import WorkloadSpec
from pydantic import BaseModel, Field

from ..registry import ExecutionContext


class MatrixMultiplyParams(BaseModel):
    size: int = Field(default=128, ge=8, le=1024)
    repeats: int = Field(default=1, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=1_000_000)


def _matmul_stdlib(n: int, seed: int) -> tuple[float, float]:
    """Deterministic float matrix multiplication using pure Python (transposed B for cache locality)."""
    inv = 1.0 / (n + 1.0)
    a = [[((i * 31 + j * 17 + seed) % 97) * inv for j in range(n)] for i in range(n)]
    bt = [[((i * 13 + j * 29 + seed) % 89) * inv for i in range(n)] for j in range(n)]
    checksum = 0.0
    t0 = time.perf_counter()
    for i in range(n):
        row_a = a[i]
        row_sum = 0.0
        for j in range(n):
            col_b = bt[j]
            acc = 0.0
            for k in range(n):
                acc += row_a[k] * col_b[k]
            row_sum += acc
        checksum += row_sum
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return elapsed, checksum


class MatrixMultiplyHandler:
    spec = WorkloadSpec(
        task_type="matrix_multiply",
        display_name="Matrix Multiplication",
        description="Configurable dense matrix multiplication benchmark with throughput reporting (GFLOP/s).",
        default_ram_mb=512,
        default_timeout_sec=180,
        is_idempotent=True,
        parameter_schema=MatrixMultiplyParams.model_json_schema(),
    )

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]:
        return MatrixMultiplyParams.model_validate(parameters).model_dump()

    def execute(self, ctx: ExecutionContext) -> dict[str, Any]:
        params = MatrixMultiplyParams.model_validate(ctx.parameters)
        n = params.size
        backend = "stdlib"
        np_mod: Any = None
        try:
            np_mod = importlib.import_module("numpy")
            backend = "numpy"
        except ImportError:
            if n > 320:
                raise ValueError(
                    "Pure-Python matrix multiplication is capped at size=320 to avoid long timeouts. "
                    "Install optional numpy on the worker for larger matrices."
                ) from None

        timings: list[float] = []
        checksum = 0.0
        ctx.report_progress(0.05, f"Running {n}x{n} matmul x{params.repeats} ({backend})")

        for rep in range(params.repeats):
            ctx.check_cancelled()
            if np_mod is not None:
                rng = np_mod.random.default_rng(params.seed + rep)
                a = rng.random((n, n), dtype=np_mod.float64)
                b = rng.random((n, n), dtype=np_mod.float64)
                t0 = time.perf_counter()
                c = a @ b
                timings.append(max(time.perf_counter() - t0, 1e-9))
                checksum += float(c.sum())
            else:
                elapsed, chk = _matmul_stdlib(n, params.seed + rep)
                timings.append(elapsed)
                checksum += chk
            ctx.report_progress(
                0.05 + 0.9 * ((rep + 1) / params.repeats),
                f"Completed repetition {rep + 1}/{params.repeats}",
            )

        total_sec = sum(timings)
        avg_sec = total_sec / len(timings)
        flops_per_mul = 2.0 * (n**3)
        gflops = (flops_per_mul / avg_sec) / 1e9
        ctx.report_progress(1.0, "Matrix multiplication complete")
        return {
            "backend": backend,
            "size": n,
            "repeats": params.repeats,
            "total_time_sec": round(total_sec, 6),
            "avg_time_sec": round(avg_sec, 6),
            "gflops": round(gflops, 6),
            "checksum": round(checksum, 6),
        }
