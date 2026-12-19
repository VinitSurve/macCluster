"""Chunk-based CSV data processing, transformation, and aggregation workload."""

from __future__ import annotations

import csv
import io
import math
import time
from collections import defaultdict
from typing import Any

from maccluster_protocol import WorkloadSpec
from pydantic import BaseModel, Field

from ..registry import ExecutionContext


class DataProcessingParams(BaseModel):
    csv_text: str | None = Field(default=None, max_length=5_000_000)
    artifact_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    numeric_column: str | None = Field(default=None, max_length=128)
    group_by_column: str | None = Field(default=None, max_length=128)
    filter_min: float | None = None
    filter_max: float | None = None
    chunk_size: int = Field(default=500, ge=10, le=50_000)
    save_output_csv: bool = False


class DataProcessingHandler:
    spec = WorkloadSpec(
        task_type="data_processing",
        display_name="CSV Data Processing",
        description="Chunk-based CSV parsing, numeric filtering, summary statistics, and group-by aggregation.",
        default_ram_mb=384,
        default_timeout_sec=180,
        is_idempotent=True,
        parameter_schema=DataProcessingParams.model_json_schema(),
    )

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]:
        params = DataProcessingParams.model_validate(parameters)
        if not params.csv_text and not params.artifact_sha256:
            raise ValueError("Provide either csv_text or artifact_sha256")
        return params.model_dump()

    def execute(self, ctx: ExecutionContext) -> dict[str, Any]:
        params = DataProcessingParams.model_validate(ctx.parameters)
        t0 = time.perf_counter()

        if params.artifact_sha256:
            if ctx.get_artifact_path is None:
                raise RuntimeError("Worker artifact resolver not available")
            local_path = ctx.get_artifact_path(params.artifact_sha256)
            fh: io.TextIOBase = local_path.open("r", encoding="utf-8", newline="")
            source = f"artifact:{params.artifact_sha256[:12]}"
        else:
            fh = io.StringIO(params.csv_text or "")
            source = "inline"

        rows_seen = 0
        rows_matched = 0
        invalid_numeric = 0
        chunks_processed = 0
        total_sum = 0.0
        min_val = math.inf
        max_val = -math.inf
        groups: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0.0, "sum": 0.0})
        filtered_out = io.StringIO() if params.save_output_csv else None
        writer: csv.DictWriter[str] | None = None

        try:
            with fh:
                reader = csv.DictReader(fh)
                fieldnames = list(reader.fieldnames or [])
                if not fieldnames:
                    raise ValueError("CSV input has no header row")
                if filtered_out is not None:
                    writer = csv.DictWriter(filtered_out, fieldnames=fieldnames)
                    writer.writeheader()

                num_col = params.numeric_column
                if num_col and num_col not in fieldnames:
                    raise ValueError(f"numeric_column {num_col!r} not found in CSV headers {fieldnames}")
                grp_col = params.group_by_column
                if grp_col and grp_col not in fieldnames:
                    raise ValueError(f"group_by_column {grp_col!r} not found in CSV headers {fieldnames}")

                for row in reader:
                    rows_seen += 1
                    if rows_seen % params.chunk_size == 0:
                        chunks_processed += 1
                        ctx.check_cancelled()
                        ctx.report_progress(
                            min(0.9, 0.1 + 0.05 * chunks_processed),
                            f"Processed {rows_seen} rows",
                        )

                    value: float | None = None
                    if num_col:
                        raw = (row.get(num_col) or "").strip()
                        try:
                            value = float(raw)
                        except ValueError:
                            invalid_numeric += 1
                            continue
                        if params.filter_min is not None and value < params.filter_min:
                            continue
                        if params.filter_max is not None and value > params.filter_max:
                            continue
                        total_sum += value
                        min_val = min(min_val, value)
                        max_val = max(max_val, value)

                    rows_matched += 1
                    if grp_col:
                        key = (row.get(grp_col) or "").strip() or "(empty)"
                        groups[key]["count"] += 1.0
                        if value is not None:
                            groups[key]["sum"] += value
                    if writer is not None:
                        writer.writerow(row)
        finally:
            pass

        if rows_seen % params.chunk_size != 0:
            chunks_processed += 1

        output_hash: str | None = None
        if filtered_out is not None and ctx.save_output_artifact is not None:
            payload = filtered_out.getvalue().encode("utf-8")
            output_hash = ctx.save_output_artifact(
                f"processed_{ctx.job_id}.csv", payload, "text/csv"
            )

        elapsed = max(time.perf_counter() - t0, 1e-9)
        group_summary = {
            k: {
                "count": int(v["count"]),
                "sum": round(v["sum"], 6),
                "mean": round(v["sum"] / v["count"], 6) if v["count"] else 0.0,
            }
            for k, v in sorted(groups.items())
        }
        ctx.report_progress(1.0, f"Finished processing {rows_seen} rows")
        return {
            "source": source,
            "columns": fieldnames,
            "rows_seen": rows_seen,
            "rows_matched": rows_matched,
            "invalid_numeric": invalid_numeric,
            "chunks_processed": chunks_processed,
            "numeric_summary": (
                {
                    "column": params.numeric_column,
                    "sum": round(total_sum, 6),
                    "mean": round(total_sum / rows_matched, 6) if rows_matched else None,
                    "min": round(min_val, 6) if min_val != math.inf else None,
                    "max": round(max_val, 6) if max_val != -math.inf else None,
                }
                if params.numeric_column
                else None
            ),
            "groups": group_summary,
            "output_artifact_sha256": output_hash,
            "elapsed_sec": round(elapsed, 6),
            "rows_per_sec": round(rows_seen / elapsed, 2),
        }
