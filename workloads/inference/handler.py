"""Local AI inference workload (text generation, embeddings, model info, benchmark)."""

from __future__ import annotations

import time
from typing import Any

from maccluster_protocol import WorkloadSpec
from pydantic import BaseModel, Field

from ..registry import ExecutionContext


class AiInferenceParams(BaseModel):
    operation: str = Field(default="generate", pattern="^(generate|embeddings|model_info|benchmark)$")
    model: str = Field(default="qwen3:8b", min_length=1, max_length=128)
    prompt: str | None = Field(default=None, max_length=32_000)
    system: str | None = Field(default=None, max_length=8_000)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    think: bool = False


class AiInferenceHandler:
    spec = WorkloadSpec(
        task_type="ai_inference",
        display_name="Local AI Inference",
        description="Task-level local AI inference via installed worker backend (Ollama). Never sends data to cloud APIs.",
        default_ram_mb=6144,
        default_timeout_sec=300,
        is_idempotent=True,
        requires_runtime="ollama",
        parameter_schema=AiInferenceParams.model_json_schema(),
    )

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, Any]:
        params = AiInferenceParams.model_validate(parameters)
        if params.operation in ("generate", "embeddings") and not params.prompt:
            raise ValueError(f"prompt is required for operation={params.operation!r}")
        return params.model_dump()

    def execute(self, ctx: ExecutionContext) -> dict[str, Any]:
        params = AiInferenceParams.model_validate(ctx.parameters)
        backend = ctx.inference_backend
        if backend is None:
            raise RuntimeError("No local inference backend configured on this worker")

        ctx.check_cancelled()
        ctx.report_progress(0.1, f"Invoking local backend for {params.model} ({params.operation})")
        t0 = time.perf_counter()

        if params.operation == "model_info":
            info = backend.model_info(params.model)
            ctx.report_progress(1.0, "Retrieved model metadata")
            return {"operation": "model_info", "model": params.model, "info": info}

        if params.operation == "embeddings":
            emb = backend.embed(model=params.model, text=params.prompt or "")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ctx.report_progress(1.0, "Generated embeddings")
            return {
                "operation": "embeddings",
                "model": params.model,
                "dimensions": len(emb["embedding"]),
                "embedding_preview": emb["embedding"][:8],
                "duration_ms": round(elapsed_ms, 2),
                "provider": emb.get("provider", "ollama"),
            }

        prompt = params.prompt or "Reply with one concise sentence confirming local inference works."
        resp = backend.generate(
            model=params.model,
            prompt=prompt,
            system=params.system,
            temperature=params.temperature,
            max_tokens=params.max_tokens,
            think=params.think,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ctx.report_progress(1.0, "Inference complete")
        return {
            "operation": params.operation,
            "model": params.model,
            "provider": resp.get("provider", "ollama"),
            "response_text": resp["response_text"],
            "thinking_text": resp.get("thinking_text"),
            "prompt_eval_count": resp.get("prompt_eval_count"),
            "eval_count": resp.get("eval_count"),
            "tokens_per_sec": resp.get("tokens_per_sec"),
            "duration_ms": round(elapsed_ms, 2),
        }
