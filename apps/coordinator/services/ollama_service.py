"""Configurable local AI model provider abstraction (Ollama default + strict offline fallback)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

import httpx
from maccluster_common.logging import get_logger
from maccluster_protocol import (
    AIPlanResponse,
    AITroubleshootResponse,
    InferenceResponse,
    JobCreateRequest,
    JobPriority,
    JobResourceRequirements,
    LocalModelInfo,
)

logger = get_logger(__name__)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class ModelProvider(Protocol):
    name: str

    def check_health(self) -> tuple[bool, str | None, list[dict[str, Any]]]: ...

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        think: bool = False,
    ) -> InferenceResponse: ...


class DisabledOfflineProvider:
    name = "offline"

    def check_health(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        return False, "offline", []

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        think: bool = False,
    ) -> InferenceResponse:
        return InferenceResponse(
            model=model,
            provider=self.name,
            response_text="",
            duration_ms=0.0,
            offline_mode=True,
            error="AI provider is disabled (offline mode). Deterministic cluster features remain active.",
        )


class OllamaProvider:
    """Local-only Ollama provider (never pulls models automatically, never sends data to cloud)."""

    name = "ollama"

    def __init__(self, base_url: str, timeout_sec: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def check_health(self) -> tuple[bool, str | None, list[dict[str, Any]]]:
        try:
            with httpx.Client(timeout=3.0) as client:
                ver_resp = client.get(f"{self.base_url}/api/version")
                version = ver_resp.json().get("version") if ver_resp.status_code == 200 else None
                tags_resp = client.get(f"{self.base_url}/api/tags")
                tags_resp.raise_for_status()
                models = tags_resp.json().get("models", [])
                return True, version, models
        except Exception as exc:
            logger.debug("Ollama health probe failed (%s): %s", self.base_url, exc)
            return False, None, []

    def list_local_models(self) -> list[LocalModelInfo]:
        ok, _, raw = self.check_health()
        if not ok:
            return []
        out: list[LocalModelInfo] = []
        for item in raw:
            details = item.get("details") or {}
            out.append(
                LocalModelInfo(
                    name=str(item.get("name", "")),
                    runtime="ollama",
                    digest=item.get("digest"),
                    size_bytes=int(item.get("size") or 0),
                    model_format=details.get("format"),
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                    quantization=details.get("quantization_level"),
                    context_length=details.get("context_length"),
                    capabilities=list(item.get("capabilities") or []),
                )
            )
        return out

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        think: bool = False,
    ) -> InferenceResponse:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=payload)
                if resp.status_code == 404:
                    return InferenceResponse(
                        model=model,
                        provider=self.name,
                        response_text="",
                        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        offline_mode=False,
                        error=f"Model {model!r} is not present locally in Ollama (auto-pull disabled).",
                    )
                resp.raise_for_status()
                data = resp.json()
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            eval_count = data.get("eval_count")
            eval_ns = data.get("eval_duration")
            tps = (
                round(eval_count / (eval_ns / 1e9), 2)
                if isinstance(eval_count, int) and isinstance(eval_ns, (int, float)) and eval_ns > 0
                else None
            )
            return InferenceResponse(
                model=model,
                provider=self.name,
                response_text=str(data.get("response", "")),
                thinking_text=data.get("thinking"),
                duration_ms=duration_ms,
                prompt_eval_count=data.get("prompt_eval_count"),
                eval_count=eval_count,
                tokens_per_sec=tps,
                offline_mode=False,
            )
        except Exception as exc:
            return InferenceResponse(
                model=model,
                provider=self.name,
                response_text="",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                offline_mode=True,
                error=f"Ollama request failed: {exc}",
            )


class AiAssistantService:
    """Uses local Qwen3:8B for structured planning, troubleshooting, and summaries with deterministic guardrails."""

    def __init__(self, provider: ModelProvider, default_model: str) -> None:
        self.provider = provider
        self.default_model = default_model

    def _heuristic_plan(self, description: str) -> tuple[JobCreateRequest, str]:
        low = description.lower()
        if any(k in low for k in ("matrix", "matmul", "linear algebra", "gflops")):
            size = 160 if "large" in low else (64 if "small" in low else 128)
            return (
                JobCreateRequest(
                    task_type="matrix_multiply",
                    title="Matrix Multiply Benchmark",
                    parameters={"size": size, "repeats": 2},
                    priority=JobPriority.NORMAL,
                    resources=JobResourceRequirements(estimated_ram_mb=512, min_cpu_cores=1),
                ),
                "Heuristic fallback classified request as matrix_multiply.",
            )
        if any(k in low for k in ("csv", "dataset", "aggregate", "group by", "table")):
            return (
                JobCreateRequest(
                    task_type="data_processing",
                    title="CSV Data Processing",
                    parameters={
                        "csv_text": "group,value\nalpha,10\nbeta,25\nalpha,15\n",
                        "numeric_column": "value",
                        "group_by_column": "group",
                    },
                    priority=JobPriority.NORMAL,
                    resources=JobResourceRequirements(estimated_ram_mb=384, min_cpu_cores=1),
                ),
                "Heuristic fallback classified request as data_processing (supply your CSV or artifact_sha256 before executing).",
            )
        if any(k in low for k in ("hash", "sha256", "checksum", "verify file", "integrity")):
            return (
                JobCreateRequest(
                    task_type="file_processing",
                    title="File Hash Verification",
                    parameters={"inline_text": description, "verify_utf8": True},
                    priority=JobPriority.NORMAL,
                    resources=JobResourceRequirements(estimated_ram_mb=192, min_cpu_cores=1),
                ),
                "Heuristic fallback classified request as file_processing.",
            )
        if any(k in low for k in ("llm", "qwen", "infer", "prompt", "summarize", "explain", "ai ")):
            return (
                JobCreateRequest(
                    task_type="ai_inference",
                    title="Local AI Inference",
                    parameters={
                        "operation": "generate",
                        "model": self.default_model,
                        "prompt": description,
                        "max_tokens": 256,
                    },
                    priority=JobPriority.NORMAL,
                    resources=JobResourceRequirements(
                        estimated_ram_mb=6144,
                        required_runtime="ollama",
                        required_model=self.default_model,
                    ),
                ),
                "Heuristic fallback classified request as ai_inference using local Ollama.",
            )
        return (
            JobCreateRequest(
                task_type="cpu_benchmark",
                title="CPU Benchmark",
                parameters={"iterations": 200000, "workers": 2, "mode": "mixed"},
                priority=JobPriority.NORMAL,
                resources=JobResourceRequirements(estimated_ram_mb=256, min_cpu_cores=1),
            ),
            "Heuristic fallback classified request as cpu_benchmark.",
        )

    def plan_job(
        self,
        description: str,
        allowed_task_types: list[str],
        validate_scheduler: Any,
        model: str | None = None,
    ) -> AIPlanResponse:
        chosen_model = model or self.default_model
        safety_notes = [
            "AI output never bypasses authentication, workload allowlist, or RAM safety gates.",
            "Plan validated by the deterministic scheduler before execution.",
        ]
        system_prompt = (
            "You are MacCluster AI's deterministic workload planner. "
            f"Allowed task_type values ONLY: {allowed_task_types}. "
            "Never suggest shell commands or arbitrary Python execution. "
            "Respond ONLY with a single JSON object with keys: "
            "task_type, title, priority (low|normal|high|critical), estimated_ram_mb (int), "
            "min_cpu_cores (int), parameters (object), reasoning (string)."
        )
        t0 = time.perf_counter()
        resp = self.provider.generate(
            model=chosen_model,
            prompt=f"Plan a MacCluster job for: {description}",
            system=system_prompt,
            temperature=0.1,
            max_tokens=400,
            think=False,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        offline_fallback = False
        reasoning = ""
        proposed: JobCreateRequest | None = None

        if not resp.error and resp.response_text:
            match = _JSON_BLOCK.search(resp.response_text)
            if match:
                try:
                    raw = json.loads(match.group(0))
                    task_type = str(raw.get("task_type", ""))
                    if task_type not in allowed_task_types:
                        raise ValueError(f"AI proposed disallowed task_type={task_type!r}")
                    prio_raw = str(raw.get("priority", "normal")).lower()
                    prio = JobPriority(prio_raw) if prio_raw in {p.value for p in JobPriority} else JobPriority.NORMAL
                    est_ram = max(64, min(65536, int(raw.get("estimated_ram_mb", 512))))
                    if task_type == "ai_inference" and est_ram < 4096:
                        est_ram = 6144
                        safety_notes.append("Raised ai_inference estimated_ram_mb to safe floor (6144 MB).")
                    min_cores = max(1, min(64, int(raw.get("min_cpu_cores", 1))))
                    params = raw.get("parameters") if isinstance(raw.get("parameters"), dict) else {}
                    resources = JobResourceRequirements(
                        estimated_ram_mb=est_ram,
                        min_cpu_cores=min_cores,
                        required_runtime="ollama" if task_type == "ai_inference" else None,
                        required_model=(
                            str(params.get("model") or chosen_model)
                            if task_type == "ai_inference"
                            else None
                        ),
                    )
                    proposed = JobCreateRequest(
                        task_type=task_type,
                        title=str(raw.get("title") or task_type)[:120],
                        priority=prio,
                        parameters=params,
                        resources=resources,
                    )
                    reasoning = str(raw.get("reasoning") or "Planned by local Ollama model.")
                except Exception as exc:
                    safety_notes.append(f"Rejected malformed/unsafe AI plan ({exc}); used deterministic fallback.")
            else:
                safety_notes.append("AI did not return structured JSON; used deterministic fallback.")
        else:
            offline_fallback = True
            safety_notes.append(f"Local AI unavailable ({resp.error or 'offline'}); used heuristic planner.")

        if proposed is None:
            proposed, fallback_reason = self._heuristic_plan(description)
            reasoning = fallback_reason
            offline_fallback = True

        explanation = validate_scheduler(proposed.task_type, proposed.resources)
        return AIPlanResponse(
            provider=self.provider.name,
            model=chosen_model,
            offline_fallback=offline_fallback,
            proposed_job=proposed,
            reasoning=reasoning,
            scheduler_validation=explanation,
            safety_notes=safety_notes,
            latency_ms=latency_ms,
        )

    def troubleshoot(
        self, context_summary: str, question: str | None = None
    ) -> AITroubleshootResponse:
        prompt = f"Cluster/job context:\n{context_summary}\n\n"
        if question:
            prompt += f"User question: {question}\n"
        prompt += "Give a concise root-cause explanation and 2-4 concrete safe troubleshooting actions."

        resp = self.provider.generate(
            model=self.default_model,
            prompt=prompt,
            system="You are a concise distributed-systems SRE assistant for MacCluster AI. Never suggest disabling firewalls globally or exposing services publicly.",
            temperature=0.2,
            max_tokens=400,
            think=False,
        )
        if resp.error or not resp.response_text:
            return AITroubleshootResponse(
                provider=self.provider.name,
                model=self.default_model,
                offline_fallback=True,
                explanation=f"Local AI offline ({resp.error}). Review raw context:\n{context_summary[:800]}",
                suggested_actions=[
                    "Check worker heartbeat age and network reachability to coordinator.",
                    "Verify available per-node RAM minus safety margin meets job requirement.",
                    "Inspect job logs and retry only if the workload is idempotent.",
                ],
                latency_ms=resp.duration_ms,
            )
        return AITroubleshootResponse(
            provider=self.provider.name,
            model=self.default_model,
            offline_fallback=False,
            explanation=resp.response_text.strip(),
            suggested_actions=[],
            latency_ms=resp.duration_ms,
        )
