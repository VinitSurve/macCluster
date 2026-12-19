"""Local Ollama worker backend and honest distributed-sharding capability contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class ShardingSupportReport:
    """Explicit statement of whether cross-machine layer/tensor sharding is genuinely supported."""

    backend: str
    supports_cross_machine_sharding: bool
    strategy: str
    reason: str


class InferenceBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def sharding_report(self) -> ShardingSupportReport: ...

    def model_info(self, model: str) -> dict[str, Any]: ...

    def embed(self, model: str, text: str) -> dict[str, Any]: ...

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
        think: bool = False,
    ) -> dict[str, Any]: ...


class OllamaWorkerBackend:
    """Runs task-level local inference against this worker's own Ollama server (no auto-pull)."""

    name = "ollama"

    def __init__(self, base_url: str, timeout_sec: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as client:
                return client.get(f"{self.base_url}/api/version").status_code == 200
        except Exception:
            return False

    def sharding_report(self) -> ShardingSupportReport:
        return ShardingSupportReport(
            backend="ollama",
            supports_cross_machine_sharding=False,
            strategy="independent_task_distribution",
            reason=(
                "Separate Ollama instances do not perform cross-machine layer/tensor sharding. "
                "MacCluster schedules independent inference jobs and uses model-aware placement instead."
            ),
        )

    def model_info(self, model: str) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(f"{self.base_url}/api/show", json={"name": model})
            resp.raise_for_status()
            data = resp.json()
        return {
            "model": model,
            "details": data.get("details", {}),
            "capabilities": data.get("capabilities", []),
            "model_info": data.get("model_info", {}),
        }

    def embed(self, model: str, text: str) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": text},
            )
            resp.raise_for_status()
            data = resp.json()
        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise RuntimeError(f"Model {model!r} returned no embeddings")
        return {"provider": self.name, "embedding": embeddings[0]}

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 256,
        think: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": think,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system:
            payload["system"] = system
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            if resp.status_code == 404:
                raise RuntimeError(
                    f"Model {model!r} is not installed locally in Ollama on this worker (auto-pull disabled)."
                )
            resp.raise_for_status()
            data = resp.json()
        eval_count = data.get("eval_count")
        eval_ns = data.get("eval_duration")
        tps = (
            round(eval_count / (eval_ns / 1e9), 2)
            if isinstance(eval_count, int) and isinstance(eval_ns, (int, float)) and eval_ns > 0
            else None
        )
        return {
            "provider": self.name,
            "response_text": str(data.get("response", "")),
            "thinking_text": data.get("thinking"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": eval_count,
            "tokens_per_sec": tps,
        }
