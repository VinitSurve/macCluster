"""Coordinator configuration loaded from environment variables (safe defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from maccluster_common.constants import (
    DEFAULT_COORDINATOR_PORT,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw.strip()) if raw and raw.strip() else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw.strip()) if raw and raw.strip() else default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class CoordinatorConfig:
    host: str = "127.0.0.1"
    port: int = DEFAULT_COORDINATOR_PORT
    data_dir: Path = field(default_factory=lambda: Path.home() / ".maccluster" / "coordinator")
    admin_token_env: str | None = None
    tls_cert: Path | None = None
    tls_key: Path | None = None
    allow_insecure_lan: bool = False
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    max_json_body_bytes: int = 10 * 1024 * 1024
    max_artifact_bytes: int = 20 * 1024 * 1024 * 1024
    rate_limit_per_min: int = 600
    log_level: str = "INFO"
    log_json: bool = False
    heartbeat_interval_sec: float = 5.0
    degraded_after_sec: float = 15.0
    offline_after_sec: float = 35.0
    job_lease_timeout_sec: int = 120
    memory_safety_margin_mb: int = 2048
    memory_safety_ratio: float = 0.15
    min_disk_free_mb: int = 1024
    ai_provider: str = "ollama"
    ollama_base_url: str = DEFAULT_OLLAMA_URL
    default_model: str = DEFAULT_MODEL
    ai_timeout_sec: float = 120.0
    monitor_interval_sec: float = 3.0
    metric_retention_hours: int = 48
    dashboard_dist_dir: Path | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "maccluster.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def admin_token_file(self) -> Path:
        return self.data_dir / "admin.token"

    @property
    def is_loopback_bind(self) -> bool:
        return self.host in {"127.0.0.1", "localhost", "::1"}

    @property
    def tls_enabled(self) -> bool:
        return self.tls_cert is not None and self.tls_key is not None

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> CoordinatorConfig:
        if env_file and env_file.is_file():
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        data_raw = os.getenv("MACCLUSTER_DATA_DIR", "~/.maccluster/coordinator")
        tls_cert_raw = os.getenv("MACCLUSTER_TLS_CERT", "").strip()
        tls_key_raw = os.getenv("MACCLUSTER_TLS_KEY", "").strip()
        admin_tok = os.getenv("MACCLUSTER_ADMIN_TOKEN", "").strip() or None
        default_dist = Path(__file__).resolve().parents[2] / "dashboard" / "dist"

        return cls(
            host=os.getenv("MACCLUSTER_HOST", "127.0.0.1").strip(),
            port=_env_int("MACCLUSTER_PORT", DEFAULT_COORDINATOR_PORT),
            data_dir=Path(data_raw).expanduser().resolve(),
            admin_token_env=admin_tok,
            tls_cert=Path(tls_cert_raw).expanduser().resolve() if tls_cert_raw else None,
            tls_key=Path(tls_key_raw).expanduser().resolve() if tls_key_raw else None,
            allow_insecure_lan=_env_bool("MACCLUSTER_ALLOW_INSECURE_LAN", False),
            cors_origins=_env_list(
                "MACCLUSTER_CORS_ORIGINS",
                ["http://localhost:5173", "http://127.0.0.1:5173"],
            ),
            max_json_body_bytes=_env_int("MACCLUSTER_MAX_JSON_BODY_BYTES", 10 * 1024 * 1024),
            max_artifact_bytes=_env_int("MACCLUSTER_MAX_ARTIFACT_BYTES", 20 * 1024 * 1024 * 1024),
            rate_limit_per_min=_env_int("MACCLUSTER_RATE_LIMIT_PER_MIN", 600),
            log_level=os.getenv("MACCLUSTER_LOG_LEVEL", "INFO").strip(),
            log_json=_env_bool("MACCLUSTER_LOG_JSON", False),
            heartbeat_interval_sec=_env_float("MACCLUSTER_HEARTBEAT_INTERVAL_SEC", 5.0),
            degraded_after_sec=_env_float("MACCLUSTER_DEGRADED_AFTER_SEC", 15.0),
            offline_after_sec=_env_float("MACCLUSTER_OFFLINE_AFTER_SEC", 35.0),
            job_lease_timeout_sec=_env_int("MACCLUSTER_JOB_LEASE_TIMEOUT_SEC", 120),
            memory_safety_margin_mb=_env_int("MACCLUSTER_MEMORY_SAFETY_MARGIN_MB", 2048),
            memory_safety_ratio=_env_float("MACCLUSTER_MEMORY_SAFETY_RATIO", 0.15),
            min_disk_free_mb=_env_int("MACCLUSTER_MIN_DISK_FREE_MB", 1024),
            ai_provider=os.getenv("MACCLUSTER_AI_PROVIDER", "ollama").strip().lower(),
            ollama_base_url=os.getenv("MACCLUSTER_OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
            .strip()
            .rstrip("/"),
            default_model=os.getenv("MACCLUSTER_DEFAULT_MODEL", DEFAULT_MODEL).strip(),
            ai_timeout_sec=_env_float("MACCLUSTER_AI_TIMEOUT_SEC", 120.0),
            dashboard_dist_dir=default_dist if default_dist.is_dir() else None,
        )
