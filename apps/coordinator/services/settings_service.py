"""Runtime-configurable cluster settings persisted in SQLite."""

from __future__ import annotations

from datetime import UTC, datetime

from maccluster_protocol import SchedulerWeights, SettingsPayload

from ..core.config import CoordinatorConfig
from ..database.models import SettingsKV
from ..database.session import Database
from ..scheduler.engine import SchedulerPolicy

SETTINGS_KEY = "cluster_settings"


class SettingsService:
    def __init__(self, db: Database, config: CoordinatorConfig) -> None:
        self.db = db
        self.config = config

    def get(self) -> SettingsPayload:
        defaults = SettingsPayload(
            heartbeat_interval_sec=self.config.heartbeat_interval_sec,
            degraded_after_sec=self.config.degraded_after_sec,
            offline_after_sec=self.config.offline_after_sec,
            job_lease_timeout_sec=self.config.job_lease_timeout_sec,
            memory_safety_margin_mb=self.config.memory_safety_margin_mb,
            memory_safety_ratio=self.config.memory_safety_ratio,
            min_disk_free_mb=self.config.min_disk_free_mb,
            ai_provider=self.config.ai_provider,
            ollama_base_url=self.config.ollama_base_url,
            default_model=self.config.default_model,
            scheduler_weights=SchedulerWeights(),
        )
        with self.db.session() as sess:
            row = sess.get(SettingsKV, SETTINGS_KEY)
            if row is None:
                return defaults
            return SettingsPayload.model_validate(row.value_json)

    def update(self, payload: SettingsPayload) -> SettingsPayload:
        if payload.offline_after_sec <= payload.degraded_after_sec:
            raise ValueError("offline_after_sec must be greater than degraded_after_sec")
        with self.db.session() as sess:
            row = sess.get(SettingsKV, SETTINGS_KEY)
            data = payload.model_dump()
            now = datetime.now(UTC)
            if row is None:
                sess.add(SettingsKV(key=SETTINGS_KEY, value_json=data, updated_at=now))
            else:
                row.value_json = data
                row.updated_at = now
        return payload

    def scheduler_policy(self) -> SchedulerPolicy:
        s = self.get()
        return SchedulerPolicy(
            memory_safety_margin_mb=s.memory_safety_margin_mb,
            memory_safety_ratio=s.memory_safety_ratio,
            min_disk_free_mb=s.min_disk_free_mb,
            weights=s.scheduler_weights,
        )
