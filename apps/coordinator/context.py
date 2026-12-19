"""Shared coordinator application context."""

from __future__ import annotations

from dataclasses import dataclass

from maccluster_artifacts import ContentAddressedStore
from maccluster_workloads import WorkloadRegistry

from .core.config import CoordinatorConfig
from .database.session import Database
from .services.artifact_service import ArtifactService
from .services.audit_service import AuditService
from .services.job_service import JobService
from .services.node_service import NodeService
from .services.ollama_service import (
    AiAssistantService,
    DisabledOfflineProvider,
    ModelProvider,
    OllamaProvider,
)
from .services.settings_service import SettingsService
from .services.training_service import TrainingService
from .services.ws_hub import WebSocketHub


@dataclass
class CoordinatorContext:
    config: CoordinatorConfig
    db: Database
    settings: SettingsService
    audit: AuditService
    nodes: NodeService
    jobs: JobService
    artifacts: ArtifactService
    store: ContentAddressedStore
    workloads: WorkloadRegistry
    ws_hub: WebSocketHub
    ai_provider: ModelProvider
    ai_assistant: AiAssistantService
    training: TrainingService

    @classmethod
    def build(
        cls,
        config: CoordinatorConfig,
        workloads: WorkloadRegistry | None = None,
        ai_provider: ModelProvider | None = None,
    ) -> CoordinatorContext:
        from maccluster_workloads import build_default_registry

        db = Database(config.db_path)
        db.create_schema()
        settings = SettingsService(db, config)
        audit = AuditService(db)
        nodes = NodeService(db, settings, audit)
        wl = workloads or build_default_registry()
        jobs = JobService(db, settings, nodes, audit, wl)
        store = ContentAddressedStore(
            config.artifacts_dir,
            min_free_bytes=config.min_disk_free_mb * 1024 * 1024,
        )
        artifacts = ArtifactService(db, store, audit, max_artifact_bytes=config.max_artifact_bytes)
        ws_hub = WebSocketHub()

        s = settings.get()
        if ai_provider is None:
            if s.ai_provider == "offline":
                provider: ModelProvider = DisabledOfflineProvider()
            else:
                provider = OllamaProvider(s.ollama_base_url, timeout_sec=config.ai_timeout_sec)
        else:
            provider = ai_provider
        ai_assistant = AiAssistantService(provider, s.default_model)
        training = TrainingService(db, audit)

        return cls(
            config=config,
            db=db,
            settings=settings,
            audit=audit,
            nodes=nodes,
            jobs=jobs,
            artifacts=artifacts,
            store=store,
            workloads=wl,
            ws_hub=ws_hub,
            ai_provider=provider,
            ai_assistant=ai_assistant,
            training=training,
        )

    def refresh_ai_provider(self) -> None:
        s = self.settings.get()
        if s.ai_provider == "offline":
            self.ai_provider = DisabledOfflineProvider()
        else:
            self.ai_provider = OllamaProvider(
                s.ollama_base_url, timeout_sec=self.config.ai_timeout_sec
            )
        self.ai_assistant = AiAssistantService(self.ai_provider, s.default_model)
