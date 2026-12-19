"""Unified content-addressed artifact store and logical model/variant registry."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from maccluster_artifacts import ContentAddressedStore, sanitize_name
from maccluster_protocol import (
    ArtifactMetadata,
    ArtifactType,
    ModelFormat,
    ModelRecordCreate,
    ModelRecordOut,
    ModelVariantCreate,
    ModelVariantOut,
)
from sqlalchemy import desc, select

from ..database.models import ArtifactRecord, ModelRecord, ModelVariantRecord, NodeRecord
from ..database.session import Database, ensure_utc
from .audit_service import AuditService


class ArtifactService:
    def __init__(
        self,
        db: Database,
        store: ContentAddressedStore,
        audit: AuditService,
        max_artifact_bytes: int,
    ) -> None:
        self.db = db
        self.store = store
        self.audit = audit
        self.max_artifact_bytes = max_artifact_bytes

    async def store_upload(
        self,
        name: str,
        artifact_type: ArtifactType,
        chunks: AsyncIterator[bytes],
        actor: str,
        content_type: str = "application/octet-stream",
        model_format: str | None = None,
        expected_sha256: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactMetadata:
        digest, size = await self.store.put_stream_async(
            chunks, expected_sha256=expected_sha256, max_bytes=self.max_artifact_bytes
        )
        now = datetime.now(UTC)
        clean_name = sanitize_name(name)
        with self.db.session() as sess:
            row = sess.get(ArtifactRecord, digest)
            if row is None:
                row = ArtifactRecord(
                    sha256=digest,
                    name=clean_name,
                    artifact_type=artifact_type.value,
                    size_bytes=size,
                    content_type=content_type,
                    model_format=model_format,
                    metadata_json=metadata or {},
                    created_at=now,
                    verified_at=now,
                )
                sess.add(row)
            else:
                row.verified_at = now
            self.audit.record(
                actor=actor,
                action="artifact.uploaded",
                resource_type="artifact",
                resource_id=digest,
                details={"name": clean_name, "type": artifact_type.value, "size_bytes": size},
                session=sess,
            )
            return self._to_out(row, self._node_presence_map(sess))

    def list_artifacts(self, artifact_type: str | None = None) -> list[ArtifactMetadata]:
        with self.db.session() as sess:
            stmt = select(ArtifactRecord).order_by(desc(ArtifactRecord.created_at))
            if artifact_type:
                stmt = stmt.where(ArtifactRecord.artifact_type == artifact_type)
            rows = sess.scalars(stmt).all()
            presence = self._node_presence_map(sess)
            return [self._to_out(r, presence) for r in rows]

    def get_artifact(self, sha256: str) -> ArtifactMetadata | None:
        with self.db.session() as sess:
            row = sess.get(ArtifactRecord, sha256.lower())
            if row is None:
                return None
            return self._to_out(row, self._node_presence_map(sess))

    def verify_artifact(self, sha256: str) -> bool:
        digest = sha256.lower()
        ok = self.store.verify(digest)
        if ok:
            with self.db.session() as sess:
                row = sess.get(ArtifactRecord, digest)
                if row is not None:
                    row.verified_at = datetime.now(UTC)
        return ok

    def delete_artifact(self, sha256: str, actor: str) -> bool:
        digest = sha256.lower()
        with self.db.session() as sess:
            row = sess.get(ArtifactRecord, digest)
            if row is None:
                return False
            sess.delete(row)
            self.audit.record(
                actor=actor,
                action="artifact.deleted",
                resource_type="artifact",
                resource_id=digest,
                session=sess,
            )
        self.store.delete(digest)
        return True

    def blob_path(self, sha256: str) -> Path:
        return self.store.blob_path(sha256)

    def _node_presence_map(self, sess: Any) -> dict[str, list[str]]:
        presence: dict[str, list[str]] = {}
        for node in sess.scalars(select(NodeRecord)).all():
            for h in node.cached_artifact_hashes or []:
                presence.setdefault(h, []).append(node.node_id)
        return presence

    def _to_out(self, r: ArtifactRecord, presence: dict[str, list[str]]) -> ArtifactMetadata:
        return ArtifactMetadata(
            sha256=r.sha256,
            name=r.name,
            artifact_type=ArtifactType(r.artifact_type),
            size_bytes=r.size_bytes,
            content_type=r.content_type,
            model_format=r.model_format,
            metadata=dict(r.metadata_json or {}),
            created_at=ensure_utc(r.created_at) or datetime.now(UTC),
            verified_at=ensure_utc(r.verified_at),
            present_on_nodes=sorted(presence.get(r.sha256, [])),
        )

    # ── Logical Models & Physical Variants ───────────────────────────────────

    def create_model(self, req: ModelRecordCreate, actor: str) -> ModelRecordOut:
        model_id = f"mdl_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC)
        with self.db.session() as sess:
            existing = sess.scalar(
                select(ModelRecord).where(ModelRecord.logical_name == req.logical_name)
            )
            if existing is not None:
                raise ValueError(f"Logical model {req.logical_name!r} already exists")
            row = ModelRecord(
                model_id=model_id,
                logical_name=req.logical_name,
                family=req.family,
                parameter_size=req.parameter_size,
                description=req.description,
                capabilities=req.capabilities,
                recommended_ram_mb=req.recommended_ram_mb,
                created_at=now,
            )
            sess.add(row)
            self.audit.record(
                actor=actor,
                action="model.created",
                resource_type="model",
                resource_id=model_id,
                details={"logical_name": req.logical_name},
                session=sess,
            )
            return ModelRecordOut(
                model_id=model_id,
                created_at=now,
                variants=[],
                **req.model_dump(),
            )

    def add_variant(self, model_id: str, req: ModelVariantCreate, actor: str) -> ModelVariantOut:
        variant_id = f"var_{uuid.uuid4().hex[:10]}"
        with self.db.session() as sess:
            model = sess.get(ModelRecord, model_id)
            if model is None:
                raise KeyError("Model not found")
            if req.artifact_sha256 and sess.get(ArtifactRecord, req.artifact_sha256.lower()) is None:
                raise ValueError("Referenced artifact_sha256 does not exist")
            row = ModelVariantRecord(
                variant_id=variant_id,
                model_id=model_id,
                variant_name=req.variant_name,
                model_format=req.model_format.value,
                runtime=req.runtime,
                quantization=req.quantization,
                context_length=req.context_length,
                artifact_sha256=req.artifact_sha256.lower() if req.artifact_sha256 else None,
                size_bytes=req.size_bytes,
                min_ram_mb=req.min_ram_mb,
            )
            sess.add(row)
            self.audit.record(
                actor=actor,
                action="model_variant.created",
                resource_type="model_variant",
                resource_id=variant_id,
                details={"model_id": model_id, "variant": req.variant_name, "format": req.model_format.value},
                session=sess,
            )
            return ModelVariantOut(
                variant_id=variant_id,
                model_id=model_id,
                available_on_nodes=[],
                **req.model_dump(),
            )

    def list_models(self) -> list[ModelRecordOut]:
        with self.db.session() as sess:
            models = sess.scalars(select(ModelRecord).order_by(ModelRecord.logical_name)).all()
            variants = sess.scalars(select(ModelVariantRecord)).all()
            nodes = sess.scalars(select(NodeRecord)).all()
            presence = self._node_presence_map(sess)

            # Match Ollama-reported models onto logical names too
            ollama_by_name: dict[str, list[str]] = {}
            for node in nodes:
                for m in node.local_models or []:
                    mname = str(m.get("name", "")).lower()
                    if mname:
                        ollama_by_name.setdefault(mname, []).append(node.node_id)

            by_model: dict[str, list[ModelVariantOut]] = {}
            for v in variants:
                avail: set[str] = set()
                if v.artifact_sha256:
                    avail.update(presence.get(v.artifact_sha256, []))
                avail.update(ollama_by_name.get(v.variant_name.lower(), []))
                by_model.setdefault(v.model_id, []).append(
                    ModelVariantOut(
                        variant_id=v.variant_id,
                        model_id=v.model_id,
                        variant_name=v.variant_name,
                        model_format=ModelFormat(v.model_format),
                        runtime=v.runtime,
                        quantization=v.quantization,
                        context_length=v.context_length,
                        artifact_sha256=v.artifact_sha256,
                        size_bytes=v.size_bytes,
                        min_ram_mb=v.min_ram_mb,
                        available_on_nodes=sorted(avail),
                    )
                )

            return [
                ModelRecordOut(
                    model_id=m.model_id,
                    logical_name=m.logical_name,
                    family=m.family,
                    parameter_size=m.parameter_size,
                    description=m.description,
                    capabilities=list(m.capabilities or []),
                    recommended_ram_mb=m.recommended_ram_mb,
                    created_at=ensure_utc(m.created_at) or datetime.now(UTC),
                    variants=by_model.get(m.model_id, []),
                )
                for m in models
            ]

    def sync_discovered_ollama_models(self, discovered: list[dict[str, Any]]) -> int:
        """Register discovered local Ollama models idempotently without pulling or duplicating files."""
        added = 0
        with self.db.session() as sess:
            for item in discovered:
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                details = item.get("details") or {}
                existing = sess.scalar(
                    select(ModelRecord).where(ModelRecord.logical_name == name)
                )
                size_bytes = int(item.get("size") or 0)
                est_ram_mb = max(1024, int((size_bytes / (1024 * 1024)) * 1.35)) if size_bytes else 4096
                if existing is None:
                    mdl = ModelRecord(
                        model_id=f"mdl_{uuid.uuid4().hex[:10]}",
                        logical_name=name,
                        family=details.get("family"),
                        parameter_size=details.get("parameter_size"),
                        description=f"Locally discovered via Ollama ({details.get('quantization_level') or 'unknown quant'}).",
                        capabilities=list(item.get("capabilities") or []),
                        recommended_ram_mb=est_ram_mb,
                        created_at=datetime.now(UTC),
                    )
                    sess.add(mdl)
                    sess.flush()
                    fmt = str(details.get("format") or "gguf").lower()
                    if fmt not in {e.value for e in ModelFormat}:
                        fmt = ModelFormat.OTHER.value
                    sess.add(
                        ModelVariantRecord(
                            variant_id=f"var_{uuid.uuid4().hex[:10]}",
                            model_id=mdl.model_id,
                            variant_name=name,
                            model_format=fmt,
                            runtime="ollama",
                            quantization=details.get("quantization_level"),
                            context_length=details.get("context_length"),
                            size_bytes=size_bytes,
                            min_ram_mb=est_ram_mb,
                        )
                    )
                    added += 1
        return added
