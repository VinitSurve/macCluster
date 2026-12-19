"""Local content-addressed worker cache with resumable download, SHA-256 verify, and LRU eviction."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import httpx
from maccluster_artifacts import ContentAddressedStore, IntegrityError
from maccluster_artifacts.store import validate_sha256
from maccluster_common.fs import ensure_dir, sha256_file
from maccluster_common.logging import get_logger

logger = get_logger(__name__)


class WorkerArtifactCache:
    def __init__(
        self,
        cache_dir: Path,
        max_cache_bytes: int = 10 * 1024 * 1024 * 1024,
        min_free_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.store = ContentAddressedStore(cache_dir, min_free_bytes=min_free_bytes)
        self.parts_dir = ensure_dir(cache_dir / "parts")
        self.max_cache_bytes = max_cache_bytes

    def list_hashes(self) -> list[str]:
        return self.store.list_hashes()

    def used_bytes(self) -> int:
        return self.store.total_used_bytes()

    def available_bytes(self) -> int:
        return self.store.available_bytes()

    def touch(self, sha256: str) -> None:
        path = self.store.blob_path(sha256)
        if path.is_file():
            now = time.time()
            os.utime(path, (now, now))

    def evict_if_needed(self, incoming_bytes: int = 0) -> list[str]:
        """Evict least-recently-used cached artifacts until total used <= max_cache_bytes."""
        evicted: list[str] = []
        target = max(0, self.max_cache_bytes - incoming_bytes)
        entries: list[tuple[float, str, int, Path]] = []
        for h in self.store.list_hashes():
            p = self.store.blob_path(h)
            if p.is_file():
                st = p.stat()
                entries.append((st.st_atime, h, st.st_size, p))
        total = sum(e[2] for e in entries)
        if total <= target:
            return evicted
        entries.sort(key=lambda e: e[0])
        for _, h, sz, p in entries:
            if total <= target:
                break
            p.unlink(missing_ok=True)
            total -= sz
            evicted.append(h)
            logger.info("Evicted cached artifact %s (%d bytes)", h[:12], sz)
        return evicted

    def ensure_cached(
        self,
        sha256: str,
        coordinator_url: str,
        worker_token: str,
        verify_ca: str | bool = True,
    ) -> Path:
        digest = validate_sha256(sha256)
        if self.store.has(digest):
            if self.store.verify(digest):
                self.touch(digest)
                return self.store.blob_path(digest)
            logger.warning("Corrupt cached artifact %s detected; removing and re-downloading", digest[:12])
            self.store.delete(digest)

        part_path = self.parts_dir / f"{digest}.part"
        existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
        url = f"{coordinator_url.rstrip('/')}/api/v1/artifacts/{digest}/download"
        headers = {"Authorization": f"Bearer {worker_token}"}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        with httpx.Client(timeout=120.0, verify=verify_ca) as client, client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416:
                # Part file already full or stale — restart cleanly
                part_path.unlink(missing_ok=True)
                existing_bytes = 0
                headers.pop("Range", None)
                with client.stream("GET", url, headers=headers) as retry_resp:
                    retry_resp.raise_for_status()
                    with part_path.open("wb") as fh:
                        for chunk in retry_resp.iter_bytes(chunk_size=1024 * 1024):
                            fh.write(chunk)
            else:
                resp.raise_for_status()
                total_hint = int(resp.headers.get("content-length") or 0)
                self.evict_if_needed(incoming_bytes=total_hint)
                self.store.ensure_space(total_hint)
                mode = "ab" if resp.status_code == 206 else "wb"
                with part_path.open(mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())

        actual, _ = sha256_file(part_path)
        if actual != digest:
            part_path.unlink(missing_ok=True)
            raise IntegrityError(f"Downloaded artifact {digest[:12]} failed SHA-256 verification (got {actual[:12]})")

        dest = self.store.blob_path(digest)
        ensure_dir(dest.parent)
        os.replace(part_path, dest)
        return dest

    def put_bytes(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        self.evict_if_needed(incoming_bytes=len(data))
        stored, _ = self.store.put_bytes(data, expected_sha256=digest)
        return stored
