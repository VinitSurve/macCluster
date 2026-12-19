"""Content-addressed SHA-256 artifact store with atomic install and integrity checks."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

from maccluster_common.fs import (
    CHUNK_SIZE,
    check_free_space_bytes,
    ensure_dir,
    safe_join,
    sha256_file,
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\-]+")


class IntegrityError(Exception):
    """Raised when SHA-256 checksum validation fails."""


class InsufficientStorageError(Exception):
    """Raised when free disk space is below the safety threshold."""


def sanitize_name(name: str, max_len: int = 128) -> str:
    cleaned = _SAFE_NAME.sub("_", name.strip()).strip("._")
    return (cleaned or "artifact")[:max_len]


def validate_sha256(digest: str) -> str:
    normalized = digest.lower().strip()
    if not _HEX64.match(normalized):
        raise ValueError(f"Invalid SHA-256 digest: {digest!r}")
    return normalized


class ContentAddressedStore:
    """Stores immutable blobs under `<root>/blobs/<prefix>/<sha256>`."""

    def __init__(self, root: Path, min_free_bytes: int = 256 * 1024 * 1024) -> None:
        self.root = ensure_dir(root)
        self.blobs_dir = ensure_dir(self.root / "blobs")
        self.tmp_dir = ensure_dir(self.root / "tmp")
        self.min_free_bytes = min_free_bytes

    def blob_path(self, digest: str) -> Path:
        h = validate_sha256(digest)
        path: Path = safe_join(self.blobs_dir, h[:2], h)
        return path

    def has(self, digest: str) -> bool:
        try:
            return self.blob_path(digest).is_file()
        except ValueError:
            return False

    def size_of(self, digest: str) -> int | None:
        path = self.blob_path(digest)
        return path.stat().st_size if path.is_file() else None

    def list_hashes(self) -> list[str]:
        hashes: list[str] = []
        if not self.blobs_dir.exists():
            return hashes
        for sub in self.blobs_dir.iterdir():
            if not sub.is_dir():
                continue
            for item in sub.iterdir():
                if item.is_file() and _HEX64.match(item.name):
                    hashes.append(item.name)
        return sorted(hashes)

    def total_used_bytes(self) -> int:
        total = 0
        for h in self.list_hashes():
            sz = self.size_of(h)
            if sz is not None:
                total += sz
        return total

    def available_bytes(self) -> int:
        return int(check_free_space_bytes(self.blobs_dir))

    def ensure_space(self, required_bytes: int) -> None:
        free = self.available_bytes()
        if free < required_bytes + self.min_free_bytes:
            raise InsufficientStorageError(
                f"Need {required_bytes + self.min_free_bytes} free bytes, have {free}"
            )

    def put_bytes(self, data: bytes, expected_sha256: str | None = None) -> tuple[str, int]:
        self.ensure_space(len(data))
        digest = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and digest != validate_sha256(expected_sha256):
            raise IntegrityError(f"Expected {expected_sha256}, computed {digest}")
        dest = self.blob_path(digest)
        if dest.is_file():
            return digest, len(data)
        ensure_dir(dest.parent)
        fd, tmp_name = tempfile.mkstemp(prefix="put-", dir=self.tmp_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, dest)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return digest, len(data)

    def put_stream_sync(
        self,
        chunks: Iterator[bytes],
        expected_sha256: str | None = None,
        max_bytes: int | None = None,
    ) -> tuple[str, int]:
        hasher = hashlib.sha256()
        total = 0
        fd, tmp_name = tempfile.mkstemp(prefix="stream-", dir=self.tmp_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                for chunk in chunks:
                    if not chunk:
                        continue
                    total += len(chunk)
                    if max_bytes is not None and total > max_bytes:
                        raise ValueError(f"Artifact exceeds max_bytes={max_bytes}")
                    self.ensure_space(len(chunk))
                    hasher.update(chunk)
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            digest = hasher.hexdigest()
            if expected_sha256 is not None and digest != validate_sha256(expected_sha256):
                raise IntegrityError(f"Expected {expected_sha256}, computed {digest}")
            dest = self.blob_path(digest)
            ensure_dir(dest.parent)
            if dest.is_file():
                tmp_path.unlink(missing_ok=True)
            else:
                os.replace(tmp_path, dest)
            return digest, total
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    async def put_stream_async(
        self,
        chunks: AsyncIterator[bytes],
        expected_sha256: str | None = None,
        max_bytes: int | None = None,
    ) -> tuple[str, int]:
        hasher = hashlib.sha256()
        total = 0
        fd, tmp_name = tempfile.mkstemp(prefix="astream-", dir=self.tmp_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    total += len(chunk)
                    if max_bytes is not None and total > max_bytes:
                        raise ValueError(f"Artifact exceeds max_bytes={max_bytes}")
                    self.ensure_space(len(chunk))
                    hasher.update(chunk)
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
            digest = hasher.hexdigest()
            if expected_sha256 is not None and digest != validate_sha256(expected_sha256):
                raise IntegrityError(f"Expected {expected_sha256}, computed {digest}")
            dest = self.blob_path(digest)
            ensure_dir(dest.parent)
            if dest.is_file():
                tmp_path.unlink(missing_ok=True)
            else:
                os.replace(tmp_path, dest)
            return digest, total
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def verify(self, digest: str) -> bool:
        h = validate_sha256(digest)
        path = self.blob_path(h)
        if not path.is_file():
            return False
        actual, _ = sha256_file(path)
        return bool(actual == h)

    def delete(self, digest: str) -> bool:
        path = self.blob_path(digest)
        if path.is_file():
            path.unlink()
            return True
        return False

    def iter_range(
        self, digest: str, start: int = 0, end: int | None = None, chunk_size: int = CHUNK_SIZE
    ) -> Iterator[bytes]:
        path = self.blob_path(digest)
        size = path.stat().st_size
        stop = size - 1 if end is None else min(end, size - 1)
        remaining = max(0, stop - start + 1)
        with path.open("rb") as fh:
            fh.seek(start)
            while remaining > 0:
                read_len = min(chunk_size, remaining)
                data = fh.read(read_len)
                if not data:
                    break
                remaining -= len(data)
                yield data
