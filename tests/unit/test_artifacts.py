"""Unit tests for content-addressed artifact storage and worker LRU cache."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from maccluster_artifacts import ContentAddressedStore, IntegrityError
from maccluster_common.fs import safe_join
from maccluster_worker.cache.manager import WorkerArtifactCache


def test_store_put_verify_range_and_corruption(tmp_path: Path) -> None:
    store = ContentAddressedStore(tmp_path / "store", min_free_bytes=1024)
    data = b"0123456789abcdef" * 100
    digest, size = store.put_bytes(data)
    assert digest == hashlib.sha256(data).hexdigest()
    assert size == len(data)
    assert store.verify(digest) is True

    # Range slice check
    sliced = b"".join(store.iter_range(digest, start=10, end=25))
    assert sliced == data[10:26]

    # Wrong expected hash rejected
    with pytest.raises(IntegrityError):
        store.put_bytes(b"tampered", expected_sha256=digest)

    # On-disk corruption caught
    blob = store.blob_path(digest)
    blob.write_bytes(b"corrupted" + data[9:])
    assert store.verify(digest) is False


def test_safe_join_blocks_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        safe_join(tmp_path, "..", "etc", "passwd")


def test_worker_cache_lru_eviction(tmp_path: Path) -> None:
    cache = WorkerArtifactCache(tmp_path / "cache", max_cache_bytes=250, min_free_bytes=0)
    h1 = cache.put_bytes(b"a" * 100)
    h2 = cache.put_bytes(b"b" * 100)
    # Age h1 so h1 is evicted first
    p1 = cache.store.blob_path(h1)
    os.utime(p1, (1000, 1000))
    h3 = cache.put_bytes(b"c" * 100)
    assert not cache.store.has(h1)
    assert cache.store.has(h2)
    assert cache.store.has(h3)
