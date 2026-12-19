"""Cross-platform filesystem, hashing, and atomic I/O helpers."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

CHUNK_SIZE = 1024 * 1024  # 1 MiB


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_join(root: Path, *parts: str) -> Path:
    """Resolve child path under root, raising ValueError on path traversal."""
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"Path traversal detected for parts={parts!r}")
    return candidate


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> tuple[str, int]:
    """Stream file through SHA-256 and return (hex_digest, byte_size)."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def atomic_write_bytes(target: Path, data: bytes, mode: int | None = None) -> None:
    """Atomically write bytes via temp file in same directory + os.replace."""
    ensure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None and os.name == "posix":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(
    target: Path, text: str, encoding: str = "utf-8", mode: int | None = None
) -> None:
    atomic_write_bytes(target, text.encode(encoding), mode=mode)


def check_free_space_bytes(path: Path) -> int:
    """Return available disk space in bytes for path (or its nearest existing parent)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def is_likely_network_path(path: Path) -> bool:
    """Best-effort check to warn against putting SQLite DBs on SMB/NFS shares."""
    raw = str(path)
    if raw.startswith(("\\\\", "//")):
        return True
    lowered = raw.lower()
    return any(lowered.startswith(prefix) for prefix in ("/volumes/smb", "/net/", "/mnt/smb"))
