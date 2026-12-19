"""Cryptographic token generation, hashing, and secret file persistence."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

from .fs import atomic_write_text
from .logging import redact_secrets

__all__ = [
    "constant_time_equals",
    "generate_token",
    "hash_secret",
    "redact_secrets",
    "write_secret_file",
]


def generate_token(prefix: str = "", nbytes: int = 32) -> str:
    """Generate a CSPRNG URL-safe token with optional type prefix."""
    return f"{prefix}{secrets.token_urlsafe(nbytes)}"


def hash_secret(secret: str) -> str:
    """Return SHA-256 hex digest of a high-entropy bearer/enrollment token."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def write_secret_file(path: Path, secret: str) -> None:
    """Write a secret atomically with owner-only permissions on POSIX."""
    atomic_write_text(path, secret + "\n", mode=0o600)
    if os.name == "posix":
        os.chmod(path, 0o600)
