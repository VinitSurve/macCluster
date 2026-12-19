"""Authentication, RBAC scopes, rate limiting, and security helpers."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status
from maccluster_common.constants import ADMIN_TOKEN_PREFIX
from maccluster_common.logging import get_logger
from maccluster_common.security import generate_token, hash_secret, write_secret_file
from maccluster_protocol import ErrorCode, RoleScope
from sqlalchemy import select

from ..database.models import AdminCredential, NodeRecord
from ..database.session import Database
from .config import CoordinatorConfig

logger = get_logger(__name__)


@dataclass(frozen=True)
class AuthPrincipal:
    role: RoleScope
    actor: str
    node_id: str | None = None


def bootstrap_admin_credential(db: Database, config: CoordinatorConfig) -> None:
    """Ensure at least one active admin credential hash exists in SQLite (never logs secret)."""
    with db.session() as sess:
        if config.admin_token_env:
            if len(config.admin_token_env) < 16:
                raise ValueError("MACCLUSTER_ADMIN_TOKEN must be at least 16 characters")
            tok_hash = hash_secret(config.admin_token_env)
            existing = sess.scalar(
                select(AdminCredential).where(AdminCredential.token_hash == tok_hash)
            )
            if existing is None:
                sess.add(
                    AdminCredential(
                        cred_id=f"env-{uuid.uuid4().hex[:8]}",
                        label="env-configured",
                        token_hash=tok_hash,
                        revoked=False,
                    )
                )
            logger.info("Admin credential initialized from MACCLUSTER_ADMIN_TOKEN environment variable")
            return

        active = sess.scalar(
            select(AdminCredential).where(AdminCredential.revoked.is_(False)).limit(1)
        )
        if active is not None:
            return

        raw_token = generate_token(ADMIN_TOKEN_PREFIX, nbytes=32)
        sess.add(
            AdminCredential(
                cred_id=f"init-{uuid.uuid4().hex[:8]}",
                label="initial-local-admin",
                token_hash=hash_secret(raw_token),
                revoked=False,
            )
        )
        write_secret_file(config.admin_token_file, raw_token)
        logger.info(
            "Generated initial admin token and saved once to %s (mode 0600). Secret not logged.",
            config.admin_token_file,
        )


def resolve_token_principal(db: Database, raw_token: str | None) -> AuthPrincipal | None:
    """Validate bearer token against hashed admin credentials and non-revoked worker nodes."""
    if not raw_token or len(raw_token) < 12:
        return None
    tok_hash = hash_secret(raw_token)
    with db.session() as sess:
        admin = sess.scalar(
            select(AdminCredential).where(
                AdminCredential.token_hash == tok_hash,
                AdminCredential.revoked.is_(False),
            )
        )
        if admin is not None:
            return AuthPrincipal(role=RoleScope.ADMIN, actor=f"admin:{admin.cred_id}")

        node = sess.scalar(
            select(NodeRecord).where(
                NodeRecord.token_hash == tok_hash,
                NodeRecord.revoked.is_(False),
            )
        )
        if node is not None:
            return AuthPrincipal(
                role=RoleScope.WORKER,
                actor=f"worker:{node.node_id}",
                node_id=node.node_id,
            )
    return None


def _extract_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_tok = request.cookies.get("maccluster_session")
    if cookie_tok:
        return cookie_tok.strip()
    return None


def get_principal(request: Request) -> AuthPrincipal:
    state = request.app.state.ctx
    token = _extract_token(request)
    principal = resolve_token_principal(state.db, token)
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": ErrorCode.UNAUTHORIZED, "message": "Invalid or missing bearer token"},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def require_admin(principal: AuthPrincipal = Depends(get_principal)) -> AuthPrincipal:
    if principal.role != RoleScope.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": ErrorCode.FORBIDDEN, "message": "Admin scope required"},
        )
    return principal


def require_worker(principal: AuthPrincipal = Depends(get_principal)) -> AuthPrincipal:
    if principal.role != RoleScope.WORKER or not principal.node_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": ErrorCode.FORBIDDEN, "message": "Worker scope required"},
        )
    return principal


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, limit_per_minute: int = 600) -> None:
        self.limit = limit_per_minute
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits.get(key)
            if bucket is None:
                self._hits[key] = [now]
                return True
            bucket = [t for t in bucket if t > cutoff]
            if len(bucket) >= self.limit:
                self._hits[key] = bucket
                return False
            bucket.append(now)
            self._hits[key] = bucket
            return True
