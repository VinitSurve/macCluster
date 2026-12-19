"""Structured logging with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9_\-\.=]{8,}", re.IGNORECASE)
_TOKEN_PREFIX_PATTERN = re.compile(r"(mc[awe]_)[A-Za-z0-9_\-]{8,}")
_KV_SECRET_PATTERN = re.compile(
    r"((?:token|secret|password|authorization|api[_-]?key)\s*[:=]\s*['\"]?)([^'\"\s,}]+)",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Scrub bearer tokens, MacCluster prefixed tokens, and key=value secrets from logs."""
    out = _BEARER_PATTERN.sub(r"\1[REDACTED]", text)
    out = _TOKEN_PREFIX_PATTERN.sub(r"\1[REDACTED]", out)
    out = _KV_SECRET_PATTERN.sub(r"\1[REDACTED]", out)
    return out


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_secrets(record.getMessage()),
        }
        for key in ("node_id", "job_id", "request_id", "event", "component"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class _ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        msg = redact_secrets(record.getMessage())
        extras: list[str] = []
        for key in ("node_id", "job_id", "event"):
            if hasattr(record, key):
                extras.append(f"{key}={getattr(record, key)}")
        suffix = f" [{' '.join(extras)}]" if extras else ""
        base = f"{ts} {record.levelname:<7} {record.name}: {msg}{suffix}"
        if record.exc_info:
            base += "\n" + redact_secrets(self.formatException(record.exc_info))
        return base


def configure_logging(level: str = "INFO", json_format: bool = False) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(_RedactingFilter())
    handler.setFormatter(_JsonFormatter() if json_format else _ConsoleFormatter())
    root.addHandler(handler)

    # Reduce overly noisy HTTP logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
