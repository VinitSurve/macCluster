"""CLI entrypoint for launching the MacCluster AI coordinator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn
from maccluster_common.logging import get_logger

from .core.config import CoordinatorConfig
from .main import create_app

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MacCluster AI Coordinator")
    parser.add_argument("--host", default=None, help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Listen port (default 8780)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Local SSD data directory")
    parser.add_argument("--tls-cert", type=Path, default=None, help="TLS certificate PEM path")
    parser.add_argument("--tls-key", type=Path, default=None, help="TLS private key PEM path")
    parser.add_argument(
        "--allow-insecure-lan",
        action="store_true",
        help="Explicitly allow HTTP binding on non-loopback interface for trusted isolated LAN",
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file path")
    args = parser.parse_args(argv)

    cfg = CoordinatorConfig.from_env(args.env_file)
    if args.host is not None:
        cfg.host = args.host
    if args.port is not None:
        cfg.port = args.port
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir.expanduser().resolve()
    if args.tls_cert is not None:
        cfg.tls_cert = args.tls_cert.expanduser().resolve()
    if args.tls_key is not None:
        cfg.tls_key = args.tls_key.expanduser().resolve()
    if args.allow_insecure_lan:
        cfg.allow_insecure_lan = True

    if (cfg.tls_cert is None) ^ (cfg.tls_key is None):
        print("ERROR: Both --tls-cert and --tls-key must be provided together.", file=sys.stderr)
        return 2

    if not cfg.is_loopback_bind and not cfg.tls_enabled and not cfg.allow_insecure_lan:
        print(
            "REFUSING TO BIND NON-LOOPBACK WITHOUT TLS.\n"
            "Either configure --tls-cert/--tls-key (recommended) or pass --allow-insecure-lan "
            "for a trusted isolated LAN.",
            file=sys.stderr,
        )
        return 2

    if not cfg.is_loopback_bind and not cfg.tls_enabled:
        logger.warning(
            "Binding to %s:%d WITHOUT TLS on trusted LAN (--allow-insecure-lan). "
            "Do not expose this port to the public internet.",
            cfg.host,
            cfg.port,
        )

    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        ssl_certfile=str(cfg.tls_cert) if cfg.tls_cert else None,
        ssl_keyfile=str(cfg.tls_key) if cfg.tls_key else None,
        log_level=cfg.log_level.lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
