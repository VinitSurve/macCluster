"""CLI entrypoint for the MacCluster AI worker agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from maccluster_common.logging import configure_logging

from ..discovery.hardware import discover_hardware
from .agent import WorkerAgent, WorkerConfig, enroll_worker
from .state import WorkerStateStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MacCluster AI Worker Agent")
    parser.add_argument("--coordinator-url", default=None, help="Coordinator base URL")
    parser.add_argument("--data-dir", type=Path, default=None, help="Worker state/cache directory")
    parser.add_argument("--display-name", default=None, help="Human-readable node display name")
    parser.add_argument("--max-concurrent", type=int, default=None, help="Max concurrent jobs")
    parser.add_argument("--ca-cert", type=Path, default=None, help="CA cert PEM for self-signed TLS")
    parser.add_argument("--ollama-url", default=None, help="Local Ollama endpoint URL")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--json-logs", action="store_true")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("discover", help="Print detected hardware and local AI runtimes as JSON")

    enroll_p = sub.add_parser("enroll", help="Enroll worker with coordinator using an enrollment token")
    enroll_p.add_argument(
        "--token",
        default=None,
        help="Enrollment token (prefer MACCLUSTER_ENROLLMENT_TOKEN env var to avoid shell history)",
    )

    sub.add_parser("run", help="Run the worker agent loop")
    sub.add_parser("status", help="Show local enrollment status (without printing secrets)")

    args = parser.parse_args(argv)
    configure_logging(args.log_level, json_format=args.json_logs)

    cfg = WorkerConfig.from_env()
    if args.coordinator_url:
        cfg.coordinator_url = args.coordinator_url.rstrip("/")
    if args.data_dir:
        cfg.data_dir = args.data_dir.expanduser().resolve()
    if args.display_name:
        cfg.display_name = args.display_name
    if args.max_concurrent is not None:
        cfg.max_concurrent_jobs = args.max_concurrent
    if args.ca_cert:
        cfg.ca_cert = args.ca_cert.expanduser().resolve()
    if args.ollama_url:
        cfg.ollama_url = args.ollama_url.rstrip("/")

    if args.command == "discover":
        hw, models = discover_hardware(ollama_url=cfg.ollama_url, data_dir=cfg.data_dir)
        print(
            json.dumps(
                {
                    "hardware": hw.model_dump(mode="json"),
                    "local_models": [m.model_dump(mode="json") for m in models],
                },
                indent=2,
            )
        )
        return 0

    store = WorkerStateStore(cfg.data_dir)

    if args.command == "status":
        ident = store.load_credentials()
        if ident is None:
            print(json.dumps({"enrolled": False, "data_dir": str(cfg.data_dir)}, indent=2))
            return 1
        spooled = len(store.list_spooled_results())
        print(
            json.dumps(
                {
                    "enrolled": True,
                    "node_id": ident.node_id,
                    "display_name": ident.display_name,
                    "coordinator_url": ident.coordinator_url,
                    "spooled_results_pending": spooled,
                    "data_dir": str(cfg.data_dir),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "enroll":
        token = args.token or os.getenv("MACCLUSTER_ENROLLMENT_TOKEN", "").strip()
        if not token:
            print(
                "ERROR: Provide enrollment token via MACCLUSTER_ENROLLMENT_TOKEN env var or --token.",
                file=sys.stderr,
            )
            return 2
        enroll_worker(cfg, token)
        return 0

    if args.command == "run":
        ident = store.load_credentials()
        if ident is None:
            print(
                "ERROR: Worker is not enrolled yet. Run `maccluster-worker enroll` first.",
                file=sys.stderr,
            )
            return 2
        if args.coordinator_url:
            ident.coordinator_url = cfg.coordinator_url
        agent = WorkerAgent(cfg, ident)
        agent.run()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
