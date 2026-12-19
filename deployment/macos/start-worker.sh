#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DISPLAY_NAME="${MACCLUSTER_WORKER_DISPLAY_NAME:-$(scutil --get ComputerName 2>/dev/null || hostname)}"
COORDINATOR_URL="${MACCLUSTER_COORDINATOR_URL:-http://127.0.0.1:8780}"
DATA_DIR="${MACCLUSTER_WORKER_DATA_DIR:-$HOME/.maccluster/worker}"
ARGS=(--coordinator-url "$COORDINATOR_URL" --data-dir "$DATA_DIR" --display-name "$DISPLAY_NAME")

if [ -n "${MACCLUSTER_CA_CERT:-}" ]; then
  ARGS+=(--ca-cert "$MACCLUSTER_CA_CERT")
fi

exec uv run maccluster-worker "${ARGS[@]}" run
