#!/usr/bin/env bash
set -euo pipefail

# One-command local development startup for MacCluster AI (loopback only).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

HOST="${MACCLUSTER_HOST:-127.0.0.1}"
PORT="${MACCLUSTER_PORT:-8780}"
DATA_DIR="${MACCLUSTER_DATA_DIR:-$HOME/.maccluster/coordinator}"

if [ ! -d ".venv" ]; then
  echo "Syncing Python environment with uv..."
  uv sync
fi

if [ ! -d "apps/dashboard/dist" ]; then
  echo "Building React dashboard..."
  (cd apps/dashboard && npm ci && npm run build)
fi

echo "Starting MacCluster AI Coordinator on http://${HOST}:${PORT}"
echo "Admin token path (after first boot): ${DATA_DIR}/admin.token"
exec uv run maccluster-coordinator --host "$HOST" --port "$PORT" --data-dir "$DATA_DIR"
