#!/usr/bin/env bash
set -euo pipefail

# Start MacCluster AI Coordinator on macOS for trusted LAN multi-node access.
# Usage:
#   ./deployment/macos/start-coordinator.sh              # loopback only (safe default)
#   LAN_MODE=1 ./deployment/macos/start-coordinator.sh   # LAN HTTP (explicit opt-in)
#   TLS_DIR=~/.maccluster/certs LAN_MODE=1 ./deployment/macos/start-coordinator.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

PORT="${MACCLUSTER_PORT:-8780}"
DATA_DIR="${MACCLUSTER_DATA_DIR:-$HOME/.maccluster/coordinator}"
ARGS=(--port "$PORT" --data-dir "$DATA_DIR")

if [ "${LAN_MODE:-0}" = "1" ]; then
  ARGS+=(--host "0.0.0.0")
  if [ -n "${TLS_DIR:-}" ] && [ -f "${TLS_DIR}/coordinator.crt" ] && [ -f "${TLS_DIR}/coordinator.key" ]; then
    ARGS+=(--tls-cert "${TLS_DIR}/coordinator.crt" --tls-key "${TLS_DIR}/coordinator.key")
  else
    ARGS+=(--allow-insecure-lan)
  fi
else
  ARGS+=(--host "127.0.0.1")
fi

exec uv run maccluster-coordinator "${ARGS[@]}"
