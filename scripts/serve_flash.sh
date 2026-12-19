#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5000}"
GPUS="${GPUS:-0}"
CORE_ROOT="${FLARE_CORE_ROOT:-$HOME/.cache/flare/cores/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-3}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-throughput}"
MEMORY_LIMIT="${MEMORY_LIMIT:-112G}"
KV_CACHE_LIMIT="${KV_CACHE_LIMIT:-memory}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw}"
FLARE_ROOT="${FLARE_ROOT:-$HOME/mistral5-flash-exl3-flare}"
FLARE_BIN="${FLARE_BIN:-$FLARE_ROOT/hyperflare/flare-cli/target/release/flare}"

if [[ -n "${FLARE_PACKAGE:-}" ]]; then
  PACKAGE="$FLARE_PACKAGE"
else
  PACKAGE="$(ls -dt "$CORE_ROOT"/*/model.safetensors 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$PACKAGE" || ! -f "$PACKAGE" ]]; then
  echo "ERROR: No exported model.safetensors found under $CORE_ROOT" >&2
  exit 1
fi

EXTRA=()
if [[ -n "${EXTRA_FLARE_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA=(${EXTRA_FLARE_ARGS})
fi

echo "=== Serving Mistral 5 Flash EXL3 via pure-Rust flare run on $HOST:$PORT ==="
echo "  package=$PACKAGE mtp=${MTP_DRAFT_TOKENS} memory_limit=${MEMORY_LIMIT}"
exec systemd-run --user --wait --pipe --collect \
  --property=LimitMEMLOCK=infinity \
  "$FLARE_BIN" run "$PACKAGE" \
    --offline \
    --gpus "$GPUS" \
    --host "$HOST" \
    --port "$PORT" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --scheduler-policy "$SCHEDULER_POLICY" \
    --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
    --memory-limit "$MEMORY_LIMIT" \
    --kv-cache-limit "$KV_CACHE_LIMIT" \
    --kv-cache-extend off \
    "${EXTRA[@]}"
