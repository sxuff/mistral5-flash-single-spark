#!/usr/bin/env bash
set -euo pipefail

ROOT="${FLARE_ROOT:-$HOME/mistral5-flash-exl3-flare}"
VENV_PY="${VENV_PY:-$ROOT/.venv/bin/python}"
MODEL_DIR="${FLASH_MODEL_DIR:-$HOME/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw}"
REPO_ID="${FLARE_REPO_ID:-tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw}"
GPUS="${GPUS:-0}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-2}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-1}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-2048}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-3}"
SPEC_CAPACITY="${SPECULATIVE_TOKEN_CAPACITY:-16}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-off}"
COMPILE_WORKERS="${COMPILE_WORKERS:-1}"
NO_COMPILE="${NO_COMPILE:-1}"
PREFILL_MXFP8_MIN_M="${MISTRAL5_EXL3_PREFILL_MXFP8_MIN_M:-128}"
NONROUTED_NVFP4="${MISTRAL5_EXL3_NONROUTED_NVFP4:-1}"
OUTPUT_QUANT="${MISTRAL5_EXL3_OUTPUT_QUANT:-nvfp4}"
MOE_MXFP8_MIN_M="${MISTRAL5_EXL3_MOE_MXFP8_MIN_M:-1024}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-}"
LANGUAGE_ONLY="${LANGUAGE_ONLY:-0}"

# Strict GB10 unified-memory watchdog:
# NVRM pins pages directly without swapping, so abort UNCONDITIONALLY if MemAvailable < 1.0 GiB
# or SwapUsed > 64 MiB for 2 consecutive seconds, using SIGKILL so the box never hard-locks.
WATCHDOG_MIN_AVAIL_KB="${WATCHDOG_MIN_AVAIL_KB:-1048576}"
WATCHDOG_MAX_SWAP_KB="${WATCHDOG_MAX_SWAP_KB:-65536}"

UNIT="m5flash-exl3-export-$$"
WD_PID=""
cleanup() {
  if [[ -n "$WD_PID" ]]; then
    kill "$WD_PID" 2>/dev/null || true
  fi
  systemctl --user stop "${UNIT}.service" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

(
  low=0
  while true; do
    read -r avail swap_tot swap_free < <(awk '/^MemAvailable:/{a=$2} /^SwapTotal:/{st=$2} /^SwapFree:/{sf=$2} END{print a+0, st+0, sf+0}' /proc/meminfo)
    swap_used=$((swap_tot - swap_free))
    if (( swap_used > WATCHDOG_MAX_SWAP_KB || avail < WATCHDOG_MIN_AVAIL_KB )); then
      low=$((low + 1))
      if (( low >= 2 )); then
        echo "[watchdog] ABORTING export (SIGKILL): MemAvailable=${avail}KiB SwapUsed=${swap_used}KiB" >&2
        systemctl --user kill -s SIGKILL "${UNIT}.service" 2>/dev/null || true
        systemctl --user stop "${UNIT}.service" 2>/dev/null || true
        exit 0
      fi
    else
      low=0
    fi
    sleep 1
  done
) &
WD_PID=$!

EXTRA_ARGS=()
if [[ "$LANGUAGE_ONLY" == "1" ]]; then
  EXTRA_ARGS+=(--language-model-only)
else
  EXTRA_ARGS+=(--image-concurrency "$IMAGE_CONCURRENCY")
fi
if [[ "$NO_COMPILE" == "1" ]]; then
  EXTRA_ARGS+=(--no-compile)
fi
if [[ -n "$DRAFT_HEAD_QUANT" ]]; then
  EXTRA_ARGS+=(--draft-head-quantization "$DRAFT_HEAD_QUANT")
fi

echo "=== Exporting Mistral 5 Flash EXL3 ($MODEL_DIR) -> HyperFlare native core ==="
echo "  chunk=${PREFILL_CHUNK_SIZE} max_conc=${MAX_CONCURRENCY} mtp=${MTP_DRAFT_TOKENS} autotune=${AUTOTUNE_EFFORT} no_compile=${NO_COMPILE} nonrouted_nvfp4=${NONROUTED_NVFP4} output_quant=${OUTPUT_QUANT} draft_head=${DRAFT_HEAD_QUANT:-none} min_m=${PREFILL_MXFP8_MIN_M} moe_mxfp8_min_m=${MOE_MXFP8_MIN_M}"

systemd-run --user --unit="$UNIT" --wait --pipe --collect \
  --property=LimitMEMLOCK=infinity \
  --setenv="PYTHONPATH=$ROOT/pyext:$ROOT/hyperflare:$ROOT/recipes:$ROOT/flashinfer/flashinfer/experimental:$ROOT/flashinfer" \
  --setenv="PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:48}" \
  --setenv="MISTRAL5_EXL3_PREFILL_MXFP8_MIN_M=$PREFILL_MXFP8_MIN_M" \
  --setenv="MISTRAL5_EXL3_NONROUTED_NVFP4=$NONROUTED_NVFP4" \
  --setenv="MISTRAL5_EXL3_OUTPUT_QUANT=$OUTPUT_QUANT" \
  --setenv="MISTRAL5_EXL3_MOE_MXFP8_MIN_M=$MOE_MXFP8_MIN_M" \
  --setenv="PYTHONUNBUFFERED=1" \
  "$VENV_PY" -m hyperflare_recipes.cli export "$MODEL_DIR" \
    --repo-id "$REPO_ID" \
    --gpus "$GPUS" \
    --max-concurrency "$MAX_CONCURRENCY" \
    --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
    --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
    --speculative-token-capacity "$SPEC_CAPACITY" \
    --autotune-effort "$AUTOTUNE_EFFORT" \
    --compile-workers "$COMPILE_WORKERS" \
    "${EXTRA_ARGS[@]}" \
    --verbose
