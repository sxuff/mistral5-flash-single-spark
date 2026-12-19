#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD="${1:-help}"
shift || true

ROOT="${FLARE_ROOT:-$HOME/mistral5-flash-exl3-flare}"
VENV_PY="${VENV_PY:-$ROOT/.venv/bin/python}"

case "$CMD" in
  warmup)
    exec systemd-run --user --wait --pipe --collect \
      --property=LimitMEMLOCK=infinity \
      --setenv="PYTHONPATH=$ROOT/pyext:$ROOT/hyperflare:$ROOT/recipes:$ROOT/flashinfer/flashinfer/experimental:$ROOT/flashinfer" \
      --setenv="PYTHONUNBUFFERED=1" \
      "$VENV_PY" "$HERE/scripts/warmup_b12x_cache.py" "$@"
    ;;
  export) exec bash "$HERE/scripts/export_flash.sh" "$@" ;;
  serve)  exec bash "$HERE/scripts/serve_flash.sh" "$@" ;;
  bench)  exec python3 "$HERE/scripts/bench_flash.py" "$@" ;;
  *)
    echo "Usage: ./run.sh {warmup|export|serve|bench}"
    echo "  warmup  Pre-populate b12x autotune cache offline (~20 GiB RAM, 0 OOM risk)"
    echo "  export  Export native HyperFlare core (pass AUTOTUNE_EFFORT=default after warmup)"
    echo "  serve   Launch pure-Rust flare server on http://0.0.0.0:5000 (OpenAI-compatible /v1)"
    echo "  bench   Run x1/x2/x4 decode, 1K-32K prefill, vision, tool-calling, and 20K NIAH suite"
    exit 1
    ;;
esac
