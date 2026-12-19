#!/usr/bin/env python3
"""Offline b12x autotune cache warmer for Mistral 5 Flash EXL3.

Deduplicates identical-topology blocks in Mistral5WeightLoader.load_block so only
~6 prototype blocks (~20 GiB) are resident instead of all 52 blocks (~105 GiB),
leaving ~90 GiB unified RAM free while b12x autotunes every kernel shape for the
exact Mistral 5 Flash namespace and persists winners into ~/.cache/flare/kernels/b12x/preparation.
"""

from __future__ import annotations

from dataclasses import replace
import os
import sys

from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader


class _WarmupComplete(BaseException):
    pass


def _install_patches() -> None:
    orig_load_block = Mistral5WeightLoader.load_block
    proto_cache: dict[tuple, object] = {}

    def _dedup_load_block(self, block_idx: int, *, expert_ids=None, prepare_b12x: bool = True, temporary: bool = False):
        spec = self.config.blocks[block_idx]
        w1_meta = None
        w2_meta = None
        if spec.has_ffn and not spec.is_dense_ffn and spec.ffn_prefix is not None:
            fp = spec.ffn_prefix
            w1_t = self._sources.get(f"{fp}.experts.0.w1.trellis")
            w2_t = self._sources.get(f"{fp}.experts.0.w2.trellis")
            w1_meta = None if w1_t is None else tuple(w1_t.shape)
            w2_meta = None if w2_t is None else tuple(w2_t.shape)
        key = (
            spec.is_gdp,
            spec.has_indexer,
            spec.has_ffn,
            spec.is_dense_ffn,
            spec.has_shortcut_moe,
            w1_meta,
            w2_meta,
            bool(prepare_b12x),
            bool(temporary),
        )
        cached = proto_cache.get(key)
        if cached is not None:
            return replace(cached, spec=spec)
        blk = orig_load_block(
            self,
            block_idx,
            expert_ids=expert_ids,
            prepare_b12x=prepare_b12x,
            temporary=temporary,
        )
        proto_cache[key] = blk
        print(f"[warmup] Loaded prototype block {block_idx} (key={key}, unique={len(proto_cache)})", flush=True)
        return blk

    Mistral5WeightLoader.load_block = _dedup_load_block

    def _stop_before_capture(*args, **kwargs):
        print("[warmup] session.tune() finished! Stopping cleanly before graph capture/export.", flush=True)
        raise _WarmupComplete()

    m5_bootstrap.capture_forwards = _stop_before_capture


def main() -> None:
    os.environ.setdefault("MISTRAL5_EXL3_NONROUTED_NVFP4", "1")
    os.environ.setdefault("MISTRAL5_EXL3_OUTPUT_QUANT", "nvfp4")
    os.environ.setdefault("MISTRAL5_EXL3_PREFILL_MXFP8_MIN_M", "128")
    os.environ.setdefault("MISTRAL5_EXL3_MOE_MXFP8_MIN_M", "1024")
    _install_patches()

    from hyperflare_recipes.cli import main as cli_main

    model_dir = os.environ.get(
        "FLASH_MODEL_DIR",
        os.path.expanduser("~/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw"),
    )
    argv = [
        "export",
        model_dir,
        "--repo-id",
        os.environ.get("FLARE_REPO_ID", "tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw"),
        "--gpus",
        "0",
        "--max-concurrency",
        os.environ.get("MAX_CONCURRENCY", "2"),
        "--prefill-chunk-size",
        os.environ.get("PREFILL_CHUNK_SIZE", "2048"),
        "--mtp-draft-tokens",
        os.environ.get("MTP_DRAFT_TOKENS", "4"),
        "--speculative-token-capacity",
        "16",
        "--autotune-effort",
        "default",
        "--compile-workers",
        "1",
        "--image-concurrency",
        "1",
        "--no-compile",
        "--verbose",
    ]
    try:
        cli_main(argv)
    except _WarmupComplete:
        print("[warmup] SUCCESS: b12x autotune cache populated offline with zero OOM risk.", flush=True)
        sys.exit(0)


if __name__ == "__main__":
    main()
