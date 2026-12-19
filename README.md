# Mistral 5 Flash (`422B-A24B`) Single-Spark Recipe (NVIDIA GB10 / SM121)

![Mistral 5 Flash R2C (EXL3 1.90bpw + NVFP4 + MTP k=3) on 1x DGX Spark](assets/mistral5-flash-r2c-replay.png)

> **1080p60 1× measured-telemetry replay:** [`assets/mistral5-flash-r2c-replay.mp4`](assets/mistral5-flash-r2c-replay.mp4) (`30.95 tok/s` avg · `39.11 tok/s` peak · `312 ms` TTFT · `84.13 ms/round` MTP-3 cadence, strictly matched to [`results/bench_r2.json`](results/bench_r2.json)).

Optimized pure-Rust **HyperFlare** serving recipe for **[`tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw`](https://huggingface.co/tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw)** (EXL3 `mul1` quantization of `mistralai/NemoChonk-Flash-422B-A24B-Preview`) on a single **128 GB NVIDIA DGX Spark / ASUS Ascent GX10** (`GB10`, ARM64 `sm_121a`, CUDA 13.2, `119.6 GiB` unified LPDDR5X).

- **Resident GPU core:** **`104.96 GiB`** on disk (`108.79 GiB` loaded, **`0 B` swap**, `31.6 s` cold boot) — zero `K=1` experts (`22×(2,2) + 14×(1.5,2)` routed EXL3 `mul1` MoE at `1.9028 bpw` + native Blackwell `sm_121` **NVFP4** non-routed projections & `output.weight` + FP8 embeddings + NVFP4 Pixtral vision).
- **KV Cache:** **`3.2 GiB` / `352,256` KV tokens** (`5,504` pages, `37` shared prefix snapshot slots) under `--memory-limit 112G` (2.9× larger than our initial EXL3-only build).
- **Throughput:** **`30.95 tok/s`** 4-domain mean decode (`math` up to `39.15 tok/s`, `1K–32K` summaries `29.8–49.3 tok/s`, **`46.56 tok/s`** ×2 aggregate) and **`1,672–1,749 tok/s`** long-context prefill (16K–32K, **~2×** Round 1).
- **Multimodal & Speculation:** Full **Pixtral Vision** (`text+image->text`), parallel tool calling, and **MTP `k=3`** (`84.13 ms/round` width-4 speculative decode).

---

## Measured Results on Single NVIDIA GB10 (DGX Spark / ASUS Ascent GX10, SM121)

All numbers below come directly from saved JSON receipts in [`results/`](results/).

### Round 1 → Round 2A → Round 2B → Round 2C (Winner)

| Benchmark | Round 1 (`6bpw` dense, `chunk=1024`) | `R2A` (+ NVFP4 dense/head + fused QKV + MXFP8 MoE, `chunk=1024`) | `R2B` (+ `chunk=2048` + `throughput` policy) | **`R2C` (+ offline `b12x` autotuning)** | Gain vs. Round 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Core Footprint** | 108.0 GiB | 104.93 GiB | 104.96 GiB | **104.96 GiB** | **-3.04 GiB** |
| **KV Cache (`112G` limit)** | 1.2 GiB (`122K` tok) | 3.7 GiB (`417.8K` tok) | 3.1 GiB (`344.1K` tok) | **3.2 GiB (`352.3K` tok)** | **2.9× KV** |
| **Raw Decode (no MTP, `w=1`)** | 13.94 tok/s (`71.8 ms`) | 18.61 tok/s (`53.7 ms`) | ~18.35 tok/s (`54.5 ms`) | **18.48 tok/s (`54.1 ms`)** | **+32.6%** |
| **MTP-3 Round Latency (`w=4`)** | 104.0 ms | 83.75 ms | 84.91 ms | **84.13 ms** | **-19.1%** |
| **×1 MTP-3 Decode (4-domain mean)** | 23.6–25.1 *(prose)* | 29.9–30.0 *(prose)* | 31.11 tok/s | **30.95 tok/s** *(code `29.2`, math `39.2`)* | **+25–30%** |
| **×1 MTP-3 (`1K–32K` summaries)** | 30.9–38.8 tok/s | 29.5–46.4 tok/s | — | **29.8–49.3 tok/s** | **up to +27%** |
| **×2 Aggregate Decode** | 39.89 tok/s | 46.08 tok/s | 48.24 tok/s | **46.56 tok/s** | **+16.7%** |
| **Prefill 1K** | 798.7 tok/s | 1,276.9 tok/s | 1,256.5 tok/s | **1,315.7 tok/s** | **+64.7%** |
| **Prefill 4K** | 874.9 tok/s | 1,439.0 tok/s | 1,579.8 tok/s | **1,588.7 tok/s** | **+81.6%** |
| **Prefill 16K** | 895.0 tok/s | 1,476.3 tok/s | 1,618.8 tok/s | **1,672.3 tok/s** | **+86.8%** |
| **Prefill 20K NIAH** | 900.0 tok/s | 1,482.0 tok/s | 1,665.0 tok/s | **1,749.0 tok/s** (`11.50 s` TTFT) | **+94.3%** |
| **Prefill 32K** | 883.6 tok/s | 1,486.1 tok/s | 1,609.6 tok/s | **1,672.5 tok/s** | **+89.3%** |
| **Swap / Boot** | 0 B / ~32 s | 0 B / 31.0 s | 0 B / 30.3 s | **0 B / 31.6 s** | Clean |

### MTP Speculative Depth Sweep (`R2B`, 4-Domain Mean)

| MTP Depth | Prose | Code | Math | Summary | **4-Domain Mean** | Avg Round Latency | Receipt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **MTP-2** (`w=2`) | 26.31 | 27.06 | 29.28 | 26.15 | 27.20 tok/s | 65.45 ms | [`mtp_r2b_2.json`](results/mtp_r2b_2.json) |
| **MTP-3** (`w=4`, winner) | **30.64** | **28.24** | **38.32** | 27.25 | **31.11 tok/s** | 84.91 ms | [`mtp_r2b_3.json`](results/mtp_r2b_3.json) |
| **MTP-4** (`w=5`) | 28.25 | 28.19 | 37.32 | **28.74** | 30.62 tok/s | 86.19 ms | [`mtp_r2b_4.json`](results/mtp_r2b_4.json) |

### Quality & Exactness Gate (`R2C`, 5/5 PASS)

| Check | Result | Details |
| --- | :---: | --- |
| Exact Math (`313 × 307 + 129 − 137`) | **PASS** | `96083` |
| Coding (`merge_intervals`) | **PASS** | Verified executable Python |
| Parallel Tool Calling | **PASS** | 2 parallel calls (`Tokyo` & `Paris`) |
| NVFP4 Pixtral Vision VQA | **PASS** | `red` / `blue` image classification |
| 20K-Token NIAH (`COBALT-7429-DELTA`) | **PASS** | Exact retrieval (`11.50 s` TTFT @ `1,749 tok/s`) |

*Receipts: [`bench_r2.json`](results/bench_r2.json), [`mtp_r2b_2.json`](results/mtp_r2b_2.json), [`mtp_r2b_3.json`](results/mtp_r2b_3.json), [`mtp_r2b_4.json`](results/mtp_r2b_4.json), [`nemochonk_flash_v21_rco_solved.yaml`](results/nemochonk_flash_v21_rco_solved.yaml).*

---

## Engineering & Original Patches

### What's Inside [`patches/`](patches/)
1. **[`flashinfer-b12x-mistral5-exl3.patch`](patches/flashinfer-b12x-mistral5-exl3.patch)** *(17 files, +2,506 / −211)*
   - Native Blackwell `sm_121` **EXL3 `mul1`** routed MoE support for half-bit `(1.5, 2)` / `(2, 2)` / `3 bpw` `clamped_relu2` experts (`b12x` W4A16 Trellis decode + fused intrinsics).
   - **16-warp inline zero-B-SMEM register `MUL1 → E4M3` MXFP8 MoE prefill kernel** (`exl3_mul1_mxfp8_moe.py`) using `mxfp8_mma_m16n8k32_f32_e4m3` + exact `clamped_relu2` + Hadamard-128 (`cos_sim = 0.99954–0.99959` vs W4A16, **1.21–1.28× faster** at `M=2048`).
2. **[`recipes-mistral5-exl3.patch`](patches/recipes-mistral5-exl3.patch)** *(18 files, +3,663 / −362)*
   - Full `mistral5-exl3` HyperFlare recipe for `NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw` (`1.9028 bpw` routed + FP8 embeddings + NVFP4 Pixtral vision).
   - **Export-time `6 bpw → NVFP4` conversion** for all non-routed projections (GDP, Sparse MQA, shared experts, dense FFNs, wide-residual, and `output.weight`) with `M >= 128` FP4×FP4 Tensor Core prefill and `M < 128` bandwidth-optimal A16 decode (`output.weight` `0.9953` logit cosine sim, saves `264.5 MiB` directly and eliminates a duplicate `792 MiB` draft head).
   - **Fused Attention Projections:** Merges `wq/wk/wv/wo_gate` across all 40 GDP layers (`[30720, 5632]`) and `qkv_proj` across all 12+1 Sparse MQA/MTP layers into single contiguous NVFP4 matrices, cutting ~200 kernel launches and redundant Hadamard rotations per decode step.
   - **Offline `b12x` Autotuning Cache Warmer ([`scripts/warmup_b12x_cache.py`](scripts/warmup_b12x_cache.py)):** Deduplicates identical-topology blocks so only ~6 prototype blocks (`~20 GiB`, leaving `91.5 GiB` unified RAM free) are loaded while `b12x` autotunes all 225 Flash kernel records into `~/.cache/flare/kernels/b12x/`. Subsequent full export with `AUTOTUNE_EFFORT=default` hits **100% cache (0 compilations, `43.1 s`, `0 B` swap)**.
   - **Hardened GB10 Watchdog ([`scripts/export_flash.sh`](scripts/export_flash.sh)):** Because `NVRM` pins unified RAM directly without swapping, the export wrapper unconditionally `SIGKILL`s the `systemd` unit if `MemAvailable < 1.0 GiB` or `SwapUsed > 64 MiB` for 2s so the Spark never hard-locks.

---

## Pinned Environment & Reproduction on DGX Spark / GX10

- **Hardware:** 1× NVIDIA DGX Spark / ASUS Ascent GX10 (`GB10`, `SM121`, `119.6 GiB` unified RAM)
- **Software:** `torch==2.14.1+cu132`, `triton==3.8.0`, CUDA `13.2`, Rust stable (`flare-cli`), Python `3.12`
- **Weights:** [`tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw`](https://huggingface.co/tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw) (`~112 GiB` download)
- **Base Commits:**
  - `NVIDIA/hyperflare-inference` @ `f8be69c0` (unmodified)
  - `hyperflare-recipes` (Nano Spark stack @ `f75921c3`) + `patches/recipes-mistral5-exl3.patch`
  - `flashinfer` (`k3wio/flashinfer` @ `82ddfe56` + pinned `3rdparty/cccl@16bd510c`) + `patches/flashinfer-b12x-mistral5-exl3.patch`

### Quick Start

1. **Build the stack** under `~/mistral5-flash-exl3-flare/` (keeps other HyperFlare installs untouched):
   - Clone `NVIDIA/hyperflare-inference@f8be69c0`, build `flare-cli` (`cargo build --release`) and `flare_heliopause` pyext into `$FLARE_ROOT/pyext/flare_heliopause/`.
   - Apply both patches from [`patches/`](patches/) to `recipes/` and `flashinfer/`:
     ```bash
     git -C ~/mistral5-flash-exl3-flare/recipes apply /path/to/mistral5-flash-single-spark/patches/recipes-mistral5-exl3.patch
     git -C ~/mistral5-flash-exl3-flare/flashinfer apply /path/to/mistral5-flash-single-spark/patches/flashinfer-b12x-mistral5-exl3.patch
     ```
2. **Download the EXL3 weights:**
   ```bash
   hf download tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw \
     --local-dir ~/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw
   ```
3. **Pre-warm `b12x` autotune cache offline** (~20 GiB RAM used, `0 B` swap):
   ```bash
   ./run.sh warmup
   ```
4. **Export the native HyperFlare core** (hits 100% of the warmed `b12x` cache in ~43s + payload write):
   ```bash
   AUTOTUNE_EFFORT=default ./run.sh export
   ```
   *(If you skipped step 3, run `./run.sh export` with default `AUTOTUNE_EFFORT=off` — never run `AUTOTUNE_EFFORT=default` with `105 GiB` of weights resident unless the `b12x` cache is already warmed!)*
5. **Serve on `http://0.0.0.0:5000`** (`--scheduler-policy throughput`, `--mtp-draft-tokens 3`, `--memory-limit 112G`, `0 B` swap):
   ```bash
   ./run.sh serve
   ```
6. **Verify & benchmark:**
   ```bash
   ./run.sh bench
   ```
