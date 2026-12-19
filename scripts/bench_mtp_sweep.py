#!/usr/bin/env python3
"""Multi-domain MTP speculative decoding & prefill benchmark for Mistral 5 Flash EXL3."""

from __future__ import annotations

import json
import sys
import time
import urllib.request

BASE_URL = "http://127.0.0.1:5000"


def _get(path: str) -> str:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=30) as r:
        return r.read().decode("utf-8")


def get_model() -> str:
    return json.loads(_get("/v1/models"))["data"][0]["id"]


def get_metrics() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in _get("/metrics").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[-1])
            except ValueError:
                pass
    return out


def stream_chat(model: str, content: str, *, max_tokens: int = 256) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                if ((d.get("content") or "") or (d.get("reasoning_content") or "")) and first_t is None:
                    first_t = time.perf_counter()
    t1 = time.perf_counter()
    ttft = (first_t - t0) if first_t is not None else (t1 - t0)
    gen_s = max(1e-6, (t1 - first_t) if first_t is not None else (t1 - t0))
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", 0)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "prefill_tps": round(ptok / max(ttft, 1e-6), 2),
        "decode_tps": round(max(0, ctok - 1) / gen_s, 2) if ctok > 1 else 0.0,
    }


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    model = get_model()
    salt = int(time.time() * 1000)

    prompts = {
        "prose": (
            f"[{salt}] Write a detailed, well-structured technical explanation of how modern GPU tensor cores "
            "accelerate block-scaled matrix multiplication, covering tiling, warp-level MMA, shared memory "
            "pipelining, and memory bandwidth bounds."
        ),
        "code": (
            f"[{salt}] Write a complete, clean Python implementation of a lock-free ring buffer and an LRU "
            "cache with O(1) get/put using a doubly linked list, with type hints and docstrings."
        ),
        "math": (
            f"[{salt}] Derive step-by-step the closed-form solution to the recurrence a_n = 5 a_{{n-1}} - 6 a_{{n-2}} "
            "with a_0 = 2, a_1 = 5, verify for n = 0..5, and prove the closed form by strong induction."
        ),
        "summary": (
            f"[{salt}] "
            + ("Distributed GPU inference systems balance arithmetic intensity against unified memory bandwidth across hybrid linear-recurrent and sparse attention layers. " * 60)
            + "\nWrite a thorough 200-word executive summary highlighting the architectural tradeoffs."
        ),
    }

    results: dict[str, dict] = {"label": label, "domains": {}}
    for domain, prompt in prompts.items():
        m0 = get_metrics()
        res = stream_chat(model, prompt, max_tokens=256)
        m1 = get_metrics()
        # Extract speculative round latency & acceptance rate
        spec_stats: dict[str, float] = {}
        tot_rounds = 0.0
        tot_emitted = 0.0
        tot_gpu_ns = 0.0
        for w in (1, 2, 3, 4, 5):
            rk = f'flare_speculative_rounds_total{{batch="1",width="{w}"}}'
            gk = f'flare_speculative_gpu_nanoseconds_total{{batch="1",width="{w}"}}'
            ek = f'flare_speculative_emitted_tokens_total{{batch="1",width="{w}"}}'
            dr = m1.get(rk, 0.0) - m0.get(rk, 0.0)
            dg = m1.get(gk, 0.0) - m0.get(gk, 0.0)
            de = m1.get(ek, 0.0) - m0.get(ek, 0.0)
            if dr > 0:
                spec_stats[f"w{w}_rounds"] = dr
                spec_stats[f"w{w}_ms"] = round(dg / dr / 1e6, 2)
                spec_stats[f"w{w}_tok_per_round"] = round(de / dr, 3)
                tot_rounds += dr
                tot_emitted += de
                tot_gpu_ns += dg
        for d in (1, 2, 3, 4):
            ok = f'flare_speculative_drafts_total{{depth="{d}",source="mtp",outcome="offered"}}'
            ak = f'flare_speculative_drafts_total{{depth="{d}",source="mtp",outcome="accepted"}}'
            do = m1.get(ok, 0.0) - m0.get(ok, 0.0)
            da = m1.get(ak, 0.0) - m0.get(ak, 0.0)
            if do > 0:
                spec_stats[f"d{d}_accept"] = round(da / do, 3)
        if tot_rounds > 0:
            spec_stats["avg_ms_per_round"] = round(tot_gpu_ns / tot_rounds / 1e6, 2)
            spec_stats["avg_tok_per_round"] = round(tot_emitted / tot_rounds, 3)
        res["spec"] = spec_stats
        results["domains"][domain] = res
        print(
            f"[{label}] {domain:7s}: {res['completion_tokens']:3d} tok in {res['gen_s']:.2f}s -> "
            f"{res['decode_tps']:5.2f} tok/s | {spec_stats}"
        )

    avg_tps = sum(v["decode_tps"] for v in results["domains"].values()) / len(results["domains"])
    results["mean_decode_tps"] = round(avg_tps, 2)
    print(f"[{label}] MEAN decode across 4 domains: {avg_tps:.2f} tok/s")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
