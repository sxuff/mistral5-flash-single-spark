#!/usr/bin/env python3
"""Comprehensive quality gate + decode/prefill throughput benchmark for Mistral 5 Flash EXL3 on GB10."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import sys
import time
import urllib.request

BASE_URL = "http://127.0.0.1:5000"


def _post(path: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(path: str, timeout: int = 30) -> str:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def get_model_id() -> str:
    data = json.loads(_get_text("/v1/models"))
    return data["data"][0]["id"]


def read_meminfo() -> dict[str, float]:
    vals: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 2 and p[0].endswith(":"):
                vals[p[0][:-1]] = int(p[1])
    total = vals.get("MemTotal", 0) / (1024 * 1024)
    avail = vals.get("MemAvailable", 0) / (1024 * 1024)
    swap_used = (vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)) / (1024 * 1024)
    return {
        "mem_total_gib": round(total, 2),
        "mem_used_gib": round(total - avail, 2),
        "mem_avail_gib": round(avail, 2),
        "swap_used_gib": round(swap_used, 4),
    }


def scrape_mtp_metrics() -> dict[str, float]:
    try:
        text = _get_text("/metrics")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if any(k in line.lower() for k in ("specul", "draft", "accept", "mtp")):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[-1])
                except ValueError:
                    pass
    return out


def stream_chat(model: str, messages: list[dict], *, max_tokens: int = 256, temperature: float = 0.0) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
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
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if delta.get("content"):
                    chunks.append(delta["content"])
    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_time = max(1e-6, (t1 - first_tok_t) if first_tok_t is not None else (t1 - t0))
    prompt_tokens = (usage or {}).get("prompt_tokens", 0)
    completion_tokens = (usage or {}).get("completion_tokens", 0)
    return {
        "text": "".join(chunks),
        "ttft_s": ttft,
        "gen_s": gen_time,
        "total_s": t1 - t0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_tps": prompt_tokens / max(ttft, 1e-6) if prompt_tokens else 0.0,
        "decode_tps": max(0, completion_tokens - 1) / gen_time if completion_tokens > 1 else 0.0,
    }


def run_quality_suite(model: str) -> None:
    print("\n================ QUALITY & SANITY SUITE ================")
    # 1. Exact Math & Reasoning
    r_math = _post("/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Compute 313 * 307 + 129 - 137 exactly. Give only the final integer answer."}],
        "max_tokens": 512,
        "temperature": 0.0,
    })
    ans_math = (r_math["choices"][0]["message"].get("content") or "").strip()
    ok_math = "96083" in ans_math.replace(",", "")
    print(f"[1] Math (313*307+129-137 == 96083): {'PASS' if ok_math else 'FAIL'} | reply={ans_math[:120]!r}")

    # 2. Coding
    r_code = _post("/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals. Return only valid Python code."}],
        "max_tokens": 512,
        "temperature": 0.0,
    })
    ans_code = (r_code["choices"][0]["message"].get("content") or "").strip()
    ok_code = "def merge_intervals" in ans_code
    print(f"[2] Coding (merge_intervals): {'PASS' if ok_code else 'FAIL'} | len={len(ans_code)}")

    # 3. Parallel Tool Calling
    r_tool = _post("/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Check the current weather in Tokyo and Paris in parallel."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "max_tokens": 512,
        "temperature": 0.0,
    })
    msg_tool = r_tool["choices"][0]["message"]
    tcalls = msg_tool.get("tool_calls") or []
    ok_tool = len(tcalls) >= 2
    print(f"[3] Parallel Tool Calling: {'PASS' if ok_tool else 'CHECK'} | calls={len(tcalls)} -> {tcalls}")

    # 4. Vision VQA (crisp synthetic red/blue split PNG via PIL)
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (224, 224), color=(220, 20, 20))
        draw = ImageDraw.Draw(img)
        draw.rectangle([112, 0, 224, 224], fill=(20, 60, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        r_vis = _post("/v1/chat/completions", {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What two colors are shown in this image (left half and right half)? Answer briefly."},
                ],
            }],
            "max_tokens": 256,
            "temperature": 0.0,
        })
        ans_vis = (r_vis["choices"][0]["message"].get("content") or "").strip()
        ok_vis = ("red" in ans_vis.lower()) and ("blue" in ans_vis.lower())
        print(f"[4] Vision VQA (red/blue): {'PASS' if ok_vis else 'CHECK'} | reply={ans_vis[:140]!r}")
    except Exception as exc:
        print(f"[4] Vision VQA: SKIP/ERR ({exc})")

    # 5. Long-Context Needle-in-a-Haystack (~16K tokens)
    filler = "The quick brown fox jumps over the lazy dog while cataloging archival telemetry logs from sector seven. " * 20
    needle = "CONFIDENTIAL_ANCHOR: The secret launch passcode for Orion-9 is COBALT-7429-DELTA."
    haystack = "\n".join([filler] * 25 + [needle] + [filler] * 25)
    r_niah = stream_chat(
        model,
        [{"role": "user", "content": f"{haystack}\n\nQuestion: What is the archival launch passcode for Orion-9? Reply with only the passcode."}],
        max_tokens=512,
        temperature=0.0,
    )
    ok_niah = "COBALT-7429-DELTA" in r_niah["text"].upper()
    print(f"[5] Long-Context NIAH (~{r_niah['prompt_tokens']} tok): {'PASS' if ok_niah else 'FAIL'} | ttft={r_niah['ttft_s']:.2f}s ({r_niah['prefill_tps']:.0f} tok/s) | reply={r_niah['text'].strip()[:80]!r}")


def run_benchmarks(model: str) -> None:
    print("\n================ THROUGHPUT BENCHMARKS ================")
    print("Memory before bench:", read_meminfo())

    # 1. Single-stream decode (256 tokens, 2 runs)
    prompt_dec = "Write a detailed, well-structured technical explanation of how modern GPU tensor cores accelerate block-scaled matrix multiplication, covering tiling, warp-level MMA, shared memory pipelining, and memory bandwidth bounds."
    m0 = scrape_mtp_metrics()
    r1 = stream_chat(model, [{"role": "user", "content": prompt_dec}], max_tokens=256, temperature=0.0)
    r2 = stream_chat(model, [{"role": "user", "content": prompt_dec}], max_tokens=256, temperature=0.0)
    m1 = scrape_mtp_metrics()
    print(f"Decode x1 run1: {r1['completion_tokens']} tok in {r1['gen_s']:.2f}s -> {r1['decode_tps']:.2f} tok/s (ttft={r1['ttft_s']*1e3:.1f}ms)")
    print(f"Decode x1 run2: {r2['completion_tokens']} tok in {r2['gen_s']:.2f}s -> {r2['decode_tps']:.2f} tok/s (ttft={r2['ttft_s']*1e3:.1f}ms)")
    if m1:
        deltas = {k: round(m1[k] - m0.get(k, 0.0), 3) for k in m1 if m1[k] != m0.get(k, 0.0)}
        if deltas:
            print("MTP metric deltas:", deltas)

    # 2. Concurrent decode x2 and x4
    for conc in (2, 4):
        prompts = [
            f"Explain concept #{i}: distributed consensus protocols, memory hierarchy optimization, compiler register allocation, and numerical stability in floating point arithmetic. Write 200 words."
            for i in range(conc)
        ]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(stream_chat, model, [{"role": "user", "content": p}], max_tokens=200, temperature=0.0) for p in prompts]
            results = [f.result() for f in futs]
        dt = time.perf_counter() - t0
        tot_tok = sum(r["completion_tokens"] for r in results)
        per_req = sum(r["decode_tps"] for r in results) / conc
        print(f"Decode x{conc}: total={tot_tok} tok in {dt:.2f}s -> agg={tot_tok/dt:.2f} tok/s | per-req avg={per_req:.2f} tok/s")

    # 3. Prefill sweep at ~1K, ~4K, ~16K, ~32K contexts (unique prefix per context to avoid prefix cache!)
    unit = "Distributed GPU inference systems balance arithmetic intensity against unified memory bandwidth across hybrid linear-recurrent and sparse attention layers. "
    for target_k, reps in [(1, 45), (4, 185), (16, 740), (32, 1480)]:
        salt = f"[BENCH_SALT_{target_k}K_{int(time.time()*1000)}] "
        text = salt + (unit * reps) + "\nSummarize the main theme in one short sentence."
        res = stream_chat(model, [{"role": "user", "content": text}], max_tokens=16, temperature=0.0)
        print(f"Prefill ~{target_k:2d}K (actual={res['prompt_tokens']:5d} tok): ttft={res['ttft_s']:.3f}s -> {res['prefill_tps']:7.1f} tok/s | decode={res['decode_tps']:.1f} tok/s")

    print("Memory after bench:", read_meminfo())


if __name__ == "__main__":
    model = get_model_id()
    print(f"Connected to {BASE_URL} | model={model}")
    print("Initial memory:", read_meminfo())
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "quality"):
        run_quality_suite(model)
    if mode in ("all", "bench"):
        run_benchmarks(model)
