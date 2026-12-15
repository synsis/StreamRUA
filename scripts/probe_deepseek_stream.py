#!/usr/bin/env python3
"""Measure genuine multimodal SSE streaming behavior on InferHub models.

Probes `deepseek-v41-flash-1214` (and optional fast decider `glm-5-3-flash`)
with a real LIBERO RGB image + Scene-Element Table prompt across thinking modes:
  - thinking_disabled (`chat_template_kwargs: {"thinking": False}`)
  - reasoning_low     (`reasoning_effort: "low"`)
  - reasoning_high    (`reasoning_effort: "high"`)

Reports exact Six-Clock front-end timings:
  headers_ms, first_tok_ms, first_content_ms, line1_ms, total_ms,
  inter_line_ms, reasoning_chars, valid_dsl_lines.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import urllib.request
from pathlib import Path

for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

DEFAULT_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
DEFAULT_KEY_FILE = os.environ.get("OPENAI_API_KEY_FILE", "")
DEFAULT_IMAGE = os.environ.get("STREAMRUA_PROBE_IMAGE", "")

SYSTEM_PROMPT = """You are StreamRUA, a real-time robot manipulation planner.
Reply with command lines ONLY: one command per line, no prose, no numbering, no markdown, no code fences.
Each line is checked and dispatched the instant you finish writing it.

Commands:
reach o<id>:<inc> <pregrasp|grasp|preplace|support|handle> <slow|normal>
close o<id>:<inc> <gentle|firm>
open o<id>:<inc>
lift <meters> <slow|normal>
inspect o<id>:<inc>
observe
done "<short summary>"

Emit 4 to 8 confident lines for the next stage of the task, then stop."""

USER_TEXT = """Task: pick up the black bowl next to the plate and place it on the plate.
Robot state: eef=(0.04, -0.02, 0.98), gripper=open, held=none.
Scene elements (snapshot #1, 3D world meters):
o1:1 black_bowl @(0.11, -0.14, 0.85) [graspable, free]
o2:1 white_plate @(0.12, 0.16, 0.84) [support, free]
o3:1 wooden_cabinet @(0.32, 0.05, 0.92) [fixture]
Turn 1. Reply with command lines only."""

VALID_LINE_RE = re.compile(
    r"^(?:"
    r"reach\s+o\d+:\d+\s+(?:pregrasp|grasp|preplace|support|handle)\s+(?:slow|normal)"
    r"|close(?:\s+o\d+:\d+)?(?:\s+(?:gentle|firm))?"
    r"|open(?:\s+o\d+:\d+)?"
    r"|lift\s+\d+(?:\.\d+)?(?:\s+(?:slow|normal))?"
    r"|inspect\s+o\d+:\d+"
    r"|observe"
    r"|done(?:\s+\"[^\"]*\")?"
    r")$"
)


def encode_image(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def run_probe(url: str, api_key: str, model: str, image_b64: str, label: str, extra: dict) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_TEXT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ],
            },
        ],
        "max_tokens": 2048,
        "temperature": 0.0,
        "stream": True,
        **extra,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_ms = None
    first_content_ms = None
    line_times: list[tuple[float, str]] = []
    reasoning_chars = 0
    buf = ""
    full_content = []
    chunks = 0

    with urllib.request.urlopen(req, timeout=60) as resp:
        headers_ms = (time.perf_counter() - t0) * 1000.0
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            delta = obj["choices"][0].get("delta", {})
            rc = delta.get("reasoning_content") or ""
            c = delta.get("content") or ""
            now_ms = (time.perf_counter() - t0) * 1000.0
            if rc or c:
                chunks += 1
                if first_tok_ms is None:
                    first_tok_ms = now_ms
            if rc:
                reasoning_chars += len(rc)
            if c:
                if first_content_ms is None:
                    first_content_ms = now_ms
                full_content.append(c)
                buf += c
                while "\n" in buf:
                    one, buf = buf.split("\n", 1)
                    if one.strip():
                        line_times.append((now_ms, one.strip()))
    total_ms = (time.perf_counter() - t0) * 1000.0
    if buf.strip():
        line_times.append((total_ms, buf.strip()))

    valid = sum(1 for _, ln in line_times if VALID_LINE_RE.match(ln))
    line1_ms = line_times[0][0] if line_times else None
    return {
        "model": model,
        "mode": label,
        "headers_ms": round(headers_ms, 1),
        "first_tok_ms": round(first_tok_ms, 1) if first_tok_ms is not None else None,
        "first_content_ms": round(first_content_ms, 1) if first_content_ms is not None else None,
        "line1_ms": round(line1_ms, 1) if line1_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "chunks": chunks,
        "reasoning_chars": reasoning_chars,
        "n_lines": len(line_times),
        "valid_lines": valid,
        "lines": [{"t_ms": round(t, 1), "cmd": ln} for t, ln in line_times],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("OPENAI_BASE_URL") or DEFAULT_URL)
    ap.add_argument("--key-file", default=DEFAULT_KEY_FILE)
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--model", default="deepseek-v41-flash-1214")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY") or Path(args.key_file).read_text(encoding="utf-8").strip()
    img_b64 = encode_image(args.image)

    configs = [
        (args.model, "thinking_disabled", {"chat_template_kwargs": {"thinking": False}}),
        (args.model, "reasoning_low", {"reasoning_effort": "low"}),
        (args.model, "reasoning_high", {"reasoning_effort": "high"}),
        ("glm-5-3-flash", "decider_low", {"reasoning_effort": "low"}),
    ]
    results = []
    for model, label, extra in configs:
        try:
            r = run_probe(args.url, api_key, model, img_b64, label, extra)
            results.append(r)
            print(
                f"{model:22s} {label:18s} | hdr={r['headers_ms']:6.1f}ms "
                f"ttft={str(r['first_tok_ms']):>6s}ms content={str(r['first_content_ms']):>7s}ms "
                f"line1={str(r['line1_ms']):>7s}ms total={r['total_ms']:7.1f}ms "
                f"reason_ch={r['reasoning_chars']:5d} valid={r['valid_lines']}/{r['n_lines']} chunks={r['chunks']}"
            )
            for item in r["lines"]:
                print(f"    @{item['t_ms']:7.1f}ms  {item['cmd']}")
        except Exception as exc:
            print(f"{model:22s} {label:18s} | ERROR: {type(exc).__name__}: {exc}")
            results.append({"model": model, "mode": label, "error": str(exc)})

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
