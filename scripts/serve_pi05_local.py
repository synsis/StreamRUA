#!/usr/bin/env python3
"""Shared local HTTP policy server for official OpenPI pi0.5-libero (PyTorch bf16).

Designed as StreamRUA's closed-loop VLA Skill Lane backend so multiple LIBERO
evaluation workers can share a single ~7.5 GB VRAM model instance over HTTP.

Endpoints:
    GET  /health -> {"ok": true, "vram_mb": ..., "warmup_infer_ms": ...}
    POST /infer  -> JSON:
        {
          "agentview_b64": "<base64 PNG/JPEG>",
          "wrist_b64": "<base64 PNG/JPEG>",
          "state": [x, y, z, ax, ay, az, g0, g1],
          "prompt": "open the top drawer",
          "rotate_180": false
        }
        Returns {"actions": [[dx,dy,dz,rx,ry,rz,g], ...], "infer_ms": 42.1}
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Keep JAX strictly on CPU so PyTorch bf16 owns GPU memory cleanly.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _decode_rgb(b64: str, *, rotate_180: bool, resize_size: int = 224):
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(b64)
    img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    if rotate_180:
        img = np.ascontiguousarray(img[::-1, ::-1])
    h, w = img.shape[:2]
    if h != resize_size or w != resize_size:
        ratio = max(w / resize_size, h / resize_size)
        rw, rh = max(1, int(round(w / ratio))), max(1, int(round(h / ratio)))
        resized = np.asarray(Image.fromarray(img).resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.uint8)
        out = np.zeros((resize_size, resize_size, 3), dtype=np.uint8)
        top = (resize_size - rh) // 2
        left = (resize_size - rw) // 2
        out[top : top + rh, left : left + rw] = resized
        img = out
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="Local HTTP server for OpenPI pi0.5-libero (PyTorch)")
    ap.add_argument(
        "--checkpoint",
        default=os.environ.get("STREAMRUA_PI05_CKPT", "./checkpoints/pi05-libero-sft"),
        help="Path to OpenPI PyTorch pi05-libero checkpoint directory",
    )
    ap.add_argument("--config-name", default="pi05_libero")
    ap.add_argument("--asset-id", default="physical-intelligence/libero")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8125)
    ap.add_argument("--num-steps", type=int, default=10, help="Flow-matching denoising steps")
    ap.add_argument("--resize", type=int, default=224)
    ap.add_argument("--disable-compile", action="store_true", help="Disable torch.compile for instant startup")
    args = ap.parse_args()

    if args.disable_compile:
        os.environ["TORCH_COMPILE_DISABLE"] = "1"

    import numpy as np
    import torch
    from openpi.policies import policy_config as _pc
    from openpi.training import checkpoints as _ck
    from openpi.training import config as _cfg

    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"pi0.5 checkpoint not found: {ckpt}")

    t_load = time.perf_counter()
    train_cfg = _cfg.get_config(args.config_name)
    norm_root = ckpt / "assets" if (ckpt / "assets" / args.asset_id).exists() else ckpt
    norm_stats = _ck.load_norm_stats(norm_root, args.asset_id)
    policy = _pc.create_trained_policy(
        train_cfg,
        ckpt,
        norm_stats=norm_stats,
        pytorch_device=args.device,
        sample_kwargs={"num_steps": int(args.num_steps)},
    )
    load_s = time.perf_counter() - t_load

    # Warmup once so first live request has stable latency
    dummy = {
        "observation/image": np.zeros((args.resize, args.resize, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((args.resize, args.resize, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "open the top drawer",
    }
    t_warm = time.perf_counter()
    with torch.inference_mode():
        _ = policy.infer(dummy)
        out2 = policy.infer(dummy)
    warm_s = time.perf_counter() - t_warm
    steady_ms = float(out2.get("policy_timing", {}).get("infer_ms", 0.0))
    vram_mb = float(torch.cuda.memory_allocated(args.device) / 1e6) if torch.cuda.is_available() else 0.0
    print(
        f"[pi05_server] ready on http://{args.host}:{args.port} "
        f"(load={load_s:.1f}s, warm={warm_s:.1f}s, steady_infer={steady_ms:.1f}ms, vram={vram_mb:.0f}MB)",
        flush=True,
    )

    gpu_lock = threading.Lock()
    stats: dict[str, Any] = {"requests": 0, "steady_ms": steady_ms, "vram_mb": round(vram_mb, 1)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "config": args.config_name,
                        "device": args.device,
                        "num_steps": args.num_steps,
                        **stats,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/infer":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                rot = bool(req.get("rotate_180", False))
                img = _decode_rgb(req["agentview_b64"], rotate_180=rot, resize_size=args.resize)
                wrist = _decode_rgb(req["wrist_b64"], rotate_180=rot, resize_size=args.resize)
                state = np.asarray(req["state"], dtype=np.float32)
                if state.shape != (8,):
                    raise ValueError(f"expected 8D state, got {state.shape}")
                prompt = str(req["prompt"]).strip()
                obs = {
                    "observation/image": img,
                    "observation/wrist_image": wrist,
                    "observation/state": state,
                    "prompt": prompt,
                }
                t0 = time.perf_counter()
                with gpu_lock, torch.inference_mode():
                    out = policy.infer(obs)
                total_ms = (time.perf_counter() - t0) * 1000.0
                acts = np.asarray(out["actions"], dtype=np.float32)
                if not np.isfinite(acts).all():
                    raise ValueError("non-finite actions returned by pi0.5")
                stats["requests"] += 1
                self._send_json(
                    200,
                    {
                        "actions": np.round(acts, 6).tolist(),
                        "infer_ms": round(float(out.get("policy_timing", {}).get("infer_ms", total_ms)), 2),
                        "total_ms": round(total_ms, 2),
                    },
                )
            except Exception as exc:
                self._send_json(400, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
