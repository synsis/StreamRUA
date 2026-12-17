#!/usr/bin/env python3
"""Unified pure-RGB perception server for RoboDojo: SAM3 (/segment) + Depth-Anything-V2 (/depth).

Hosts both models on the same GPU inside one FastAPI/uvicorn process without modifying any files
under `rua/` or `cap-x/`. Strictly pure RGB input; zero privileged simulator state.
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import threading
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import HTTPException
from PIL import Image
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CAPX_ROOT = os.environ.get("CAPX_ROOT", "").strip()
if _CAPX_ROOT and _CAPX_ROOT not in sys.path:
    sys.path.insert(0, _CAPX_ROOT)

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

import capx.serving.launch_sam3_server as srv

_DEPTH_PROC: Any = None
_DEPTH_MODEL: Any = None
_DEPTH_DEVICE: str = "cuda:0"
_DEPTH_LOCK = threading.Lock()


class _DepthRequest(BaseModel):
    image_b64: str


@srv.app.post("/depth")
def predict_depth(req: _DepthRequest) -> dict[str, Any]:
    if _DEPTH_MODEL is None or _DEPTH_PROC is None:
        raise HTTPException(status_code=503, detail="Depth model not loaded")
    try:
        raw = base64.b64decode(req.image_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        with _DEPTH_LOCK, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in _DEPTH_DEVICE)):
            inputs = _DEPTH_PROC(images=img, return_tensors="pt").to(_DEPTH_DEVICE)
            pred = _DEPTH_MODEL(**inputs).predicted_depth
            depth = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy().astype(np.float16)
        payload = base64.b64encode(zlib.compress(depth.tobytes(), level=1)).decode("ascii")
        return {"width": w, "height": h, "dtype": "float16", "depth_zlib_b64": payload}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"depth error: {type(exc).__name__}: {exc}")


def main() -> None:
    global _DEPTH_PROC, _DEPTH_MODEL, _DEPTH_DEVICE
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to local sam3.pt checkpoint")
    p.add_argument(
        "--depth-model",
        default=str(_REPO_ROOT / ".models" / "depth-anything-v2-metric-indoor-base"),
        help="Path to local Depth-Anything-V2-Metric checkpoint directory",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8114)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if "cuda" in args.device:
            idx = int(args.device.split(":")[-1]) if ":" in args.device else 0
            torch.cuda.set_device(idx)

    ckpt = str(Path(args.checkpoint).resolve())
    print(f"[robodojo-perception] Loading SAM3: {ckpt} on {args.device}", flush=True)
    srv._DEVICE = args.device
    srv._MODEL = build_sam3_image_model(
        checkpoint_path=ckpt,
        load_from_HF=False,
        enable_inst_interactivity=True,
    )
    if hasattr(srv._MODEL, "to") and args.device:
        srv._MODEL = srv._MODEL.to(args.device)
    srv._PROCESSOR = Sam3Processor(srv._MODEL, device=args.device, confidence_threshold=0.0)

    depth_dir = Path(args.depth_model).resolve()
    if depth_dir.exists():
        print(f"[robodojo-perception] Loading Depth-Anything-V2: {depth_dir} on {args.device}", flush=True)
        _DEPTH_DEVICE = args.device
        _DEPTH_PROC = AutoImageProcessor.from_pretrained(str(depth_dir))
        _DEPTH_MODEL = AutoModelForDepthEstimation.from_pretrained(str(depth_dir)).to(args.device).eval()
    else:
        print(f"[robodojo-perception] WARN depth model missing at {depth_dir}; /depth disabled", flush=True)

    print(f"[robodojo-perception] READY (SAM3 + Depth) on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(srv.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
