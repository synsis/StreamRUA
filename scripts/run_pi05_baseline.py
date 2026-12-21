#!/usr/bin/env python3
"""Official Standalone OpenPI pi0.5-libero baseline evaluator for LIBERO / LIBERO-PRO.

Uses the exact shared HTTP pi0.5 server (`scripts/serve_pi05_local.py`), official
180-degree image rotation (`img[::-1, ::-1]`), 8D proprioceptive state
`[eef_pos(3), quat2axisangle(eef_quat)(3), gripper_qpos(2)]`, and 5-step replanning.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

from streamrua.envs.libero_rt import PRO_LIMITS, STD_LIMITS, _load_pro_case, _load_pro_runtime


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def _encode_rgb_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img[::-1, ::-1])).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def eval_one(
    *,
    client: httpx.Client,
    pi05_url: str,
    suite: str,
    task_id: int,
    init_state_idx: int,
    seed: int,
    replan_steps: int,
    max_steps: int | None,
    camera_size: int,
) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    is_pro = suite in PRO_LIMITS
    limit = int(max_steps or PRO_LIMITS.get(suite, STD_LIMITS.get(suite, 300)))
    if is_pro:
        task_name, task_lang, bddl, init_states = _load_pro_case(suite, task_id)
        OffScreenRenderEnv = _load_pro_runtime().OffScreenRenderEnv
    else:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        bench = benchmark.get_benchmark_dict()[suite]()
        task = bench.get_task(task_id)
        task_name = task.name
        task_lang = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = bench.get_task_init_states(task_id)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=camera_size,
        camera_widths=camera_size,
        control_freq=20,
    )
    env.seed(seed)
    t0 = time.perf_counter()
    try:
        obs = env.reset()
        if len(init_states) > 0:
            obs = env.set_init_state(init_states[init_state_idx])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

        steps = 0
        queries = 0
        infer_ms_total = 0.0
        ttfm_ms: float | None = None
        action_plan: list[list[float]] = []
        success = False
        done = False

        while steps < limit and not done:
            if not action_plan:
                state = np.concatenate(
                    [
                        np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
                        quat2axisangle(obs["robot0_eef_quat"]),
                        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
                    ]
                )
                payload = {
                    "agentview_b64": _encode_rgb_b64(obs["agentview_image"]),
                    "wrist_b64": _encode_rgb_b64(obs["robot0_eye_in_hand_image"]),
                    "state": state.tolist(),
                    "prompt": task_lang,
                    "rotate_180": False,
                }
                q0 = time.perf_counter()
                r = client.post(f"{pi05_url.rstrip('/')}/infer", json=payload, timeout=30.0)
                r.raise_for_status()
                body = r.json()
                infer_ms_total += (time.perf_counter() - q0) * 1000.0
                queries += 1
                action_plan = list(body["actions"][:replan_steps])
                if ttfm_ms is None:
                    ttfm_ms = (time.perf_counter() - t0) * 1000.0

            act = action_plan.pop(0)
            obs, _, done, _ = env.step(act)
            steps += 1
            if env.check_success():
                success = True
                break

        wall_s = time.perf_counter() - t0
        return {
            "suite": suite,
            "task_id": task_id,
            "task_name": task_name,
            "task_language": task_lang,
            "init_state_idx": init_state_idx,
            "success": success,
            "sim_steps": steps,
            "queries": queries,
            "ttfm_ms": round(ttfm_ms, 1) if ttfm_ms is not None else None,
            "infer_ms_total": round(infer_ms_total, 1),
            "wall_s": round(wall_s, 2),
        }
    finally:
        try:
            env.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone OpenPI pi0.5 LIBERO/LIBERO-PRO baseline eval")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--init-state-idx", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--replan-steps", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--camera-size", type=int, default=256)
    ap.add_argument("--pi05-url", default="http://127.0.0.1:8125")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    task_ids: list[int] = []
    for part in args.tasks.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            task_ids.extend(range(int(lo), int(hi) + 1))
        elif part:
            task_ids.append(int(part))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with httpx.Client(trust_env=False) as client:
        for tid in task_ids:
            row = eval_one(
                client=client,
                pi05_url=args.pi05_url,
                suite=args.suite,
                task_id=tid,
                init_state_idx=args.init_state_idx,
                seed=args.seed,
                replan_steps=args.replan_steps,
                max_steps=args.max_steps,
                camera_size=args.camera_size,
            )
            rows.append(row)
            print(
                f"[{args.suite} t{tid}] {'PASS' if row['success'] else 'FAIL'} "
                f"steps={row['sim_steps']} q={row['queries']} wall={row['wall_s']:.1f}s | {row['task_language']}",
                flush=True,
            )

    sr = 100.0 * sum(1 for r in rows if r["success"]) / max(1, len(rows))
    summary = {
        "suite": args.suite,
        "init_state_idx": args.init_state_idx,
        "n": len(rows),
        "successes": sum(1 for r in rows if r["success"]),
        "sr_pct": round(sr, 2),
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
        "mean_steps": round(float(np.mean([r["sim_steps"] for r in rows])), 1),
        "mean_queries": round(float(np.mean([r["queries"] for r in rows])), 1),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== {args.suite} pi0.5 standalone: {summary['successes']}/{summary['n']} ({sr:.1f}%) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
