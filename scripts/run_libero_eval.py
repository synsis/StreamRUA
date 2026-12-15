#!/usr/bin/env python3
"""Controlled LIBERO / LIBERO-PRO evaluation runner for StreamRUA.

Supports clean ablations over the same official tasks & DeepSeek-V4.1-Flash-1214:
  --dispatch-mode complete | stream_global | stream_evidence
  --thinking-policy off | low | high | adaptive
  --realtime-1x          (enable 20Hz wall-clock pacing during LLM waits)
  --disturb-step N --disturb-dx X --disturb-dy Y  (controlled mid-flight target shift)
  --no-release-guard     (ablate irreversible-release safety gate)
  --vlm-decider-model glm-5-3-flash (enable fast visual Decider for replan & done verify)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrua.clock import SessionClock, timing_table
from streamrua.decide.local import LocalDecider
from streamrua.decide.vlm import VLMDecider
from streamrua.envs.libero_rt import LiberoRealtimeExecutor
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.inferhub import InferHubStreamProvider
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.telemetry import Telemetry


async def run_one_task(args: argparse.Namespace, task_id: int, out_dir: Path) -> dict:
    task_dir = out_dir / f"{args.suite}_t{task_id}_s{args.init_state_idx}"
    task_dir.mkdir(parents=True, exist_ok=True)

    clock = SessionClock()
    ring = ObservationRing()
    scene_mgr = SceneTableManager(incarnation_shift_m=args.incarnation_shift_m)
    telemetry = Telemetry(task_dir / "events.jsonl", clock)

    executor = LiberoRealtimeExecutor(
        suite=args.suite,
        task_id=task_id,
        init_state_idx=args.init_state_idx,
        seed=args.seed,
        sam3_url=args.sam3_url,
        clock=clock,
        ring=ring,
        scene_mgr=scene_mgr,
        realtime_1x=args.realtime_1x,
        disturb_after_steps=args.disturb_step if args.disturb_step > 0 else None,
        disturb_shift_xy=(args.disturb_dx, args.disturb_dy),
    )

    provider = InferHubStreamProvider(
        model=args.model,
        base_url=args.api_url,
        key_file=args.key_file,
        thinking_mode="off" if args.thinking_policy == "adaptive" else args.thinking_policy,
    )

    if args.vlm_decider_model:
        dec_prov = InferHubStreamProvider(
            model=args.vlm_decider_model,
            base_url=args.api_url,
            key_file=args.key_file,
            thinking_mode="off",
        )
        decider = VLMDecider(dec_prov)
    else:
        decider = LocalDecider()

    gate = SafetyGate(
        decider=decider if args.enable_vlm_risk else None,
        enable_release_guard=not args.no_release_guard,
        enable_vlm_risk=args.enable_vlm_risk,
    )
    admission = EvidenceAdmission(
        global_invalidation_only=(args.dispatch_mode == "stream_global"),
    )
    cfg = BrainConfig(
        max_turns=args.max_turns,
        max_seconds=args.max_seconds,
        dispatch_mode=args.dispatch_mode,
        thinking_policy=args.thinking_policy,
        enable_replan_watch=not args.no_replan_watch,
        enable_early_done=args.enable_early_done,
        verify_done=bool(args.vlm_decider_model),
    )

    try:
        snap = executor.reset()
        telemetry.event("scene_init", task=executor.task_language, n_elements=len(snap.elements), elements=snap.lines())
        brain = StreamRUABrain(
            provider=provider,
            decider=decider,
            ring=ring,
            executor=executor,
            gate=gate,
            admission=admission,
            clock=clock,
            config=cfg,
            telemetry=telemetry,
        )
        res = await brain.run(executor.task_language)
    finally:
        executor.close()
        telemetry.close()

    table_txt = timing_table(res.timings)
    (task_dir / "six_clocks.txt").write_text(table_txt + "\n", encoding="utf-8")

    summary = {
        "suite": args.suite,
        "task_id": task_id,
        "task_name": executor.task_name,
        "task_language": executor.task_language,
        "init_state_idx": args.init_state_idx,
        "dispatch_mode": args.dispatch_mode,
        "thinking_policy": args.thinking_policy,
        "realtime_1x": args.realtime_1x,
        "release_guard": not args.no_release_guard,
        "disturb": [args.disturb_step, args.disturb_dx, args.disturb_dy],
        "status": res.status,
        "success": res.success,
        "turns": res.turns,
        "commands_parsed": res.commands_parsed,
        "commands_dispatched": res.commands_dispatched,
        "commands_rebound": res.commands_rebound,
        "commands_invalidated": res.commands_invalidated,
        "safety_denials": res.safety_denials,
        "midstream_preemptions": res.midstream_preemptions,
        "early_done_hits": res.early_done_hits,
        "ttfm_ms": res.ttfm_ms,
        "wall_s": res.wall_s,
        "idle_wait_s": res.idle_wait_s,
        "sim_steps": res.sim_steps,
        "error": res.error,
    }
    (task_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tag = "WIN " if res.success else "FAIL"
    print(
        f"[{args.dispatch_mode}/{args.thinking_policy}] {args.suite}_t{task_id}_s{args.init_state_idx} "
        f"{tag} turns={res.turns} disp={res.commands_dispatched} reb={res.commands_rebound} "
        f"inv={res.commands_invalidated} sdeny={res.safety_denials} pre={res.midstream_preemptions} "
        f"ttfm={res.ttfm_ms}ms wall={res.wall_s:.1f}s steps={res.sim_steps}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial_swap")
    ap.add_argument("--tasks", default="0,1,2,3,4")
    ap.add_argument("--init-state-idx", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="deepseek-v41-flash-1214")
    ap.add_argument("--vlm-decider-model", default="")
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--key-file", default=os.environ.get("OPENAI_API_KEY_FILE", ""))
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--dispatch-mode", choices=["complete", "stream_global", "stream_evidence"], default="stream_evidence")
    ap.add_argument("--thinking-policy", choices=["off", "low", "high", "adaptive"], default="off")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=180.0)
    ap.add_argument("--realtime-1x", action="store_true")
    ap.add_argument("--no-release-guard", action="store_true")
    ap.add_argument("--no-replan-watch", action="store_true")
    ap.add_argument("--enable-early-done", action="store_true")
    ap.add_argument("--enable-vlm-risk", action="store_true")
    ap.add_argument("--incarnation-shift-m", type=float, default=0.06)
    ap.add_argument("--disturb-step", type=int, default=0)
    ap.add_argument("--disturb-dx", type=float, default=0.0)
    ap.add_argument("--disturb-dy", type=float, default=0.0)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_ids = [int(x.strip()) for x in args.tasks.split(",") if x.strip()]

    results = []
    for tid in task_ids:
        results.append(asyncio.run(run_one_task(args, tid, out_dir)))

    wins = sum(1 for r in results if r["success"])
    ttfms = [r["ttfm_ms"] for r in results if r["ttfm_ms"] is not None]
    agg = {
        "n": len(results),
        "wins": wins,
        "sr_pct": round(100.0 * wins / max(1, len(results)), 1),
        "mean_ttfm_ms": round(sum(ttfms) / len(ttfms), 1) if ttfms else None,
        "mean_wall_s": round(sum(r["wall_s"] for r in results) / max(1, len(results)), 2),
        "mean_turns": round(sum(r["turns"] for r in results) / max(1, len(results)), 2),
        "total_rebound": sum(r["commands_rebound"] for r in results),
        "total_invalidated": sum(r["commands_invalidated"] for r in results),
        "total_safety_denials": sum(r["safety_denials"] for r in results),
        "total_preemptions": sum(r["midstream_preemptions"] for r in results),
        "episodes": results,
    }
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== AGGREGATE ({args.dispatch_mode}/{args.thinking_policy}) "
        f"SR={agg['sr_pct']}% ({wins}/{len(results)}) mean_ttfm={agg['mean_ttfm_ms']}ms "
        f"mean_wall={agg['mean_wall_s']}s turns={agg['mean_turns']} "
        f"rebound={agg['total_rebound']} inv={agg['total_invalidated']} sdeny={agg['total_safety_denials']} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
