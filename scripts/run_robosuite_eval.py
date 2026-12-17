#!/usr/bin/env python3
"""Official CaP-Gym RoboSuite 1.5 cross-simulator evaluation runner for StreamRUA.

Evaluates StreamRUA across the 5 CaP-Gym RoboSuite 1.5 tasks:
  0: cube_lifting
  1: cube_stack
  2: cube_restack
  3: nut_assembly
  4: spill_wipe

Writes identical per-episode (`summary.json`, `events.jsonl`, `six_clocks.txt`)
and top-level (`aggregate.json`) artifacts as `run_libero_eval.py`.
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
from streamrua.envs.robosuite_rt import (
    CAPGYM_TASKS,
    RoboSuiteEvidenceAdmission,
    RoboSuiteRealtimeExecutor,
    resolve_capgym_task_id,
)
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.inferhub import InferHubStreamProvider
from streamrua.providers.responses import ResponsesStreamProvider
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.telemetry import Telemetry


def _parse_tasks(task_arg: str, tasks_arg: str) -> list[int]:
    spec = task_arg.strip() if task_arg.strip() else tasks_arg.strip()
    if not spec or spec.lower() == "all":
        return list(range(len(CAPGYM_TASKS)))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and all(tok.strip().isdigit() for tok in part.split("-", 1)):
            lo, hi = part.split("-", 1)
            for idx in range(int(lo), int(hi) + 1):
                out.append(resolve_capgym_task_id(idx))
        else:
            out.append(resolve_capgym_task_id(part))
    if not out:
        raise ValueError(f"No valid CaP-Gym tasks parsed from {spec!r}")
    return list(dict.fromkeys(out))


def _parse_seeds(seeds_arg: str) -> list[int]:
    out: list[int] = []
    for part in seeds_arg.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo_i, hi_i = int(lo), int(hi)
            if hi_i < lo_i:
                raise ValueError(f"Invalid seed range {part!r}")
            out.extend(range(lo_i, hi_i + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"No valid seeds parsed from {seeds_arg!r}")
    return list(dict.fromkeys(out))


async def run_one_episode(args: argparse.Namespace, task_id: int, seed: int, out_dir: Path) -> dict:
    task_slug = CAPGYM_TASKS[task_id][0]
    ep_dir = out_dir / f"capgym_{task_slug}_s{seed}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    clock = SessionClock()
    ring = ObservationRing()
    scene_mgr = SceneTableManager(incarnation_shift_m=args.incarnation_shift_m)
    telemetry = Telemetry(ep_dir / "events.jsonl", clock)

    executor = RoboSuiteRealtimeExecutor(
        task=task_id,
        seed=seed,
        sam3_url="" if args.no_sam3 else args.sam3_url,
        clock=clock,
        ring=ring,
        scene_mgr=scene_mgr,
        max_episode_steps=args.max_episode_steps,
        camera_size=args.camera_size,
        realtime_1x=args.realtime_1x,
        live_preempt=not args.no_replan_watch,
    )

    if args.wire_api == "responses":
        provider = ResponsesStreamProvider(
            model=args.model,
            base_url=args.api_url,
            key_file=args.key_file,
            thinking_mode="low" if args.thinking_policy in ("off", "adaptive") else args.thinking_policy,
        )
    else:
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
    admission = RoboSuiteEvidenceAdmission(
        executor=executor,
        global_invalidation_only=(args.dispatch_mode == "stream_global"),
    )
    cfg = BrainConfig(
        max_turns=args.max_turns,
        max_seconds=args.max_seconds,
        dispatch_mode=args.dispatch_mode,
        thinking_policy=args.thinking_policy,
        thinking_high_level=args.thinking_high_level,
        thinking_base_level=args.thinking_base_level,
        thinking_warmup_turns=args.thinking_warmup_turns,
        thinking_budget_guard_s=args.thinking_budget_guard_s,
        enable_replan_watch=not args.no_replan_watch,
        enable_early_done=args.enable_early_done,
        enable_skill_lane=False,
        enable_som=not args.no_som,
        has_sam3=not args.no_sam3,
        release_prompt_hint=not args.no_release_prompt_hint,
        verify_done=bool(args.vlm_decider_model),
        enable_history=bool(args.enable_history),
    )

    try:
        snap = executor.reset()
        telemetry.event(
            "scene_init",
            task=executor.task_language,
            true_task=executor.task_language,
            task_slug=executor.task_slug,
            seed=seed,
            primary_camera=executor.primary_camera,
            has_gripper=executor.has_gripper,
            n_elements=len(snap.elements),
            elements=snap.lines(),
        )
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
    (ep_dir / "six_clocks.txt").write_text(table_txt + "\n", encoding="utf-8")

    summary = {
        "suite": "capgym_robosuite",
        "task_id": task_id,
        "task_slug": executor.task_slug,
        "task_name": executor.task_name,
        "task_language": executor.task_language,
        "seed": seed,
        "init_state_idx": seed,
        "dispatch_mode": args.dispatch_mode,
        "thinking_policy": args.thinking_policy,
        "realtime_1x": args.realtime_1x,
        "release_guard": not args.no_release_guard,
        "disturb": [0, 0.0, 0.0, 0],
        "override_step": 0,
        "skill_lane": False,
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
        "vla_skill_calls": res.vla_skill_calls,
        "vla_skill_steps": res.vla_skill_steps,
        "override_react_ms": res.override_react_ms,
        "ttfm_ms": res.ttfm_ms,
        "wall_s": res.wall_s,
        "idle_wait_s": res.idle_wait_s,
        "sim_steps": res.sim_steps,
        "error": res.error,
    }
    (ep_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tag = "WIN " if res.success else "FAIL"
    print(
        f"[{args.dispatch_mode}/{args.thinking_policy}] {executor.task_name}_s{seed} "
        f"{tag} turns={res.turns} disp={res.commands_dispatched} "
        f"reb={res.commands_rebound} inv={res.commands_invalidated} sdeny={res.safety_denials} "
        f"pre={res.midstream_preemptions} ttfm={res.ttfm_ms}ms "
        f"wall={res.wall_s:.1f}s steps={res.sim_steps}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="CaP-Gym RoboSuite 1.5 evaluation runner for StreamRUA")
    ap.add_argument("--task", default="", help="Single task name or index (e.g. cube_lifting or 0)")
    ap.add_argument("--tasks", default="all", help="Comma list / range of tasks (e.g. cube_lifting,cube_stack or 0-4 or all)")
    ap.add_argument("--seeds", default="0-4", help="Seed list or range (e.g. 0-4 or 0,1,2)")
    ap.add_argument("--model", default="deepseek-v41-flash-1214")
    ap.add_argument("--vlm-decider-model", default="")
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--wire-api", choices=["chat", "responses"], default="chat")
    ap.add_argument("--key-file", default=os.environ.get("OPENAI_API_KEY_FILE", ""))
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--dispatch-mode", choices=["complete", "stream_global", "stream_evidence"], default="stream_evidence")
    ap.add_argument("--thinking-policy", choices=["off", "low", "medium", "high", "adaptive"], default="off")
    ap.add_argument("--thinking-high-level", choices=["off", "low", "medium", "high"], default="low")
    ap.add_argument("--thinking-base-level", choices=["off", "low", "medium", "high"], default="off")
    ap.add_argument("--thinking-warmup-turns", type=int, default=1)
    ap.add_argument("--thinking-budget-guard-s", type=float, default=0.0)
    ap.add_argument("--enable-history", action="store_true")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=180.0)
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--camera-size", type=int, default=512)
    ap.add_argument("--realtime-1x", action="store_true")
    ap.add_argument("--no-release-guard", action="store_true")
    ap.add_argument("--no-replan-watch", action="store_true")
    ap.add_argument("--no-sam3", action="store_true")
    ap.add_argument("--no-som", action="store_true")
    ap.add_argument("--no-release-prompt-hint", action="store_true")
    ap.add_argument("--enable-early-done", action="store_true")
    ap.add_argument("--enable-vlm-risk", action="store_true")
    ap.add_argument("--incarnation-shift-m", type=float, default=0.06)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_ids = _parse_tasks(args.task, args.tasks)
    seeds = _parse_seeds(args.seeds)

    results: list[dict] = []
    for tid in task_ids:
        for seed in seeds:
            results.append(asyncio.run(run_one_episode(args, tid, seed, out_dir)))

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
