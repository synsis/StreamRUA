#!/usr/bin/env python3
"""Official RoboDojo (Isaac Sim 5.1, Dual-Arm ARX-X5, pure RGB) evaluation runner for StreamRUA.

Runs unmodified official RoboDojo task environments (`arx_x5`, pure RGB + proprioception,
zero privileged GT, zero edits to `rua/`) through StreamRUA's full-duplex SSE streaming
brain (`InferHubStreamProvider`, `LineParser`, `SessionClock`, Six Clocks, `SafetyGate`,
`EvidenceAdmission`).

Usage (1-episode smoke test):
  ROBODOJO_ROOT=/path/to/RoboDojo python scripts/run_robodojo_eval.py \
    --tasks general_pickup --seeds 0 \
    --model deepseek-v41-flash-1214 \
    --api-url https://your-openai-compatible-endpoint/v1 \
    --sam3-url http://127.0.0.1:8114 \
    --output-dir outputs/robodojo_smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

STREAMRUA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STREAMRUA_ROOT / "src"))

# Canonical 42 base simulation tasks from official RoboDojo task_inventory.py (5 capability dimensions).
DIMENSION_TASKS: dict[str, tuple[str, ...]] = {
    "generalization": (
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ),
    "memory": (
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ),
    "precision": (
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ),
    "long-horizon": (
        "fill_pen_holder",
        "classify_objects",
        "put_bottles_into_dustbin",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ),
    "open": (
        "align_blocks",
        "general_pickup",
        "solve_equation",
        "stack_blocks_by_language",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ),
}

ALL_42_TASKS: list[str] = [t for tasks in DIMENSION_TASKS.values() for t in tasks]
TASK_TO_DIMENSION: dict[str, str] = {t: dim for dim, tasks in DIMENSION_TASKS.items() for t in tasks}

CORE6_TASKS = [
    "general_pickup",
    "stack_blocks",
    "stack_bowls",
    "press_by_number",
    "put_bottles_into_dustbin",
    "stack_blocks_by_language",
]

FIVE_DIM_10_TASKS = [
    "general_pickup",
    "stack_blocks",
    "stack_blocks_by_language",
    "put_bottles_into_dustbin",
    "build_tower",
    "stack_bowls",
    "classify_objects",
    "deposit_coin",
    "swap_blocks",
    "press_by_number",
]

DEFAULT_TASKS = list(ALL_42_TASKS)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _parse_tasks(task_arg: str, tasks_arg: str) -> list[str]:
    spec = task_arg.strip() if task_arg.strip() else tasks_arg.strip()
    low = spec.lower()
    if not spec or low in ("all", "all42"):
        return list(ALL_42_TASKS)
    if low == "core6":
        return list(CORE6_TASKS)
    if low == "5dim10":
        return list(FIVE_DIM_10_TASKS)
    out: list[str] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        pl = part.lower()
        if pl in DIMENSION_TASKS:
            out.extend(DIMENSION_TASKS[pl])
        elif pl in ("all", "all42"):
            out.extend(ALL_42_TASKS)
        elif pl == "core6":
            out.extend(CORE6_TASKS)
        elif pl == "5dim10":
            out.extend(FIVE_DIM_10_TASKS)
        elif part in TASK_TO_DIMENSION:
            out.append(part)
        else:
            raise ValueError(f"Unknown RoboDojo task or dimension: {part!r}")
    return list(dict.fromkeys(out))


def _parse_seeds(seeds_arg: str) -> list[int]:
    out: list[int] = []
    for part in seeds_arg.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"No valid seeds parsed from {seeds_arg!r}")
    return list(dict.fromkeys(out))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Official RoboDojo (Isaac Sim 5.1) evaluation runner for StreamRUA")
    ap.add_argument("--task", default="", help="Single RoboDojo task name (e.g. general_pickup)")
    ap.add_argument("--tasks", default="general_pickup", help="Task list, dimension, 'core6', '5dim10', or 'all' (42 tasks)")
    ap.add_argument("--seeds", default="0", help="Layout IDs (e.g. 0 or 0,1 or 0-1)")
    ap.add_argument("--eval-seed-set", type=int, default=0, help="RoboDojo Eval_Layout seed directory (0, 1, or 2)")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--robodojo-root", default=os.environ.get("ROBODOJO_ROOT", ""))
    ap.add_argument("--cache-dir", default=str(STREAMRUA_ROOT / ".cache" / "robodojo"))
    ap.add_argument("--model", default="deepseek-v41-flash-1214")
    ap.add_argument("--vlm-decider-model", default="")
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--wire-api", choices=["chat", "responses"], default="chat")
    ap.add_argument("--key-file", default=os.environ.get("OPENAI_API_KEY_FILE", ""))
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--dispatch-mode", choices=["complete", "stream_global", "stream_evidence"], default="stream_evidence")
    ap.add_argument(
        "--thinking-policy",
        choices=["off", "low", "medium", "high", "adaptive", "adaptive_mid", "adaptive_high", "adaptive_smart"],
        default="adaptive",
    )
    ap.add_argument("--thinking-high-level", choices=["off", "low", "medium", "high"], default="low")
    ap.add_argument("--thinking-base-level", choices=["off", "low", "medium", "high"], default="off")
    ap.add_argument("--thinking-warmup-turns", type=int, default=1)
    ap.add_argument("--thinking-budget-guard-s", type=float, default=0.0)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=240.0)
    ap.add_argument("--worker-timeout", type=float, default=0.0, help="Per-task worker timeout seconds (0 = auto)")
    ap.add_argument("--resume", action="store_true", help="Skip episodes with matching completed summary.json")
    ap.add_argument("--incarnation-shift-m", type=float, default=0.06)
    ap.add_argument("--no-curobo", action="store_true")
    ap.add_argument("--no-stereo-rebind", action="store_true")
    ap.add_argument("--no-release-guard", action="store_true")
    ap.add_argument("--no-replan-watch", action="store_true")
    ap.add_argument("--no-sam3", action="store_true")
    ap.add_argument("--no-som", action="store_true")
    ap.add_argument("--no-release-prompt-hint", action="store_true")
    ap.add_argument("--enable-early-done", action="store_true")
    ap.add_argument("--enable-vlm-risk", action="store_true")
    ap.add_argument("--enable-history", action="store_true", help="Keep full KV-cached multi-turn multimodal conversation history")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--single-task-worker", action="store_true", help=argparse.SUPPRESS)
    return ap


def _resolve_thinking_args(args: argparse.Namespace) -> tuple[str, str, str, int, float]:
    """Map legacy RoboDojo preset names cleanly onto general BrainConfig thinking parameters."""
    pol = str(args.thinking_policy).strip().lower()
    hi = str(getattr(args, "thinking_high_level", "low")).strip().lower()
    base = str(getattr(args, "thinking_base_level", "off")).strip().lower()
    warmup = int(getattr(args, "thinking_warmup_turns", 1))
    guard = float(getattr(args, "thinking_budget_guard_s", 0.0))
    if pol == "adaptive_smart":
        return "adaptive", "high", "low", max(warmup, 4), guard
    if pol == "adaptive_mid":
        return "adaptive", "high", "low", warmup, guard
    if pol == "adaptive_high":
        return "adaptive", "high", "off", warmup, guard
    return pol, hi, base, warmup, guard


def _run_single_task_inproc(args: argparse.Namespace, task_name: str, seeds: list[int], out_dir: Path) -> list[dict]:
    """Launch Isaac Sim once for `task_name`, run all requested layout seeds, and close cleanly."""
    from streamrua.envs.robodojo_rt import (
        MainThreadSimBridge,
        RoboDojoRealtimeExecutor,
        build_official_eval_env,
        ensure_robodojo_sys_path,
    )

    rd_root = ensure_robodojo_sys_path(args.robodojo_root)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    for sub in ("logs", "data", "cache", "warp"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["XDG_CACHE_HOME"] = str(cache_dir)
    os.environ["WARP_CACHE_DIR"] = str(cache_dir / "warp")
    os.environ["OMNI_USER_DATA_DIR"] = str(cache_dir / "data")
    os.environ["OMNI_CACHE_DIR"] = str(cache_dir / "cache")
    os.environ["ROBODOJO_ROOT"] = str(rd_root)
    os.environ["ROBODOJO_SKIP_ASSET_CHECK"] = "1"

    # Never run with CWD inside rua/; run inside out_dir so no stray files land in rua/
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(str(out_dir))

    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    kit_threads = os.environ.get("ISAAC_KIT_THREADS", "").strip()
    extra_kit = " --/renderer/multiGpu/enabled=False"
    if kit_threads.isdigit() and int(kit_threads) > 0:
        extra_kit += (
            f" --/plugins/carb.tasking.plugin/threadCount={kit_threads}"
            f" --/plugins/omni.tbb.globalcontrol/maxThreadCount={kit_threads}"
        )
    kit_args = (
        f"--/log/file={cache_dir}/kit_{task_name}.log "
        f"--/app/tokens/logs={cache_dir}/logs "
        f"--/app/tokens/data={cache_dir}/data "
        f"--/app/tokens/cache={cache_dir}/cache"
        f"{extra_kit}"
    )
    app_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args(
        ["--headless", "--enable_cameras", "--device", f"cuda:{int(args.device_id)}", "--kit_args", kit_args]
    )
    add_zero_delay_kit_args(app_args)
    app_launcher = AppLauncher(app_args)
    simulation_app = app_launcher.app

    from streamrua.clock import SessionClock, timing_table
    from streamrua.decide.local import LocalDecider
    from streamrua.decide.vlm import VLMDecider
    from streamrua.perception.ring import ObservationRing
    from streamrua.perception.scene_table import SceneTableManager
    from streamrua.providers.inferhub import InferHubStreamProvider
    from streamrua.providers.responses import ResponsesStreamProvider
    from streamrua.runtime.brain import BrainConfig, StreamRUABrain
    from streamrua.runtime.evidence import EvidenceAdmission
    from streamrua.safety.gate import SafetyGate, WorkspaceBounds
    from streamrua.telemetry import Telemetry

    results: list[dict] = []
    env = None
    try:
        env = build_official_eval_env(
            task_name=task_name,
            eval_seed=args.eval_seed_set,
            device_id=args.device_id,
            simulation_app=simulation_app,
            save_dir=out_dir / f"_robodojo_raw_{task_name}",
            robodojo_root=rd_root,
        )

        def _run_episode_sync(layout_id: int) -> dict:
            ep_dir = out_dir / f"robodojo_{task_name}_s{layout_id}"
            ep_dir.mkdir(parents=True, exist_ok=True)

            clock = SessionClock()
            ring = ObservationRing()
            scene_mgr = SceneTableManager(incarnation_shift_m=args.incarnation_shift_m)
            telemetry = Telemetry(ep_dir / "events.jsonl", clock)
            sim_bridge = MainThreadSimBridge()

            executor = RoboDojoRealtimeExecutor(
                env=env,
                task_name=task_name,
                layout_id=layout_id,
                sam3_url="" if args.no_sam3 else args.sam3_url,
                clock=clock,
                ring=ring,
                scene_mgr=scene_mgr,
                use_curobo=not args.no_curobo,
                enable_stereo_rebind=not args.no_stereo_rebind,
                live_preempt=not args.no_replan_watch,
                sim_bridge=sim_bridge,
            )

            if args.wire_api == "responses":
                provider = ResponsesStreamProvider(
                    model=args.model,
                    base_url=args.api_url,
                    key_file=args.key_file,
                    thinking_mode="low" if args.thinking_policy in ("off", "adaptive", "adaptive_mid", "adaptive_high", "adaptive_smart") else args.thinking_policy,
                )
            else:
                provider = InferHubStreamProvider(
                    model=args.model,
                    base_url=args.api_url,
                    key_file=args.key_file,
                    thinking_mode=(
                        "low"
                        if args.thinking_policy in ("adaptive_mid", "adaptive_smart")
                        else ("off" if args.thinking_policy in ("adaptive", "adaptive_high") else args.thinking_policy)
                    ),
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

            rd_bounds = WorkspaceBounds(
                x_min=-0.75,
                x_max=0.75,
                y_min=-0.55,
                y_max=0.45,
                z_min=0.72,
                z_max=1.40,
                max_lift_m=0.35,
                max_delta_m=0.40,
            )
            gate = SafetyGate(
                decider=decider if args.enable_vlm_risk else None,
                bounds=rd_bounds,
                max_release_height_m=0.10,
                max_release_xy_m=0.16,
                enable_release_guard=not args.no_release_guard,
                enable_vlm_risk=args.enable_vlm_risk,
            )
            admission = EvidenceAdmission(
                max_evidence_age_s=3600.0,
                global_invalidation_only=(args.dispatch_mode == "stream_global"),
            )
            t_pol, t_hi, t_base, t_warm, t_guard = _resolve_thinking_args(args)
            cfg = BrainConfig(
                max_turns=args.max_turns,
                max_seconds=args.max_seconds,
                dispatch_mode=args.dispatch_mode,
                thinking_policy=t_pol,
                thinking_high_level=t_hi,
                thinking_base_level=t_base,
                thinking_warmup_turns=t_warm,
                thinking_budget_guard_s=t_guard,
                enable_replan_watch=not args.no_replan_watch,
                enable_early_done=args.enable_early_done,
                enable_skill_lane=False,
                enable_som=not args.no_som,
                has_sam3=not args.no_sam3,
                release_prompt_hint=not args.no_release_prompt_hint,
                verify_done=bool(args.vlm_decider_model),
                embodiment_summary="a dual-arm parallel-jaw robot over continuous calibrated RGB + proprioception",
                supports_composite_pick_place=True,
                frame_convention_note="",
                enable_no_gain_guard=True,
                enable_history=bool(args.enable_history),
            )

            t_ep0 = time.monotonic()
            home_steps = 0
            brain_holder: dict[str, object] = {}
            done_ev = threading.Event()
            try:
                # Reset synchronously on main thread (zero asyncio conflict with omni.kit.async_engine!)
                snap = executor.reset()
                cfg.env_prompt_notes = executor.env_prompt_notes()
                telemetry.event(
                    "scene_init",
                    task=executor.task_language,
                    task_name=task_name,
                    layout_id=layout_id,
                    requires_home=executor.requires_home,
                    step_lim=executor.step_lim,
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

                def _brain_worker() -> None:
                    nonlocal home_steps
                    try:
                        async def _drive() -> object:
                            nonlocal home_steps
                            r = await brain.run(executor.task_language)
                            if not executor.is_success() and not executor.is_unstable() and not executor.env.end_flag[0]:
                                if (
                                    executor.requires_home
                                    and r.status in ("done", "budget", "max_turns", "timeout", "stuck")
                                ):
                                    home_steps = await executor.return_arms_home(safe_empty_only=False)
                                elif (
                                    executor.allow_safe_home_on_empty_done
                                    and r.status == "done"
                                    and not executor.has_held_object()
                                ):
                                    home_steps = await executor.return_arms_home(safe_empty_only=True)
                            return r

                        brain_holder["res"] = asyncio.run(_drive())
                    except BaseException as exc:
                        brain_holder["exc"] = exc
                    finally:
                        done_ev.set()
                        sim_bridge.stop()

                worker = threading.Thread(target=_brain_worker, name="streamrua-brain-loop", daemon=True)
                worker.start()
                # Main thread synchronously executes Isaac Sim actions requested by the brain thread
                sim_bridge.serve_until_done(done_ev)
                worker.join(timeout=30.0)
                if "exc" in brain_holder:
                    raise brain_holder["exc"]  # type: ignore[misc]
                res = brain_holder["res"]
                official_ok, official_score = executor.finalize_official_score()
            finally:
                executor.close()
                telemetry.close()

            wall_s = round(time.monotonic() - t_ep0, 3)
            unstable = executor.is_unstable()
            res.success = official_ok and not unstable
            if unstable:
                res.status = "unstable"
            elif official_ok:
                res.status = "success"
            res.wall_s = wall_s
            res.sim_steps = executor._sim_step()

            table_txt = timing_table(res.timings)
            (ep_dir / "six_clocks.txt").write_text(table_txt + "\n", encoding="utf-8")

            summary = {
                "suite": "robodojo_arx_x5",
                "dimension": TASK_TO_DIMENSION.get(task_name, "unknown"),
                "task_name": task_name,
                "task_language": executor.task_language,
                "layout_id": layout_id,
                "eval_seed_set": args.eval_seed_set,
                "model": args.model,
                "dispatch_mode": args.dispatch_mode,
                "thinking_policy": args.thinking_policy,
                "max_turns": args.max_turns,
                "max_seconds": args.max_seconds,
                "release_guard": not args.no_release_guard,
                "status": res.status,
                "unstable": unstable,
                "success": res.success,
                "score": 0.0 if unstable else official_score,
                "requires_home": executor.requires_home,
                "home_steps": home_steps,
                "observe_steps": getattr(executor, "_observe_steps", 0),
                "stereo_refinements": executor._stereo_refinements,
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
                "step_lim": executor.step_lim,
                "error": res.error,
            }
            _atomic_write_json(ep_dir / "summary.json", summary)
            tag = "UNST" if unstable else ("WIN " if res.success else "FAIL")
            print(
                f"[RoboDojo|{TASK_TO_DIMENSION.get(task_name, '?')}|{args.dispatch_mode}/{args.thinking_policy}] {task_name}_s{layout_id} "
                f"{tag} score={summary['score']:.1f} turns={res.turns} disp={res.commands_dispatched} "
                f"reb={res.commands_rebound} stereo={executor._stereo_refinements} inv={res.commands_invalidated} "
                f"sdeny={res.safety_denials} ttfm={res.ttfm_ms}ms wall={res.wall_s:.1f}s steps={res.sim_steps}/{executor.step_lim}",
                flush=True,
            )
            return summary

        for layout_id in seeds:
            results.append(_run_episode_sync(layout_id))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            simulation_app.close()
        except Exception:
            pass
    return results


def _load_matching_resume(sf: Path, args: argparse.Namespace, task_name: str, layout_id: int) -> dict | None:
    if not sf.is_file():
        return None
    try:
        d = json.loads(sf.read_text(encoding="utf-8"))
    except Exception:
        return None
    if d.get("error") is not None or d.get("status") in ("error", "worker_timeout"):
        return None
    if (
        d.get("task_name") != task_name
        or int(d.get("layout_id", -1)) != int(layout_id)
        or int(d.get("eval_seed_set", -1)) != int(args.eval_seed_set)
        or d.get("model") != args.model
        or d.get("dispatch_mode") != args.dispatch_mode
        or d.get("thinking_policy") != args.thinking_policy
        or int(d.get("max_turns", -1)) != int(args.max_turns)
        or abs(float(d.get("max_seconds", -1.0)) - float(args.max_seconds)) > 1e-3
    ):
        return None
    return d


def _summarize_subset(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r.get("unstable") and r.get("status") not in ("error", "worker_timeout")]
    unstable = [r for r in rows if r.get("unstable")]
    timeouts = [r for r in rows if r.get("status") == "worker_timeout"]
    errors = [r for r in rows if r.get("status") == "error"]
    # Official eval_env.py excludes unstable episodes from valid denominator; errors/timeouts count as valid=0 failures if counted,
    # so we expose both valid (non-unstable, non-error) and official_eval_denom (non-unstable).
    eval_rows = [r for r in rows if not r.get("unstable")]
    wins = sum(1 for r in eval_rows if r.get("success"))
    scores = [float(r.get("score", 0.0)) for r in eval_rows]
    ttfms = [r["ttfm_ms"] for r in eval_rows if r.get("ttfm_ms") is not None]
    return {
        "n_total": len(rows),
        "n_valid": len(eval_rows),
        "n_clean": len(valid),
        "n_unstable": len(unstable),
        "n_timeout": len(timeouts),
        "n_error": len(errors),
        "wins": wins,
        "sr_pct": round(100.0 * wins / max(1, len(eval_rows)), 1),
        "mean_score": round(sum(scores) / max(1, len(scores)), 2),
        "mean_ttfm_ms": round(sum(ttfms) / len(ttfms), 1) if ttfms else None,
        "mean_wall_s": round(sum(float(r.get("wall_s", 0.0)) for r in eval_rows) / max(1, len(eval_rows)), 2),
        "mean_turns": round(sum(float(r.get("turns", 0.0)) for r in eval_rows) / max(1, len(eval_rows)), 2),
        "total_rebound": sum(int(r.get("commands_rebound", 0)) for r in eval_rows),
        "total_stereo_refinements": sum(int(r.get("stereo_refinements", 0)) for r in eval_rows),
        "total_invalidated": sum(int(r.get("commands_invalidated", 0)) for r in eval_rows),
        "total_safety_denials": sum(int(r.get("safety_denials", 0)) for r in eval_rows),
        "total_preemptions": sum(int(r.get("midstream_preemptions", 0)) for r in eval_rows),
    }


def _write_aggregate(out_dir: Path, args: argparse.Namespace, results: list[dict]) -> dict:
    overall = _summarize_subset(results)
    by_dim: dict[str, dict] = {}
    for dim in DIMENSION_TASKS:
        dim_rows = [r for r in results if (r.get("dimension") or TASK_TO_DIMENSION.get(r.get("task_name", ""))) == dim]
        if dim_rows:
            by_dim[dim] = _summarize_subset(dim_rows)
    agg = {
        "suite": "robodojo_arx_x5",
        "model": args.model,
        "dispatch_mode": args.dispatch_mode,
        "thinking_policy": args.thinking_policy,
        "eval_seed_set": args.eval_seed_set,
        "max_turns": args.max_turns,
        "max_seconds": args.max_seconds,
        "n": overall["n_valid"],
        **overall,
        "by_dimension": by_dim,
        "episodes": results,
    }
    _atomic_write_json(out_dir / "aggregate.json", agg)
    print(
        f"=== ROBODOJO AGGREGATE ({args.dispatch_mode}/{args.thinking_policy}) "
        f"SR={agg['sr_pct']}% ({agg['wins']}/{agg['n_valid']} valid; total={agg['n_total']} unst={agg['n_unstable']} to={agg['n_timeout']} err={agg['n_error']}) "
        f"mean_score={agg['mean_score']} mean_ttfm={agg['mean_ttfm_ms']}ms mean_wall={agg['mean_wall_s']}s "
        f"rebound={agg['total_rebound']} stereo={agg['total_stereo_refinements']} "
        f"inv={agg['total_invalidated']} sdeny={agg['total_safety_denials']} ===",
        flush=True,
    )
    return agg


def _run_worker_with_timeout(cmd: list[str], timeout_s: float) -> tuple[int, bool]:
    proc = subprocess.Popen(cmd, env=os.environ.copy(), start_new_session=True)
    try:
        rc = proc.wait(timeout=timeout_s)
        return rc, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        return -9, True


def main() -> None:
    ap = _build_parser()
    args = ap.parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = _parse_tasks(args.task, args.tasks)
    seeds = _parse_seeds(args.seeds)

    # Single task or worker mode: run directly inside this Isaac Sim process
    if len(tasks) == 1 or args.single_task_worker:
        task_name = tasks[0]
        cached: dict[int, dict] = {}
        pending_seeds: list[int] = []
        for sid in seeds:
            sf = out_dir / f"robodojo_{task_name}_s{sid}" / "summary.json"
            prev = _load_matching_resume(sf, args, task_name, sid) if args.resume else None
            if prev is not None:
                cached[sid] = prev
            else:
                pending_seeds.append(sid)
        new_results = _run_single_task_inproc(args, task_name, pending_seeds, out_dir) if pending_seeds else []
        by_sid = dict(cached)
        for r in new_results:
            by_sid[int(r["layout_id"])] = r
        results = [by_sid[sid] for sid in seeds if sid in by_sid]
        if not args.single_task_worker:
            _write_aggregate(out_dir, args, results)
        return

    # Multi-task suite: run ONE isolated Isaac Sim process per task sequentially (<=1 GPU instance!)
    all_results: list[dict] = []
    for idx, task_name in enumerate(tasks, 1):
        pending_seeds: list[int] = []
        cached_rows: dict[int, dict] = {}
        previous_files: dict[int, os.stat_result] = {}
        for sid in seeds:
            sf = out_dir / f"robodojo_{task_name}_s{sid}" / "summary.json"
            prev = _load_matching_resume(sf, args, task_name, sid) if args.resume else None
            if prev is not None:
                cached_rows[sid] = prev
            else:
                pending_seeds.append(sid)
                if sf.is_file():
                    previous_files[sid] = sf.stat()

        if not pending_seeds:
            print(f"\n>>> [{idx}/{len(tasks)}] Resume SKIP (complete): task={task_name} seeds={seeds}", flush=True)
            for sid in seeds:
                all_results.append(cached_rows[sid])
            _write_aggregate(out_dir, args, all_results)
            continue

        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--single-task-worker", "--task", task_name]
        cmd.extend(["--seeds", ",".join(str(s) for s in pending_seeds)])
        cmd.extend(["--eval-seed-set", str(args.eval_seed_set)])
        cmd.extend(["--device-id", str(args.device_id)])
        cmd.extend(["--robodojo-root", str(args.robodojo_root)])
        cmd.extend(["--cache-dir", str(args.cache_dir)])
        cmd.extend(["--model", str(args.model)])
        if args.vlm_decider_model:
            cmd.extend(["--vlm-decider-model", str(args.vlm_decider_model)])
        cmd.extend(["--api-url", str(args.api_url)])
        cmd.extend(["--wire-api", str(args.wire_api)])
        if args.key_file:
            cmd.extend(["--key-file", str(args.key_file)])
        cmd.extend(["--sam3-url", str(args.sam3_url)])
        cmd.extend(["--dispatch-mode", str(args.dispatch_mode)])
        cmd.extend(["--thinking-policy", str(args.thinking_policy)])
        cmd.extend(["--thinking-high-level", str(args.thinking_high_level)])
        cmd.extend(["--thinking-base-level", str(args.thinking_base_level)])
        cmd.extend(["--thinking-warmup-turns", str(args.thinking_warmup_turns)])
        cmd.extend(["--thinking-budget-guard-s", str(args.thinking_budget_guard_s)])
        cmd.extend(["--max-turns", str(args.max_turns)])
        cmd.extend(["--max-seconds", str(args.max_seconds)])
        cmd.extend(["--incarnation-shift-m", str(args.incarnation_shift_m)])
        cmd.extend(["--output-dir", str(out_dir)])
        for flag_attr, flag_cli in (
            ("no_curobo", "--no-curobo"),
            ("no_stereo_rebind", "--no-stereo-rebind"),
            ("no_release_guard", "--no-release-guard"),
            ("no_replan_watch", "--no-replan-watch"),
            ("no_sam3", "--no-sam3"),
            ("no_som", "--no-som"),
            ("no_release_prompt_hint", "--no-release-prompt-hint"),
            ("enable_early_done", "--enable-early-done"),
            ("enable_vlm_risk", "--enable-vlm-risk"),
            ("enable_history", "--enable-history"),
        ):
            if getattr(args, flag_attr):
                cmd.append(flag_cli)

        timeout_s = float(args.worker_timeout) if args.worker_timeout > 0 else float(args.max_seconds * len(pending_seeds) + 180.0)
        print(
            f"\n>>> [{idx}/{len(tasks)}] Launching sequential RoboDojo worker: "
            f"task={task_name} ({TASK_TO_DIMENSION.get(task_name, '?')}) seeds={pending_seeds} timeout={timeout_s:.0f}s",
            flush=True,
        )
        rc, timed_out = _run_worker_with_timeout(cmd, timeout_s=timeout_s)
        for sid in seeds:
            if sid in cached_rows:
                all_results.append(cached_rows[sid])
                continue
            sf = out_dir / f"robodojo_{task_name}_s{sid}" / "summary.json"
            # _atomic_write_json replaces the file even for identical results.
            # A worker can finish some layouts before failing on the next one.
            previous = previous_files.get(sid)
            if sf.is_file() and (
                previous is None or not os.path.samestat(previous, sf.stat())
            ):
                all_results.append(json.loads(sf.read_text(encoding="utf-8")))
            else:
                all_results.append(
                    {
                        "suite": "robodojo_arx_x5",
                        "dimension": TASK_TO_DIMENSION.get(task_name, "unknown"),
                        "task_name": task_name,
                        "layout_id": sid,
                        "eval_seed_set": args.eval_seed_set,
                        "model": args.model,
                        "dispatch_mode": args.dispatch_mode,
                        "thinking_policy": args.thinking_policy,
                        "max_turns": args.max_turns,
                        "max_seconds": args.max_seconds,
                        "status": "worker_timeout" if timed_out else "error",
                        "unstable": False,
                        "success": False,
                        "score": 0.0,
                        "turns": 0,
                        "commands_parsed": 0,
                        "commands_dispatched": 0,
                        "commands_rebound": 0,
                        "commands_invalidated": 0,
                        "safety_denials": 0,
                        "midstream_preemptions": 0,
                        "ttfm_ms": None,
                        "wall_s": round(timeout_s, 1) if timed_out else 0.0,
                        "sim_steps": 0,
                        "error": f"worker_timeout_{int(timeout_s)}s" if timed_out else f"worker_exit_rc={rc}",
                    }
                )
        # Checkpoint aggregate after every task so live progress is always persisted atomically
        _write_aggregate(out_dir, args, all_results)

    _write_aggregate(out_dir, args, all_results)


if __name__ == "__main__":
    main()
