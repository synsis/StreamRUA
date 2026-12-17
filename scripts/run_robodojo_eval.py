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
    --api-url http://127.0.0.1:8001/v1 \
    --sam3-url http://127.0.0.1:8114 \
    --output-dir outputs/robodojo_smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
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

DEFAULT_TASKS = [
    "general_pickup",
    "stack_blocks",
    "stack_bowls",
    "press_by_number",
    "put_bottles_into_dustbin",
    "stack_blocks_by_language",
]


def _parse_tasks(task_arg: str, tasks_arg: str) -> list[str]:
    spec = task_arg.strip() if task_arg.strip() else tasks_arg.strip()
    if not spec or spec.lower() == "all":
        return list(DEFAULT_TASKS)
    return list(dict.fromkeys(p.strip() for p in spec.split(",") if p.strip()))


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
    ap.add_argument("--tasks", default="general_pickup", help="Comma list of RoboDojo tasks or 'all'")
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
    ap.add_argument("--thinking-policy", choices=["off", "low", "high", "adaptive"], default="adaptive")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=240.0)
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
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--single-task-worker", action="store_true", help=argparse.SUPPRESS)
    return ap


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

    kit_args = (
        f"--/log/file={cache_dir}/kit_{task_name}.log "
        f"--/app/tokens/logs={cache_dir}/logs "
        f"--/app/tokens/data={cache_dir}/data "
        f"--/app/tokens/cache={cache_dir}/cache"
    )
    app_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args(["--headless", "--enable_cameras", "--kit_args", kit_args])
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
                global_invalidation_only=(args.dispatch_mode == "stream_global"),
            )
            cfg = BrainConfig(
                max_turns=args.max_turns,
                max_seconds=args.max_seconds,
                dispatch_mode=args.dispatch_mode,
                thinking_policy=args.thinking_policy,
                enable_replan_watch=not args.no_replan_watch,
                enable_early_done=args.enable_early_done,
                enable_skill_lane=False,
                enable_som=not args.no_som,
                has_sam3=not args.no_sam3,
                release_prompt_hint=not args.no_release_prompt_hint,
                verify_done=bool(args.vlm_decider_model),
                enable_no_gain_guard=True,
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
                            if not executor.is_success() and not executor.env.end_flag[0]:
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
            res.success = official_ok
            if official_ok:
                res.status = "success"
            res.wall_s = wall_s
            res.sim_steps = executor._sim_step()

            table_txt = timing_table(res.timings)
            (ep_dir / "six_clocks.txt").write_text(table_txt + "\n", encoding="utf-8")

            summary = {
                "suite": "robodojo_arx_x5",
                "task_name": task_name,
                "task_language": executor.task_language,
                "layout_id": layout_id,
                "eval_seed_set": args.eval_seed_set,
                "dispatch_mode": args.dispatch_mode,
                "thinking_policy": args.thinking_policy,
                "release_guard": not args.no_release_guard,
                "status": res.status,
                "success": official_ok,
                "score": official_score,
                "requires_home": executor.requires_home,
                "home_steps": home_steps,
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
            (ep_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            tag = "WIN " if official_ok else "FAIL"
            print(
                f"[RoboDojo|{args.dispatch_mode}/{args.thinking_policy}] {task_name}_s{layout_id} "
                f"{tag} score={official_score:.1f} turns={res.turns} disp={res.commands_dispatched} "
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


def _write_aggregate(out_dir: Path, args: argparse.Namespace, results: list[dict]) -> dict:
    wins = sum(1 for r in results if r["success"])
    scores = [float(r.get("score", 0.0)) for r in results]
    ttfms = [r["ttfm_ms"] for r in results if r.get("ttfm_ms") is not None]
    agg = {
        "suite": "robodojo_arx_x5",
        "n": len(results),
        "wins": wins,
        "sr_pct": round(100.0 * wins / max(1, len(results)), 1),
        "mean_score": round(sum(scores) / max(1, len(scores)), 2),
        "mean_ttfm_ms": round(sum(ttfms) / len(ttfms), 1) if ttfms else None,
        "mean_wall_s": round(sum(r["wall_s"] for r in results) / max(1, len(results)), 2),
        "mean_turns": round(sum(r["turns"] for r in results) / max(1, len(results)), 2),
        "total_rebound": sum(r["commands_rebound"] for r in results),
        "total_stereo_refinements": sum(r.get("stereo_refinements", 0) for r in results),
        "total_invalidated": sum(r["commands_invalidated"] for r in results),
        "total_safety_denials": sum(r["safety_denials"] for r in results),
        "total_preemptions": sum(r["midstream_preemptions"] for r in results),
        "episodes": results,
    }
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== ROBODOJO AGGREGATE ({args.dispatch_mode}/{args.thinking_policy}) "
        f"SR={agg['sr_pct']}% ({wins}/{len(results)}) mean_score={agg['mean_score']} "
        f"mean_ttfm={agg['mean_ttfm_ms']}ms mean_wall={agg['mean_wall_s']}s "
        f"rebound={agg['total_rebound']} stereo={agg['total_stereo_refinements']} "
        f"inv={agg['total_invalidated']} sdeny={agg['total_safety_denials']} ===",
        flush=True,
    )
    return agg


def main() -> None:
    ap = _build_parser()
    args = ap.parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = _parse_tasks(args.task, args.tasks)
    seeds = _parse_seeds(args.seeds)

    # Single task or worker mode: run directly inside this Isaac Sim process
    if len(tasks) == 1 or args.single_task_worker:
        results = _run_single_task_inproc(args, tasks[0], seeds, out_dir)
        if not args.single_task_worker:
            _write_aggregate(out_dir, args, results)
        return

    # Multi-task suite: run ONE isolated Isaac Sim process per task sequentially (<=1 GPU instance!)
    all_results: list[dict] = []
    for task_name in tasks:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--single-task-worker", "--task", task_name]
        cmd.extend(["--seeds", ",".join(str(s) for s in seeds)])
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
        ):
            if getattr(args, flag_attr):
                cmd.append(flag_cli)

        print(f"\n>>> Launching sequential RoboDojo worker: task={task_name} seeds={seeds}", flush=True)
        proc = subprocess.run(cmd, env=os.environ.copy())
        for sid in seeds:
            sf = out_dir / f"robodojo_{task_name}_s{sid}" / "summary.json"
            if sf.is_file():
                all_results.append(json.loads(sf.read_text(encoding="utf-8")))
            else:
                all_results.append(
                    {
                        "suite": "robodojo_arx_x5",
                        "task_name": task_name,
                        "layout_id": sid,
                        "status": "error",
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
                        "wall_s": 0.0,
                        "sim_steps": 0,
                        "error": f"worker_exit_rc={proc.returncode}",
                    }
                )

    _write_aggregate(out_dir, args, all_results)


if __name__ == "__main__":
    main()
