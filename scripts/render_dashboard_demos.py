#!/usr/bin/env python3
"""Record flagship Full-Duplex Dashboard Demos (MP4 + GIF) across all 3 simulators.

Each demo executes a 100% genuine live episode with `DeepSeek-V4.1-Flash-1214`,
captures synchronized multi-camera frames stamped by `SessionClock`, parses
exact Six-Clock + SSE + Arm spans from the run's `events.jsonl`, and composites:
  - 1120x620 H.264 `.mp4` (social / presentation ready)
  - 880x488 palette-optimized `.gif` (crisp GitHub README display)

Supported `--demo` targets (run each inside its matching simulator venv):
  1. `override`       (LIBERO venv)     1x paced 20Hz mid-flight human override + aclose()
  2. `jit_rebind`     (LIBERO venv)     1x paced 20Hz continuous 2.9cm drift -> silent JIT re-bind
  3. `robosuite_nut`  (RoboSuite venv)  CaP-Gym RoboSuite 1.5 precision nut_assembly (RGB-D OBB)
  4. `robodojo_stack` (Isaac Sim 5.1)   Official RoboDojo dual-arm 14-DoF ARX-X5 pure-RGB stack_blocks
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from dashboard_lib import (  # noqa: E402
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_ROSE,
    ACCENT_TEAL,
    CapturedFrame,
    DashboardMeta,
    MarkerEvent,
    export_dashboard_media,
    parse_events_timeline,
)


def _make_decoy_instruction(true_task: str) -> str:
    low = true_task.lower()
    if "on the plate" in low:
        return true_task.replace("on the plate", "on the wooden cabinet").replace(
            "On the plate", "on the wooden cabinet"
        )
    if "in the basket" in low:
        return true_task.replace("in the basket", "on the table near the front edge")
    if "on the stove" in low:
        return true_task.replace("on the stove", "on the plate")
    if "wooden cabinet" in low:
        return true_task.replace("wooden cabinet", "plate")
    return "pick up the black bowl and place it on the stove"


class LiveFrameCollector:
    """Thread-safe wall-clock frame collector synced to SessionClock."""

    def __init__(self, clock: Any, initial_instruction: str) -> None:
        self.clock = clock
        self.instruction = initial_instruction
        self.active_cmd = "initializing 3D scene table..."
        self.is_override = False
        self._toast_text = ""
        self._toast_color = ACCENT_CYAN
        self._toast_until = -1.0
        self.raw_frames: list[CapturedFrame] = []
        self.extra_markers: list[MarkerEvent] = []
        self._lock = threading.Lock()

    def set_toast(self, text: str, color: tuple[int, int, int], duration_s: float = 2.4) -> None:
        now = float(self.clock.now())
        with self._lock:
            self._toast_text = text
            self._toast_color = color
            self._toast_until = now + duration_s

    def add_marker(self, kind: str, label: str, color: tuple[int, int, int], t_abs: float | None = None) -> None:
        t_val = float(self.clock.now()) if t_abs is None else float(t_abs)
        with self._lock:
            self.extra_markers.append(MarkerEvent(t_s=t_val, kind=kind, label=label, color=color))

    def push(self, views: list[tuple[str, np.ndarray]], step: int) -> None:
        now = float(self.clock.now())
        with self._lock:
            toast = self._toast_text if now <= self._toast_until else ""
            tcol = self._toast_color
            self.raw_frames.append(
                CapturedFrame(
                    t_s=now,
                    step=int(step),
                    views=[(lbl, arr.copy()) for lbl, arr in views],
                    instruction=self.instruction,
                    active_cmd=self.active_cmd,
                    is_override=self.is_override,
                    toast_text=toast,
                    toast_color=tcol,
                )
            )

    def normalize(self, t0: float) -> tuple[list[CapturedFrame], list[MarkerEvent]]:
        """Shift absolute SessionClock timestamps onto relative `t - t0`."""
        norm_frames: list[CapturedFrame] = []
        for fr in self.raw_frames:
            if fr.t_s >= t0 - 0.15:
                norm_frames.append(
                    CapturedFrame(
                        t_s=max(0.0, fr.t_s - t0),
                        step=fr.step,
                        views=fr.views,
                        instruction=fr.instruction,
                        active_cmd=fr.active_cmd,
                        is_override=fr.is_override,
                        toast_text=fr.toast_text,
                        toast_color=fr.toast_color,
                    )
                )
        if not norm_frames and self.raw_frames:
            base = self.raw_frames[0].t_s
            norm_frames = [
                CapturedFrame(
                    t_s=max(0.0, fr.t_s - base),
                    step=fr.step,
                    views=fr.views,
                    instruction=fr.instruction,
                    active_cmd=fr.active_cmd,
                    is_override=fr.is_override,
                    toast_text=fr.toast_text,
                    toast_color=fr.toast_color,
                )
                for fr in self.raw_frames
            ]
        norm_markers = [
            MarkerEvent(t_s=max(0.0, m.t_s - t0), kind=m.kind, label=m.label, color=m.color)
            for m in self.extra_markers
        ]
        return norm_frames, norm_markers


# =============================================================================
# 1 & 2. LIBERO-PRO 1x REAL-TIME DEMOS (override / jit_rebind)
# =============================================================================
async def _run_libero_demo(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    from streamrua.clock import SessionClock
    from streamrua.decide.local import LocalDecider
    from streamrua.envs.libero_rt import LiberoRealtimeExecutor
    from streamrua.perception.ring import ObservationRing
    from streamrua.perception.scene_table import SceneTableManager
    from streamrua.providers.inferhub import InferHubStreamProvider
    from streamrua.runtime.brain import BrainConfig, StreamRUABrain
    from streamrua.runtime.evidence import AdmittedAction, EvidenceAdmission
    from streamrua.safety.gate import SafetyGate
    from streamrua.telemetry import Telemetry
    from streamrua.types import ActionReceipt, ProprioState

    is_override = mode == "override"
    task_id = args.task_id if args.task_id >= 0 else (0 if is_override else 2)
    init_state_idx = args.init_state_idx
    suite = "libero_spatial_swap"

    class DashboardTelemetry(Telemetry):
        def __init__(self, path: Path, clock: SessionClock, col: LiveFrameCollector) -> None:
            super().__init__(path, clock)
            self._col = col

        def event(self, kind: str, **fields: Any) -> None:
            super().event(kind, **fields)
            if kind == "midstream_preempt":
                self._col.set_toast("MID-FLIGHT PREEMPT -> aclose() + REPLAN", ACCENT_ROSE, duration_s=2.4)
            elif kind in ("instruction_override", "instruction_override_turn_boundary"):
                nt = str(fields.get("new_task", ""))
                if nt:
                    self._col.instruction = nt
                self._col.is_override = True
                rm = fields.get("react_ms")
                msg = f"HUMAN OVERRIDE -> RE-DISPATCHED ({rm:.1f} ms)" if isinstance(rm, (int, float)) else "HUMAN OVERRIDE -> LIVE PREEMPT"
                self._col.set_toast(msg, ACCENT_AMBER, duration_s=2.8)
            elif kind == "safety_denied":
                self._col.set_toast("SAFETY GATE: RELEASE DENIED -> HOLD GRASP", ACCENT_ORANGE, duration_s=2.2)

    class RecordingLiberoExecutor(LiberoRealtimeExecutor):
        def __init__(self, *a: Any, col: LiveFrameCollector, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._col = col
            self._drift_toasted = False
            self._override_toasted = False

        def _push_frame(self) -> ProprioState:
            p = super()._push_frame()
            if self._last_obs is not None:
                av = self._last_obs["agentview_image"][::-1]
                wr = self._last_obs["robot0_eye_in_hand_image"][::-1]
                self._col.push([("AgentView (256px)", av), ("Wrist Eye-in-Hand", wr)], self._sim_step)
            return p

        def _maybe_inject_disturbance(self) -> None:
            before = self._disturbed_already
            before_ov = getattr(self, "_override_injected", False)
            super()._maybe_inject_disturbance()
            after_ov = getattr(self, "_override_injected", False)
            if (not before_ov) and after_ov and not self._override_toasted:
                self._override_toasted = True
                self._col.is_override = True
                if self.override_language:
                    self._col.instruction = self.override_language
                self._col.set_toast("HUMAN OVERRIDE INJECTED -> PREEMPTING ARM & SSE", ACCENT_AMBER, duration_s=2.6)
            if (not before) and self._disturbed_already and not self._drift_toasted:
                self._drift_toasted = True
                cm = (self.disturb_shift_xy[0] ** 2 + self.disturb_shift_xy[1] ** 2) ** 0.5 * 100.0
                self._col.add_marker("drift", f"Drift +{cm:.1f}cm", ACCENT_AMBER)
                self._col.set_toast(f"CONTINUOUS TARGET DRIFT (+{cm:.1f} cm)", ACCENT_AMBER, duration_s=2.4)

        async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
            self._col.active_cmd = admitted.cmd.canonical
            if admitted.rebound_drift_m > 0.002:
                cm = admitted.rebound_drift_m * 100.0
                self._col.add_marker("rebind", f"JIT +{cm:.1f}cm", ACCENT_CYAN)
                self._col.set_toast(f"SILENT JIT 3D RE-BIND (+{cm:.1f} cm, 0 wakeups)", ACCENT_CYAN, duration_s=2.8)
            return await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)

    max_attempts = max(1, args.max_attempts)
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        run_dir = ROOT / "outputs" / "demo_videos" / "logs" / f"{mode}_try{attempt}"
        run_dir.mkdir(parents=True, exist_ok=True)
        clock = SessionClock()
        ring = ObservationRing()
        scene_mgr = SceneTableManager(incarnation_shift_m=0.06)
        col = LiveFrameCollector(clock, "")
        telemetry = DashboardTelemetry(run_dir / "events.jsonl", clock, col)

        executor = RecordingLiberoExecutor(
            suite=suite,
            task_id=task_id,
            init_state_idx=init_state_idx,
            seed=7,
            sam3_url=args.sam3_url,
            clock=clock,
            ring=ring,
            scene_mgr=scene_mgr,
            camera_size=256,
            realtime_1x=True,
            disturb_after_steps=None if is_override else 15,
            disturb_shift_xy=(0.0, 0.0) if is_override else (0.025, -0.015),
            disturb_continuous_steps=0 if is_override else 20,
            override_after_steps=30 if is_override else None,
            override_language=None,
            live_preempt=True,
            col=col,
        )
        initial_prompt = executor.task_language
        if is_override:
            initial_prompt = _make_decoy_instruction(executor.task_language)
            executor.override_language = executor.task_language
        col.instruction = initial_prompt

        provider = InferHubStreamProvider(
            model=args.model,
            base_url=args.api_url,
            key_file=args.key_file,
            thinking_mode="off",
        )
        cfg = BrainConfig(
            max_turns=8,
            max_seconds=45.0,
            dispatch_mode="stream_evidence",
            thinking_policy="off",
            enable_replan_watch=True,
            enable_early_done=False,
            verify_done=False,
        )
        try:
            executor.reset()
            brain = StreamRUABrain(
                provider=provider,
                decider=LocalDecider(),
                ring=ring,
                executor=executor,
                gate=SafetyGate(decider=None, enable_release_guard=True, enable_vlm_risk=False),
                admission=EvidenceAdmission(global_invalidation_only=False),
                clock=clock,
                config=cfg,
                telemetry=telemetry,
            )
            res = await brain.run(initial_prompt)
        finally:
            executor.close()
            telemetry.close()

        ok = res.success and (
            (is_override and res.midstream_preemptions >= 1)
            or ((not is_override) and res.commands_rebound >= 1 and res.commands_invalidated == 0)
        )
        print(
            f"[{mode} try {attempt}/{max_attempts}] SR={res.success} wall={res.wall_s:.2f}s "
            f"turns={res.turns} ttfm={res.ttfm_ms}ms reb={res.commands_rebound} inv={res.commands_invalidated} "
            f"pre={res.midstream_preemptions} frames={len(col.raw_frames)}",
            flush=True,
        )
        if not ok:
            last_err = f"sr={res.success} reb={res.commands_rebound} inv={res.commands_invalidated} pre={res.midstream_preemptions}"
            continue

        tl_probe = parse_events_timeline(run_dir / "events.jsonl")
        norm_frames, norm_markers = col.normalize(tl_probe.t0)
        tl = parse_events_timeline(run_dir / "events.jsonl", frame_t0=tl_probe.t0, extra_markers=norm_markers)

        stem = "override_dashboard" if is_override else "jit_rebind_dashboard"
        meta = DashboardMeta(
            title="Mid-Flight Human Override" if is_override else "Continuous Drift -> JIT 3D Re-Bind",
            env_label="LIBERO-PRO",
            model_name="DeepSeek-V4.1-Flash-1214",
            playback_speed=1.0,
            success=res.success,
            window_s=max(10.0, min(14.0, tl.duration_s + 0.5)),
        )
        media = export_dashboard_media(
            norm_frames,
            tl,
            meta,
            mp4_path=ROOT / "outputs" / "demo_videos" / f"{stem}.mp4",
            gif_path=ROOT / "assets" / "demos" / f"{stem}.gif",
            fps_mp4=20,
            fps_gif=12,
            gif_width=880,
            preview_dir=ROOT / "outputs" / "demo_videos" / "previews",
        )
        return {
            "demo": mode,
            "success": res.success,
            "turns": res.turns,
            "ttfm_ms": res.ttfm_ms,
            "wall_s": round(res.wall_s, 2),
            "sim_steps": res.sim_steps,
            "commands_rebound": res.commands_rebound,
            "commands_invalidated": res.commands_invalidated,
            "midstream_preemptions": res.midstream_preemptions,
            "override_react_ms": res.override_react_ms,
            **media,
        }

    raise RuntimeError(f"Demo {mode} did not hit clean WIN+trigger in {max_attempts} tries ({last_err})")


# =============================================================================
# 3. CAP-GYM ROBOSUITE 1.5 PRECISION DEMO (nut_assembly)
# =============================================================================
async def _run_robosuite_demo(args: argparse.Namespace) -> dict[str, Any]:
    from streamrua.clock import SessionClock
    from streamrua.decide.local import LocalDecider
    from streamrua.envs.robosuite_rt import (
        RoboSuiteEvidenceAdmission,
        RoboSuiteRealtimeExecutor,
        resolve_capgym_task_id,
    )
    from streamrua.perception.ring import ObservationRing
    from streamrua.perception.scene_table import SceneTableManager
    from streamrua.providers.inferhub import InferHubStreamProvider
    from streamrua.runtime.brain import BrainConfig, StreamRUABrain
    from streamrua.runtime.evidence import AdmittedAction
    from streamrua.safety.gate import SafetyGate
    from streamrua.telemetry import Telemetry
    from streamrua.types import ActionReceipt

    task_id = resolve_capgym_task_id("nut_assembly")
    seed = args.seed

    class RecordingRoboSuiteExecutor(RoboSuiteRealtimeExecutor):
        def __init__(self, *a: Any, col: LiveFrameCollector, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._col = col

        def _capture_now(self) -> None:
            if not self._last_obs:
                return
            av = self._last_obs[self.primary_camera + "_image"][::-1]
            wr = self._last_obs[self.wrist_camera + "_image"][::-1]
            self._col.push([("Overhead RGB-D (512px)", av), ("Wrist Eye-in-Hand", wr)], self._sim_step)

        def _step_env(self, act: Any, *, count_as_active: bool = True) -> bool:
            done = super()._step_env(act, count_as_active=count_as_active)
            self._capture_now()
            return done

        async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
            self._col.active_cmd = admitted.cmd.canonical
            low = admitted.cmd.canonical.lower()
            if "support" in low:
                self._col.set_toast("RGB-D 2D OBB ALIGN + COMPLIANT Z-STALL INSERTION", ACCENT_CYAN, duration_s=3.5)
            elif "grasp" in low and "pregrasp" not in low:
                self._col.set_toast("NON-PRIVILEGED HANDLE GRASP (0 GT STATE)", ACCENT_TEAL, duration_s=2.4)
            return await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)

    max_attempts = max(1, args.max_attempts)
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        run_dir = ROOT / "outputs" / "demo_videos" / "logs" / f"robosuite_nut_try{attempt}"
        run_dir.mkdir(parents=True, exist_ok=True)
        clock = SessionClock()
        ring = ObservationRing()
        scene_mgr = SceneTableManager(incarnation_shift_m=0.06)
        col = LiveFrameCollector(clock, "")
        telemetry = Telemetry(run_dir / "events.jsonl", clock)

        executor = RecordingRoboSuiteExecutor(
            task=task_id,
            seed=seed,
            sam3_url=args.sam3_url,
            clock=clock,
            ring=ring,
            scene_mgr=scene_mgr,
            max_episode_steps=450,
            camera_size=512,
            realtime_1x=False,
            live_preempt=True,
            col=col,
        )
        col.instruction = executor.task_language

        provider = InferHubStreamProvider(
            model=args.model,
            base_url=args.api_url,
            key_file=args.key_file,
            thinking_mode="off",
        )
        cfg = BrainConfig(
            max_turns=12,
            max_seconds=120.0,
            dispatch_mode="stream_evidence",
            thinking_policy="adaptive",
            enable_replan_watch=True,
            enable_early_done=False,
            verify_done=False,
        )
        try:
            executor.reset()
            executor._capture_now()
            brain = StreamRUABrain(
                provider=provider,
                decider=LocalDecider(),
                ring=ring,
                executor=executor,
                gate=SafetyGate(decider=None, enable_release_guard=True, enable_vlm_risk=False),
                admission=RoboSuiteEvidenceAdmission(executor=executor, global_invalidation_only=False),
                clock=clock,
                config=cfg,
                telemetry=telemetry,
            )
            res = await brain.run(executor.task_language)
        finally:
            executor.close()
            telemetry.close()

        print(
            f"[robosuite_nut try {attempt}/{max_attempts}] SR={res.success} wall={res.wall_s:.2f}s "
            f"turns={res.turns} ttfm={res.ttfm_ms}ms steps={res.sim_steps} frames={len(col.raw_frames)}",
            flush=True,
        )
        if not res.success:
            last_err = f"sr={res.success} status={res.status}"
            continue

        tl_probe = parse_events_timeline(run_dir / "events.jsonl")
        norm_frames, norm_markers = col.normalize(tl_probe.t0)
        tl = parse_events_timeline(run_dir / "events.jsonl", frame_t0=tl_probe.t0, extra_markers=norm_markers)

        pb = 2.0 if tl.duration_s > 24.0 else 1.0
        meta = DashboardMeta(
            title="Precision Nut Assembly (RGB-D OBB)",
            env_label="RoboSuite 1.5",
            model_name="DeepSeek-V4.1-Flash-1214",
            playback_speed=pb,
            success=res.success,
            window_s=16.0,
        )
        media = export_dashboard_media(
            norm_frames,
            tl,
            meta,
            mp4_path=ROOT / "outputs" / "demo_videos" / "robosuite_nut_dashboard.mp4",
            gif_path=ROOT / "assets" / "demos" / "robosuite_nut_dashboard.gif",
            fps_mp4=20,
            fps_gif=10,
            gif_width=860,
            preview_dir=ROOT / "outputs" / "demo_videos" / "previews",
        )
        return {
            "demo": "robosuite_nut",
            "success": res.success,
            "turns": res.turns,
            "ttfm_ms": res.ttfm_ms,
            "wall_s": round(res.wall_s, 2),
            "sim_steps": res.sim_steps,
            "playback_speed": pb,
            **media,
        }

    raise RuntimeError(f"Demo robosuite_nut failed in {max_attempts} attempts ({last_err})")


# =============================================================================
# 4. OFFICIAL ROBODOJO DUAL-ARM PURE-RGB ISAAC SIM 5.1 DEMO (stack_blocks)
# =============================================================================
def _run_robodojo_demo(args: argparse.Namespace) -> dict[str, Any]:
    from streamrua.envs.robodojo_rt import (
        MainThreadSimBridge,
        RoboDojoRealtimeExecutor,
        build_official_eval_env,
        ensure_robodojo_sys_path,
    )

    rd_root = ensure_robodojo_sys_path(args.robodojo_root)
    cache_dir = (ROOT / ".cache" / "robodojo").resolve()
    for sub in ("logs", "data", "cache", "warp"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["XDG_CACHE_HOME"] = str(cache_dir)
    os.environ["WARP_CACHE_DIR"] = str(cache_dir / "warp")
    os.environ["OMNI_USER_DATA_DIR"] = str(cache_dir / "data")
    os.environ["OMNI_CACHE_DIR"] = str(cache_dir / "cache")
    os.environ["ROBODOJO_ROOT"] = str(rd_root)
    os.environ["ROBODOJO_SKIP_ASSET_CHECK"] = "1"

    run_dir = ROOT / "outputs" / "demo_videos" / "logs" / "robodojo_stack"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(str(run_dir))

    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    kit_args = (
        f"--/log/file={cache_dir}/kit_demo_stack.log "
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

    from streamrua.clock import SessionClock
    from streamrua.decide.local import LocalDecider
    from streamrua.perception.ring import ObservationRing
    from streamrua.perception.scene_table import SceneTableManager
    from streamrua.providers.inferhub import InferHubStreamProvider
    from streamrua.runtime.brain import BrainConfig, StreamRUABrain
    from streamrua.runtime.evidence import AdmittedAction, EvidenceAdmission
    from streamrua.safety.gate import SafetyGate, WorkspaceBounds
    from streamrua.telemetry import Telemetry
    from streamrua.types import ActionReceipt

    task_name = args.robodojo_task
    seed = args.seed
    env = None
    try:
        env = build_official_eval_env(
            task_name=task_name,
            eval_seed=0,
            device_id=0,
            simulation_app=simulation_app,
            save_dir=run_dir / "_raw",
            robodojo_root=rd_root,
        )

        class RecordingRoboDojoExecutor(RoboDojoRealtimeExecutor):
            def __init__(self, *a: Any, col: LiveFrameCollector, **kw: Any) -> None:
                super().__init__(*a, **kw)
                self._col = col

            def _capture_cameras(self) -> None:
                head = self._raw_cam_rgb("cam_head")
                lw = self._raw_cam_rgb("cam_left_wrist")
                rw = self._raw_cam_rgb("cam_right_wrist")
                if head is None:
                    return
                views: list[tuple[str, np.ndarray]] = [("Head RGB (Pure RGB)", head)]
                if lw is not None:
                    views.append(("Left Wrist RGB", lw))
                if rw is not None:
                    views.append(("Right Wrist RGB", rw))
                step_val = self._sim_step() if callable(self._sim_step) else int(self._sim_step)
                self._col.push(views, step_val)

            def _step_official_action(self, act_dict: dict[str, np.ndarray]) -> None:
                super()._step_official_action(act_dict)
                self._capture_cameras()

            def _try_stereo_refine(self, obj_id: int) -> bool:
                ok = super()._try_stereo_refine(obj_id)
                if ok:
                    self._col.add_marker("stereo", "Stereo 3D", ACCENT_TEAL)
                    self._col.set_toast("TWO-VIEW STEREO TRIANGULATION -> 3D UPDATED", ACCENT_TEAL, duration_s=2.4)
                return ok

            async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
                self._col.active_cmd = admitted.cmd.canonical
                if admitted.rebound_drift_m > 0.002:
                    cm = admitted.rebound_drift_m * 100.0
                    self._col.add_marker("rebind", f"JIT +{cm:.1f}cm", ACCENT_CYAN)
                    self._col.set_toast(f"SILENT JIT 3D RE-BIND (+{cm:.1f} cm, 0 wakeups)", ACCENT_CYAN, duration_s=2.8)
                return await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)

        clock = SessionClock()
        ring = ObservationRing()
        scene_mgr = SceneTableManager(incarnation_shift_m=0.06)
        col = LiveFrameCollector(clock, "")
        telemetry = Telemetry(run_dir / "events.jsonl", clock)
        bridge = MainThreadSimBridge()

        executor = RecordingRoboDojoExecutor(
            env=env,
            task_name=task_name,
            layout_id=seed,
            sam3_url=args.sam3_url,
            clock=clock,
            ring=ring,
            scene_mgr=scene_mgr,
            use_curobo=True,
            enable_stereo_rebind=True,
            live_preempt=True,
            sim_bridge=bridge,
            col=col,
        )
        snap = executor.reset()
        executor._capture_cameras()
        col.instruction = executor.task_language
        telemetry.event(
            "scene_init",
            task=executor.task_language,
            task_name=task_name,
            layout_id=seed,
            n_elements=len(snap.elements),
            elements=snap.lines(),
        )

        provider = InferHubStreamProvider(
            model=args.model,
            base_url=args.api_url,
            key_file=args.key_file,
            thinking_mode="off",
        )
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
            decider=None,
            bounds=rd_bounds,
            max_release_height_m=0.10,
            max_release_xy_m=0.16,
            enable_release_guard=True,
            enable_vlm_risk=False,
        )
        cfg = BrainConfig(
            max_turns=20,
            max_seconds=200.0,
            dispatch_mode="stream_evidence",
            thinking_policy="adaptive",
            enable_replan_watch=True,
            enable_early_done=False,
            verify_done=False,
            env_prompt_notes=executor.env_prompt_notes(),
        )

        brain = StreamRUABrain(
            provider=provider,
            decider=LocalDecider(),
            ring=ring,
            executor=executor,
            gate=gate,
            admission=EvidenceAdmission(global_invalidation_only=False),
            clock=clock,
            config=cfg,
            telemetry=telemetry,
        )

        res_box: dict[str, Any] = {}
        done_ev = threading.Event()

        def _worker() -> None:
            try:
                async def _drive() -> Any:
                    r = await brain.run(executor.task_language)
                    if (
                        executor.requires_home
                        and not executor.is_success()
                        and not executor.env.end_flag[0]
                        and r.status in ("done", "budget", "max_turns", "timeout", "stuck")
                    ):
                        await executor.return_arms_home()
                    return r

                res_box["res"] = asyncio.run(_drive())
            except BaseException as exc:
                res_box["exc"] = exc
            finally:
                done_ev.set()
                bridge.stop()

        th = threading.Thread(target=_worker, name="streamrua-demo-brain", daemon=True)
        th.start()
        bridge.serve_until_done(done_ev)
        th.join(timeout=30.0)

        if "exc" in res_box:
            raise res_box["exc"]
        res = res_box["res"]
        official_sr, official_score = executor.finalize_official_score()
        executor._capture_cameras()
        telemetry.close()

        print(
            f"[robodojo_stack] SR={official_sr} score={official_score} wall={res.wall_s:.2f}s "
            f"turns={res.turns} ttfm={res.ttfm_ms}ms reb={res.commands_rebound} steps={res.sim_steps} frames={len(col.raw_frames)}",
            flush=True,
        )
        if not official_sr:
            raise RuntimeError(f"RoboDojo {task_name} s{seed} did not succeed (score={official_score})")

        tl_probe = parse_events_timeline(run_dir / "events.jsonl")
        norm_frames, norm_markers = col.normalize(tl_probe.t0)
        tl = parse_events_timeline(run_dir / "events.jsonl", frame_t0=tl_probe.t0, extra_markers=norm_markers)

        pb = 2.0 if tl.duration_s > 26.0 else 1.0
        meta = DashboardMeta(
            title="Dual-Arm Pure-RGB Stacking",
            env_label="RoboDojo / Isaac 5.1 (ARX-X5)",
            model_name="DeepSeek-V4.1-Flash-1214",
            playback_speed=pb,
            success=official_sr,
            window_s=18.0,
        )
        media = export_dashboard_media(
            norm_frames,
            tl,
            meta,
            mp4_path=ROOT / "outputs" / "demo_videos" / "robodojo_stack_dashboard.mp4",
            gif_path=ROOT / "assets" / "demos" / "robodojo_stack_dashboard.gif",
            fps_mp4=20,
            fps_gif=10,
            gif_width=860,
            preview_dir=ROOT / "outputs" / "demo_videos" / "previews",
        )
        return {
            "demo": "robodojo_stack",
            "task": task_name,
            "seed": seed,
            "success": official_sr,
            "official_score": official_score,
            "turns": res.turns,
            "ttfm_ms": res.ttfm_ms,
            "wall_s": round(res.wall_s, 2),
            "sim_steps": res.sim_steps,
            "commands_rebound": res.commands_rebound,
            "playback_speed": pb,
            **media,
        }
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        simulation_app.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Record flagship StreamRUA Full-Duplex Dashboard Demos")
    ap.add_argument(
        "--demo",
        required=True,
        choices=["override", "jit_rebind", "robosuite_nut", "robodojo_stack"],
    )
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--key-file", default=os.environ.get("OPENAI_API_KEY_FILE", ""))
    ap.add_argument("--model", default="deepseek-v41-flash-1214")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--task-id", type=int, default=-1)
    ap.add_argument("--init-state-idx", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--robodojo-root", default=os.environ.get("ROBODOJO_ROOT", ""))
    ap.add_argument("--robodojo-task", default="stack_blocks")
    ap.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args()

    if args.demo in ("override", "jit_rebind"):
        info = asyncio.run(_run_libero_demo(args.demo, args))
    elif args.demo == "robosuite_nut":
        info = asyncio.run(_run_robosuite_demo(args))
    else:
        info = _run_robodojo_demo(args)

    manifest_path = ROOT / "assets" / "demos" / "dashboard_manifest.json"
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[args.demo] = info
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DASHBOARD DEMO EXPORTED ===", flush=True)
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
