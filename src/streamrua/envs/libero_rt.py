"""Official LIBERO / LIBERO-PRO Executor over unmodified 7D OSC_POSE control.

Supports:
  - Official LIBERO-PRO v1 suites (using pinned verified assets & init states)
  - Official Standard LIBERO suites (spatial, object, goal, 10)
  - Both Standard Sim-Paused and 1x Real-Time 20Hz pacing
  - Strictly non-privileged perception (RGB + calibrated depth + SAM3 HTTP -> Scene Table #N)
  - Zero-ms proprioceptive fault detection (`empty_grasp`, `proprio_slip`, `proprio_stall`)
  - Optional controlled mid-flight target-shift disturbance injection (hidden from policy)
"""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import importlib
import io
import math
import os
import pickletools
import re
import sys
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..clock import SessionClock
from ..perception.ring import ObservationRing
from ..perception.scene_table import SceneTableManager, extract_noun_phrases
from ..runtime.evidence import AdmittedAction, resolve_affordance_pose
from ..safety.gate import WorkspaceBounds
from ..types import ActionReceipt, ProprioState, SceneSnapshot

PRO_ASSETS = Path(os.environ.get("LIBERO_PRO_ASSETS", os.environ.get("RUA_PRO_ASSETS", "./data/libero_pro"))).resolve()
PRO_SOURCE = Path(os.environ.get("LIBERO_PRO_SOURCE", os.environ.get("RUA_PRO_SOURCE", "./third_party/LIBERO-PRO"))).resolve()
PRO_CASES_CSV = Path(os.environ.get("LIBERO_PRO_CASES_CSV", str(PRO_ASSETS / "pro_cases.csv"))).resolve()

PRO_LIMITS: dict[str, int] = {
    f"libero_{base}_{shift}": n
    for base, n in (("spatial", 220), ("object", 280), ("goal", 300), ("10", 520))
    for shift in ("swap", "task")
}
STD_LIMITS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def _load_pro_runtime():
    package = PRO_SOURCE / "libero"
    if "libero" in sys.modules:
        if list(sys.modules["libero"].__path__) != [str(package)]:
            raise RuntimeError("Start LIBERO-PRO in a fresh process without stock LIBERO loaded")
    else:
        import yaml

        config = PRO_ASSETS / "config"
        config.mkdir(exist_ok=True)
        paths = dict(
            benchmark_root=package / "libero",
            assets=package / "libero/assets",
            bddl_files=PRO_ASSETS / "bddl_files",
            init_states=PRO_ASSETS / "init_files",
            datasets=PRO_ASSETS,
        )
        (config / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
        os.environ["LIBERO_CONFIG_PATH"] = str(config)
        mod = types.ModuleType("libero")
        mod.__path__ = [str(package)]
        sys.modules["libero"] = mod
    return importlib.import_module("libero.libero.envs.env_wrapper")


def _load_pro_case(suite: str, task_id: int) -> tuple[str, str, str, np.ndarray]:
    with PRO_CASES_CSV.open(encoding="utf-8") as stream:
        (row,) = [r for r in csv.DictReader(stream) if r["suite"] == suite and int(r["task_map_index"]) == task_id]
    name = row["task_name"]
    bddl = PRO_ASSETS / "bddl_files" / suite / f"{name}.bddl"
    archive = PRO_ASSETS / "init_files" / suite / f"{name}.pruned_init"
    for path, key in [(bddl, "bddl_sha256"), (archive, "state_archive_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
            raise ValueError(f"Checksum mismatch on PRO asset {path}")
    (language,) = re.findall(r"\(:language\s+([^)]+)\)", bddl.read_text(encoding="utf-8"))
    with zipfile.ZipFile(archive) as zf:
        data = zf.read("archive/data.pkl")
    (raw,) = [arg for _, arg, _ in pickletools.genops(data) if isinstance(arg, bytes) and len(arg) > 100]
    states = np.frombuffer(raw, dtype="<f8").reshape(int(row["stored_states"]), -1)
    if not np.isfinite(states).all():
        raise ValueError("Non-finite PRO init state")
    return name, language.strip(), str(bddl), states.copy()


def _topdown_rotation(yaw_deg: float = 0.0) -> Rotation:
    """Panda top-down hand orientation (approach=-z, jaw along yaw_deg)."""
    y = math.radians(float(yaw_deg))
    approach = np.array([0.0, 0.0, -1.0], dtype=float)
    jaw = np.array([-math.sin(y), math.cos(y), 0.0], dtype=float)
    x_axis = np.cross(jaw, approach)
    x_axis /= np.linalg.norm(x_axis)
    return Rotation.from_matrix(np.column_stack([x_axis, jaw, approach]))


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def _encode_pi05_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr[::-1, ::-1])).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_png(arr: np.ndarray, *, annotate_axes: bool = False, wrist_reticle: bool = False) -> bytes:
    img = Image.fromarray(arr[::-1].copy())
    if annotate_axes:
        d = ImageDraw.Draw(img)
        w, h = img.size
        d.text((w // 2 - 12, 2), "-x", fill=(255, 255, 0))
        d.text((w // 2 - 12, h - 13), "+x", fill=(255, 255, 0))
        d.text((3, h // 2 - 6), "-y", fill=(255, 255, 0))
        d.text((w - 18, h // 2 - 6), "+y", fill=(255, 255, 0))
    if wrist_reticle:
        d = ImageDraw.Draw(img)
        w, h = img.size
        cx, cy = w // 2, h // 2
        r = max(10, min(w, h) // 10)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 60, 60), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class LiberoRealtimeExecutor:
    """Official LIBERO/LIBERO-PRO execution authority for StreamRUA."""

    def __init__(
        self,
        *,
        suite: str,
        task_id: int,
        init_state_idx: int = 2,
        seed: int = 7,
        sam3_url: str = "http://127.0.0.1:8114",
        clock: SessionClock,
        ring: ObservationRing,
        scene_mgr: SceneTableManager,
        max_episode_steps: int | None = None,
        camera_size: int = 256,
        realtime_1x: bool = False,
        disturb_after_steps: int | None = None,
        disturb_shift_xy: tuple[float, float] = (0.0, 0.0),
        disturb_continuous_steps: int = 0,
        override_after_steps: int | None = None,
        override_language: str | None = None,
        pi05_url: str | None = None,
        vla_replan_steps: int = 5,
        live_preempt: bool = True,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

        self.suite = suite
        self.task_id = int(task_id)
        self.init_state_idx = int(init_state_idx)
        self.seed = int(seed)
        self.sam3_url = sam3_url
        self.clock = clock
        self.ring = ring
        self.scene_mgr = scene_mgr
        self.camera_size = camera_size
        self.realtime_1x = realtime_1x
        self.disturb_after_steps = disturb_after_steps
        self.disturb_shift_xy = disturb_shift_xy
        self.disturb_continuous_steps = max(0, int(disturb_continuous_steps))
        self.override_after_steps = override_after_steps
        self.override_language = override_language
        self.pi05_url = pi05_url
        self.vla_replan_steps = max(1, int(vla_replan_steps))
        self.live_preempt = bool(live_preempt)
        self._disturbed_already = False
        self._disturb_steps_applied = 0
        self._disturb_joint_addr: int | None = None
        self._override_injected = False
        self._pending_override: tuple[str, float] | None = None
        self._workspace_bounds = WorkspaceBounds()

        self.pro = suite in PRO_LIMITS
        default_limit = PRO_LIMITS.get(suite, STD_LIMITS.get(suite, 300))
        self.max_episode_steps = int(max_episode_steps or default_limit)

        if self.pro:
            self.task_name, self.task_language, self.bddl_path, self.init_states = _load_pro_case(suite, task_id)
            OffScreenRenderEnv = _load_pro_runtime().OffScreenRenderEnv
        else:
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            bench = benchmark.get_benchmark_dict()[suite]()
            task = bench.get_task(task_id)
            self.task_name = task.name
            self.task_language = task.language
            self.bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            self.init_states = bench.get_task_init_states(task_id)

        self.env = OffScreenRenderEnv(
            bddl_file_name=self.bddl_path,
            camera_heights=camera_size,
            camera_widths=camera_size,
            camera_depths=True,
            control_freq=20,
        )
        self.env.seed(seed)

        self._sim_step = 0
        self._idle_hold_steps = 0
        self._done = False
        self._success = False
        self._last_obs: dict[str, Any] = {}
        self._last_gripper = -1.0
        self._current_yaw_deg = 0.0
        self._held_obj_id: int | None = None
        self._held_ref: str | None = None
        self._tracked_prompts: list[str] = []
        self._pending_fault: str | None = None
        self._last_proprio: ProprioState | None = None
        self._active_target_xy: tuple[float, float] | None = None
        self._last_step_wall = time.monotonic()
        self._last_pushed_tick: tuple[int, int] = (-1, -1)

    def _sim(self) -> Any:
        holder = getattr(self.env, "env", self.env)
        return holder.sim

    def _read_proprio(self) -> ProprioState:
        eef = self._last_obs["robot0_eef_pos"]
        quat = self._last_obs["robot0_eef_quat"]
        gq = self._last_obs["robot0_gripper_qpos"]
        width = float(abs(gq[0]) + abs(gq[1])) if len(gq) >= 2 else float(abs(gq[0]))
        p = ProprioState(
            eef_pos=(round(float(eef[0]), 4), round(float(eef[1]), 4), round(float(eef[2]), 4)),
            eef_quat=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
            gripper_width=round(width, 5),
            gripper_cmd=self._last_gripper,
            sim_step=self._sim_step,
            t=self.clock.now(),
        )
        self._last_proprio = p
        return p

    def _push_frame(self) -> ProprioState:
        p = self._read_proprio()
        # Show lightweight static camera-axis convention (-x/+x/-y/+y) & wrist reticle in standard or zero-plugin mode
        show_axes = (not self.pro) or (not self.sam3_url)
        av = _encode_png(self._last_obs["agentview_image"], annotate_axes=show_axes)
        wr = _encode_png(self._last_obs["robot0_eye_in_hand_image"], wrist_reticle=show_axes)
        self.ring.push(
            t=p.t,
            sim_step=self._sim_step,
            agentview_png=av,
            wrist_png=wr,
            proprio=p,
            width=self.camera_size,
            height=self.camera_size,
            rois=self.scene_mgr.rois(),
        )
        self._last_pushed_tick = (self._sim_step, self._idle_hold_steps)
        return p

    def _ensure_frame_pushed(self) -> ProprioState | None:
        """Guarantee the ring holds the latest visual frame without duplicating the current tick."""
        if not self._last_obs:
            return self._last_proprio
        tick = (self._sim_step, self._idle_hold_steps)
        if self._last_pushed_tick != tick:
            return self._push_frame()
        return self._last_proprio

    def reset(self, settle_steps: int = 10) -> SceneSnapshot:
        self._last_obs = self.env.reset()
        if len(self.init_states) > 0:
            self._last_obs = self.env.set_init_state(self.init_states[self.init_state_idx])
        self._sim_step = 0
        self._idle_hold_steps = 0
        self._done = False
        self._success = False
        self._last_gripper = -1.0
        self._current_yaw_deg = 0.0
        self._held_obj_id = None
        self._held_ref = None
        self._pending_fault = None
        self._disturbed_already = False
        self._disturb_steps_applied = 0
        self._disturb_joint_addr = None
        self._override_injected = False
        self._pending_override = None
        self._last_pushed_tick = (-1, -1)

        for _ in range(settle_steps):
            self._last_obs, _, _, _ = self.env.step([0.0] * 6 + [-1.0])
        self._push_frame()

        # Initial strictly non-privileged SAM3 scan using noun phrases from public task language
        self._tracked_prompts = extract_noun_phrases(self.task_language)
        if self.sam3_url:
            f = self.ring.newest()
            snap, _ = self.scene_mgr.scan_robosuite_sam3(
                sim=self._sim(),
                sam3_url=self.sam3_url,
                prompts=self._tracked_prompts,
                frame_seq=f.seq if f else 1,
                t=self.clock.now(),
                img_size=self.camera_size,
            )
            return snap
        return self.scene_mgr.current()

    # ----------------------------------------------------------------- protocol
    def live_scene(self) -> SceneSnapshot:
        return self.scene_mgr.current()

    def live_proprio(self) -> ProprioState | None:
        return self._last_proprio

    def remaining_steps(self) -> int:
        return max(0, self.max_episode_steps - self._sim_step)

    def is_done(self) -> bool:
        return self._done or self._sim_step >= self.max_episode_steps

    def is_success(self) -> bool:
        return self._success

    def pop_disturbance_fault(self) -> str | None:
        f, self._pending_fault = self._pending_fault, None
        return f

    def pop_instruction_override(self) -> tuple[str, float] | None:
        ov, self._pending_override = self._pending_override, None
        return ov

    def _phys_tick(self) -> int:
        return (self._sim_step + self._idle_hold_steps) if self.realtime_1x else self._sim_step

    def _maybe_inject_override(self) -> None:
        if (
            self._override_injected
            or self.override_after_steps is None
            or not self.override_language
            or self._phys_tick() < self.override_after_steps
        ):
            return
        self._override_injected = True
        t_inject = self.clock.now()
        # Only query SAM3 for genuinely NEW noun phrases not already tracked (avoids arm-occlusion scan corruption)
        new_phrases = [p for p in extract_noun_phrases(self.override_language) if p not in self._tracked_prompts]
        for p in new_phrases:
            self._tracked_prompts.append(p)
        if self.sam3_url and new_phrases:
            f = self.ring.newest()
            self.scene_mgr.scan_robosuite_sam3(
                sim=self._sim(),
                sam3_url=self.sam3_url,
                prompts=new_phrases,
                frame_seq=f.seq if f else 0,
                t=self.clock.now(),
                img_size=self.camera_size,
            )
        self._pending_override = (self.override_language, t_inject)

    def _select_disturb_joint(self, sim: Any) -> int | None:
        best_addr = None
        best_dist = 1e9
        ref_xy = self._active_target_xy if self._active_target_xy is not None else (
            self._last_proprio.eef_pos[:2] if self._last_proprio else (0.0, 0.0)
        )
        for jid in range(sim.model.njnt):
            if sim.model.jnt_type[jid] != 0:  # mjJNT_FREE == 0
                continue
            name = sim.model.joint_id2name(jid) or ""
            if "robot" in name.lower():
                continue
            addr = int(sim.model.jnt_qposadr[jid])
            jx, jy = float(sim.data.qpos[addr]), float(sim.data.qpos[addr + 1])
            d = math.hypot(jx - ref_xy[0], jy - ref_xy[1])
            if d < best_dist:
                best_dist = d
                best_addr = addr
        return best_addr

    def _maybe_inject_disturbance(self) -> None:
        """Optional controlled mid-flight tabletop object shift (impulse or continuous drift, hidden from policy)."""
        if (
            self.disturb_after_steps is None
            or self._phys_tick() < self.disturb_after_steps
            or (self.disturb_shift_xy[0] == 0.0 and self.disturb_shift_xy[1] == 0.0)
        ):
            return
        sim = self._sim()
        dx_tot, dy_tot = float(self.disturb_shift_xy[0]), float(self.disturb_shift_xy[1])

        if self.disturb_continuous_steps > 0:
            if self._disturb_steps_applied >= self.disturb_continuous_steps:
                return
            if self._disturb_joint_addr is None:
                self._disturb_joint_addr = self._select_disturb_joint(sim)
            if self._disturb_joint_addr is None:
                return
            step_dx = dx_tot / float(self.disturb_continuous_steps)
            step_dy = dy_tot / float(self.disturb_continuous_steps)
            sim.data.qpos[self._disturb_joint_addr] += step_dx
            sim.data.qpos[self._disturb_joint_addr + 1] += step_dy
            sim.forward()
            self._disturb_steps_applied += 1
            # Refresh non-privileged SAM3 every 5 steps and on final drift step
            if self.sam3_url and self._tracked_prompts and (
                self._disturb_steps_applied % 5 == 0
                or self._disturb_steps_applied == self.disturb_continuous_steps
            ):
                f = self.ring.newest()
                _, shifts = self.scene_mgr.scan_robosuite_sam3(
                    sim=sim,
                    sam3_url=self.sam3_url,
                    prompts=self._tracked_prompts,
                    frame_seq=f.seq if f else 0,
                    t=self.clock.now(),
                    img_size=self.camera_size,
                )
                big = [(ref, d) for ref, d in shifts if d > self.scene_mgr.incarnation_shift_m]
                if big:
                    ref, d = big[0]
                    self._pending_fault = f"target_shift: {ref} drifted {d*100:.1f}cm mid-execution"
            return

        if self._disturbed_already:
            return
        self._disturbed_already = True
        best_addr = self._select_disturb_joint(sim)
        if best_addr is not None:
            sim.data.qpos[best_addr] += dx_tot
            sim.data.qpos[best_addr + 1] += dy_tot
            sim.forward()
        # Re-render and push updated frame; if SAM3 is active, refresh Scene Table via non-privileged scan
        self._last_obs, _, _, _ = self.env.step([0.0] * 6 + [self._last_gripper])
        self._push_frame()
        if self.sam3_url and self._tracked_prompts:
            f = self.ring.newest()
            _, shifts = self.scene_mgr.scan_robosuite_sam3(
                sim=sim,
                sam3_url=self.sam3_url,
                prompts=self._tracked_prompts,
                frame_seq=f.seq if f else 0,
                t=self.clock.now(),
                img_size=self.camera_size,
            )
            big = [(ref, d) for ref, d in shifts if d > self.scene_mgr.incarnation_shift_m]
            if big:
                ref, d = big[0]
                self._pending_fault = f"target_shift: {ref} displaced by {d*100:.1f}cm mid-execution"

    def _step_env(self, act: list[float], *, count_as_active: bool = True, push_frame: bool = True) -> bool:
        if self.is_done():
            return False
        if self.realtime_1x:
            dt = time.monotonic() - self._last_step_wall
            if dt < 0.05:
                time.sleep(0.05 - dt)
        self._last_step_wall = time.monotonic()
        self._last_obs, _, done, _ = self.env.step(act)
        if count_as_active:
            self._sim_step += 1
        else:
            self._idle_hold_steps += 1
        self._last_gripper = float(act[-1])
        if self.env.check_success():
            self._success = True
            self._done = True
        elif done or self._sim_step >= self.max_episode_steps:
            self._done = True
        must_push = (
            push_frame
            or self._done
            or self._success
            or self.realtime_1x
            or self.disturb_after_steps is not None
            or self.override_after_steps is not None
        )
        if must_push:
            self._push_frame()
        else:
            self._read_proprio()
        if count_as_active or self.realtime_1x:
            self._maybe_inject_override()
            self._maybe_inject_disturbance()
        return not self._done

    async def hold_step_while_idle(self) -> None:
        """In 1x real-time mode, advance physics on the EGL-owning main thread while waiting on LLM."""
        if not self.realtime_1x or self.is_done():
            return
        self._step_env([0.0] * 6 + [self._last_gripper], count_as_active=False)
        await asyncio.sleep(0)

    async def refresh_scene_query(self, phrase: str) -> str:
        p = phrase.strip()
        if p and p not in self._tracked_prompts:
            self._tracked_prompts.append(p)
        if not self.sam3_url:
            return "no sam3_url configured"
        self._ensure_frame_pushed()
        f = self.ring.newest()
        # Keep sim.render() on the main thread that owns the MuJoCo EGL context
        snap, _ = self.scene_mgr.scan_robosuite_sam3(
            sim=self._sim(),
            sam3_url=self.sam3_url,
            prompts=[p],
            frame_seq=f.seq if f else 0,
            t=self.clock.now(),
            img_size=self.camera_size,
        )
        await asyncio.sleep(0)
        matched = [el.ref for el in snap.elements.values() if el.label.lower() == p.lower()]
        if matched:
            return f"found {', '.join(matched)}"
        if snap.elements:
            return (
                f"no exact label {p!r}; existing visual badges {', '.join(snap.elements.keys())} "
                "already cover candidate objects — select the matching oX:I visually or use skill"
            )
        return f"no mask for {p!r}"

    async def refresh_scene_ref(self, ref: str) -> str:
        el = self.scene_mgr.current().get(ref)
        if el is None:
            return f"{ref} not in scene table"
        return await self.refresh_scene_query(el.label)

    # -------------------------------------------------------- physical motion
    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        """Execute admitted primitive on the EGL-owning main thread, guaranteeing fresh frame capture on exit."""
        try:
            return await self._execute_admitted_inner(admitted, epoch=epoch, cancel_ev=cancel_ev)
        finally:
            self._ensure_frame_pushed()

    async def _execute_admitted_inner(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        cmd = admitted.cmd
        v, a = cmd.verb, cmd.args
        t_onset: float | None = None
        steps = 0

        if v in ("reach", "move", "delta", "lift", "yaw"):
            if v == "yaw":
                self._current_yaw_deg = float(a["deg"])
                cur = self._last_proprio.eef_pos if self._last_proprio else (0.0, 0.0, 1.0)
                xyz = np.array(cur, dtype=float)
            else:
                assert admitted.target_xyz is not None
                xyz = np.array(admitted.target_xyz, dtype=float)
                self._active_target_xy = (float(xyz[0]), float(xyz[1]))
                if admitted.target_yaw_deg is not None:
                    self._current_yaw_deg = float(admitted.target_yaw_deg)
            prof = a.get("profile", "normal")
            vel_clip = 0.55 if prof == "slow" else 0.80
            pos_tol = 0.008 if prof == "slow" else 0.014
            rot_tol = math.radians(8.0)
            max_steps = 64 if a.get("affordance") in ("pregrasp", "preplace") else (48 if prof == "slow" else 36)

            target_rot = _topdown_rotation(self._current_yaw_deg)
            if v == "reach" and a.get("affordance") in ("pregrasp", "grasp") and self._held_ref is None:
                g = -1.0
            else:
                g = self._last_gripper
            stall_steps = 0
            contact_steps = 0
            prev_pos = np.asarray(self._last_proprio.eef_pos, dtype=float)
            slip_streak = 0
            # Latched 3-phase transit clearance for loaded preplace:
            # (1) pure vertical rise to z_transit, (2) lateral transit at z_transit, (3) latched descent to xyz.
            is_transit_reach = v == "reach" and a.get("affordance") == "preplace" and self._held_ref is not None
            z_clearance_margin = 0.09
            z_transit = min(1.28, max(float(prev_pos[2]), float(xyz[2]) + z_clearance_margin)) if is_transit_reach else float(xyz[2])
            transit_cleared = (not is_transit_reach) or (float(np.linalg.norm(xyz[:2] - prev_pos[:2])) <= 0.045)

            for _ in range(max_steps):
                if cancel_ev.is_set() or self.is_done():
                    break
                # Continuous JIT 3D Re-Binding: if the tracked object drifts smoothly mid-motion
                # within the same incarnation, update the 3D goal without waking the planner!
                if v == "reach" and a.get("ref") and a.get("affordance") in ("pregrasp", "grasp"):
                    live_el = self.scene_mgr.current().get(a["ref"])
                    if live_el is not None and live_el.visible and live_el.incarnation == a["incarnation"]:
                        new_xyz, new_yaw = resolve_affordance_pose(live_el, a["affordance"])
                        if float(np.linalg.norm(np.asarray(new_xyz) - xyz)) <= 0.06:
                            xyz = np.asarray(new_xyz, dtype=float)
                            self._active_target_xy = (float(xyz[0]), float(xyz[1]))
                            if new_yaw is not None:
                                self._current_yaw_deg = float(new_yaw)
                                target_rot = _topdown_rotation(self._current_yaw_deg)
                cur_p = self._last_proprio
                cur_pos = np.asarray(cur_p.eef_pos, dtype=float)
                cur_rot = Rotation.from_quat(cur_p.eef_quat)
                flipped = target_rot * Rotation.from_rotvec([0.0, 0.0, math.pi])
                best_rot = min((target_rot, flipped), key=lambda r: (r * cur_rot.inv()).magnitude())

                wp = xyz.copy()
                if not transit_cleared:
                    xy_dist = float(np.linalg.norm(xyz[:2] - cur_pos[:2]))
                    if xy_dist <= 0.045:
                        transit_cleared = True
                    elif cur_pos[2] < z_transit - 0.025:
                        # Phase 1: Pure vertical rise before any horizontal transit
                        wp = np.array([cur_pos[0], cur_pos[1], z_transit], dtype=float)
                    else:
                        # Phase 2: Horizontal transit at safe clearance height z_transit
                        wp = np.array([xyz[0], xyz[1], z_transit], dtype=float)

                delta = wp - cur_pos
                goal_err = float(np.linalg.norm(xyz - cur_pos))
                rot_vec = (best_rot * cur_rot.inv()).as_rotvec()
                pos_err = goal_err
                rot_err = float(np.linalg.norm(rot_vec))
                if pos_err < pos_tol and rot_err < rot_tol:
                    return ActionReceipt(
                        ok=True,
                        status="completed",
                        steps_executed=steps,
                        phys_onset_t=t_onset or self.clock.now(),
                        finished_t=self.clock.now(),
                        rebound_drift_m=admitted.rebound_drift_m,
                        held_ref=self._held_ref,
                        end_proprio=cur_p,
                        task_success=self._success,
                    )

                vel = np.clip(delta * 18.0, -vel_clip, vel_clip)
                w = rot_vec * 2.0
                if g > 0.0:
                    w[0] *= 0.5
                    w[1] *= 0.5
                wn = float(np.linalg.norm(w))
                w_cap = 0.40 if g > 0.0 else 0.65
                if wn > w_cap:
                    w = w * (w_cap / wn)

                act = [float(vel[0]), float(vel[1]), float(vel[2]), float(w[0]), float(w[1]), float(w[2]), g]
                if t_onset is None:
                    t_onset = self.clock.now()
                keep = self._step_env(act, count_as_active=True, push_frame=(steps == 0 or (steps + 1) % 4 == 0))
                steps += 1
                await asyncio.sleep(0)  # allow SSE stream, SafetyGate, and replan_watch to run every 20Hz tick!
                if not keep or cancel_ev.is_set():
                    break

                # Immediate physical fault or human override check mid-motion (only when live preemption enabled)
                if self.live_preempt and (self._pending_fault is not None or self._pending_override is not None):
                    cancel_ev.set()
                    break

                new_p = self._last_proprio
                if self._held_ref is not None and new_p.gripper_cmd > 0.0 and new_p.gripper_width < 0.0028:
                    slip_streak += 1
                    if slip_streak >= 3:
                        slipped_oid = self._held_obj_id
                        self._held_ref = None
                        self._held_obj_id = None
                        self._ensure_frame_pushed()
                        fseq = self.ring.newest().seq if self.ring.newest() else 0
                        now_t = self.clock.now()
                        self.scene_mgr.set_attached(None, frame_seq=fseq, t=now_t)
                        if slipped_oid is not None:
                            self.scene_mgr.retire_object(slipped_oid, frame_seq=fseq, t=now_t)
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps,
                            phys_onset_t=t_onset,
                            finished_t=now_t,
                            fault_code="proprio_slip",
                            detail="object slipped out of closed gripper",
                            end_proprio=new_p,
                            task_success=self._success,
                        )
                else:
                    slip_streak = 0

                moved = float(np.linalg.norm(np.asarray(new_p.eef_pos, dtype=float) - prev_pos))
                prev_pos = np.asarray(new_p.eef_pos, dtype=float)
                xy_err = float(np.linalg.norm(xyz[:2] - np.asarray(new_p.eef_pos[:2], dtype=float)))
                z_diff = float(new_p.eef_pos[2]) - float(xyz[2])
                # Gentle downward physical contact during `support` placement within release-gate height margin
                # (z_diff <= 0.032 guarantees eef_z - z_top <= 0.077m < SafetyGate max_release_height_m 0.085m)
                if (
                    v == "reach"
                    and a.get("affordance") == "support"
                    and moved < 0.0008
                    and xy_err < 0.045
                    and delta[2] <= 0.005
                    and -0.025 <= z_diff <= 0.032
                ):
                    contact_steps += 1
                    stall_steps = 0
                    if contact_steps >= 4:
                        return ActionReceipt(
                            ok=True,
                            status="completed",
                            steps_executed=steps,
                            phys_onset_t=t_onset or self.clock.now(),
                            finished_t=self.clock.now(),
                            detail="support_contact_settled",
                            rebound_drift_m=admitted.rebound_drift_m,
                            held_ref=self._held_ref,
                            end_proprio=new_p,
                            task_success=self._success,
                        )
                else:
                    contact_steps = 0
                    if moved < 0.0005 and pos_err > 0.025:
                        stall_steps += 1
                        if stall_steps >= 10:
                            return ActionReceipt(
                                ok=False,
                                status="fault",
                                steps_executed=steps,
                                phys_onset_t=t_onset,
                                finished_t=self.clock.now(),
                                fault_code="proprio_stall",
                                detail=f"EEF stalled {pos_err*100:.1f}cm from target",
                                end_proprio=new_p,
                                task_success=self._success,
                            )
                    else:
                        stall_steps = 0

            if self._success:
                return ActionReceipt(
                    ok=True,
                    status="task_done",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=True,
                )
            if cancel_ev.is_set():
                return ActionReceipt(
                    ok=False,
                    status="preempted",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code="epoch_preempted",
                    detail=self._pending_fault or "preempted mid-motion",
                    end_proprio=self._last_proprio,
                )
            rem_err = float(np.linalg.norm(xyz - np.asarray(self._last_proprio.eef_pos, dtype=float)))
            ok_close = rem_err < 0.022
            return ActionReceipt(
                ok=ok_close,
                status="completed" if ok_close else "budget",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=f"pos_err={rem_err*100:.1f}cm",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=self._success,
            )

        if v in ("close", "open"):
            g = 1.0 if v == "close" else -1.0
            req_steps = 16 if v == "close" else 10
            prev_w = self._last_proprio.gripper_width if self._last_proprio else None
            stable = 0
            for i in range(req_steps):
                if cancel_ev.is_set() or self.is_done():
                    break
                if t_onset is None:
                    t_onset = self.clock.now()
                keep = self._step_env([0.0] * 6 + [g], count_as_active=True, push_frame=(i == 0 or (i + 1) % 4 == 0))
                steps += 1
                await asyncio.sleep(0)
                if not keep or cancel_ev.is_set():
                    break
                w = self._last_proprio.gripper_width
                ambiguous = g > 0 and 0.0028 <= w < 0.0045
                if prev_w is not None and i >= 3 and not ambiguous and abs(w - prev_w) < 0.0004:
                    stable += 1
                    if stable >= 2:
                        break
                else:
                    stable = 0
                prev_w = w

            cur_p = self._last_proprio
            if cancel_ev.is_set() and not self._success:
                # Reconcile held state strictly from live proprioception on mid-gripper preemption
                if cur_p is not None and not cur_p.holding_object and self._held_ref is not None and steps > 0:
                    released_oid = self._held_obj_id
                    self._held_ref = None
                    self._held_obj_id = None
                    self._ensure_frame_pushed()
                    fseq = self.ring.newest().seq if self.ring.newest() else 0
                    now_t = self.clock.now()
                    self.scene_mgr.set_attached(None, frame_seq=fseq, t=now_t)
                    if released_oid is not None:
                        self.scene_mgr.retire_object(released_oid, frame_seq=fseq, t=now_t)
                return ActionReceipt(
                    ok=False,
                    status="preempted",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code="epoch_preempted",
                    detail=self._pending_fault or ("instruction_override" if self._pending_override else f"{v} preempted"),
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=self._success,
                )
            if v == "close":
                if cur_p.gripper_width < 0.0032:
                    self._held_ref = None
                    self._held_obj_id = None
                    return ActionReceipt(
                        ok=False,
                        status="fault",
                        steps_executed=steps,
                        phys_onset_t=t_onset,
                        finished_t=self.clock.now(),
                        fault_code="empty_grasp",
                        detail=f"fingers shut empty (width={cur_p.gripper_width:.4f}m)",
                        end_proprio=cur_p,
                        task_success=self._success,
                    )
                self._held_ref = a.get("ref") or "held_obj"
                self._held_obj_id = a.get("obj_id")
                self._ensure_frame_pushed()
                fseq = self.ring.newest().seq if self.ring.newest() else 0
                self.scene_mgr.set_attached(self._held_obj_id, frame_seq=fseq, t=self.clock.now())
                return ActionReceipt(
                    ok=True,
                    status="completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"grasped width={cur_p.gripper_width:.4f}m",
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=self._success,
                )
            else:
                released_oid = self._held_obj_id
                self._held_ref = None
                self._held_obj_id = None
                self._ensure_frame_pushed()
                fseq = self.ring.newest().seq if self.ring.newest() else 0
                now_t = self.clock.now()
                self.scene_mgr.set_attached(None, frame_seq=fseq, t=now_t)
                if released_oid is not None:
                    self.scene_mgr.retire_object(released_oid, frame_seq=fseq, t=now_t)
                for _ in range(4):
                    if self.is_done() or cancel_ev.is_set():
                        break
                    self._step_env([0.0] * 6 + [-1.0], count_as_active=True, push_frame=False)
                    steps += 1
                    await asyncio.sleep(0)
                return ActionReceipt(
                    ok=True,
                    status="task_done" if self._success else "completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    held_ref=None,
                    end_proprio=self._last_proprio,
                    task_success=self._success,
                )

        if v == "skill":
            if not self.pi05_url:
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    fault_code="vla_unavailable",
                    detail="pi05_url not configured for skill lane",
                    end_proprio=self._last_proprio,
                )
            subgoal = str(a["subgoal"]).strip()
            max_skill_steps = min(int(a.get("max_steps", 60)), self.remaining_steps())
            if max_skill_steps <= 0:
                return ActionReceipt(
                    ok=False,
                    status="budget",
                    detail="no remaining episode steps for skill",
                    end_proprio=self._last_proprio,
                )

            bound_ref = a.get("ref")
            action_buf: list[list[float]] = []
            chunks_queried = 0
            infer_ms_total = 0.0
            stall_steps = 0
            prev_pos = np.asarray(self._last_proprio.eef_pos, dtype=float)
            prev_gw = float(self._last_proprio.gripper_width)

            async with httpx.AsyncClient(trust_env=False, timeout=30.0) as client:
                while steps < max_skill_steps and not self.is_done() and not cancel_ev.is_set():
                    if self.live_preempt and (self._pending_fault is not None or self._pending_override is not None):
                        cancel_ev.set()
                        break
                    if not action_buf:
                        state = np.concatenate(
                            [
                                np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float32),
                                _quat2axisangle(self._last_obs["robot0_eef_quat"]),
                                np.asarray(self._last_obs["robot0_gripper_qpos"], dtype=np.float32),
                            ]
                        )
                        payload = {
                            "agentview_b64": _encode_pi05_b64(self._last_obs["agentview_image"]),
                            "wrist_b64": _encode_pi05_b64(self._last_obs["robot0_eye_in_hand_image"]),
                            "state": state.tolist(),
                            "prompt": subgoal,
                            "rotate_180": False,
                        }
                        try:
                            resp = await client.post(f"{self.pi05_url.rstrip('/')}/infer", json=payload)
                            resp.raise_for_status()
                            body = resp.json()
                            action_buf = [list(map(float, act)) for act in body["actions"][: self.vla_replan_steps]]
                            chunks_queried += 1
                            infer_ms_total += float(body.get("infer_ms", 0.0))
                        except Exception as exc:
                            return ActionReceipt(
                                ok=False,
                                status="fault",
                                steps_executed=steps,
                                phys_onset_t=t_onset,
                                finished_t=self.clock.now(),
                                fault_code="vla_http_error",
                                detail=f"{type(exc).__name__}: {str(exc)[:120]}",
                                end_proprio=self._last_proprio,
                                task_success=self._success,
                            )
                        if cancel_ev.is_set() or self.is_done():
                            break

                    act = action_buf.pop(0)
                    # Per-step finite + workspace safety guard
                    if len(act) != 7 or not all(math.isfinite(x) for x in act):
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps,
                            phys_onset_t=t_onset,
                            finished_t=self.clock.now(),
                            fault_code="vla_nonfinite",
                            detail="non-finite VLA action",
                            end_proprio=self._last_proprio,
                            task_success=self._success,
                        )
                    b = self._workspace_bounds
                    ex, ey, ez = self._last_proprio.eef_pos
                    if not (b.x_min <= ex <= b.x_max and b.y_min <= ey <= b.y_max and b.z_min <= ez <= b.z_max):
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps,
                            phys_onset_t=t_onset,
                            finished_t=self.clock.now(),
                            fault_code="vla_workspace_violation",
                            detail=f"VLA EEF ({ex:.3f},{ey:.3f},{ez:.3f}) outside bounds",
                            end_proprio=self._last_proprio,
                            task_success=self._success,
                        )

                    if t_onset is None:
                        t_onset = self.clock.now()
                    keep = self._step_env(act, count_as_active=True, push_frame=(steps == 0 or (steps + 1) % 4 == 0))
                    steps += 1
                    await asyncio.sleep(0)
                    if not keep or cancel_ev.is_set():
                        break
                    if self.live_preempt and (self._pending_fault is not None or self._pending_override is not None):
                        cancel_ev.set()
                        break

                    # Action-conditioned gentle stall guard (never kills slow contact or gripper motion)
                    cur_p = self._last_proprio
                    moved = float(np.linalg.norm(np.asarray(cur_p.eef_pos, dtype=float) - prev_pos))
                    gw_delta = abs(float(cur_p.gripper_width) - prev_gw)
                    prev_pos = np.asarray(cur_p.eef_pos, dtype=float)
                    prev_gw = float(cur_p.gripper_width)
                    if moved < 0.0004 and gw_delta < 0.0005:
                        stall_steps += 1
                        if stall_steps >= 25:
                            break
                    else:
                        stall_steps = 0

            # Reconcile held_ref from live proprioception after closed-loop skill
            cur_p = self._last_proprio
            if cur_p is not None and cur_p.holding_object:
                self._held_ref = bound_ref or self._held_ref or "skill_held"
            else:
                self._held_ref = None
                self._held_obj_id = None
                self.scene_mgr.set_attached(None, frame_seq=self.ring.newest().seq, t=self.clock.now())

            # Refresh scene table after VLA skill moves objects so planner gets fresh 3D refs
            if self.sam3_url and self._tracked_prompts and not self._success:
                self._ensure_frame_pushed()
                f = self.ring.newest()
                self.scene_mgr.scan_robosuite_sam3(
                    sim=self._sim(),
                    sam3_url=self.sam3_url,
                    prompts=self._tracked_prompts,
                    frame_seq=f.seq if f else 0,
                    t=self.clock.now(),
                    img_size=self.camera_size,
                )

            if self._success:
                return ActionReceipt(
                    ok=True,
                    status="task_done",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"vla_chunks={chunks_queried} infer={infer_ms_total:.0f}ms",
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=True,
                )
            if cancel_ev.is_set():
                return ActionReceipt(
                    ok=False,
                    status="preempted",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code="epoch_preempted",
                    detail=self._pending_fault or ("instruction_override" if self._pending_override else "skill preempted"),
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=False,
                )
            return ActionReceipt(
                ok=True,
                status="completed",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=f"vla_chunks={chunks_queried} infer={infer_ms_total:.0f}ms stalled={stall_steps>=25}",
                held_ref=self._held_ref,
                end_proprio=cur_p,
                task_success=False,
            )

        return ActionReceipt(ok=False, status="error", detail=f"unsupported verb {v!r}")

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
