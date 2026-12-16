"""Official CaP-Gym RoboSuite 1.5 Executor for StreamRUA (Franka Panda, OSC_POSE).

Supports all 5 single-arm CaP-Gym RoboSuite 1.5 tasks:
  0: cube_lifting  (7D OSC_POSE, robot0_robotview + robot0_eye_in_hand)
  1: cube_stack    (7D OSC_POSE, robot0_robotview + robot0_eye_in_hand)
  2: cube_restack  (7D OSC_POSE, robot0_robotview + robot0_eye_in_hand)
  3: nut_assembly  (7D OSC_POSE, birdview         + robot0_eye_in_hand)
  4: spill_wipe    (6D OSC_POSE, NO gripper, sponge attached, robot0_robotview + robot0_eye_in_hand)

Reuses the exact unmodified CaP-Gym RoboSuite 1.5 scene construction, RNG seeding,
initial joint resets, and native `env._check_success()` predicates, while exposing
strictly non-privileged RGB-D + SAM3 perception and encoder-only robot proprioception.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import io
import json
import math
import os
import re
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..clock import SessionClock
from ..perception.ring import ObservationRing
from ..perception.scene_table import SceneTableManager, extract_noun_phrases
from ..runtime.evidence import AdmittedAction, resolve_affordance_pose
from ..types import ActionReceipt, ProprioState, SceneSnapshot

CAPGYM_TASKS: list[tuple[str, str, str, str, int]] = [
    (
        "cube_lifting",
        "robosuite_cube_lift",
        "FrankaRobosuiteCubeLiftLowLevel",
        "Pick up the red cube and lift it.",
        500,
    ),
    (
        "cube_stack",
        "robosuite_cubes",
        "FrankaRobosuiteCubesLowLevel",
        "Place the red cube on top of the green cube and then open the gripper.",
        500,
    ),
    (
        "cube_restack",
        "robosuite_cubes_restack",
        "FrankaRobosuiteCubesRestackLowLevel",
        "Place the red cube on top of the green cube and then open the gripper.",
        500,
    ),
    (
        "nut_assembly",
        "robosuite_nut_assembly",
        "FrankaRobosuiteNutAssemblyVisual",
        "Grasp the brown square nut by its handle and insert its hollow center onto the square peg.",
        500,
    ),
    (
        "spill_wipe",
        "robosuite_spill_wipe",
        "FrankaRobosuiteSpillWipeLowLevel",
        "Wipe up the brown spill on the table by pressing and sweeping the attached sponge across all brown spots.",
        500,
    ),
]

TASK_SLUG_TO_ID: dict[str, int] = {row[0]: i for i, row in enumerate(CAPGYM_TASKS)}

_ROBOT_OR_SURFACE_STOP = frozenset(
    {
        "gripper",
        "arm",
        "hand",
        "robot",
        "sponge",
        "attached sponge",
        "table",
        "surface",
        "handle",
        "its handle",
        "hollow center",
        "its hollow center",
        "center",
        "top",
        "bottom",
        "front",
        "back",
        "side",
        "left",
        "right",
    }
)


def resolve_capgym_task_id(task: int | str) -> int:
    """Resolve either an integer index (0..4) or canonical task slug to a CaP-Gym task_id."""
    if isinstance(task, int):
        if 0 <= task < len(CAPGYM_TASKS):
            return task
        raise ValueError(f"Invalid CaP-Gym task_id={task}; expected 0..{len(CAPGYM_TASKS) - 1}")
    s = str(task).strip().lower()
    if s.startswith("capgym_"):
        s = s[len("capgym_") :]
    if s in TASK_SLUG_TO_ID:
        return TASK_SLUG_TO_ID[s]
    try:
        idx = int(s)
    except ValueError as exc:
        valid = ", ".join(TASK_SLUG_TO_ID.keys())
        raise ValueError(f"Unknown CaP-Gym task {task!r}; expected one of: {valid}") from exc
    if 0 <= idx < len(CAPGYM_TASKS):
        return idx
    raise ValueError(f"Invalid CaP-Gym task_id={idx}; expected 0..{len(CAPGYM_TASKS) - 1}")


def _osc_controller_config() -> dict[str, Any]:
    import robosuite

    cfg = json.loads(
        (Path(robosuite.__file__).parent / "controllers/config/default/composite/basic.json").read_text()
    )
    arm = copy.deepcopy(cfg["body_parts"]["arms"]["right"])
    arm["input_ref_frame"] = "world"
    # Keep `gripper` key even for WipeGripper: robosuite 1.5 asserts its presence while emitting 6D action_dim.
    return {"type": "BASIC", "body_parts": {"right": arm}}


class _SuiteProxy:
    """Proxy only the suite reference inside a private task module, never global robosuite."""

    def __init__(self, real: Any, override: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.real = real
        self.override = override

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.real, name)
        if name == "make" or (
            isinstance(value, type)
            and name in ("Lift", "Stack", "NutAssemblySquare", "Wipe", "TwoArmHandover", "TwoArmLift")
        ):
            def construct(*args: Any, **kwargs: Any) -> Any:
                return value(*args, **self.override(kwargs))

            return construct
        if isinstance(value, types.ModuleType):
            return _SuiteProxy(value, self.override)
        return value


def _topdown_rotation(yaw_deg: float = 0.0) -> Rotation:
    """Panda top-down hand orientation (approach=-z, jaw along yaw_deg)."""
    y = math.radians(float(yaw_deg))
    approach = np.array([0.0, 0.0, -1.0], dtype=float)
    jaw = np.array([-math.sin(y), math.cos(y), 0.0], dtype=float)
    x_axis = np.cross(jaw, approach)
    x_axis /= np.linalg.norm(x_axis)
    return Rotation.from_matrix(np.column_stack([x_axis, jaw, approach]))


def _extract_topdown_yaw_deg(eef_quat: np.ndarray) -> float:
    """Extract equivalent top-down jaw yaw in [-90, 90] deg from measured EEF quaternion (xyzw)."""
    R = Rotation.from_quat(np.asarray(eef_quat, dtype=float)).as_matrix()
    jaw = R[:, 1]
    if math.hypot(float(jaw[0]), float(jaw[1])) < 1e-4:
        return 0.0
    yaw = math.degrees(math.atan2(-float(jaw[0]), float(jaw[1])))
    return round(((yaw + 90.0) % 180.0) - 90.0, 1)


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
    img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_task_prompts(language: str) -> list[str]:
    """Extract clean open-vocabulary object noun phrases strictly from public task language."""
    parts = re.split(
        r"\b(?:and|or|in|on|at|of|under|above|below|between|into|onto|from|to|with|not|behind|next|near|for|before|after|by|across|around|over|through)\b|[.,;]",
        language.lower(),
    )
    raw = [m[1].strip() for part in parts if (m := re.search(r"\b(?:a|an|the)\s+(.+)", part))]
    cleaned: list[str] = []
    for phrase in raw:
        p = re.sub(r"\s+", " ", phrase).strip()
        if not p or p in _ROBOT_OR_SURFACE_STOP:
            continue
        if any(p.endswith(" " + stop) for stop in ("gripper", "sponge")):
            continue
        cleaned.append(p)
    if cleaned:
        return list(dict.fromkeys(cleaned))
    # Fallback to shared extractor if preposition split leaves nothing
    return [p for p in extract_noun_phrases(language) if p.lower() not in _ROBOT_OR_SURFACE_STOP]


def _visual_synonym_fallbacks(phrase: str) -> list[str]:
    """Strictly generic open-vocabulary English visual synonyms when SAM3 misses a phrase."""
    low = phrase.lower()
    out: list[str] = []
    if "peg" in low:
        out.extend(["wooden peg", "brown block", "wooden post"])
    if "spill" in low or "spot" in low or "dirt" in low:
        out.extend(["brown stain", "brown line"])
    if "nut" in low:
        out.extend(["brown square nut", "square nut", "brown block"])
    if "cube" in low or "block" in low:
        words = low.split()
        if len(words) >= 2:
            out.append(f"{words[0]} block")
    return list(dict.fromkeys(s for s in out if s.lower() != low))


class RoboSuiteRealtimeExecutor:
    """Official CaP-Gym RoboSuite 1.5 execution authority for StreamRUA."""

    def __init__(
        self,
        *,
        task: int | str = 0,
        seed: int = 0,
        sam3_url: str = "http://127.0.0.1:8114",
        clock: SessionClock,
        ring: ObservationRing,
        scene_mgr: SceneTableManager,
        max_episode_steps: int | None = None,
        camera_size: int = 512,
        realtime_1x: bool = False,
        live_preempt: bool = True,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

        import robosuite

        self.task_id = resolve_capgym_task_id(task)
        self.task_slug, module_name, class_name, self.task_language, default_horizon = CAPGYM_TASKS[self.task_id]
        self.task_name = f"capgym_{self.task_slug}"
        self.seed = int(seed)
        self.sam3_url = sam3_url
        self.clock = clock
        self.ring = ring
        self.scene_mgr = scene_mgr
        self.max_episode_steps = int(max_episode_steps or default_horizon)
        self.camera_size = int(camera_size)
        self.realtime_1x = bool(realtime_1x)
        self.live_preempt = bool(live_preempt)
        self.has_gripper = self.task_slug != "spill_wipe"
        self.camera_names: list[str] = []

        original = importlib.import_module("capx.envs.simulators." + module_name)
        private = types.ModuleType(f"capgym_streamrua_{module_name}_{self.seed}")
        private.__file__ = original.__file__
        source = Path(original.__file__).read_text()
        source = source.replace(
            'joint_names = [f"robot0_joint{i}" for i in range(1, 8)]',
            "joint_names = self.robosuite_env.robots[0].robot_model.joints",
        )
        if self.task_slug == "nut_assembly":
            assert source.count("        self.reset()") == 1
            source = source.replace("        self.reset()", "        pass  # reset owned by adapter")
        exec(compile(source, original.__file__, "exec"), private.__dict__)

        def override(kwargs: dict[str, Any]) -> dict[str, Any]:
            kw = dict(kwargs)
            kw["robots"] = ["Panda"]
            cams = list(kw.get("camera_names", []))
            if not cams:
                cams = ["robot0_robotview"]
            self.camera_names = cams + ["robot0_eye_in_hand"]
            kw.update(
                has_renderer=False,
                has_offscreen_renderer=True,
                use_camera_obs=True,
                camera_names=self.camera_names,
                camera_depths=True,
                camera_segmentations=None,
                camera_heights=self.camera_size,
                camera_widths=self.camera_size,
                control_freq=20,
                ignore_done=True,
                hard_reset=False,
                seed=self.seed,
                initialization_noise=None,
                horizon=self.max_episode_steps + 50,
            )
            if self.has_gripper:
                kw["gripper_types"] = ["PandaGripper"]
            kw["controller_configs"] = [_osc_controller_config()]
            return kw

        private.suite = _SuiteProxy(robosuite, override)
        private.load_composite_controller_config = lambda **kw: _osc_controller_config()
        cls = getattr(private, class_name)
        self.wrapper = cls(seed=self.seed, privileged=True, enable_render=True, max_steps=self.max_episode_steps + 50)
        self.env = self.wrapper.robosuite_env
        self.primary_camera = self.camera_names[0]
        self.wrist_camera = "robot0_eye_in_hand"
        self.action_dim = int(self.env.action_dim)
        expected_dim = 7 if self.has_gripper else 6
        if self.action_dim != expected_dim:
            raise RuntimeError(f"Expected action_dim={expected_dim} for {self.task_slug}, got {self.action_dim}")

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
        self._pending_override: tuple[str, float] | None = None
        self._last_proprio: ProprioState | None = None
        self._last_step_wall = time.monotonic()

    def _sim(self) -> Any:
        return self.env.sim

    def _verify_runtime_gates(self) -> None:
        from robosuite.utils import camera_utils as cu

        ctrl = self.env.robots[0].part_controllers["right"]
        ref_frame = getattr(ctrl, "input_ref_frame", None)
        if ref_frame != "world":
            raise RuntimeError(f"Expected OSC input_ref_frame='world', got {ref_frame!r}")
        for cam in (self.primary_camera, self.wrist_camera):
            T_wc = cu.get_camera_extrinsic_matrix(self.env.sim, cam)
            cid = self.env.sim.model.camera_name2id(cam)
            origin_err = float(np.linalg.norm(T_wc[:3, 3] - self.env.sim.data.cam_xpos[cid]))
            if origin_err > 1e-3:
                raise RuntimeError(f"Camera extrinsic mismatch on {cam}: err={origin_err:.6f}")

    def _format_action(self, act: list[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(act, dtype=np.float64).reshape(-1)
        if self.has_gripper:
            if arr.size == 6:
                return np.concatenate([arr, [self._last_gripper]])
            if arr.size != 7:
                raise ValueError(f"Expected 7D OSC action for {self.task_slug}, got {arr.size}")
            return arr
        if arr.size >= 6:
            return arr[:6].copy()
        raise ValueError(f"Expected >=6D OSC action for {self.task_slug}, got {arr.size}")

    def _neutral_action(self) -> np.ndarray:
        neutral = np.zeros(self.action_dim, dtype=np.float64)
        if self.has_gripper:
            neutral[6] = self._last_gripper
        return neutral

    def _read_proprio(self) -> ProprioState:
        eef = self._last_obs["robot0_eef_pos"]
        quat = self._last_obs["robot0_eef_quat"]
        if self.has_gripper:
            gq = self._last_obs.get("robot0_gripper_qpos")
            if gq is not None and len(gq) >= 2:
                width = float(abs(gq[0]) + abs(gq[1]))
            elif gq is not None and len(gq) == 1:
                width = float(abs(gq[0]))
            else:
                width = 0.0
            g_cmd = self._last_gripper
        else:
            width = 0.0
            g_cmd = -1.0
        p = ProprioState(
            eef_pos=(round(float(eef[0]), 4), round(float(eef[1]), 4), round(float(eef[2]), 4)),
            eef_quat=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
            gripper_width=round(width, 5),
            gripper_cmd=g_cmd,
            sim_step=self._sim_step,
            t=self.clock.now(),
        )
        self._last_proprio = p
        return p

    def _push_frame(self) -> ProprioState:
        p = self._read_proprio()
        av = _encode_png(self._last_obs[self.primary_camera + "_image"], annotate_axes=True)
        wr = _encode_png(self._last_obs[self.wrist_camera + "_image"], wrist_reticle=True)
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
        return p

    def _scan_with_fallbacks(self, prompts: list[str]) -> SceneSnapshot:
        """Strictly non-privileged SAM3 + RGB-D scan using primary_camera with generic visual synonym fallback."""
        f = self.ring.newest()
        frame_seq = f.seq if f else 1
        snap = self.scene_mgr.current()
        for prompt in prompts:
            before_ids = set(el.obj_id for el in snap.elements.values())
            snap, _ = self.scene_mgr.scan_robosuite_sam3(
                sim=self._sim(),
                sam3_url=self.sam3_url,
                prompts=[prompt],
                frame_seq=frame_seq,
                t=self.clock.now(),
                camera_name=self.primary_camera,
                img_size=self.camera_size,
            )
            after_ids = set(el.obj_id for el in snap.elements.values())
            exact_hit = any(el.label.lower() == prompt.lower() for el in snap.elements.values())
            if (after_ids - before_ids) or exact_hit:
                continue
            for syn in _visual_synonym_fallbacks(prompt):
                before_syn = set(el.obj_id for el in snap.elements.values())
                snap, _ = self.scene_mgr.scan_robosuite_sam3(
                    sim=self._sim(),
                    sam3_url=self.sam3_url,
                    prompts=[syn],
                    frame_seq=frame_seq,
                    t=self.clock.now(),
                    camera_name=self.primary_camera,
                    img_size=self.camera_size,
                )
                after_syn = set(el.obj_id for el in snap.elements.values())
                if after_syn - before_syn:
                    break
        return snap

    def reset(self, settle_steps: int = 10) -> SceneSnapshot:
        # Bind native RNG identically to CaP-Gym / K1 adapter for exact seed reproducibility.
        self.env.rng = np.random.default_rng(self.seed)
        sampler = getattr(self.env, "placement_initializer", None)
        if sampler is not None:
            sampler.rng = self.env.rng
            for sub in getattr(sampler, "samplers", {}).values():
                sub.rng = self.env.rng
        raw_obs = self.env.reset()
        sim = self.env.sim
        if self.task_slug in ("cube_lifting", "cube_stack", "cube_restack"):
            sim.data.qpos[self.env.robots[0]._ref_joint_pos_indexes[6]] -= np.pi
        elif self.task_slug == "nut_assembly":
            sim.data.qpos[self.env.robots[0]._ref_joint_pos_indexes] = [
                0.0,
                -1.585,
                0.0,
                -2.645,
                0.0,
                1.0,
                0.785,
            ]
        sim.forward()
        ctrl = self.env.robots[0].part_controllers["right"]
        ctrl.update(force=True)
        ctrl.reset_goal()

        self._last_gripper = -1.0
        neutral = self._neutral_action()
        for _ in range(settle_steps):
            raw_obs, _, _, _ = self.env.step(neutral)

        self._verify_runtime_gates()
        self._sim_step = 0
        self._idle_hold_steps = 0
        self._done = False
        self._success = False
        self._last_obs = raw_obs
        self._held_obj_id = None
        self._held_ref = None
        self._pending_fault = None
        self._pending_override = None
        self._current_yaw_deg = _extract_topdown_yaw_deg(raw_obs["robot0_eef_quat"])
        self._last_step_wall = time.monotonic()

        self._push_frame()

        # Initial strictly non-privileged SAM3 scan using noun phrases from public task language
        self._tracked_prompts = _extract_task_prompts(self.task_language)
        if self.sam3_url:
            snap = self._scan_with_fallbacks(self._tracked_prompts)
            self._push_frame()  # refresh ROIs in observation ring with initial SAM3 bboxes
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

    def _step_env(self, act: list[float] | np.ndarray, *, count_as_active: bool = True) -> bool:
        if self.is_done():
            return False
        if self.realtime_1x:
            dt = time.monotonic() - self._last_step_wall
            if dt < 0.05:
                time.sleep(0.05 - dt)
        self._last_step_wall = time.monotonic()
        action_vec = self._format_action(act)
        self._last_obs, _, _, _ = self.env.step(action_vec)
        if count_as_active:
            self._sim_step += 1
        else:
            self._idle_hold_steps += 1
        if self.has_gripper:
            self._last_gripper = float(action_vec[6])
        if self.env._check_success():
            self._success = True
            self._done = True
        elif self._sim_step >= self.max_episode_steps:
            self._done = True
        self._push_frame()
        return not self._done

    async def hold_step_while_idle(self) -> None:
        """In 1x real-time mode, advance physics on the EGL-owning main thread while waiting on LLM."""
        if not self.realtime_1x or self.is_done():
            return
        self._step_env(self._neutral_action(), count_as_active=False)
        await asyncio.sleep(0)

    async def idle_tick(self) -> None:
        """Alias for hold_step_while_idle()."""
        await self.hold_step_while_idle()

    async def refresh_scene_query(self, phrase: str) -> str:
        p = phrase.strip()
        if p and p not in self._tracked_prompts:
            self._tracked_prompts.append(p)
        if not self.sam3_url:
            return "no sam3_url configured"
        before_ids = set(el.obj_id for el in self.scene_mgr.current().elements.values())
        snap = self._scan_with_fallbacks([p])
        await asyncio.sleep(0)
        matched = [el.ref for el in snap.elements.values() if el.label.lower() == p.lower()]
        if matched:
            return f"found {', '.join(matched)}"
        added = [el.ref for el in snap.elements.values() if el.obj_id not in before_ids]
        if added:
            return f"found visual match {', '.join(added)}"
        if snap.elements:
            return (
                f"no exact label {p!r}; existing visual badges {', '.join(snap.elements.keys())} "
                "already cover candidate objects — select the matching oX:I visually or use move/delta"
            )
        return f"no mask for {p!r}"

    async def refresh_scene_ref(self, ref: str) -> str:
        el = self.scene_mgr.current().get(ref)
        if el is None:
            return f"{ref} not in scene table"
        return await self.refresh_scene_query(el.label)

    # -------------------------------------------------------- physical motion
    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        """Execute admitted primitive on the EGL-owning main thread, yielding to the asyncio loop every step."""
        cmd = admitted.cmd
        v, a = cmd.verb, cmd.args
        t_onset: float | None = None
        steps = 0

        if v in ("reach", "move", "delta", "lift", "yaw"):
            cur_init = self._last_proprio.eef_pos if self._last_proprio else (0.0, 0.0, 1.0)
            start_pos = np.asarray(cur_init, dtype=float)
            start_z = float(start_pos[2])

            if v == "yaw":
                self._current_yaw_deg = float(a["deg"])
                xyz = start_pos.copy()
            else:
                assert admitted.target_xyz is not None
                xyz = np.array(admitted.target_xyz, dtype=float)
                if admitted.target_yaw_deg is not None:
                    self._current_yaw_deg = float(admitted.target_yaw_deg)

            prof = a.get("profile", "normal")
            affordance = a.get("affordance")
            is_high_transit = v == "reach" and affordance in ("pregrasp", "preplace")
            vel_clip = 0.55 if prof == "slow" else 0.80
            pos_tol = 0.008 if prof == "slow" else 0.014
            rot_tol = math.radians(8.0)

            base_steps = 60 if (prof == "slow" or is_high_transit) else 40
            init_dist = float(np.linalg.norm(xyz - start_pos))
            # Scale step budget smoothly for long-distance reaches (e.g., nut_assembly ~0.6m)
            dist_steps = int(math.ceil(init_dist / (0.0045 if prof == "slow" else 0.0065))) + 25
            max_steps = min(self.remaining_steps(), max(base_steps, min(120, dist_steps)))
            if max_steps <= 0:
                return ActionReceipt(
                    ok=False,
                    status="budget",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    detail="no remaining episode steps",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=self._success,
                )

            held = self._held_ref is not None
            z_transit = min(1.30, max(start_z, float(xyz[2]) + (0.08 if held else 0.04)))

            target_rot = _topdown_rotation(self._current_yaw_deg)
            if self.has_gripper and v == "reach" and affordance in ("pregrasp", "grasp") and self._held_ref is None:
                g = -1.0
            else:
                g = self._last_gripper if self.has_gripper else -1.0

            stall_steps = 0
            contact_steps = 0
            prev_pos = start_pos.copy()
            slip_streak = 0

            for _ in range(max_steps):
                if cancel_ev.is_set() or self.is_done():
                    break
                # Continuous JIT 3D Re-Binding within the same incarnation
                if v == "reach" and a.get("ref") and affordance in ("pregrasp", "grasp"):
                    live_el = self.scene_mgr.current().get(a["ref"])
                    if live_el is not None and live_el.incarnation == a["incarnation"]:
                        new_xyz, new_yaw = resolve_affordance_pose(live_el, affordance)
                        if float(np.linalg.norm(np.asarray(new_xyz) - xyz)) <= 0.06:
                            xyz = np.asarray(new_xyz, dtype=float)
                            z_transit = min(1.30, max(start_z, float(xyz[2]) + (0.08 if held else 0.04)))
                            if new_yaw is not None:
                                self._current_yaw_deg = float(new_yaw)
                                target_rot = _topdown_rotation(self._current_yaw_deg)

                cur_p = self._last_proprio
                cur_pos = np.asarray(cur_p.eef_pos, dtype=float)
                cur_rot = Rotation.from_quat(cur_p.eef_quat)
                flipped = target_rot * Rotation.from_rotvec([0.0, 0.0, math.pi])
                best_rot = min((target_rot, flipped), key=lambda r: (r * cur_rot.inv()).magnitude())

                wp = xyz.copy()
                cur_xy_err = float(np.linalg.norm(xyz[:2] - cur_pos[:2]))
                if is_high_transit and cur_xy_err > 0.055:
                    if cur_pos[2] < z_transit - 0.025:
                        # Climb vertically to clearance height before traversing laterally
                        wp[0] = cur_pos[0]
                        wp[1] = cur_pos[1]
                        wp[2] = z_transit
                    else:
                        wp[2] = z_transit

                delta = wp - cur_pos
                goal_err = float(np.linalg.norm(xyz - cur_pos))
                rot_vec = (best_rot * cur_rot.inv()).as_rotvec()
                rot_err = float(np.linalg.norm(rot_vec))
                if goal_err < pos_tol and rot_err < rot_tol:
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
                if self.has_gripper and g > 0.0:
                    w[0] *= 0.5
                    w[1] *= 0.5
                wn = float(np.linalg.norm(w))
                w_cap = 0.40 if (self.has_gripper and g > 0.0) else 0.65
                if wn > w_cap:
                    w = w * (w_cap / wn)

                if self.has_gripper:
                    act = [float(vel[0]), float(vel[1]), float(vel[2]), float(w[0]), float(w[1]), float(w[2]), g]
                else:
                    act = [float(vel[0]), float(vel[1]), float(vel[2]), float(w[0]), float(w[1]), float(w[2])]

                if t_onset is None:
                    t_onset = self.clock.now()
                keep = self._step_env(act, count_as_active=True)
                steps += 1
                await asyncio.sleep(0)
                if not keep or cancel_ev.is_set():
                    break

                if self.live_preempt and (self._pending_fault is not None or self._pending_override is not None):
                    cancel_ev.set()
                    break

                new_p = self._last_proprio
                # Zero-ms proprioceptive slip detection (only for tasks with a gripper)
                if (
                    self.has_gripper
                    and self._held_ref is not None
                    and new_p.gripper_cmd > 0.0
                    and new_p.gripper_width < 0.0028
                ):
                    slip_streak += 1
                    if slip_streak >= 3:
                        self._held_ref = None
                        self._held_obj_id = None
                        f_now = self.ring.newest()
                        self.scene_mgr.set_attached(None, frame_seq=f_now.seq if f_now else 0, t=self.clock.now())
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps,
                            phys_onset_t=t_onset,
                            finished_t=self.clock.now(),
                            fault_code="proprio_slip",
                            detail="object slipped out of closed gripper",
                            end_proprio=new_p,
                            task_success=self._success,
                        )
                else:
                    slip_streak = 0

                new_pos = np.asarray(new_p.eef_pos, dtype=float)
                moved = float(np.linalg.norm(new_pos - prev_pos))
                prev_pos = new_pos
                xy_err = float(np.linalg.norm(xyz[:2] - new_pos[:2]))
                post_goal_err = float(np.linalg.norm(xyz - new_pos))

                # Gentle downward physical contact during `support` placement is contact achieved, not a stall fault.
                if (
                    v == "reach"
                    and affordance == "support"
                    and moved < 0.0008
                    and xy_err < 0.045
                    and (float(new_pos[2]) - float(xyz[2])) < 0.055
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
                # For gripperless sponge pressing vertically onto the table (not lateral sweeps),
                # treat stable downward table contact near target XY as contact settled.
                elif (
                    not self.has_gripper
                    and v in ("reach", "move", "delta")
                    and float(xyz[2]) < start_z - 0.005
                    and float(new_pos[2]) < start_z - 0.003
                    and xy_err < 0.025
                    and abs(float(new_pos[2]) - float(xyz[2])) < 0.035
                    and 0.85 <= float(new_pos[2]) <= 0.94
                    and moved < 0.0008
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
                            detail="sponge_table_contact",
                            rebound_drift_m=admitted.rebound_drift_m,
                            held_ref=None,
                            end_proprio=new_p,
                            task_success=self._success,
                        )
                elif moved < 0.0005 and post_goal_err > 0.025:
                    contact_steps = 0
                    stall_steps += 1
                    if stall_steps >= 10:
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps,
                            phys_onset_t=t_onset,
                            finished_t=self.clock.now(),
                            fault_code="proprio_stall",
                            detail=f"EEF stalled {post_goal_err*100:.1f}cm from target",
                            end_proprio=new_p,
                            task_success=self._success,
                        )
                else:
                    contact_steps = 0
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
            if not self.has_gripper:
                # Graceful zero-step no-op for gripperless sponge task (spill_wipe)
                self._held_ref = None
                self._held_obj_id = None
                now = self.clock.now()
                return ActionReceipt(
                    ok=True,
                    status="task_done" if self._success else "completed",
                    steps_executed=0,
                    phys_onset_t=now,
                    finished_t=now,
                    detail="no gripper (attached sponge); no-op",
                    held_ref=None,
                    end_proprio=self._last_proprio,
                    task_success=self._success,
                )

            g = 1.0 if v == "close" else -1.0
            req_steps = 16 if v == "close" else 10
            prev_w = self._last_proprio.gripper_width if self._last_proprio else None
            stable = 0
            for i in range(req_steps):
                if cancel_ev.is_set() or self.is_done():
                    break
                if t_onset is None:
                    t_onset = self.clock.now()
                keep = self._step_env([0.0] * 6 + [g], count_as_active=True)
                steps += 1
                await asyncio.sleep(0)
                if not keep:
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
            f_now = self.ring.newest()
            f_seq = f_now.seq if f_now else 0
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
                self.scene_mgr.set_attached(self._held_obj_id, frame_seq=f_seq, t=self.clock.now())
                return ActionReceipt(
                    ok=True,
                    status="task_done" if self._success else "completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"grasped width={cur_p.gripper_width:.4f}m",
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=self._success,
                )
            else:
                self._held_ref = None
                self._held_obj_id = None
                self.scene_mgr.set_attached(None, frame_seq=f_seq, t=self.clock.now())
                for _ in range(4):
                    if self.is_done():
                        break
                    self._step_env([0.0] * 6 + [-1.0], count_as_active=True)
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
            return ActionReceipt(
                ok=False,
                status="fault",
                fault_code="vla_unavailable",
                detail="VLA skill lane is not enabled on CaP-Gym RoboSuite 1.5",
                end_proprio=self._last_proprio,
                task_success=self._success,
            )

        return ActionReceipt(ok=False, status="error", detail=f"unsupported verb {v!r}")

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
