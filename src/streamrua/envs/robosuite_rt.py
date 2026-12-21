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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, label as nd_label
from scipy.spatial.transform import Rotation

from ..clock import SessionClock
from ..commands import Command
from ..perception.ring import ObservationRing
from ..perception.scene_table import SceneTableManager, extract_noun_phrases
from ..runtime.evidence import AdmittedAction, EvidenceAdmission, resolve_affordance_pose
from ..types import ActionReceipt, ProprioState, SceneElement, SceneSnapshot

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


def _wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _extract_signed_topdown_yaw_deg(eef_quat: np.ndarray) -> float | None:
    """Extract full signed jaw yaw in [-180, 180) deg (NO mod-180 flip). Returns None if tilted."""
    R = Rotation.from_quat(np.asarray(eef_quat, dtype=float)).as_matrix()
    # Reject poorly conditioned yaw if tool approach axis is tilted > 30 deg from -z
    if float(R[2, 2]) > -0.866:
        return None
    jaw = R[:, 1]
    if math.hypot(float(jaw[0]), float(jaw[1])) < 1e-4:
        return None
    return round(_wrap_deg(math.degrees(math.atan2(-float(jaw[0]), float(jaw[1])))), 2)


def _extract_topdown_yaw_deg(eef_quat: np.ndarray) -> float:
    """Extract equivalent top-down jaw yaw in [-90, 90] deg from measured EEF quaternion (xyzw)."""
    signed = _extract_signed_topdown_yaw_deg(eef_quat)
    if signed is None:
        return 0.0
    return round(((signed + 90.0) % 180.0) - 90.0, 1)


def _min_area_obb_angle_deg(pts_xy: np.ndarray) -> float:
    """Estimate principal cross-section axis angle in [0, 90) deg via minimum-area 2D OBB."""
    if pts_xy.shape[0] < 8:
        return 0.0
    pts = pts_xy - pts_xy.mean(axis=0, keepdims=True)
    best_a = 0.0
    best_area = float("inf")
    for a in range(0, 90, 1):
        rad = math.radians(a)
        c, s = math.cos(rad), math.sin(rad)
        px = c * pts[:, 0] + s * pts[:, 1]
        py = -s * pts[:, 0] + c * pts[:, 1]
        area = float((px.max() - px.min()) * (py.max() - py.min()))
        if area < best_area:
            best_area = area
            best_a = float(a)
    return best_a


@dataclass(frozen=True)
class SurfacePatchGeom:
    """Non-privileged RGB-D horizontal surface patch bound to (obj_id, incarnation)."""

    obj_id: int
    incarnation: int
    plane_z: float
    bbox_min_xy: tuple[float, float]
    bbox_max_xy: tuple[float, float]
    normal_z: float


@dataclass(frozen=True)
class ApertureHandleGeom:
    """Non-privileged RGB-D observed opening + asymmetric protrusion bound to (obj_id, incarnation)."""

    obj_id: int
    incarnation: int
    aperture_xy: tuple[float, float]
    handle_xy: tuple[float, float]
    handle_yaw_deg: float
    aperture_angle_deg: float
    aperture_diam_m: float
    z_top: float
    z_recess: float


@dataclass(frozen=True)
class VerticalPostGeom:
    """Non-privileged RGB-D slender vertical post geometry bound to (obj_id, incarnation)."""

    obj_id: int
    incarnation: int
    center_xy: tuple[float, float]
    post_angle_deg: float
    z_top: float
    z_min: float
    width_xy: float


@dataclass(frozen=True)
class HeldApertureState:
    """Rigid-grasp state recorded from proprioception after grasping an asymmetric holed object."""

    obj_id: int
    ref: str
    v_world_grasp: tuple[float, float]  # aperture_xy - actual_eef_xy at grasp time
    grasp_eef_yaw_deg: float  # full [-180, 180) signed EEF yaw at grasp time
    aperture_angle_deg: float  # observed aperture OBB angle [0, 90) at grasp time
    obj_bottom_offset_z: float  # actual_eef_z - z_recess at grasp time
    obj_thickness_m: float  # z_top - z_recess
    stable_grip_width: float


def _within_workspace(xyz: tuple[float, float, float] | np.ndarray) -> bool:
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    return (-0.65 <= x <= 0.65) and (-0.65 <= y <= 0.65) and (-0.05 <= z <= 1.55)


class RoboSuiteEvidenceAdmission(EvidenceAdmission):
    """EvidenceAdmission subclass routing admitted `reach` poses through the executor's RGB-D geometry resolver.

    Preserves all base staleness, incarnation, drift, and global-invalidation checks identically,
    ensuring Admission, SafetyGate, and Execution see the exact same resolved 3D target.
    """

    def __init__(self, *, executor: RoboSuiteRealtimeExecutor, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.executor = executor

    def admit(
        self,
        cmd: Command,
        *,
        plan_snapshot: SceneSnapshot,
        live_snapshot: SceneSnapshot,
        live_proprio: ProprioState | None,
        now_t: float,
        held_grasp_offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> AdmittedAction:
        base = super().admit(
            cmd,
            plan_snapshot=plan_snapshot,
            live_snapshot=live_snapshot,
            live_proprio=live_proprio,
            now_t=now_t,
            held_grasp_offset_xy=held_grasp_offset_xy,
        )
        if not base.ok:
            return base
        if cmd.verb in ("reach", "close") and cmd.args.get("obj_id") is not None:
            chk_el = live_snapshot.get(cmd.args.get("ref", "")) or live_snapshot.by_obj_id(cmd.args["obj_id"])
            if chk_el is not None and chk_el.provenance == "rgbd_support_patch":
                if cmd.verb == "close" or cmd.args.get("affordance") in ("pregrasp", "grasp"):
                    return AdmittedAction(
                        ok=False,
                        cmd=cmd,
                        reason=f"cannot grasp tabletop support patch {chk_el.ref}",
                    )
        if cmd.verb != "reach":
            return base
        live_el = live_snapshot.get(cmd.args["ref"]) or live_snapshot.by_obj_id(cmd.args["obj_id"])
        if live_el is None or base.target_xyz is None:
            return base
        xyz, yaw_deg = self.executor.resolve_target_pose(
            live_el,
            cmd.args["affordance"],
            default_xyz=base.target_xyz,
            default_yaw=base.target_yaw_deg,
        )
        return AdmittedAction(
            ok=True,
            cmd=cmd,
            target_xyz=xyz,
            target_yaw_deg=yaw_deg,
            rebound_drift_m=base.rebound_drift_m,
        )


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
            # Scene construction: Wipe requires its default WipingGripper; other tasks use PandaGripper
            if "wipe" not in module_name:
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
        # Derive gripper morphology strictly from constructed robot configuration (never task slug)
        self.has_gripper = int(self.env.robots[0].gripper["right"].dof) > 0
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
        # Non-privileged RGB-D geometric caches bound to (obj_id, incarnation)
        self._surface_patches: dict[tuple[int, int], SurfacePatchGeom] = {}
        self._aperture_geoms: dict[tuple[int, int], ApertureHandleGeom] = {}
        self._post_geoms: dict[tuple[int, int], VerticalPostGeom] = {}
        self._held_aperture: HeldApertureState | None = None
        self._sweep_progress: dict[tuple[int, int], int] = {}
        self._active_surface: SurfacePatchGeom | None = None
        # Normalized query phrase -> set of (obj_id, incarnation) matched during scans
        self._prompt_aliases: dict[str, set[tuple[int, int]]] = {}
        # Released object labels awaiting a post-clearance non-privileged SAM3+RGB-D rescan
        self._pending_release_labels: dict[str, int] = {}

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
            norm_p = prompt.strip().casefold()
            before_keys = {
                (el.obj_id, el.incarnation): el.snapshot_seq for el in snap.elements.values()
            }
            snap, _ = self.scene_mgr.scan_robosuite_sam3(
                sim=self._sim(),
                sam3_url=self.sam3_url,
                prompts=[prompt],
                frame_seq=frame_seq,
                t=self.clock.now(),
                camera_name=self.primary_camera,
                img_size=self.camera_size,
            )
            hit_keys = {
                (el.obj_id, el.incarnation)
                for el in snap.elements.values()
                if not el.attached
                and el.provenance != "rgbd_support_patch"
                and el.snapshot_seq == frame_seq
                and (
                    (el.obj_id, el.incarnation) not in before_keys
                    or before_keys[(el.obj_id, el.incarnation)] != frame_seq
                    or el.label.strip().casefold() == norm_p
                )
            }
            if hit_keys:
                self._prompt_aliases.setdefault(norm_p, set()).update(hit_keys)
                continue
            for syn in _visual_synonym_fallbacks(prompt):
                before_syn = {
                    (el.obj_id, el.incarnation): el.snapshot_seq for el in snap.elements.values()
                }
                snap, _ = self.scene_mgr.scan_robosuite_sam3(
                    sim=self._sim(),
                    sam3_url=self.sam3_url,
                    prompts=[syn],
                    frame_seq=frame_seq,
                    t=self.clock.now(),
                    camera_name=self.primary_camera,
                    img_size=self.camera_size,
                )
                syn_hits = {
                    (el.obj_id, el.incarnation)
                    for el in snap.elements.values()
                    if not el.attached
                    and el.provenance != "rgbd_support_patch"
                    and el.snapshot_seq == frame_seq
                    and (
                        (el.obj_id, el.incarnation) not in before_syn
                        or before_syn[(el.obj_id, el.incarnation)] != frame_seq
                        or el.label.strip().casefold() == syn.strip().casefold()
                    )
                }
                if syn_hits:
                    self._prompt_aliases.setdefault(norm_p, set()).update(syn_hits)
                    break
        self._analyze_rgbd_geometry(snap, frame_seq)
        return self.scene_mgr.current()

    def _analyze_rgbd_geometry(self, snap: SceneSnapshot, frame_seq: int) -> None:
        """Strictly non-privileged RGB-D geometric analysis of newly measured visible elements.

        Computes:
          1. Horizontal surface patches (`SurfacePatchGeom`) via local 3D SVD plane fit when `not self.has_gripper`.
          2. Observed interior aperture + asymmetric protrusion (`ApertureHandleGeom`) and
             slender vertical post orientation (`VerticalPostGeom`) on near-overhead RGB-D views.
        All entries are bound to `(obj_id, incarnation)` and use zero simulator object/body/site queries.
        """
        depth_key = self.primary_camera + "_depth"
        if depth_key not in self._last_obs:
            return
        from robosuite.utils import camera_utils as cu

        sim = self._sim()
        depth_flipped = np.flipud(self._last_obs[depth_key]).copy()
        real_depth = cu.get_real_depth_map(sim, depth_flipped)
        if real_depth.ndim == 3:
            real_depth = real_depth[:, :, 0]
        h, w = real_depth.shape
        K = cu.get_camera_intrinsic_matrix(sim, self.primary_camera, h, w)
        T_wc = cu.get_camera_extrinsic_matrix(sim, self.primary_camera)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx_k, cy_k = float(K[0, 2]), float(K[1, 2])
        cam_origin = T_wc[:3, 3]
        near_overhead = abs(float(T_wc[2, 2])) >= 0.85

        for el in snap.elements.values():
            if not el.visible or el.attached or el.mask_bbox_px is None or el.provenance == "rgbd_support_patch":
                continue
            if el.snapshot_seq != frame_seq:
                continue
            key = (el.obj_id, el.incarnation)
            x1, y1, x2, y2 = el.mask_bbox_px
            x0p, y0p = max(0, int(x1) - 2), max(0, int(y1) - 2)
            x1p, y1p = min(w, int(x2) + 3), min(h, int(y2) + 3)
            if x1p - x0p < 6 or y1p - y0p < 6:
                continue

            yy, xx = np.mgrid[y0p:y1p, x0p:x1p]
            zz = real_depth[yy, xx]
            valid_grid = np.isfinite(zz) & (zz > 0.05) & (zz < 4.0)
            if int(valid_grid.sum()) < 24:
                continue

            # Vectorized backprojection of the bbox depth crop
            xc = (xx - cx_k) * zz / fx
            yc = (yy - cy_k) * zz / fy
            pts_cam = np.stack([xc.ravel(), yc.ravel(), zz.ravel(), np.ones(zz.size)], axis=1)
            pts_world = (T_wc @ pts_cam.T).T[:, :3]
            z_grid = pts_world[:, 2].reshape(yy.shape)
            xy_grid = pts_world[:, :2].reshape(yy.shape + (2,))

            dx = float(el.bbox_max[0] - el.bbox_min[0])
            dy = float(el.bbox_max[1] - el.bbox_min[1])
            dz = float(el.bbox_max[2] - el.bbox_min[2])

            # 1. Horizontal surface patch fit (strictly for gripperless surface-contact morphology)
            if not self.has_gripper and dz <= 0.035 and max(dx, dy) >= 0.04:
                surf_mask = valid_grid & (np.abs(z_grid - float(el.z_top)) <= 0.015)
                if int(surf_mask.sum()) >= 30:
                    spts = pts_world[surf_mask.ravel()]
                    mean_p = spts.mean(axis=0)
                    centered = spts - mean_p
                    _, _, vh = np.linalg.svd(centered, full_matrices=False)
                    normal = vh[-1]
                    if abs(float(normal[2])) >= 0.96:
                        plane_z = float(np.median(spts[:, 2]))
                        self._surface_patches[key] = SurfacePatchGeom(
                            obj_id=el.obj_id,
                            incarnation=el.incarnation,
                            plane_z=plane_z,
                            bbox_min_xy=(float(el.bbox_min[0]), float(el.bbox_min[1])),
                            bbox_max_xy=(float(el.bbox_max[0]), float(el.bbox_max[1])),
                            normal_z=abs(float(normal[2])),
                        )

            # 2. Slender vertical post detection + top-face OBB orientation (near-overhead RGB-D)
            if near_overhead and dz >= 0.06 and max(dx, dy) <= 0.055 and (dz / max(dx, dy, 1e-3)) >= 1.5:
                post_top = valid_grid & (z_grid > float(el.z_top) - 0.015) & (z_grid < float(el.z_top) + 0.015)
                if int(post_top.sum()) >= 12:
                    post_angle = _min_area_obb_angle_deg(xy_grid[post_top])
                    self._post_geoms[key] = VerticalPostGeom(
                        obj_id=el.obj_id,
                        incarnation=el.incarnation,
                        center_xy=(float(el.center_xyz[0]), float(el.center_xyz[1])),
                        post_angle_deg=post_angle,
                        z_top=float(el.z_top),
                        z_min=float(el.z_min),
                        width_xy=max(dx, dy),
                    )
                continue

            # 3. Observed interior opening + asymmetric protrusion (strictly near-overhead RGB-D)
            if not near_overhead or not self.has_gripper or dz < 0.004:
                continue

            elev_raw = valid_grid & (z_grid > float(el.z_top) - 0.012) & (z_grid < float(el.z_top) + 0.015)
            if int(elev_raw.sum()) < 80:
                continue
            lbl_e, n_e = nd_label(elev_raw)
            if n_e <= 0:
                continue
            comp_sizes = [(lbl_e == k).sum() for k in range(1, n_e + 1)]
            elev = lbl_e == (1 + int(np.argmax(comp_sizes)))
            # Consistency check: elevated component XY center must match the SceneElement center
            elev_xy = xy_grid[elev]
            elev_mid = 0.5 * (elev_xy.min(axis=0) + elev_xy.max(axis=0))
            if float(np.hypot(elev_mid[0] - el.center_xyz[0], elev_mid[1] - el.center_xyz[1])) > 0.035:
                continue

            hole_all = binary_fill_holes(elev) & (~elev) & valid_grid
            if int(hole_all.sum()) < 60:
                continue
            lbl_h, n_h = nd_label(hole_all)
            if n_h <= 0:
                continue
            h_sizes = [(lbl_h == k).sum() for k in range(1, n_h + 1)]
            hole = lbl_h == (1 + int(np.argmax(h_sizes)))
            if int(hole.sum()) < 60:
                continue
            # Require strict interior separation from crop boundary
            if hole[0, :].any() or hole[-1, :].any() or hole[:, 0].any() or hole[:, -1].any():
                continue

            z_recess = float(np.median(z_grid[hole]))
            if (float(el.z_top) - z_recess) < 0.010:
                continue

            # Project hole pixels onto top plane (z = z_top) via camera rays to eliminate parallax bias
            hole_pts = pts_world[hole.ravel()]
            ray_d = hole_pts - cam_origin[None, :]
            denom = np.where(np.abs(ray_d[:, 2]) > 1e-5, ray_d[:, 2], -1.0)
            t_plane = (float(el.z_top) - float(cam_origin[2])) / denom
            plane_pts = cam_origin[None, :] + ray_d * t_plane[:, None]
            ap_xy_pts = plane_pts[:, :2]
            ap_span = ap_xy_pts.max(axis=0) - ap_xy_pts.min(axis=0)
            ap_diam = float(0.5 * (ap_span[0] + ap_span[1]))
            if ap_diam < 0.020:
                continue
            aperture_xy = ap_xy_pts.mean(axis=0)
            aperture_angle = _min_area_obb_angle_deg(ap_xy_pts)

            # Infer protruding grasp handle relative to aperture center (not biased bbox center)
            d_ap = np.linalg.norm(elev_xy - aperture_xy[None, :], axis=1)
            tip_xy = elev_xy[d_ap >= np.percentile(d_ap, 92)].mean(axis=0)
            u_vec = tip_xy - aperture_xy
            u_norm = float(np.linalg.norm(u_vec))
            if u_norm < 0.025:
                continue
            u_dir = u_vec / u_norm
            proj_along = (elev_xy - aperture_xy[None, :]) @ u_dir
            max_fwd = float(np.percentile(proj_along, 99))
            max_bwd = float(np.percentile(-proj_along, 99))
            if (max_fwd - max_bwd) < 0.018:
                continue

            prot_mask = proj_along > (max_bwd + 0.002)
            if int(prot_mask.sum()) < 15:
                continue
            handle_xy = elev_xy[prot_mask].mean(axis=0)
            u_ref = handle_xy - aperture_xy
            if float(np.linalg.norm(u_ref)) < 0.020:
                continue
            handle_yaw_deg = round(_wrap_deg(math.degrees(math.atan2(float(u_ref[1]), float(u_ref[0])))), 1)
            self._aperture_geoms[key] = ApertureHandleGeom(
                obj_id=el.obj_id,
                incarnation=el.incarnation,
                aperture_xy=(round(float(aperture_xy[0]), 4), round(float(aperture_xy[1]), 4)),
                handle_xy=(round(float(handle_xy[0]), 4), round(float(handle_xy[1]), 4)),
                handle_yaw_deg=handle_yaw_deg,
                aperture_angle_deg=aperture_angle,
                aperture_diam_m=round(ap_diam, 4),
                z_top=float(el.z_top),
                z_recess=round(z_recess, 4),
            )

        # 4. Non-privileged tabletop support-patch lifecycle (revalidation + stacked-object staging)
        self._update_rgbd_support_patch(
            snap=self.scene_mgr.current(),
            frame_seq=frame_seq,
            real_depth=real_depth,
            K=K,
            T_wc=T_wc,
        )

    def _update_rgbd_support_patch(
        self,
        *,
        snap: SceneSnapshot,
        frame_seq: int,
        real_depth: np.ndarray,
        K: np.ndarray,
        T_wc: np.ndarray,
    ) -> None:
        """Manage a strictly non-privileged RGB-D measured clear tabletop staging patch.

        - Revalidates any existing `rgbd_support_patch` against current physical object footprints;
          retires it if occupied or invalidated.
        - When `has_gripper` and two non-aperture/non-post visible unattached physical objects are
          vertically stacked, validates a flat clear tabletop landing footprint directly on the
          RGB-D depth map and registers one `clear table spot` element (`preplace`/`support` only).
        """
        if not self.has_gripper:
            return
        physical = [
            el
            for el in snap.elements.values()
            if el.visible and not el.attached and el.provenance != "rgbd_support_patch"
        ]
        patches = [el for el in snap.elements.values() if el.provenance == "rgbd_support_patch"]

        # Revalidate existing patches: retire if any physical object footprint overlaps (2.5 cm margin)
        live_patches: list[SceneElement] = []
        for patch in patches:
            px, py = patch.center_xyz[0], patch.center_xyz[1]
            occupied = any(
                (el.bbox_min[0] - 0.035 <= px <= el.bbox_max[0] + 0.035)
                and (el.bbox_min[1] - 0.035 <= py <= el.bbox_max[1] + 0.035)
                for el in physical
            )
            if occupied:
                self.scene_mgr.retire_object(patch.obj_id, frame_seq=frame_seq, t=self.clock.now())
            else:
                live_patches.append(patch)

        if live_patches or len(physical) < 2:
            return

        # Trigger only when two fresh, non-aperture, non-post solid objects are vertically stacked
        excluded_oids = {oid for oid, _ in self._aperture_geoms} | {oid for oid, _ in self._post_geoms}
        solid = [el for el in physical if el.obj_id not in excluded_oids]
        stacked_pair: tuple[SceneElement, SceneElement] | None = None
        for i in range(len(solid)):
            for j in range(i + 1, len(solid)):
                a, b = solid[i], solid[j]
                xy_sep = math.hypot(a.center_xyz[0] - b.center_xyz[0], a.center_xyz[1] - b.center_xyz[1])
                xy_overlap = (
                    min(a.bbox_max[0], b.bbox_max[0]) + 0.015 >= max(a.bbox_min[0], b.bbox_min[0])
                    and min(a.bbox_max[1], b.bbox_max[1]) + 0.015 >= max(a.bbox_min[1], b.bbox_min[1])
                )
                dz_top = abs(a.z_top - b.z_top)
                if xy_sep <= 0.055 and xy_overlap and dz_top >= 0.020:
                    stacked_pair = (a, b) if a.z_top > b.z_top else (b, a)
                    break
            if stacked_pair is not None:
                break
        if stacked_pair is None:
            return

        # Estimate table plane height strictly from RGB-D depth map around lower object's base
        top_el, bot_el = stacked_pair
        h, w = real_depth.shape
        T_cw = np.linalg.inv(T_wc)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx_k, cy_k = float(K[0, 2]), float(K[1, 2])

        # Sample coarse grid across image to infer table surface z (lowest dense horizontal plane in workspace)
        gy, gx = np.mgrid[16 : h - 16 : 8, 16 : w - 16 : 8]
        gz = real_depth[gy, gx]
        valid = np.isfinite(gz) & (gz > 0.10) & (gz < 3.5)
        if int(valid.sum()) < 40:
            return
        pts_cam = np.stack(
            [(gx[valid] - cx_k) * gz[valid] / fx, (gy[valid] - cy_k) * gz[valid] / fy, gz[valid], np.ones(int(valid.sum()))],
            axis=1,
        )
        pts_w = (T_wc @ pts_cam.T).T[:, :3]
        ws_mask = (
            (pts_w[:, 0] >= -0.35)
            & (pts_w[:, 0] <= 0.35)
            & (pts_w[:, 1] >= -0.35)
            & (pts_w[:, 1] <= 0.35)
            & (pts_w[:, 2] >= 0.65)
            & (pts_w[:, 2] <= bot_el.z_top - 0.010)
        )
        if int(ws_mask.sum()) < 25:
            return
        z_table = float(np.median(pts_w[ws_mask, 2]))

        # Search candidate clear landing spots offset around the stacked pair and verify whole +/-3.5cm footprint on RGB-D
        cx0, cy0 = bot_el.center_xyz[0], bot_el.center_xyz[1]
        best_cand: tuple[float, float, float, tuple[int, int, int, int]] | None = None
        for radius in (0.115, 0.145):
            for deg in (90.0, -90.0, 0.0, 180.0, 45.0, -45.0, 135.0, -135.0):
                rad = math.radians(deg)
                tx = cx0 + radius * math.cos(rad)
                ty = cy0 + radius * math.sin(rad)
                if not (-0.26 <= tx <= 0.26 and -0.26 <= ty <= 0.26):
                    continue
                # Clearance >= 6.0 cm from all physical object bounding footprints
                clear_of_objs = all(
                    math.hypot(
                        max(el.bbox_min[0] - tx, 0.0, tx - el.bbox_max[0]),
                        max(el.bbox_min[1] - ty, 0.0, ty - el.bbox_max[1]),
                    )
                    >= 0.060
                    for el in physical
                )
                if not clear_of_objs:
                    continue
                # Validate full +/-3.5cm footprint directly on RGB-D depth map
                offs = np.linspace(-0.035, 0.035, 5)
                ok_pts = 0
                tot_pts = 0
                z_vals: list[float] = []
                px_list: list[int] = []
                py_list: list[int] = []
                for ox in offs:
                    for oy in offs:
                        tot_pts += 1
                        pc = T_cw @ np.array([tx + ox, ty + oy, z_table, 1.0])
                        if pc[2] <= 0.05:
                            continue
                        u = int(round(fx * pc[0] / pc[2] + cx_k))
                        v = int(round(fy * pc[1] / pc[2] + cy_k))
                        if not (4 <= u < w - 4 and 4 <= v < h - 4):
                            continue
                        dval = float(real_depth[v, u])
                        if not np.isfinite(dval) or dval <= 0.05 or dval >= 3.5:
                            continue
                        pw = T_wc @ np.array([(u - cx_k) * dval / fx, (v - cy_k) * dval / fy, dval, 1.0])
                        if abs(float(pw[2]) - z_table) <= 0.014:
                            ok_pts += 1
                            z_vals.append(float(pw[2]))
                            px_list.append(u)
                            py_list.append(v)
                if tot_pts > 0 and (ok_pts / tot_pts) >= 0.84 and z_vals:
                    z_spot = float(np.median(z_vals))
                    bbox_px = (min(px_list), min(py_list), max(px_list), max(py_list))
                    score_dist = math.hypot(tx, ty)
                    if best_cand is None or score_dist < best_cand[0]:
                        best_cand = (score_dist, tx, ty, bbox_px)
                        best_z = z_spot
            if best_cand is not None:
                break

        if best_cand is None:
            return
        _, sx, sy, s_bbox_px = best_cand
        sz = round(best_z, 4)
        sx_r, sy_r = round(sx, 4), round(sy, 4)
        self.scene_mgr.update_detections(
            [
                {
                    "label": "clear table spot",
                    "center_xyz": (sx_r, sy_r, sz),
                    "rim_xyz": (sx_r, sy_r, sz),
                    "bbox_min": (round(sx_r - 0.035, 4), round(sy_r - 0.035, 4), round(sz - 0.005, 4)),
                    "bbox_max": (round(sx_r + 0.035, 4), round(sy_r + 0.035, 4), sz),
                    "score": 0.99,
                    "mask_bbox_px": s_bbox_px,
                    "provenance": "rgbd_support_patch",
                    "affordances": ("preplace", "support"),
                }
            ],
            frame_seq=frame_seq,
            t=self.clock.now(),
        )

    def _resolve_post_insertion_pose(
        self, held: HeldApertureState, post: VerticalPostGeom
    ) -> tuple[tuple[float, float], float, float, float] | None:
        """Compute reach-optimal 90-deg aperture-to-post aligned (eef_xy, place_yaw, preplace_z, support_z)."""
        base_dy = _wrap_deg(((post.post_angle_deg - held.aperture_angle_deg + 45.0) % 90.0) - 45.0)
        vx, vy = held.v_world_grasp
        cands: list[tuple[float, tuple[float, float], float]] = []
        for k in (-2, -1, 0, 1, 2):
            dy = _wrap_deg(base_dy + 90.0 * k)
            if abs(dy) > 130.0:
                continue
            rad = math.radians(dy)
            c, s = math.cos(rad), math.sin(rad)
            v_rot_x = c * vx - s * vy
            v_rot_y = s * vx + c * vy
            tx = post.center_xy[0] - v_rot_x
            ty = post.center_xy[1] - v_rot_y
            if not (-0.55 <= tx <= 0.55 and -0.55 <= ty <= 0.55):
                continue
            # Prefer poses closer to central dexterous workspace + smaller wrist rotation
            score = math.hypot(tx, ty) + 0.0005 * abs(dy)
            cands.append((score, (round(tx, 4), round(ty, 4)), round(_wrap_deg(held.grasp_eef_yaw_deg + dy), 2)))
        if not cands:
            return None
        cands.sort(key=lambda item: item[0])
        _, eef_xy, place_yaw = cands[0]
        preplace_z = round(min(1.30, post.z_top + held.obj_bottom_offset_z + 0.055), 4)
        post_h = max(0.04, post.z_top - post.z_min)
        support_z = round(max(post.z_min + held.obj_thickness_m + 0.025, post.z_top - min(0.055, 0.45 * post_h)), 4)
        return eef_xy, place_yaw, preplace_z, support_z

    def resolve_target_pose(
        self,
        el: SceneElement,
        affordance: str,
        *,
        default_xyz: tuple[float, float, float],
        default_yaw: float | None,
    ) -> tuple[tuple[float, float, float], float | None]:
        """Unified non-privileged RGB-D pose resolver shared by Admission, SafetyGate, and Execution."""
        key = (el.obj_id, el.incarnation)
        # 1. Gripperless surface-contact tool on verified horizontal patch
        if not self.has_gripper and key in self._surface_patches:
            sp = self._surface_patches[key]
            x0 = max(-0.60, min(0.60, sp.bbox_min_xy[0] - 0.03))
            y0 = max(-0.60, min(0.60, sp.bbox_min_xy[1] - 0.035))
            if affordance == "preplace":
                return (round(x0, 4), round(y0, 4), round(sp.plane_z + 0.06, 4)), 0.0
            if affordance in ("support", "grasp", "handle"):
                return (round(x0, 4), round(y0, 4), round(sp.plane_z - 0.015, 4)), 0.0

        # 2. Observed aperture + protruding handle grasp
        if self.has_gripper and self._held_ref is None and key in self._aperture_geoms:
            ag = self._aperture_geoms[key]
            hx, hy = ag.handle_xy
            if affordance == "pregrasp":
                return (hx, hy, round(ag.z_top + 0.11, 4)), ag.handle_yaw_deg
            if affordance in ("grasp", "handle"):
                grasp_z = max(ag.z_recess + 0.008, ag.z_top - 0.012)
                return (hx, hy, round(grasp_z, 4)), ag.handle_yaw_deg

        # 3. Held holed object onto slender vertical post
        if self.has_gripper and self._held_aperture is not None and key in self._post_geoms:
            post = self._post_geoms[key]
            plan = self._resolve_post_insertion_pose(self._held_aperture, post)
            if plan is not None:
                eef_xy, place_yaw, preplace_z, support_z = plan
                if affordance == "preplace":
                    return (eef_xy[0], eef_xy[1], preplace_z), place_yaw
                if affordance == "support":
                    return (eef_xy[0], eef_xy[1], support_z), place_yaw

        return default_xyz, default_yaw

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
        self._surface_patches = {}
        self._aperture_geoms = {}
        self._post_geoms = {}
        self._held_aperture = None
        self._sweep_progress = {}
        self._active_surface = None
        self._prompt_aliases = {}
        self._pending_release_labels = {}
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

    def _flush_pending_releases(self) -> list[str]:
        """Rescan labels of recently released objects after gripper clearance (bounded retries)."""
        if not self._pending_release_labels or not self.sam3_url:
            return []
        refreshed: list[str] = []
        for label, tries in list(self._pending_release_labels.items()):
            if tries <= 0:
                self._pending_release_labels.pop(label, None)
                continue
            before_keys = {
                (el.obj_id, el.incarnation): el.snapshot_seq
                for el in self.scene_mgr.current().elements.values()
                if el.provenance != "rgbd_support_patch"
            }
            snap = self._scan_with_fallbacks([label])
            f = self.ring.newest()
            f_seq = f.seq if f else 1
            norm_l = label.strip().casefold()
            new_hits = [
                el.ref
                for el in snap.elements.values()
                if not el.attached
                and el.provenance != "rgbd_support_patch"
                and el.snapshot_seq == f_seq
                and (
                    (el.obj_id, el.incarnation) not in before_keys
                    or before_keys[(el.obj_id, el.incarnation)] != f_seq
                )
                and (el.label.strip().casefold() == norm_l or (el.obj_id, el.incarnation) in self._prompt_aliases.get(norm_l, set()))
            ]
            if new_hits:
                self._pending_release_labels.pop(label, None)
                refreshed.extend(new_hits)
            else:
                if tries <= 1:
                    self._pending_release_labels.pop(label, None)
                else:
                    self._pending_release_labels[label] = tries - 1
        return refreshed

    async def refresh_scene_query(self, phrase: str, *, force_rescan: bool = False) -> str:
        p = phrase.strip()
        norm_p = p.casefold()
        if p and p not in self._tracked_prompts:
            self._tracked_prompts.append(p)
        if not self.sam3_url:
            return "no sam3_url configured"
        # Process pending post-release rescans BEFORE alias-cache shortcut
        if self._pending_release_labels:
            self._flush_pending_releases()
        cur_snap = self.scene_mgr.current()
        if not force_rescan and norm_p in self._prompt_aliases:
            valid_keys = {
                (el.obj_id, el.incarnation): el
                for el in cur_snap.elements.values()
                if not el.attached and el.visible and el.provenance != "rgbd_support_patch"
            }
            live_refs = [
                valid_keys[k].ref
                for k in sorted(self._prompt_aliases[norm_p])
                if k in valid_keys
            ]
            # Prune stale/incarnation-bumped alias entries
            self._prompt_aliases[norm_p] = {k for k in self._prompt_aliases[norm_p] if k in valid_keys}
            if live_refs:
                await asyncio.sleep(0)
                return (
                    f"already grounded as {', '.join(live_refs)} "
                    f"(visual match for {p!r}; verify yellow badge on image)"
                )
        before_ids = set(el.obj_id for el in cur_snap.elements.values() if el.provenance != "rgbd_support_patch")
        snap = self._scan_with_fallbacks([p])
        await asyncio.sleep(0)
        matched = [
            el.ref
            for el in snap.elements.values()
            if el.provenance != "rgbd_support_patch" and el.label.strip().casefold() == norm_p
        ]
        if matched:
            return f"found {', '.join(matched)}"
        added = [
            el.ref
            for el in snap.elements.values()
            if el.provenance != "rgbd_support_patch" and el.obj_id not in before_ids
        ]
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
        return await self.refresh_scene_query(el.label, force_rescan=True)

    # -------------------------------------------------------- specialized primitives
    async def _execute_surface_sweep(
        self,
        sp: SurfacePatchGeom,
        *,
        admitted: AdmittedAction,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        """Step-interruptible, resumable bounded-press boustrophedon sweep for gripperless surface tools."""
        t_onset: float | None = None
        steps = 0
        key = (sp.obj_id, sp.incarnation)
        x0 = max(-0.60, min(0.60, sp.bbox_min_xy[0] - 0.030))
        x1 = max(-0.60, min(0.60, sp.bbox_max_xy[0] + 0.030))
        y0 = max(-0.60, min(0.60, sp.bbox_min_xy[1] - 0.035))
        y1 = max(-0.60, min(0.60, sp.bbox_max_xy[1] + 0.035))
        n_lanes = max(2, int(math.ceil(max(0.01, y1 - y0) / 0.058)) + 1)
        ys = [float(v) for v in np.linspace(y0, y1, n_lanes)]
        z_approach = min(1.30, sp.plane_z + 0.055)
        z_press = sp.plane_z - 0.022

        start_lane = min(self._sweep_progress.get(key, 0), max(0, len(ys) - 1))
        target_rot = _topdown_rotation(0.0)
        self._current_yaw_deg = 0.0

        # Build sequence of (waypoint_xyz, pressing, lane_done_idx_or_None)
        wps: list[tuple[np.ndarray, bool, int | None]] = []
        y_start = ys[start_lane]
        x_start = x0 if (start_lane % 2 == 0) else x1
        cur_z0 = float(self._last_proprio.eef_pos[2]) if self._last_proprio else z_approach
        if cur_z0 > sp.plane_z + 0.025:
            wps.append((np.array([x_start, y_start, z_approach], dtype=float), False, None))
        wps.append((np.array([x_start, y_start, z_press], dtype=float), True, None))
        for idx in range(start_lane, len(ys)):
            y = ys[idx]
            if idx % 2 == 0:
                wps.append((np.array([x0, y, z_press], dtype=float), True, None))
                wps.append((np.array([x1, y, z_press], dtype=float), True, idx + 1))
            else:
                wps.append((np.array([x1, y, z_press], dtype=float), True, None))
                wps.append((np.array([x0, y, z_press], dtype=float), True, idx + 1))

        # Validate every planned waypoint against workspace bounds before moving
        for wp, _, _ in wps:
            if not _within_workspace(wp):
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    fault_code="workspace_bound",
                    detail="planned surface sweep waypoint outside workspace bounds",
                    end_proprio=self._last_proprio,
                    task_success=self._success,
                )

        aborted_reason: str | None = None
        completed_all = True
        contact_acquired = False

        for wp, press, lane_done in wps:
            if cancel_ev.is_set() or self.is_done():
                completed_all = False
                break
            wp_reached = False
            stall_wp = 0
            prev_xy = np.asarray(self._last_proprio.eef_pos[:2], dtype=float)
            for _ in range(65):
                if cancel_ev.is_set() or self.is_done():
                    completed_all = False
                    break
                cur_p = self._last_proprio
                cur_pos = np.asarray(cur_p.eef_pos, dtype=float)
                cur_rot = Rotation.from_quat(cur_p.eef_quat)
                flipped = target_rot * Rotation.from_rotvec([0.0, 0.0, math.pi])
                best_rot = min((target_rot, flipped), key=lambda r: (r * cur_rot.inv()).magnitude())
                rv = (best_rot * cur_rot.inv()).as_rotvec()
                rot_err = float(np.linalg.norm(rv))
                xy_err = float(np.linalg.norm(wp[:2] - cur_pos[:2]))
                z_err = abs(float(wp[2]) - float(cur_pos[2]))

                if press:
                    # Check instability BEFORE accepting any waypoint!
                    if contact_acquired and (rot_err > math.radians(16.0) or cur_pos[2] > sp.plane_z + 0.035):
                        aborted_reason = f"surface contact instability (tilt={math.degrees(rot_err):.1f}deg, z={cur_pos[2]:.3f})"
                        completed_all = False
                        break
                    # Latch contact_acquired only after tool is near-level and at surface height
                    if not contact_acquired:
                        if xy_err < 0.025 and cur_pos[2] <= sp.plane_z + 0.005 and rot_err < math.radians(9.0):
                            contact_acquired = True
                            wp_reached = True
                            break
                    elif xy_err < 0.022 and cur_pos[2] <= sp.plane_z + 0.004:
                        wp_reached = True
                        break
                else:
                    if xy_err < 0.022 and z_err < 0.022 and rot_err < math.radians(6.0):
                        wp_reached = True
                        break

                delta = wp - cur_pos
                if press:
                    # Level tool before translating laterally while pressing
                    if rot_err > math.radians(10.0) and cur_pos[2] > sp.plane_z + 0.012:
                        vel_xy = np.zeros(2, dtype=float)
                    else:
                        vel_xy = np.clip(delta[:2] * 16.0, -0.78, 0.78)
                    vel_z = float(np.clip((z_press - float(cur_pos[2])) * 18.0, -0.45, 0.15))
                    w_vec = np.array([rv[0] * 4.0, rv[1] * 4.0, rv[2] * 2.0], dtype=float)
                    w_cap = 0.85
                else:
                    vel_xy = np.clip(delta[:2] * 18.0, -0.80, 0.80)
                    vel_z = float(np.clip(delta[2] * 18.0, -0.70, 0.70))
                    w_vec = rv * 2.5
                    w_cap = 0.70
                wn = float(np.linalg.norm(w_vec))
                if wn > w_cap:
                    w_vec = w_vec * (w_cap / wn)

                act = [float(vel_xy[0]), float(vel_xy[1]), float(vel_z), float(w_vec[0]), float(w_vec[1]), float(w_vec[2])]
                if t_onset is None:
                    t_onset = self.clock.now()
                keep = self._step_env(act, count_as_active=True)
                steps += 1
                await asyncio.sleep(0)
                if not keep or cancel_ev.is_set():
                    completed_all = False
                    break
                if self.live_preempt and (self._pending_fault is not None or self._pending_override is not None):
                    cancel_ev.set()
                    completed_all = False
                    break

                new_xy = np.asarray(self._last_proprio.eef_pos[:2], dtype=float)
                if press and float(np.linalg.norm(new_xy - prev_xy)) < 0.0005 and xy_err > 0.030:
                    stall_wp += 1
                    if stall_wp >= 12:
                        break
                else:
                    stall_wp = 0
                prev_xy = new_xy

            if aborted_reason is not None:
                break
            final_xy_err = float(np.linalg.norm(wp[:2] - np.asarray(self._last_proprio.eef_pos[:2], dtype=float)))
            if not wp_reached and not self._success:
                if press and contact_acquired and final_xy_err <= 0.035:
                    wp_reached = True
                else:
                    completed_all = False
                    break
            if lane_done is not None and wp_reached:
                self._sweep_progress[key] = lane_done

        self._active_surface = sp
        if self._success:
            return ActionReceipt(
                ok=True,
                status="task_done",
                steps_executed=steps,
                phys_onset_t=t_onset or self.clock.now(),
                finished_t=self.clock.now(),
                detail="surface_sweep_complete",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=None,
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
                detail=self._pending_fault or "preempted mid-sweep",
                end_proprio=self._last_proprio,
            )
        if aborted_reason is not None:
            return ActionReceipt(
                ok=False,
                status="fault",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                fault_code="surface_contact_abort",
                detail=aborted_reason,
                end_proprio=self._last_proprio,
                task_success=self._success,
            )
        if not completed_all or self.remaining_steps() <= 0:
            return ActionReceipt(
                ok=False,
                status="budget",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=f"sweep partial ({self._sweep_progress.get(key, 0)}/{len(ys)} lanes)",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=None,
                end_proprio=self._last_proprio,
                task_success=self._success,
            )
        # Full coverage completed; reset lane counter so a future explicit sweep can re-cover
        self._sweep_progress[key] = 0
        return ActionReceipt(
            ok=True,
            status="completed",
            steps_executed=steps,
            phys_onset_t=t_onset or self.clock.now(),
            finished_t=self.clock.now(),
            detail=f"surface_sweep_covered_{len(ys)}_lanes",
            rebound_drift_m=admitted.rebound_drift_m,
            held_ref=None,
            end_proprio=self._last_proprio,
            task_success=self._success,
        )

    async def _execute_post_insertion(
        self,
        post: VerticalPostGeom,
        *,
        admitted: AdmittedAction,
        cancel_ev: asyncio.Event,
    ) -> ActionReceipt:
        """Fine-first compliant peg-in-hole descent using strictly proprioceptive Z-progress feedback."""
        assert self._held_aperture is not None
        assert admitted.target_xyz is not None
        held = self._held_aperture
        t_onset: float | None = None
        steps = 0

        target_xy = np.array([admitted.target_xyz[0], admitted.target_xyz[1]], dtype=float)
        target_z = float(admitted.target_xyz[2])
        if admitted.target_yaw_deg is not None:
            self._current_yaw_deg = float(admitted.target_yaw_deg)
        target_rot = _topdown_rotation(self._current_yaw_deg)
        clear_z = min(1.30, post.z_top + held.obj_bottom_offset_z + 0.025)
        seated_z_thresh = post.z_top - 0.020

        # Fine-first search grid (5mm -> 10mm -> 16mm) tied to sub-cm insertion clearance
        offsets: list[tuple[float, float]] = [
            (0.0, 0.0),
            (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005),
            (0.010, 0.0), (-0.010, 0.0), (0.0, 0.010), (0.0, -0.010),
            (0.010, 0.010), (-0.010, 0.010), (0.010, -0.010), (-0.010, -0.010),
            (0.0, -0.016), (0.0, 0.016), (-0.016, 0.0), (0.016, 0.0),
        ]
        max_steps = min(self.remaining_steps(), 130)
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

        off_idx = 0
        z_stall_streak = 0
        slip_streak = 0
        prev_z = float(self._last_proprio.eef_pos[2])
        reposition_phase = False

        for _ in range(max_steps):
            if cancel_ev.is_set() or self.is_done():
                break
            cur_p = self._last_proprio
            cur_pos = np.asarray(cur_p.eef_pos, dtype=float)
            cur_rot = Rotation.from_quat(cur_p.eef_quat)

            # Check seating completion
            if cur_pos[2] <= target_z + 0.008:
                return ActionReceipt(
                    ok=True,
                    status="completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset or self.clock.now(),
                    finished_t=self.clock.now(),
                    detail=f"post_insertion_seated (attempt={off_idx + 1})",
                    rebound_drift_m=admitted.rebound_drift_m,
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=self._success,
                )

            ox, oy = offsets[off_idx]
            cand_xy = np.array([target_xy[0] + ox, target_xy[1] + oy], dtype=float)
            if not _within_workspace((cand_xy[0], cand_xy[1], target_z)):
                if off_idx + 1 < len(offsets):
                    off_idx += 1
                    continue
                break

            xy_err = float(np.linalg.norm(cand_xy - cur_pos[:2]))
            if reposition_phase:
                # Lift object bottom cleanly above post top before shifting laterally to next offset
                if cur_pos[2] < clear_z - 0.008 and xy_err > 0.006:
                    wp = np.array([cur_pos[0], cur_pos[1], clear_z], dtype=float)
                elif xy_err > 0.005:
                    wp = np.array([cand_xy[0], cand_xy[1], clear_z], dtype=float)
                else:
                    reposition_phase = False
                    wp = np.array([cand_xy[0], cand_xy[1], target_z], dtype=float)
            else:
                wp = np.array([cand_xy[0], cand_xy[1], target_z], dtype=float)

            delta = wp - cur_pos
            vel = np.clip(delta * 18.0, -0.45, 0.45)
            # NO 180-deg flip while holding asymmetric object!
            rv = (target_rot * cur_rot.inv()).as_rotvec()
            w_vec = rv * 2.5
            wn = float(np.linalg.norm(w_vec))
            if wn > 0.55:
                w_vec = w_vec * (0.55 / wn)

            act = [float(vel[0]), float(vel[1]), float(vel[2]), float(w_vec[0]), float(w_vec[1]), float(w_vec[2]), 1.0]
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
            # Proprioceptive slip check
            if new_p.gripper_cmd > 0.0 and new_p.gripper_width < 0.0028:
                slip_streak += 1
                if slip_streak >= 3:
                    self._held_ref = None
                    self._held_obj_id = None
                    self._held_aperture = None
                    f_now = self.ring.newest()
                    self.scene_mgr.set_attached(None, frame_seq=f_now.seq if f_now else 0, t=self.clock.now())
                    return ActionReceipt(
                        ok=False,
                        status="fault",
                        steps_executed=steps,
                        phys_onset_t=t_onset,
                        finished_t=self.clock.now(),
                        fault_code="proprio_slip",
                        detail="object slipped during post insertion",
                        end_proprio=new_p,
                        task_success=self._success,
                    )
            else:
                slip_streak = 0

            new_z = float(new_p.eef_pos[2])
            if not reposition_phase:
                # Seated contact near bottom of post shaft (below post top by >= 2cm)
                if new_z <= seated_z_thresh and abs(new_z - prev_z) < 0.0010 and xy_err < 0.020:
                    z_stall_streak += 1
                    if z_stall_streak >= 4:
                        return ActionReceipt(
                            ok=True,
                            status="completed",
                            steps_executed=steps,
                            phys_onset_t=t_onset or self.clock.now(),
                            finished_t=self.clock.now(),
                            detail=f"post_insertion_seated_contact (z={new_z:.3f})",
                            rebound_drift_m=admitted.rebound_drift_m,
                            held_ref=self._held_ref,
                            end_proprio=new_p,
                            task_success=self._success,
                        )
                # Sustained Z stall ABOVE seated threshold -> hung up on post rim -> try next fine offset!
                elif new_z > target_z + 0.020 and (prev_z - new_z) < 0.0012 and xy_err < 0.025:
                    z_stall_streak += 1
                    if z_stall_streak >= 5:
                        z_stall_streak = 0
                        if off_idx + 1 < len(offsets):
                            off_idx += 1
                            reposition_phase = True
                        else:
                            break
                else:
                    z_stall_streak = 0
            else:
                z_stall_streak = 0
            prev_z = new_z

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
                detail=self._pending_fault or "preempted during post insertion",
                end_proprio=self._last_proprio,
            )
        cur_z_end = float(self._last_proprio.eef_pos[2])
        if cur_z_end <= seated_z_thresh:
            return ActionReceipt(
                ok=True,
                status="completed",
                steps_executed=steps,
                phys_onset_t=t_onset,
                finished_t=self.clock.now(),
                detail=f"post_insertion_seated_end (z={cur_z_end:.3f})",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=self._success,
            )
        return ActionReceipt(
            ok=False,
            status="fault",
            steps_executed=steps,
            phys_onset_t=t_onset,
            finished_t=self.clock.now(),
            fault_code="insertion_stalled",
            detail=f"post insertion did not seat below z={seated_z_thresh:.3f} (cur_z={cur_z_end:.3f}, attempts={off_idx + 1})",
            end_proprio=self._last_proprio,
            task_success=self._success,
        )

    # -------------------------------------------------------- physical motion
    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        """Execute admitted primitive on the EGL-owning main thread, yielding to the asyncio loop every step."""
        cmd = admitted.cmd
        v, a = cmd.verb, cmd.args
        t_onset: float | None = None
        steps = 0

        if v == "reach":
            key = (a.get("obj_id"), a.get("incarnation"))
            aff = a.get("affordance")
            if not self.has_gripper and aff in ("support", "grasp", "handle") and key in self._surface_patches:
                return await self._execute_surface_sweep(
                    self._surface_patches[key], admitted=admitted, cancel_ev=cancel_ev
                )
            if self.has_gripper and aff == "support" and self._held_aperture is not None and key in self._post_geoms:
                return await self._execute_post_insertion(
                    self._post_geoms[key], admitted=admitted, cancel_ev=cancel_ev
                )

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
            key = (a.get("obj_id"), a.get("incarnation")) if v == "reach" else None
            is_post_preplace = (
                v == "reach"
                and affordance == "preplace"
                and self._held_aperture is not None
                and key in self._post_geoms
            )
            is_aperture_grasp = (
                v == "reach"
                and affordance in ("grasp", "handle")
                and self._held_ref is None
                and key in self._aperture_geoms
            )

            vel_clip = 0.55 if prof == "slow" else 0.80
            if is_post_preplace:
                pos_tol = 0.006
                rot_tol = math.radians(3.5)
                vel_clip = min(vel_clip, 0.70)
            elif is_aperture_grasp:
                pos_tol = 0.006
                rot_tol = math.radians(5.0)
            else:
                pos_tol = 0.008 if prof == "slow" else 0.014
                rot_tol = math.radians(8.0)

            # Explicit local surface-contact tracking for follow-up gripperless delta/move commands
            contact_surface: SurfacePatchGeom | None = None
            if not self.has_gripper and v in ("move", "delta") and self._active_surface is not None:
                sp = self._active_surface
                in_region = (
                    (sp.bbox_min_xy[0] - 0.12 <= float(xyz[0]) <= sp.bbox_max_xy[0] + 0.12)
                    and (sp.bbox_min_xy[1] - 0.12 <= float(xyz[1]) <= sp.bbox_max_xy[1] + 0.12)
                )
                if float(xyz[2]) > sp.plane_z + 0.025 or not in_region:
                    self._active_surface = None
                elif abs(float(xyz[2]) - start_z) < 0.008 and start_z <= sp.plane_z + 0.020:
                    contact_surface = sp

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
            if is_post_preplace and key is not None:
                post = self._post_geoms[key]
                min_clear_z = post.z_top + self._held_aperture.obj_bottom_offset_z + 0.045
                z_transit = min(1.30, max(start_z, float(xyz[2]) + 0.025, min_clear_z))
            else:
                z_transit = min(1.30, max(start_z, float(xyz[2]) + (0.08 if held else 0.04)))

            # Disable 180-deg jaw-flip shortcut whenever holding an asymmetric object!
            allow_flip = self._held_aperture is None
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
                # Continuous JIT 3D Re-Binding within the same incarnation (using unified resolver!)
                if v == "reach" and a.get("ref") and affordance in ("pregrasp", "grasp"):
                    live_el = self.scene_mgr.current().get(a["ref"])
                    if live_el is not None and live_el.incarnation == a["incarnation"]:
                        base_xyz, base_yaw = resolve_affordance_pose(live_el, affordance)
                        new_xyz, new_yaw = self.resolve_target_pose(
                            live_el, affordance, default_xyz=base_xyz, default_yaw=base_yaw
                        )
                        if float(np.linalg.norm(np.asarray(new_xyz) - xyz)) <= 0.06:
                            xyz = np.asarray(new_xyz, dtype=float)
                            z_transit = min(1.30, max(start_z, float(xyz[2]) + (0.08 if held else 0.04)))
                            if new_yaw is not None:
                                self._current_yaw_deg = float(new_yaw)
                                target_rot = _topdown_rotation(self._current_yaw_deg)

                cur_p = self._last_proprio
                cur_pos = np.asarray(cur_p.eef_pos, dtype=float)
                cur_rot = Rotation.from_quat(cur_p.eef_quat)
                if allow_flip:
                    flipped = target_rot * Rotation.from_rotvec([0.0, 0.0, math.pi])
                    best_rot = min((target_rot, flipped), key=lambda r: (r * cur_rot.inv()).magnitude())
                else:
                    best_rot = target_rot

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
                if contact_surface is not None:
                    if cur_xy_err < 0.015 and cur_pos[2] <= contact_surface.plane_z + 0.008:
                        return ActionReceipt(
                            ok=True,
                            status="completed",
                            steps_executed=steps,
                            phys_onset_t=t_onset or self.clock.now(),
                            finished_t=self.clock.now(),
                            detail="surface_slide_completed",
                            rebound_drift_m=admitted.rebound_drift_m,
                            held_ref=None,
                            end_proprio=cur_p,
                            task_success=self._success,
                        )
                elif goal_err < pos_tol and rot_err < rot_tol:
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
                if contact_surface is not None:
                    vel[2] = float(np.clip((contact_surface.plane_z - 0.022 - float(cur_pos[2])) * 18.0, -0.45, 0.15))
                    w = np.array([rot_vec[0] * 4.0, rot_vec[1] * 4.0, rot_vec[2] * 2.0], dtype=float)
                    w_cap = 0.85
                else:
                    w = rot_vec * (2.5 if (is_post_preplace or is_aperture_grasp) else 2.0)
                    if self.has_gripper and g > 0.0 and not is_post_preplace:
                        w[0] *= 0.5
                        w[1] *= 0.5
                    w_cap = 0.60 if is_post_preplace else (0.40 if (self.has_gripper and g > 0.0) else 0.65)
                wn = float(np.linalg.norm(w))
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
                        self._held_aperture = None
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
            # After open-gripper clearance lift, run pending post-release SAM3+RGB-D rescan
            if (
                ok_close
                and v == "lift"
                and self._held_obj_id is None
                and self._pending_release_labels
                and not self.is_done()
                and not cancel_ev.is_set()
            ):
                self._flush_pending_releases()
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
            if v == "open" and (steps > 0 or not cancel_ev.is_set()):
                prev_held_oid = self._held_obj_id
                prev_held_el = self.scene_mgr.current().by_obj_id(prev_held_oid) if prev_held_oid is not None else None
                prev_held_label = prev_held_el.label if prev_held_el is not None else None
                self._held_ref = None
                self._held_obj_id = None
                self._held_aperture = None
                self.scene_mgr.set_attached(None, frame_seq=f_seq, t=self.clock.now())
                if prev_held_oid is not None:
                    self.scene_mgr.retire_object(prev_held_oid, frame_seq=f_seq, t=self.clock.now())
                    for k_alias in list(self._prompt_aliases.keys()):
                        self._prompt_aliases[k_alias] = {
                            pair for pair in self._prompt_aliases[k_alias] if pair[0] != prev_held_oid
                        }
                    if prev_held_label:
                        self._pending_release_labels[prev_held_label] = 2
            if cancel_ev.is_set() and not self._success:
                return ActionReceipt(
                    ok=False,
                    status="preempted",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code="epoch_preempted",
                    detail=self._pending_fault or f"preempted during {v}",
                    held_ref=self._held_ref,
                    end_proprio=cur_p,
                    task_success=self._success,
                )
            if v == "close":
                if cur_p.gripper_width < 0.0032:
                    self._held_ref = None
                    self._held_obj_id = None
                    self._held_aperture = None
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
                held_ref = a.get("ref")
                held_oid = a.get("obj_id")
                held_inc = a.get("incarnation")
                # Resolve unique nearby aperture-handle object if LLM emitted bare `close firm`
                if held_oid is None:
                    snap_now = self.scene_mgr.current()
                    near_ap: list[tuple[SceneElement, ApertureHandleGeom]] = []
                    for el in snap_now.elements.values():
                        if el.attached or not el.visible:
                            continue
                        ag = self._aperture_geoms.get((el.obj_id, el.incarnation))
                        if ag is not None:
                            if math.hypot(cur_p.eef_pos[0] - ag.handle_xy[0], cur_p.eef_pos[1] - ag.handle_xy[1]) <= 0.045:
                                near_ap.append((el, ag))
                    if len(near_ap) == 1:
                        el_m, _ = near_ap[0]
                        held_ref, held_oid, held_inc = el_m.ref, el_m.obj_id, el_m.incarnation

                self._held_ref = held_ref or "held_obj"
                self._held_obj_id = held_oid
                self._held_aperture = None
                if held_oid is not None and held_inc is not None:
                    ag = self._aperture_geoms.get((held_oid, held_inc))
                    signed_yaw = _extract_signed_topdown_yaw_deg(cur_p.eef_quat)
                    if ag is not None and signed_yaw is not None:
                        self._held_aperture = HeldApertureState(
                            obj_id=held_oid,
                            ref=self._held_ref,
                            v_world_grasp=(
                                round(ag.aperture_xy[0] - float(cur_p.eef_pos[0]), 4),
                                round(ag.aperture_xy[1] - float(cur_p.eef_pos[1]), 4),
                            ),
                            grasp_eef_yaw_deg=signed_yaw,
                            aperture_angle_deg=ag.aperture_angle_deg,
                            obj_bottom_offset_z=max(0.0, round(float(cur_p.eef_pos[2]) - ag.z_recess, 4)),
                            obj_thickness_m=max(0.010, round(ag.z_top - ag.z_recess, 4)),
                            stable_grip_width=float(cur_p.gripper_width),
                        )
                        self._current_yaw_deg = signed_yaw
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
                for _ in range(4):
                    if self.is_done() or cancel_ev.is_set():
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
