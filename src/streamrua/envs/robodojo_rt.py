"""Official RoboDojo (Isaac Sim 5.1, Dual-Arm 14-DoF ARX-X5) Executor for StreamRUA.

Strictly non-privileged and 100% faithful to official RoboDojo:
- Imports and executes unmodified official RoboDojo `create_eval_env`, `reset()`,
  `take_action()`, `get_obs()`, `run_reward()`, `get_score()`, and `is_episode_end()`.
- Pure RGB (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) + encoder proprioception.
  Zero depth sensor, zero privileged ground-truth state, zero edits to `rua/`.
- Non-privileged SAM3 RGB-only 3D Scene Table (`o<id>:<inc>`) with calibrated pinhole
  ray-plane grounding + post-`pregrasp` two-view head+wrist stereo refinement feeding
  StreamRUA's Just-In-Time (JIT) 3D pose re-binding.
- Automatic dual-arm (`left`/`right`) selection by horizontal reach with active-arm lock
  across `pregrasp -> grasp -> close -> transport` and hybrid CuRobo + analytical 9-seed
  LM-IK trajectory planning (`robodojo_kinematics.py`).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import importlib
import math
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple, TypeVar

import numpy as np

from ..clock import SessionClock
from ..perception.ring import ObservationRing
from ..perception.scene_table import SceneTableManager, _backoff_phrases
from ..runtime.evidence import AdmittedAction, _RECEPTACLE_TOKENS, _SINGULAR_KEEP, _is_rim_grasp_label, _label_tokens
from ..types import ActionReceipt, ProprioState, SceneElement, SceneSnapshot
from .robodojo_kinematics import (
    ARM_BASE_ORIGIN,
    TABLE_SURFACE_Z,
    X5ArmKinematics,
    flange_pose_to_grasp_values,
    grasp_values_to_flange_pose,
    matrix_to_quat_wxyz,
    orientation_error_deg,
    panda_radial_yaw_to_x5_yaw,
    quat_wxyz_to_matrix,
    resample_joint_polyline,
    resample_path_fixed_steps,
)
from .robodojo_perception import (
    HEAD_CAM,
    IMG_H,
    IMG_W,
    annotate_head_frame,
    compose_dual_wrist_png,
    encode_png,
    ground_head_mask_to_3d,
    make_zoom_crop_png,
    query_sam3_http,
    stereo_refine_object,
    world_to_pixel,
)

DEFAULT_ROBODOJO_ROOT = Path(os.environ.get("ROBODOJO_ROOT", "third_party/RoboDojo"))

_TRACKED_ARM_STEP_RAD = 0.05
_MAX_SEG_STEPS = 220
_EMPTY_GRIP_NORM = 0.002
_CLOSE_CMD_MAX = 0.05
_FULL_JAW_WIDTH_M = 0.088
_HOME_RESERVE_STEPS = 35

_STOP_PHRASES = frozenset(
    {
        "arm",
        "arms",
        "both arms",
        "robot",
        "robot arm",
        "gripper",
        "grippers",
        "both grippers",
        "hand",
        "table",
        "tabletop",
        "surface",
        "order",
        "starting positions",
        "initial poses",
        "origin",
        "count",
        "each count",
        "second confirmation",
        "different textures",
        "handover",
        "bottom",
        "top",
        "left",
        "right",
        "center",
        "middle",
    }
)

_COUNT_PREFIX_RE = re.compile(r"^(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+", re.I)
_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:cm|mm|m|deg|degrees|times)$", re.I)
_COLOR_WORDS = ("red", "blue", "green", "yellow", "orange", "cyan", "purple", "pink", "white", "black", "brown")


def ensure_robodojo_sys_path(robodojo_root: Path | str = DEFAULT_ROBODOJO_ROOT) -> Path:
    """Add RoboDojo and its bundled dependencies to sys.path without writing bytecode into rua/."""
    sys.dont_write_bytecode = True
    rd_root = Path(robodojo_root).expanduser().resolve()
    candidates = [
        rd_root,
        rd_root / "third_party" / "IsaacLab" / "source" / "isaaclab",
        rd_root / "third_party" / "IsaacLab" / "source" / "isaaclab_assets",
        rd_root / "third_party" / "curobo",
        rd_root / "XPolicyLab",
    ]
    for p in reversed(candidates):
        s = str(p)
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)
    return rd_root


def _parse_forbids_home(instruction: str, detailed_instruction: str) -> bool:
    """True when public task instructions explicitly state homing is not required or forbidden."""
    text = f"{instruction}\n{detailed_instruction}".lower()
    if re.search(r"return(?:ing)?\s+(?:both\s+)?arms[^\n.]*(?:not\s+required|not\s+necessary)", text):
        return True
    if re.search(r"(?:do\s+not|don't|without|no\s+need\s+to)\s+return(?:ing)?\s+(?:both\s+)?arms", text):
        return True
    return False


def _parse_requires_home(instruction: str, detailed_instruction: str) -> bool:
    """Parse affirmative return-to-origin requirement strictly from public task instructions."""
    if _parse_forbids_home(instruction, detailed_instruction):
        return False
    text = f"{instruction}\n{detailed_instruction}".lower()
    affirmative_patterns = (
        r"return(?:s)?\s+both\s+arms\s+to\s+their\s+(?:initial|starting)\s+(?:poses|positions)",
        r"reset\s+the\s+robot\s+arm",
        r"robot\s+returns\s+to\s+origin",
    )
    return any(re.search(pat, text) for pat in affirmative_patterns)


def _is_lift_and_hold_instruction(instruction: str, detailed_instruction: str) -> bool:
    """True only for pure lift-and-hold pickup instructions (strictly from public text)."""
    low = instruction.lower()
    if not re.search(r"\bpick\s+up\b.*\bby\s+\d+(?:\.\d+)?\s*cm\b", low):
        return False
    if re.search(r"\b(?:place|put|pour|insert|strike|basket|conveyor|box|dustbin|pad)\b", low):
        return False
    return True


_MAX_REFRESH_FALLBACK_PROMPTS = 3


def _extract_robodojo_prompts(instruction: str) -> list[str]:
    """Extract clean open-vocabulary visual phrases strictly from the public task instruction."""
    low = instruction.lower().strip()
    prompts: list[str] = []

    # Color-ordered stacking instructions: "stack the blocks ... in the order of blue, green, and red"
    if "block" in low:
        colors_found = [c for c in _COLOR_WORDS if re.search(rf"\b{c}\b", low)]
        if colors_found:
            for c in colors_found:
                prompts.append(f"{c} block")
            prompts.append("block")

    # Split on clause/preposition boundaries and pull noun phrases after determiners
    parts = re.split(
        r"\b(?:and|or|in|on|at|of|under|above|below|between|into|onto|from|to|with|by|as|after|before|then|using|when)\b|[.,;]",
        low,
    )
    for part in parts:
        m = re.search(r"\b(?:a|an|the|each|its)\s+(.+)", part)
        if not m:
            continue
        phrase = re.sub(r"\s+", " ", m.group(1)).strip()
        phrase = _COUNT_PREFIX_RE.sub("", phrase).strip()
        # Strip trailing verb clauses like "shows" or "together"
        phrase = re.sub(r"\b(?:shows|together|first|needed|confirm)\b.*$", "", phrase).strip()
        if not phrase or phrase in _STOP_PHRASES or _UNIT_RE.match(phrase):
            continue
        if any(phrase.endswith(" " + s) for s in ("arm", "arms", "gripper", "grippers", "positions", "poses")):
            continue
        # Singularize common plural category nouns cleanly (emit singular only so plural labels
        # never outscore singulars or double SAM3 latency on reset)
        words = phrase.split()
        if words:
            last = words[-1]
            if last not in _SINGULAR_KEEP and len(last) > 3:
                if last.endswith(("xes", "shes", "ches")):
                    words[-1] = last[:-2]
                elif last.endswith("s") and not last.endswith(("ss", "us", "is")):
                    words[-1] = last[:-1]
            phrase = " ".join(words)
        prompts.append(phrase)

    # Secondary visual cues explicitly mentioned in instruction
    if "blue" in low and "button" in low and "blue button" not in prompts:
        prompts.append("blue button")
    if "red" in low and "button" in low and "red button" not in prompts:
        prompts.append("red button")
    if "card" in low and "number card" not in prompts:
        prompts.append("card")

    dedup = list(dict.fromkeys(p for p in prompts if p and p not in _STOP_PHRASES))
    return dedup or [low[:60]]


def _visual_synonyms(phrase: str) -> list[str]:
    """Generic English visual synonyms when open-vocabulary SAM3 misses a specific phrasing."""
    low = phrase.lower()
    out: list[str] = []
    if "dustbin" in low:
        out.extend(["trash bin", "trash can", "bin", "bucket"])
    elif "block" in low:
        out.append("cube")
    elif "card" in low:
        out.extend(["number card", "paper card"])
    elif "button" in low:
        out.append("push button")
    elif "_" in low:
        out.append(low.replace("_", " "))
    return list(dict.fromkeys(s for s in out if s.lower() != low))


def _decode_rgb(val: Any) -> Optional[np.ndarray]:
    if isinstance(val, np.ndarray) and val.ndim >= 3:
        return np.ascontiguousarray(val[:, :, :3], dtype=np.uint8)
    return None


_T = TypeVar("_T")


class MainThreadSimBridge:
    """Serializes all Isaac Sim / Omniverse calls onto the synchronous main thread.

    Omniverse Kit (`omni.kit.async_engine`) ticks its own internal asyncio loop on
    the main thread during `reset()`, `render()`, and `take_action()`. Running
    StreamRUA's asyncio brain on a dedicated background thread and marshalling
    simulator calls through this bridge avoids `Cannot run the event loop while
    another loop is running` AND keeps SSE streaming / watchdogs 100% non-blocking.
    """

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], Any], concurrent.futures.Future] | None] = queue.Queue()
        self._main_tid = threading.get_ident()

    def submit_sync(self, fn: Callable[[], _T]) -> _T:
        if threading.get_ident() == self._main_tid:
            return fn()
        fut: concurrent.futures.Future[_T] = concurrent.futures.Future()
        self._q.put((fn, fut))
        return fut.result()

    async def call(self, fn: Callable[[], _T]) -> _T:
        if threading.get_ident() == self._main_tid:
            return fn()
        fut: concurrent.futures.Future[_T] = concurrent.futures.Future()
        self._q.put((fn, fut))
        return await asyncio.wrap_future(fut)

    def stop(self) -> None:
        self._q.put(None)

    def serve_until_done(self, done_ev: threading.Event) -> None:
        while not done_ev.is_set():
            try:
                item = self._q.get(timeout=0.02)
            except queue.Empty:
                continue
            if item is None:
                break
            fn, fut = item
            if fut.cancelled():
                continue
            try:
                res = fn()
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(res)
        # Drain any queued callables that arrived right before done_ev
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                break
            fn, fut = item
            if not fut.cancelled():
                try:
                    fut.set_result(fn())
                except BaseException as exc:
                    fut.set_exception(exc)


class _NoopModelClient:
    """In-process stub replacing WsModelClient when StreamRUA drives EvalEnv directly."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def call(self, func_name: str | None = None, obs: Any = None, **kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def build_official_eval_env(
    *,
    task_name: str,
    eval_seed: int,
    device_id: int,
    simulation_app: Any,
    save_dir: Path,
    robodojo_root: Path = DEFAULT_ROBODOJO_ROOT,
) -> Any:
    """Construct RoboDojo's 100% unmodified official EvalEnv without touching files in rua/."""
    rd_root = ensure_robodojo_sys_path(robodojo_root)
    from omegaconf import OmegaConf

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    import src.eval_client.eval_env as eval_env_mod
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = 1
    eval_cfg["device_id"] = int(device_id)
    eval_cfg["eval_batch"] = False
    eval_cfg["policy_name"] = "StreamRUA"
    eval_cfg["additional_info"] = "streamrua"
    eval_cfg["seed"] = int(eval_seed)
    eval_cfg["physx_monitor_enabled"] = False

    run_id = f"streamrua_{task_name}_{int(time.time())}"
    os.environ["ROBODOJO_RUN_ID"] = run_id

    deploy_cfg = {
        "policy_name": "StreamRUA",
        "port": 0,
        "host": "127.0.0.1",
        "protocol": "ws",
        "policy_server_url": "ws://127.0.0.1:0",
        "evaluation_id": run_id,
        "trial_id": f"{task_name}-{run_id}",
        "action_case_id": f"{task_name}_case",
        "repeat_index": None,
    }
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(benchmark_path, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)
    eval_cfg["eval_num"] = eval_num
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )
    env_cfg.sim.seed = [0]

    # Temporarily substitute WsModelClient in memory (never touches disk in rua/)
    orig_ws_cls = eval_env_mod.WsModelClient
    eval_env_mod.WsModelClient = _NoopModelClient
    try:
        env = eval_env_mod.create_eval_env(env_cfg, simulation_app, resume_state=None)
    finally:
        eval_env_mod.WsModelClient = orig_ws_cls

    # Redirect save_dir cleanly to our output folder & suppress background mp4 encoding
    save_dir.mkdir(parents=True, exist_ok=True)
    env.save_dir = str(save_dir)
    env.obs_config["save_dir"] = str(save_dir)
    env._stream_vision = lambda env_idx, frame: None
    return env


class RoboDojoRealtimeExecutor:
    """StreamRUA RobotExecutor bridging StreamRUABrain <-> official RoboDojo EvalEnv."""

    def __init__(
        self,
        *,
        env: Any,
        task_name: str,
        layout_id: int = 0,
        sam3_url: str = "http://127.0.0.1:8114",
        clock: SessionClock,
        ring: ObservationRing,
        scene_mgr: SceneTableManager,
        use_curobo: bool = True,
        enable_stereo_rebind: bool = True,
        live_preempt: bool = True,
        sim_bridge: Optional[MainThreadSimBridge] = None,
    ) -> None:
        self.env = env
        self.task_name = str(task_name)
        self.layout_id = int(layout_id)
        self.sam3_url = sam3_url.strip()
        self.clock = clock
        self.ring = ring
        self.scene_mgr = scene_mgr
        self.use_curobo = bool(use_curobo)
        self.enable_stereo_rebind = bool(enable_stereo_rebind)
        self.live_preempt = bool(live_preempt)
        self._sim_bridge = sim_bridge

        self.task_language: str = ""
        self.detailed_instruction: str = ""
        self.requires_home: bool = False
        self.allow_safe_home_on_empty_done: bool = False
        self.step_lim: int = int(getattr(env, "step_lim", 400))

        self._obs: dict[str, Any] = {}
        self._mount_poses: dict[str, np.ndarray] = {}
        self._kin_map: dict[str, X5ArmKinematics] = {}
        self._home_joints: dict[str, np.ndarray] = {}
        self._home_flange: dict[str, np.ndarray] = {}

        self._active_arm: str = "left"
        self._locked_arm: Optional[str] = None
        self._arm_held: dict[str, bool] = {"left": False, "right": False}
        self._latched_grip: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._arm_yaw_deg: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._held_ref: Optional[str] = None
        self._held_obj_id: Optional[int] = None
        self._held_grasp_offset_xy: Tuple[float, float] = (0.0, 0.0)
        self._held_extent_z: float = 0.04
        self._obj_yaw_deg: dict[int, float] = {}
        self._stereo_cache: dict[tuple[int, int], bool] = {}
        self._pending_extra_pngs: list[bytes] = []
        self._completed_ops: list[str] = []

        self._tracked_prompts: list[str] = []
        self._pending_fault: Optional[str] = None
        self._pending_override: Optional[Tuple[str, float]] = None
        self._last_proprio: Optional[ProprioState] = None
        self._official_finalized: bool = False
        self._official_success: bool = False
        self._official_score: float = 0.0
        self._stereo_refinements: int = 0

    # ------------------------------------------------------------- env helpers
    def _extract_mount_poses(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        manager = getattr(self.env, "robot_manager", None)
        if manager is None:
            return out
        for arm in ("left", "right"):
            try:
                robot = manager.get_robot_by_arm_name(f"{arm}_arm")
                raw = np.asarray(robot.entity_origin_pose, dtype=np.float64).reshape(-1)
                if raw.size >= 7 and np.isfinite(raw[:7]).all():
                    out[arm] = raw[:7].copy()
            except Exception:
                pass
        return out

    def _ee_pose(self, arm: str) -> Optional[np.ndarray]:
        raw = np.asarray((self._obs.get("state") or {}).get(f"{arm}_ee_pose", []), dtype=np.float64).reshape(-1)
        if raw.size < 7 or not np.isfinite(raw[:7]).all() or float(np.linalg.norm(raw[3:7])) <= 1e-8:
            return None
        return raw[:7].copy()

    def _grasp_values(self, arm: str) -> Optional[dict[str, float]]:
        p = self._ee_pose(arm)
        return flange_pose_to_grasp_values(p) if p is not None else None

    def _arm_joints(self, arm: str) -> np.ndarray:
        raw = np.asarray((self._obs.get("state") or {}).get(f"{arm}_arm_joint_state", []), dtype=np.float64).reshape(-1)
        if raw.size >= 6 and np.isfinite(raw[:6]).all():
            return raw[:6].copy()
        return self._home_joints.get(arm, np.zeros(6, dtype=np.float64)).copy()

    def _measured_grip_norm(self, arm: str) -> float:
        raw = np.asarray((self._obs.get("state") or {}).get(f"{arm}_ee_joint_state", [1.0]), dtype=np.float64).reshape(-1)
        return float(raw[0]) if raw.size else 1.0

    def _sim_step(self) -> int:
        cnt = getattr(self.env, "take_action_cnt", None)
        return int(cnt[0]) if cnt is not None and len(cnt) > 0 else 0

    def _raw_cam_rgb(self, key: str) -> Optional[np.ndarray]:
        vis = self._obs.get("vision") or {}
        return _decode_rgb((vis.get(key) or {}).get("color"))

    def _read_proprio(self) -> ProprioState:
        arm = self._active_arm
        vals = self._grasp_values(arm)
        flange = self._ee_pose(arm)
        if vals is not None and flange is not None:
            eef_pos = (round(vals["x"], 4), round(vals["y"], 4), round(vals["z"], 4))
            # Convert wxyz -> xyzw for ProprioState convention
            qw, qx, qy, qz = (float(v) for v in flange[3:7])
            eef_quat = (qx, qy, qz, qw)
        else:
            eef_pos = (0.0, 0.0, 0.90)
            eef_quat = (0.0, 0.0, 0.0, 1.0)
        g_norm = self._measured_grip_norm(arm)
        width_m = round(max(0.0, g_norm) * _FULL_JAW_WIDTH_M, 5)
        g_cmd = 1.0 if self._latched_grip[arm] <= _CLOSE_CMD_MAX else -1.0
        p = ProprioState(
            eef_pos=eef_pos,
            eef_quat=eef_quat,
            gripper_width=width_m,
            gripper_cmd=g_cmd,
            sim_step=self._sim_step(),
            t=self.clock.now(),
        )
        self._last_proprio = p
        return p

    def _push_frame(self) -> ProprioState:
        p = self._read_proprio()
        head_rgb = self._raw_cam_rgb("cam_head")
        left_rgb = self._raw_cam_rgb("cam_left_wrist")
        right_rgb = self._raw_cam_rgb("cam_right_wrist")
        if head_rgb is None:
            head_rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        av_png = encode_png(annotate_head_frame(head_rgb))
        wr_png = compose_dual_wrist_png(
            left_rgb, right_rgb, self._ee_pose("left"), self._ee_pose("right"), active_arm=self._active_arm
        )
        self.ring.push(
            t=p.t,
            sim_step=p.sim_step,
            agentview_png=av_png,
            wrist_png=wr_png,
            proprio=p,
            width=head_rgb.shape[1],
            height=head_rgb.shape[0],
            rois=self.scene_mgr.rois(),
        )
        return p

    # ------------------------------------------------------------ reset / scan
    def _scan_head_sam3(self, prompts: list[str], *, max_instances: int = 5) -> SceneSnapshot:
        head_rgb = self._raw_cam_rgb("cam_head")
        if head_rgb is None or not self.sam3_url:
            return self.scene_mgr.current()
        f = self.ring.newest()
        f_seq = f.seq if f else 1
        detections: list[dict[str, Any]] = []

        for prompt in prompts:
            cands = _backoff_phrases(prompt) + _visual_synonyms(prompt)
            cands = list(dict.fromkeys(c for c in cands if c))
            valid_dets: list[dict[str, Any]] = []
            chosen_label = prompt
            for cand in cands:
                try:
                    preds = query_sam3_http(head_rgb, cand, self.sam3_url, score_thresh=0.25, timeout_s=12.0)
                except Exception:
                    continue
                if not preds:
                    continue
                top_s = float(preds[0]["score"])
                if top_s < 0.28:
                    continue
                rel_floor = max(0.30, 0.62 * top_s) if top_s >= 0.45 else 0.26
                vp = [p for p in preds if float(p["score"]) >= rel_floor][:max_instances]
                if vp:
                    chosen_label = cand
                    valid_dets = vp
                    break
            for pred in valid_dets:
                g = ground_head_mask_to_3d(
                    pred["mask"], chosen_label, pred["score"], pred["bbox_px"], mount_poses=self._mount_poses
                )
                if g is not None:
                    detections.append(g)

        detections.sort(key=lambda d: d["score"], reverse=True)
        snap, _ = self.scene_mgr.update_detections(detections, frame_seq=f_seq, t=self.clock.now())
        # Cache world-plane PCA narrow-axis yaw per obj_id for solid grasps
        for det in detections:
            cx, cy, cz = det["center_xyz"]
            for el in snap.elements.values():
                if math.hypot(el.center_xyz[0] - cx, el.center_xyz[1] - cy) < 0.03 and abs(el.center_xyz[2] - cz) < 0.04:
                    self._obj_yaw_deg[el.obj_id] = float(det.get("grip_yaw_deg", 0.0))
                    break
        return snap

    def reset(self) -> SceneSnapshot:
        """Reset official RoboDojo EvalEnv to layout_id, register official rewards/scores once, and scan RGB."""
        self.env.reset(seed=[self.layout_id])
        # Official reward & score registration: call ONCE right after reset, BEFORE any actions!
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        self.step_lim = int(getattr(self.env, "step_lim", 400))

        self._obs = self.env.get_obs()
        self._mount_poses = self._extract_mount_poses()
        self._kin_map = {}
        for arm in ("left", "right"):
            mp = self._mount_poses.get(arm)
            if mp is not None:
                self._kin_map[arm] = X5ArmKinematics(base_pos=mp[:3], base_quat_wxyz=mp[3:7])
            else:
                self._kin_map[arm] = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN[arm])

        for arm in ("left", "right"):
            self._home_joints[arm] = self._arm_joints(arm)
            fp = self._ee_pose(arm)
            if fp is not None:
                self._home_flange[arm] = fp
            self._latched_grip[arm] = self._measured_grip_norm(arm)
            self._arm_held[arm] = False
            self._arm_yaw_deg[arm] = 0.0

        self._active_arm = "left"
        self._locked_arm = None
        self._held_ref = None
        self._held_obj_id = None
        self._held_grasp_offset_xy = (0.0, 0.0)
        self._held_extent_z = 0.04
        self._obj_yaw_deg = {}
        self._stereo_cache = {}
        self._pending_extra_pngs = []
        self._completed_ops = []
        self._pending_fault = None
        self._pending_override = None
        self._official_finalized = False
        self._official_success = False
        self._official_score = 0.0
        self._stereo_refinements = 0

        raw_instr = str(self._obs.get("instruction") or "").strip()
        self.detailed_instruction = str((self._obs.get("extra_info") or {}).get("detailed_instruction") or "").strip()
        forbids_home = _parse_forbids_home(raw_instr, self.detailed_instruction)
        lift_and_hold = _is_lift_and_hold_instruction(raw_instr, self.detailed_instruction)
        self.requires_home = _parse_requires_home(raw_instr, self.detailed_instruction)
        self.allow_safe_home_on_empty_done = (not forbids_home) and (not lift_and_hold)

        if self.requires_home:
            _cue_tail = "Emit `done` after completing all task requirements and opening grippers (arms return home automatically)."
        elif lift_and_hold:
            _cue_tail = "Keep the target object lifted >=10cm and HELD in the gripper (do NOT open after lifting)."
        elif self.allow_safe_home_on_empty_done:
            _cue_tail = "Emit `done` after completing all task requirements (if both grippers are empty on `done`, both arms lift and return home automatically)."
        else:
            _cue_tail = "Emit `done` after completing all task requirements (returning arms home is not required)."
        cue = "Dual-arm ARX-X5 (table z=0.765); nearest free arm is selected automatically by target X. " + _cue_tail
        self.task_language = f"{raw_instr} [{cue}]" if raw_instr else cue

        self._push_frame()
        self._tracked_prompts = _extract_robodojo_prompts(raw_instr or self.task_name)
        if self.sam3_url:
            snap = self._scan_head_sam3(self._tracked_prompts)
            self._push_frame()
            return snap
        return self.scene_mgr.current()

    # -------------------------------------------------------- RobotExecutor API
    def env_prompt_notes(self) -> str:
        """RoboDojo ARX-X5 dual-arm frame, contact, staging, and official task specification."""
        detail = self.detailed_instruction.strip()
        if len(detail) > 950:
            detail = detail[:950].rstrip() + "..."
        lines = [
            "RoboDojo Dual-Arm ARX-X5 Embodiment & Controls:",
            "- World frame (matches yellow labels on cam_head): -X is left, +X is right, +Y is far (away from robot), -Y is near (toward robot), table surface is z=0.765m.",
            "- Dual-arm reach: left arm (base x=-0.30) reaches x in [-0.70, +0.10]; right arm (base x=+0.30) reaches x in [-0.10, +0.70]. Nearest free arm is chosen automatically on `pregrasp`, `press`, or free `move`.",
            "- Cross-table staging (no handover verb): if the arm holding an object cannot reach a destination on the opposite side of the table, place the object gently near table center (`move 0.0 -0.12 0.88 normal`, `move 0.0 -0.12 0.80 slow`, `open`, `lift 0.10 normal`), then pick it up with the other arm.",
            "- Pressing buttons/switches: use `press o<id>:<inc> [count]` (count 1..9, default 1) for closed-jaw vertical press + full release cycles. NEVER grasp/close/lift a fixed button! Bare `close` closes jaws without grasping.",
            "- Inspection & fine reading: emit `inspect o<id>:<inc>` to attach a 2x zoomed crop of that object and refresh its 3D pose on the next turn (useful for reading small digits/cards or verifying stacked/off-table targets).",
        ]
        if detail:
            lines.append("Official Task Specification:\n" + detail)
        return "\n".join(lines)

    def status_note(self) -> str:
        parts = [f"Dual-arm status: active={self._active_arm}"]
        for arm in ("left", "right"):
            gv = self._grasp_values(arm)
            if gv is not None:
                parts.append(
                    f"{arm}=({gv['x']:.3f},{gv['y']:.3f},{gv['z']:.3f},held={self._arm_held[arm]})"
                )
            else:
                parts.append(f"{arm}=(N/A,held={self._arm_held[arm]})")
        line = " | ".join(parts) + "."
        if self._completed_ops:
            line += "\nCompleted physical ops (do NOT repeat completed presses/stacks): " + "; ".join(self._completed_ops[-10:]) + "."
        return line

    def pop_extra_pngs(self) -> list[bytes]:
        out = list(self._pending_extra_pngs)
        self._pending_extra_pngs = []
        return out

    def live_scene(self) -> SceneSnapshot:
        return self.scene_mgr.current()

    def live_proprio(self) -> ProprioState | None:
        return self._last_proprio

    def has_held_object(self) -> bool:
        """True if either arm is holding an object (tracked or physically clamped)."""
        if self._held_ref is not None or any(self._arm_held.values()):
            return True
        for arm in ("left", "right"):
            if self._latched_grip.get(arm, 1.0) < 0.5:
                try:
                    if self._measured_grip_norm(arm) > _EMPTY_GRIP_NORM:
                        return True
                except Exception:
                    pass
        return False

    def remaining_steps(self) -> int:
        reserve = _HOME_RESERVE_STEPS if self.requires_home else 0
        return max(0, self.step_lim - reserve - self._sim_step())

    def is_success(self) -> bool:
        if self._official_finalized:
            return self._official_success
        # CRITICAL: env.success[0] starts True; an episode is only won once end_flag[0] is also True!
        return bool(self.env.end_flag[0] and self.env.success[0])

    def is_done(self) -> bool:
        if self._official_finalized or self.env.end_flag[0]:
            return True
        return self.remaining_steps() <= 0

    def pop_disturbance_fault(self) -> str | None:
        f, self._pending_fault = self._pending_fault, None
        return f

    def pop_instruction_override(self) -> tuple[str, float] | None:
        ov, self._pending_override = self._pending_override, None
        return ov

    async def hold_step_while_idle(self) -> None:
        await asyncio.sleep(0)

    async def refresh_scene_query(self, phrase: str) -> str:
        p = phrase.strip()
        if p and p not in self._tracked_prompts:
            self._tracked_prompts.append(p)
        if not self.sam3_url:
            return "no sam3_url configured"
        before_ids = set(el.obj_id for el in self.scene_mgr.current().elements.values())
        snap = self._scan_head_sam3([p])
        self._push_frame()
        await asyncio.sleep(0)
        matched = [el.ref for el in snap.elements.values() if el.label.lower() == p.lower()]
        if matched:
            return f"found {', '.join(matched)}"
        added = [el.ref for el in snap.elements.values() if el.obj_id not in before_ids]
        if added:
            return f"found visual match {', '.join(added)}"
        if snap.elements:
            return f"no mask for {p!r}; existing badges {', '.join(snap.elements.keys())} already cover candidates"
        return f"no mask for {p!r}"

    async def refresh_scene_ref(self, ref: str) -> str:
        el = self.scene_mgr.current().get(ref)
        if el is None:
            return f"{ref} not in scene table"
        # Force fresh reacquisition (bypass stereo cache) & attach a 2x zoom crop for visual reading
        self._stereo_cache.pop((el.obj_id, el.incarnation), None)
        head_rgb = self._raw_cam_rgb("cam_head")
        if head_rgb is not None and el.mask_bbox_px is not None:
            crop_png = make_zoom_crop_png(head_rgb, el.mask_bbox_px, label=f"{el.ref} {el.label}")
            if crop_png is not None:
                self._pending_extra_pngs = (self._pending_extra_pngs + [crop_png])[-2:]
        if self.sam3_url and self._try_stereo_refine(el.obj_id, force=True):
            self._push_frame()
            await asyncio.sleep(0)
            updated = self.scene_mgr.current().by_obj_id(el.obj_id)
            if updated is not None:
                return f"stereo refined + zoomed {updated.ref} @{updated.center_xyz} z_top={updated.z_top:.3f}"
        msg = await self.refresh_scene_query(el.label)

        def _fresh_match() -> SceneElement | None:
            cur_el = self.scene_mgr.current().by_obj_id(el.obj_id)
            if cur_el is not None and cur_el.visible and cur_el.measured_t > el.measured_t:
                return cur_el
            return None

        cur = _fresh_match()
        if cur is not None:
            return f"zoomed {cur.ref} + {msg}"
        # Bounded fallback: re-scan up to _MAX_REFRESH_FALLBACK_PROMPTS deduplicated tracked prompts
        # (skipping el.label which was just queried); SceneTable spatial matching refreshes measured_t
        # for the same obj_id even if incarnation advances.
        label_low = el.label.strip().lower()
        fallbacks = [
            p
            for p in dict.fromkeys(self._tracked_prompts)
            if p.strip() and p.strip().lower() != label_low
        ][:_MAX_REFRESH_FALLBACK_PROMPTS]
        for p in fallbacks:
            try:
                await self.refresh_scene_query(p)
            except Exception:
                continue
            cur = _fresh_match()
            if cur is not None:
                return f"zoomed {cur.ref} + refreshed via {p!r}"
        return f"zoomed {ref} + refresh_failed (measured_t unchanged; {msg})"

    # ---------------------------------------------------- dual-arm IK & motion
    def _arm_base_xy(self, arm: str) -> np.ndarray:
        mp = self._mount_poses.get(arm)
        return mp[:2] if mp is not None else np.array(ARM_BASE_ORIGIN[arm][:2], dtype=np.float64)

    def _select_arm_for_target(self, target_xy: Tuple[float, float], *, allow_switch: bool) -> str:
        # Never switch while holding or while locked inside a pregrasp->grasp->close sequence
        if self._arm_held[self._active_arm] or not allow_switch:
            return self._active_arm
        if self._locked_arm is not None:
            return self._locked_arm
        tx, ty = float(target_xy[0]), float(target_xy[1])
        d_left = float(np.hypot(tx - self._arm_base_xy("left")[0], ty - self._arm_base_xy("left")[1]))
        d_right = float(np.hypot(tx - self._arm_base_xy("right")[0], ty - self._arm_base_xy("right")[1]))
        return "left" if d_left <= d_right else "right"

    def _plan_arm_curobo(self, arm: str, target_flange_pose: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[str]]:
        if not self.use_curobo:
            return None, "curobo_disabled"
        manager = getattr(self.env, "robot_manager", None)
        if manager is None:
            return None, "no_robot_manager"
        try:
            robot = manager.get_robot_by_arm_name(f"{arm}_arm")
            planner = manager.planner.get(robot.robot_name)
            if planner is None:
                return None, "planner_unavailable"
            current = manager.get_joint(robot, env_idx_list=[0])[0]
            res = planner.plan_path(
                current,
                target_flange_pose,
                real_robot_pose=copy.deepcopy(robot.entity_origin_pose),
            )
            if not isinstance(res, Mapping) or res.get("status") != "Success":
                return None, f"curobo_{res.get('status') if isinstance(res, Mapping) else 'bad'}"
            pos = np.asarray(res.get("position", []), dtype=np.float64)
            if pos.ndim != 2 or pos.shape[0] < 1 or pos.shape[1] != 6 or not np.isfinite(pos).all():
                return None, "curobo_bad_shape"
            if len(pos) >= 2 and float(np.max(np.sum(np.abs(np.diff(pos, axis=0)), axis=0))) > 3.5:
                return None, "curobo_large_flip"
            return pos, None
        except Exception as exc:
            return None, f"curobo_exc:{type(exc).__name__}"

    def _plan_arm_hybrid(
        self,
        arm: str,
        target_xyz: Tuple[float, float, float],
        *,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        yaw_deg: float = 0.0,
        allow_radial_tilt: bool = True,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, str, Optional[str]]:
        tp = grasp_values_to_flange_pose(
            target_xyz[0], target_xyz[1], target_xyz[2], pitch_deg=pitch_deg, roll_deg=roll_deg, yaw_deg=yaw_deg
        )
        t_grasp = np.asarray(target_xyz, dtype=np.float64)
        t_R = quat_wxyz_to_matrix(tp[3:7])
        kin = self._kin_map[arm]

        # 1. Pure-NumPy 9-seed analytical LM-IK + Cartesian/swing + radial-tilt FIRST (~3ms,
        # checking full-path table clearance and inter-arm gap on every waypoint).
        cur_q = self._arm_joints(arm)
        other = "right" if arm == "left" else "left"
        other_pts = self._kin_map[other].centerline_points(self._arm_joints(other))
        plan = kin.plan_cartesian_or_swing(
            start_q=cur_q,
            target_grasp_pos=t_grasp,
            target_R_flange=t_R,
            table_z=TABLE_SURFACE_Z,
            max_step_rad=_TRACKED_ARM_STEP_RAD,
            allow_radial_tilt=allow_radial_tilt,
            other_arm_links=other_pts,
            min_arm_gap_m=0.075,
        )
        if plan.ok and len(plan.trajectory) >= 1:
            f_end, R_end, _, _, _ = kin.fk(plan.trajectory[-1])
            tp_ach = tp.copy()
            if plan.auto_tilt_deg > 0.0:
                q_end = matrix_to_quat_wxyz(R_end)
                tp_ach = np.concatenate([f_end, q_end])
            note = f"lm_ik({plan.mode}" + (f",tilt={plan.auto_tilt_deg:.0f}deg)" if plan.auto_tilt_deg > 0 else ")")
            return plan.trajectory, tp_ach, note, None

        # 2. Fallback to stock CuRobo when LM-IK fails
        path_cr, err_cr = self._plan_arm_curobo(arm, tp)
        if err_cr is None and path_cr is not None:
            _, _, g_end, _, _ = kin.fk(path_cr[-1])
            if float(np.linalg.norm(g_end - t_grasp)) * 1000.0 <= 12.0:
                return path_cr, tp, "curobo", None

        return None, tp, "ik_fail", f"ik_plan_fail_{arm}({plan.reason or err_cr})"

    def _step_official_action(self, act_dict: dict[str, np.ndarray]) -> None:
        self.env.take_action(act_dict)
        self._obs = self.env.get_obs()

    async def _sim_call(self, fn: Callable[[], _T]) -> _T:
        if self._sim_bridge is not None:
            return await self._sim_bridge.call(fn)
        return fn()

    async def _step_official_action_async(self, act_dict: dict[str, np.ndarray]) -> None:
        await self._sim_call(lambda: self._step_official_action(act_dict))

    async def _plan_arm_hybrid_async(
        self,
        arm: str,
        target_xyz: Tuple[float, float, float],
        *,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        yaw_deg: float = 0.0,
        allow_radial_tilt: bool = True,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, str, Optional[str]]:
        return await self._sim_call(
            lambda: self._plan_arm_hybrid(
                arm,
                target_xyz,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
                yaw_deg=yaw_deg,
                allow_radial_tilt=allow_radial_tilt,
            )
        )

    async def _play_joint_path(
        self,
        arm: str,
        path: np.ndarray,
        *,
        grip_target: Optional[float],
        profile: str,
        cancel_ev: asyncio.Event,
        allow_reserve: bool = False,
    ) -> Tuple[int, Optional[float], Optional[str]]:
        """Execute a smooth 6-DoF joint path on `arm` while holding the inactive arm steady."""
        step_rad = 0.045 if profile == "slow" else _TRACKED_ARM_STEP_RAD
        if len(path) >= 2:
            max_rad = float(np.max(np.sum(np.abs(np.diff(path, axis=0)), axis=0)))
            n_steps = max(1, int(math.ceil(max_rad / step_rad)))
        else:
            n_steps = 1
        n_steps = min(n_steps, _MAX_SEG_STEPS)
        budget = (self.step_lim - self._sim_step()) if allow_reserve else self.remaining_steps()
        if budget <= 0:
            return 0, None, "budget"
        n_steps = min(n_steps, budget)

        synced = resample_path_fixed_steps(path, n_steps)
        other = "right" if arm == "left" else "left"
        other_q = self._arm_joints(other).astype(np.float32)
        g_cmd_arm = self._latched_grip[arm] if grip_target is None else float(grip_target)

        steps = 0
        t_onset: Optional[float] = None
        slip_streak = 0

        for i in range(n_steps):
            if cancel_ev.is_set() or self.env.end_flag[0]:
                break
            act = {
                f"{arm}_arm_joint_state": synced[i].astype(np.float32),
                f"{other}_arm_joint_state": other_q.copy(),
                f"{arm}_ee_joint_state": np.asarray([g_cmd_arm], dtype=np.float32),
                f"{other}_ee_joint_state": np.asarray([self._latched_grip[other]], dtype=np.float32),
            }
            if t_onset is None:
                t_onset = self.clock.now()
            await self._step_official_action_async(act)
            steps += 1
            # Keep proprio slip checks EVERY sim step; throttle expensive PNG encoding to every 12 steps + final
            if i == n_steps - 1 or (i > 0 and i % 12 == 0):
                self._push_frame()
            await asyncio.sleep(0)

            # Zero-ms proprioceptive slip guard while carrying
            if self._arm_held[arm] and self._latched_grip[arm] <= _CLOSE_CMD_MAX and grip_target is None:
                gw = self._measured_grip_norm(arm)
                if gw <= _EMPTY_GRIP_NORM:
                    slip_streak += 1
                    if slip_streak >= 3:
                        self._arm_held[arm] = False
                        self._held_ref = None
                        self._held_obj_id = None
                        self._locked_arm = None
                        f_now = self.ring.newest()
                        self.scene_mgr.set_attached(None, frame_seq=f_now.seq if f_now else 0, t=self.clock.now())
                        self._push_frame()
                        return steps, t_onset, "proprio_slip"
                else:
                    slip_streak = 0

            if self.env.end_flag[0]:
                break

        if grip_target is not None and steps > 0:
            self._latched_grip[arm] = float(grip_target)
        self._push_frame()
        return steps, t_onset, None

    def _try_stereo_refine(self, obj_id: int, *, force: bool = False) -> bool:
        """Refine one SceneElement with head + active-wrist two-view stereo triangulation.

        Uses in-place calibration update (no false incarnation bump) and caches per
        `(obj_id, incarnation)` so repeated pregrasps do not re-run SAM3 unnecessarily.
        """
        snap = self.scene_mgr.current()
        el = snap.by_obj_id(obj_id)
        if el is None or not self.sam3_url:
            return False
        cache_key = (el.obj_id, el.incarnation)
        if not force and self._stereo_cache.get(cache_key) and el.provenance == "stereo_verified":
            return False
        head_rgb = self._raw_cam_rgb("cam_head")
        wrist_rgb = self._raw_cam_rgb(f"cam_{self._active_arm}_wrist")
        ee_pose = self._ee_pose(self._active_arm)
        if head_rgb is None or wrist_rgb is None or ee_pose is None:
            return False
        other_xy = [
            (o.center_xyz[0], o.center_xyz[1])
            for o in snap.elements.values()
            if o.obj_id != obj_id and o.visible and not o.attached
        ]
        refined = stereo_refine_object(
            label=el.label,
            prior_center_xyz=el.center_xyz,
            prior_bbox_px=el.mask_bbox_px,
            head_rgb=head_rgb,
            wrist_rgb=wrist_rgb,
            wrist_ee_pose=ee_pose,
            sam3_url=self.sam3_url,
            mount_poses=self._mount_poses,
            active_arm=self._active_arm,
            prior_bbox_min=el.bbox_min,
            prior_bbox_max=el.bbox_max,
            other_centers_xy=other_xy,
        )
        if refined is None:
            return False
        f = self.ring.newest()
        self.scene_mgr.apply_calibration_update(
            obj_id,
            refined,
            frame_seq=f.seq if f else 1,
            t=self.clock.now(),
            provenance="stereo_verified",
        )
        self._obj_yaw_deg[obj_id] = float(refined.get("grip_yaw_deg", self._obj_yaw_deg.get(obj_id, 0.0)))
        self._stereo_cache[cache_key] = True
        self._stereo_refinements += 1
        return True

    async def _retract_other_arm_if_blocking(self, moving_arm: str, target_xy: Tuple[float, float], cancel_ev: asyncio.Event) -> None:
        other = "right" if moving_arm == "left" else "left"
        if self._arm_held[other]:
            return
        gv = self._grasp_values(other)
        if gv is None:
            return
        if math.hypot(gv["x"] - target_xy[0], gv["y"] - target_xy[1]) > 0.24:
            return
        # Move inactive arm smoothly back toward its home joint configuration
        cur_q = self._arm_joints(other)
        home_q = self._home_joints.get(other)
        if home_q is None:
            return
        traj = resample_joint_polyline([cur_q, home_q], _TRACKED_ARM_STEP_RAD)
        await self._play_joint_path(other, traj, grip_target=None, profile="normal", cancel_ev=cancel_ev)

    # ---------------------------------------------------- physical execution
    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        cmd = admitted.cmd
        v, a = cmd.verb, cmd.args
        if self.is_done():
            return ActionReceipt(
                ok=False,
                status="task_done" if self.is_success() else "budget",
                steps_executed=0,
                finished_t=self.clock.now(),
                detail="episode ended or step budget exhausted",
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=self.is_success(),
            )

        if v in ("reach", "move", "delta", "lift", "yaw"):
            affordance = a.get("affordance")
            profile = str(a.get("profile", "normal"))

            # Determine active arm with strict pregrasp->grasp->close->transport locking
            allow_switch = (v == "reach" and affordance == "pregrasp") or (v == "move" and not self._arm_held[self._active_arm])
            if v == "reach" and affordance == "pregrasp" and not self._arm_held[self._active_arm]:
                self._locked_arm = None  # starting a fresh grasp sequence

            if v == "yaw":
                arm = self._active_arm
                gv = self._grasp_values(arm)
                if gv is None:
                    return ActionReceipt(ok=False, status="fault", fault_code="no_proprio", detail="missing ee_pose")
                target_xyz = (gv["x"], gv["y"], max(TABLE_SURFACE_Z + 0.014, gv["z"]))
                yaw_deg = float(a["deg"])
                self._arm_yaw_deg[arm] = yaw_deg
            else:
                assert admitted.target_xyz is not None
                tx, ty, tz = admitted.target_xyz
                # Adaptive gentle support release height using held object extent & support type
                if v == "reach" and affordance == "support" and self._arm_held[self._active_arm]:
                    sup_el = self.scene_mgr.current().by_obj_id(a["obj_id"]) if a.get("obj_id") is not None else None
                    if sup_el is not None:
                        toks = _label_tokens(sup_el.label)
                        is_rec = bool(toks & _RECEPTACLE_TOKENS)
                        is_hol = _is_rim_grasp_label(sup_el.label)
                        if is_rec and not is_hol:
                            tz = float(sup_el.z_top) + 0.040
                        elif is_hol:
                            tz = float(sup_el.z_top) + 0.032
                        else:
                            held_hz = 0.5 * max(0.015, float(self._held_extent_z))
                            tz = float(sup_el.z_top) + max(0.016, min(0.036, held_hz + 0.008))
                # Safe fingertip table-floor clamp (grasp center >= 0.779m for table=0.765m)
                min_z = TABLE_SURFACE_Z + (0.005 if v in ("delta", "move") else 0.014)
                target_xyz = (float(tx), float(ty), max(min_z, float(tz)))
                arm = self._select_arm_for_target((target_xyz[0], target_xyz[1]), allow_switch=allow_switch)
                # Always retract the OTHER free arm if it is parked near our destination (prevents bimanual collisions
                # on shared stacking targets even when arm == self._active_arm!).
                await self._retract_other_arm_if_blocking(arm, (target_xyz[0], target_xyz[1]), cancel_ev)
                if cancel_ev.is_set() or self.env.end_flag[0]:
                    return ActionReceipt(
                        ok=self.is_success(),
                        status="task_done" if self.is_success() else "preempted",
                        steps_executed=0,
                        finished_t=self.clock.now(),
                        held_ref=self._held_ref,
                        end_proprio=self._last_proprio,
                        task_success=self.is_success(),
                    )
                if arm != self._active_arm:
                    self._active_arm = arm
                    self._push_frame()

                # Orientation policy (preserving orientation during transport/placement per Codex audit!)
                if v == "reach" and affordance in ("pregrasp", "grasp"):
                    if admitted.target_yaw_deg is not None:
                        yaw_deg = panda_radial_yaw_to_x5_yaw(admitted.target_yaw_deg)
                    else:
                        oid = a.get("obj_id")
                        yaw_deg = float(self._obj_yaw_deg.get(oid, 0.0)) if oid is not None else self._arm_yaw_deg[arm]
                    self._arm_yaw_deg[arm] = yaw_deg
                else:
                    # Keep active arm's current yaw during lift, delta, move, preplace, support
                    yaw_deg = self._arm_yaw_deg[arm]

            # Lock arm upon starting pregrasp so stereo rebind can never flip arms before grasp/close
            if v == "reach" and affordance == "pregrasp":
                self._locked_arm = arm

            # Ensure gripper is open during pregrasp/grasp when free
            grip_during_move: Optional[float] = None
            if v == "reach" and affordance in ("pregrasp", "grasp") and not self._arm_held[arm]:
                if self._latched_grip[arm] < 0.9:
                    grip_during_move = 1.0

            # Hybrid IK planning (LM-IK first, CuRobo fallback, Z-backoff on high transit, alt-arm fallback when free)
            path, tp_ach, pnote, err = await self._plan_arm_hybrid_async(
                arm, target_xyz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg
            )
            if (err is not None or path is None) and (
                (v == "reach" and affordance in ("pregrasp", "preplace")) or v == "lift"
            ) and target_xyz[2] > 0.94:
                min_safe_z = 0.88
                if v == "reach" and a.get("obj_id") is not None:
                    ref_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"]))
                    if ref_el is not None:
                        min_safe_z = max(min_safe_z, float(ref_el.z_top) + 0.06)
                elif v == "lift":
                    gv_now = self._grasp_values(arm)
                    if gv_now is not None:
                        min_safe_z = max(0.84, float(gv_now["z"]) + 0.04)
                for dz_back in (0.02, 0.04, 0.06):
                    z_try = target_xyz[2] - dz_back
                    if z_try < min_safe_z:
                        break
                    cand_xyz = (target_xyz[0], target_xyz[1], z_try)
                    p_try, tp_try, note_try, err_try = await self._plan_arm_hybrid_async(
                        arm, cand_xyz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg
                    )
                    if err_try is None and p_try is not None:
                        target_xyz = cand_xyz
                        path, tp_ach, pnote, err = p_try, tp_try, f"{note_try},z_back=-{int(dz_back*100)}cm", None
                        break

            if (err is not None or path is None) and allow_switch and not self._arm_held[arm]:
                alt = "right" if arm == "left" else "left"
                if not self._arm_held[alt]:
                    await self._retract_other_arm_if_blocking(alt, (target_xyz[0], target_xyz[1]), cancel_ev)
                    path_alt, tp_alt, note_alt, err_alt = await self._plan_arm_hybrid_async(
                        alt, target_xyz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg
                    )
                    if err_alt is None and path_alt is not None:
                        arm = alt
                        self._active_arm = arm
                        if v == "reach" and affordance == "pregrasp":
                            self._locked_arm = arm
                        path, tp_ach, pnote, err = path_alt, tp_alt, note_alt, None

            if err is not None or path is None:
                extra_hint = ""
                if self._arm_held[arm]:
                    other = "right" if arm == "left" else "left"
                    if (arm == "right" and target_xyz[0] < -0.10) or (arm == "left" and target_xyz[0] > 0.10):
                        extra_hint = (
                            f"; target x={target_xyz[0]:.2f} is outside {arm} arm reach — place object at center "
                            f"staging (move 0.0 -0.12 0.88 normal -> move 0.0 -0.12 0.80 slow -> open -> lift 0.10) "
                            f"and pick with {other} arm"
                        )
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    fault_code="ik_plan_fail",
                    detail=f"{err} target=({target_xyz[0]:.3f},{target_xyz[1]:.3f},{target_xyz[2]:.3f}){extra_hint}",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )

            steps, t_onset, fault = await self._play_joint_path(
                arm, path, grip_target=grip_during_move, profile=profile, cancel_ev=cancel_ev
            )
            if self.is_success():
                return ActionReceipt(
                    ok=True,
                    status="task_done",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"arm={arm} {pnote}",
                    rebound_drift_m=admitted.rebound_drift_m,
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=True,
                )
            if fault is not None:
                return ActionReceipt(
                    ok=False,
                    status="fault" if fault != "budget" else "budget",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code=fault,
                    detail=f"{fault} on {arm} arm",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )
            if cancel_ev.is_set():
                return ActionReceipt(
                    ok=False,
                    status="preempted",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    fault_code="epoch_preempted",
                    detail="preempted mid-trajectory",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )

            # Arrival check
            flange = self._ee_pose(arm)
            arr_detail = f"arm={arm} {pnote}"
            if flange is not None:
                pos_mm = float(np.linalg.norm(flange[:3] - tp_ach[:3])) * 1000.0
                ang_deg = orientation_error_deg(flange[3:7], tp_ach[3:7])
                arr_detail += f" err={pos_mm:.0f}mm/{ang_deg:.0f}deg"
                if pos_mm > 38.0 or ang_deg > 22.0:
                    return ActionReceipt(
                        ok=False,
                        status="fault",
                        steps_executed=steps,
                        phys_onset_t=t_onset,
                        finished_t=self.clock.now(),
                        fault_code="arrival_error",
                        detail=f"arrival mismatch ({arr_detail})",
                        held_ref=self._held_ref,
                        end_proprio=self._last_proprio,
                        task_success=self.is_success(),
                    )

            # Post-pregrasp 0-step two-view stereo refinement -> feeds StreamRUA JIT 3D re-binding!
            if (
                self.enable_stereo_rebind
                and self.sam3_url
                and v == "reach"
                and affordance == "pregrasp"
                and a.get("obj_id") is not None
            ):
                oid = int(a["obj_id"])
                if self._try_stereo_refine(oid):
                    self._push_frame()
                    arr_detail += " stereo_refined"
                    # Verify refined target remains within active arm's reach; if it crossed over, unlock & replan
                    updated_el = self.scene_mgr.current().by_obj_id(oid)
                    if updated_el is not None:
                        r_cal = float(
                            np.hypot(
                                updated_el.center_xyz[0] - self._arm_base_xy(arm)[0],
                                updated_el.center_xyz[1] - self._arm_base_xy(arm)[1],
                            )
                        )
                        if r_cal > 0.54:
                            self._locked_arm = None
                            return ActionReceipt(
                                ok=False,
                                status="fault",
                                steps_executed=steps,
                                phys_onset_t=t_onset or self.clock.now(),
                                finished_t=self.clock.now(),
                                fault_code="stale_target",
                                detail=f"{arr_detail}; calibrated target r={r_cal:.2f}m exceeds {arm} arm reach",
                                rebound_drift_m=admitted.rebound_drift_m,
                                held_ref=self._held_ref,
                                end_proprio=self._last_proprio,
                                task_success=self.is_success(),
                            )

            return ActionReceipt(
                ok=True,
                status="completed",
                steps_executed=steps,
                phys_onset_t=t_onset or self.clock.now(),
                finished_t=self.clock.now(),
                detail=arr_detail,
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=self.is_success(),
            )

        if v == "press":
            assert admitted.target_xyz is not None
            tx, ty, z_top = admitted.target_xyz
            count = max(1, min(9, int(a.get("count", 1))))
            arm = self._select_arm_for_target((tx, ty), allow_switch=not self._arm_held[self._active_arm])
            if self._arm_held[arm]:
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    fault_code="arm_busy",
                    detail=f"{arm} arm is holding {self._held_ref}; release before pressing",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )
            await self._retract_other_arm_if_blocking(arm, (tx, ty), cancel_ev)
            if cancel_ev.is_set() or self.env.end_flag[0]:
                return ActionReceipt(
                    ok=self.is_success(),
                    status="task_done" if self.is_success() else "preempted",
                    steps_executed=0,
                    finished_t=self.clock.now(),
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )
            if arm != self._active_arm:
                self._active_arm = arm
                self._push_frame()

            other = "right" if arm == "left" else "left"
            steps_total = 0
            t_onset: Optional[float] = None
            yaw_deg = 0.0
            self._arm_yaw_deg[arm] = yaw_deg

            # 1. Close jaws cleanly into a compact poker (NEVER claiming _arm_held or empty_grasp)
            if self._latched_grip[arm] > _CLOSE_CMD_MAX:
                q_arm = self._arm_joints(arm).astype(np.float32)
                q_other = self._arm_joints(other).astype(np.float32)
                n_close = min(6, self.remaining_steps())
                for _ in range(n_close):
                    if cancel_ev.is_set() or self.env.end_flag[0]:
                        break
                    if t_onset is None:
                        t_onset = self.clock.now()
                    await self._step_official_action_async(
                        {
                            f"{arm}_arm_joint_state": q_arm.copy(),
                            f"{other}_arm_joint_state": q_other.copy(),
                            f"{arm}_ee_joint_state": np.asarray([0.0], dtype=np.float32),
                            f"{other}_ee_joint_state": np.asarray([self._latched_grip[other]], dtype=np.float32),
                        }
                    )
                    steps_total += 1
                    await asyncio.sleep(0)
                self._latched_grip[arm] = 0.0
                self._arm_held[arm] = False

            hover_z = float(min(0.95, max(z_top + 0.048, TABLE_SURFACE_Z + 0.085)))
            contact_z = float(max(TABLE_SURFACE_Z + 0.018, z_top - 0.008))
            depress_z = float(max(TABLE_SURFACE_Z + 0.012, z_top - 0.032))
            completed_presses = 0
            press_oid = int(a["obj_id"]) if a.get("obj_id") is not None else None

            for k in range(count):
                if cancel_ev.is_set() or self.env.end_flag[0] or self.is_success() or self.remaining_steps() <= 0:
                    break
                # Hover above button (skip if already aligned above it from previous press)
                gv_now = self._grasp_values(arm)
                need_hover = (
                    gv_now is None
                    or math.hypot(gv_now["x"] - tx, gv_now["y"] - ty) > 0.015
                    or abs(gv_now["z"] - hover_z) > 0.020
                )
                if need_hover:
                    path_h, _, _, err_h = await self._plan_arm_hybrid_async(
                        arm, (tx, ty, hover_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg
                    )
                    if err_h is not None or path_h is None:
                        if completed_presses > 0:
                            self._completed_ops.append(f"pressed {a.get('ref')} {completed_presses}x")
                        return ActionReceipt(
                            ok=False,
                            status="fault",
                            steps_executed=steps_total,
                            phys_onset_t=t_onset,
                            finished_t=self.clock.now(),
                            fault_code="ik_plan_fail",
                            detail=f"press hover failed ({err_h}) after {completed_presses}/{count}",
                            end_proprio=self._last_proprio,
                            task_success=self.is_success(),
                        )
                    s_h, t_h, f_h = await self._play_joint_path(
                        arm, path_h, grip_target=0.0, profile="normal", cancel_ev=cancel_ev
                    )
                    steps_total += s_h
                    t_onset = t_onset or t_h
                    if f_h is not None or self.env.end_flag[0] or cancel_ev.is_set():
                        break
                    # First hover over a monocular-prior button: stereo-refine button top once before descending
                    if k == 0 and self.enable_stereo_rebind and self.sam3_url and press_oid is not None:
                        if self._try_stereo_refine(press_oid):
                            ref_el = self.scene_mgr.current().by_obj_id(press_oid)
                            if ref_el is not None:
                                tx, ty, _ = ref_el.center_xyz
                                z_top = float(ref_el.z_top)
                                hover_z = float(min(0.95, max(z_top + 0.048, TABLE_SURFACE_Z + 0.085)))
                                contact_z = float(max(TABLE_SURFACE_Z + 0.018, z_top - 0.008))
                                depress_z = float(max(TABLE_SURFACE_Z + 0.012, z_top - 0.032))

                # Stage 1: descend to button contact top, then Stage 2: bounded depression
                for stage_z, prof in ((contact_z, "normal"), (depress_z, "slow")):
                    if cancel_ev.is_set() or self.env.end_flag[0] or self.remaining_steps() <= 0:
                        break
                    path_d, _, _, err_d = await self._plan_arm_hybrid_async(
                        arm, (tx, ty, stage_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg, allow_radial_tilt=False
                    )
                    if err_d is not None or path_d is None:
                        path_d, _, _, err_d = await self._plan_arm_hybrid_async(
                            arm, (tx, ty, stage_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg, allow_radial_tilt=True
                        )
                    if err_d is not None or path_d is None:
                        break
                    s_d, t_d, _ = await self._play_joint_path(
                        arm, path_d, grip_target=0.0, profile=prof, cancel_ev=cancel_ev
                    )
                    steps_total += s_d
                    t_onset = t_onset or t_d
                    # Brief 2-step hold at bottom of depression so spring crosses <50% cleanly
                    if stage_z == depress_z and not self.env.end_flag[0] and not cancel_ev.is_set():
                        q_a = self._arm_joints(arm).astype(np.float32)
                        q_o = self._arm_joints(other).astype(np.float32)
                        for _ in range(min(2, self.remaining_steps())):
                            if self.env.end_flag[0] or cancel_ev.is_set():
                                break
                            await self._step_official_action_async(
                                {
                                    f"{arm}_arm_joint_state": q_a.copy(),
                                    f"{other}_arm_joint_state": q_o.copy(),
                                    f"{arm}_ee_joint_state": np.asarray([0.0], dtype=np.float32),
                                    f"{other}_ee_joint_state": np.asarray([self._latched_grip[other]], dtype=np.float32),
                                }
                            )
                            steps_total += 1
                            await asyncio.sleep(0)

                # Stage 3: full retraction so spring button releases above 95%
                if not self.env.end_flag[0] and not cancel_ev.is_set() and self.remaining_steps() > 0:
                    path_u, _, _, err_u = await self._plan_arm_hybrid_async(
                        arm, (tx, ty, hover_z), pitch_deg=0.0, roll_deg=0.0, yaw_deg=yaw_deg
                    )
                    if err_u is None and path_u is not None:
                        s_u, t_u, _ = await self._play_joint_path(
                            arm, path_u, grip_target=0.0, profile="normal", cancel_ev=cancel_ev
                        )
                        steps_total += s_u
                        t_onset = t_onset or t_u
                completed_presses += 1

            self._push_frame()
            if completed_presses > 0:
                self._completed_ops.append(f"pressed {a.get('ref')} {completed_presses}x")
            return ActionReceipt(
                ok=True,
                status="task_done" if self.is_success() else "completed",
                steps_executed=steps_total,
                phys_onset_t=t_onset or self.clock.now(),
                finished_t=self.clock.now(),
                detail=f"{arm} pressed {a.get('ref')} {completed_presses}/{count}x",
                rebound_drift_m=admitted.rebound_drift_m,
                held_ref=self._held_ref,
                end_proprio=self._last_proprio,
                task_success=self.is_success(),
            )

        if v in ("close", "open"):
            arm = self._active_arm
            other = "right" if arm == "left" else "left"
            g_tgt = 0.0 if v == "close" else 1.0
            n_hold = 8 if v == "close" else 6
            n_hold = min(n_hold, self.remaining_steps())
            if n_hold <= 0:
                return ActionReceipt(ok=False, status="budget", steps_executed=0, finished_t=self.clock.now())

            # Guard against trying to grasp a fixed button with `close oX:I`
            if v == "close" and a.get("ref") is not None:
                tgt_el = self.scene_mgr.current().by_obj_id(int(a["obj_id"])) if a.get("obj_id") is not None else None
                if tgt_el is not None and any(tok in _label_tokens(tgt_el.label) for tok in ("button", "switch")):
                    return ActionReceipt(
                        ok=False,
                        status="fault",
                        steps_executed=0,
                        finished_t=self.clock.now(),
                        fault_code="fixed_button",
                        detail=f"cannot grasp fixed {tgt_el.label} ({tgt_el.ref}); use `press {tgt_el.ref} [count]` instead",
                        end_proprio=self._last_proprio,
                        task_success=self.is_success(),
                    )

            q_arm = self._arm_joints(arm).astype(np.float32)
            q_other = self._arm_joints(other).astype(np.float32)
            t_onset = None
            steps = 0
            for _ in range(n_hold):
                if cancel_ev.is_set() or self.env.end_flag[0]:
                    break
                act = {
                    f"{arm}_arm_joint_state": q_arm.copy(),
                    f"{other}_arm_joint_state": q_other.copy(),
                    f"{arm}_ee_joint_state": np.asarray([g_tgt], dtype=np.float32),
                    f"{other}_ee_joint_state": np.asarray([self._latched_grip[other]], dtype=np.float32),
                }
                if t_onset is None:
                    t_onset = self.clock.now()
                await self._step_official_action_async(act)
                steps += 1
                await asyncio.sleep(0)
                if self.env.end_flag[0]:
                    break

            self._latched_grip[arm] = g_tgt
            self._push_frame()
            f_now = self.ring.newest()
            f_seq = f_now.seq if f_now else 0
            gw = self._measured_grip_norm(arm)

            if v == "close":
                # Bare `close` (no target ref): close jaws cleanly (e.g., to push/press) without claiming a grasp
                if a.get("ref") is None:
                    self._arm_held[arm] = False
                    self._held_ref = None
                    self._held_obj_id = None
                    self._locked_arm = None
                    return ActionReceipt(
                        ok=True,
                        status="task_done" if self.is_success() else "completed",
                        steps_executed=steps,
                        phys_onset_t=t_onset,
                        finished_t=self.clock.now(),
                        detail=f"{arm} jaws closed (non-grasp, norm={gw:.3f})",
                        held_ref=None,
                        end_proprio=self._last_proprio,
                        task_success=self.is_success(),
                    )
                # Explicit `close oX:I`: verify grasp via measured jaw width
                if gw <= _EMPTY_GRIP_NORM:
                    self._arm_held[arm] = False
                    self._held_ref = None
                    self._held_obj_id = None
                    self._locked_arm = None
                    return ActionReceipt(
                        ok=False,
                        status="fault",
                        steps_executed=steps,
                        phys_onset_t=t_onset,
                        finished_t=self.clock.now(),
                        fault_code="empty_grasp",
                        detail=f"{arm} jaws closed empty (norm={gw:.4f})",
                        end_proprio=self._last_proprio,
                        task_success=self.is_success(),
                    )
                self._arm_held[arm] = True
                self._held_ref = a.get("ref") or "held_obj"
                self._held_obj_id = a.get("obj_id")
                held_el = self.scene_mgr.current().by_obj_id(self._held_obj_id) if self._held_obj_id is not None else None
                gv_close = self._grasp_values(arm)
                if held_el is not None and gv_close is not None:
                    self._held_grasp_offset_xy = (
                        round(float(gv_close["x"]) - float(held_el.center_xyz[0]), 4),
                        round(float(gv_close["y"]) - float(held_el.center_xyz[1]), 4),
                    )
                    self._held_extent_z = max(0.015, float(held_el.z_top - held_el.z_min))
                    self._stereo_cache.pop((held_el.obj_id, held_el.incarnation), None)
                else:
                    self._held_grasp_offset_xy = (0.0, 0.0)
                    self._held_extent_z = 0.04
                self.scene_mgr.set_attached(self._held_obj_id, frame_seq=f_seq, t=self.clock.now())
                return ActionReceipt(
                    ok=True,
                    status="task_done" if self.is_success() else "completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"{arm} grasped (norm={gw:.3f})",
                    held_ref=self._held_ref,
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )
            else:
                released_oid = self._held_obj_id
                released_el = self.scene_mgr.current().by_obj_id(released_oid) if released_oid is not None else None
                held_off_xy = self._held_grasp_offset_xy
                sup_ref_oid = a.get("obj_id")
                sup_el = (
                    self.scene_mgr.current().by_obj_id(int(sup_ref_oid))
                    if (sup_ref_oid is not None and int(sup_ref_oid) != released_oid)
                    else None
                )
                self._arm_held[arm] = False
                self._held_ref = None
                self._held_obj_id = None
                self._held_grasp_offset_xy = (0.0, 0.0)
                self._held_extent_z = 0.04
                self._locked_arm = None
                self.scene_mgr.set_attached(None, frame_seq=f_seq, t=self.clock.now())
                # Provisional settled pose estimate anchored to actual support surface (never mid-air release Z!)
                if released_el is not None and released_oid is not None:
                    self._stereo_cache.pop((released_el.obj_id, released_el.incarnation), None)
                    gv = self._grasp_values(arm)
                    if gv is not None:
                        rx = float(gv["x"]) - float(held_off_xy[0])
                        ry = float(gv["y"]) - float(held_off_xy[1])
                        half_x = max(0.015, 0.5 * (released_el.bbox_max[0] - released_el.bbox_min[0]))
                        half_y = max(0.015, 0.5 * (released_el.bbox_max[1] - released_el.bbox_min[1]))
                        half_z = max(0.010, 0.5 * (released_el.bbox_max[2] - released_el.bbox_min[2]))
                        if sup_el is not None and math.hypot(rx - sup_el.center_xyz[0], ry - sup_el.center_xyz[1]) <= 0.14:
                            sup_toks = _label_tokens(sup_el.label)
                            if bool(sup_toks & _RECEPTACLE_TOKENS) and not _is_rim_grasp_label(sup_el.label):
                                settled_bot = float(sup_el.z_min)
                            elif _is_rim_grasp_label(sup_el.label):
                                # Nesting inside hollow bowl/cup: bottom settles ~2cm above lower bowl bottom
                                settled_bot = float(sup_el.z_min) + 0.020
                            else:
                                settled_bot = float(sup_el.z_top)
                        else:
                            settled_bot = TABLE_SURFACE_Z
                        rz = settled_bot + half_z
                        z_top_new = settled_bot + 2.0 * half_z
                        uv = world_to_pixel(HEAD_CAM, (rx, ry, rz), check_bounds=True)
                        new_bbox_px = (
                            (max(0, int(uv[0]) - 16), max(0, int(uv[1]) - 16), min(IMG_W - 1, int(uv[0]) + 16), min(IMG_H - 1, int(uv[1]) + 16))
                            if uv is not None
                            else released_el.mask_bbox_px
                        )
                        moved_d = math.sqrt(
                            (rx - released_el.center_xyz[0]) ** 2
                            + (ry - released_el.center_xyz[1]) ** 2
                            + (rz - released_el.center_xyz[2]) ** 2
                        )
                        new_inc = released_el.incarnation + (1 if moved_d > self.scene_mgr.incarnation_shift_m else 0)
                        new_el = SceneElement(
                            obj_id=released_el.obj_id,
                            incarnation=new_inc,
                            label=released_el.label,
                            center_xyz=(round(rx, 4), round(ry, 4), round(rz, 4)),
                            rim_xyz=(round(rx, 4), round(ry, 4), round(rz, 4)),
                            bbox_min=(round(rx - half_x, 4), round(ry - half_y, 4), round(settled_bot, 4)),
                            bbox_max=(round(rx + half_x, 4), round(ry + half_y, 4), round(z_top_new, 4)),
                            score=released_el.score,
                            measured_t=self.clock.now(),
                            snapshot_seq=f_seq,
                            affordances=released_el.affordances,
                            attached=False,
                            visible=True,
                            mask_bbox_px=new_bbox_px,
                            provenance="provisional_release",
                        )
                        self.scene_mgr.update_element_in_place(
                            released_oid, new_el, frame_seq=f_seq, t=self.clock.now()
                        )
                        if sup_el is not None:
                            self._completed_ops.append(f"placed {released_el.ref}({released_el.label}) onto {sup_el.ref}({sup_el.label})")
                        else:
                            self._completed_ops.append(f"placed {released_el.ref}({released_el.label}) at ({rx:.2f},{ry:.2f})")
                return ActionReceipt(
                    ok=True,
                    status="task_done" if self.is_success() else "completed",
                    steps_executed=steps,
                    phys_onset_t=t_onset,
                    finished_t=self.clock.now(),
                    detail=f"{arm} opened (norm={gw:.3f})",
                    held_ref=None,
                    end_proprio=self._last_proprio,
                    task_success=self.is_success(),
                )

        return ActionReceipt(ok=False, status="error", detail=f"unsupported verb {v!r}")

    # ---------------------------------------------- homing & official finalize
    async def return_arms_home(self, *, safe_empty_only: bool = False) -> int:
        """Smoothly return both arms to recorded t=0 home joints.

        When ``safe_empty_only=True``, homing is strictly permitted only when public
        instructions allow it AND both grippers are currently empty: low arms are lifted
        vertically *first* before any homing motion, and held objects are never released.
        """
        if self.is_success() or self.env.end_flag[0]:
            return 0
        if safe_empty_only:
            if not self.allow_safe_home_on_empty_done or self.has_held_object():
                return 0
        elif not self.requires_home:
            return 0
        steps_total = 0
        dummy_cancel = asyncio.Event()

        # 1. Explicit requires_home: open both grippers first so nothing is dragged.
        #    For safe_empty_only, both arms are already confirmed empty; lift FIRST before homing.
        if not safe_empty_only:
            q_l = self._arm_joints("left").astype(np.float32)
            q_r = self._arm_joints("right").astype(np.float32)
            for _ in range(min(6, max(0, self.step_lim - self._sim_step()))):
                if self.env.end_flag[0]:
                    break
                await self._step_official_action_async(
                    {
                        "left_arm_joint_state": q_l.copy(),
                        "right_arm_joint_state": q_r.copy(),
                        "left_ee_joint_state": np.asarray([1.0], dtype=np.float32),
                        "right_ee_joint_state": np.asarray([1.0], dtype=np.float32),
                    }
                )
                steps_total += 1
                await asyncio.sleep(0)
            self._latched_grip["left"] = 1.0
            self._latched_grip["right"] = 1.0

        # 2. Lift any low arm vertically to avoid clipping stacked towers/bowls
        for arm in ("left", "right"):
            if self.env.end_flag[0]:
                break
            gv = self._grasp_values(arm)
            if gv is not None and gv["z"] < 0.90:
                path, _, _, err = await self._plan_arm_hybrid_async(
                    arm, (gv["x"], gv["y"], min(0.95, gv["z"] + 0.08)), pitch_deg=0.0, roll_deg=0.0, yaw_deg=self._arm_yaw_deg[arm]
                )
                if err is None and path is not None:
                    grip_lift = float(self._latched_grip.get(arm, 1.0)) if safe_empty_only else 1.0
                    s, _, _ = await self._play_joint_path(
                        arm, path, grip_target=grip_lift, profile="normal", cancel_ev=dummy_cancel, allow_reserve=True
                    )
                    steps_total += s

        if safe_empty_only:
            self._latched_grip["left"] = 1.0
            self._latched_grip["right"] = 1.0

        # 3. Synchronously interpolate both arms back to recorded t=0 home joints
        if not self.env.end_flag[0]:
            cur_l, cur_r = self._arm_joints("left"), self._arm_joints("right")
            home_l = self._home_joints.get("left", cur_l)
            home_r = self._home_joints.get("right", cur_r)
            max_rad = max(float(np.max(np.abs(home_l - cur_l))), float(np.max(np.abs(home_r - cur_r))))
            n_home = min(max(1, int(math.ceil(max_rad / _TRACKED_ARM_STEP_RAD))), max(0, self.step_lim - self._sim_step()))
            if n_home > 0:
                path_l = resample_path_fixed_steps(np.vstack([cur_l, home_l]), n_home)
                path_r = resample_path_fixed_steps(np.vstack([cur_r, home_r]), n_home)
                for i in range(n_home):
                    if self.env.end_flag[0]:
                        break
                    await self._step_official_action_async(
                        {
                            "left_arm_joint_state": path_l[i].astype(np.float32),
                            "right_arm_joint_state": path_r[i].astype(np.float32),
                            "left_ee_joint_state": np.asarray([1.0], dtype=np.float32),
                            "right_ee_joint_state": np.asarray([1.0], dtype=np.float32),
                        }
                    )
                    steps_total += 1
                    await asyncio.sleep(0)
        self._push_frame()
        return steps_total

    def finalize_official_score(self) -> Tuple[bool, float]:
        """Run official RoboDojo terminal reward & process-score evaluation (mirrors eval_env.run_eval)."""
        if self._official_finalized:
            return self._official_success, self._official_score
        if not self.env.end_flag[0]:
            final_rewards = self.env.reward_manager.get_reward(final_check=True, env_idx_list=[0])
            self.env.end_flag[0] = True
            self.env.success[0] = bool(final_rewards[0] > 1.0 - 1e-3)
        success = bool(self.env.success[0])
        score = 100.0 if success else 0.0
        if not success and hasattr(self.env.reward_manager, "get_score"):
            try:
                proc = self.env.reward_manager.get_score(reward_lst=[0.0])
                if proc is not None and len(proc) > 0:
                    score = float(proc[0])
            except Exception:
                pass
        self._official_success = success
        self._official_score = round(score, 2)
        self._official_finalized = True
        return self._official_success, self._official_score

    def close(self) -> None:
        try:
            if hasattr(self.env, "_abort_video_writers"):
                self.env._abort_video_writers()
        except Exception:
            pass
