"""Poisoned-Oracle Zero-Privilege Runtime Verification Tests.

Replaces simulator ground-truth object/body/geom/site state containers with
runtime traps that immediately raise `PermissionError` if accessed by any
StreamRUA perception, admission, safety-gating, or scene-table routine.
"""

from __future__ import annotations

import numpy as np
import pytest

from streamrua.commands import parse_line
from streamrua.perception.scene_table import SceneTableManager, backproject_mask_robosuite
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate, SafetyVerdict
from streamrua.types import ProprioState


class _PoisonedDict(dict):
    """Dictionary trap raising PermissionError on any lookup or iteration."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._trap_name = name

    def _boom(self, *args, **kwargs):
        raise PermissionError(f"Privileged simulator oracle accessed: {self._trap_name}")

    __getitem__ = _boom
    get = _boom
    items = _boom
    keys = _boom
    values = _boom
    __iter__ = _boom
    __contains__ = _boom


class _PoisonedArray:
    """Array trap raising PermissionError on any indexing or conversion."""

    def __init__(self, name: str) -> None:
        self._trap_name = name

    def __getitem__(self, item):
        raise PermissionError(f"Privileged simulator state array accessed: {self._trap_name}")

    def __array__(self, *args, **kwargs):
        raise PermissionError(f"Privileged simulator state array converted: {self._trap_name}")


class _PoisonedSimData:
    """Mock MuJoCo sim.data with poisoned object/body/geom/site pose arrays."""

    def __init__(self) -> None:
        self.body_xpos = _PoisonedArray("sim.data.body_xpos")
        self.body_xmat = _PoisonedArray("sim.data.body_xmat")
        self.body_xquat = _PoisonedArray("sim.data.body_xquat")
        self.geom_xpos = _PoisonedArray("sim.data.geom_xpos")
        self.site_xpos = _PoisonedArray("sim.data.site_xpos")
        self.qpos = _PoisonedArray("sim.data.qpos")


class _PoisonedSimModel:
    """Mock MuJoCo sim.model allowing only camera calibration, poisoning body/geom/site lookups."""

    def camera_name2id(self, name: str) -> int:
        return 0

    def body_name2id(self, name: str) -> int:
        raise PermissionError(f"Privileged body lookup: {name}")

    def geom_name2id(self, name: str) -> int:
        raise PermissionError(f"Privileged geom lookup: {name}")

    def site_name2id(self, name: str) -> int:
        raise PermissionError(f"Privileged site lookup: {name}")


class _PoisonedSim:
    def __init__(self) -> None:
        self.data = _PoisonedSimData()
        self.model = _PoisonedSimModel()


class _PoisonedEnv:
    """Mock env with poisoned LIBERO/RoboSuite ground-truth object state dicts."""

    def __init__(self) -> None:
        self.sim = _PoisonedSim()
        self.objects_dict = _PoisonedDict("env.objects_dict")
        self.fixtures_dict = _PoisonedDict("env.fixtures_dict")
        self.object_states_dict = _PoisonedDict("env.object_states_dict")
        self.obj_body_id = _PoisonedDict("env.obj_body_id")


def test_poisoned_oracle_backprojection_and_scene_table():
    """RGB-D backprojection + SceneTableManager must never touch any poisoned sim state."""
    env = _PoisonedEnv()

    # Verify traps are actually armed
    with pytest.raises(PermissionError):
        _ = env.sim.data.body_xpos[0]
    with pytest.raises(PermissionError):
        _ = env.objects_dict["akita_black_bowl_1"]

    # Construct synthetic calibrated overhead RGB-D frame + SAM3 binary mask
    h, w = 64, 64
    depth = np.full((h, w), 1.0, dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    mask[24:40, 24:40] = True
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera looking straight down from z=1.9m
    T_wc = np.array(
        [
            [1.0, 0.0, 0.0, 0.05],
            [0.0, -1.0, 0.0, 0.10],
            [0.0, 0.0, -1.0, 1.90],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    out = backproject_mask_robosuite(
        env.sim,
        "agentview",
        depth,
        mask,
        real_depth=depth,
        K=K,
        T_world_cam=T_wc,
    )
    assert out is not None
    center, bmin, bmax, rim, bbox_px = out
    assert 0.0 <= center[0] <= 0.12
    assert 0.85 <= center[2] <= 0.95

    # Feed into SceneTableManager + EvidenceAdmission + SafetyGate with encoder-only proprio
    mgr = SceneTableManager(incarnation_shift_m=0.06)
    snap, shifts = mgr.update_detections(
        [
            {
                "label": "black bowl",
                "center_xyz": center,
                "rim_xyz": rim,
                "bbox_min": bmin,
                "bbox_max": bmax,
                "score": 0.94,
                "mask_bbox_px": bbox_px,
            }
        ],
        frame_seq=1,
        t=0.5,
    )
    assert "o1:1" in snap.elements and shifts == []

    # Simulate continuous 2.5 cm drift -> silent JIT re-bind without touching poisoned sim state
    drifted_center = (center[0] + 0.025, center[1], center[2])
    snap_drift, shifts_drift = mgr.update_detections(
        [
            {
                "label": "black bowl",
                "center_xyz": drifted_center,
                "rim_xyz": (rim[0] + 0.025, rim[1], rim[2]),
                "bbox_min": (bmin[0] + 0.025, bmin[1], bmin[2]),
                "bbox_max": (bmax[0] + 0.025, bmax[1], bmax[2]),
                "score": 0.95,
                "mask_bbox_px": bbox_px,
            }
        ],
        frame_seq=2,
        t=0.7,
    )
    assert "o1:1" in snap_drift.elements
    assert len(shifts_drift) == 1 and shifts_drift[0][0] == "o1:1"
    assert shifts_drift[0][1] == pytest.approx(0.025, abs=1e-4)

    proprio = ProprioState(
        t=0.7,
        sim_step=2,
        eef_pos=(0.05, 0.10, 1.05),
        eef_quat=(0.0, 1.0, 0.0, 0.0),
        gripper_width=0.08,
        gripper_cmd=-1.0,
    )
    adm = EvidenceAdmission()
    gate = SafetyGate(decider=None, enable_release_guard=True, enable_vlm_risk=False)

    cmd = parse_line("reach o1:1 grasp normal")
    admitted = adm.admit(cmd, plan_snapshot=snap, live_snapshot=snap_drift, live_proprio=proprio, now_t=0.75)
    assert admitted.ok and admitted.target_xyz is not None
    assert admitted.rebound_drift_m == pytest.approx(0.025, abs=1e-4)

    prelim = SafetyVerdict("allow", "fast", fast=True)
    verdict = gate.finalize_jit(
        cmd,
        prelim,
        target_xyz=admitted.target_xyz,
        live_proprio=proprio,
        live_scene=snap_drift,
        held_ref=None,
    )
    assert verdict.action == "allow"

    # Also verify irreversible mid-air `open` guard operates purely on RGB-D scene + encoder proprio
    holding_high = ProprioState(
        t=0.8,
        sim_step=3,
        eef_pos=(0.07, 0.10, 1.15),  # 25 cm above o1:1 surface
        eef_quat=(0.0, 1.0, 0.0, 0.0),
        gripper_width=0.04,
        gripper_cmd=1.0,
    )
    open_cmd = parse_line("open o1:1")
    open_verdict = gate.finalize_jit(
        open_cmd,
        prelim,
        target_xyz=None,
        live_proprio=holding_high,
        live_scene=snap_drift,
        held_ref="o2:1",
    )
    assert open_verdict.action == "deny" and open_verdict.recovery == "hold_grasp"


def test_source_tree_zero_privileged_object_pose_queries():
    """Static zero-oracle regression guard across all perception & runtime modules."""
    from pathlib import Path

    src_root = Path(__file__).resolve().parents[1] / "src" / "streamrua"
    forbidden = (
        "body_xpos",
        "geom_xpos",
        "site_xpos",
        "objects_dict",
        "fixtures_dict",
        "object_states_dict",
        "rigid_objects",
        "root_pos_w",
        "root_state_w",
    )
    hits: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            code_part = line.split("#", 1)[0]
            for tok in forbidden:
                if tok in code_part:
                    hits.append(f"{py_file.relative_to(src_root)}:{lineno}: {tok}")
    assert hits == [], f"Forbidden privileged simulator state references found: {hits}"
