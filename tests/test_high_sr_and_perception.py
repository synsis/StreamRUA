"""Regression tests for high-SR grasp geometry, workspace-filtered perception, lifecycle, and prompt contracts."""

from __future__ import annotations

import base64
import sys
import types
import zlib
from unittest.mock import patch

import numpy as np

from streamrua.commands import parse_line
from streamrua.perception.scene_table import (
    SceneTableManager,
    _backoff_phrases,
    extract_noun_phrases,
)
from streamrua.runtime.evidence import EvidenceAdmission, resolve_affordance_pose
from streamrua.runtime.prompt import build_system_prompt
from streamrua.types import SceneElement, SceneSnapshot


def _el(
    label: str,
    *,
    obj_id: int = 1,
    center: tuple[float, float, float] = (0.0, 0.0, 0.95),
    rim: tuple[float, float, float] = (0.06, 0.0, 0.95),
    z_min: float = 0.90,
    z_top: float = 1.00,
    visible: bool = True,
) -> SceneElement:
    return SceneElement(
        obj_id=obj_id,
        incarnation=1,
        label=label,
        center_xyz=center,
        rim_xyz=rim,
        bbox_min=(center[0] - 0.04, center[1] - 0.04, z_min),
        bbox_max=(center[0] + 0.04, center[1] + 0.04, z_top),
        score=0.9,
        measured_t=1.0,
        snapshot_seq=1,
        visible=visible,
        mask_bbox_px=(10, 10, 40, 40),
    )


def test_tall_bottle_plate_mug_and_continuity() -> None:
    # 1. Tall wine bottle: clamped at z_top - 0.028 (within Panda finger-to-palm clearance)
    wine = _el("wine bottle", center=(-0.18, -0.06, 0.966), z_min=0.909, z_top=1.049)
    xyz, yaw = resolve_affordance_pose(wine, "grasp")
    assert yaw is None
    assert abs(xyz[2] - (1.049 - 0.028)) < 1e-4

    # 2. Flat-rimmed plate: radial rim grasp at z_top - 0.010
    plate = _el("plate", center=(0.036, -0.027, 0.910), rim=(0.098, 0.004, 0.918), z_min=0.908, z_top=0.918)
    xyz_p, yaw_p = resolve_affordance_pose(plate, "grasp")
    assert yaw_p is not None
    assert xyz_p[:2] == (0.098, 0.004)
    assert abs(xyz_p[2] - (0.918 - 0.010)) < 1e-4

    # 3. Tall hollow red mug: clamped at z_top - 0.034
    mug = _el("red mug", center=(-0.219, -0.008, 0.533), rim=(-0.208, 0.048, 0.572), z_min=0.452, z_top=0.572)
    xyz_m, yaw_m = resolve_affordance_pose(mug, "grasp")
    assert yaw_m is not None
    assert abs(xyz_m[2] - (0.572 - 0.034)) < 1e-4

    # 4. Whole-token classification: cupboard/cupcake/moka pot are NOT rim-grasped
    for solid_label in ("cupboard", "cupcake", "moka pot", "coffee pot"):
        el = _el(solid_label, center=(0.0, 0.0, 0.96), rim=(0.05, 0.0, 1.00), z_min=0.90, z_top=1.02)
        xyz_s, yaw_s = resolve_affordance_pose(el, "grasp")
        assert yaw_s is None, f"{solid_label} should not use rim grasp"
        assert xyz_s[:2] == (0.0, 0.0)

    # 5. Continuity check across dz sweep (no discontinuous step jumps > 1mm per 1mm dz)
    prev_h = None
    prev_s = None
    for mm in range(5, 160):
        dz = mm / 1000.0
        h_z = resolve_affordance_pose(_el("bowl", z_min=0.9, z_top=0.9 + dz), "grasp")[0][2]
        s_z = resolve_affordance_pose(_el("bottle", z_min=0.9, z_top=0.9 + dz), "grasp")[0][2]
        if prev_h is not None:
            assert abs((h_z - (0.9 + dz)) - prev_h) <= 0.0012
            assert abs((s_z - (0.9 + dz)) - prev_s) <= 0.0012
        prev_h = h_z - (0.9 + dz)
        prev_s = s_z - (0.9 + dz)


def test_receptacle_support_heights_within_gate_margin() -> None:
    for rec in ("basket", "caddy", "back compartment"):
        z = resolve_affordance_pose(_el(rec, z_min=0.90, z_top=1.00), "support")[0][2]
        assert abs(z - 1.025) < 1e-4
    for flat in ("plate", "stove", "bottom drawer"):
        z = resolve_affordance_pose(_el(flat, z_min=0.90, z_top=1.00), "support")[0][2]
        assert abs(z - 1.045) < 1e-4


def test_retire_object_and_invisible_rejection() -> None:
    mgr = SceneTableManager()
    snap1, _ = mgr.update_detections(
        [{"label": "box", "score": 0.9, "center_xyz": (0.1, 0.1, 0.92), "mask_bbox_px": (5, 5, 20, 20)}],
        frame_seq=1,
        t=1.0,
    )
    assert "o1:1" in snap1.elements
    assert len(mgr.rois()) == 1

    snap2 = mgr.retire_object(1, frame_seq=2, t=2.0)
    assert "o1:1" not in snap2.elements
    assert mgr.rois() == []

    adm = EvidenceAdmission()
    cmd = parse_line("reach o1:1 grasp slow")
    res = adm.admit(cmd, plan_snapshot=snap1, live_snapshot=snap2, live_proprio=None, now_t=2.1)
    assert not res.ok and res.invalidate_epoch

    # Also verify invisible element in snapshot is explicitly rejected
    inv_el = _el("box", visible=False)
    inv_snap = SceneSnapshot(snapshot_id=3, frame_seq=3, t=3.0, elements={inv_el.ref: inv_el})
    res_inv = adm.admit(cmd, plan_snapshot=snap1, live_snapshot=inv_snap, live_proprio=None, now_t=3.1)
    assert not res_inv.ok and res_inv.invalidate_epoch


def test_extract_noun_phrases_and_backoff_ordering() -> None:
    assert extract_noun_phrases("put both moka pots on the stove") == ["moka pot", "stove"]
    assert extract_noun_phrases("put both the moka pots on the stove") == ["moka pot", "stove"]
    assert extract_noun_phrases("put both the alphabet soup and the butter in the basket") == [
        "alphabet soup",
        "butter",
        "basket",
    ]
    assert extract_noun_phrases("pick up both red mugs") == ["red mug"]

    assert _backoff_phrases("tomato sauce") == ["tomato sauce", "tomato sauce can", "can"]
    assert _backoff_phrases("salad dressing") == ["salad dressing", "salad dressing bottle", "bottle"]
    assert _backoff_phrases("ketchup") == ["ketchup", "ketchup bottle", "bottle"]
    assert _backoff_phrases("moka pot") == ["moka pot", "coffee pot", "pot"]
    assert _backoff_phrases("chocolate pudding") == ["chocolate pudding", "chocolate pudding box", "box", "carton"]


def test_scan_workspace_filter_before_confidence_and_snr_peak() -> None:
    # Provide a minimal fake robosuite.utils.camera_utils module for unit test isolation
    fake_cu = types.ModuleType("robosuite.utils.camera_utils")
    fake_cu.get_real_depth_map = lambda sim, d: d.astype(np.float32)
    fake_cu.get_camera_intrinsic_matrix = lambda sim, cam, h, w: np.array(
        [[100.0, 0.0, w / 2.0], [0.0, 100.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    fake_cu.get_camera_extrinsic_matrix = lambda sim, cam: np.eye(4, dtype=np.float64)

    class _DummySim:
        def render(self, width, height, camera_name, depth=True):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            dep = np.ones((height, width), dtype=np.float32)
            return rgb, dep

    mask_bytes = base64.b64encode(zlib.compress(np.ones((16, 16), dtype=np.uint8).tobytes())).decode("ascii")

    # 5 out-of-workspace background stoves (score 0.75) + 1 valid tabletop stove (score 0.34)
    stove_preds = [{"score": 0.75, "mask_base64": mask_bytes, "shape": [16, 16]} for _ in range(5)] + [
        {"score": 0.34, "mask_base64": mask_bytes, "shape": [16, 16]}
    ]
    bp_seq = iter(
        [((-1.52, 0.0, 0.91), (-1.6, -0.1, 0.90), (-1.4, 0.1, 0.93), (-1.5, 0.0, 0.93), (0, 0, 5, 5))] * 5
        + [((0.20, 0.03, 0.92), (0.12, -0.05, 0.91), (0.28, 0.11, 0.93), (0.25, 0.03, 0.93), (4, 4, 12, 12))]
    )

    mgr = SceneTableManager()
    with (
        patch.dict(sys.modules, {"robosuite": types.ModuleType("robosuite"), "robosuite.utils": types.ModuleType("robosuite.utils"), "robosuite.utils.camera_utils": fake_cu}),
        patch("streamrua.perception.scene_table.query_sam3_http", return_value=stove_preds),
        patch("streamrua.perception.scene_table.backproject_mask_robosuite", side_effect=lambda *a, **kw: next(bp_seq)),
    ):
        snap, _ = mgr.scan_robosuite_sam3(sim=_DummySim(), sam3_url="http://mock", prompts=["stove"], frame_seq=1, t=1.0, img_size=16)
    assert len(snap.elements) == 1
    el = next(iter(snap.elements.values()))
    assert el.center_xyz == (0.20, 0.03, 0.92)

    # Isolated high-SNR peak (0.26 vs 0.05 noise) survives, whereas noisy (0.26 vs 0.24) is rejected
    snr_preds = [
        {"score": 0.26, "mask_base64": mask_bytes, "shape": [16, 16]},
        {"score": 0.05, "mask_base64": mask_bytes, "shape": [16, 16]},
    ]
    bp_snr = iter(
        [
            ((-0.21, 0.02, 0.46), (-0.25, -0.02, 0.44), (-0.17, 0.06, 0.47), (-0.19, 0.02, 0.47), (2, 2, 10, 10)),
            ((0.15, 0.15, 0.46), (0.11, 0.11, 0.44), (0.19, 0.19, 0.47), (0.18, 0.15, 0.47), (8, 8, 14, 14)),
        ]
    )
    mgr2 = SceneTableManager()
    with (
        patch.dict(sys.modules, {"robosuite": types.ModuleType("robosuite"), "robosuite.utils": types.ModuleType("robosuite.utils"), "robosuite.utils.camera_utils": fake_cu}),
        patch("streamrua.perception.scene_table.query_sam3_http", return_value=snr_preds),
        patch("streamrua.perception.scene_table.backproject_mask_robosuite", side_effect=lambda *a, **kw: next(bp_snr)),
    ):
        snap2, _ = mgr2.scan_robosuite_sam3(sim=_DummySim(), sam3_url="http://mock", prompts=["box"], frame_seq=1, t=1.0, img_size=16)
    assert len(snap2.elements) == 1

    noisy_preds = [
        {"score": 0.26, "mask_base64": mask_bytes, "shape": [16, 16]},
        {"score": 0.24, "mask_base64": mask_bytes, "shape": [16, 16]},
    ]
    noisy_bps = [
        ((-0.21, 0.02, 0.46), (-0.25, -0.02, 0.44), (-0.17, 0.06, 0.47), (-0.19, 0.02, 0.47), (2, 2, 10, 10)),
        ((0.15, 0.15, 0.46), (0.11, 0.11, 0.44), (0.19, 0.19, 0.47), (0.18, 0.15, 0.47), (8, 8, 14, 14)),
    ]
    idx = {"i": 0}
    def _next_noisy(*a, **kw):
        v = noisy_bps[idx["i"] % len(noisy_bps)]
        idx["i"] += 1
        return v

    mgr3 = SceneTableManager()
    with (
        patch.dict(sys.modules, {"robosuite": types.ModuleType("robosuite"), "robosuite.utils": types.ModuleType("robosuite.utils"), "robosuite.utils.camera_utils": fake_cu}),
        patch("streamrua.perception.scene_table.query_sam3_http", return_value=noisy_preds),
        patch("streamrua.perception.scene_table.backproject_mask_robosuite", side_effect=_next_noisy),
    ):
        snap3, _ = mgr3.scan_robosuite_sam3(sim=_DummySim(), sam3_url="http://mock", prompts=["box"], frame_seq=1, t=1.0, img_size=16)
    assert len(snap3.elements) == 0


def test_prompt_variants_preserve_release_hint_ablation() -> None:
    p_on = build_system_prompt(enable_skill_lane=True, has_sam3=True, release_prompt_hint=True)
    p_off = build_system_prompt(enable_skill_lane=True, has_sam3=True, release_prompt_hint=False)
    assert "NEVER `open` directly after `preplace`" in p_on
    assert "NEVER `open` directly after `preplace`" not in p_off
    assert "calibrated agentview table frame" in p_on
    assert "calibrated agentview table frame" in p_off


def test_support_patch_isolated_from_physical_object_association():
    """Physical objects placed onto an rgbd_support_patch must never merge into the patch."""
    mgr = SceneTableManager(incarnation_shift_m=0.06)
    snap1, _ = mgr.update_detections(
        [
            {
                "label": "clear table spot",
                "center_xyz": (0.10, 0.14, 0.805),
                "rim_xyz": (0.10, 0.14, 0.805),
                "bbox_min": (0.065, 0.105, 0.800),
                "bbox_max": (0.135, 0.175, 0.805),
                "score": 0.99,
                "provenance": "rgbd_support_patch",
                "affordances": ("preplace", "support"),
            }
        ],
        frame_seq=1,
        t=1.0,
    )
    patch = snap1.get("o1:1")
    assert patch is not None
    assert patch.provenance == "rgbd_support_patch"
    assert patch.affordances == ("preplace", "support")

    # Now a physical green cube lands right on top of the clear table spot
    snap2, _ = mgr.update_detections(
        [
            {
                "label": "green cube",
                "center_xyz": (0.102, 0.138, 0.822),
                "rim_xyz": (0.102, 0.138, 0.835),
                "bbox_min": (0.08, 0.12, 0.805),
                "bbox_max": (0.12, 0.16, 0.835),
                "score": 0.95,
                "provenance": "measured",
            }
        ],
        frame_seq=2,
        t=2.0,
    )
    cube = snap2.get("o2:1")
    assert cube is not None
    assert cube.label == "green cube"
    assert cube.provenance == "measured"
    assert "grasp" in cube.affordances
    # Support patch remains distinct until explicitly retired
    assert snap2.get("o1:1") is not None
    assert snap2.get("o1:1").provenance == "rgbd_support_patch"


def test_robosuite_admission_rejects_grasp_on_support_patch():
    """RoboSuiteEvidenceAdmission must reject pregrasp/grasp/close targeting a support patch."""
    from streamrua.commands import parse_line
    from streamrua.envs.robosuite_rt import RoboSuiteEvidenceAdmission

    class _DummyExec:
        def resolve_target_pose(self, el, affordance, *, default_xyz, default_yaw):
            return default_xyz, default_yaw

    mgr = SceneTableManager()
    snap, _ = mgr.update_detections(
        [
            {
                "label": "clear table spot",
                "center_xyz": (0.10, 0.14, 0.805),
                "rim_xyz": (0.10, 0.14, 0.805),
                "bbox_min": (0.065, 0.105, 0.800),
                "bbox_max": (0.135, 0.175, 0.805),
                "score": 0.99,
                "provenance": "rgbd_support_patch",
                "affordances": ("preplace", "support"),
            }
        ],
        frame_seq=1,
        t=1.0,
    )
    adm = RoboSuiteEvidenceAdmission(executor=_DummyExec())  # type: ignore[arg-type]
    # preplace/support must be admitted
    ok_pre = adm.admit(parse_line("reach o1:1 preplace normal"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=1.2)
    assert ok_pre.ok
    # pregrasp/grasp/close must be rejected
    bad_pre = adm.admit(parse_line("reach o1:1 pregrasp normal"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=1.2)
    assert not bad_pre.ok and "support patch" in bad_pre.reason
    bad_gr = adm.admit(parse_line("reach o1:1 grasp slow"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=1.2)
    assert not bad_gr.ok
    bad_cl = adm.admit(parse_line("close o1:1 firm"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=1.2)
    assert not bad_cl.ok


def test_retire_object_invalidates_stale_released_reference():
    """Retiring an object on open immediately invalidates stale commands referencing it."""
    from streamrua.commands import parse_line
    from streamrua.runtime.evidence import EvidenceAdmission

    mgr = SceneTableManager()
    snap1, _ = mgr.update_detections(
        [{"label": "green cube", "center_xyz": (0.08, 0.01, 0.88), "score": 0.9}],
        frame_seq=1,
        t=1.0,
    )
    snap2 = mgr.retire_object(1, frame_seq=2, t=2.0)
    assert snap2.get("o1:1") is None
    adm = EvidenceAdmission()
    res = adm.admit(parse_line("reach o1:1 preplace normal"), plan_snapshot=snap1, live_snapshot=snap2, live_proprio=None, now_t=2.1)
    assert not res.ok and res.reason
