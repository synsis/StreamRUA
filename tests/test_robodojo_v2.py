"""Unit tests for StreamRUA RoboDojo v2 fixes and LIBERO backward compatibility."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrua.clock import SessionClock
from streamrua.commands import Command, Rejected, parse_line
from streamrua.envs.robodojo_kinematics import (
    ARM_BASE_ORIGIN,
    NEUTRAL_TOP_DOWN_Q,
    TABLE_SURFACE_Z,
    X5ArmKinematics,
    angles_to_quat_wxyz,
    grasp_values_to_flange_pose,
    quat_wxyz_to_matrix,
)
from streamrua.envs.robodojo_perception import (
    HEAD_CAM,
    IMG_H,
    IMG_W,
    ee_pose_to_wrist_cam,
    ground_head_mask_to_3d,
    make_zoom_crop_png,
    stereo_refine_object,
    world_to_pixel,
)
from streamrua.envs.robodojo_rt import _extract_robodojo_prompts
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.base import Message, StreamTiming
from streamrua.providers.inferhub import _build_messages
from streamrua.providers.responses import _build_responses_input
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import (
    EvidenceAdmission,
    _RECEPTACLE_TOKENS,
    _is_rim_grasp_label,
    _label_tokens,
    resolve_affordance_pose,
)
from streamrua.runtime.prompt import SYSTEM_PROMPT, build_system_prompt
from streamrua.safety.gate import SafetyGate
from streamrua.types import ActionReceipt, Frame, ProprioState, SceneElement, SceneSnapshot


def _project_box_mask(cam, pts_3d: list[tuple[float, float, float]], pad: int = 4) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    mask = np.zeros((IMG_H, IMG_W), dtype=bool)
    uvs = [world_to_pixel(cam, p, check_bounds=True) for p in pts_3d]
    uvs = [uv for uv in uvs if uv is not None]
    assert uvs, "projected points outside image"
    xs = [int(round(u)) for u, _ in uvs]
    ys = [int(round(v)) for _, v in uvs]
    x1, x2 = max(0, min(xs) - pad), min(IMG_W - 1, max(xs) + pad)
    y1, y2 = max(0, min(ys) - pad), min(IMG_H - 1, max(ys) + pad)
    mask[y1 : y2 + 1, x1 : x2 + 1] = True
    return mask, (x1, y1, x2, y2)


def test_plural_singularization_and_receptacle_separation():
    # Plural hollow vessels must trigger rim grasping
    assert _is_rim_grasp_label("bowls") is True
    assert _is_rim_grasp_label("three ceramic bowls") is True
    assert _is_rim_grasp_label("mugs") is True
    assert _is_rim_grasp_label("plates") is True
    assert _is_rim_grasp_label("baskets") is True

    # Floor receptacles are receptacles for placement, NOT rim-graspable vessels
    assert _is_rim_grasp_label("dustbin") is False
    assert _is_rim_grasp_label("trash bin") is False
    assert _is_rim_grasp_label("bins") is False
    assert bool(_label_tokens("dustbin") & _RECEPTACLE_TOKENS) is True
    assert bool(_label_tokens("bins") & _RECEPTACLE_TOKENS) is True

    # Irregular plurals preserved
    assert "scissors" in _label_tokens("mint green scissors")
    assert _extract_robodojo_prompts("Stack the three bowls together.") == ["bowl"]
    assert "mint green scissors" in _extract_robodojo_prompts("Pick up the mint green scissors by 10 cm.")

    # Verify resolve_affordance_pose uses rim_xyz for plural "bowls"
    bowl = SceneElement(
        obj_id=1,
        incarnation=1,
        label="bowls",
        center_xyz=(-0.28, -0.06, 0.798),
        rim_xyz=(-0.283, -0.105, 0.819),
        bbox_min=(-0.34, -0.12, 0.765),
        bbox_max=(-0.22, 0.00, 0.831),
        score=0.9,
        measured_t=1.0,
        snapshot_seq=1,
    )
    grasp_xyz, radial_yaw = resolve_affordance_pose(bowl, "grasp")
    assert grasp_xyz[0] == -0.283 and grasp_xyz[1] == -0.105
    assert radial_yaw is not None


def test_monocular_prior_caps_flat_elongated_and_detects_offtable_bin():
    # 1. Flat elongated scissors lying along Y (18cm long, 1cm thick)
    pts_flat = [
        (0.33, -0.15, TABLE_SURFACE_Z + 0.005),
        (0.37, -0.15, TABLE_SURFACE_Z + 0.005),
        (0.33, 0.03, TABLE_SURFACE_Z + 0.005),
        (0.37, 0.03, TABLE_SURFACE_Z + 0.005),
    ]
    mask, bbox = _project_box_mask(HEAD_CAM, pts_flat, pad=2)
    det = ground_head_mask_to_3d(mask, "mint green scissors", 0.9, bbox)
    assert det is not None
    assert det["provenance"] == "monocular_prior"
    assert det["off_table"] is False
    # Must NOT hallucinate 12cm height (old bug gave z_top=0.885); capped <= 0.805
    assert det["bbox_max"][2] <= TABLE_SURFACE_Z + 0.040

    # 2. Off-table floor-standing dustbin at x=-0.63, y=-0.10, z in [0.35, 0.77]
    # Build a realistic tilted projected silhouette (top opening near u~29, bottom base near u~135)
    mask_bin = np.zeros((IMG_H, IMG_W), dtype=bool)
    all_xs: list[int] = []
    all_ys: list[int] = []
    for z in np.linspace(0.38, 0.765, 20):
        uv = world_to_pixel(HEAD_CAM, (-0.63, -0.10, float(z)), check_bounds=True)
        if uv is not None:
            uc, vc = int(round(uv[0])), int(round(uv[1]))
            x1, x2 = max(0, uc - 18), min(IMG_W - 1, uc + 18)
            y1, y2 = max(0, vc - 6), min(IMG_H - 1, vc + 6)
            mask_bin[y1 : y2 + 1, x1 : x2 + 1] = True
            all_xs.extend([x1, x2])
            all_ys.extend([y1, y2])
    bbox_bin = (min(all_xs), min(all_ys), max(all_xs), max(all_ys))
    det_bin = ground_head_mask_to_3d(mask_bin, "dustbin", 0.9, bbox_bin)
    assert det_bin is not None
    assert det_bin["off_table"] is True
    # Opening must stay near x=-0.63 (NOT shifted onto the table at x=-0.48)
    assert -0.72 <= det_bin["center_xyz"][0] <= -0.55


def test_stereo_surface_z_and_non_bumping_calibration_rebind():
    # Ground-truth flat object at (0.32, -0.08, top=0.780)
    true_top = (0.32, -0.08, 0.780)
    pts_obj = [
        (0.30, -0.10, 0.780),
        (0.34, -0.10, 0.780),
        (0.30, -0.06, 0.780),
        (0.34, -0.06, 0.780),
    ]
    h_mask, h_bbox = _project_box_mask(HEAD_CAM, pts_obj, pad=2)
    # Wrist camera straight down hovering at (0.32, -0.08, 0.92)
    ee_pose = grasp_values_to_flange_pose(0.32, -0.08, 0.92, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    wcam = ee_pose_to_wrist_cam(ee_pose)
    w_mask, w_bbox = _project_box_mask(wcam, pts_obj, pad=2)

    head_rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    wrist_rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)

    def _fake_sam3(rgb, label, url, **kw):
        if rgb is head_rgb:
            return [{"mask": h_mask, "score": 0.92, "label": label, "area_px": int(h_mask.sum()), "bbox_px": h_bbox}]
        return [{"mask": w_mask, "score": 0.91, "label": label, "area_px": int(w_mask.sum()), "bbox_px": w_bbox}]

    with patch("streamrua.envs.robodojo_perception.query_sam3_http", side_effect=_fake_sam3):
        refined = stereo_refine_object(
            label="mint green scissors",
            prior_center_xyz=(0.29, -0.11, 0.825),  # intentionally biased monocular prior (5.5cm error)
            prior_bbox_px=h_bbox,
            head_rgb=head_rgb,
            wrist_rgb=wrist_rgb,
            wrist_ee_pose=ee_pose,
            sam3_url="http://127.0.0.1:8114",
        )
    assert refined is not None
    assert refined["provenance"] == "stereo_verified"
    # Surface Z must NOT be doubled; z_top ~ 0.785 (within 1.5cm of true_top=0.780)
    assert abs(refined["center_xyz"][0] - true_top[0]) < 0.015
    assert abs(refined["center_xyz"][1] - true_top[1]) < 0.015
    assert abs(refined["bbox_max"][2] - true_top[2]) < 0.015

    # Apply calibration update in-place -> incarnation stays 1!
    mgr = SceneTableManager(incarnation_shift_m=0.06)
    plan_snap, _ = mgr.update_detections(
        [
            {
                "label": "mint green scissors",
                "score": 0.85,
                "center_xyz": (0.29, -0.11, 0.825),
                "rim_xyz": (0.29, -0.11, 0.825),
                "bbox_min": (0.27, -0.13, TABLE_SURFACE_Z),
                "bbox_max": (0.31, -0.09, 0.885),
                "mask_bbox_px": h_bbox,
                "provenance": "monocular_prior",
            }
        ],
        frame_seq=1,
        t=1.0,
    )
    live_snap = mgr.apply_calibration_update(1, refined, frame_seq=2, t=2.0, provenance="stereo_verified")
    assert live_snap is not None
    live_el = live_snap.by_obj_id(1)
    assert live_el is not None and live_el.incarnation == 1 and live_el.provenance == "stereo_verified"

    # EvidenceAdmission admits one-time monocular->stereo calibration shift (~6cm) without false invalidation
    adm = EvidenceAdmission(rebind_grasp_m=0.035)
    cmd_grasp = parse_line("reach o1:1 grasp slow")
    res_cal = adm.admit(cmd_grasp, plan_snapshot=plan_snap, live_snapshot=live_snap, live_proprio=None, now_t=2.5)
    assert res_cal.ok is True

    # Once stereo_verified, a subsequent 5cm physical shift MUST still invalidate!
    shifted = dict(refined)
    shifted["center_xyz"] = (refined["center_xyz"][0] + 0.05, refined["center_xyz"][1], refined["center_xyz"][2])
    live_moved = mgr.apply_calibration_update(1, shifted, frame_seq=3, t=3.0, provenance="stereo_verified")
    res_disturb = adm.admit(cmd_grasp, plan_snapshot=live_snap, live_snapshot=live_moved, live_proprio=None, now_t=3.5)
    assert res_disturb.ok is False and res_disturb.invalidate_epoch is True


def test_close_in_high_z_radial_tilt_ik():
    kin = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
    R_down = quat_wxyz_to_matrix(angles_to_quat_wxyz(0.0, 0.0, 0.0))
    # Previously failed stack_blocks_s1 target: r=0.376m <= 0.39, z=1.02m
    for r in (0.25, 0.32, 0.376):
        for z in (0.98, 1.00, 1.02):
            pos = np.array([0.30, -0.45 + r, z], dtype=np.float64)
            res = kin.solve_ik_with_radial_tilt(pos, R_down, NEUTRAL_TOP_DOWN_Q)
            assert res.ok, f"Expected reachable with radial tilt at r={r}, z={z}"
            assert res.clearance_ok is True


def test_press_verb_parser_and_admission():
    c1 = parse_line("press o4:1")
    assert isinstance(c1, Command) and c1.verb == "press" and c1.args["count"] == 1 and c1.args["ref"] == "o4:1"
    c3 = parse_line("press o4:1 3")
    assert isinstance(c3, Command) and c3.verb == "press" and c3.args["count"] == 3
    assert isinstance(parse_line("press o4:1 0"), Rejected)
    assert isinstance(parse_line("press o4:1 10"), Rejected)
    assert isinstance(parse_line("press badref 2"), Rejected)

    btn = SceneElement(
        obj_id=4,
        incarnation=1,
        label="red button",
        center_xyz=(-0.15, -0.17, 0.795),
        rim_xyz=(-0.15, -0.17, 0.795),
        bbox_min=(-0.18, -0.20, 0.765),
        bbox_max=(-0.12, -0.14, 0.825),
        score=0.95,
        measured_t=1.0,
        snapshot_seq=1,
    )
    snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=1.0, elements={btn.ref: btn})
    adm = EvidenceAdmission()
    ok = adm.admit(c3, plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0)
    assert ok.ok is True and ok.target_xyz == (-0.15, -0.17, 0.825)

    # Explicit ref validation on close/open
    stale_close = parse_line("close o4:2 firm")
    bad = adm.admit(stale_close, plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0)
    assert bad.ok is False and bad.invalidate_epoch is True
    bare_close = parse_line("close")
    ok_bare = adm.admit(bare_close, plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0)
    assert ok_bare.ok is True


def test_thinking_empty_dsl_auto_retry_and_extra_pngs():
    calls: list[tuple[str | None, int, int]] = []

    class _FakeProvider:
        def __init__(self) -> None:
            self.timing = StreamTiming()

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            calls.append((thinking_mode, max_tokens, len(images[0].extra_pngs) if images else 0))
            if thinking_mode == "low":
                # Simulate Turn 1 reasoning exhaustion -> empty content
                self.timing.reasoning_chars = 1800
                return
                yield  # pragma: no cover
            yield 'done "complete"\n'

    class _FakeExec:
        def __init__(self, snap: SceneSnapshot, ring: ObservationRing, clock: SessionClock) -> None:
            self._snap = snap
            self._ring = ring
            self._clock = clock
            self._extras = [make_zoom_crop_png(np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8), (100, 100, 160, 160), label="o1:1")]

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, 0, self._clock.now())
        def remaining_steps(self): return 100
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        def pop_extra_pngs(self):
            out = [p for p in self._extras if p is not None]
            self._extras = []
            return out
        def status_note(self): return "Dual-arm status: active=left."
        async def refresh_scene_query(self, p): return "ok"
        async def refresh_scene_ref(self, r): return "ok"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            return ActionReceipt(ok=True, status="completed", steps_executed=1, finished_t=self._clock.now())

    clock = SessionClock()
    ring = ObservationRing()
    # Push tiny valid PNG
    from streamrua.envs.robodojo_perception import encode_png
    png = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring.push(t=0.0, sim_step=0, agentview_png=png, wrist_png=png)
    snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
    ex = _FakeExec(snap, ring, clock)
    brain = StreamRUABrain(
        provider=_FakeProvider(),
        decider=None,
        ring=ring,
        executor=ex,
        gate=SafetyGate(),
        admission=EvidenceAdmission(),
        clock=clock,
        config=BrainConfig(max_turns=2, thinking_policy="adaptive", enable_replan_watch=False, verify_done=False),
    )
    res = asyncio.run(brain.run("test task"))
    assert res.status == "done"
    assert calls[0] == ("low", 2048, 1)
    assert calls[1] == ("off", 512, 1)

    # Verify both Chat and Responses providers serialize extra_pngs
    fr = Frame(seq=1, t=0.0, sim_step=0, agentview_png=png, wrist_png=png, extra_pngs=(png,))
    chat_msgs = _build_messages([Message("user", "hi")], [fr])
    assert sum(1 for p in chat_msgs[0]["content"] if p.get("type") == "image_url") == 3
    _, resp_items = _build_responses_input([Message("user", "hi")], [fr])
    assert sum(1 for p in resp_items[0]["content"] if p.get("type") == "input_image") == 3


def test_libero_system_prompt_byte_identical():
    # Default build_system_prompt (LIBERO) MUST remain byte-for-byte identical to SYSTEM_PROMPT
    assert build_system_prompt() == SYSTEM_PROMPT
    # RoboDojo env_prompt_notes removes LIBERO axes and appends RoboDojo axes
    rd_prompt = build_system_prompt(env_prompt_notes="-X is left, +X is right, +Y is far, -Y is near.")
    assert "+x is front (closer)" not in rd_prompt
    assert "-X is left, +X is right" in rd_prompt


def test_multi_inspect_queue_boundary_and_stage_thinking():
    inspects: list[str] = []
    executed: list[str] = []
    modes: list[str | None] = []

    class _Prov:
        def __init__(self):
            self.timing = StreamTiming()
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            self.n += 1
            modes.append(thinking_mode)
            if self.n == 1:
                # 2 inspects + trailing physical move -> BOTH inspects run, trailing move MUST be flushed!
                yield "inspect o1:1\ninspect o2:1\nmove 0.0 0.0 0.9 normal\n"
            elif self.n == 2:
                yield "open\n"
            else:
                yield 'done "ok"\n'

    class _Exec:
        def __init__(self, snap, ring, clock):
            self._snap, self._ring, self._clock = snap, ring, clock

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, 0, self._clock.now())
        def remaining_steps(self): return 100
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_query(self, p): return "ok"
        async def refresh_scene_ref(self, r):
            inspects.append(r)
            return f"zoomed {r}"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            executed.append(admitted.cmd.canonical)
            return ActionReceipt(ok=True, status="completed", steps_executed=1, finished_t=self._clock.now())

    clock = SessionClock()
    ring = ObservationRing()
    from streamrua.envs.robodojo_perception import encode_png
    png = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring.push(t=0.0, sim_step=0, agentview_png=png, wrist_png=png)
    snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
    brain = StreamRUABrain(
        provider=_Prov(),
        decider=None,
        ring=ring,
        executor=_Exec(snap, ring, clock),
        gate=SafetyGate(enable_release_guard=False),
        admission=EvidenceAdmission(),
        clock=clock,
        config=BrainConfig(max_turns=3, thinking_policy="adaptive", enable_replan_watch=False, verify_done=False),
    )
    res = asyncio.run(brain.run("test"))
    assert res.status == "done"
    assert inspects == ["o1:1", "o2:1"]
    assert executed == ["open"]  # trailing move after inspects was flushed!
    assert modes == ["low", "low", "low"]  # T1 low, T2 low (reading inspect zoom crops), T3 low (verifying `open` stage)

