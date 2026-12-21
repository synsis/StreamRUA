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
from streamrua.envs.robodojo_rt import _extract_robodojo_prompts, _is_lift_and_hold_instruction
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
    rd_prompt = build_system_prompt(
        embodiment_summary="a dual-arm parallel-jaw robot over continuous calibrated RGB + proprioception",
        supports_composite_pick_place=True,
        frame_convention_note="",
        env_prompt_notes="-X is left, +X is right, +Y is far, -Y is near.",
    )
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


def test_robodojo_42task_general_fixes_and_observe_step():
    # 1. Word-boundary 'card' fix: 'discard' (make_kong) must NOT inject 'card'
    kong_prompts = _extract_robodojo_prompts(
        "Wait for the opponent to discard a tile, then declare a kong with the matching tiles."
    )
    assert "card" not in kong_prompts
    assert "tile" in kong_prompts
    # Existing press_by_number still extracts 'card'
    press_prompts = _extract_robodojo_prompts(
        "The robot presses each red button as many times as its card shows, left first, tapping blue to confirm each count."
    )
    assert "card" in press_prompts and "red button" in press_prompts and "blue button" in press_prompts
    # Non-object hand/adverb cleanup
    assert "right hand" not in _extract_robodojo_prompts(
        "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks."
    )
    assert _extract_robodojo_prompts("Fold the clothes neatly.") == ["clothe"] or "clothes" in _extract_robodojo_prompts(
        "Fold the clothes neatly."
    )

    # 2. Lift-and-hold cue must ONLY fire for pure lift-by-N-cm pickup, NOT pour/xylophone/insert_key/conveyor
    assert _is_lift_and_hold_instruction("Pick up the mint green scissors by 10 cm.", "") is True
    assert _is_lift_and_hold_instruction("Pour the liquid from the bottle into the cup.", "") is False
    assert _is_lift_and_hold_instruction("Pick up the mallet and strike all xylophone keys from left to right.", "") is False
    assert _is_lift_and_hold_instruction(
        "Lift the basket more than 8 cm, identify the target object on the conveyor according to the image on the board, pick it up, and place it into the basket.",
        "",
    ) is False

    # 3. Brain 'observe' stays strictly 0-step (no accidental step tax), while explicit 'wait 20' dispatches physical wait
    wait_calls: list[int] = []

    class _ProvObs:
        def __init__(self):
            self.timing = StreamTiming()
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            self.n += 1
            if self.n == 1:
                yield "observe\n"
            elif self.n == 2:
                yield "wait 20\n"
            else:
                yield 'done "ok"\n'

    class _ExecWithWait:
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
        async def refresh_scene_ref(self, r): return "ok"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            if admitted.cmd.verb == "wait":
                wait_calls.append(int(admitted.cmd.args["steps"]))
                return ActionReceipt(ok=True, status="completed", steps_executed=20, finished_t=self._clock.now())
            return ActionReceipt(ok=True, status="completed", steps_executed=1, finished_t=self._clock.now())

    clock = SessionClock()
    ring = ObservationRing()
    from streamrua.envs.robodojo_perception import encode_png
    png = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring.push(t=0.0, sim_step=0, agentview_png=png, wrist_png=png)
    snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
    brain = StreamRUABrain(
        provider=_ProvObs(),
        decider=None,
        ring=ring,
        executor=_ExecWithWait(snap, ring, clock),
        gate=SafetyGate(enable_release_guard=False),
        admission=EvidenceAdmission(),
        clock=clock,
        config=BrainConfig(max_turns=4, thinking_policy="off", enable_replan_watch=False, verify_done=False),
    )
    res = asyncio.run(brain.run("wait and act"))
    assert res.status == "done"
    assert wait_calls == [20]
    assert any(t.extra.get("status") == "observe" for t in res.timings)
    assert any(t.command.startswith("wait") and t.extra.get("steps") == 20 for t in res.timings)

    # 4. Canonical 42-task inventory & unstable exclusion in runner aggregator
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_robodojo_eval as rde

    assert len(rde.ALL_42_TASKS) == 42
    assert len(set(rde.ALL_42_TASKS)) == 42
    assert rde._parse_tasks("", "all") == rde.ALL_42_TASKS
    assert len(rde._parse_tasks("", "core6")) == 6
    assert len(rde._parse_tasks("", "5dim10")) == 10
    assert "play_Xylophone" in rde.ALL_42_TASKS
    agg_sub = rde._summarize_subset(
        [
            {"task_name": "stack_blocks", "success": True, "score": 100.0, "unstable": False, "status": "success", "wall_s": 50.0, "turns": 5},
            {"task_name": "make_kong", "success": False, "score": 0.0, "unstable": True, "status": "unstable", "wall_s": 20.0, "turns": 1},
        ]
    )
    assert agg_sub["n_total"] == 2 and agg_sub["n_valid"] == 1 and agg_sub["n_unstable"] == 1
    assert agg_sub["sr_pct"] == 100.0 and agg_sub["mean_score"] == 100.0


def test_v5_physical_primitives_parser_gate_admission_and_bimanual_state():
    # 1. Parser accept & reject for all 6 v5 verbs
    c_tilt = parse_line("tilt 80 0 slow")
    assert isinstance(c_tilt, Command) and c_tilt.verb == "tilt" and c_tilt.args["pitch_deg"] == 80.0
    assert isinstance(parse_line("tilt 150 0"), Rejected)
    c_pour = parse_line("pour o2:1 105")
    assert isinstance(c_pour, Command) and c_pour.verb == "pour" and c_pour.args["deg"] == 105.0
    assert isinstance(parse_line("pour o2:1 20"), Rejected)
    c_push = parse_line("push -0.20 -0.10 0.10 -0.10 0.79")
    assert isinstance(c_push, Command) and c_push.verb == "push" and c_push.args["z"] == 0.79
    assert isinstance(parse_line("push 0.0 0.0"), Rejected)
    c_arm = parse_line("arm right")
    assert isinstance(c_arm, Command) and c_arm.verb == "arm" and c_arm.args["arm"] == "right"
    assert isinstance(parse_line("arm middle"), Rejected)
    c_ho = parse_line("handover")
    assert isinstance(c_ho, Command) and c_ho.verb == "handover"
    assert isinstance(parse_line("handover extra"), Rejected)
    c_home = parse_line("home left")
    assert isinstance(c_home, Command) and c_home.verb == "home" and c_home.args["arm"] == "left"
    assert isinstance(parse_line("home invalid"), Rejected)

    # 2. SafetyGate full-path bounds on push (end out-of-bounds must be denied!)
    from streamrua.safety.gate import WorkspaceBounds
    gate = SafetyGate(
        bounds=WorkspaceBounds(x_min=-0.75, x_max=0.75, y_min=-0.55, y_max=0.45, z_min=0.72, z_max=1.40)
    )
    assert gate.hard_rule_check(c_push) is None
    bad_push_oob = parse_line("push 0.40 -0.10 0.90 -0.10 0.79")
    v_oob = gate.hard_rule_check(bad_push_oob)
    assert v_oob is not None and v_oob.action == "deny"
    bad_push_short = parse_line("push 0.10 -0.10 0.102 -0.10 0.79")
    v_short = gate.hard_rule_check(bad_push_short)
    assert v_short is not None and v_short.action == "deny"

    # 3. EvidenceAdmission fresh ref & incarnation check on pour
    cup = SceneElement(
        obj_id=2, incarnation=1, label="cup",
        center_xyz=(0.15, -0.05, 0.80), rim_xyz=(0.15, -0.05, 0.83),
        bbox_min=(0.11, -0.09, 0.765), bbox_max=(0.19, -0.01, 0.84),
        score=0.9, measured_t=1.0, snapshot_seq=1,
    )
    snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=1.0, elements={cup.ref: cup})
    adm = EvidenceAdmission()
    ok_pour = adm.admit(c_pour, plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0)
    assert ok_pour.ok is True and ok_pour.target_xyz == (0.15, -0.05, 0.84)
    stale_pour = parse_line("pour o2:2 105")
    bad_pour = adm.admit(stale_pour, plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0)
    assert bad_pour.ok is False and bad_pour.invalidate_epoch is True

    # 4. Dual-arm simultaneous attachment in SceneTableManager
    mgr = SceneTableManager()
    s0, _ = mgr.update_detections(
        [
            {"label": "basket", "score": 0.9, "center_xyz": (-0.2, -0.1, 0.8), "rim_xyz": (-0.2, -0.1, 0.8), "bbox_min": (-0.25, -0.15, 0.765), "bbox_max": (-0.15, -0.05, 0.85)},
            {"label": "bottle", "score": 0.9, "center_xyz": (0.2, -0.1, 0.8), "rim_xyz": (0.2, -0.1, 0.8), "bbox_min": (0.18, -0.12, 0.765), "bbox_max": (0.22, -0.08, 0.90)},
        ],
        frame_seq=1,
        t=1.0,
    )
    s_both = mgr.set_attached_ids({1, 2}, frame_seq=2, t=2.0)
    assert s_both.by_obj_id(1).attached is True and s_both.by_obj_id(2).attached is True
    s_one = mgr.set_attached_ids({1}, frame_seq=3, t=3.0)
    assert s_one.by_obj_id(1).attached is True and s_one.by_obj_id(2).attached is False

    # 5. ARX-X5 kinematics pour pitch arc verified reachable + clearance_ok on both arms
    for arm_name, px in (("left", -0.15), ("right", 0.15)):
        kin = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN[arm_name])
        q_cur = NEUTRAL_TOP_DOWN_Q.copy()
        for pd in (45.0, 75.0, 105.0):
            fp = grasp_values_to_flange_pose(px, 0.02, 0.94, pitch_deg=pd, roll_deg=0.0, yaw_deg=0.0)
            sol = kin.solve_ik(np.array([px, 0.02, 0.94], dtype=np.float64), quat_wxyz_to_matrix(fp[3:7]), q_cur)
            assert sol.ok and sol.clearance_ok, f"{arm_name} pour pitch={pd} failed"
            q_cur = sol.q

    # 6. Tall on-table side object (drawer at x=-0.43, y=0.08, z in [0.765, 0.92]) must NOT trigger off_table=True!
    pts_drawer = [
        (-0.46, 0.05, TABLE_SURFACE_Z),
        (-0.40, 0.05, TABLE_SURFACE_Z),
        (-0.46, 0.11, 0.92),
        (-0.40, 0.11, 0.92),
    ]
    d_mask, d_bbox = _project_box_mask(HEAD_CAM, pts_drawer, pad=2)
    det_drawer = ground_head_mask_to_3d(d_mask, "drawer", 0.92, d_bbox)
    assert det_drawer is not None
    assert det_drawer["off_table"] is False
    assert abs(det_drawer["center_xyz"][0]) <= 0.55


def test_p0_kinematics_strict_contact_preflight_and_rim_side_poses():
    from streamrua.envs.robodojo_kinematics import preflight_arm_chain
    from streamrua.envs.robodojo_perception import compute_rim_grasp_pose, compute_side_grasp_pose

    # 1. Exact analytical floor z=0.7745 passes table clearance on both arms + full-chain preflight
    for arm_name, bx_t in (("left", -0.15), ("right", 0.15)):
        kin = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN[arm_name])
        p_hov = {"x": bx_t, "y": -0.10, "z": 0.88, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
        p_gr = {"x": bx_t, "y": -0.10, "z": 0.7745, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
        p_lf = {"x": bx_t, "y": -0.10, "z": 0.89, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
        ok_c, cost_c, why_c = preflight_arm_chain(kin, NEUTRAL_TOP_DOWN_Q, [(p_hov, False), (p_gr, True), (p_lf, True)], None)
        assert ok_c and cost_c > 0.0, f"{arm_name} chain failed: {why_c}"

    # 2. allow_swing=False refuses swing fallback (strict Cartesian only) while allow_swing=True succeeds
    kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
    start_fp = grasp_values_to_flange_pose(-0.42, -0.15, 0.85, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    goal_fp = grasp_values_to_flange_pose(-0.10, -0.15, 0.85, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    q0 = kin_l.solve_ik([-0.42, -0.15, 0.85], quat_wxyz_to_matrix(start_fp[3:7]), NEUTRAL_TOP_DOWN_Q).q
    blocker = np.array([[-0.26, -0.15, 0.85], [-0.26, -0.15, 0.86]], dtype=np.float64)
    res_strict = kin_l.plan_cartesian_or_swing(
        q0, [-0.10, -0.15, 0.85], quat_wxyz_to_matrix(goal_fp[3:7]),
        allow_radial_tilt=False, allow_swing=False, other_arm_links=blocker, min_arm_gap_m=0.06,
    )
    assert res_strict.ok is False and "strict_cartesian_failed" in res_strict.reason

    # 3. compute_rim_grasp_pose: jaw_axis is strictly radial across rim wall & returns yaw / yaw+180
    rim = compute_rim_grasp_pose(0.10, -0.05, 0.82, 0.06, ARM_BASE_ORIGIN["right"][:2])
    assert abs(rim["z"] - 0.814) < 1e-6  # 6mm inset
    assert len(rim["yaw_candidates"]) == 2
    assert abs(((rim["yaw_candidates"][1] - rim["yaw_candidates"][0] + 180.0) % 360.0) - 0.0) < 1e-6
    rx_u, ry_u = rim["radial_unit"]
    for y_c in rim["yaw_candidates"]:
        R = quat_wxyz_to_matrix(grasp_values_to_flange_pose(rim["x"], rim["y"], rim["z"], 0.0, 0.0, y_c)[3:7])
        jaw_xy = R[:2, 1]
        assert abs(abs(float(np.dot(jaw_xy, [rx_u, ry_u]))) - 1.0) < 1e-6

    # 4. compute_side_grasp_pose: high object z=1.15m / r~0.50m fails at pitch=0, succeeds at pitch=70!
    kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
    bx, by = ARM_BASE_ORIGIN["right"][:2]
    tx, ty, tz = bx - 0.15, by + 0.48, 1.15
    fp0 = grasp_values_to_flange_pose(tx, ty, tz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    assert kin_r.solve_ik([tx, ty, tz], quat_wxyz_to_matrix(fp0[3:7]), NEUTRAL_TOP_DOWN_Q).ok is False
    sp70 = compute_side_grasp_pose(tx, ty, tz, [bx, by], pitch_deg=70.0, backoff_m=0.07)
    pg = sp70["grasp"]
    pp = sp70["pre_grasp"]
    fp70 = grasp_values_to_flange_pose(pg["x"], pg["y"], pg["z"], pg["pitch_deg"], pg["roll_deg"], pg["yaw_deg"])
    R70 = quat_wxyz_to_matrix(fp70[3:7])
    assert np.allclose(R70[:, 0], sp70["tool_axis"], atol=1e-5)
    assert np.allclose(R70[:, 1], sp70["jaw_axis"], atol=1e-5)
    # Pre-grasp backs off along -tool_axis by exactly 7cm
    diff_pre = np.array([pg["x"] - pp["x"], pg["y"] - pp["y"], pg["z"] - pp["z"]])
    assert np.allclose(diff_pre, 0.07 * np.array(sp70["tool_axis"]), atol=1e-5)
    assert kin_r.solve_ik([tx, ty, tz], R70, NEUTRAL_TOP_DOWN_Q).ok is True


def test_p0_wrist_servo_grounding_and_relaxed_activation_angle():
    import math
    from streamrua.envs.robodojo_perception import ee_pose_to_wrist_cam, ground_wrist_target

    # Pitch=70 deg gives tool_axis[2] = -0.342 (< -0.25) -> MUST activate wrist grounding!
    ee_70 = grasp_values_to_flange_pose(-0.15, -0.10, 0.92, pitch_deg=70.0, roll_deg=0.0, yaw_deg=0.0)
    wcam70 = ee_pose_to_wrist_cam(ee_70)
    # Place a synthetic circular mask projected from a known world target on z=0.785
    # Reference ray intersection on z=0.785
    R70 = quat_wxyz_to_matrix(ee_70[3:7])
    tool_ax = R70[:, 0]
    g_xyz = ee_70[:3] + 0.1501 * tool_ax
    s_ref = (0.785 - g_xyz[2]) / tool_ax[2]
    ref_xyz = g_xyz + s_ref * tool_ax
    tgt_xyz = ref_xyz + np.array([0.04, 0.0, 0.0])  # 40mm offset -> should damp to 0.8 * 25mm = 20mm!
    uv_t = world_to_pixel(wcam70, tgt_xyz, check_bounds=True)
    assert uv_t is not None
    yy, xx = np.ogrid[:IMG_H, :IMG_W]
    circ_mask = ((xx - uv_t[0]) ** 2 + (yy - uv_t[1]) ** 2) <= 18 ** 2
    res = ground_wrist_target(
        "left", "coin", image=None, ee_pose=ee_70, z_hint=0.785,
        expected_xy=(tgt_xyz[0], tgt_xyz[1]),
        dets_override=[{"mask": circ_mask, "score": 0.95}],
    )
    assert res["ok"] is True
    step_norm = math.hypot(res["delta_xy"][0], res["delta_xy"][1])
    assert abs(step_norm - 0.020) < 0.002  # 0.8 * min(40mm, 25mm) = 20mm

    # Straight-down circular mask -> yaw_valid=False; elongated mask -> yaw_valid=True; ambiguous dual mask -> ok=False
    ee_0 = grasp_values_to_flange_pose(-0.15, -0.10, 0.92, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    wcam0 = ee_pose_to_wrist_cam(ee_0)
    uv0 = world_to_pixel(wcam0, (-0.15, -0.10, 0.785), check_bounds=True)
    assert uv0 is not None
    circ_0 = ((xx - uv0[0]) ** 2 + (yy - uv0[1]) ** 2) <= 18 ** 2
    res_c0 = ground_wrist_target(
        "left", "coin", image=None, ee_pose=ee_0, z_hint=0.785,
        expected_xy=(-0.15, -0.10),
        dets_override=[{"mask": circ_0, "score": 0.95}],
    )
    assert res_c0["ok"] is True and res_c0["yaw_valid"] is False
    elong_mask = (np.abs(xx - uv0[0]) <= 36) & (np.abs(yy - uv0[1]) <= 10)
    res_el = ground_wrist_target(
        "left", "block", image=None, ee_pose=ee_0, z_hint=0.785,
        expected_xy=(-0.15, -0.10),
        dets_override=[{"mask": elong_mask, "score": 0.95}],
    )
    assert res_el["ok"] is True and res_el["yaw_valid"] is True and res_el["border_clipped"] is False

    # Ambiguous two equidistant masks separated >= 25mm -> rejected
    uv_a = world_to_pixel(wcam0, (-0.18, -0.10, 0.785), check_bounds=True)
    uv_b = world_to_pixel(wcam0, (-0.12, -0.10, 0.785), check_bounds=True)
    m_a = ((xx - uv_a[0]) ** 2 + (yy - uv_a[1]) ** 2) <= 10 ** 2
    m_b = ((xx - uv_b[0]) ** 2 + (yy - uv_b[1]) ** 2) <= 10 ** 2
    res_amb = ground_wrist_target(
        "left", "block", image=None, ee_pose=ee_0, z_hint=0.785,
        expected_xy=(-0.15, -0.10),
        dets_override=[{"mask": m_a, "score": 0.9}, {"mask": m_b, "score": 0.9}],
    )
    assert res_amb["ok"] is False and "ambiguous" in res_amb["reason"]


def test_p0_new_dsl_grammar_evidence_safety_and_prompt_parity():
    from streamrua.commands import MUTATING_VERBS, Rejected
    from streamrua.safety.gate import WorkspaceBounds

    for v in ("pick", "pick_rim", "pick_side", "place", "servo", "park"):
        assert v in MUTATING_VERBS

    # Valid forms
    assert parse_line("pick o1:1").verb == "pick"
    assert parse_line("pick o1:1 servo").args["servo"] is True
    assert isinstance(parse_line("pick o1:1 bogus"), Rejected)
    assert parse_line("pick_rim o2:1 0.055").args["radius_m"] == 0.055
    assert isinstance(parse_line("pick_rim o2:1 0.30"), Rejected)
    assert parse_line("pick_side o3:1 70").args["pitch_deg"] == 70.0
    assert isinstance(parse_line("pick_side o3:1 10"), Rejected)
    assert parse_line("place o4:1").args["ref"] == "o4:1"
    assert parse_line("place 0.1 -0.1 0.80").args["z"] == 0.80
    assert parse_line("servo o1:1 3").args["iters"] == 3
    assert isinstance(parse_line("servo o1:1 5"), Rejected)
    assert parse_line('servo "coin" 0.1 -0.1 0.78').args["query"] == "coin"
    assert parse_line("park left").args["arm"] == "left"
    assert isinstance(parse_line("park both"), Rejected)

    # EvidenceAdmission & SafetyGate
    el = SceneElement(
        obj_id=1, incarnation=1, label="coin",
        center_xyz=(-0.15, -0.10, 0.775), rim_xyz=(-0.15, -0.10, 0.775),
        bbox_min=(-0.17, -0.12, 0.765), bbox_max=(-0.13, -0.08, 0.780),
        score=0.9, measured_t=1.0, snapshot_seq=1,
    )
    snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=1.0, elements={el.ref: el})
    adm = EvidenceAdmission()
    assert adm.admit(parse_line("pick o1:1 servo"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0).ok is True
    assert adm.admit(parse_line("pick o1:2"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0).ok is False
    assert adm.admit(parse_line("place -0.1 -0.1 0.80"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=2.0).ok is True

    gate = SafetyGate(bounds=WorkspaceBounds(x_min=-0.75, x_max=0.75, y_min=-0.55, y_max=0.45, z_min=0.72, z_max=1.40))
    assert gate.hard_rule_check(parse_line("place 1.5 0.0 0.80")).action == "deny"
    assert gate.hard_rule_check(parse_line("place 0.1 -0.1 0.80")) is None

    # LIBERO default system prompt MUST stay 100% byte-identical!
    assert build_system_prompt() == SYSTEM_PROMPT
    rd_p = build_system_prompt(
        embodiment_summary="a dual-arm parallel-jaw robot over continuous calibrated RGB + proprioception",
        supports_composite_pick_place=True,
        frame_convention_note="",
        env_prompt_notes="RoboDojo notes",
    )
    assert "pick oX:I [servo]" in rd_p
    assert "ALWAYS approach a graspable object" not in rd_p


def test_p0_executor_three_state_zero_echo_curobo_guards_and_serial_home():
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    class _FakePlanner:
        def __init__(self, bad_path: np.ndarray) -> None:
            self.bad_path = bad_path

        def plan_path(self, current, target_flange_pose, real_robot_pose=None):
            return {"status": "Success", "position": self.bad_path}

    class _FakeRobot:
        def __init__(self, name: str, origin: np.ndarray) -> None:
            self.robot_name = name
            self.entity_origin_pose = origin

    class _FakeRobotMgr:
        def __init__(self, bad_path: np.ndarray) -> None:
            self.robots = {
                "left_arm": _FakeRobot("left_arm", np.array([*ARM_BASE_ORIGIN["left"], 1, 0, 0, 0], dtype=np.float64)),
                "right_arm": _FakeRobot("right_arm", np.array([*ARM_BASE_ORIGIN["right"], 1, 0, 0, 0], dtype=np.float64)),
            }
            self.planner = {"left_arm": _FakePlanner(bad_path), "right_arm": _FakePlanner(bad_path)}

        def get_robot_by_arm_name(self, name: str):
            return self.robots[name]

        def get_joint(self, robot, env_idx_list=None):
            return [NEUTRAL_TOP_DOWN_Q.copy()]

    class _FakeEnv:
        def __init__(self, grip_echo_on_close: float = 0.0) -> None:
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.g = {"left": 1.0, "right": 1.0}
            self.grip_echo_on_close = grip_echo_on_close
            self.action_log: list[dict] = []
            # Bogus CuRobo path with a 1.0 rad jump from cur_q
            self.robot_manager = _FakeRobotMgr(np.vstack([NEUTRAL_TOP_DOWN_Q + 1.0]))

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([self.g["left"]], dtype=np.float64),
                    "right_ee_joint_state": np.array([self.g["right"]], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {
                    "cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_left_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_right_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                },
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.action_log.append(act_dict)
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)
            for arm in ("left", "right"):
                cmd_g = float(act_dict[f"{arm}_ee_joint_state"][0])
                self.g[arm] = self.grip_echo_on_close if cmd_g <= 0.05 else cmd_g

    env = _FakeEnv(grip_echo_on_close=0.0)
    clock = SessionClock()
    ring = ObservationRing()
    scene_mgr = SceneTableManager()
    spotter_calls: list[str] = []

    def _spotter_pass(arm, intent, head, wrist):
        spotter_calls.append(f"{arm}:{intent}")
        return ("PASS", "coin visibly lifted")

    ex = RoboDojoRealtimeExecutor(
        env=env, task_name="test_coin", layout_id=0, sam3_url="", clock=clock, ring=ring,
        scene_mgr=scene_mgr, use_curobo=True, enable_stereo_rebind=False, spotter_fn=_spotter_pass,
    )
    ex._obs = env.get_obs()
    ex._kin_map = {"left": env.kin_l, "right": env.kin_r}
    ex._home_joints = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
    ex._home_flange = {"left": ex._ee_pose("left"), "right": ex._ee_pose("right")}
    ex._push_frame()

    # 1. CuRobo cur_q -> wp0 > 0.55 rad jump MUST be rejected!
    tp_any = grasp_values_to_flange_pose(-0.15, -0.10, 0.85)
    p_cr, err_cr = ex._plan_arm_curobo("left", tp_any, cur_q=NEUTRAL_TOP_DOWN_Q)
    assert p_cr is None and err_cr == "curobo_step_jump"

    # 2. Seed a thin coin at z_top=0.778 -> execute `pick o1:1` with zero-echo gripper!
    snap, _ = scene_mgr.update_detections(
        [{"label": "coin", "score": 0.95, "center_xyz": (-0.15, -0.10, 0.7745), "rim_xyz": (-0.15, -0.10, 0.7745),
          "bbox_min": (-0.17, -0.12, 0.765), "bbox_max": (-0.13, -0.08, 0.778)}],
        frame_seq=1, t=0.0,
    )
    adm = EvidenceAdmission()
    admitted_pick = adm.admit(parse_line("pick o1:1"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=0.5)
    assert admitted_pick.ok is True
    rec_pick = asyncio.run(ex.execute_admitted(admitted_pick, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pick.ok is True, f"pick failed: {rec_pick.detail}"
    assert len(spotter_calls) == 1  # UNCERTAIN triggered 35mm lift + Spotter!
    assert ex._arm_held["left"] is True and ex._arm_zero_echo_hold["left"] is True

    # 3. Serial `home left` while holding MUST preserve gripper closed (never open!) AND never trigger proprio_slip!
    admitted_home = adm.admit(parse_line("home left"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=1.0)
    n_before = len(env.action_log)
    rec_home = asyncio.run(ex.execute_admitted(admitted_home, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_home.ok is True, f"home failed: {rec_home.detail}"
    assert ex._arm_held["left"] is True and ex._latched_grip["left"] == 0.0
    assert all(float(a["left_ee_joint_state"][0]) == 0.0 for a in env.action_log[n_before:])

    # 4. `place` at valid target releases & clears held + zero_echo_hold!
    admitted_pl = adm.admit(parse_line("place -0.15 -0.10 0.79"), plan_snapshot=snap, live_snapshot=snap, live_proprio=None, now_t=1.5)
    rec_pl = asyncio.run(ex.execute_admitted(admitted_pl, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pl.ok is True, f"place failed: {rec_pl.detail}"
    assert ex._arm_held["left"] is False and ex._arm_zero_echo_hold["left"] is False and rec_pl.held_ref is None

    # 5. Short budget in _play_joint_path MUST return "budget" without compressing into large joint jumps!
    env.step_lim = env.take_action_cnt[0] + 2
    ex.step_lim = env.step_lim
    big_path = np.vstack([ex._arm_joints("left"), ex._arm_joints("left") + np.array([0.5, 0, 0, 0, 0, 0])])
    st_b, _, fault_b = asyncio.run(ex._play_joint_path("left", big_path, grip_target=None, profile="normal", cancel_ev=asyncio.Event()))
    assert fault_b == "budget" and st_b == 2


def test_v8_ndarray_polyline_color_contact_sheet_stall_guard_and_qualifiers():
    import io
    from PIL import Image
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz, resample_joint_polyline
    from streamrua.envs.robodojo_perception import estimate_mask_color_rgb, make_som_contact_sheet_png
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    # 1. Regression: resample_joint_polyline MUST handle 2D (N, 6) and (0, 6) np.ndarray cleanly!
    empty_2d = np.zeros((0, 6), dtype=np.float64)
    assert resample_joint_polyline(empty_2d, 0.05).shape == (0, 6)
    arr_2d = np.vstack([NEUTRAL_TOP_DOWN_Q, NEUTRAL_TOP_DOWN_Q + np.array([0.2, 0, 0, 0, 0, 0])])
    res_2d = resample_joint_polyline(arr_2d, 0.05)
    assert res_2d.shape[0] >= 5 and res_2d.shape[1] == 6

    # 2. Pure-NumPy dominant RGB color classifier + pure-PIL contact sheet (zero cv2)
    rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    rgb[100:140, 100:140] = (220, 30, 30)   # red
    rgb[100:140, 200:240] = (30, 60, 230)   # blue
    m_red = np.zeros((IMG_H, IMG_W), dtype=bool)
    m_red[105:135, 105:135] = True
    m_blue = np.zeros((IMG_H, IMG_W), dtype=bool)
    m_blue[105:135, 205:235] = True
    m_tiny = np.zeros((IMG_H, IMG_W), dtype=bool)
    m_tiny[10:12, 10:12] = True
    assert estimate_mask_color_rgb(rgb, m_red) == "red"
    assert estimate_mask_color_rgb(rgb, m_blue) == "blue"
    assert estimate_mask_color_rgb(rgb, m_tiny) == ""

    el1 = SceneElement(
        obj_id=1, incarnation=1, label="block", center_xyz=(-0.15, -0.10, 0.78), rim_xyz=(-0.15, -0.10, 0.78),
        bbox_min=(-0.17, -0.12, 0.765), bbox_max=(-0.13, -0.08, 0.80), score=0.9, measured_t=0.0, snapshot_seq=1,
        mask_bbox_px=(100, 100, 140, 140),
    )
    el2 = SceneElement(
        obj_id=2, incarnation=1, label="block", center_xyz=(0.15, -0.10, 0.78), rim_xyz=(0.15, -0.10, 0.78),
        bbox_min=(0.13, -0.12, 0.765), bbox_max=(0.17, -0.08, 0.80), score=0.9, measured_t=0.0, snapshot_seq=1,
        mask_bbox_px=(200, 100, 240, 140),
    )
    sheet_bytes = make_som_contact_sheet_png(rgb, [el1, el2], {(1, 1): "red", (2, 1): "blue"})
    assert sheet_bytes is not None
    im = Image.open(io.BytesIO(sheet_bytes))
    assert im.size == (384, 384)
    assert el1.label == "block" and el2.label == "block"  # labels never mutated!

    # 3. Narrow qualifier cleanup: strips 'leftmost', preserves 'top hat' / 'first aid kit'
    p1 = _extract_robodojo_prompts("Pick up the leftmost red block and place it on the nearest blue bowl.")
    assert "red block" in p1 and "blue bowl" in p1
    p2 = _extract_robodojo_prompts("Pick up the top hat and the first aid kit.")
    assert "top hat" in p2 and "first aid kit" in p2

    # 4. Per-joint stall guard: delayed PD tracking succeeds; blocked joint triggers arm_stalled + hold!
    class _StallEnv:
        def __init__(self, blocked: bool) -> None:
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.blocked = blocked
            self.last_cmd_q = None

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([1.0], dtype=np.float64),
                    "right_ee_joint_state": np.array([1.0], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {"cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}},
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            cmd = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.last_cmd_q = cmd.copy()
            if not self.blocked:
                # Realistic PD lag (moves 45% toward command each tick -> must NOT false-trigger stall!)
                self.q["left"] = self.q["left"] + 0.45 * (cmd - self.q["left"])

    # Case A: delayed PD tracking completes cleanly without false stall
    env_pd = _StallEnv(blocked=False)
    ex_pd = RoboDojoRealtimeExecutor(
        env=env_pd, task_name="t", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=SceneTableManager(), use_curobo=False, enable_stereo_rebind=False,
    )
    ex_pd._obs = env_pd.get_obs()
    ex_pd._kin_map = {"left": env_pd.kin_l, "right": env_pd.kin_r}
    ex_pd._push_frame()
    long_path = np.vstack([NEUTRAL_TOP_DOWN_Q, NEUTRAL_TOP_DOWN_Q + np.array([1.5, 0, 0, 0, 0, 0])])
    _, _, fault_pd = asyncio.run(ex_pd._play_joint_path("left", long_path, grip_target=None, profile="normal", cancel_ev=asyncio.Event()))
    assert fault_pd is None

    # Case B: genuinely blocked joint triggers arm_stalled early AND sends measured-position hold!
    env_blk = _StallEnv(blocked=True)
    ex_blk = RoboDojoRealtimeExecutor(
        env=env_blk, task_name="t", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=SceneTableManager(), use_curobo=False, enable_stereo_rebind=False,
    )
    ex_blk._obs = env_blk.get_obs()
    ex_blk._kin_map = {"left": env_blk.kin_l, "right": env_blk.kin_r}
    ex_blk._push_frame()
    steps_blk, _, fault_blk = asyncio.run(ex_blk._play_joint_path("left", long_path, grip_target=None, profile="normal", cancel_ev=asyncio.Event()))
    assert fault_blk == "arm_stalled" and steps_blk < 25
    assert np.allclose(env_blk.last_cmd_q, env_blk.q["left"], atol=1e-5)


def test_v9_press_spring_depress_place_loaded_tilt_thin_slip_and_query_dedup():
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_perception import encode_png
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    # 1. Default EvidenceAdmission max_evidence_age_s remains 120.0 (zero impact on LIBERO/RoboSuite!)
    assert EvidenceAdmission().max_evidence_age_s == 120.0
    assert build_system_prompt() == SYSTEM_PROMPT

    # 2. `press` depress stage tolerates spring vertical resistance (22mm shy of depress_z) when XY<=25mm & depressed>=5mm,
    #    but REJECTS zero vertical depression or XY drift >25mm!
    class _SpringButtonEnv:
        def __init__(self, *, z_floor: float, xy_drift: float = 0.0) -> None:
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.z_floor = z_floor
            self.xy_drift = xy_drift

        def get_obs(self):
            fl_l, R_l, g_l, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            # Clamp grasp Z at z_floor (simulating physical spring button bottoming out) + optional XY drift
            fl_out = fl_l.copy()
            if g_l[2] < self.z_floor:
                fl_out[2] += (self.z_floor - g_l[2])
            fl_out[0] += self.xy_drift
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([0.0], dtype=np.float64),
                    "right_ee_joint_state": np.array([1.0], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_out, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {"cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}},
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    btn = SceneElement(
        obj_id=1, incarnation=1, label="red button",
        center_xyz=(-0.15, -0.10, 0.790), rim_xyz=(-0.15, -0.10, 0.815),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.815),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    # Case A: spring stops 22mm shy of depress_z=0.783 (at 0.802, which is 5mm below contact_z=0.807) -> MUST SUCCEED!
    env_ok = _SpringButtonEnv(z_floor=0.800)
    mgr_ok = SceneTableManager()
    mgr_ok.update_element_in_place(1, btn, frame_seq=1, t=0.0)
    ex_ok = RoboDojoRealtimeExecutor(
        env=env_ok, task_name="press_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_ok, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_ok._obs = env_ok.get_obs()
    ex_ok._kin_map = {"left": env_ok.kin_l, "right": env_ok.kin_r}
    ex_ok._latched_grip["left"] = 0.0
    ex_ok._push_frame()
    snap_ok = mgr_ok.current()
    adm_press = EvidenceAdmission().admit(parse_line("press o1:1 1"), plan_snapshot=snap_ok, live_snapshot=snap_ok, live_proprio=None, now_t=0.5)
    rec_press_ok = asyncio.run(ex_ok.execute_admitted(adm_press, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_press_ok.ok is True, f"spring press should pass: {rec_press_ok.detail}"

    # Case B: zero vertical depression past unpressed contact (z_floor=0.837 = contact_z) -> MUST FAIL arrival_error!
    env_nodown = _SpringButtonEnv(z_floor=0.837)
    mgr_nd = SceneTableManager()
    mgr_nd.update_element_in_place(1, btn, frame_seq=1, t=0.0)
    ex_nd = RoboDojoRealtimeExecutor(
        env=env_nodown, task_name="press_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_nd, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_nd._obs = env_nodown.get_obs()
    ex_nd._kin_map = {"left": env_nodown.kin_l, "right": env_nodown.kin_r}
    ex_nd._latched_grip["left"] = 0.0
    ex_nd._push_frame()
    snap_nd = mgr_nd.current()
    adm_nd = EvidenceAdmission().admit(parse_line("press o1:1 1"), plan_snapshot=snap_nd, live_snapshot=snap_nd, live_proprio=None, now_t=0.5)
    rec_nd = asyncio.run(ex_nd.execute_admitted(adm_nd, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_nd.ok is False and rec_nd.fault_code == "arrival_error"

    # 3. `place` loaded radial-tilt fallback recovers upright edge reach, AND never stacks extra tilt onto a 70deg side grasp!
    kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
    # Tabletop pose (0.15, 0.05, 0.79): exact upright pitch=0 fails IK on right arm, while bounded 6deg radial tilt succeeds!
    edge_xyz = (0.15, 0.05, 0.79)
    fp0 = grasp_values_to_flange_pose(*edge_xyz, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    R0 = quat_wxyz_to_matrix(fp0[3:7])
    assert kin_r.solve_ik(edge_xyz, R0, NEUTRAL_TOP_DOWN_Q).ok is False
    assert kin_r.solve_ik_with_radial_tilt(edge_xyz, R0, NEUTRAL_TOP_DOWN_Q, tilt_angles_deg=(6.0, 12.0, 14.0)).ok is True
    env_pl = _SpringButtonEnv(z_floor=0.70)
    mgr_pl = SceneTableManager()
    ex_pl = RoboDojoRealtimeExecutor(
        env=env_pl, task_name="place_tilt_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_pl, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_pl._obs = env_pl.get_obs()
    ex_pl._kin_map = {"left": env_pl.kin_l, "right": env_pl.kin_r}
    ex_pl._active_arm = "right"
    ex_pl._arm_held["right"] = True
    ex_pl._arm_held_ref["right"] = "o2:1"
    ex_pl._arm_zero_echo_hold["right"] = True
    ex_pl._latched_grip["right"] = 0.0
    ex_pl._push_frame()
    snap_pl = mgr_pl.current()
    cmd_pl = parse_line(f"place {edge_xyz[0]:.3f} {edge_xyz[1]:.3f} {edge_xyz[2]:.3f}")
    adm_pl = EvidenceAdmission().admit(cmd_pl, plan_snapshot=snap_pl, live_snapshot=snap_pl, live_proprio=None, now_t=0.5)
    rec_pl = asyncio.run(ex_pl.execute_admitted(adm_pl, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pl.ok is True and ex_pl._arm_held["right"] is False, f"loaded radial-tilt place failed: {rec_pl.detail}"

    # Already side-tilted arm (pitch=70deg) MUST NOT trigger radial tilt fallback when upright/side IK fails!
    ex_pl._arm_held["right"] = True
    ex_pl._arm_held_ref["right"] = "o2:1"
    ex_pl._arm_pitch_deg["right"] = 70.0
    ex_pl._latched_grip["right"] = 0.0
    cmd_pl_far = parse_line("place -0.55 -0.20 0.80")
    adm_pl_far = EvidenceAdmission().admit(cmd_pl_far, plan_snapshot=snap_pl, live_snapshot=snap_pl, live_proprio=None, now_t=0.5)
    rec_pl_far = asyncio.run(ex_pl.execute_admitted(adm_pl_far, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pl_far.ok is False and rec_pl_far.fault_code == "ik_plan_fail"

    # 4. Thin-object mid-lift zero-echo slip promotes to _arm_zero_echo_hold=True on Spotter PASS (once), aborts on FAIL!
    class _ThinSlipEnv(_SpringButtonEnv):
        def get_obs(self):
            obs = super().get_obs()
            obs["state"]["left_ee_joint_state"] = np.array([0.0], dtype=np.float64)
            obs["vision"]["cam_left_wrist"] = {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}
            return obs

    for verdict_ret, expect_fault in (("PASS", None), ("FAIL", "proprio_slip")):
        spot_calls = []
        env_sl = _ThinSlipEnv(z_floor=0.70)
        ex_sl = RoboDojoRealtimeExecutor(
            env=env_sl, task_name="coin_test", layout_id=0, sam3_url="", clock=SessionClock(),
            ring=ObservationRing(), scene_mgr=SceneTableManager(), use_curobo=False, enable_stereo_rebind=False,
            spotter_fn=lambda arm, intent, h, w: (spot_calls.append(intent), (verdict_ret, "ok"))[1],
        )
        ex_sl._obs = env_sl.get_obs()
        ex_sl._kin_map = {"left": env_sl.kin_l, "right": env_sl.kin_r}
        ex_sl._arm_held["left"] = True
        ex_sl._arm_held_ref["left"] = "o1:1"
        ex_sl._arm_held_extent_z["left"] = 0.015
        ex_sl._arm_zero_echo_hold["left"] = False
        ex_sl._arm_slip_verified["left"] = False
        ex_sl._latched_grip["left"] = 0.0
        ex_sl._push_frame()
        path_sl = np.vstack([NEUTRAL_TOP_DOWN_Q, NEUTRAL_TOP_DOWN_Q + np.array([0.35, 0, 0, 0, 0, 0])])
        _, _, flt = asyncio.run(ex_sl._play_joint_path("left", path_sl, grip_target=None, profile="slow", cancel_ev=asyncio.Event()))
        assert flt == expect_fault, f"verdict={verdict_ret} got fault={flt}"
        assert len(spot_calls) == 1 and "in-transit" in spot_calls[0]
        if verdict_ret == "PASS":
            assert ex_sl._arm_zero_echo_hold["left"] is True and ex_sl._arm_held["left"] is True
        else:
            assert ex_sl._arm_held["left"] is False

    # 5. Repeated failed `query` blocked on 2nd identical attempt, cleared after physical mutation!
    query_calls: list[str] = []

    class _ProvQ:
        def __init__(self):
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            self.n += 1
            if self.n == 1:
                yield 'query "target outline"\n'
            elif self.n == 2:
                yield 'query "Target   Outline"\n'
            elif self.n == 3:
                yield "wait 5\n"
            elif self.n == 4:
                yield 'query "target outline"\n'
            else:
                yield 'done "ok"\n'

    class _ExecQ:
        def __init__(self, snap, clock):
            self._snap, self._clock = snap, clock

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, 0, self._clock.now())
        def remaining_steps(self): return 100
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_query(self, p):
            query_calls.append(p)
            return f"no mask for {p!r}"
        async def refresh_scene_ref(self, r): return "ok"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            return ActionReceipt(ok=True, status="completed", steps_executed=5, finished_t=self._clock.now())

    clk_q = SessionClock()
    ring_q = ObservationRing()
    from streamrua.envs.robodojo_perception import encode_png
    png_q = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring_q.push(t=0.0, sim_step=0, agentview_png=png_q, wrist_png=png_q)
    snap_q = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
    brain_q = StreamRUABrain(
        provider=_ProvQ(), decider=None, ring=ring_q, executor=_ExecQ(snap_q, clk_q),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk_q,
        config=BrainConfig(max_turns=6, thinking_policy="off", enable_replan_watch=False, verify_done=False),
    )
    res_q = asyncio.run(brain_q.run("push T"))
    assert res_q.status == "done"
    # Turn 1 ran SAM3, Turn 2 was blocked (0 SAM3 calls!), Turn 3 mutated (wait 5), Turn 4 allowed re-query!
    assert len(query_calls) == 2
    assert any(t.extra.get("status") == "repeat_query_skipped" for t in res_q.timings)


def test_v10_adaptive_fault_wakeup_nogain_guard_handover_and_narrow_cup_pick():
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_perception import encode_png
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    # 1. `_had_fault_prev_turn` MUST survive into `_thinking_for_turn` on the next turn under `adaptive`,
    #    while `thinking_policy="off"` stays strictly `"off"` (zero impact on LIBERO/RoboSuite)!
    seen_thinking: list[str] = []

    class _ProvAdapt:
        def __init__(self):
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            seen_thinking.append(str(thinking_mode))
            self.n += 1
            if self.n == 1:
                yield "move 0.0 0.0 0.90 normal\n"
            elif self.n == 2:
                yield "move 0.1 0.0 0.90 normal\n"  # fails -> MUST wake thinking='low' on Turn 3!
            elif self.n == 3:
                yield "move 0.0 0.0 0.90 normal\n"  # succeeds -> Turn 4 should go back to 'off'!
            else:
                yield 'done "ok"\n'

    class _ExecAdapt:
        def __init__(self, snap, clock):
            self._snap, self._clock = snap, clock
            self.calls = 0

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, self.calls, self._clock.now())
        def active_held_grasp_offset_xy(self): return (0.0, 0.0)
        def remaining_steps(self): return 200
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_query(self, p): return "ok"
        async def refresh_scene_ref(self, r): return "ok"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            self.calls += 1
            if self.calls == 2:
                return ActionReceipt(ok=False, status="fault", fault_code="ik_plan_fail", detail="blocked", steps_executed=0, finished_t=self._clock.now())
            return ActionReceipt(ok=True, status="completed", steps_executed=10, finished_t=self._clock.now())

    clk1 = SessionClock()
    ring1 = ObservationRing()
    png1 = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring1.push(t=0.0, sim_step=0, agentview_png=png1, wrist_png=png1)
    snap1 = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
    br_ad = StreamRUABrain(
        provider=_ProvAdapt(), decider=None, ring=ring1, executor=_ExecAdapt(snap1, clk1),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk1,
        config=BrainConfig(max_turns=5, thinking_policy="adaptive", enable_replan_watch=False, verify_done=False, enable_no_gain_guard=True),
    )
    res_ad = asyncio.run(br_ad.run("test adaptive fault wakeup"))
    assert res_ad.status == "done"
    # T1='low', T2='off' (clean move), T3='low' (post-fault wakeup!!), T4='off' (clean recovery)
    assert seen_thinking[:4] == ["low", "off", "low", "off"], f"unexpected thinking trace: {seen_thinking}"

    # Verify default BrainConfig keeps enable_no_gain_guard=False and thinking_policy="off" strictly "off"
    assert BrainConfig().enable_no_gain_guard is False
    seen_thinking.clear()
    br_off = StreamRUABrain(
        provider=_ProvAdapt(), decider=None, ring=ring1, executor=_ExecAdapt(snap1, clk1),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk1,
        config=BrainConfig(max_turns=5, thinking_policy="off", enable_replan_watch=False, verify_done=False),
    )
    asyncio.run(br_off.run("test off parity"))
    assert all(m == "off" for m in seen_thinking)

    # 2. No-gain guard: 1-step zero-displacement move loop wakes thinking='low' & exits stuck; wait is NEVER blocked!
    class _ProvNoOp:
        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            yield "move 0.000 0.000 0.900 slow\n"

    class _ExecNoOp(_ExecAdapt):
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            self.calls += 1
            ring1.push(t=float(self.calls), sim_step=self.calls, agentview_png=png1, wrist_png=png1)
            return ActionReceipt(ok=True, status="completed", steps_executed=1, finished_t=self._clock.now())

    br_noop = StreamRUABrain(
        provider=_ProvNoOp(), decider=None, ring=ring1, executor=_ExecNoOp(snap1, clk1),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk1,
        config=BrainConfig(max_turns=10, thinking_policy="adaptive", enable_replan_watch=False, verify_done=False, enable_no_gain_guard=True),
    )
    res_noop = asyncio.run(br_noop.run("noop loop"))
    assert res_noop.status == "stuck" and res_noop.turns <= 5

    wait_think: list[str] = []

    class _ProvWait:
        def __init__(self):
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            wait_think.append(str(thinking_mode))
            self.n += 1
            if self.n <= 4:
                yield "wait 20\n"
            else:
                yield 'done "ok"\n'

    br_wait = StreamRUABrain(
        provider=_ProvWait(), decider=None, ring=ring1, executor=_ExecAdapt(snap1, clk1),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk1,
        config=BrainConfig(max_turns=6, thinking_policy="adaptive", enable_replan_watch=False, verify_done=False, enable_no_gain_guard=True),
    )
    res_wait = asyncio.run(br_wait.run("wait loop"))
    assert res_wait.status == "done"  # wait was NEVER blocked or aborted as stuck!
    assert wait_think[3] == "low"     # Turn 4 woke up low reasoning after 3 consecutive waits!

    # 3. Handover: receiver blocking center gets retracted first, 9-spot staging succeeds, thin item passes 3-state Spotter,
    #    AND insufficient remaining budget aborts cleanly BEFORE release keeping giver held_ref!
    class _HandoverEnv:
        def __init__(self, *, grip_norm_rec: float = 0.25) -> None:
            self.step_lim = 300
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            fp_blk = grasp_values_to_flange_pose(0.05, -0.10, 0.86, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
            q_r_blk = self.kin_r.solve_ik([0.05, -0.10, 0.86], quat_wxyz_to_matrix(fp_blk[3:7]), NEUTRAL_TOP_DOWN_Q).q
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": q_r_blk}
            self.grip_norm_rec = grip_norm_rec

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([0.25], dtype=np.float64),
                    "right_ee_joint_state": np.array([self.grip_norm_rec], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {
                    "cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_right_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                },
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    # Case A: Budget too short -> MUST abort BEFORE release keeping left holding o1:1!
    env_hb = _HandoverEnv(grip_norm_rec=0.25)
    env_hb.step_lim = 35
    mgr_hb = SceneTableManager()
    ex_hb = RoboDojoRealtimeExecutor(
        env=env_hb, task_name="ho_budget", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_hb, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_hb._obs = env_hb.get_obs()
    ex_hb._kin_map = {"left": env_hb.kin_l, "right": env_hb.kin_r}
    ex_hb._home_joints = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
    ex_hb._active_arm = "left"
    ex_hb._arm_held["left"] = True
    ex_hb._arm_held_ref["left"] = "o1:1"
    ex_hb._latched_grip["left"] = 0.0
    ex_hb._push_frame()
    adm_ho = EvidenceAdmission().admit(parse_line("handover"), plan_snapshot=mgr_hb.current(), live_snapshot=mgr_hb.current(), live_proprio=None, now_t=0.5)
    rec_hb = asyncio.run(ex_hb.execute_admitted(adm_ho, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_hb.ok is False and rec_hb.fault_code == "budget"
    assert ex_hb._arm_held["left"] is True and rec_hb.held_ref == "o1:1"

    # Case B: Receiver blocking center + thin zero-echo item -> retracts receiver, hands over cleanly in <180 steps!
    spot_ho = []
    env_ho = _HandoverEnv(grip_norm_rec=0.0)
    mgr_ho = SceneTableManager()
    ex_ho = RoboDojoRealtimeExecutor(
        env=env_ho, task_name="ho_ok", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_ho, use_curobo=False, enable_stereo_rebind=False,
        spotter_fn=lambda arm, intent, h, w: (spot_ho.append(intent), ("PASS", "coin held"))[1],
    )
    ex_ho._obs = env_ho.get_obs()
    ex_ho._kin_map = {"left": env_ho.kin_l, "right": env_ho.kin_r}
    ex_ho._home_joints = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
    ex_ho._active_arm = "left"
    ex_ho._arm_held["left"] = True
    ex_ho._arm_held_ref["left"] = "o1:1"
    ex_ho._arm_held_extent_z["left"] = 0.015
    ex_ho._latched_grip["left"] = 0.0
    ex_ho._push_frame()
    adm_ho2 = EvidenceAdmission().admit(parse_line("handover"), plan_snapshot=mgr_ho.current(), live_snapshot=mgr_ho.current(), live_proprio=None, now_t=0.5)
    rec_ho = asyncio.run(ex_ho.execute_admitted(adm_ho2, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_ho.ok is True, f"handover failed: {rec_ho.detail}"
    assert ex_ho._active_arm == "right" and ex_ho._arm_held["right"] is True and ex_ho._arm_held["left"] is False
    assert len(spot_ho) == 1 and rec_ho.steps_executed < 190

    # 4. Narrow cup (6cm) uses top grasp under `pick`, while wide bowl (even occluded 7cm) uses rim grasp!
    env_cup = _HandoverEnv(grip_norm_rec=0.25)
    env_cup.q["right"] = NEUTRAL_TOP_DOWN_Q.copy()
    mgr_cup = SceneTableManager()
    narrow_cup = SceneElement(
        obj_id=1, incarnation=1, label="yellow cup",
        center_xyz=(-0.15, -0.10, 0.795), rim_xyz=(-0.15, -0.10, 0.825),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.825),  # 6cm span <= 8.2cm
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    mgr_cup.update_element_in_place(1, narrow_cup, frame_seq=1, t=0.0)
    ex_cup = RoboDojoRealtimeExecutor(
        env=env_cup, task_name="cup_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_cup, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_cup._obs = env_cup.get_obs()
    ex_cup._kin_map = {"left": env_cup.kin_l, "right": env_cup.kin_r}
    ex_cup._push_frame()
    snap_cup = mgr_cup.current()
    adm_cup = EvidenceAdmission().admit(parse_line("pick o1:1"), plan_snapshot=snap_cup, live_snapshot=snap_cup, live_proprio=None, now_t=0.5)
    rec_cup = asyncio.run(ex_cup.execute_admitted(adm_cup, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_cup.ok is True and rec_cup.detail.startswith("pick_top(left)"), f"narrow cup should use pick_top(left): {rec_cup.detail}"

    # Occluded bowl (even 7cm span) MUST still use rim grasp (`pick_rim(left)`)!
    ex_cup._clear_arm_held("left")
    occ_bowl = SceneElement(
        obj_id=2, incarnation=1, label="bowl",
        center_xyz=(-0.15, -0.10, 0.795), rim_xyz=(-0.15, -0.10, 0.825),
        bbox_min=(-0.185, -0.135, 0.765), bbox_max=(-0.115, -0.065, 0.825),
        score=0.95, measured_t=0.0, snapshot_seq=2,
    )
    mgr_cup.update_element_in_place(2, occ_bowl, frame_seq=2, t=1.0)
    snap_bowl = mgr_cup.current()
    adm_bowl = EvidenceAdmission().admit(parse_line("pick o2:1"), plan_snapshot=snap_bowl, live_snapshot=snap_bowl, live_proprio=None, now_t=1.5)
    rec_bowl = asyncio.run(ex_cup.execute_admitted(adm_bowl, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_bowl.ok is True and rec_bowl.detail.startswith("pick_rim(left)"), f"bowl should use pick_rim: {rec_bowl.detail}"


def test_v11_radial_pick_contact_place_grasp_z_and_query_guard():
    """Verify v11 Codex-approved fixes:
    1. _check_arrival fails closed when _ee_pose is None.
    2. _robodojo_top_grasp_z uses ARX-X5 deeper grasp for tabletop solids while keeping tall vessels high + bounded stepdown.
    3. pick_top radial-tilt fallback recovers upright-unreachable tabletop edge pose and preserves achieved tilt.
    4. place physical contact-seating gate requires measured multi-step downward resistance (accepts seated egg/pen, rejects mid-air stop!).
    5. Thin-object slip check triggers on small initial grasp norm (<=0.08) even when monocular extent_z > 0.025.
    6. brain.py pure-query streak + 'updated existing badge' + obj_id-based no-gain guard (100% gated by enable_no_gain_guard=True).
    """
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_perception import encode_png
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    class _V11Env:
        def __init__(self, *, z_floor: float = 0.70, grip_l: float = 0.30, grip_r: float = 0.30, drop_pose: bool = False) -> None:
            self.step_lim = 300
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.z_floor = z_floor
            self.grip = {"left": grip_l, "right": grip_r}
            self.drop_pose = drop_pose

        def get_obs(self):
            fl_l, R_l, g_l, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, g_r, _, _ = self.kin_r.fk(self.q["right"])
            fl_lo = fl_l.copy()
            if g_l[2] < self.z_floor:
                fl_lo[2] += (self.z_floor - g_l[2])
            fl_ro = fl_r.copy()
            if g_r[2] < self.z_floor:
                fl_ro[2] += (self.z_floor - g_r[2])
            st = {
                "left_arm_joint_state": self.q["left"].copy(),
                "right_arm_joint_state": self.q["right"].copy(),
                "left_ee_joint_state": np.array([self.grip["left"]], dtype=np.float64),
                "right_ee_joint_state": np.array([self.grip["right"]], dtype=np.float64),
                "left_ee_pose": np.array([], dtype=np.float64) if self.drop_pose else np.concatenate([fl_lo, matrix_to_quat_wxyz(R_l)]),
                "right_ee_pose": np.concatenate([fl_ro, matrix_to_quat_wxyz(R_r)]),
            }
            return {
                "state": st,
                "vision": {
                    "cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_left_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                },
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    # 1. Fail-closed _check_arrival on missing pose
    env_miss = _V11Env(drop_pose=True)
    ex_miss = RoboDojoRealtimeExecutor(
        env=env_miss, task_name="t", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=SceneTableManager(), use_curobo=False, enable_stereo_rebind=False,
    )
    ex_miss._obs = env_miss.get_obs()
    ok_arr, _, _, msg_arr = ex_miss._check_arrival("left", np.array([0, 0, 0.8, 1, 0, 0, 0], dtype=np.float64), strict=True)
    assert ok_arr is False and "missing_ee_pose" in msg_arr

    # 2. _robodojo_top_grasp_z: low solid vs tall bottle vs stepdown
    disc_mono = SceneElement(
        obj_id=1, incarnation=1, label="wooden disc",
        center_xyz=(-0.15, -0.10, 0.792), rim_xyz=(-0.15, -0.10, 0.792),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.820),
        score=0.95, measured_t=0.0, snapshot_seq=1, provenance="head_mono",
    )
    tall_bottle = SceneElement(
        obj_id=2, incarnation=1, label="water bottle",
        center_xyz=(-0.15, -0.10, 0.840), rim_xyz=(-0.15, -0.10, 0.915),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.915),
        score=0.95, measured_t=0.0, snapshot_seq=1, provenance="head_mono",
    )
    gz_disc = ex_miss._robodojo_top_grasp_z(disc_mono, 0.801)
    gz_bot = ex_miss._robodojo_top_grasp_z(tall_bottle, 0.887)
    assert gz_disc <= 0.785, f"monocular flat disc should grasp deeper than 0.801, got {gz_disc}"
    assert abs(gz_bot - 0.887) < 1e-4, f"tall bottle must preserve upper-body grasp, got {gz_bot}"
    ex_miss._empty_grasp_z_stepdown[1] = 0.010
    assert ex_miss._robodojo_top_grasp_z(disc_mono, 0.801) < gz_disc

    # 3. pick_top radial-tilt fallback recovers upright-unreachable tabletop edge pose (-0.15, +0.05, 0.782)
    env_rt = _V11Env(grip_l=0.35)
    mgr_rt = SceneTableManager()
    edge_blk = SceneElement(
        obj_id=3, incarnation=1, label="red block",
        center_xyz=(-0.15, 0.05, 0.782), rim_xyz=(-0.15, 0.05, 0.782),
        bbox_min=(-0.17, 0.03, 0.765), bbox_max=(-0.13, 0.07, 0.800),
        score=0.95, measured_t=0.0, snapshot_seq=1, provenance="stereo_verified",
    )
    mgr_rt.update_element_in_place(3, edge_blk, frame_seq=1, t=0.0)
    ex_rt = RoboDojoRealtimeExecutor(
        env=env_rt, task_name="pick_tilt_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_rt, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_rt._obs = env_rt.get_obs()
    ex_rt._kin_map = {"left": env_rt.kin_l, "right": env_rt.kin_r}
    ex_rt._push_frame()
    snap_rt = mgr_rt.current()
    adm_rt = EvidenceAdmission().admit(parse_line("pick o3:1"), plan_snapshot=snap_rt, live_snapshot=snap_rt, live_proprio=None, now_t=0.5)
    rec_rt = asyncio.run(ex_rt.execute_admitted(adm_rt, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_rt.ok is True, f"radial-tilt pick_top should recover edge pose: {rec_rt.detail}"
    assert ex_rt._arm_held["left"] is True and (abs(ex_rt._arm_pitch_deg["left"]) > 1.0 or abs(ex_rt._arm_roll_deg["left"]) > 1.0)

    # 4. place physical contact-seating gate: accepts seated egg (35mm physical Z resistance), rejects unresisted mid-air stop
    env_egg = _V11Env(z_floor=0.835, grip_l=0.25)
    mgr_egg = SceneTableManager()
    holder = SceneElement(
        obj_id=5, incarnation=1, label="egg holder",
        center_xyz=(-0.15, -0.10, 0.785), rim_xyz=(-0.15, -0.10, 0.805),
        bbox_min=(-0.22, -0.16, 0.765), bbox_max=(-0.08, -0.04, 0.805),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    mgr_egg.update_element_in_place(5, holder, frame_seq=1, t=0.0)
    ex_egg = RoboDojoRealtimeExecutor(
        env=env_egg, task_name="egg_place_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_egg, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_egg._obs = env_egg.get_obs()
    ex_egg._kin_map = {"left": env_egg.kin_l, "right": env_egg.kin_r}
    ex_egg._active_arm = "left"
    ex_egg._arm_held["left"] = True
    ex_egg._arm_held_ref["left"] = "o3:1"
    ex_egg._arm_held_extent_z["left"] = 0.045
    ex_egg._latched_grip["left"] = 0.0
    ex_egg._push_frame()
    snap_egg = mgr_egg.current()
    adm_pl_egg = EvidenceAdmission().admit(parse_line("place o5:1"), plan_snapshot=snap_egg, live_snapshot=snap_egg, live_proprio=None, now_t=0.5)
    rec_pl_egg = asyncio.run(ex_egg.execute_admitted(adm_pl_egg, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pl_egg.ok is True and ex_egg._arm_held["left"] is False, f"contact-seated egg place should release: {rec_pl_egg.detail}"

    # 5. Thin-object slip check triggers on init_norm <= 0.08 even when monocular extent_z = 0.045
    spot_calls = []
    env_thin = _V11Env(grip_l=0.0)
    ex_thin = RoboDojoRealtimeExecutor(
        env=env_thin, task_name="thin_norm_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=SceneTableManager(), use_curobo=False, enable_stereo_rebind=False,
        spotter_fn=lambda arm, intent, h, w: (spot_calls.append(intent), ("PASS", "coin held"))[1],
    )
    ex_thin._obs = env_thin.get_obs()
    ex_thin._kin_map = {"left": env_thin.kin_l, "right": env_thin.kin_r}
    ex_thin._arm_held["left"] = True
    ex_thin._arm_held_ref["left"] = "o2:1"
    ex_thin._arm_held_extent_z["left"] = 0.045  # monocular overestimate > 0.025!
    ex_thin._arm_grasp_init_norm["left"] = 0.016  # thin coin grasp!
    ex_thin._latched_grip["left"] = 0.0
    ex_thin._push_frame()
    path_thin = np.vstack([NEUTRAL_TOP_DOWN_Q, NEUTRAL_TOP_DOWN_Q + np.array([0.35, 0, 0, 0, 0, 0])])
    _, _, flt_thin = asyncio.run(ex_thin._play_joint_path("left", path_thin, grip_target=None, profile="slow", cancel_ev=asyncio.Event()))
    assert flt_thin is None and len(spot_calls) == 1 and ex_thin._arm_zero_echo_hold["left"] is True

    # 6. brain.py pure-query streak & 'updated existing badge' guard (gated by enable_no_gain_guard=True)
    q_calls: list[str] = []

    class _ProvSpam:
        def __init__(self):
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            self.n += 1
            phrases = ["bolt", "peg", "screw", "nut", "pin", "washer"]
            if self.n <= len(phrases):
                yield f'query "{phrases[self.n - 1]}"\n'
            else:
                yield 'done "ok"\n'

    class _ExecSpam:
        def __init__(self, snap, clock):
            self._snap, self._clock = snap, clock

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, 0, self._clock.now())
        def remaining_steps(self): return 100
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_query(self, p):
            q_calls.append(p)
            return f"updated existing badge(s) (1 mask(s)) for {p!r}"

    clk_sp = SessionClock()
    ring_sp = ObservationRing()
    png_sp = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring_sp.push(t=0.0, sim_step=0, agentview_png=png_sp, wrist_png=png_sp)
    mgr_sp = SceneTableManager()
    mgr_sp.update_element_in_place(1, disc_mono, frame_seq=1, t=0.0)
    brain_sp = StreamRUABrain(
        provider=_ProvSpam(), decider=None, ring=ring_sp, executor=_ExecSpam(mgr_sp.current(), clk_sp),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk_sp,
        config=BrainConfig(max_turns=8, thinking_policy="off", enable_replan_watch=False, verify_done=False, enable_early_done=False, enable_no_gain_guard=True),
    )
    asyncio.run(brain_sp.run("fasten screws"))
    assert len(q_calls) == 4, f"pure-query streak should block queries after 4 unproductive turns, got {q_calls}"


def test_v12_zero_spotter_rgb_depth_and_cone_ik():
    """Verify v12 Plan A three architectural pillars:
    1. Zero external Spotter VLM: _has_spotter() is False without test hook; 2-frame positive wrist
       attachment commits HELD (zero_echo_wrist_verified_2frame); missing visual evidence returns
       explicit `uncertain_grasp` (NEVER falsely claiming HELD!); untouched table object -> `empty_grasp`.
    2. Pure-RGB Table-Plane-Calibrated Dense Metric Depth: IRLS 2D FOV scale field recovers <2mm
       tabletop residual, rejects <3/4 quadrant coverage, accepts clean tabletop objects as
       `rgb_depth_calibrated`, and REJECTS foreground-arm depth bleeding (`near_arm` or Δxy > 3.2cm)
       back to `monocular_prior`.
    3. Unified Bounded-Cone IK: `preflight_arm_chain` fails closed when `arm_kin is None`;
       `preflight_arm_chain_cone` recovers upright-unreachable edge poses using ONE fixed world-frame
       rotation derived once at `waypoints[contact_idx]`.
    """
    from streamrua.envs.robodojo_kinematics import (
        matrix_to_quat_wxyz,
        preflight_arm_chain,
        preflight_arm_chain_cone,
        quat_wxyz_to_matrix,
    )
    from streamrua.envs.robodojo_perception import (
        HEAD_CAM,
        _get_head_table_grid,
        calibrate_head_depth_to_table,
        ground_head_mask_to_3d,
        world_to_pixel,
    )
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    # --- Pillar 3: Unified Bounded-Cone IK & fail-closed preflight_arm_chain ---
    wp_hover = {"x": -0.15, "y": 0.05, "z": 0.865, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
    wp_grasp = {"x": -0.15, "y": 0.05, "z": 0.785, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
    wp_lift = {"x": -0.15, "y": 0.05, "z": 0.875, "pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
    ok_none, _, why_none = preflight_arm_chain(None, NEUTRAL_TOP_DOWN_Q, [(wp_grasp, True)], None)
    assert ok_none is False and why_none == "no_kin", f"arm_kin=None must fail closed: {ok_none}, {why_none}"

    kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
    ok_cone, _, wps_out, theta_out, why_cone = preflight_arm_chain_cone(
        kin_l,
        NEUTRAL_TOP_DOWN_Q,
        [(wp_hover, False), (wp_grasp, True), (wp_lift, False)],
        None,
        contact_idx=1,
        tilt_angles_deg=(0.0, 6.0, 10.0, 14.0, 18.0),
    )
    assert ok_cone is True and theta_out > 0.0 and len(wps_out) == 3, f"cone IK should recover edge chain: {ok_cone}, {theta_out}, {why_cone}"
    # Exact single shared orientation across all 3 waypoints (hover == grasp == lift)!
    for k in ("pitch_deg", "roll_deg", "yaw_deg"):
        assert abs(wps_out[0][k] - wps_out[1][k]) < 1e-6 and abs(wps_out[1][k] - wps_out[2][k]) < 1e-6

    # --- Pillar 2: Pure-RGB Table-Plane-Calibrated Dense Metric Depth + Arm-Bleed Rejection ---
    grid = _get_head_table_grid()
    dx_c, dy_c, s_z = grid["dx_c"], grid["dy_c"], grid["s_z"]
    # Synthetic Camera-Z depth with smooth quadratic FOV distortion (simulating Depth-Anything-V2)
    true_scale = 0.84 + 0.06 * dx_c - 0.04 * dy_c + 0.03 * dx_c * dx_c - 0.02 * dy_c * dy_c
    raw_depth = np.where(s_z > 0.1, s_z / true_scale, 2.0).astype(np.float32)

    # 2a. Quadrant coverage gate: masking out >=2 quadrants must fail calibration cleanly
    ex_half = np.zeros((IMG_H, IMG_W), dtype=bool)
    ex_half[grid["pw_x"] < 0.05] = True
    assert calibrate_head_depth_to_table(raw_depth, exclude_mask=ex_half) is None, "should reject <3/4 quadrant coverage"

    # 2b. Clean tabletop calibration achieves <2mm residual
    cal_res = calibrate_head_depth_to_table(raw_depth)
    assert cal_res is not None
    z_cal, med_err_mm = cal_res
    assert med_err_mm < 2.0, f"expected <2mm tabletop residual, got {med_err_mm:.3f}mm"

    # 2c. Clean 6cm cube resting on tabletop at (-0.12, -0.04) -> accepted as rgb_depth_calibrated!
    # Build pixel mask & matching depth for a 6cm cube
    u_bot, v_bot = world_to_pixel(HEAD_CAM, [-0.12, -0.065, TABLE_SURFACE_Z])
    u_top, v_top = world_to_pixel(HEAD_CAM, [-0.12, -0.04, TABLE_SURFACE_Z + 0.060])
    m_obj = np.zeros((IMG_H, IMG_W), dtype=bool)
    x0, x1 = int(round(min(u_bot, u_top))) - 14, int(round(max(u_bot, u_top))) + 14
    y0, y1 = int(round(v_top)) - 4, int(round(v_bot)) + 2
    m_obj[y0:y1, x0:x1] = True
    z_cal_obj = z_cal.copy()
    # Set interior pixels to true Camera-Z of a 6cm tall block at y=-0.04 (linearly sloping z from table to table+0.06)
    o = grid["o"]
    ys_m, xs_m = np.nonzero(m_obj)
    # Approximate z_w of each mask pixel from top (table+0.06) to bottom (table)
    frac_top = np.clip((v_bot - ys_m) / max(1.0, v_bot - v_top), 0.0, 1.0)
    zw_pix = TABLE_SURFACE_Z + 0.060 * frac_top
    zc_pix = (zw_pix - o[2]) / grid["dw_z"][ys_m, xs_m]
    z_cal_obj[ys_m, xs_m] = zc_pix.astype(np.float32)

    g_clean = ground_head_mask_to_3d(
        m_obj, "wooden block", 0.92, (x0, y0, x1, y1),
        calibrated_depth_z=z_cal_obj, arm_pixels_uv=[(50.0, 50.0)],
    )
    assert g_clean is not None and g_clean["provenance"] == "rgb_depth_calibrated", f"expected rgb_depth_calibrated, got {g_clean}"
    assert 0.045 <= g_clean["est_h_m"] <= 0.070, f"calibrated height should track ~6cm block, got {g_clean['est_h_m']}"

    # 2d. Foreground-arm depth bleeding rejection (case 1: arm pixel within 24px -> falls back to monocular_prior)
    u_mc, v_mc = g_clean["centroid_uv"]
    g_near_arm = ground_head_mask_to_3d(
        m_obj, "wooden block", 0.92, (x0, y0, x1, y1),
        calibrated_depth_z=z_cal_obj, arm_pixels_uv=[(u_mc + 10.0, v_mc)],
    )
    assert g_near_arm is not None and g_near_arm["provenance"] == "monocular_prior"

    # 2e. Foreground-arm depth bleeding rejection (case 2: depth pulled 20cm closer toward camera -> Δxy/z_p15 fail -> monocular_prior!)
    z_cal_bleed = z_cal_obj.copy()
    z_cal_bleed[ys_m, xs_m] = np.maximum(0.25, z_cal_obj[ys_m, xs_m] - 0.18)
    g_bleed = ground_head_mask_to_3d(
        m_obj, "wooden block", 0.92, (x0, y0, x1, y1),
        calibrated_depth_z=z_cal_bleed, arm_pixels_uv=[],
    )
    assert g_bleed is not None and g_bleed["provenance"] == "monocular_prior", f"arm-bled depth must be rejected: {g_bleed}"

    # --- Pillar 1: Zero External Spotter VLM + 2-Frame Wrist Attachment + Explicit `uncertain_grasp` ---
    class _V12Env:
        def __init__(self) -> None:
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([0.0], dtype=np.float64),  # zero-echo thin object!
                    "right_ee_joint_state": np.array([0.0], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {
                    "cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_left_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                },
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    env12 = _V12Env()
    mgr12 = SceneTableManager()
    coin = SceneElement(
        obj_id=1, incarnation=1, label="gold coin",
        center_xyz=(-0.15, -0.10, 0.775), rim_xyz=(-0.15, -0.10, 0.775),
        bbox_min=(-0.165, -0.115, 0.765), bbox_max=(-0.135, -0.085, 0.785),
        score=0.95, measured_t=0.0, snapshot_seq=1, provenance="rgb_depth_calibrated",
    )
    mgr12.update_element_in_place(1, coin, frame_seq=1, t=0.0)
    ex12 = RoboDojoRealtimeExecutor(
        env=env12, task_name="v12_zero_spotter", layout_id=0, sam3_url="http://127.0.0.1:9999",
        clock=SessionClock(), ring=ObservationRing(), scene_mgr=mgr12,
        use_curobo=False, enable_stereo_rebind=False,
    )
    # 1a. External Spotter HTTP must be disabled by default
    assert ex12._has_spotter() is False
    ex12._obs = env12.get_obs()
    ex12._kin_map = {"left": env12.kin_l, "right": env12.kin_r}
    # Move left arm to tabletop grasp height so +22mm / +45mm lifts succeed cleanly
    fp_g = grasp_values_to_flange_pose(-0.15, -0.10, 0.785)
    ik_g = env12.kin_l.solve_ik(
        np.array([-0.15, -0.10, 0.785]),
        quat_wxyz_to_matrix(fp_g[3:7]),
        NEUTRAL_TOP_DOWN_Q,
    )
    assert ik_g.ok
    env12.q["left"] = ik_g.q.copy()
    ex12._obs = env12.get_obs()
    ex12._push_frame()

    # 1b. Positive 2-frame wrist attachment (duv = 8px <= 70px) -> commits HELD with zero Spotter!
    wrist_seq = iter([(True, (320.0, 340.0)), (True, (326.0, 345.0))])
    ex12._verify_wrist_attachment = lambda arm, lbl: next(wrist_seq)
    ok_2f, _, det_2f, flt_2f = asyncio.run(
        ex12._verify_grasp_three_state("left", obj_id=1, ref="o1:1", allow_uncertain_verify=True, intent_str="gold coin", cancel_ev=asyncio.Event())
    )
    assert ok_2f is True and flt_2f is None and "zero_echo_wrist_verified_2frame" in det_2f
    assert ex12._arm_held["left"] is True and ex12._arm_zero_echo_hold["left"] is True

    # 1c. Missing/occluded visual evidence (0/2 wrist hits, object NOT seen on table) -> MUST return `uncertain_grasp`, NEVER HELD!
    ex12._clear_arm_held("left")
    env12.q["left"] = ik_g.q.copy()
    ex12._obs = env12.get_obs()
    ex12._verify_wrist_attachment = lambda arm, lbl: (False, None)
    ex12._scan_head_sam3 = lambda labels, **kw: (SceneTableManager().current(), 0)
    ok_unc, _, det_unc, flt_unc = asyncio.run(
        ex12._verify_grasp_three_state("left", obj_id=1, ref="o1:1", allow_uncertain_verify=True, intent_str="gold coin", cancel_ev=asyncio.Event())
    )
    assert ok_unc is False and flt_unc == "uncertain_grasp" and ex12._arm_held["left"] is False, f"expected uncertain_grasp, got {ok_unc}, {flt_unc}, {det_unc}"

    # 1d. Object visibly untouched on table after lift -> MUST return `empty_grasp`!
    env12.q["left"] = ik_g.q.copy()
    ex12._obs = env12.get_obs()
    ex12._scan_head_sam3 = lambda labels, **kw: (mgr12.current(), 1)
    ok_emp, _, det_emp, flt_emp = asyncio.run(
        ex12._verify_grasp_three_state("left", obj_id=1, ref="o1:1", allow_uncertain_verify=True, intent_str="gold coin", cancel_ev=asyncio.Event())
    )
    assert ok_emp is False and flt_emp == "empty_grasp" and ex12._arm_held["left"] is False, f"expected empty_grasp, got {ok_emp}, {flt_emp}, {det_emp}"


def test_v13_pour_press_tip_readonly_guard_and_adaptive_mid():
    """Verify v13 Codex-reviewed surgical fixes:
    1. pour after side-grasp (pitch >= 55deg) no longer crashes with TypeError on X5A_JOINT_LIMITS[5][0/1].
    2. press depress gate uses exact flange-derived fingertip height tip_z (accepts genuine 5.6mm depress
       at grasp_z=0.794m / tip_z=0.7865m over z_top=0.793m; rejects laterally-off 22mm air-poke with warning).
    3. brain.py zero-step observe/inspect guard (gated by enable_no_gain_guard=True): warns after 2 consecutive
       zero-step turns, blocks repeated observe/inspect after 3, while still allowing inspecting a NEW ref!
    4. brain.py adaptive_mid thinking policy: Turn 1 -> high, normal turns -> low (never off), >=2 fault turns -> high.
    """
    import math
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz, quat_wxyz_to_matrix
    from streamrua.envs.robodojo_perception import encode_png
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    class _V13Env:
        def __init__(self, *, z_floor: float = 0.70, xy_shift: float = 0.0) -> None:
            self.step_lim = 300
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.z_floor = z_floor
            self.xy_shift = xy_shift

        def get_obs(self):
            fl_l, R_l, g_l, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, g_r, _, _ = self.kin_r.fk(self.q["right"])
            fl_lo = fl_l.copy()
            if g_l[2] < 0.797:
                fl_lo[0] += self.xy_shift
            if g_l[2] < self.z_floor:
                fl_lo[2] += (self.z_floor - g_l[2])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([0.45], dtype=np.float64),
                    "right_ee_joint_state": np.array([0.45], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_lo, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {
                    "cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_left_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                },
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    # 1. Pour after side-grasp (pitch=60deg) executes J6 roll cleanly without TypeError!
    env_p = _V13Env()
    mgr_p = SceneTableManager()
    vase = SceneElement(
        obj_id=2, incarnation=1, label="vase",
        center_xyz=(-0.10, -0.10, 0.80), rim_xyz=(-0.10, -0.10, 0.82),
        bbox_min=(-0.13, -0.13, 0.765), bbox_max=(-0.07, -0.07, 0.82),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    mgr_p.update_element_in_place(2, vase, frame_seq=1, t=0.0)
    ex_p = RoboDojoRealtimeExecutor(
        env=env_p, task_name="pour_test", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_p, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_p._obs = env_p.get_obs()
    ex_p._kin_map = {"left": env_p.kin_l, "right": env_p.kin_r}
    ex_p._active_arm = "left"
    ex_p._arm_held["left"] = True
    ex_p._arm_held_ref["left"] = "o1:1"
    ex_p._arm_pitch_deg["left"] = 60.0  # side-grasped cup -> triggers use_j6_pour branch!
    ex_p._push_frame()
    snap_p = mgr_p.current()
    adm_p = EvidenceAdmission().admit(parse_line("pour o2:1 100"), plan_snapshot=snap_p, live_snapshot=snap_p, live_proprio=None, now_t=0.5)
    rec_p = asyncio.run(ex_p.execute_admitted(adm_p, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_p.ok is True, f"side-grasp pour must not crash or fail: {rec_p}"

    # 2a. Press depress gate accepts genuine press (z_top=0.793, contact=0.799, z_floor=0.794 -> tip_z=0.7865 <= 0.791, drop=5mm, xy=0mm)!
    env_pr = _V13Env(z_floor=0.794, xy_shift=0.0)
    mgr_pr = SceneTableManager()
    btn = SceneElement(
        obj_id=5, incarnation=1, label="red button",
        center_xyz=(-0.15, -0.17, 0.779), rim_xyz=(-0.15, -0.17, 0.793),
        bbox_min=(-0.17, -0.19, 0.765), bbox_max=(-0.13, -0.15, 0.793),
        score=0.95, measured_t=0.0, snapshot_seq=1, provenance="stereo_verified",
    )
    mgr_pr.update_element_in_place(5, btn, frame_seq=1, t=0.0)
    ex_pr = RoboDojoRealtimeExecutor(
        env=env_pr, task_name="press_tip_ok", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_pr, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_pr._obs = env_pr.get_obs()
    ex_pr._kin_map = {"left": env_pr.kin_l, "right": env_pr.kin_r}
    ex_pr._latched_grip["left"] = 0.0
    ex_pr._push_frame()
    snap_pr = mgr_pr.current()
    adm_pr = EvidenceAdmission().admit(parse_line("press o5:1 1"), plan_snapshot=snap_pr, live_snapshot=snap_pr, live_proprio=None, now_t=0.5)
    rec_pr = asyncio.run(ex_pr.execute_admitted(adm_pr, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pr.ok is True, f"genuine fingertip button depress should succeed: {rec_pr}"

    # 2b. Press depress gate REJECTS off-center air poke (xy=24mm > 22mm) with non-double-click warning!
    env_air = _V13Env(z_floor=0.794, xy_shift=0.024)
    ex_air = RoboDojoRealtimeExecutor(
        env=env_air, task_name="press_air_reject", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_pr, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_air._obs = env_air.get_obs()
    ex_air._kin_map = {"left": env_air.kin_l, "right": env_air.kin_r}
    ex_air._latched_grip["left"] = 0.0
    ex_air._push_frame()
    rec_air = asyncio.run(ex_air.execute_admitted(adm_pr, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_air.ok is False and rec_air.fault_code == "arrival_error" and "inspect before pressing again" in rec_air.detail

    # 3 & 4. Read-only zero-step guard + adaptive_mid thinking policy
    seen_think: list[str] = []
    inspect_calls: list[str] = []

    class _ProvRO:
        def __init__(self):
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            self.n += 1
            seen_think.append(str(thinking_mode))
            script = [
                "inspect o5:1\n",  # T1 (high) -> allowed, streak=1
                "inspect o6:1\n",  # T2 (low)  -> allowed, streak=2 -> feedback + fault=True
                "inspect o5:1\n",  # T3 (high) -> allowed, streak=3 -> fault=True
                "inspect o6:1\n",  # T4 (high) -> BLOCKED (repeated zero-step inspect at streak>=3!)
                "inspect o7:1\n",  # T5 (high) -> NEW ref o7:1 is still ALLOWED (not blanket-banned)!
                'done "ok"\n',
            ]
            yield script[min(self.n - 1, len(script) - 1)]

    class _ExecRO:
        def __init__(self, snap, clock):
            self._snap, self._clock = snap, clock

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, 0, self._clock.now())
        def remaining_steps(self): return 100
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_ref(self, ref):
            inspect_calls.append(ref)
            return f"zoomed {ref}"

    clk_ro = SessionClock()
    ring_ro = ObservationRing()
    png_ro = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring_ro.push(t=0.0, sim_step=0, agentview_png=png_ro, wrist_png=png_ro)
    brain_ro = StreamRUABrain(
        provider=_ProvRO(), decider=None, ring=ring_ro, executor=_ExecRO(snap_pr, clk_ro),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk_ro,
        config=BrainConfig(
            max_turns=6,
            thinking_policy="adaptive",
            thinking_high_level="high",
            thinking_base_level="low",
            thinking_warmup_turns=1,
            enable_replan_watch=False,
            verify_done=False,
            enable_early_done=False,
            enable_no_gain_guard=True,
        ),
    )
    asyncio.run(brain_ro.run("press by number"))
    # T1=high (warmup), T2=high (post-closeup inspect), T3..T5=high (post-closeup / zero-step fault), never "off"
    assert seen_think[0] == "high" and seen_think[1] == "high" and seen_think[2] == "high" and "off" not in seen_think, f"adaptive modes wrong: {seen_think}"
    assert inspect_calls == ["o5:1", "o6:1", "o5:1", "o7:1"], f"T4 repeated o6:1 must be blocked while T5 fresh o7:1 is allowed: {inspect_calls}"


def test_v16_fixes_a_through_e():
    """Verify clean v16 promotion package (Fixes A–E on top of L1_motion):
    - Fix A: handover giver release succeeds under measured early gripper completion (s_op=2 < 6).
    - Fix B: press Stage-1 contact_z = z_top + 0.022 solves the exact o4:1 (z_top=0.798, physical stop tip_z=0.791) trace.
    - Fix C: consistent IK tolerance + wider place cone + Phase-4 vertical retreat strict_contact=False.
    - Fix D: `look o<id>:<inc>` DSL parsing.
    - Fix E: `adaptive_smart` thinking schedule (high on T1..4, post-fault, post-inspect/look; low on clean T>=5).
    """
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_perception import encode_png
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    # Fix D: `look` DSL parser
    cmd_look = parse_line("look o3:1")
    assert isinstance(cmd_look, Command) and cmd_look.verb == "servo" and cmd_look.args.get("mode") == "look" and cmd_look.args["ref"] == "o3:1"
    assert isinstance(parse_line("look"), Rejected) and isinstance(parse_line("look bad"), Rejected)

    # Fix A: handover giver release succeeds with realistic fast gripper opening (s_op=2)
    class _FastGripHandoverEnv:
        def __init__(self) -> None:
            self.step_lim = 300
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.g = {"left": 0.25, "right": 1.0}

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([self.g["left"]], dtype=np.float64),
                    "right_ee_joint_state": np.array([self.g["right"]], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {
                    "cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                    "cam_right_wrist": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)},
                },
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)
            for arm in ("left", "right"):
                cmd_g = float(act_dict[f"{arm}_ee_joint_state"][0])
                # Instant open to 1.0 (triggers early dwell completion in 2 steps!), grasp settles at 0.28
                self.g[arm] = 1.0 if cmd_g >= 0.8 else 0.28

    env_ho = _FastGripHandoverEnv()
    mgr_ho = SceneTableManager()
    ex_ho = RoboDojoRealtimeExecutor(
        env=env_ho, task_name="ho_v16", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_ho, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_ho._obs = env_ho.get_obs()
    ex_ho._kin_map = {"left": env_ho.kin_l, "right": env_ho.kin_r}
    ex_ho._home_joints = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
    ex_ho._active_arm = "left"
    ex_ho._arm_held["left"] = True
    ex_ho._arm_held_ref["left"] = "o1:1"
    ex_ho._latched_grip["left"] = 0.0
    ex_ho._push_frame()
    adm_ho = EvidenceAdmission().admit(parse_line("handover"), plan_snapshot=mgr_ho.current(), live_snapshot=mgr_ho.current(), live_proprio=None, now_t=0.5)
    rec_ho = asyncio.run(ex_ho.execute_admitted(adm_ho, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_ho.ok is True, f"Fix A handover failed: {rec_ho.detail}"
    assert ex_ho._active_arm == "right" and ex_ho._arm_held["right"] is True and ex_ho._arm_held["left"] is False

    # Fix B: exact press_by_number o4:1 trace (z_top=0.798, physical button stops at grasp_z=0.7985 -> tip_z=0.791m)
    class _PressTraceEnv:
        def __init__(self, z_floor: float) -> None:
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.z_floor = z_floor

        def get_obs(self):
            fl_l, R_l, g_l, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            fl_out = fl_l.copy()
            if g_l[2] < self.z_floor:
                fl_out[2] += (self.z_floor - g_l[2])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([0.0], dtype=np.float64),
                    "right_ee_joint_state": np.array([1.0], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_out, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {"cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}},
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    btn_o4 = SceneElement(
        obj_id=4, incarnation=1, label="button",
        center_xyz=(-0.15, -0.10, 0.782), rim_xyz=(-0.15, -0.10, 0.798),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.798),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    env_p_ok = _PressTraceEnv(z_floor=0.7985)
    mgr_p_ok = SceneTableManager()
    mgr_p_ok.update_element_in_place(4, btn_o4, frame_seq=1, t=0.0)
    ex_p_ok = RoboDojoRealtimeExecutor(
        env=env_p_ok, task_name="press_by_number", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_p_ok, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_p_ok._obs = env_p_ok.get_obs()
    ex_p_ok._kin_map = {"left": env_p_ok.kin_l, "right": env_p_ok.kin_r}
    ex_p_ok._latched_grip["left"] = 0.0
    ex_p_ok._push_frame()
    snap_p = mgr_p_ok.current()
    adm_p = EvidenceAdmission().admit(parse_line("press o4:1 2"), plan_snapshot=snap_p, live_snapshot=snap_p, live_proprio=None, now_t=0.5)
    rec_p = asyncio.run(ex_p_ok.execute_admitted(adm_p, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_p.ok is True, f"Fix B o4:1 press should pass: {rec_p.detail}"

    # Fix B-v2: exact swap_blocks o3:1 trace (underestimated z_top=0.782, physical stop grasp_z=0.797 -> tip_z=0.790, drop=7mm, blocked +22.5mm!)
    btn_o3 = SceneElement(
        obj_id=3, incarnation=1, label="button",
        center_xyz=(-0.15, -0.10, 0.774), rim_xyz=(-0.15, -0.10, 0.782),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.782),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    env_p3 = _PressTraceEnv(z_floor=0.797)
    mgr_p3 = SceneTableManager()
    mgr_p3.update_element_in_place(3, btn_o3, frame_seq=1, t=0.0)
    ex_p3 = RoboDojoRealtimeExecutor(
        env=env_p3, task_name="swap_blocks", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_p3, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_p3._obs = env_p3.get_obs()
    ex_p3._kin_map = {"left": env_p3.kin_l, "right": env_p3.kin_r}
    ex_p3._latched_grip["left"] = 0.0
    ex_p3._push_frame()
    snap_p3 = mgr_p3.current()
    adm_p3 = EvidenceAdmission().admit(parse_line("press o3:1 1"), plan_snapshot=snap_p3, live_snapshot=snap_p3, live_proprio=None, now_t=0.5)
    rec_p3 = asyncio.run(ex_p3.execute_admitted(adm_p3, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_p3.ok is True, f"Fix B-v2 swap_blocks o3:1 press should pass: {rec_p3.detail}"

    # Fix E: adaptive_smart thinking schedule
    seen_smart: list[str] = []

    class _ProvSmart:
        def __init__(self):
            self.n = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            seen_smart.append(str(thinking_mode))
            self.n += 1
            script = [
                "move 0.0 0.0 0.90 normal\n",    # T1 -> high
                "move 0.01 0.0 0.90 normal\n",   # T2 -> high
                "move 0.02 0.0 0.90 normal\n",   # T3 -> high
                "move 0.03 0.0 0.90 normal\n",   # T4 -> high
                "move 0.04 0.0 0.90 normal\n",   # T5 -> low (clean!)
                "move 0.05 0.0 0.90 normal\n",   # T6 -> low (fails!) -> wakes T7 high!
                "inspect o4:1\n",                # T7 -> high (post-fault!) -> wakes T8 high!
                "move 0.06 0.0 0.90 normal\n",   # T8 -> high (post-inspect!) -> clean!
                "look o4:1\n",                   # T9 -> low (clean after T8!) -> wakes T10 high!
                "move 0.07 0.0 0.90 normal\n",   # T10 -> high (post-look!) -> clean!
                'done "ok"\n',                   # T11 -> low (clean!)
            ]
            yield script[min(self.n - 1, len(script) - 1)]

    class _ExecSmart:
        def __init__(self, snap, clock):
            self._snap, self._clock = snap, clock
            self.calls = 0

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, self.calls, self._clock.now())
        def active_held_grasp_offset_xy(self): return (0.0, 0.0)
        def remaining_steps(self): return 200
        def is_done(self): return False
        def is_success(self): return False
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_query(self, p): return "ok"
        async def refresh_scene_ref(self, r): return f"zoomed {r}"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            self.calls += 1
            if self.calls == 6:
                return ActionReceipt(ok=False, status="fault", fault_code="ik_plan_fail", detail="blocked", steps_executed=0, finished_t=self._clock.now())
            return ActionReceipt(ok=True, status="completed", steps_executed=10, finished_t=self._clock.now())

    clk_s = SessionClock()
    ring_s = ObservationRing()
    png_s = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    ring_s.push(t=0.0, sim_step=0, agentview_png=png_s, wrist_png=png_s)
    brain_s = StreamRUABrain(
        provider=_ProvSmart(), decider=None, ring=ring_s, executor=_ExecSmart(snap_p, clk_s),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk_s,
        config=BrainConfig(
            max_turns=12,
            thinking_policy="adaptive",
            thinking_high_level="high",
            thinking_base_level="low",
            thinking_warmup_turns=4,
            enable_replan_watch=False,
            verify_done=False,
        ),
    )
    res_s = asyncio.run(brain_s.run("test adaptive_smart"))
    assert res_s.status == "done"
    expected_modes = ["high", "high", "high", "high", "low", "low", "high", "high", "low", "high", "low", "high"]
    assert seen_smart == expected_modes, f"adaptive_smart mismatch: got {seen_smart}, expected {expected_modes}"


def test_v17_multiturn_multimodal_history_and_kv_prefix():
    """Verify Codex-reviewed true multi-turn multimodal conversation history (enable_history=True):
    1. Default BrainConfig.enable_history is False (zero impact on LIBERO/RoboSuite).
    2. Provider serialization attaches per-message m.images on historical user turns and preserves legacy Frame fallback.
    3. Main stream + zero-command retry reuse exact immutable messages + images=() for B200 KV prefix cache.
    4. History appends actual final accumulated output, resets across runs, and trims safely at max_turns=1/2/36 & max_images.
    """
    from streamrua.envs.robodojo_perception import encode_png
    from streamrua.providers.base import Message
    from streamrua.providers.inferhub import _build_messages
    from streamrua.providers.responses import _build_responses_input
    from streamrua.types import Frame

    assert BrainConfig().enable_history is False

    png_a = encode_png(np.full((16, 16, 3), (200, 10, 10), dtype=np.uint8))
    png_b = encode_png(np.full((16, 16, 3), (10, 200, 10), dtype=np.uint8))
    png_c = encode_png(np.full((16, 16, 3), (10, 10, 200), dtype=np.uint8))

    # 1. Provider serialization: per-message images vs legacy Frame fallback
    hist_msgs = [
        Message("system", "sys"),
        Message("user", "T1", images=(png_a, png_b)),
        Message("assistant", "wait 10"),
        Message("user", "T2", images=(png_c,)),
    ]
    chat_out = _build_messages(hist_msgs, [])
    assert len(chat_out) == 4
    assert len([p for p in chat_out[1]["content"] if p["type"] == "image_url"]) == 2
    assert chat_out[2] == {"role": "assistant", "content": "wait 10"}
    assert len([p for p in chat_out[3]["content"] if p["type"] == "image_url"]) == 1

    instr, resp_items = _build_responses_input(hist_msgs, [])
    assert instr == "sys" and len(resp_items) == 3
    assert len([p for p in resp_items[0]["content"] if p["type"] == "input_image"]) == 2
    assert resp_items[1]["content"][0]["type"] == "output_text"
    assert len([p for p in resp_items[2]["content"] if p["type"] == "input_image"]) == 1

    legacy_frame = Frame(seq=1, t=0.0, sim_step=0, agentview_png=png_a, wrist_png=png_b, width=16, height=16)
    legacy_msgs = [Message("system", "sys"), Message("user", "legacy")]
    legacy_out = _build_messages(legacy_msgs, [legacy_frame])
    assert len([p for p in legacy_out[1]["content"] if p["type"] == "image_url"]) == 2

    # 2. Brain multi-turn history + zero-command retry equivalence + reset across runs
    recorded_calls: list[tuple[list[Message], int, str | None]] = []

    class _ProvHist:
        def __init__(self):
            self.call = 0

        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            recorded_calls.append((list(messages), len(images), thinking_mode))
            self.call += 1
            if self.call == 1:
                yield "move 0.0 0.0 0.90 normal\n"
            elif self.call == 2:
                # Turn 2 primary thinking call emits empty -> triggers thinking="off" retry!
                yield ""
            elif self.call == 3:
                # Turn 2 retry emits valid command
                yield "move 0.01 0.0 0.90 normal\n"
            elif self.call == 4:
                yield "move 0.02 0.0 0.90 normal\n"
            else:
                yield 'done "ok"\n'

    class _ExecHist:
        def __init__(self, clock):
            self._clock = clock
            self._snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
            self.calls = 0

        def live_scene(self): return self._snap
        def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, self.calls, self._clock.now())
        def active_held_grasp_offset_xy(self): return (0.0, 0.0)
        def remaining_steps(self): return 200
        def is_done(self): return False
        def is_success(self): return self.calls >= 3
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self): return None
        async def refresh_scene_query(self, p): return "ok"
        async def refresh_scene_ref(self, r): return "ok"
        async def hold_step_while_idle(self): await asyncio.sleep(0)
        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            self.calls += 1
            return ActionReceipt(ok=True, status="completed", steps_executed=10, finished_t=self._clock.now())

    clk = SessionClock()
    ring = ObservationRing()
    ring.push(t=0.0, sim_step=0, agentview_png=png_a, wrist_png=png_b)
    brain = StreamRUABrain(
        provider=_ProvHist(), decider=None, ring=ring, executor=_ExecHist(clk),
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(), clock=clk,
        config=BrainConfig(
            max_turns=5,
            thinking_policy="adaptive",
            thinking_high_level="high",
            thinking_base_level="low",
            thinking_warmup_turns=4,
            enable_replan_watch=False,
            verify_done=False,
            enable_history=True,
            max_history_turns=36,
            max_history_images=84,
        ),
    )
    res = asyncio.run(brain.run("history test"))
    assert res.status == "success"
    # Call 1 (T1): [sys, u1]; Call 2 (T2 primary) & Call 3 (T2 retry): IDENTICAL [sys, u1, a1, u2] + images=0!
    assert len(recorded_calls[0][0]) == 2 and recorded_calls[0][1] == 0
    assert len(recorded_calls[1][0]) == 4 and recorded_calls[1][1] == 0
    assert recorded_calls[2][0] == recorded_calls[1][0] and recorded_calls[2][1] == 0 and recorded_calls[2][2] == "off"
    # Call 4 (T3): [sys, u1, a1, u2, a2, u3] with exact retry command recorded in a2!
    assert len(recorded_calls[3][0]) == 6
    assert "move 0.01 0.0 0.90 normal" in recorded_calls[3][0][4].content
    # Exact byte-for-byte prefix immutability for KV-cache
    assert recorded_calls[3][0][:4] == recorded_calls[1][0][:4]

    # 3. Trimming edge cases: max_history_turns=1 (NO -0 slice bug!), max_history_turns=2, max_history_images cap
    brain.cfg.max_history_turns = 1
    p1 = brain._select_history_prefix(cur_img_count=2)
    assert len(p1) == 2 and p1[0] == brain._history[0]
    brain.cfg.max_history_turns = 2
    p2 = brain._select_history_prefix(cur_img_count=2)
    assert len(p2) == 4 and p2[0] == brain._history[0] and p2[2] == brain._history[-2]
    brain.cfg.max_history_turns = 10
    brain.cfg.max_history_images = 4  # cur=2 + T1(2) = 4 -> only Turn 1 fits!
    p_img = brain._select_history_prefix(cur_img_count=2)
    assert len(p_img) == 2 and p_img[0] == brain._history[0]


def test_v18_m2_below_grasp_and_two_frame_seating():
    """Verify Codex-reviewed M2:
    1. Confirmed-tabletop upright top-grasp records _arm_held_below_grasp_z (e.g. 15cm bottle at z=0.89 -> 0.125m),
       and tabletop `place x y 0.765` lifts tz to ~0.894m instead of slamming into the table!
    2. Elevated shelf object (z_min > TABLE+0.020) and side-grasped object (pitch > 20deg) leave _arm_held_below_grasp_z=None.
    3. _play_joint_path 2-frame consecutive downward resistance fires cleanly on short 4-step seated descent,
       and resets streak on any non-qualifying frame.
    """
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    class _M2Env:
        def __init__(self, z_floor: float = 0.70, grip_val: float = 0.40) -> None:
            self.step_lim = 300
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.z_floor = z_floor
            self.grip_val = grip_val

        def get_obs(self):
            fl_l, R_l, g_l, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            fl_lo = fl_l.copy()
            if g_l[2] < self.z_floor:
                fl_lo[2] += (self.z_floor - g_l[2])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([self.grip_val], dtype=np.float64),
                    "right_ee_joint_state": np.array([1.0], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_lo, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {"cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}},
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    # 1. Tall bottle on table grasped upright at z=0.89 -> records below_grasp_z ~ 0.125 and places cleanly at z~0.894!
    env_b = _M2Env(z_floor=0.885)
    fp_b = grasp_values_to_flange_pose(-0.15, -0.10, 0.890, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    env_b.q["left"] = env_b.kin_l.solve_ik([-0.15, -0.10, 0.890], quat_wxyz_to_matrix(fp_b[3:7]), NEUTRAL_TOP_DOWN_Q).q
    mgr_b = SceneTableManager()
    bottle = SceneElement(
        obj_id=1, incarnation=1, label="water bottle",
        center_xyz=(-0.15, -0.10, 0.840), rim_xyz=(-0.15, -0.10, 0.915),
        bbox_min=(-0.18, -0.13, 0.765), bbox_max=(-0.12, -0.07, 0.915),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    mgr_b.update_element_in_place(1, bottle, frame_seq=1, t=0.0)
    ex_b = RoboDojoRealtimeExecutor(
        env=env_b, task_name="bottle_m2", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_b, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_b._obs = env_b.get_obs()
    ex_b._kin_map = {"left": env_b.kin_l, "right": env_b.kin_r}
    ex_b._push_frame()
    ok_g, _, _, _ = asyncio.run(
        ex_b._verify_grasp_three_state("left", obj_id=1, ref="o1:1", allow_uncertain_verify=False, intent_str="bottle", cancel_ev=asyncio.Event())
    )
    assert ok_g is True and ex_b._arm_held_below_grasp_z["left"] is not None
    assert abs(ex_b._arm_held_below_grasp_z["left"] - 0.125) < 0.005
    # Commanding `place -0.15 -0.10 0.765` must lift tz to ~0.894m and succeed even with z_floor=0.885!
    adm_pl = EvidenceAdmission().admit(parse_line("place -0.15 -0.10 0.765"), plan_snapshot=mgr_b.current(), live_snapshot=mgr_b.current(), live_proprio=None, now_t=0.5)
    rec_pl = asyncio.run(ex_b.execute_admitted(adm_pl, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pl.ok is True, f"M2 tall bottle tabletop place should succeed: {rec_pl.detail}"
    assert ex_b._arm_held_below_grasp_z["left"] is None

    # 2. Elevated shelf object (z_min=0.82 > TABLE+0.02) and side-grasped object (pitch=70) MUST keep below_grasp_z=None!
    shelf_obj = SceneElement(
        obj_id=2, incarnation=1, label="cup",
        center_xyz=(-0.15, -0.10, 0.85), rim_xyz=(-0.15, -0.10, 0.89),
        bbox_min=(-0.18, -0.13, 0.82), bbox_max=(-0.12, -0.07, 0.89),
        score=0.95, measured_t=0.0, snapshot_seq=2,
    )
    mgr_b.update_element_in_place(2, shelf_obj, frame_seq=2, t=1.0)
    ok_s, _, _, _ = asyncio.run(
        ex_b._verify_grasp_three_state("left", obj_id=2, ref="o2:1", allow_uncertain_verify=False, intent_str="cup", cancel_ev=asyncio.Event())
    )
    assert ok_s is True and ex_b._arm_held_below_grasp_z["left"] is None

    ex_b._clear_arm_held("left")
    ex_b._arm_pitch_deg["left"] = 70.0
    ok_side, _, _, _ = asyncio.run(
        ex_b._verify_grasp_three_state("left", obj_id=1, ref="o1:1", allow_uncertain_verify=False, intent_str="bottle", cancel_ev=asyncio.Event())
    )
    assert ok_side is True and ex_b._arm_held_below_grasp_z["left"] is None


def test_m3a_prompt_quantifiers_and_partitives():
    """M3-A: quantifier/partitive Turn-1 prompt extraction without noisy determiners."""
    from streamrua.envs.robodojo_rt import _extract_robodojo_prompts

    assert "pen" in _extract_robodojo_prompts(
        "Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down."
    )
    toast_ps = _extract_robodojo_prompts(
        "Pick up two slices of bread, place them into the toaster, and press the lever down."
    )
    assert "bread" in toast_ps and "toaster" in toast_ps and "lever" in toast_ps
    assert "slice" not in toast_ps and all("into" not in p for p in toast_ps)
    assert "xylophone key" in _extract_robodojo_prompts(
        "Pick up the mallet and strike all xylophone keys from left to right."
    )
    assert "stacking toy piece" in _extract_robodojo_prompts(
        "Place all stacking toy pieces onto the correct pegs."
    )
    assert _extract_robodojo_prompts("Hang all the mugs on the mug rack.") == ["mug", "mug rack"]
    assert _extract_robodojo_prompts("Place all the objects into the box with their front sides facing left.") == [
        "object",
        "box",
    ]


def test_v19_explicit_arm_alt_fallback_and_geom_status():
    """v19: one-shot explicit arm honor, side-effect-free alternate-arm fallback, and yaw/geometry status_note."""
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    class _V19Env:
        def __init__(self):
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.grip_cmd = {"left": 1.0, "right": 1.0}

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            gl = 0.30 if self.grip_cmd["left"] < 0.5 else 1.0
            gr = 0.30 if self.grip_cmd["right"] < 0.5 else 1.0
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([gl], dtype=np.float64),
                    "right_ee_joint_state": np.array([gr], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {"cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}},
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)
            self.grip_cmd["left"] = float(np.asarray(act_dict["left_ee_joint_state"]).ravel()[0])
            self.grip_cmd["right"] = float(np.asarray(act_dict["right_ee_joint_state"]).ravel()[0])

    env = _V19Env()
    mgr = SceneTableManager()
    # Center-right block at x=+0.02 (normally right arm is slightly nearer, but reachable by left arm too)
    blk = SceneElement(
        obj_id=1, incarnation=1, label="block",
        center_xyz=(0.02, -0.16, 0.785), rim_xyz=(0.02, -0.16, 0.805),
        bbox_min=(-0.02, -0.18, 0.765), bbox_max=(0.06, -0.14, 0.805),
        score=0.95, measured_t=0.0, snapshot_seq=1,
    )
    mgr.update_element_in_place(1, blk, frame_seq=1, t=0.0)
    ex = RoboDojoRealtimeExecutor(
        env=env, task_name="v19_arm", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr, use_curobo=False, enable_stereo_rebind=False,
    )
    ex._obs = env.get_obs()
    ex._kin_map = {"left": env.kin_l, "right": env.kin_r}
    ex._push_frame()

    # 1. status_note exposes arm yaw and object XxYxZ cm + explicit yaw=unk + /1view vs /stereo
    note = ex.status_note()
    assert "yaw=0)" in note and "X×Y×Z cm" in note and "o1:1=8x4x4cm/yaw=unk/1view" in note
    ex._obj_yaw_deg[1] = 45.0
    ex._obj_color[(1, 1)] = "red"
    assert "o1:1=8x4x4cm/yaw=45d/1view red" in ex.status_note()

    # 2. Explicit `arm left` is honored for pick on x=+0.02 and consumed one-shot
    adm_arm = EvidenceAdmission().admit(parse_line("arm left"), plan_snapshot=mgr.current(), live_snapshot=mgr.current(), live_proprio=ex._last_proprio, now_t=0.5)
    rec_arm = asyncio.run(ex.execute_admitted(adm_arm, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_arm.ok is True and ex._explicit_arm == "left"
    adm_pk = EvidenceAdmission().admit(parse_line("pick o1:1"), plan_snapshot=mgr.current(), live_snapshot=mgr.current(), live_proprio=ex._last_proprio, now_t=0.6)
    rec_pk = asyncio.run(ex.execute_admitted(adm_pk, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_pk.ok is True and ex._active_arm == "left" and ex._arm_held["left"] is True
    assert ex._explicit_arm is None and "yaw=" in rec_pk.detail

    # 3. Alternate-arm IK fallback: explicitly request `arm left` for far-right object (x=+0.34, unreachable by left) -> succeeds via right!
    ex._clear_arm_held("left")
    env.grip_cmd["left"] = 1.0
    blk_r = SceneElement(
        obj_id=2, incarnation=1, label="block",
        center_xyz=(0.34, -0.14, 0.785), rim_xyz=(0.34, -0.14, 0.805),
        bbox_min=(0.32, -0.16, 0.765), bbox_max=(0.36, -0.12, 0.805),
        score=0.95, measured_t=0.0, snapshot_seq=2,
    )
    mgr.update_element_in_place(2, blk_r, frame_seq=2, t=1.0)
    ex._explicit_arm = "left"
    adm_pk2 = EvidenceAdmission().admit(parse_line("pick o2:1"), plan_snapshot=mgr.current(), live_snapshot=mgr.current(), live_proprio=ex._last_proprio, now_t=1.1)
    rec_pk2 = asyncio.run(ex.execute_admitted(adm_pk2, epoch=2, cancel_ev=asyncio.Event()))
    assert rec_pk2.ok is True and ex._active_arm == "right" and ex._arm_held["right"] is True
    assert ex._explicit_arm is None


def test_m4_manual_lift_hold_free_tilt_and_high_thinking_guard():
    """M4: post-lift manual_grasp confirmation, free-air large tilt speedup, and high thinking wall-time cutoff."""
    from streamrua.envs.robodojo_kinematics import matrix_to_quat_wxyz
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor
    from streamrua.runtime.brain import BrainConfig, StreamRUABrain

    class _M4Env:
        def __init__(self, grip_norm: float):
            self.step_lim = 200
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.success = [False]
            self.kin_l = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["left"])
            self.kin_r = X5ArmKinematics(base_pos=ARM_BASE_ORIGIN["right"])
            self.q = {"left": NEUTRAL_TOP_DOWN_Q.copy(), "right": NEUTRAL_TOP_DOWN_Q.copy()}
            self.grip_norm = grip_norm

        def get_obs(self):
            fl_l, R_l, _, _, _ = self.kin_l.fk(self.q["left"])
            fl_r, R_r, _, _, _ = self.kin_r.fk(self.q["right"])
            return {
                "state": {
                    "left_arm_joint_state": self.q["left"].copy(),
                    "right_arm_joint_state": self.q["right"].copy(),
                    "left_ee_joint_state": np.array([self.grip_norm], dtype=np.float64),
                    "right_ee_joint_state": np.array([1.0], dtype=np.float64),
                    "left_ee_pose": np.concatenate([fl_l, matrix_to_quat_wxyz(R_l)]),
                    "right_ee_pose": np.concatenate([fl_r, matrix_to_quat_wxyz(R_r)]),
                },
                "vision": {"cam_head": {"color": np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)}},
            }

        def take_action(self, act_dict):
            self.take_action_cnt[0] += 1
            self.q["left"] = np.asarray(act_dict["left_arm_joint_state"], dtype=np.float64)
            self.q["right"] = np.asarray(act_dict["right_arm_joint_state"], dtype=np.float64)

    # 1. M4-B positive: closed jaws (norm=0.25) lifted above z=0.825 commits manual_grasp so place works
    env_h = _M4Env(grip_norm=0.25)
    fp_start = grasp_values_to_flange_pose(-0.18, -0.14, 0.800, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    env_h.q["left"] = env_h.kin_l.solve_ik([-0.18, -0.14, 0.800], quat_wxyz_to_matrix(fp_start[3:7]), NEUTRAL_TOP_DOWN_Q).q
    mgr_h = SceneTableManager()
    ex_h = RoboDojoRealtimeExecutor(
        env=env_h, task_name="m4_lift", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_h, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_h._obs = env_h.get_obs()
    ex_h._kin_map = {"left": env_h.kin_l, "right": env_h.kin_r}
    ex_h._latched_grip["left"] = 0.0
    ex_h._push_frame()
    adm_l = EvidenceAdmission().admit(parse_line("lift 0.08 slow"), plan_snapshot=mgr_h.current(), live_snapshot=mgr_h.current(), live_proprio=ex_h._last_proprio, now_t=0.5)
    rec_l = asyncio.run(ex_h.execute_admitted(adm_l, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_l.ok is True and ex_h._arm_held["left"] is True and ex_h._arm_held_ref["left"] == "manual_grasp"

    # 2. M4-B negative: empty closed fist (norm=0.0) lifted above z=0.825 MUST stay _arm_held=False
    env_e = _M4Env(grip_norm=0.0)
    env_e.q["left"] = env_h.kin_l.solve_ik([-0.18, -0.14, 0.800], quat_wxyz_to_matrix(fp_start[3:7]), NEUTRAL_TOP_DOWN_Q).q
    ex_e = RoboDojoRealtimeExecutor(
        env=env_e, task_name="m4_empty", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_h, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_e._obs = env_e.get_obs()
    ex_e._kin_map = {"left": env_e.kin_l, "right": env_e.kin_r}
    ex_e._latched_grip["left"] = 0.0
    ex_e._push_frame()
    adm_le = EvidenceAdmission().admit(parse_line("lift 0.08 slow"), plan_snapshot=mgr_h.current(), live_snapshot=mgr_h.current(), live_proprio=ex_e._last_proprio, now_t=0.5)
    rec_e = asyncio.run(ex_e.execute_admitted(adm_le, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_e.ok is True and ex_e._arm_held["left"] is False

    # 3. M4-C: free-air large tilt 90 slow upgrades to normal (fewer steps than slow when clear)
    env_t = _M4Env(grip_norm=0.25)
    fp_hi = grasp_values_to_flange_pose(-0.18, -0.14, 0.920, pitch_deg=0.0, roll_deg=0.0, yaw_deg=0.0)
    env_t.q["left"] = env_t.kin_l.solve_ik([-0.18, -0.14, 0.920], quat_wxyz_to_matrix(fp_hi[3:7]), NEUTRAL_TOP_DOWN_Q).q
    ex_t = RoboDojoRealtimeExecutor(
        env=env_t, task_name="m4_tilt", layout_id=0, sam3_url="", clock=SessionClock(),
        ring=ObservationRing(), scene_mgr=mgr_h, use_curobo=False, enable_stereo_rebind=False,
    )
    ex_t._obs = env_t.get_obs()
    ex_t._kin_map = {"left": env_t.kin_l, "right": env_t.kin_r}
    ex_t._arm_held["left"] = True
    ex_t._push_frame()
    adm_t = EvidenceAdmission().admit(parse_line("tilt 90 0 slow"), plan_snapshot=mgr_h.current(), live_snapshot=mgr_h.current(), live_proprio=None, now_t=0.5)
    rec_t = asyncio.run(ex_t.execute_admitted(adm_t, epoch=1, cancel_ev=asyncio.Event()))
    assert rec_t.ok is True and rec_t.steps_executed > 0

    # 4. Brain high thinking policy wall-time guard: drops to low only in final 180s
    class _FakeClock:
        def __init__(self, t_now: float):
            self.t_now = t_now
        def now(self) -> float:
            return self.t_now

    clk = _FakeClock(100.0)
    br = StreamRUABrain(
        provider=None, decider=None, ring=ObservationRing(), executor=ex_h,
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(),
        clock=clk, config=BrainConfig(thinking_policy="high", max_seconds=1100.0, thinking_budget_guard_s=180.0),
    )
    br._run_t0 = 100.0
    assert br._thinking_for_turn(10) == "high"
    clk.t_now = 1000.0  # 200s left -> still high
    assert br._thinking_for_turn(15) == "high"
    clk.t_now = 1050.0  # 150s left (<180s) -> fallback to low
    assert br._thinking_for_turn(16) == "low"


def test_v19_trapezoidal_resampler_and_pour_parser():
    """Verify trapezoidal cruise resampler speeds up long paths while keeping gentle end ramps."""
    from streamrua.envs.robodojo_kinematics import resample_path_trapezoidal, trapezoidal_step_count

    q0 = np.zeros(6, dtype=np.float64)
    q1 = np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)  # 1.2 rad motion
    long_p = np.vstack([q0, q1])
    # Uniform at 0.12 -> 10 steps; trapezoidal (0.12 ends, 0.20 cruise, ramp=2) -> 2 + ceil((1.2-0.48)/0.20) + 2 = 8 steps
    tr = resample_path_trapezoidal(long_p, end_rad=0.12, cruise_rad=0.20, ramp=2)
    assert len(tr) == trapezoidal_step_count(1.2, 0.12, 0.20, ramp=2) == 8
    assert np.allclose(tr[-1], q1)
    # First and final steps strictly bounded by end_rad (0.12)
    assert abs(tr[0, 0] - q0[0]) <= 0.12 + 1e-6
    assert abs(tr[-1, 0] - tr[-2, 0]) <= 0.12 + 1e-6

    # Short path (0.30 rad <= 2*2*0.12=0.48) falls back cleanly to uniform end_rad (ceil(0.30/0.12)=3)
    short_p = np.vstack([q0, np.array([0.30, 0, 0, 0, 0, 0], dtype=np.float64)])
    ts = resample_path_trapezoidal(short_p, end_rad=0.12, cruise_rad=0.20, ramp=2)
    assert len(ts) == 3 and np.allclose(ts[-1], short_p[-1])

    # Pour parser + SafetyGate default 135 deg, accepts up to 145 deg, rejects 160 deg
    c_def = parse_line("pour o2:1")
    assert isinstance(c_def, Command) and c_def.args["deg"] == 135.0
    c_145 = parse_line("pour o2:1 145")
    assert isinstance(c_145, Command) and c_145.args["deg"] == 145.0
    assert isinstance(parse_line("pour o2:1 160"), Rejected)
    gate = SafetyGate(enable_release_guard=False)
    v_145 = gate.hard_rule_check(c_145, target_xyz=(0.0, 0.0, 0.85))
    assert v_145 is None, f"SafetyGate must allow pour 145deg, got {v_145}"

    # Rodrigues J6 pour spout direction matches exact X5 FK to <1e-4 for both arms
    import math
    from streamrua.envs.robodojo_kinematics import (
        ARM_BASE_ORIGIN,
        NEUTRAL_TOP_DOWN_Q,
        X5ArmKinematics,
        grasp_values_to_flange_pose,
        j6_pour_spout_dir,
        quat_wxyz_to_matrix,
    )
    for arm, px, j6_dir in (("right", 0.05, -1.0), ("left", -0.05, 1.0)):
        kin = X5ArmKinematics(ARM_BASE_ORIGIN[arm])
        fp0 = grasp_values_to_flange_pose(px, -0.10, 0.94, pitch_deg=65.0, roll_deg=0.0, yaw_deg=0.0)
        sol = kin.solve_ik(np.array([px, -0.10, 0.94]), quat_wxyz_to_matrix(fp0[3:7]), NEUTRAL_TOP_DOWN_Q)
        assert sol.ok
        R0 = kin.fk(sol.q)[1]
        q2 = sol.q.copy()
        q2[5] += j6_dir * math.radians(146.0)
        d_fk = kin.fk(q2)[1] @ (R0.T @ np.array([0.0, 0.0, 1.0]))
        d_rod = j6_pour_spout_dir(65.0, j6_dir * math.radians(146.0))
        assert float(np.linalg.norm(d_fk - d_rod)) < 1e-4
        # Spout points toward target X (opposite px), backward in -Y, and >=30deg downward (d_z <= -0.50)
        assert d_rod[0] * px < 0.0
        assert d_rod[1] < -0.5
        assert d_rod[2] <= -0.50


def test_v19_tall_object_parallax_depth_gate():
    """Verify 14cm tall container passes parallax-consistent calibrated depth gate while arm bleed is rejected."""
    from streamrua.envs.robodojo_perception import (
        HEAD_CAM,
        IMG_H,
        IMG_W,
        _get_head_table_grid,
        ground_head_mask_to_3d,
        world_to_pixel,
    )
    from streamrua.envs.robodojo_kinematics import TABLE_SURFACE_Z

    grid = _get_head_table_grid()
    o = grid["o"]
    # Build synthetic 14cm tall vase resting on table at (-0.10, -0.12), radius 3.5cm
    u_bot, v_bot = world_to_pixel(HEAD_CAM, [-0.10, -0.155, TABLE_SURFACE_Z])
    u_top, v_top = world_to_pixel(HEAD_CAM, [-0.10, -0.12, TABLE_SURFACE_Z + 0.14])
    m_vase = np.zeros((IMG_H, IMG_W), dtype=bool)
    x0, x1 = int(round(min(u_bot, u_top))) - 14, int(round(max(u_bot, u_top))) + 14
    y0, y1 = int(round(v_top)) - 2, int(round(v_bot)) + 2
    m_vase[y0:y1, x0:x1] = True

    z_cal = grid["s_z"].copy()
    ys_m, xs_m = np.nonzero(m_vase)
    frac_top = np.clip((v_bot - ys_m) / max(1.0, v_bot - v_top), 0.0, 1.0)
    zw_pix = TABLE_SURFACE_Z + 0.14 * frac_top
    z_cal[ys_m, xs_m] = ((zw_pix - o[2]) / grid["dw_z"][ys_m, xs_m]).astype(np.float32)

    g_tall = ground_head_mask_to_3d(
        m_vase, "vase", 0.91, (x0, y0, x1, y1),
        calibrated_depth_z=z_cal, arm_pixels_uv=[(40.0, 40.0)], parallax_consistent_gate=True,
    )
    assert g_tall is not None
    assert g_tall["provenance"] == "rgb_depth_calibrated", f"14cm tall vase must NOT be parallax-rejected: {g_tall}"
    assert g_tall["est_h_m"] > 0.11, f"expected true ~0.14m height, got {g_tall['est_h_m']}"
    assert abs(g_tall["center_xyz"][1] - (-0.135)) < 0.035, f"Y must stay parallax-free: {g_tall['center_xyz']}"

    # Arm-bleed outlier: flat 3cm block mask contaminated with floating z=TABLE+0.18m must be rejected!
    u_b2, v_b2 = world_to_pixel(HEAD_CAM, [0.10, -0.10, TABLE_SURFACE_Z])
    u_t2, v_t2 = world_to_pixel(HEAD_CAM, [0.10, -0.08, TABLE_SURFACE_Z + 0.03])
    m_blk = np.zeros((IMG_H, IMG_W), dtype=bool)
    bx0, bx1 = int(round(u_b2)) - 10, int(round(u_b2)) + 10
    by0, by1 = int(round(v_t2)) - 2, int(round(v_b2)) + 2
    m_blk[by0:by1, bx0:bx1] = True
    z_bleed = grid["s_z"].copy()
    ys_b, xs_b = np.nonzero(m_blk)
    z_bleed[ys_b, xs_b] = ((TABLE_SURFACE_Z + 0.18 - o[2]) / grid["dw_z"][ys_b, xs_b]).astype(np.float32)
    g_bleed = ground_head_mask_to_3d(
        m_blk, "block", 0.90, (bx0, by0, bx1, by1),
        calibrated_depth_z=z_bleed, arm_pixels_uv=[(40.0, 40.0)], parallax_consistent_gate=True,
    )
    assert g_bleed is not None and g_bleed["provenance"] == "monocular_prior", f"arm bleed must be rejected: {g_bleed}"


def test_zero_privileged_home_return_and_no_task_source_reading():
    import inspect as py_inspect
    from streamrua.envs import robodojo_rt
    from streamrua.envs.robodojo_rt import (
        RoboDojoRealtimeExecutor,
        _is_lift_and_hold_instruction,
        _parse_forbids_home,
        _parse_requires_home,
    )

    # Strict integrity check: zero evaluator source reading and zero task-name hardcoding
    src = py_inspect.getsource(robodojo_rt)
    assert "_task_requires_home" not in src
    assert "all_robot_back_to_origin" not in src
    assert '== "general_pickup"' not in src

    # Public-instruction parsing
    assert _parse_requires_home("Press buttons, then reset the robot arm.", "") is True
    assert _parse_requires_home("Deposit coin into bank.", "") is False
    assert _parse_forbids_home("Do not return arms after placement.", "") is True
    assert _parse_forbids_home("Returning both arms is not required.", "") is True
    assert _is_lift_and_hold_instruction("Pick up the mint green scissors by 10 cm.", "") is True
    assert _is_lift_and_hold_instruction("Pick up the coin and insert it into the bank.", "") is False
    assert _is_lift_and_hold_instruction("Remember the first object on the conveyor, then pick the matching object.", "") is False

    # Construct a lightweight executor stub without Isaac Sim to verify safe_empty_only homing
    ex = object.__new__(RoboDojoRealtimeExecutor)
    ex.requires_home = False
    ex.allow_safe_home_on_empty_done = True
    ex._official_finalized = False
    ex._official_success = False
    ex._active_arm = "left"
    ex._arm_held_ref = {"left": None, "right": None}
    ex._held_ref = None
    ex._arm_held = {"left": False, "right": False}
    ex._latched_grip = {"left": 1.0, "right": 1.0}
    ex._arm_yaw_deg = {"left": 0.0, "right": 0.0}
    ex._home_flange = {}
    ex._home_joints = {"left": np.zeros(6, dtype=np.float64), "right": np.zeros(6, dtype=np.float64)}
    from streamrua.envs.robodojo_kinematics import ARM_BASE_ORIGIN, X5ArmKinematics
    ex._kin_map = {"left": X5ArmKinematics(ARM_BASE_ORIGIN["left"]), "right": X5ArmKinematics(ARM_BASE_ORIGIN["right"])}
    ex.step_lim = 100
    ex.env = type("_Env", (), {"end_flag": [False], "success": [True]})()
    ex._sim_step = lambda: 10
    ex._push_frame = lambda: None
    ex._arm_joints = lambda arm: np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ex._measured_grip_norm = lambda arm: 1.0
    ex._grasp_values = lambda arm: {"x": -0.2 if arm == "left" else 0.2, "y": -0.1, "z": 0.82}

    events: list[str] = []

    async def _fake_plan(arm, xyz, **kwargs):
        events.append(f"lift:{arm}:{xyz[2]:.2f}")
        return np.zeros((2, 6), dtype=np.float64), None, None, None

    async def _fake_play(arm, path, *, grip_target, **kwargs):
        events.append(f"play:{arm}:g={grip_target:.1f}")
        return 2, 0.0, None

    async def _fake_step(act):
        events.append("home_step")

    ex._plan_arm_hybrid_async = _fake_plan
    ex._play_joint_path = _fake_play
    ex._step_official_action_async = _fake_step

    # 1. If holding an object (e.g. conveyor pick / tool), safe_empty_only MUST refuse to open or home
    ex._arm_held["left"] = True
    assert ex.has_held_object() is True
    assert asyncio.run(ex.return_arms_home(safe_empty_only=True)) == 0
    assert events == []

    # 2. If bare-closed around a physical object (latched=0, jaw norm > empty), MUST refuse too
    ex._arm_held["left"] = False
    ex._latched_grip["left"] = 0.0
    ex._measured_grip_norm = lambda arm: 0.25 if arm == "left" else 1.0
    assert ex.has_held_object() is True
    assert asyncio.run(ex.return_arms_home(safe_empty_only=True)) == 0
    assert events == []

    # 3. When both grippers are empty, safe_empty_only lifts FIRST then homes (never opens before lifting)
    ex._latched_grip["left"] = 1.0
    ex._measured_grip_norm = lambda arm: 1.0
    assert ex.has_held_object() is False
    steps = asyncio.run(ex.return_arms_home(safe_empty_only=True))
    assert steps > 0
    assert events[0].startswith("lift:")
    assert any(e.startswith("play:") for e in events)
    assert "home_step" not in events  # safe_empty_only NEVER opens grippers before lifting!


def test_refresh_scene_ref_handles_incarnation_bump_and_caps_fallbacks():
    from streamrua.envs.robodojo_rt import RoboDojoRealtimeExecutor

    ex = object.__new__(RoboDojoRealtimeExecutor)
    ex.sam3_url = ""
    ex._stereo_cache = {}
    ex._pending_extra_pngs = []
    ex._raw_cam_rgb = lambda cam: None
    ex._tracked_prompts = ["coin", "p1", "p2", "p3", "p4", "p5", "p1"]

    old_el = SceneElement(
        obj_id=1,
        incarnation=1,
        label="coin",
        center_xyz=(0.0, 0.0, 0.78),
        rim_xyz=(0.0, 0.0, 0.78),
        bbox_min=(-0.02, -0.02, 0.765),
        bbox_max=(0.02, 0.02, 0.795),
        score=0.9,
        measured_t=1.0,
        snapshot_seq=1,
        visible=True,
    )
    bumped_el = SceneElement(
        obj_id=1,
        incarnation=2,
        label="coin",
        center_xyz=(0.05, 0.0, 0.78),
        rim_xyz=(0.05, 0.0, 0.78),
        bbox_min=(0.03, -0.02, 0.765),
        bbox_max=(0.07, 0.02, 0.795),
        score=0.9,
        measured_t=2.0,
        snapshot_seq=2,
        visible=True,
    )

    class _Mgr:
        def __init__(self, snap):
            self.snap = snap

        def current(self):
            return self.snap

    # Case A: incarnation advances o1:1 -> o1:2 on primary query -> recognized via by_obj_id
    ex.scene_mgr = _Mgr(SceneSnapshot(snapshot_id=1, frame_seq=1, t=1.0, elements={old_el.ref: old_el}))
    queried: list[str] = []

    async def _query_bump(phrase: str) -> str:
        queried.append(phrase)
        ex.scene_mgr.snap = SceneSnapshot(snapshot_id=2, frame_seq=2, t=2.0, elements={bumped_el.ref: bumped_el})
        return "found o1:2"

    ex.refresh_scene_query = _query_bump
    msg_a = asyncio.run(ex.refresh_scene_ref("o1:1"))
    assert "o1:2" in msg_a and "refresh_failed" not in msg_a
    assert queried == ["coin"]

    # Case B: never refreshes -> skips duplicate el.label, caps fallback queries at 3, reports refresh_failed
    ex.scene_mgr = _Mgr(SceneSnapshot(snapshot_id=1, frame_seq=1, t=1.0, elements={old_el.ref: old_el}))
    queried_b: list[str] = []

    async def _query_noop(phrase: str) -> str:
        queried_b.append(phrase)
        return f"no mask for {phrase!r}"

    ex.refresh_scene_query = _query_noop
    msg_b = asyncio.run(ex.refresh_scene_ref("o1:1"))
    assert "refresh_failed" in msg_b
    assert queried_b == ["coin", "p1", "p2", "p3"]


def test_brain_stuck_guard_gating_and_refresh_failed_inspect():
    from streamrua.envs.robodojo_perception import encode_png

    png = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))

    def _run_case(*, enable_no_gain_guard: bool, script: list[str], inspect_msg: str, exec_steps: int, exec_status: str):
        class _Prov:
            def __init__(self):
                self.timing = StreamTiming()
                self.i = 0

            async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
                out = script[min(self.i, len(script) - 1)]
                self.i += 1
                yield out

        class _Exec:
            def __init__(self, snap, clock):
                self._snap, self._clock = snap, clock

            def live_scene(self): return self._snap
            def live_proprio(self): return ProprioState((0.0, 0.0, 0.9), (0, 0, 0, 1), 0.08, -1.0, 0, self._clock.now())
            def remaining_steps(self): return 100
            def is_done(self): return False
            def is_success(self): return False
            def pop_disturbance_fault(self): return None
            def pop_instruction_override(self): return None
            async def refresh_scene_query(self, p): return "ok"
            async def refresh_scene_ref(self, r): return inspect_msg
            async def hold_step_while_idle(self): await asyncio.sleep(0)
            async def execute_admitted(self, admitted, *, epoch, cancel_ev):
                return ActionReceipt(
                    ok=(exec_status == "completed"),
                    status=exec_status,
                    steps_executed=exec_steps,
                    fault_code="" if exec_status == "completed" else "ik_plan_fail",
                    finished_t=self._clock.now(),
                )

        clock = SessionClock()
        ring = ObservationRing()
        ring.push(t=0.0, sim_step=0, agentview_png=png, wrist_png=png)
        snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
        brain = StreamRUABrain(
            provider=_Prov(),
            decider=None,
            ring=ring,
            executor=_Exec(snap, clock),
            gate=SafetyGate(enable_release_guard=False),
            admission=EvidenceAdmission(),
            clock=clock,
            config=BrainConfig(
                max_turns=len(script),
                thinking_policy="off",
                enable_replan_watch=False,
                verify_done=False,
                enable_no_gain_guard=enable_no_gain_guard,
            ),
        )
        return asyncio.run(brain.run("test"))

    # Default BrainConfig keeps enable_no_gain_guard=False (zero LIBERO/RoboSuite regression)
    assert BrainConfig().enable_no_gain_guard is False

    # 1. Under enable_no_gain_guard=True, a FAILED inspect must NOT reset repeat streak
    res_fail_inspect = _run_case(
        enable_no_gain_guard=True,
        script=["open\n", "open\n", "inspect o1:1\n", "open\n"],
        inspect_msg="zoomed o1:1 + refresh_failed (measured_t unchanged; no mask)",
        exec_steps=2,
        exec_status="completed",
    )
    assert res_fail_inspect.status == "stuck" or res_fail_inspect.turns == 4
    # On T4, repeat_skipped triggers because T3 failed inspect did NOT clear _repeat_streak=1
    assert any(t.extra.get("status") == "repeat_skipped" for t in res_fail_inspect.timings)

    # 2. Under enable_no_gain_guard=True, a SUCCEEDED inspect DOES reset repeat streak
    res_ok_inspect = _run_case(
        enable_no_gain_guard=True,
        script=["open\n", "open\n", "inspect o1:1\n", "open\n"],
        inspect_msg="zoomed o1:1 + found o1:1",
        exec_steps=2,
        exec_status="completed",
    )
    assert not any(t.extra.get("status") == "repeat_skipped" for t in res_ok_inspect.timings)

    # 3. Under enable_no_gain_guard=True, repeated identical 0-step faults still stop as stuck
    res_zero_fault = _run_case(
        enable_no_gain_guard=True,
        script=["open\n", "open\n", "open\n", "open\n"],
        inspect_msg="zoomed o1:1 + found o1:1",
        exec_steps=0,
        exec_status="fault",
    )
    assert res_zero_fault.status == "stuck" and res_zero_fault.turns == 3

    # 4. Under enable_no_gain_guard=False (legacy LIBERO/RoboSuite), inspect does NOT reset repeat streak
    res_legacy = _run_case(
        enable_no_gain_guard=False,
        script=["open\n", "open\n", "inspect o1:1\n", "open\n"],
        inspect_msg="zoomed o1:1 + found o1:1",
        exec_steps=2,
        exec_status="completed",
    )
    assert any(t.extra.get("status") == "repeat_skipped" for t in res_legacy.timings)


def test_robodojo_modules_have_no_undefined_names():
    """Static AST guard ensuring split robodojo_*.py modules never ship missing imports (e.g. resolve_affordance_pose)."""
    import ast
    import builtins
    from pathlib import Path

    env_dir = Path(__file__).resolve().parents[1] / "src" / "streamrua" / "envs"
    mod_paths = sorted(env_dir.glob("robodojo_*.py"))
    assert len(mod_paths) >= 7
    for path in mod_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        defined = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__annotations__"}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    defined.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    defined.add(a.asname or a.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            defined.add(n.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined.add(node.target.id)

        missing: list[tuple[int, str]] = []

        def _check(node, enclosing):
            locs = set(enclosing)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                    locs.add(a.arg)
                if node.args.vararg:
                    locs.add(node.args.vararg.arg)
                if node.args.kwarg:
                    locs.add(node.args.kwarg.arg)

            def _collect(n):
                for ch in ast.iter_child_nodes(n):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        locs.add(ch.name)
                        continue
                    if isinstance(ch, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
                        continue
                    if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Store):
                        locs.add(ch.id)
                    elif isinstance(ch, ast.ExceptHandler) and ch.name:
                        locs.add(ch.name)
                    elif isinstance(ch, ast.Import):
                        for a in ch.names:
                            locs.add(a.asname or a.name.split(".")[0])
                    elif isinstance(ch, ast.ImportFrom):
                        for a in ch.names:
                            locs.add(a.asname or a.name)
                    _collect(ch)

            _collect(node)

            def _walk(n, comp_vars):
                for ch in ast.iter_child_nodes(n):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        _check(ch, locs | comp_vars)
                        continue
                    if isinstance(ch, ast.Lambda):
                        _walk(ch.body, comp_vars | {a.arg for a in ch.args.args})
                        continue
                    if isinstance(ch, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        cv = set(comp_vars)
                        for g in ch.generators:
                            for x in ast.walk(g.target):
                                if isinstance(x, ast.Name):
                                    cv.add(x.id)
                        _walk(ch, cv)
                        continue
                    if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                        if ch.id not in defined and ch.id not in locs and ch.id not in comp_vars:
                            missing.append((ch.lineno, ch.id))
                    _walk(ch, comp_vars)

            _walk(node, set())

        _check(tree, set())
        assert not missing, f"Undefined names in {path.name}: {missing}"
