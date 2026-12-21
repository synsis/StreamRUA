import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrua.commands import parse_line
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.types import ProprioState, SceneElement, SceneSnapshot


def _snap(sid: int, cx: float, cy: float, inc: int = 1) -> SceneSnapshot:
    bowl = SceneElement(
        obj_id=1,
        incarnation=inc,
        label="black bowl",
        center_xyz=(cx, cy, 0.85),
        rim_xyz=(cx + 0.04, cy, 0.88),
        bbox_min=(cx - 0.05, cy - 0.05, 0.83),
        bbox_max=(cx + 0.05, cy + 0.05, 0.89),
        score=0.95,
        measured_t=1.0,
        snapshot_seq=sid,
    )
    plate = SceneElement(
        obj_id=2,
        incarnation=1,
        label="white plate",
        center_xyz=(0.15, 0.15, 0.84),
        rim_xyz=(0.20, 0.15, 0.85),
        bbox_min=(0.08, 0.08, 0.82),
        bbox_max=(0.22, 0.22, 0.85),
        score=0.96,
        measured_t=1.0,
        snapshot_seq=sid,
    )
    return SceneSnapshot(snapshot_id=sid, frame_seq=sid, t=1.0, elements={bowl.ref: bowl, plate.ref: plate})


def test_jit_rebind_small_drift_vs_large_shift_invalidation():
    adm = EvidenceAdmission(rebind_grasp_m=0.035)
    plan_s = _snap(1, 0.10, -0.10, inc=1)
    cmd = parse_line("reach o1:1 grasp slow")

    # 2.0 cm small drift -> admitted & JIT re-bound to live rim coords
    live_small = _snap(2, 0.12, -0.10, inc=1)
    res_ok = adm.admit(cmd, plan_snapshot=plan_s, live_snapshot=live_small, live_proprio=None, now_t=2.0)
    assert res_ok.ok is True
    assert abs(res_ok.rebound_drift_m - 0.02) < 1e-6
    assert res_ok.target_xyz[0] == round(0.12 + 0.04, 4)

    # 8.0 cm large shift -> epoch invalidation
    live_big = _snap(3, 0.18, -0.10, inc=1)
    res_bad = adm.admit(cmd, plan_snapshot=plan_s, live_snapshot=live_big, live_proprio=None, now_t=2.0)
    assert res_bad.ok is False and res_bad.invalidate_epoch is True

    # Incarnation bump -> epoch invalidation even if within old coords
    live_inc = _snap(4, 0.10, -0.10, inc=2)
    res_inc = adm.admit(cmd, plan_snapshot=plan_s, live_snapshot=live_inc, live_proprio=None, now_t=2.0)
    assert res_inc.ok is False and res_inc.invalidate_epoch is True


def test_irreversible_open_safety_gate_denies_midair_drop():
    gate = SafetyGate(max_release_height_m=0.085, enable_release_guard=True)
    snap = _snap(1, 0.10, -0.10)
    cmd_open = parse_line("open o2:1")

    # Holding object at preplace height (z=0.98 vs plate z_top=0.85 -> 13cm > 8.5cm) -> DENY!
    p_high = ProprioState((0.15, 0.15, 0.98), (0, 0, 0, 1), gripper_width=0.025, gripper_cmd=1.0, sim_step=50, t=2.0)
    prelim = asyncio.run(
        gate.assess_preliminary(cmd_open, task="place bowl", frame=None, scene=snap, proprio=p_high, epoch=1)
    )
    v_high = gate.finalize_jit(cmd_open, prelim, target_xyz=None, live_proprio=p_high, live_scene=snap, held_ref="o1:1")
    assert v_high.action == "deny" and v_high.recovery == "hold_grasp"

    # Descended to support height (z=0.895 vs z_top=0.85 -> 4.5cm <= 8.5cm) -> ALLOW!
    p_low = ProprioState((0.15, 0.15, 0.895), (0, 0, 0, 1), gripper_width=0.025, gripper_cmd=1.0, sim_step=60, t=2.5)
    v_low = gate.finalize_jit(cmd_open, prelim, target_xyz=None, live_proprio=p_low, live_scene=snap, held_ref="o1:1")
    assert v_low.action == "allow"
