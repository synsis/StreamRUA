"""Offline unit tests for Dual-Lane VLA Skill primitive and mid-flight instruction override."""

from __future__ import annotations

import asyncio

from streamrua.clock import SessionClock
from streamrua.commands import Command, Rejected, parse_line
from streamrua.perception.ring import ObservationRing
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.types import ActionReceipt, ProprioState, SceneElement, SceneSnapshot


def test_parse_skill_variants() -> None:
    c1 = parse_line('skill o2:1 "open the middle drawer" 80')
    assert isinstance(c1, Command) and c1.verb == "skill"
    assert c1.args["ref"] == "o2:1" and c1.args["max_steps"] == 80
    assert c1.args["subgoal"] == "open the middle drawer"

    c2 = parse_line('skill "turn on the stove" 60')
    assert isinstance(c2, Command) and c2.verb == "skill"
    assert c2.args["ref"] is None and c2.args["max_steps"] == 60

    c3 = parse_line('skill "open the top drawer"')
    assert isinstance(c3, Command) and c3.args["max_steps"] == 60

    bad = parse_line('skill "bad steps" 500')
    assert isinstance(bad, Rejected)


def test_skill_evidence_contract_and_safety() -> None:
    el1 = SceneElement(
        obj_id=2, incarnation=1, label="drawer",
        center_xyz=(0.1, 0.1, 0.9), rim_xyz=(0.1, 0.1, 0.95),
        bbox_min=(0.05, 0.05, 0.85), bbox_max=(0.15, 0.15, 0.95),
        score=0.9, measured_t=0.0, snapshot_seq=1,
    )
    el2 = SceneElement(
        obj_id=2, incarnation=2, label="drawer",
        center_xyz=(0.25, 0.1, 0.9), rim_xyz=(0.25, 0.1, 0.95),
        bbox_min=(0.20, 0.05, 0.85), bbox_max=(0.30, 0.15, 0.95),
        score=0.9, measured_t=1.0, snapshot_seq=2,
    )
    snap1 = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={"o2:1": el1})
    snap2 = SceneSnapshot(snapshot_id=2, frame_seq=2, t=1.0, elements={"o2:2": el2})
    adm = EvidenceAdmission()
    cmd = parse_line('skill o2:1 "open the drawer" 60')
    assert isinstance(cmd, Command)
    ok_res = adm.admit(cmd, plan_snapshot=snap1, live_snapshot=snap1, live_proprio=None, now_t=0.5)
    assert ok_res.ok
    bad_res = adm.admit(cmd, plan_snapshot=snap1, live_snapshot=snap2, live_proprio=None, now_t=1.2)
    assert not bad_res.ok and bad_res.invalidate_epoch

    gate = SafetyGate()
    assert gate.check_vla_action([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], (0.0, 0.0, 0.9))[0]
    assert not gate.check_vla_action([float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], (0.0, 0.0, 0.9))[0]
    assert not gate.check_vla_action([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], (2.0, 0.0, 0.9))[0]


def test_midflight_instruction_override_preemption() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.seen_tasks: list[str] = []

        async def stream(self, messages, **kwargs):
            self.seen_tasks.append(messages[-1].content)
            if "cabinet" in messages[-1].content:
                yield "move 0.0 0.0 0.9 normal\n"
                await asyncio.sleep(0.02)
                yield "move 0.1 0.1 0.9 normal\n"
            else:
                yield 'done "switched to plate"\n'

    class FakeExec:
        def __init__(self, clock: SessionClock) -> None:
            self.clock = clock
            self.step = 0
            self.override_sent = False
            self.pending_ov: tuple[str, float] | None = None
            self.success = False
            self.snap = SceneSnapshot(snapshot_id=1, frame_seq=1, t=0.0, elements={})
            self.prop = ProprioState((0.0, 0.0, 0.95), (0.0, 0.0, 0.0, 1.0), 0.08, -1.0, 0, 0.0)

        def live_scene(self): return self.snap
        def live_proprio(self): return self.prop
        def remaining_steps(self): return 100
        def is_done(self): return self.success
        def is_success(self): return self.success
        def pop_disturbance_fault(self): return None
        def pop_instruction_override(self):
            ov, self.pending_ov = self.pending_ov, None
            return ov
        async def refresh_scene_query(self, phrase): return "ok"
        async def refresh_scene_ref(self, ref): return "ok"
        async def hold_step_while_idle(self): return None

        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            for _ in range(10):
                self.step += 1
                if self.step == 2 and not self.override_sent:
                    self.override_sent = True
                    self.pending_ov = ("place bowl on the plate", self.clock.now())
                await asyncio.sleep(0.02)
                if cancel_ev.is_set():
                    return ActionReceipt(ok=False, status="preempted", steps_executed=self.step, fault_code="epoch_preempted")
            return ActionReceipt(ok=True, status="completed", steps_executed=10)

    async def _run():
        clock = SessionClock()
        ring = ObservationRing()
        p = ProprioState((0.0, 0.0, 0.95), (0.0, 0.0, 0.0, 1.0), 0.08, -1.0, 0, 0.0)
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, format="PNG")
        ring.push(t=0.0, sim_step=0, agentview_png=buf.getvalue(), wrist_png=buf.getvalue(), proprio=p, width=16, height=16)
        prov = FakeProvider()
        exe = FakeExec(clock)
        brain = StreamRUABrain(
            provider=prov,
            decider=None,
            ring=ring,
            executor=exe,
            gate=SafetyGate(),
            admission=EvidenceAdmission(),
            clock=clock,
            config=BrainConfig(max_turns=4, replan_poll_s=0.01, verify_done=False),
        )
        res = await brain.run("place bowl on the cabinet")
        assert res.midstream_preemptions >= 1
        assert res.override_react_ms is not None and res.override_react_ms < 200.0
        assert any("plate" in t for t in prov.seen_tasks)

    asyncio.run(_run())
