import asyncio
import io
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.perception.ring import ObservationRing
from streamrua.providers.base import StreamTiming
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import AdmittedAction, EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.types import ActionReceipt, ProprioState, SceneElement, SceneSnapshot


def _dummy_png(color=(100, 120, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeStreamingProvider:
    name = "fake:stream"

    def __init__(self, turns: list[list[tuple[float, str]]]) -> None:
        self._turns = turns
        self._idx = 0
        self.timing = StreamTiming()
        self.closed_early = 0

    async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
        self.timing = StreamTiming(request_start=time.monotonic(), headers_at=time.monotonic())
        chunks = self._turns[min(self._idx, len(self._turns) - 1)]
        self._idx += 1
        try:
            for delay_s, text in chunks:
                await asyncio.sleep(delay_s)
                if self.timing.first_token_at is None:
                    self.timing.first_token_at = time.monotonic()
                    self.timing.first_content_at = self.timing.first_token_at
                yield text
        except asyncio.CancelledError:
            self.closed_early += 1
            raise
        finally:
            self.timing.done_at = time.monotonic()


class FakeExecutor:
    def __init__(self, clock: SessionClock, ring: ObservationRing, *, fault_on_step: int | None = None) -> None:
        self.clock = clock
        self.ring = ring
        self.fault_on_step = fault_on_step
        self.step = 0
        self.success = False
        self.held_ref = None
        self.eef = (0.0, 0.0, 1.0)
        self.grip = -1.0
        self.gw = 0.08
        self.dispatch_times: list[tuple[str, float]] = []
        self._fault: str | None = None
        self._snap = SceneSnapshot(
            snapshot_id=1,
            frame_seq=1,
            t=0.0,
            elements={
                "o1:1": SceneElement(1, 1, "black bowl", (0.1, -0.1, 0.85), (0.14, -0.1, 0.88), (0.05, -0.15, 0.83), (0.15, -0.05, 0.89), 0.95, 0.0, 1),
                "o2:1": SceneElement(2, 1, "white plate", (0.15, 0.15, 0.84), (0.2, 0.15, 0.85), (0.08, 0.08, 0.82), (0.22, 0.22, 0.85), 0.95, 0.0, 1),
            },
        )
        self._push()

    def _push(self) -> ProprioState:
        p = ProprioState(self.eef, (0, 0, 0, 1), self.gw, self.grip, self.step, self.clock.now())
        self.ring.push(t=p.t, sim_step=self.step, agentview_png=_dummy_png(), proprio=p, width=64, height=64)
        return p

    def live_scene(self) -> SceneSnapshot:
        return self._snap

    def live_proprio(self) -> ProprioState | None:
        return self.ring.newest().proprio

    def remaining_steps(self) -> int:
        return max(0, 200 - self.step)

    def is_done(self) -> bool:
        return self.success or self.step >= 200

    def is_success(self) -> bool:
        return self.success

    def pop_disturbance_fault(self) -> str | None:
        f, self._fault = self._fault, None
        return f

    async def refresh_scene_query(self, phrase: str) -> str:
        return "ok"

    async def refresh_scene_ref(self, ref: str) -> str:
        return "ok"

    async def hold_step_while_idle(self) -> None:
        return None

    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        t0 = self.clock.now()
        self.dispatch_times.append((admitted.cmd.canonical, t0))
        await asyncio.sleep(0.03)
        self.step += 10
        if admitted.target_xyz is not None:
            self.eef = admitted.target_xyz
        if admitted.cmd.verb == "close":
            self.grip = 1.0
            self.gw = 0.03
            self.held_ref = admitted.cmd.args.get("ref") or "o1:1"
        elif admitted.cmd.verb == "open":
            self.grip = -1.0
            self.gw = 0.08
            self.held_ref = None
            if self.eef[2] <= 0.91:
                self.success = True
        p = self._push()
        if self.fault_on_step is not None and self.step == self.fault_on_step:
            self._fault = "target_shift: o1:1 moved 10cm"
        return ActionReceipt(
            ok=True,
            status="task_done" if self.success else "completed",
            steps_executed=10,
            phys_onset_t=t0,
            finished_t=self.clock.now(),
            held_ref=self.held_ref,
            end_proprio=p,
            task_success=self.success,
        )


def test_streaming_beats_complete_on_ttfm():
    # Line 1 arrives at 20ms, Line 2 arrives 200ms later
    script = [[(0.02, "reach o1:1 pregrasp normal\n"), (0.20, "reach o1:1 grasp slow\n")]]

    async def run_mode(mode: str):
        clock = SessionClock()
        ring = ObservationRing()
        ex = FakeExecutor(clock, ring)
        brain = StreamRUABrain(
            provider=FakeStreamingProvider(script),
            decider=LocalDecider(),
            ring=ring,
            executor=ex,
            gate=SafetyGate(),
            admission=EvidenceAdmission(),
            clock=clock,
            config=BrainConfig(max_turns=1, dispatch_mode=mode, enable_replan_watch=False),
        )
        return await brain.run("pick bowl")

    res_stream = asyncio.run(run_mode("stream_evidence"))
    res_complete = asyncio.run(run_mode("complete"))
    assert res_stream.ttfm_ms is not None and res_complete.ttfm_ms is not None
    # Streaming dispatches Line 1 ~150-200ms BEFORE complete-response mode even finishes receiving Line 2!
    assert res_complete.ttfm_ms - res_stream.ttfm_ms >= 120.0


def test_safety_gate_blocks_midair_drop_and_recovers_next_turn():
    # Turn 1 tries the exact bug DeepSeek-1214 emitted: preplace -> open (mid-air drop!)
    # Turn 2 recovers after safety gate feedback: reach support -> open -> success!
    turns = [
        [
            (0.01, "reach o1:1 grasp slow\n"),
            (0.01, "close o1:1 firm\n"),
            (0.01, "reach o2:1 preplace normal\n"),
            (0.01, "open o2:1\n"),
            (0.01, "lift 0.10 normal\n"),
        ],
        [
            (0.01, "reach o2:1 support slow\n"),
            (0.01, "open o2:1\n"),
        ],
    ]

    async def go():
        clock = SessionClock()
        ring = ObservationRing()
        ex = FakeExecutor(clock, ring)
        brain = StreamRUABrain(
            provider=FakeStreamingProvider(turns),
            decider=LocalDecider(),
            ring=ring,
            executor=ex,
            gate=SafetyGate(max_release_height_m=0.085, enable_release_guard=True),
            admission=EvidenceAdmission(),
            clock=clock,
            config=BrainConfig(max_turns=3, dispatch_mode="stream_evidence", enable_replan_watch=False),
        )
        return await brain.run("place bowl on plate")

    res = asyncio.run(go())
    assert res.success is True
    assert res.safety_denials == 1
    assert res.turns == 2



def test_single_arm_preserves_held_ref_on_stall_and_rejects_bimanual_verbs():
    """Single-arm LIBERO/RoboSuite executors must not lose held_ref on stall/preempt or dispatch bimanual verbs."""

    class StallOnceExecutor(FakeExecutor):
        def __init__(self, clock: SessionClock, ring: ObservationRing) -> None:
            super().__init__(clock, ring)
            self._stalled_once = False
            self.dispatched_verbs: list[str] = []

        async def execute_admitted(self, admitted, *, epoch, cancel_ev):
            self.dispatched_verbs.append(admitted.cmd.verb)
            if admitted.cmd.verb == "reach" and admitted.cmd.args.get("affordance") == "preplace" and not self._stalled_once:
                self._stalled_once = True
                t0 = self.clock.now()
                # Mirrors libero_rt.py / robosuite_rt.py proprio_stall receipt where held_ref is omitted (None)
                return ActionReceipt(
                    ok=False,
                    status="fault",
                    steps_executed=10,
                    phys_onset_t=t0,
                    finished_t=self.clock.now(),
                    fault_code="proprio_stall",
                    detail="simulated stall while carrying object",
                    end_proprio=self.live_proprio(),
                )
            return await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)

    seen_held_before_turn2: list[str | None] = []

    class ObservingProvider(FakeStreamingProvider):
        async def stream(self, messages, *, images=(), max_tokens=512, thinking_mode=None):
            if self._idx == 1:
                seen_held_before_turn2.append(brain_holder[0].held_ref)
            async for ch in super().stream(messages, images=images, max_tokens=max_tokens, thinking_mode=thinking_mode):
                yield ch

    turns = [
        [
            (0.01, "pick o1:1\n"),  # bimanual-only verb: must be rejected before dispatch
            (0.01, "reach o1:1 grasp slow\n"),
            (0.01, "close o1:1 firm\n"),
            (0.01, "reach o2:1 preplace normal\n"),  # triggers proprio_stall with held_ref=None
        ],
        [
            (0.01, "reach o2:1 support slow\n"),
            (0.01, "open o2:1\n"),
        ],
    ]
    brain_holder: list[StreamRUABrain] = []

    async def go():
        clock = SessionClock()
        ring = ObservationRing()
        ex = StallOnceExecutor(clock, ring)
        brain = StreamRUABrain(
            provider=ObservingProvider(turns),
            decider=LocalDecider(),
            ring=ring,
            executor=ex,
            gate=SafetyGate(max_release_height_m=0.085, enable_release_guard=True),
            admission=EvidenceAdmission(),
            clock=clock,
            config=BrainConfig(max_turns=3, dispatch_mode="stream_evidence", enable_replan_watch=False),
        )
        brain_holder.append(brain)
        res = await brain.run("place bowl on plate")
        return res, brain, ex

    res, brain, ex = asyncio.run(go())
    assert "pick" not in ex.dispatched_verbs
    assert seen_held_before_turn2 == ["o1:1"]
    assert res.success is True
    assert brain.held_ref is None  # cleared only after final open succeeded
    assert res.turns == 2


def test_general_thinking_interface_and_prompt_layering():
    import pytest
    from streamrua.runtime.prompt import SYSTEM_PROMPT, build_system_prompt

    # 1. Default prompt for LIBERO/RoboSuite is byte-for-byte identical, and env_prompt_notes is pure append-only
    assert build_system_prompt() == SYSTEM_PROMPT
    p_notes = build_system_prompt(env_prompt_notes="Custom note.")
    assert p_notes == SYSTEM_PROMPT + "\n\nCustom note."
    assert "7-DoF parallel-jaw robot arm" in p_notes

    p_dual = build_system_prompt(
        embodiment_summary="a dual-arm parallel-jaw robot over continuous calibrated RGB + proprioception",
        supports_composite_pick_place=True,
        frame_convention_note="",
        env_prompt_notes="Dual-arm notes.",
    )
    assert "dual-arm parallel-jaw robot" in p_dual
    assert "prefer the guarded composite `pick" in p_dual
    assert p_dual.endswith("\n\nDual-arm notes.")

    # 2. General BrainConfig thinking policy validation and deterministic boundary tests
    with pytest.raises(ValueError):
        BrainConfig(thinking_policy="invalid_preset")
    with pytest.raises(ValueError):
        BrainConfig(thinking_high_level="ultra")

    class _Clk:
        def __init__(self, t: float) -> None:
            self.t = t
        def now(self) -> float:
            return self.t

    clk = _Clk(100.0)
    ring = ObservationRing()
    ex = FakeExecutor(clk, ring)
    br = StreamRUABrain(
        provider=None, decider=None, ring=ring, executor=ex,
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(),
        clock=clk,
        config=BrainConfig(
            thinking_policy="adaptive",
            thinking_high_level="high",
            thinking_base_level="low",
            thinking_warmup_turns=3,
            thinking_budget_guard_s=180.0,
            max_seconds=1000.0,
        ),
    )
    br._run_t0 = 100.0
    assert br._thinking_for_turn(1) == "high"
    assert br._thinking_for_turn(3) == "high"
    assert br._thinking_for_turn(4) == "low"
    br._had_fault_prev_turn = True
    assert br._thinking_for_turn(5) == "high"
    # Budget guard boundary: == 180s stays high, < 180s drops to low
    clk.t = 920.0  # rem = 180.0
    assert br._thinking_for_turn(5) == "high"
    clk.t = 921.0  # rem = 179.0 < 180.0
    assert br._thinking_for_turn(5) == "low"


def test_general_thinking_interface_and_prompt_layering():
    import pytest
    from streamrua.runtime.prompt import SYSTEM_PROMPT, build_system_prompt

    # 1. Default prompt for LIBERO/RoboSuite is byte-for-byte identical, and env_prompt_notes is pure append-only
    assert build_system_prompt() == SYSTEM_PROMPT
    p_notes = build_system_prompt(env_prompt_notes="Custom note.")
    assert p_notes == SYSTEM_PROMPT + "\n\nCustom note."
    assert "7-DoF parallel-jaw robot arm" in p_notes

    p_dual = build_system_prompt(
        embodiment_summary="a dual-arm parallel-jaw robot over continuous calibrated RGB + proprioception",
        supports_composite_pick_place=True,
        frame_convention_note="",
        env_prompt_notes="Dual-arm notes.",
    )
    assert "dual-arm parallel-jaw robot" in p_dual
    assert "prefer the guarded composite `pick" in p_dual
    assert p_dual.endswith("\n\nDual-arm notes.")

    # 2. General BrainConfig thinking policy validation and deterministic boundary tests
    with pytest.raises(ValueError):
        BrainConfig(thinking_policy="invalid_preset")
    with pytest.raises(ValueError):
        BrainConfig(thinking_high_level="ultra")

    class _Clk:
        def __init__(self, t: float) -> None:
            self.t = t
        def now(self) -> float:
            return self.t

    clk = _Clk(100.0)
    ring = ObservationRing()
    ex = FakeExecutor(clk, ring)
    br = StreamRUABrain(
        provider=None, decider=None, ring=ring, executor=ex,
        gate=SafetyGate(enable_release_guard=False), admission=EvidenceAdmission(),
        clock=clk,
        config=BrainConfig(
            thinking_policy="adaptive",
            thinking_high_level="high",
            thinking_base_level="low",
            thinking_warmup_turns=3,
            thinking_budget_guard_s=180.0,
            max_seconds=1000.0,
        ),
    )
    br._run_t0 = 100.0
    assert br._thinking_for_turn(1) == "high"
    assert br._thinking_for_turn(3) == "high"
    assert br._thinking_for_turn(4) == "low"
    br._had_fault_prev_turn = True
    assert br._thinking_for_turn(5) == "high"
    # Budget guard boundary: == 180s stays high, < 180s drops to low
    clk.t = 920.0  # rem = 180.0
    assert br._thinking_for_turn(5) == "high"
    clk.t = 921.0  # rem = 179.0 < 180.0
    assert br._thinking_for_turn(5) == "low"
