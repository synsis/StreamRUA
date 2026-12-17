# StreamRUA Architecture: Full-Duplex Streaming for 3D Robot-Use Agents

## 0. Honest Component Provenance (FlashRUA vs. Freefall vs. StreamRUA)

StreamRUA builds explicitly on two prior systems rather than claiming a clean-slate stack:
- **Inherited from FlashRUA (`arXiv:2612.13580`)**:
  1. Same-cycle deterministic proprioceptive reflexes (`empty_grasp`, `proprio_slip`, `proprio_stall`).
  2. Camera-unbiased symmetric $\operatorname{mid}(p_5, p_{95})$ RGB-D 3D centroiding.
  3. Grasp-to-center eccentricity tracking ($\Delta_{\text{grasp}}$) propagated to downstream placement targets.
  4. Modular attachment of a frozen $\pi_{0.5}$ VLA skill lane over unmodified `OSC_POSE` control.
- **Adapted from Freefall (desktop streaming CUA)**:
  1. Line-by-line newline SSE command dispatch (`LineParser`).
  2. Continuous observation ring + Six Per-Action Clocks (`obs`, `net`, `inf`, `disp`, `app_response -> phys_resp`, `fb`).
  3. Versioned element table pattern (`#N` → 3D `o<id>:<inc>`) with commit-time staleness checks.
  4. Decoupled fast decider + overlapped pre-execution `SafetyGate` structure.
- **New in StreamRUA**:
  1. **Commit-Time Per-Line 3D Evidence Contracts & Silent JIT 3D Pose Re-Binding** (local drift `<= 3.5–6.0 cm`, continuous 20 Hz live approach refresh, and one-time pure-RGB monocular-to-stereo calibration within `8.0 cm` XY / `10.0 cm` Z bounds without waking the VLM).
  2. **Mid-Stream SSE `aclose()` Epoch Preemption** for `>6.0 cm` shifts, FlashRUA-inherited proprioceptive faults, and live mid-flight human instruction overrides under wall-clock paced 20 Hz simulation.
  3. **Pre-Execution Irreversibility Release Floor** on DSL `open` (`hold_grasp` recovery).
  4. **Adaptive Turn Thinking** (`low` on Turn 1 / post-fault / stage-completion, `off` on clean continuation turns).

## 1. Core Scientific Problem: Why Naive CUA-to-RUA Streaming Breaks

Streaming computer-use agents such as Freefall demonstrate five high-leverage runtime mechanisms:
1. **Line-by-line streaming DSL** dispatched as soon as each `\n` arrives.
2. **Continuous change-gated frame ring** + **Six Per-Action Clocks** (`obs`, `net`, `inf`, `disp`, `app_response`, `fb`).
3. **Versioned Accessibility Element Table `#N`** with just-in-time `stale_target` verification.
4. **Decoupled Bounded Typed Deciders** (`needs_replan` mid-stream, speculative `early_done`, post-`done` `step_done`, `risk`).
5. **Overlapped Pre-Execution Safety Gate** (`fast_path` + concurrent risk check + safe undo).

However, porting this paradigm naively to 3D robotics fails for **five physical reasons**:

1. **Time-Scale Inversion (Physical Duration >> Token Streaming Time):**
   In 20 Hz robotics, `deepseek-v41-flash-1214` streams 4–6 DSL lines in `~0.1–0.3 s`, whereas Line 1 physically executes for `1.5–3.5 s`. Without evidence-bound admission at dispatch time, Lines 2–6 become stale open-loop commands generated on an outdated visual snapshot.
2. **Self-Occlusion & Self-Caused Visual Change:**
   CUA watchdogs ignore changes within `1.0 s` after an action and ignore `<2%` frame-area regions. In manipulation, grasp slips occur immediately (`<0.3 s`, `<1%` area), while moving the robot arm toward a bowl causes massive pixel change inside the target's ROI. StreamRUA replaces raw pixel-diff replanning with **0-ms deterministic proprioceptive reflexes (`empty_grasp`, `proprio_slip`, `proprio_stall`) + 3D tracked object displacement (`target_shift`)**.
3. **Expected Receipt Updates vs. Global Staleness:**
   Executing `reach` and `close` intentionally alters robot pose and object attachment; global snapshot invalidation wrongly flushes downstream `lift`/`place` lines. StreamRUA introduces **Per-Line Evidence Contracts + Execution Receipts + JIT 3D Pose Re-Binding**: small target drifts (`<= 3.5 cm`) are rebound live without waking the planner, rigid grasp offsets (`grasp_offset_xy`) propagate from `close` receipts to centered placement, and large shifts (`> 6 cm`) trigger immediate epoch invalidation and SSE `aclose()`.
4. **Thinking vs. Latency Trade-Off:**
   Disabling thinking globally cuts Line-1 latency to `121.9 ms` but can miss subtle spatial disambiguation; enabling thinking globally slows TTFM by `4–10x`. **Adaptive Turn Thinking** (`low` on Turn 1 or post-fault recovery, `off` on clean continuation turns) recovers full spatial accuracy while preserving sub-10s episode wall-clock.
5. **Physical Irreversibility:**
   Irreversible physical actions correspond to mid-air releases (`open` above unsupported height) and workspace violations. StreamRUA overlaps `<1 ms` kinematic fast-path admission with live support-proximity verification on `open`, preserving the grasp safely on denial.

## 2. Six Per-Action Robotics Clocks

Every command line logs raw monotonic timestamps and derives six clocks (stored in JSONL, never naively summed):
- `obs`: Age of newest observation snapshot when planner request is sent.
- `net`: HTTP request sent -> response headers received.
- `inf`: Headers received -> first content token of this command line (`line_ms` to `\n`).
- `disp`: Line `\n` complete -> controller acceptance (`queue_wait` + `gate` + `rebind`).
- `phys_resp`: Controller acceptance -> measured physical motion onset (`exec_ms` to primitive completion).
- `fb`: Measured effect timestamp -> next planner/decider request observing it.

## 3. Codebase Layering: General Core vs. Embodiment Adapters

To keep the streaming runtime reusable across single-arm and dual-arm robots, the repository separates the embodiment-agnostic core from thin environment adapters:
- **Embodiment-Agnostic Core (`src/streamrua/`)**:
  - `runtime/brain.py`, `runtime/evidence.py`, `runtime/prompt.py`: SSE streaming planner, KV-cached multi-turn multimodal history (`--enable-history`), adaptive turn thinking, per-line evidence admission & JIT 3D pose re-binding, mid-stream preemption.
  - `commands.py`, `safety/gate.py`: unified manipulation DSL parser and configurable `WorkspaceBounds` / `SafetyGate` (including per-embodiment `default_push_z_m`).
  - `providers/`: OpenAI-compatible streaming clients (`inferhub.py`, `responses.py`).
  - `perception/ring.py`, `perception/scene_table.py`: versioned scene table and observation ring.
- **Embodiment Adapters (`src/streamrua/envs/`)**:
  - `libero_rt.py`: LIBERO / LIBERO-Pro single-arm Panda adapter.
  - `robosuite_rt.py`: RoboSuite single-arm adapter (including dynamic moving targets).
  - `robodojo_rt.py` + `robodojo_constants.py` + `robodojo_kinematics.py` + `robodojo_perception.py` + `robodojo_primitives_{motion,tools,grasp}.py`: modular dual-arm ARX-X5 adapter with calibrated visual grounding (SAM3 + table-calibrated Depth-Anything-V2 + dual-view stereo triangulation) and decomposed manipulation primitive handlers.
