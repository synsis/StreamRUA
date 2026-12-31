<div align="center">

# StreamRUA: Full-Duplex Streaming Robot-Use Agents

**Sub-300 ms First Motion • 25.7 s LIBERO-PRO • 92.0% RoboSuite 1.5 • 0.41 s Paced Override • 14-DoF Dual-Arm Pure RGB**

*Line-by-Line SSE Robot DSL • Commit-Time 3D Evidence Contracts • Silent JIT Pose Re-Binding • Mid-Stream SSE Preemption*

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active_Development_%7C_Frequently_Updated-f59e0b.svg)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![No Privileged State](https://img.shields.io/badge/Perception-No_Privileged_State-0ea5e9.svg)](#architecture)
[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-8b5cf6.svg)](https://synsis.github.io/StreamRUA/)

[Project Page](https://synsis.github.io/StreamRUA/) • [Demos](#live-full-duplex-dashboard-demos) • [Architecture](#architecture) • [Quickstart](#quickstart) • [ARCHITECTURE.md](docs/ARCHITECTURE.md) • [DSL_SPEC.md](docs/DSL_SPEC.md)

</div>

---

> **Repository Reset & Active Development:** This repository was re-initialized cleanly because large local evaluation logs were previously committed by mistake. StreamRUA is under active development and is **frequently updated** (code and benchmarks evolve continuously)—please check back for the latest revision.

## At a Glance: StreamRUA Performance

All 187 canonical StreamRUA episodes (`80` LIBERO-PRO + `40` Standard LIBERO + `25` RoboSuite 1.5 + `42` RoboDojo, plus controlled dynamic/ablation suites) run with **zero privileged simulator state**, **zero policy retraining**, **zero cross-episode memory**, and **zero runtime errors** using `DeepSeek-V4.1-Flash-1214` (and transfer directly to `Kimi-K3.1` and `GPT-6.3-Astra` via OpenAI `/v1/responses` SSE):

| Benchmark | Scope | StreamRUA Accuracy | Mean Wall-Clock | Setup / Latency Highlights |
| :--- | :---: | :---: | :---: | :--- |
| **LIBERO-PRO** | 80 tasks (`4 suites × Swap & Task`, `state=2`) | **63.8%** (`51/80`) | **25.7 s** | Dual-lane (`OSC_POSE` + bounded $\pi_{0.5}$), `adaptive` thinking |
| **Standard LIBERO** | 40 tasks (`10/suite`, `state=0`) | **67.5%** (`27/40`) | **27.1 s** | Purely geometric (zero $\pi_{0.5}$ calls), KV episodic history |
| **CaP-Gym RoboSuite 1.5** | 25 tasks (`5 tasks × 5 seeds`) | **92.0%** (`23/25`) | **58.4 s** | Purely geometric non-privileged RGB-D OBB primitives |
| **RoboDojo Full Suite** | 42 tasks (Isaac Sim 5.1, ARX-X5) | **20.0%** Macro SR / **24.87** | **7.2 min** (`429.6 s`) | 14-DoF dual-arm, 3-camera pure RGB (zero depth sensors) |
| **Paced 20 Hz Human Override** | `N=10` (Spatial-Swap) | **70.0%** (`low`) / **60.0%** (`off`) | **16.7 s** (`off`) | **290.9 ms** post-scan TTFM, **0.41 s** override→action |

> [!IMPORTANT]
> **Latency Note:** Sub-300 ms TTFM numbers were measured on a **co-located LAN self-hosted** `DeepSeek-V4.1-Flash-1214` endpoint; public WAN APIs typically see ~700–950 ms TTFM due to network and serving latency.

---

## Live Full-Duplex Dashboard Demos

All four recordings below are **100% genuine live rollouts** with `DeepSeek-V4.1-Flash-1214`, zero privileged simulator state, and synchronized **StreamRUA SSE vs. Arm Motion** dual-track Gantt timelines driven verbatim by each run's `events.jsonl` Six-Clock timestamps (top row: **exact 1× real-time** paced 20 Hz LIBERO-PRO; bottom row: **2.0× playback** of multi-turn precision RoboSuite 1.5 and Isaac Sim 5.1 dual-arm 14-DoF pure-RGB rollouts):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/override_dashboard.gif" alt="1x Real-Time Mid-Flight Human Override Dashboard Demo" width="100%" /><br />
      <b>Mid-Flight Human Override (1× Real-Time, 20 Hz)</b><br />
      <sub>LIBERO-PRO Spatial-Swap • Live mid-stream preemption + 0.5 ms handoff • 3 turns • <b>13.5 s WIN</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/jit_rebind_dashboard.gif" alt="1x Real-Time Continuous Drift JIT 3D Re-Binding Dashboard Demo" width="100%" /><br />
      <b>Continuous 2.9 cm Drift → Silent JIT 3D Re-Bind (1× Real-Time)</b><br />
      <sub>LIBERO-PRO Spatial-Swap • <b>2 silent JIT re-binds</b> • <b>0 invalidations</b> • 2 turns • <b>12.4 s WIN</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/robodojo_stack_dashboard.gif" alt="Isaac Sim 5.1 Dual-Arm 14-DoF Pure-RGB Stacking Demo" width="100%" /><br />
      <b>Isaac Sim 5.1 Dual-Arm 14-DoF Pure-RGB (ARX-X5)</b><br />
      <sub>3-camera ARX-X5 <code>stack_blocks</code> (0 depth) • 2 stereo JIT re-binds • 5 turns • <b>48.3 s (100/100 WIN)</b> (2.0×)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/robosuite_nut_dashboard.gif" alt="CaP-Gym RoboSuite 1.5 Precision Nut Assembly Demo" width="100%" /><br />
      <b>CaP-Gym RoboSuite 1.5 Precision Nut Assembly (RGB-D OBB)</b><br />
      <sub>Non-privileged handle grasp + 90° alignment + Z-stall insertion • 2 turns • <b>47.4 s WIN</b> (2.0×)</sub>
    </td>
  </tr>
</table>

---

## Architecture

Turn-blocking Robot-Use Agents freeze the robot until an entire Python script or JSON queue finishes generating. Directly porting desktop streaming ([Freefall](https://github.com/walidboulanouar/freefall) / OpenAI Skydive) to 3D manipulation breaks under **time-scale inversion**: SSE line streaming finishes in `~0.2 s` while executing Line 1 takes `1.5–3.5 s`, leaving queued lines stale if objects drift, grasps slip, or a human changes the goal.

**StreamRUA** turns every streamed newline into a speculative candidate checked at **commit time** against live 3D perception and proprioception:
1. **Full-Duplex Dual-Lane Streaming**: Dispatches terse typed lines (`reach`, `close`, `open`, `press`, `lift`, `skill`) immediately on `\n` (`121.9 ms` Line-1 without thinking), unifying geometric `OSC_POSE` / 14-DoF bimanual IK control with bounded 5-step chunk-interruptible $\pi_{0.5}$ VLA skills.
2. **Silent JIT 3D Pose Re-Binding**: Absorbs local drifts (`<= 3.5 cm` grasp) and pure-RGB monocular-to-stereo triangulations in place with **zero planner wakeups** (eliminating `22 → 0` queue invalidations under paced 20 Hz drift).
3. **Mid-Stream Epoch Preemption & Release Gating**: Continuously monitors `>6 cm` shifts, 0-ms proprioceptive faults (`empty_grasp`, `proprio_slip`, `proprio_stall`), and live human overrides—immediately closing the active SSE stream, flushing stale lines, and guarding irreversible `open` releases via `hold_grasp` recovery.
4. **Six Per-Action Robotics Clocks**: Independently logs `obs`, `stream`, `disp`, `phys_resp`, `exec`, and `fb` on every dispatched line alongside episode TTFM.

<p align="center">
  <img src="assets/figures/arch_diagram.png" alt="StreamRUA Full-Duplex Dual-Lane Streaming Architecture" width="96%" />
</p>

---

## Quickstart

```bash
git clone https://github.com/synsis/StreamRUA.git
cd StreamRUA
pip install -e ".[dev]"

# 1. Run offline unit tests
pytest -v tests/

# 2. Run official LIBERO-PRO evaluation (sim-paused or --realtime-1x)
export OPENAI_API_KEY="your-api-key"
python scripts/run_libero_eval.py \
  --suite libero_spatial_swap --tasks 0-9 --init-state-idx 2 --camera-size 512 \
  --model deepseek-v41-flash-1214 --dispatch-mode stream_evidence --thinking-policy adaptive \
  --output-dir outputs/demo_spatial_swap
```

---

## Repository Structure

```text
StreamRUA/
├── assets/demos/           # Flagship dark-HUD dual-track dashboard demo GIFs (1x override, 1x JIT, Isaac Sim dual-arm, RoboSuite)
├── docs/                   # GitHub Pages showcase (index.html), Architecture, Robot DSL specification, and design notes
├── src/streamrua/          # Full-duplex streaming runtime, Scene Table, SafetyGate, EvidenceAdmission, LIBERO/RoboSuite/Isaac Sim adapters
├── scripts/                # Multimodal SSE probe, LIBERO/RoboSuite/Isaac Sim eval runners, and demo GIF generators
└── tests/                  # Offline unit tests
```

---

## Provenance

StreamRUA adapts the streaming execution pattern of Computer-Use Agents ([Freefall](https://github.com/walidboulanouar/freefall) / OpenAI Skydive) to 3D robotic manipulation. To keep component attribution transparent:

| Provenance | Components |
| :--- | :--- |
| **Adapted from [Freefall](https://github.com/walidboulanouar/freefall)** | Newline-delimited SSE command dispatch (`LineParser`), versioned element table pattern, overlapped pre-execution `SafetyGate` architecture, and the Six Per-Action Clocks schema (`app_response` → `phys_resp`). |
| **StreamRUA** | Commit-time Per-Line 3D Evidence Contracts with silent JIT 3D pose re-binding (local drift `<= 3.5–6.0 cm`, continuous 20 Hz approach refresh, and one-time pure-RGB monocular-to-stereo calibration within `8.0 cm` XY / `10.0 cm` Z bounds), mid-stream SSE preemption on `>6.0 cm` shifts or live human instruction overrides under paced 20 Hz simulation, pre-execution release-height gating on DSL `open` (`hold_grasp`), orthogonal Adaptive Turn Thinking (`off`/`low`/`medium`/`high`/`adaptive`, default `low→off`), and optional intra-episode KV episodic history (`--enable-history`, pinning Turn 1). |

## License

StreamRUA is released under the MIT License ([LICENSE](LICENSE)). Attribution and academic citation are warmly appreciated.
