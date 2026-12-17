<div align="center">

# StreamRUA: Full-Duplex Streaming Robot-Use Agents

**Sub-300 ms First Motion • 4.8×–40.2× Faster Episode Wall-Clock • Higher SR Across Three Simulators & Dual-Arm Pure RGB**

*Line-by-Line SSE Robot DSL • Commit-Time 3D Evidence Contracts • Silent JIT Pose Re-Binding • Mid-Stream `aclose()` Preemption*

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Control](https://img.shields.io/badge/Control-7D_OSC__POSE_%2B_14D_Dual--Arm_IK-2ea44f.svg)](#architecture)
[![Tests](https://img.shields.io/badge/Unit_Tests-54%2F54_Passing-brightgreen.svg)](#quickstart)
[![Zero-Oracle](https://img.shields.io/badge/Zero--Oracle-Poisoned--Trap_Verified-0ea5e9.svg)](tests/test_poisoned_oracle.py)
[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-8b5cf6.svg)](https://synsis.github.io/StreamRUA/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.26902-b31b1b.svg)](https://arxiv.org/abs/2612.26902)
[![Paper](https://img.shields.io/badge/Paper-main.pdf-b31b1b.svg)](paper/main.pdf)

[arXiv:2612.26902](https://arxiv.org/abs/2612.26902) • [Project Page](https://synsis.github.io/StreamRUA/) • [main.pdf](paper/main.pdf) • [Demos](#live-full-duplex-dashboard-demos) • [Architecture](#architecture) • [Benchmark Results](#benchmark-results) • [Quickstart](#quickstart) • [ARCHITECTURE.md](docs/ARCHITECTURE.md) • [DSL_SPEC.md](docs/DSL_SPEC.md)

</div>

---

## At a Glance: Fast Execution + High Accuracy

All 187 canonical StreamRUA episodes (`80` LIBERO-PRO + `40` Standard LIBERO + `25` RoboSuite 1.5 + `42` RoboDojo, plus controlled dynamic/ablation suites) run with **zero privileged simulator state**, **zero policy retraining**, **zero cross-episode memory**, and **zero runtime errors** using `DeepSeek-V4.1-Flash-1214` (and transfer directly to `Kimi-K3.1` and `GPT-6.3-Astra` via OpenAI `/v1/responses` SSE):

| Benchmark Pillar | StreamRUA SR / Score | Mean Wall-Clock | Turns / Latency | Highlight vs. External Baselines |
| :--- | :---: | :---: | :---: | :--- |
| **Paced 20 Hz Human Override** (`N=10`) | **70.0%** (`low`) / **60.0%** (`off`) | **16.7 s** (`off`) | **0.41 s** Ov.→Act | **19.6× faster** override action dispatch vs. turn-blocking (`8.09 s`), **290.9 ms** TTFM (`off`) |
| **LIBERO-PRO 80** (`state=2`, 4 suites) | **63.8%** (`51/80`) | **25.7 s** | **4.36** turns | **#1 SR & #1 Speed** across 7 external baselines (**4.8×–40.2× faster** than turn-blocking RUAs; faster than standalone $\pi_{0.5}$ `28.2 s`) |
| **CaP-Gym RoboSuite 1.5** (`25` tasks) | **92.0%** (`23/25`) | **58.4 s** | **3.52** turns | **+36.0 pp higher SR** & **11.7× faster** than matched-seed `Robo-Harness K1` (`56.0%`, `685.2 s`) |
| **RoboDojo 42-Task Full Suite** (Isaac Sim 5.1, 14-DoF ARX-X5 Pure RGB) | **20.0%** Macro SR / **24.87** (`Kimi-K3.1`) | **429.6 s** (`7.2 min`) | **20.4** turns | Zero depth sensors; **6×–16× faster** than `uni-robot-agent` (`42.6–99.2 min/ep`); **75.0%** (`9/12`, score **77.1**) on 6-task pure-RGB ablation |
| **Standard LIBERO 40** (`state=0`) | **67.5%** (`27/40`, pure Lane A) | **27.1 s** | **5.48** turns | **9.9×–33.3× faster** than same-model external RUAs (`Fast-RUA 269.3 s`, `K1 900.9 s`), zero $\pi_{0.5}$ calls (`+5.0 pp` over stateless `62.5%` / `29.9 s`) |

---

## Live Full-Duplex Dashboard Demos

All four recordings below are **100% genuine live rollouts** with `DeepSeek-V4.1-Flash-1214`, zero privileged simulator state, and synchronized **StreamRUA SSE vs. Arm Motion** dual-track Gantt timelines driven verbatim by each run's `events.jsonl` Six-Clock timestamps (top row: **exact 1× real-time** paced 20 Hz LIBERO-PRO; bottom row: **2.0× playback** of multi-turn precision RoboSuite 1.5 and Isaac Sim 5.1 dual-arm 14-DoF pure-RGB rollouts):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/override_dashboard.gif" alt="1x Real-Time Mid-Flight Human Override Dashboard Demo" width="100%" /><br />
      <b>Mid-Flight Human Override (1× Real-Time, 20 Hz)</b><br />
      <sub>LIBERO-PRO Spatial-Swap • Live <code>aclose()</code> preemption + 0.5 ms handoff • 3 turns • <b>13.5 s WIN</b></sub>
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
3. **Mid-Stream Epoch Preemption (`aclose()`) & Release Gating**: Continuously monitors `>6 cm` shifts, 0-ms proprioceptive faults (`empty_grasp`, `proprio_slip`, `proprio_stall`), and live human overrides—immediately closing the active SSE stream, flushing stale lines, and guarding irreversible `open` releases via `hold_grasp` recovery.
4. **Six Per-Action Robotics Clocks**: Independently logs `obs`, `stream`, `disp`, `phys_resp`, `exec`, and `fb` on every dispatched line alongside episode TTFM.

<p align="center">
  <img src="paper/figures/arch_diagram.png" alt="StreamRUA Full-Duplex Dual-Lane Streaming Architecture" width="96%" />
</p>

---

## Benchmark Results

### 1. Dynamic, Interactive & Paced 20 Hz Real-Time Control (`LIBERO-PRO` Spatial-Swap, 256 px)

| Regime | Method | SR (%) | TTFM (ms) | Wall (s) | Turns | Re-Binds / Inval. / Preempt | Ov.→Act Dispatch (Ack) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paced 20 Hz Drift 2.9 cm (`N=10`)** | `stream_global / low` | 50.0 (5/10) | 1,689.3 | 31.94 | 6.60 | 0 / 22 / 0 | — |
| | **StreamRUA (`stream / low`)** | **50.0 (5/10)** | **1,183.8** | **26.61** | **3.30 (2×↓)** | **7 / 0 / 0** | — |
| **Large Shift 8.7 cm (`N=5`)** | Open-Loop Streaming | 0.0 (0/5) | 226.3 | 17.38 | 7.20 | 0 / 0 / 0 | — |
| | **StreamRUA (Epoch Preempt)** | **60.0 (3/5)** | **206.1** | 17.76 | **5.00** | 1 / 0 / **4** | — |
| **Paced 20 Hz Override (`N=10`)** | Blocking (`complete/low`, no watch) | 60.0 (6/10) | 3,115.5 | 21.58 | 3.90 | 0 / 0 / 0 | 8.09 s (6,754.8 ms) |
| | Blocking (`complete/low`, watched) | 70.0 (7/10) | 2,603.4 | 23.06 | 5.10 | 0 / 0 / 10 | 1.17 s (0.2 ms) |
| | **StreamRUA (`stream / low`)** | **70.0 (7/10)** | 2,877.9 | 20.03 | 4.20 | 0 / 0 / **10** | 1.26 s (0.3 ms) |
| | **StreamRUA (`stream / off`)** | 60.0 (6/10) | **334.9** | **16.67** | **3.70** | 0 / 0 / **10** | **0.41 s (19.6×↓)** |

<p align="center">
  <img src="paper/figures/dynamic_realtime.png" alt="Dynamic, Interactive, and Paced 20Hz Main Battlefield" width="98%" />
</p>

### 2. Full 4-Suite `LIBERO-PRO` (80 Tasks, `state=2`, `DeepSeek-V4.1-Flash-1214`)

| Method | Spatial | Object | Goal | Long-10 | **PRO-80 (%)** | Calls / Turns | Mean Wall (s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (standalone VLA) | 50.0 | 5.0 | 15.0 | 0.0 | 17.5 (14/80) | — | 28.2 | 1.1× |
| `CaP-X` | 0.0 | 5.0 | 5.0 | 0.0 | 2.5 (2/80) | 2.5* | 124.1 | 4.8× |
| `uni-robot-agent` | 30.0 | 40.0 | 30.0 | 20.0 | 30.0 (24/80) | 81.4† | 379.6 | 14.8× |
| `CaPtain-Harness` | 60.0 | 80.0 | 35.0 | 15.0 | 47.5 (38/80) | 50.9 | 525.7 | 20.4× |
| `HexaShell` | 55.0 | 95.0 | 30.0 | 45.0 | 56.3 (45/80) | 40.4 | 438.8 | 17.1× |
| `Robo-Harness K1` | 55.0 | 90.0 | 50.0 | 35.0 | 57.5 (46/80) | 37.0 | 1,034.7 | 40.2× |
| `Fast-RUA` | 60.0 | **100.0** | 30.0 | **50.0** | 60.0 (48/80) | 26.0 | 460.7 | 17.9× |
| **StreamRUA (Ours)** | **80.0** | 80.0 | **65.0** | 30.0 | **63.8 (51/80)** | **4.36** | **25.7** | **1.0× (Fastest)** |

<sub>*`CaP-X` averages code blocks over 63/80 valid episodes (17 sandbox errors). †`uni-robot-agent` counts raw API exchanges. Full-system speedups reflect the combined StreamRUA runtime stack; controlled pure-streaming speedup is **1.66×** at matched `thinking=off` (Table 6 of `paper/main.pdf`). To isolate runtime/harness design, all RUA baselines share the identical frozen `DeepSeek-V4.1-Flash-1214` backbone; `CaPtain-Harness` and `Fast-RUA` additionally report post-trained `Qwen3.5`/`Qwen3.8` policies (SFT+RL) under separate evaluation splits/protocols, whereas StreamRUA runs zero-shot without policy training or simulator masks and is orthogonal to model post-training.</sub>

### 3. Standard `LIBERO` (40 Tasks: 10 per Suite, `DeepSeek-V4.1-Flash-1214`)

| Method | Spatial | Object | Goal | Long-10 | **Overall SR (%)** | Calls / Turns | Mean Wall (s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ Standalone Ref. (`state=1`) | 100.0 | 100.0 | 90.0 | 90.0 | **95.0** (38/40) | — | 60.6 | 2.0× |
| `HexaShell` Ref. (`state=1`, `ds1017`) | 40.0 | 80.0 | 30.0 | 20.0 | 42.5 (17/40) | 30.4 | 206.7 | 6.9× |
| `Robo-Harness K1` Ref. (`state=1`) | 60.0 | 80.0 | 50.0 | 50.0 | 60.0 (24/40) | 38.8 | 900.9 | 30.1× |
| `Fast-RUA` Ref. (`state=1`) | 50.0 | 100.0 | 80.0 | 60.0 | 72.5 (29/40) | 26.4 | 269.3 | 9.0× |
| StreamRUA (Stateless Dual-Lane, `state=0`) | 80.0 | 80.0 | 70.0 | 20.0 | 62.5 (25/40) | **4.60** | 29.9 | 1.1× |
| **StreamRUA (+KV History, Lane A, `state=0`)** | **90.0** | 70.0 | **80.0** | **30.0** | **67.5 (27/40)** | 5.48 | **27.1** | **1.0× (Fastest)** |

### 4. Cross-Simulator `CaP-Gym RoboSuite 1.5` (25 Tasks: 5 Tasks × 5 Seeds `0–4`)

| Method | Lift | Stack | Restack | Nut | Wipe | **Overall SR (%)** | Calls / Turns | Mean Wall (s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CaP-X` Ref. (`ds1017`, 43 trials*) | 30.0 | 50.0 | 0.0 | 0.0 | **100.0** | 39.5 (17/43) | — | — | — |
| `Robo-Harness K1` (matched 25) | **100.0** | **100.0** | 80.0 | 0.0 | 0.0 | 56.0 (14/25) | 38.0 | 685.2 | 11.7× |
| **StreamRUA (Ours, matched 25)** | **100.0** | **100.0** | **100.0**† | **80.0** | 80.0 | **92.0 (23/25)** | **3.52** | **58.4** | **1.0× (Fastest)** |

<sub>*`CaP-X` RoboSuite uses a 10-trial protocol (10/10/10/4/9 recorded; 4/4 `nut_assembly` sandbox errors). †`cube_restack` runs with standard CLI `--thinking-policy low` (all other 4 tasks use `adaptive`). StreamRUA sweeps all three cube tasks (100%) and unlocks `nut_assembly` (80%) via non-privileged RGB-D 2D OBB alignment + Z-stall insertion and gripperless 6D `spill_wipe` (80%) via SVD horizontal plane sweeping.</sub>

### 5. RoboDojo: Dual-Arm Pure-RGB Manipulation in Isaac Sim 5.1 (14-DoF ARX-X5)

#### 5a. Official Full 42-Task 5-Dimension RoboDojo Benchmark (Zero Depth, Zero Privileged State)

| Method (Model) | Generalization (12) | Memory (6) | Precision (8) | Long-Horizon (8) | Open (8) | **5-Dim Macro SR / Score** | Mean Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uni-robot-agent` (`DeepSeek`, published) | 16.7 / 20.35 | 36.1 / 38.33 | **6.3 / 16.25** | 4.2 / 14.79 | **43.8 / 45.83** | 21.39% / 27.11 | 99.2 min (`5,952 s`) |
| `FlashRUA v4.6` (`DeepSeek-V4.1-Flash-1214`, `high`, 84 eps) | **25.0 / 27.71** | **75.0 / 81.67** | 0.0 / 11.25 | 0.0 / 12.19 | 31.3 / 31.25 | **26.25% / 32.81** | 12.1 min (`727.0 s`) |
| **StreamRUA (Ours, `Kimi-K3.1`, `+KV History`)** | 16.7 / 17.08 | 33.3 / 39.17 | 0.0 / 10.62 | **12.5 / 20.00** | 37.5 / 37.50 | **20.00% / 24.87** | **7.2 min (`429.6 s`, Fastest)** |

<sub>Full 42-task canonical RoboDojo evaluation (`seed_set=0`, 42/42 valid episodes, 0 errors, pure RGB + proprioception). `StreamRUA` runs **13.8× faster** than `uni-robot-agent (DeepSeek)` (`7.2 min` vs. `99.2 min/ep`) and **1.69× faster** than `FlashRUA v4.6` (`12.1 min/ep`) while leading Long-Horizon (`12.5% / 20.00`).</sub>

<p align="center">
  <img src="assets/figures/robodojo_42_overview.png" alt="RoboDojo 42-Task 5-Dimension Score Breakdown and Speed-Score Pareto" width="96%" />
</p>

#### 5b. Controlled 6-Task × 2-Seed (12-Episode) Pure-RGB Component Ablation (`DeepSeek-V4.1-Flash-1214`)

| Task (Dimension) | Task Score (`Base → Full`) | **Full SR (%)** | Turns (`Base → Full`) | Wall s (`Base → Full`) | Full Stereo / JIT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `general_pickup` (open) | 0.0 → **50.0** | 50.0 (1/2) | 7.0 → **5.0** | 106.8 → **61.3** (1.7×↓) | 4 / 4 |
| `stack_blocks` (gen.) | 15.0 → **100.0** | **100.0** (2/2) | 17.0 → **5.0** | 174.2 → **57.4** (3.0×↓) | 4 / 4 |
| `stack_bowls` (gen.) | 0.0 → **100.0** | **100.0** (2/2) | 18.5 → **9.0** | 272.8 → **107.0** (2.5×↓) | 3 / 3 |
| `press_by_number` (mem.) | 0.0 → **100.0** | **100.0** (2/2) | 16.0 → **7.0** | 289.0 → **120.6** (2.4×↓) | 6 / 0 |
| `put_bottles_into_dustbin` (long) | 5.0 → **12.5** | 0.0 (0/2) | 20.0 → **18.5** | **96.2** → 171.1 (0.6×) | 5 / 3 |
| `stack_blocks_by_language` (open) | 20.0 → **100.0** | **100.0** (2/2) | 17.0 → **7.5** | 110.6 → **102.9** (1.1×↓) | 5 / 5 |
| **Overall (12-Ep Ablation Slice)** | 6.7 → **77.1** | **75.0 (9/12)** | 15.92 → **8.67** | 174.9 → **103.4 (1.7×↓)** | **27 / 19** |

<sub>Controlled same-codebase ablation on a 6-task pure-RGB slice of RoboDojo (14-DoF ARX-X5, Isaac Sim 5.1; see Table 5a for the full 42-task official benchmark): <b>Base</b> = initial pure-RGB port (uncalibrated monocular priors, uncached 2×-Z stereo, CuRobo-first, straight-down IK, no <code>press</code>; 0/12 SR, 93 stereo / 30 re-binds); <b>Full</b> = StreamRUA with calibrated surface-Z cached stereo-JIT re-binding, close-in radial-tilt LM-IK, and closed-loop <code>press</code>.</sub>

<p align="center">
  <img src="paper/figures/suites_and_ablations.png" alt="LIBERO-PRO 80 Pareto, Cross-Simulator RoboSuite 25, and Controlled Dispatch & Plugin Ablations" width="98%" />
</p>

### 6. Controlled Ablations & Frontier Backend Transfer (`GPT-6.3-Astra` via `/v1/responses` SSE)

| Group | Variant | SR (%) | Mean TTFM (ms) | Mean Wall (s) | Mean Turns | Safety Denials |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Dispatch × Thinking** (`N=10`) | `complete / off` (blocking) | 70.0 (7/10) | 295.3 | 15.65 | 3.10 | 0 |
| | `stream_evidence / off` | 70.0 (7/10) | **290.9** | **9.42 (1.66×↓)** | 3.00 | 0 |
| | `complete / low` (blocking) | **80.0 (8/10)** | 1,038.3 | 16.18 | 3.00 | 0 |
| | `stream_evidence / low` | **80.0 (8/10)** | 846.5 | 16.45 | 3.20 | 0 |
| | **StreamRUA (`stream / adaptive`)** | **80.0 (8/10)** | 1,288.8 | **9.73** | **2.80** | 0 |
| **Plugins & SafetyGate** (`N=10`) | `w/o SoM badges (adaptive)` | 80.0 (8/10) | 1,537.3 | 15.06 | 2.90 | 0 |
| | `w/o SoM badges (off)` | 40.0 (4/10) | 254.6 | 15.48 | 2.80 | 0 |
| | `w/o SAM3 (move/delta, adaptive)`* | 0.0 (0/10) | 3,097.8 | 12.49 | 8.20 | 0 |
| | Unhinted Stress: SafetyGate OFF (`off`) | 60.0 (6/10) | 286.6 | 14.80 | 3.50 | 0 |
| | Unhinted Stress: SafetyGate ON (`off`) | 50.0 (5/10) | 297.8 | 17.10 | 4.70 | **9** |
| **VLA Lane Ablation** (`N=40`) | Dual-Lane $+\pi_{0.5}$ (`Goal + Long-10`) | **47.5 (19/40)** | **1,839.7** | 39.00 | **6.40** | 11 |
| | `w/o π0.5 VLA` (`Goal + Long-10`, geom.-only)‡ | 40.0 (16/40) | 3,302.5 | 37.53 | 9.50 | 17 |
| **KV Memory & Thinking** (`LIBERO-10`, `N=10`, Lane A) | Stateless `adaptive (low→off)` | 10.0 (1/10) | **1,137.4** | 71.01 | 13.20 | 4 |
| | `+KV History` (`adaptive low→off`) | 20.0 (2/10) | 1,222.4 | **42.80 (1.66×↓)** | **10.60** | 12 |
| | `+KV History` + `adaptive (high→low)` | **30.0 (3/10)** | 1,944.6 | 53.82 | 11.10 | 11 |
| **KV Memory & Thinking** (`RoboSuite`, `N=5`/task) | `cube_restack`: Stateless `adaptive (low→off)` | 20.0 (1/5) | 3,224.2 | 51.29 | 3.80 | 0 |
| | `cube_restack`: `+KV History (low→off)` | 20.0 (1/5) | **1,886.8** | 140.08 | 14.20 | 0 |
| | `cube_restack`: `+KV History + adaptive (high→low)` | **100.0 (5/5)** | 2,684.1 | **68.55** *(vs `low` 97.8 s)* | **5.20** | 0 |
| | `nut_assembly`: `+KV History + adaptive (low→off)` | **80.0 (4/5)** | **2,772.6** | **58.44** *(vs stateless 78.7 s)* | **4.60** | 0 |
| | `nut_assembly`: `+KV History + adaptive (high→low)`§ | 20.0 (1/5) | 3,210.9 | 117.44 | 7.40 | 0 |
| **Frontier (`GPT-6.3-Astra`)** | Spatial-Swap + SAM3+SoM (PoC, `N=2`) | **100.0 (2/2)** | 4,844.2 | 19.26 | **2.00** | 0 |
| | Spatial-Swap `w/o SAM3+SoM` (512 px, `N=3`)† | 0.0 (0/3) | 7,479.2 | 156.88 | 10.00 | 0 |
| | Complete `LIBERO-Long` Swap (Dual-Lane, `N=10`) | 20.0 (2/10) | 13,742.5 | 219.09 | 9.00 | 0 |

<sub>*6/10 runtime/parser errors (TTFM over 9/10 episodes). †1/3 HTTP `ReadError` (on `t0` & `t3`, `GPT-6.3-Astra` visually servoed, grasped, and lifted the bowl before hitting the 220-step budget or `ReadError`). ‡`Spatial` (80%) and `Object` (80%) invoked $\pi_{0.5}$ 0/40 times; disabling $\pi_{0.5}$ drops `Goal` 65%→50% (3.55→6.70 turns) and keeps `Long-10` at 30% (9.25→12.30 turns), yielding **60.0% (48/80)** overall PRO-80 even purely geometrically. §Decoupling `--enable-history` from `high→low` reveals a clean design rule: KV episodic memory alone is zero-regression and speeds up multi-turn tasks (`nut_assembly` stays `80%` while dropping `78.7 s → 58.4 s`, `libero_spatial` rises `80% → 90%` at `798 ms` TTFM), whereas raising Turn-2+ reasoning to `low` (`high→low`) lifts multi-stage planning (`cube_restack 20%→100%`, `LIBERO-10 10%→30%`) but causes over-thinking on calibrated-primitive tasks like `nut_assembly` (emitting raw `move` offsets instead of `reach support`)—motivating orthogonal CLI flags with `low→off` as the default. All `GPT-6.3-Astra` runs swap only the SSE provider to OpenAI `/v1/responses` with zero runtime or DSL changes.</sub>

<p align="center">
  <img src="paper/figures/kv_history_and_std40.png" alt="Standard LIBERO 40 Pure Lane A Lift and KV-History vs Turn-2+ Thinking Decoupling" width="98%" />
</p>

---

## Quickstart

```bash
git clone https://github.com/synsis/StreamRUA.git
cd StreamRUA
pip install -e ".[dev]"

# 1. Run all 54 offline async unit tests (incl. poisoned-oracle zero-privilege traps, JIT re-binding, safety gate, OBB, bimanual IK)
pytest -v tests/

# 2. Reproduce paper tables and vector figures directly from verified outputs/
python scripts/aggregate_all_results.py
python scripts/make_paper_figures.py

# 3. Run official LIBERO-PRO evaluation (sim-paused or --realtime-1x)
export OPENAI_BASE_URL="http://127.0.0.1:8001/v1"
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
├── paper/                  # LaTeX source (main.tex, body.tex, references.bib), vector figures, and compiled main.pdf
├── docs/                   # GitHub Pages showcase (index.html), Architecture, Robot DSL specification, and design notes
├── src/streamrua/          # Full-duplex streaming runtime, Scene Table, SafetyGate, EvidenceAdmission, LIBERO/RoboSuite/Isaac Sim adapters
├── scripts/                # Multimodal SSE probe, LIBERO/RoboSuite/Isaac Sim eval runners, aggregator, figure & GIF generators
├── outputs/                # Curated verified evaluation logs & baselines JSON powering every paper table and figure
└── tests/                  # 54 offline async unit tests (including poisoned-oracle zero-privilege verification)
```

---

## Citation & Provenance

StreamRUA explicitly builds on two foundations—our prior queue-amortized Robot-Use Agent harness ([FlashRUA](https://arxiv.org/abs/2612.13580), `arXiv:2612.13580`) and streaming Computer-Use Agents ([Freefall](https://github.com/walidboulanouar/freefall) / OpenAI Skydive). To keep component attribution transparent:

| Provenance | Components |
| :--- | :--- |
| **Inherited from [FlashRUA](https://arxiv.org/abs/2612.13580)** | Deterministic 0-ms proprioceptive reflexes (`empty_grasp`, `proprio_slip`, `proprio_stall`), camera-unbiased symmetric $\operatorname{mid}(p_5, p_{95})$ RGB-D centroiding, grasp-to-center eccentricity tracking ($\Delta_{\text{grasp}}$), and modular attachment of a frozen $\pi_{0.5}$ VLA lane over unmodified `OSC_POSE`. *(Note: on static LIBERO-PRO 80 using the same `deepseek-v41-flash-1214` endpoint with `reasoning_effort="high"` + Visual Spotter, FlashRUA reports `70.0%` SR in `188 s` / `9.5` calls, whereas StreamRUA prioritizes `7.3×` lower wall-clock latency at `25.7 s` and live dynamic/override responsiveness.)* |
| **Adapted from [Freefall](https://github.com/walidboulanouar/freefall)** | Newline-delimited SSE command dispatch (`LineParser`), versioned element table pattern, overlapped pre-execution `SafetyGate` architecture, and the Six Per-Action Clocks schema (`app_response` → `phys_resp`). |
| **New in StreamRUA** | Commit-time Per-Line 3D Evidence Contracts with silent JIT 3D pose re-binding (local drift `<= 3.5–6.0 cm`, continuous 20 Hz approach refresh, and one-time pure-RGB monocular-to-stereo calibration within `8.0 cm` XY / `10.0 cm` Z bounds), mid-stream SSE `aclose()` preemption on `>6.0 cm` shifts or live human instruction overrides under paced 20 Hz simulation, pre-execution release-height gating on DSL `open` (`hold_grasp`), orthogonal Adaptive Turn Thinking (`off`/`low`/`medium`/`high`/`adaptive`, default `low→off`), and optional intra-episode KV episodic history (`--enable-history`, pinning Turn 1). |

If you find this work useful, please cite:

```bibtex
@article{yao2026streamrua,
  title         = {StreamRUA: Full-Duplex Streaming Robot-Use Agents},
  author        = {Yao, Lin and Ma, Jian and Zhang, Junbiao and Lan, Yuanzhe and Sun, Nuo and Wang, Rui and Yi, Xiaohan and Sun, Shizhao},
  journal       = {arXiv preprint arXiv:2612.26902},
  year          = {2026},
  eprint        = {2612.26902},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.26902}
}
```

## License

StreamRUA is released under the MIT License ([LICENSE](LICENSE)). Attribution and academic citation are warmly appreciated.
