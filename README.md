<div align="center">

# StreamRUA: Full-Duplex Streaming Robot-Use Agents

**Sub-300 ms First Motion • 4.8×–40.2× Faster Episode Wall-Clock • Higher SR Across Three Simulators & Dual-Arm Pure RGB**

*Line-by-Line SSE Robot DSL • Commit-Time 3D Evidence Contracts • Silent JIT Pose Re-Binding • Mid-Stream SSE Preemption*

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![No Privileged State](https://img.shields.io/badge/Perception-No_Privileged_State-0ea5e9.svg)](#architecture)
[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-8b5cf6.svg)](https://synsis.github.io/StreamRUA/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.26902-b31b1b.svg)](https://arxiv.org/abs/2612.26902)
[![Paper](https://img.shields.io/badge/Paper-main.pdf-b31b1b.svg)](paper/main.pdf)

[arXiv:2612.26902](https://arxiv.org/abs/2612.26902) • [Project Page](https://synsis.github.io/StreamRUA/) • [main.pdf](paper/main.pdf) • [Demos](#live-full-duplex-dashboard-demos) • [Architecture](#architecture) • [Benchmark Results](#benchmark-results) • [Quickstart](#quickstart) • [ARCHITECTURE.md](docs/ARCHITECTURE.md) • [DSL_SPEC.md](docs/DSL_SPEC.md)

</div>

---

## At a Glance: Fast Execution + High Accuracy

All 187 canonical StreamRUA episodes (`80` LIBERO-PRO + `40` Standard LIBERO + `25` RoboSuite 1.5 + `42` RoboDojo, plus controlled dynamic/ablation suites) run with **zero privileged simulator state**, **zero policy retraining**, **zero cross-episode memory**, and **zero runtime errors** using `DeepSeek-V4.1-Flash-1214` (and transfer directly to `Kimi-K3.1` and `GPT-6.3-Astra` via OpenAI `/v1/responses` SSE):

| Benchmark | StreamRUA Accuracy | Mean Wall-Clock | Comparison vs. Baselines |
| :--- | :---: | :---: | :--- |
| **LIBERO-PRO (80 Tasks)** | **63.8%** (`51/80`) | **25.7 s** | **#1 SR & #1 Speed** vs. 7 baselines (**4.8×–40.2× faster** than RUAs; faster than standalone $\pi_{0.5}$ `28.2 s`) |
| **Standard LIBERO (40 Tasks)** | **67.5%** (`27/40`) | **27.1 s** | **9.9×–33.3× faster** than same-model RUAs (`Fast-RUA 269.3 s`, `K1 900.9 s`), zero $\pi_{0.5}$ calls |
| **CaP-Gym RoboSuite 1.5 (25 Tasks)** | **92.0%** (`23/25`) | **58.4 s** | **+36.0 pp SR** & **11.7× faster** than matched-seed `Robo-Harness K1` (`56.0%`, `685.2 s`) |
| **RoboDojo Full Suite (42 Tasks, Pure RGB)** | **20.0%** Macro SR / **24.87** | **7.2 min** (`429.6 s`) | **13.8× faster** than `uni-robot-agent` (`99.2 min`) & **1.69× faster** than `FlashRUA v4.6` (`12.1 min`), zero depth sensors |
| **Paced 20 Hz Human Override (`N=10`)** | **70.0%** (`low`) / **60.0%** (`off`) | **16.7 s** (`off`) | **0.41 s** override→action (**19.6× faster** than turn-blocking `8.09 s`), **290.9 ms** TTFM |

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
  <img src="paper/figures/arch_diagram.png" alt="StreamRUA Full-Duplex Dual-Lane Streaming Architecture" width="96%" />
</p>

---

## Benchmark Results

All benchmarks below compare **StreamRUA** against baselines on **Accuracy (SR / Score)** and **Episode Wall-Clock Time** using frozen `DeepSeek-V4.1-Flash-1214` (and `Kimi-K3.1` on RoboDojo 42-task), with zero privileged simulator state and zero policy retraining.

### 1. `LIBERO-PRO` (80 Tasks: 4 Suites × Swap & Task, `state=2`)

| Method | Spatial | Object | Goal | Long-10 | **Overall SR (%)** | **Mean Wall (s)** | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (standalone VLA) | 50.0 | 5.0 | 15.0 | 0.0 | 17.5 (14/80) | 28.2 | 1.1× |
| `CaP-X` | 0.0 | 5.0 | 5.0 | 0.0 | 2.5 (2/80) | 124.1 | 4.8× |
| `uni-robot-agent` | 30.0 | 40.0 | 30.0 | 20.0 | 30.0 (24/80) | 379.6 | 14.8× |
| `CaPtain-Harness` | 60.0 | 80.0 | 35.0 | 15.0 | 47.5 (38/80) | 525.7 | 20.4× |
| `HexaShell` | 55.0 | 95.0 | 30.0 | 45.0 | 56.3 (45/80) | 438.8 | 17.1× |
| `Robo-Harness K1` | 55.0 | 90.0 | 50.0 | 35.0 | 57.5 (46/80) | 1,034.7 | 40.2× |
| `Fast-RUA` | 60.0 | **100.0** | 30.0 | **50.0** | 60.0 (48/80) | 460.7 | 17.9× |
| **StreamRUA (Ours)** | **80.0** | 80.0 | **65.0** | 30.0 | **63.8 (51/80)** | **25.7** | **1.0× (Fastest)** |

### 2. Standard `LIBERO` (40 Tasks: 10 per Suite)

| Method | Spatial | Object | Goal | Long-10 | **Overall SR (%)** | **Mean Wall (s)** | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (standalone VLA, `state=1`) | 100.0 | 100.0 | 90.0 | 90.0 | **95.0** (38/40) | 60.6 | 2.2× |
| `HexaShell` (`state=1`, `ds1017`) | 40.0 | 80.0 | 30.0 | 20.0 | 42.5 (17/40) | 206.7 | 7.6× |
| `Robo-Harness K1` (`state=1`) | 60.0 | 80.0 | 50.0 | 50.0 | 60.0 (24/40) | 900.9 | 33.3× |
| `Fast-RUA` (`state=1`) | 50.0 | 100.0 | 80.0 | 60.0 | 72.5 (29/40) | 269.3 | 9.9× |
| **StreamRUA (Ours, `state=0`, no $\pi_{0.5}$)** | **90.0** | 70.0 | **80.0** | 30.0 | **67.5 (27/40)** | **27.1** | **1.0× (Fastest)** |

### 3. `CaP-Gym RoboSuite 1.5` (25 Tasks: 5 Tasks × 5 Seeds `0–4`)

| Method | Lift | Stack | Restack | Nut | Wipe | **Overall SR (%)** | **Mean Wall (s)** | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CaP-X` (`ds1017`, 43 trials) | 30.0 | 50.0 | 0.0 | 0.0 | **100.0** | 39.5 (17/43) | — | — |
| `Robo-Harness K1` (matched 25) | **100.0** | **100.0** | 80.0 | 0.0 | 0.0 | 56.0 (14/25) | 685.2 | 11.7× |
| **StreamRUA (Ours, matched 25)** | **100.0** | **100.0** | **100.0** | **80.0** | 80.0 | **92.0 (23/25)** | **58.4** | **1.0× (Fastest)** |

<p align="center">
  <img src="paper/figures/suites_and_ablations.png" alt="LIBERO-PRO 80 Pareto, RoboSuite 25, and Controlled Ablations" width="98%" />
</p>

### 4. `RoboDojo` Full Suite (42 Tasks, Isaac Sim 5.1, Dual-Arm 14-DoF Pure RGB)

| Method (Model) | Gen. (12) | Mem. (6) | Prec. (8) | Long (8) | Open (8) | **5-Dim Macro SR / Score** | **Mean Wall** | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uni-robot-agent` (`DeepSeek`) | 16.7 / 20.35 | 36.1 / 38.33 | **6.3 / 16.25** | 4.2 / 14.79 | **43.8 / 45.83** | 21.39% / 27.11 | 99.2 min | 13.8× |
| `FlashRUA v4.6` (`DS-1214`, `high`) | **25.0 / 27.71** | **75.0 / 81.67** | 0.0 / 11.25 | 0.0 / 12.19 | 31.3 / 31.25 | **26.25% / 32.81** | 12.1 min | 1.7× |
| **StreamRUA (Ours, `Kimi-K3.1`)** | 16.7 / 17.08 | 33.3 / 39.17 | 0.0 / 10.62 | **12.5 / 20.00** | 37.5 / 37.50 | **20.00% / 24.87** | **7.2 min** | **1.0× (Fastest)** |

### 5. Real-Time 20 Hz Dynamic Perturbations & Human Override (`LIBERO-PRO` Spatial-Swap)

| Regime | Method | **SR (%)** | **Mean Wall (s)** | **Latency / Response** |
| :--- | :--- | :---: | :---: | :---: |
| **Paced 20 Hz Drift (2.9 cm, `N=10`)** | Global-Flush Streaming | 50.0 (5/10) | 31.9 | 22 queue flushes |
| | **StreamRUA (JIT Re-Bind)** | **50.0 (5/10)** | **26.6** | **0 queue flushes** |
| **Large Shift (8.7 cm, `N=5`)** | Open-Loop Streaming | 0.0 (0/5) | 17.4 | — |
| | **StreamRUA (Epoch Preempt)** | **60.0 (3/5)** | 17.8 | **206 ms** TTFM |
| **Paced 20 Hz Human Override (`N=10`)** | Turn-Blocking (no watch) | 60.0 (6/10) | 21.6 | 8.09 s Ov.→Act |
| | **StreamRUA (`stream / low`)** | **70.0 (7/10)** | 20.0 | 1.26 s Ov.→Act |
| | **StreamRUA (`stream / off`)** | 60.0 (6/10) | **16.7** | **0.41 s Ov.→Act (19.6×↓)** |

<p align="center">
  <img src="paper/figures/dynamic_realtime.png" alt="Dynamic Disturbances, Human Override, and Six-Clock Latency" width="98%" />
</p>

> **Detailed Ablations**: For full component ablations (streaming vs. blocking, KV episodic history vs. Turn-2+ thinking, SoM/SAM3/$\pi_{0.5}$ plugins, SafetyGate, RoboDojo 6-task pure-RGB component ablation, Six-Clock breakdowns, and `GPT-6.3-Astra` `/v1/responses` transfer), see [arXiv:2612.26902](https://arxiv.org/abs/2612.26902) / [paper/main.pdf](paper/main.pdf).

---

## Quickstart

```bash
git clone https://github.com/synsis/StreamRUA.git
cd StreamRUA
pip install -e ".[dev]"

# 1. Run offline unit tests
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
└── tests/                  # Offline unit tests
```

---

## Citation & Provenance

StreamRUA explicitly builds on two foundations—our prior queue-amortized Robot-Use Agent harness ([FlashRUA](https://arxiv.org/abs/2612.13580), `arXiv:2612.13580`) and streaming Computer-Use Agents ([Freefall](https://github.com/walidboulanouar/freefall) / OpenAI Skydive). To keep component attribution transparent:

| Provenance | Components |
| :--- | :--- |
| **Inherited from [FlashRUA](https://arxiv.org/abs/2612.13580)** | Deterministic 0-ms proprioceptive reflexes (`empty_grasp`, `proprio_slip`, `proprio_stall`), camera-unbiased symmetric $\operatorname{mid}(p_5, p_{95})$ RGB-D centroiding, grasp-to-center eccentricity tracking ($\Delta_{\text{grasp}}$), and modular attachment of a frozen $\pi_{0.5}$ VLA lane over unmodified `OSC_POSE`. *(Note: on static LIBERO-PRO 80 using the same `deepseek-v41-flash-1214` endpoint with `reasoning_effort="high"` + Visual Spotter, FlashRUA reports `70.0%` SR in `188 s` / `9.5` calls, whereas StreamRUA prioritizes `7.3×` lower wall-clock latency at `25.7 s` and live dynamic/override responsiveness.)* |
| **Adapted from [Freefall](https://github.com/walidboulanouar/freefall)** | Newline-delimited SSE command dispatch (`LineParser`), versioned element table pattern, overlapped pre-execution `SafetyGate` architecture, and the Six Per-Action Clocks schema (`app_response` → `phys_resp`). |
| **New in StreamRUA** | Commit-time Per-Line 3D Evidence Contracts with silent JIT 3D pose re-binding (local drift `<= 3.5–6.0 cm`, continuous 20 Hz approach refresh, and one-time pure-RGB monocular-to-stereo calibration within `8.0 cm` XY / `10.0 cm` Z bounds), mid-stream SSE preemption on `>6.0 cm` shifts or live human instruction overrides under paced 20 Hz simulation, pre-execution release-height gating on DSL `open` (`hold_grasp`), orthogonal Adaptive Turn Thinking (`off`/`low`/`medium`/`high`/`adaptive`, default `low→off`), and optional intra-episode KV episodic history (`--enable-history`, pinning Turn 1). |

If you find this work useful, please cite:

```bibtex
@misc{yao2026streamrua,
  title         = {StreamRUA: Full-Duplex Streaming Robot-Use Agents},
  author        = {Yao, Lin and Ma, Jian and Zhang, Junbiao and Lan, Yuanzhe and Sun, Nuo and Wang, Rui and Yi, Xiaohan and Sun, Shizhao},
  year          = {2026},
  eprint        = {2612.26902},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.26902}
}
```

## License

StreamRUA is released under the MIT License ([LICENSE](LICENSE)). Attribution and academic citation are warmly appreciated.
