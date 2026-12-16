<div align="center">

# StreamRUA: Full-Duplex Streaming Robot-Use Agents

**Built on [Freefall](https://github.com/walidboulanouar/freefall), OpenAI Skydive, and [FlashRUA](https://arxiv.org/abs/2612.13580) (arXiv:2612.13580) — bringing full-duplex streaming to physical 3D Robot-Use Agents (RUAs).**
*Line-by-Line Streaming Robot DSL, Per-Action Evidence Contracts, JIT 3D Pose Re-Binding, and Six-Clock Profiling in `<300 ms`.*

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Control](https://img.shields.io/badge/Control-7D_OSC__POSE_%2B_14D_Dual--Arm_IK-2ea44f.svg)](#from-freefall-openai-skydive--flashrua-to-full-duplex-streaming-robotics)
[![API](https://img.shields.io/badge/LLM_API-OpenAI--Compatible-orange.svg)](#quickstart)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![FlashRUA](https://img.shields.io/badge/Built_on-FlashRUA_(arXiv:2612.13580)-6f42c1.svg)](https://arxiv.org/abs/2612.13580)

[main.pdf](paper/main.pdf) (Paper) • [Demos](#rollout-demos-nominal-20-hz-simulation-speed) • [Built on Freefall, Skydive & FlashRUA](#from-freefall-openai-skydive--flashrua-to-full-duplex-streaming-robotics) • [ARCHITECTURE.md](docs/ARCHITECTURE.md) • [DSL_SPEC.md](docs/DSL_SPEC.md) • [Headline Results](#headline-results) • [Quickstart](#quickstart) • [Citation](#citation)

</div>

---

## Rollout Demos (Nominal 20 Hz Simulation Speed)

All demos are DSL replays rendered at **nominal 20 Hz simulation speed** (50 ms/step with a 1.2 s end hold) over unmodified **7D `OSC_POSE`** control with non-privileged RGB-D + SAM3 3D perception (`AgentView` + `Wrist`) and annotated with verified source-run metrics (`DeepSeek-V4.1-Flash-1214`, official `LIBERO-PRO`, `state=2`; top-left from a paced 20 Hz run, remaining three from sim-paused runs):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/rt1x_stream.gif" alt="1x Real-Time 20Hz Streaming Demo" width="100%" /><br />
      <b>1× Real-Time 20 Hz Streaming (<code>thinking=off</code>)</b><br />
      <sub><b>1× original speed</b> • <code>libero_spatial_swap</code> t0 • <b>242 ms TTFM</b> • 2 turns • 9.1 s</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/spatial_task_adaptive.gif" alt="LIBERO-PRO Spatial-Task Adaptive Thinking Demo" width="100%" /><br />
      <b>LIBERO-PRO Spatial-Task (<code>adaptive</code>)</b><br />
      <sub><b>1× original speed</b> • <code>libero_spatial_task</code> t4 (wooden cabinet) • <b>429 ms TTFM</b> • 2 turns • 14.6 s</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/jit_rebind_drift.gif" alt="Mid-Flight 2.9cm Drift JIT 3D Re-Binding Demo" width="100%" /><br />
      <b>Mid-Flight 2.9 cm Drift → Zero-Wakeup JIT 3D Re-Binding</b><br />
      <sub><b>1× original speed</b> • hidden shift at step 4 • <b>190 ms TTFM</b> • 1 live JIT re-bind • 0 extra wakeups</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/epoch_preempt_shift.gif" alt="Mid-Flight 8.7cm Shift Epoch Preemption Demo" width="100%" /><br />
      <b>Mid-Flight 8.7 cm Shift → Epoch Preemption (<code>aclose()</code>)</b><br />
      <sub><b>1× original speed</b> • hidden teleport at step 4 • <b>170 ms TTFM</b> • <code>o2:1→o2:2</code> live preemption</sub>
    </td>
  </tr>
</table>

<sub>Reproduce or record new GIFs locally with <code>python scripts/record_demo_gifs.py</code> (or <code>--live</code> against any OpenAI-compatible VLM).</sub>

---

## From Freefall, OpenAI Skydive & FlashRUA to Full-Duplex Streaming Robotics

**StreamRUA** builds directly on **[Freefall](https://github.com/walidboulanouar/freefall)**, **OpenAI Skydive**, and **[FlashRUA](https://arxiv.org/abs/2612.13580)** (`arXiv:2612.13580`):
- From **OpenAI Skydive & Freefall (CUA)**, it adopts full-duplex line-by-line SSE command streaming, versioned element tables (`#N`), decoupled bounded micro-deciders, pre-execution risk gating, and Six-Clock latency accounting.
- From **FlashRUA (RUA)**, it builds on the non-privileged 7D `OSC_POSE` control stack, RGB-D + SAM3 3D grounding, 0-ms proprioceptive reflexes (`empty_grasp`, `proprio_slip`, `proprio_stall`), and controlled `LIBERO-PRO` evaluation protocol—extending FlashRUA's turn-blocking amortized Action Queues into **full-duplex token-to-line streaming** with **Per-Line Evidence Contracts**, **zero-wakeup JIT 3D Pose Re-Binding**, **mid-stream SSE `aclose()` epoch preemption**, and **pre-execution irreversible release gating** (`open`).

| Dimension | OpenAI Skydive / Freefall (CUA) | [FlashRUA](https://arxiv.org/abs/2612.13580) (Amortized-Queue RUA) | **StreamRUA (Full-Duplex Streaming RUA)** |
|---|---|---|---|
| **Domain & Interface** | Desktop GUI (`click`, `type`, `press`) | Unmodified 7D/14D `OSC_POSE` JSON Action Queues + AST-lifted skills + modular plugins | Unmodified 7D/6D `OSC_POSE` & 14-DoF dual-arm IK line-oriented Robot DSL (`reach`, `close`, `open`, `press`, `lift`, `skill`, `query`, `done`) |
| **Planner Dispatch** | Line-by-line SSE (`~10 ms` OS click) | Turn-blocking full queue payload (amortized across stages; `188 s` mean wall on LIBERO-PRO) | **Line-by-line SSE** (`121.9 ms` Line-1, **`290.9 ms` TTFM**, **`25.7 s` mean wall on LIBERO-PRO**) under **time-scale inversion** |
| **Grounding & Learning** | OS Accessibility Element Table (`#N`) | RGB-D / SAM3 / GraspNet / frozen $\pi_{0.5}$ plugins + optional 7B SFT & `PAP-GRPO` | **Non-privileged Versioned 3D Scene-Element Table (`o<id>:<inc>`)** from RGB-D (or pure-RGB stereo triangulation) + SAM3 SoM, OBB/rim geometry & radial yaw |
| **Mid-Flight Drift & Preemption** | `stale_target` failure + `1.0 s` blind window | 0-ms proprio `NEXT`/`ABORT` + visual Spotter `PASS`/`ABORT` (full queue abort & replan) | **Per-Line Evidence Contracts + JIT 3D Pose Re-Binding** (`<=3.5 cm` absorbed with **0 wakeups**) + **`>6 cm` / 0-ms Epoch Preemption (`aclose()`)** |
| **Safety & Irreversibility** | Pre-send / delete / pay confirmation | Runtime visual Spotter interception during/after sub-actions | **Pre-Execution Irreversible Release Gate (`open`)** checking live support height + safe `hold_grasp` recovery |
| **Latency Accounting** | Six OS Clocks (`obs..fb`) | Planner wakeups / calls & episode wall-clock | **Six Per-Action Robotics Clocks** + **TTFM** under both **1× Real-Time 20 Hz** and **sim-paused** benchmarks |

<p align="center">
  <img src="paper/figures/arch_diagram.png" alt="StreamRUA Full-Duplex Streaming Architecture" width="96%" />
</p>

---

## Headline Results (`DeepSeek-V4.1-Flash-1214` & `GPT-6.3-Astra`)

All 157 canonical StreamRUA benchmark episodes run with zero privileged simulator poses, zero cross-episode memory, and zero runtime errors across three simulator stacks (`LIBERO`, `RoboSuite 1.5`, Isaac Sim 5.1 `RoboDojo`) and three robot/action interfaces (`7-DoF Panda 7D OSC_POSE`, `6D gripperless wiping`, `14-DoF dual-arm ARX-X5 IK`). Controlled ablation error counts (`w/o SAM3` and `GPT-6.3-Astra` zero-plugin) are disclosed in the paper (Table 6) and below.

### 1. Dynamic, Interactive & 1× Real-Time 20 Hz Main Battlefield (`LIBERO-PRO` Spatial-Swap)

| Regime | Method | SR (%) | TTFM (ms) | Wall (s) | Turns | Re-Binds | Inval. / Preempt | Override React (Ov.→Act Dispatch) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1× RT Drift 2.9 cm (`N=10`)** | `stream_global / low` | 50.0 (5/10) | 1,689.3 | 31.94 | 6.60 | 0 | 22 / 0 | — |
| | **StreamRUA (`stream / low`)** | **50.0 (5/10)** | **1,183.8** | **26.61** | **3.30 (2×↓)** | **7** | **0 / 0** | — |
| **Paced 20 Hz Human Override (`N=10`)** | Blocking (`complete/low`, no watch) | 60.0 (6/10) | 3,115.5 | 21.58 | 3.90 | 0 | 0 / 0 | 6,754.8 ms (8.09 s) |
| | Blocking (`complete/low`, watched) | 70.0 (7/10) | 2,603.4 | 23.06 | 5.10 | 0 | 0 / 10 | 0.2 ms (1.17 s) |
| | **StreamRUA (`stream / low`)** | **70.0 (7/10)** | 2,877.9 | 20.03 | 4.20 | 0 | 0 / **10** | 0.3 ms (1.26 s) |
| | **StreamRUA (`stream / off`)** | 60.0 (6/10) | **334.9** | **16.67** | **3.70** | 0 | 0 / **10** | **0.5 ms (0.41 s, 19.6×↓)** |
| **Paused Shift 8.7 cm (`N=5`)** | Open-Loop Streaming (no preempt) | 0.0 (0/5) | 226.3 | 17.38 | 7.20 | 0 | 0 / 0 | — |
| | **StreamRUA (Epoch Preemption)** | **60.0 (3/5)** | **206.1** | 17.76 | **5.00** | 1 | 0 / **4** | — |
| **1× RT Static 20 Hz (`N=5`)** | Blocking (`complete / low`) | 100.0 (5/5) | 793.2 | 12.44 | 2.00 | 0 | 0 / 0 | — |
| | **StreamRUA (`stream / off`)** | **100.0 (5/5)** | **372.7 (2.13×↓)** | **11.27** | **2.00** | 0 | 0 / 0 | — |

<p align="center">
  <img src="paper/figures/dynamic_realtime.png" alt="Dynamic, Interactive, and 1x Real-Time 20Hz Main Battlefield" width="98%" />
</p>

### 2. Full 4-Suite `LIBERO-PRO` (80 Tasks, `state=2`, Same-Model `DeepSeek-V4.1-Flash-1214`)

| Method | Spatial (20) | Object (20) | Goal (20) | Long-10 (20) | **PRO-80 (%)** | Calls / Turns | Mean Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (standalone VLA) | 50.0 (10/20) | 5.0 (1/20) | 15.0 (3/20) | 0.0 (0/20) | 17.5 (14/80) | — | 28.2 |
| `CaP-X` | 0.0 (0/20) | 5.0 (1/20) | 5.0 (1/20) | 0.0 (0/20) | 2.5 (2/80) | 2.5 | 124.1 |
| `uni-robot-agent` | 30.0 (6/20) | 40.0 (8/20) | 30.0 (6/20) | 20.0 (4/20) | 30.0 (24/80) | 81.4 | 379.6 |
| `HexaShell` | 55.0 (11/20) | 95.0 (19/20) | 30.0 (6/20) | 45.0 (9/20) | 56.3 (45/80) | 40.4 | 438.8 |
| `Robo-Harness K1` | 55.0 (11/20) | 90.0 (18/20) | 50.0 (10/20) | 35.0 (7/20) | 57.5 (46/80) | 37.0 | 1,034.7 |
| `Fast-RUA` | 60.0 (12/20) | **100.0** (20/20) | 30.0 (6/20) | **50.0** (10/20) | 60.0 (48/80) | 26.0 | 460.7 |
| [`FlashRUA v2`](https://arxiv.org/abs/2612.13580) (static queue) | **90.0** (18/20) | 80.0 (16/20) | 60.0 (12/20) | **50.0** (10/20) | **70.0** (56/80) | 9.5 | 188.0 |
| **StreamRUA (Dual-Lane, Adaptive)** | 80.0 (16/20) | 80.0 (16/20) | **65.0** (13/20) | 30.0 (6/20) | 63.8 (51/80) | **4.36** | **25.7 (4.8×–40.2×↓)** |

<sub>Full-system wall-clock ratios reflect the combined StreamRUA stack (SSE streaming, adaptive thinking vs. `FlashRUA` `reasoning_effort=high`, throttled static-run PNG capture, and controller/perception differences); pure streaming gains are isolated in Table 6 of `paper/main.pdf` (1.66× wall speedup at matched `thinking=off`).</sub>

### 3. Standard `LIBERO` (40), Cross-Sim `RoboSuite 1.5` (25), Dual-Arm Pure-RGB `RoboDojo` (12), & `GPT-6.3-Astra`

- **Standard `LIBERO` (40 tasks, `state=0`)**: **`62.5% (25/40)`** (`Spatial 80% | Object 80% | Goal 70% | Long-10 20%`) in **`29.92 s`** and **`4.60` turns** — same-machine `state=1` reference baselines: $\pi_{0.5}$ `95.0% (60.6 s)`, `FlashRUA` `70.0% (181.5 s, 9.5 wakeups)`, `Fast-RUA` `72.5% (269.3 s, 26.4 calls)`, `Robo-Harness K1` `60.0% (900.9 s, 38.8 calls)`.
- **Cross-Simulator CaP-Gym `RoboSuite 1.5` (25 tasks, seeds `0..4`)**: **`88.0% (22/25)`** (`cube_lifting 5/5 @ 10.3 s`, `cube_stack 5/5 @ 29.2 s`, `cube_restack 4/5 @ 87.3 s`, `nut_assembly 4/5 @ 78.7 s`, `spill_wipe 4/5 @ 74.0 s`) in **`55.88 s`** and **`4.00` turns** — outperforming **`FlashRUA` (`64.0%, 203.0 s`) by +24.0 pp & 3.6× faster** and **`Robo-Harness K1` (`56.0%, 685.2 s`) by +32.0 pp & 12.3× faster**.
- **Cross-Embodiment Official `RoboDojo` (Isaac Sim 5.1, Dual-Arm 14-DoF ARX-X5, Pure RGB, 6 tasks × 2 seeds = 12 episodes)**: **`75.0% (9/12)`** (mean score **`77.1`**) in **`103.38 s`** and **`8.67` turns** with **27 live stereo triangulations & 19 silent JIT re-bindings** (`stack_blocks 2/2 @ 57.4 s [12.6×↓]`, `stack_bowls 2/2 @ 107.0 s [4.7×↓]`, `press_by_number 2/2 @ 120.6 s [3.4×↓]`, `stack_blocks_by_language 2/2 @ 102.9 s`, `general_pickup 1/2 @ 61.3 s`, `put_bottles_into_dustbin 0/2, score 12.5 @ 171.1 s`) — outperforming same-model **`FlashRUA` (`41.7% = 5/12, 489.92 s, 30.75 wakes`) by +33.3 pp & 4.7× faster**.
- **Frontier Backend Transfer (`GPT-6.3-Astra` via OpenAI `/v1/responses` SSE)**: **`100% (2/2)`** on Spatial-Swap + SAM3/SoM, **`20.0% (2/10, 0 errors)`** on complete 10-task `LIBERO-Long` Swap (matching DeepSeek's 2/10 and solving `t5` where `DeepSeek-V4.1-Flash` failed), and **`0/3`** without SAM3/SoM (including 1/3 HTTP `ReadError`).

<p align="center">
  <img src="paper/figures/suites_and_ablations.png" alt="LIBERO-PRO 80 Pareto, RoboSuite 25, and Dual-Arm Pure-RGB RoboDojo 12" width="98%" />
</p>

---

## Quickstart

```bash
git clone https://github.com/synsis/StreamRUA.git
cd StreamRUA
pip install -e ".[dev]"

# 1. Run offline async unit tests (parser, JIT re-binding, safety gate, streaming TTFM)
pytest -v tests/

# 2. Probe multimodal SSE streaming latency on any OpenAI-compatible VLM
export OPENAI_BASE_URL="http://127.0.0.1:8001/v1"
export OPENAI_API_KEY="your-api-key"
python scripts/probe_deepseek_stream.py --model deepseek-v41-flash-1214

# 3. Run official LIBERO-PRO evaluation (sim-paused or --realtime-1x)
python scripts/run_libero_eval.py \
  --suite libero_spatial_swap --tasks 0,1,2,3,4,5,6,7,8,9 --init-state-idx 2 \
  --model deepseek-v41-flash-1214 --dispatch-mode stream_evidence --thinking-policy adaptive \
  --output-dir outputs/demo_spatial_swap
```

---

## Repository Structure

```text
StreamRUA/
├── assets/demos/           # Dual-camera rollout demo GIFs (1x RT streaming, adaptive, JIT re-bind, epoch preempt)
├── paper/                  # CCF-A LaTeX source (main.tex, body.tex, references.bib) & compiled main.pdf
├── docs/                   # Architecture, Robot DSL specification, and design log
├── src/streamrua/          # Full-duplex streaming runtime, Scene Table, SafetyGate, EvidenceAdmission, LIBERO / RoboSuite / RoboDojo adapters
├── scripts/                # Multimodal SSE probe, LIBERO / RoboSuite / RoboDojo eval runners, figure & demo GIF generators
└── tests/                  # 23 offline async unit tests (parser, JIT re-bind, safety gate, streaming TTFM, OBB/perception, RoboDojo v2)
```

---

## Citation

If you use **StreamRUA**, build on our streaming Robot DSL / Six-Clock evaluation protocol, or adapt this repository in research or products, please cite:

```bibtex
@article{yao2026streamrua,
  title   = {StreamRUA: Full-Duplex Streaming Robot-Use Agents},
  author  = {Yao, Lin},
  year    = {2026},
  url     = {https://github.com/synsis/StreamRUA}
}

@article{yao2026flashrua,
  title   = {FlashRUA: Slow-Early, Fast-Late Robot-Use Agents via Amortized Action Queues, Quick Preemption, and Queue-Level RL},
  author  = {Yao, Lin},
  journal = {arXiv preprint arXiv:2612.13580},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13580}
}
```

## License

StreamRUA is released under the MIT License ([LICENSE](LICENSE)). Attribution and academic citation are warmly appreciated.
