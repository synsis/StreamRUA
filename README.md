<div align="center">

# StreamRUA: Full-Duplex Streaming Robot-Use Agents

**The open-source Robot-Use Agent (RUA) counterpart to [Freefall](https://github.com/walidboulanouar/freefall) & OpenAI Skydive.**
*Line-by-Line Streaming Robot DSL, Per-Action Evidence Contracts, JIT 3D Pose Re-Binding, and Six-Clock Control in `<300 ms`.*

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Control](https://img.shields.io/badge/Control-7D_OSC__POSE-2ea44f.svg)](#overview)
[![API](https://img.shields.io/badge/LLM_API-OpenAI--Compatible-orange.svg)](#quickstart)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)

[Paper PDF](paper/main.pdf) • [From Skydive / Freefall to Robotics](#from-skydive--freefall-to-physical-robotics) • [Architecture](docs/ARCHITECTURE.md) • [DSL Spec](docs/DSL_SPEC.md) • [Headline Results](#headline-results) • [Quickstart](#quickstart) • [Citation](#citation)

</div>

---

## From Skydive / Freefall to Physical Robotics

Streaming Computer-Use Agents (CUAs) like **OpenAI Skydive** and its open-source counterpart **Freefall** (`walidboulanouar/freefall`) showed that desktop agents don't need to stall between screenshots: they stream one terse command per line over SSE, run fast bounded micro-deciders in parallel, ground targets through a versioned element table (`#N`), gate risky actions before execution, and instrument every step with Six Clocks.

**StreamRUA** brings that exact full-duplex streaming paradigm from desktop GUIs into **continuous 3D physical robot manipulation** (unmodified 7D `OSC_POSE` control, any OpenAI-compatible VLM such as `DeepSeek-V4.1-Flash`, `GLM`, `OpenAI`, `Gemini`, `Claude`, or local vLLM/SGLang)—while solving the four physics-induced failure modes where CUA streaming breaks in 3D robotics:

| Dimension | OpenAI Skydive / Freefall (CUA) | **StreamRUA (RUA — Physical 3D Robotics)** |
|---|---|---|
| **Domain & Interface** | Desktop GUI (`click`, `type`, `press`) | Unmodified 7D `OSC_POSE` robot arm (`reach`, `close`, `open`, `lift`, `query`, `done`) |
| **Token-to-Action Dispatch** | Line-by-line SSE (`~10 ms` OS click) | **Line-by-line SSE** (`121.9 ms` Line-1, **`176–293 ms` TTFM**) under **time-scale inversion** (Line 1 executes for `1.5–3.5 s`) |
| **Element Grounding** | OS Accessibility Element Table (`#N`) | **Non-privileged Versioned 3D Scene-Element Table (`o<id>:<inc>`)** from RGB-D + SAM3 SoM badges, symmetric 3D centers & radial rim-grasp yaw |
| **Mid-Flight Staleness** | `stale_target` failure + `1.0 s` blind window | **Per-Line Evidence Contracts + JIT 3D Pose Re-Binding** (`<=3.5 cm` drift absorbed with **0 wakeups**) + **0-ms proprio / `>6 cm` Epoch Preemption (`aclose()`)** |
| **Safety & Irreversibility** | Pre-send / delete / pay confirmation | **Pre-Execution Irreversible Release Gate (`open`)** checking live support height + safe `hold_grasp` recovery |
| **Latency Accounting** | Six OS Clocks (`obs..fb`) | **Six Per-Action Robotics Clocks** + **TTFM** under both **1× Real-Time 20 Hz** and **sim-paused** benchmarks |

<p align="center">
  <img src="paper/figures/arch_diagram.png" alt="StreamRUA Full-Duplex Streaming Architecture" width="96%" />
</p>

---

## Headline Results (`DeepSeek-V4.1-Flash-1214`, Official `LIBERO-PRO`, `state=2`)

All StreamRUA results enforce strict unmodified 20 Hz 7D `OSC_POSE` control, zero privileged simulator poses, zero cross-episode memory, and zero runtime errors.

### 1. Official `LIBERO-PRO` Spatial (20 Tasks: `Swap 10` + `Task 10`, `state=2`)

| Method | Model / Policy | Swap (10) | Task (10) | **Spatial-20 (%)** | TTFM (ms) | Calls / Turns | Mean Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (standalone VLA) | `pi05_libero` | — | — | 50.0 | — | — | — |
| `uni-robot-agent` (direct CLI) | DeepSeek-V4.1 | — | — | 20.0 | — | 72.5 | 318 |
| `Fast-RUA` (code + sim mask) | DeepSeek-V4.1 | — | — | 30.0 | — | 27.8 | 159 |
| `Robo-Harness K1` (RGB-D / LK) | DeepSeek-V4.1 | — | — | 55.0 | — | 42.6 | 933 |
| **StreamRUA (`thinking=off`)** | DeepSeek-V4.1-1214 | 70.0 (7/10) | 70.0 (7/10) | 70.0 (14/20) | **292.5** | 2.85 | **12.13** |
| **StreamRUA (`adaptive`)** | DeepSeek-V4.1-1214 | **80.0 (8/10)** | **90.0 (9/10)** | **85.0 (17/20)** | 1,096.9 | **2.65** | 12.26 |

### 2. Controlled Mid-Flight Target-Shift Disturbance (`step=4`, Hidden from Policy, `N=5`)

| Disturbance Regime | Method | SR (%) | TTFM (ms) | Turns | JIT Re-Binds | Invalidations | Preemptions |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small Drift (2.9 cm)** | `stream_global` (global snapshot flush) | 80.0 (4/5) | 365.6 | 3.4 | 0 | 11 | 0 |
| | **StreamRUA (`stream_evidence`)** | **80.0 (4/5)** | 624.9 | **2.4** | **3** | **1 (11×↓)** | 0 |
| **Large Shift (8.7 cm)** | Open-Loop Streaming (no live preempt) | 0.0 (0/5) | 226.3 | 7.2 | 0 | 0 | 0 |
| | **StreamRUA (Epoch Preemption)** | **60.0 (3/5)** | **206.1** | **5.0** | 1 | 0 | **4/5** |

### 3. 1× Real-Time 20 Hz Continuous Physics (`--realtime-1x`, `N=5`)

| Variant (`DeepSeek-V4.1-Flash-1214`) | SR (%) | Mean TTFM (ms) | Mean Wall (s) | Turns |
| :--- | :---: | :---: | :---: | :---: |
| `complete / low` (turn-blocking) | 100.0 (5/5) | 793.2 | 12.44 | 2.0 |
| **StreamRUA (`stream_evidence / off`)** | **100.0 (5/5)** | **372.7 (2.13×↓)** | **11.27** | **2.0** |

<p align="center">
  <img src="paper/figures/six_clocks_latency.png" alt="Six-Clock Latency and 1x Real-Time Pacing" width="96%" />
</p>

<p align="center">
  <img src="paper/figures/disturbance_recovery.png" alt="Mid-Flight Disturbance Recovery" width="84%" />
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
├── paper/                  # CCF-A LaTeX source (main.tex, body.tex, references.bib) & compiled main.pdf
├── docs/                   # Architecture, Robot DSL specification, and design log
├── src/streamrua/          # Full-duplex streaming runtime, Scene Table, SafetyGate, EvidenceAdmission, LIBERO adapter
├── scripts/                # Multimodal SSE probe, LIBERO-PRO eval runner, paper figure generator
└── tests/                  # Offline async unit tests (incremental parser, JIT re-bind, safety gate, streaming TTFM)
```

---

## Citation

If you use **StreamRUA**, build on our streaming Robot DSL / Six-Clock evaluation protocol, or adapt this repository in research or products, please cite:

```bibtex
@article{yao2026streamrua,
  title   = {StreamRUA: Full-Duplex Streaming Robot-Use Agents via Line-by-Line Dispatch, Evidence Contracts, and Six-Clock Control},
  author  = {Yao, Lin},
  year    = {2026},
  url     = {https://github.com/synsis/StreamRUA}
}
```

## License

StreamRUA is released under the [MIT License](LICENSE). Attribution and academic citation are warmly appreciated.
