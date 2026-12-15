# StreamRUA Design & Experiment Log

## 2026-12-16 — Architecture & Empirical Milestones

### 1. Multimodal SSE Streaming Profile (`outputs/probe_deepseek_stream.json`)
- `deepseek-v41-flash-1214` (`thinking_disabled`): `hdr=103.7ms`, `first_content=103.8ms`, **`line1=121.9ms`**, `total=285.0ms`, `reason_ch=0`, `valid=7/7`, `16` SSE chunks.
- `deepseek-v41-flash-1214` (`reasoning_low`): `line1=1771.6ms`, `total=1858.0ms`, `reason_ch=673`, `valid=7/7`.
- `deepseek-v41-flash-1214` (`reasoning_high`): `line1=1303.2ms`, `total=1453.2ms`, `reason_ch=1004`, `valid=7/7`.
- `glm-5-3-flash` (`decider_low`): `hdr=91.2ms`, `first_content=92.4ms`, **`line1=135.7ms`**, `valid=7/7`.

### 2. Core Engineering Fixes Verified Empirically
1. **Non-privileged SAM3 SoM + Head-Noun Backoff + Relative-Confidence NMS (`>= max(0.32, 0.65 * top)`):** Eliminated multi-word SAM3 query misses and weak cross-object false positives.
2. **Camera-Unbiased 3D BBox Midpoint + Radial Rim-Grasp Yaw + Execution-Receipt Grasp-Offset Propagation:** Reduced RGB-D center bias from `~20 mm` to `~2.5 mm` and compensated rim-grasp eccentricity during placement.
3. **MuJoCo EGL Main-Thread Affinity:** Moving `env.step()` and `sim.render()` onto the EGL-owning main thread (with `await asyncio.sleep(0)` every 20 Hz step) restored live mid-flight SAM3 tracking for JIT re-binding and epoch preemption.

### 3. Verified Experimental Results (`DeepSeek-V4.1-Flash-1214`, `LIBERO-PRO`, `state=2`)
- **LIBERO-PRO Spatial (20 tasks: Swap 10 + Task 10):** `stream_evidence/adaptive` achieves **`85.0%` (`17/20`: `8/10` Swap + `9/10` Task)**, mean wall **`12.26 s`**, **`2.65`** turns, `0` errors.
- **Controlled Mid-Flight Disturbance (step 4, 5 tasks):**
  - Small drift (`2.9 cm`): `stream_evidence` triggers **`3` live JIT re-binds**, **`1` invalidation** (vs `11` for `stream_global`), **`2.4`** turns (vs `3.4`).
  - Large teleport (`8.7 cm`): `stream_evidence` triggers **`4/5` live mid-stream epoch preemptions**, lifting recovery from **`0.0%` (`0/5`)** to **`60.0%` (`3/5`)** at `206.1 ms` TTFM.
- **1× Real-Time 20 Hz Pacing (`--realtime-1x`, 5 tasks):** `stream_evidence/off` achieves **`100%` (`5/5`)**, cutting TTFM from `793.2 ms` (`complete/low`) to **`372.7 ms` (`2.13x`)** and wall-clock from `12.44 s` to `11.27 s`.
