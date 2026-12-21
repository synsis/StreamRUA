#!/usr/bin/env python3
"""Record StreamRUA rollout GIFs for the README showcase.

Supports two execution modes over unmodified StreamRUA runtime + real 20 Hz
MuJoCo 7D OSC_POSE physics + live SAM3 RGB-D 3D perception:
  - `--replay` (default): Replays the exact recorded DeepSeek-V4.1-Flash-1214
    streaming DSL turns from verified paper logs (`outputs/*/events.jsonl`)
    through the live physics, SAM3 Scene Table, EvidenceAdmission (JIT 3D
    re-binding), SafetyGate, and mid-stream epoch preemption loop.
  - `--live`: Calls a live OpenAI-compatible VLM endpoint directly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from streamrua.clock import SessionClock
from streamrua.decide.local import LocalDecider
from streamrua.envs.libero_rt import LiberoRealtimeExecutor
from streamrua.perception.ring import ObservationRing
from streamrua.perception.scene_table import SceneTableManager
from streamrua.providers.base import Message, StreamTiming
from streamrua.providers.inferhub import InferHubStreamProvider
from streamrua.runtime.brain import BrainConfig, StreamRUABrain
from streamrua.runtime.evidence import AdmittedAction, EvidenceAdmission
from streamrua.safety.gate import SafetyGate
from streamrua.telemetry import Telemetry
from streamrua.types import ActionReceipt, Frame, ProprioState

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


@dataclass
class DemoSpec:
    name: str
    filename: str
    title: str
    suite: str
    task_id: int
    source_run: str
    init_state_idx: int = 2
    dispatch_mode: str = "stream_evidence"
    thinking_policy: str = "off"
    realtime_1x: bool = False
    disturb_step: int = 0
    disturb_dx: float = 0.0
    disturb_dy: float = 0.0
    require_rebound: bool = False
    require_preempt: bool = False


DEMO_SPECS: list[DemoSpec] = [
    DemoSpec(
        name="rt1x_stream",
        filename="rt1x_stream.gif",
        title="1x Real-Time 20Hz (off)",
        suite="libero_spatial_swap",
        task_id=0,
        source_run="outputs/exp5_rt1x_stream_off/libero_spatial_swap_t0_s2",
        dispatch_mode="stream_evidence",
        thinking_policy="off",
        realtime_1x=True,
    ),
    DemoSpec(
        name="spatial_task_adaptive",
        filename="spatial_task_adaptive.gif",
        title="Spatial-Task (Adaptive)",
        suite="libero_spatial_task",
        task_id=4,
        source_run="outputs/pro80_adaptive/libero_spatial_task/libero_spatial_task_t4_s2",
        dispatch_mode="stream_evidence",
        thinking_policy="adaptive",
    ),
    DemoSpec(
        name="jit_rebind_drift",
        filename="jit_rebind_drift.gif",
        title="2.9cm Drift -> JIT Re-Bind",
        suite="libero_spatial_swap",
        task_id=2,
        source_run="outputs/exp4a_eglfix_smallshift_evidence/libero_spatial_swap_t2_s2",
        dispatch_mode="stream_evidence",
        thinking_policy="off",
        disturb_step=4,
        disturb_dx=0.025,
        disturb_dy=0.015,
        require_rebound=True,
    ),
    DemoSpec(
        name="epoch_preempt_shift",
        filename="epoch_preempt_shift.gif",
        title="8.7cm Shift -> Epoch Preempt",
        suite="libero_spatial_swap",
        task_id=2,
        source_run="outputs/exp4b_eglfix_largeshift_evidence/libero_spatial_swap_t2_s2",
        dispatch_mode="stream_evidence",
        thinking_policy="off",
        disturb_step=4,
        disturb_dx=0.075,
        disturb_dy=-0.045,
        require_preempt=True,
    ),
]


class ReplayStreamProvider:
    """Streams recorded DeepSeek-V4.1-Flash-1214 DSL turns from a verified paper log."""

    def __init__(self, events_path: Path) -> None:
        self.name = f"replay:{events_path.parent.name}"
        self.timing = StreamTiming()
        self._turns: list[str] = []
        with events_path.open(encoding="utf-8") as f:
            for line in f:
                ev = json.loads(line)
                if ev.get("type") == "turn_done" and ev.get("content"):
                    txt = str(ev["content"]).strip()
                    # Skip truncated 1-line turns that were already cancelled mid-stream in original log
                    if txt and ("\n" in txt or txt.startswith("done")):
                        self._turns.append(txt)
        self._cursor = 0

    def _select_turn_text(self, messages: list[Message]) -> str:
        user_txt = messages[-1].content if messages else ""
        # Match against live scene incarnation if an incarnation bump occurred (e.g. o2:2)
        for cand in self._turns[self._cursor :]:
            first_line = cand.splitlines()[0]
            tokens = first_line.split()
            ref = next((tok for tok in tokens if tok.startswith("o") and ":" in tok), None)
            if ref is None or ref in user_txt:
                self._cursor = self._turns.index(cand, self._cursor) + 1
                return cand
        if self._cursor < len(self._turns):
            out = self._turns[self._cursor]
            self._cursor += 1
            return out
        return "observe"

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 512,
        thinking_mode: str | None = None,
    ) -> AsyncIterator[str]:
        t0 = time.monotonic()
        self.timing = StreamTiming(request_start=t0)
        await asyncio.sleep(0.05)
        self.timing.headers_at = time.monotonic()
        text = self._select_turn_text(messages)
        lines = text.splitlines()
        try:
            for i, ln in enumerate(lines):
                chunk = ln + ("\n" if i < len(lines) - 1 else "\n")
                if self.timing.first_token_at is None:
                    now = time.monotonic()
                    self.timing.first_token_at = now
                    self.timing.first_content_at = now
                self.timing.chunks += 1
                self.timing.content_chars += len(chunk)
                yield chunk
                await asyncio.sleep(0.03)
        except asyncio.CancelledError:
            self.timing.cancelled = True
            raise
        finally:
            self.timing.done_at = time.monotonic()


class FrameRecorder:
    """Captures dual-camera frames and overlays StreamRUA live telemetry HUD."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.raw_frames: list[dict[str, Any]] = []
        self.active_cmd: str = "initializing SAM3 3D scene table..."
        self.active_epoch: int = 1
        self.badge_text: str = "STREAMING"
        self.badge_color: tuple[int, int, int] = (34, 197, 94)
        self.banner_text: str = ""
        self.banner_color: tuple[int, int, int] = (245, 158, 11)
        self.banner_ttl: int = 0
        self.f_title = _load_font(FONT_BOLD, 12)
        self.f_small = _load_font(FONT_REG, 11)
        self.f_mono = _load_font(FONT_MONO, 12)
        self.f_badge = _load_font(FONT_BOLD, 11)
        self.f_banner = _load_font(FONT_BOLD, 13)

    def set_banner(self, text: str, color: tuple[int, int, int], ttl: int = 16) -> None:
        self.banner_text = text
        self.banner_color = color
        self.banner_ttl = ttl

    def capture(self, agentview_rgb: np.ndarray, wrist_rgb: np.ndarray, sim_step: int, force_keep: bool = False) -> None:
        banner = self.banner_text if self.banner_ttl > 0 else ""
        banner_col = self.banner_color
        if self.banner_ttl > 0:
            self.banner_ttl -= 1
        self.raw_frames.append(
            {
                "av": agentview_rgb[::-1].copy(),
                "wr": wrist_rgb[::-1].copy(),
                "step": int(sim_step),
                "cmd": self.active_cmd,
                "epoch": self.active_epoch,
                "badge": self.badge_text,
                "badge_col": self.badge_color,
                "banner": banner,
                "banner_col": banner_col,
                "force_keep": force_keep,
            }
        )

    def render_gif(self, out_path: Path, *, display_metrics: dict[str, Any], stride: int = 2) -> dict[str, Any]:
        if not self.raw_frames:
            raise RuntimeError("No frames recorded")

        selected: list[dict[str, Any]] = []
        last_idx = len(self.raw_frames) - 1
        for i, fr in enumerate(self.raw_frames):
            if i == 0 or i == last_idx or fr["force_keep"] or (i % stride == 0):
                selected.append(fr)

        ttfm = display_metrics.get("ttfm_ms")
        turns = display_metrics.get("turns", 0)
        wall_s = display_metrics.get("wall_s", 0.0)
        ttfm_str = f"TTFM {ttfm:.0f}ms" if ttfm is not None else "TTFM --"
        meta_right = f"1x Speed | {ttfm_str} | {turns}T | {wall_s:.1f}s"

        pil_frames: list[Image.Image] = []
        durations: list[int] = []

        W, H_TOP, H_IMG, H_BOT = 512, 30, 256, 32
        H = H_TOP + H_IMG + H_BOT

        for idx, fr in enumerate(selected):
            is_final = idx == len(selected) - 1
            canvas = Image.new("RGB", (W, H), (15, 23, 42))
            av_im = Image.fromarray(fr["av"]).resize((256, 256), Image.Resampling.BILINEAR)
            wr_im = Image.fromarray(fr["wr"]).resize((256, 256), Image.Resampling.BILINEAR)
            canvas.paste(av_im, (0, H_TOP))
            canvas.paste(wr_im, (256, H_TOP))

            d = ImageDraw.Draw(canvas)
            d.line([(256, H_TOP), (256, H_TOP + H_IMG)], fill=(30, 41, 59), width=2)

            # Top HUD bar
            d.rectangle([(0, 0), (W, H_TOP)], fill=(15, 23, 42))
            d.text((8, 8), self.title, fill=(248, 250, 252), font=self.f_title)
            rw = d.textlength(meta_right, font=self.f_small)
            d.text((W - rw - 8, 9), meta_right, fill=(148, 163, 184), font=self.f_small)

            # Camera view pills
            for x0, label in ((6, "AgentView"), (262, "Wrist")):
                lw = int(d.textlength(label, font=self.f_small))
                d.rounded_rectangle([(x0, H_TOP + 6), (x0 + lw + 10, H_TOP + 22)], radius=4, fill=(15, 23, 42))
                d.text((x0 + 5, H_TOP + 7), label, fill=(226, 232, 240), font=self.f_small)

            # Event banner overlay (draw border first so banner text stays clean)
            if fr["banner"]:
                d.rectangle([(1, H_TOP + 1), (254, H_TOP + H_IMG - 2)], outline=fr["banner_col"], width=3)
                btxt = fr["banner"]
                bw = int(d.textlength(btxt, font=self.f_banner))
                bx0 = max(10, (W - bw) // 2 - 10)
                bx1 = min(W - 10, bx0 + bw + 20)
                by0 = H_TOP + H_IMG - 34
                by1 = H_TOP + H_IMG - 8
                d.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=6, fill=fr["banner_col"])
                d.text((bx0 + 10, by0 + 5), btxt, fill=(255, 255, 255), font=self.f_banner)

            # Final WIN overlay pill
            if is_final and display_metrics.get("success"):
                stxt = "TASK SUCCEEDED"
                sw = int(d.textlength(stxt, font=self.f_banner))
                sx0 = (W - sw) // 2 - 12
                sx1 = sx0 + sw + 24
                sy0 = H_TOP + 12
                sy1 = sy0 + 26
                d.rounded_rectangle([(sx0, sy0), (sx1, sy1)], radius=6, fill=(22, 163, 74))
                d.text((sx0 + 12, sy0 + 5), stxt, fill=(255, 255, 255), font=self.f_banner)

            # Bottom streaming DSL bar
            d.rectangle([(0, H_TOP + H_IMG), (W, H)], fill=(15, 23, 42))
            cmd_str = f"$ {fr['cmd']}"
            if len(cmd_str) > 38:
                cmd_str = cmd_str[:35] + "..."
            d.text((8, H_TOP + H_IMG + 9), cmd_str, fill=(56, 189, 248), font=self.f_mono)

            badge_txt = "WIN" if (is_final and display_metrics.get("success")) else fr["badge"]
            badge_col = (22, 163, 74) if (is_final and display_metrics.get("success")) else fr["badge_col"]
            step_txt = f"step {fr['step']:3d} | E{fr['epoch']}"
            sw = int(d.textlength(step_txt, font=self.f_small))
            bw = int(d.textlength(badge_txt, font=self.f_badge)) + 12
            bx0 = W - bw - 8
            d.rounded_rectangle([(bx0, H_TOP + H_IMG + 6), (W - 8, H - 6)], radius=4, fill=badge_col)
            d.text((bx0 + 6, H_TOP + H_IMG + 9), badge_txt, fill=(255, 255, 255), font=self.f_badge)
            d.text((bx0 - sw - 8, H_TOP + H_IMG + 10), step_txt, fill=(148, 163, 184), font=self.f_small)

            pil_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=192))
            if is_final:
                durations.append(1200)
            else:
                # Exact 1.0x real-time 20 Hz physics pacing (50 ms per control step, zero slow-motion)
                d_steps = max(1, selected[idx + 1]["step"] - fr["step"])
                durations.append(int(d_steps * 50))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
            disposal=2,
        )
        size_kb = round(out_path.stat().st_size / 1024.0, 1)
        return {"path": str(out_path), "frames": len(pil_frames), "size_kb": size_kb}


class RecordingTelemetry(Telemetry):
    def __init__(self, path: Path, clock: SessionClock, recorder: FrameRecorder) -> None:
        super().__init__(path, clock)
        self._rec = recorder

    def event(self, kind: str, **fields: Any) -> None:
        super().event(kind, **fields)
        if kind == "midstream_preempt":
            reason = str(fields.get("reason", "preempted"))
            self._rec.badge_text = "PREEMPT"
            self._rec.badge_color = (219, 39, 119)
            short = "EPOCH PREEMPT + aclose() (8.7cm shift)" if "shift" in reason else f"EPOCH PREEMPT: {reason[:28]}"
            self._rec.set_banner(short, (219, 39, 119), ttl=16)
        elif kind == "safety_denied":
            self._rec.badge_text = "GATE DENY"
            self._rec.badge_color = (234, 88, 12)
            self._rec.set_banner("SAFETY GATE: open denied -> hold_grasp", (234, 88, 12), ttl=14)
        elif kind == "turn_start":
            self._rec.active_epoch = int(fields.get("epoch", self._rec.active_epoch))


class RecordingLiberoExecutor(LiberoRealtimeExecutor):
    def __init__(self, *args: Any, recorder: FrameRecorder, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._rec = recorder

    def _push_frame(self) -> ProprioState:
        p = super()._push_frame()
        if self._last_obs is not None:
            self._rec.capture(
                self._last_obs["agentview_image"],
                self._last_obs["robot0_eye_in_hand_image"],
                self._sim_step,
            )
        return p

    def _maybe_inject_disturbance(self) -> None:
        was = self._disturbed_already
        super()._maybe_inject_disturbance()
        if (not was) and self._disturbed_already:
            cm = (self.disturb_shift_xy[0] ** 2 + self.disturb_shift_xy[1] ** 2) ** 0.5 * 100.0
            col = (220, 38, 38) if cm > 5.0 else (217, 119, 6)
            self._rec.badge_text = "SHIFT!"
            self._rec.badge_color = col
            self._rec.set_banner(f"HIDDEN MID-FLIGHT SHIFT: +{cm:.1f} cm", col, ttl=12)
            if self._last_obs is not None:
                self._rec.capture(
                    self._last_obs["agentview_image"],
                    self._last_obs["robot0_eye_in_hand_image"],
                    self._sim_step,
                    force_keep=True,
                )

    async def execute_admitted(self, admitted: AdmittedAction, *, epoch: int, cancel_ev: asyncio.Event) -> ActionReceipt:
        self._rec.active_cmd = admitted.cmd.canonical
        self._rec.active_epoch = epoch
        if admitted.rebound_drift_m > 0.002:
            cm = admitted.rebound_drift_m * 100.0
            self._rec.badge_text = "JIT RE-BIND"
            self._rec.badge_color = (8, 145, 178)
            self._rec.set_banner(f"JIT 3D RE-BIND (+{cm:.1f} cm, 0 wakeups)", (8, 145, 178), ttl=16)
        else:
            self._rec.badge_text = "STREAMING"
            self._rec.badge_color = (34, 197, 94)
        return await super().execute_admitted(admitted, epoch=epoch, cancel_ev=cancel_ev)


async def record_one(spec: DemoSpec, args: argparse.Namespace, root: Path, assets_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    src_dir = root / spec.source_run
    orig_summary = json.loads((src_dir / "summary.json").read_text(encoding="utf-8")) if (src_dir / "summary.json").exists() else {}

    rec = FrameRecorder(spec.title)
    clock = SessionClock()
    ring = ObservationRing()
    scene_mgr = SceneTableManager(incarnation_shift_m=0.06)
    log_dir = tmp_dir / spec.name
    log_dir.mkdir(parents=True, exist_ok=True)
    telemetry = RecordingTelemetry(log_dir / "events.jsonl", clock, rec)

    executor = RecordingLiberoExecutor(
        suite=spec.suite,
        task_id=spec.task_id,
        init_state_idx=spec.init_state_idx,
        seed=7,
        sam3_url=args.sam3_url,
        clock=clock,
        ring=ring,
        scene_mgr=scene_mgr,
        realtime_1x=spec.realtime_1x if args.live else False,
        disturb_after_steps=spec.disturb_step if spec.disturb_step > 0 else None,
        disturb_shift_xy=(spec.disturb_dx, spec.disturb_dy),
        recorder=rec,
    )
    if args.live:
        provider: Any = InferHubStreamProvider(
            model=args.model,
            base_url=args.api_url,
            key_file=args.key_file,
            thinking_mode="off" if spec.thinking_policy == "adaptive" else spec.thinking_policy,
        )
    else:
        provider = ReplayStreamProvider(src_dir / "events.jsonl")

    decider = LocalDecider()
    gate = SafetyGate(decider=None, enable_release_guard=True, enable_vlm_risk=False)
    admission = EvidenceAdmission(global_invalidation_only=False)
    cfg = BrainConfig(
        max_turns=12,
        max_seconds=90.0,
        dispatch_mode=spec.dispatch_mode,
        thinking_policy=spec.thinking_policy,
        enable_replan_watch=True,
        enable_early_done=False,
        verify_done=False,
    )

    try:
        executor.reset()
        brain = StreamRUABrain(
            provider=provider,
            decider=decider,
            ring=ring,
            executor=executor,
            gate=gate,
            admission=admission,
            clock=clock,
            config=cfg,
            telemetry=telemetry,
        )
        res = await brain.run(executor.task_language)
    finally:
        executor.close()
        telemetry.close()

    display_metrics = {
        "success": res.success,
        "ttfm_ms": res.ttfm_ms if args.live else orig_summary.get("ttfm_ms", res.ttfm_ms),
        "wall_s": round(res.wall_s, 2) if args.live else round(float(orig_summary.get("wall_s", res.wall_s)), 2),
        "turns": res.turns if args.live else orig_summary.get("turns", res.turns),
    }

    summary = {
        "name": spec.name,
        "mode": "live" if args.live else "verified_replay",
        "suite": spec.suite,
        "task_id": spec.task_id,
        "task_language": executor.task_language,
        "success": res.success,
        "turns": display_metrics["turns"],
        "ttfm_ms": display_metrics["ttfm_ms"],
        "wall_s": display_metrics["wall_s"],
        "sim_steps": res.sim_steps,
        "commands_rebound": res.commands_rebound,
        "midstream_preemptions": res.midstream_preemptions,
        "safety_denials": res.safety_denials,
    }
    print(
        f"[{spec.name}] sr={res.success} steps={res.sim_steps} reb={res.commands_rebound} "
        f"pre={res.midstream_preemptions} disp_ttfm={display_metrics['ttfm_ms']}ms disp_wall={display_metrics['wall_s']}s",
        flush=True,
    )
    if not res.success:
        raise RuntimeError(f"Physics execution failed for {spec.name} (status={res.status}, error={res.error})")
    if spec.require_rebound and res.commands_rebound < 1:
        raise RuntimeError(f"Expected JIT re-bind for {spec.name}, got {res.commands_rebound}")
    if spec.require_preempt and res.midstream_preemptions < 1:
        raise RuntimeError(f"Expected mid-stream preemption for {spec.name}, got {res.midstream_preemptions}")

    gif_info = rec.render_gif(assets_dir / spec.filename, display_metrics=display_metrics)
    summary.update(gif_info)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="Call live VLM API instead of replaying verified paper turns")
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--key-file", default=os.environ.get("OPENAI_API_KEY_FILE", ""))
    ap.add_argument("--model", default="deepseek-v41-flash-1214")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--assets-dir", default="assets/demos")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    assets_dir = (root / args.assets_dir).resolve()
    tmp_dir = root / "outputs" / "demo_gif_logs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    wanted = {x.strip() for x in args.only.split(",") if x.strip()}
    specs = [s for s in DEMO_SPECS if (not wanted or s.name in wanted)]

    results = []
    for spec in specs:
        results.append(asyncio.run(record_one(spec, args, root, assets_dir, tmp_dir)))

    manifest = assets_dir / "manifest.json"
    manifest.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RECORDED DEMO GIFS ===", flush=True)
    for r in results:
        print(
            f"  {r['path']} ({r['size_kb']} KB, {r['frames']} frames) | "
            f"TTFM={r['ttfm_ms']}ms wall={r['wall_s']}s turns={r['turns']} "
            f"reb={r['commands_rebound']} pre={r['midstream_preemptions']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
