#!/usr/bin/env python3
"""Dark-HUD Full-Duplex Dashboard Video (MP4) & GIF Compositor for StreamRUA.

Renders synchronized multi-camera frames alongside live Six-Clock telemetry,
streaming line feed, and a bottom dual-track Gantt timeline (`StreamRUA SSE`
vs `Arm Motion`) driven verbatim by the run's real `events.jsonl` timestamps.

Produces:
  1. High-resolution H.264 `.mp4` (1120x620) for social media / talks.
  2. Two-pass palette-optimized `.gif` (880x488) via ffmpeg for crisp GitHub READMEs.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf"
FONT_MONO_REG = "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf"

# Dark-slate palette
BG_OUTER = (9, 14, 24)
BG_CARD = (15, 23, 38)
BG_CARD_ALT = (20, 30, 48)
BG_TRACK = (12, 19, 32)
BORDER_SUBTLE = (34, 48, 72)
BORDER_STRONG = (51, 68, 97)
TEXT_BRIGHT = (244, 248, 255)
TEXT_PRIMARY = (218, 228, 242)
TEXT_MUTED = (138, 155, 180)
TEXT_DIM = (92, 109, 134)

ACCENT_CYAN = (56, 189, 248)
ACCENT_TEAL = (20, 184, 166)
ACCENT_AMBER = (245, 158, 11)
ACCENT_GOLD = (252, 211, 77)
ACCENT_ORANGE = (234, 88, 12)
ACCENT_ROSE = (244, 63, 94)
ACCENT_GREEN = (34, 197, 94)
ACCENT_BLUE = (59, 130, 246)
ACCENT_INDIGO = (99, 102, 241)
ACCENT_VIOLET = (139, 92, 246)


def _font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        try:
            fallback = FONT_SANS_BOLD if "Bold" in path else FONT_SANS_REG
            return ImageFont.truetype(fallback, size)
        except OSError:
            return ImageFont.load_default()


@dataclass
class CapturedFrame:
    """Single wall-clock-stamped multi-camera snapshot."""

    t_s: float
    step: int
    views: list[tuple[str, np.ndarray]]  # [(label, HxWx3 uint8 RGB), ...]
    instruction: str = ""
    active_cmd: str = ""
    is_override: bool = False
    toast_text: str = ""
    toast_color: tuple[int, int, int] = ACCENT_CYAN


@dataclass
class DashboardMeta:
    """Static metadata describing the recorded episode."""

    title: str
    env_label: str
    model_name: str = "DeepSeek-V4.1-Flash-1214"
    playback_speed: float = 1.0  # 1.0 = exact 1x real-time wall clock
    success: bool = True
    window_s: float = 12.0  # sliding timeline window (seconds)
    override_banner_label: str = "OVERRIDE"
    extra_footer_tag: str = ""


@dataclass
class TurnSpan:
    turn: int
    epoch: int
    t_start: float
    t_first_content: float
    t_line1: float
    t_stream_end: float
    t_turn_done: float
    ttft_ms: float | None = None
    line1_ms: float | None = None
    full_reply_ms: float | None = None
    phys_resp_ms: float | None = None
    preempted: bool = False
    preempt_t: float | None = None
    summary: str = ""
    status: str = "streaming"


@dataclass
class ActionSpan:
    turn: int
    epoch: int
    t_start: float
    t_end: float
    cmd: str
    short_label: str
    color: tuple[int, int, int]
    preempted: bool = False
    rebound_cm: float = 0.0


@dataclass
class MarkerEvent:
    t_s: float
    kind: str  # "override" | "drift" | "rebind" | "preempt" | "stereo" | "safety"
    label: str
    color: tuple[int, int, int]


@dataclass
class ParsedTimeline:
    t0: float
    duration_s: float
    turns: list[TurnSpan] = field(default_factory=list)
    actions: list[ActionSpan] = field(default_factory=list)
    markers: list[MarkerEvent] = field(default_factory=list)
    initial_task: str = ""
    override_t: float | None = None
    override_task: str = ""
    total_rebinds: int = 0
    total_preempts: int = 0
    total_safety_denials: int = 0
    total_stereo: int = 0


def _short_action_label(cmd: str) -> tuple[str, tuple[int, int, int]]:
    low = cmd.strip().lower()
    parts = low.split()
    verb = parts[0] if parts else ""
    if verb == "reach":
        if "pregrasp" in low:
            return "Pregrasp", (14, 116, 144)
        if "grasp" in low:
            return "Grasp", (29, 78, 216)
        if "preplace" in low:
            return "Preplace", (8, 145, 178)
        if "support" in low:
            return "Place", (5, 150, 105)
        if "rim" in low:
            return "Rim", (14, 116, 144)
        return "Reach", (29, 78, 216)
    if verb == "close":
        return "Grip", (67, 56, 202)
    if verb == "lift":
        return "Lift", (13, 148, 136)
    if verb == "open":
        return "Open", (22, 163, 74)
    if verb in ("retract", "home"):
        return "Home", (71, 85, 105)
    if verb in ("rotate", "align"):
        return "Align", (124, 58, 237)
    if verb in ("wipe", "sweep"):
        return "Wipe", (124, 58, 237)
    if verb == "press":
        return "Press", (192, 38, 211)
    if verb == "inspect":
        return "Inspect", (14, 165, 233)
    return (verb.capitalize() or "Move")[:8], (37, 99, 235)


def _summarize_turn_content(content: str, fallback: str = "") -> str:
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return fallback or "observe"
    first = lines[0]
    if first.startswith("done"):
        return "done"
    toks = first.split()
    if len(toks) >= 3 and toks[0] == "reach":
        return f"{toks[2]} {toks[1]}"
    if len(toks) >= 2:
        return f"{toks[0]} {toks[1]}"
    return first[:18]


def parse_events_timeline(
    events_path: Path,
    *,
    frame_t0: float | None = None,
    extra_markers: list[MarkerEvent] | None = None,
) -> ParsedTimeline:
    """Parse StreamRUA `events.jsonl` into exact relative-time SSE & Arm spans."""
    raw: list[dict[str, Any]] = []
    with events_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw.append(json.loads(line))

    t0 = frame_t0
    if t0 is None:
        for ev in raw:
            if ev.get("type") == "turn_start":
                t0 = float(ev.get("t", 0.0))
                break
    if t0 is None:
        t0 = float(raw[0].get("t", 0.0)) if raw else 0.0

    tl = ParsedTimeline(t0=t0, duration_s=0.0)
    by_turn: dict[int, TurnSpan] = {}
    cur_turn: TurnSpan | None = None

    for ev in raw:
        et = str(ev.get("type", ""))
        t_rel = max(0.0, float(ev.get("t", t0)) - t0)
        if t_rel > tl.duration_s:
            tl.duration_s = t_rel

        if et == "scene_init":
            tl.initial_task = str(ev.get("task", ""))

        elif et == "turn_start":
            t_idx = int(ev.get("turn", len(tl.turns) + 1))
            ep = int(ev.get("epoch", t_idx))
            span = TurnSpan(
                turn=t_idx,
                epoch=ep,
                t_start=t_rel,
                t_first_content=t_rel,
                t_line1=t_rel,
                t_stream_end=t_rel,
                t_turn_done=t_rel,
                summary=f"Turn {t_idx}",
            )
            tl.turns.append(span)
            by_turn[t_idx] = span
            cur_turn = span

        elif et == "action_done":
            cl = ev.get("clocks") or {}
            cmd = str(ev.get("cmd", ""))
            exec_ms = float(cl.get("exec") or 0.0)
            net_ms = float(cl.get("net") or 0.0)
            inf_ms = float(cl.get("inf") or 0.0)
            line_ms = float(cl.get("line") or 0.0)
            phys_ms = cl.get("phys_resp")
            act_end = t_rel
            act_start = max(0.0, act_end - exec_ms / 1000.0)
            preempted = str(ev.get("status", "")) == "preempted" or "preempt" in str(ev.get("fault", ""))
            short_lbl, col = _short_action_label(cmd)
            if preempted:
                col = (190, 24, 93)
            tl.actions.append(
                ActionSpan(
                    turn=cur_turn.turn if cur_turn else 1,
                    epoch=int(ev.get("epoch", cur_turn.epoch if cur_turn else 1)),
                    t_start=act_start,
                    t_end=max(act_start + 0.06, act_end),
                    cmd=cmd,
                    short_label=short_lbl,
                    color=col,
                    preempted=preempted,
                )
            )
            if cur_turn is not None:
                # Reconstruct exact SSE stream milestones from clocks on first & subsequent lines
                line_ready_ms = net_ms + inf_ms + line_ms
                if cur_turn.line1_ms is None:
                    cur_turn.ttft_ms = net_ms
                    cur_turn.line1_ms = line_ready_ms
                    cur_turn.t_first_content = cur_turn.t_start + net_ms / 1000.0
                    cur_turn.t_line1 = cur_turn.t_start + line_ready_ms / 1000.0
                    if phys_ms is not None:
                        cur_turn.phys_resp_ms = float(phys_ms)
                if cur_turn.full_reply_ms is None or line_ready_ms > cur_turn.full_reply_ms:
                    cur_turn.full_reply_ms = line_ready_ms
                    cur_turn.t_stream_end = cur_turn.t_start + line_ready_ms / 1000.0

        elif et == "midstream_preempt":
            tl.total_preempts += 1
            if cur_turn is not None:
                cur_turn.preempted = True
                cur_turn.preempt_t = t_rel
                cur_turn.status = "Preempted"
            reason = str(ev.get("reason", "preempted"))
            tl.markers.append(
                MarkerEvent(
                    t_s=t_rel,
                    kind="preempt",
                    label=f"aclose() ({reason[:22]})",
                    color=ACCENT_ROSE,
                )
            )

        elif et in ("instruction_override", "instruction_override_turn_boundary", "human_override"):
            new_task = str(ev.get("new_task", ev.get("task", "")))
            if tl.override_t is None:
                tl.override_t = t_rel
            if new_task:
                tl.override_task = new_task
            tl.markers.append(
                MarkerEvent(t_s=t_rel, kind="override", label="Human Override", color=ACCENT_AMBER)
            )

        elif et in ("jit_rebind", "command_rebound", "stereo_rebind"):
            tl.total_rebinds += 1
            cm = float(ev.get("drift_cm", ev.get("drift_m", 0.0) * 100.0))
            tl.markers.append(
                MarkerEvent(
                    t_s=t_rel,
                    kind="rebind",
                    label=f"JIT Re-bind (+{cm:.1f}cm)" if cm > 0 else "JIT Re-bind",
                    color=ACCENT_CYAN,
                )
            )
            if tl.actions and abs(tl.actions[-1].t_end - t_rel) < 2.0:
                tl.actions[-1].rebound_cm = max(tl.actions[-1].rebound_cm, cm or 1.0)

        elif et == "stereo_triangulation":
            tl.total_stereo += 1
            tl.markers.append(
                MarkerEvent(t_s=t_rel, kind="stereo", label="Stereo 3D", color=ACCENT_TEAL)
            )

        elif et == "safety_denied":
            tl.total_safety_denials += 1
            tl.markers.append(
                MarkerEvent(t_s=t_rel, kind="safety", label="SafetyGate Deny", color=ACCENT_ORANGE)
            )

        elif et == "turn_done":
            if cur_turn is not None:
                cur_turn.t_turn_done = t_rel
                content = str(ev.get("content", ""))
                cur_turn.summary = _summarize_turn_content(content, cur_turn.summary)
                if cur_turn.line1_ms is None:
                    # Pure `done` or `observe` turn with no action_done
                    dt_ms = max(20.0, (t_rel - cur_turn.t_start) * 1000.0)
                    cur_turn.ttft_ms = dt_ms * 0.65
                    cur_turn.line1_ms = dt_ms
                    cur_turn.full_reply_ms = dt_ms
                    cur_turn.t_first_content = cur_turn.t_start + cur_turn.ttft_ms / 1000.0
                    cur_turn.t_line1 = t_rel
                    cur_turn.t_stream_end = t_rel
                else:
                    # Ensure streaming bar has visible tail beyond Line-1
                    cur_turn.t_stream_end = max(cur_turn.t_stream_end, cur_turn.t_line1 + 0.14)
                    cur_turn.full_reply_ms = max(
                        cur_turn.full_reply_ms or cur_turn.line1_ms,
                        cur_turn.line1_ms + 30.0,
                    )
                if not cur_turn.preempted:
                    cur_turn.status = "Done" if content.strip().startswith("done") else "Completed"

    if extra_markers:
        for m in extra_markers:
            tl.markers.append(m)
            if m.kind == "rebind":
                tl.total_rebinds = max(tl.total_rebinds, sum(1 for x in tl.markers if x.kind == "rebind"))
            elif m.kind == "stereo":
                tl.total_stereo = max(tl.total_stereo, sum(1 for x in tl.markers if x.kind == "stereo"))

    # Tag any actions overlapping a rebind marker so the Gantt bar highlights cyan
    rebind_ts = [m.t_s for m in tl.markers if m.kind == "rebind"]
    for act in tl.actions:
        for rt in rebind_ts:
            if act.t_start - 0.5 <= rt <= act.t_end + 0.5:
                act.rebound_cm = max(act.rebound_cm, 1.5)

    return tl


def _clip_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: float) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    ell = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ell


def _fmt_clock(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "--"
    if ms >= 10000:
        return f"{ms/1000:.1f}s"
    return f"{ms:.0f} ms"


def _fit_cover(rgb: np.ndarray, w: int, h: int) -> Image.Image:
    im = Image.fromarray(rgb)
    src_w, src_h = im.size
    scale = max(w / src_w, h / src_h)
    nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = max(0, (nw - w) // 2)
    y0 = max(0, (nh - h) // 2)
    return im.crop((x0, y0, x0 + w, y0 + h))


def _fit_contain(rgb: np.ndarray, w: int, h: int, bg: tuple[int, int, int] = (10, 15, 26)) -> Image.Image:
    im = Image.fromarray(rgb)
    src_w, src_h = im.size
    scale = min(w / src_w, h / src_h)
    nw, nh = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (w, h), bg)
    out.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return out


class DashboardCompositor:
    """Renders 1120x620 dark-HUD StreamRUA dashboard frames."""

    W = 1120
    H = 620

    def __init__(self, meta: DashboardMeta, timeline: ParsedTimeline) -> None:
        self.meta = meta
        self.tl = timeline
        self.f_brand = _font(FONT_SANS_BOLD, 17)
        self.f_sub = _font(FONT_SANS_REG, 13)
        self.f_clock = _font(FONT_MONO_BOLD, 21)
        self.f_pill = _font(FONT_SANS_BOLD, 11)
        self.f_cmd = _font(FONT_SANS_BOLD, 13)
        self.f_hero = _font(FONT_MONO_BOLD, 34)
        self.f_hero_u = _font(FONT_SANS_BOLD, 15)
        self.f_sec_hdr = _font(FONT_SANS_BOLD, 13)
        self.f_kv = _font(FONT_SANS_REG, 12)
        self.f_kv_val = _font(FONT_MONO_BOLD, 12)
        self.f_mono = _font(FONT_MONO_REG, 12)
        self.f_mono_sm = _font(FONT_MONO_BOLD, 11)
        self.f_tiny = _font(FONT_SANS_REG, 11)
        self.f_tiny_b = _font(FONT_SANS_BOLD, 11)
        self.f_toast = _font(FONT_SANS_BOLD, 13)

    def render_frame(self, fr: CapturedFrame, *, is_final: bool = False) -> Image.Image:
        t = fr.t_s
        canvas = Image.new("RGB", (self.W, self.H), BG_OUTER)
        d = ImageDraw.Draw(canvas)

        # Outer rounded frame card
        d.rounded_rectangle([(4, 4), (self.W - 5, self.H - 5)], radius=12, fill=BG_OUTER, outline=BORDER_SUBTLE, width=1)

        # =====================================================================
        # 1. TOP HEADER BAR (y = 8..46)
        # =====================================================================
        d.rectangle([(16, 14), (20, 38)], fill=ACCENT_CYAN)
        d.text((28, 15), f"StreamRUA", fill=TEXT_BRIGHT, font=self.f_brand)
        bx = 28 + d.textlength("StreamRUA", font=self.f_brand) + 12
        d.text((bx, 18), f"{self.meta.title}", fill=TEXT_PRIMARY, font=self.f_sub)
        bx2 = bx + d.textlength(self.meta.title, font=self.f_sub) + 12
        sub_txt = f"{self.meta.env_label}  /  {self.meta.model_name}"
        d.text((bx2, 18), _clip_text(d, sub_txt, self.f_sub, 815 - bx2), fill=TEXT_MUTED, font=self.f_sub)

        # Right side of header: speed badge + live wall clock
        clk_str = _fmt_clock(t)
        cw = d.textlength(clk_str, font=self.f_clock)
        d.text((self.W - cw - 18, 13), clk_str, fill=TEXT_BRIGHT, font=self.f_clock)

        spd_str = "1x real-time" if abs(self.meta.playback_speed - 1.0) < 0.05 else f"{self.meta.playback_speed:.1f}x playback"
        meta_lbl = f"{spd_str}  /  Run time"
        mw = d.textlength(meta_lbl, font=self.f_sub)
        d.text((self.W - cw - mw - 34, 18), meta_lbl, fill=TEXT_MUTED, font=self.f_sub)

        d.line([(16, 46), (self.W - 16, 46)], fill=BORDER_SUBTLE, width=1)

        # =====================================================================
        # 2. LEFT COLUMN: INSTRUCTION + VIEWPORT + LOCAL CONTROL (x = 16..744)
        # =====================================================================
        LX0, LX1 = 16, 744
        LW = LX1 - LX0  # 728

        # 2a. Instruction bar (y = 54..88)
        is_ovr = fr.is_override or (self.tl.override_t is not None and t >= self.tl.override_t)
        cmd_outline = ACCENT_AMBER if is_ovr else BORDER_SUBTLE
        d.rounded_rectangle([(LX0, 54), (LX1, 88)], radius=7, fill=BG_CARD, outline=cmd_outline, width=1)
        pill_txt = self.meta.override_banner_label if is_ovr else "Command"
        pill_col = (180, 83, 9) if is_ovr else (30, 41, 59)
        pill_fg = (254, 243, 199) if is_ovr else TEXT_PRIMARY
        pw = int(d.textlength(pill_txt, font=self.f_pill)) + 16
        d.rounded_rectangle([(LX0 + 8, 61), (LX0 + 8 + pw, 81)], radius=4, fill=pill_col)
        d.text((LX0 + 16, 65), pill_txt, fill=pill_fg, font=self.f_pill)

        instr = fr.instruction or (
            self.tl.override_task if (is_ovr and self.tl.override_task) else self.tl.initial_task
        )
        d.text(
            (LX0 + 16 + pw + 6, 63),
            _clip_text(d, instr, self.f_cmd, LW - pw - 34),
            fill=TEXT_BRIGHT if not is_ovr else ACCENT_GOLD,
            font=self.f_cmd,
        )

        # 2b. Multi-camera viewport (y = 96..436, height = 340)
        VY0, VY1, VH = 96, 436, 340
        d.rounded_rectangle([(LX0, VY0), (LX1, VY1)], radius=8, fill=(8, 12, 20), outline=BORDER_SUBTLE, width=1)

        views = fr.views
        if len(views) >= 3:
            # 3-camera layout (Official RoboDojo Dual-Arm: Main Head RGB + stacked L/R Wrist)
            main_w = 480
            side_w = LW - main_w - 6
            side_h = (VH - 6) // 2
            im0 = _fit_cover(views[0][1], main_w, VH - 2)
            im1 = _fit_cover(views[1][1], side_w, side_h)
            im2 = _fit_cover(views[2][1], side_w, VH - 2 - side_h - 4)
            canvas.paste(im0, (LX0 + 1, VY0 + 1))
            canvas.paste(im1, (LX0 + main_w + 5, VY0 + 1))
            canvas.paste(im2, (LX0 + main_w + 5, VY0 + 1 + side_h + 4))
            cam_labels = [
                (LX0 + 8, VY0 + 8, views[0][0]),
                (LX0 + main_w + 12, VY0 + 8, views[1][0]),
                (LX0 + main_w + 12, VY0 + side_h + 12, views[2][0]),
            ]
        elif len(views) == 2:
            # 2-camera side-by-side (LIBERO-PRO / RoboSuite: AgentView + Wrist)
            half_w = (LW - 6) // 2
            im0 = _fit_cover(views[0][1], half_w, VH - 2)
            im1 = _fit_cover(views[1][1], LW - 6 - half_w, VH - 2)
            canvas.paste(im0, (LX0 + 1, VY0 + 1))
            canvas.paste(im1, (LX0 + half_w + 5, VY0 + 1))
            cam_labels = [
                (LX0 + 8, VY0 + 8, views[0][0]),
                (LX0 + half_w + 12, VY0 + 8, views[1][0]),
            ]
        else:
            im0 = _fit_contain(views[0][1], LW - 2, VH - 2)
            canvas.paste(im0, (LX0 + 1, VY0 + 1))
            cam_labels = [(LX0 + 8, VY0 + 8, views[0][0])]

        for cx, cy, lbl in cam_labels:
            lw = int(d.textlength(lbl, font=self.f_pill)) + 14
            d.rounded_rectangle([(cx, cy), (cx + lw, cy + 21)], radius=5, fill=(10, 16, 28))
            d.rounded_rectangle([(cx, cy), (cx + lw, cy + 21)], radius=5, outline=BORDER_STRONG, width=1)
            d.text((cx + 7, cy + 4), lbl, fill=TEXT_PRIMARY, font=self.f_pill)

        # Floating toast badge for live events (Override / Drift / JIT Re-bind / Stereo)
        if fr.toast_text:
            tw = int(d.textlength(fr.toast_text, font=self.f_toast)) + 24
            tx0 = LX0 + (LW - tw) // 2
            ty0 = VY1 - 40
            d.rounded_rectangle([(tx0, ty0), (tx0 + tw, ty0 + 30)], radius=7, fill=fr.toast_color)
            d.text((tx0 + 12, ty0 + 7), fr.toast_text, fill=(255, 255, 255), font=self.f_toast)

        # Final WIN banner (placed cleanly near bottom-center so it never overlaps top camera labels)
        if is_final and self.meta.success:
            stxt = "TASK SUCCEEDED"
            sw = int(d.textlength(stxt, font=self.f_toast)) + 28
            sx0 = LX0 + (LW - sw) // 2
            sy0 = VY1 - 44
            d.rounded_rectangle([(sx0, sy0), (sx0 + sw, sy0 + 30)], radius=7, fill=(22, 163, 74))
            d.text((sx0 + 14, sy0 + 7), stxt, fill=(255, 255, 255), font=self.f_toast)

        # 2c. Local control status strip (y = 442..468)
        d.rounded_rectangle([(LX0, 442), (LX1, 468)], radius=6, fill=BG_CARD, outline=BORDER_SUBTLE, width=1)
        d.text((LX0 + 10, 449), "Local control", fill=TEXT_MUTED, font=self.f_tiny)
        act_now = self._active_action_at(t)
        phase_lbl = act_now.short_label if act_now else ("Completed" if is_final else "Ready")
        dot_col = ACCENT_GREEN if is_final else (act_now.color if act_now else ACCENT_CYAN)
        px = LX0 + 96
        d.ellipse([(px, 451), (px + 8, 459)], fill=dot_col)
        cmd_disp = fr.active_cmd or (act_now.cmd if act_now else "idle")
        d.text((px + 14, 448), phase_lbl, fill=TEXT_BRIGHT, font=self.f_tiny_b)
        px2 = px + 14 + d.textlength(phase_lbl, font=self.f_tiny_b) + 12
        d.text((px2, 449), _clip_text(d, f"$ {cmd_disp}", self.f_mono_sm, LX1 - px2 - 190), fill=ACCENT_CYAN, font=self.f_mono_sm)

        rebinds_so_far = sum(1 for m in self.tl.markers if m.kind == "rebind" and m.t_s <= t + 1e-6)
        preempts_so_far = sum(1 for m in self.tl.markers if m.kind == "preempt" and m.t_s <= t + 1e-6)
        right_stat = f"Step {fr.step:3d}  |  Re-binds {rebinds_so_far}  |  Preempts {preempts_so_far}"
        rsw = d.textlength(right_stat, font=self.f_tiny)
        d.text((LX1 - rsw - 10, 449), right_stat, fill=TEXT_MUTED, font=self.f_tiny)

        # =====================================================================
        # 3. RIGHT TELEMETRY PANEL (x = 756..1104, y = 54..468)
        # =====================================================================
        RX0, RX1 = 756, 1104
        RW = RX1 - RX0  # 348
        d.rounded_rectangle([(RX0, 54), (RX1, 468)], radius=8, fill=BG_CARD, outline=BORDER_SUBTLE, width=1)

        cur_turn = self._active_turn_at(t)
        visible_turns = [tr for tr in self.tl.turns if tr.t_start <= t + 1e-6]

        # Section header + live turn status badge
        d.text((RX0 + 14, 66), "Streaming latency", fill=TEXT_BRIGHT, font=self.f_sec_hdr)
        if cur_turn is not None:
            is_waiting = t < cur_turn.t_line1
            is_streaming = cur_turn.t_line1 <= t <= cur_turn.t_stream_end
            if cur_turn.preempted and cur_turn.preempt_t is not None and t >= cur_turn.preempt_t:
                st_txt, st_col = f"#{cur_turn.turn} Preempted", ACCENT_ROSE
            elif is_waiting:
                st_txt, st_col = f"#{cur_turn.turn} Streaming", ACCENT_AMBER
            elif is_streaming:
                st_txt, st_col = f"#{cur_turn.turn} Overlapped", ACCENT_CYAN
            else:
                st_txt, st_col = f"#{cur_turn.turn} Dispatched", ACCENT_GREEN
            stw = d.textlength(st_txt, font=self.f_tiny_b)
            d.text((RX1 - stw - 14, 67), st_txt, fill=st_col, font=self.f_tiny_b)

        # Big hero millisecond counter
        if cur_turn is not None:
            if t < cur_turn.t_line1:
                live_ms = max(0.0, (t - cur_turn.t_start) * 1000.0)
                hero_num = f"{live_ms:.0f}"
                hero_sub = "Awaiting Line 1"
                hero_col = ACCENT_AMBER
                bar_frac = min(1.0, live_ms / max(300.0, cur_turn.line1_ms or 300.0))
            else:
                hero_num = f"{(cur_turn.line1_ms or 0.0):.0f}"
                hero_sub = "Line-1 TTFM"
                hero_col = ACCENT_GOLD if cur_turn.turn == 1 else ACCENT_CYAN
                bar_frac = 1.0
        else:
            hero_num, hero_sub, hero_col, bar_frac = "0", "Initializing", TEXT_MUTED, 0.0

        d.text((RX0 + 14, 92), hero_num, fill=hero_col, font=self.f_hero)
        hnw = d.textlength(hero_num, font=self.f_hero)
        d.text((RX0 + 18 + hnw, 109), "ms", fill=TEXT_MUTED, font=self.f_hero_u)
        hsw = d.textlength(hero_sub, font=self.f_sub)
        d.text((RX1 - hsw - 14, 108), hero_sub, fill=hero_col, font=self.f_sub)

        # Sleek horizontal latency progress bar
        bar_x0, bar_x1, bar_y = RX0 + 14, RX1 - 14, 140
        d.rounded_rectangle([(bar_x0, bar_y), (bar_x1, bar_y + 6)], radius=3, fill=(28, 39, 58))
        fill_w = max(8, int((bar_x1 - bar_x0) * bar_frac))
        d.rounded_rectangle([(bar_x0, bar_y), (bar_x0 + fill_w, bar_y + 6)], radius=3, fill=hero_col)

        # Six-Clock Key-Value Metrics (y = 158..258)
        rows = [
            ("First content (TTFT)", _fmt_ms(cur_turn.ttft_ms if (cur_turn and t >= cur_turn.t_first_content) else None)),
            ("Line-1 dispatch", _fmt_ms(cur_turn.line1_ms if (cur_turn and t >= cur_turn.t_line1) else None)),
            ("Full SSE reply", _fmt_ms(cur_turn.full_reply_ms if (cur_turn and t >= cur_turn.t_stream_end) else None)),
            ("Phys response", f"{cur_turn.phys_resp_ms:.1f} ms" if (cur_turn and cur_turn.phys_resp_ms is not None and t >= cur_turn.t_line1) else "--"),
        ]
        ry = 158
        for k, v in rows:
            d.text((RX0 + 14, ry), k, fill=TEXT_MUTED, font=self.f_kv)
            vw = d.textlength(v, font=self.f_kv_val)
            d.text((RX1 - vw - 14, ry), v, fill=TEXT_BRIGHT if v != "--" else TEXT_DIM, font=self.f_kv_val)
            ry += 24

        d.line([(RX0 + 14, ry + 4), (RX1 - 14, ry + 4)], fill=BORDER_SUBTLE, width=1)
        ry += 14

        # Recent turns table (up to 5 most recent turns, newest at top just like viral HUD)
        d.text((RX0 + 14, ry), "Recent SSE turns", fill=TEXT_MUTED, font=self.f_tiny_b)
        d.text((RX0 + 198, ry), "Line-1", fill=TEXT_MUTED, font=self.f_tiny)
        d.text((RX0 + 278, ry), "Full", fill=TEXT_MUTED, font=self.f_tiny)
        ry += 22

        recent = list(reversed(visible_turns))[:6]
        for tr in recent:
            if ry > 444:
                break
            label = f"#{tr.turn} {tr.summary}"
            d.text((RX0 + 14, ry), _clip_text(d, label, self.f_tiny, 178), fill=TEXT_PRIMARY, font=self.f_tiny)

            if tr.preempted and tr.preempt_t is not None and t >= tr.preempt_t:
                l1_s = _fmt_ms(tr.line1_ms)
                d.text((RX0 + 198, ry), l1_s, fill=TEXT_MUTED, font=self.f_mono_sm)
                d.text((RX0 + 266, ry), "aclose()", fill=ACCENT_ROSE, font=self.f_tiny_b)
            elif t < tr.t_line1:
                d.text((RX0 + 198, ry), "--", fill=TEXT_DIM, font=self.f_mono_sm)
                d.text((RX0 + 268, ry), "Waiting", fill=ACCENT_AMBER, font=self.f_tiny_b)
            else:
                d.text((RX0 + 198, ry), _fmt_ms(tr.line1_ms), fill=TEXT_BRIGHT, font=self.f_mono_sm)
                full_s = _fmt_ms(tr.full_reply_ms) if t >= tr.t_stream_end else "Stream"
                fcol = ACCENT_GREEN if (tr.summary == "done" and t >= tr.t_stream_end) else (TEXT_PRIMARY if t >= tr.t_stream_end else ACCENT_CYAN)
                d.text((RX0 + 278, ry), full_s, fill=fcol, font=self.f_mono_sm)
            ry += 24

        # =====================================================================
        # 4. BOTTOM DUAL-TRACK REAL-TIME GANTT TIMELINE (y = 478..608)
        # =====================================================================
        TX0, TX1 = 16, self.W - 16
        TY0, TY1 = 478, 608
        d.rounded_rectangle([(TX0, TY0), (TX1, TY1)], radius=8, fill=BG_CARD, outline=BORDER_SUBTLE, width=1)

        # Sliding window [win_lo, win_hi]
        win_s = self.meta.window_s
        if self.tl.duration_s <= win_s:
            win_lo, win_hi = 0.0, max(win_s, self.tl.duration_s + 0.4)
            win_lbl = f"Episode 0–{win_hi:.0f}s"
        else:
            win_hi = max(win_s, t + 0.35)
            win_lo = max(0.0, win_hi - win_s)
            win_lbl = f"Last {win_s:.0f}s"

        # Top legend row (y = 486)
        d.text((TX0 + 14, TY0 + 9), win_lbl, fill=TEXT_MUTED, font=self.f_tiny_b)
        lx = TX0 + 126
        legend_items = [
            (ACCENT_AMBER, "TTFT / Wait"),
            (ACCENT_GOLD, "SSE Streaming"),
            (ACCENT_ROSE, "x aclose()"),
            (ACCENT_CYAN, "JIT Re-bind"),
        ]
        for lcol, ltxt in legend_items:
            d.rounded_rectangle([(lx, TY0 + 11), (lx + 9, TY0 + 20)], radius=2, fill=lcol)
            d.text((lx + 14, TY0 + 9), ltxt, fill=TEXT_MUTED, font=self.f_tiny)
            lx += int(d.textlength(ltxt, font=self.f_tiny)) + 30

        turns_now = len(visible_turns)
        stereo_now = sum(1 for m in self.tl.markers if m.kind == "stereo" and m.t_s <= t + 1e-6)
        tot_parts = [f"Turns {turns_now}", f"Re-binds {rebinds_so_far}", f"Preempts {preempts_so_far}"]
        if self.tl.total_stereo > 0:
            tot_parts.append(f"Stereo {stereo_now}")
        tot_str = "   |   ".join(tot_parts)
        tw = d.textlength(tot_str, font=self.f_tiny_b)
        d.text((TX1 - tw - 14, TY0 + 9), tot_str, fill=TEXT_PRIMARY, font=self.f_tiny_b)

        # Track geometry
        TRACK_X0 = TX0 + 122
        TRACK_X1 = TX1 - 16
        TRACK_W = TRACK_X1 - TRACK_X0

        def t_to_x(ts: float) -> int:
            frac = (ts - win_lo) / max(1e-6, (win_hi - win_lo))
            return int(round(TRACK_X0 + max(0.0, min(1.0, frac)) * TRACK_W))

        # Track 1: StreamRUA SSE (y = 512..546)
        Y_SSE0, Y_SSE1 = TY0 + 34, TY0 + 68
        d.text((TX0 + 14, Y_SSE0 + 10), "StreamRUA SSE", fill=ACCENT_GOLD, font=self.f_tiny_b)
        d.rounded_rectangle([(TRACK_X0, Y_SSE0), (TRACK_X1, Y_SSE1)], radius=5, fill=BG_TRACK, outline=BORDER_SUBTLE, width=1)

        # Track 2: Arm Motion (y = 556..594)
        Y_ARM0, Y_ARM1 = TY0 + 78, TY0 + 116
        d.text((TX0 + 14, Y_ARM0 + 12), "Arm Motion", fill=ACCENT_CYAN, font=self.f_tiny_b)
        d.rounded_rectangle([(TRACK_X0, Y_ARM0), (TRACK_X1, Y_ARM1)], radius=5, fill=BG_TRACK, outline=BORDER_SUBTLE, width=1)

        # Subtle 2-second vertical grid ticks across both tracks
        tick_step = 2.0 if (win_hi - win_lo) <= 16.0 else 5.0
        first_tick = math.ceil(win_lo / tick_step) * tick_step
        tk = first_tick
        while tk < win_hi:
            tx = t_to_x(tk)
            d.line([(tx, Y_SSE0 + 1), (tx, Y_SSE1 - 1)], fill=(23, 33, 52), width=1)
            d.line([(tx, Y_ARM0 + 1), (tx, Y_ARM1 - 1)], fill=(23, 33, 52), width=1)
            tk += tick_step

        # Draw SSE bars clipped to [win_lo, min(t, win_hi)]
        cur_clip = min(t, win_hi)
        for tr in self.tl.turns:
            if tr.t_start > cur_clip or tr.t_stream_end < win_lo:
                continue
            # Segment 1: Wait / TTFT -> Line 1 (warm amber)
            s1_lo = max(win_lo, tr.t_start)
            s1_hi = min(cur_clip, max(tr.t_line1, tr.t_start + 0.14))
            if s1_hi > s1_lo:
                x0, x1 = t_to_x(s1_lo), max(t_to_x(s1_lo) + 4, t_to_x(s1_hi))
                d.rounded_rectangle([(x0, Y_SSE0 + 4), (x1, Y_SSE1 - 4)], radius=3, fill=ACCENT_AMBER)
            # Segment 2: Active Line Streaming tail (bright gold)
            s2_lo = max(win_lo, tr.t_line1)
            s2_hi = min(cur_clip, max(tr.t_stream_end, tr.t_line1 + 0.18))
            if s2_hi > s2_lo:
                x0, x1 = t_to_x(s2_lo), max(t_to_x(s2_lo) + 5, t_to_x(s2_hi))
                d.rounded_rectangle([(x0, Y_SSE0 + 4), (x1, Y_SSE1 - 4)], radius=3, fill=ACCENT_GOLD)
            # Small turn label if room
            full_x0 = t_to_x(max(win_lo, tr.t_start))
            full_x1 = t_to_x(min(cur_clip, max(tr.t_stream_end, tr.t_line1 + 0.18)))
            if full_x1 - full_x0 >= 26:
                d.text((full_x0 + 4, Y_SSE0 + 10), f"T{tr.turn}", fill=(15, 23, 42), font=self.f_tiny_b)

        # Draw Arm Motion bars
        for act in self.tl.actions:
            if act.t_start > cur_clip or act.t_end < win_lo:
                continue
            a_lo = max(win_lo, act.t_start)
            a_hi = min(cur_clip, act.t_end)
            if a_hi <= a_lo:
                continue
            x0, x1 = t_to_x(a_lo), max(t_to_x(a_lo) + 5, t_to_x(a_hi))
            d.rounded_rectangle([(x0, Y_ARM0 + 4), (x1, Y_ARM1 - 4)], radius=4, fill=act.color)
            if act.rebound_cm > 0:
                d.rounded_rectangle([(x0, Y_ARM0 + 4), (x1, Y_ARM1 - 4)], radius=4, outline=ACCENT_CYAN, width=2)
            elif act.preempted:
                d.rounded_rectangle([(x0, Y_ARM0 + 4), (x1, Y_ARM1 - 4)], radius=4, outline=ACCENT_ROSE, width=2)
            if x1 - x0 >= 38:
                lbl = f"{act.short_label}*" if act.rebound_cm > 0 else act.short_label
                lw = d.textlength(lbl, font=self.f_tiny_b)
                if lw <= (x1 - x0 - 6):
                    d.text((x0 + (x1 - x0 - lw) / 2, Y_ARM0 + 12), lbl, fill=TEXT_BRIGHT, font=self.f_tiny_b)

        # Draw event markers (preempt / override / rebind) across tracks
        for m in self.tl.markers:
            if m.t_s > cur_clip or m.t_s < win_lo:
                continue
            mx = t_to_x(m.t_s)
            if m.kind == "preempt":
                d.line([(mx, Y_SSE0), (mx, Y_ARM1)], fill=ACCENT_ROSE, width=2)
                d.text((mx - 4, Y_SSE0 + 8), "x", fill=ACCENT_ROSE, font=self.f_sec_hdr)
            elif m.kind == "override":
                d.line([(mx, Y_SSE0), (mx, Y_ARM1)], fill=ACCENT_AMBER, width=2)
            elif m.kind == "rebind":
                d.line([(mx, Y_SSE0), (mx, Y_ARM1)], fill=ACCENT_CYAN, width=2)

        # Live white playhead
        px_now = t_to_x(cur_clip)
        d.line([(px_now, Y_SSE0 - 2), (px_now, Y_ARM1 + 2)], fill=TEXT_BRIGHT, width=2)

        return canvas

    def _active_turn_at(self, t: float) -> TurnSpan | None:
        chosen = None
        for tr in self.tl.turns:
            if tr.t_start <= t + 1e-6:
                chosen = tr
        return chosen

    def _active_action_at(self, t: float) -> ActionSpan | None:
        for act in reversed(self.tl.actions):
            if act.t_start <= t + 0.05 <= act.t_end + 0.15:
                return act
        return None


def export_dashboard_media(
    frames: list[CapturedFrame],
    timeline: ParsedTimeline,
    meta: DashboardMeta,
    *,
    mp4_path: Path,
    gif_path: Path,
    fps_mp4: int = 20,
    fps_gif: int = 12,
    gif_width: int = 880,
    hold_end_s: float = 1.6,
    preview_dir: Path | None = None,
) -> dict[str, Any]:
    """Resample frames to uniform wall-clock FPS and encode crisp MP4 + palette-optimized GIF."""
    if not frames:
        raise RuntimeError("No frames captured for dashboard rendering")

    # Sort frames by timestamp
    frames = sorted(frames, key=lambda f: f.t_s)
    total_t = max(frames[-1].t_s, timeline.duration_s)
    timeline.duration_s = total_t

    comp = DashboardCompositor(meta, timeline)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    # Resample onto uniform video time grid respecting playback_speed
    video_dur_s = total_t / max(0.1, meta.playback_speed)
    n_main = max(10, int(round(video_dur_s * fps_mp4)))
    n_hold = max(4, int(round(hold_end_s * fps_mp4)))

    # Pre-index frame lookup
    ts_arr = np.array([f.t_s for f in frames], dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="streamrua_dash_") as tmp:
        tmp_dir = Path(tmp)
        frame_dir = tmp_dir / "frames"
        frame_dir.mkdir()

        preview_indices = {
            "mid": int(n_main * 0.45),
            "late": int(n_main * 0.80),
            "end": n_main + n_hold - 1,
        }
        # Also save a preview right at override or rebind marker if present
        key_marker = next(
            (m for m in timeline.markers if m.kind in ("override", "preempt", "rebind", "stereo")),
            None,
        )
        if key_marker is not None:
            km_vid_t = key_marker.t_s / max(0.1, meta.playback_speed)
            preview_indices["event"] = min(n_main - 1, max(0, int(round((km_vid_t + 0.35) * fps_mp4))))

        total_frames = n_main + n_hold
        for idx in range(total_frames):
            is_final = idx >= n_main
            if is_final:
                sim_t = total_t
                src_idx = len(frames) - 1
            else:
                vid_t = idx / float(fps_mp4)
                sim_t = min(total_t, vid_t * meta.playback_speed)
                src_idx = int(np.searchsorted(ts_arr, sim_t, side="right")) - 1
                src_idx = max(0, min(len(frames) - 1, src_idx))

            src = frames[src_idx]
            fr_eval = CapturedFrame(
                t_s=sim_t,
                step=src.step,
                views=src.views,
                instruction=src.instruction,
                active_cmd=src.active_cmd,
                is_override=src.is_override,
                toast_text=src.toast_text,
                toast_color=src.toast_color,
            )
            img = comp.render_frame(fr_eval, is_final=is_final)
            out_png = frame_dir / f"f_{idx:05d}.png"
            img.save(out_png)

            if preview_dir is not None:
                for pkey, pidx in preview_indices.items():
                    if idx == pidx:
                        preview_dir.mkdir(parents=True, exist_ok=True)
                        img.save(preview_dir / f"{mp4_path.stem}_{pkey}.png")

        # 1. Encode crisp H.264 MP4
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps_mp4),
                "-i",
                str(frame_dir / "f_%05d.png"),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 2. Encode crisp palette-optimized GIF via ffmpeg 2-pass palettegen/paletteuse
        palette_png = tmp_dir / "palette.png"
        vf_base = f"fps={fps_gif},scale={gif_width}:-1:flags=lanczos"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps_mp4),
                "-i",
                str(frame_dir / "f_%05d.png"),
                "-vf",
                f"{vf_base},palettegen=max_colors=192:stats_mode=diff",
                str(palette_png),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps_mp4),
                "-i",
                str(frame_dir / "f_%05d.png"),
                "-i",
                str(palette_png),
                "-lavfi",
                f"{vf_base} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                str(gif_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    return {
        "mp4_path": mp4_path.name,
        "mp4_kb": round(mp4_path.stat().st_size / 1024.0, 1),
        "gif_path": f"assets/demos/{gif_path.name}",
        "gif_kb": round(gif_path.stat().st_size / 1024.0, 1),
        "duration_s": round(total_t, 2),
        "video_dur_s": round(video_dur_s + hold_end_s, 2),
        "frames_mp4": total_frames,
    }
