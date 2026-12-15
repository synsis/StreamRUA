#!/usr/bin/env python3
"""Generate publication-quality figures for the StreamRUA paper from live JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs"
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_agg(name: str) -> dict:
    p = OUT_ROOT / name / "aggregate.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    # Compute from per-task summaries if aggregate.json not written
    subs = sorted((OUT_ROOT / name).glob("*/summary.json"))
    eps = [json.loads(s.read_text(encoding="utf-8")) for s in subs]
    wins = sum(1 for e in eps if e["success"])
    ttfms = [e["ttfm_ms"] for e in eps if e.get("ttfm_ms") is not None]
    return {
        "n": len(eps),
        "wins": wins,
        "sr_pct": round(100.0 * wins / max(1, len(eps)), 1),
        "mean_ttfm_ms": round(sum(ttfms) / len(ttfms), 1) if ttfms else 0.0,
        "mean_wall_s": round(sum(e["wall_s"] for e in eps) / max(1, len(eps)), 2),
        "mean_turns": round(sum(e["turns"] for e in eps) / max(1, len(eps)), 2),
        "total_rebound": sum(e.get("commands_rebound", 0) for e in eps),
        "total_invalidated": sum(e.get("commands_invalidated", 0) for e in eps),
        "total_preemptions": sum(e.get("midstream_preemptions", 0) for e in eps),
        "episodes": eps,
    }


def make_arch_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111827"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=7.8, color="#1f2937", linespacing=1.28)

    def arrow(x1, y1, x2, y2, label="", color="#374151", rad=0.0, ls="-", lpos=(0, 0)):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=1.35, linestyle=ls,
        )
        ax.add_patch(a)
        if label:
            mx = (x1 + x2) / 2 + lpos[0]
            my = (y1 + y2) / 2 + lpos[1]
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.4, color=color,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))

    # Title banner
    ax.text(5.5, 4.24, "StreamRUA: Full-Duplex Streaming Architecture for 3D Robot-Use Agents",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a")

    # Left: Continuous Observation & Versioned 3D Scene Table
    box(0.20, 2.30, 2.35, 1.62, "1. Continuous Ring & #N Table",
        "RGB-D + Wrist + Proprio (20 Hz)\nNon-privileged SAM3 SoM (o1, o2...)\nVersioned o<id>:<inc> 3D geometry\nSymmetric bbox center + rim yaw",
        "#eff6ff", "#2563eb", "#1d4ed8")

    # Top-Mid: Full-Duplex SSE Streaming Planner
    box(3.05, 2.30, 2.45, 1.62, "2. Streaming VLM Planner",
        "DeepSeek-V4.1-Flash (SSE stream)\nAdaptive Thinking (T1 low -> off)\nLine-oriented terse Robot DSL:\nreach o3:1 pregrasp normal\\n",
        "#f0fdf4", "#16a34a", "#15803d")

    # Top-Right: Overlapped Safety + Evidence Admission
    box(6.00, 2.30, 2.45, 1.62, "3. Evidence & Safety Gate",
        "Enqueues candidate at each '\\n'\nConcurrent prelim SafetyGate\nJIT 3D Re-Bind (drift <= 3.5 cm)\nIrreversible 'open' height floor",
        "#fffbeb", "#d97706", "#b45309")

    # Far Right: Single Physical Execution Authority
    box(8.85, 2.30, 1.95, 1.62, "4. OSC_POSE Exec",
        "Unmodified 7D OSC_POSE\n0-ms slip & stall reflex\nRigid grasp-offset receipt\n1x 20 Hz or sim-paused",
        "#fdf2f8", "#db2777", "#be185d")

    # Bottom-Left: Mid-Stream Watchdog & Typed Decider
    box(1.50, 0.35, 3.60, 1.30, "Mid-Stream Watchdog & Epoch Preemption",
        "Zero-blind-window proprio slip / target_shift (>6 cm)\nImmediately revokes epoch e, calls SSE aclose(), flushes queue\nTyped Decider: needs_replan | step_done | risk (~135 ms)",
        "#fef2f2", "#dc2626", "#b91c1c")

    # Bottom-Right: Six Per-Action Robotics Clocks
    box(5.65, 0.35, 5.10, 1.30, "Six Per-Action Robotics Clocks & Execution Receipts",
        "obs -> net -> inf -> line -> disp (queue+gate+rebind) -> phys_resp -> exec -> fb\nTTFM = 176-293 ms (thinking=off)  |  9.4-12.3 s episode wall-clock\nReceipts propagate held_ref + rigid grasp_offset_xy to centered placement",
        "#f8fafc", "#475569", "#334155")

    # Main forward flow
    arrow(2.55, 3.12, 3.05, 3.12, "SoM+Table", "#2563eb", lpos=(0, 0.22))
    arrow(5.50, 3.12, 6.00, 3.12, "each '\\n'", "#16a34a", lpos=(0, 0.22))
    arrow(8.45, 3.12, 8.85, 3.12, "JIT pose", "#d97706", lpos=(0, 0.22))

    # Feedback & preemption arrows
    arrow(9.82, 2.30, 9.40, 1.65, "receipts", "#be185d", lpos=(0.35, 0.0))
    arrow(1.38, 2.30, 2.20, 1.65, "live frames\n& shifts", "#2563eb", lpos=(-0.45, 0.0))
    arrow(3.95, 1.65, 4.25, 2.30, "aclose()\npreempt", "#dc2626", ls="--", lpos=(-0.38, 0.0))
    arrow(4.80, 1.65, 6.60, 2.30, "flush epoch", "#dc2626", ls="--", lpos=(0.0, 0.14))
    arrow(7.40, 1.65, 7.25, 2.30, "grasp offset", "#475569", lpos=(0.52, 0.0))

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "arch_diagram.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "arch_diagram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_latency_and_clocks() -> None:
    probe = json.loads((OUT_ROOT / "probe_deepseek_stream.json").read_text(encoding="utf-8"))
    rt_comp = load_agg("exp5_rt1x_complete_low")
    rt_str = load_agg("exp5_rt1x_stream_off")
    sp_off = load_agg("exp3_spatial_swap_stream_off")
    sp_adp = load_agg("exp3_spatial_swap_stream_adaptive")
    sp_cmp = load_agg("exp3_spatial_swap_complete_low") if (OUT_ROOT / "exp3_spatial_swap_complete_low/aggregate.json").is_file() else load_agg("exp1_spatial_swap_complete_low")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))

    # Panel A: Multimodal SSE Line-1 vs Full-Response latency (strictly matched to probe JSON entries)
    ax = axes[0]
    mode_map = {
        "thinking_disabled": "DS-1214\nthink=off",
        "decider_low": "GLM-5.3\ndecider",
        "reasoning_high": "DS-1214\nhigh",
        "reasoning_low": "DS-1214\nlow",
    }
    by_mode = {p["mode"]: p for p in probe}
    ordered = ["thinking_disabled", "decider_low", "reasoning_high", "reasoning_low"]
    labels = [mode_map[m] for m in ordered]
    l1 = [by_mode[m]["line1_ms"] for m in ordered]
    tot = [by_mode[m]["total_ms"] for m in ordered]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, l1, w, label="Line-1 Ready (ms)", color="#2563eb")
    b2 = ax.bar(x + w / 2, tot, w, label="Full Reply (ms)", color="#93c5fd")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 35, f"{rect.get_height():.0f}", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 35, f"{rect.get_height():.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("(a) Multimodal SSE Streaming Profile")
    ax.set_ylim(0, max(tot) * 1.32)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: LIBERO-PRO Spatial-Swap Dispatch & Thinking Ablation (SR vs TTFM)
    ax = axes[1]
    arms = ["Complete\n(low)", "StreamRUA\n(off)", "StreamRUA\n(adaptive)"]
    srs = [sp_cmp["sr_pct"], sp_off["sr_pct"], sp_adp["sr_pct"]]
    ttfms = [sp_cmp["mean_ttfm_ms"], sp_off["mean_ttfm_ms"], sp_adp["mean_ttfm_ms"]]
    x = np.arange(len(arms))
    bars = ax.bar(x, srs, 0.50, color=["#94a3b8", "#3b82f6", "#16a34a"])
    for rect, sr, tt in zip(bars, srs, ttfms):
        ax.text(rect.get_x() + rect.get_width() / 2, sr + 2.5, f"{sr:.0f}%\n({tt:.0f}ms)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(b) LIBERO-PRO Spatial-Swap (N=10)")

    # Panel C: 1x Real-Time 20Hz Continuous Physics (TTFM & Wall Clock)
    ax = axes[2]
    m_labels = ["TTFM (s)", "Wall-Clock (s)"]
    comp_vals = [rt_comp["mean_ttfm_ms"] / 1000.0, rt_comp["mean_wall_s"]]
    str_vals = [rt_str["mean_ttfm_ms"] / 1000.0, rt_str["mean_wall_s"]]
    x = np.arange(len(m_labels))
    b1 = ax.bar(x - 0.18, comp_vals, 0.34, label="Complete (low) [5/5]", color="#94a3b8")
    b2 = ax.bar(x + 0.18, str_vals, 0.34, label="StreamRUA (off) [5/5]", color="#2563eb")
    for r in b1:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.25, f"{r.get_height():.2f}s", ha="center", va="bottom", fontsize=7.8)
    for r in b2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.25, f"{r.get_height():.2f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("Seconds (1x Real-Time 20Hz)")
    ax.set_ylim(0, 15.5)
    ax.set_title("(c) 1x Real-Time 20Hz Pacing (N=5)")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "six_clocks_latency.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "six_clocks_latency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_disturbance_plot() -> None:
    g4a = load_agg("exp4a_s4_global")
    e4a = load_agg("exp4a_eglfix_smallshift_evidence")
    ol4b = load_agg("exp4b_s4_largeshift_evidence")
    e4b = load_agg("exp4b_eglfix_largeshift_evidence")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))

    # Panel A: Small 2.9cm mid-flight drift (Global invalidation vs Evidence JIT re-binding)
    ax = axes[0]
    metrics = ["Invalidations\n(Total)", "JIT Re-Binds\n(Total)", "Mean Planner\nTurns"]
    gv = [g4a["total_invalidated"], g4a["total_rebound"], g4a["mean_turns"]]
    ev = [e4a["total_invalidated"], e4a["total_rebound"], e4a["mean_turns"]]
    x = np.arange(len(metrics))
    b1 = ax.bar(x - 0.18, gv, 0.34, label="Global Invalidation (80% SR)", color="#f59e0b")
    b2 = ax.bar(x + 0.18, ev, 0.34, label="StreamRUA Evidence (80% SR)", color="#2563eb")
    for r in b1:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.25, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for r in b2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.25, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Count / Turns (N=5)")
    ax.set_ylim(0, 13.5)
    ax.set_title("(a) Small Mid-Flight Drift (2.9 cm, step 4)")
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Large 8.7cm mid-flight teleport (No Preemption vs StreamRUA Epoch Preemption)
    ax = axes[1]
    labels = ["No Live\nPreemption", "StreamRUA\nEpoch Preempt"]
    srs = [ol4b["sr_pct"], e4b["sr_pct"]]
    pres = [ol4b["total_preemptions"], e4b["total_preemptions"]]
    x = np.arange(len(labels))
    bars = ax.bar(x, srs, 0.45, color=["#ef4444", "#16a34a"])
    for rect, sr, pr in zip(bars, srs, pres):
        ax.text(rect.get_x() + rect.get_width() / 2, sr + 3.0, f"{sr:.0f}% SR\n(preempt={pr}/5)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Recovery Success Rate (%)")
    ax.set_ylim(0, 82)
    ax.set_title("(b) Large Mid-Flight Shift (8.7 cm, step 4)")

    fig.tight_layout(pad=0.9)
    fig.savefig(FIG_DIR / "disturbance_recovery.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "disturbance_recovery.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_arch_diagram()
    make_latency_and_clocks()
    make_disturbance_plot()
    print("Generated all 3 paper figures in", FIG_DIR)
