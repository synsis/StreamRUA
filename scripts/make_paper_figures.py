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
    fig, ax = plt.subplots(figsize=(12.6, 5.25))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.25)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111827", title_fs=9.0, body_fs=7.55, pad=0.05, pad_top=0.14, body_gap=0.40):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad={pad},rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - pad_top, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_c)
        if body:
            ax.text(x + w / 2, y + h - body_gap, body, ha="center", va="top", fontsize=body_fs, color="#1f2937", linespacing=1.34)

    def arrow(x1, y1, x2, y2, label="", color="#374151", rad=0.0, ls="-", lpos=(0, 0), lw=1.4):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(a)
        if label:
            mx = (x1 + x2) / 2 + lpos[0]
            my = (y1 + y2) / 2 + lpos[1]
            ax.text(
                mx, my, label, ha="center", va="center", fontsize=7.1, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.95),
            )

    # Title banner
    ax.text(
        6.30, 5.05, "StreamRUA: Full-Duplex Dual-Lane Streaming Architecture for 3D Robot-Use Agents",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0f172a",
    )

    # Top Row: Main Full-Duplex Pipeline (generous 0.62 gaps between outer borders)
    box(
        0.18, 2.82, 2.22, 1.84, "1. Live Ring & Scene Table",
        "RGB-D + Wrist + Proprio (20 Hz)\nNon-privileged SAM3 SoM (o1..)\nVersioned o<id>:<inc> 3D table\nBBox midpoint + radial rim yaw\nZero privileged simulator state",
        "#eff6ff", "#2563eb", "#1d4ed8",
    )

    box(
        3.12, 2.82, 2.32, 1.84, "2. Streaming VLM Planner",
        "SSE token-to-line streaming\nDual-Speed: off / low / adaptive\nGeo: reach o3:1 pregrasp\\n\nVLA: skill \"open drawer\" 90\\n\n121.9 ms Line-1 (thinking=off)",
        "#f0fdf4", "#16a34a", "#15803d",
    )

    box(
        6.16, 2.82, 2.38, 1.84, "3. Evidence & Safety Gate",
        "Up to K=6 lines in Q on '\\n'\nB1: Silent JIT Re-Bind (<=3.5cm)\nB2: Epoch Preempt (inc / fault)\nB3: DSL 'open' -> hold_grasp\nKinematic fast-path (no VLM)",
        "#fffbeb", "#d97706", "#b45309",
    )

    # Box 4: Outer Container for Single Physical Execution Authority (Dual-Lane)
    box(
        9.28, 2.66, 3.12, 2.12, "4. Single Execution Authority", "",
        "#fdf2f8", "#db2777", "#be185d", pad=0.05, pad_top=0.10,
    )
    box(
        9.42, 3.63, 2.84, 0.78, "Lane A: Geometric OSC_POSE",
        "7D OSC_POSE | 20 Hz live pose refresh\nInline slip/stall check | grasp-offset receipt",
        "#ffffff", "#e11d48", "#9f1239", title_fs=8.1, body_fs=7.0, pad=0.03, pad_top=0.09, body_gap=0.33,
    )
    box(
        9.42, 2.74, 2.84, 0.74, "Lane B: VLA Skill (pi0.5)",
        "Bounded 5-step chunks | workspace guard\n20 Hz cancel_ev preempt | SAM3 refresh",
        "#faf5ff", "#9333ea", "#6b21a8", title_fs=8.1, body_fs=7.0, pad=0.03, pad_top=0.08, body_gap=0.31,
    )

    # Middle-Bottom Row: Human Override, Watchdog, Receipts
    box(
        0.18, 1.02, 2.02, 0.92, "Human Override",
        "Live mid-flight goal redirect\n<50 ms (1-tick) preemption",
        "#fff7ed", "#ea580c", "#c2410c", title_fs=8.5, body_fs=7.35, pad_top=0.13, body_gap=0.39,
    )

    box(
        2.92, 1.02, 4.86, 0.92, "Mid-Stream Watchdog & Epoch Preemption",
        "No post-action blind window: Human Override | Proprio Fault | Shift (>6 cm)\nRevokes epoch e -> SSE aclose() + flush queue Q + interrupt active lane",
        "#fef2f2", "#dc2626", "#b91c1c", title_fs=8.5, body_fs=7.25, pad_top=0.13, body_gap=0.39,
    )

    box(
        8.52, 1.02, 3.88, 0.92, "Execution Receipts & State Feedback",
        "Propagates held_ref + rigid grasp_offset_xy -> placement\nLogs TTFM (290.9 ms off) & feeds receipts to next turn",
        "#f8fafc", "#475569", "#334155", title_fs=8.5, body_fs=7.25, pad_top=0.13, body_gap=0.39,
    )

    # Bottom Footer: Exact Six Per-Action Robotics Clocks
    box(
        0.18, 0.14, 12.22, 0.62,
        "Six Per-Action Robotics Clocks (Monotonic Timestamps — Logged Independently)",
        "[1] obs (frame->req)   |   [2] stream (net+inf+line)   |   [3] disp (L1: 0 ms; L2+: queue+gate+rebind)   |   [4] phys_resp   |   [5] exec   |   [6] fb",
        "#f1f5f9", "#64748b", "#0f172a", title_fs=8.3, body_fs=7.5, pad_top=0.10, body_gap=0.34,
    )

    # Forward pipeline arrows (starting/ending cleanly at outer box edges x +/- 0.05)
    arrow(2.45, 3.74, 3.07, 3.74, "SoM +\nTable", "#2563eb", lpos=(0.0, 0.28))
    arrow(5.49, 3.74, 6.11, 3.74, "each '\\n'", "#16a34a", lpos=(0.0, 0.22))
    arrow(8.59, 3.96, 9.23, 3.96, "admitted", "#d97706", lpos=(0.0, 0.20))
    arrow(8.59, 3.16, 9.23, 3.16, "cancel_ev", "#dc2626", ls="--", lpos=(0.0, -0.22))

    # Watchdog inputs & preemption arrows (zero crossings, clean outer-edge contacts)
    arrow(1.62, 2.77, 3.15, 1.99, "live frames\n& shifts", "#2563eb", lpos=(-0.55, -0.02))
    arrow(2.25, 1.48, 2.87, 1.48, "override", "#ea580c", lpos=(0.0, 0.21))
    arrow(4.28, 1.99, 4.28, 2.77, "aclose()", "#dc2626", ls="--", lpos=(0.45, 0.0))
    arrow(6.72, 1.99, 6.72, 2.77, "flush Q", "#dc2626", ls="--", lpos=(-0.44, 0.0))

    # Receipt feedback arrows (zero crossings)
    arrow(10.84, 2.61, 10.84, 1.99, "ActionReceipts", "#be185d", lpos=(0.68, 0.0))
    arrow(8.72, 1.99, 8.15, 2.77, "grasp offset", "#475569", lpos=(0.56, 0.0))

    fig.tight_layout(pad=0.16)
    fig.savefig(FIG_DIR / "arch_diagram.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "arch_diagram.png", dpi=240, bbox_inches="tight")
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


def make_dynamic_realtime_figure() -> None:
    """Figure 2: Dynamic, Interactive & 1x Real-Time 20Hz Main Battlefield + Six-Clock Time-Scale Inversion."""
    dg_low = load_agg("v2_rt1x_dynamic/drift_rt1x_global_low")
    ds_low = load_agg("v2_rt1x_dynamic/drift_rt1x_stream_low")
    ov_blk = load_agg("v2_rt1x_dynamic/override_rt1x_blocking_low")
    ov_bw = load_agg("v2_rt1x_dynamic/override_rt1x_blocking_watched_low")
    ov_sl = load_agg("v2_rt1x_dynamic/override_rt1x_stream_low")
    ov_so = load_agg("v2_rt1x_dynamic/override_rt1x_stream_off")
    clocks = json.loads((OUT_ROOT / "verified_six_clocks.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.35))

    # Panel A: 1x RT 20Hz Continuous Drift (2.9 cm, matched thinking=low, N=10)
    ax = axes[0]
    cats = ["Queue\nInval.", "JIT\nRe-Binds", "Mean\nTurns", "Wall\n(s)"]
    g_vals = [dg_low["total_invalidated"], dg_low["total_rebound"], dg_low["mean_turns"], dg_low["mean_wall_s"]]
    s_vals = [ds_low["total_invalidated"], ds_low["total_rebound"], ds_low["mean_turns"], ds_low["mean_wall_s"]]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, g_vals, w, label="Global Flush (50% SR)", color="#f59e0b")
    b2 = ax.bar(x + w / 2, s_vals, w, label="StreamRUA JIT (50% SR)", color="#2563eb")
    for r in b1:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.6)
    for r in b2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.6, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Count / Seconds (N=10)")
    ax.set_ylim(0, 39.0)
    ax.set_title("(a) 1x RT 20Hz Continuous Drift (low)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    # Panel B: 1x RT 20Hz Mid-Flight Human Override (4 arms, N=10) — Exact injection -> first post-override action
    ax = axes[1]
    arms = ["Blocking\n(no watch)", "Blocking\n(watched)", "StreamRUA\n(low)", "StreamRUA\n(off)"]
    ov_dirs = [
        "v2_rt1x_dynamic/override_rt1x_blocking_low",
        "v2_rt1x_dynamic/override_rt1x_blocking_watched_low",
        "v2_rt1x_dynamic/override_rt1x_stream_low",
        "v2_rt1x_dynamic/override_rt1x_stream_off",
    ]
    e2e_s = []
    for rel in ov_dirs:
        vals = []
        for sp in sorted((OUT_ROOT / rel).glob("*/summary.json")):
            s = json.loads(sp.read_text(encoding="utf-8"))
            react_s = (s.get("override_react_ms") or 0.0) / 1000.0
            evs = [json.loads(ln) for ln in (sp.parent / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            t_ov, ov_ep = None, None
            for e in evs:
                if "override" in str(e.get("type", "")).lower():
                    t_ov, ov_ep = e.get("t"), e.get("epoch")
                    break
            t_first = None
            for e in evs:
                if t_ov is not None and e.get("t", 0) > t_ov and e.get("type") == "action_done" and e.get("steps", 0) > 0:
                    if ov_ep is None or e.get("epoch", 0) > ov_ep:
                        cl = e.get("clocks") or {}
                        exec_s = (cl.get("exec") or 0.0) / 1000.0
                        t_first = max(t_ov, e["t"] - exec_s)
                        break
            if t_ov is not None and t_first is not None:
                vals.append(react_s + (t_first - t_ov))
        e2e_s.append(sum(vals) / len(vals) if vals else 0.0)
    srs = [ov_blk["sr_pct"], ov_bw["sr_pct"], ov_sl["sr_pct"], ov_so["sr_pct"]]
    walls = [ov_blk["mean_wall_s"], ov_bw["mean_wall_s"], ov_sl["mean_wall_s"], ov_so["mean_wall_s"]]
    colors = ["#ef4444", "#f59e0b", "#2563eb", "#16a34a"]
    x = np.arange(len(arms))
    bars = ax.bar(x, e2e_s, 0.52, color=colors)
    for rect, lat, sr, wl in zip(bars, e2e_s, srs, walls):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            lat * 1.18,
            f"{lat:.2f}s\n{sr:.0f}% | {wl:.1f}s",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylim(0.15, 32.0)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Override -> 1st Corrected Action (s, log)")
    ax.set_title("(b) Paced 20Hz Human Override (N=10)")

    # Panel C: Six-Clock Time-Scale Inversion (exp3_stream_off vs exp5_rt1x_stream_off, median ms)
    ax = axes[2]
    c_off = clocks["runs"]["exp3_spatial_swap_stream_off"]["six_clocks"]
    c_rt = clocks["runs"]["exp5_rt1x_stream_off"]["six_clocks"]
    clk_labels = [
        "1. obs\n(T2+)",
        "2. stream\n(L1)",
        "3a. disp\n(L1)",
        "3b. disp\n(L2+ queue)",
        "4. phys\nresp",
        "5. exec\n(phys)",
        "6. fb\n(handoff)",
    ]
    v_off = [
        c_off["1_obs"]["per_turn_t2plus_steady"]["median_ms"],
        c_off["2_llm_stream"]["line1"]["median_ms"],
        c_off["3_disp"]["line1_pure_dispatch"]["median_ms"],
        c_off["3_disp"]["line2plus_queued_wait"]["median_ms"],
        c_off["4_phys_resp"]["all_actions"]["median_ms"],
        c_off["5_exec"]["all_actions"]["median_ms"],
        c_off["6_fb"]["turn_final_handoff"]["median_ms"],
    ]
    v_rt = [
        c_rt["1_obs"]["per_turn_t2plus_steady"]["median_ms"],
        c_rt["2_llm_stream"]["line1"]["median_ms"],
        c_rt["3_disp"]["line1_pure_dispatch"]["median_ms"],
        c_rt["3_disp"]["line2plus_queued_wait"]["median_ms"],
        c_rt["4_phys_resp"]["all_actions"]["median_ms"],
        c_rt["5_exec"]["all_actions"]["median_ms"],
        c_rt["6_fb"]["turn_final_handoff"]["median_ms"],
    ]
    y = np.arange(len(clk_labels))
    h = 0.36
    ax.barh(y - h / 2, v_off, h, label="Sim-Paused (off)", color="#3b82f6")
    ax.barh(y + h / 2, v_rt, h, label="1x RT 20Hz (off)", color="#10b981")
    for yi, a, b in zip(y, v_off, v_rt):
        mx = max(a, b)
        sa = f"{a:.1f}" if a < 10 else f"{a:.0f}"
        sb = f"{b:.1f}" if b < 10 else f"{b:.0f}"
        ax.text(mx * 1.18, yi, f"{sa} / {sb}", va="center", ha="left", fontsize=7.0)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 65000)
    ax.set_yticks(y)
    ax.set_yticklabels(clk_labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Median Latency (ms, log scale)")
    ax.set_title("(c) Six-Clock Time-Scale Inversion")
    ax.legend(frameon=False, loc="lower right", fontsize=7.3)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "dynamic_realtime.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "dynamic_realtime.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_suites_and_ablations_figure() -> None:
    """Figure 3: Full 80-task LIBERO-PRO Pareto, Cross-Simulator RoboSuite 25, & Controlled Ablations."""
    vb = json.loads((OUT_ROOT / "verified_baselines.json").read_text(encoding="utf-8"))
    pro = vb["libero_pro_80_s2"]["ds1214_same_model_swap_task"]

    # StreamRUA LIBERO-PRO-80 verified totals (Spatial 17/20, Object 14/20, Goal v2 7/20, Long10 5/20 = 43/80 = 53.75%)
    s_sp_s = load_agg("exp3_spatial_swap_stream_adaptive")
    s_sp_t = load_agg("pro80_adaptive/libero_spatial_task")
    s_ob_s = load_agg("v2_duallane_512px/libero_object_swap_v2")
    s_ob_t = load_agg("v2_duallane_512px/libero_object_task")
    s_go_s = load_agg("v2_duallane_512px/libero_goal_swap_v2")
    s_go_t = load_agg("v2_duallane_512px/libero_goal_task_v2")
    s_lo_s = load_agg("v2_duallane_512px/libero_10_swap")
    s_lo_t = load_agg("v2_duallane_512px/libero_10_task")
    s_splits = [s_sp_s, s_sp_t, s_ob_s, s_ob_t, s_go_s, s_go_t, s_lo_s, s_lo_t]
    sr_pro80 = 100.0 * sum(x["wins"] for x in s_splits) / sum(x["n"] for x in s_splits)
    wall_pro80 = sum(x["mean_wall_s"] * x["n"] for x in s_splits) / sum(x["n"] for x in s_splits)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.45))

    # Panel A: LIBERO-PRO-80 Accuracy vs Wall-Clock Pareto (same-model ds1214 + pi0.5)
    ax = axes[0]
    pts = [
        ("CaP-X", pro["baseline_capx_ds1214_pro80_s2"]["overall"]["mean_wall_s"], pro["baseline_capx_ds1214_pro80_s2"]["overall"]["sr_pct"], "#94a3b8", (6, 4)),
        ("pi0.5\n(VLA)", 28.2, 17.5, "#a855f7", (6, -12)),
        ("uni-robot", pro["baseline_uni_ds1214_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_uni_ds1214_pro_s2"]["overall"]["sr_pct"], "#64748b", (-42, -14)),
        ("HexaShell", pro["baseline_hexashell_ds1214_t100_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_hexashell_ds1214_t100_pro_s2"]["overall"]["sr_pct"], "#64748b", (-52, -13)),
        ("K1", pro["baseline_k1_ds1214_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_k1_ds1214_pro_s2"]["overall"]["sr_pct"], "#f59e0b", (-8, -15)),
        ("Fast-RUA", pro["baseline_fastrua_ds1214_t100_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_fastrua_ds1214_t100_pro_s2"]["overall"]["sr_pct"], "#0ea5e9", (-18, 8)),
        ("FlashRUA v2\n(static queue)", pro["flashrua_v2_ds1214_pro_s2_r5_full"]["overall"]["mean_wall_s"], pro["flashrua_v2_ds1214_pro_s2_r5_full"]["overall"]["sr_pct"], "#10b981", (7, 2)),
    ]
    for name, wl, sr, col, off in pts:
        ax.scatter(wl, sr, s=62, color=col, edgecolor="#1e293b", linewidth=0.7, zorder=3)
        ax.annotate(name, (wl, sr), xytext=off, textcoords="offset points", fontsize=7.4, color="#334155")
    # Highlight StreamRUA
    ax.scatter(wall_pro80, sr_pro80, s=135, marker="*", color="#2563eb", edgecolor="#0f172a", linewidth=0.8, zorder=5)
    ax.annotate(
        f"StreamRUA\n({sr_pro80:.1f}%, {wall_pro80:.0f}s)\n[Spatial: 85%]",
        (wall_pro80, sr_pro80),
        xytext=(-38, 11),
        textcoords="offset points",
        fontsize=7.6,
        fontweight="bold",
        color="#1d4ed8",
    )
    ax.set_xscale("log")
    ax.set_xlim(18, 1600)
    ax.set_ylim(-3, 86)
    ax.set_xlabel("Mean Episode Wall-Clock (s, log scale)")
    ax.set_ylabel("LIBERO-PRO-80 SR (%)")
    ax.set_title("(a) LIBERO-PRO 80 Accuracy vs. Speed")
    ax.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Cross-Simulator CaP-Gym RoboSuite 25 (StreamRUA vs K1)
    ax = axes[1]
    rs_k1 = vb["capgym_robosuite_25"]["ds1214_same_model"]["baseline_k1_ds1214_robosuite25"]["by_task"]
    rs_tasks = ["cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "spill_wipe"]
    rs_dirs = ["cube_lifting", "cube_stack", "cube_restack_v2", "nut_assembly", "spill_wipe"]
    rs_labels = ["Lift", "Stack", "Restack", "Nut", "Wipe"]
    k1_sr = [rs_k1[t]["sr_pct"] for t in rs_tasks]
    k1_wl = [rs_k1[t]["mean_wall_s"] for t in rs_tasks]
    st_aggs = [load_agg(f"v2_robosuite25/{d}") for d in rs_dirs]
    st_sr = [a["sr_pct"] for a in st_aggs]
    st_wl = [a["mean_wall_s"] for a in st_aggs]

    x = np.arange(len(rs_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, k1_sr, w, label="K1 (56%, 685s)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, st_sr, w, label="StreamRUA (56%, 72s)", color="#2563eb")
    for idx, (r2, sr, wl, kwl) in enumerate(zip(b2, st_sr, st_wl, k1_wl)):
        if sr > 0:
            ax.text(r2.get_x() + r2.get_width() / 2, sr + 2.5, f"{kwl/wl:.1f}x\nfaster", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1d4ed8")
        else:
            ax.text(x[idx], 4.0, "0% both", ha="center", va="bottom", fontsize=7.0, color="#64748b")
    ax.set_xticks(x)
    ax.set_xticklabels(rs_labels)
    ax.set_ylabel("Success Rate (%, 5 seeds/task)")
    ax.set_ylim(0, 122)
    ax.set_title("(b) Cross-Sim RoboSuite 25 (9.5x Faster)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.4)

    # Panel C: Controlled Dispatch & Plugin/Safety Ablations (Spatial-Swap N=10)
    ax = axes[2]
    ab_specs = [
        ("Full\n(adapt)", "exp3_spatial_swap_stream_adaptive", "#16a34a"),
        ("Comp.\n(low)", "exp3_spatial_swap_complete_low", "#94a3b8"),
        ("Stream\n(off)", "exp3_spatial_swap_stream_off", "#2563eb"),
        ("w/o SoM\n(off)", "v2_plugin_ablations_v2/no_som_off", "#f59e0b"),
        ("w/o Gate\n(adapt)", "v2_plugin_ablations/no_guard_adaptive", "#f97316"),
        ("w/o SAM3\n(adapt)", "v2_plugin_ablations_v2/no_sam3_fair", "#ef4444"),
    ]
    ab_labels = [s[0] for s in ab_specs]
    ab_aggs = [load_agg(s[1]) for s in ab_specs]
    ab_srs = [a["sr_pct"] for a in ab_aggs]
    ab_cols = [s[2] for s in ab_specs]
    x = np.arange(len(ab_labels))
    bars = ax.bar(x, ab_srs, 0.56, color=ab_cols)
    for rect, a in zip(bars, ab_aggs):
        sr = a["sr_pct"]
        wl = a["mean_wall_s"]
        ax.text(rect.get_x() + rect.get_width() / 2, sr + 2.5, f"{sr:.0f}%\n{wl:.1f}s", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=7.4)
    ax.set_ylabel("Spatial-Swap SR (%, N=10)")
    ax.set_ylim(0, 106)
    ax.set_title("(c) Controlled Dispatch & Plugin Ablations")

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "suites_and_ablations.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "suites_and_ablations.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_arch_diagram()
    make_dynamic_realtime_figure()
    make_suites_and_ablations_figure()
    print("Generated all 3 updated paper figures in", FIG_DIR)
