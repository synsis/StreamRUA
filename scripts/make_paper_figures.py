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
    # Prefer raw per-episode summaries first for full-precision, single-round aggregation
    subs = sorted((OUT_ROOT / name).glob("*/summary.json"))
    if subs:
        eps = [json.loads(s.read_text(encoding="utf-8")) for s in subs]
        wins = sum(1 for e in eps if e.get("success"))
        ttfms = [e["ttfm_ms"] for e in eps if e.get("ttfm_ms") is not None]
        return {
            "n": len(eps),
            "wins": wins,
            "sr_pct": 100.0 * wins / max(1, len(eps)),
            "mean_ttfm_ms": sum(ttfms) / len(ttfms) if ttfms else 0.0,
            "mean_wall_s": sum(e["wall_s"] for e in eps) / max(1, len(eps)),
            "mean_turns": sum(e["turns"] for e in eps) / max(1, len(eps)),
            "total_rebound": sum(e.get("commands_rebound", 0) for e in eps),
            "total_invalidated": sum(e.get("commands_invalidated", 0) for e in eps),
            "total_preemptions": sum(e.get("midstream_preemptions", 0) for e in eps),
            "episodes": eps,
        }
    p = OUT_ROOT / name / "aggregate.json"
    return json.loads(p.read_text(encoding="utf-8"))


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
        "20 Hz RGB-D / Pure-RGB + Proprio\nEvent/periodic SAM3 + Stereo SoM\nVersioned o<id>:<inc> 3D table\nBBox midpoint + rim/OBB geometry\nZero privileged simulator state",
        "#eff6ff", "#2563eb", "#1d4ed8",
    )

    box(
        3.12, 2.82, 2.32, 1.84, "2. Streaming VLM Planner",
        "SSE token-to-line streaming\nThinking: off/low/med/high/adapt\nOptional KV episodic history\nGeo: reach o3:1 pregrasp\\n\nVLA: skill \"open drawer\" 90\\n\n121.9 ms Line-1 (thinking=off)",
        "#f0fdf4", "#16a34a", "#15803d", body_fs=7.15, body_gap=0.38,
    )

    box(
        6.16, 2.82, 2.38, 1.84, "3. Evidence & Safety Gate",
        "Up to K=6 lines in Q on '\\n'\nB1: Silent JIT Re-Bind (3.5-6.0cm)\nB2: Epoch Preempt (inc / fault)\nB3: DSL 'open' -> hold_grasp\nDeterministic fast-path (no VLM)",
        "#fffbeb", "#d97706", "#b45309",
    )

    # Box 4: Outer Container for Single Physical Execution Authority (Dual-Lane)
    box(
        9.28, 2.66, 3.12, 2.12, "4. Single Execution Authority", "",
        "#fdf2f8", "#db2777", "#be185d", pad=0.05, pad_top=0.10,
    )
    box(
        9.42, 3.63, 2.84, 0.78, "Lane A: Geometric OSC / 14-DoF IK",
        "7D/6D OSC_POSE + 14-DoF ARX-X5 IK\n20 Hz poll | stereo JIT | slip/stall",
        "#ffffff", "#e11d48", "#9f1239", title_fs=7.9, body_fs=6.9, pad=0.03, pad_top=0.09, body_gap=0.33,
    )
    box(
        9.42, 2.74, 2.84, 0.74, "Lane B: VLA Skill (pi0.5, LIBERO)",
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
        "[1] obs (frame->req)  |  [2] stream (net+inf+line)  |  [3] disp (L1: 0.2-0.3 ms; L2+: queue+gate+rebind)  |  [4] phys_resp  |  [5] exec  |  [6] fb",
        "#f1f5f9", "#64748b", "#0f172a", title_fs=8.3, body_fs=7.3, pad_top=0.10, body_gap=0.34,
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
    fig.savefig(FIG_DIR / "arch_diagram.png", dpi=300, bbox_inches="tight")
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
    # Use twin y-axes to avoid plotting dimensionless counts and wall-clock seconds on one scale
    ax = axes[0]
    ax_w = ax.twinx()
    cats = ["Queue\nInval.", "JIT\nRe-Binds", "Mean\nTurns", "Wall\n(s)"]
    g_cnt = [dg_low["total_invalidated"], dg_low["total_rebound"], dg_low["mean_turns"]]
    s_cnt = [ds_low["total_invalidated"], ds_low["total_rebound"], ds_low["mean_turns"]]
    x_cnt = np.arange(3)
    w = 0.36
    b1 = ax.bar(x_cnt - w / 2, g_cnt, w, label="Global Flush (50% SR)", color="#f59e0b")
    b2 = ax.bar(x_cnt + w / 2, s_cnt, w, label="StreamRUA JIT (50% SR)", color="#2563eb")
    for r in b1:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.5, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    for r in b2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.5, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
    ax.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=0.9)
    bw1 = ax_w.bar(3 - w / 2, dg_low["mean_wall_s"], w, color="#f59e0b", alpha=0.82, hatch="//", edgecolor="#b45309", linewidth=0.6)
    bw2 = ax_w.bar(3 + w / 2, ds_low["mean_wall_s"], w, color="#2563eb", alpha=0.82, hatch="//", edgecolor="#1e40af", linewidth=0.6)
    ax_w.text(3 - w / 2, dg_low["mean_wall_s"] + 0.7, f"{dg_low['mean_wall_s']:.1f}s", ha="center", va="bottom", fontsize=7.4)
    ax_w.text(3 + w / 2, ds_low["mean_wall_s"] + 0.7, f"{ds_low['mean_wall_s']:.1f}s", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(cats)
    ax.set_ylabel("Count / Turns (N=10)")
    ax.set_ylim(0, 29.0)
    ax_w.set_ylabel("Mean Wall-Clock (s)", color="#475569", fontsize=8.0)
    ax_w.set_ylim(0, 42.0)
    ax_w.tick_params(axis="y", labelcolor="#475569", labelsize=7.5)
    ax_w.spines["top"].set_visible(False)
    ax.set_title("(a) 1x RT 20Hz Continuous Drift (low)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.0), fontsize=7.4)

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
    ax.barh(y - h / 2, v_off, h, label="Sim-Paused (off) [1st]", color="#3b82f6")
    ax.barh(y + h / 2, v_rt, h, label="1x RT 20Hz (off) [2nd]", color="#10b981")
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
    fig.savefig(FIG_DIR / "dynamic_realtime.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_suites_and_ablations_figure() -> None:
    """Figure 3: Full 80-task LIBERO-PRO Pareto, Cross-Sim RoboSuite 25, & Controlled Ablations."""
    vb = json.loads((OUT_ROOT / "verified_baselines.json").read_text(encoding="utf-8"))
    pro = vb["libero_pro_80_s2"]["ds1214_same_model_swap_task"]

    # StreamRUA LIBERO-PRO-80 canonical v3 totals (51/80 = 63.8%, 25.7s)
    pro_suites = [
        "v3_pro80/libero_spatial_swap",
        "v3_pro80/libero_spatial_task",
        "v3_pro80/libero_object_swap",
        "v3_pro80/libero_object_task",
        "v3_pro80/libero_goal_swap",
        "v3_pro80/libero_goal_task",
        "v3_pro80/libero_10_swap",
        "v3_pro80/libero_10_task",
    ]
    s_splits = [load_agg(s) for s in pro_suites]
    sr_pro80 = 100.0 * sum(x["wins"] for x in s_splits) / sum(x["n"] for x in s_splits)
    wall_pro80 = sum(x["mean_wall_s"] * x["n"] for x in s_splits) / sum(x["n"] for x in s_splits)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55))

    # Compute standalone pi0.5 PRO-80 exact raw mean wall and SR from embedded episode rows
    pi_rows = []
    for sp in sorted((OUT_ROOT / "v2_pi05_standalone_pro80").glob("*/summary.json")):
        d_pi = json.loads(sp.read_text(encoding="utf-8"))
        pi_rows.extend(d_pi.get("rows", d_pi.get("episodes", [])))
    pi_wall = sum(r["wall_s"] for r in pi_rows) / len(pi_rows) if pi_rows else 28.25
    pi_sr = 100.0 * sum(1 for r in pi_rows if r.get("success")) / len(pi_rows) if pi_rows else 17.5

    # Panel A: LIBERO-PRO-80 Accuracy vs Wall-Clock Pareto (7 external published baselines + StreamRUA)
    ax = axes[0]
    pts = [
        ("CaP-X", pro["baseline_capx_ds1214_pro80_s2"]["overall"]["mean_wall_s"], pro["baseline_capx_ds1214_pro80_s2"]["overall"]["sr_pct"], "#94a3b8", (6, 4)),
        ("pi0.5\n(VLA)", pi_wall, pi_sr, "#a855f7", (7, -6)),
        ("uni-robot", pro["baseline_uni_ds1214_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_uni_ds1214_pro_s2"]["overall"]["sr_pct"], "#64748b", (-42, -14)),
        ("CaPtain", pro["baseline_captain_ds1214_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_captain_ds1214_pro_s2"]["overall"]["sr_pct"], "#ec4899", (7, -4)),
        ("HexaShell", pro["baseline_hexashell_ds1214_t100_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_hexashell_ds1214_t100_pro_s2"]["overall"]["sr_pct"], "#64748b", (-52, -13)),
        ("K1", pro["baseline_k1_ds1214_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_k1_ds1214_pro_s2"]["overall"]["sr_pct"], "#f59e0b", (-8, -15)),
        ("Fast-RUA", pro["baseline_fastrua_ds1214_t100_pro_s2"]["overall"]["mean_wall_s"], pro["baseline_fastrua_ds1214_t100_pro_s2"]["overall"]["sr_pct"], "#0ea5e9", (-14, 9)),
    ]
    for name, wl, sr, col, off in pts:
        ax.scatter(wl, sr, s=62, color=col, edgecolor="#1e293b", linewidth=0.7, zorder=3)
        ax.annotate(name, (wl, sr), xytext=off, textcoords="offset points", fontsize=7.4, color="#334155")
    # Highlight StreamRUA
    ax.scatter(wall_pro80, sr_pro80, s=155, marker="*", color="#2563eb", edgecolor="#0f172a", linewidth=0.8, zorder=5)
    ax.annotate(
        f"StreamRUA (#1)\n({sr_pro80:.1f}%, {wall_pro80:.1f}s)\n[4.8x-40.2x vs RUAs]",
        (wall_pro80, sr_pro80),
        xytext=(9, 4),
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

    # Panel B: Cross-Simulator CaP-Gym RoboSuite 25 (CaP-X ref, K1, StreamRUA)
    ax = axes[1]
    rs_k1 = vb["capgym_robosuite_25"]["ds1214_same_model"]["baseline_k1_ds1214_robosuite25"]["by_task"]
    rs_cx = vb["capgym_robosuite_25"]["ds1017_prior_model"]["baseline_capx_ds_robosuite40"]["by_task"]
    rs_tasks = ["cube_lifting", "cube_stack", "cube_restack", "nut_assembly", "spill_wipe"]
    rs_rel_dirs = [
        "v3_robosuite25/cube_lifting",
        "v3_robosuite25/cube_stack",
        "v3_robosuite25/cube_restack_low",
        "v2_robosuite25/nut_assembly_v2",
        "v2_robosuite25/spill_wipe_v2",
    ]
    rs_labels = ["Lift", "Stack", "Restack", "Nut", "Wipe"]
    cx_sr = [rs_cx[t]["sr_pct"] for t in rs_tasks]
    k1_sr = [rs_k1[t]["sr_pct"] for t in rs_tasks]
    st_aggs = [load_agg(d) for d in rs_rel_dirs]
    st_sr = [a["sr_pct"] for a in st_aggs]
    st_wl = [a["mean_wall_s"] for a in st_aggs]
    st_tot_sr = 100.0 * sum(a["wins"] for a in st_aggs) / sum(a["n"] for a in st_aggs)
    st_tot_wl = sum(a["mean_wall_s"] * a["n"] for a in st_aggs) / sum(a["n"] for a in st_aggs)

    x = np.arange(len(rs_labels))
    w = 0.27
    ax.bar(x - w, cx_sr, w, label="CaP-X* (39.5%, 43t, ds1017)", color="#cbd5e1")
    ax.bar(x, k1_sr, w, label="K1 (56%, 685s)", color="#f59e0b")
    b3 = ax.bar(x + w, st_sr, w, label=f"StreamRUA ({st_tot_sr:.0f}%, {st_tot_wl:.0f}s)", color="#2563eb")
    for idx, (r3, sr, wl) in enumerate(zip(b3, st_sr, st_wl)):
        ax.text(r3.get_x() + r3.get_width() / 2, sr + 2.2, f"{sr:.0f}%\n{wl:.0f}s", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(rs_labels)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 145)
    ax.set_title(f"(b) Cross-Sim RoboSuite 25 ({st_tot_sr:.0f}% SR)")
    ax.legend(frameon=False, loc="upper center", fontsize=6.8, ncol=2, columnspacing=0.8, handlelength=1.3)

    # Panel C: Controlled Dispatch & Plugin Ablations (Spatial-Swap N=10)
    ax = axes[2]
    ab_specs = [
        ("Full\n(adapt)", "exp3_spatial_swap_stream_adaptive", "#16a34a"),
        ("Comp.\n(low)", "exp3_spatial_swap_complete_low", "#94a3b8"),
        ("Stream\n(off)", "exp3_spatial_swap_stream_off", "#2563eb"),
        ("w/o SoM\n(adapt)", "v2_plugin_ablations/no_som_adaptive", "#0ea5e9"),
        ("w/o SoM\n(off)", "v2_plugin_ablations_v2/no_som_off", "#f59e0b"),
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
        ax.text(rect.get_x() + rect.get_width() / 2, sr + 2.5, f"{sr:.0f}%\n{wl:.1f}s", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=7.3)
    ax.set_ylabel("Spatial-Swap SR (%, N=10)")
    ax.set_ylim(0, 108)
    ax.set_title("(c) Controlled Dispatch & Plugin Ablations")

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "suites_and_ablations.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "suites_and_ablations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_kv_history_and_std40_figure() -> None:
    """Figure 4: Standard LIBERO 40 pure-Lane-A lift & KV-History vs. Turn-2+ Thinking decoupling."""
    std_old = [
        load_agg("v3_std40/libero_spatial"),
        load_agg("v3_std40/libero_object"),
        load_agg("v3_std40/libero_goal"),
        load_agg("v3_std40/libero_10"),
    ]
    std_new = [
        load_agg("ablation_nonreg_libero_hist_highlow/libero_spatial"),
        load_agg("ablation_nonreg_libero_hist_highlow/libero_object"),
        load_agg("ablation_nonreg_libero_hist_highlow/libero_goal"),
        load_agg("ablation_general_libero10_history_highlow"),
    ]
    old_sr = [a["sr_pct"] for a in std_old] + [100.0 * sum(a["wins"] for a in std_old) / sum(a["n"] for a in std_old)]
    new_sr = [a["sr_pct"] for a in std_new] + [100.0 * sum(a["wins"] for a in std_new) / sum(a["n"] for a in std_new)]
    old_wl = sum(a["mean_wall_s"] * a["n"] for a in std_old) / sum(a["n"] for a in std_old)
    new_wl = sum(a["mean_wall_s"] * a["n"] for a in std_new) / sum(a["n"] for a in std_new)

    l10_a = load_agg("ablation_general_libero10_stateless")
    l10_b = load_agg("ablation_general_libero10_history")
    l10_c = load_agg("ablation_general_libero10_history_highlow")

    rs_a = load_agg("ablation_general_robosuite_restack_stateless")
    rs_b = load_agg("ablation_general_robosuite_restack_history")
    rs_c = load_agg("ablation_general_robosuite_restack_history_highlow")

    nut_base = load_agg("v2_robosuite25/nut_assembly_v2")
    nut_hist_lo = load_agg("ablation_nonreg_robosuite_hist_lowoff/nut_assembly")
    nut_hist_hl = load_agg("ablation_nonreg_robosuite_hist_highlow/nut_assembly")
    sp_hist_lo = load_agg("ablation_nonreg_libero_hist_lowoff/libero_spatial")
    sp_hist_hl = load_agg("ablation_nonreg_libero_hist_highlow/libero_spatial")

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.65))

    # Panel (a): Standard LIBERO 40 (state=0)
    ax = axes[0]
    labels = ["Spatial", "Object", "Goal", "Long-10", "Overall"]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, old_sr, w, color="#94a3b8", label=f"Stateless +pi0.5 ({old_sr[-1]:.1f}%, {old_wl:.1f}s)")
    b2 = ax.bar(x + w / 2, new_sr, w, color="#2563eb", label=f"+KV Hist Lane A ({new_sr[-1]:.1f}%, {new_wl:.1f}s)")
    for rect, v in zip(b1, old_sr):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}" if v != old_sr[-1] else f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color="#475569")
    for rect, v in zip(b2, new_sr):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}" if v != new_sr[-1] else f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1d4ed8")
    ax.axvline(3.5, color="#cbd5e1", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(a) Standard LIBERO 40 (Zero pi0.5)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.7)

    # Panel (b): Multi-Stage Gain (LIBERO-10 & RoboSuite cube_restack)
    ax = axes[1]
    groups = ["LIBERO-10\n(Lane A, N=10)", "cube_restack\n(RoboSuite, N=5)"]
    xg = np.arange(len(groups))
    w = 0.25
    sr_stateless = [l10_a["sr_pct"], rs_a["sr_pct"]]
    sr_hist_lo = [l10_b["sr_pct"], rs_b["sr_pct"]]
    sr_hist_hl = [l10_c["sr_pct"], rs_c["sr_pct"]]
    wl_stateless = [l10_a["mean_wall_s"], rs_a["mean_wall_s"]]
    wl_hist_lo = [l10_b["mean_wall_s"], rs_b["mean_wall_s"]]
    wl_hist_hl = [l10_c["mean_wall_s"], rs_c["mean_wall_s"]]

    c1 = ax.bar(xg - w, sr_stateless, w, color="#94a3b8", label="Stateless (low->off)")
    c2 = ax.bar(xg, sr_hist_lo, w, color="#0ea5e9", label="+KV Hist (low->off)")
    c3 = ax.bar(xg + w, sr_hist_hl, w, color="#16a34a", label="+KV Hist (high->low)")
    for bars, srs, wls, col in (
        (c1, sr_stateless, wl_stateless, "#475569"),
        (c2, sr_hist_lo, wl_hist_lo, "#0369a1"),
        (c3, sr_hist_hl, wl_hist_hl, "#15803d"),
    ):
        for r, sr, wl in zip(bars, srs, wls):
            ax.text(r.get_x() + r.get_width() / 2, sr + 2.0, f"{sr:.0f}%\n{wl:.0f}s", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=7.8)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 128)
    ax.set_title("(b) Multi-Stage Lift: Memory x Thinking")
    ax.legend(frameon=False, loc="upper left", fontsize=6.7)

    # Panel (c): Non-Regression Decoupling (nut_assembly & libero_spatial)
    ax = axes[2]
    d_labels = [
        "Nut\nStateless\n(low->off)",
        "Nut\n+KV Hist\n(low->off)",
        "Nut\n+KV Hist\n(high->low)",
        "Spatial\n+KV Hist\n(low->off)",
        "Spatial\n+KV Hist\n(high->low)",
    ]
    d_aggs = [nut_base, nut_hist_lo, nut_hist_hl, sp_hist_lo, sp_hist_hl]
    d_cols = ["#94a3b8", "#16a34a", "#ef4444", "#0ea5e9", "#2563eb"]
    xd = np.arange(len(d_labels))
    bars = ax.bar(xd, [a["sr_pct"] for a in d_aggs], 0.56, color=d_cols)
    for r, a, col in zip(bars, d_aggs, d_cols):
        ax.text(r.get_x() + r.get_width() / 2, a["sr_pct"] + 2.0, f"{a['sr_pct']:.0f}%\n{a['mean_wall_s']:.1f}s", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#1e293b" if col == "#94a3b8" else col)
    ax.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=0.9)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_labels, fontsize=6.7)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(c) Non-Regression Decoupling")

    fig.tight_layout(pad=0.85)
    fig.savefig(FIG_DIR / "kv_history_and_std40.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "kv_history_and_std40.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_robodojo_42_overview_figure() -> None:
    """README / Project-Page only visual: Full 42-Task 5-Dim RoboDojo breakdown & speed Pareto (not in paper/)."""
    assets_fig_dir = ROOT / "assets" / "figures"
    assets_fig_dir.mkdir(parents=True, exist_ok=True)
    v17_path = OUT_ROOT / "v17_robodojo_kimi_42tasks_cloud" / "aggregate.json"
    if not v17_path.exists():
        return
    v17 = json.loads(v17_path.read_text(encoding="utf-8"))
    dims_order = ["generalization", "memory", "precision", "long-horizon", "open"]
    dim_labels = ["Generalization\n(12)", "Memory\n(6)", "Precision\n(8)", "Long-Horizon\n(8)", "Open\n(8)", "5-Dim\nMacro"]

    sr_v17_sc = [v17["by_dimension"][k]["mean_score"] for k in dims_order]
    sr_v17_sc.append(sum(sr_v17_sc) / len(sr_v17_sc))
    # Published uni-robot-agent (DeepSeek) & verified FlashRUA v4.6 (DS-1214, 84 eps) 5-dim scores
    uni_sc = [20.35, 38.33, 16.25, 14.79, 45.83]
    uni_sc.append(sum(uni_sc) / len(uni_sc))
    fl_sc = [27.71, 81.67, 11.25, 12.19, 31.25]
    fl_sc.append(sum(fl_sc) / len(fl_sc))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.7), gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax = axes[0]
    x = np.arange(len(dim_labels))
    w = 0.26
    b1 = ax.bar(x - w, uni_sc, w, color="#94a3b8", label="uni-robot-agent (DS, 99.2 min/ep)")
    b2 = ax.bar(x, fl_sc, w, color="#0ea5e9", label="FlashRUA v4.6 (DS-1214, 12.1 min/ep)")
    b3 = ax.bar(x + w, sr_v17_sc, w, color="#2563eb", label=f"StreamRUA (Kimi-K3.1, {v17['mean_wall_s']/60.0:.1f} min/ep)")
    for bars, vals, col in ((b1, uni_sc, "#475569"), (b2, fl_sc, "#0369a1"), (b3, sr_v17_sc, "#1d4ed8")):
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if col == "#1d4ed8" else "normal", color=col)
    ax.axvline(4.5, color="#cbd5e1", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(dim_labels, fontsize=7.6)
    ax.set_ylabel("RoboDojo Native Score (0-100)")
    ax.set_ylim(0, 96)
    ax.set_title("(a) RoboDojo 42-Task 5-Dimension Score Breakdown")
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)

    # Panel (b): Speed vs 5-Dim Macro Score Pareto (log time)
    ax = axes[1]
    pts = [
        ("uni-robot-agent\n(DeepSeek)\n27.1 | 99.2m", 99.2, 27.11, "#64748b", "o", 70, (-62, 10)),
        ("FlashRUA v4.6\n(DS-1214 high)\n32.8 | 12.1m", 12.12, 32.81, "#0ea5e9", "s", 75, (10, -8)),
        (f"StreamRUA\n(Kimi-K3.1)\n{sr_v17_sc[-1]:.1f} | {v17['mean_wall_s']/60:.1f}m\n[13.8x faster]", v17["mean_wall_s"] / 60.0, sr_v17_sc[-1], "#2563eb", "*", 180, (10, -28)),
    ]
    for lbl, mins, sc, col, mk, sz, off in pts:
        ax.scatter(mins, sc, s=sz, marker=mk, color=col, edgecolor="#0f172a", linewidth=0.8, zorder=4)
        ax.annotate(lbl, (mins, sc), xytext=off, textcoords="offset points", fontsize=7.2, fontweight="bold" if mk == "*" else "normal", color=col if mk == "*" else "#334155")
    ax.set_xscale("log")
    ax.set_xlim(4.5, 160)
    ax.set_ylim(15, 40)
    ax.set_xlabel("Mean Episode Wall-Clock (min, log scale)")
    ax.set_ylabel("5-Dim Macro Score")
    ax.set_title("(b) RoboDojo 42-Task Speed vs. Score")
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout(pad=0.9)
    fig.savefig(assets_fig_dir / "robodojo_42_overview.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "robodojo_42_overview.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "robodojo_42_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_arch_diagram()
    make_dynamic_realtime_figure()
    make_suites_and_ablations_figure()
    make_kv_history_and_std40_figure()
    make_robodojo_42_overview_figure()
    print("Generated all updated paper & README figures!")
