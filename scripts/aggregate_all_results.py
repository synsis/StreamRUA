#!/usr/bin/env python3
"""Collect exact verified metrics across all StreamRUA experiments for paper tables & figures."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def _load_agg(rel: str) -> dict[str, Any] | None:
    p = OUT / rel / "aggregate.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _summarize_episodes(eps: list[dict[str, Any]]) -> dict[str, Any]:
    wins = sum(1 for e in eps if e.get("success"))
    errs = sum(1 for e in eps if e.get("error"))
    ttfms = [e["ttfm_ms"] for e in eps if e.get("ttfm_ms") is not None]
    walls = [e["wall_s"] for e in eps if e.get("wall_s") is not None]
    turns = [e["turns"] for e in eps if e.get("turns") is not None]
    ovs = [e["override_react_ms"] for e in eps if e.get("override_react_ms") is not None]
    return {
        "n": len(eps),
        "wins": wins,
        "errors": errs,
        "sr_pct": round(100.0 * wins / len(eps), 1),
        "mean_ttfm_ms": round(sum(ttfms) / len(ttfms), 1) if ttfms else None,
        "ttfm_valid_n": len(ttfms),
        "mean_wall_s": round(sum(walls) / len(walls), 2) if walls else None,
        "wall_valid_n": len(walls),
        "mean_turns": round(sum(turns) / len(turns), 2) if turns else None,
        "turns_valid_n": len(turns),
        "total_rebound": sum(e.get("commands_rebound", 0) for e in eps),
        "total_invalidated": sum(e.get("commands_invalidated", 0) for e in eps),
        "total_safety_denials": sum(e.get("safety_denials", 0) for e in eps),
        "total_preemptions": sum(e.get("midstream_preemptions", 0) for e in eps),
        "mean_ov_ms": round(sum(ovs) / len(ovs), 1) if ovs else None,
        "episodes": eps,
    }


def _load_episodes_dir(rel: str) -> dict[str, Any] | None:
    d = OUT / rel
    if not d.exists():
        return None
    eps = []
    for sp in sorted(d.glob("*/summary.json")):
        eps.append(json.loads(sp.read_text(encoding="utf-8")))
    if eps:
        return _summarize_episodes(eps)
    agg = _load_agg(rel)
    if agg is not None and agg.get("n", 0) > 0:
        if agg.get("episodes"):
            return _summarize_episodes(agg["episodes"])
        return agg
    return None


def _fmt(name: str, rel: str, expected_n: int | None = None) -> None:
    d = _load_episodes_dir(rel)
    if d is None:
        print(f"  {name:42s}: [pending]")
        return
    eps = d.get("episodes", [])
    ovs = [e["override_react_ms"] for e in eps if e.get("override_react_ms") is not None]
    ov_s = f" ov={sum(ovs)/len(ovs):.1f}ms" if ovs else ""
    vla_n = sum(e.get("vla_skill_calls", 0) for e in eps)
    vla_s = f" vla={vla_n}" if vla_n else ""
    errs = d.get("errors", sum(1 for e in eps if e.get("error")))
    err_s = f" err={errs}" if errs else ""
    part_s = f" [partial {d['n']}/{expected_n}]" if (expected_n is not None and d["n"] < expected_n) else ""
    wall_s = f"{d['mean_wall_s']:5.2f}s" if d.get("mean_wall_s") is not None else "  None"
    turns_s = f"{d['mean_turns']:4.2f}" if d.get("mean_turns") is not None else "None"
    print(
        f"  {name:42s}: {d['wins']:2d}/{d['n']:2d} ({d['sr_pct']:5.1f}%) "
        f"ttfm={str(d['mean_ttfm_ms']):>6s}ms wall={wall_s} "
        f"turns={turns_s} reb={d['total_rebound']:2d} inv={d['total_invalidated']:2d} "
        f"sdeny={d['total_safety_denials']:2d} pre={d['total_preemptions']:2d}{ov_s}{vla_s}{err_s}{part_s}"
    )


def _fmt_dynamic_group(parent_rel: str, prefix: str, expected_n: int | None = None) -> None:
    parent = OUT / parent_rel
    if not parent.exists():
        print(f"  {prefix + '/*':42s}: [pending]")
        return
    subdirs = sorted([x for x in parent.iterdir() if x.is_dir()])
    if not subdirs:
        print(f"  {prefix + '/*':42s}: [pending]")
        return
    for sub in subdirs:
        _fmt(f"{prefix}/{sub.name}", f"{parent_rel}/{sub.name}", expected_n=expected_n)


def main() -> None:
    print("=== 1. PURE CONTROLLED DISPATCH & THINKING ABLATIONS (Spatial-Swap N=10) ===")
    _fmt("complete / off (blocking)", "v2_pure_ablations/complete_off")
    _fmt("stream_evidence / off", "exp3_spatial_swap_stream_off")
    _fmt("complete / low (blocking)", "exp3_spatial_swap_complete_low")
    _fmt("stream_evidence / low", "v2_pure_ablations/stream_low")
    _fmt("stream_evidence / adaptive", "exp3_spatial_swap_stream_adaptive")

    print("\n=== 2. 1x REAL-TIME 20Hz CONTINUOUS PHYSICS (Spatial-Swap N=5) ===")
    _fmt("complete / low (--realtime-1x)", "exp5_rt1x_complete_low")
    _fmt("stream_evidence / off (--realtime-1x)", "exp5_rt1x_stream_off")

    print("\n=== 3. PLUGIN & SAFETY ABLATIONS (Spatial-Swap N=10) ===")
    _fmt("Full StreamRUA (adaptive)", "exp3_spatial_swap_stream_adaptive")
    _fmt("w/o SoM badges (adaptive)", "v2_plugin_ablations/no_som_adaptive")
    _fmt("w/o SafetyGate floor (adaptive)", "v2_plugin_ablations/no_guard_adaptive")
    _fmt("w/o SAM3 fair move/delta (adaptive)", "v2_plugin_ablations_v2/no_sam3_fair")
    _fmt("Full StreamRUA (off)", "exp3_spatial_swap_stream_off")
    _fmt("w/o SoM badges (off)", "v2_plugin_ablations_v2/no_som_off")
    _fmt("Unhinted SafetyGate OFF (off)", "v2_plugin_ablations_v2/safety_stress_off")
    _fmt("Unhinted SafetyGate ON  (off)", "v2_plugin_ablations_v2/safety_stress_on")

    print("\n=== 4. DYNAMIC & INTERACTIVE MAIN BENCHMARK (Spatial-Swap N=10 per regime) ===")
    _fmt("RegA Drift 2.9cm: Global Flush", "v2_dynamic_main/drift_global")
    _fmt("RegA Drift 2.9cm: StreamRUA v3", "v2_dynamic_main/drift_streamrua_v3")
    _fmt("RegB Shift 8.7cm: Blocking v3", "v2_dynamic_main/shift_blocking_v3")
    _fmt("RegB Shift 8.7cm: StreamRUA v3", "v2_dynamic_main/shift_streamrua_v3")
    _fmt("RegB-5t Shift 8.7cm: OpenLoop (N=5)", "exp4b_s4_largeshift_evidence")
    _fmt("RegB-5t Shift 8.7cm: StreamRUA (N=5)", "exp4b_eglfix_largeshift_evidence")
    _fmt("RegC Override s=15: Blocking v2", "v2_dynamic_main/override_blocking_v2")
    _fmt("RegC Override s=15: StreamRUA v3", "v2_dynamic_main/override_streamrua_v3")

    print("\n=== 5. LIBERO-PRO 4-SUITE (80 TASKS, state=2, CANONICAL v3_pro80) ===")
    canon_v3 = [
        ("Spatial-Swap (512px v3*)", "v3_pro80/libero_spatial_swap"),
        ("Spatial-Task (512px v3*)", "v3_pro80/libero_spatial_task"),
        ("Object-Swap  (512px v3*)", "v3_pro80/libero_object_swap"),
        ("Object-Task  (512px v3*)", "v3_pro80/libero_object_task"),
        ("Goal-Swap    (512px v3*)", "v3_pro80/libero_goal_swap"),
        ("Goal-Task    (512px v3*)", "v3_pro80/libero_goal_task"),
        ("Long10-Swap  (512px v3*)", "v3_pro80/libero_10_swap"),
        ("Long10-Task  (512px v3*)", "v3_pro80/libero_10_task"),
    ]
    for label, rel in canon_v3:
        _fmt(f"StreamRUA {label}", rel, expected_n=10)
    c_aggs = [_load_episodes_dir(r) for _, r in canon_v3]
    if all(c_aggs):
        all_eps = [e for a in c_aggs for e in a.get("episodes", [])]
        s = _summarize_episodes(all_eps)
        print(f"  CANONICAL PRO-80 v3 (8 splits)            : {s['wins']:2d}/{s['n']:2d} ({s['sr_pct']:5.1f}%) wall={s['mean_wall_s']:5.2f}s turns={s['mean_turns']:4.2f}")

    print("\n=== 6. STANDALONE pi0.5 ON LIBERO-PRO 80 TASKS (state=2) ===")
    tot_w, tot_n = 0, 0
    for suite in (
        "libero_spatial_swap", "libero_spatial_task",
        "libero_object_swap", "libero_object_task",
        "libero_goal_swap", "libero_goal_task",
        "libero_10_swap", "libero_10_task",
    ):
        p = OUT / "v2_pi05_standalone_pro80" / suite / "summary.json"
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            tot_w += j["successes"]
            tot_n += j["n"]
            print(f"  pi0.5 {suite:36s}: {j['successes']:2d}/{j['n']:2d} ({j['sr_pct']:5.1f}%) wall={j['mean_wall_s']:5.2f}s")
    if tot_n:
        print(f"  pi0.5 OVERALL                             : {tot_w:2d}/{tot_n:2d} ({100*tot_w/tot_n:5.1f}%)")

    print("\n=== 7. STANDARD LIBERO 4-SUITE (40 TASKS, state=0, 512px v3) ===")
    std_aggs = []
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        _fmt(f"Std v3 {suite}", f"v3_std40/{suite}", expected_n=10)
        std_aggs.append(_load_episodes_dir(f"v3_std40/{suite}"))
    if all(std_aggs):
        all_eps = [e for a in std_aggs for e in a.get("episodes", [])]
        s = _summarize_episodes(all_eps)
        print(f"  CANONICAL STD-40 v3 (4 suites)            : {s['wins']:2d}/{s['n']:2d} ({s['sr_pct']:5.1f}%) wall={s['mean_wall_s']:5.2f}s turns={s['mean_turns']:4.2f}")

    print("\n=== 8. FRONTIER BACKEND (GPT-6.3-Astra) ===")
    _fmt("GPT-6.3-Astra Spatial-Swap zero-plugin", "v2_gpt63_astra/spatial_swap_zero_plugin", expected_n=10)
    _fmt("GPT-6.3-Astra Spatial-Swap zero-plug 512px", "v2_gpt63_astra/spatial_swap_zero_plugin_512px", expected_n=10)
    _fmt("GPT-6.3-Astra Spatial-Swap SAM3+SoM (PoC)", "v2_gpt63_astra/spatial_swap_with_sam3_poc", expected_n=2)
    _fmt("GPT-6.3-Astra Long10-Swap Dual-Lane", "v2_gpt63_astra/libero_10_swap_duallane", expected_n=10)

    print("\n=== 9. 1x REAL-TIME DYNAMIC REGIMES (v2_rt1x_dynamic/*) ===")
    _fmt_dynamic_group("v2_rt1x_dynamic", "rt1x_dyn", expected_n=10)

    print("\n=== 10. CAP-GYM ROBOSUITE 25 (CANONICAL 5 TASKS x 5 SEEDS, UNIFIED PHASE-2 v3) ===")
    rs_canon = [
        ("cube_lifting", "v3_robosuite25/cube_lifting"),
        ("cube_stack", "v3_robosuite25/cube_stack"),
        ("cube_restack (low)", "v3_robosuite25/cube_restack_low"),
        ("nut_assembly", "v2_robosuite25/nut_assembly_v2"),
        ("spill_wipe", "v2_robosuite25/spill_wipe_v2"),
    ]
    rs_aggs = []
    for label, rel in rs_canon:
        _fmt(f"robosuite25/{label}", rel, expected_n=5)
        rs_aggs.append(_load_episodes_dir(rel))
    if all(rs_aggs):
        all_eps = [e for a in rs_aggs for e in a.get("episodes", [])]
        s = _summarize_episodes(all_eps)
        print(f"  CANONICAL ROBOSUITE-25 (5 tasks)          : {s['wins']:2d}/{s['n']:2d} ({s['sr_pct']:5.1f}%) wall={s['mean_wall_s']:5.2f}s turns={s['mean_turns']:4.2f}")

    print("\n=== 11. OFFICIAL ROBODOJO DUAL-ARM ARX-X5 (12 EPISODES, PURE RGB) ===")
    _fmt("RoboDojo Base Mono/CuRobo (12 eps)", "v2_robodojo_12ep", expected_n=12)
    _fmt("RoboDojo Full Stereo-JIT (12 eps)", "v3_robodojo_12ep", expected_n=12)

    print("\n=== 12. CONTROLLED w/o pi0.5 VLA SKILL-LANE ABLATION (GOAL + LONG-10, N=40) ===")
    no_vla_suites = ["libero_goal_swap", "libero_goal_task", "libero_10_swap", "libero_10_task"]
    no_vla_eps = []
    for su in no_vla_suites:
        _fmt(f"w/o pi0.5/{su}", f"v3_ablation_no_pi05/{su}", expected_n=10)
        a = _load_episodes_dir(f"v3_ablation_no_pi05/{su}")
        if a:
            no_vla_eps.extend(a.get("episodes", []))
    if no_vla_eps:
        s = _summarize_episodes(no_vla_eps)
        print(f"  GOAL+LONG w/o pi0.5 (40 tasks)            : {s['wins']:2d}/{s['n']:2d} ({s['sr_pct']:5.1f}%) wall={s['mean_wall_s']:5.2f}s turns={s['mean_turns']:4.2f}")


if __name__ == "__main__":
    main()
