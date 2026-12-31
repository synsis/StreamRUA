"""Exercise multi-task aggregation without starting Isaac Sim."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("resume", [False, True])
def test_worker_failure_only_counts_cached_or_replaced_summaries(
    tmp_path, monkeypatch, resume
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    with patch.dict(os.environ), patch.object(sys, "dont_write_bytecode", True):
        import run_robodojo_eval as runner

    tasks = ["stack_bowls", "push_T"]
    argv = ["--tasks", ",".join(tasks), "--seeds", "0,1", "--output-dir", str(tmp_path)]
    if resume:
        argv.append("--resume")
    args = runner._build_parser().parse_args(argv)

    def summary(task, sid):
        return tmp_path / f"robodojo_{task}_s{sid}" / "summary.json"

    for task in tasks:
        for sid in (0, 1):
            row = {
                "task_name": task,
                "layout_id": sid,
                "eval_seed_set": args.eval_seed_set,
                "model": "old" if resume and sid == 1 else args.model,
                "dispatch_mode": args.dispatch_mode,
                "thinking_policy": args.thinking_policy,
                "max_turns": args.max_turns,
                "max_seconds": args.max_seconds,
                "status": "success",
                "success": True,
                "score": 100.0,
            }
            runner._atomic_write_json(summary(task, sid), row)

    def worker(cmd, timeout_s):
        task = cmd[cmd.index("--task") + 1]
        assert cmd[cmd.index("--seeds") + 1] == ("1" if resume else "0,1")
        if not resume:
            # Layout 0 finished again with exactly the same result before the failure.
            path = summary(task, 0)
            runner._atomic_write_json(
                path, json.loads(path.read_text(encoding="utf-8"))
            )
        return (-9, True) if task == tasks[0] else (7, False)

    monkeypatch.setattr(sys, "argv", ["run_robodojo_eval.py", *argv])
    monkeypatch.setattr(runner, "_run_worker_with_timeout", worker)
    runner.main()

    agg = json.loads((tmp_path / "aggregate.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in agg["episodes"]] == [
        "success",
        "worker_timeout",
        "success",
        "error",
    ]
    assert all(r["model"] == args.model for r in agg["episodes"])
    assert (agg["wins"], agg["n_valid"], agg["sr_pct"]) == (2, 4, 50.0)
    assert (agg["n_timeout"], agg["n_error"]) == (1, 1)
    for failed in agg["episodes"][1::2]:
        assert failed["success"] is False and failed["score"] == 0.0
    assert agg["mean_score"] == 50.0
