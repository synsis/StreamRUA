import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamrua.commands import Command, LineParser, Rejected, parse_line


def test_incremental_chunk_splitting():
    parser = LineParser()
    chunks = [
        "reach o1:",
        "1 pregrasp norm",
        "al\nreach o1:1 grasp sl",
        "ow\nclose o1:1 fi",
        "rm\nlift 0.12 slow\n",
        'done "placed bowl"',
    ]
    cmds = []
    for ch in chunks:
        cmds.extend(parser.feed(ch))
    cmds.extend(parser.flush())

    assert len(cmds) == 5
    assert all(isinstance(c, Command) for c in cmds)
    assert [c.verb for c in cmds] == ["reach", "reach", "close", "lift", "done"]
    assert cmds[0].args["ref"] == "o1:1"
    assert cmds[0].args["affordance"] == "pregrasp"
    assert cmds[3].args["dz"] == 0.12
    assert cmds[4].args["summary"] == "placed bowl"


def test_rejects_bad_lines_and_nonfinite():
    assert isinstance(parse_line("move nan 0.1 0.9"), Rejected)
    assert isinstance(parse_line("reach badref grasp slow"), Rejected)
    assert isinstance(parse_line("python_exec import os"), Rejected)
    assert parse_line("```text") is None
    assert parse_line("# comment") is None
    c = parse_line('1. query "black bowl"')
    assert isinstance(c, Command) and c.verb == "query" and c.args["phrase"] == "black bowl"
