"""Incremental line-oriented streaming Robot DSL parser.

Parses terse, typed single-line robot commands directly out of SSE chunks:
    reach o<id>:<inc> <pregrasp|grasp|preplace|support|handle> [slow|normal]
    move <x> <y> <z> [slow|normal]
    delta <dx> <dy> <dz> [slow|normal]
    close [o<id>:<inc>] [gentle|firm]
    open [o<id>:<inc>]
    lift <dz> [slow|normal]
    yaw <deg> [slow|normal]
    press o<id>:<inc> [count]
    inspect o<id>:<inc>
    query "<noun phrase>"
    observe
    done ["summary"]
"""

from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass, field
from typing import Any

REF_RE = re.compile(r"^o(\d+):(\d+)$")
AFFORDANCES = frozenset({"pregrasp", "grasp", "preplace", "support", "handle"})
PROFILES = frozenset({"slow", "normal"})
GRIP_PROFILES = frozenset({"gentle", "firm"})

MUTATING_VERBS = frozenset({"reach", "move", "delta", "close", "open", "lift", "yaw", "press", "skill"})
IRREVERSIBLE_VERBS = frozenset({"open"})
READONLY_VERBS = frozenset({"inspect", "query", "observe", "done"})
ALL_VERBS = MUTATING_VERBS | READONLY_VERBS


@dataclass(frozen=True)
class Command:
    verb: str
    args: dict[str, Any]
    raw: str
    index: int = 0

    @property
    def canonical(self) -> str:
        return " ".join(self.raw.strip().split())

    @property
    def mutating(self) -> bool:
        return self.verb in MUTATING_VERBS


@dataclass(frozen=True)
class Rejected:
    raw: str
    reason: str


def _parse_float(tok: str, name: str) -> float:
    try:
        val = float(tok)
    except ValueError as exc:
        raise ValueError(f"invalid float for {name}: {tok!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite {name}: {tok!r}")
    return val


def _parse_ref(tok: str) -> tuple[str, int, int]:
    m = REF_RE.match(tok)
    if not m:
        raise ValueError(f"invalid object ref {tok!r} (expected o<id>:<inc>)")
    return tok, int(m.group(1)), int(m.group(2))


def parse_line(raw_line: str, index: int = 0) -> Command | Rejected | None:
    """Parse one complete DSL line. Returns None for empty/comment/fence lines."""
    s = raw_line.strip()
    if not s:
        return None
    if s.startswith("#") or s.startswith("```") or s.startswith("//"):
        return None
    # Strip leading numbering like "1. " or "- " if a model slips
    s_clean = re.sub(r"^(?:\d+[.)]\s+|-\s+)", "", s)
    if len(s_clean) > 240:
        return Rejected(raw_line.strip(), "line too long (>240 chars)")

    try:
        tokens = shlex.split(s_clean)
    except ValueError as exc:
        return Rejected(s_clean, f"malformed quotes: {exc}")
    if not tokens:
        return None

    verb = tokens[0].lower()
    rest = tokens[1:]
    if verb not in ALL_VERBS:
        return Rejected(s_clean, f"unknown verb {verb!r}")

    try:
        if verb == "reach":
            if len(rest) not in (2, 3):
                return Rejected(s_clean, "reach requires: reach o<id>:<inc> <affordance> [slow|normal]")
            ref, oid, inc = _parse_ref(rest[0])
            aff = rest[1].lower()
            if aff not in AFFORDANCES:
                return Rejected(s_clean, f"invalid affordance {aff!r}")
            prof = rest[2].lower() if len(rest) == 3 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command(
                "reach",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "affordance": aff, "profile": prof},
                s_clean,
                index,
            )

        if verb in ("move", "delta"):
            if len(rest) not in (3, 4):
                return Rejected(s_clean, f"{verb} requires: {verb} <x> <y> <z> [slow|normal]")
            x = _parse_float(rest[0], "x")
            y = _parse_float(rest[1], "y")
            z = _parse_float(rest[2], "z")
            prof = rest[3].lower() if len(rest) == 4 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command(verb, {"x": x, "y": y, "z": z, "profile": prof}, s_clean, index)

        if verb == "close":
            ref, oid, inc = None, None, None
            prof = "firm"
            for tok in rest:
                low = tok.lower()
                if low in GRIP_PROFILES:
                    prof = low
                elif REF_RE.match(tok):
                    ref, oid, inc = _parse_ref(tok)
                else:
                    return Rejected(s_clean, f"unexpected close arg {tok!r}")
            return Command(
                "close",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "grip_profile": prof},
                s_clean,
                index,
            )

        if verb == "open":
            if len(rest) > 1:
                return Rejected(s_clean, "open takes at most one optional target ref: open [o<id>:<inc>]")
            ref, oid, inc = (None, None, None)
            if len(rest) == 1:
                ref, oid, inc = _parse_ref(rest[0])
            return Command("open", {"ref": ref, "obj_id": oid, "incarnation": inc}, s_clean, index)

        if verb == "lift":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "lift requires: lift <dz_meters> [slow|normal]")
            dz = _parse_float(rest[0], "dz")
            prof = rest[1].lower() if len(rest) == 2 else "slow"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command("lift", {"dz": dz, "profile": prof}, s_clean, index)

        if verb == "yaw":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "yaw requires: yaw <deg> [slow|normal]")
            deg = _parse_float(rest[0], "deg")
            prof = rest[1].lower() if len(rest) == 2 else "normal"
            if prof not in PROFILES:
                return Rejected(s_clean, f"invalid profile {prof!r}")
            return Command("yaw", {"deg": deg, "profile": prof}, s_clean, index)

        if verb == "press":
            if len(rest) not in (1, 2):
                return Rejected(s_clean, "press requires: press o<id>:<inc> [count]")
            ref, oid, inc = _parse_ref(rest[0])
            count = 1
            if len(rest) == 2:
                if not re.match(r"^\d+$", rest[1]):
                    return Rejected(s_clean, f"invalid press count {rest[1]!r}")
                count = int(rest[1])
                if count < 1 or count > 9:
                    return Rejected(s_clean, f"press count {count} outside [1, 9]")
            return Command(
                "press",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "count": count},
                s_clean,
                index,
            )

        if verb == "skill":
            if not rest:
                return Rejected(s_clean, 'skill requires: skill [o<id>:<inc>] "<subgoal>" [steps]')
            idx = 0
            ref, oid, inc = None, None, None
            if REF_RE.match(rest[0]):
                ref, oid, inc = _parse_ref(rest[0])
                idx = 1
            rem = rest[idx:]
            if not rem:
                return Rejected(s_clean, "skill missing subgoal")
            max_steps = 60
            if len(rem) >= 2 and re.match(r"^\d+$", rem[-1]):
                max_steps = int(rem[-1])
                rem = rem[:-1]
            subgoal = " ".join(rem).strip()
            if not subgoal or len(subgoal) > 160:
                return Rejected(s_clean, "skill subgoal empty or too long")
            if max_steps < 10 or max_steps > 180:
                return Rejected(s_clean, f"skill steps {max_steps} outside [10, 180]")
            return Command(
                "skill",
                {"ref": ref, "obj_id": oid, "incarnation": inc, "subgoal": subgoal, "max_steps": max_steps},
                s_clean,
                index,
            )

        if verb == "inspect":
            if len(rest) != 1:
                return Rejected(s_clean, "inspect requires: inspect o<id>:<inc>")
            ref, oid, inc = _parse_ref(rest[0])
            return Command("inspect", {"ref": ref, "obj_id": oid, "incarnation": inc}, s_clean, index)

        if verb == "query":
            if not rest:
                return Rejected(s_clean, 'query requires: query "<noun phrase>"')
            phrase = " ".join(rest).strip()
            if not phrase or len(phrase) > 80:
                return Rejected(s_clean, "query phrase empty or too long")
            return Command("query", {"phrase": phrase}, s_clean, index)

        if verb == "observe":
            if rest:
                return Rejected(s_clean, "observe takes no arguments")
            return Command("observe", {}, s_clean, index)

        if verb == "done":
            summary = " ".join(rest).strip() if rest else "done"
            return Command("done", {"summary": summary}, s_clean, index)
    except ValueError as exc:
        return Rejected(s_clean, str(exc))

    return Rejected(s_clean, "unhandled command")


class LineParser:
    """Stateful incremental newline splitter for SSE text streams."""

    def __init__(self) -> None:
        self.buffer: str = ""
        self.count: int = 0
        self.prose: list[str] = []

    def feed(self, chunk: str) -> list[Command | Rejected]:
        self.buffer += chunk
        out: list[Command | Rejected] = []
        while "\n" in self.buffer:
            raw, self.buffer = self.buffer.split("\n", 1)
            item = self._parse_one(raw)
            if item is not None:
                out.append(item)
        return out

    def flush(self) -> list[Command | Rejected]:
        if not self.buffer.strip():
            self.buffer = ""
            return []
        raw, self.buffer = self.buffer, ""
        item = self._parse_one(raw)
        return [item] if item is not None else []

    def _parse_one(self, raw: str) -> Command | Rejected | None:
        parsed = parse_line(raw, index=self.count + 1)
        if isinstance(parsed, Command):
            self.count += 1
            return parsed
        if isinstance(parsed, Rejected):
            self.prose.append(parsed.raw)
            return parsed
        return None
