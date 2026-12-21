"""Fast VLM-backed typed Decider (~100-200ms via glm-5-3-flash or deepseek thinking=off)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Sequence

from ..providers.base import Message
from ..providers.inferhub import InferHubStreamProvider
from ..types import Frame, ProprioState, SceneSnapshot
from .base import DecisionResult

_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)


def _extract_verdict(raw: str, allowed: tuple[str, ...], default: str) -> tuple[str, str]:
    text = raw.strip()
    m = _JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).strip().upper()
            r = str(obj.get("reason", "")).strip()
            if v in allowed:
                return v, r
        except Exception:
            pass
    up = text.upper()
    for tok in allowed:
        if re.search(rf"\b{tok}\b", up):
            return tok, text[:120]
    return default, f"unparsed: {text[:80]}"


class VLMDecider:
    """Bounded typed visual decider using a fast multimodal InferHub model."""

    def __init__(
        self,
        provider: InferHubStreamProvider,
        *,
        timeout_s: float = 4.0,
    ) -> None:
        self.provider = provider
        self.timeout_s = timeout_s
        self.name = f"vlm:{provider.model}"

    async def _ask(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        frame: Frame,
        allowed: tuple[str, ...],
        default: str,
        epoch: int,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        try:
            raw = await asyncio.wait_for(
                self.provider.chat_once(
                    [Message("system", system), Message("user", user)],
                    images=[frame],
                    max_tokens=64,
                    thinking_mode="off",
                ),
                timeout=self.timeout_s,
            )
            verdict, reason = _extract_verdict(raw, allowed, default)
        except Exception as exc:
            verdict, reason = default, f"{type(exc).__name__}: {str(exc)[:100]}"
        return DecisionResult(
            kind=kind,
            verdict=verdict,
            reason=reason,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            backend=self.name,
            epoch=epoch,
            frame_seq=frame.seq,
        )

    async def needs_replan(
        self,
        *,
        task: str,
        plan_lines: Sequence[str],
        frame: Frame,
        proprio: ProprioState | None,
        epoch: int,
    ) -> DecisionResult:
        sys_p = (
            'You are a fast robot watchdog. Reply with JSON ONLY: {"verdict": "KEEP"|"REPLAN", "reason": "<10 words>"}. '
            "Answer REPLAN only if the latest robot images clearly show the remaining plan is invalid "
            "(object dropped/slipped/knocked away, wrong object grasped, or collision blocking progress)."
        )
        prop = (
            f"eef={proprio.eef_pos}, gripper_w={proprio.gripper_width:.4f}, holding={proprio.holding_object}"
            if proprio
            else "unknown"
        )
        usr_p = f"Task: {task}\nRemaining plan: {'; '.join(plan_lines)}\nProprio: {prop}"
        return await self._ask(
            kind="needs_replan",
            system=sys_p,
            user=usr_p,
            frame=frame,
            allowed=("KEEP", "REPLAN", "UNKNOWN"),
            default="UNKNOWN",
            epoch=epoch,
        )

    async def step_done(
        self,
        *,
        task: str,
        summary: str,
        frame: Frame,
        scene: SceneSnapshot,
        epoch: int,
    ) -> DecisionResult:
        sys_p = (
            'You are a strict robot task completion verifier. Reply with JSON ONLY: '
            '{"verdict": "COMPLETE"|"INCOMPLETE", "reason": "<10 words>"}. '
            "Answer COMPLETE only if the target object is visibly settled in the exact goal state "
            "and the gripper is released/clear (not still holding or mid-air)."
        )
        usr_p = (
            f"Task: {task}\nClaimed summary: {summary}\n"
            f"Scene elements:\n" + ("\n".join(scene.lines()) if scene.elements else "none")
        )
        return await self._ask(
            kind="step_done",
            system=sys_p,
            user=usr_p,
            frame=frame,
            allowed=("COMPLETE", "INCOMPLETE", "UNKNOWN"),
            default="UNKNOWN",
            epoch=epoch,
        )

    async def risk(
        self,
        *,
        task: str,
        command_raw: str,
        frame: Frame,
        scene: SceneSnapshot,
        proprio: ProprioState | None,
        epoch: int,
    ) -> DecisionResult:
        sys_p = (
            'You are a robot physical safety gate. Reply with JSON ONLY: '
            '{"verdict": "PASS"|"HOLD"|"REJECT", "reason": "<10 words>"}. '
            "Answer REJECT/HOLD if releasing/opening the gripper right now would drop a held object mid-air "
            "or miss its target support; PASS if safe."
        )
        prop = (
            f"eef={proprio.eef_pos}, holding={proprio.holding_object}" if proprio else "unknown"
        )
        usr_p = f"Task: {task}\nProposed command: {command_raw}\nProprio: {prop}"
        return await self._ask(
            kind="risk",
            system=sys_p,
            user=usr_p,
            frame=frame,
            allowed=("PASS", "HOLD", "REJECT"),
            default="HOLD",
            epoch=epoch,
        )
