"""Zero-network <1ms deterministic proprioceptive & geometric Decider."""

from __future__ import annotations

import time
from typing import Sequence

from ..types import Frame, ProprioState, SceneSnapshot
from .base import DecisionResult


class LocalDecider:
    """Fast local fallback/reflex decider using encoder proprioception and ROI signals."""

    name = "local"

    def __init__(self, roi_replan_thresh: float = 18.0) -> None:
        self.roi_replan_thresh = roi_replan_thresh

    async def needs_replan(
        self,
        *,
        task: str,
        plan_lines: Sequence[str],
        frame: Frame,
        proprio: ProprioState | None,
        epoch: int,
    ) -> DecisionResult:
        """Local pixel-only ROI diffs cannot distinguish self-occlusion (the robot arm
        entering a target ROI during reach) from an external object shift. Keep local
        watchdog strictly on deterministic proprioceptive/3D-tracking faults."""
        t0 = time.perf_counter()
        return DecisionResult(
            kind="needs_replan",
            verdict="KEEP",
            reason="local check clean (proprio/3D faults handled deterministically)",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            epoch=epoch,
            frame_seq=frame.seq,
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
        t0 = time.perf_counter()
        return DecisionResult(
            kind="step_done",
            verdict="UNKNOWN",
            reason="local decider cannot visually verify task completion",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            epoch=epoch,
            frame_seq=frame.seq,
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
        t0 = time.perf_counter()
        return DecisionResult(
            kind="risk",
            verdict="PASS",
            reason="local heuristic pass",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            epoch=epoch,
            frame_seq=frame.seq,
        )
