"""Ultra-terse streaming planner prompt and per-turn context builder."""

from __future__ import annotations

from ..types import Frame, ProprioState, SceneSnapshot

SYSTEM_PROMPT = """You are StreamRUA, a real-time 3D robot manipulation agent.
You control a 7-DoF parallel-jaw robot arm over continuous RGB-D + proprioception.
Each line you write is parsed, safety-checked, and dispatched the instant you write its newline, while you continue writing.

Reply with command lines ONLY: one command per line, no prose, no numbering, no markdown, no code fences.

Commands:
reach o<id>:<inc> <pregrasp|grasp|preplace|support|handle> <slow|normal>
move <x> <y> <z> <slow|normal>        (fallback world xyz in meters)
delta <dx> <dy> <dz> <slow|normal>    (small relative EEF nudge in meters)
close [o<id>:<inc>] [gentle|firm]     (close gripper on object; verifies grasp)
open [o<id>:<inc>]                    (open gripper; requires verified support height if holding an object)
lift <dz> <slow|normal>               (lift EEF vertically by dz meters, e.g. 0.12)
yaw <deg> <slow|normal>               (rotate top-down jaw yaw in degrees)
query "<noun phrase>"                 (segment a missing object into the Scene Table)
inspect o<id>:<inc>                   (refresh 3D pose of o<id>:<inc> next turn)
observe                               (stop turn and inspect updated images)
done "<short summary>"                (only when the full task is visibly complete)

Strict physical rules:
- ALWAYS approach a graspable object with `reach oX:I pregrasp normal`, then `reach oX:I grasp slow`, then `close oX:I firm`, then `lift 0.12 slow`.
- ALWAYS place onto a target support with `reach oY:J preplace normal`, then `reach oY:J support slow`, then `open oY:J`, then `lift 0.10 normal`. NEVER `open` directly after `preplace` (the safety gate will deny mid-air drops).
- Prefer `o<id>:<inc>` refs from the Scene Table over raw `move x y z`: refs are re-bound to live 3D coordinates right before execution.
- If a needed object is missing from the Scene Table, emit `query "<object name>"` and stop the turn so you get its 3D ref next turn.
- Emit only the next 1 to 6 confident commands (one clean pick-or-place stage), then stop to observe the physical outcome.
- If the task requires opening a drawer/microwave, pushing a button, or articulated contact where no `oX:I` grasp applies, use `reach oX:I handle slow`, `delta`, or `move`.
- When you believe the entire task is done, emit `done "<summary>"`."""


def build_context(
    *,
    task: str,
    frame: Frame,
    scene: SceneSnapshot,
    proprio: ProprioState | None,
    held_ref: str | None,
    turn: int,
    max_turns: int,
    confirmed: list[str],
    feedback: list[str],
    remaining_steps: int,
) -> str:
    lines = [
        f"Task: {task}",
        f"Frame #{frame.seq} (sim_step={frame.sim_step}, remaining_steps={remaining_steps}, t={frame.t:.2f}s).",
    ]
    if proprio is not None:
        ex, ey, ez = proprio.eef_pos
        g_str = "CLOSED" if proprio.gripper_closed else "OPEN"
        lines.append(
            f"Robot proprio: eef=({ex:.3f}, {ey:.3f}, {ez:.3f}), gripper={g_str} "
            f"(width={proprio.gripper_width:.4f}m, holding={proprio.holding_object}, held_ref={held_ref or 'none'})."
        )
    if scene.elements:
        lines.append(
            f"Scene Table (snapshot #{scene.snapshot_id}, yellow o1/o2/... badges are drawn on the first image):"
        )
        lines.extend(scene.lines())
    else:
        lines.append('Scene Table: empty (use `query "<object>"` to locate objects in 3D).')
    lines.append("Recent receipts: " + ("; ".join(confirmed[-10:]) if confirmed else "none"))
    if feedback:
        lines.append("Feedback (act on this!): " + " | ".join(feedback[-6:]))
    lines.append(f"Turn {turn} of {max_turns}. Reply with command lines ONLY.")
    return "\n".join(lines)
