"""Data-source protocol between the harness and RobotAgentBench.

`RabSource` is the only seam to the benchmark. On the Linux GPU machine it will be the JSONL worker transport
(RobotAgentBench `simulation.worker.run_native_worker`: one subprocess, request UUIDs, one restored ready state,
20 Hz control); on a laptop it is `MockRabSource`. Everything above it (input adapter, primitive layer, safety probe,
capability layer) is source-agnostic.

Rules a real source must keep (they come from the benchmark's runtime guide):
* an observation read never advances physics;
* an action chunk is validated in full before the first native write, and a failed or uncertain native write faults
  the host instead of being retried;
* every accepted row is one 20 Hz control interval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from .contract import ACTION_SIZE, JOINT_INDEX, RabActionChunk


class RabSourceError(RuntimeError):
    """The source refused a chunk or a native write failed. ``executed`` says whether anything reached the simulator."""

    def __init__(self, message: str, *, executed: bool = False) -> None:
        super().__init__(message)
        self.executed = bool(executed)


class RabTransportError(RabSourceError):
    """The request never reached the simulator (worker not ready, broken pipe): trying again is safe."""

    def __init__(self, message: str) -> None:
        super().__init__(message, executed=False)


@dataclass(frozen=True, slots=True)
class RabChunkOutcome:
    """What the source reports after one action chunk."""
    packet: Mapping[str, Any]            # the observation after the chunk's last executed row
    executed_rows: int                   # rows the simulator accepted; fewer than requested = the host stopped it
    feedback: Mapping[str, Any] = field(default_factory=dict)   # host-only physics feedback (see safety.py)


class RabSource(Protocol):
    """One RobotAgentBench episode."""

    @property
    def episode_id(self) -> str: ...

    def reset(self, seed: int) -> Mapping[str, Any]: ...

    def observe(self) -> Mapping[str, Any]:
        """Read the current observation without advancing physics."""

    def send_chunk(self, chunk: RabActionChunk) -> RabChunkOutcome: ...

    def close(self) -> None: ...


def solve_eef(source: Any, *, arm: str, position: Any, quaternion: Any) -> Mapping[str, float] | None:
    """Optional source extension ``solve_eef(arm, position, quaternion)``: joint targets that put that arm's end
    effector at the pose (robot_base, quaternion wxyz), or None when the pose is unreachable. Returns None as well
    when the source cannot solve poses; the caller reports that as an IK failure."""
    solver = getattr(source, "solve_eef", None)
    if not callable(solver):
        return None
    return solver(arm=arm, position=[float(v) for v in position], quaternion=[float(v) for v in quaternion])


def source_solves_eef(source: Any) -> bool:
    return callable(getattr(source, "solve_eef", None))


def validate_chunk(chunk: RabActionChunk, limits: Mapping[str, tuple[float, float]], *, joint_index: Mapping[str, int] = JOINT_INDEX,
                   max_forward: float, max_yaw_rate: float, max_rows: int) -> str | None:
    """Return a refusal reason, or None when the chunk is within the benchmark's limits (limits are never clipped)."""
    if len(chunk.rows) > max_rows:
        return f"chunk has {len(chunk.rows)} rows, at most {max_rows} control steps are accepted per call"
    for index, row in enumerate(chunk.rows):
        for name, position in joint_index.items():
            bounds = limits.get(name)
            if bounds is None:
                continue
            low, high = bounds
            if not low <= row[position] <= high:
                return f"row {index}: {name} target {row[position]:.4f} outside [{low:.4f}, {high:.4f}] (limits are enforced without clipping)"
        if abs(row[ACTION_SIZE - 2]) > max_forward:
            return f"row {index}: base forward velocity {row[ACTION_SIZE - 2]:.4f} m/s outside +/-{max_forward} m/s"
        if abs(row[ACTION_SIZE - 1]) > max_yaw_rate:
            return f"row {index}: base yaw rate {row[ACTION_SIZE - 1]:.4f} rad/s outside +/-{max_yaw_rate} rad/s"
    return None
