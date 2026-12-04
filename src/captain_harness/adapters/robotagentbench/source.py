"""Data-source protocol between the harness and RobotAgentBench.

`RabSource` is the only seam to the benchmark. On the Linux GPU machine it is `transport.JsonlRabSource` over the
benchmark's own bridge process (one subprocess, request UUIDs, one ready state, 20 Hz control); on a laptop the same
class talks to the mock bridge, in-process or as `mock_worker`. Everything above it (input adapter, primitive layer,
safety probe, capability layer) is source-agnostic.

Rules a real source must keep (they come from the benchmark's runtime guide):
* an observation read never advances physics;
* an action chunk is validated in full before the first native write, and a failed or uncertain native write faults
  the host instead of being retried;
* every accepted row is one 20 Hz control interval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from .contract import BASE_ACCEL_STEP, BASE_EPS, BASE_FORWARD_INDEX, BASE_YAW_INDEX, JOINT_INDEX, RabActionChunk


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


def validate_chunk(chunk: RabActionChunk, limits: Mapping[str, tuple[float, float]], *, max_forward: float,
                   max_yaw_rate: float, max_rows: int, previous_base: tuple[float, float] = (0.0, 0.0),
                   max_accel_step: tuple[float, float] = BASE_ACCEL_STEP) -> str | None:
    """Return a refusal reason, or None when the chunk respects the benchmark's limits. Nothing is ever clipped.

    The checks are the bridge's own. A refused chunk executes nothing there either, but the bridge's reply names no
    reason (it never echoes scene-side details), so the harness states the reason here before anything is sent.
    """
    if len(chunk.rows) > max_rows:
        return f"chunk has {len(chunk.rows)} rows, at most {max_rows} control steps are accepted per call"
    previous_forward, previous_yaw = float(previous_base[0]), float(previous_base[1])
    for index, row in enumerate(chunk.rows):
        for name, position in JOINT_INDEX.items():
            bounds = limits.get(name)
            if bounds is None:
                continue
            low, high = bounds
            if not low <= row[position] <= high:
                return (f"row {index}: {name} target {row[position]:.4f} outside [{low:.4f}, {high:.4f}] "
                        "(limits are enforced without clipping)")
        forward, yaw_rate = row[BASE_FORWARD_INDEX], row[BASE_YAW_INDEX]
        if abs(forward) > max_forward + 2e-7:
            return f"row {index}: base forward velocity {forward:.4f} m/s outside +/-{max_forward} m/s"
        if abs(yaw_rate) > max_yaw_rate + 2e-7:
            return f"row {index}: base yaw rate {yaw_rate:.4f} rad/s outside +/-{max_yaw_rate} rad/s"
        moving_forward, turning = abs(forward) > BASE_EPS, abs(yaw_rate) > BASE_EPS
        if moving_forward and turning:
            return f"row {index}: the base drives straight or turns in place, not both"
        for label, value, before, step in (("forward velocity", forward, previous_forward, max_accel_step[0]),
                                           ("yaw rate", yaw_rate, previous_yaw, max_accel_step[1])):
            if abs(value - before) > step + 2e-7:
                return (f"row {index}: base {label} changes by {abs(value - before):.4f} in one control step, at most "
                        f"{step:.4f} (accelerate with a ramp)")
        if (moving_forward and abs(previous_yaw) > BASE_EPS) or (turning and abs(previous_forward) > BASE_EPS):
            return f"row {index}: send a zero base command before switching between straight motion and turning"
        previous_forward, previous_yaw = forward, yaw_rate
    return None
