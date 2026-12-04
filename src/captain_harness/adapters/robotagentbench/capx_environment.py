"""The 22 CaP-X capabilities over the benchmark's G1, and one more: `navigate`.

`CapXRoboTwinEnvironmentAdapter` already gives two arms behind one primary arm (the `arm` argument on the arm tools).
A G1 stands on a mobile base and the benchmark's household tasks are spread over a room, so this backend adds the one
capability the 22 do not have: driving the base. It is an addition of this backend, stated in the manifest and in the
docs: the released CaPtain checkpoints never saw it.

`navigate` is a trapezoidal profile in one base mode (`contract.base_profile`), executed by the scene with both arms
and the trunk held. robot_base is the robot's base_link, so it moves: the call ends by re-reading every arm's state,
and its value carries the base pose before and after, so that the model sees that earlier detections no longer refer
to what the cameras see.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping

from captain_harness.adapters.robotwin2.environment import CapXRoboTwinEnvironmentAdapter
from captain_harness.ports.capability import (
    CapabilityManifest,
    CapabilityResult,
    CapabilitySpec,
    ControlSemantic,
    FailureCategory,
    SideEffect,
)

from .contract import BASE_MAX_ABS, BASE_EPS, MAX_STEPS_PER_CALL, base_profile
from .twin import TRUNK_JOINTS

DEFAULT_STEPS = 20
NAVIGATE_EXAMPLE = "navigate(forward_m_s=0.1, yaw_rate_rad_s=0.0, steps=120)"
NAVIGATE_DESCRIPTION = (
    "Drive the mobile base while both arms hold their poses: accelerate to a forward velocity (m/s, positive is "
    "forward) or to a yaw rate (rad/s, positive turns left), cruise, and stop again, all within `steps` control "
    "steps. The base drives straight or turns in place, never both in one call, and is at rest when the call ends. "
    "Acceleration is limited, so a short call reaches a lower speed than requested: value['cruise_m_s'] or "
    "value['cruise_yaw_rate_rad_s'] is what it reached. Speed limits are enforced without clipping. This is not "
    "obstacle avoidance: inspect the images after each short move. robot_base is the robot's base_link and moves "
    "with it, so after navigate() earlier detections no longer match the cameras: observe again."
)


def navigate_spec(template: CapabilitySpec) -> CapabilitySpec:
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "forward_m_s": {"type": "number", "minimum": -BASE_MAX_ABS[0], "maximum": BASE_MAX_ABS[0],
                            "description": "cruise speed in m/s, positive forward; give this or yaw_rate_rad_s"},
            "yaw_rate_rad_s": {"type": "number", "minimum": -BASE_MAX_ABS[1], "maximum": BASE_MAX_ABS[1],
                               "description": "cruise rate in rad/s, positive turns left; give this or forward_m_s"},
            "steps": {"type": "integer", "minimum": 1, "maximum": MAX_STEPS_PER_CALL, "default": DEFAULT_STEPS,
                      "description": "control steps to take; one step is 1/20 s of simulated time"},
        },
        "required": ["forward_m_s", "yaw_rate_rad_s"],
    }
    return replace(template, name="navigate", description=NAVIGATE_DESCRIPTION, arguments_schema=schema,
                   argument_order=("forward_m_s", "yaw_rate_rad_s", "steps"), examples=(NAVIGATE_EXAMPLE,),
                   side_effect=SideEffect.ROBOT_MOTION, control_semantic=ControlSemantic.MOTION,
                   real_robot_equivalent="RobotAgentBench mobile base: 20 Hz forward velocity and yaw rate",
                   result_schema={"type": "object", "additionalProperties": True,
                                  "required": ["requested_steps", "executed_steps", "stopped_reason"]})


def _pose(state: Mapping[str, Any]) -> dict[str, float]:
    base = state["base"]
    x, y = base["position_world_m"][:2]
    return {"x": round(float(x), 4), "y": round(float(y), 4), "yaw": round(float(base["yaw_world_unwrapped_rad"]), 4)}


class CapXRobotAgentBenchEnvironmentAdapter(CapXRoboTwinEnvironmentAdapter):
    """The dual-arm CaP-X adapter of the RoboTwin backends, with `navigate` for the G1's mobile base."""

    _navigate_tool = False
    _static_force_calibration: tuple[dict[str, Any], str] | None = None
    at_finalize: Callable[[], Any] | None = None     # the episode builder's: called where the episode ends, before the
    #                                                 final flag is read (behind the benchmark's own worker the result
    #                                                 exists only once the lines are closed: worker_scene.py)

    def enable_navigate(self) -> None:
        """Add `navigate` to the manifest at the next reset (the builder calls it before the first one)."""
        self._navigate_tool = True

    def finalize(self):
        if self.at_finalize is not None:
            self.at_finalize()       # the benchmark's private result of the ended episode, kept host-side; read first,
                                     # so that the final flag below is the benchmark's on either lines
        return super().finalize()

    def set_static_force_calibration(self, record: Mapping[str, Any], source: str) -> None:
        """A wrist-force calibration measured once offline, per arm (the builder's: the builder then keeps the stack's
        own per-episode calibration off). Applied to every arm's robot at the next reset."""
        self._static_force_calibration = (dict(record), source)

    def _apply_static_force_calibration(self) -> None:
        from captain_harness.adapters.libero.contact_residual import ForceCalibration

        record, source = self._static_force_calibration
        arms = {}
        for arm, robot in self._robots.items():
            robot._force_calibration = ForceCalibration.from_json(dict(record["arms"][arm]))
            arms[arm] = robot._force_calibration.to_json()
        receipt = {"calibration": arms[self._primary], "arms": arms, "source": "static_file", "file": source,
                   "measured_on": record.get("measured_on"), "native_actions": 0}
        Path(self._observation_dir).parent.mkdir(parents=True, exist_ok=True)
        (Path(self._observation_dir).parent / "force_calibration.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8")

    def reset(self, seed: int):
        super().reset(seed)                    # builds every arm's robot; a per-episode calibration moves the arms
        self._base_command = (0.0, 0.0)        # the scene attaches to a settled base
        if self._navigate_tool:
            caps = list(self._manifest.capabilities)
            template = next(spec for spec in caps if spec.name == "move_to")
            caps.insert([spec.name for spec in caps].index("move_to") + 1, navigate_spec(template))
            self._manifest = CapabilityManifest(self._manifest.schema_version, self._manifest.provider, tuple(caps),
                                                self._manifest.usage_instructions)
        if self._static_force_calibration is not None:
            self._apply_static_force_calibration()
        # the stack's detached planning model loads the twin into fresh data: tell each arm's robot where the trunk
        # (torso lift, waist, head) was measured, so its FK and IK are the facade's. The trunk is not commanded here.
        trunk = {name: float(self._envs[self._primary]._driver.sim.state["joints"].get(name, 0.0)) for name in TRUNK_JOINTS}
        for robot in self._robots.values():
            robot._planning_fixed_joints = dict(trunk)
        # the last arm's robot was built after the primary's observation: the scene advanced under its calibration
        # motion, so every arm's facade holds the state of its own last command. Re-read all of them before the first call.
        steps = self._robots[self._primary].simulation_steps
        for arm in self._arms:
            self._resync(arm, steps)
        return self.observe()

    def execute(self, capability: str, arguments: Mapping[str, object]):
        if capability == "navigate" and self._navigate_tool:
            return self._navigate(arguments)
        return super().execute(capability, arguments)

    # ------------------------------------------------------------------ navigate
    def _navigate(self, arguments: Mapping[str, Any]) -> CapabilityResult:
        driver = self._envs[self._primary]._driver
        sim = driver.sim
        forward, yaw_rate = float(arguments["forward_m_s"]), float(arguments["yaw_rate_rad_s"])
        turning = abs(yaw_rate) > BASE_EPS
        if abs(yaw_rate if turning else forward) > sim.max_abs[1 if turning else 0] + 2e-7:
            limit = sim.max_abs[1 if turning else 0]
            return CapabilityResult.failed(
                FailureCategory.INVALID_ARGUMENT,
                f"base {'yaw rate' if turning else 'forward velocity'} {yaw_rate if turning else forward:.4f} outside "
                f"+/-{limit} (limits are enforced without clipping)")
        try:
            values, cruise = base_profile(forward, yaw_rate, int(arguments.get("steps", DEFAULT_STEPS)),
                                          before=self._base_command,
                                          accel_step=tuple(value / sim.control_frequency for value in sim.max_acceleration))
        except ValueError as exc:
            return CapabilityResult.failed(FailureCategory.INVALID_ARGUMENT, str(exc))
        before = _pose(sim.state)
        started = time.monotonic()
        try:
            executed = driver.navigate(values)
        except RuntimeError as exc:          # the scene refused or failed: its reason, never an exception to the model
            return CapabilityResult.failed(FailureCategory.BACKEND_ERROR, f"scene: {exc}")
        self._base_command = (0.0, 0.0) if executed >= len(values) else values[max(executed, 1) - 1]
        for env in self._envs.values():      # robot_base moved: every arm's measured state is new
            env.state = env._driver.read()
            env._sync(env.state)
        after = _pose(sim.state)
        moved = math.hypot(after["x"] - before["x"], after["y"] - before["y"])
        turned = math.atan2(math.sin(after["yaw"] - before["yaw"]), math.cos(after["yaw"] - before["yaw"]))
        value: dict[str, Any] = {
            "control_hz": sim.control_frequency, "requested_steps": len(values), "executed_steps": executed,
            "stopped_reason": "completed" if executed >= len(values) else "interrupted",
            "cruise_yaw_rate_rad_s" if turning else "cruise_m_s": round(cruise, 4),
            "base_before": before, "base_after": after,
            "moved_m": round(moved, 4), "turned_rad": round(turned, 4),
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        if executed < len(values):
            return CapabilityResult.failed(
                FailureCategory.CONTROLLER_REJECTED,
                f"the scene stopped the motion after {executed} of {len(values)} control steps (the episode ended)",
                executed=executed > 0, value=value)
        what = (f"base turned {turned:+.3f} rad at {cruise:.3f} rad/s" if turning
                else f"base moved {moved:.3f} m at {cruise:.3f} m/s")
        return CapabilityResult.ok(value, message=f"{what} over {len(values)} control steps, now at rest")
