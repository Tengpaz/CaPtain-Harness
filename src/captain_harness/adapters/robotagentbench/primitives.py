"""Primitive mapping: RobotAgentBench's low-level control interface as harness capabilities.

RobotAgentBench's action interface is 20 Hz physical-unit rows: 20 joint targets plus two base-velocity commands,
at most 600 rows (30 s of simulated time) per tool call; its own agent tools (``move_to``, ``execute_actions``,
``move_base``, ``turn_base``, ``look``, ``wait``) are thin control functions over the same rows. CaPtain's model-visible surface is its own capability manifest (low-level primitives, one-line
receipts, failures that never raise). This module maps one onto the other:

=====================================  ==============================================================
RobotAgentBench                        harness capability
=====================================  ==============================================================
joint-target rows (22 values, 20 Hz)   ``move_joints``   named joint targets, interpolated over N control steps
joint targets from an IK solution      ``move_to``       Cartesian goal of one arm, solved by the source (IK)
base forward velocity / yaw rate       ``navigate``      accelerate, cruise, stop: one base mode per call
gripper joint targets                  ``gripper``       open / close / opening fraction of one jaw
head yaw / pitch                       ``look``          turns the head (and with it the head camera)
observation read                       ``observe``       images, navigation map, measured state (no physics step)
=====================================  ==============================================================

The benchmark's own agent tools (``model_examples/codex/tools.py``: ``move_to``, ``execute_actions``, ``move_base``,
``turn_base``, ``look``, ``wait``) sit on the same rows. The table is the only place the mapping lives: swapping the
data source does not change the capabilities. Limits are never written here: they come from the bridge's ready
contract (``source.limits``, ``source.max_abs``, ``source.max_acceleration``) unless a caller overrides them.

Every primitive runs the same three phases: **pre** (validate against the limits, interpolate from the measured
state, bind the call), **execute** (one source request), **post** (read the feedback, record the call, turn any
failure into a receipt). ``pre_hook`` / ``post_hook`` are called around each call with its record (arguments, error,
retries, executed steps, physics feedback); a hook that raises cannot break the call.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

from captain_harness.ports.capability import (
    CapabilityManifest,
    CapabilityResult,
    CapabilitySpec,
    ControlSemantic,
    FailureCategory,
    SideEffect,
)

from .contract import (
    ACTION_SIZE,
    ARM_JOINTS,
    BASE_EPS,
    BASE_FORWARD_INDEX,
    BASE_MAX_ABS,
    BASE_MAX_ACCELERATION,
    BASE_YAW_INDEX,
    BODY_JOINTS,
    CONTROL_DT_S,
    CONTROL_HZ,
    DEFAULT_JOINT_LIMITS,
    GRIPPER_JOINTS,
    GRIPPER_OPEN_RAD,
    G1_ROBOT_LIMITS,
    HEAD_JOINTS,
    JOINT_INDEX,
    JOINT_ORDER,
    JOINT_UNITS,
    MAX_STEPS_PER_CALL,
)
from .input_adapter import RabInputAdapter
from .source import (
    RabActionChunk,
    RabChunkOutcome,
    RabSource,
    RabSourceError,
    RabTransportError,
    solve_eef,
    source_solves_eef,
    validate_chunk,
)

SCHEMA_VERSION = "rab-primitives/v1"
PROVIDER = "robotagentbench-g1"
PRIMARY_ARM = "right"
HEAD_YAW, HEAD_PITCH = HEAD_JOINTS
DEFAULT_STEPS = 20            # one second of control when a call does not say how long to take
# "endpoint reached" compares the measured joints with the last commanded targets; it is a measurement, not a verdict.
JOINT_TOLERANCE_RAD = 0.05
TORSO_TOLERANCE_M = 0.01
# keys a successful physical result always carries (the broker validates them against the manifest)
MEASURED_RESULT = ("requested_steps", "executed_steps", "stopped_reason")

number = {"type": "number"}
vector3 = {"type": "array", "items": number, "minItems": 3, "maxItems": 3}
quaternion = {"type": "array", "items": number, "minItems": 4, "maxItems": 4}
# optional arguments carry their real default: the rendered signature shows it, and omitting the argument gives the
# same behaviour as passing it (jsonschema does not inject defaults; the planners read the absence)
arm_argument = {"enum": ["left", "right"], "default": PRIMARY_ARM, "description": f"the arm; default {PRIMARY_ARM}"}


def _steps_schema() -> dict[str, Any]:
    return {"type": "integer", "minimum": 1, "maximum": MAX_STEPS_PER_CALL, "default": DEFAULT_STEPS,
            "description": f"control steps to take; one step is 1/{CONTROL_HZ} s of simulated time"}


def _head_axis(joint: str) -> dict[str, Any]:
    low, high = G1_ROBOT_LIMITS[joint]
    return {"type": ["number", "null"], "minimum": low, "maximum": high, "default": None,
            "description": f"radians, {joint}; None keeps the measured position of this axis"}


def _spec(name: str, description: str, properties: Mapping[str, Any], required: tuple[str, ...],
          argument_order: tuple[str, ...], effect: SideEffect, semantic: ControlSemantic | None = None, *,
          example: str = "", result_required: tuple[str, ...] = ()) -> CapabilitySpec:
    return CapabilitySpec(
        name=name, description=description,
        arguments_schema={"type": "object", "properties": dict(properties), "required": list(required),
                          "additionalProperties": False},
        result_schema={"type": "object", "additionalProperties": True, "required": list(result_required)},
        units={"position": "meter", "rotation": "radian", "time": "second", "forward_m_s": "meter_per_second",
               "yaw_rate_rad_s": "radian_per_second", "joint_targets": "radian; idx01_body_joint1 in meter"},
        coordinate_frames={"pose": "robot_base; quaternion wxyz"},
        timeout_s=120.0, side_effect=effect, argument_order=argument_order, return_type="dict",
        examples=(example,) if example else (), control_semantic=semantic,
        real_robot_equivalent="RobotAgentBench native 20 Hz joint-target interface",
    )


def build_rab_manifest() -> CapabilityManifest:
    """The capability manifest of the RobotAgentBench backend. Its text is model-visible (see AGENTS.md rule 4)."""
    caps = (
        _spec("observe", "Capture the current head and wrist camera images, the explored navigation map and the measured "
              "robot state. Does not advance the simulation. value['images'] lists one file per view as "
              "{camera, role, path}: role is 'head', 'wrist_left', 'wrist_right' or 'map' (value['views'] says what each "
              "one shows). value['robot_state'] has the measured joints, gripper openings and base state; "
              "value['navigation'] describes the map; value['instruction'] and value['context'] repeat the task text "
              "(context_changed is True when either changed since the previous observation).",
              {}, (), (), SideEffect.SENSOR_CAPTURE, example="obs = observe(); image(obs['value']['images'][:3])",
              result_required=("observation_handle", "images", "views", "robot_state")),
        _spec("get_robot_state", "Read the measured robot state: named joint positions, gripper openings, base pose and "
              "velocities. Does not advance the simulation.", {}, (), (), SideEffect.READ_ONLY, example="state = get_robot_state()",
              result_required=("robot_state",)),
        _spec("move_joints", "Command joint targets in physical units (radians; idx01_body_joint1, the torso lift, in "
              "metres), interpolated from the measured positions over `steps` control steps. Joint names are the robot's "
              "native ones (get_robot_state() lists them); only the named joints move, the others hold their last "
              "targets. Limits are enforced without clipping: a target outside its range fails before anything is "
              "written.",
              {"targets": {"type": "object", "minProperties": 1, "additionalProperties": number,
                           "description": "joint name -> target"},
               "steps": _steps_schema()}, ("targets", "steps"), ("targets", "steps"),
              SideEffect.ROBOT_MOTION, ControlSemantic.MOTION, example=f"move_joints({{{HEAD_YAW!r}: 0.4}}, steps=10)",
              result_required=MEASURED_RESULT),
        _spec("move_to", "Move one arm's end effector to an absolute pose (position in meters, quaternion wxyz, "
              "robot_base frame), interpolated over `steps` control steps. The pose is solved to joint targets; an "
              "unreachable pose fails before anything is written.",
              {"position": vector3, "quaternion": quaternion, "arm": dict(arm_argument), "steps": _steps_schema()},
              ("position", "quaternion"), ("position", "quaternion", "arm", "steps"), SideEffect.ROBOT_MOTION,
              ControlSemantic.CARTESIAN_MOTION,
              example="move_to(position=[0.5, 0.1, 1.0], quaternion=[1, 0, 0, 0], arm='right', steps=40)",
              result_required=MEASURED_RESULT),
        _spec("navigate", "Drive the base while the joints hold their targets: accelerate to a forward velocity (m/s, "
              "positive is forward) or to a yaw rate (rad/s, positive turns left), cruise, and stop again, all within "
              "`steps` control steps. The base drives straight or turns in place, never both in one call, and is at rest "
              "when the call ends. Acceleration is limited, so a short call reaches a lower speed than requested: "
              "value['cruise_m_s'] or value['cruise_yaw_rate_rad_s'] is what it reached. Speed limits are enforced "
              "without clipping.",
              {"forward_m_s": {"type": "number", "minimum": -BASE_MAX_ABS[0], "maximum": BASE_MAX_ABS[0]},
               "yaw_rate_rad_s": {"type": "number", "minimum": -BASE_MAX_ABS[1], "maximum": BASE_MAX_ABS[1]},
               "steps": _steps_schema()}, ("forward_m_s", "yaw_rate_rad_s"), ("forward_m_s", "yaw_rate_rad_s", "steps"),
              SideEffect.ROBOT_MOTION, ControlSemantic.MOTION,
              example="navigate(forward_m_s=0.1, yaw_rate_rad_s=0.0, steps=50)", result_required=MEASURED_RESULT),
        _spec("gripper", "Command one gripper: 'open' or 'close', or an opening fraction (1 = open, 0 = closed), "
              "interpolated over `steps` control steps. The jaw holds its target afterwards. Success reports the "
              "measured opening, not whether something is held.",
              {"arm": dict(arm_argument), "opening": {"anyOf": [{"enum": ["open", "close"]}, {"type": "number", "minimum": 0, "maximum": 1}]},
               "steps": _steps_schema()}, ("arm", "opening"), ("arm", "opening", "steps"), SideEffect.ACTUATOR,
              ControlSemantic.ATTACHMENT_ATTEMPT, example="gripper(arm='right', opening='close', steps=20)",
              result_required=MEASURED_RESULT),
        _spec("look", "Turn the head to yaw and pitch targets (radians), interpolated over `steps` control steps. Give "
              "at least one; an omitted axis keeps its measured position. This changes what the head camera sees and "
              "what the navigation map reveals.",
              {"yaw_rad": _head_axis(HEAD_YAW), "pitch_rad": _head_axis(HEAD_PITCH), "steps": _steps_schema()},
              (), ("yaw_rad", "pitch_rad", "steps"), SideEffect.ROBOT_MOTION, ControlSemantic.MOTION,
              example="look(yaw_rad=0.6, pitch_rad=0.2, steps=20)", result_required=MEASURED_RESULT),
    )
    # `look` takes yaw or pitch or both (minProperties would also count `steps`)
    look = replace(caps[-1], arguments_schema={**caps[-1].arguments_schema,
                                              "anyOf": [{"required": ["yaw_rad"]}, {"required": ["pitch_rad"]}]})
    caps = (*caps[:-1], look)
    usage = (
        "Control this mobile dual-arm household robot (RobotAgentBench, AgiBot G1 embodiment) by writing Python from "
        "public images and measurements. Three cameras: head, left wrist, right wrist; plus a read-only explored "
        "navigation map (static geometry only). The base moves with navigate(); an arm with move_to() (Cartesian goal, "
        "solved to joint targets) or move_joints() (joint targets); a jaw with gripper(); the head with look(). Joint "
        "names are the robot's native ones; get_robot_state() lists them. Every physical call is a chunk of 20 Hz "
        "control steps, at most 600 steps (30 s) per call. Limits are enforced "
        "without clipping: an out-of-range target fails before anything is written, and a failed call returns a "
        "receipt, never an exception. Re-observe after each action and compare the scene with what you expected; tool "
        "success is not task success."
    )
    return CapabilityManifest(SCHEMA_VERSION, PROVIDER, caps, usage)


@dataclass(frozen=True, slots=True)
class Plan:
    """A validated request: the rows to send, or a refusal (nothing is written)."""
    rows: tuple[tuple[float, ...], ...] = ()
    commanded: tuple[str, ...] = ()                       # joints whose target the plan changes
    message: str = ""                                     # success message of the receipt
    details: Mapping[str, Any] = field(default_factory=dict)   # measured facts of the plan that the result repeats
    refusal: str | None = None
    failure: FailureCategory = FailureCategory.INVALID_ARGUMENT


@dataclass
class CallRecord:
    """Pre/post hook record of one primitive call (host side; the model sees only the receipt line)."""
    name: str
    arguments: Mapping[str, Any]
    call_index: int | None = None
    requested_steps: int = 0
    executed_steps: int = 0
    retries: int = 0
    error: str | None = None
    feedback: Mapping[str, Any] = field(default_factory=dict)
    started_s: float = 0.0
    finished_s: float | None = None


PreHook = Callable[[CallRecord], None]
PostHook = Callable[[CallRecord, CapabilityResult], None]


def _row(joint_targets: Mapping[str, float], forward: float = 0.0, yaw_rate: float = 0.0) -> tuple[float, ...]:
    row = [0.0] * ACTION_SIZE
    for name, index in JOINT_INDEX.items():
        row[index] = float(joint_targets.get(name, 0.0))
    row[BASE_FORWARD_INDEX] = float(forward)
    row[BASE_YAW_INDEX] = float(yaw_rate)
    return tuple(row)


def _finite(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


class RabPrimitiveLayer:
    """Executes the mapped primitives against one `RabSource` and records every call."""

    def __init__(self, source: RabSource, *, limits: Mapping[str, tuple[float, float]] | None = None,
                 max_steps: int | None = None, max_forward: float | None = None, max_yaw_rate: float | None = None,
                 max_retries: int = 0, pre_hook: PreHook | None = None, post_hook: PostHook | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """Limits default to the bridge's ready contract (``source.limits``, ``source.max_abs``,
        ``source.max_acceleration``, ``source.max_steps``): the composed robot states them, the harness does not guess."""
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        self.source = source
        stated = getattr(source, "limits", None)
        self.limits: dict[str, tuple[float, float]] = dict(stated if limits is None and stated else
                                                           DEFAULT_JOINT_LIMITS if limits is None else limits)
        self.max_steps = int(max_steps if max_steps is not None else getattr(source, "max_steps", MAX_STEPS_PER_CALL))
        max_abs = getattr(source, "max_abs", None) or BASE_MAX_ABS
        self.max_forward = float(max_forward if max_forward is not None else max_abs[0])
        self.max_yaw_rate = float(max_yaw_rate if max_yaw_rate is not None else max_abs[1])
        acceleration = getattr(source, "max_acceleration", None) or BASE_MAX_ACCELERATION
        self.accel_step = tuple(float(value) * CONTROL_DT_S for value in acceleration)   # per control step
        self.max_retries = int(max_retries)
        self.pre_hook = pre_hook
        self.post_hook = post_hook
        self.clock = clock
        self.manifest = build_rab_manifest()
        self.records: list[CallRecord] = []
        self.hook_errors: list[str] = []
        self.refusals = 0
        self.simulation_steps = 0                 # control rows the simulator executed (the env server logs it)
        self._measured: dict[str, float] = {}
        self._base: dict[str, Any] = {}
        self._base_command = (0.0, 0.0)        # last base command written: forward m/s, yaw rate rad/s
        self.last_packet: Mapping[str, Any] | None = None   # the observation after the last chunk (host side)
        self._held: dict[str, float] = {name: 0.0 for name in JOINT_ORDER}   # last targets written to the robot
        self._planners: dict[str, Callable[[Mapping[str, Any]], Plan]] = {
            "move_joints": self._plan_move_joints, "move_to": self._plan_move_to, "navigate": self._plan_navigate,
            "gripper": self._plan_gripper, "look": self._plan_look,
        }

    def handles(self, name: str) -> bool:
        """True for the physical capabilities this layer executes (the sensor reads are the environment's)."""
        return name in self._planners

    # ------------------------------------------------------------------ state
    def bind(self, packet: Mapping[str, Any]) -> None:
        """Start from the measured state of a packet: the robot's current targets are its measured positions, so a "
        "chunk that names few joints leaves the others where they are."""
        self._read(packet)
        missing = [name for name in JOINT_ORDER if name not in self._measured]
        if missing:
            raise ValueError(f"the observation carries no measured position for {missing}; refusing to command them")
        self._held = dict(self._measured)
        self._base_command = (0.0, 0.0)        # the bridge attaches to a settled base

    def sync_state(self, packet: Mapping[str, Any]) -> None:
        """Refresh the measured state from an observation read: no physics advanced, the targets are untouched."""
        self._read(packet)

    def _read(self, packet: Mapping[str, Any]) -> None:
        self._measured = {str(name): float(value) for name, value in (packet.get("joints") or {}).items()
                          if _finite(value) is not None}
        base = packet.get("base_state")
        self._base = dict(base) if isinstance(base, Mapping) else {}

    def robot_state(self) -> dict[str, Any]:
        """The measured robot state as the model may see it (one implementation, shared with `observe`)."""
        return RabInputAdapter.robot_state({"joints": self._measured, "base_state": self._base})

    # ------------------------------------------------------------------ hooks
    def _hook(self, hook: Callable | None, *args: Any) -> None:
        if hook is None:
            return
        try:
            hook(*args)
        except Exception as exc:  # noqa: BLE001 - a logging hook must not change the call
            self.hook_errors.append(f"{getattr(hook, '__name__', 'hook')}: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ invocation
    def invoke(self, name: str, arguments: Mapping[str, Any], *, call_index: int | None = None) -> CapabilityResult:
        planner = self._planners.get(name)
        if planner is None:
            return CapabilityResult.failed(FailureCategory.NOT_EXECUTED, f"{name!r} is not a physical capability of this backend")
        record = CallRecord(name=name, arguments=dict(arguments), call_index=call_index, started_s=self.clock())
        self._hook(self.pre_hook, record)
        try:
            plan = planner(record.arguments)
            if plan.refusal is not None:
                record.error = plan.refusal
                self.refusals += 1
                result = CapabilityResult.failed(plan.failure, plan.refusal)
            else:
                result = self._send(plan, record)
        except RabSourceError as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            if not exc.executed:
                self.refusals += 1
            result = CapabilityResult.failed(
                FailureCategory.BACKEND_ERROR if exc.executed else FailureCategory.CONTROLLER_REJECTED, str(exc),
                executed=bool(exc.executed))
        except Exception as exc:  # noqa: BLE001 - a primitive never raises into the loop
            record.error = f"{type(exc).__name__}: {exc}"
            result = CapabilityResult.failed(FailureCategory.BACKEND_ERROR, record.error)
        record.finished_s = self.clock()
        self.records.append(record)
        self._hook(self.post_hook, record, result)
        return result

    def _send(self, plan: Plan, record: CallRecord) -> CapabilityResult:
        chunk = RabActionChunk(rows=plan.rows)
        record.requested_steps = len(chunk.rows)
        # defence in depth: the planners check the limits, the chunk is checked once more as a whole before any write
        reason = validate_chunk(chunk, self.limits, max_forward=self.max_forward, max_yaw_rate=self.max_yaw_rate,
                                max_rows=self.max_steps, previous_base=self._base_command, max_accel_step=self.accel_step)
        if reason is not None:
            record.error = reason
            self.refusals += 1
            return CapabilityResult.failed(FailureCategory.CONTROLLER_REJECTED, reason)
        before = self.robot_state()
        outcome = self._send_with_retry(chunk, record)
        record.executed_steps = max(0, int(outcome.executed_rows))
        record.feedback = dict(outcome.feedback or {})
        self._after_chunk(chunk, outcome)
        self.last_packet = outcome.packet
        after = self.robot_state()
        value = self._value(chunk, plan, record, before, after, record.executed_steps)
        if record.executed_steps < record.requested_steps:
            message = f"control stopped by the host after {record.executed_steps} of {record.requested_steps} steps"
            return CapabilityResult.failed(FailureCategory.CONTROLLER_REJECTED, message,
                                           executed=record.executed_steps > 0, value=value)
        return CapabilityResult.ok(value, message=plan.message or f"{record.requested_steps} control steps executed")

    def _send_with_retry(self, chunk: RabActionChunk, record: CallRecord) -> RabChunkOutcome:
        """Only a request that never reached the simulator is retried; a failed native write is never repeated."""
        last: RabTransportError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.source.send_chunk(chunk)
            except RabTransportError as exc:
                last = exc
                record.error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.max_retries + 1:
                    record.retries += 1
        raise last  # type: ignore[misc] - reached only through the except branch, which sets `last`

    def _after_chunk(self, chunk: RabActionChunk, outcome: RabChunkOutcome) -> None:
        executed = max(0, int(outcome.executed_rows))
        if executed > 0:
            last = chunk.rows[min(executed, len(chunk.rows)) - 1]
            self._held = {name: float(last[index]) for name, index in JOINT_INDEX.items()}
            self._base_command = (float(last[BASE_FORWARD_INDEX]), float(last[BASE_YAW_INDEX]))
            self.simulation_steps += executed
        self._read(outcome.packet)

    # ------------------------------------------------------------------ measured value
    @staticmethod
    def _receipt_state(state: Mapping[str, Any], arm: str) -> dict[str, Any]:
        openings = state.get("gripper_open_fraction") or {}
        base = state.get("base") or {}
        position = base.get("position_world_m")
        row = {"gripper_open_fraction_left": openings.get("left"), "gripper_open_fraction_right": openings.get("right"),
               "gripper_open_fraction": openings.get(arm), "base_yaw": _finite(base.get("yaw_world_unwrapped_rad"))}
        if isinstance(position, (list, tuple)) and len(position) >= 2:
            row["base_x"], row["base_y"] = _finite(position[0]), _finite(position[1])
        return {key: value for key, value in row.items() if value is not None}

    def _value(self, chunk: RabActionChunk, plan: Plan, record: CallRecord, before: Mapping[str, Any],
               after: Mapping[str, Any], executed: int) -> dict[str, Any]:
        arm = record.arguments.get("arm", PRIMARY_ARM)
        value: dict[str, Any] = {
            "control_hz": CONTROL_HZ, "requested_steps": len(chunk.rows), "executed_steps": executed,
            "stopped_reason": "completed" if executed >= len(chunk.rows) else "interrupted",
            "commanded_joints": list(plan.commanded),
            "robot_before": self._receipt_state(before, arm), "robot_after": self._receipt_state(after, arm),
            **dict(plan.details),
        }
        if executed and plan.commanded:
            last = chunk.rows[min(executed, len(chunk.rows)) - 1]
            errors = {}
            for name in plan.commanded:
                measured = _finite(after.get("joints_rad", {}).get(name))
                if measured is None and name == BODY_JOINTS[0]:
                    measured = _finite(after.get("torso_lift_m"))
                if measured is not None:
                    errors[name] = (abs(measured - last[JOINT_INDEX[name]]),
                                    JOINT_TOLERANCE_RAD if JOINT_UNITS[name] == "rad" else TORSO_TOLERANCE_M)
            if errors:
                worst = max(error for error, _ in errors.values())
                value["max_joint_error"] = round(worst, 4)
                value["endpoint_reached"] = all(error <= tolerance for error, tolerance in errors.values())
        moved = _base_change(before, after)
        if moved is not None:
            value["base_displacement_m"] = moved[0]
            value["heading_change_rad"] = moved[1]
            if not plan.commanded:   # a base motion: the distance moved is the base displacement
                value["executed_distance_m"] = moved[0]
        return value

    # ------------------------------------------------------------------ planners
    def _steps(self, arguments: Mapping[str, Any]) -> int:
        return int(arguments.get("steps", DEFAULT_STEPS))

    def _outside_limits(self, targets: Mapping[str, float]) -> str | None:
        for name, value in targets.items():
            bounds = self.limits.get(name)
            if bounds is None:
                continue
            low, high = bounds
            if not low <= value <= high:
                return (f"{name} target {value:.4f} outside [{low:.4f}, {high:.4f}] {JOINT_UNITS[name]} "
                        "(limits are enforced without clipping)")
        return None

    def _interpolate(self, targets: Mapping[str, float], steps: int, message: str) -> Plan:
        start = {name: self._measured.get(name, self._held[name]) for name in targets}
        rows = []
        for index in range(1, steps + 1):
            held = dict(self._held)
            for name, target in targets.items():
                held[name] = start[name] + (target - start[name]) * index / steps
            rows.append(_row(held))
        return Plan(rows=tuple(rows), commanded=tuple(targets), message=message)

    def _plan_move_joints(self, arguments: Mapping[str, Any]) -> Plan:
        targets = arguments["targets"]
        unknown = sorted(set(targets) - set(JOINT_ORDER))
        if unknown:
            return Plan(refusal=f"unknown joint name(s) {unknown}; the joints are {', '.join(JOINT_ORDER)}")
        targets = {str(name): float(value) for name, value in targets.items()}
        refusal = self._outside_limits(targets)
        if refusal is not None:
            return Plan(refusal=refusal)
        steps = int(arguments["steps"])
        return self._interpolate(targets, steps, f"{len(targets)} joint(s) commanded over {steps} control steps")

    def _plan_move_to(self, arguments: Mapping[str, Any]) -> Plan:
        arm = arguments.get("arm", PRIMARY_ARM)
        if not source_solves_eef(self.source):
            return Plan(refusal="this source cannot solve end-effector poses; command joint targets with move_joints",
                        failure=FailureCategory.IK_FAILURE)
        solution = solve_eef(self.source, arm=arm, position=arguments["position"], quaternion=arguments["quaternion"])
        if solution is None:
            return Plan(refusal=f"pose not reachable by the {arm} arm from its current configuration",
                        failure=FailureCategory.IK_FAILURE)
        names = ARM_JOINTS[0 if arm == "left" else 1]
        missing = [name for name in names if _finite(solution.get(name)) is None]
        if missing:
            raise RabSourceError(f"the solver returned no usable target for {missing}")
        targets = {name: float(solution[name]) for name in names}
        refusal = self._outside_limits(targets)
        if refusal is not None:
            return Plan(refusal=refusal, failure=FailureCategory.IK_FAILURE)
        steps = self._steps(arguments)
        return self._interpolate(targets, steps, f"{arm} end effector to the requested pose over {steps} control steps")

    def _plan_navigate(self, arguments: Mapping[str, Any]) -> Plan:
        """A trapezoidal profile in one base mode: ramp from the last command, cruise, ramp to rest, one idle row.
        When `steps` is too short for the requested speed the peak is lowered (the receipt says which); a speed above
        the limit is refused before anything is sent. Nothing is ever clipped."""
        forward, yaw_rate = float(arguments["forward_m_s"]), float(arguments["yaw_rate_rad_s"])
        steps = self._steps(arguments)
        if abs(forward) > BASE_EPS and abs(yaw_rate) > BASE_EPS:
            return Plan(refusal="the base drives straight or turns in place, not both: give forward_m_s or yaw_rate_rad_s")
        index = 1 if abs(yaw_rate) > BASE_EPS else 0
        requested = (forward, yaw_rate)[index]
        before, other = self._base_command[index], self._base_command[1 - index]
        if abs(requested) > BASE_EPS and abs(other) > BASE_EPS:
            return Plan(refusal="stop the base before switching between straight motion and turning")
        accel = self.accel_step[index]
        sign = 1.0 if requested >= 0 else -1.0

        def profile(peak: float) -> list[float]:
            up = math.ceil(abs(peak - before) / accel - 1e-9)
            down = math.ceil(abs(peak) / accel - 1e-9)
            return ([before + math.copysign(min(accel * (i + 1), abs(peak - before)), peak - before) for i in range(up)]
                    + [peak] * (steps - up - down - 1)
                    + [peak - math.copysign(min(accel * (i + 1), abs(peak)), peak) for i in range(down)]
                    + [0.0])

        values = None
        for ramps in range(min(steps, int(abs(requested) / accel) + 1), -1, -1):
            candidate = profile(sign * min(abs(requested), accel * ramps))
            if len(candidate) == steps:
                values, peak = candidate, sign * min(abs(requested), accel * ramps)
                break
        if values is None:                   # too short even to stop from the last command: brake as far as it goes
            values = [before - math.copysign(min(accel * (i + 1), abs(before)), before) for i in range(steps)]
            peak = values[-1]
        rows = tuple(_row(self._held, *((value, 0.0) if index == 0 else (0.0, value))) for value in values)
        if index == 0:
            details = {"cruise_m_s": round(abs(peak), 4)}
            message = (f"base forward at {abs(peak):.3f} m/s (requested {forward:.3f}), accelerated and stopped over "
                       f"{steps} control steps")
        else:
            details = {"cruise_yaw_rate_rad_s": round(abs(peak), 4)}
            message = (f"base turning at {abs(peak):.3f} rad/s (requested {yaw_rate:.3f}), accelerated and stopped "
                       f"over {steps} control steps")
        return Plan(rows=rows, message=message, details=details)

    def _plan_gripper(self, arguments: Mapping[str, Any]) -> Plan:
        arm, opening = arguments["arm"], arguments["opening"]
        fraction = {"open": 1.0, "close": 0.0}[opening] if isinstance(opening, str) else float(opening)
        joint = GRIPPER_JOINTS[0 if arm == "left" else 1]
        steps = self._steps(arguments)
        described = opening if isinstance(opening, str) else f"opening {fraction:.2f}"
        return self._interpolate({joint: fraction * GRIPPER_OPEN_RAD}, steps, f"{arm} gripper to {described} over {steps} control steps")

    def _plan_look(self, arguments: Mapping[str, Any]) -> Plan:
        targets = {name: float(arguments[key]) for name, key in ((HEAD_YAW, "yaw_rad"), (HEAD_PITCH, "pitch_rad"))
                   if arguments.get(key) is not None}   # None keeps the measured position of that axis
        if not targets:  # the schema asks for one axis; the broker rejects a call that names none
            return Plan(refusal="look needs yaw_rad or pitch_rad")
        refusal = self._outside_limits(targets)
        if refusal is not None:
            return Plan(refusal=refusal)
        steps = self._steps(arguments)
        described = ", ".join(f"{name} {value:.3f} rad" for name, value in targets.items())
        return self._interpolate(targets, steps, f"head to {described} over {steps} control steps")


def _base_change(before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[float, float] | None:
    """Distance the measured base moved and how its heading changed (world frame), when both packets state them."""
    def xy_yaw(state: Mapping[str, Any]) -> tuple[float, float, float] | None:
        base = state.get("base") or {}
        position = base.get("position_world_m")
        x, y, yaw = (_finite(value) for value in (position[0], position[1], base.get("yaw_world_unwrapped_rad"))) \
            if isinstance(position, (list, tuple)) and len(position) >= 2 else (None, None, None)
        return None if None in (x, y, yaw) else (x, y, yaw)

    first, second = xy_yaw(before), xy_yaw(after)
    if first is None or second is None:
        return None
    return (round(math.hypot(second[0] - first[0], second[1] - first[1]), 4),
            round(math.atan2(math.sin(second[2] - first[2]), math.cos(second[2] - first[2])), 4))
