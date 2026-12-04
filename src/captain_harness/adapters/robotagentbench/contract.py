"""RobotAgentBench wire contract: what the benchmark's control bridge sends and accepts.

Names, sizes and limits below follow the benchmark's public robot-only contract, read from its ``interfaces/`` package
(``joints.py``, ``robot_profiles.py``, ``mobile_base.py``, ``coding_contract.py``, ``observation_extras.py``) and from
the G1 robot contract its coding-agent starter ships (``robot/robot_contract.json``). Nothing here is guessed:
``tests/test_robotagentbench_adapter.py`` compares this module with the benchmark's own modules when
``ROBOTAGENTBENCH_ROOT`` points at a checkout.

What one control bridge carries:

* ``ready``: the contract (commanded joints and their limits, base limits, control rate, camera order) and the first
  observation. The limits are the ones of the composed robot, so a source must take them from there; the values below
  are the fallback for the mock.
* one observation: ``episode_id``, ``step`` (control interval index), ``time_s``, the ``instruction``, all 34 measured
  native joints (``idx01_body_joint1`` is metres, everything else radians), the measured ``base_state`` in the world
  frame, three synchronised PNG cameras (``head``, ``left`` and ``right`` wrist), optionally the public ``context``
  text and the explored-map ``navigation`` packet.
* one action row: 22 physical-unit values in ``ACTION_ORDER`` (20 joint targets + base forward velocity + base yaw
  rate), one row per 20 Hz control interval, at most 600 rows per request. The base drives straight or turns in place,
  never both, and a zero command has to precede a switch between the two.

The contract is pure data (no I/O, no simulator import) so the input adapter, the transport, the mock and the tests
share it. Nothing here interprets the fields: the input adapter decides what reaches the model, the safety probe what
stays on the host.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

CONTRACT_SCHEMA = "short_tasks.gpt.robot22.v1"
ROBOT_PROFILE = "g1_omnipicker_jointpos20_basevw_v1"
ADAPTER_ID = "g1.native34.paired_gripper.v1"
MAP_SCHEMA = "openend.native_map_only.v1"
MAP_SOURCE = "static_scene_geometry_revealed_by_measured_camera_frustum_not_RGB_SLAM"

CONTROL_HZ = 20
CONTROL_DT_S = 0.05

# AgiBot G1 native joint names, as the benchmark reports them.
BODY_JOINTS = ("idx01_body_joint1", "idx02_body_joint2")        # torso lift (metres), waist pitch
HEAD_JOINTS = ("idx11_head_joint1", "idx12_head_joint2")        # yaw, pitch
LEFT_ARM = tuple(f"idx{20 + i}_arm_l_joint{i}" for i in range(1, 8))
RIGHT_ARM = tuple(f"idx{60 + i}_arm_r_joint{i}" for i in range(1, 8))
ARM_JOINTS: tuple[tuple[str, ...], ...] = (LEFT_ARM, RIGHT_ARM)
GRIPPER_JOINTS = ("idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1")   # the commanded (outer) jaws
GRIPPER_INNER = ("idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1")
GRIPPER_FOLLOWERS: Mapping[str, str] = dict(zip(GRIPPER_INNER, GRIPPER_JOINTS))     # inner = -outer
GRIPPER_INTERNAL = tuple(
    f"idx{base + suffix:02d}_gripper_{side}_{part}_joint{joint}"
    for side, start in (("l", 30), ("r", 70))
    for part, base in (("inner", start), ("outer", start + 10))
    for suffix, joint in ((1, 1), (2, 3), (3, 4), (9, 0))
)
# the 20 commanded joints, in action-row order
JOINT_ORDER: tuple[str, ...] = (*LEFT_ARM, *RIGHT_ARM, *BODY_JOINTS, *HEAD_JOINTS, *GRIPPER_JOINTS)
JOINT_INDEX: Mapping[str, int] = {name: index for index, name in enumerate(JOINT_ORDER)}
JOINT_UNITS: Mapping[str, str] = {name: "m" if name == BODY_JOINTS[0] else "rad" for name in JOINT_ORDER}
# the 34 measured joints the benchmark reports
NATIVE_JOINTS: tuple[str, ...] = (*BODY_JOINTS, *HEAD_JOINTS, *LEFT_ARM, *RIGHT_ARM, *GRIPPER_INTERNAL)
NATIVE_UNITS: Mapping[str, str] = {name: "m" if name == BODY_JOINTS[0] else "rad" for name in NATIVE_JOINTS}
STATE_SIZE = len(NATIVE_JOINTS)

ACTION_SIZE = 22
BASE_NAMES = ("base_forward_m_s", "base_yaw_rate_rad_s")
ACTION_ORDER: tuple[str, ...] = (*JOINT_ORDER, *BASE_NAMES)
BASE_FORWARD_INDEX = len(JOINT_ORDER)             # 20
BASE_YAW_INDEX = BASE_FORWARD_INDEX + 1           # 21
# measured base state (world frame); `yaw_world_unwrapped_rad` is added by the benchmark's packer
BASE_FIELDS: Mapping[str, int] = dict(position_world_m=3, orientation_world_xyzw=4,
                                      linear_velocity_world_m_s=3, angular_velocity_world_rad_s=3)
BASE_YAW_FIELD = "yaw_world_unwrapped_rad"
BASE_MAX_ABS = (0.18, 0.25)           # m/s, rad/s
BASE_MAX_ACCELERATION = (0.12, 0.30)  # m/s^2, rad/s^2: 0.006 m/s and 0.015 rad/s may change per control interval
BASE_ACCEL_STEP = tuple(value * CONTROL_DT_S for value in BASE_MAX_ACCELERATION)
BASE_EPS = 1e-8                       # below this the benchmark reads a command as zero

CAMERAS = ("head", "left", "right")   # left / right are the wrist cameras
# the two coherent camera profiles the benchmark admits (head, left, right), pixel width x height
CAMERA_SIZE_PROFILES = (((640, 480), (640, 480), (640, 480)), ((1280, 800), (848, 480), (848, 480)))
MOCK_CAMERA_SIZE = CAMERA_SIZE_PROFILES[0][0]
MAP_CELLS_TO_PIXELS = 3               # the map renderer draws three pixels per occupancy cell

# One request may hold at most 600 control rows (30 s of simulated time at 20 Hz).
MAX_STEPS_PER_CALL = 600
MAX_REQUEST_BYTES = 1024 * 1024       # the bridge reads requests of at most 1 MB
MAX_REPLY_BYTES = 64 * 1024 * 1024    # replies carry three PNG cameras
MAX_IMAGE_CHARS = 8 * 1024 * 1024

# Normalized jaw opening 1.0 (open) is 0.7853981 native rad, 0.0 (closed) is 0.0 rad.
GRIPPER_OPEN_RAD = math.pi / 4
GRIPPER_CLOSED_RAD = 0.0

# G1 joint limits of the benchmark's public robot contract. The real bridge sends the limits of the composed robot in
# ``ready.contract.joint_limits`` and those win; these serve the mock and the model-visible argument ranges.
G1_ROBOT_LIMITS: Mapping[str, tuple[float, float]] = {
    "idx01_body_joint1": (0.0, 0.55),
    "idx02_body_joint2": (0.0, math.pi / 2),
    "idx11_head_joint1": (-math.pi / 2, math.pi / 2),
    "idx12_head_joint2": (-0.349066, 0.523599),
    "idx31_gripper_l_inner_joint1": (-GRIPPER_OPEN_RAD, 0.0),
    "idx71_gripper_r_inner_joint1": (-GRIPPER_OPEN_RAD, 0.0),
    "idx41_gripper_l_outer_joint1": (GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD),
    "idx81_gripper_r_outer_joint1": (GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD),
    **{name: (-math.pi, math.pi) for side in ARM_JOINTS for name in side},
    **{name: (-0.174533, 0.174533) for name in GRIPPER_INTERNAL if name.endswith(("_joint3", "_joint4"))},
    **{name: (-2.0, 2.0) for name in GRIPPER_INTERNAL if name.endswith("_joint0")},
}
DEFAULT_JOINT_LIMITS: Mapping[str, tuple[float, float]] = {name: G1_ROBOT_LIMITS[name] for name in JOINT_ORDER}

# Keys of the benchmark's public observation (its own filter lets exactly these through). A source never sends more;
# the input adapter still builds its public half from this list, so anything else in a packet stays on the host.
PUBLIC_OBSERVATION_KEYS = ("episode_id", "step", "time_s", "instruction", "context", "joints", "base_state",
                           "image_step", "images", "navigation")
# keys of the explored-map packet
NAVIGATION_KEYS = ("schema", "step", "map_png", "origin_m", "resolution_m", "shape", "explored_fraction", "map_source",
                   "premapped", "task_labels", "body_footprint_radius_m")

# Bridge requests and the reply shapes (see transport.py and bridge.py).
OP_READY, OP_OBSERVE, OP_EXECUTE, OP_CLOSE = "ready", "observe", "execute_actions", "close"
REJECTED_STATUS = "rejected"
REJECTION_ERROR = "Invalid arguments or stale request; no action from this request executed"


def base_specification() -> dict[str, object]:
    """The base part of the contract, as the benchmark states it."""
    return {"required": True, "fields": list(BASE_NAMES), "units": ["m/s", "rad/s"],
            "frame": "robot_forward_and_world_z", "max_abs": list(BASE_MAX_ABS),
            "max_acceleration": list(BASE_MAX_ACCELERATION), "control_dt_s": CONTROL_DT_S,
            "simultaneous_translation_rotation": False, "executor": "L1_planar_constraints_not_wheels",
            "mode_switch": "stop command before switching straight/turn",
            "joint_action_dimensions": len(JOINT_ORDER), "base_action_dimensions": len(BASE_NAMES)}


def base_profile(forward: float, yaw_rate: float, steps: int, *, before: tuple[float, float],
                 accel_step: tuple[float, float] = BASE_ACCEL_STEP) -> tuple[list[tuple[float, float]], float]:
    """Rows of (forward m/s, yaw rate rad/s), one per control step: accelerate from the last command, cruise, brake
    to rest, one idle row. One base mode per profile. When `steps` is too short for the requested speed the peak is
    lowered and returned with the rows; it is never clipped silently.

    Raises ValueError for what no profile can honour: both modes at once, or a mode switch while the base still moves.
    Speed limits are not checked here (the caller states them before anything is sent)."""
    if abs(forward) > BASE_EPS and abs(yaw_rate) > BASE_EPS:
        raise ValueError("the base drives straight or turns in place, not both: give forward_m_s or yaw_rate_rad_s")
    index = 1 if abs(yaw_rate) > BASE_EPS else 0
    requested = (forward, yaw_rate)[index]
    start, other = float(before[index]), float(before[1 - index])
    if abs(requested) > BASE_EPS and abs(other) > BASE_EPS:
        raise ValueError("stop the base before switching between straight motion and turning")
    accel = float(accel_step[index])
    sign = 1.0 if requested >= 0 else -1.0

    def profile(peak: float) -> list[float]:
        up = math.ceil(abs(peak - start) / accel - 1e-9)
        down = math.ceil(abs(peak) / accel - 1e-9)
        return ([start + math.copysign(min(accel * (i + 1), abs(peak - start)), peak - start) for i in range(up)]
                + [peak] * (steps - up - down - 1)
                + [peak - math.copysign(min(accel * (i + 1), abs(peak)), peak) for i in range(down)]
                + [0.0])

    values, peak = None, 0.0
    for ramps in range(min(steps, int(abs(requested) / accel) + 1), -1, -1):
        candidate = profile(sign * min(abs(requested), accel * ramps))
        if len(candidate) == steps:
            values, peak = candidate, sign * min(abs(requested), accel * ramps)
            break
    if values is None:                     # too short even to stop from the last command: brake as far as it goes
        values = [start - math.copysign(min(accel * (i + 1), abs(start)), start) for i in range(steps)]
        peak = values[-1]
    return [(value, 0.0) if index == 0 else (0.0, value) for value in values], abs(peak)


@dataclass(frozen=True, slots=True)
class RabActionChunk:
    """One action chunk: rows of 22 values each (20 joint targets + two base-velocity commands), one per 20 Hz step."""

    rows: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not self.rows:
            raise ValueError("an action chunk needs at least one row")
        for row in self.rows:
            if len(row) != ACTION_SIZE:
                raise ValueError(f"action row has {len(row)} values, expected {ACTION_SIZE}")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in row):
                raise ValueError("action rows hold finite numbers only")
        object.__setattr__(self, "rows", tuple(tuple(float(value) for value in row) for row in self.rows))
