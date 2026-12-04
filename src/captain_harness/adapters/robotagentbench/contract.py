"""RobotAgentBench wire contract: what the benchmark's JSONL worker sends and accepts.

Field names follow the benchmark's runtime guide (RobotAgentBench `docs/RUNTIME.md`): one observation carries the
original instruction, the public household context, three synchronized camera images, the measured native joint
state, the measured base state and the explored navigation map. Each accepted action row is one 20 Hz control
interval. The numbers below (state and action sizes, the body / head / gripper ranges, the base velocity limits,
the 600-step cap per tool call) are the ones the benchmark states for its AgiBot G1 embodiment.

Two things are placeholders until the native worker is wired on the GPU machine, and are marked as such where they
are used: the joint names (the benchmark reports its own native names) and the arm joint ranges (not stated in the
benchmark's public description, so the adapter does not pre-check them).

The contract is pure data (no I/O, no simulator import) so the input adapter, the mock source and the tests share it.
Nothing here interprets the fields: the input adapter decides what reaches the model, the safety probe what stays on
the host.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

OBSERVATION_SCHEMA = "rab-observation/v1"
NAVIGATION_PACKET = "openend.native_map_only.v1"
CONTROL_HZ = 20
# AgiBot G1: 14 arm joints + torso lift + waist pitch + head yaw + head pitch + two continuous grippers.
# PLACEHOLDER names: canonical names of this adapter, in action-row order. The benchmark reports its own native
# names; map them onto these when the real worker is connected.
ARM_JOINTS: tuple[tuple[str, ...], ...] = (
    ("left_arm_joint1", "left_arm_joint2", "left_arm_joint3", "left_arm_joint4",
     "left_arm_joint5", "left_arm_joint6", "left_arm_joint7"),
    ("right_arm_joint1", "right_arm_joint2", "right_arm_joint3", "right_arm_joint4",
     "right_arm_joint5", "right_arm_joint6", "right_arm_joint7"),
)
BODY_JOINTS = ("torso_lift_joint", "waist_pitch_joint", "head_yaw_joint", "head_pitch_joint")
GRIPPER_JOINTS = ("left_gripper_joint", "right_gripper_joint")
JOINT_ORDER: tuple[str, ...] = (*ARM_JOINTS[0], *ARM_JOINTS[1], *BODY_JOINTS, *GRIPPER_JOINTS)
JOINT_INDEX: Mapping[str, int] = {name: index for index, name in enumerate(JOINT_ORDER)}
ACTION_SIZE = 22            # 20 joint targets + base forward velocity + base yaw rate
BASE_FORWARD_INDEX = 20
BASE_YAW_INDEX = 21
STATE_SIZE = 23             # 20 joints + base x, y, yaw
CAMERAS = ("head", "left", "right")   # left / right are the wrist cameras
HEAD_CAMERA_SIZE = (1280, 800)
WRIST_CAMERA_SIZE = (848, 480)
MAP_RESOLUTION_M = 0.04
# One tool call may hold at most 600 control steps (30 s of simulated time at 20 Hz).
MAX_STEPS_PER_CALL = 600
BASE_MAX_FORWARD_M_S = 0.18
BASE_MAX_YAW_RATE_RAD_S = 0.25
GRIPPER_OPEN_RAD = math.pi / 4
# Limits the benchmark enforces "without clipping". Only the ranges the benchmark states for its embodiment are
# listed; an arm joint range comes from the embodiment's model on the worker side, so it is not pre-checked here
# unless the backend config supplies one ("joint_limits").
DEFAULT_JOINT_LIMITS: Mapping[str, tuple[float, float]] = {
    "torso_lift_joint": (0.0, 0.55),            # metres
    "waist_pitch_joint": (0.0, math.pi / 2),
    "head_yaw_joint": (-math.pi / 2, math.pi / 2),
    "head_pitch_joint": (-0.349, 0.524),
    "left_gripper_joint": (0.0, GRIPPER_OPEN_RAD),
    "right_gripper_joint": (0.0, GRIPPER_OPEN_RAD),
}
JOINT_UNITS: Mapping[str, str] = {name: "rad" for name in JOINT_ORDER}
JOINT_UNITS = {**JOINT_UNITS, "torso_lift_joint": "m"}

# Observation keys the benchmark's observation filter lets through to an agent (public); anything else in a packet
# is evaluator-side and stays on the host. `eef` is optional: the forward kinematics of the measured joints, when the
# source provides it (the benchmark's own control functions solve poses the same way).
PUBLIC_OBSERVATION_KEYS = ("episode_id", "step", "time_s", "image_step", "instruction", "context", "images",
                           "joints", "base_state", "navigation", "eef")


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
        object.__setattr__(self, "rows", tuple(tuple(float(v) for v in row) for row in self.rows))
