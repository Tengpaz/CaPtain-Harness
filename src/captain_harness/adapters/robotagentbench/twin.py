"""Kinematic twins of the benchmark's G1 arms, in the shape the harness facade expects.

The facade (`adapters/hardware/facade.py`) reads a twin with seven arm joints `robot0_joint1..7`, two finger joints,
a `gripper0_grip_site` and a `robot0_base` body, and copies the measured arm joints into it before every forward
kinematics. A G1 arm hangs from a trunk that moves (torso lift, waist pitch) under a head that turns, so the twin keeps
those measured joints above the arm: `TRUNK_JOINTS`. The facade does not know them; the driver keeps them at the
measured positions through an opt-in hook (`sync_twin_joints`), which is inactive for every other backend; the
stack's detached planning model holds them through its opt-in `fixed_joints`, which this backend's adapter sets.

The grip site is the benchmark's own TCP (`gripper_{side}_center_link`), so a pose solved on the twin is the pose the
benchmark's contract means. The stack reads that frame as the benchmark's own task tools do: their docstrings name the
hand's X the "native jaw closing axis" and its +Z the direction "towards the finger tips". That is the Franka convention
of every other twin (z approach, x closing).

The benchmark publishes no geometry of the hand: its kinematics model has no finger bodies, and its self-collision
primitives exclude the gripper. The twin's two fingers therefore stand in for the jaw with the operator's measurements
(`HandGeometry`, from the backend config), laid out like the other twins: each finger slides outwards from the TCP's
centre line, so that a closed jaw touches and never interpenetrates, and a pad box sits on each inner face at the tip.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Mapping

from .contract import BODY_JOINTS, HEAD_JOINTS
from .kinematics import RobotModel

TRUNK_JOINTS: tuple[str, ...] = (*BODY_JOINTS, *HEAD_JOINTS)
BASE_BODY = "robot0_base"
GRIP_BODY = "gripper0_eef"
GRIP_SITE = "gripper0_grip_site"
FINGER_BODIES = ("gripper0_finger1", "gripper0_finger2")
CAMERA_LINK_BODIES = {"head": "head_link2", "left": "gripper_l_base_link", "right": "gripper_r_base_link"}


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class HandGeometry:
    """The hand as the twin stands in for it (metres), in the TCP frame: x the closing axis, +z towards the finger tips.
    `max_width_m` and `fingertip_depth_m` are the calibration's own numbers: the opening between the fingers when the
    jaw is fully open, and where the finger tips are along the approach axis: how far they reach beyond the TCP, or
    negative when they stop short of it. The benchmark's G1 hand is of that kind (measured on the first GPU run: its
    pads end 2.7 mm behind a TCP that sits ahead of the finger tips), so such a hand states `behind_tcp_m` too. The rest
    is the twin's shape: the operator's if the config states it, else a default."""

    max_width_m: float
    fingertip_depth_m: float                # beyond the TCP; negative when the tips stop short of it
    finger_thickness_m: float = 0.02        # across the closing axis, from the inner face outwards
    finger_width_m: float = 0.04            # across the closing axis's normal
    pad_thickness_m: float = 0.004
    pad_height_m: float = 0.024             # along the approach axis, from the tip backwards
    behind_tcp_m: float | None = None       # where the fingers start behind the TCP; None: 1.5 x the tip depth

    def __post_init__(self) -> None:
        lengths = (self.max_width_m, self.finger_thickness_m, self.finger_width_m, self.pad_thickness_m, self.pad_height_m,
                   1.0 if self.behind_tcp_m is None else self.behind_tcp_m)
        if not all(_positive(v) for v in lengths) or not _finite(self.fingertip_depth_m):
            raise ValueError("the hand geometry needs finite lengths in metres, its widths positive")
        if self.behind_tcp_m is None and self.fingertip_depth_m <= 0:
            raise ValueError("a hand whose finger tips do not reach past its TCP states behind_tcp_m: where its fingers "
                             "start behind it")
        if self.fingertip_depth_m + self.behind_m <= 0:
            raise ValueError("the fingers need a length along the approach axis: fingertip_depth_m + behind_tcp_m")
        if 2 * self.pad_thickness_m > self.finger_thickness_m or self.pad_height_m > self.fingertip_depth_m + self.behind_m:
            raise ValueError("the pad must fit in its finger")

    @classmethod
    def from_config(cls, gripper: Mapping[str, Any]) -> "HandGeometry":
        """The calibration's `gripper` block: the two measured lengths are required, every shape number is optional."""
        unknown = set(gripper) - set(cls.__dataclass_fields__) - {"profile_id"}     # behind_tcp_m among them: it was
        if unknown:                                                               # refused as unknown before its first use
            raise ValueError(f"unknown hand geometry in the backend config: {', '.join(sorted(unknown))}")
        values = {name: gripper[name] for name in cls.__dataclass_fields__ if gripper.get(name) is not None}
        if not _positive(values.get("max_width_m")) or not _finite(values.get("fingertip_depth_m")):
            raise ValueError("the backend config has to measure gripper.max_width_m and gripper.fingertip_depth_m")
        return cls(**values)

    @property
    def stroke_m(self) -> float:
        return 0.5 * self.max_width_m             # per finger: the facade reads qpos / stroke as the open fraction

    @property
    def behind_m(self) -> float:
        return 1.5 * self.fingertip_depth_m if self.behind_tcp_m is None else float(self.behind_tcp_m)


def _find(body: ET.Element, name: str) -> ET.Element | None:
    if body.get("name") == name:
        return body
    for child in body.findall("body"):
        found = _find(child, name)
        if found is not None:
            return found
    return None


def build_arm_twin(model: RobotModel, arm: str, *, hand: HandGeometry | None = None,
                  limits: Mapping[str, tuple[float, float]] | None = None) -> str:
    """One arm's twin: the trunk with its measured joints, that arm's chain renamed to the facade's joint names, the
    TCP as the grip site, and the hand's stand-in. The other arm is pruned.

    `limits` (native joint name -> low, high) are the scene's stated limits, the ones it checks every target against:
    given, the arm joints of the twin get them as their range, so whatever the twin's IK solves is admissible there.

    The trunk joints keep their native names (`TRUNK_JOINTS`): the facade and the driver's IK follow their measured
    positions through the driver's hook, and the stack's detached planning model holds them where the adapter's
    `fixed_joints` put them. A model loaded into fresh data sits with the trunk at zero."""
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    hand = hand or HandGeometry(max_width_m=0.08, fingertip_depth_m=0.05)      # a default for callers without a config
    root = ET.fromstring(model.xml)
    world = root.find("worldbody")
    base = world.find("body") if world is not None else None
    if base is None or base.get("name") != "base_link" or len(world.findall("body")) != 1:
        raise ValueError("the kinematics model does not start with a single base_link body")
    other = "r" if arm == "left" else "l"
    for parent in base.iter("body"):
        for child in list(parent.findall("body")):
            if child.get("name") == f"arm_{other}_base_link":
                parent.remove(child)
    base.set("name", BASE_BODY)

    names = model.arm_joints(arm)
    k = 0
    for parent in base.iter("body"):
        for joint in parent.findall("joint"):
            native = joint.get("name")
            if native in names:
                k += 1
                joint.set("name", f"robot0_joint{k}")
                if limits is not None and native in limits:
                    joint.set("range", f"{float(limits[native][0]):.9g} {float(limits[native][1]):.9g}")
                    joint.set("limited", "true")
    if k != len(names):
        raise ValueError(f"the model has {k} of {len(names)} {arm} arm joints")
    missing = sorted(set(limits or ()) - set(names))
    if missing:
        raise ValueError(f"limits were stated for joints that are not this arm's: {', '.join(missing)}")

    side = "l" if arm == "left" else "r"
    grip = _find(base, f"gripper_{side}_center_link")
    if grip is None or model.tcp_site(arm) != f"gripper_{side}_center_link":
        raise ValueError("the model has no gripper centre link where the contract puts the TCP")
    grip.set("name", GRIP_BODY)
    ET.SubElement(grip, "site", {"name": GRIP_SITE, "size": "0.001", "pos": "0 0 0"})
    tip, behind = hand.fingertip_depth_m, hand.behind_m     # in the TCP frame: x closing, +z towards the finger tips;
    # the tips at +z: beyond the TCP for most hands, short of it for one whose TCP sits ahead of them
    number = lambda value: f"{value:.6g}"  # noqa: E731
    for index, sign in ((1, "-"), (2, "")):       # two jaws sliding apart along the TCP's x, its closing axis
        body = ET.SubElement(grip, "body", {"name": FINGER_BODIES[index - 1], "pos": "0 0 0"})
        ET.SubElement(body, "inertial", {"pos": "0 0 0", "mass": "0.01", "diaginertia": "1e-5 1e-5 1e-5"})
        ET.SubElement(body, "joint", {"name": f"gripper0_finger_joint{index}", "type": "slide", "axis": f"{sign}1 0 0",
                                      "range": f"0 {number(hand.stroke_m)}", "limited": "true"})
        # the finger grows outwards from its joint: its inner face is the TCP's centre line, so a closed jaw touches
        ET.SubElement(body, "geom", {"name": f"gripper0_finger{index}_collision", "type": "box",
                                     "size": f"{number(hand.finger_thickness_m / 2)} {number(hand.finger_width_m / 2)} "
                                             f"{number((tip + behind) / 2)}",
                                     "pos": f"{sign}{number(hand.finger_thickness_m / 2)} 0 {number((tip - behind) / 2)}"})
        ET.SubElement(body, "geom", {"name": f"gripper0_finger{index}_pad_collision", "type": "box",
                                     "size": f"{number(hand.pad_thickness_m / 2)} {number(hand.finger_width_m / 2)} "
                                             f"{number(hand.pad_height_m / 2)}",
                                     "pos": f"{sign}{number(hand.pad_thickness_m / 2)} 0 {number(tip - hand.pad_height_m / 2)}"})
    contact = ET.Element("contact")                # as the other twins: the hand's parts never collide with each other
    ET.SubElement(contact, "exclude", {"body1": FINGER_BODIES[0], "body2": FINGER_BODIES[1]})
    root.insert(list(root).index(world), contact)
    return ET.tostring(root, encoding="unicode")


def trunk_joint_values(measured: Any, default: float = 0.0) -> dict[str, float]:
    """The trunk joints of a measured-joint mapping (native names -> values); missing ones fall back to `default`."""
    values = {}
    for name in TRUNK_JOINTS:
        value = measured.get(name) if hasattr(measured, "get") else None
        values[name] = default if value is None else float(value)
    return values
