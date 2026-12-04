"""Kinematic twins of the benchmark's G1 arms, in the shape the harness facade expects.

The facade (`adapters/hardware/facade.py`) reads a twin with seven arm joints `robot0_joint1..7`, two finger joints,
a `gripper0_grip_site` and a `robot0_base` body, and copies the measured arm joints into it before every forward
kinematics. A G1 arm hangs from a trunk that moves (torso lift, waist pitch) under a head that turns, so the twin keeps
those measured joints above the arm: `TRUNK_JOINTS`. The facade does not know them; the driver keeps them at the
measured positions through an opt-in hook (`sync_twin_joints`), which is inactive for every other backend.

The grip site is the benchmark's own TCP (`gripper_{side}_center_link`), so a pose solved on the twin is the pose the
benchmark's contract means. The finger joints carry no geometry of the real hand: the model has none, and the public
contract states the jaw in joint radians only. They stand in for the jaw so that the facade's open fraction has a
place; the stroke is the backend's configured one.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

from .contract import BODY_JOINTS, HEAD_JOINTS
from .kinematics import RobotModel

TRUNK_JOINTS: tuple[str, ...] = (*BODY_JOINTS, *HEAD_JOINTS)
FINGER_STROKE_M = 0.04
BASE_BODY = "robot0_base"
GRIP_BODY = "gripper0_eef"
GRIP_SITE = "gripper0_grip_site"
CAMERA_LINK_BODIES = {"head": "head_link2", "left": "gripper_l_base_link", "right": "gripper_r_base_link"}


def _find(body: ET.Element, name: str) -> ET.Element | None:
    if body.get("name") == name:
        return body
    for child in body.findall("body"):
        found = _find(child, name)
        if found is not None:
            return found
    return None


def build_arm_twin(model: RobotModel, arm: str, *, finger_stroke_m: float = FINGER_STROKE_M) -> str:
    """One arm's twin: the trunk with its measured joints, that arm's chain renamed to the facade's joint names, and
    the TCP as the grip site. The other arm is pruned."""
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    root = ET.fromstring(model.xml)
    world = root.find("worldbody")
    base = world.find("body")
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
            if joint.get("name") in names:
                k += 1
                joint.set("name", f"robot0_joint{k}")
    if k != len(names):
        raise ValueError(f"the model has {k} of {len(names)} {arm} arm joints")

    side = "l" if arm == "left" else "r"
    grip = _find(base, f"gripper_{side}_center_link")
    if grip is None or model.tcp_site(arm) != f"gripper_{side}_center_link":
        raise ValueError("the model has no gripper centre link where the contract puts the TCP")
    grip.set("name", GRIP_BODY)
    ET.SubElement(grip, "site", {"name": GRIP_SITE, "size": "0.001", "pos": "0 0 0"})
    for index, sign in ((1, "-1"), (2, "1")):      # two jaws sliding apart along the hand's closing axis
        finger = ET.SubElement(grip, "body", {"name": f"gripper0_finger{index}", "pos": "0 0 0"})
        ET.SubElement(finger, "inertial", {"pos": "0 0 0", "mass": "0.01", "diaginertia": "1e-5 1e-5 1e-5"})
        ET.SubElement(finger, "joint", {"name": f"gripper0_finger_joint{index}", "type": "slide", "axis": f"0 {sign} 0",
                                        "range": f"0 {float(finger_stroke_m):.6g}", "limited": "true"})
        ET.SubElement(finger, "geom", {"name": f"gripper0_finger{index}_collision", "type": "box",
                                       "size": f"0.01 {float(finger_stroke_m) / 2:.6g} 0.01", "pos": "0 0 0.02"})
    return ET.tostring(root, encoding="unicode")


def trunk_joint_values(measured: Any, default: float = 0.0) -> dict[str, float]:
    """The trunk joints of a measured-joint mapping (native names -> values); missing ones fall back to `default`."""
    values = {}
    for name in TRUNK_JOINTS:
        value = measured.get(name) if hasattr(measured, "get") else None
        values[name] = default if value is None else float(value)
    return values
