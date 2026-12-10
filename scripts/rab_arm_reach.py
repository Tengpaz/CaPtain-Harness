#!/usr/bin/env python3
"""What the arm can reach through the harness's own IK, on a twin of the benchmark's robot: the numbers for its guide.

A move_to whose sampled path cannot be solved ends with requested_cartesian_path_ik_unavailable. On the first full
episodes that was the end of most moves in three tasks: the targets stood 0.6-1.0 m in front of the base with the hand
in its ready orientation, and the IK's best position residual was about 1 mm, which is its tolerance. This says where
that edge is, per height and per tilt of the hand, with the IK the stack uses (RobotCollisionModel.solve_ik: damped
least squares on the arm's twin, five starts, the joints kept inside their limits). No scene, no GPU and no physics:
the twin of an episode (`<episode>/robotagentbench/twin_<arm>.xml`, which every episode writes) is all it needs.

    <transfer python> scripts/rab_arm_reach.py <twin xml> [--tilts -90,-60,-30,0,30] [--y ...] [--z ...] [--out reach.json]

A pose is in the frame move_to names (the calibrated end-effector: `end_effector_position_m` and
`end_effector_quaternion_wxyz` of an observation), at the trunk an episode starts with (the launch's ready_pose.json).
The orientations are the end-effector's ready-pose orientation, tilted about the robot's y axis: the first episodes kept
that orientation throughout. The IK itself works on the twin's hand frame, which is the end-effector's frame moved by
the fixed transform between the two at the ready pose (an episode reports both: tool_* and end_effector_*).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOLERANCE = 0.001                                  # the stack's position tolerance of a path sample
# the ready pose of the benchmark's first full episode (microwave_heat_take), as the stack reports it in the first
# observation: the twin's hand frame (tool_*) and the calibrated end-effector (end_effector_*), w x y z quaternions
READY_HAND = "-0.3628120803612112,0.5077643461069653,0.522894011011284,0.5806243332956923"
READY_POSITION = "0.5609676628328016,-0.2718580923021404,1.2099968442723779"
READY_EEF = "0.15401652107549135,-0.010698288650923862,0.7287855134049005,0.6671102857151132"
READY_EEF_POSITION = "0.5846670502655338,-0.1624389600805523,1.202914184729162"
# the trunk it starts with (the launch's ready_pose.json): the torso leans, and with the trunk at 0 the hand is 21 cm lower
READY_TRUNK = ("idx01_body_joint1=0.31994080543518066", "idx02_body_joint2=0.2617996037006378",
               "idx11_head_joint1=0.0", "idx12_head_joint2=0.4363294541835785")


def rotation_y(degrees: float):
    import numpy as np

    cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def pose_of(quaternion: str, position: str):
    """A 4x4 pose from a quaternion (w, x, y, z) and a position, each comma-separated."""
    import numpy as np

    w, x, y, z = (float(value) for value in quaternion.split(","))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    pose = np.eye(4)
    pose[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    pose[:3, 3] = [float(value) for value in position.split(",")]
    return pose


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("twin", type=Path, help="twin_<arm>.xml of an episode")
    parser.add_argument("--x", default="0.25:1.00:0.05", help="forward distances, first:last:step [0.25:1.00:0.05]")
    parser.add_argument("--y", default="-0.30,-0.15,0,0.15,0.30", help="sideways offsets, comma-separated")
    parser.add_argument("--z", default="0.30,0.60,0.90,1.10,1.25,1.40", help="heights, comma-separated")
    parser.add_argument("--tilts", default="-90,-60,-30,0,30", help="degrees about the robot's y axis, comma-separated")
    parser.add_argument("--hand", default=READY_HAND, metavar="W,X,Y,Z", help="the twin's hand orientation at the ready pose")
    parser.add_argument("--ready", default=READY_POSITION, metavar="X,Y,Z", help="the twin's hand position at the ready pose")
    parser.add_argument("--eef", default=READY_EEF, metavar="W,X,Y,Z", help="the end-effector's orientation at the ready pose")
    parser.add_argument("--eef-ready", default=READY_EEF_POSITION, metavar="X,Y,Z", help="the end-effector's position there")
    parser.add_argument("--trunk", action="append", metavar="NAME=RAD",
                        help="a trunk joint the twin hangs from (repeatable); default: the first episode's ready pose")
    parser.add_argument("--out", type=Path, help="write every reading here as JSON")
    args = parser.parse_args(argv)

    import numpy as np

    from captain_harness.adapters.hardware.facade import ARM_JOINTS, FINGER_JOINTS
    from captain_harness.adapters.robotagentbench.twin import TRUNK_JOINTS
    from captain_harness.adapters.robotics.model import RobotCollisionModel

    first, last, step = (float(value) for value in args.x.split(":"))
    xs = [round(first + index * step, 3) for index in range(int(round((last - first) / step)) + 1)]
    ys = [float(value) for value in args.y.split(",")]
    heights = [float(value) for value in args.z.split(",")]
    tilts = [float(value) for value in args.tilts.split(",")]
    trunk = {name: 0.0 for name in TRUNK_JOINTS}
    for item in (READY_TRUNK if args.trunk is None else args.trunk):
        name, _, value = item.partition("=")
        trunk[name] = float(value)
    model = RobotCollisionModel(args.twin.read_text(encoding="utf-8"), joints=list(ARM_JOINTS), gripper_joints=list(FINGER_JOINTS),
                                base="robot0_base", end_effector="gripper0_eef", gripper_prefix="gripper0_",
                                angle_unit="radian", fixed_joints=trunk)
    seed = np.mean(model.limits, axis=1)
    hand = pose_of(args.hand, args.ready)            # the twin's hand frame at the ready pose
    eef = pose_of(args.eef, args.eef_ready)          # the calibrated end-effector there
    settled = model.solve_ik(hand, seed, aperture=1.0, position_tolerance=0.003, orientation_tolerance=0.03)
    print(f"the ready pose solves: {settled is not None} "
          f"(residual {model.last_ik.get('position_residual_m', 0.0):.4f} m, {model.last_ik.get('orientation_residual_rad', 0.0):.4f} rad)")
    to_hand = np.linalg.inv(eef) @ hand             # the hand's frame in the end-effector's: fixed on the rigid hand

    readings, started = [], time.monotonic()
    for tilt in tilts:
        for height in heights:
            for y in ys:
                # from near to far: the first pose the IK misses ends the row, as the arm does
                for x in xs:
                    target = np.eye(4)               # the end-effector's pose move_to would ask for
                    target[:3, :3], target[:3, 3] = rotation_y(tilt) @ eef[:3, :3], [x, y, height]
                    solved = model.solve_ik(target @ to_hand, seed, aperture=1.0, position_tolerance=TOLERANCE,
                                            orientation_tolerance=0.01)
                    readings.append({"tilt_deg": tilt, "z": height, "y": y, "x": x, "ok": solved is not None,
                                     "residual_m": model.last_ik.get("position_residual_m")})
                    if solved is None:
                        break
    print(f"{args.twin.name}: {len(readings)} poses in {time.monotonic() - started:.0f} s (trunk {trunk})")
    print("reach: how far in front of the base the end-effector gets (metres), per tilt from its ready orientation"
          " (positive: the fingers turn towards the robot's front), sideways offset (y) and height (z)")
    print("tilt     y    | " + " | ".join(f"z={height:.2f}" for height in heights))
    summary = []
    for tilt in tilts:
        for y in ys:
            cells = []
            for height in heights:
                rows = [row for row in readings if row["tilt_deg"] == tilt and row["y"] == y and row["z"] == height]
                best = max((row["x"] for row in rows if row["ok"]), default=None)
                residual = min((row["residual_m"] for row in rows if not row["ok"]), default=None)
                cells.append(f"{best:.2f}" if best is not None else "-")
                summary.append({"tilt_deg": tilt, "y": y, "z": height, "reach_m": best,
                                "miss_residual_m": None if residual is None else round(residual, 4)})
            print(f"{tilt:+5.0f} {y:+.2f} | " + " | ".join(f"{cell:>6s}" for cell in cells))
    if args.out is not None:
        args.out.write_text(json.dumps({"twin": str(args.twin), "trunk": trunk,
                                        "ready": {"hand": args.hand, "position": args.ready,
                                                  "eef": args.eef, "eef_position": args.eef_ready},
                                        "readings": readings, "summary": summary}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
