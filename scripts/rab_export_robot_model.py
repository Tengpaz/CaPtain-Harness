#!/usr/bin/env python
"""Write the benchmark's public robot model to a directory, for the RobotAgentBench backends of this harness.

The model is the one the benchmark ships its own agents (a kinematic chain up to each gripper's centre link, a contract
with joint names, limits and TCP frames, a self-collision primitive list): robot-only, no task, scene or simulator data.
It is parsed as data from the checkout; nothing of the benchmark runs, and nothing of it is vendored into the harness.

    python scripts/rab_export_robot_model.py --root "$ROBOTAGENTBENCH_ROOT" --out runs/rab-robot

The full stack's builder does this itself before it launches the scene server; run it by hand to inspect the files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from captain_harness.adapters.robotagentbench.kinematics import export_robot_model  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="a RobotAgentBench checkout (ROBOTAGENTBENCH_ROOT)")
    parser.add_argument("--out", required=True, help="where to write the robot files")
    args = parser.parse_args(argv)
    written = export_robot_model(args.root, args.out)
    for name, path in sorted(written.items()):
        print(f"{name:34s} {path}  ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
