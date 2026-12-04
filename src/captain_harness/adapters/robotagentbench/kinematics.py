"""Where the harness reads the benchmark's public robot model: forward and inverse kinematics only.

RobotAgentBench ships its agents a robot-only model of the AgiBot G1 (`model_examples/codex/starter_data.py`: a MuJoCo
file with the joint chain up to each gripper's centre link, a contract with the joint names, limits and TCP frames, and
a self-collision primitive list). It contains no task, scene or simulator data. The harness never imports the benchmark
for it: `export_robot_model` parses that file as data (it is one dictionary literal) and writes the three files to a
directory; `load_robot_model` reads them back. The directory comes from the backend config (`${ROBOTAGENTBENCH_ROBOT_DIR}`),
so nothing of the benchmark is vendored into this repository.

The model is "FK/IK only; placeholder inertials; closed-chain constraints not simulated" (its own words): it is what
the twins are built from, not a dynamics model.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

STARTER_DATA = Path("src") / "robotagentbench" / "model_examples" / "codex" / "starter_data.py"
MODEL_FILE = "robot/robot_arm_kinematics.xml"
CONTRACT_FILE = "robot/robot_contract.json"
SELF_PRIMITIVES_FILE = "robot/robot_self_primitives.json"
ROBOT_FILES = (MODEL_FILE, CONTRACT_FILE, SELF_PRIMITIVES_FILE)


def starter_files(checkout: Path | str) -> dict[str, bytes]:
    """The starter data of a benchmark checkout, parsed as data. The file is one dict literal; no benchmark code runs."""
    path = Path(checkout) / STARTER_DATA
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not any(isinstance(t, ast.Name) and t.id == "DATA" for t in node.targets):
            continue
        literal = node.value.generators[0].iter if isinstance(node.value, ast.DictComp) else node.value
        if isinstance(literal, ast.Call) and isinstance(literal.func, ast.Attribute) and literal.func.attr == "items":
            literal = literal.func.value            # `{...}.items()`: the dictionary is what is iterated
        if isinstance(literal, ast.Dict):
            return {str(key): str(value).encode("utf-8") for key, value in ast.literal_eval(literal).items()}
    raise ValueError(f"{path}: no dictionary literal named DATA; this is not the expected starter data file")


def export_robot_model(checkout: Path | str, directory: Path | str) -> dict[str, Path]:
    """Write the robot-only files of a checkout into `directory` (an operator step, done once per machine)."""
    files = starter_files(checkout)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written = {}
    for name in ROBOT_FILES:
        if name not in files:
            raise ValueError(f"the checkout's starter data has no {name}")
        path = target / Path(name).name
        path.write_bytes(files[name])
        written[Path(name).name] = path
    return written


@dataclass(frozen=True, slots=True)
class RobotModel:
    """The kinematic model and its contract."""

    xml: str
    contract: Mapping[str, Any]
    self_primitives: Mapping[str, Any] | None = None

    def arm_joints(self, arm: str) -> tuple[str, ...]:
        return tuple(self.contract["arms"][arm])

    def tcp_site(self, arm: str) -> str:
        return str(self.contract["tcp"]["l" if arm == "left" else "r"]["site"])

    def hand_to_tcp(self, arm: str) -> list[list[float]]:
        """4x4, column-vector convention: the gripper centre (TCP) in the gripper base (hand) frame."""
        return [list(map(float, row)) for row in self.contract["tcp"]["l" if arm == "left" else "r"]["parent_T_tcp"]]

    def limits(self) -> dict[str, tuple[float, float]]:
        return {str(joint["name"]): (float(joint["limits"][0]), float(joint["limits"][1]))
                for joint in self.contract["state_joints"]}


def load_robot_model(directory: Path | str) -> RobotModel:
    target = Path(directory)
    contract = json.loads((target / Path(CONTRACT_FILE).name).read_text(encoding="utf-8"))
    xml = (target / Path(MODEL_FILE).name).read_text(encoding="utf-8")
    primitives_path = target / Path(SELF_PRIMITIVES_FILE).name
    primitives = json.loads(primitives_path.read_text(encoding="utf-8")) if primitives_path.is_file() else None
    if contract.get("model") and Path(str(contract["model"])).name != Path(MODEL_FILE).name:
        raise ValueError("the robot contract does not refer to the kinematics model next to it")
    return RobotModel(xml=xml, contract=contract, self_primitives=primitives)
