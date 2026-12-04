"""CPU tests of the RobotAgentBench full stack's harness-side pieces (no Isaac Sim, no GPU, no services).

The GPU-side scene server has a CPU double here (`mock_scene_server`); the real one is exercised on a GPU machine only.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import mujoco
import numpy as np
import pytest

from captain_harness.adapters.robotagentbench import contract
from captain_harness.adapters.robotagentbench.kinematics import (
    RobotModel,
    export_robot_model,
    load_robot_model,
    starter_files,
)
from captain_harness.adapters.robotagentbench.twin import (
    BASE_BODY,
    GRIP_SITE,
    TRUNK_JOINTS,
    build_arm_twin,
)

RAB_ROOT = os.environ.get("ROBOTAGENTBENCH_ROOT")
LEFT = [f"idx{20 + i}_arm_l_joint{i}" for i in range(1, 8)]
RIGHT = [f"idx{60 + i}_arm_r_joint{i}" for i in range(1, 8)]
QUATS = ["1 0 0 0", "0.5 -0.5 -0.5 0.5", "0.5 0.5 0.5 -0.5", "0 0 -0.70710678 0.70710678", "0 0 -0.70710678 0.70710678",
         "-0.70710678 0.70710678 0 0", "0.70710678 0.70710678 0 0"]


def _inertial() -> str:
    return '<inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>'


def _arm(side: str, names: list[str]) -> str:
    opening = ""
    for k, (name, quat) in enumerate(zip(names, QUATS), start=1):
        opening += (f'<body name="arm_{side}_link{k}" pos="0 {"-0.2" if k in (2, 4, 7) else "0"} 0" quat="{quat}">'
                    f'{_inertial()}<joint name="{name}" type="hinge" axis="0 0 1" range="-3.14 3.14" limited="true"/>'
                    f'<site name="arm_{side}_link{k}" size=".001"/>')
    return (opening + f'<body name="gripper_{side}_base_link" pos="0 0 0">{_inertial()}'
            f'<body name="gripper_{side}_center_link" pos="0 0 0.14" quat="-0.70710678 0 0 0.70710678">{_inertial()}'
            f'<site name="gripper_{side}_center_link" size=".001"/></body></body>' + "</body>" * 7)


def _synthetic_xml() -> str:
    """A small model with the benchmark's body and joint names (not its geometry): for the twin builder's logic."""
    head = (f'<body name="head_link1" pos="0 -0.4 0">{_inertial()}<joint name="idx11_head_joint1" type="hinge" '
            f'axis="0 0 1" range="-1.5 1.5" limited="true"/><body name="head_link2" pos="0 0 0.05">{_inertial()}'
            f'<joint name="idx12_head_joint2" type="hinge" axis="0 0 1" range="-0.3 0.5" limited="true"/></body></body>')
    return ('<mujoco model="synthetic_g1_like"><compiler angle="radian"/><option gravity="0 0 0"/><worldbody>'
            '<body name="base_link"><site name="base_link" size=".001"/>'
            f'<body name="body_link1" pos="0 0 0.6">{_inertial()}<joint name="idx01_body_joint1" type="slide" '
            f'axis="0 0 1" range="0 0.5" limited="true"/>'
            f'<body name="body_link2" pos="0.1 0 0">{_inertial()}<joint name="idx02_body_joint2" type="hinge" '
            f'axis="0 0 1" range="0 1.5" limited="true"/>{head}'
            f'<body name="arm_base_link" pos="0 -0.3 0">{_inertial()}'
            f'<body name="arm_l_base_link" pos="0 0.02 0">{_inertial()}{_arm("l", LEFT)}</body>'
            f'<body name="arm_r_base_link" pos="0 -0.02 0">{_inertial()}{_arm("r", RIGHT)}</body>'
            '</body></body></body></body></worldbody></mujoco>')


def _synthetic_model(directory: Path):
    (directory / "robot_arm_kinematics.xml").write_text(_synthetic_xml(), encoding="utf-8")
    names = [contract.BODY_JOINTS, contract.HEAD_JOINTS, LEFT, RIGHT]
    contract_json = {
        "model": "robot_arm_kinematics.xml",
        "arms": {"left": LEFT, "right": RIGHT},
        "tcp": {s: {"site": f"gripper_{s}_center_link", "parent_T_tcp": np.eye(4).tolist()} for s in "lr"},
        "state_joints": [{"name": n, "unit": "rad", "limits": [-1.0, 1.0]} for group in names for n in group],
    }
    (directory / "robot_contract.json").write_text(json.dumps(contract_json), encoding="utf-8")
    return load_robot_model(directory)


def _fk(model: mujoco.MjModel, qpos: dict[str, float], site: str) -> tuple[np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    for name, value in qpos.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[model.site(site).id].copy(), data.site_xmat[model.site(site).id].reshape(3, 3).copy()


@pytest.mark.parametrize("arm", ["left", "right"])
def test_arm_twin_keeps_the_models_kinematics_and_takes_the_facades_names(tmp_path: Path, arm: str) -> None:
    model = _synthetic_model(tmp_path)
    original = mujoco.MjModel.from_xml_string(model.xml)
    twin = mujoco.MjModel.from_xml_string(build_arm_twin(model, arm))
    names = model.arm_joints(arm)
    other = "r" if arm == "left" else "l"

    # the facade's names, the trunk's measured joints, the other arm gone
    assert [twin.joint(i).name for i in range(twin.njnt) if twin.joint(i).name.startswith("robot0_joint")] == [
        f"robot0_joint{k}" for k in range(1, 8)]
    assert {twin.joint(n).id for n in (*TRUNK_JOINTS, "gripper0_finger_joint1", "gripper0_finger_joint2")} <= {
        i for i in range(twin.njnt)}
    assert twin.body(BASE_BODY).id == 1 and twin.site(GRIP_SITE).id >= 0
    assert all(f"_arm_{other}_" not in twin.joint(i).name for i in range(twin.njnt))
    assert all(not twin.body(i).name.startswith((f"arm_{other}", f"gripper_{other}")) for i in range(twin.nbody))

    # same kinematics as the benchmark's model: the grip site is where the model's TCP is, for any trunk and arm pose
    rng = random.Random(3)
    for _ in range(20):
        trunk = {n: rng.uniform(*model.limits()[n]) for n in TRUNK_JOINTS}
        q = {n: rng.uniform(-2.5, 2.5) for n in names}
        want_pos, want_rot = _fk(original, {**trunk, **q}, model.tcp_site(arm))
        got_pos, got_rot = _fk(twin, {**trunk, **{f"robot0_joint{k}": v for k, v in enumerate(q.values(), start=1)}}, GRIP_SITE)
        assert np.allclose(got_pos, want_pos, atol=1e-9) and np.allclose(got_rot, want_rot, atol=1e-9)


def test_twin_builder_refuses_what_it_cannot_map(tmp_path: Path) -> None:
    model = _synthetic_model(tmp_path)
    with pytest.raises(ValueError, match="left or right"):
        build_arm_twin(model, "middle")
    broken = RobotModel(xml=model.xml.replace('name="idx27_arm_l_joint7"', 'name="idx28_arm_l_joint7"'),
                        contract=model.contract)
    with pytest.raises(ValueError, match="6 of 7"):
        build_arm_twin(broken, "left")


@pytest.mark.skipif(not RAB_ROOT, reason="set ROBOTAGENTBENCH_ROOT to a RobotAgentBench checkout to use its robot model")
def test_the_benchmarks_own_robot_model_exports_and_builds_twins(tmp_path: Path) -> None:
    """The benchmark's starter data is parsed as data (nothing of it runs), and both of its arms build twins whose
    forward kinematics are the benchmark model's own."""
    files = starter_files(RAB_ROOT)
    assert {"robot_arm_kinematics.xml", "robot_contract.json", "robot_self_primitives.json", "UPSTREAM.md"} <= {
        Path(name).name for name in files}       # the keys are the starter's workspace paths (robot/...)
    written = export_robot_model(RAB_ROOT, tmp_path / "robot")
    assert set(written) == {"robot_arm_kinematics.xml", "robot_contract.json", "robot_self_primitives.json"}
    model = load_robot_model(tmp_path / "robot")
    assert model.arm_joints("left") == contract.LEFT_ARM and model.arm_joints("right") == contract.RIGHT_ARM
    assert set(model.limits()) == set(contract.NATIVE_JOINTS)
    assert all(model.limits()[name] == pytest.approx(contract.G1_ROBOT_LIMITS[name]) for name in TRUNK_JOINTS)
    assert model.tcp_site("left") == "gripper_l_center_link" and model.hand_to_tcp("left")[2][3] == pytest.approx(0.14308)

    original = mujoco.MjModel.from_xml_string(model.xml)
    rng = random.Random(5)
    for arm, names in (("left", contract.LEFT_ARM), ("right", contract.RIGHT_ARM)):
        twin = mujoco.MjModel.from_xml_string(build_arm_twin(model, arm))
        for _ in range(25):
            pose = {name: rng.uniform(*model.limits()[name]) for name in (*TRUNK_JOINTS, *names)}
            want_pos, want_rot = _fk(original, pose, model.tcp_site(arm))
            got_pos, got_rot = _fk(twin, {**{n: pose[n] for n in TRUNK_JOINTS},
                                          **{f"robot0_joint{k}": pose[n] for k, n in enumerate(names, start=1)}}, GRIP_SITE)
            assert np.allclose(got_pos, want_pos, atol=1e-9) and np.allclose(got_rot, want_rot, atol=1e-9)
