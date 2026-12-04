"""CPU tests of the RobotAgentBench full stack's harness-side pieces (no Isaac Sim, no GPU, no services).

The GPU-side scene server has a CPU double here (`mock_scene_server`); the real one is exercised on a GPU machine only.
"""
from __future__ import annotations

import json
import os
import random
import time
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


# --------------------------------------------------------------------------- the scene lines, the driver, the facade
import math  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from captain_harness.adapters.hardware.facade import XR1FacadeEnv  # noqa: E402
from captain_harness.adapters.robotagentbench.scene import PORT_ENV, TOKEN_ENV, RabScene  # noqa: E402
from captain_harness.adapters.robotagentbench.sim_driver import ArmDriver  # noqa: E402

SERVER = "captain_harness.adapters.robotagentbench.mock_scene_server"
CAMERAS = {"agentview": {"scene_camera": "head", "depth": True}, "wrist": {"scene_camera": "right", "depth": True}}
TURN_ROWS = [(0.0, 0.015 * i) for i in range(1, 17)] + [(0.0, 0.24)] * 10 + [(0.0, 0.015 * i) for i in range(16, 0, -1)] + [(0.0, 0.0)]


def _world(tmp_path: Path):
    config = {"control": {"control_frequency_hz": 20}, "primary_arm": "right",
              "scene": {"launch_argv": [sys.executable, "-m", SERVER], "options": {"camera_size": [48, 36]}},
              "cameras": CAMERAS}
    sim = RabScene(config, {}, seed=2, log_path=tmp_path / "scene.log")
    drivers = {}
    for arm in ("right", "left"):
        xml = build_arm_twin(sim.robot, arm)
        (tmp_path / f"twin_{arm}.xml").write_text(xml, encoding="utf-8")
        drivers[arm] = ArmDriver(sim, arm, xml, camera_map={n: c["scene_camera"] for n, c in CAMERAS.items()},
                                 depth_cameras=list(CAMERAS))
    return sim, drivers


def test_scene_client_and_arm_driver_over_the_mock_scene_server(tmp_path: Path) -> None:
    sim, drivers = _world(tmp_path)
    try:
        assert sim.episode_id == "mock-scene-2" and sim.robot.arm_joints("left") == tuple(LEFT)
        assert sim.state["control_index"] == 0 and len(sim.state["joints"]) == 34
        assert {"head", "right"} <= set(sim.camera_info) and sim.camera_info["right"]["depth"] is True
        driver = drivers["right"]
        start = driver.read()
        assert start.joints.shape == (7,) and start.gripper_open_fraction == pytest.approx(1.0)
        assert start.wrist_force_world is None                    # no contact yet: the double reports none
        goal = driver.fk(start.joints)                            # the grip site in base_link
        goal[2, 3] += 0.05
        state = driver.command(goal, 1.0)                         # one control interval toward the goal, jaw closing
        assert sim.state["control_index"] == 1 and state.time_s == pytest.approx(0.05)
        assert np.allclose(state.joints, sim.state["arms"]["right"]["q"]) and state.gripper_open_fraction < 1.0
        frames = driver.frames(["agentview", "wrist"])
        assert frames["agentview"].rgb.shape == (36, 48, 3) and frames["agentview"].depth_m.shape == (36, 48)
        assert frames["agentview"].intrinsics[0, 0] == pytest.approx(24.0 / math.tan(math.radians(40.0)))
        assert frames["wrist"].optical_in_robot_base[2, 3] == pytest.approx(0.95)
        assert np.isfinite(frames["agentview"].depth_m).all() and (frames["agentview"].depth_m > 0).all()
        driver.hold()
        assert driver.navigate(TURN_ROWS) == len(TURN_ROWS)       # base rows, arms and trunk held
        yaw = sim.state["base"]["yaw_world_unwrapped_rad"]
        assert 0.2 < yaw < 0.4 and sim.state["control_index"] == 1 + len(TURN_ROWS)
        assert sim.result()["status"] == "running" and sim.result()["success"] is False
        assert set(sim.objects()) == {"cup", "white_cup", "coffee_machine", "vase"}
        audit = driver.hidden_object_audit()
        assert audit.header()["goals"][0]["predicate"] == "robotagentbench_result"
        assert "cup" in audit.sample()["objects"] and "right" in audit.sample()["hand_positions_by_arm"]
        for bad in ({"right": {"q": [9.0] * 7, "open": 1.0}}, {"right": {"q": [0.0] * 6, "open": 1.0}}):
            with pytest.raises(RuntimeError, match="robotagentbench scene step"):   # refused as a whole, with its reason
                sim.step(bad)
        assert sim.state["control_index"] == 1 + len(TURN_ROWS)
        with pytest.raises(RuntimeError, match="yaw"):
            sim.navigate([(0.0, 0.25), (0.0, 0.0)])              # a step change of yaw rate breaks the acceleration rule
    finally:
        drivers["right"].close()                                 # the primary facade owns the scene server
    assert sim._process.poll() is not None


def test_facade_follows_the_trunk_through_the_opt_in_hook(tmp_path: Path) -> None:
    """The G1 arm hangs from a moving torso: the facade's copy of the twin follows the measured trunk joints only
    because this backend's driver offers the hook."""
    sim, drivers = _world(tmp_path)
    try:
        driver = drivers["right"]
        env = XR1FacadeEnv(driver, robot_xml_path=tmp_path / "twin_right.xml", camera_names=list(CAMERAS),
                           camera_links={"agentview": "head_link2", "wrist": "gripper_r_base_link"},
                           depth_cameras=list(CAMERAS), osc_output_max=(0.02, 0.02, 0.02, 0.2, 0.2, 0.2))
        before = env.grip_site_pose()
        sim.step({}, ticks=1, trunk={"idx01_body_joint1": 0.45})     # the torso lift: a measured trunk joint
        env.state = driver.read()
        env._sync(env.state)
        assert env.grip_site_pose()[2, 3] - before[2, 3] == pytest.approx(0.25, abs=1e-6)
        assert np.allclose(env.grip_site_pose(), driver.fk(driver._arm_state()["q"]))
        observation, _, _, _ = env.step([0.0] * 6 + [1.0])           # one tick: hold the pose, close the jaw (+1 closes)
        assert observation["agentview_image"].shape == (36, 48, 3)   # robosuite convention: rows flipped back
        assert observation["agentview_depth"].shape == (36, 48) and env.frame("wrist").depth_m is not None
        assert env.state.gripper_open_fraction < 1.0 and sim.state["control_index"] == 2
        # the facade itself does not know the trunk: with the twin's torso joint put back to zero, the same measured
        # arm joints give the old grip height, and nothing but the hook puts the measured value in
        qadr = env.twin_model.jnt_qposadr[env.twin_model.joint("idx01_body_joint1").id]
        env.twin_data.qpos[qadr] = 0.0
        sync = driver.sync_twin_joints
        driver.sync_twin_joints = lambda data: None
        try:
            env._sync(env.state)
            assert env.grip_site_pose()[2, 3] == pytest.approx(before[2, 3] - 0.2, abs=1e-6)   # 0.2 = the initial lift
        finally:
            driver.sync_twin_joints = sync
    finally:
        drivers["right"].close()


def test_the_scene_server_refuses_a_wrong_token() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    from captain_harness.adapters.robotwin2 import wire

    process = subprocess.Popen([sys.executable, "-m", SERVER], stdin=subprocess.DEVNULL,
                               env={**os.environ, PORT_ENV: str(port), TOKEN_ENV: "expected"},
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20.0
        while True:
            try:
                connection = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                break
            except OSError:
                assert time.monotonic() < deadline, "the mock scene server never listened"
                time.sleep(0.1)
        with connection, connection.makefile("rwb") as stream:
            wire.send(stream, {"token": "wrong"})
            assert wire.recv(stream) == {"ok": False, "error": "refused"}
        assert process.wait(timeout=10) == 3                 # a refused token ends the server
    finally:
        if process.poll() is None:
            process.kill()


# --------------------------------------------------------------------------- the GPU scene server's Isaac-free half
def test_scene_server_describes_without_starting_anything(capsys) -> None:
    """As the benchmark's own worker: without --execute nothing starts and no benchmark import is needed."""
    from captain_harness.adapters.robotagentbench import scene_server

    assert scene_server.main(["--runtime", "r.json", "--sdk-site", "/sdk", "--launch", "l.json", "--output", "/out",
                              "--lock-root", "/lock", "--gpu", "0"]) == 0
    assert json.loads(capsys.readouterr().out) == {"mode": "describe", "native_started": False,
                                                  "launch": "l.json", "output": "/out"}
    quarter_turn = scene_server._rotation_from_quaternion(0.0, 0.0, 0.7071067811865476, 0.7071067811865476)
    assert np.allclose(quarter_turn @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) and np.allclose(quarter_turn.T, quarter_turn.T)


@pytest.mark.skipif(not RAB_ROOT, reason="set ROBOTAGENTBENCH_ROOT to a RobotAgentBench checkout to use its interfaces")
def test_scene_server_commands_over_the_benchmarks_real_interfaces(tmp_path: Path, monkeypatch) -> None:
    """What the GPU scene server composes and refuses, over the benchmark's own adapter and base rules, against a
    session of the benchmark's shape. Isaac-bound parts (frames, the wrist read-back) are not exercised here."""
    sys.path.append(str(Path(RAB_ROOT) / "src"))
    try:
        from robotagentbench.interfaces import mobile_base, robot_profiles as rp
    finally:
        sys.path.remove(str(Path(RAB_ROOT) / "src"))
    from captain_harness.adapters.robotagentbench import scene_server
    from captain_harness.adapters.robotagentbench.kinematics import export_robot_model

    robot_dir = tmp_path / "robot"
    export_robot_model(RAB_ROOT, robot_dir)
    monkeypatch.setenv(scene_server.ROBOT_DIR_ENV, str(robot_dir))

    order = list(rp.get(rp.MOBILE22).order)
    limits = {n: tuple(contract.G1_ROBOT_LIMITS[n]) for n in (*order, *rp.INNER)}
    names = list(rp.NATIVE_JOINTS)
    driven = [n for n in names if n in limits]
    adapter = rp.NativeAdapter(rp.MOBILE22, names, dict(rp.NATIVE_UNITS), driven, {n: 0.0 for n in driven}, limits)

    class Driver:
        def __init__(self) -> None:
            self.adapter, self.limits, self.applied = adapter, {n: list(limits[n]) for n in order}, []
            self.joints = {n: 0.0 for n in names}
            for jaw in order[-2:]:                                     # the two commanded jaws
                self.joints[jaw] = contract.GRIPPER_OPEN_RAD

        def read_joints(self):
            return dict(self.joints)

        def base_state(self):
            return dict(position_world_m=[0.0, 0.0, 0.0], orientation_world_xyzw=[0.0, 0.0, 0.0, 1.0],
                        yaw_world_unwrapped_rad=0.0, linear_velocity_world_m_s=[0.0, 0.0, 0.0],
                        angular_velocity_world_rad_s=[0.0, 0.0, 0.0])

        def validate_targets(self, targets):
            self.adapter.expand(targets)             # the benchmark's own limits check, paired fingers included

        def apply_action(self, targets, velocity):
            self.applied.append((dict(targets), dict(velocity)))
            self.joints.update({n: targets[n] for n in order})

        def advance(self, dt):
            return {"events": [], "docked_object_count": 0, "tray_dock_enabled": False}

    class Session:
        """The benchmark's session contract, as its own CPU doubles fill it."""

        def __init__(self) -> None:
            self.clock, self.pending, self.control_index = type("Clock", (), {"hz": 60, "current_time": 0.0})(), None, 0
            self.started, self.closed, self.faulted, self.paused = True, False, False, False
            self.episode_id, self.plan = "fake-episode", {"instruction": "Test instruction"}

        def result(self):
            return {"status": "closed" if self.closed else "error" if self.faulted else "running"}

        def begin_control(self, robot, *, command_vw, base_velocity):
            assert self.pending is None and robot["yaw"] == 0.0
            self.pending = {"substeps": self.clock.hz // 20, "physics_hz": self.clock.hz}
            return dict(self.pending)

        def after_physics(self, report):
            assert self.pending is not None and isinstance(report, dict)
            self.clock.current_time += 1 / self.clock.hz

        def finish_control(self, completed_substeps):
            assert completed_substeps == self.pending["substeps"]
            self.pending, self.control_index = None, self.control_index + 1
            return self.result()

        def _fault(self, error):
            self.faulted = True

        def close(self):
            self.closed = True

    driver, session = Driver(), Session()
    host = type("Host", (), {})()
    host.session, host.driver, host.closed, host.faulted = session, driver, False, False
    host.close = session.close                                       # the benchmark's SessionHost closes its session
    server = scene_server.SceneServer(host, rp=rp, mobile_base=mobile_base)

    init = server.init_reply()
    assert init["limits"] == {n: list(limits[n]) for n in order}
    assert init["base_limits"] == {"max_abs": [0.18, 0.25], "max_acceleration": [0.12, 0.3]}
    assert init["robot"]["contract"]["arms"]["left"] == list(contract.LEFT_ARM) and init["instruction"] == "Test instruction"
    assert init["state"]["control_index"] == 0 and len(init["state"]["joints"]) == 34

    state = server.step({"right": {"q": [0.1] * 7, "open": 0.5}}, None, 3, {"idx01_body_joint1": 0.3})
    assert state["control_index"] == 3 and state["time_s"] == pytest.approx(0.15)
    applied, velocity = driver.applied[0]
    assert len(applied) == 20                                       # every commanded joint, the rest at its held target
    assert applied["idx81_gripper_r_outer_joint1"] == pytest.approx(0.5 * contract.GRIPPER_OPEN_RAD)
    assert applied["idx01_body_joint1"] == 0.3 and applied["idx21_arm_l_joint1"] == 0.0
    assert velocity == {"base_forward_m_s": 0.0, "base_yaw_rate_rad_s": 0.0}
    assert state["arms"]["right"]["opening"] == pytest.approx(0.5) and state["arms"]["right"]["wrist_force_base"] is None
    with pytest.raises(ValueError, match="outside USD limit"):       # the benchmark's own adapter refuses
        server.step({"left": {"q": [9.0] * 7}}, None, 1)
    with pytest.raises(ValueError, match="not a trunk joint"):
        server.step({}, None, 1, {"idx21_arm_l_joint1": 0.1})
    with pytest.raises(ValueError, match="acceleration"):            # the benchmark's own base rules refuse
        server.navigate([(0.0, 0.25)])
    with pytest.raises(ValueError, match="not both"):
        server.navigate([(0.1, 0.1)])
    assert session.control_index == 3 and len(driver.applied) == 3   # refused as a whole: nothing reached the session

    ramp = [0.015 * i for i in range(1, 17)]
    rows = [(0.0, v) for v in ramp] + [(0.0, 0.24)] * 4 + [(0.0, v) for v in reversed(ramp)] + [(0.0, 0.0)]
    assert server.navigate(rows) == len(rows)
    assert server.handle({"cmd": "read"})["control_index"] == 3 + len(rows)
    assert server.handle({"cmd": "result"})["status"] == "running" and server.handle({"cmd": "objects"}) == {}

    def broken(dt):
        raise RuntimeError("native write failed")

    driver.advance = broken
    with pytest.raises(RuntimeError, match="native write failed"):
        server.step({}, None, 1)
    assert host.faulted and session.faulted                            # an uncertain write is never retried
    with pytest.raises(RuntimeError, match="uncertain"):
        server.step({}, None, 1)
    assert server.handle({"cmd": "close"})["status"] == "closed"      # the host's own close, then its result
