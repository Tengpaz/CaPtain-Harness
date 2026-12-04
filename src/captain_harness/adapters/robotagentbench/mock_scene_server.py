"""A CPU double of the RobotAgentBench scene server (`scene_server.py`): the same lines over a synthetic scene.

It lets the harness side of the full stack (scene client, arm drivers, facade, the CaP-X adapter) run end to end on a
CPU: RGB-D frames with a pinhole calibration, measured joints and base, a wrist force pulse on grasp contact, the
private result and the object truth. Its physics is `mock_source.MockScene` behind the per-interval session calls the
real server makes (begin_control, apply, advance, after_physics, finish_control). It is not the benchmark, and its
frames are flat regions, not renders.

`RabScene` launches it (port and token come from its environment), or by hand:
``python -m captain_harness.adapters.robotagentbench.mock_scene_server``. The line loop itself (`scene_loop.py`) is
the one the GPU server runs.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from .bridge import validate_base
from .contract import (
    BASE_NAMES,
    BASE_YAW_FIELD,
    GRIPPER_JOINTS,
    DEFAULT_JOINT_LIMITS,
    GRIPPER_OPEN_RAD,
    JOINT_ORDER,
    JOINT_UNITS,
    LEFT_ARM,
    RIGHT_ARM,
)
from .kinematics import RobotModel, load_robot_model
from .mock_source import MockScene, MockSession
from .scene_loop import ROBOT_DIR_ENV, episode_kind, listen, no_progress_timeout, serve_stdio
from .twin import TRUNK_JOINTS

HFOV_RAD = math.radians(80.0)
DEFAULT_CAMERA_SIZE = (64, 48)
# optical axes (x right, y down, z forward) in the robot's base_link (x forward, y left, z up)
OPTICAL_IN_BASE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# fixed camera mounts of the double (the real ones ride on head_link2 and the gripper bases)
CAMERA_MOUNTS = {"head": (0.08, 0.0, 1.20), "left": (0.35, -0.15, 0.95), "right": (0.35, 0.15, 0.95)}
WRIST_PITCH_RAD = math.radians(45.0)       # wrist cameras look forward and down
WALL_DEPTH_M = 4.0                 # the wall the head camera faces: behind everything that stands in the room
# each object as the box it stands in: half the footprint, and the height above its standing position
# (the head camera is 1.2 m up: the tops of these are below it, so their top faces are seen)
OBJECT_SHAPE = {"cup": (0.05, 0.12), "white_cup": (0.05, 0.12), "coffee_machine": (0.10, 0.22), "vase": (0.06, 0.18)}


def synthetic_robot_model() -> RobotModel:
    """A small model with the benchmark's body and joint names, not its geometry: for machines without a checkout."""
    def inertial() -> str:
        return '<inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>'

    quats = ["1 0 0 0", "0.5 -0.5 -0.5 0.5", "0.5 0.5 0.5 -0.5", "0 0 -0.70710678 0.70710678",
             "0 0 -0.70710678 0.70710678", "-0.70710678 0.70710678 0 0", "0.70710678 0.70710678 0 0"]

    def arm(side: str, first: int) -> str:
        names = [f"idx{first + i}_arm_{side}_joint{i}" for i in range(1, 8)]
        opening = ""
        for k, (name, quat) in enumerate(zip(names, quats), start=1):
            opening += (f'<body name="arm_{side}_link{k}" pos="0 {"-0.2" if k in (2, 4, 7) else "0"} 0" quat="{quat}">'
                        f'{inertial()}<joint name="{name}" type="hinge" axis="0 0 1" range="-3.14 3.14" limited="true"/>')
        return (opening + f'<body name="gripper_{side}_base_link" pos="0 0 0">{inertial()}'
                f'<body name="gripper_{side}_center_link" pos="0 0 0.14" quat="-0.70710678 0 0 0.70710678">{inertial()}'
                f'<site name="gripper_{side}_center_link" size=".001"/></body></body>' + "</body>" * 7)

    left, right = [f"idx{20 + i}_arm_l_joint{i}" for i in range(1, 8)], [f"idx{60 + i}_arm_r_joint{i}" for i in range(1, 8)]
    head = (f'<body name="head_link1" pos="0 -0.4 0">{inertial()}<joint name="idx11_head_joint1" type="hinge" '
            f'axis="0 0 1" range="-1.5 1.5" limited="true"/><body name="head_link2" pos="0 0 0.05">{inertial()}'
            f'<joint name="idx12_head_joint2" type="hinge" axis="0 0 1" range="-0.3 0.5" limited="true"/></body></body>')
    xml = ('<mujoco model="synthetic_g1_like"><compiler angle="radian"/><option gravity="0 0 0"/><worldbody>'
           '<body name="base_link"><site name="base_link" size=".001"/>'
           f'<body name="body_link1" pos="0 0 0.6">{inertial()}<joint name="idx01_body_joint1" type="slide" '
           f'axis="0 0 1" range="0 0.5" limited="true"/>'
           f'<body name="body_link2" pos="0.1 0 0">{inertial()}<joint name="idx02_body_joint2" type="hinge" '
           f'axis="0 0 1" range="0 1.5" limited="true"/>{head}'
           f'<body name="arm_base_link" pos="0 -0.3 0">{inertial()}'
           f'<body name="arm_l_base_link" pos="0 0.02 0">{inertial()}{arm("l", 20)}</body>'
           f'<body name="arm_r_base_link" pos="0 -0.02 0">{inertial()}{arm("r", 60)}</body>'
           '</body></body></body></body></worldbody></mujoco>')
    groups = [("idx01_body_joint1", "idx02_body_joint2"), ("idx11_head_joint1", "idx12_head_joint2"), left, right]
    contract = {
        "model": "robot_arm_kinematics.xml",
        "arms": {"left": left, "right": right},
        "tcp": {s: {"site": f"gripper_{s}_center_link", "parent_T_tcp": np.eye(4).tolist()} for s in "lr"},
        "state_joints": [{"name": n, "unit": JOINT_UNITS[n], "limits": list(DEFAULT_JOINT_LIMITS[n])}
                         for group in groups for n in group],       # the benchmark's stated limits, as its contract has them
    }
    return RobotModel(xml=xml, contract=contract)


def _rotation_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_y(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class MockSceneServer:
    """One synthetic episode behind the scene lines."""

    def __init__(self) -> None:
        self.session: MockSession | None = None

    def configure(self, init: Mapping[str, Any]) -> None:
        if self.session is not None:
            raise ValueError("the episode of this server is already set")
        options = dict(init.get("options") or {})
        # as the GPU server: the benchmark's exported robot model from the environment RabScene sets
        robot_dir = options.get("robot_dir") or os.environ.get(ROBOT_DIR_ENV)
        self.robot = load_robot_model(os.path.expandvars(str(robot_dir))) if robot_dir else synthetic_robot_model()
        self.limits = {**DEFAULT_JOINT_LIMITS, **self.robot.limits()}   # what the model states wins
        size = options.get("camera_size") or DEFAULT_CAMERA_SIZE
        self.size = (int(size[0]), int(size[1]))
        hfov = float(options.get("hfov_deg", math.degrees(HFOV_RAD)))     # a narrow field of view makes far pixels dense
        if not 5.0 <= hfov <= 150.0:
            raise ValueError("hfov_deg must be between 5 and 150")
        self.hfov = math.radians(hfov)
        self.scene = MockScene(seed=int(init.get("seed", 0)), joint_limits={n: self.limits[n] for n in JOINT_ORDER})
        self.session = MockSession(self.scene)
        # a room the benchmark ends by its own no-progress timeout, answering with the result of an OpenEnd control
        # session; without the option, a task that settles a success flag
        self.room = dict(options.get("room") or {})
        self.room_score, self.room_progress_time, self.terminal = 0, 0.0, None
        if self.room:
            timeout = float(self.room.get("no_progress_timeout_s", 2.0))
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("room.no_progress_timeout_s must be positive")
            self.room["no_progress_timeout_s"] = timeout
            self.session.room = SimpleNamespace(dispatch=SimpleNamespace(timeout=timeout))   # as the GPU session's room
        self.cameras = {mount: {"depth": True} for mount in CAMERA_MOUNTS}
        for name, camera in (init.get("cameras") or {}).items():
            if name not in CAMERA_MOUNTS:
                raise ValueError(f"the scene has head, left and right cameras, not {name!r}")
            self.cameras[name] = {"depth": bool(camera.get("depth", True))}
        self.held = {name: self.scene.joints[name] for name in JOINT_ORDER}
        self.previous_base = (0.0, 0.0)
        self.episode_id = f"mock-scene-{int(init.get('seed', 0))}"

    # ------------------------------------------------------------------ state
    def _arm(self, names: Sequence[str], jaw: str, force: np.ndarray | None) -> dict[str, Any]:
        joints = self.scene.joints
        return {"q": np.array([joints[n] for n in names]), "dq": np.zeros(len(names)),
                "opening": float(joints[jaw] / GRIPPER_OPEN_RAD), "wrist_force_base": force}

    def state(self, wrist_forces: Mapping[str, np.ndarray] | None = None) -> dict[str, Any]:
        base = self.scene.base_state()
        position, yaw = base["position_world_m"], float(base[BASE_YAW_FIELD])
        base_in_world = np.eye(4)
        base_in_world[:3, :3] = _rotation_z(yaw)
        base_in_world[:3, 3] = position
        return {"time_s": self.session.clock.current_time, "control_index": self.session.control_index,
                "joints": dict(self.scene.joints), "base": base, "robot_base_in_world": base_in_world,
                "arms": {"left": self._arm(LEFT_ARM, GRIPPER_JOINTS[0], (wrist_forces or {}).get("left")),
                         "right": self._arm(RIGHT_ARM, GRIPPER_JOINTS[1], (wrist_forces or {}).get("right"))},
                "finished": self.result()["status"] != "running"}

    def camera_pose(self, camera: str) -> np.ndarray:
        pose = np.eye(4)
        if camera == "head":       # rides at the head: turns with the measured head yaw, rises with the torso
            yaw = self.scene.joints["idx11_head_joint1"]
            pose[:3, :3] = _rotation_z(yaw) @ OPTICAL_IN_BASE
            pose[:3, 3] = np.array(CAMERA_MOUNTS["head"]) + [0.0, 0.0, self.scene.joints["idx01_body_joint1"] - 0.2]
        else:
            pose[:3, :3] = _rotation_y(WRIST_PITCH_RAD) @ OPTICAL_IN_BASE
            pose[:3, 3] = CAMERA_MOUNTS[camera]
        return pose

    def intrinsics(self) -> np.ndarray:
        """Pinhole intrinsics with the GPU server's convention: the principal point at half the image size."""
        width, height = self.size
        focal = 0.5 * width / math.tan(self.hfov / 2.0)
        return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])

    # ------------------------------------------------------------------ one control interval
    def _check(self, targets: Mapping[str, Any], base: Sequence[float] | None, trunk: Mapping[str, Any] | None) -> None:
        names = ("left", "right")
        for arm, command in targets.items():
            if arm not in names:
                raise ValueError(f"unknown arm {arm!r}")
            q = np.asarray(command["q"], float).reshape(-1)
            joints = LEFT_ARM if arm == "left" else RIGHT_ARM
            if len(q) != len(joints):
                raise ValueError(f"{arm}: expected {len(joints)} joint targets")
            for name, value in zip(joints, q):
                low, high = self.limits[name]
                if not low <= value <= high:
                    raise ValueError(f"{name} target outside its limits")
            opening = float(command.get("open", self.scene.joints[GRIPPER_JOINTS[names.index(arm)]] / GRIPPER_OPEN_RAD))
            if not 0.0 <= opening <= 1.0:
                raise ValueError(f"{arm}: jaw opening is a fraction in [0, 1]")
        if base is not None:
            validate_base(dict(zip(BASE_NAMES, (float(base[0]), float(base[1])))), dict(zip(BASE_NAMES, self.previous_base)))
        for name, value in (trunk or {}).items():
            if name not in TRUNK_JOINTS:
                raise ValueError(f"{name!r} is not a trunk joint (torso lift, waist, head)")
            low, high = self.limits[name]
            if not low <= float(value) <= high:
                raise ValueError(f"{name} target outside its limits")

    def _apply(self, targets: Mapping[str, Any], trunk: Mapping[str, Any] | None) -> None:
        for arm, command in targets.items():
            joints, jaw = (LEFT_ARM, GRIPPER_JOINTS[0]) if arm == "left" else (RIGHT_ARM, GRIPPER_JOINTS[1])
            self.held.update({name: float(value) for name, value in zip(joints, np.asarray(command["q"], float))})
            self.held[jaw] = GRIPPER_OPEN_RAD * float(command.get("open", self.scene.joints[jaw] / GRIPPER_OPEN_RAD))
        for name, value in (trunk or {}).items():
            self.held[name] = float(value)

    def _tick(self, base: Sequence[float] | None) -> dict[str, Any]:
        """One 20 Hz control interval through the session, as the benchmark's bridge runs it."""
        if self.result()["status"] != "running":
            raise ValueError("the episode no longer accepts actions")
        actual = self.scene.base_state()
        forward, yaw_rate = (0.0, 0.0) if base is None else (float(base[0]), float(base[1]))
        velocity = actual["linear_velocity_world_m_s"] + actual["angular_velocity_world_rad_s"]
        interval = self.session.begin_control({"xy": actual["position_world_m"][:2], "yaw": actual[BASE_YAW_FIELD]},
                                              command_vw=(forward, yaw_rate), base_velocity=velocity)
        self.scene.apply_action(dict(self.held), dict(zip(BASE_NAMES, (forward, yaw_rate))))
        self.scene.chunk_events = []
        for _ in range(interval["substeps"]):
            self.session.after_physics(self.scene.advance(1 / interval["physics_hz"]))
        self.session.finish_control(completed_substeps=interval["substeps"])
        self.previous_base = (forward, yaw_rate)
        forces = {}
        for event in self.scene.chunk_events:      # a grasp contact loads the right wrist along its approach axis
            if event["event"] == "grasp_contact":
                forces["right"] = np.array([0.0, 0.0, -float(event.get("force_n", 0.0))])
        return self.state(forces)

    # ------------------------------------------------------------------ commands
    def step(self, targets: Mapping[str, Any], base: Sequence[float] | None, ticks: int,
             trunk: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._check(targets, base, trunk)
        self._apply(targets, trunk)
        state = self.state()
        for _ in range(max(0, int(ticks))):
            state = self._tick(base)
            if state["finished"]:
                break
        return state

    def navigate(self, rows: Sequence[Sequence[float]]) -> int:
        executed = 0
        for forward, yaw_rate in rows:
            self._check({}, (forward, yaw_rate), None)
            if self._tick((forward, yaw_rate))["finished"]:
                executed += 1
                break
            executed += 1
        return executed

    def frames(self, names: Sequence[str]) -> dict[str, dict[str, Any]]:
        out = {}
        for name in names:
            if name not in self.cameras:
                raise ValueError(f"no camera {name!r}: the scene has {', '.join(self.cameras)}")
            rgb, depth = self.render(name)
            out[name] = {"rgb": rgb, "depth": depth if self.cameras[name]["depth"] else None,
                         "intrinsics": self.intrinsics(), "optical_in_robot_base": self.camera_pose(name)}
        return out

    def render(self, camera: str) -> tuple[np.ndarray, np.ndarray]:
        """Flat regions: a wall, the floor seen from the camera's height, the objects in front of the head camera."""
        width, height = self.size
        focal = self.intrinsics()[1, 1]
        light = self.scene.lighting
        wall = np.array([205, 203, 192]) * light
        floor = np.array([152, 121, 96]) * light
        rgb = np.empty((height, width, 3), np.uint8)
        depth = np.full((height, width), WALL_DEPTH_M, np.float32)
        camera_height = self.camera_pose(camera)[2, 3]
        cy = self.intrinsics()[1, 2]
        for row in range(height):       # below the optical axis the ray meets the floor, above it the far wall
            below = math.atan((row - cy) / focal)
            if below > 0.0:
                depth[row, :] = min(WALL_DEPTH_M, camera_height / math.tan(below))
                rgb[row, :, :] = floor
            else:
                rgb[row, :, :] = wall
        if camera == "head":
            self._draw_objects(rgb, depth)
        return rgb, depth

    def _draw_objects(self, rgb: np.ndarray, depth: np.ndarray) -> None:
        """The objects as the boxes they stand in, through the head camera's own pose: a ray per pixel, the nearest face
        of each box, its colour and its depth along the optical axis. A top face is lit from above; the floor and the
        wall behind show wherever no box is nearer."""
        width, height = self.size
        k = self.intrinsics()
        columns, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        rays = np.stack([(columns - k[0, 2]) / k[0, 0], (rows - k[1, 2]) / k[1, 1], np.ones_like(columns)], axis=-1)
        pose = self.camera_pose("head")                       # optical frame in base_link
        base = self.scene.base
        c, s = math.cos(base["yaw"]), math.sin(base["yaw"])
        world_from_base = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        origin = np.asarray(pose[:3, 3], float) + [base["x"], base["y"], 0.0]
        directions = rays @ pose[:3, :3].T @ world_from_base.T     # row vectors: optical -> base_link -> world
        directions = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
        for name, item in sorted(self.scene.objects.items()):
            if item["held"]:
                continue
            half, tall = OBJECT_SHAPE[name]
            low = np.asarray(item["position"], float) - [half, half, 0.0]
            high = low + [2.0 * half, 2.0 * half, tall]
            entry, exit_ = (low - origin) / directions, (high - origin) / directions
            near = np.minimum(entry, exit_).max(axis=-1)
            far = np.maximum(entry, exit_).min(axis=-1)
            visible = (far > np.maximum(near, 0.0)) & (near > 0.0) & (near < depth)
            if not visible.any():
                continue
            points = origin + near[visible, None] * directions[visible]           # world
            in_base = (points - [base["x"], base["y"], 0.0]) @ world_from_base
            in_optical = (in_base - pose[:3, 3]) @ pose[:3, :3]
            top = np.abs(points[:, 2] - high[2]) < 1e-9
            colour = np.asarray(item["color"], float) * self.scene.lighting
            shades = np.where(top[:, None], colour * 1.3, colour)
            rgb[visible] = np.clip(shades, 0, 255).astype(np.uint8)
            depth[visible] = in_optical[:, 2]

    def result(self) -> dict[str, Any]:
        task = self.scene.task_state()
        if self.room:
            return self._room_result(task)
        return {"status": "finished" if self.scene.ended else "running", "success": bool(task["completed"]),
                "progress": task["progress"], "termination": self.scene.termination()}

    def _room_result(self, task: Mapping[str, Any]) -> dict[str, Any]:
        """The result of an OpenEnd control session: points, and an evaluation the benchmark settles only once its
        no-progress timeout has ended the room; an attempt closed before that is incomplete."""
        picked, placed = "cup_picked" in self.scene.latched, bool(task["completed"])
        score = int(picked) + int(placed)                        # a point per verified stage
        now = self.session.clock.current_time
        if score > self.room_score:
            self.room_score, self.room_progress_time = score, now
        idle = now - self.room_progress_time
        if self.terminal is None and idle > self.room["no_progress_timeout_s"]:
            self.terminal = {"total_score": self.room_score, "elapsed_s": now, "no_progress_s": idle,
                             "termination_reason": "no_score_increase_timeout",
                             "scoreboard": {"cup_picked": {"score": int(picked), "success": picked},
                                            "cup_placed": {"score": int(placed), "success": placed}}}
        stopped = self.scene.ended and not placed                 # the double's safety stop: a collision
        status = ("error" if self.session.faulted or stopped else "finished" if self.terminal is not None
                  else "incomplete" if self.session.closed else "running")
        return {"status": status, "evaluation_valid": self.terminal is not None,
                "episode_id": self.session.episode_id, "step": self.session.control_index,
                "termination_reason": self.terminal["termination_reason"] if self.terminal is not None else None,
                "native_outcome": self.terminal,
                "last_native_frame": {"outcome": {"total_score": self.room_score, "no_progress_s": idle}},
                "error": None}

    def hand_geometry(self) -> dict[str, Any]:
        """The GPU server's reading, as the double's default hand would give it: pads on the TCP's x, 2 mm inside the
        fingers' inner faces, the pad centre 1.2 cm behind the tip."""
        out = {}
        for side, arm, jaw in (("l", "left", GRIPPER_JOINTS[0]), ("r", "right", GRIPPER_JOINTS[1])):
            fraction = self.scene.joints[jaw] / GRIPPER_OPEN_RAD
            reach = 0.04 * fraction + 0.002                 # the pad centre's distance from the TCP's centre line
            pads = {}
            for part, sign in (("inner", -1.0), ("outer", 1.0)):    # a 4 mm pad, 4 cm wide, 2.4 cm tall
                near, far = sorted((sign * (reach - 0.002), sign * (reach + 0.002)))
                pads[part] = {"centre_tcp_m": [sign * reach, 0.0, 0.038],
                              "min_tcp_m": [near, -0.02, 0.026], "max_tcp_m": [far, 0.02, 0.05]}
            out[arm] = {"jaw_open_fraction": fraction, "closing_axis_tcp": [1.0, 0.0, 0.0],
                        "pad_separation_m": 2.0 * reach, "pads": pads, "basis": "the double's default hand"}
        return out

    def objects(self) -> dict[str, dict[str, Any]]:
        out = {}
        for name, item in self.scene.objects.items():
            pose = np.eye(4)
            pose[:3, 3] = item["position"]
            out[name] = {"pose": pose}
        return out

    def init_reply(self) -> dict[str, Any]:
        robot = {"kinematics_xml": self.robot.xml, "contract": dict(self.robot.contract),
                 "self_primitives": dict(self.robot.self_primitives) if self.robot.self_primitives else None}
        cameras = {name: {"depth": c["depth"], "intrinsics": self.intrinsics(),
                          "optical_in_robot_base": self.camera_pose(name)} for name, c in self.cameras.items()}
        return {"control_hz": 20, "episode_id": self.episode_id, "instruction": self.scene.instruction,
                "context": self.scene.context, "robot": robot, "hand": self.hand_geometry(),
                "episode": {**episode_kind(self.result()), "no_progress_timeout_s": no_progress_timeout(self.session)},
                "native_output": None,
                "limits": {n: list(self.limits[n]) for n in JOINT_ORDER},
                "base_limits": {"max_abs": [0.18, 0.25], "max_acceleration": [0.12, 0.30]}, "cameras": cameras,
                "state": self.state()}

    def handle(self, message: Mapping[str, Any]) -> Any:
        command = message.get("cmd")
        if command == "init":
            return self.init_reply()
        if command == "read":
            return self.state()
        if command == "step":
            return self.step(message.get("targets") or {}, message.get("base"), int(message.get("ticks", 1)),
                             message.get("trunk"))
        if command == "set_targets":
            self._check(message.get("targets") or {}, None, None)
            self._apply(message.get("targets") or {}, None)
            return None
        if command == "navigate":
            return self.navigate(message.get("rows") or [])
        if command == "frames":
            return self.frames(message.get("names") or [])
        if command == "result":
            return self.result()
        if command == "objects":
            return self.objects()
        if command == "hand":
            return self.hand_geometry()
        if command == "close":
            self.session.close()
            return self.result()
        raise ValueError(f"unknown command {command!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """Serve one episode, exit (one episode per process): on the loopback port the environment names, or with
    `--transport stdio` on this process's own stdin and stdout, as the GPU server can in the benchmark's container."""
    parser = argparse.ArgumentParser(description="the CPU double of the RobotAgentBench scene server")
    parser.add_argument("--transport", choices=("socket", "stdio"), default="socket")
    args = parser.parse_args(argv)
    if args.transport == "stdio":
        return 0 if serve_stdio(MockSceneServer, sys.stdin.buffer, sys.stdout.buffer) else 3
    return 0 if listen(MockSceneServer) else 3


if __name__ == "__main__":
    sys.exit(main())
