"""The benchmark's own worker as the scene: the way its Codex agent is connected.

Nothing of the benchmark is replaced and nothing of the harness runs in its container. The process is the benchmark's
own worker (``robotagentbench.model_examples.native_worker``, started by scripts/rab_scene_launch.py inside the
container command the benchmark builds for its agents), and the harness is an outside client of its lines: one JSON
line per request on the worker's stdin and stdout (``transport.py``: ``ready``, ``observe``, ``execute_actions``,
``close``). This is the second way to connect the full CaP-X stack, next to the harness's own scene server (``scene.py``,
``scene_server.py``); the backend config's ``scene.lines`` says which, ``harness`` (the default) or ``benchmark``.

`WorkerScene` is what `RabScene` is for the other way: the object `sim_driver.ArmDriver` talks to. It costs what the
benchmark's lines carry, which is its official policy observation and nothing else:

* no depth. A camera with ``depth: "mono"`` gets monocular depth estimated from its RGB (a perception service, as
  SAM3 and Molmo are: capx_episode.py); one with ``depth: false`` gets none.
* no camera calibration. The intrinsics and the pose of each camera in its link come from a file the operator
  measured once (``scene.camera_calibration_file``; scripts/rab_scene_smoke.py writes it from the stage), and the
  pose in robot_base follows the measured joints through the benchmark's public robot model (forward kinematics here).
* no joint velocities and no wrist force. The arm state reports the measured joints, their velocity as the finite
  difference between two observations, and a force of zero, the stack's convention for a scene without a force reading
  (nothing was measured, and no contact is detected): guarded moves stop on their tracking rules alone, and `release`
  opens the jaw by its bounded amount and ends with the unload unconfirmed. The model is told (capx_episode.py).
* no result before the close. The benchmark's private result is in the `closed` reply and nowhere else, so the
  builder closes the lines where the attempt ends for the harness (`record_result`), before the final flag is read.
  What kind of episode it is (a task with a success flag, or a room the benchmark ends by its own rules) is read
  from the launch file, by its schema, as the benchmark's own owner routes it.
* one render per reply. Every control interval the driver asks for is one request, where the scene server renders
  once per frame request: a long motion costs a render per step.

Nothing here has run against the benchmark's worker: its lines were read from ``runtime/action_host.py`` and are
exercised on a CPU by the input adapter's mock worker (``mock_worker.py``) and, in the opt-in tests, by the
benchmark's real session host.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from .contract import (
    BASE_EPS,
    BASE_FIELDS,
    BASE_NAMES,
    BASE_YAW_FIELD,
    GRIPPER_JOINTS,
    JOINT_ORDER,
    LEFT_ARM,
    NATIVE_JOINTS,
    RIGHT_ARM,
    RabActionChunk,
)
from .kinematics import RobotModel, load_robot_model
from .scene import (
    ARMS,
    BENCHMARK_LINES,
    LAUNCH_ENV,
    RECEIPT_ENV,
    STARTUP_TIMEOUT_S,
    _log_tail,
    keep_result,
    launch_command,
)
from .source import RabSourceError
from .transport import JsonlRabSource, SubprocessChannel
from .twin import CAMERA_LINK_BODIES, TRUNK_JOINTS

CALIBRATION_SCHEMA = "captain-rab-camera-calibration/v1"
RECEIPT_FILE = "scene_receipt.json"        # what the launcher wrote where RECEIPT_ENV names
CLOSE_TIMEOUT_S = 120.0                    # the benchmark's own close; its shutdown goes on behind the reply
EXIT_PATIENCE_S = (120.0, 30.0)            # then its worker ends (the simulator's shutdown), SIGTERM, kill
# the benchmark's launch schemas, as its own native owner routes them (`is_openend` is the coding-room schema)
ROOM_LAUNCH = "openend.coding_room.launch.v1"        # OpenEnd rooms, long tasks, Task Discovery
TASK_LAUNCH = "openend.short_task.launch.v1"         # short tasks
SELECTION_SCHEMA = "robotagentbench.restored_compact_initial_state.v1"   # its restore's receipt, which names a launch


# ---------------------------------------------------------------------- the operator's camera calibration
class LinkKinematics:
    """Forward kinematics of the benchmark's public robot model: where a link is in base_link for measured joints.
    The model is the benchmark's own (FK/IK only), so the head and the wrist camera mounts follow the trunk, the head
    and the arms exactly as the model says they do."""

    def __init__(self, xml: str) -> None:
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.joints = tuple(self.model.joint(i).name for i in range(self.model.njnt))

    def pose(self, measured: Mapping[str, float], link: str) -> np.ndarray:
        """4x4: the link's frame in base_link (column-vector convention)."""
        try:
            body = self.model.body(link).id
        except KeyError:
            raise ValueError(f"the robot model has no link {link!r} (it has {self.model.nbody - 1} links)") from None
        for name in self.joints:
            self.data.qpos[self.model.jnt_qposadr[self.model.joint(name).id]] = float(measured.get(name, 0.0))
        mujoco.mj_kinematics(self.model, self.data)
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[body]
        return pose


def _rigid(value: Any, what: str) -> np.ndarray:
    matrix = np.asarray(value, float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError(f"{what} has to be a 4x4 rigid transform")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or abs(np.linalg.det(rotation) - 1.0) > 1e-6:
        raise ValueError(f"{what} has to be a 4x4 rigid transform")
    return matrix


def png_rgb(payload: str) -> np.ndarray:
    """A base64 PNG of the benchmark's observation as an RGB uint8 image (H, W, 3)."""
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(payload, validate=True))).convert("RGB"), np.uint8)


def calibration_record(model: RobotModel, measured: Mapping[str, float], frames: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The calibration file, from what the scene server stated on the GPU machine (scripts/rab_scene_smoke.py
    --camera-file): per scene camera the image size, the intrinsics, and the optical frame in its link. That last
    one is the stage's pose of the camera relative to where the public robot model puts the link for the joints
    measured at the same time. It is a fixed transform only if the model's link frame is the simulator's: the
    first GPU run has to read it twice, at two trunk poses."""
    links = LinkKinematics(model.xml)
    cameras = {}
    for name, frame in frames.items():
        size = np.asarray(frame["rgb"]).shape
        base_from_link = links.pose(measured, CAMERA_LINK_BODIES[name])
        cameras[name] = {"resolution": [int(size[1]), int(size[0])],
                         "intrinsics": np.asarray(frame["intrinsics"], float).tolist(), "link": CAMERA_LINK_BODIES[name],
                         "optical_in_link": (np.linalg.inv(base_from_link) @ np.asarray(frame["optical_in_robot_base"], float)).tolist()}
    return {"schema": CALIBRATION_SCHEMA, "cameras": cameras,
            "basis": "read off the benchmark's stage by the harness's scene server (scripts/rab_scene_smoke.py): the camera "
                     "prim's focal length over aperture, and its world pose relative to the public robot model's link "
                     "for the joints measured at the same control boundary"}


def load_camera_calibration(path: str | None, cameras: Sequence[str], links: LinkKinematics) -> dict[str, dict[str, Any]]:
    """`scene.camera_calibration_file`, for the scene cameras the config uses. Refuses what is not stated, naming it;
    nothing is guessed, because a wrong calibration is a wrong 3D point for every pixel."""
    if not path:
        raise ValueError(f"scene.lines {BENCHMARK_LINES!r} carries no camera calibration: give scene.camera_calibration_file "
                         f"(written once by scripts/rab_scene_smoke.py --camera-file) for {', '.join(cameras)}")
    try:
        stated = json.loads(Path(os.path.expandvars(str(path))).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"scene.camera_calibration_file {path}: not readable ({type(exc).__name__}: {exc})") from exc
    entries = stated.get("cameras") if isinstance(stated, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"scene.camera_calibration_file {path}: no \"cameras\" in it")
    out = {}
    for name in cameras:
        entry = entries.get(name)
        entry = entry if isinstance(entry, dict) else {}
        missing = [key for key in ("resolution", "intrinsics", "optical_in_link") if entry.get(key) is None]
        if missing:
            raise ValueError(f"scene.camera_calibration_file {path}: camera {name!r} states no {', '.join(missing)}")
        size = np.asarray(entry["resolution"], float).reshape(-1)
        intrinsics = np.asarray(entry["intrinsics"], float)
        if (size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any() or (size != np.floor(size)).any()
                or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or intrinsics[0, 0] <= 0
                or intrinsics[1, 1] <= 0 or not np.allclose(intrinsics[2], [0.0, 0.0, 1.0])):
            raise ValueError(f"scene.camera_calibration_file {path}: camera {name!r} needs a resolution [width, height] "
                             "in pixels and a 3x3 pinhole intrinsics matrix at that resolution")
        optical = _rigid(entry["optical_in_link"], f"scene.camera_calibration_file: camera {name!r}: optical_in_link")
        link = str(entry.get("link", CAMERA_LINK_BODIES[name]))
        links.pose({}, link)           # refuses a link the robot model does not have
        out[name] = {"resolution": (int(size[0]), int(size[1])), "intrinsics": intrinsics, "link": link,
                     "optical_in_link": optical}
    return out


# ---------------------------------------------------------------------- what kind of episode the launch is
def episode_of_launch(path: str | None) -> dict[str, Any]:
    """What the benchmark's own owner makes of a launch, read from the launch file: the benchmark's restore names the
    launch in a receipt (its selection.json), and the owner reads the room-or-task from the launch's schema. The
    result itself is not in this: on these lines it is read only when they close. No launch named is no episode
    kind known."""
    episode: dict[str, Any] = {"benchmark_ends_it": False, "scored_by": "unknown", "ended_by": "unknown",
                               "result_fields": [], "launch": None, "basis": "no launch was named"}
    if path is None:
        return episode
    launch = Path(path)
    try:
        stated = json.loads(launch.read_text(encoding="utf-8"))
        if isinstance(stated, dict) and stated.get("schema") == SELECTION_SCHEMA and stated.get("launch"):
            launch = Path(stated["launch"])
            if not launch.is_absolute():
                launch = Path(path).resolve().parent / launch
            stated = json.loads(launch.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return episode          # the worker reads the same file and says so itself when it starts
    schema = stated.get("schema") if isinstance(stated, dict) else None
    task = str(stated.get("task_name")) if isinstance(stated, dict) and stated.get("task_name") is not None else None
    episode.update({"launch": str(launch), "launch_schema": schema, "task_name": task,
                    "basis": "the launch's schema and task name, as the benchmark's own owner routes them"})
    if schema == ROOM_LAUNCH:
        episode.update({"benchmark_ends_it": True, "ended_by": "the benchmark (its own rules end a room)",
                        "scored_by": "points and a success flag" if task == "task_discovery" else "points"})
    elif schema == TASK_LAUNCH:
        episode.update({"benchmark_ends_it": False, "ended_by": "the agent or the benchmark", "scored_by": "success"})
    return episode


def _base_in_world(base: Mapping[str, Any]) -> np.ndarray:
    """World from the robot's base_link, from the measured base state (the benchmark reports it in the world frame)."""
    x, y, z, w = (float(value) for value in base["orientation_world_xyzw"])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    pose = np.eye(4)
    pose[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    pose[:3, 3] = np.asarray(base["position_world_m"], float)
    return pose


def _unread(finished: bool) -> dict[str, Any]:
    return {"status": "unread", "success": None, "episode_finished": bool(finished),
            "note": "the benchmark's result is in the reply to close, and nowhere before it"}


class WorkerScene:
    """The scene of one episode behind the benchmark's own worker. The same surface as `RabScene`."""

    def __init__(self, config: Mapping, task: Mapping, *, seed: int, log_path: Path | None = None,
                 robot_dir: Path | None = None, result_path: Path | None = None) -> None:
        self.config = config
        self.task = task
        scene = config["scene"]
        if scene.get("connect"):
            raise ValueError(f"scene.lines {BENCHMARK_LINES!r} starts the benchmark's worker itself and speaks to it on its "
                             "own pipes: scene.connect is for a scene server that is already running")
        self.control_frequency = int(config["control"]["control_frequency_hz"])
        self.primary = config.get("primary_arm", "right")
        self._log_path, self._result_path = log_path, result_path
        if robot_dir is None:      # the lines carry no robot model: the camera mounts' kinematics come from the checkout
            raise ValueError(f"scene.lines {BENCHMARK_LINES!r} needs the benchmark's public robot model: give robotagentbench.root "
                             "(a checkout, from which the model is exported as data)")
        self.robot = load_robot_model(robot_dir)
        self.links = LinkKinematics(self.robot.xml)
        # the cameras the config uses: the operator's calibration. Read before the worker starts: a missing number
        # must not cost minutes of simulator start-up
        self.calibration = load_camera_calibration(scene.get("camera_calibration_file"),
                                                   [str(cam["scene_camera"]) for cam in config["cameras"].values()], self.links)
        launch = os.path.expandvars(str(task["rab_launch"])) if task.get("rab_launch") else None
        launch_env = {}
        if result_path is not None:       # where the launcher states the run it starts (the benchmark's own output)
            launch_env[RECEIPT_ENV] = str(Path(result_path).resolve().parent / RECEIPT_FILE)
        argv, env = launch_command(scene, launch_env, launch)
        with contextlib.ExitStack() as stack:      # the worker keeps its own copy of the log's descriptor
            log = stack.enter_context(open(log_path, "ab")) if log_path else None
            self.channel = SubprocessChannel(argv, env=env, timeout_s=STARTUP_TIMEOUT_S, stderr=log)   # the benchmark's log
        self.channel.exit_patience_s = EXIT_PATIENCE_S
        self.source = JsonlRabSource(lambda: self.channel)
        try:
            first = self.source.reset(seed)        # reads `ready`: the worker was started above, nothing starts here
            missing = sorted(set(JOINT_ORDER) - set(self.source.limits))
            if missing:
                raise ValueError("it stated no limits for " + ", ".join(missing))
        except (RabSourceError, TimeoutError, OSError, ValueError) as exc:
            self.channel.close()
            raise RuntimeError(f"the benchmark's worker announced no usable ready state ({exc})"
                               + _log_tail(log_path)) from exc
        try:
            self._read_ready(first, launch, launch_env)
        except Exception:
            self.channel.close()
            raise

    def _read_ready(self, first: Mapping[str, Any], launch: str | None, launch_env: Mapping[str, str]) -> None:
        """Everything the `ready` line states, with the robot's first reading."""
        self.limits = dict(self.source.limits)
        self.max_abs, self.max_acceleration = tuple(self.source.max_abs), tuple(self.source.max_acceleration)
        self.max_steps = int(self.source.max_steps)
        self.control_frequency = int(self.source.contract.get("control_hz", self.control_frequency))
        self.episode_id = self.source.episode_id
        self.instruction = str(first.get("instruction") or "")
        self.context = str(first.get("context") or "")       # the benchmark's public task context (official input)
        self.hand = None                                    # no hand geometry is on the lines (the scene server reads it)
        self.episode = episode_of_launch(launch or os.environ.get(LAUNCH_ENV))
        self.native_output = self._receipt(launch_env).get("output")
        self.state: dict[str, Any] = {}
        self._images: dict[str, np.ndarray] = {}
        self._absorb(first)
        self.camera_info = {}
        for name, cal in self.calibration.items():
            self._image(name)                     # decodes, and refuses an image the calibration does not fit
            self.camera_info[name] = {"depth": False, "resolution": list(cal["resolution"]), "link": cal["link"],
                                      "intrinsics": cal["intrinsics"], "optical_in_link": cal["optical_in_link"],
                                      "optical_in_robot_base": self._optical(cal)}
        # uncommanded joints hold what the robot measures now (inside its limits: a reading on the far side of one by
        # a rounding error must not refuse the first step)
        self.held = {name: min(max(float(first["joints"][name]), self.limits[name][0]), self.limits[name][1])
                     for name in JOINT_ORDER}
        self._previous_base = (0.0, 0.0)           # the benchmark attaches only to a settled base

    def _receipt(self, launch_env: Mapping[str, str]) -> dict[str, Any]:
        try:
            stated = json.loads(Path(launch_env[RECEIPT_ENV]).read_text(encoding="utf-8"))
        except (KeyError, OSError, ValueError):
            return {}
        return dict(stated) if isinstance(stated, dict) else {}

    # ------------------------------------------------------------------ measured state
    def _state(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        joints = {name: float(observation["joints"][name]) for name in NATIVE_JOINTS}
        base = observation["base_state"]
        step, previous = int(observation["step"]), self.state or None

        def arm(arm_name: str, names: Sequence[str], jaw: str) -> dict[str, Any]:
            q = np.array([joints[name] for name in names], float)
            # the lines carry no joint velocities: the measured displacement since the previous observation, per second
            # of control interval between them (zero where nothing stepped in between)
            dq = (np.zeros(len(names)) if previous is None or step == previous["control_index"] else
                  (q - np.asarray(previous["arms"][arm_name]["q"], float))
                  / ((step - previous["control_index"]) / self.control_frequency))
            low, high = self.limits[jaw]
            return {"q": q, "dq": dq, "opening": (joints[jaw] - low) / (high - low),   # 0 closed .. 1 open, joint radians
                    "wrist_force_base": None}            # no wrist force is on the lines

        return {"time_s": float(observation["time_s"]), "control_index": step, "joints": joints,
                "base": {**{key: [float(value) for value in base[key]] for key in BASE_FIELDS},
                         BASE_YAW_FIELD: float(base[BASE_YAW_FIELD])},
                "robot_base_in_world": _base_in_world(base),
                "arms": {"left": arm("left", LEFT_ARM, GRIPPER_JOINTS[0]), "right": arm("right", RIGHT_ARM, GRIPPER_JOINTS[1])},
                "finished": self.source.finished}

    def _absorb(self, observation: Mapping[str, Any]) -> None:
        """The observation of a reply is the state at its control boundary; the images decoded from the previous one
        are stale."""
        self._observation = dict(observation)
        self.state = self._state(observation)
        self._images = {}

    @property
    def world_to_base(self) -> np.ndarray:
        """World from the robot's base_link, at the last read state (the base moves: re-read after navigating)."""
        return np.linalg.inv(np.asarray(self.state["robot_base_in_world"], float))

    @property
    def bases(self) -> dict[str, np.ndarray]:
        """Both arms share one base: identity for each, in the frame the facade works in."""
        return {arm: np.eye(4) for arm in ARMS}

    def read(self) -> dict[str, Any]:
        """The state at the last control boundary. It costs no request: between two chunks the benchmark's simulation
        does not advance, so the observation of the last reply is the measured state."""
        return self.state

    # ------------------------------------------------------------------ commands
    def _command(self, targets: Mapping[str, Any], trunk: Mapping[str, Any] | None) -> dict[str, float]:
        """The 20 commanded joints: arms and jaws from the request, everything else at its held target."""
        command = dict(self.held)
        for arm_name, value in (targets or {}).items():
            if arm_name not in ARMS:
                raise ValueError(f"unknown arm {arm_name!r}")
            names, jaw = (LEFT_ARM, GRIPPER_JOINTS[0]) if arm_name == "left" else (RIGHT_ARM, GRIPPER_JOINTS[1])
            q = np.asarray(value.get("q", [command[name] for name in names]), float).reshape(-1)
            if len(q) != len(names) or not np.isfinite(q).all():
                raise ValueError(f"{arm_name}: expected {len(names)} finite joint targets")
            low, high = self.limits[jaw]
            opening = float(value.get("open", (command[jaw] - low) / (high - low)))
            if not 0.0 <= opening <= 1.0:
                raise ValueError(f"{arm_name}: the jaw opening is a fraction in [0, 1]")
            command.update(zip(names, map(float, q)))
            command[jaw] = low + opening * (high - low)
        for name, value in (trunk or {}).items():
            if name not in TRUNK_JOINTS:
                raise ValueError(f"{name!r} is not a trunk joint (torso lift, waist, head)")
            command[name] = float(value)
        for name, target in command.items():        # as the benchmark's host checks a chunk: every target in limits
            low, high = self.limits[name]
            if not low <= target <= high:
                raise ValueError(f"Joint target outside native limits: {name}")
        return command

    def _base(self, base: Sequence[float] | None, previous: Sequence[float] | None = None) -> dict[str, float]:
        """The base command of one row, under the benchmark's rules with its contract's limits: within them, straight
        or in place, acceleration bounded, stopped before switching modes. Its own host checks every chunk again;
        this is here to name why, where its reply says only that it refused."""
        command = dict(zip(BASE_NAMES, map(float, base))) if base is not None else dict(zip(BASE_NAMES, (0.0, 0.0)))
        before = tuple(self._previous_base if previous is None else previous)
        if len(command) != len(BASE_NAMES) or not np.isfinite(list(command.values())).all():
            raise ValueError("the base command is a finite forward velocity in m/s and a yaw rate in rad/s")
        forward, yaw = command[BASE_NAMES[0]], command[BASE_NAMES[1]]
        if abs(forward) > self.max_abs[0] + 2e-7 or abs(yaw) > self.max_abs[1] + 2e-7:
            raise ValueError("Base speed exceeds the navigation limits")
        if abs(forward) > BASE_EPS and abs(yaw) > BASE_EPS:
            raise ValueError("The base drives straight or turns in place, not both")
        for name, value, earlier, acceleration in zip(BASE_NAMES, (forward, yaw), before, self.max_acceleration):
            if abs(value - earlier) > acceleration / self.control_frequency + 2e-7:
                raise ValueError(f"Base acceleration exceeds the navigation limit: {name}")
        if (abs(forward) > BASE_EPS and abs(before[1]) > BASE_EPS) or (abs(yaw) > BASE_EPS and abs(before[0]) > BASE_EPS):
            raise ValueError("Send a zero base command before switching between straight motion and turning")
        return command

    @staticmethod
    def _row(command: Mapping[str, float], base: Mapping[str, float]) -> tuple[float, ...]:
        return (*[command[name] for name in JOINT_ORDER], *[base[name] for name in BASE_NAMES])

    def _execute(self, rows: Sequence[tuple[float, ...]], what: str) -> int:
        """One chunk. The benchmark checks it in full before its first step; a refused chunk executed nothing, and
        the exception carries what was wrong (its reply says only that it refused). Returns the rows executed."""
        self._live(what)
        try:
            outcome = self.source.send_chunk(RabActionChunk(rows=tuple(rows)))
        except RabSourceError as exc:
            raise RuntimeError(f"robotagentbench worker {what}: {exc}") from exc
        if outcome.executed_rows:
            last = rows[outcome.executed_rows - 1]
            self._previous_base = (float(last[-2]), float(last[-1]))
        self._absorb(outcome.packet)
        return outcome.executed_rows

    def _live(self, what: str) -> None:
        """An action needs open lines and an episode the benchmark has not ended: said before anything else is checked."""
        if self.source.channel is None:
            raise RuntimeError(f"robotagentbench worker {what}: the episode is closed")
        if self.source.finished:
            raise RuntimeError(f"robotagentbench worker {what}: the episode no longer accepts actions")

    def step(self, targets: Mapping[str, Mapping], base: Sequence[float] | None = None, ticks: int = 1,
             trunk: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Advance `ticks` control intervals. Each arm named in `targets` gets new joint and jaw targets
        ({"q": [7], "open": fraction}); the others hold theirs, the trunk holds its last targets or gets `trunk`
        (native joint name -> value), and `base` is (forward m/s, yaw rate rad/s): one chunk of `ticks` rows."""
        self._live("step")
        try:
            command, base_command = self._command(targets, trunk), self._base(base)
        except ValueError as exc:
            raise RuntimeError(f"robotagentbench worker step: {exc}") from exc
        self.held = dict(command)
        if int(ticks) > 0:
            self._execute([self._row(command, base_command)] * int(ticks), "step")
        return self.state

    def set_target(self, arm: str, q, opening: float) -> None:
        """Hold new targets for an arm from the next step on; nothing is sent."""
        try:
            self.held = self._command({arm: {"q": np.asarray(q, float), "open": float(opening)}}, None)
        except ValueError as exc:
            raise RuntimeError(f"robotagentbench worker set_target: {exc}") from exc

    def navigate(self, rows: Sequence[Sequence[float]]) -> int:
        """Execute base-velocity rows (forward m/s, yaw rate rad/s), one control interval each, arms and trunk held.
        Returns the rows executed; fewer means the episode ended under them. The state is the reply's observation:
        the robot_base frame has moved."""
        self._live("navigate")
        try:
            velocities = [(float(row[0]), float(row[1])) for row in rows]
            previous = self._previous_base
            for forward, yaw in velocities:              # each row after the one before it, under the benchmark's rules;
                self._base((forward, yaw), previous)     # its own host checks them again and says only that it refused
                previous = (forward, yaw)
        except (TypeError, ValueError, IndexError) as exc:
            raise RuntimeError(f"robotagentbench worker navigate: {exc}") from exc
        executed = 0
        for start in range(0, len(velocities), self.max_steps):          # the benchmark's bound: rows per request
            part = velocities[start:start + self.max_steps]
            executed += self._execute([self._row(self.held, dict(zip(BASE_NAMES, value))) for value in part], "navigate")
            if executed < start + len(part):
                break
        return executed

    # ------------------------------------------------------------------ what the cameras see
    def frames(self, names: Sequence[str]) -> dict[str, dict]:
        """The cameras' images of the last observation (the benchmark renders once per reply), the operator's
        intrinsics at the image's own resolution, and the optical frame in robot_base from the measured joints."""
        out = {}
        for name in names:
            cal = self.calibration.get(name)
            if cal is None:
                raise RuntimeError(f"the scene has {', '.join(self.calibration)}, not {name!r}")
            out[name] = {"rgb": self._image(name), "depth": None, "intrinsics": cal["intrinsics"].copy(),
                         "optical_in_robot_base": self._optical(cal)}
        return out

    def _image(self, name: str) -> np.ndarray:
        if name not in self._images:
            payload = self._observation.get("images", {}).get(name)
            try:
                rgb = png_rgb(payload)
            except Exception as exc:  # noqa: BLE001 - TypeError, OSError, ValueError: say what the lines carried
                raise RuntimeError(f"the benchmark's {name} image is not a decodable PNG ({type(exc).__name__})") from exc
            size = self.calibration[name]["resolution"]
            if rgb.shape[:2] != (size[1], size[0]):
                raise RuntimeError(f"the benchmark's {name} image is {rgb.shape[1]}x{rgb.shape[0]}, but its calibration "
                                   f"states {size[0]}x{size[1]}: the intrinsics would not fit the image")
            self._images[name] = rgb
        return self._images[name]

    def _optical(self, cal: Mapping[str, Any]) -> np.ndarray:
        return self.links.pose(self.state["joints"], cal["link"]) @ cal["optical_in_link"]

    # ------------------------------------------------------------------ host-only
    def result(self) -> dict[str, Any]:
        """The benchmark's private result (host side only). On these lines it exists once the episode was closed;
        until then this says so, and whether the benchmark has ended the episode (its replies carry that flag)."""
        settled = self.source.final_result
        return dict(settled) if isinstance(settled, dict) else _unread(self.source.finished)

    def record_result(self, stage: str) -> dict[str, Any]:
        """The benchmark's private result, kept host-side under `stage`. The first call closes the episode, which is
        the only way to read a result on these lines; the builder makes it where the attempt ends for the harness,
        before the final flag is read. A later call returns what was read then."""
        result = self._settle()
        keep_result(self._result_path, stage, self.episode_id, result)
        return result

    def _settle(self) -> dict[str, Any]:
        if self.source.final_result is None and self.source.channel is not None:
            timeout, self.channel.timeout_s = self.channel.timeout_s, CLOSE_TIMEOUT_S
            try:
                self.source.close(end=False)      # the `closed` reply; the worker's own shutdown goes on behind it
            except Exception:  # noqa: BLE001 - the result is then unknown; nothing else is at stake
                pass
            finally:
                self.channel.timeout_s = timeout
        return self.result()

    def objects(self) -> dict[str, dict]:
        """Object truth in the world frame for the hidden audit, when the scene offers it (none is on the lines)."""
        return {}

    def hand_geometry(self) -> None:
        return None

    def close(self) -> None:
        try:
            keep_result(self._result_path, "at_close", self.episode_id, self._settle())
        except Exception:  # noqa: BLE001 - closing is best effort
            pass
        try:
            self.channel.close()       # what is left of the worker's own shutdown, then SIGTERM, then kill
        except Exception:  # noqa: BLE001
            pass
