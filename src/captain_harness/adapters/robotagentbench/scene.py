"""Harness side of the RobotAgentBench scene: one scene-server process, reached over a loopback socket.

The scene server owns the benchmark's admitted episode. On the GPU machine (`scene_server.py`, under the benchmark's
Isaac Sim Python, in its container or not) it applies joint and base targets for one 20 Hz control interval at a time
through the benchmark's own session, renders RGB-D with the camera calibration at a control boundary, reads a wrist
contact force, and hands the benchmark's private result to the host. On a CPU (`mock_scene_server.py`) a synthetic
scene speaks the same lines. RabScene is the client; `sim_driver.ArmDriver` is what each arm's XR1FacadeEnv talks to.

Transport: a loopback TCP socket with a token, framed like every scene server (`robotwin2/wire.py`: numpy arrays as
dtype, shape and bytes). A pipe passed to the server would not cross a container boundary; a published loopback port
does. The server is launched by the operator's command from the backend config and learns port and token from its
environment, or it is already running and the config says where.

The episode is the launch the scene server admitted, and that is fixed when the server starts: `scene.launch_argv` names
it. A task list renders one config for all its episodes, so a task's `rab_launch` replaces `$ROBOTAGENTBENCH_LAUNCH` in
that command for its episode (one prepared launch per episode: the benchmark's initial state is a saved configuration,
and the harness's seed selects nothing here). `init` repeats the launch, and the GPU server refuses an init that names
another one. `scene.launch_argv` carries operator variables, rendered once per run by `eval/transfer/render_config.py`,
and a few the harness resolves when it launches the server for one episode (the launch, the output directory, the robot
model, the port and the token: `EPISODE_VARIABLES`, written without braces so that the renderer leaves them).

What travels here is more than the benchmark's official policy observation (depth, camera calibration, a wrist
force, object truth for the host-only audit): that is the declared input set of this backend, see docs/harness.md.
"""
from __future__ import annotations

import os
import re
import secrets
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from captain_harness.adapters.robotwin2 import wire
from .kinematics import RobotModel

from .scene_loop import PORT_ENV, ROBOT_DIR_ENV, TOKEN_ENV  # noqa: E402  (names shared with the servers)

STARTUP_TIMEOUT_S = 600.0     # Isaac Sim takes minutes to come up
ATTEMPT_S = 2.0               # one connection window of `_await`; the process is checked between two
ARMS = ("left", "right")


OUTPUT_ENV = "CAPTAIN_SCENE_OUTPUT"                # a fresh directory for the benchmark's own episode output
NATIVE_OUTPUT_PREFIX = "capx-native-"
LAUNCH_ENV = "ROBOTAGENTBENCH_LAUNCH"              # the episode's prepared launch: a task's rab_launch, else the operator's
LAUNCH_PLACEHOLDER = re.compile(r"\$\{?" + LAUNCH_ENV + r"\}?(?![A-Za-z0-9_])")   # either spelling, as the command has it
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
# resolved when the server is launched, not when the config is rendered; a template writes them without braces
EPISODE_VARIABLES = {LAUNCH_ENV: "the episode's prepared launch (give the task a rab_launch, or set the variable)",
                     OUTPUT_ENV: "set by the harness from scene.output",
                     ROBOT_DIR_ENV: "set by the harness from robotagentbench.root",
                     PORT_ENV: "the port the harness listens on", TOKEN_ENV: "the token the harness authenticates with"}
SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")   # as the benchmark's own client filters a worker's environment


def _without_credentials(env: Mapping[str, str]) -> dict[str, str]:
    """The harness's environment without its credentials: they belong to the harness and the policy, never to the
    process that drives the robot, which here runs the benchmark's own code."""
    return {key: value for key, value in env.items() if not any(marker in key.upper() for marker in SECRET_MARKERS)}


class RabScene:
    """The scene of one episode, reached over a socket."""

    def __init__(self, config: Mapping, task: Mapping, *, seed: int, log_path: Path | None = None,
                 robot_dir: Path | None = None) -> None:
        self.config = config
        self.task = task
        scene = config["scene"]
        self.control_frequency = int(config["control"]["control_frequency_hz"])
        self.primary = config.get("primary_arm", "right")
        launch = os.path.expandvars(str(task["rab_launch"])) if task.get("rab_launch") else None
        launch_env = {}
        if robot_dir is not None:      # the GPU server reads the robot model from there and states it back at init
            launch_env[ROBOT_DIR_ENV] = str(Path(robot_dir).resolve())
        if scene.get("output"):        # the benchmark insists on a fresh output directory of its own
            launch_env[OUTPUT_ENV] = str(Path(os.path.expandvars(str(scene["output"]))).resolve()
                                         / f"{NATIVE_OUTPUT_PREFIX}{os.getpid()}-{int(time.time() * 1000) % 1_000_000:06d}")
        self._stream, self._process = self._connect(scene, log_path, launch_env, launch)
        # the scene knows its own cameras (head, left, right); which of them the harness uses is the config's business
        cameras = {}
        for cam in config["cameras"].values():
            cameras[str(cam["scene_camera"])] = {"depth": bool(cam.get("depth", True))}
        info = self.rpc("init", launch=launch, seed=int(seed), cameras=cameras,
                        options=dict(scene.get("options") or {}))
        robot = info["robot"]
        self.robot = RobotModel(xml=robot["kinematics_xml"], contract=robot["contract"],
                                self_primitives=robot.get("self_primitives"))
        self.limits = {str(k): (float(v[0]), float(v[1])) for k, v in info["limits"].items()}
        base = info.get("base_limits") or {}
        self.max_abs = tuple(float(v) for v in base.get("max_abs", (0.18, 0.25)))
        self.max_acceleration = tuple(float(v) for v in base.get("max_acceleration", (0.12, 0.30)))
        self.control_frequency = int(info.get("control_hz", self.control_frequency))
        self.camera_info = {str(name): frame for name, frame in info["cameras"].items()}   # by scene camera
        self.episode_id = info.get("episode_id", "")
        self.instruction = str(info.get("instruction") or "")
        self.context = str(info.get("context") or "")       # the benchmark's public task context (official input)
        self.hand = info.get("hand")            # the scene's reading of both hands' pads (host-only; None without one)
        self.state = info["state"]
        self._frames_cache: tuple[float, dict] | None = None

    # ------------------------------------------------------------------ transport
    @staticmethod
    def _connect(scene: Mapping, log_path: Path | None, launch_env: Mapping[str, str] | None = None,
                 launch: str | None = None):
        if scene.get("connect"):        # an operator-started server: it admitted the launch it was started with
            where = scene["connect"]
            host, port = str(where.get("host", "127.0.0.1")), int(where["port"])
            token = os.environ.get(str(where.get("token_env", TOKEN_ENV)), "")
        else:
            command = [str(value) for value in scene["launch_argv"]]
            launch_env = dict(launch_env or {})
            if launch is not None and not any(LAUNCH_PLACEHOLDER.search(value) for value in command):
                raise ValueError(f"the task names rab_launch {launch!r}, but scene.launch_argv does not use "
                                 f"${LAUNCH_ENV}: every episode would run the launch of the rendered config")
            if launch is not None:
                launch_env[LAUNCH_ENV] = launch          # the task's launch, where the operator's variable was
            host, port = "127.0.0.1", int(scene.get("port", 0)) or _free_port()
            token = os.environ.get(TOKEN_ENV) or secrets.token_hex(16)
            env = {**_without_credentials(os.environ), **launch_env, PORT_ENV: str(port), TOKEN_ENV: token}
            argv = [_expand(value, env) for value in command]
            unset = sorted({m.group(1) or m.group(3) for value in argv for m in _VARIABLE.finditer(value)})
            if unset:
                raise ValueError("scene.launch_argv names variables that are not set: " + "; ".join(
                    f"${name} ({EPISODE_VARIABLES[name]})" if name in EPISODE_VARIABLES
                    else f"${{{name}}} (an operator's variable: render the config, or set it)" for name in unset))
            log = open(log_path, "ab") if log_path else subprocess.DEVNULL
            try:
                process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
            finally:
                if log is not subprocess.DEVNULL:
                    log.close()                     # the child keeps its own copy of the descriptor
            stream = _await(host, port, process, log_path)
            _authenticate(stream, token)
            return stream, process
        stream = _open(host, port, STARTUP_TIMEOUT_S)
        _authenticate(stream, token)
        return stream, None

    def rpc(self, cmd: str, **kwargs):
        """One request, one reply. A refused command raises with the server's reason; the reply never reaches the model."""
        wire.send(self._stream, {"cmd": cmd, **kwargs})
        reply = wire.recv(self._stream)
        if not reply.get("ok"):
            raise RuntimeError(f"robotagentbench scene {cmd}: {reply.get('error')}\n{reply.get('traceback', '')}")
        return reply.get("result")

    # ------------------------------------------------------------------ state and control
    @property
    def world_to_base(self) -> np.ndarray:
        """World from the robot's base_link, at the last read state (the base moves: re-read after navigating)."""
        return np.linalg.inv(np.asarray(self.state["robot_base_in_world"], float))

    @property
    def bases(self) -> dict[str, np.ndarray]:
        """Both arms share one base: identity for each, in the frame the facade works in."""
        return {arm: np.eye(4) for arm in ARMS}

    def read(self) -> dict[str, Any]:
        self.state = self.rpc("read")
        return self.state

    def step(self, targets: Mapping[str, Mapping], base: Sequence[float] | None = None, ticks: int = 1,
             trunk: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Advance `ticks` control intervals. Each arm named in `targets` gets new joint and jaw targets
        ({"q": [7], "open": fraction}); the others hold theirs, the trunk (torso lift, waist, head) holds its last
        targets or gets `trunk` (native joint name -> value), and `base` is (forward m/s, yaw rate rad/s)."""
        self.state = self.rpc("step", targets=dict(targets), base=None if base is None else [float(base[0]), float(base[1])],
                              ticks=int(ticks), trunk=None if trunk is None else {str(k): float(v) for k, v in trunk.items()})
        self._frames_cache = None
        return self.state

    def set_target(self, arm: str, q, opening: float) -> None:
        self.rpc("set_targets", targets={arm: {"q": np.asarray(q, float), "open": float(opening)}})

    def navigate(self, rows: Sequence[Sequence[float]]) -> int:
        """Execute base-velocity rows (forward m/s, yaw rate rad/s), one control interval each, arms and trunk held.
        Returns the rows executed; fewer means the episode ended under them. The state is read back afterwards: the
        robot_base frame has moved."""
        executed = int(self.rpc("navigate", rows=[[float(r[0]), float(r[1])] for r in rows]))
        self.read()
        return executed

    def frames(self, names: Sequence[str]) -> dict[str, dict]:
        key = self.state["time_s"]
        if self._frames_cache is not None and self._frames_cache[0] == key and all(n in self._frames_cache[1] for n in names):
            return self._frames_cache[1]
        raw = self.rpc("frames", names=list(names))
        if self._frames_cache is not None and self._frames_cache[0] == key:
            raw = {**self._frames_cache[1], **raw}
        self._frames_cache = (key, raw)
        return raw

    # ------------------------------------------------------------------ host-only
    def result(self) -> dict[str, Any]:
        """The benchmark's private result (host side only)."""
        return dict(self.rpc("result"))

    def objects(self) -> dict[str, dict]:
        """Object truth in the world frame for the hidden audit, when the scene offers it."""
        return dict(self.rpc("objects"))

    def hand_geometry(self) -> dict | None:
        """Both hands' finger pads in their TCP frames at the jaw's present opening, as the scene reads them (host-only)."""
        return self.rpc("hand")

    def close(self) -> None:
        try:
            self.rpc("close")
        except Exception:  # noqa: BLE001 - closing is best effort
            pass
        try:
            self._stream.close()
        except OSError:
            pass
        if self._process is not None:
            try:
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _open(host: str, port: int, timeout_s: float) -> object:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=max(1.0, deadline - time.monotonic()))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(None)
            return sock.makefile("rwb")
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def _expand(value: str, env: Mapping[str, str]) -> str:
    """`os.path.expandvars` over the environment the server is given: ${VAR}, ${VAR:-default} and $VAR. A variable that
    is set nowhere stays as written, so that the caller can name it."""
    def sub(match: re.Match) -> str:
        found = env.get(match.group(1) or match.group(3))
        if found is not None:
            return found
        return match.group(2) if match.group(2) is not None else match.group(0)

    return _VARIABLE.sub(sub, value)


def _await(host: str, port: int, process: subprocess.Popen | None, log_path: Path | None = None,
           timeout_s: float = STARTUP_TIMEOUT_S):
    """Wait for the server the harness started. `_open` retries on its own until its deadline, so it gets one window at
    a time here and the process is checked between two: a server that ended says so at once, not ten minutes later."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return _open(host, port, min(ATTEMPT_S, max(0.1, deadline - time.monotonic())))
        except OSError:
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"the scene server exited with code {process.returncode} before it listened"
                                   + _log_tail(log_path))
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def _log_tail(log_path: Path | None, limit: int = 2000) -> str:
    """The end of the server's log, for the error an operator reads: a refusal says why there."""
    try:
        if log_path is None:
            return ""
        with open(log_path, "rb") as stream:
            stream.seek(max(0, os.path.getsize(log_path) - limit))
            tail = stream.read().decode("utf-8", "replace").strip()
    except OSError:
        return ""
    return f":\n{tail}" if tail else ""


def _authenticate(stream, token: str) -> None:
    wire.send(stream, {"token": token})
    reply = wire.recv(stream)
    if not reply.get("ok"):
        raise RuntimeError("the scene server refused the token")
