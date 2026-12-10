"""Harness side of the RobotAgentBench scene: one scene-server process, reached over a socket or over its own pipes.

The scene server owns the benchmark's admitted episode. On the GPU machine (`scene_server.py`, under the benchmark's
Isaac Sim Python, in its container or not) it applies joint and base targets for one 20 Hz control interval at a time
through the benchmark's own session, renders RGB-D with the camera calibration at a control boundary, reads a wrist
contact force, and hands the benchmark's private result to the host. On a CPU (`mock_scene_server.py`) a synthetic
scene speaks the same lines. RabScene is the client; `sim_driver.ArmDriver` is what each arm's XR1FacadeEnv talks to.

Transport (`scene.transport`), framed like every scene server (`robotwin2/wire.py`: numpy arrays as dtype, shape and
bytes):
- `socket` (the default): a loopback TCP port with a token, for a server on the harness's own network.
- `stdio`: the server's own stdin and stdout, as the benchmark's agents reach its worker. Its own container command
  gives the worker no network, so this is the transport inside that container; no token, because a pipe is not
  reachable from outside the two processes.
`scene.transport` is the client's side of it; the command names the server's (`--transport stdio`, which the container
launcher passes itself).
The server is launched by the operator's command from the backend config, or it is already running and the config says
where (`scene.connect`).

The same launch rule carries the second way to connect the stack (`scene.lines: "benchmark"`, worker_scene.py): there
the command starts the benchmark's own worker, and this client speaks its lines instead; `launch_command` below builds
that command too.

The episode is the launch the scene server admitted, and that is fixed when the server starts: `scene.launch_argv` names
it. A task list renders one config for all its episodes, so a task's `rab_launch` replaces `$ROBOTAGENTBENCH_LAUNCH` in
that command for its episode (one prepared launch per episode: the benchmark's initial state is a saved configuration,
and the harness's seed selects nothing here). `init` repeats the launch, and the GPU server refuses an init that names
another one. `scene.launch_argv` carries operator variables, rendered once per run by `eval/transfer/render_config.py`,
and a few the harness resolves when it launches the server for one episode (the launch, the output directory, the robot
model, the port and the token: `EPISODE_VARIABLES`, written without braces so that the renderer leaves them).

What travels here is more than the benchmark's official policy observation (depth, camera calibration, a wrist force):
that is the declared input set of this backend, see docs/harness.md. The benchmark's private result stays on the host:
`record_result` keeps it in the episode directory, which the sandbox does not see.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from captain_harness.adapters.robotwin2 import wire
from .kinematics import RobotModel

from .scene_loop import PORT_ENV, ROBOT_DIR_ENV, TOKEN_ENV, Pipe  # noqa: E402  (names shared with the servers)

STARTUP_TIMEOUT_S = 600.0     # Isaac Sim takes minutes to come up
ATTEMPT_S = 2.0               # one connection window of `_await`; the process is checked between two
ARMS = ("left", "right")
HARNESS_LINES, BENCHMARK_LINES = "harness", "benchmark"
LINES = (HARNESS_LINES, BENCHMARK_LINES)   # scene.lines: the harness's own scene server, or the benchmark's own worker


OUTPUT_ENV = "CAPTAIN_SCENE_OUTPUT"                # a fresh directory for the benchmark's own episode output
RECEIPT_ENV = "CAPTAIN_SCENE_RECEIPT"              # where the launcher states the run it started (worker_scene.py)
NATIVE_OUTPUT_PREFIX = "capx-native-"
LAUNCH_ENV = "ROBOTAGENTBENCH_LAUNCH"              # the episode's prepared launch: a task's rab_launch, else the operator's
LAUNCH_PLACEHOLDER = re.compile(r"\$\{?" + LAUNCH_ENV + r"\}?(?![A-Za-z0-9_])")   # either spelling, as the command has it
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
# resolved when the server is launched, not when the config is rendered; a template writes them without braces
EPISODE_VARIABLES = {LAUNCH_ENV: "the episode's prepared launch (give the task a rab_launch, or set the variable)",
                     OUTPUT_ENV: "set by the harness from scene.output",
                     RECEIPT_ENV: "set by the harness, next to where it keeps the benchmark's result",
                     ROBOT_DIR_ENV: "set by the harness from robotagentbench.root",
                     PORT_ENV: "the port the harness listens on", TOKEN_ENV: "the token the harness authenticates with"}
SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")   # as the benchmark's own client filters a worker's environment


GPU_WAIT_ENV = "CAPTAIN_WAIT_FREE_GPU"   # seconds: where the card is shared with work that is not the harness's, the
                                         # simulator is started once the card is free by the rule below [0: no waiting]
GPU_MIN_FREE_ENV = "CAPTAIN_GPU_MIN_FREE_MB"   # with ROBOTAGENTBENCH_ALLOW_SHARED_GPU=YES for the scene: the card counts as
                                         # free while the other processes on it leave this much of its memory [0: nobody else]


def card_free(index: int | None, run=subprocess.run) -> tuple[bool, int, int]:
    """(free by the rule, other processes on the card, MiB they leave free): nobody else on it, or - where the
    operator approved a shared card for the scene and named a margin - the others leaving that much of its memory."""
    asked = ["--id", str(index)] if index is not None else []
    try:
        done = run(["nvidia-smi", *asked, "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                   capture_output=True, text=True, timeout=30)
        others = [line for line in done.stdout.splitlines() if line.strip()]
        if done.returncode != 0:
            return False, -1, -1
        if not others:
            return True, 0, -1
        margin = float(os.environ.get(GPU_MIN_FREE_ENV) or 0)
        if margin <= 0 or os.environ.get("ROBOTAGENTBENCH_ALLOW_SHARED_GPU") != "YES":
            return False, len(others), -1
        free = run(["nvidia-smi", *asked, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                   capture_output=True, text=True, timeout=30)
        total, used = (float(value) for value in free.stdout.strip().split(",")[:2])
        return free.returncode == 0 and total - used >= margin, len(others), int(total - used)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False, -1, -1


def wait_free_gpu(index: int | None, seconds: float, sleep=time.sleep, clock=time.monotonic, run=subprocess.run) -> bool:
    """Whether the GPU is free by the rule of ``card_free``, waited for up to ``seconds``.

    The benchmark admits a GPU only when nobody else holds it (more than 32 MiB in its memory, a kernel running).
    Where the card is shared with work that is not the harness's, that refusal costs episodes: on the RTX 4090 box
    (2026-12-11) another job took the card while an episode ran, and the six episodes queued after it each failed to
    start in 26 s; it later took the card again 23 s after it looked free, and six waits of 480 s ran out. A job of
    this installation that shares the card (the operator's approval, ROBOTAGENTBENCH_ALLOW_SHARED_GPU) and names a
    margin (CAPTAIN_GPU_MIN_FREE_MB) starts beside what leaves that much memory. The simulator of a closed episode is
    gone by then (the client waited for its exit), so a process listed is somebody else's. A reading that could not
    be taken counts as held."""
    if seconds <= 0:
        return True
    deadline = clock() + seconds
    while True:
        free, _others, _left = card_free(index, run)
        if free:
            return True
        if clock() >= deadline:
            return False
        sleep(15)


def _without_credentials(env: Mapping[str, str]) -> dict[str, str]:
    """The harness's environment without its credentials: they belong to the harness and the policy, never to the
    process that drives the robot, which here runs the benchmark's own code."""
    return {key: value for key, value in env.items() if not any(marker in key.upper() for marker in SECRET_MARKERS)}


def lines_of(scene: Mapping) -> str:
    """Which lines the backend config means (`scene.lines`, `harness` unless stated): the harness's own scene server,
    or the benchmark's own worker (`worker_scene.py`). The command has to agree: `scripts/rab_scene_launch.py serve`
    takes `--lines`, and a config whose two differ would start one and speak the other."""
    lines = scene.get("lines", "harness")
    if lines not in LINES:
        raise ValueError(f"scene.lines is {lines!r}, not one of {', '.join(map(repr, LINES))}")
    argv = [str(value) for value in scene.get("launch_argv") or []]
    if "--lines" in argv:
        index = argv.index("--lines")
        stated = argv[index + 1] if index + 1 < len(argv) else None
        if stated != lines:
            raise ValueError(f"scene.lines is {lines!r}, but scene.launch_argv names --lines {stated!r}: the process "
                             "started would not be the one spoken to")
    return lines


def launch_command(scene: Mapping, launch_env: Mapping[str, str], launch: str | None = None) -> tuple[list[str], dict[str, str]]:
    """The command of the scene's process and the environment it is given: the operator's variables (rendered into
    the config, or set in this process), the episode's launch where the command names `$ROBOTAGENTBENCH_LAUNCH`, and
    whatever the caller resolved for it (`launch_env`). The harness's credentials are left out. A variable that is set
    nowhere is named, so that the operator sees which."""
    command = [str(value) for value in scene["launch_argv"]]
    launch_env = dict(launch_env or {})
    if launch is not None and not any(LAUNCH_PLACEHOLDER.search(value) for value in command):
        raise ValueError(f"the task names rab_launch {launch!r}, but scene.launch_argv does not use "
                         f"${LAUNCH_ENV}: every episode would run the launch of the rendered config")
    if launch is not None:
        launch_env[LAUNCH_ENV] = launch          # the task's launch, where the operator's variable was
    env = {**_without_credentials(os.environ), **launch_env}
    argv = [_expand(value, env) for value in command]
    unset = sorted({m.group(1) or m.group(3) for value in argv for m in _VARIABLE.finditer(value)})
    if unset:
        raise ValueError("scene.launch_argv names variables that are not set: " + "; ".join(
            f"${name} ({EPISODE_VARIABLES[name]})" if name in EPISODE_VARIABLES
            else f"${{{name}}} (an operator's variable: render the config, or set it)" for name in unset))
    return argv, env


class RabScene:
    """The scene of one episode, reached over its server's lines."""

    def __init__(self, config: Mapping, task: Mapping, *, seed: int, log_path: Path | None = None,
                 robot_dir: Path | None = None, result_path: Path | None = None) -> None:
        self.config = config
        self.task = task
        scene = config["scene"]
        self.control_frequency = int(config["control"]["control_frequency_hz"])
        self.primary = config.get("primary_arm", "right")
        self._log_path, self._result_path = log_path, result_path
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
        self.episode = dict(info.get("episode") or {})   # success flag or points, and who ends it (host-only)
        self.native_output = info.get("native_output")   # where the benchmark's own output of this run goes
        self.state = info["state"]
        self._frames_cache: tuple[float, dict] | None = None

    def _ended(self) -> str:
        """Why the lines ended, when the harness started the server: its exit, and the end of its log."""
        if self._process is None:
            return ""
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            return ""
        return f"\nthe scene server exited with code {self._process.returncode}" + _log_tail(self._log_path)

    # ------------------------------------------------------------------ transport
    @staticmethod
    def _connect(scene: Mapping, log_path: Path | None, launch_env: Mapping[str, str] | None = None,
                 launch: str | None = None):
        if scene.get("connect"):        # an operator-started server: it admitted the launch it was started with
            where = scene["connect"]
            host, port = str(where.get("host", "127.0.0.1")), int(where["port"])
            token = os.environ.get(str(where.get("token_env", TOKEN_ENV)), "")
            stream = _open(host, port, STARTUP_TIMEOUT_S)
            _authenticate(stream, token)
            return stream, None
        port, token = int(scene.get("port", 0)) or _free_port(), os.environ.get(TOKEN_ENV) or secrets.token_hex(16)
        argv, env = launch_command(scene, {**(launch_env or {}), PORT_ENV: str(port), TOKEN_ENV: token}, launch)
        with contextlib.ExitStack() as stack:      # the child keeps its own copy of the descriptor
            log = stack.enter_context(open(log_path, "ab")) if log_path else subprocess.DEVNULL
            if scene.get("transport") == "stdio":
                for name in (PORT_ENV, TOKEN_ENV):  # no port and no token: the pipe is the transport
                    env.pop(name, None)
                process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
                return Pipe(process.stdout, process.stdin), process
            wait = float(os.environ.get(GPU_WAIT_ENV) or 0)
            if wait > 0:
                asked = os.environ.get("ROBOTAGENTBENCH_GPU")     # the nvidia-smi index of this job's GPU, as rab_in_job sets it
                if not wait_free_gpu(int(asked) if asked and asked.isdigit() else None, wait):
                    raise RuntimeError(f"another process still holds the GPU after {wait:.0f} s ({GPU_WAIT_ENV}): the "
                                       "benchmark admits a GPU only when nobody else does")
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
        stream = _await("127.0.0.1", port, process, log_path)
        _authenticate(stream, token)
        return stream, process

    def rpc(self, cmd: str, **kwargs):
        """One request, one reply. A refused command raises with the server's reason; the reply never reaches the model."""
        wire.send(self._stream, {"cmd": cmd, **kwargs})
        try:
            reply = wire.recv(self._stream)
        except EOFError as exc:
            raise RuntimeError(f"robotagentbench scene {cmd}: the scene server closed its lines" + self._ended()) from exc
        if not reply.get("ok"):
            # the server's reason is the exception, and it may end in a receipt; its traceback is the host's, in the log
            sys.stderr.write(f"robotagentbench scene {cmd} refused:\n{reply.get('traceback', '')}")
            raise RuntimeError(f"robotagentbench scene {cmd}: {reply.get('error')}")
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

    def navigation(self) -> dict[str, Any] | None:
        """The benchmark's read-only explored map of the control step the scene rests on (scene_server.navigation); None
        where there is none. What of it the agent gets is the adapter's business."""
        return self.rpc("navigation")

    # ------------------------------------------------------------------ host-only
    def result(self) -> dict[str, Any]:
        """The benchmark's private result (host side only)."""
        return dict(self.rpc("result"))

    def record_result(self, stage: str) -> dict[str, Any]:
        """The benchmark's private result, read now and kept host-side under `stage` ("at_finish": when the episode
        ended for the harness; "at_close": after the session was closed). A task settles a success flag; a room the
        benchmark ends settles its evaluation only when the benchmark ended it."""
        result = self.result()
        self._keep_result(stage, result)
        return result

    def _keep_result(self, stage: str, result: Mapping[str, Any]) -> None:
        keep_result(self._result_path, stage, self.episode_id, result)

    def objects(self) -> dict[str, dict]:
        """Object truth in the world frame for the hidden audit, when the scene offers it."""
        return dict(self.rpc("objects"))

    def hand_geometry(self) -> dict | None:
        """Both hands' finger pads in their TCP frames at the jaw's present opening, as the scene reads them (host-only)."""
        return self.rpc("hand")

    def close(self) -> None:
        try:
            self._keep_result("at_close", dict(self.rpc("close")))   # what the benchmark says once its session closed
        except Exception:  # noqa: BLE001 - closing is best effort
            pass
        try:
            self._stream.close()
        except OSError:
            pass
        if self._process is not None:
            _await_exit(self._process)
            self._prune_cache()

    def _prune_cache(self) -> None:
        """The simulator's caches of the run this episode's server wrote (about 1.1 GB): its process has exited, and the
        next run regenerates its own. An operator-started server (`scene.connect`) is not this episode's to touch."""
        from .scene_server import prune_run_cache

        try:
            freed = prune_run_cache(self.native_output or "")
        except Exception as exc:  # noqa: BLE001 - the caches are left in place, and said
            sys.stderr.write(f"robotagentbench scene: the caches of this run were left in place "
                             f"({type(exc).__name__}: {exc})\n")
            return
        if freed:
            sys.stderr.write(f"robotagentbench scene: removed {freed / 2 ** 30:.2f} GiB of simulator caches of this run\n")


def keep_result(result_path: Path | None, stage: str, episode_id: str, result: Mapping[str, Any]) -> None:
    """The benchmark's private result, kept host-side under `stage` ("at_finish", "at_close") next to the episode's
    other host-only files; the sandbox never sees that directory."""
    if result_path is None:
        return
    kept: dict[str, Any] = {}
    if result_path.exists():
        try:
            kept = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
    kept[stage] = {"episode_id": episode_id, "result": dict(result)}
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(kept, indent=2, default=str) + "\n", encoding="utf-8")


def _await_exit(process: subprocess.Popen, patience_s: tuple[float, float] = (120.0, 30.0)) -> None:
    """Let the server end as the benchmark does after `close`: its own shutdown, then the simulator's (tens of seconds),
    so that the GPU is free before the next episode. A server still there is asked by SIGTERM first, which a `docker run`
    client forwards to its container (a killed client would leave it running), and killed after."""
    try:
        process.wait(timeout=patience_s[0])
        return
    except subprocess.TimeoutExpired:
        pass
    process.terminate()
    try:
        process.wait(timeout=patience_s[1])
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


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
