"""The line loop of a RobotAgentBench scene server: the GPU server and its CPU double share it.

Token, `init`, then one reply per command, over a loopback socket (`listen`) or over the server's own stdin and stdout
(`serve_stdio`). A refused command is answered with its reason (the host reads it; a model never does), and `close` ends
the loop. Inside the benchmark's Isaac Sim Python the harness is not installed, so when this file is loaded by path
there it imports the codec by path too and nothing else from the package.

A server object has `configure(init)`, `init_reply()` and `handle(message)`.
"""
from __future__ import annotations

import importlib.util
import os
import socket
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping

PORT_ENV = "CAPTAIN_SCENE_PORT"
TOKEN_ENV = "CAPTAIN_SCENE_TOKEN"
ROBOT_DIR_ENV = "CAPTAIN_SCENE_ROBOT_DIR"       # where the benchmark's exported robot model is, when there is one
ACCEPT_TIMEOUT_S = 600.0

try:
    from captain_harness.adapters.robotwin2 import wire
except ImportError:      # loaded by path: the harness is a directory here, not an installed package
    _spec = importlib.util.spec_from_file_location(
        "rab_scene_wire", Path(__file__).resolve().parents[1] / "robotwin2" / "wire.py")
    wire = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(wire)


def refused(exc: BaseException) -> dict[str, Any]:
    """A refused command, with its reason: the host reads it, a model never does."""
    return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def episode_kind(result: Mapping[str, Any]) -> dict[str, Any]:
    """What the benchmark's result says of its episode, for the host. A task session settles a success flag, and the
    agent's own stop is a scored attempt. A room session (an OpenEnd scenario, a long task, Task Discovery) carries
    `native_outcome` and says itself whether its evaluation is valid: the benchmark ends a room by its own rules, and
    an attempt the agent ends before that is incomplete, with no settled score (its own control session says so). An
    OpenEnd room has points only; the other two settle a success flag next to them."""
    room, flag = "native_outcome" in result, "success" in result
    return {"benchmark_ends_it": room,
            "scored_by": "points" if room and not flag else "points and a success flag" if room
                         else "success" if flag else "unknown",
            "ended_by": "the benchmark (its own rules end a room)" if room else "the agent or the benchmark",
            "result_fields": sorted(result)}


def no_progress_timeout(session: Any) -> float | None:
    """A room session's dispatcher states its no-progress timeout in seconds of simulation time; nothing to read otherwise."""
    timeout = getattr(getattr(getattr(session, "room", None), "dispatch", None), "timeout", None)
    return float(timeout) if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) else None


class Pipe:
    """One bidirectional stream out of two: what the harness wrote, and where it reads. The benchmark's own agents reach
    its worker over the container's stdin and stdout; the same pipes carry the scene lines when the container has no
    network (its own container command gives it none)."""

    def __init__(self, read_stream, write_stream) -> None:
        self._read, self._write = read_stream, write_stream

    def read(self, size: int):
        return self._read.read(size)

    def write(self, payload) -> None:
        self._write.write(payload)

    def flush(self) -> None:
        self._write.flush()

    def close(self) -> None:
        for stream in (self._read, self._write):
            try:
                stream.close()
            except OSError:
                pass


class FdWriter:
    """Binary frames on a raw descriptor, each written whole. The benchmark's private pipe to its client is a text
    stream that the harness must neither use nor close, so the codec writes on a duplicate of its descriptor."""

    def __init__(self, fd: int) -> None:
        self._fd = fd

    def write(self, payload) -> None:
        view = memoryview(payload)
        while view:
            view = view[os.write(self._fd, view):]

    def flush(self) -> None:
        pass


def serve(stream, server, *, token: bool = True) -> bool:
    """Token, `init`, then one reply per command. Returns after `close` was answered (False: refused or EOF). Without a
    token the first message is `init` itself: no acknowledgement either."""
    if token:
        if wire.recv(stream).get("token") != os.environ.get(TOKEN_ENV, ""):
            wire.send(stream, {"ok": False, "error": "refused"})
            return False
        wire.send(stream, {"ok": True})
    try:
        init = wire.recv(stream)
        if init.get("cmd") != "init":
            raise ValueError("the first command must be init")
        server.configure(dict(init))
        reply = {"ok": True, "result": server.init_reply()}
    except Exception as exc:  # noqa: BLE001
        reply = refused(exc)
    wire.send(stream, reply)
    if not reply["ok"]:
        return False
    while True:
        try:
            message = wire.recv(stream)
        except EOFError:
            return False
        try:
            reply = {"ok": True, "result": server.handle(message)}
        except Exception as exc:  # noqa: BLE001
            reply = refused(exc)
        wire.send(stream, reply)
        if message.get("cmd") == "close":
            return True


def serve_stdio(server_factory: Callable[[], Any], read_stream, write_stream) -> bool:
    """The same loop over the server's own pipes. No token: a pipe is not reachable from outside the two processes."""
    return serve(Pipe(read_stream, write_stream), server_factory(), token=False)


def listen(server_factory: Callable[[], Any]) -> bool:
    """Build the server, listen on the loopback port the environment names, serve one episode, return."""
    server = server_factory()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", int(os.environ.get(PORT_ENV, "0"))))
        listener.listen(1)
        listener.settimeout(ACCEPT_TIMEOUT_S)
        sys.stderr.write(f"{type(server).__name__} listening on 127.0.0.1:{listener.getsockname()[1]}\n")
        sys.stderr.flush()
        connection, _ = listener.accept()
        with connection, connection.makefile("rwb") as stream:
            return serve(stream, server)
