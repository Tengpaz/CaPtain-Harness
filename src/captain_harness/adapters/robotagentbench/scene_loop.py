"""The line loop of a RobotAgentBench scene server: the GPU server and its CPU double share it.

Token, `init`, then one reply per command. A refused command is answered with its reason (the host reads it; a model
never does), and `close` ends the loop. Inside the benchmark's Isaac Sim Python the harness is not installed, so when
this file is loaded by path there it imports the codec by path too and nothing else from the package.

A server object has `configure(init)`, `init_reply()` and `handle(message)`.
"""
from __future__ import annotations

import importlib.util
import os
import socket
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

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


def serve(stream, server) -> bool:
    """Token, `init`, then one reply per command. Returns after `close` was answered (False: refused or EOF)."""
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
