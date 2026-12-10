#!/usr/bin/env python3
"""The toolchain preflight receipt the driver requires for `--runtime-tool-contract`, made on this host.

eval/transfer/run_episode.sh passes `--runtime-tool-contract python-runtime/v1`, and scripts/react_episode.py refuses
to start without FRESH_ENV_PREFLIGHT_PATH naming a receipt that `validate_preflight_receipt` accepts: the bash and
python3 the episode's tools will use actually executed in the episode's sandbox, the workspace's `robot.py` imported,
and the persistent python session worker started.  The training pipeline's own producer (CaPtain rl/toolchain_preflight.py)
only knows a bubblewrap sandbox; a job container (and this box) whose /proc is hidepid=invisible cannot mount bwrap's
fresh /proc, so here CAPTAIN_SANDBOX=user selects the same permission sandbox the episode itself will use, and the
checks run inside it.

    scripts/rab_preflight.py --harness <checkout> [--contract python-runtime/v1] [--student-python <python>] \
        [--sandbox user|bwrap] [--out runs/preflight/receipt.json]

Exit 0 and a receipt with "ok": true; exit 2 and a receipt naming what failed in "environment_error".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

SCHEMA_VERSION = "harness-toolchain-preflight/v1"
RUNTIME_CONTRACT = "code-mode-runtime/v2"
PYTHON_RUNTIME_CONTRACT = "python-runtime/v1"


def probe(harness: Path, contract: str, *, sandbox_kind: str, student_python: str | None) -> dict:
    harness = harness.resolve()
    sys.path.insert(0, str(harness / "src"))
    from captain_harness.react.sandbox import Sandbox
    from captain_harness.react.toolchain_probe import (
        REQUIRED_EXECUTABLES_BY_CONTRACT, SHELL_EXECUTABLES, environment_error, preflight_fingerprint,
        probe_executable, probe_python_worker, probe_student_runtime, run_probe_command,
    )
    from captain_harness.react.unified_exec import SessionManager, child_environment

    required = REQUIRED_EXECUTABLES_BY_CONTRACT[contract]
    receipt = {"schema_version": SCHEMA_VERSION, "runtime_tool_contract": contract,
               "hostname": socket.gethostname().split(".")[0], "checked_at": time.time(), "ok": False,
               "required_executables": list(required), "executables": {},
               "sandbox": {"enabled": False}, "workspace_import": {"ok": False},
               "path_environment": {name: os.environ.get(name) for name in ("PATH", "HOME", "SHELL")}}
    manager = None
    try:
        with tempfile.TemporaryDirectory(prefix="captain-preflight-") as directory:
            episode = Path(directory)
            workspace = episode / "workspace"
            workspace.mkdir()
            stub = harness / "src/captain_harness/server/robot.py"
            shutil.copyfile(stub, workspace / "robot.py")
            if sandbox_kind == "user":
                sandbox = Sandbox.detect(workspace, hidden_dirs=[episode], user=True, uid=65534)
            else:
                sandbox = Sandbox.detect(workspace, hidden_dirs=[episode], require=True)
            receipt["sandbox"] = {"enabled": sandbox.enabled, "kind": sandbox.kind,
                                  "binary": sandbox.bwrap, "uid": sandbox.user_uid,
                                  "shell": "/bin/bash", "login": True}
            env = child_environment(os.environ, {"ROBOT_SERVER_URL": "http://127.0.0.1:1/not-a-service"})
            if sandbox.user_uid is not None:
                env["HOME"] = str(workspace)
                env["TMPDIR"] = "/tmp"
            manager = SessionManager(sandbox=sandbox, env=env, default_cwd=workspace)
            for name in [n for n in SHELL_EXECUTABLES if n in required]:
                check = probe_executable(manager, name)
                receipt["executables"][name] = check
                if not check["ok"]:
                    receipt["environment_error"] = environment_error(name, check, source="tool_preflight")
                    return receipt
            if "node" in required:
                receipt["environment_error"] = {"schema_version": "harness-environment-error/v1",
                                                "code": "required_executable_unavailable", "source": "tool_preflight",
                                                "verified": True, "details": {"executable": "node",
                                                "reason": "this producer does not resolve node; use the training pipeline's producer"}}
                return receipt
            command = """python3 - <<'CAPTAIN_IMPORT_PROBE'
import io, json
from unittest.mock import patch
payload = {"manifest": {"capabilities": [{"name": "observe", "argument_order": [], "arguments_schema": {"required": []}}]}}
def offline_manifest(*args, **kwargs):
    return io.BytesIO(json.dumps(payload).encode())
with patch("urllib.request.urlopen", side_effect=offline_manifest):
    import robot
    assert robot.capabilities() == ["observe"]
    assert callable(robot.observe)
print("CAPTAIN_WORKSPACE_IMPORT_OK")
CAPTAIN_IMPORT_PROBE"""
            result = run_probe_command(manager, command)
            passed = result["exit_code"] == 0 and "CAPTAIN_WORKSPACE_IMPORT_OK" in result["output"].splitlines()
            receipt["workspace_import"] = {"ok": passed, "exit_code": result["exit_code"],
                                           "source_sha256": hashlib.sha256(stub.read_bytes()).hexdigest(),
                                           "network": "urllib.request.urlopen replaced by in-memory manifest"}
            if not passed:
                receipt["environment_error"] = {"schema_version": "harness-environment-error/v1",
                                                "code": "robot_stub_import_failed", "source": "tool_preflight",
                                                "verified": True, "details": result}
                return receipt
            if contract == PYTHON_RUNTIME_CONTRACT:
                from captain_harness.server.python_session import OFFLINE_PROBE_STARTUP

                worker = probe_python_worker(sandbox, env, receipt["executables"]["python3"]["resolved"],
                                             startup=OFFLINE_PROBE_STARTUP)
                receipt["python_worker"] = worker
                if not worker["ok"]:
                    receipt["environment_error"] = {"schema_version": "harness-environment-error/v1",
                                                    "code": "python_session_unavailable", "source": "tool_preflight",
                                                    "verified": True, "details": worker}
                    return receipt
                if student_python:
                    from captain_harness.server.python_session import STUDENT_RUNTIME_CELLS

                    student = probe_student_runtime(sandbox, env, str(student_python), startup=OFFLINE_PROBE_STARTUP,
                                                    cells=STUDENT_RUNTIME_CELLS)
                    receipt["student_runtime"] = {"python": str(student_python), "ok": student["ok"],
                                                  "versions": student["versions"], "cells": student["cells"],
                                                  "worker_ok": bool(student["worker"].get("ok")), "error": student["error"]}
                    if not student["ok"]:
                        receipt["environment_error"] = {"schema_version": "harness-environment-error/v1",
                                                        "code": "student_runtime_unavailable", "source": "tool_preflight",
                                                        "verified": True, "details": receipt["student_runtime"]}
                        return receipt
            receipt["ok"] = True
            receipt["fingerprint"] = preflight_fingerprint(receipt)
            return receipt
    except Exception as exc:  # noqa: BLE001 - reported in the receipt
        receipt["environment_error"] = {"schema_version": "harness-environment-error/v1",
                                        "code": "sandbox_preflight_failed", "source": "tool_preflight", "verified": True,
                                        "details": {"error": f"{type(exc).__name__}: {exc}"}}
        return receipt
    finally:
        if manager is not None:
            manager.close_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harness", type=Path, required=True, help="the checkout holding src/captain_harness")
    parser.add_argument("--contract", choices=(RUNTIME_CONTRACT, PYTHON_RUNTIME_CONTRACT), default=PYTHON_RUNTIME_CONTRACT)
    parser.add_argument("--student-python", default=None,
                        help="also verify this pinned student interpreter (persistent session, its libraries, SDK failure result)")
    parser.add_argument("--sandbox", choices=("user", "bwrap"), default=None,
                        help="how the episode's tools are isolated [CAPTAIN_SANDBOX=user selects the permission sandbox]")
    parser.add_argument("--out", type=Path, default=None, help="write the receipt here as well as to stdout")
    args = parser.parse_args(argv)
    sandbox_kind = args.sandbox or ("user" if os.environ.get("CAPTAIN_SANDBOX") == "user" else "bwrap")
    receipt = probe(args.harness, args.contract, sandbox_kind=sandbox_kind, student_python=args.student_python)
    text = json.dumps(receipt, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0 if receipt["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
