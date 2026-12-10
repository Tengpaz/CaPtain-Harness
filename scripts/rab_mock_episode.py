#!/usr/bin/env python3
"""Run ONE synthetic RobotAgentBench episode (suite robotagentbench_mock) on a CPU: env server -> workspace -> python session -> loop.

    python scripts/rab_mock_episode.py --out runs/rab-mock                      # offline: a fixed program acts as the model

    POLICY_URL=... POLICY_MODEL=... CAPTAIN_API_KEY=... \\
      python scripts/rab_mock_episode.py --out runs/rab-mock --endpoint "$POLICY_URL" --model "$POLICY_MODEL"

No simulator and no GPU: the episode comes from MockRabSource (adapters/robotagentbench/mock_source.py). Everything
else is the production path: a real env-server process (budgets, receipts, calls.jsonl), the real `python` tool
(python-runtime/v1) with the real robot.py client, and the real Loop (driver/requests.jsonl, transcript.jsonl,
views.jsonl). The host-side files of this backend (hidden_rab_safety.jsonl, hidden_rab_scores.json and the env
server's own hidden_* audits) are written at finish.

Sandbox: with bwrap the episode directory is hidden from the agent exactly as in production. macOS has no bwrap, so
the script refuses to run there without --no-sandbox; that mode then relies on the backend writing nothing hidden
until the episode is over, not on a sandbox, and is for development only.

Model: `--scripted` (default, offline: SCRIPTED_TURNS) or an OpenAI-compatible chat endpoint. With an endpoint the
defaults come from the environment: POLICY_URL, POLICY_MODEL and CAPTAIN_API_KEY (or OPENAI_API_KEY) with --auth bearer;
CAPTAIN_POLICY_API, as eval/transfer/run_episode.sh reads it, for a model hosted at an API (the images a tool returns
in a user message after the tool messages; a completion budget for its reasoning tokens too). This is NOT a benchmark
result: the episode is synthetic.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from captain_harness.react.apply_patch import apply_patch  # noqa: E402
from captain_harness.react.catalog import ModelProfile, profile_for  # noqa: E402
from captain_harness.react.chat_llm import INCOMPLETE_NUDGE_TEXT, ChatCompletionsClient  # noqa: E402
from captain_harness.react.llm import ResponseResult  # noqa: E402
from captain_harness.react.loop import Loop  # noqa: E402
from captain_harness.react.python_repl import PYTHON_RUNTIME_CONTRACT_VERSION, PythonRepl, run_python_cell  # noqa: E402
from captain_harness.react.request import render_request  # noqa: E402
from captain_harness.react.sandbox import Sandbox  # noqa: E402
from captain_harness.react.tools import ToolRouter  # noqa: E402
from captain_harness.react.unified_exec import SessionManager, child_environment  # noqa: E402
from captain_harness.server import python_session  # noqa: E402
from captain_harness.server.episode_launch import (  # noqa: E402
    build_workspace, http_json, initial_image_files, inline_task_items, server_env, stop_server, wait_for_server,
)

ROOT = Path(__file__).resolve().parents[1]
SUITE = "robotagentbench_mock"

# The offline stand-in for a model: five `python` calls that exercise the input chain end to end.
SCRIPTED_TURNS: tuple[str, ...] = (
    # 1: look at the scene and the map
    "obs = observe()\n"
    "print('views:', sorted(obs['value']['views']))\n"
    "print('base:', {k: round(v, 3) for k, v in obs['value']['robot_state']['base'].items() if isinstance(v, float)})\n"
    "image(obs['value']['images'][0]); image(obs['value']['images'][3])\n"
    "obs['value']['instruction']",
    # 2: turn toward the dining table and drive there
    "print('turn:', navigate(forward_m_s=0.0, yaw_rate_rad_s=0.25, steps=97)['success'])\n"
    "drive = navigate(forward_m_s=0.18, yaw_rate_rad_s=0.0, steps=150)\n"
    "print('moved:', drive['value']['executed_distance_m'], 'base:', drive['value']['robot_after']['base_x'], drive['value']['robot_after']['base_y'])\n"
    "round(get_robot_state()['value']['robot_state']['base']['yaw'], 3)",
    # 3: a request outside the robot's limits: refused before anything is written
    "bad = navigate(forward_m_s=0.5, yaw_rate_rad_s=0.0, steps=10)\n"
    "print(bad['success'], bad['failure_category'], bad['executed'])\n"
    "bad['message'][:60]",
    # 4: close the right jaw and look again
    "grip = gripper(arm='right', opening='close', steps=25)\n"
    "again = observe()\n"
    "print('jaw after:', grip['value']['robot_after']['gripper_open_fraction'], '| context changed:', again['value']['context_changed'])\n"
    "image(again['value']['images'][2])\n"
    "grip['success']",
    # 5: end the episode
    "print(finish())",
)
SCRIPTED_FINAL_TEXT = "The cup is picked up; stopping here for this synthetic run."


class ScriptedClient:
    """Plays SCRIPTED_TURNS as `python` tool calls, then ends the turn with a message."""

    def __init__(self, turns: Sequence[str] = SCRIPTED_TURNS, final_text: str = SCRIPTED_FINAL_TEXT) -> None:
        self.turns = list(turns)
        self.final_text = final_text
        self.requests = 0
        self.bodies: list[dict[str, Any]] = []

    def respond(self, body: dict[str, Any]) -> ResponseResult:
        self.requests += 1
        self.bodies.append(body)
        if self.requests <= len(self.turns):
            items = [{"type": "custom_tool_call", "call_id": f"call_{self.requests}", "name": "python",
                      "input": self.turns[self.requests - 1]}]
        else:
            items = [{"type": "message", "id": f"msg_{self.requests}", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": self.final_text, "annotations": []}]}]
        return ResponseResult(response_id=f"resp_{self.requests}", items=items, status="completed", latency_s=0.0, attempts=1,
                              usage={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})


def start_env_server(out: Path, *, seed: int, wall_time_s: float, max_actions: int, max_tool_calls: int,
                     extra_args: Sequence[str] = ()) -> subprocess.Popen:
    """The production env server as its own process, with the synthetic source."""
    command = [sys.executable, "-m", "captain_harness.server.env_server", "--suite", SUITE, "--task-id", "0",
               "--seed", str(seed), "--output-dir", str(out), "--harness-root", str(ROOT),
               "--images-dir", str(out / "workspace" / "images"), "--max-actions", str(max_actions),
               "--max-tool-calls", str(max_tool_calls), "--wall-time", str(wall_time_s), "--receipts", *extra_args]
    return subprocess.Popen(command, cwd=str(ROOT), env=server_env(ROOT, mujoco_gl="osmesa"),
                            stdout=(out / "server.stdout").open("ab"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def drive(out: Path, info: Mapping[str, Any], *, client: Any, model: str, profile: ModelProfile, python: str, sandbox: Sandbox,
          wall_time_s: float, grace_s: float, max_actions: int, max_tool_calls: int, max_requests: int | None,
          python_cell_timeout_s: float, inline_task: bool, incomplete_nudges: int = 0,
          event_sink: Callable[[dict[str, Any]], None] | None = None, timezone: str = "Etc/UTC") -> dict[str, Any]:
    """Workspace -> persistent python session -> the real Loop -> finish. Returns the episode result (host side).

    The episode must be finished when this returns; stopping the env server is the caller's job."""
    out = Path(out)
    url = info["url"]
    started_wall, t0 = time.time(), time.monotonic()
    manifest = http_json(url + "/manifest")
    workspace = build_workspace(out, info, manifest, wall_time_s=wall_time_s, max_actions=max_actions,
                                max_tool_calls=max_tool_calls, runtime="python")
    result: dict[str, Any] = {"suite": SUITE, "synthetic_source": "mock", "task_id": 0, "seed": info.get("seed"), "model": model,
                              "driver_profile": profile.slug, "tool_mode": profile.tool_mode, "output_dir": str(out),
                              "started_wall_time": started_wall, "task": info["task"],
                              "runtime_tool_contract": PYTHON_RUNTIME_CONTRACT_VERSION, "sandbox": sandbox.enabled,
                              "inline_task": inline_task, "server_url": url}
    env = child_environment(os.environ, {"ROBOT_SERVER_URL": url})
    sessions = SessionManager(sandbox=sandbox, env=env, default_cwd=workspace, output_limit_tokens=profile.truncation_tokens,
                              spill_dir=(workspace / ".tool_output") if profile.spill_tool_output else None)
    repl = PythonRepl(sandbox=sandbox, env=env, python=python, startup=python_session.STARTUP)
    repl.start()
    router = ToolRouter(sessions=sessions, workspace=workspace, apply_patch=lambda patch: apply_patch(patch, workspace))
    router.closers.append(repl.close)
    router.allowed_tools = {"python"}   # the only tool this runtime exposes
    termination = "infrastructure_error"
    try:
        body, items = render_request(profile, model=model, workspace=workspace, prompt=python_session.PYTHON_PROMPT, timezone=timezone)
        if inline_task:
            items = inline_task_items(items, (workspace / "TASK.md").read_text(encoding="utf-8"), initial_image_files(workspace))
        deadline = t0 + wall_time_s + grace_s
        spill = (workspace / ".tool_output") if profile.spill_tool_output else None
        loop = Loop(
            client=client, body=body, history=items, router=router, profile=profile, output_dir=out / "driver",
            prompt_cache_key=f"{SUITE}-{uuid.uuid4().hex[:12]}", deadline_monotonic=deadline, max_requests=max_requests,
            compaction=True, workspace=workspace, runtime_tool_contract=PYTHON_RUNTIME_CONTRACT_VERSION,
            environment_preflight=None,   # the preflight verifies the sandbox; this CPU path has none to verify
            python_runner=lambda source: run_python_cell(source, router=router, repl=repl, timeout_s=python_cell_timeout_s,
                                                         output_limit_tokens=profile.truncation_tokens, spill_dir=spill,
                                                         deadline_monotonic=deadline),
            tool_description=python_session.tool_description(python_cell_timeout_s),
            incomplete_nudges=incomplete_nudges, incomplete_nudge_text=INCOMPLETE_NUDGE_TEXT)
        def environment_finished() -> bool:
            # polled before every model request, without a cache: an episode that ends inside a tool call must not
            # cost another model request (the benchmark counts model responses)
            try:
                return bool(http_json(url + "/health", timeout=10).get("finished"))
            except Exception:  # noqa: BLE001 - a health hiccup must not stop the loop
                return False

        loop.stop_when = environment_finished
        holder: dict[str, Any] = {}

        def run_loop() -> None:
            try:
                holder["result"] = loop.run()
            except Exception as exc:  # noqa: BLE001
                holder["error"] = f"{type(exc).__name__}: {exc}"

        thread = threading.Thread(target=run_loop, daemon=True)
        thread.start()
        thread.join(timeout=max(1.0, deadline - time.monotonic()))
        killed = thread.is_alive()
        if killed:
            router.finish_audit(complete=True)
        loop_result = holder.get("result")
        health = http_json(url + "/health")
        elapsed = time.monotonic() - t0
        if health.get("finished"):
            termination = "agent_finished"
        elif killed or health.get("expired") or elapsed >= wall_time_s:
            termination = "wall_time_exhausted"
            http_json(url + "/finish", "POST", {"note": "driver: wall budget exhausted", "source": "driver_timeout"})
        elif loop_result is not None and loop_result.termination == "completed":
            termination = "agent_stopped_without_finish"
            http_json(url + "/finish", "POST", {"note": "driver: model ended the turn without finish()", "source": "driver_exit"})
        elif loop_result is not None and loop_result.termination == "context_exhausted":
            termination = "context_exhausted"
            http_json(url + "/finish", "POST", {"note": "driver: context window exhausted", "source": "driver_exit"})
        elif loop_result is not None and loop_result.termination == "request_cap":
            termination = "request_cap_exhausted"
            http_json(url + "/finish", "POST", {"note": f"driver: {loop_result.reason}", "source": "driver_exit"})
        else:
            result["error"] = holder.get("error") or (loop_result.reason if loop_result else "loop ended without result")
            http_json(url + "/finish", "POST", {"note": f"driver: {result['error']}", "source": "driver_exit"})
        usage = dict(loop_result.usage_total) if loop_result else dict(loop.usage_total)
        usage["total_tokens"] = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        result["driver"] = {
            "requests": loop_result.requests if loop_result else None,
            "tool_calls": loop_result.tool_calls if loop_result else None,
            "usage": usage,
            "loop_termination": loop_result.termination if loop_result else ("killed_at_deadline" if killed else "error"),
            "loop_reason": loop_result.reason if loop_result else holder.get("error"),
            "final_messages": [loop_result.final_message] if loop_result and loop_result.final_message else [],
            "view_image_calls": router.view_image_calls,
            "max_context_tokens": loop_result.max_context_tokens if loop_result else None,
            "killed_at_deadline": killed, "wall_s": round(elapsed, 1), "sandbox": sandbox.enabled,
        }
        result["codex"] = result["driver"]   # the alias the other drivers write
        if router.environment_errors:
            result["environment_error"] = router.environment_errors[0]
    finally:
        repl.close()
        sessions.close_all()
    result["termination_reason"] = termination
    return result


def summarize(result: dict[str, Any], out: Path) -> dict[str, Any]:
    """Add the env server's verdict and this backend's host-only process and safety summary (host side)."""
    server: dict[str, Any] = {}
    if (out / "result.json").is_file():
        server = json.loads((out / "result.json").read_text(encoding="utf-8"))
    success = server.get("host_final_success")
    agent_finished = server.get("finish_source") == "agent"
    result.update({
        "host_final_success": success, "host_success_ever": server.get("host_success_ever"),
        "first_success_step": server.get("first_success_step"), "agent_finished": agent_finished,
        "false_finish": bool(agent_finished and success is False), "missed_finish": bool((not agent_finished) and success is True),
        "action_requests": server.get("action_requests"), "executed_actions": server.get("executed_actions"),
        "failed_actions": server.get("failed_actions"), "tool_requests": server.get("tool_requests"),
        "observation_exports": server.get("observation_exports"), "server_wall_time_s": server.get("wall_time_s"),
        "transcript": str(out / "driver" / "transcript.jsonl"),
    })
    if not server and result.get("termination_reason") != "infrastructure_error":
        result["termination_reason"] = "infrastructure_error"
    scores = out / "hidden_rab_scores.json"
    if scores.is_file():
        saved = json.loads(scores.read_text(encoding="utf-8"))
        result["rab"] = {key: saved.get(key) for key in ("process_scores", "stripped_keys", "safety")}
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="episode directory (host side; hidden from the agent with bwrap)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scripted", action="store_true", help="offline: run SCRIPTED_TURNS instead of a model (default without --endpoint)")
    p.add_argument("--endpoint", default=os.environ.get("POLICY_URL"), help="OpenAI-compatible chat base URL (default $POLICY_URL)")
    p.add_argument("--model", default=os.environ.get("POLICY_MODEL"), help="model name sent to the endpoint (default $POLICY_MODEL)")
    p.add_argument("--auth", choices=("none", "bearer"), default="bearer",
                   help="bearer: send Authorization: Bearer $CAPTAIN_API_KEY (or $OPENAI_API_KEY) when one is set")
    p.add_argument("--api-key-env", default="CAPTAIN_API_KEY", help="environment variable holding the bearer token")
    p.add_argument("--profile", default="captain", help="driver profile (request template + tool mode) to borrow")
    p.add_argument("--max-requests", type=int, default=40, help="cap on model requests (RobotAgentBench allows 200)")
    p.add_argument("--max-actions", type=int, default=150, help="physical actions per episode")
    p.add_argument("--max-tool-calls", type=int, default=600, help="perception/compute calls per episode")
    p.add_argument("--wall-time", type=float, default=1800.0)
    p.add_argument("--grace-s", type=float, default=60.0, help="extra seconds the loop may run past the wall budget")
    p.add_argument("--python-cell-timeout", type=float, default=600.0)
    p.add_argument("--max-images", type=int, default=16, help="keep only the N most recent images in the replayed history")
    p.add_argument("--max-output-tokens", type=int, default=None,
                   help="bound of one completion [4096; 16384 with CAPTAIN_POLICY_API, whose reasoning tokens count as output]")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--inline-task", action=argparse.BooleanOptionalAction, default=True,
                   help="inline TASK.md as a developer message and attach the initial frames to the prompt")
    p.add_argument("--student-python", type=Path, default=None,
                   help="interpreter of the agent's own session (default: the interpreter running this script)")
    p.add_argument("--no-sandbox", action="store_true",
                   help="run the agent's session without bwrap (development only; required on macOS, which has no bwrap)")
    p.add_argument("--server-arg", action="append", default=[], help="extra argument passed to env_server (repeatable)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = args.out.resolve()
    if (out / "episode_result.json").is_file():
        print(json.dumps(json.loads((out / "episode_result.json").read_text(encoding="utf-8")), sort_keys=True))
        return 0
    (out / "workspace" / "images").mkdir(parents=True, exist_ok=True)
    if args.endpoint and not args.scripted and not args.model:
        print("--endpoint needs --model or POLICY_MODEL", file=sys.stderr)
        return 2
    if args.no_sandbox:                   # as asked, whether or not bubblewrap is installed (it was not, where this ran first)
        sandbox = Sandbox(workspace=(out / "workspace").resolve(), hidden_dirs=(), bwrap=None)
    else:
        try:
            sandbox = Sandbox.detect(out / "workspace", hidden_dirs=[out], require=True)
        except RuntimeError as exc:
            print(f"{exc}. Pass --no-sandbox for a development run without isolation.", file=sys.stderr)
            return 2
        if not Sandbox.bwrap_isolates(sandbox.bwrap):
            print("bubblewrap is installed here but cannot isolate (a job container mounts /proc hidepid=invisible). "
                  "Pass --no-sandbox for a development run without isolation.", file=sys.stderr)
            return 2
    if not sandbox.enabled:
        print("warning: no sandbox (bwrap not found): the agent's session is NOT isolated; development run only",
              file=sys.stderr)
    t0 = time.monotonic()
    server = start_env_server(out, seed=args.seed, wall_time_s=args.wall_time, max_actions=args.max_actions,
                              max_tool_calls=args.max_tool_calls, extra_args=list(args.server_arg))
    url, result, exit_code = None, None, 0
    try:
        info = wait_for_server(out, 600.0, server)
        url = info["url"]
        with (out / "provider_events.jsonl").open("a", encoding="utf-8") as provider_log:

            def sink(event: dict[str, Any]) -> None:
                provider_log.write(json.dumps({"t": time.time(), **event}) + "\n")
                provider_log.flush()

            if args.endpoint and not args.scripted:
                key = os.environ.get(args.api_key_env) or (os.environ.get("OPENAI_API_KEY") if args.auth == "bearer" else None)
                api = bool(os.environ.get("CAPTAIN_POLICY_API"))     # as eval/transfer/run_episode.sh reads it
                client: Any = ChatCompletionsClient(args.endpoint, api_key=key, max_output_tokens=args.max_output_tokens or (16384 if api else 4096),
                                                    temperature=args.temperature, max_images=args.max_images, hoist_tool_images=api, event_sink=sink)
                nudges = 2
            else:
                client, nudges = ScriptedClient(), 0
            result = drive(out, info, client=client, model=args.model or "scripted", profile=profile_for(args.profile),
                           python=str(args.student_python) if args.student_python else sys.executable, sandbox=sandbox,
                           wall_time_s=args.wall_time, grace_s=args.grace_s, max_actions=args.max_actions,
                           max_tool_calls=args.max_tool_calls, max_requests=args.max_requests,
                           python_cell_timeout_s=args.python_cell_timeout, inline_task=args.inline_task,
                           incomplete_nudges=nudges, event_sink=sink if args.endpoint and not args.scripted else None)
    except Exception as exc:  # noqa: BLE001 - an infrastructure failure is a recorded outcome, not a traceback
        result = {"suite": SUITE, "synthetic_source": "mock", "model": args.model or "scripted",
                  "error": f"{type(exc).__name__}: {exc}", "termination_reason": "infrastructure_error",
                  "sandbox": sandbox.enabled, "output_dir": str(out)}
        exit_code = 2
        if url:
            try:
                http_json(url + "/finish", "POST", {"note": f"driver: {result['error']}", "source": "driver_exit"}, timeout=15)
            except Exception:  # noqa: BLE001
                pass
    finally:
        stop_server(server, url)
    result = summarize(result, out)
    result["wall_time_s"] = round(time.monotonic() - t0, 1)
    (out / "episode_result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({**{k: result.get(k) for k in ("suite", "model", "termination_reason", "host_final_success", "agent_finished",
                                                    "action_requests", "tool_requests", "wall_time_s")},
                      "process_scores": (result.get("rab") or {}).get("process_scores"),
                      "safety": {k: v for k, v in ((result.get("rab") or {}).get("safety") or {}).items()
                                 if k in ("collision", "force", "object", "disturbance", "request")}}, sort_keys=True))
    return exit_code or (0 if result["termination_reason"] != "infrastructure_error" else 2)


if __name__ == "__main__":
    sys.exit(main())
