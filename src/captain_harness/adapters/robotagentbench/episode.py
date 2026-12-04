"""env_server builder for the RobotAgentBench suites.

Two suite names, so that a synthetic episode can never be mistaken for a benchmark result:

* ``robotagentbench``: a real source, given as ``--rab-source package.module:factory``. The factory is called as
  ``factory(config, task)`` with the parsed ``--rab-config`` and ``--rab-task`` JSON and returns a `RabSource`; on the
  GPU machine that is the transport to the benchmark's JSONL worker. Everything above the source (input adapter,
  primitive layer, safety probe, receipts, budgets) is the code used here.
* ``robotagentbench_mock``: the synthetic `MockRabSource` (no simulator, no GPU), for developing and testing
  everything above the source on a CPU. Its episodes are not benchmark results.

There is no completion gate on this backend: the benchmark owns its process scores and completion check, which the
host reads once, at finish (``hidden_rab_scores.json``). The agent's ``finish()`` is accepted as it is.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from .task_text import task_markdown_overrides

SUITE = "robotagentbench"
MOCK_SUITE = "robotagentbench_mock"


def load_source(spec: str, config: dict, task: dict):
    """`package.module:factory` -> factory(config, task)."""
    module_name, _, attr = str(spec).partition(":")
    if not module_name or not attr:
        raise ValueError(f"--rab-source must look like package.module:factory (or 'mock'), got {spec!r}")
    return getattr(importlib.import_module(module_name), attr)(config, task)


def build_robotagentbench_episode(args, output_dir: Path, log):
    from captain_harness.server.env_server import BuiltEpisode
    from .environment import RobotAgentBenchEnvironment
    from .mock_source import MockRabSource

    mock = args.suite == MOCK_SUITE
    if not mock and args.suite != SUITE:
        raise ValueError(f"unknown RobotAgentBench suite {args.suite!r}")
    config = json.loads(Path(args.rab_config).read_text()) if getattr(args, "rab_config", None) else {}
    task = json.loads(Path(args.rab_task).read_text()) if getattr(args, "rab_task", None) else {}
    spec = str(getattr(args, "rab_source", None) or "mock")
    if mock:
        if spec != "mock":
            raise ValueError(f"{MOCK_SUITE} runs only the synthetic source; use {SUITE} with --rab-source {spec}")
        source = MockRabSource(instruction=task.get("instruction"), context=task.get("context"), **(task.get("scenario") or {}))
    elif spec == "mock":
        raise ValueError(f"the {SUITE} suite needs a real source (--rab-source package.module:factory); "
                         f"{MOCK_SUITE} runs the synthetic episode")
    else:
        source = load_source(spec, config, task)
    environment = RobotAgentBenchEnvironment(
        source, output_dir=output_dir, joint_limits=config.get("joint_limits"),
        max_image_side=int(getattr(args, "rab_max_image_side", 0) or 0),
        max_retries=int(getattr(args, "rab_max_retries", 0) or 0))
    initial = environment.reset(args.seed)
    environment.task_markdown_overrides = task_markdown_overrides(environment.context)
    log(f"robotagentbench episode ready suite={args.suite} source={spec} episode_id={getattr(source, 'episode_id', '?')} "
        f"task={environment.instruction!r} stripped_keys={list(environment.stripped_keys)}")
    return BuiltEpisode(env=environment, adapter=environment, task=" ".join(environment.instruction.split()), initial=initial)
