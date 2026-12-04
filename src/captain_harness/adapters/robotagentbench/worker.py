"""The real source: the benchmark's bridge process, reached over the transport.

``jsonl_source(config, task)`` is the ``--rab-source`` factory of the ``robotagentbench`` suite::

    --suite robotagentbench --rab-config configs/benchmarks/robotagentbench_g1.json \\
        --rab-source captain_harness.adapters.robotagentbench.worker:jsonl_source

The bridge is launched with ``config["worker"]["argv"]`` (a list of strings; paths as ``${VAR}`` placeholders, rendered
like every backend config) and sees ``config["worker"]["env"]`` over a copy of the server's environment without
credentials. The argv belongs to the operator: nothing in it ever comes from a model, a task file or an observation.
The episode it serves (instance, seed) is fixed by the launch the operator prepared on that machine; the harness
attaches to it, it does not reset it, because the benchmark's bridge has no reset line.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

from .transport import JsonlRabSource, SubprocessChannel

FACTORY = "captain_harness.adapters.robotagentbench.worker:jsonl_source"


def jsonl_source(config: Mapping[str, Any], task: Mapping[str, Any]) -> JsonlRabSource:
    worker = config.get("worker") if isinstance(config.get("worker"), Mapping) else {}
    argv = [str(value) for value in (worker.get("argv") or [])]
    if not argv:
        raise ValueError("the robotagentbench suite needs worker.argv in --rab-config: the benchmark's bridge process")
    overrides = {str(key): str(value) for key, value in (worker.get("env") or {}).items()}
    environment = {**os.environ, **overrides}
    timeout_s = float(worker.get("timeout_s", 360.0))
    return JsonlRabSource(lambda: SubprocessChannel(argv, env=environment, timeout_s=timeout_s))
