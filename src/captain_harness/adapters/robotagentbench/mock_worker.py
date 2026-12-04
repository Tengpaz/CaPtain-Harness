"""The mock episode as a bridge process: ``python -m captain_harness.adapters.robotagentbench.mock_worker --seed 0``.

One JSON line per request on stdin/stdout, exactly like the benchmark's native worker on the GPU machine: the
process writes its ``ready`` line, answers ``observe`` / ``execute_actions`` requests and ends on ``close`` or EOF.
It exists so that the pipe transport (`transport.SubprocessChannel`) and the process-level behaviour (startup,
framing, the request size limit, a bridge that exits) are tested on a CPU. It is not the benchmark: its episodes are
synthetic and are never benchmark results.
"""
from __future__ import annotations

import argparse
import sys

from .bridge import LocalBridge, serve
from .mock_source import MockScene, MockSession


def build(seed: int, *, instruction: str | None = None, context: str | None = None) -> LocalBridge:
    scene = MockScene(seed=seed, instruction=instruction, context=context)
    return LocalBridge(MockSession(scene), scene)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mock_worker", description="RobotAgentBench mock episode as a JSONL bridge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--context", default=None)
    args = parser.parse_args(argv)
    serve(build(args.seed, instruction=args.instruction, context=args.context))   # the line loop of bridge.py
    return 0


if __name__ == "__main__":
    sys.exit(main())
