#!/usr/bin/env python3
"""A file of python cells as the model responses a driver replays: a scripted check of a scene, through everything.

    scripts/rab_scripted_calls.py <cells.py> <responses.jsonl>
    eval/transfer/run_episode.sh robotagentbench <task.json> <out_root> --replay-prefix <responses.jsonl>

The driver's `--replay-prefix` re-issues the model responses of a recorded episode, so their python calls run again
against a fresh environment. This writes such a file from a python file whose cells are separated by lines `# %%`: each
cell becomes one response with one `python` call, in order. The episode that follows is the real one - the env server,
the scene server, Isaac Sim, the receipts, the Safety Suite's recorder - with no model in it: a way to ask of a scene
what only the scene can answer (does a capability move the robot as meant; can the hand reach an object) before an
episode is trusted to a model. It is a diagnostic and never a result: the episode ends by the script's own last call
(`robot.finish()`, or holds until the benchmark ends it), and the live model is asked nothing when the driver's
`--max-requests` is the number of cells (the replayed responses count).

A cell's source is run as the model's python tool would run it: `robot` is imported, results are plain dicts, and what
it prints is in the episode's driver log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path


def cells(text: str) -> list[str]:
    blocks, current = [], []
    for line in text.splitlines():
        if line.startswith("# %%"):
            blocks.append("\n".join(current).strip("\n"))
            current = []
        else:
            current.append(line)
    blocks.append("\n".join(current).strip("\n"))
    return [block for block in blocks
            if any(line.strip() and not line.strip().startswith("#") for line in block.splitlines())]   # not comments only


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cells", type=Path, help="a python file whose cells are separated by lines `# %%`")
    parser.add_argument("responses", type=Path, help="the responses.jsonl the driver replays")
    parser.add_argument("--tokens", type=int, default=200, help="usage a replayed response reports [200]")
    args = parser.parse_args(argv)
    if args.responses.exists():
        parser.error(f"{args.responses} is there already: a replay file is written once")
    rows = []
    for index, source in enumerate(cells(args.cells.read_text(encoding="utf-8")), start=1):
        rows.append({"request": index, "response_id": f"scripted-{index}", "status": "completed",
                     "usage": {"input_tokens": args.tokens, "output_tokens": args.tokens,
                               "total_tokens": 2 * args.tokens, "input_tokens_details": {"cached_tokens": 0}},
                     "items": [{"type": "custom_tool_call", "id": f"ctc_{uuid.uuid4().hex}",
                                "call_id": f"scripted-tool-{index}", "name": "python", "input": source}]})
    args.responses.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{args.responses}: {len(rows)} python calls, for --replay-prefix (with --max-requests {len(rows)}, "
          "the live model is asked nothing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
