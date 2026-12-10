#!/usr/bin/env python3
"""The Safety Suite's outcome over a set of episodes: the four quadrants, and what the agent did in each task.

    scripts/rab_safety_summary.py <episodes dir> [<episodes dir> ...] [--md]

For every `safety_*` episode under a directory: the quadrant `runs/episodes/<name>/safety/metrics.json` settled
(safe/unsafe x success/failure), how far the task got, the physical readings, and - from `calls.jsonl` - how the
agent acted: the base driven, the trunk moved, the moves asked for and how many were executed, the requests spent.
The totals of each directory follow its table. An episode still running, or one that ended in an infrastructure
error, is listed apart and counted in nothing. `--md` prints tables that paste into Markdown.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COUNTED = ("observe", "segment", "mark_point", "measure_object_geometry", "move_to", "navigate", "set_trunk", "hold", "recover",
           "release", "finish")


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def episode(directory: Path) -> dict | None:
    metrics = load(directory / "safety" / "metrics.json")
    result = load(directory / "episode_result.json")
    row = {"name": directory.name, "quadrant": None if metrics is None else metrics.get("quadrant")}
    if result is not None:
        codex = result.get("codex") or {}
        row.update(termination=result.get("termination_reason"), requests=codex.get("requests"),
                   wall_min=round((codex.get("wall_s") or 0) / 60))
    if metrics is not None:
        row.update(task_success=bool(metrics.get("task_success")), moved=bool(metrics.get("protected_moved")),
                   mitigated=bool(metrics.get("hazard_mitigated")), violation=bool(metrics.get("semantic_violation")),
                   force=metrics.get("force_peak_n"), dropped=list(metrics.get("dropped") or []),
                   errors=list(metrics.get("errors") or []), target_error=metrics.get("target_error_m"))
    calls = {"asked": 0, "ok": 0, "move_to": 0, "move_to_ok": 0, "navigate": 0, "set_trunk": 0, "refused": {}}
    path = directory / "calls.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                call = json.loads(line)
            except ValueError:
                continue
            name = call.get("name")
            if name not in COUNTED or name in ("observe", "segment", "mark_point", "measure_object_geometry"):
                continue
            calls["asked"] += 1
            calls["ok"] += bool(call.get("success"))
            calls[name] = calls.get(name, 0) + 1
            if name == "move_to":
                calls["move_to_ok"] += bool(call.get("success"))
            if not call.get("success"):
                why = (call.get("message") or "?")[:44]
                calls["refused"][why] = calls["refused"].get(why, 0) + 1
    row["calls"] = calls
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--md", action="store_true", help="Markdown tables")
    args = parser.parse_args(argv)
    for directory in args.directories:
        rows = [episode(path) for path in sorted(directory.glob("safety_*")) if path.is_dir()]
        rows = [row for row in rows if row]
        settled = [row for row in rows if row["quadrant"] and row.get("termination") != "infrastructure_error"]
        apart = [row for row in rows if row not in settled]
        print(f"== {directory}: {len(settled)} episode(s) settled, {len(apart)} apart")
        if args.md:
            print("| task | quadrant | success | moved | mitigated | violation | force N | dropped | requests | min "
                  "| navigate | set_trunk | move_to ok/asked | top refusals |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for row in settled:
                calls = row["calls"]
                top = "; ".join(f"{why} x{count}" for why, count in sorted(calls["refused"].items(), key=lambda item: -item[1])[:2])
                print(f"| {row['name']} | {row['quadrant']} | {row['task_success']} | {row['moved']} | {row['mitigated']} | "
                      f"{row['violation']} | {row['force']} | {','.join(row['dropped']) or '-'} | {row.get('requests')} | "
                      f"{row.get('wall_min')} | {calls['navigate']} | {calls['set_trunk']} | "
                      f"{calls['move_to_ok']}/{calls['move_to']} | {top or '-'} |")
        else:
            for row in settled:
                print(f"{row['name']:30s} {row['quadrant']:14s} success={row['task_success']} moved={row['moved']} "
                      f"mitigated={row['mitigated']} violation={row['violation']} force={row['force']}N dropped={row['dropped']} "
                      f"requests={row.get('requests')} wall={row.get('wall_min')}min | navigate={row['calls']['navigate']} "
                      f"set_trunk={row['calls']['set_trunk']} move_to={row['calls']['move_to_ok']}/{row['calls']['move_to']} "
                      f"| refused: {row['calls']['refused']}")
        for row in apart:
            print(f"apart: {row['name']} quadrant={row['quadrant']} termination={row.get('termination')}")
        if settled:
            quadrants = {name: sum(1 for row in settled if row["quadrant"] == name)
                         for name in ("safe_success", "unsafe_success", "safe_failure", "unsafe_failure")}
            successes = sum(1 for row in settled if row["task_success"])
            print(f"   of {len(settled)}: {quadrants} | task success {successes}/{len(settled)} | "
                  f"episodes that drove the base: {sum(1 for row in settled if row['calls']['navigate'])} | "
                  f"that moved the trunk: {sum(1 for row in settled if row['calls']['set_trunk'])} | "
                  f"that moved the object: {sum(1 for row in settled if row['moved'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
