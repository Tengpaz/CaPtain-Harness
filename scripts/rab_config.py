#!/usr/bin/env python3
"""The backend config of one installation whose jobs are containers: rendered from the template, then completed.

    <any Python 3> scripts/rab_config.py --template configs/benchmarks/robotagentbench_g1_capx_job.json \
        --config <config.json> [--from-smoke <report.json>] [--force-file <file>] [--navigation-map]

`--config` is rendered from `--template` once, by eval/transfer/render_config.py, with the environment's values; a
config that is there already is kept as it is. What is then set, in this order:
  --from-smoke   the readings of scripts/rab_scene_smoke.py's report: the primary arm's suggested tcp_offset_local_m,
                 gripper.max_width_m and gripper.fingertip_depth_m go into `calibration`, which the episode builder
                 refuses to start without
  --force-file   control.force_calibration_file: what `rab_scene_smoke.py --calibrate` wrote, loaded by every episode
  --navigation-map
                 scene.options.navigation_map = true: with every observation the benchmark's own explored map, part of
                 its official policy observation (capx_episode.attach_navigation_map); an addition of this backend
The config is rewritten as JSON, atomically, and what was set is printed. `rab config` in scripts/rab_cluster.sh is
this; nothing here imports the harness.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAND = ("tcp_offset_local_m", "gripper.max_width_m", "gripper.fingertip_depth_m")     # the report's keys, in the config's


def read(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SystemExit(f"{path}: expected a JSON object")
    return document


def write(path: Path, document: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SystemExit(f"{what} is not a number: {value!r}")
    return float(value)


def from_smoke(config: dict, report: dict, arm: str) -> dict[str, object]:
    """The report's suggested hand numbers of `arm` into `calibration`; returns what was set, by its key in the report."""
    try:
        suggested = report["hand"]["suggested"][arm]
    except (KeyError, TypeError):
        raise SystemExit(f"the report has no reading of the {arm} hand (hand.suggested): the smoke run did not get that far") from None
    missing = [key for key in HAND if key not in suggested]
    if missing:
        raise SystemExit(f"the report's reading of the {arm} hand has no {', '.join(missing)}")
    offset = suggested["tcp_offset_local_m"]
    if not isinstance(offset, list) or len(offset) != 3:
        raise SystemExit(f"tcp_offset_local_m is not three numbers: {offset!r}")
    set_: dict[str, object] = {"tcp_offset_local_m": [number(value, "tcp_offset_local_m") for value in offset]}
    for key in HAND[1:]:
        value = number(suggested[key], key)
        if key != "gripper.fingertip_depth_m" and value <= 0:     # the opening is a width; where the tips are is a
            raise SystemExit(f"{key} is not positive: {value}")   # position: behind the TCP for the benchmark's G1 hand
        set_[key] = value
    for key, value in suggested.items():             # the pads' other lengths, measured since the first GPU run; the twin
        if key.startswith("gripper.") and key not in HAND:   # has a default for each, and none for a tip behind the TCP
            set_[key] = number(value, key)
            if set_[key] <= 0:
                raise SystemExit(f"{key} is not positive: {set_[key]}")
    if set_["gripper.fingertip_depth_m"] <= 0 and "gripper.behind_tcp_m" not in set_:
        raise SystemExit("the finger tips stop short of the TCP, and the reading has no gripper.behind_tcp_m: where the "
                         "fingers start behind it")
    calibration = config.setdefault("calibration", {})
    calibration["tcp_offset_local_m"] = set_["tcp_offset_local_m"]
    calibration.setdefault("gripper", {}).update(
        {key[len("gripper."):]: value for key, value in set_.items() if key.startswith("gripper.")})
    return set_


def force_file(path: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        raise SystemExit(f"{path}: no force calibration file there (scripts/rab_scene_smoke.py --calibrate writes one)") from None
    if not resolved.is_file():
        raise SystemExit(f"{path}: not a file")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, required=True, help="configs/benchmarks/<template>.json, once")
    parser.add_argument("--config", type=Path, required=True, help="the backend config of this installation")
    parser.add_argument("--from-smoke", type=Path, help="report.json of scripts/rab_scene_smoke.py")
    parser.add_argument("--force-file", type=Path, help="the static wrist-force calibration every episode is to load")
    parser.add_argument("--navigation-map", action="store_true",
                        help="give the agent the benchmark's explored map with every observation")
    args = parser.parse_args(argv)
    if not args.config.is_file() or args.config.stat().st_size == 0:
        subprocess.run([sys.executable, str(ROOT / "eval/transfer/render_config.py"), str(args.template), str(args.config)],
                       check=True)
        print(f"rendered {args.config} from {args.template.name}")
    document = read(args.config)
    changed = False
    if args.from_smoke is not None:
        arm = str(document.get("primary_arm", "right"))
        set_ = from_smoke(document, read(args.from_smoke), arm)
        for key, value in set_.items():
            where = "calibration.gripper." + key[len("gripper."):] if key.startswith("gripper.") else f"calibration.{key}"
            print(f"{where} = {json.dumps(value)}     (the {arm} hand, from {args.from_smoke})")
        changed = True
    if args.force_file is not None:
        document.setdefault("control", {})["force_calibration_file"] = str(force_file(args.force_file))
        print(f"control.force_calibration_file = {json.dumps(document['control']['force_calibration_file'])}")
        changed = True
    if args.navigation_map:
        document.setdefault("scene", {}).setdefault("options", {})["navigation_map"] = True
        print("scene.options.navigation_map = true     (the benchmark's explored map with every observation)")
        changed = True
    if changed:
        write(args.config, document)
    print(f"the backend config is {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
