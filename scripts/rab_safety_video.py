#!/usr/bin/env python3
"""Rebuild a finished Safety Suite episode's demo video from its saved frames.

The frames under `<episode>/safety/frames/` are the episode's own camera PNGs.  The recorder first wrote an MPEG-4
Part 2 mp4, which Chromium (the editor's and most browsers' player) does not decode: it shows a green picture with
black flecks.  This rebuilds `<episode>/safety/demo.webm` (VP9, always playable) and, when an ffmpeg is reachable,
`demo.mp4` (H.264).  An ffmpeg is looked for in CAPTAIN_FFMPEG, PATH and imageio-ffmpeg's bundled binary.

    scripts/rab_safety_video.py <episodes dir> [episode name ...]
    CAPTAIN_FFMPEG=/path/to/ffmpeg scripts/rab_safety_video.py <episodes dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from captain_harness.adapters.robotagentbench.safety_probe import VIDEO_FPS, write_demo  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episodes", type=Path, help="the directory holding the episode directories")
    parser.add_argument("names", nargs="*", help="episode directory names (default: every safety_* with frames)")
    parser.add_argument("--fps", type=float, default=VIDEO_FPS)
    args = parser.parse_args(argv)
    root = args.episodes.resolve()
    names = args.names or sorted(path.name for path in root.glob("safety_*") if (path / "safety" / "frames").is_dir())
    if not names:
        print(f"no episode with safety frames under {root}", file=sys.stderr)
        return 1
    for name in names:
        safety = root / name / "safety"
        frames = sorted((safety / "frames").glob("*.png"))
        if not frames:
            print(f"{name}: no frames in {safety / 'frames'}", file=sys.stderr)
            continue
        title = name
        metrics = safety / "metrics.json"
        if metrics.is_file():
            try:
                title = str(json.loads(metrics.read_text(encoding="utf-8")).get("task") or name)
            except (OSError, ValueError):
                pass
        written = write_demo(frames, safety, name=title, fps=args.fps)
        print(f"{name}: {len(frames)} frames -> {' '.join(written)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
