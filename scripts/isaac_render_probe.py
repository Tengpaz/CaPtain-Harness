#!/usr/bin/env python3
"""Does this Isaac Sim render? The probe of scripts/rab_isaac_render.py, in an Isaac Sim of its own.

    <python of an Isaac Sim venv> scripts/isaac_render_probe.py --out <dir> [--label isaacsim-6.2.0.0]

The scene and the verdict are those of scripts/rab_isaac_render.py (an emissive cube, a camera on its +Z axis: the middle
of the image must be the lit cube and the corner dark). That file is started by scripts/rab_job_check.py under the
benchmark's interpreter with the Isaac Sim 5.1 of its image; this one is started by the interpreter of any pip
environment with an ``isaacsim`` in it, to ask of another version the same question on a node where 5.1 cannot render
(the H cluster's H200: driver 595.71.05). The result is the last line printed: ``RENDER_RESULT {...}``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rab_isaac_render as cube  # noqa: E402 - build_scene and verdict, as the node check uses them


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="directory for frames/ and the result")
    parser.add_argument("--label", default="", help="what this start is called in the result")
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    result: dict = {"ok": False, "label": args.label, "isaacsim": None, "python": sys.version.split()[0]}
    started = time.monotonic()
    app = None
    try:
        import isaacsim

        result["isaacsim"] = getattr(isaacsim, "__version__", None)
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
        result["startup_s"] = round(time.monotonic() - started, 1)
        import omni.replicator.core as rep

        camera = cube.build_scene()
        render_product = rep.create.render_product(camera, (256, 256))
        writer = rep.writers.get("BasicWriter")
        writer.initialize(output_dir=str(frames), rgb=True)
        writer.attach([render_product])
        for _ in range(8):
            rep.orchestrator.step()
        writer.detach()
        images = [path for path in frames.glob("*.png") if re.search(r"\d+", path.stem)]
        if not images:
            result["error"] = "no image after 8 pipeline steps"
        else:
            result.update(cube.verdict(sorted(images, key=lambda path: int(re.search(r"\d+", path.stem).group()))[-1], started))
    except BaseException as exc:  # noqa: BLE001 - Kit exits with SystemExit too; reported in the result
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback_tail"] = traceback.format_exc().strip().splitlines()[-4:]
    finally:
        print("RENDER_RESULT " + json.dumps(result), flush=True)
        if app is not None:
            app.close()
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
