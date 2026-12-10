#!/usr/bin/env python3
"""Does Isaac Sim render in this job? A cube with an emissive material, rendered headless to one image.

Run by scripts/rab_job_check.py under the benchmark's interpreter, as the benchmark's own handoff runs its worker:
-I -S -B, the USD and PhysX library directories on the loader path, and the Isaac Sim site, which the check passes as
--site, --usd and --physx, first on sys.path. The handoff's environment is what makes Isaac Sim load its own libraries,
so this file is not meant to be started by hand.

The cube emits its own light, so the verdict does not depend on a light's units: the middle of the image must be the lit
cube and the corner dark. Kit's tone mapper renders the emissive orange as a pale yellow, (250, 229, 176) on an RTX GPU
under Isaac Sim 4.5 and 5.1 alike, so what is told apart is a lit, warm middle from an unlit, a white or an all-over one.
Written against Isaac Sim 5.1's standalone workflow; the first start of a job compiles shaders for minutes. The result is
the last line printed: ``RENDER_RESULT {...}``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path


def build_scene() -> str:
    """A cube at the origin and a camera on its +Z axis, which a USD camera looks along by default. Returns its path."""
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.GetSizeAttr().Set(100.0)
    material = UsdShade.Material.Define(stage, "/World/Emissive")
    shader = UsdShade.Shader.Define(stage, "/World/Emissive/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(3.0, 0.9, 0.3))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    UsdGeom.Xformable(camera.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 500.0))
    return "/World/Camera"


def verdict(image_path: Path, started: float) -> dict:
    """What the rendered image shows: a lit, warm middle (the cube) and a dark corner."""
    from PIL import Image, ImageStat

    with Image.open(image_path) as image:
        width, height = image.size
        red, green, blue = image.convert("RGB").split()
    middle = (width * 2 // 5, height * 2 // 5, width * 3 // 5, height * 3 // 5)
    corner = (0, 0, width // 8, height // 8)
    center = [ImageStat.Stat(channel.crop(middle)).mean[0] for channel in (red, green, blue)]
    edge = max(ImageStat.Stat(channel.crop(corner)).mean[0] for channel in (red, green, blue))
    spread = ImageStat.Stat(red).stddev[0]
    return {"image": str(image_path), "size": [width, height], "middle_rgb": [round(value, 1) for value in center],
            "corner_max": round(edge, 1), "red_std": round(spread, 2), "first_image_s": round(time.monotonic() - started, 1),
            # lit (the emission reaches the camera), warm (the emissive orange: red above blue, as the tone mapper keeps it,
            # a white image has not), and dark around it (a cube, not a flooded image)
            "ok": center[0] > 40.0 and center[0] >= center[2] + 16.0 and edge < 24.0}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="directory for frames/ and the result")
    parser.add_argument("--site", required=True, help="the benchmark's Isaac Sim site-packages")
    parser.add_argument("--usd", required=True, help="its omni.usd.libs directory, as the benchmark's sdk_paths names it")
    parser.add_argument("--physx", required=True, help="its omni.usd.schema.physx directory")
    parser.add_argument("--steps", type=int, default=8, help="pipeline steps to run before the image is read")
    parser.add_argument("--kit-arg", action="append", default=[], metavar="/setting=value",
                        help="one of Kit's own command-line settings for its start (repeatable); scripts/rab_render_debug.py "
                             "tries starts with")
    parser.add_argument("--label", default="", help="what this start is called in the result")
    args = parser.parse_args(argv)
    # The same order as the benchmark's handoff: -S left the site out, so it goes in first, by hand.
    sys.path[:0] = [args.usd, args.physx, args.site]
    os.environ["PYTHONPATH"] = os.pathsep.join([args.usd, args.physx, args.site])  # for what Kit starts
    out = Path(args.out).resolve()
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    result: dict = {"ok": False, "label": args.label, "kit_args": list(args.kit_arg)}
    started = time.monotonic()
    app = None
    try:
        try:
            ctypes.CDLL("libcuda.so.1")
            result["driver_library"] = "libcuda.so.1 loads with this environment's loader path"
        except OSError as exc:
            result["driver_library"] = f"libcuda.so.1 does not load ({exc})"
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "extra_args": list(args.kit_arg)})
        result["startup_s"] = round(time.monotonic() - started, 1)

        import omni.replicator.core as rep

        camera = build_scene()
        render_product = rep.create.render_product(camera, (256, 256))
        writer = rep.writers.get("BasicWriter")
        writer.initialize(output_dir=str(frames), rgb=True)
        writer.attach([render_product])
        for _ in range(args.steps):
            rep.orchestrator.step()
        writer.detach()
        images = [path for path in frames.glob("*.png") if re.search(r"\d+", path.stem)]
        if not images:
            result["error"] = f"no image after {args.steps} pipeline steps"
        else:
            result.update(verdict(sorted(images, key=lambda path: int(re.search(r"\d+", path.stem).group()))[-1], started))
    except BaseException as exc:  # noqa: BLE001 - Kit exits with SystemExit too; reported in the result
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        result["traceback_tail"] = traceback.format_exc().strip().splitlines()[-4:]
    finally:
        print("RENDER_RESULT " + json.dumps(result), flush=True)
        if app is not None:
            app.close()
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
