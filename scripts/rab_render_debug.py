#!/usr/bin/env python3
"""Does Isaac Sim render on this node, and what does it take? One start per experiment, then what the job can do.

Run it in a job, with the image's transfer interpreter, on a checkout of this repository (as scripts/rab_job_check.py):

    /opt/captain/transfer/bin/python scripts/rab_render_debug.py --out <dir on shared storage> [--only name ...]

scripts/rab_job_check.py starts Isaac Sim once and says whether an image came out. On an H200 whose driver is newer than
the R580 branch Isaac Sim 5.1 is validated on, that start crashed in the RTX renderer's scene database
(librtx.scenedb.plugin.so) the moment the app was ready (2026-12-09, driver 595.71.05). That is the moment in which the
graphics plugin, where the driver has one, loads the driver's NGX library (libnvidia-ngx.so.1: DLSS and the neural
rendering features). Where the driver has none (the RTX 4090 box, whose driver's graphics half was installed without
NGX), it logs "Failed to create NGX context", and the renderer runs. So the starts tried are:

  plain                       as scripts/rab_job_check.py starts it
  without-ngx                 an unusable libnvidia-ngx.so.1 ahead of the driver's on the loader's path: no privilege
  without-ngx-masked          the driver's library hidden outright: an empty file mounted over every libnvidia-ngx.so*
                              in a mount namespace of the probe's own, where the job can make one
  single-gpu                  multi-GPU rendering off
  without-ngx-and-single-gpu  the second and the fourth together

It then says whether this job can make the namespaces in which scripts/rab_job_namespace.py puts a scene, and whether
the benchmark's paths are in place there. ``results.jsonl`` holds one line per experiment and ``report.json`` the rest;
the last line printed is ``RENDER_DEBUG {...}``. The first start of a node compiles shaders for minutes; the
experiments share one cache, so that it pays once.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rab_job_check as job_check  # noqa: E402

NGX = "libnvidia-ngx.so"
LIBRARY_DIRECTORIES = ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64")
SINGLE_GPU = "--/renderer/multiGpu/enabled=false"


@dataclass(frozen=True)
class Experiment:
    name: str
    what: str
    kit: tuple[str, ...] = ()
    ngx: str = ""        # "loader": the unusable library first on the loader's path; "masked": hidden in a mount namespace


EXPERIMENTS = (
    Experiment("plain", "as scripts/rab_job_check.py starts it"),
    Experiment("without-ngx", "an unusable libnvidia-ngx.so.1 ahead of the driver's on the loader's path", ngx="loader"),
    Experiment("without-ngx-masked", "an empty file mounted over the driver's libnvidia-ngx.so* in a mount namespace",
               ngx="masked"),
    Experiment("single-gpu", "multi-GPU rendering off", kit=(SINGLE_GPU,)),
    Experiment("without-ngx-and-single-gpu", "the unusable library ahead on the loader's path, multi-GPU rendering off",
               kit=(SINGLE_GPU,), ngx="loader"),
)


def ngx_libraries() -> list[Path]:
    """Where the driver's NGX library is, as the loader knows it and in the directories the platform fills."""
    found: set[Path] = set()
    done = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, errors="replace")
    for line in done.stdout.splitlines():
        if NGX in line and "=>" in line:
            path = Path(line.split("=>", 1)[1].strip().split()[0])
            if path.is_file():
                found.add(path)
    for directory in LIBRARY_DIRECTORIES:
        for path in glob.glob(os.path.join(directory, NGX + "*")):
            if Path(path).is_file():
                found.add(Path(path))
    return sorted(found)


def unshare_flags(kind: str) -> list[str]:
    return ["--user", "--map-root-user", "--mount"] if kind == "user+mount" else ["--mount"]


def namespace_kind() -> str:
    """The least that makes a mount namespace here: ``user+mount`` (no capability needed), ``mount`` (CAP_SYS_ADMIN), or
    none. What scripts/rab_job_namespace.py needs for its mappings."""
    for kind, flags in (("user+mount", unshare_flags("user+mount")), ("mount", unshare_flags("mount"))):
        code, _ = job_check.run(["unshare", *flags, "--propagation", "private", "--", "true"], timeout=30)
        if code == 0:
            return kind
    return ""


def masked(kind: str, stub: Path, targets: list[Path]):
    """How the probe's command is started with an empty file where the driver's NGX library is."""
    script = "set -e\n" + "".join(f"mount --bind {shlex.quote(str(stub))} {shlex.quote(str(target))}\n" for target in targets)
    script += 'exec "$@"\n'

    def wrap(command: list[str]) -> list[str]:
        return ["unshare", *unshare_flags(kind), "--propagation", "private", "--", "sh", "-c", script, "sh", *command]

    return wrap


def crashed(text: str) -> list[str]:
    """The modules of a crash's first frames, when Isaac Sim crashed: the record of what went wrong."""
    modules = []
    for line in text.splitlines():
        if "backtrace follows" in line:
            continue
        if "[carb.crashreporter-breakpad.plugin]" in line and " 0" in line and ": " in line.split("plugin]", 1)[-1]:
            frame = line.split("plugin]", 1)[1].strip()
            frame = frame.split(": ", 1)[1] if ": " in frame else frame
            module = frame.split("!", 1)[0].strip()
            if module and module not in modules:
                modules.append(module)
            if len(modules) >= 5:
                break
    return modules


def lines_with(text: str, words: tuple[str, ...], limit: int = 6) -> list[str]:
    return [line[-220:] for line in text.splitlines() if any(word in line for word in words)][:limit]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="directory on shared storage for the experiments and the report")
    parser.add_argument("--only", action="append", default=[], help="try these experiments only (repeatable)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds before one start is given up on [900]")
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    smi = job_check.find_nvidia_smi()
    paths = job_check.interpreters()
    report: dict = {"host": platform.node(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "experiments": []}
    report["gpu"] = job_check.smi_rows(smi, "gpu", ("name", "driver_version", "memory.total", "utilization.gpu")) if smi else []
    report["ngx_libraries"] = [str(path) for path in ngx_libraries()]
    report["namespace"] = namespace_kind()
    print(f"gpu: {report['gpu']}\nngx libraries: {report['ngx_libraries']}\nnamespace: {report['namespace'] or 'none'}",
          flush=True)

    report_object = job_check.Report(out)
    found = job_check.check_benchmark(report_object, paths)
    if found is None or os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        print("no Isaac Sim here to start, or its licence is not accepted (OMNI_KIT_ACCEPT_EULA)", file=sys.stderr)
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 2
    cache = out / "cache"
    stub_directory = out / "ngx-stub"
    stub_directory.mkdir(exist_ok=True)
    stub = stub_directory / "libnvidia-ngx.so.1"
    stub.write_bytes(b"")
    chosen = [experiment for experiment in EXPERIMENTS if not args.only or experiment.name in args.only]
    with (out / "results.jsonl").open("a", encoding="utf-8") as results:
        for experiment in chosen:
            directory, row = out / experiment.name, {"name": experiment.name, "what": experiment.what}
            env = {"XDG_CACHE_HOME": str(cache), "CUDA_CACHE_PATH": str(cache / "cuda")}
            wrapper = None
            if experiment.ngx == "loader":
                # the probe's own loader path is the benchmark's (the USD and PhysX directories); the stub goes first
                env["LD_LIBRARY_PATH"] = os.pathsep.join(
                    [str(stub_directory)] + [str(Path(found[name]) / "bin") for name in ("usd", "physx")])
            elif experiment.ngx == "masked":
                if not report["namespace"] or not report["ngx_libraries"]:
                    row["skipped"] = "no mount namespace here" if not report["namespace"] else "no NGX library to hide"
                    print(f"{experiment.name}: skipped ({row['skipped']})", flush=True)
                    results.write(json.dumps(row) + "\n")
                    results.flush()
                    continue
                wrapper = masked(report["namespace"], stub, [Path(path) for path in report["ngx_libraries"]])
            print(f"== {experiment.name}: {experiment.what}", flush=True)
            code, text, seconds = job_check.run_render_probe(paths, found, directory, args.timeout,
                                                             kit_args=experiment.kit, env_extra=env, wrapper=wrapper)
            result = job_check.json_line(text, "RENDER_RESULT")
            row.update(exit=code, seconds=round(seconds, 1), ok=bool(result and result.get("ok")))
            if result is None:
                row["crash"] = crashed(text) if "A crash has occurred" in text else []
                row["ended"] = (f"given up on after {args.timeout} s" if code is None else f"exit {code} without a result")
            else:
                row.update(image=result.get("size"), first_image_s=result.get("first_image_s"), error=result.get("error"))
            row["ngx_log"] = lines_with(text, ("NGX", "ngx"))
            results.write(json.dumps(row) + "\n")
            results.flush()
            report["experiments"].append(row)
            print(f"{experiment.name}: {'RENDERS' if row['ok'] else row.get('ended') or row.get('error')}"
                  f" ({row['seconds']} s){' crash in ' + ', '.join(row['crash']) if row.get('crash') else ''}", flush=True)

    # what a scene needs besides the renderer: the benchmark's paths, in the isolation this job can make
    runtime = os.environ.get("ROBOTAGENTBENCH_RUNTIME")
    if runtime:
        namespace = ROOT / "scripts" / "rab_job_namespace.py"
        environment = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
        code, text = job_check.run([paths["transfer"], str(namespace), "--runtime", runtime, "--print"], env=environment,
                                   timeout=300)
        report["paths_print"] = {"exit": code, "output": job_check.tail(text, 2500)}
        code, text = job_check.run([paths["transfer"], str(namespace), "--runtime", runtime, "--", "true"], env=environment,
                                   timeout=300)
        report["paths_made"] = {"exit": code, "output": job_check.tail(text, 2500)}
        print(f"the benchmark's paths in a namespace of this job: {'made' if code == 0 else 'not made'}", flush=True)
    working = [row["name"] for row in report["experiments"] if row["ok"]]
    report.update(seconds=round(time.monotonic() - started, 1), working=working)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("RENDER_DEBUG " + json.dumps({
        "working": working, "namespace": report["namespace"],
        "experiments": {row["name"]: row["ok"] for row in report["experiments"]}}), flush=True)
    return 0 if working else 1


if __name__ == "__main__":
    sys.exit(main())
