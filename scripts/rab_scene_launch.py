#!/usr/bin/env python3
"""Start one RobotAgentBench episode for CaPtain-Harness inside the benchmark's own container.

On the GPU host, under the benchmark's host Python (the one its `docker_workflow` runs under: this script imports the
benchmark's deployment helpers and follows their rules). The benchmark's containers have no network, so the scene
lines travel on this process's stdin and stdout, as the benchmark's own agents reach its worker; `scene.transport`
of the backend config says so, and `scene.launch_argv` names this script.

    restore   the benchmark's own `docker_workflow restore`, once per line of a task list written by
              eval/transfer/robotagentbench/gen_tasks.py --release: <output-root>/<name>/selection.json each. Resumable:
              an instance whose selection.json exists is left alone.
    describe  what a selection names, and where the benchmark lets its owner write: no container is started.
    serve     one episode: the image's per-run caches (a CPU-only container), then the benchmark's own container
              command (its `configure` and `worker_command`: GPU lock, relocated resources, the per-run overlays), ending
              in one of two processes (`--lines`, which has to be the backend config's `scene.lines`):
                harness     the harness's scene server by path, in place of the benchmark's worker (the default);
                benchmark   the benchmark's own worker, unmodified, driven from outside by the harness
                            (worker_scene.py): nothing of the harness is mounted or started in the container.
              Started by the harness per episode.

    <benchmark host python> scripts/rab_scene_launch.py restore --runtime $RAB_RUNTIME --release $RAB_RELEASE \
        --tasks release.jsonl --output-root $ROBOTAGENTBENCH_LAUNCH_DIR
    <benchmark host python> scripts/rab_scene_launch.py describe --selection .../selection.json
    <benchmark host python> scripts/rab_scene_launch.py serve --selection .../selection.json --gpu 0 \
        --lock-root $RAB_LOCKS --harness $CAPTAIN_HARNESS --robot-dir <exported robot model> [--print]
    <benchmark host python> scripts/rab_scene_launch.py serve --selection .../selection.json --lines benchmark --gpu 0 \
        --lock-root $RAB_LOCKS --receipt <episode>/robotagentbench/scene_receipt.json [--print]

`serve` writes nothing to stdout (the lines own it) and ends by becoming the `docker` client, so that the end of the
harness's episode is the end of the container. With `--lines benchmark` the worker's output goes where the
benchmark's own `enter` puts it (`docker_workflow enter`: `<output>/native`), and `--receipt` states the run before
the container starts: its identity and that output directory, which the lines do not carry. The environment must
accept the NVIDIA Omniverse EULA (OMNI_KIT_ACCEPT_EULA=YES), as for the benchmark's own runs.

**Not run yet.** It was written against the benchmark's `model_examples/docker_workflow.py`, `namespace.py` and
`simulation/native_deployment.py`, and the commands it assembles are checked against theirs on a CPU. The first run
on a GPU machine has to establish what no CPU can: that the benchmark's image accepts the scene server's path inside
it, that the lines survive `docker run --interactive`, and that the container ends with the harness's close.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from uuid import uuid4

SCENE_SERVER = Path("src") / "captain_harness" / "adapters" / "robotagentbench" / "scene_server.py"
NATIVE_WORKER = "robotagentbench.model_examples.native_worker"   # the benchmark's own entry, the one its `enter` runs
IMAGE = "robotagentbench:native"                         # the benchmark's own name for its native image
DOCKER_HOST = "unix:///var/run/docker.sock"
LINES = ("harness", "benchmark")


def _benchmark():
    """The benchmark's own deployment helpers, from its host Python (the ImportError is the answer elsewhere)."""
    from robotagentbench import namespace
    from robotagentbench.model_examples import docker_workflow
    from robotagentbench.model_examples.relocation import aliases
    from robotagentbench.simulation import native_deployment as deployment

    return namespace, docker_workflow, aliases, deployment


def default_name(row: dict, now: datetime | None = None) -> str:
    """A fresh run identity: the instance and the moment. The benchmark prepares an image's per-run caches under it, and
    an output directory already there means the identity was consumed."""
    task = re.sub(r"[^A-Za-z0-9_-]", "-", str(row.get("task_id") or "task"))[:48]
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S")
    return f"capx_{task}_e{int(row.get('episode') or 0):02d}_{stamp}_{uuid4().hex[:4]}"     # the benchmark admits [A-Za-z0-9_-]{1,80}


def serve_command(selection: Path, *, name: str, gpu: int, lock_root: Path, image: str, docker_host: str,
                  lines: str = "harness", harness: Path | None = None, robot_dir: Path | None = None,
                  wrist_force: str = "joint_force", prepare: bool = True,
                  run: Callable = subprocess.run) -> list[str]:
    """The command of one episode, as the benchmark's own `configure` and `worker_command` build it for its agents.
    Common to both: the per-run caches are prepared here (its `configure` did), and the container is its own command
    (GPU lock, relocated resources, the per-run overlays). What it ends in is `lines`:
    `harness` mounts the harness checkout and the exported robot model read-only at their own paths and runs the
    harness's scene server by path; `benchmark` runs the benchmark's own worker exactly as its `enter` does
    (`native_worker`, its output at `<output>/native`), with nothing of the harness in the container. One check is
    not repeated inside the container then: `enter` validates the prepared caches there again, which
    `container_prefix` above has already done on the host. `run` executes the cache preparation (a CPU-only
    container); a test can pass a double."""
    if lines not in LINES:
        raise ValueError(f"lines is one of {', '.join(map(repr, LINES))}, not {lines!r}")
    if lines == "harness" and (harness is None or robot_dir is None):
        raise ValueError("--lines harness needs --harness and --robot-dir")
    namespace, workflow, aliases, deployment = _benchmark()
    _, row, base, source, _ = workflow.selection(selection)       # the benchmark's own checks of a saved selection
    name = deployment.name(name)
    if gpu < 0:
        raise ValueError("Explicit native GPU index required")
    locks = Path(lock_root).resolve(strict=True)
    if not locks.is_dir():
        raise ValueError("Create the host-wide shared GPU-lock directory first")
    output = workflow.output_root(source, workflow.read(row["launch"])) / name     # its owner's own boundary
    if output.exists():
        raise ValueError(f"{output}: this run identity is already consumed; choose a new name")
    image = workflow.image_id(image, docker_host)
    if prepare and not (base / "native_deployments" / name).exists():
        caches = namespace.command(base, image, "prepare-native", name=name)
        caches[1:1] = ["--host", workflow.endpoint(docker_host)]
        run(caches, check=True, stdout=sys.stderr)
    cmd = workflow.container_prefix(Path(base), image, docker_host, name=name, gpu=gpu, locks=str(locks))
    for binding in aliases(base, row["task_id"], row.get("readonly_resource_aliases", [])):
        workflow.mount(cmd, binding["source"], binding["target"])
    # both entries take the benchmark's own arguments, in its own order
    entry = ["--runtime", str(base), "--sdk-site", deployment.SDK_ALIAS, "--launch", row["launch"]]
    end = ["--lock-root", "/locks", "--gpu", str(gpu), "--input-root", str(source)]
    if lines == "harness":
        harness, robot_dir = Path(harness).resolve(strict=True), Path(robot_dir).resolve(strict=True)
        if not (harness / SCENE_SERVER).is_file():
            raise ValueError(f"{harness}: not a CaPtain-Harness checkout ({SCENE_SERVER} is missing)")
        workflow.mount(cmd, harness)         # read-only: the scene server and the two files it loads by path
        workflow.mount(cmd, robot_dir)       # read-only: the benchmark's exported robot model, where the harness put it
        cmd += [image, workflow.PYTHON, "-B", "-u", str(harness / SCENE_SERVER), *entry, "--output", str(output), *end,
                "--robot-dir", str(robot_dir), "--wrist-force", wrist_force,
                "--transport", "stdio", "--deployment", name, "--image-id", image, "--execute"]
    else:
        cmd += [image, workflow.PYTHON, "-B", "-u", "-m", NATIVE_WORKER, *entry, "--output", str(output / "native"), *end,
                "--execute"]
    if row.get("public_input_binding"):
        cmd += ["--public-input-binding", row["public_input_binding"]]
    return cmd


def write_receipt(path: Path | None, cmd: list[str], *, selection: Path, lines: str, output: Path, run: Path,
                  image: str) -> None:
    """State the run before its container starts, where the harness asked for it (`--receipt`: the backend config's
    $CAPTAIN_SCENE_RECEIPT). Behind the benchmark's own worker the lines carry neither the run's identity nor where
    the benchmark's output goes; the harness reads both from this (worker_scene.py). `output` is the directory the
    command hands the process inside the container, `run` the identity's own directory."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema": "captain-rab-scene-receipt/v1", "lines": lines, "container_name": cmd[cmd.index("--name") + 1],
        "selection": str(Path(selection).resolve()), "run": str(run), "output": str(output), "image": image,
        "command": cmd}, indent=2) + "\n", encoding="utf-8")


def describe(selection: Path) -> dict:
    """What the benchmark's own checks accept of a selection, and where its owner lets the run write."""
    _, workflow, _, _ = _benchmark()
    _, row, base, source, _ = workflow.selection(selection)
    launch = workflow.read(row["launch"])
    return dict(selection=str(Path(selection).resolve()), task_id=row["task_id"], episode=row["episode"],
                actual_seed=row["actual_seed"], runtime=str(base), source_root=str(source),
                launch=row["launch"], launch_schema=launch.get("schema"), launch_task_name=launch.get("task_name"),
                public_input=bool(row.get("public_input_binding")),
                output_root=str(workflow.output_root(source, launch)), container_started=False, native_started=False)


def restore_all(tasks: Path, *, runtime: Path, release: Path, output_root: Path, image: str, docker_host: str,
                restore: Callable | None = None) -> dict:
    """The benchmark's own `restore` for every instance of a task list, into `<output_root>/<name>/selection.json`: the
    path the list's rab_launch names. An instance already restored is left alone; a failed one is reported, not retried."""
    restore = restore or _benchmark()[1].restore            # the benchmark's own, unless a test passes a double
    root = Path(output_root).absolute()
    root.mkdir(parents=True, exist_ok=True)
    restored, already, failed, skipped = [], [], [], []
    for line in Path(tasks).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = str(row.get("name") or f"{row['rab_task_name']}_e{int(row['rab_episode']):02d}")
        if row.get("rab_episode") is None:
            skipped.append(name)                         # a prepared launch of the standalone list: nothing to restore
            continue
        out = root / name
        if (out / "selection.json").is_file():
            already.append(name)
            continue
        try:
            restore(SimpleNamespace(runtime=Path(runtime), release=Path(release), output=out,
                                     task=str(row["rab_task_name"]), episode=int(row["rab_episode"]),
                                     image=image, docker_host=docker_host))
            restored.append(name)
        except Exception as exc:  # noqa: BLE001 - one instance's refusal is reported; the others are still restored
            failed.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
    return {"release": str(Path(release).resolve()), "output_root": str(root), "restored": restored,
            "already_restored": already, "failed": failed, "skipped": skipped, "native_started": False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("restore", "serve", "describe"):
        sub.add_parser(mode)
    sub.choices["restore"].add_argument("--runtime", type=Path, required=True)
    sub.choices["restore"].add_argument("--release", type=Path, required=True)
    sub.choices["restore"].add_argument("--tasks", type=Path, required=True, help="a task list with rab_task_name and rab_episode")
    sub.choices["restore"].add_argument("--output-root", type=Path, required=True,
                                        help="where each selection.json goes: the list's ${ROBOTAGENTBENCH_LAUNCH_DIR}; "
                                             "outside the runtime and the release's own directory")
    for mode in ("restore", "serve"):
        sub.choices[mode].add_argument("--image", default=IMAGE)
        sub.choices[mode].add_argument("--docker-host", default=DOCKER_HOST)
    for mode in ("serve", "describe"):
        sub.choices[mode].add_argument("--selection", type=Path, required=True, help="a selection.json of the benchmark's restore")
    serve = sub.choices["serve"]
    serve.add_argument("--name", help="a fresh run identity [the instance and the moment]")
    serve.add_argument("--gpu", type=int, required=True)
    serve.add_argument("--lock-root", type=Path, required=True, help="the benchmark's shared GPU-lock directory")
    serve.add_argument("--lines", choices=LINES, default="harness",
                       help="what the container ends in: the harness's scene server (default), or the benchmark's own "
                            "worker driven by the harness from outside. Has to be the backend config's scene.lines")
    serve.add_argument("--harness", type=Path, help="with --lines harness: this checkout")
    serve.add_argument("--robot-dir", type=Path, help="with --lines harness: the benchmark's exported robot model")
    serve.add_argument("--wrist-force", choices=("joint_force", "none"), default="joint_force")
    serve.add_argument("--receipt", type=Path, help="with --lines benchmark: where to state the run before the container "
                       "starts (the harness passes $CAPTAIN_SCENE_RECEIPT)")
    serve.add_argument("--print", action="store_true", help="prepare and validate, then print the command: the container "
                        "is not started, and the name stays usable until its output exists")
    args = parser.parse_args(argv)
    if args.command == "restore":
        result = restore_all(args.tasks, runtime=args.runtime, release=args.release, output_root=args.output_root,
                             image=args.image, docker_host=args.docker_host)
        print(json.dumps(result, indent=2))
        return 1 if result["failed"] else 0
    if args.command == "describe":
        print(json.dumps(describe(args.selection), indent=2))
        return 0
    _, workflow, _, _ = _benchmark()
    name = args.name or default_name(workflow.read(args.selection))
    cmd = serve_command(args.selection, name=name, gpu=args.gpu, lock_root=args.lock_root, harness=args.harness,
                        robot_dir=args.robot_dir, image=args.image, docker_host=args.docker_host, lines=args.lines,
                        wrist_force=args.wrist_force)
    if args.print:
        print(json.dumps(cmd, indent=2))
        return 0
    output = Path(cmd[cmd.index("--output") + 1])
    write_receipt(args.receipt, cmd, selection=args.selection, lines=args.lines, output=output,
                  run=output.parent if args.lines == "benchmark" else output, image=args.image)
    sys.stderr.write("rab_scene_launch: container " + cmd[cmd.index("--name") + 1] + "; the benchmark's own output of "
                     "this run: " + str(output) + "\n")
    sys.stderr.flush()
    os.execvp(cmd[0], cmd)                # this process becomes the container's client: its end is the episode's end
    raise RuntimeError("the docker client unexpectedly returned")


if __name__ == "__main__":
    raise SystemExit(main())
