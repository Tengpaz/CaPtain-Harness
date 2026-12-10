#!/usr/bin/env python3
"""Inside a job that runs the benchmark's image natively: the paths the benchmark gives an episode, then the command.

The benchmark's launcher starts an episode as a Docker container and maps the installed resources onto the paths its
tasks know with bind mounts (`robotagentbench.namespace`: `/job`, the source tree at its authors' absolute paths, its
asset libraries, the legacy data), and its frozen task modules name those paths. The launcher prints that mapping for
`--plan` without Docker, a GPU or Isaac Sim; this tool makes the same mappings inside the job it runs in, so that the
benchmark's worker started natively finds what it finds in its container.

    <any Python 3> scripts/rab_job_namespace.py [--isolation auto|mount|symlink] [--print] -- <command> ...

How a mapping is made (`--isolation`):
  auto      a mount namespace of this process's own, in which the mappings are made and this tool starts itself again,
            so that they end with the command: a job that is a machine kept for long (a debugging box) keeps none of
            them. With CAP_SYS_ADMIN the mount namespace alone is unshared; without it a user namespace is needed to
            get one (`unshare --user --map-root-user --mount`: what bubblewrap needs too). Where that cannot be had,
            a bind mount in this process's own mount namespace when the job holds CAP_SYS_ADMIN (they stay for the
            job's life), otherwise a symlink
  mount     bind mounts only
  symlink   symlinks only: one cannot stand in for a mapping nested in another

The command then runs with what the benchmark gives its container: `HOME`, the NVIDIA ICD it selects (the bytes it
keeps, at the path it mounts them at, as `VK_DRIVER_FILES`) and the EULA variable it requires. Every mapping is
verified before the command starts and printed, one line each; one that failed stops here. `--print` shows the
mappings and the command and starts nothing.

The environment names the benchmark's side, as the episode scripts do: `ROBOTAGENTBENCH_RUNTIME` (its runtime
workspace) and `ROBOTAGENTBENCH_PYTHON` (its Isaac Sim Python: `/usr/local/bin/python3.11` in its image).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

IMAGE_ARGUMENT = "robotagentbench:native"     # the launcher wants a tag to print its plan; it looks nothing up then
HOME_PATH = "/tmp/rab-home"                   # the benchmark gives its container
INNER = "RAB_NAMESPACE_INNER"                 # set when this tool has already started itself in a mount namespace
LAUNCHER_PROBE = "import sys; from robotagentbench.model_examples.native_graphics import ICD_BYTES, TARGET; " \
                 "sys.stdout.buffer.write(ICD_BYTES); sys.stderr.write(TARGET)"


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess | None:
    """The command's output, or None when it could not start (named by the caller: which interpreter, which command)."""
    try:
        return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
    except OSError:
        return None


def tail(text: bytes | str, limit: int = 600) -> str:
    text = text.decode(errors="replace") if isinstance(text, bytes) else text
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def mappings(python: str, runtime: str) -> list[dict]:
    """The benchmark's own mount rows for its plan, as it orders them: a parent before what is nested in it."""
    done = run([python, "-B", "-m", "robotagentbench.namespace", "--runtime", runtime, "--image", IMAGE_ARGUMENT,
                "--plan", "--print-command"], text=True)
    if done is None:
        raise SystemExit(f"the benchmark's launcher did not start: is {python} the benchmark's interpreter, with its package?")
    if done.returncode != 0:
        raise SystemExit(f"the benchmark's launcher did not print its plan (exit {done.returncode}):\n{tail(done.stdout + done.stderr)}")
    try:
        command = json.loads(done.stdout)
    except ValueError:
        raise SystemExit(f"the benchmark's launcher printed no command:\n{tail(done.stdout)}") from None
    rows = []
    for item in command if isinstance(command, list) else []:
        if not isinstance(item, str) or not item.startswith("type=bind,"):
            continue
        fields = {}
        for part in item.split(","):
            key, found, value = part.partition("=")
            fields[key] = value if found else True
        if "src" in fields and "dst" in fields:
            rows.append({"src": fields["src"], "dst": fields["dst"], "readonly": fields.get("readonly") is True})
    return sorted(rows, key=lambda row: (len(Path(row["dst"]).parts), row["dst"]))


def cap_sys_admin() -> bool:
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return False
    for line in status.splitlines():
        if line.startswith("CapEff:"):
            return int(line.split()[1], 16) >> 21 & 1 == 1
    return False


def unshare_arguments(privileged: bool, again: list[str]) -> list[str]:
    """`unshare` as it starts this tool again in a mount namespace of its own: the mount one when CAP_SYS_ADMIN is held,
    a user namespace around it otherwise, which is what makes mount namespaces without the capability."""
    flags = ["--mount"] if privileged else ["--user", "--map-root-user", "--mount"]
    return ["unshare", *flags, "--propagation", "private", "--", *again]


def unshare_works(privileged: bool) -> bool:
    done = run(unshare_arguments(privileged, ["true"]))
    return done is not None and done.returncode == 0


def bind(rows: list[dict]) -> list[str]:
    """Bind mounts in the mount namespace of this process, which is made private first: a mount never leaves it."""
    errors = []
    private = run(["mount", "--make-rprivate", "/"])
    if private.returncode != 0:
        return [f"the mount namespace could not be made private ({tail(private.stderr, 200)}); no mount was made"]
    for row in rows:
        try:
            if not os.path.lexists(row["dst"]):          # a mount over a file is made over the file as it is
                Path(row["dst"]).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            errors.append(f"{row['dst']}: {exc}")
            continue
        done = run(["mount", "--bind", row["src"], row["dst"]])
        if done.returncode == 0 and row["readonly"]:
            done = run(["mount", "-o", "remount,bind,ro", row["dst"]])
        if done.returncode != 0:
            errors.append(f"{row['dst']}: {tail(done.stderr, 200)}")
    return errors


NGX = "libnvidia-ngx.so"
HIDE_NGX = "CAPTAIN_HIDE_NGX"            # 1: an empty file over the driver's NGX library (scene_server._loader_path says why)


def masks(directories: Sequence[str], ldconfig: str, stub: Path) -> list[dict]:
    """Where CAPTAIN_HIDE_NGX is set: a row that puts ``stub`` (an empty file) over every ``libnvidia-ngx.so*`` the
    loader would find - in the directories the platform fills and in ldconfig's own list - as the load-path stub cannot
    where something finds the library by its full path."""
    if os.environ.get(HIDE_NGX) != "1":
        return []
    found: set[str] = set()
    for line in ldconfig.splitlines():
        if NGX in line and "=>" in line:
            found.add(line.split("=>", 1)[1].strip().split()[0])
    for directory in directories:
        found.update(glob.glob(os.path.join(directory, NGX + "*")))
    rows = []
    for path in sorted(found):
        if os.path.isfile(path):
            rows.append({"src": str(stub), "dst": path, "readonly": True})
    return rows


def symlink(rows: list[dict]) -> list[str]:
    errors = []
    for row in rows:
        dst = Path(row["dst"])
        outer = [Path(other["dst"]) for other in rows if other is not row and Path(other["dst"]) in dst.parents]
        if outer:                                    # the link's parent would be made inside the other mapping's source
            errors.append(f"{dst}: nested in {outer[0]}; a mount is needed for it")
            continue
        if os.path.lexists(dst):
            if dst.is_symlink() and os.path.realpath(dst) == os.path.realpath(row["src"]):
                continue                            # made by an earlier run
            errors.append(f"{dst}: exists already and is no link to {row['src']}")
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(row["src"], dst)
        except OSError as exc:
            errors.append(f"{dst}: {exc}")
    return errors


def verified(rows: list[dict], how: str) -> list[str]:
    """What does not hold after the mappings were made: the two paths are not the same directory."""
    if how == "symlink":
        return [f"{row['dst']}: does not lead to {row['src']}" for row in rows
                if not os.path.lexists(row["dst"]) or os.path.realpath(row["dst"]) != os.path.realpath(row["src"])]
    return [f"{row['dst']}: is not {row['src']}" for row in rows if not os.path.samefile(row["src"], row["dst"])]


def icd(python: str) -> tuple[str, bytes]:
    """The NVIDIA ICD the benchmark's deployment selects: its path in its container and its bytes, from its own module."""
    done = run([python, "-B", "-c", LAUNCHER_PROBE])
    if done is None:
        raise SystemExit(f"the benchmark's ICD configuration was not read: is {python} the benchmark's interpreter?")
    if done.returncode != 0 or not done.stdout.strip():
        raise SystemExit(f"the benchmark's ICD configuration was not read (exit {done.returncode}):\n{tail(done.stderr)}")
    return done.stderr.decode().strip(), done.stdout


def choose(isolation: str) -> str:
    privileged = cap_sys_admin()
    if isolation != "auto":
        return isolation
    if os.environ.get(INNER) == "1" or not shutil.which("unshare"):     # never twice; nothing to unshare with
        return "mount" if privileged else "symlink"
    return "unshare" if unshare_works(privileged) else ("mount" if privileged else "symlink")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isolation", choices=("auto", "mount", "symlink"), default="auto")
    parser.add_argument("--runtime", default=os.environ.get("ROBOTAGENTBENCH_RUNTIME"), help="the benchmark's runtime workspace")
    parser.add_argument("--benchmark-python", default=os.environ.get("ROBOTAGENTBENCH_PYTHON") or "/usr/local/bin/python3.11")
    parser.add_argument("--print", action="store_true", help="show the mappings and the command; start nothing")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.runtime or not args.runtime.startswith("/"):
        parser.error("--runtime is an absolute path (or set ROBOTAGENTBENCH_RUNTIME)")
    if not command and not args.print:
        parser.error("no command after --")

    how = choose(args.isolation)
    rows = mappings(args.benchmark_python, args.runtime)
    if args.print:
        for row in rows:
            print(f"{how:<8} {row['dst']}  <-  {row['src']}{'  ro' if row['readonly'] else ''}")
        print("command:", " ".join(command) or "(none)")
        return 0
    if not command:
        parser.error("no command after --")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y", "1"):
        raise SystemExit("OMNI_KIT_ACCEPT_EULA is not YES: NVIDIA's Omniverse license has to be accepted in the job's "
                         "environment, as the benchmark's own launcher requires before a native run")

    if how == "unshare":                            # a mount namespace of this process's own, then this tool again in it
        again = [sys.executable, os.path.abspath(__file__), "--isolation", "mount", "--runtime", args.runtime,
                 "--benchmark-python", args.benchmark_python, "--", *command]
        os.execvpe("unshare", unshare_arguments(cap_sys_admin(), again), {**os.environ, INNER: "1"})

    if how == "mount":                   # beside the load-path stub (scene_server._loader_path): the library hidden outright
        stub = Path(tempfile.gettempdir()) / "captain-without-ngx-empty"
        stub.write_bytes(b"")
        listed = run(["ldconfig", "-p"], text=True)
        rows = rows + masks(["/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"],
                            listed.stdout if listed is not None and listed.returncode == 0 else "", stub)
    errors = (bind if how == "mount" else symlink)(rows)
    for row in rows:
        print(f"{how:<8} {row['dst']}  <-  {row['src']}{'  ro' if row['readonly'] else ''}", flush=True)
    problems = errors + verified(rows, how)
    for problem in problems:
        print(f"failed  {problem}", file=sys.stderr)
    if problems:
        raise SystemExit("the benchmark's paths are not all in place; the command is not started")

    target, bytes_ = icd(args.benchmark_python)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    if not Path(target).is_file() or Path(target).read_bytes() != bytes_:
        Path(target).write_bytes(bytes_)
    Path(HOME_PATH).mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "HOME": HOME_PATH, "PYTHONDONTWRITEBYTECODE": "1", "VK_DRIVER_FILES": target}
    print(f"rab_job_namespace: {len(rows)} mappings as {how}s; VK_DRIVER_FILES={target}; running {' '.join(command)}", flush=True)
    os.execvpe(command[0], command, environment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
