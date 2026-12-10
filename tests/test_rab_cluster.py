"""Where jobs are containers: the paths the benchmark's launcher maps, made inside a job (scripts/rab_job_namespace.py),
and the settings and the steps of scripts/rab_cluster.sh, on any machine; and the SAM 3 download the models step runs.
The benchmark is a stand-in package that answers what the tool asks of the real one (its plan, its ICD); the steps run
against a work directory of the test's own, with the checkout linked under its name: in a dry run, with a `rjob` that
only records, with a `docker` (and, where it is root's, a `sudo`) that only record, and the machine's Docker and the
benchmark's asset archives over stand-ins for the machine and for the Hub; the download with a stand-in for ModelScope's CLI. Nothing is cloned, installed, built, launched, submitted or downloaded."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TOOL = SCRIPTS / "rab_job_namespace.py"
CLUSTER = SCRIPTS / "rab_cluster.sh"
SETTINGS = """export CAPTAIN_STORAGE=demo
export CAPTAIN_GPU_GROUP=demo_gpu
export CAPTAIN_IMAGE_REGISTRY=registry.example
export CAPTAIN_IMAGE_PROJECT=demo
export CAPTAIN_IMAGE_TAG=t1
export CAPTAIN_PROXY_SCRIPT=none
export CAPTAIN_SERVICE_HOST=node-7
export CAPTAIN_DEV_PYTHON=python3.11
export OMNI_KIT_ACCEPT_EULA=YES
"""

FAKE = '''
"""What scripts/rab_job_namespace.py asks of the benchmark, answered: the plan of its launcher and its ICD."""
import argparse
import json
import os
from pathlib import Path


def command(workspace):
    base = Path(workspace).resolve()
    logical = Path(os.environ["FAKE_LOGICAL_ROOT"])
    rows = [(base / "libraries/current_assets", logical / "home/lingjun/api-protocol", True),
            (base, logical / "job", False),
            (base / "source", logical / "home/lingjun/source", False)]
    if (base / "source/assets").is_dir():            # as the benchmark mounts it: nested in the library above
        rows.append((base / "source/assets", logical / "home/lingjun/api-protocol/assets", True))
    mounts = [item for row in rows for item in
              ("--mount", f"type=bind,src={row[0]},dst={row[1]}" + (",readonly" if row[2] else ""))]
    return ["docker", "run", "--rm", "--network", "none", *mounts, "--runtime", "runc", "robotagentbench:native",
            "/usr/local/bin/python3.11", "-B", "-m", "robotagentbench.example", "--runtime", "/job", "--plan"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    if args.print_command:
        print(json.dumps(command(args.runtime), indent=2))
'''
FAKE_ICD = b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.194"}}'


def load(name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def executable(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return str(path.parent)


def fake_benchmark(tmp_path: Path) -> tuple[str, str]:
    """The benchmark's package as the tool reads it, and a `python` that finds it: what the launcher would print for a
    runtime is taken from the runtime directory and FAKE_LOGICAL_ROOT; the ICD's path from FAKE_ICD_TARGET."""
    site = tmp_path / "site"
    package = site / "robotagentbench"
    (package / "model_examples").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "model_examples" / "__init__.py").write_text("")
    (package / "namespace.py").write_text(FAKE.lstrip())
    (package / "model_examples" / "native_graphics.py").write_text(
        "import os\n\nTARGET = os.environ['FAKE_ICD_TARGET']\n"
        f"ICD_BYTES = {FAKE_ICD!r}\n")
    executable(tmp_path / "bin" / "python",
               f'#!/bin/sh\nPYTHONPATH="{site}${{PYTHONPATH:+:$PYTHONPATH}}" exec "{sys.executable}" "$@"\n')
    return site, str(tmp_path / "bin" / "python")


def runtime_of(tmp_path: Path, *, nested: bool = False) -> Path:
    """The benchmark's runtime workspace as the launcher reads it; with `nested`, its source tree has an `assets`
    directory, which the launcher mounts inside its asset library: one mapping within another."""
    runtime = tmp_path / "Runtime"
    (runtime / "libraries" / "current_assets").mkdir(parents=True, exist_ok=True)
    (runtime / "source" / "assets" if nested else runtime / "source").mkdir(parents=True, exist_ok=True)
    return runtime


class Execd(Exception):
    pass


def start(tool, monkeypatch) -> dict:
    """`main` ends by becoming the command: keep what it would have become instead."""
    started: dict = {}

    def execvpe(path, args, env):
        started.update(path=path, args=list(args), env=dict(env))
        raise Execd()

    monkeypatch.setattr(os, "execvpe", execvpe)
    return started


def tooled(tmp_path, monkeypatch, eula: bool = True):
    """The tool, a benchmark stand-in and a runtime; the mappings' destinations and the ICD stay under tmp_path."""
    tool = load("rab_job_namespace", TOOL)
    site, python = fake_benchmark(tmp_path)
    runtime = runtime_of(tmp_path)
    monkeypatch.setenv("FAKE_LOGICAL_ROOT", str(tmp_path / "logical"))
    monkeypatch.setenv("FAKE_ICD_TARGET", str(tmp_path / "task_graphics" / "nvidia_original_icd.json"))
    if eula:
        monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    else:
        monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.setattr(tool, "HOME_PATH", str(tmp_path / "rab-home"))
    argv = ["--isolation", "symlink", "--runtime", str(runtime), "--benchmark-python", python]
    return tool, python, runtime, argv


def test_the_mappings_are_the_benchmarks_own_mount_rows_parents_first(tmp_path, monkeypatch):
    tool = load("rab_job_namespace", TOOL)
    site, python = fake_benchmark(tmp_path)
    runtime = runtime_of(tmp_path, nested=True)
    monkeypatch.setenv("FAKE_LOGICAL_ROOT", str(tmp_path / "logical"))
    rows = tool.mappings(python, str(runtime))
    logical = tmp_path / "logical"
    assert [(str(Path(row["dst"]).relative_to(logical)), row["readonly"]) for row in rows] == [
        ("job", False), ("home/lingjun/api-protocol", True), ("home/lingjun/source", False), ("home/lingjun/api-protocol/assets", True)]
    assert [Path(row["src"]).relative_to(runtime).as_posix() for row in rows] == [
        ".", "libraries/current_assets", "source", "source/assets"] and all(Path(row["src"]).is_absolute() for row in rows)
    shutil.rmtree(runtime / "source" / "assets")
    assert len(tool.mappings(python, str(runtime))) == 3          # what the launcher does not mount is not mapped
    executable(tmp_path / "fail" / "python", "#!/bin/sh\nexit 3\n")
    with pytest.raises(SystemExit, match="did not print its plan \\(exit 3\\)"):
        tool.mappings(str(tmp_path / "fail" / "python"), str(runtime))         # a launcher that fails
    with pytest.raises(SystemExit, match="did not start"):
        tool.mappings(str(tmp_path / "nowhere" / "python"), str(runtime))


def test_symlinks_make_the_paths_and_the_command_runs_as_the_containers(tmp_path, monkeypatch, capsys):
    tool, python, runtime, argv = tooled(tmp_path, monkeypatch)
    started = start(tool, monkeypatch)
    with pytest.raises(Execd):
        tool.main([*argv, "--", "worker", "--flag", "a b"])
    assert started["path"] == "worker" and started["args"] == ["worker", "--flag", "a b"]
    environment = started["env"]
    icd = tmp_path / "task_graphics" / "nvidia_original_icd.json"
    assert environment["HOME"] == str(tmp_path / "rab-home") and Path(environment["HOME"]).is_dir()
    assert environment["VK_DRIVER_FILES"] == str(icd) and icd.read_bytes() == FAKE_ICD
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1" and environment["OMNI_KIT_ACCEPT_EULA"] == "YES"     # kept
    assert environment["FAKE_LOGICAL_ROOT"] == str(tmp_path / "logical")                                # the rest is passed on
    rows = tool.mappings(python, str(runtime))
    assert len(rows) == 3
    for row in rows:
        assert Path(row["dst"]).is_symlink() and os.path.realpath(row["dst"]) == os.path.realpath(row["src"]), row
    assert "3 mappings as symlinks; VK_DRIVER_FILES=" in capsys.readouterr().out
    with pytest.raises(Execd):                                                       # a later episode finds them there and goes on
        tool.main([*argv, "--", "worker", "--flag", "a b"])
    assert started["args"] == ["worker", "--flag", "a b"]


def test_a_symlink_cannot_stand_in_for_a_nested_mapping(tmp_path, monkeypatch, capsys):
    tool, python, runtime, argv = tooled(tmp_path, monkeypatch)
    (runtime / "source" / "assets").mkdir()            # the launcher's nested mapping is back
    started = start(tool, monkeypatch)
    with pytest.raises(SystemExit, match="not all in place"):
        tool.main([*argv, "--", "worker"])
    assert not started and "a mount is needed for it" in capsys.readouterr().err
    job = tmp_path / "logical" / "job"
    job.unlink()
    job.mkdir()                                        # something else is at the path: not written over
    with pytest.raises(SystemExit, match="not all in place"):
        tool.main([*argv, "--", "worker"])
    assert job.is_dir() and "exists already and is no link to" in capsys.readouterr().err


def test_the_eula_and_the_command_are_required_and_print_starts_nothing(tmp_path, monkeypatch, capsys):
    tool, python, runtime, argv = tooled(tmp_path, monkeypatch, eula=False)
    started = start(tool, monkeypatch)
    with pytest.raises(SystemExit, match="OMNI_KIT_ACCEPT_EULA is not YES"):
        tool.main([*argv, "--", "worker"])
    assert tool.main([*argv, "--print", "--", "worker", "--x"]) == 0     # admitted without the EULA: it starts nothing
    with pytest.raises(SystemExit):                                           # no command to start
        tool.main(argv)
    with pytest.raises(SystemExit):
        tool.main([*argv[:2], "--runtime", "relative/path", "--benchmark-python", python, "--", "worker"])
    assert not started and not (tmp_path / "logical").exists() and not (tmp_path / "task_graphics").exists()
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 4 and all(line.startswith("symlink ") for line in printed[:3])
    assert printed[0].endswith("<-  " + str(runtime)) and printed[-1] == "command: worker --x"


def test_how_the_mappings_are_made_is_chosen_from_what_the_job_can_do(tmp_path, monkeypatch):
    tool = load("rab_job_namespace", TOOL)
    monkeypatch.delenv(tool.INNER, raising=False)
    monkeypatch.setattr(tool.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(tool, "cap_sys_admin", lambda: True)
    assert tool.unshare_arguments(True, ["again"]) == ["unshare", "--mount", "--propagation", "private", "--", "again"]
    assert tool.choose("auto") == "unshare" and tool.choose("mount") == "mount" and tool.choose("symlink") == "symlink"
    monkeypatch.setattr(tool, "unshare_works", lambda privileged: not privileged)   # the capability alone gets no namespace
    assert tool.choose("auto") == "mount"                  # ...then in the job's own, where they stay for the job's life
    monkeypatch.setattr(tool, "cap_sys_admin", lambda: False)
    assert tool.unshare_arguments(False, ["again"]) == ["unshare", "--user", "--map-root-user", "--mount", "--propagation", "private", "--", "again"]
    assert tool.choose("auto") == "unshare"                # what bubblewrap needs too: a mount namespace of the job's own
    monkeypatch.setattr(tool, "unshare_works", lambda privileged: False)
    assert tool.choose("auto") == "symlink"
    monkeypatch.setattr(tool, "cap_sys_admin", lambda: True)
    monkeypatch.setattr(tool.shutil, "which", lambda name: None)
    assert tool.choose("auto") == "mount"                  # nothing to unshare with
    monkeypatch.setattr(tool.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(tool, "unshare_works", lambda privileged: True)
    monkeypatch.setenv(tool.INNER, "1")
    assert tool.choose("auto") == "mount"                  # never twice: inside the namespace the mappings are made as they are


def work_of(path: Path, settings: str = SETTINGS) -> Path:
    """A work directory on a shared volume: the checkout under its name, and the settings beside it."""
    (path / "rab").mkdir(parents=True, exist_ok=True)
    if not (path / "CaPtain-Harness").exists():
        os.symlink(ROOT, path / "CaPtain-Harness")
    if settings is not None:
        (path / "env.sh").write_text(settings)
    return path


def environment(work: Path, dry: bool, env: dict | None = None) -> dict:
    """The test's environment stands in for the image's: ROBOTAGENTBENCH_GPU is given, so no nvidia-smi is asked."""
    names = {name: value for name, value in os.environ.items()
             if not name.startswith(("CAPTAIN_", "RAB_", "ROBOTAGENTBENCH_"))
             and name.lower() not in ("http_proxy", "https_proxy", "no_proxy", "ftp_proxy")}
    return {**names, "CAPTAIN_WORK": str(work), "ROBOTAGENTBENCH_GPU": "0",
            **({"RAB_DRY_RUN": "1"} if dry else {}), **(env or {})}


def rab(step: str, *args, work: Path, dry: bool = True, env: dict | None = None, source: bool = False):
    """One step in a fresh bash: the script executed (as a job is), or sourced and `rab` called (as on the development
    machine), in `environment`'s."""
    command = ["bash", "-c", "source '" + str(CLUSTER) + "'; rab " + " ".join([step, *args])] if source else ["bash", str(CLUSTER), step, *args]
    return subprocess.run(command, cwd=work, env=environment(work, dry, env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def fake_rjob(path: Path) -> tuple[str, Path]:
    """A `rjob` that records what it is given, one call a line, and submits nothing; its directory, and the record."""
    log = path / "rjob.log"
    return executable(path / "rbin" / "rjob", f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{log}"\n'), log


def fake_docker(path: Path, *, free_gb: int = 500) -> tuple[str, Path]:
    """A `docker`, a `sudo`, an `id`, a `systemctl` and a `df` that answer what the Docker steps ask: the daemon is up
    unless FAKE_DOCKER_DENIED is set (then its socket is root's alone), keeps its images where FAKE_DOCKER_ROOT says with
    `free_gb` there, pulls unless FAKE_DOCKER_PULL is `timeout` (it cannot leave the machine) or `limit` (Docker Hub's
    anonymous pull limit is spent), has a container running where FAKE_DOCKER_CONTAINERS is set, has no image and fails
    every build, so that a step ends before anything else is fetched; `sudo` only runs what it is given; `id -u` says 0
    where FAKE_ROOT is set, 1000 otherwise. Their directory, and the record of what docker was asked."""
    log = path / "docker.log"
    sudo = executable(path / "dbin" / "sudo", f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{path / "sudo.log"}"\nexec "$@"\n')
    executable(path / "dbin" / "df", '#!/bin/sh\necho "Filesystem 1024-blocks Used Available Capacity Mounted on"\n'
                                   'echo "/dev/x 100 50 $(( ' + str(free_gb) + ' * 1048576 )) 100% /"\n')
    executable(path / "dbin" / "id", '#!/bin/sh\n[ -z "${FAKE_ROOT:-}" ] && echo 1000 || echo 0\n')
    executable(path / "dbin" / "systemctl", f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{path / "systemctl.log"}"\n')
    executable(path / "dbin" / "docker", '''#!/bin/sh
printf '%s\\n' "$*" >> "LOG"
case "$1" in
  info) if [ -n "${FAKE_DOCKER_DENIED:-}" ]; then echo "permission denied while trying to connect to the Docker daemon socket"; exit 1; fi
        [ "$2" != --format ] || echo "${FAKE_DOCKER_ROOT:-/var/lib/nothing}"
        exit 0 ;;
  pull) case "${FAKE_DOCKER_PULL:-ok}" in
          timeout) echo 'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp 1.2.3.4:443: i/o timeout'; exit 1 ;;
          limit) echo 'Error response from daemon: toomanyrequests: You have reached your unauthenticated pull rate limit'; exit 1 ;;
        esac
        echo sha256:deadbeef ;;
  ps) [ -z "${FAKE_DOCKER_CONTAINERS:-}" ] || echo c17 ;;
  rmi) exit 0 ;;
  build) exit 3 ;;
  image) exit 1 ;;
esac
'''.replace("LOG", str(log)))
    return sudo, log


def test_the_settings_are_created_once_and_placeholders_stop_every_step(tmp_path):
    work = work_of(tmp_path, settings=None)
    first = rab("settings", work=work, source=True)
    assert first.returncode == 127 and "settings created at " + str(work / "env.sh") in first.stdout     # 1, then no `rab`
    assert (work / "env.sh").read_text() == (SCRIPTS / "rab_cluster.env").read_text()
    again = rab("settings", work=work, source=True)
    assert again.returncode == 127 and "fill CAPTAIN_STORAGE in" in again.stdout and "rab: command not found" in again.stdout
    (work / "env.sh").write_text(SETTINGS)
    settings = rab("settings", work=work)
    assert settings.returncode == 0 and "CAPTAIN_SERVICE_HOST       node-7" in settings.stdout
    assert "RAB_CONFIG                 " + str(work / "rab" / "config.json") in settings.stdout
    assert "CAPTAIN_IMAGE              registry.example/demo/captain-rab:t1" in settings.stdout
    assert "CAPTAIN_SERVICES_IMAGE     registry.example/demo/captain-rab-sam3:t1" in settings.stdout
    assert "RAB_ROOT                   " + str(work / "RobotAgentBench") in settings.stdout
    usage = rab("no-such-step", work=work)
    assert usage.returncode == 1 and "development machine" in usage.stdout and "in a job (rab shell)" in usage.stdout
    assert rab("", work=work, source=True).returncode == 0                      # `rab` alone: the steps


def test_the_development_machine_steps_in_a_dry_run(tmp_path):
    work = work_of(tmp_path)
    assert rab("proxy", work=work).stdout == ""                                  # `none`: nothing to source
    assert rab("pull", work=work).stdout.strip() == "git -C " + str(ROOT) + " pull --ff-only"     # no proxy to source: none
    login = rab("login", work=work).stdout.splitlines()
    assert login == ["rab: user is the Access Key of the platform (密钥管理), one made with the scope 镜像操作 as its manual asks; password its Secret Key",
                     "docker login registry.example "]
    setup = rab("setup", work=work)
    assert setup.returncode == 0 and f"git clone --branch main https://github.com/AetherLabsAI/RobotAgentBench.git {work}/RobotAgentBench" in setup.stdout
    assert f"in {work}/RobotAgentBench:\n{work}/RobotAgentBench/.venv/bin/python -m robotagentbench assets fetch resources/assets-0.1.7.json" in setup.stdout
    assert f"python3.11 -I {ROOT}/scripts/rab_assets.py {work}/RobotAgentBench/resources/assets-0.1.7.json {work}/rab/downloads" in setup.stdout
    assert "assets configure resources/assets-0.1.7.json" in setup.stdout and "--profile room" in setup.stdout
    assert "saved_instance_release.download --manifest resources/saved-instances-0.2.17.json" in setup.stdout
    models = rab("models", work=work)
    assert models.returncode == 0 and f"python3.11 -m venv {work}/tools" in models.stdout and models.stdout.count("-m venv") == 1
    assert f"{work}/tools/bin/pip install huggingface_hub" in models.stdout and f"{work}/tools/bin/pip install modelscope" in models.stdout
    assert f"env HF_CLI={work}/tools/bin/hf MODELSCOPE_CLI={work}/tools/bin/modelscope CAPTAIN_MODELS_DIR={work}/models " \
           f"CAPTAIN_HUB_FETCH=python3.11\\ -I\\ {ROOT}/scripts/rab_hub.py {ROOT}/scripts/download_models.sh policy sam3 molmo2" in models.stdout
    assert "HF_TOKEN" not in models.stdout                        # no step needs a token: SAM 3 comes from ModelScope
    for name in ("hf", "pip"):                                     # the tools of an earlier run: only what is missing is installed
        executable(work / "tools" / "bin" / name, "#!/bin/sh\n")
    partial = rab("models", work=work)
    assert partial.returncode == 0 and partial.stdout.count("pip install") == 1 and "pip install modelscope" in partial.stdout
    assert "-m venv" not in partial.stdout
    images = rab("images", work=work)
    assert images.returncode == 0 and f"in {work}/RobotAgentBench:\ndocker build --platform linux/amd64 -f docker/Dockerfile -t robotagentbench:native ." in images.stdout
    assert f"env DOCKER_PLATFORM=linux/amd64 {ROOT}/scripts/rab_job_image.sh --tag registry.example/demo/captain-rab:t1 --push" in images.stdout
    assert "--target sam3 --tag registry.example/demo/captain-rab-sam3:t1 --push" in images.stdout
    proxied = rab("images", work=work, env={"https_proxy": "http://proxy.example:3128", "no_proxy": "localhost,.example"})
    assert ("docker build --build-arg HTTPS_PROXY=http://proxy.example:3128 --build-arg NO_PROXY=localhost" in proxied.stdout
            or "docker build --build-arg https_proxy=http://proxy.example:3128 --build-arg no_proxy=localhost" in proxied.stdout), proxied.stdout
    restored = rab("restore", "2", work=work)
    assert restored.returncode == 0
    gen = f"{ROOT}/eval/transfer/robotagentbench/gen_tasks.py"
    assert f"python3 -I {gen} --release {work}/rab/SavedConfigurations/release.json " in restored.stdout
    assert f"{work}/RobotAgentBench/.venv/bin/python {ROOT}/scripts/rab_scene_launch.py restore --runtime {work}/rab/Runtime" in restored.stdout
    assert f"--tasks {work}/rab/release-e2.jsonl" in restored.stdout and f"--output-root {work}/rab/launches" in restored.stdout
    assert "--image registry.example/demo/captain-rab:t1 " in restored.stdout            # the episode jobs' image: its BLAS kernel
    assert restored.stdout.count("--launch-of-selection") == 1
    kernel = subprocess.run(["bash", "-c", "source '" + str(CLUSTER) + "'; echo \"${OPENBLAS_CORETYPE:-unset}\""],
                            env=environment(work, True, {"OPENBLAS_CORETYPE": "Haswell"}), stdout=subprocess.PIPE, text=True)
    assert kernel.stdout.strip() == "Haswell"                                      # what the shell has already is left alone
    avx512 = subprocess.run(["grep", "-q", "-w", "avx512f", "/proc/cpuinfo"]).returncode == 0
    chosen = subprocess.run(["bash", "-c", "source '" + str(CLUSTER) + "'; echo \"$OPENBLAS_CORETYPE\""],
                            env=environment(work, True), stdout=subprocess.PIPE, text=True).stdout.strip()
    assert chosen == ("SkylakeX" if avx512 else "Haswell")                        # the benchmark's registered geometry's kernels, where they run


def test_docker_is_the_users_and_where_it_is_roots_only_the_docker_command_is(tmp_path):
    fakes, log = fake_docker(tmp_path)
    work = work_of(tmp_path / "work")
    env = {"PATH": fakes + os.pathsep + os.environ["PATH"]}
    refused = rab("login", work=work, dry=False, env=env | {"FAKE_DOCKER_DENIED": "1"})
    assert refused.returncode == 1 and refused.stdout.splitlines() == [
        "rab: Docker answers only to root here. Put CAPTAIN_DOCKER_SUDO=1 in " + str(work / "env.sh")
        + " and source this file again: the docker command alone runs as sudo then, and nothing on the volume is root's"]
    assert log.read_text().splitlines() == ["info"]
    log.write_text("")
    mine = rab("login", work=work, dry=False, env=env)
    assert mine.returncode == 0 and log.read_text().splitlines() == ["info", "login registry.example"]
    assert not (tmp_path / "sudo.log").exists()                             # the user's own Docker: sudo is never asked

    sudoed = work_of(tmp_path / "sudoed", SETTINGS + "export CAPTAIN_DOCKER_SUDO=1\n")
    wrapper = sudoed / "tools" / "bin" / "docker"
    shell = "source '" + str(CLUSTER) + "'"                                  # as the development machine has it: sourced in each shell
    shown = subprocess.run(["bash", "-c", shell + "; command -v docker; echo DOCKER=$DOCKER; " + shell + "; echo $PATH; rab login"],
                           cwd=sudoed, env=environment(sudoed, False, env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = shown.stdout.splitlines()
    assert lines[:2] == [str(wrapper), "DOCKER=" + str(wrapper)]
    assert shown.returncode == 0 and lines[2].split(os.pathsep)[0] == str(wrapper.parent) and lines[2].count(str(wrapper.parent)) == 1
    assert wrapper.read_text() == f'#!/bin/sh\nexec sudo {fakes}/docker "$@"\n'     # the installed one, not itself
    assert wrapper.stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "sudo.log").read_text().splitlines() == [f"{fakes}/docker info", f"{fakes}/docker login registry.example"]


def test_the_images_step_takes_the_pinned_base_images_from_two_routes_and_says_whose_the_failure_is(tmp_path):
    work = work_of(tmp_path / "work")
    (work / "RobotAgentBench" / "docker").mkdir(parents=True)
    refs = [f"{name}@sha256:{char * 64}" for name, char in zip(("node", "python", "ubuntu"), "abc")]     # as its Dockerfile pins them
    (work / "RobotAgentBench" / "docker" / "Dockerfile").write_text(f"FROM {refs[0]} AS node\nFROM {refs[1]} AS python\nFROM {refs[2]}\n")
    routes = lambda ref: [f"pull --platform linux/amd64 --quiet public.ecr.aws/docker/library/{ref}",      # ECR's mirror: the same digests
                          f"pull --platform linux/amd64 --quiet {ref}"]                                    # then the pinned name by the daemon's route
    fakes, log = fake_docker(tmp_path / "stuck")
    env = {"PATH": fakes + os.pathsep + os.environ["PATH"], "FAKE_DOCKER_ROOT": str(tmp_path)}
    stuck = rab("images", work=work, dry=False, env=env | {"FAKE_DOCKER_PULL": "timeout"})
    timeout = 'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp 1.2.3.4:443: i/o timeout'
    assert stuck.returncode == 1 and stuck.stdout.splitlines() == [
        f"rab: Docker keeps its images at {tmp_path}, with 500 GB free there",
        f"rab: pulling {refs[0]}", timeout, "rab: not from ECR's public mirror of Docker Hub: the daemon's own route, then", timeout,
        f"rab: the daemon gets {refs[0]} neither from ECR's mirror of Docker Hub nor by its own route: what it lacks is the machine's "
        "(as root, rab dockerd sets it: the daemon's way out of the machine, and a registry mirror where Docker Hub's anonymous pull "
        "limit is spent for the laboratory's shared address: the guide, 011 镜像仓库问题, 如何在开发机上配置 Docker Daemon 使用 http/https 代理)"]
    assert log.read_text().splitlines() == ["info", "image inspect robotagentbench:native", "info --format {{.DockerRootDir}}", *routes(refs[0])]

    fakes, log = fake_docker(tmp_path / "room", free_gb=1)
    built = rab("images", work=work, dry=False, env=env | {"PATH": fakes + os.pathsep + os.environ["PATH"]})
    assert built.returncode == 3                                     # the build's own end: nothing further is fetched
    assert [line for line in built.stdout.splitlines() if line.startswith("rab:")] == [
        f"rab: Docker keeps its images at {tmp_path}, with 1 GB free there",
        "rab: the three images want about 80 GB: a bigger data disk (its size is set when the development machine is created), "
        "or Docker's data moved (the guide, 011 镜像仓库问题: data-root)",
        *(line for ref in refs for line in (
            f"rab: pulling {ref}",
            "rab: its layers came from the public mirror of Docker Hub on ECR; the pinned name itself goes by the daemon's own route"))]
    assert log.read_text().splitlines()[3:] == [line for ref in refs for line in routes(ref)] + [
        "build --platform linux/amd64 -f docker/Dockerfile -t robotagentbench:native ."]


def test_dockerd_sets_the_machine_only_where_it_is_not_set(tmp_path):
    """The one step that is root's: as another user it stops; where the daemon already gets Docker Hub it changes nothing;
    else it writes the daemon's proxy (the shell's), restarts Docker where no container runs, and where that is not enough
    adds the registry mirror to daemon.json, keeping what was there and a copy of the file as it was."""
    fakes, log = fake_docker(tmp_path)
    work = work_of(tmp_path / "work")
    etc = tmp_path / "etc"
    (etc / "docker").mkdir(parents=True)
    original = '{\n    "data-root": "/data/docker"\n}\n'
    (etc / "docker" / "daemon.json").write_text(original)
    env = {"PATH": fakes + os.pathsep + os.environ["PATH"], "RAB_ETC": str(etc), "http_proxy": "http://proxy.example:3128",
           "https_proxy": "http://proxy.example:3128", "no_proxy": "localhost,.example"}
    calls, dropin, config = tmp_path / "systemctl.log", etc / "systemd" / "system" / "docker.service.d" / "http-proxy.conf", etc / "docker" / "daemon.json"
    refused = rab("dockerd", work=work, dry=False, env=env)
    assert refused.returncode == 1 and refused.stdout.strip() == f"rab: the machine's Docker is root's to set: sudo bash '{CLUSTER}' dockerd"
    assert not dropin.exists() and not calls.exists() and config.read_text() == original
    bare = rab("dockerd", work=work, env={key: value for key, value in env.items() if "proxy" not in key})
    assert bare.returncode == 0 and "HTTP_PROXY=<the proxy rab proxy gives this shell>" in bare.stdout     # a dry run before rab proxy
    assert not dropin.exists()

    shown = rab("dockerd", work=work, env=env | {"FAKE_ROOT": "1"}).stdout.splitlines()
    assert shown[0] == "rab: the daemon's proxy is written to " + str(dropin)
    assert [line.split() for line in shown[1:]] == [             # what it would write, then the restart, word for word
        f"mkdir -p {dropin.parent}; write [Service] Environment HTTP_PROXY=http://proxy.example:3128 HTTPS_PROXY=http://proxy.example:3128 "
        f"NO_PROXY=localhost,.example to {dropin}".split(), ["systemctl", "daemon-reload"], ["systemctl", "restart", "docker"]]
    assert not dropin.exists() and not calls.exists() and config.read_text() == original

    fine = rab("dockerd", work=work, dry=False, env=env | {"FAKE_ROOT": "1"})
    assert fine.returncode == 0 and fine.stdout.strip() == "rab: the daemon gets images from Docker Hub: nothing to set"
    assert log.read_text().splitlines() == ["info", "pull -q hello-world", "rmi -f hello-world"]
    assert not dropin.exists() and not calls.exists() and config.read_text() == original

    busy = rab("dockerd", work=work, dry=False, env=env | {"FAKE_ROOT": "1", "FAKE_DOCKER_PULL": "timeout", "FAKE_DOCKER_CONTAINERS": "1"})
    assert busy.returncode == 1 and busy.stdout.splitlines()[-1] == "rab: containers are running (docker ps): stop them, then rab dockerd again"
    assert dropin.read_text() == ('[Service]\nEnvironment="HTTP_PROXY=http://proxy.example:3128"\n'
                                  'Environment="HTTPS_PROXY=http://proxy.example:3128"\nEnvironment="NO_PROXY=localhost,.example"\n')
    assert not calls.exists() and config.read_text() == original           # written, but nothing restarted over running containers
    dropin.unlink()

    set_ = rab("dockerd", work=work, dry=False, env=env | {"FAKE_ROOT": "1", "FAKE_DOCKER_PULL": "limit"})
    limit = "Error response from daemon: toomanyrequests: You have reached your unauthenticated pull rate limit"
    assert set_.returncode == 1 and set_.stdout.splitlines() == [           # each asking of the daemon says what it answered
        limit, "rab: the daemon's proxy is written to " + str(dropin), limit,
        "rab: still not: https://docker.1ms.run goes into " + str(config) + " (registry-mirrors, as the guide's daemon.json has it); "
        "the file as it was is kept in " + str(work / "rab" / "docker"), limit,
        "rab: not yet: what docker pull hello-world says is what the daemon still lacks (the guide, 011 镜像仓库问题); rab images takes the "
        "base images it pins from the public mirror of Docker Hub on ECR either way"]
    assert calls.read_text().splitlines() == ["daemon-reload", "restart docker", "daemon-reload", "restart docker"]
    assert json.loads(config.read_text()) == {"data-root": "/data/docker", "registry-mirrors": ["https://docker.1ms.run"]}
    kept = list((work / "rab" / "docker").glob("daemon.json.*"))
    assert len(kept) == 1 and kept[0].read_text() == original
    custom = rab("dockerd", work=work, dry=False, env=env | {"FAKE_ROOT": "1", "FAKE_DOCKER_PULL": "limit", "CAPTAIN_DOCKER_MIRROR": "https://mirror.example"})
    assert custom.returncode == 1 and json.loads(config.read_text())["registry-mirrors"] == ["https://mirror.example", "https://docker.1ms.run"]
    assert dropin.exists()                                                     # there already: not written twice
    no_proxy = rab("dockerd", work=work, dry=False, env={key: value for key, value in (env | {"FAKE_ROOT": "1"}).items() if "proxy" not in key})
    assert no_proxy.returncode == 1 and "rab: this shell has no proxy to give the daemon (http_proxy, https_proxy): rab proxy first" in no_proxy.stdout


def test_devpython_puts_a_python_beside_the_settings_or_says_one_is_there(tmp_path):
    work = work_of(tmp_path / "work")
    put = rab("devpython", work=work).stdout.splitlines()
    assert [line.rstrip() for line in put[:4]] == [                    # said, command for command (each ends in a space)
        f"mkdir -p {work}/devpython", "sh -c curl\\ -LsSf\\ https://astral.sh/uv/install.sh\\ \\|\\ sh",
        f"{work}/devpython/bin/uv python install 3.11",
        f"ln -sfn {work}/devpython/python/cpython-3.11\\*/bin/python3.11 {work}/devpython/python3.11"]   # the build uv will have put there
    assert put[4] == f"export CAPTAIN_DEV_PYTHON={work}/devpython/python3.11   # put here by rab devpython: uv's standalone Python 3.11, beside this file   # into {work}/env.sh, in the place of its commented line"
    assert not (work / "devpython").exists()                                  # said, not put
    (work / "devpython").mkdir()
    executable(work / "devpython" / "python3.11", '#!/bin/sh\necho "Python 3.11.18"\n')
    there = rab("devpython", work=work, dry=False)
    assert there.returncode == 0 and there.stdout.strip() == f"rab: {work}/devpython/python3.11 is there (Python 3.11.18)"
    machine = executable(tmp_path / "pbin" / "python3.11", '#!/bin/sh\n[ "$1" = -V ] && echo "Python 3.11.9"\n')
    plain = work_of(tmp_path / "plain", SETTINGS.replace("export CAPTAIN_DEV_PYTHON=python3.11\n", ""))
    has = rab("devpython", work=plain, dry=False, env={"PATH": machine + os.pathsep + os.environ["PATH"]})
    assert has.returncode == 0 and has.stdout.strip() == f"rab: this machine has {machine}/python3.11 (Python 3.11.9): nothing to put beside env.sh"


def test_the_restore_runs_as_the_user_a_job_runs_as(tmp_path):
    """The benchmark's scene server, in a job, serves only the deployment its own user prepared; jobs run as root."""
    fakes, _ = fake_docker(tmp_path)
    work = work_of(tmp_path)
    env = {"PATH": fakes + os.pathsep + os.environ["PATH"]}
    refused = rab("restore", work=work, dry=False, env=env)
    assert refused.returncode == 1 and refused.stdout.splitlines() == [
        "rab: the restore runs as root, the user a job runs as (what another user restores here, no job can use): "
        f"sudo bash '{CLUSTER}' restore 1"]
    as_root = rab("restore", work=work, dry=False, env=env | {"FAKE_ROOT": "1"})
    assert as_root.returncode != 0 and "the restore runs as root" not in as_root.stdout     # on to what it needs: the release here is missing


def test_the_restore_ends_with_one_line_of_what_is_there_and_names_what_is_not(tmp_path):
    """A list of three saved instances, two restored: the last line of `rab restore` counts them and names the third, and
    the step ends false there (the task list of those restored is written all the same); all three: true."""
    work = work_of(tmp_path)
    for name in ("bake_bread_e01", "host_guests_e01", "long_task_16_e01"):
        (work / "rab" / "launches" / name).mkdir(parents=True)
    for name in ("bake_bread_e01", "host_guests_e01"):
        (work / "rab" / "launches" / name / "selection.json").write_text("{}")
    (work / "rab" / "release-e1.jsonl").write_text("".join(json.dumps({"name": name, "rab_episode": 1}) + "\n" for name in
                                                      ("bake_bread_e01", "host_guests_e01", "long_task_16_e01")) + "\n")
    (work / "rab" / "tasks-e1.jsonl").write_text(json.dumps({"name": "bake_bread_e01"}) + "\n")
    count = lambda: subprocess.run(["bash", "-c", "source '" + str(CLUSTER) + "'; rab_restore_count \"$1\" \"$2\" \"$3\"", "bash",
                                    str(work / "rab" / "release-e1.jsonl"), str(work / "rab" / "launches"), str(work / "rab" / "tasks-e1.jsonl")],
                                   env=environment(work, True), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)   # noqa: E731
    partial = count()
    assert partial.returncode == 1 and partial.stdout == (
        f"rab: 2 of 3 instances restored into {work}/rab/launches; {work}/rab/tasks-e1.jsonl has 1 with a launch file in this runtime; "
        "not restored: long_task_16_e01\n"), partial.stdout
    (work / "rab" / "launches" / "long_task_16_e01" / "selection.json").write_text("{}")
    whole = count()
    assert whole.returncode == 0 and whole.stdout == (
        f"rab: 3 of 3 instances restored into {work}/rab/launches; {work}/rab/tasks-e1.jsonl has 1 with a launch file in this runtime\n")


def test_the_asset_archives_are_fetched_again_where_a_connection_stands_still(tmp_path):
    """scripts/rab_assets.py against a stand-in for the Hub: one archive whose first connection ends early (the next one
    starts from what is there), one the Hub says 429 to first, one that is in the cache already, beside what the
    benchmark's own fetch left of another."""
    payload = bytes(range(256)) * 300
    asks = []

    class Hub(BaseHTTPRequestHandler):
        def do_GET(self):
            asks.append(self.path)
            first = asks.count(self.path) == 1
            if self.path.endswith("late.tar.gz") and first:
                self.send_response(429)                                      # the Hub limits the laboratory's shared address
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path.endswith("early.tar.gz") and not self.headers.get("Range"):
                self.send_response(200)                                      # this connection ends before the file does
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:10000])
                self.wfile.flush()
                self.close_connection = True
            else:
                start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(payload) - start))
                self.end_headers()
                self.wfile.write(payload[start:])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    manifest = tmp_path / "assets.json"
    record = {"sha256": "0" * 64, "bytes": len(payload), "members": {}}
    manifest.write_text(json.dumps({"hosting": {"repository": "demo/assets", "revision": "rev"},
                                    "archives": {name: record for name in ("early.tar.gz", "late.tar.gz", "kept.tar.gz")}}))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "kept.tar.gz").write_bytes(payload)
    (cache / "kept.tar.gz.partial").write_bytes(b"")
    run = subprocess.run([sys.executable, "-I", str(SCRIPTS / "rab_assets.py"), str(manifest), str(cache)],
                         env=environment(tmp_path, False, {"HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}"}),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    server.shutdown()
    assert run.returncode == 0, run.stdout
    assert (cache / "early.tar.gz").read_bytes() == payload and (cache / "late.tar.gz").read_bytes() == payload
    assert not (cache / "kept.tar.gz.partial").exists() and not list(cache.glob("*.urlpart"))
    assert "fetched early.tar.gz" in run.stdout and "fetched late.tar.gz" in run.stdout and "kept.tar.gz" not in run.stdout
    assert sum(path.endswith("/early.tar.gz") for path in asks) == 2 and sum(path.endswith("/late.tar.gz") for path in asks) == 2


def test_the_hub_models_are_fetched_again_where_a_connection_stands_still(tmp_path):
    """scripts/rab_hub.py against a stand-in for the Hub: its tree in two pages; the mirror that HF_ENDPOINT names answering
    308, which is followed; one file whose first connection ends early (the next one starts from what is there), one the Hub
    says 429 to first and of which an earlier start is gone on with, one that is in the directory already, one there with
    other content (fetched again); the file without a sha256 is the CLI's; the default branch and a named revision."""
    payloads = {"kept.bin": bytes(range(256)) * 500, "late.bin": b"late" * 30000, "early.bin": bytes(range(255, -1, -1)) * 400,
                "sub/wrong.bin": b"wrong" * 20000}
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    tree = [{"type": "directory", "path": "sub"}, {"type": "file", "path": "config.json", "size": 10, "oid": "0" * 40}]
    tree += [{"type": "file", "path": name, "size": len(data), "lfs": {"oid": digests[name], "size": len(data)}}
             for name, data in payloads.items()]
    asks, ranges = [], []

    class Hub(BaseHTTPRequestHandler):
        def do_GET(self):
            asks.append(self.path)
            path, _, query = self.path.partition("?")
            if "/api/" in path:                                         # what the repository is, then its tree, a page at a time
                page = 0
                if "/tree/" in path:
                    page = int(query.split("cursor=")[1]) if "cursor=" in query else 0
                    body = json.dumps(tree[page * 3:(page + 1) * 3]).encode()
                else:
                    body = json.dumps({"sha": "c0ffee"}).encode()
                if path.startswith("/api/"):                             # asked of the mirror that HF_ENDPOINT names: a 308 to the Hub,
                    self.send_response(308)                              # which Python before 3.11 does not follow by itself
                    self.send_header("Location", root + "/hub" + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                if "/tree/" in path and page == 0:
                    self.send_header("Link", f"<{root}/hub/api/models/demo/model/tree/c0ffee?recursive=true&cursor=1>; rel=\"next\"")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            name = urllib.parse.unquote(path.split("/c0ffee/")[1])
            payload, first = payloads[name], asks.count(self.path) == 1
            if name == "late.bin" and first:
                self.send_response(429)                                      # the Hub limits the laboratory's shared address
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif name == "early.bin" and not self.headers.get("Range"):
                self.send_response(200)                                      # this connection ends before the file does
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:10000])
                self.wfile.flush()
                self.close_connection = True
            else:
                start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
                ranges.append((name, start))
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(payload) - start))
                self.end_headers()
                self.wfile.write(payload[start:])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_port}"
    directory = tmp_path / "model"
    (directory / "sub").mkdir(parents=True)
    (directory / "kept.bin").write_bytes(payloads["kept.bin"])
    (directory / "sub" / "wrong.bin").write_bytes(b"other" * 100)            # not what the Hub lists: fetched again
    (directory / "late.bin.urlpart").write_bytes(payloads["late.bin"][:30000])   # what an earlier start had of it
    run = subprocess.run([sys.executable, "-I", str(SCRIPTS / "rab_hub.py"), "demo/model", "-", str(directory)],
                         env=environment(tmp_path, False, {"HF_ENDPOINT": root + "/"}),     # a slash at the end: not doubled
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert run.returncode == 0, run.stdout
    assert [line for line in run.stdout.splitlines() if line.startswith("fetched ")] == [   # the long ones first
        "fetched late.bin", "fetched early.bin", "fetched sub/wrong.bin"]
    assert "late.bin: HTTP Error 429: Too Many Requests; again" in run.stdout
    assert {name: (directory / name).read_bytes() for name in payloads} == payloads
    assert not list(directory.rglob("*.urlpart")) and not (directory / "config.json").exists()
    assert ("late.bin", 30000) in ranges and ("early.bin", 10000) in ranges and ("kept.bin", 0) not in ranges
    assert "/api/models/demo/model?" not in asks and "/api/models/demo/model" in asks      # the mirror first: the default branch, no query
    assert "/hub/api/models/demo/model/tree/c0ffee?recursive=true" in asks                 # then the Hub it sent the request to
    assert any("cursor=1" in path for path in asks)
    again = subprocess.run([sys.executable, "-I", str(SCRIPTS / "rab_hub.py"), "demo/model", "v1", str(directory)],
                           env=environment(tmp_path, False, {"HF_ENDPOINT": root}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert again.returncode == 0 and again.stdout == ""                      # all there: nothing fetched again
    assert "/api/models/demo/model/revision/v1" in asks and "/hub/api/models/demo/model/revision/v1" in asks
    server.shutdown()


def test_the_model_scripts_fetch_the_hubs_large_files_first_only_where_it_is_named(tmp_path):
    """scripts/models/download_{policy,molmo2}.sh run CAPTAIN_HUB_FETCH before the Hub's CLI where it is named (the
    opt-in of a network where a transfer does not finish in one process), and run nothing more where it is not."""
    models = tmp_path / "models"
    env = {name: value for name, value in os.environ.items() if not name.startswith("CAPTAIN_")}
    env |= {"CAPTAIN_MODELS_DIR": str(models), "HF_CLI": "hf"}
    script = lambda name: [str(SCRIPTS / "models" / name), "--dry-run"]             # noqa: E731
    run = lambda command: subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)   # noqa: E731
    molmo = f"+ hf download allenai/Molmo2-8B --revision e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b --local-dir {models}/Molmo2-8B"
    plain = run(script("download_molmo2.sh"))
    assert plain.returncode == 0 and plain.stdout.splitlines()[1:-1] == [f"+ mkdir -p {models}/Molmo2-8B", molmo], plain.stdout
    env["CAPTAIN_HUB_FETCH"] = "python3 -I /tools/rab_hub.py"
    hooked = run(script("download_molmo2.sh"))
    assert hooked.stdout.splitlines()[1:-1] == [f"+ mkdir -p {models}/Molmo2-8B",
                                                f"+ python3 -I /tools/rab_hub.py allenai/Molmo2-8B e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b {models}/Molmo2-8B", molmo]
    env["CAPTAIN_HUB_FETCH"] = "/tools/rab_hub.py"
    policy = run(script("download_policy.sh"))
    assert policy.stdout.splitlines()[1:-1] == [f"+ mkdir -p {models}/CaPtain-4B", f"+ /tools/rab_hub.py YijiaFan/CaPtain-4B - {models}/CaPtain-4B",
                                                f"+ hf download YijiaFan/CaPtain-4B --local-dir {models}/CaPtain-4B"]
    env.pop("CAPTAIN_HUB_FETCH")
    assert "rab_hub" not in run(script("download_policy.sh")).stdout and "rab_hub" not in run(script("download_moge.sh")).stdout


def test_whether_quota_and_a_node_are_there_is_asked_before_a_job_waits_for_them(tmp_path):
    work = work_of(tmp_path)
    log = tmp_path / "rlaunch.log"
    executable(tmp_path / "lbin" / "rlaunch", f'''#!/bin/sh
case "$1" in --help) echo "    --precise=false: a sub-option of --predict-only"; exit 0;; esac
printf '%s\\n' "$*" >> "{log}"
echo "GPU quota insufficient: now 69, limit 60"
''')
    env = {"PATH": str(tmp_path / "lbin") + os.pathsep + os.environ["PATH"], "CAPTAIN_API_KEY": "key-of-this-shell"}
    asked = rab("predict", work=work, dry=False, env=env)
    assert asked.returncode == 0 and "GPU quota insufficient: now 69, limit 60" in asked.stdout
    call = log.read_text().strip()
    assert call.endswith(" --gpu=1 --cpu=8 --memory=64000 --image=registry.example/demo/captain-rab:t1 --predict-only --precise --withhold")
    assert all(flag in call for flag in ("--charged-group=demo_gpu", "--private-machine=group", "--enable-sshd"))
    assert "CAPTAIN_API_KEY" not in asked.stdout and "key-of-this-shell" not in asked.stdout     # nothing is started: the key is not asked for
    printed = rab("predict", work=work, env={"CAPTAIN_API_KEY": "key-of-this-shell"})
    assert printed.returncode == 0 and "--predict-only" in printed.stdout and "key-of-this-shell" not in printed.stdout
    other = rab("predict", "registry.example/demo/captain-rab-sam3:t1", work=work)
    assert other.returncode == 0 and "--image=registry.example/demo/captain-rab-sam3:t1 --predict-only" in other.stdout


def test_the_jobs_that_are_submitted_carry_what_every_job_shares(tmp_path):
    work = work_of(tmp_path)
    tasks = work / "rab" / "tasks-e1.jsonl"
    tasks.write_text("".join(json.dumps({"name": f"t{k}_e01", "rab_task_name": f"t{k}", "rab_episode": 1, "rab_launch": f"/l/{k}.json"}) + "\n"
                            for k in range(5)))
    shared = ["--charged-group=demo_gpu", "--private-machine=group", "--mount=gpfs://gpfs1/demo:/mnt/shared-storage-user/demo",
              "--image-pull-policy=IfNotPresent", "--enable-sshd", "-e OMNI_KIT_ACCEPT_EULA=YES"]
    shell = rab("shell", work=work)
    assert shell.returncode == 0 and all(flag in shell.stdout for flag in shared)
    assert "--max-wait-duration=30m0s --gpu=1 --cpu=8 --memory=64000 --image=registry.example/demo/captain-rab:t1 -- bash -c" in shell.stdout
    plain = shell.stdout.replace("\\", "").replace("'", "")
    assert f"source {ROOT}/scripts/rab_cluster.sh; exec bash" in plain          # `rab` is in the job's shell
    wrapped = f"python3 {ROOT}/scripts/rab_launch_status.py --wait 30m0s -- rlaunch "   # under the relay of its waiting lines
    assert plain.startswith(wrapped) and plain.count("rlaunch ") == 1
    as_is = rab("shell", "--plain", work=work).stdout
    assert as_is.startswith("rlaunch ") and "rab_launch_status" not in as_is and "--max-wait-duration=30m0s" in as_is
    other = rab("shell", "registry.example/demo/captain-rab-sam3:t1", work=work).stdout
    assert other.startswith(wrapped) and "--image=registry.example/demo/captain-rab-sam3:t1 -- bash -c" in other
    services = rab("submit-services", work=work)
    assert services.returncode == 0 and all(flag in services.stdout for flag in shared)
    assert "--name=captain-rab-services --gpu=1 --cpu=8 --memory=200000 --image=registry.example/demo/captain-rab-sam3:t1" in services.stdout
    assert "-- bash -exc bash\\ \\'" + str(ROOT) + "/scripts/rab_cluster.sh\\'\\ job-services" in services.stdout   # run by bash, whatever its mode
    assert not (work / "rab" / "jobs.txt").exists()                             # a dry run submits, and remembers, nothing

    rbin, log = fake_rjob(tmp_path)
    env = {"PATH": rbin + os.pathsep + os.environ["PATH"]}
    served = rab("submit-services", work=work, dry=False, env=env)
    episodes = rab("submit-episodes", "1", "2", work=work, dry=False, env=env)
    assert served.returncode == 0 and episodes.returncode == 0
    calls = log.read_text().splitlines()
    assert calls[0] == "delete captain-rab-services" and calls[1].startswith("submit ") and "--name=captain-rab-services" in calls[1]
    submits = [call for call in calls if call.startswith("submit ")]
    assert len(submits) == 3 and [re.findall(r"--name=(\S+)", call)[0] for call in submits][:1] == ["captain-rab-services"]
    names = [re.findall(r"--name=(\S+)", call)[0] for call in submits]
    assert names[0] == "captain-rab-services" and all(re.fullmatch(f"captain-rab-e1-{index}-[0-9]{{8}}", names[index + 1]) for index in range(2))
    recorded = [line for line in (served.stdout + episodes.stdout).splitlines() if " submitted " in line]
    assert recorded == [f"rab: {name} submitted   (rab logs {name})" for name in names]      # what to watch, said as it is submitted
    assert (work / "rab" / "jobs.txt").read_text().splitlines() == names
    assert all(flag in calls[2] and flag in calls[3] for flag in shared)
    shards = sorted((work / "rab" / "shards-e1-x2").glob("shard_*.jsonl"))
    assert [path.name for path in shards] == ["shard_0.jsonl", "shard_1.jsonl"]
    assert [json.loads(line)["name"] for line in shards[0].read_text().splitlines()] == ["t1_e01", "t3_e01"]     # interleaved
    assert [json.loads(line)["name"] for line in shards[1].read_text().splitlines()] == ["t0_e01", "t2_e01", "t4_e01"]
    for index, call in enumerate(calls[2:]):
        assert f"--name=captain-rab-e1-{index}-" in call[:call.index(" --gpu")] and f"-e RAB_TASKS={shards[index]} --" in call   # noqa: E501
        assert "--image=registry.example/demo/captain-rab:t1" in call and call.endswith(f"-- bash -exc bash '{ROOT}/scripts/rab_cluster.sh' job-episodes")
        assert call.count(" -e ") == 2 and "--max-wait-duration" not in call     # the EULA and the list; that is rlaunch's
    assert rab("get", "captain-rab-services", work=work, dry=False, env=env).returncode == 0
    assert rab("logs", "captain-rab-services", work=work, dry=False, env=env).returncode == 0
    assert rab("stop", "captain-rab-e1-0-x", "captain-rab-e1-1-x", work=work, dry=False, env=env).returncode == 0
    assert log.read_text().splitlines()[4:7] == ["get captain-rab-services", "logs job captain-rab-services", "stop captain-rab-e1-0-x captain-rab-e1-1-x"]
    assert rab("logs", work=work, dry=False, env=env).returncode == 0             # alone: the last job submitted
    assert rab("submit-services", work=work, dry=False, env=env).returncode == 0
    stopped = rab("stop", "all", work=work, dry=False, env=env)                  # every job submitted from here, once each
    assert stopped.returncode == 0 and log.read_text().splitlines()[7:] == [
        f"logs job {names[2]}", "delete captain-rab-services", log.read_text().splitlines()[9],
        f"stop captain-rab-services {names[1]} {names[2]}"]
    fresh = work_of(tmp_path / "fresh")
    assert rab("logs", work=fresh, dry=False, env=env).returncode == 1
    for args in ((), ("all",)):
        done = rab("stop", *args, work=fresh, dry=False, env=env)
        assert done.returncode == 1 and "rab: " in done.stdout
    missing = rab("submit-episodes", "9", work=work)
    assert missing.returncode == 1 and f"no {work}/rab/tasks-e9.jsonl: rab restore 9 first" in missing.stdout
    without_eula = work_of(tmp_path / "eula", SETTINGS.replace("export OMNI_KIT_ACCEPT_EULA=YES\n", ""))
    shutil.copy(tasks, without_eula / "rab" / "tasks-e1.jsonl")
    for step in ("shell", "submit-services", "submit-episodes 1"):
        done = rab(step.split()[0], *step.split()[1:], work=without_eula, env={"OMNI_KIT_ACCEPT_EULA": ""})
        assert done.returncode == 1 and "export OMNI_KIT_ACCEPT_EULA=YES first" in done.stdout
        assert "rjob submit" not in done.stdout and "rlaunch" not in done.stdout
    privileged = work_of(tmp_path / "privileged", SETTINGS + "export CAPTAIN_JOB_PRIVILEGED=1\n")
    shutil.copy(tasks, privileged / "rab" / "tasks-e1.jsonl")
    for step in ("shell", "submit-services", "submit-episodes 1"):
        done = rab(step.split()[0], *step.split()[1:], work=privileged)
        assert "--privileged=true" in done.stdout and done.stdout.index("--privileged=true") < done.stdout.index("--gpu=1")
    unserved = rab("episode", "/nowhere/task.json", work=work_of(tmp_path / "host", SETTINGS.replace("export CAPTAIN_SERVICE_HOST=node-7\n", "")))
    assert unserved.returncode == 1 and "set CAPTAIN_SERVICE_HOST in" in unserved.stdout


def test_the_steps_inside_a_job_in_a_dry_run(tmp_path):
    work = work_of(tmp_path)
    home, runs = work / "rab", work / "runs"
    assert f"{ROOT}/scripts/rab_job_check.py --out {runs}/node-check --with-driver-check" in rab("check", work=work).stdout
    assert f"power --out {runs}/power" in rab("power", work=work).stdout
    around = rab("power", "--", "rab", "smoke", work=work).stdout
    assert f"power --out {runs}/power" in around and "around: rab smoke" in around
    for step in ("config", "smoke", "calibrate"):
        done = rab(step, work=work)
        assert done.returncode == 0 and f"--config {home}/config.json" in done.stdout, done.stdout
    smoke = rab("smoke", "--seed", "3", work=work).stdout
    assert f"scripts/rab_scene_smoke.py --config {home}/config.json --task {home}/first.json --out {runs}/smoke --seed 3" in smoke
    calibrate = rab("calibrate", work=work).stdout.splitlines()
    assert f"--out {runs}/calibrate --calibrate --force-file {home}/force_calibration.json" in calibrate[0]
    assert f"scripts/rab_config.py --template {ROOT}/configs/benchmarks/robotagentbench_g1_capx_job.json --config {home}/config.json --force-file {home}/force_calibration.json" in calibrate[1]
    for given in ([], [str(home / "first.json")], ["/mnt/shared-storage-user/demo/rab/other.json"]):     # the first task, unless one is named
        task = given[0] if given else str(home / "first.json")
        episode = rab("episode", *given, work=work)
        assert episode.returncode == 0 and episode.stdout == f"in {ROOT}:\nbash eval/transfer/run_episode.sh robotagentbench {task} {runs}/episodes \n"
    native = rab("native", "--print", "--", "true", work=work).stdout
    assert "scripts/rab_job_namespace.py --print -- true" in native
    services = rab("job-services", work=work).stdout
    assert f"{ROOT}/services/serve_policy.sh {work}/models/CaPtain-4B 8600" in services and f"{ROOT}/services/start_perception.sh all" in services
    assert f"eval/transfer/summarize.py robotagentbench {runs}/episodes --json x.json" in rab("summarize", "--json", "x.json", work=work).stdout
    assert not list(work.glob("**/rab-home")) and not list(work.glob("**/task_graphics"))     # a dry run makes nothing
    no_list = rab("job-episodes", work=work)
    assert no_list.returncode == 1 and "RAB_TASKS is not set" in no_list.stdout
    given = {"RAB_TASKS": str(work / "rab" / "shard.jsonl")}
    no_config = rab("job-episodes", work=work, env=given)
    assert no_config.returncode == 1 and f"no backend config at {home}/config.json: in a job, rab config once, after rab smoke and rab calibrate" in no_config.stdout
    (home / "config.json").write_text("{}\n")
    jobs = rab("job-episodes", work=work, env=given)
    assert jobs.returncode == 0 and f"in {ROOT}:\n/opt/captain/transfer/bin/python eval/transfer/run_jobs.py robotagentbench {home}/shard.jsonl --out {runs}/episodes" in jobs.stdout


def listening_port() -> tuple[int, object]:
    """A port that answers on this host, and the server object to close."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)

    def serve():
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            connection.close()

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1], server


def test_an_episode_waits_for_the_services_ports(tmp_path):
    work = work_of(tmp_path)
    port, server = listening_port()
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    shut = closed.getsockname()[1]
    closed.close()
    ports = f"export CAPTAIN_SERVICE_HOST=127.0.0.1 CAPTAIN_POLICY_PORT={port} CAPTAIN_SAM3_PORT={port} CAPTAIN_MOLMO_PORT={port}"
    try:
        answered = subprocess.run(["bash", "-c", f"source '{CLUSTER}' && {ports} && rab_wait_services"], cwd=work,
                                  env={**os.environ, "CAPTAIN_WORK": str(work)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert answered.returncode == 0 and answered.stdout == "", answered.stdout
        waited = subprocess.run(["bash", "-c", f"source '{CLUSTER}' && {ports} CAPTAIN_SERVICE_WAIT=1 CAPTAIN_SAM3_PORT={shut} && rab_wait_services"],
                                cwd=work, env={**os.environ, "CAPTAIN_WORK": str(work)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                timeout=60)
        assert waited.returncode == 1 and "rab: the services at 127.0.0.1 do not answer on their ports after 1 s" in waited.stdout
    finally:
        server.close()


def test_the_coding_model_can_be_an_api_elsewhere(tmp_path):
    """CAPTAIN_POLICY_API: the coding model is asked at an OpenAI-compatible API, so CaPtain-4B is neither fetched nor
    served; the services job starts the two perception services only; an episode waits for their two ports and for one
    answer of the API, sends it the key from the environment, and says nothing of the key."""
    work = work_of(tmp_path)
    api = {"CAPTAIN_POLICY_API": "1", "POLICY_URL": "https://api.example/v1", "POLICY_MODEL": "a-model"}
    models = rab("models", work=work, env=api).stdout
    assert f"{ROOT}/scripts/download_models.sh sam3 molmo2" in models and "policy" not in models[models.index("download_models.sh"):]
    served = lambda **more: [line.strip() for line in rab("job-services", work=work, **more).stdout.splitlines()]      # noqa: E731
    assert served(env=api) == [f"{ROOT}/services/start_perception.sh all"]
    assert served() == [f"{ROOT}/services/serve_policy.sh {work}/models/CaPtain-4B 8600", f"{ROOT}/services/start_perception.sh all"]

    # what the driver is given: the stand-in interpreter prints its arguments, one a line
    stand_in = tmp_path / "python"
    executable(stand_in, '#!/bin/sh\nprintf "%s\\n" "$@"\n')
    (work / "config.json").write_text("{}\n")          # the operator's config, rendered already: no template is rendered here

    def driver(**variables) -> list[str]:
        done = subprocess.run(
            [str(ROOT / "eval" / "transfer" / "run_episode.sh"), "robotagentbench", str(work / "task.json"), str(work / "runs")], cwd=work,
            env=environment(work, dry=False, env={"CAPTAIN_TRANSFER_PYTHON": str(stand_in), "STUDENT_PYTHON": "python3",
                                                  "RAB_CONFIG": str(work / "config.json"), **variables}),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        return done.stdout.splitlines()

    after = lambda lines, flag: lines[lines.index(flag) + 1]        # noqa: E731  the argument after a flag
    served_model, asked_api = driver(POLICY_MODEL="a-model"), driver(**api)     # the same model name: only the policy's flags differ
    assert [after(served_model, flag) for flag in ("--api-key-env", "--enable-thinking", "--max-output-tokens")] == ["none", "on", "4096"]
    assert "--hoist-tool-images" not in served_model
    assert [after(asked_api, flag) for flag in ("--api-key-env", "--enable-thinking", "--max-output-tokens")] == ["CAPTAIN_API_KEY", "server", "16384"]
    assert "--hoist-tool-images" in asked_api

    def rest(lines):        # the invocation without the policy's own flags, and the model's name and address: the window, the limits, the budget
        kept, skip = [], False
        for line in lines:
            if skip:
                skip = False
            elif line == "--hoist-tool-images":
                pass
            elif line in ("--api-key-env", "--enable-thinking", "--max-output-tokens", "--model", "--endpoint", "--auth"):
                skip = True
            else:
                kept.append(line)
        return kept

    assert rest(served_model) == rest(asked_api)
    keyed = driver(POLICY_MODEL="a-model", POLICY_AUTH="bearer")                  # a key and no API (POLICY_AUTH, as eval/run_episode.sh takes it): the key alone
    assert after(keyed, "--api-key-env") == "CAPTAIN_API_KEY" and rest(keyed) == rest(served_model)

    class Api(BaseHTTPRequestHandler):
        def do_GET(self):                                            # any answer says the way there is open
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    shut = closed.getsockname()[1]
    closed.close()
    port, key = server.server_port, "a-key-of-the-test"
    ports = f"export CAPTAIN_SERVICE_HOST=127.0.0.1 CAPTAIN_SAM3_PORT={port} CAPTAIN_MOLMO_PORT={port} CAPTAIN_POLICY_PORT={shut}"
    env = lambda **more: {**os.environ, "CAPTAIN_WORK": str(work), "CAPTAIN_POLICY_API": "1", "CAPTAIN_API_KEY": key,   # noqa: E731
                          "POLICY_URL": f"http://127.0.0.1:{port}/v1", "POLICY_MODEL": "a-model", **more}
    run = lambda command, **more: subprocess.run(["bash", "-c", f"source '{CLUSTER}' && {ports} && {command}"], cwd=work,   # noqa: E731
                                                env=env(**more), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    try:
        given = run('rab_services_env && echo "$POLICY_URL $POLICY_MODEL $POLICY_AUTH $SAM3_URL $MOLMO_URL $no_proxy"')
        shown = given.stdout.split()
        assert given.returncode == 0 and given.stderr == "" and shown[:5] == [
            f"http://127.0.0.1:{port}/v1", "a-model", "bearer", f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}/v1"], given.stdout
        assert len(shown) == 6 and shown[5].split(",")[-1] == "127.0.0.1"        # the services stay off the proxy
        answered = run("CAPTAIN_SERVICE_WAIT=3 rab_services_env && rab_wait_services")
        assert answered.returncode == 0 and answered.stdout == "" and answered.stderr == "", answered.stdout + answered.stderr
        no_key = run("CAPTAIN_SERVICE_WAIT=3 rab_services_env && rab_wait_services", CAPTAIN_API_KEY="")
        assert no_key.returncode == 1 and "the API's key is not in this job's environment: export CAPTAIN_API_KEY in the shell that submits" in no_key.stderr
        fallback = run('CAPTAIN_SERVICE_WAIT=3 rab_services_env && test "$CAPTAIN_API_KEY" = "$OPENAI_API_KEY" && rab_wait_services',
                       CAPTAIN_API_KEY="", OPENAI_API_KEY=key)
        assert fallback.returncode == 0 and fallback.stderr == "", fallback.stdout + fallback.stderr   # as the driver's own fallback
        away = run("CAPTAIN_SERVICE_WAIT=3 rab_services_env && rab_wait_services", POLICY_URL=f"http://127.0.0.1:{shut}/v1")
        assert away.returncode == 1 and f"the policy API at http://127.0.0.1:{shut}/v1 does not answer from this job" in away.stderr
        unnamed = run("CAPTAIN_SERVICE_WAIT=3 rab_services_env", POLICY_URL="", POLICY_MODEL="")
        assert unnamed.returncode == 1 and "POLICY_URL and POLICY_MODEL have to name the API" in unnamed.stderr
        for done in (given, answered, no_key, fallback, away, unnamed):
            assert key not in done.stdout + done.stderr                             # the key is sent, never said
    finally:
        server.shutdown()


def test_the_key_of_the_api_goes_to_the_jobs_that_ask_the_model_and_is_said_to_no_one(tmp_path):
    """With CAPTAIN_POLICY_API, `rab shell` and `rab submit-episodes` give the shell's CAPTAIN_API_KEY to the jobs (the
    launcher's own -e), the services job gets none, a shell without it is told so before anything is started, `rab settings` says
    whether it is there, and a dry run names it as this shell's: the key itself is in no line printed."""
    work = work_of(tmp_path)
    (work / "rab" / "tasks-e1.jsonl").write_text('{"name": "a"}\n{"name": "b"}\n')
    api = {"CAPTAIN_POLICY_API": "1", "POLICY_URL": "https://api.example/v1", "POLICY_MODEL": "a-model", "OMNI_KIT_ACCEPT_EULA": "YES"}
    key = "a-key-of-the-test-9f3d"
    shown = "-e CAPTAIN_API_KEY=<the key of this shell>"
    flagged = [line.strip() for line in rab("submit-episodes", "1", "2", work=work, env={**api, "CAPTAIN_API_KEY": key}).stdout.splitlines()]
    assert len(flagged) == 2 and all(shown in line.replace("\\", "") and line.startswith("rjob submit ") for line in flagged), flagged
    shell = rab("shell", work=work, env={**api, "CAPTAIN_API_KEY": key}).stdout
    assert shown in shell.replace("\\", "") and shell.startswith(f"python3 {ROOT}/scripts/rab_launch_status.py --wait 30m0s -- rlaunch ")
    assert "CAPTAIN_API_KEY" not in rab("submit-services", work=work, env={**api, "CAPTAIN_API_KEY": key}).stdout
    without = rab("shell", work=work, env=api)
    assert without.returncode == 1 and "this shell has no CAPTAIN_API_KEY" in without.stdout and "rlaunch" not in without.stdout, without.stdout
    settings = rab("settings", work=work, env={**api, "CAPTAIN_API_KEY": key}).stdout
    assert f"{'CAPTAIN_API_KEY':<26} in this shell" in settings and key not in settings
    assert f"{'CAPTAIN_API_KEY':<26} NOT in this shell" in rab("settings", work=work, env=api).stdout
    assert "CAPTAIN_API_KEY" not in rab("shell", work=work).stdout and "CAPTAIN_API_KEY" not in rab("settings", work=work).stdout   # CaPtain-4B: no key at all


def test_the_drivers_ngx_library_is_kept_from_the_simulator_where_asked(tmp_path, monkeypatch):
    """On an H200 whose driver is newer than the R580 branch Isaac Sim 5.1 is validated on, the simulator crashed where
    its graphics plugin loads the driver's NGX library. With CAPTAIN_HIDE_NGX=1 an unusable libnvidia-ngx.so.1 goes first
    on the loader path of the simulator the scene server starts (no privilege needed), and the namespace tool, where it
    makes mounts, puts an empty file over every libnvidia-ngx.so* as well; without the variable nothing changes."""
    from captain_harness.adapters.robotagentbench import scene_server

    usd, physx = tmp_path / "usd", tmp_path / "physx"
    plain = scene_server._loader_path(usd, physx)
    assert plain == os.pathsep.join([str(usd / "bin"), str(physx / "bin")])
    monkeypatch.setenv("CAPTAIN_HIDE_NGX", "1")
    (tmp_path / "stub").mkdir()
    monkeypatch.setattr(scene_server.tempfile, "gettempdir", lambda: str(tmp_path / "stub"))
    with_stub = scene_server._loader_path(usd, physx).split(os.pathsep)
    assert with_stub[1:] == plain.split(os.pathsep)
    assert with_stub[0] == str(tmp_path / "stub" / "captain-without-ngx")
    assert (tmp_path / "stub" / "captain-without-ngx" / "libnvidia-ngx.so.1").read_bytes() == b""

    namespace = load("rab_job_namespace", SCRIPTS / "rab_job_namespace.py")
    library = tmp_path / "driver"
    library.mkdir()
    (library / "libnvidia-ngx.so.595.71.05").write_bytes(b"elf")
    (library / "libnvidia-ngx.so.1").symlink_to(library / "libnvidia-ngx.so.595.71.05")
    (library / "libcuda.so.1").write_bytes(b"elf")
    stub = tmp_path / "empty"
    stub.write_bytes(b"")
    listed = f"\tlibnvidia-ngx.so.1 (libc6,x86-64) => {library}/libnvidia-ngx.so.1 (00000)\n\tlibcuda.so.1 => x\n"
    wanted = namespace.masks([str(library)], listed, stub)
    assert [row["dst"] for row in wanted] == sorted([str(library / "libnvidia-ngx.so.1"), str(library / "libnvidia-ngx.so.595.71.05")])
    assert all(row["src"] == str(stub) and row["readonly"] for row in wanted)
    monkeypatch.delenv("CAPTAIN_HIDE_NGX")
    assert namespace.masks([str(library)], listed, stub) == []


def test_the_config_is_rendered_once_and_completed_from_the_smoke_run(tmp_path):
    work = work_of(tmp_path)
    home, runs = work / "rab", work / "runs"
    given = {"CAPTAIN_TRANSFER_PYTHON": sys.executable}
    first = rab("config", work=work, dry=False, env=given)
    config = home / "config.json"
    assert first.returncode == 0 and f"rendered {config} from robotagentbench_g1_capx_job.json" in first.stdout
    document = json.loads(config.read_text())
    assert document["scene"]["launch_argv"][1] == str(ROOT / "scripts" / "rab_job_namespace.py")
    assert document["calibration"]["tcp_offset_local_m"] is None and "force_calibration_file" not in document["control"]
    assert rab("config", work=work, dry=False, env=given).stdout == f"the backend config is {config}\n"     # there already: kept
    (runs / "smoke").mkdir(parents=True)
    (runs / "smoke" / "report.json").write_text(json.dumps(
        {"hand": {"suggested": {"right": {"tcp_offset_local_m": [0.0123, -0.0002, 0.0987], "gripper.max_width_m": 0.0812,
                                          "gripper.fingertip_depth_m": 0.0221, "closing_axis_tcp": "x"}}}}))
    done = rab("config", "--from-smoke", work=work, dry=False, env=given)
    assert done.returncode == 0 and "calibration.tcp_offset_local_m = [0.0123, -0.0002, 0.0987]" in done.stdout
    assert "calibration.gripper.max_width_m = 0.0812" in done.stdout and "calibration.gripper.fingertip_depth_m = 0.0221" in done.stdout
    calibration = json.loads(config.read_text())["calibration"]
    assert calibration["tcp_offset_local_m"] == [0.0123, -0.0002, 0.0987]
    assert calibration["gripper"]["max_width_m"] == 0.0812 and calibration["gripper"]["fingertip_depth_m"] == 0.0221
    missing = rab("config", "--force-file", str(home / "nowhere.json"), work=work, dry=False, env=given)
    assert missing.returncode == 1 and "no force calibration file there" in missing.stdout
    (home / "force_calibration.json").write_text("{}\n")
    done = rab("config", "--from-smoke", str(runs / "smoke" / "report.json"), "--force-file", str(home / "force_calibration.json"),
               work=work, dry=False, env=given)
    assert done.returncode == 0 and json.loads(config.read_text())["control"]["force_calibration_file"] == str((home / "force_calibration.json").resolve())
    mapped = rab("config", "--navigation-map", work=work, dry=False, env=given)
    assert mapped.returncode == 0 and json.loads(config.read_text())["scene"]["options"]["navigation_map"] is True


def test_the_config_script_refuses_what_it_cannot_read(tmp_path):
    script = load("rab_config", SCRIPTS / "rab_config.py")
    good = {"tcp_offset_local_m": [0.01, 0, 0.09], "gripper.max_width_m": 0.08, "gripper.fingertip_depth_m": 0.02}
    config = {"primary_arm": "right"}
    assert script.from_smoke(config, {"hand": {"suggested": {"right": good}}}, "right") == {
        "tcp_offset_local_m": [0.01, 0.0, 0.09], "gripper.max_width_m": 0.08, "gripper.fingertip_depth_m": 0.02}
    assert config == {"primary_arm": "right", "calibration": {"tcp_offset_local_m": [0.01, 0.0, 0.09], "gripper": {"max_width_m": 0.08, "fingertip_depth_m": 0.02}}}
    g1 = {"tcp_offset_local_m": [0.0, 0.0, -0.0309], "gripper.max_width_m": 0.0824, "gripper.fingertip_depth_m": -0.0027,   # the hand as the first
          "gripper.behind_tcp_m": 0.0588, "gripper.finger_thickness_m": 0.0276, "gripper.pad_height_m": 0.0561,             # GPU run measured it
          "closing_axis_tcp": [-1.0, 0.0, 0.0], "note": "read, and left out: not a length"}
    config = {"primary_arm": "right"}
    set_ = script.from_smoke(config, {"hand": {"suggested": {"right": g1}}}, "right")
    assert set_["gripper.fingertip_depth_m"] == -0.0027 and set_["gripper.behind_tcp_m"] == 0.0588      # the tips behind the TCP: as measured
    assert config["calibration"]["gripper"] == {"max_width_m": 0.0824, "fingertip_depth_m": -0.0027, "behind_tcp_m": 0.0588,
                                               "finger_thickness_m": 0.0276, "pad_height_m": 0.0561}
    with pytest.raises(SystemExit, match="gripper.pad_height_m is not positive"):
        script.from_smoke({}, {"hand": {"suggested": {"right": {**g1, "gripper.pad_height_m": 0.0}}}}, "right")
    without = {key: value for key, value in g1.items() if key != "gripper.behind_tcp_m"}
    with pytest.raises(SystemExit, match="no gripper.behind_tcp_m"):
        script.from_smoke({}, {"hand": {"suggested": {"right": without}}}, "right")
    for broken, why in (({"hand": {}}, "no reading of the right hand"),
                        ({"hand": {"suggested": {"left": good}}}, "no reading of the right hand"),
                        ({"hand": {"suggested": {"right": {"tcp_offset_local_m": [0, 0]}}}}, "has no gripper.max_width_m"),
                        ({"hand": {"suggested": {"right": {**good, "tcp_offset_local_m": [0, 0, "x"]}}}}, "tcp_offset_local_m is not a number"),
                        ({"hand": {"suggested": {"right": {**good, "tcp_offset_local_m": [0, 0]}}}}, "tcp_offset_local_m is not three numbers"),
                        ({"hand": {"suggested": {"right": {**good, "gripper.max_width_m": -1}}}}, "gripper.max_width_m is not positive"),
                        ({"hand": {"suggested": {"right": {**good, "gripper.fingertip_depth_m": True}}}}, "gripper.fingertip_depth_m is not a number")):
        with pytest.raises(SystemExit, match=why):
            script.from_smoke({}, broken, "right")
    with pytest.raises(SystemExit, match="no force calibration file there"):
        script.force_file(tmp_path / "absent.json")
    assert script.force_file(Path(executable(tmp_path / "cal.json", "{}")) / "cal.json") == (tmp_path / "cal.json").resolve()


SAM3_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"     # sam3.pt used for the paper, and what ModelScope serves
MODELSCOPE = """#!/bin/sh
printf '%s\\n' "$*" >> "CALLS"
while [ $# -gt 0 ]; do if [ "$1" = --local_dir ]; then local_dir=$2; fi; shift; done
mkdir -p "$local_dir"
printf 'the stand-in is not the checkpoint' > "$local_dir/sam3.pt"
printf '{}' > "$local_dir/config.json"
"""


def test_sam3_comes_from_modelscope_without_a_token(tmp_path):
    """scripts/models/download_sam3.sh takes sam3.pt and config.json from ModelScope, where facebook/sam3 needs no account
    (it is gated on the Hugging Face Hub), with a stand-in for the CLI: the command it is given, where the files go, the
    sha256 check of the checkpoint, and the second run that finds them there. Without the CLI the script stops with its
    message alone."""
    models, calls = tmp_path / "models", tmp_path / "calls.log"
    executable(tmp_path / "bin" / "modelscope", MODELSCOPE.replace("CALLS", str(calls)))
    sha = executable(tmp_path / "sha" / "sha256sum", '#!/bin/sh\nexec shasum -a 256 "$@"\n')       # what macOS has for it
    script = str(SCRIPTS / "models" / "download_sam3.sh")
    env = {**os.environ, "PATH": sha + os.pathsep + "/usr/bin:/bin", "CAPTAIN_MODELS_DIR": str(models), "MODELSCOPE_CLI": str(tmp_path / "bin" / "modelscope")}
    dry = subprocess.run(["bash", script, "--dry-run"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert dry.returncode == 0 and f"+ {tmp_path}/bin/modelscope download --model facebook/sam3 sam3.pt config.json --local_dir {models}/sam3" in dry.stdout
    assert f"(expect {SAM3_SHA256})" in dry.stdout and not calls.exists() and not models.exists()
    first = subprocess.run(["bash", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert first.returncode == 0 and calls.read_text().splitlines() == [f"download --model facebook/sam3 sam3.pt config.json --local_dir {models}/sam3"]
    assert (models / "sam3" / "config.json").read_text() == "{}" and "warning: sha256 of" in first.stdout and SAM3_SHA256 in first.stdout   # not the checkpoint: said
    assert (models / "sam3" / ".captain_download_complete").is_file() and first.stdout.rstrip().endswith(f"export SAM3_CHECKPOINT={models}/sam3/sam3.pt")
    again = subprocess.run(["bash", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert again.returncode == 0 and "already present" in again.stdout and "warning" not in again.stdout and len(calls.read_text().splitlines()) == 1
    other = {**env, "SAM3_MODEL_ID": "someone/sam3-copy"}
    subprocess.run(["bash", script], env={**other, "FORCE": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    assert calls.read_text().splitlines()[-1] == f"download --model someone/sam3-copy sam3.pt config.json --local_dir {models}/sam3"
    env.pop("MODELSCOPE_CLI")
    missing = subprocess.run(["bash", script], env={**env, "CAPTAIN_MODELS_DIR": str(tmp_path / "elsewhere")}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert missing.returncode == 1 and missing.stdout.strip().endswith("error: no ModelScope CLI found; pip install modelscope or set MODELSCOPE_CLI")
    assert not (tmp_path / "elsewhere").exists()
    assert (SCRIPTS / "models" / "download_sam3.sh").read_text().count(SAM3_SHA256) == 1       # the file the check expects


def test_the_shipped_settings_need_only_the_three_values_of_the_installation(tmp_path):
    """scripts/rab_cluster.env comes with the H cluster's own values (its registry, its proxy script, a first tag); the
    three marked `yours` are the installation's, and every step stops until they are filled."""
    shipped = dict(re.findall(r"^export ([A-Z_]+)='([^']*)'", (SCRIPTS / "rab_cluster.env").read_text(), re.M))
    assert sorted(name for name, value in shipped.items() if value.startswith("<yours")) == [
        "CAPTAIN_GPU_GROUP", "CAPTAIN_IMAGE_PROJECT", "CAPTAIN_STORAGE"]
    assert shipped["CAPTAIN_IMAGE_REGISTRY"] == "registry.h.pjlab.org.cn" and shipped["CAPTAIN_IMAGE_TAG"] == "v1"
    assert shipped["CAPTAIN_PROXY_SCRIPT"].startswith("http") and "/" in shipped["CAPTAIN_PROXY_SCRIPT"]
    filled = (SCRIPTS / "rab_cluster.env").read_text()
    for name, value in (("CAPTAIN_STORAGE", "vol"), ("CAPTAIN_GPU_GROUP", "pgpu"), ("CAPTAIN_IMAGE_PROJECT", "demo-pgpu")):
        filled = re.sub(rf"^export {name}='[^']*'", f"export {name}='{value}'", filled, count=1, flags=re.M)
    settings = rab("settings", work=work_of(tmp_path, filled)).stdout
    assert "CAPTAIN_IMAGE              registry.h.pjlab.org.cn/demo-pgpu/captain-rab:v1" in settings
    assert "CAPTAIN_SERVICES_IMAGE     registry.h.pjlab.org.cn/demo-pgpu/captain-rab-sam3:v1" in settings
    assert "CAPTAIN_MOUNT              /mnt/shared-storage-user/vol" in settings
