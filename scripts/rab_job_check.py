#!/usr/bin/env python3
"""Is this job able to run the harness on RobotAgentBench? Checked in place, before the first episode.

Written for a cluster whose jobs are containers, where the benchmark's own Docker launch is not available and its Isaac
Sim runs natively in the job, from the image that scripts/rab_job_image.sh builds. Run it in a worker, with the image's
transfer interpreter, on a checkout of this repository:

    /opt/captain/transfer/bin/python scripts/rab_job_check.py --out <dir on shared storage> [--with-driver-check]

``all`` (the default) runs ``node``, then ``render`` with a power log around it. Each check ends PASS, FAIL, WARN or SKIP:

  gpu        the GPUs nvidia-smi lists, and whether other jobs' processes are on them (the benchmark admits a GPU only
             when it is idle at the start)
  cuda       torch's CUDA devices from the benchmark's site, mapped to nvidia-smi indices: the index ``--gpu`` takes
  vulkan     the Vulkan loader and the NVIDIA driver's ICD; an ICD is written and tried when the image has none
  bwrap      the agent's sandbox, with the command the driver runs: workspace writable, output hidden, root read-only
  student    the agent's pinned interpreter in that sandbox, running the harness's own runtime probe
  harness    the transfer interpreter's libraries, and the server's and the backend's imports
  benchmark  the benchmark's interpreter and Isaac Sim profile (its own code, as its image intends)
  paths      the benchmark's directories, when the environment names them
  driver     the real driver's dry run over the scene double on both connections (``--with-driver-check``)
  render     Isaac Sim, headless in this job: an image of a cube (scripts/rab_isaac_render.py; minutes on a first start)
  power      nvidia-smi samples around the render, against the laboratory's minimum (``--min-watts``)

``power`` alone logs until interrupted and then summarises, to measure an episode or a service:

    /opt/captain/transfer/bin/python scripts/rab_job_check.py power --out <dir> --interval 5

``gpu-index`` prints the one number an episode of this job gives the benchmark as ``--gpu``, or says why it cannot.

``report.json`` holds every detail; the exit status is 1 when a check failed. The interpreters are the image's unless the
environment names others (CAPTAIN_TRANSFER_PYTHON, STUDENT_PYTHON, ROBOTAGENTBENCH_PYTHON, ROBOTAGENTBENCH_SDK_SITE).
``--no-sandbox`` runs the student probe unisolated, to test the rest of a node that has no bubblewrap yet.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from captain_harness.react.sandbox import Sandbox  # noqa: E402
from captain_harness.react.toolchain_probe import probe_student_runtime  # noqa: E402
from captain_harness.react.unified_exec import child_environment  # noqa: E402
from captain_harness.server import python_session  # noqa: E402

LINUX = sys.platform.startswith("linux")
NVIDIA_BIN, NVIDIA_LIB = "/usr/local/nvidia/bin", "/usr/local/nvidia/lib64"
ICD_DIRECTORIES = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d", "/usr/local/share/vulkan/icd.d")
GPU_COLUMNS = ("index", "uuid", "name", "memory.total", "memory.used", "utilization.gpu", "power.draw", "power.limit")
PROCESS_COLUMNS = ("gpu_uuid", "pid", "process_name", "used_memory")
POWER_COLUMNS = ("timestamp", "index", "uuid", "power.draw", "utilization.gpu", "memory.used")
HARNESS_MODULES = ("numpy", "scipy", "PIL", "mujoco", "jsonschema")  # what the driver, the server and the adapter import
HARNESS_IMPORTS = ("captain_harness.server.env_server", "captain_harness.adapters.robotagentbench.capx_episode")
OPTIONAL_MODULES = ("cv2", "OpenGL")  # two capability tools; MuJoCo's own GL context
PATH_VARIABLES = ("ROBOTAGENTBENCH_ROOT", "ROBOTAGENTBENCH_RUNTIME", "ROBOTAGENTBENCH_LAUNCH_DIR", "ROBOTAGENTBENCH_LOCK_ROOT")

INSIDE_SANDBOX = r"""
import json, os, sys
workspace, marker = sys.argv[1], sys.argv[2]
out = {"uid": os.getuid(), "workspace_writable": False, "hidden_file_visible": os.path.exists(marker), "root_writable": None}
try:
    probe = os.path.join(workspace, ".node-check")
    with open(probe, "w") as handle:
        handle.write("x")
    os.remove(probe)
    out["workspace_writable"] = True
except OSError as exc:
    out["workspace_error"] = str(exc)
if not out["hidden_file_visible"]:  # isolated: a write to the root must fail, and is harmless to try
    try:
        with open("/.node-check", "w"):
            pass
        os.remove("/.node-check")
        out["root_writable"] = True
    except OSError:
        out["root_writable"] = False
print("INSIDE " + json.dumps(out))
"""

CUDA_PROBE = r"""
import json, torch
out = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available(), "devices": []}
for index in range(torch.cuda.device_count()):
    prop = torch.cuda.get_device_properties(index)
    uuid = getattr(prop, "uuid", None)
    out["devices"].append({"cuda_index": index, "name": prop.name, "uuid": None if uuid is None else f"GPU-{uuid}",
                           "total_gib": round(prop.total_memory / 2 ** 30, 1)})
try:
    out["sum"] = float(torch.ones(1 << 12, device="cuda:0").sum().item())
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
print("CUDA " + json.dumps(out))
"""

HARNESS_PROBE = """
import importlib, json, os, sys
out = {"executable": sys.executable, "python": sys.version.split()[0], "mujoco_gl": os.environ.get("MUJOCO_GL"),
       "versions": {}, "missing": [], "import_errors": []}
for name in %r:
    try:
        out["versions"][name] = str(getattr(importlib.import_module(name), "__version__", "present"))
    except Exception as exc:
        out["missing"].append(f"{name}: {type(exc).__name__}: {exc}")
for name in %r:
    try:
        importlib.import_module(name)
        out["versions"][name.rsplit(".", 1)[-1]] = "imports"
    except Exception as exc:
        out["import_errors"].append(f"{name}: {type(exc).__name__}: {exc}")
print("HARNESS " + json.dumps(out))
""" % (HARNESS_MODULES + OPTIONAL_MODULES, HARNESS_IMPORTS)

BENCHMARK_PROBE = """
import json, sys
from robotagentbench.example import sdk_paths, verify_native_profile
from robotagentbench.simulation import native_deployment
site, usd, physx = sdk_paths(sys.argv[1])
verify_native_profile(site)
native_deployment.verify_image_baseline(sdk_site=native_deployment.SDK_ALIAS, check_visible_sdk=True)
print("BENCHMARK " + json.dumps({"site": str(site), "usd": str(usd), "physx": str(physx), "python": sys.version.split()[0]}))
"""


@dataclass
class Check:
    name: str
    status: str = "SKIP"
    summary: str = ""
    details: dict = field(default_factory=dict)

    def line(self) -> str:
        return f"[{self.status}] {self.name:<10} {self.summary}"


class Report:
    def __init__(self, out: Path) -> None:
        self.out, self.checks, self.gpus = out, [], []

    def add(self, check: Check) -> Check:
        self.checks.append(check)
        print(check.line(), flush=True)
        return check


def run(argv, *, env=None, timeout=120, cwd=None) -> tuple[int | None, str]:
    """(return code, merged output) of a command; one that cannot run or that times out is (None, why)."""
    try:
        done = subprocess.run(list(argv), env=env, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        return None, f"timeout after {timeout}s\n{output.decode(errors='replace') if isinstance(output, bytes) else output}"
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return done.returncode, done.stdout


def tail(text: str, limit: int = 400) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def json_line(text: str, tag: str) -> dict | None:
    """The last ``tag {json}`` line a probe printed."""
    for line in reversed(text.splitlines()):
        if line.startswith(tag + " "):
            try:
                return json.loads(line[len(tag) + 1:])
            except ValueError:
                continue
    return None


def interpreters() -> dict[str, str]:
    return {"transfer": os.environ.get("CAPTAIN_TRANSFER_PYTHON") or "/opt/captain/transfer/bin/python",
            "student": os.environ.get("STUDENT_PYTHON") or "/opt/captain/student/bin/python",
            "benchmark": os.environ.get("ROBOTAGENTBENCH_PYTHON") or "/usr/local/bin/python3.11"}


def benchmark_site() -> Path:
    return Path(os.environ.get("ROBOTAGENTBENCH_SDK_SITE") or "/opt/robotagentbench/native")


def gib(value: int) -> float:
    return round(value / 2 ** 30, 1)


def check_identity(out: Path) -> Check:
    check = Check("identity")
    release = ""
    if Path("/etc/os-release").is_file():
        release = next((line.split("=", 1)[1].strip('"') for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines()
                        if line.startswith("PRETTY_NAME=")), "")
    status = Path("/proc/self/status").read_text(encoding="utf-8") if Path("/proc/self/status").is_file() else ""
    cap_eff = re.search(r"^CapEff:\s*([0-9a-f]+)", status, re.M)
    privileged = cap_eff is not None and int(cap_eff.group(1), 16) >> 21 & 1  # CAP_SYS_ADMIN
    limits = {}
    for name, path in (("cgroup_memory_gib", "/sys/fs/cgroup/memory.max"), ("cgroup_memory_gib", "/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            value = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value.isdigit():
            limits[name] = gib(int(value))
            break
    try:
        shared = os.statvfs("/dev/shm")
        limits["shared_memory_gib"] = round(shared.f_bavail * shared.f_frsize / 2 ** 30, 2)
    except OSError:
        pass
    check.details.update(host=platform.node(), os=release, uid=os.getuid(), cap_sys_admin=privileged, cpus=os.cpu_count(), out=str(out), **limits)
    if not out.is_dir() or not os.access(out, os.W_OK):
        check.status, check.summary = "FAIL", f"{out} is not a writable directory"
        return check
    check.status, check.summary = "PASS", f"{platform.node()}, {release}, uid {os.getuid()}, {os.cpu_count()} CPUs" + (", CAP_SYS_ADMIN held" if privileged else "")
    if limits.get("cgroup_memory_gib") is not None:
        check.summary += f", {limits['cgroup_memory_gib']} GiB"
    if limits.get("shared_memory_gib", 1.0) < 1.0:
        check.status = "WARN"
        check.summary += f"; only {limits['shared_memory_gib']} GiB of shared memory (/dev/shm): vLLM wants more"
    return check


def smi_environment() -> dict[str, str]:
    """nvidia-smi finds its library where the container runtime mounts the driver, on the loader path or not."""
    env = dict(os.environ)
    paths = [part for part in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if part]
    if Path(NVIDIA_LIB).is_dir() and NVIDIA_LIB not in paths:
        paths.insert(0, NVIDIA_LIB)
    if paths:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    return env


def find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if not found and (Path(NVIDIA_BIN) / "nvidia-smi").is_file():
        found = str(Path(NVIDIA_BIN) / "nvidia-smi")
    return found


def smi_rows(smi: str, kind: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    code, text = run([smi, f"--query-{kind}={','.join(columns)}", "--format=csv,noheader,nounits"], env=smi_environment())
    if code != 0:
        raise RuntimeError(f"nvidia-smi exited {code or 'not'}: {tail(text, 300)}")
    return [{name: cell.strip() for name, cell in zip(columns, row)} for row in csv.reader(io.StringIO(text)) if row and row[0].strip()]


def number(value: str) -> float | None:
    """A nvidia-smi field as a number; ``[N/A]`` and the like are None."""
    try:
        return float(value)
    except ValueError:
        return None


def check_gpu(report: Report, smi: str | None) -> None:
    check = Check("gpu", details={"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                  "NVIDIA_DRIVER_CAPABILITIES": os.environ.get("NVIDIA_DRIVER_CAPABILITIES")})
    if not smi:
        check.summary = "no nvidia-smi here: no GPU in this job, or the image lacks the driver's bin directory"
        report.add(check)
        return
    try:
        report.gpus = smi_rows(smi, "gpu", GPU_COLUMNS)
        processes = smi_rows(smi, "compute-apps", PROCESS_COLUMNS)
    except RuntimeError as exc:
        check.status, check.summary = "FAIL", str(exc)
        report.add(check)
        return
    check.details.update(gpus=report.gpus, processes=processes)
    if not report.gpus:
        check.status, check.summary = "FAIL", "nvidia-smi lists no GPU"
        report.add(check)
        return
    notes = []
    idle = [gpu["index"] for gpu in report.gpus if (number(gpu["memory.used"]) or 0) <= 32 and number(gpu["utilization.gpu"]) == 0]
    if not idle:
        notes.append("no GPU is idle by the benchmark's rule (at most 32 MiB in use, no utilisation), so no episode can start now")
    foreign = [process for process in processes if process["gpu_uuid"] in {gpu["uuid"] for gpu in report.gpus}]
    if foreign:
        notes.append(f"{len(foreign)} compute process(es) visible on these GPUs: {', '.join(sorted({p['process_name'] for p in foreign}))[:120]}")
    if "graphics" not in (os.environ.get("NVIDIA_DRIVER_CAPABILITIES") or "compute,utility"):
        notes.append("NVIDIA_DRIVER_CAPABILITIES lacks graphics, which Isaac Sim's rendering needs")
    first = report.gpus[0]
    check.status = "WARN" if notes else "PASS"
    check.summary = (f"{len(report.gpus)} x {first['name']}, {first['memory.total']} MiB, {first['power.draw']} of {first['power.limit']} W now;"
                     f" idle: {', '.join(idle) or 'none'}")
    for note in notes:
        check.summary += f"; {note}"
    report.add(check)


def check_cuda(report: Report, paths: dict[str, str]) -> None:
    check = Check("cuda")
    if not (os.path.exists(paths["benchmark"]) and benchmark_site().is_dir()):
        check.summary = f"no {paths['benchmark']} with Isaac Sim at {benchmark_site()}: not the image of scripts/rab_job_image.sh"
        report.add(check)
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(benchmark_site())] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code, text = run([paths["benchmark"], "-B", "-c", CUDA_PROBE], env=env, timeout=300)
    found = json_line(text, "CUDA")
    if found is None:
        check.status, check.summary = "FAIL", f"torch does not load from {benchmark_site()}: {tail(text)}"
        check.details["output"] = tail(text, 1500)
        report.add(check)
        return
    check.details.update(found)
    devices = found["devices"]
    if found.get("error") or not found["available"] or not devices:
        check.status = "FAIL"
        check.summary = f"torch {found['torch']} sees {len(devices)} CUDA device(s): {found.get('error') or 'CUDA_VISIBLE_DEVICES=' + str(os.environ.get('CUDA_VISIBLE_DEVICES'))}"
        report.add(check)
        return
    index_of = {gpu["uuid"].lower().replace("-", ""): gpu["index"] for gpu in report.gpus}
    mapped = [index_of.get((device["uuid"] or "").lower().replace("-", "")) for device in devices]
    check.details["nvidia_smi_index_of_cuda_device"] = mapped
    if None in mapped:
        check.status, check.summary = "WARN", f"torch {found['torch']} sees {len(devices)} CUDA device(s); nvidia-smi lists {len(report.gpus)}, not these UUIDs"
        report.add(check)
        return
    check.summary = f"torch {found['torch']} sees {len(devices)} CUDA device(s): " + ", ".join(
        f"CUDA {device['cuda_index']} = nvidia-smi {index}" for device, index in zip(devices, mapped))
    if report.gpus and len(devices) == len(report.gpus) and len(report.gpus) > 1 and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        check.status = "WARN"
        check.summary += f"; all {len(report.gpus)} GPUs of the node are visible and CUDA_VISIBLE_DEVICES is not set: run episodes only on the allocated ones"
    else:
        check.status = "PASS"
    check.details["gpu_argument"] = mapped[0]
    check.summary += f"; --gpu takes an nvidia-smi index, {mapped[0]} here"
    report.add(check)


def gpu_index(smi: str | None) -> str:
    """The nvidia-smi index an episode of this job gives the benchmark as ``--gpu``: the GPU the scheduler named in
    CUDA_VISIBLE_DEVICES (an index, or a UUID nvidia-smi lists), else the first that is idle by the benchmark's rule; 0
    where nothing names one and nvidia-smi says nothing. A GPU that was named and is not found is an error, never a
    guess: another GPU of the node may be idle and not be this job's."""
    named = [part.strip() for part in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if part.strip()]
    try:
        gpus = smi_rows(smi, "gpu", ("index", "uuid", "memory.used", "utilization.gpu")) if smi else []
    except (OSError, RuntimeError) as exc:
        if named:
            raise SystemExit(f"CUDA_VISIBLE_DEVICES names {', '.join(named)} and nvidia-smi cannot say which index that is: {exc}")
        return "0"
    listed = [gpu["index"] for gpu in gpus]
    if named:
        first = named[0]
        if first.isdigit():
            if first in listed or not listed:
                return first
            if len(listed) == len(named):          # the container numbers the GPUs it was given from 0
                return listed[0]
        else:
            match = [gpu for gpu in gpus if gpu["uuid"].lower().replace("-", "") == first.lower().replace("-", "")]
            if match:
                return match[0]["index"]
        raise SystemExit(f"CUDA_VISIBLE_DEVICES names {first}, which is not among the GPUs nvidia-smi lists here "
                         f"({', '.join(listed) or 'none'}): scripts/rab_cluster.sh cannot choose the --gpu index")
    for gpu in gpus:
        if (number(gpu["memory.used"]) or 0) <= 32 and number(gpu["utilization.gpu"]) == 0:
            return gpu["index"]
    return "0"


def icd_manifests(env: dict[str, str]) -> list[str]:
    named = env.get("VK_DRIVER_FILES") or env.get("VK_ICD_FILENAMES")
    if named:
        return [part for part in named.split(os.pathsep) if part]
    return sorted(str(path) for directory in ICD_DIRECTORIES for path in Path(directory).glob("*.json"))


def loader_libraries(pattern: str) -> dict[str, str]:
    """Shared objects matching a pattern, by soname, as the loader cache lists them."""
    ldconfig = shutil.which("ldconfig") or "/sbin/ldconfig"
    code, text = run([ldconfig, "-p"])
    found = {}
    if code != 0:
        return found
    for line in text.splitlines():
        match = re.match(rf"\s*({pattern}[^\s(]*)\s*\([^)]*\)\s*=>\s*(\S+)", line)
        if match:
            found[match.group(1)] = match.group(2)
    return found


def vulkan_summary(env: dict[str, str]) -> tuple[int | None, str]:
    info = shutil.which("vulkaninfo")
    if not info:
        return None, "vulkaninfo is not installed (the image's vulkan-tools package)"
    return run([info, "--summary"], env=env, timeout=120)


def vulkan_devices(text: str) -> list[dict[str, str]]:
    """One row per ``GPU<n>:`` block of ``vulkaninfo --summary``, whatever order the loader prints its lines in."""
    devices: list[dict[str, str]] = []
    for line in text.splitlines():
        if re.match(r"GPU\d+:", line):
            devices.append({})
        elif devices and "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            if key in ("deviceName", "driverName", "apiVersion"):
                devices[-1][key] = value
    return devices


def is_nvidia(device: dict[str, str]) -> bool:
    return "nvidia" in (device.get("deviceName", "") + " " + device.get("driverName", "")).lower()


def check_vulkan(report: Report) -> None:
    check = Check("vulkan")
    if not LINUX:
        check.summary = "Vulkan is not how this platform renders"
        report.add(check)
        return
    env = dict(os.environ)
    libraries = {**loader_libraries("libvulkan"), **loader_libraries("libGLX_nvidia"), **loader_libraries("libnvidia-vulkan-producer")}
    check.details.update(icd_manifests=icd_manifests(env), libraries=libraries)
    code, text = vulkan_summary(env)
    if code is None:
        check.status, check.summary = "FAIL", text
        report.add(check)
        return
    devices = vulkan_devices(text)
    if not any(is_nvidia(device) for device in devices) and not (env.get("VK_DRIVER_FILES") or env.get("VK_ICD_FILENAMES")):
        # The container runtime normally mounts the driver's ICD. When it has not, write the one it would have written.
        library = libraries.get("libGLX_nvidia.so.0") or str(Path(NVIDIA_LIB) / "libGLX_nvidia.so.0")
        if Path(library).is_file():
            manifest = report.out / "vulkan" / "nvidia_icd.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": library, "api_version": "1.3.277"}}), encoding="utf-8")
            env["VK_DRIVER_FILES"] = str(manifest)
            code, text = vulkan_summary(env)
            devices = vulkan_devices(text)
            check.details["written_icd"] = str(manifest)
    check.details["vulkaninfo"] = tail(text, 2500)
    nvidia = [device for device in devices if is_nvidia(device)]
    if not nvidia:
        errors = [line.strip() for line in text.splitlines() if "ERROR" in line or "cannot" in line.lower()][:3]
        check.status, check.summary = "FAIL", "no NVIDIA Vulkan device: " + ("; ".join(errors) or tail(text, 300))
    else:
        check.status = "PASS"
        check.summary = f"{nvidia[0].get('deviceName')} ({nvidia[0].get('driverName')}, Vulkan {nvidia[0].get('apiVersion')})"
        if check.details.get("written_icd"):
            check.summary += f"; only with the ICD written here: export VK_DRIVER_FILES={check.details['written_icd']}"
    report.add(check)


def check_sandbox(report: Report, episode: Path, no_sandbox: bool, sandbox_user: bool = False) -> None:
    """The layout of an episode: the output directory is hidden, the agent's workspace inside it is bound back writable."""
    workspace = episode / "workspace"
    if sandbox_user and not no_sandbox:
        sandbox = Sandbox.detect(workspace, hidden_dirs=(episode.resolve(),), user=True, uid=65534)
    else:
        sandbox = Sandbox(workspace=workspace.resolve(), hidden_dirs=(episode.resolve(),),
                          bwrap=None if no_sandbox else shutil.which("bwrap"))
    inside = Check("bwrap")
    if no_sandbox:
        inside.summary = "not isolated (--no-sandbox)"
    elif not sandbox.enabled:
        inside.status, inside.summary = "FAIL", "bubblewrap is not installed in this job's image (apt install bubblewrap)"
    else:
        marker = episode / ".private" / "hidden-marker"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("hidden\n", encoding="utf-8")
        marker.chmod(0o600)
        marker.parent.chmod(0o700)   # the user sandbox relies on permissions, not a mount namespace
        inside_env = child_environment(os.environ, {})
        if sandbox.user_uid is not None:
            inside_env["HOME"] = str(workspace)
            inside_env["TMPDIR"] = "/tmp"
        code, text = run(sandbox.wrap([sys.executable, "-c", INSIDE_SANDBOX, str(workspace), str(marker)]), env=inside_env, timeout=120)
        found = json_line(text, "INSIDE")
        inside.details["output"] = tail(text, 1200)
        if found is None:
            inside.status, inside.summary = "FAIL", f"the sandboxed interpreter did not run: {tail(text)}"
            if sandbox.kind == "bwrap" and not Sandbox.bwrap_isolates(sandbox.bwrap):
                inside.summary += ("; bubblewrap cannot isolate on this machine (a job container mounts /proc hidepid=invisible): "
                                   "start with CAPTAIN_SANDBOX=user")
        else:
            inside.details.update(found)
            # the root is probed only once the output is hidden, i.e. only inside a sandbox that isolates
            problems = [name for name, ok in (("workspace not writable", found["workspace_writable"]),
                                              ("the hidden directory is visible", not found["hidden_file_visible"]),
                                              ("the root is writable", found["root_writable"] is not True)) if not ok]
            inside.status = "FAIL" if problems else "PASS"
            where = f"bwrap {sandbox.bwrap}" if sandbox.kind == "bwrap" else f"{sandbox.kind} uid {sandbox.user_uid}"
            inside.summary = (", ".join(problems) if problems else
                              f"{where}: workspace writable, output hidden, root read-only (uid {found['uid']} inside)")
    report.add(inside)

    student = Check("student")
    if not sandbox.enabled and not no_sandbox:
        student.summary = "no sandbox to run it in (see bwrap); --no-sandbox tests it unisolated"
    elif inside.status == "FAIL" and "uid" not in inside.details:
        student.summary = "the sandbox does not start (see bwrap)"
    else:
        probe_student(student, sandbox)
    report.add(student)


def probe_student(student: Check, sandbox: Sandbox) -> None:
    python = interpreters()["student"]
    if not os.path.exists(python):
        student.status, student.summary = "FAIL", f"{python}: no such interpreter (STUDENT_PYTHON)"
        return
    shutil.copyfile(ROOT / "src" / "captain_harness" / "server" / "robot.py", sandbox.workspace / "robot.py")
    student_env = child_environment(os.environ, {"ROBOT_SERVER_URL": "http://127.0.0.1:1/node-check"})
    if sandbox.user_uid is not None:
        student_env["HOME"] = str(sandbox.workspace)
        student_env["TMPDIR"] = "/tmp"
    # The offline start-up serves the manifest from memory; the client still reads a server address first.
    receipt = probe_student_runtime(sandbox, student_env, python,
                                    startup=python_session.OFFLINE_PROBE_STARTUP, cells=python_session.STUDENT_RUNTIME_CELLS, timeout_s=120)
    student.details.update(receipt)
    failed = [cell["name"] for cell in receipt["cells"] if not cell["ok"]]
    if receipt["ok"]:
        student.status = "PASS"
        student.summary = f"{python}: worker up, {len(receipt['cells'])} cells, versions {receipt['versions']}" + (" (unisolated)" if not sandbox.enabled else "")
    else:
        student.status = "FAIL"
        student.summary = f"{python}: " + (f"worker down: {tail(json.dumps(receipt['worker']), 200)}" if not receipt["worker"].get("ok") else f"cells failed: {', '.join(failed)}") + (f"; {receipt['error']}" if receipt["error"] else "")


def probe_harness(env: dict[str, str]) -> dict | str:
    code, text = run([sys.executable, "-B", "-c", HARNESS_PROBE], env=env, timeout=180)
    found = json_line(text, "HARNESS")
    return found if found is not None else f"exit {code}: {tail(text)}"


def check_harness(report: Report) -> None:
    check = Check("harness")
    runner = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")  # what eval/transfer/run_episode.sh sets
    plain = dict(os.environ, MUJOCO_GL="disable")
    check.details["as_the_runner_sets_it"] = probe_harness(runner)
    check.details["without_gl"] = probe_harness(plain)
    first = check.details["without_gl"]
    if not isinstance(first, dict):
        check.status, check.summary = "FAIL", f"{sys.executable}: {first}"
        report.add(check)
        return
    required = [item for item in first["missing"] if item.split(":")[0] in HARNESS_MODULES] + first["import_errors"]
    if required:
        check.status, check.summary = "FAIL", f"{sys.executable}: {required[0]}"
        report.add(check)
        return
    notes = []
    optional = [item for item in first["missing"] if item.split(":")[0] in OPTIONAL_MODULES]
    if optional:
        notes.append("optional libraries missing: " + "; ".join(optional) + " (two capability tools need OpenCV, MuJoCo's GL context needs PyOpenGL)")
    second = check.details["as_the_runner_sets_it"]
    if not isinstance(second, dict) or "mujoco" in {item.split(":")[0] for item in second["missing"]}:
        notes.append(f"MuJoCo does not load with MUJOCO_GL=egl, which the runner sets: {second if not isinstance(second, dict) else next(item for item in second['missing'] if item.startswith('mujoco'))}")
    check.status = "WARN" if notes else "PASS"
    check.summary = f"{sys.executable} (CPython {first['python']}): " + ", ".join(f"{name} {version}" for name, version in first["versions"].items())
    for note in notes:
        check.summary += f"; {note}"
    report.add(check)


def check_benchmark(report: Report, paths: dict[str, str]) -> dict | None:
    check = Check("benchmark")
    if not (os.path.exists(paths["benchmark"]) and benchmark_site().is_dir()):
        check.summary = f"no {paths['benchmark']} with Isaac Sim at {benchmark_site()}: not the image of scripts/rab_job_image.sh"
        report.add(check)
        return None
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(benchmark_site())] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code, text = run([paths["benchmark"], "-B", "-c", BENCHMARK_PROBE, str(benchmark_site())], env=env, timeout=300)
    found = json_line(text, "BENCHMARK")
    check.details["output"] = tail(text, 1500)
    if found is None:
        check.status, check.summary = "FAIL", f"the benchmark's profile does not verify: {tail(text)}"
    else:
        check.status, check.summary = "PASS", f"CPython {found['python']}, Isaac Sim site {found['site']}"
        check.details.update(found)
    report.add(check)
    return found


def check_paths(report: Report) -> None:
    check = Check("paths")
    named = {name: os.environ[name] for name in PATH_VARIABLES if os.environ.get(name)}
    check.details.update(named)
    if not named:
        check.summary = "the benchmark's directories are not named in this environment"
    else:
        problems = []
        for name, value in named.items():
            path = Path(value)
            if not path.is_dir():
                problems.append(f"{name}={value} is not a directory")
            elif path.resolve() != path:
                problems.append(f"{name}={value} is not canonical ({path.resolve()}); the benchmark requires canonical paths")
            elif name == "ROBOTAGENTBENCH_LOCK_ROOT" and not os.access(path, os.W_OK):
                problems.append(f"{name}={value} is not writable")
        check.status = "FAIL" if problems else "PASS"
        check.summary = "; ".join(problems) or f"{len(named)} director{'y' if len(named) == 1 else 'ies'} present and canonical"
    report.add(check)


def check_driver(report: Report, asked: bool) -> None:
    check = Check("driver")
    test = ROOT / "tests" / "test_robotagentbench_capx.py"
    if not asked:
        check.summary = "not asked for (--with-driver-check)"
    elif not test.is_file():
        check.summary = f"no {test.relative_to(ROOT)}: the checkout's tests are not next to this script"
    else:
        env = {key: value for key, value in os.environ.items() if key != "CAPTAIN_SERVER_PYTHON"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        started = time.monotonic()
        code, text = run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(test), "-k", "real_driver"], env=env, cwd=ROOT, timeout=900)
        check.details["output"] = tail(text, 1500)
        check.status = "PASS" if code == 0 else "FAIL"
        check.summary = f"the real driver's dry run on both connections: pytest exit {code} in {time.monotonic() - started:.0f} s ({(text.strip().splitlines() or [''])[-1][:100]})"
    report.add(check)


class PowerLog:
    """nvidia-smi's loop into a CSV file, then one summary per GPU."""

    def __init__(self, out: Path, smi: str, interval: int, min_watts: float) -> None:
        self.path, self.smi, self.interval, self.min_watts = out / "power.csv", smi, interval, min_watts
        self.process = self.handle = None

    def start(self) -> None:
        self.handle = self.path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [self.smi, f"--query-gpu={','.join(POWER_COLUMNS)}", "--format=csv,noheader,nounits", "-l", str(self.interval)],
            stdout=self.handle, stderr=subprocess.STDOUT, text=True, env=smi_environment())

    def stop(self) -> Check:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.handle is not None:
            self.handle.close()
        samples: dict[str, list[float]] = {}
        utils: dict[str, list[int]] = {}
        for row in csv.reader(self.path.read_text(encoding="utf-8", errors="replace").splitlines()):
            cells = [cell.strip() for cell in row]
            try:
                if len(cells) == len(POWER_COLUMNS):
                    samples.setdefault(cells[1], []).append(float(cells[3]))
                    utils.setdefault(cells[1], []).append(int(cells[4]))
            except ValueError:
                continue  # a sample nvidia-smi could not take
        check = Check("power", details={"csv": str(self.path), "min_watts": self.min_watts, "gpus": {}})
        watts = [value for values in samples.values() for value in values]
        if not watts:
            check.summary = f"no sample in {self.path}"
            return check
        for index in sorted(samples):
            values = samples[index]
            check.details["gpus"][index] = {"samples": len(values), "mean_w": round(sum(values) / len(values)),
                                            "min_w": round(min(values)), "max_w": round(max(values)),
                                            "below_min_share": round(sum(value < self.min_watts for value in values) / len(values), 2),
                                            "mean_util": round(sum(utils[index]) / len(utils[index]))}
        mean = sum(watts) / len(watts)
        below = sum(value < self.min_watts for value in watts) / len(watts)
        check.summary = f"{len(watts)} samples over {len(samples)} GPU(s): mean {mean:.0f} W, {below:.0%} below {self.min_watts:.0f} W"
        check.status = "PASS" if mean >= self.min_watts else "WARN"
        if mean < self.min_watts:
            check.summary += "; below the laboratory's minimum: keep the GPU busier (more episodes at once, or a larger batch)"
        return check


def render_environment(found: dict, out: Path) -> dict[str, str]:
    """The environment of the benchmark's own handoff, with the caches of a run under ``out``."""
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "LD_AUDIT")}
    usd, physx = Path(found["usd"]), Path(found["physx"])
    from captain_harness.adapters.robotagentbench.scene_server import loader_path   # the stub of CAPTAIN_HIDE_NGX, if asked

    env.update(PYTHONDONTWRITEBYTECODE="1", LD_LIBRARY_PATH=loader_path(usd, physx),
               PXR_AR_DEFAULT_SEARCH_PATH=str(Path(found["site"]) / "isaacsim" / "kit" / "mdl" / "core" / "Base"),
               XDG_CACHE_HOME=str(out / "cache"), CUDA_CACHE_PATH=str(out / "cache" / "cuda"))
    return env


def run_render_probe(paths: dict[str, str], found: dict, directory: Path, timeout: int, *,
                     kit_args: Sequence[str] = (), env_extra: Mapping[str, str] | None = None,
                     wrapper: Callable[[list[str]], list[str]] | None = None) -> tuple[int | None, str, float]:
    """Isaac Sim's render probe once, started as the benchmark's own handoff starts its worker: its exit code (None when
    it was given up on), what it printed, and the seconds it took. ``kit_args`` are Kit's own settings for its start and
    ``env_extra`` what else its process is given (scripts/rab_render_debug.py tries starts with them; ``wrapper`` is
    how it puts the probe's command into a mount namespace)."""
    command = [paths["benchmark"], "-I", "-S", "-B", "-u", str(ROOT / "scripts" / "rab_isaac_render.py"),
               "--out", str(directory), "--site", found["site"], "--usd", found["usd"], "--physx", found["physx"]]
    for argument in kit_args:                      # a Kit setting is an option itself: it goes after an equals sign
        command += ["--kit-arg=" + argument]
    if wrapper is not None:
        command = wrapper(command)
    directory.mkdir(parents=True, exist_ok=True)
    env = render_environment(found, directory)
    env.update(env_extra or {})
    started = time.monotonic()
    with (directory / "render.log").open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = None
    return code, (directory / "render.log").read_text(encoding="utf-8", errors="replace"), time.monotonic() - started


def check_render(report: Report, paths: dict[str, str], found: dict | None, smi: str | None, args: argparse.Namespace) -> None:
    check = Check("render")
    if found is None:
        check.summary = "needs the benchmark's interpreter and Isaac Sim (see benchmark)"
    elif os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        check.status = "FAIL"
        check.summary = "OMNI_KIT_ACCEPT_EULA is not YES: NVIDIA's license is accepted in the job's environment, as the benchmark's own README asks"
    else:
        directory = report.out / "render"
        directory.mkdir(parents=True, exist_ok=True)      # the power log is written there before the probe starts
        power = PowerLog(directory, smi, args.interval, args.min_watts) if smi else None
        if power:
            power.start()
        code, text, seconds = run_render_probe(paths, found, directory, args.render_timeout)
        if power:
            measured = power.stop()
            check.details["power"] = {"summary": measured.summary, **measured.details}
        check.details.update(exit=code, seconds=round(seconds, 1), log=str(directory / "render.log"))
        result = json_line(text, "RENDER_RESULT")
        if result is None:
            check.status, check.summary = "FAIL", (f"Isaac Sim did not finish within {args.render_timeout} s; " if code is None else f"Isaac Sim exited {code} without a result; ") + tail(text, 300)
            check.details["log_tail"] = tail(text, 2500)
        else:
            check.details.update(result)
            if result.get("ok"):
                check.status, check.summary = "PASS", f"a {result['size'][0]}x{result['size'][1]} image in {result['first_image_s']} s (Isaac Sim up in {result['startup_s']} s)"
            elif result.get("error"):
                check.status, check.summary = "FAIL", f"{result['error'][:300]} (log {directory / 'render.log'})"
                check.details["log_tail"] = tail(text, 2500)
            else:
                check.status = "WARN"
                check.summary = f"an image came out, but not the expected one: {result['image']}"
            if "does not load" in result.get("driver_library", ""):
                check.status = "FAIL"
                check.summary += f"; {result['driver_library']}: the driver's library is reachable only through LD_LIBRARY_PATH, which the benchmark's handoff replaces; have the job start with: echo {NVIDIA_LIB} > /etc/ld.so.conf.d/nvidia.conf && ldconfig"
        if power and " mean " in check.details["power"]["summary"]:
            check.summary += "; power " + check.details["power"]["summary"]
    report.add(check)


def finish(report: Report, started: float) -> int:
    failed = [check.name for check in report.checks if check.status == "FAIL"]
    payload = {"host": platform.node(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.monotonic() - started, 1),
               "interpreters": interpreters(), "ok": not failed, "checks": [asdict(check) for check in report.checks]}
    path = report.out / "report.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    counts = Counter(check.status for check in report.checks)
    print(f"\n{len(report.checks)} checks: " + ", ".join(f"{counts[status]} {status}" for status in ("PASS", "FAIL", "WARN", "SKIP") if counts[status])
          + f"; report {path}")
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("all", "node", "power", "gpu-index"), default="all")
    parser.add_argument("--out", help="directory for the report and the logs [runs/node-check/<time>]")
    parser.add_argument("--interval", type=int, default=5, help="seconds between two power samples [5]")
    parser.add_argument("--min-watts", type=float, default=400.0, help="power a GPU should keep up [400: half of an H200's limit]")
    parser.add_argument("--render-timeout", type=int, default=900, help="seconds before Isaac Sim is given up on [900]")
    parser.add_argument("--with-driver-check", action="store_true", help="also the real driver's dry run, from tests/ (a minute)")
    parser.add_argument("--no-sandbox", action="store_true", help="run the student probe without isolation (bubblewrap missing)")
    args = parser.parse_args(argv)
    smi = find_nvidia_smi()
    if args.mode == "gpu-index":                      # for a job's command: the index to give the benchmark's --gpu
        print(gpu_index(smi))
        return 0
    out = Path(args.out or Path("runs") / "node-check" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = Report(out)

    if args.mode == "power":
        if not smi:
            print("no nvidia-smi here: nothing to log")
            return 1
        log = PowerLog(out, smi, args.interval, args.min_watts)
        log.start()
        print(f"logging every {args.interval} s to {log.path}; stop with Ctrl-C or SIGTERM", flush=True)
        stopped: list[bool] = []
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, lambda *_: stopped.append(True))
        while not stopped:
            time.sleep(1)
        report.add(log.stop())
        return finish(report, started)

    report.add(check_identity(out))
    check_gpu(report, smi)
    paths = interpreters()
    check_cuda(report, paths)
    check_vulkan(report)
    (out / "episode" / "workspace").mkdir(parents=True, exist_ok=True)
    check_sandbox(report, out / "episode", args.no_sandbox, os.environ.get("CAPTAIN_SANDBOX") == "user")
    check_harness(report)
    found = check_benchmark(report, paths)
    check_paths(report)
    check_driver(report, args.with_driver_check)
    if args.mode == "all":
        check_render(report, paths, found, smi, args)
    return finish(report, started)


if __name__ == "__main__":
    sys.exit(main())
