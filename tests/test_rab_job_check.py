"""The node check and the job image of the RobotAgentBench backend, on any machine: the checks that need no GPU run here,
with a fake nvidia-smi and a fake vulkaninfo standing in for the node; the image is built nowhere, only prepared."""
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "rab_job_check.py"
IMAGE = ROOT / "scripts" / "rab_job_image.sh"


def load_check():
    spec = importlib.util.spec_from_file_location("rab_job_check", CHECK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def run_check(args, env=None, **kwargs):
    # Not inherited from a shell with env.sh sourced: the sandbox of its runs and the license it accepted; a test names its own
    inherited = {key: value for key, value in os.environ.items() if key not in ("CAPTAIN_SANDBOX", "OMNI_KIT_ACCEPT_EULA")}
    return subprocess.run([sys.executable, "-B", str(CHECK), *args], cwd=ROOT, env={**inherited, **(env or {})},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs)


def statuses(out):
    return {check["name"]: check for check in json.loads((out / "report.json").read_text())["checks"]}


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return str(path.parent)


def test_node_checks_run_anywhere_and_probe_the_student_interpreter_unisolated(tmp_path):
    done = run_check(["node", "--no-sandbox", "--out", str(tmp_path)], env={"CAPTAIN_TRANSFER_PYTHON": sys.executable, "STUDENT_PYTHON": sys.executable}, timeout=900)
    checks = statuses(tmp_path)
    assert all(f"[{check['status']}] {name:<10}" in done.stdout for name, check in checks.items()), done.stdout   # printed as each ended
    assert checks["identity"]["status"] == "PASS", checks["identity"]
    assert checks["student"]["status"] == "PASS", checks["student"]
    assert "unisolated" in checks["student"]["summary"] and checks["student"]["details"]["versions"].startswith("('")
    assert checks["harness"]["status"] in ("PASS", "WARN"), checks["harness"]
    assert {"numpy", "scipy", "PIL", "mujoco", "jsonschema", "env_server", "capx_episode"} <= set(checks["harness"]["details"]["without_gl"]["versions"])
    assert checks["bwrap"]["status"] == "SKIP" and checks["bwrap"]["summary"] == "not isolated (--no-sandbox)"
    assert "render" not in checks and (tmp_path / "report.json").is_file()
    assert (tmp_path / "episode" / "workspace" / "robot.py").is_file()


def test_a_fake_nvidia_smi_drives_the_gpu_check_and_the_power_log(tmp_path):
    fake = executable(tmp_path / "bin" / "nvidia-smi", """#!/bin/sh
case "$1" in
  -L) echo "GPU 0: NVIDIA H200 (UUID: GPU-1111)"; echo "GPU 1: NVIDIA H200 (UUID: GPU-2222)" ;;
  *timestamp*) i=0; while :; do echo "2026/12/06 10:00:00.000, $((i % 2)), GPU-x, 420.50, 95, 1000"; i=$((i + 1)); sleep 1; done ;;
  --query-gpu=*) printf '%s\\n' "0, GPU-1111, NVIDIA H200, 141098, 20, 0, 130.00, 700" "1, GPU-2222, NVIDIA H200, 141098, 40000, 57, 350.00, 700" ;;
  --query-compute-apps=*) echo "GPU-2222, 4242, python, 39000" ;;
esac
""")
    env = {"PATH": fake + os.pathsep + os.environ["PATH"], "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
           "CAPTAIN_TRANSFER_PYTHON": sys.executable, "STUDENT_PYTHON": sys.executable}
    out = tmp_path / "node"
    done = run_check(["node", "--no-sandbox", "--out", str(out)], env=env, timeout=900)
    checks = statuses(out)
    gpu = checks["gpu"]
    assert all(checks[name]["status"] != "FAIL" for name in ("identity", "gpu", "student", "harness")), done.stdout
    assert gpu["status"] == "WARN", gpu
    assert "2 x NVIDIA H200, 141098 MiB" in gpu["summary"] and "idle: 0;" in gpu["summary"], gpu["summary"]
    assert "1 compute process(es) visible on these GPUs: python" in gpu["summary"] and "lacks graphics" in gpu["summary"], gpu["summary"]
    assert [row["uuid"] for row in gpu["details"]["gpus"]] == ["GPU-1111", "GPU-2222"]

    log = tmp_path / "power"
    process = subprocess.Popen([sys.executable, "-B", str(CHECK), "power", "--out", str(log), "--interval", "1"], cwd=ROOT,
                               env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(3.5)
    process.terminate()
    text = process.communicate(timeout=60)[0]
    power = statuses(log)["power"]
    assert power["status"] == "PASS" and "[PASS] power " in text, power["summary"]
    samples = power["details"]["gpus"]["0"]["samples"]
    assert 1 <= samples <= 12 and power["summary"] == f"{2 * samples} samples over 2 GPU(s): mean 420 W, 0% below 400 W", power["summary"]
    row = {"samples": samples, "mean_w": 420, "min_w": 420, "max_w": 420, "below_min_share": 0.0, "mean_util": 95}
    assert power["details"]["gpus"] == {"0": row, "1": row} and (log / "power.csv").read_text().count("420.50") == 2 * samples, power["details"]


def test_power_under_the_minimum_is_a_warning_not_a_failure(tmp_path):
    module = load_check()
    (tmp_path / "power.csv").write_text("t, 0, GPU-x, 150.00, 3, 1000\nt, 0, GPU-x, 390.00, 40, 1000\nt, 0, GPU-x, 600.00, 99, 1000\n")
    check = module.PowerLog(tmp_path, "nvidia-smi", 5, 400.0).stop()
    assert check.status == "WARN" and "67% below 400 W" in check.summary and "keep the GPU busier" in check.summary, check.summary
    assert check.details["gpus"]["0"] == {"samples": 3, "mean_w": 380, "min_w": 150, "max_w": 600, "below_min_share": 0.67, "mean_util": 47}


VULKANINFO = """GPU0:
        deviceName        = NVIDIA H200
        driverName        = NVIDIA
        driverInfo        = 595.71.05
        apiVersion        = 1.4.764

GPU1:
        deviceName        = llvmpipe (LLVM 15.0.7, 256 bits)
        driverName        = Mesa llvmpipe
        apiVersion        = 1.3.255
"""


def test_vulkan_check_reads_vulkaninfo_and_writes_the_icd_the_runtime_did_not_mount(tmp_path, monkeypatch):
    module = load_check()
    assert [device["deviceName"] for device in module.vulkan_devices(VULKANINFO)] == ["NVIDIA H200", "llvmpipe (LLVM 15.0.7, 256 bits)"]
    assert module.vulkan_devices(VULKANINFO)[0]["driverName"] == "NVIDIA" and module.vulkan_devices(VULKANINFO)[1]["apiVersion"] == "1.3.255"
    monkeypatch.setattr(module, "LINUX", True)
    monkeypatch.setattr(module, "loader_libraries", lambda pattern: {})
    monkeypatch.setattr(module, "NVIDIA_LIB", str(tmp_path / "lib64"))
    fake = executable(tmp_path / "bin" / "vulkaninfo", """#!/bin/sh
if [ -n "${VK_DRIVER_FILES:-}" ] && [ -f "${VK_DRIVER_FILES}" ]; then
  printf '%s\\n' "GPU0:" "	deviceName        = NVIDIA H200" "	driverName        = NVIDIA" "	driverInfo        = 595.71.05" "	apiVersion        = 1.4.764"
  exit 0
fi
echo "ERROR: [Loader Message] Code 0 : loader_scanned_icd_add: Failed loading library associated with ICD JSON" >&2
exit 1
""")
    monkeypatch.setenv("PATH", fake + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)

    report = module.Report(tmp_path)
    module.check_vulkan(report)
    assert report.checks[-1].status == "FAIL" and "no NVIDIA Vulkan device" in report.checks[-1].summary, report.checks[-1]

    (tmp_path / "lib64").mkdir()
    (tmp_path / "lib64" / "libGLX_nvidia.so.0").write_bytes(b"")
    report = module.Report(tmp_path)
    module.check_vulkan(report)
    written = tmp_path / "vulkan" / "nvidia_icd.json"
    assert report.checks[-1].status == "PASS" and report.checks[-1].summary == "NVIDIA H200 (NVIDIA, Vulkan 1.4.764); only with the ICD written here: export VK_DRIVER_FILES=" + str(written)
    assert json.loads(written.read_text()) == {"file_format_version": "1.0.0", "ICD": {"library_path": str(tmp_path / "lib64" / "libGLX_nvidia.so.0"), "api_version": "1.3.277"}}

    monkeypatch.setenv("VK_DRIVER_FILES", str(written))
    report = module.Report(tmp_path / "again")
    module.check_vulkan(report)
    assert report.checks[-1].status == "PASS" and "only with" not in report.checks[-1].summary and report.checks[-1].details["icd_manifests"] == [str(written)]


def test_the_image_build_prepares_its_context_and_names_the_benchmark_image(tmp_path):
    done = subprocess.run([str(IMAGE), "--dry-run", "--tag", "example/captain-rab:t", "--base", "benchmark:own"], cwd=ROOT,
                          env={**os.environ, "PIP_INDEX_URL": "http://mirror/simple", "PIP_TRUSTED_HOST": "mirror",
                               "UV_INDEX_URL": "http://mirror/simple", "UV_INSECURE_HOST": "mirror", "DOCKER_NETWORK": "host",
                               "https_proxy": "http://proxy:3128"},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    assert done.returncode == 0, done.stdout
    assert "./requirements-transfer.txt" in done.stdout and "./requirements-student.txt" in done.stdout and "./capx" not in done.stdout
    for part in ("docker build --target base", "--build-arg BASE=benchmark:own", "--network host",
                 "--build-arg PIP_INDEX_URL=http://mirror/simple", "--build-arg PIP_TRUSTED_HOST=mirror",
                 "--build-arg UV_INDEX_URL=http://mirror/simple", "--build-arg UV_INSECURE_HOST=mirror",
                 "--build-arg https_proxy=http://proxy:3128", "-t example/captain-rab:t"):
        assert part in done.stdout, done.stdout
    context = Path(done.stdout.split("context: ", 1)[1].splitlines()[0])
    assert sorted(path.name for path in context.iterdir()) == ["requirements-student.txt", "requirements-transfer.txt"]
    shutil.rmtree(context)

    if not (ROOT / "third_party" / "cap-x" / "pyproject.toml").is_file():
        missing = subprocess.run([str(IMAGE), "--target", "sam3", "--dry-run"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        assert missing.returncode == 1 and "scripts/setup_third_party.sh --capx" in missing.stderr, missing.stderr
    refused = subprocess.run([str(IMAGE), "--target", "nothing", "--dry-run"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    assert refused.returncode == 2 and "base, services or sam3" in refused.stderr


def test_the_image_puts_the_interpreters_where_the_check_looks_for_them():
    dockerfile = (ROOT / "scripts" / "rab_job_image.Dockerfile").read_text()
    check, script = CHECK.read_text(), IMAGE.read_text()
    for name in ("transfer", "student"):
        assert f"/opt/captain/{name}/bin/python" in check and f"/opt/captain/{name}/bin/pip" in dockerfile
    assert "/usr/local/bin/python3.11" in check and "/usr/local/bin/python3.11 -m venv" in dockerfile
    assert "/opt/robotagentbench/native" in check and "robotagentbench:native" in dockerfile and "robotagentbench:native" in script
    assert "requirements-transfer.txt" in dockerfile and "requirements-student.txt" in dockerfile and "pytest" in dockerfile
    assert "bubblewrap" in dockerfile and "vulkan-tools" in dockerfile
    assert "syntax=" not in dockerfile                                     # built-in frontend: no pull from Docker Hub
    assert "compute,utility,graphics" in dockerfile and "/usr/local/nvidia/bin" in dockerfile and "/usr/local/nvidia/lib64" in dockerfile
    assert "ENV OPENBLAS_CORETYPE=SkylakeX" in dockerfile                                      # the BLAS kernel of the benchmark's registered geometry
    assert dockerfile.index("ENV OPENBLAS_CORETYPE=SkylakeX") < dockerfile.index("FROM base AS services")     # in every stage's base
    assert "uv sync --frozen" in dockerfile          # CaP-X's lock as it is: an index named for the build then needs no other of its submodules
    sam3 = dockerfile[dockerfile.index("FROM services AS sam3"):]
    assert "build-essential" in sam3 and sam3.index("build-essential") < sam3.index("uv sync --frozen")     # its packages that come as source are built


def test_the_services_keep_the_gpus_the_scheduler_named():
    policy = (ROOT / "services" / "serve_policy.sh").read_text()
    perception = (ROOT / "services" / "start_perception.sh").read_text()
    assert "CUDA_VISIBLE_DEVICES=${POLICY_GPU:-${CUDA_VISIBLE_DEVICES:-0}}" in policy
    assert "CUDA_VISIBLE_DEVICES=${SAM3_GPU:-${CUDA_VISIBLE_DEVICES:-0}}" in perception and "CUDA_VISIBLE_DEVICES=${MOLMO_GPU:-${CUDA_VISIBLE_DEVICES:-0}}" in perception


FAKE_BENCHMARK_PYTHON = """#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    *"import json, torch"*) echo 'CUDA {"torch": "2.7.0+cu128", "cuda": "12.8", "available": true, "devices": [{"cuda_index": 0, "name": "NVIDIA H200", "uuid": "GPU-2222", "total_gib": 141.0}], "sum": 4096.0}'; exit 0 ;;
    *"robotagentbench.example"*) echo "BENCHMARK {\\"site\\": \\"$ROBOTAGENTBENCH_SDK_SITE\\", \\"usd\\": \\"$ROBOTAGENTBENCH_SDK_SITE/usd\\", \\"physx\\": \\"$ROBOTAGENTBENCH_SDK_SITE/physx\\", \\"python\\": \\"3.11.9\\"}"; exit 0 ;;
    *rab_isaac_render.py*) echo "RENDER_RESULT {\\"ok\\": true, \\"driver_library\\": \\"libcuda.so.1 loads with this environment's loader path\\", \\"startup_s\\": 35.5, \\"image\\": \\"x.png\\", \\"size\\": [256, 256], \\"middle_rgb\\": [230.1, 70.2, 25.0], \\"corner_max\\": 0.0, \\"red_std\\": 80.5, \\"first_image_s\\": 48.0}"; exit 0 ;;
  esac
done
echo "unexpected arguments: $*" >&2
exit 9
"""


def test_cuda_mapping_benchmark_profile_and_render_over_a_fake_benchmark_interpreter(tmp_path):
    fake = executable(tmp_path / "bin" / "nvidia-smi", """#!/bin/sh
case "$1" in
  *timestamp*) while :; do echo "2026/12/06 10:00:00.000, 1, GPU-2222, 650.00, 99, 90000"; sleep 1; done ;;
  --query-gpu=*) printf '%s\\n' "0, GPU-1111, NVIDIA H200, 141098, 20, 0, 130.00, 700" "1, GPU-2222, NVIDIA H200, 141098, 20, 0, 130.00, 700" ;;
  --query-compute-apps=*) ;;
esac
""")
    site = tmp_path / "site"
    site.mkdir()
    executable(tmp_path / "bin" / "python3.11", FAKE_BENCHMARK_PYTHON)
    env = {"PATH": fake + os.pathsep + os.environ["PATH"], "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
           "ROBOTAGENTBENCH_PYTHON": str(tmp_path / "bin" / "python3.11"), "ROBOTAGENTBENCH_SDK_SITE": str(site),
           "OMNI_KIT_ACCEPT_EULA": "YES", "CAPTAIN_TRANSFER_PYTHON": sys.executable, "STUDENT_PYTHON": sys.executable}
    out = tmp_path / "all"
    run_check(["all", "--no-sandbox", "--out", str(out)], env=env, timeout=900)
    checks = statuses(out)
    assert all(checks[name]["status"] == "PASS" for name in ("gpu", "cuda", "benchmark", "render")), json.dumps(checks, indent=1)[:3000]
    assert checks["cuda"]["summary"] == "torch 2.7.0+cu128 sees 1 CUDA device(s): CUDA 0 = nvidia-smi 1; --gpu takes an nvidia-smi index, 1 here"
    assert checks["cuda"]["details"]["gpu_argument"] == "1" and checks["benchmark"]["summary"] == "CPython 3.11.9, Isaac Sim site " + str(site)
    assert checks["render"]["summary"].startswith("a 256x256 image in 48.0 s (Isaac Sim up in 35.5 s); power ") and "samples over 1 GPU(s): mean 650 W" in checks["render"]["summary"]
    assert checks["render"]["details"]["power"]["gpus"]["1"]["below_min_share"] == 0.0 and checks["render"]["details"]["exit"] == 0

    env.pop("OMNI_KIT_ACCEPT_EULA")
    run_check(["node", "--no-sandbox", "--out", str(tmp_path / "node")], env=env, timeout=900)
    assert "render" not in statuses(tmp_path / "node")                   # node mode does not reach Isaac Sim
    run_check(["all", "--no-sandbox", "--out", str(tmp_path / "eula")], env=env, timeout=900)
    refused = statuses(tmp_path / "eula")
    assert refused["render"]["status"] == "FAIL" and refused["render"]["summary"].startswith("OMNI_KIT_ACCEPT_EULA is not YES")


def test_the_render_verdict_tells_the_cube_from_a_blank_image(tmp_path):
    from PIL import Image

    spec = importlib.util.spec_from_file_location("rab_isaac_render", ROOT / "scripts" / "rab_isaac_render.py")
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    image = tmp_path / "rgb_7.png"
    Image.new("RGB", (256, 256), (0, 0, 0)).save(image)
    black = render.verdict(image, 0.0)
    assert black["ok"] is False and black["middle_rgb"] == [0.0, 0.0, 0.0] and black["corner_max"] == 0.0, black
    Image.new("RGB", (256, 256), (240, 70, 24)).save(image)
    red = render.verdict(image, 0.0)
    assert red["ok"] is False and red["middle_rgb"] == [240.0, 70.0, 24.0] and red["corner_max"] == 240.0, red   # no cube to be seen: all red
    scene = Image.new("RGB", (256, 256), (0, 0, 0))
    scene.paste((240, 70, 24), (64, 64, 192, 192))
    scene.save(image)
    cube = render.verdict(image, 0.0)
    assert cube["ok"] is True and cube["middle_rgb"] == [240.0, 70.0, 24.0] and cube["corner_max"] == 0.0 and cube["size"] == [256, 256], cube
    # the cube as Kit's tone mapper renders the emissive orange on an RTX GPU (measured 2026-12-10, a GeForce RTX 4090: Isaac Sim 4.5 and
    # 5.1 gave these numbers alike), then a white square: lit and dark around it both, but the material never reached the image
    scene.paste((250, 229, 176), (64, 64, 192, 192))
    scene.save(image)
    toned = render.verdict(image, 0.0)
    assert toned["ok"] is True and toned["middle_rgb"] == [250.0, 229.0, 176.0] and toned["corner_max"] == 0.0, toned
    scene.paste((250, 250, 250), (64, 64, 192, 192))
    scene.save(image)
    white = render.verdict(image, 0.0)
    assert white["ok"] is False and white["middle_rgb"] == [250.0, 250.0, 250.0] and white["corner_max"] == 0.0, white
    assert list(image.parent.glob("*.png")) == [image]


def test_a_bubblewrap_that_does_not_isolate_is_reported_as_such(tmp_path):
    fake = executable(tmp_path / "bin" / "bwrap", """#!/bin/sh
while [ "$1" != "--" ]; do shift; done
shift
exec "$@"
""")
    env = {"PATH": fake + os.pathsep + os.environ["PATH"], "CAPTAIN_TRANSFER_PYTHON": sys.executable, "STUDENT_PYTHON": sys.executable}
    run_check(["node", "--out", str(tmp_path / "node")], env=env, timeout=900)
    checks = statuses(tmp_path / "node")
    assert checks["bwrap"]["status"] == "FAIL" and checks["bwrap"]["summary"] == "the hidden directory is visible", checks["bwrap"]
    assert checks["bwrap"]["details"]["workspace_writable"] is True and checks["bwrap"]["details"]["root_writable"] is None   # the root is not probed outside a sandbox
    assert checks["student"]["status"] == "PASS" and "(unisolated)" not in checks["student"]["summary"], checks["student"]


@pytest.mark.skipif(os.geteuid() != 0, reason="the permission sandbox gives the workspace to a uid and drops to it: root's to set up")
def test_the_permission_sandbox_isolates_where_bubblewrap_cannot(tmp_path):
    """A job container mounts /proc hidepid=invisible, so bubblewrap cannot mount a fresh one there: with
    CAPTAIN_SANDBOX=user the model runs as a uid of its own, and the same two checks pass without a mount namespace."""
    fake = executable(tmp_path / "bin" / "bwrap", """#!/bin/sh
while [ "$1" != "--" ]; do shift; done
shift
exec "$@"
""")
    env = {"PATH": fake + os.pathsep + os.environ["PATH"], "CAPTAIN_TRANSFER_PYTHON": sys.executable, "STUDENT_PYTHON": sys.executable,
           "CAPTAIN_SANDBOX": "user"}
    for directory in (tmp_path, *tmp_path.parents):   # pytest keeps its temporary directories to root: a run's are reachable by every uid, and
        if directory.name.startswith("pytest") or directory == tmp_path:   # the sandbox uid reaches its workspace through them
            directory.chmod(0o755)
    run_check(["node", "--out", str(tmp_path / "node")], env=env, timeout=900)
    checks = statuses(tmp_path / "node")
    inside = checks["bwrap"]
    assert inside["status"] == "PASS" and inside["summary"].startswith("user uid ") and "workspace writable, output hidden, root read-only" in inside["summary"], inside
    assert inside["details"]["workspace_writable"] is True and inside["details"]["hidden_file_visible"] is False and inside["details"]["root_writable"] is False, inside
    assert checks["student"]["status"] == "PASS" and "(unisolated)" not in checks["student"]["summary"], checks["student"]


def test_the_render_worker_starts_under_the_handoff_flags_and_reports_rather_than_crashing(tmp_path):
    done = subprocess.run([sys.executable, "-I", "-S", "-B", str(ROOT / "scripts" / "rab_isaac_render.py"), "--out", str(tmp_path),
                           "--site", "/no/site", "--usd", "/no/usd", "--physx", "/no/physx"], cwd=tmp_path,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    result = json.loads(done.stdout.strip().splitlines()[-1].removeprefix("RENDER_RESULT "))
    assert done.returncode == 1 and result["ok"] is False and result["error"].startswith("ModuleNotFoundError: No module named 'isaacsim'"), (done.stdout, done.stderr[-500:])
    try:                                              # what this machine's loader does with the driver's library, read the same way
        ctypes.CDLL("libcuda.so.1")
        driver_library = "libcuda.so.1 loads"
    except OSError:
        driver_library = "libcuda.so.1 does not load"
    assert result["driver_library"].startswith(driver_library) and tmp_path.joinpath("frames").is_dir()


SMI_IDLE = """#!/bin/sh
case "$1" in
  --query-gpu=index,uuid,memory.used,utilization.gpu) printf '%s\\n' "0, GPU-1111, 20, 0" "1, GPU-2222, 40000, 57" ;;
  *) exit 9 ;;
esac
"""


def test_gpu_index_is_the_gpu_the_scheduler_named_else_the_idle_one(tmp_path):
    """What an episode job gives the benchmark as --gpu: the GPU named in CUDA_VISIBLE_DEVICES (as an index, or as a UUID
    nvidia-smi translates), else the first idle one by the benchmark's own rule. A named GPU that is not found is an error
    and never a guess: another GPU of the node may be idle and not be this job's."""
    env = {"PATH": executable(tmp_path / "bin" / "nvidia-smi", SMI_IDLE) + os.pathsep + os.environ["PATH"], "CUDA_VISIBLE_DEVICES": ""}
    index = lambda named="": run_check(["gpu-index"], env={**env, "CUDA_VISIBLE_DEVICES": named}).stdout.strip()
    assert index() == "0" and index("1") == "1" and index("GPU-2222") == "1" and index("gpu-2222, GPU-1111") == "1"
    assert index("3,5") == "0"                                           # two named, two listed: the container numbers its own from 0
    named_not_found = run_check(["gpu-index"], env={**env, "CUDA_VISIBLE_DEVICES": "3"})
    assert named_not_found.returncode == 1 and "CUDA_VISIBLE_DEVICES names 3, which is not among the GPUs nvidia-smi lists here (0, 1)" in named_not_found.stdout
    assert "cannot choose the --gpu index" in named_not_found.stdout
    unknown = run_check(["gpu-index"], env={**env, "CUDA_VISIBLE_DEVICES": "GPU-9999"})
    assert unknown.returncode == 1 and "names GPU-9999" in unknown.stdout
    broken = {"PATH": executable(tmp_path / "down" / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA-SMI has failed' >&2\nexit 9\n") + os.pathsep + os.environ["PATH"]}
    assert run_check(["gpu-index"], env={**broken, "CUDA_VISIBLE_DEVICES": ""}).stdout.strip() == "0"       # nothing named: the node check says the rest
    failing = run_check(["gpu-index"], env={**broken, "CUDA_VISIBLE_DEVICES": "GPU-2222"})
    assert failing.returncode == 1 and "CUDA_VISIBLE_DEVICES names GPU-2222 and nvidia-smi cannot say which index that is" in failing.stdout


def test_a_busy_first_gpu_is_not_chosen_when_nothing_names_one(tmp_path):
    busy = SMI_IDLE.replace('"0, GPU-1111, 20, 0" "1, GPU-2222, 40000, 57"', '"0, GPU-1111, 500, 12" "1, GPU-2222, 0, 0"')
    env = {"PATH": executable(tmp_path / "bin" / "nvidia-smi", busy) + os.pathsep + os.environ["PATH"], "CUDA_VISIBLE_DEVICES": ""}
    assert run_check(["gpu-index"], env=env).stdout.strip() == "1"
