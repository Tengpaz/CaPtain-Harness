"""CPU-only checks of the transfer-benchmark wiring (no simulator, no GPU, no model)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT / "eval" / "transfer"
sys.dont_write_bytecode = True     # the benchmark's checkout is read-only: importing its modules writes nothing into it


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suite_dispatch_and_arguments() -> None:
    from captain_harness.server import env_server

    names = {suite: getattr(env_server.episode_builder(suite), "__name__", None)
             for suite in ("robotwin2_sim", "robodojo_sim", "simplerenv_sim", "capgym_stack", "hardware_real",
                           "robotagentbench", "robotagentbench_mock", "robotagentbench_capx", "libero_goal")}
    assert names == {"robotwin2_sim": "build_robotwin_episode", "robodojo_sim": "build_robodojo_episode",
                     "simplerenv_sim": "build_simplerenv_episode", "capgym_stack": "build_capgym_episode",
                     "hardware_real": "build_hardware_episode", "robotagentbench_capx": "build_robotagentbench_capx_episode",
                     "robotagentbench": "build_robotagentbench_episode",
                     "robotagentbench_mock": "build_robotagentbench_episode", "libero_goal": None}
    args = env_server.build_parser().parse_args(
        ["--suite", "robotwin2_sim", "--task-id", "0", "--output-dir", "/tmp/x", "--robotwin-config", "c.json",
         "--robotwin-task", "t.json", "--hardware-driver", "pkg.mod:make",
         "--rab-source", "pkg.rab:make", "--rab-config", "rab.json", "--rab-task", "rab_task.json",
         "--rab-max-image-side", "640", "--rab-max-retries", "2"])
    assert str(args.robotwin_config) == "c.json" and args.hardware_driver == "pkg.mod:make"
    assert args.rab_source == "pkg.rab:make" and str(args.rab_config) == "rab.json" and str(args.rab_task) == "rab_task.json"
    assert args.rab_max_image_side == 640 and args.rab_max_retries == 2


def _task_markdown(**info):
    from captain_harness.server.task_markdown import task_markdown

    base = {"task": "put the bowl on the plate", "initial_images": [], **info}
    return task_markdown(base, {"python_interface": "def observe(): ..."}, wall_time_s=1080, max_actions=150,
                         max_tool_calls=600, runtime="python")


def test_task_markdown_intro_and_overrides() -> None:
    from captain_harness.server.task_markdown import INTRO

    libero = _task_markdown(suite="libero_goal")
    assert INTRO in libero
    capgym = _task_markdown(suite="capgym_lift")
    assert "CaP-Gym Robosuite benchmark" in capgym and capgym.replace("CaP-Gym Robosuite benchmark", "LIBERO benchmark") == libero
    guided = _task_markdown(suite="robotwin2_sim", task_markdown_overrides={"intro": "You are operating two arms.",
                                                                            "guide": "## Guide\n- step"})
    assert guided.startswith("# Robot manipulation task\n\nYou are operating two arms.") and "## Guide\n- step" in guided
    with pytest.raises(ValueError):
        _task_markdown(task_markdown_overrides={"standards_replace": {"no such text": "x"}})


def test_render_config(tmp_path: Path) -> None:
    render = _load("render_config", TRANSFER / "render_config.py")
    os.environ["CAPTAIN_TEST_ROOT"] = "/opt/sim"
    try:
        out = json.loads(render.render('{"a": "${CAPTAIN_TEST_ROOT}/x", "b": "${CAPTAIN_TEST_UNSET_VAR:-d}"}'))
    finally:
        del os.environ["CAPTAIN_TEST_ROOT"]
    assert out == {"a": "/opt/sim/x", "b": "d"}
    with pytest.raises(SystemExit):
        render.render('{"a": "${CAPTAIN_TEST_UNSET_VAR}"}')
    for template in (ROOT / "configs" / "benchmarks").glob("*.json"):
        json.loads(template.read_text())


def test_task_lists() -> None:
    seeds = [line.split("\t") for line in (TRANSFER / "robotwin2" / "official_hard_seeds.tsv").read_text().splitlines()
             if line and not line.startswith("#")]
    assert len(seeds) == 5000 and len({s[0] for s in seeds}) == 50
    assert sum(1 for s in seeds if s[2] == "single") == 3300
    assert min(int(s[1]) for s in seeds) == 100000
    bridge = [json.loads(line) for line in (TRANSFER / "simplerenv" / "bridge_vm_96.jsonl").read_text().splitlines()]
    assert len(bridge) == 96 and {b["group"] for b in bridge} == {"spoon_on_towel", "carrot_on_plate", "stack_cube",
                                                                  "eggplant_in_basket"}
    dojo = [json.loads(line) for line in (TRANSFER / "robodojo" / "official_2100.jsonl").read_text().splitlines()]
    assert len(dojo) == 2100 and len({d["leaderboard_task"] for d in dojo}) == 42
    cap = [json.loads(line) for line in (TRANSFER / "capbench" / "capbench_5x20.jsonl").read_text().splitlines()]
    assert len(cap) == 100
    rab = [json.loads(line) for line in (TRANSFER / "robotagentbench" / "standalone_23.jsonl").read_text().splitlines()]
    assert len(rab) == 23 and len({r["name"] for r in rab}) == 23        # 34 standalone tasks less 11 on owners of their own
    for row in rab:
        assert sorted(row) == ["name", "rab_launch", "rab_task_name"] and row["name"] == row["rab_task_name"]
        assert row["rab_launch"] == f"${{ROBOTAGENTBENCH_LAUNCH_DIR}}/{row['name']}.json"   # one line, one prepared launch
    script = (TRANSFER / "run_episode.sh").read_text()
    assert "SUITE=robotagentbench_capx" in script and "CAP=200; WALL=${RAB_WALL_TIME:-3600}" in script  # its one official bound


def test_robotagentbench_config_template_needs_only_the_operators_variables(monkeypatch) -> None:
    """The backend config is rendered once per run directory with the operator's variables. What the template leaves
    to the launch ($NAME, without braces) has to be exactly what the harness resolves then: a name on one side only
    would stop every episode before the simulator starts."""
    from captain_harness.adapters.robotagentbench import scene

    render = _load("render_config", TRANSFER / "render_config.py")
    for name in ("CAPTAIN_HARNESS", "ROBOTAGENTBENCH_ROOT", "ROBOTAGENTBENCH_PYTHON", "ROBOTAGENTBENCH_RUNTIME",
                 "ROBOTAGENTBENCH_SDK_SITE", "ROBOTAGENTBENCH_LOCK_ROOT", "ROBOTAGENTBENCH_NATIVE_OUT"):
        monkeypatch.setenv(name, "/opt/" + name.lower())
    monkeypatch.delenv("ROBOTAGENTBENCH_LAUNCH", raising=False)
    template = (ROOT / "configs" / "benchmarks" / "robotagentbench_g1_capx.json").read_text()
    config = json.loads(render.render(template))
    argv = config["scene"]["launch_argv"]
    assert argv[argv.index("--launch") + 1] == "$ROBOTAGENTBENCH_LAUNCH" and argv[-2:] == ["--robot-dir", "$CAPTAIN_SCENE_ROBOT_DIR"]
    left = {m.group(1) or m.group(3) for value in argv for m in scene._VARIABLE.finditer(value)}
    assert left == {"ROBOTAGENTBENCH_LAUNCH", "CAPTAIN_SCENE_OUTPUT", "CAPTAIN_SCENE_ROBOT_DIR"} <= set(scene.EPISODE_VARIABLES)
    assert (scene.LAUNCH_ENV, scene.OUTPUT_ENV, scene.RECEIPT_ENV, scene.ROBOT_DIR_ENV, scene.PORT_ENV, scene.TOKEN_ENV) == tuple(
        scene.EPISODE_VARIABLES)
    assert scene.lines_of({"lines": "harness"}) == "harness" and scene.lines_of({}) == "harness"
    assert scene.LAUNCH_PLACEHOLDER.search("--launch=$ROBOTAGENTBENCH_LAUNCH") and scene.LAUNCH_PLACEHOLDER.search("${ROBOTAGENTBENCH_LAUNCH}")
    assert not scene.LAUNCH_PLACEHOLDER.search("$ROBOTAGENTBENCH_LAUNCH_DIR/x.json")      # another variable


def test_robotagentbench_container_template_is_the_direct_one_with_another_scene(monkeypatch) -> None:
    """The container template needs neither the simulator's paths nor an output directory: the launcher reads the
    runtime from the selection, and the benchmark's own rule places the output. Everything else is the direct template."""
    from captain_harness.adapters.robotagentbench import scene

    render = _load("render_config", TRANSFER / "render_config.py")
    read = lambda name: json.loads((ROOT / "configs" / "benchmarks" / name).read_text())
    direct, docker = read("robotagentbench_g1_capx.json"), read("robotagentbench_g1_capx_docker.json")
    strip = lambda config: {k: v for k, v in config.items() if k not in ("scene", "notes")}
    assert strip(direct) == strip(docker)
    for name in ("CAPTAIN_HARNESS", "ROBOTAGENTBENCH_ROOT", "ROBOTAGENTBENCH_PYTHON", "ROBOTAGENTBENCH_LOCK_ROOT"):
        monkeypatch.setenv(name, "/opt/" + name.lower())
    for name in ("ROBOTAGENTBENCH_RUNTIME", "ROBOTAGENTBENCH_SDK_SITE", "ROBOTAGENTBENCH_NATIVE_OUT", "ROBOTAGENTBENCH_IMAGE",
                 "ROBOTAGENTBENCH_DOCKER_HOST", "ROBOTAGENTBENCH_LAUNCH", "ROBOTAGENTBENCH_GPU"):
        monkeypatch.delenv(name, raising=False)
    config = json.loads(render.render((ROOT / "configs" / "benchmarks" / "robotagentbench_g1_capx_docker.json").read_text()))
    assert config["scene"]["transport"] == "stdio" and "output" not in config["scene"]
    argv = config["scene"]["launch_argv"]
    assert argv[:3] == ["/opt/robotagentbench_python", "/opt/captain_harness/scripts/rab_scene_launch.py", "serve"]
    assert dict(zip(argv[3::2], argv[4::2])) == {
        "--selection": "$ROBOTAGENTBENCH_LAUNCH", "--harness": "/opt/captain_harness",
        "--robot-dir": "$CAPTAIN_SCENE_ROBOT_DIR", "--gpu": "0", "--lock-root": "/opt/robotagentbench_lock_root",
        "--image": "robotagentbench:native", "--docker-host": "unix:///var/run/docker.sock"}
    left = {m.group(1) or m.group(3) for value in argv for m in scene._VARIABLE.finditer(value)}
    assert left == {"ROBOTAGENTBENCH_LAUNCH", "CAPTAIN_SCENE_ROBOT_DIR"} <= set(scene.EPISODE_VARIABLES)
    script = (TRANSFER / "run_episode.sh").read_text()
    assert 'render "${RAB_TEMPLATE:-robotagentbench_g1_capx.json}" robotagentbench_capx' in script


def test_robotagentbench_job_template_is_the_direct_one_behind_the_namespace_tool(monkeypatch) -> None:
    """The job template is for a cluster whose jobs are containers, where the benchmark's own Docker launch is not
    available: the direct template's scene server, started behind scripts/rab_job_namespace.py, which makes the paths
    the benchmark's launcher maps. It needs what the direct one needs but an output directory (the server places its own
    by the benchmark's rule), and it takes the GPU from the job's environment at each episode rather than from the render:
    one config serves every episode job."""
    from captain_harness.adapters.robotagentbench import scene

    render = _load("render_config", TRANSFER / "render_config.py")
    read = lambda name: json.loads((ROOT / "configs" / "benchmarks" / name).read_text())
    direct, job = read("robotagentbench_g1_capx.json"), read("robotagentbench_g1_capx_job.json")
    strip = lambda config: {k: v for k, v in config.items() if k not in ("scene", "notes")}
    assert strip(direct) == strip(job) and sorted(job["scene"]) == ["launch_argv", "options"]
    for name in ("CAPTAIN_HARNESS", "ROBOTAGENTBENCH_ROOT", "ROBOTAGENTBENCH_PYTHON", "ROBOTAGENTBENCH_RUNTIME",
                 "ROBOTAGENTBENCH_SDK_SITE", "ROBOTAGENTBENCH_LOCK_ROOT", "CAPTAIN_SCENE_ROBOT_DIR"):
        monkeypatch.setenv(name, "/opt/" + name.lower())
    for name in ("ROBOTAGENTBENCH_LAUNCH", "ROBOTAGENTBENCH_NATIVE_OUT", "ROBOTAGENTBENCH_GPU", "CAPTAIN_TRANSFER_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    config = json.loads(render.render((ROOT / "configs" / "benchmarks" / "robotagentbench_g1_capx_job.json").read_text()))
    assert "output" not in config["scene"] and "transport" not in config["scene"]        # a socket, and the server's own output
    argv = config["scene"]["launch_argv"]
    assert argv[:5] == ["/opt/captain/transfer/bin/python", "/opt/captain_harness/scripts/rab_job_namespace.py", "--runtime",
                        "/opt/robotagentbench_runtime", "--"]
    server = argv[5:]
    assert server[:2] == ["/opt/robotagentbench_python",
                          "/opt/captain_harness/src/captain_harness/adapters/robotagentbench/scene_server.py"]
    valued, alone, index = {}, [], 2
    while index < len(server):
        if server[index] == "--execute":
            alone.append(server[index])
            index += 1
        else:
            valued[server[index]] = server[index + 1]
            index += 2
    assert valued == {"--runtime": "/opt/robotagentbench_runtime", "--sdk-site": "/opt/robotagentbench_sdk_site",
                      "--launch": "$ROBOTAGENTBENCH_LAUNCH", "--lock-root": "/opt/robotagentbench_lock_root",
                      "--gpu": "$ROBOTAGENTBENCH_GPU", "--robot-dir": "$CAPTAIN_SCENE_ROBOT_DIR"} and alone == ["--execute"]
    left = {m.group(1) or m.group(3) for value in argv for m in scene._VARIABLE.finditer(value)}
    assert left == {"ROBOTAGENTBENCH_LAUNCH", "CAPTAIN_SCENE_ROBOT_DIR", "ROBOTAGENTBENCH_GPU"}
    assert "CAPTAIN_SCENE_ROBOT_DIR" in scene.EPISODE_VARIABLES                  # set by the harness when it launches the server
    with pytest.raises(ValueError, match=r"variables that are not set: \$\{ROBOTAGENTBENCH_GPU\} \(an operator's variable: render the config, or set it\)"):
        scene.launch_command(config["scene"], {}, "/prepared/launch.json")     # the job names its GPU (run_episode.sh passes it on)
    monkeypatch.setenv("ROBOTAGENTBENCH_GPU", "3")
    command, environment = scene.launch_command(config["scene"], {}, "/prepared/launch.json")
    assert command[:5] == argv[:5] and command[command.index("--launch") + 1] == "/prepared/launch.json"     # the episode's launch
    assert command[command.index("--gpu") + 1] == "3" and "--output" not in command and environment["ROBOTAGENTBENCH_GPU"] == "3"
    monkeypatch.setenv("ROBOTAGENTBENCH_GPU", "5")                             # the next episode job, another GPU: the same config
    later, _ = scene.launch_command(config["scene"], {}, "/prepared/other.json")
    assert later[later.index("--gpu") + 1] == "5" and later[later.index("--launch") + 1] == "/prepared/other.json"


def test_robotagentbench_worker_template_is_the_docker_one_with_another_scene(monkeypatch) -> None:
    """The worker template is the second way to connect the stack, the benchmark's own Codex connection: the benchmark's
    own worker, driven by the harness from outside. It needs what the docker template needs and two things more, the
    camera calibration file (the lines carry none) and the depth service's address (--hardware-depth-url); its cameras
    estimate their depth from the official RGB, because the lines carry no rendered depth either."""
    from captain_harness.adapters.robotagentbench import scene
    from captain_harness.adapters.robotagentbench.capx_episode import force_calibration, scene_inputs

    render = _load("render_config", TRANSFER / "render_config.py")
    read = lambda name: json.loads((ROOT / "configs" / "benchmarks" / name).read_text())
    docker, worker = read("robotagentbench_g1_capx_docker.json"), read("robotagentbench_g1_capx_worker.json")
    strip = lambda config: {k: v for k, v in config.items() if k not in ("scene", "notes", "cameras", "robot", "mono_depth")}
    assert strip(worker) == strip(docker) and "mono_depth" not in docker
    assert worker["cameras"] == {"agentview": {"scene_camera": "head", "depth": "mono"},
                                 "robot0_eye_in_hand": {"scene_camera": "right", "depth": "mono"}}
    assert worker["mono_depth"] == {"model": "moge2", "align": "none"}
    for name in ("CAPTAIN_HARNESS", "ROBOTAGENTBENCH_ROOT", "ROBOTAGENTBENCH_PYTHON", "ROBOTAGENTBENCH_LOCK_ROOT",
                 "ROBOTAGENTBENCH_CAMERA_CALIBRATION"):
        monkeypatch.setenv(name, "/opt/" + name.lower())
    for name in ("ROBOTAGENTBENCH_RUNTIME", "ROBOTAGENTBENCH_SDK_SITE", "ROBOTAGENTBENCH_NATIVE_OUT", "ROBOTAGENTBENCH_IMAGE",
                 "ROBOTAGENTBENCH_DOCKER_HOST", "ROBOTAGENTBENCH_LAUNCH", "ROBOTAGENTBENCH_GPU"):
        monkeypatch.delenv(name, raising=False)
    config = json.loads(render.render((ROOT / "configs" / "benchmarks" / "robotagentbench_g1_capx_worker.json").read_text()))
    assert scene.lines_of(config["scene"]) == "benchmark"                # what the config says and what its command says agree
    assert config["scene"]["transport"] == "stdio" and "output" not in config["scene"]
    assert config["scene"]["camera_calibration_file"] == "/opt/robotagentbench_camera_calibration"
    argv = config["scene"]["launch_argv"]
    assert argv[:3] == ["/opt/robotagentbench_python", "/opt/captain_harness/scripts/rab_scene_launch.py", "serve"]
    assert dict(zip(argv[3::2], argv[4::2])) == {
        "--selection": "$ROBOTAGENTBENCH_LAUNCH", "--lines": "benchmark", "--gpu": "0",
        "--lock-root": "/opt/robotagentbench_lock_root", "--image": "robotagentbench:native",
        "--docker-host": "unix:///var/run/docker.sock", "--receipt": "$CAPTAIN_SCENE_RECEIPT"}
    left = {m.group(1) or m.group(3) for value in argv for m in scene._VARIABLE.finditer(value)}
    assert left == {"ROBOTAGENTBENCH_LAUNCH", "CAPTAIN_SCENE_RECEIPT"} <= set(scene.EPISODE_VARIABLES)
    assert scene_inputs(config) == ("benchmark", [], ["agentview", "robot0_eye_in_hand"])
    # the scene server's depth is not honoured behind the worker; the stack's own calibration has no force to measure
    config["cameras"]["agentview"]["depth"] = True
    with pytest.raises(ValueError, match="carries no depth"):
        scene_inputs(config)
    config["cameras"]["agentview"]["depth"] = "mono"
    config["control"]["force_calibration_file"] = "/nowhere/force.json"
    with pytest.raises(ValueError, match="a sensor that is not there"):
        force_calibration(config, True, "benchmark")
    del config["control"]["force_calibration_file"]
    assert force_calibration(config, True, "benchmark") == (None, False)     # the flag is moot there: nothing moves at reset


def test_the_env_server_of_robotagentbench_runs_in_its_own_interpreter(tmp_path: Path, monkeypatch) -> None:
    """The driver starts the environment server with one fixed interpreter, the LIBERO venv's, and imports the suite's
    builder in that process. RobotAgentBench's stack needs the transfer interpreter there (MuJoCo 3, Python 3.11), so its
    runner names it in CAPTAIN_SERVER_PYTHON. Unset, and for LIBERO's and CaP-Gym's suites, nothing changes."""
    from captain_harness.server import episode_launch

    monkeypatch.delenv(episode_launch.SERVER_PYTHON_ENV, raising=False)
    (tmp_path / "out").mkdir()
    commands: list[list[str]] = []

    class Recorder:  # the server is not started; only its command is read
        def __init__(self, command, **kwargs):
            commands.append([str(part) for part in command])
            kwargs["stdout"].close()

    monkeypatch.setattr(episode_launch.subprocess, "Popen", Recorder)

    def interpreter(suite: str) -> Path:
        episode_launch.start_server(tmp_path / "repo", tmp_path / "out", suite=suite, task_id=0, seed=0,
                                    images_dir=tmp_path / "images", max_actions=1, max_tool_calls=1, wall_time_s=1.0, mujoco_gl="egl")
        return Path(commands[-1][0])

    libero = tmp_path / "repo" / ".venv-libero" / "bin" / "python"
    assert interpreter("robotagentbench_capx") == libero and interpreter("libero_spatial") == libero   # as before
    monkeypatch.setenv(episode_launch.SERVER_PYTHON_ENV, "/envs/transfer/bin/python")
    assert interpreter("robotagentbench_capx") == Path("/envs/transfer/bin/python")
    assert interpreter("libero_spatial") == libero and interpreter("capgym_lift") == libero
    script = (TRANSFER / "run_episode.sh").read_text(encoding="utf-8")
    case = script.split("  robotagentbench)", 1)[1].split("\n  *)", 1)[0]
    assert 'export CAPTAIN_SERVER_PYTHON="$PY"' in case
    assert script.count("CAPTAIN_SERVER_PYTHON=") == 1     # this backend's case alone: the other backends start as they did


def test_robotagentbench_list_follows_the_benchmarks_routing(tmp_path: Path) -> None:
    """With ROBOTAGENTBENCH_ROOT set: the shipped list is what gen_tasks.py reads off that checkout, and what it reads as
    text is what the benchmark's own routing holds. Run the generator under -I with the checkout as an argument."""
    root = os.environ.get("ROBOTAGENTBENCH_ROOT")
    if not root:
        pytest.skip("set ROBOTAGENTBENCH_ROOT to a RobotAgentBench checkout")
    gen = TRANSFER / "robotagentbench" / "gen_tasks.py"
    out = subprocess.run([sys.executable, "-I", str(gen), root], capture_output=True, text=True, check=True)
    assert out.stdout == (TRANSFER / "robotagentbench" / "standalone_23.jsonl").read_text()
    assert "34 standalone tasks: 23" in out.stderr
    sys.path.append(str(Path(root) / "src"))
    try:
        from robotagentbench.simulation.cloth_binding import TASK_NAMES as CLOTH_TASKS
        from robotagentbench.simulation.original_backend import ATOMIC_COFFEE_TASKS, RECOVERY_TASKS
    finally:
        sys.path.remove(str(Path(root) / "src"))
    module = _load("rab_gen_tasks", gen)
    source = Path(root) / "src" / "robotagentbench"
    backend, cloth = source / "simulation" / "original_backend.py", source / "simulation" / "cloth_binding.py"
    assert set(module.assigned_strings(backend, "RECOVERY_TASKS")) == set(RECOVERY_TASKS)
    assert set(module.assigned_strings(backend, "ATOMIC_COFFEE_TASKS")) == set(ATOMIC_COFFEE_TASKS)
    assert set(module.assigned_strings(cloth, "TASK_NAMES")) == set(CLOTH_TASKS)
    served, own = module.split(source / "tasks" / "catalogs.json", backend, cloth)
    assert len(own) == 11 and not set(served) & (RECOVERY_TASKS | ATOMIC_COFFEE_TASKS | CLOTH_TASKS)
    catalog = json.loads((source / "tasks" / "catalogs.json").read_text())["catalogs"]["standalone"]
    assert sorted(served + own) == sorted(catalog)


def test_robotagentbench_jobs_and_summary(tmp_path: Path) -> None:
    jobs = _load("run_jobs", TRANSFER / "run_jobs.py")
    listed = jobs.load_tasks("robotagentbench", TRANSFER / "robotagentbench" / "standalone_23.jsonl")
    assert [name for name, _ in listed] == sorted(name for name, _ in listed) and len(listed) == 23   # by task
    assert jobs.task_name("robotagentbench", {"rab_task_name": "prepare_coffee"}) == "prepare_coffee"
    run = tmp_path / "run"
    (run / "_tasks").mkdir(parents=True)
    # episode: task, the benchmark's flag, how the episode ended, whether the flag was read at all
    episodes = {"prepare_coffee_e01": ("prepare_coffee", True, "agent", True),
                "prepare_coffee_e02": ("prepare_coffee", True, "request_cap", True),      # done, never declared
                "bake_bread_e01": ("bake_bread", False, "agent", True),                   # declared, not done
                "bake_bread_e02": ("bake_bread", None, "request_cap", False),             # the flag was never read
                "bake_bread_e03": ("bake_bread", False, "infrastructure_error", True)}
    for name, (task, host, source, read) in episodes.items():
        (run / name).mkdir()
        (run / "_tasks" / f"{name}.json").write_text(json.dumps({"name": name, "rab_task_name": task}))
        finished = source == "agent"                   # as scripts/react_episode.py writes the row
        (run / name / "episode_result.json").write_text(json.dumps({
            "termination_reason": source, "host_final_success": host, "host_success_ever": host,
            "agent_finished": finished, "false_finish": bool(finished and host is False),
            "finalize_error": None if read else "RuntimeError: x"}))
    scorer = _load("summarize", TRANSFER / "summarize.py")

    def room(name, task, at_finish, at_close, source):
        """An episode of a room the benchmark ends: the builder's host-side copy of the benchmark's private result."""
        (run / name).mkdir()
        (run / "_tasks" / f"{name}.json").write_text(json.dumps({"name": name, "rab_task_name": task}))
        (run / name / "robotagentbench").mkdir()
        (run / name / "robotagentbench" / "benchmark_result.json").write_text(json.dumps({
            "at_finish": {"episode_id": name, "result": at_finish}, "at_close": {"episode_id": name, "result": at_close}}))
        finished = source == "agent"
        (run / name / "episode_result.json").write_text(json.dumps({
            "termination_reason": source, "host_final_success": False, "host_success_ever": False, "agent_finished": finished,
            "false_finish": finished, "finalize_error": None}))

    def settled(status, valid, outcome=None, running=None, **extra):
        return dict({"status": status, "evaluation_valid": valid, "episode_id": "x", "step": 41, "termination_reason":
                     "no_score_increase_timeout" if valid else None, "native_outcome": outcome, "last_native_frame":
                     {"outcome": {"total_score": running}}, "error": None}, **extra)

    ended = settled("finished", True, {"total_score": 3.0, "elapsed_s": 125.0, "no_progress_s": 120.0})
    room("dinner_e01", "dinner", ended, ended, "agent")                           # the benchmark ended the room: valid
    room("dinner_e02", "dinner", settled("running", False, running=1.0), settled("incomplete", False, running=1.0), "agent")
    room("dinner_e03", "dinner", settled("running", False, running=0.0), settled("incomplete", False, running=0.0), "wall_time")
    room("dinner_e04", "dinner", None, None, "agent")                              # the result was never read
    (run / "dinner_e04" / "robotagentbench" / "episode.json").write_text(json.dumps(
        {"episode": {"benchmark_ends_it": True, "scored_by": "points"}}))        # what the scene said at init
    (run / "dinner_e04" / "episode_result.json").write_text(json.dumps(
        {"termination_reason": "agent", "host_final_success": False, "agent_finished": True, "finalize_error": "RuntimeError: x"}))
    long = settled("finished", True, {"total_score": 2.0, "elapsed_s": 300.0}, success=True)   # a long task settles a flag too
    room("long_task_16_e01", "long_task_16", long, long, "agent")
    room("long_task_16_e02", "long_task_16", settled("running", False, success=None), settled("error", False), "request_cap")
    summary = scorer.robotagentbench_report(run)
    assert summary["prepare_coffee"] == {"n": 2, "host": 100.0, "host_ci95": scorer.wilson(2, 2), "strict": 50.0,
                                         "ever": 100.0, "finish_called": 1, "false_finish": 0,
                                         "terminated": ["agent", "request_cap"]}
    assert summary["bake_bread"] == {"n": 1, "host": 0.0, "host_ci95": scorer.wilson(0, 1), "strict": 0.0, "ever": 0.0,
                                     "finish_called": 1, "false_finish": 1, "terminated": ["agent"]}
    assert summary["task_mean_host"] == 50.0
    assert summary["dinner"] == {"n": 3, "kind": "room", "valid": 1, "invalid": {"incomplete": 2}, "score": 3.0,
                                 "score_all_invalid_as_zero": 1.0, "unsettled_running_score": 0.5, "success_over_valid": None,
                                 "elapsed_s": 125.0, "finish_called": 2, "terminated": ["agent", "wall_time"],
                                 "benchmark_termination": ["no_score_increase_timeout"]}
    assert summary["long_task_16"] == {"n": 2, "kind": "room", "valid": 1, "invalid": {"error": 1}, "score": 2.0,
                                       "score_all_invalid_as_zero": 1.0, "unsettled_running_score": None,
                                       "success_over_valid": 100.0, "elapsed_s": 300.0, "finish_called": 1,
                                       "terminated": ["agent", "request_cap"], "benchmark_termination": ["no_score_increase_timeout"]}
    assert summary["room_task_mean_score"] == 2.5                                   # over the room tasks, valid attempts
    assert summary["_counts"] == {"tasks": 2, "episodes": 3, "success_flag_unreadable": 1, "rooms": 2, "room_episodes": 5,
                                  "room_valid": 2, "benchmark_result_unreadable": 1}
    episode = jobs.task_name("robotagentbench", {"name": "dinner_e03", "rab_task_name": "dinner", "rab_episode": 3})
    assert episode == "dinner_e03"
    assert jobs.task_name("robotagentbench", {"rab_task_name": "dinner", "rab_episode": 3}) == "dinner_e03"   # no name given
    assert jobs.group_of("robotagentbench", {"rab_task_name": "dinner", "rab_episode": 3}) == "dinner"


def _release_world(tmp_path: Path) -> tuple[Path, Path]:
    """A release of saved initial states of the benchmark's shape (its `robotagentbench.compact_initial_states.v1`), one
    instance per owner its restore knows: each instance's `state` the entry its index has for the saved file, as the
    benchmark's own reader takes it (`saved_instance_release.restore._member`)."""
    states = tmp_path / "SavedConfigurations" / "states"
    states.mkdir(parents=True)
    recipe = {"layout": {"id": 1}, "plan": {}}

    def state(task, episode, launch, *, policy=None, row=None):
        path = states / f"{task}_{episode}.json"
        value = {"schema": "robotagentbench.compact_initial_state.v1", "task_id": task, "episode": episode,
                 "actual_seed": 100 + episode, "launch_options": launch, "task_parameters": {"task_name": launch["task_name"]},
                 "scene_recipe": dict(recipe, task_scene_policy={"task_name": policy} if policy else {})}
        path.write_text(json.dumps(value))
        member = {"path": f"states/{task}_{episode}.json", "bytes": path.stat().st_size, "sha256": _sha(path)}
        return dict({"task_id": task, "episode": episode, "actual_seed": 100 + episode, "state": member}, **(row or {}))

    short = {"schema": "openend.short_task.launch.v1", "task_name": "prepare_coffee"}
    room = {"schema": "openend.coding_room.launch.v1", "task_name": "openend"}     # every OpenEnd scenario launches as 'openend'
    instances = [state("dinner", 2, room), state("dinner", 1, room), state("outing", 30, room),
                 state("task_discovery", 1, dict(room, task_name="task_discovery")),
                 state("long_task_22", 3, dict(room, task_name="long_task_22")),
                 state("prepare_coffee", 1, short),
                 state("select_drink", 1, dict(short, task_name="select_drink")),
                 state("microwave_heat_take", 4, dict(short, task_name="microwave_heat_take"), policy="microwave_heat_take"),
                 state("stock_wooden_tray_interference", 1, dict(short, task_name="stock_wooden_tray_interference"),
                       policy="stock_wooden_tray_interference"),
                 state("failure_recovery_coffee_bag", 1, short, row={"source_profile": "failure_recovery"}),
                 state("spread_tablecloth", 1, short, row={"kind": "cloth"}),
                 state("some_policy_task", 1, dict(short, task_name="some_policy_task"), policy="a_policy_of_its_own")]
    release = tmp_path / "SavedConfigurations" / "release.json"
    release.write_text(json.dumps({"schema": "robotagentbench.compact_initial_states.v1", "instances": instances}))
    return release, states


def test_robotagentbench_release_list(tmp_path: Path) -> None:
    """`gen_tasks.py --release` reads the benchmark's release as text: one row per saved instance the generic native
    execution serves, with the selection.json the launcher's restore writes for it; the other owners are counted apart."""
    gen = _load("rab_gen_tasks_release", TRANSFER / "robotagentbench" / "gen_tasks.py")
    release, states = _release_world(tmp_path)
    out = subprocess.run([sys.executable, "-I", str(TRANSFER / "robotagentbench" / "gen_tasks.py"), "--release", str(release)],
                         capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in out.stdout.splitlines()]
    digest = gen.hashlib.sha256(release.read_bytes()).hexdigest()
    assert [(r["name"], r["rab_owner"]) for r in rows] == [
        ("dinner_e01", "room"), ("dinner_e02", "room"), ("long_task_22_e03", "long"), ("microwave_heat_take_e04", "task"),
        ("outing_e30", "room"), ("prepare_coffee_e01", "ordinary"), ("select_drink_e01", "context"),
        ("stock_wooden_tray_interference_e01", "task"), ("task_discovery_e01", "room")]
    assert rows[0] == {"name": "dinner_e01", "rab_task_name": "dinner", "rab_episode": 1, "rab_owner": "room",
                       "rab_actual_seed": 101, "rab_release_sha256": digest,
                       "rab_launch": "${ROBOTAGENTBENCH_LAUNCH_DIR}/dinner_e01/selection.json"}
    assert "9 saved instances through the generic native execution (1 context, 1 long, 1 ordinary, 4 room, 2 task); not served: 1 on the cloth owner; 1 on the composition owner; 1 on the specialized owner" in out.stderr
    assert gen.release_rows(release)[1] == {"cloth": ["spread_tablecloth_e01"], "composition": ["some_policy_task_e01"],
                                            "specialized": ["failure_recovery_coffee_bag_e01"]}
    bank = json.loads(release.read_text())
    bank["instances"][0]["state"]["path"] = "../escape.json"                # a state outside the release is no member
    (tmp_path / "elsewhere.json").write_text(json.dumps(bank))
    with pytest.raises(SystemExit, match="member of the release"):
        gen.release_rows(tmp_path / "elsewhere.json")
    bank["instances"][0]["state"] = "states/dinner_1.json"                  # not the entry the benchmark's reader takes
    (tmp_path / "bare.json").write_text(json.dumps(bank))
    with pytest.raises(SystemExit, match="member of the release"):
        gen.release_rows(tmp_path / "bare.json")
    assert gen.state_member({"path": "states/dinner_1.json", "bytes": 1, "sha256": "0" * 64}) == "states/dinner_1.json"
    for elsewhere in ("/etc/passwd", "states/../../etc/passwd", "states\\dinner_1.json", "states//dinner_1.json", None, 7):
        assert gen.state_member({"path": elsewhere} if elsewhere is not None else elsewhere) is None


def test_robotagentbench_release_list_by_launch_file(tmp_path: Path, monkeypatch) -> None:
    """`--launch-of-selection`: the same rows by the launch file each restored selection names, for a scene server started
    directly (it takes a launch; the container launcher takes the selection). A selection not restored yet, or restored
    into another runtime, leaves its row out and is named."""
    gen = _load("rab_gen_tasks_launch", TRANSFER / "robotagentbench" / "gen_tasks.py")
    release, _ = _release_world(tmp_path)
    launches, runtime = tmp_path / "launches", tmp_path / "Runtime"

    def restored(name: str, launch: str, *, of=runtime) -> None:
        (launches / name).mkdir(parents=True)
        (launches / name / "selection.json").write_text(json.dumps({
            "schema": "robotagentbench.restored_compact_initial_state.v1", "runtime": str(of), "launch": launch}))

    restored("dinner_e01", "/rt/short_tasks/agent_probe_v1/runs/dinner_e01/launch.json")
    restored("prepare_coffee_e01", "/rt/short_tasks/agent_probe_v1/runs/prepare_coffee_e01/launch.json")
    restored("stock_wooden_tray_interference_e01", "/elsewhere/launch.json", of=launches / "x-relocation-runtime")
    monkeypatch.setenv("ROBOTAGENTBENCH_LAUNCH_DIR", str(launches))
    monkeypatch.setenv("ROBOTAGENTBENCH_RUNTIME", str(runtime))
    out = subprocess.run([sys.executable, "-I", str(TRANSFER / "robotagentbench" / "gen_tasks.py"), "--release", str(release),
                          "--launch-of-selection"], capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in out.stdout.splitlines()]
    assert [(r["name"], r["rab_launch"]) for r in rows] == [
        ("dinner_e01", "/rt/short_tasks/agent_probe_v1/runs/dinner_e01/launch.json"),
        ("prepare_coffee_e01", "/rt/short_tasks/agent_probe_v1/runs/prepare_coffee_e01/launch.json")]
    assert rows[0]["rab_episode"] == 1 and rows[0]["rab_owner"] == "room" and len(rows[0]["rab_release_sha256"]) == 64
    assert "no launch file for 7: dinner_e02 (not restored), long_task_22_e03 (not restored), microwave_heat_take_e04 (not restored), " \
        "outing_e30 (not restored), select_drink_e01 (not restored), stock_wooden_tray_interference_e01 (restored into another " \
        "runtime), task_discovery_e01 (not restored)" in out.stderr
    monkeypatch.delenv("ROBOTAGENTBENCH_RUNTIME")
    with pytest.raises(SystemExit, match="ROBOTAGENTBENCH_RUNTIME"):
        gen.launch_of_selections([{"name": "dinner_e01"}])


@pytest.mark.skipif(not os.environ.get("ROBOTAGENTBENCH_ROOT"), reason="set ROBOTAGENTBENCH_ROOT to a RobotAgentBench checkout")
def test_robotagentbench_release_list_follows_the_benchmarks_own_routing(tmp_path: Path) -> None:
    """With ROBOTAGENTBENCH_ROOT: the generator's classification of a saved instance is the benchmark's own
    (`saved_instance_release.restore._owner`), owner by owner; its refusals are the benchmark's, and so is the member of
    the release it reads each saved state from (`_member`)."""
    root = os.environ["ROBOTAGENTBENCH_ROOT"]
    release, states = _release_world(tmp_path)
    gen = _load("rab_gen_tasks_owner", TRANSFER / "robotagentbench" / "gen_tasks.py")
    sys.path.append(str(Path(root) / "src"))
    try:
        from robotagentbench.simulation.saved_instance_release.restore import _member, _owner
    finally:
        sys.path.remove(str(Path(root) / "src"))
    source = Path("/opt/rab/original/src/robotagentbench")
    for row in json.loads(release.read_text())["instances"]:
        member = gen.state_member(row["state"])
        assert member == row["state"]["path"] and _member(release.parent, row["state"]) == states / Path(member).name
        state = json.loads((release.parent / member).read_text())
        state.setdefault("source_profile", row.get("source_profile"))      # as the benchmark's `describe` completes it
        state.setdefault("kind", row.get("kind"))
        mine = gen.instance_owner(row, state)
        if mine == "composition":
            with pytest.raises(ValueError, match="task-specific saved composition owner"):
                _owner(source, state)
            continue
        assert _owner(source, state)[2] == mine
    entry = dict(json.loads(release.read_text())["instances"][0]["state"], path="../escape.json")
    with pytest.raises(ValueError, match="Canonical relative saved-state member required"):
        _member(release.parent, entry)
    with pytest.raises(ValueError, match="differs from its release index"):      # the check the generator leaves to its restore
        _member(release.parent, dict(entry, path="states/dinner_1.json", sha256="0" * 64))
    bare = {"launch_options": {"schema": "openend.short_task.launch.v1"}}          # no original saved scene recipe
    with pytest.raises(ValueError, match="saved scene recipe"):
        _owner(source, dict(bare, source_profile=None, kind=None))
    with pytest.raises(SystemExit, match="saved scene recipe"):                    # the generator refuses as it does
        gen.instance_owner({"task_id": "x", "episode": 1}, bare)


def _deployment_world(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """A Runtime of the benchmark's shape and one restored selection of an OpenEnd instance, as its restore writes them."""
    original = Path("/opt/rab/original")
    base = tmp_path / "runtime"
    source = base / "src" / "robotagentbench"
    (base / "runtime.json").parent.mkdir(parents=True)
    (base / "runtime.json").write_text(json.dumps({
        "schema": "robotagentbench.local_installation.v1", "profile": "room", "runtime": str(original),
        "source_root": str(original / "src" / "robotagentbench")}))
    work = source / "short_tasks/agent_probe_v1/cap_v1/native_tools/openend_control_adapter_v1/generated_rooms/compact_dinner_01_abc"
    work.mkdir(parents=True)
    launch = work / "launch.json"
    launch.write_text(json.dumps({"schema": "openend.coding_room.launch.v1", "task_name": "openend"}))
    (work / "public_input.json").write_text(json.dumps({"instruction": "Prepare dinner.", "context": "Household memory."}))
    binding = work / "public_input_binding.json"
    binding.write_text(json.dumps({"schema": "robotagentbench.public_input_binding.v1", "source": str(work / "public_input.json"),
                                   "sha256": _sha(work / "public_input.json"), "launch_sha256": _sha(launch)}))
    selection = tmp_path / "restored" / "dinner_e01" / "selection.json"
    selection.parent.mkdir(parents=True)
    selection.write_text(json.dumps({
        "schema": "robotagentbench.restored_compact_initial_state.v1", "task_id": "dinner", "episode": 1, "actual_seed": 7,
        "runtime": str(base), "source_root": str(source), "launch": str(launch), "launch_sha256": _sha(launch),
        "public_input_binding": str(binding), "readonly_resource_aliases": []}))
    return base, source, launch, selection


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_launcher_restores_a_list_and_names_a_run(tmp_path: Path) -> None:
    """restore_all walks a release list once: an instance already restored is left alone, a prepared launch of the
    standalone list has nothing to restore, a refusal is reported and the others are still restored."""
    launcher = _load("rab_scene_launch", ROOT / "scripts" / "rab_scene_launch.py")
    tasks = tmp_path / "release.jsonl"
    tasks.write_text("".join(json.dumps(row) + "\n" for row in (
        {"name": "dinner_e01", "rab_task_name": "dinner", "rab_episode": 1},
        {"name": "dinner_e02", "rab_task_name": "dinner", "rab_episode": 2},
        {"name": "spread_tablecloth_e01", "rab_task_name": "spread_tablecloth", "rab_episode": 1},
        {"name": "outing_e03", "rab_task_name": "outing", "rab_episode": 3},
        {"name": "prepare_coffee", "rab_task_name": "prepare_coffee"})))
    (tmp_path / "restored" / "dinner_e03").mkdir(parents=True)
    (tmp_path / "restored" / "dinner_e03" / "selection.json").write_text("{}")
    calls = []

    def restore(args):
        calls.append(args)
        if args.task == "spread_tablecloth":
            raise ValueError("Use the dedicated cloth/specialized owner, not this room example")
        args.output.mkdir(parents=True)
        (args.output / "selection.json").write_text("{}")

    result = launcher.restore_all(tasks, runtime=tmp_path / "rt", release=tmp_path / "release.json",
                                  output_root=tmp_path / "restored", image="robotagentbench:native",
                                  docker_host="unix:///var/run/docker.sock", restore=restore)
    assert result["restored"] == ["dinner_e01", "dinner_e02", "outing_e03"] and result["skipped"] == ["prepare_coffee"]
    assert result["already_restored"] == [] and result["failed"] == [{"name": "spread_tablecloth_e01", "error":
                                                                      "ValueError: Use the dedicated cloth/specialized owner, not this room example"}]
    assert [(c.task, c.episode, c.output) for c in calls][:2] == [("dinner", 1, tmp_path / "restored" / "dinner_e01"),
                                                                    ("dinner", 2, tmp_path / "restored" / "dinner_e02")]
    assert calls[0].image == "robotagentbench:native" and calls[0].docker_host == "unix:///var/run/docker.sock"
    assert launcher.restore_all(tasks, runtime=tmp_path / "rt", release=tmp_path / "release.json",
                                output_root=tmp_path / "restored", image="i", docker_host="u", restore=restore)["restored"] == []
    name = launcher.default_name({"task_id": "dinner", "episode": 1}, now=launcher.datetime(2026, 12, 4, 10, 15, 0, tzinfo=launcher.timezone.utc))
    assert re.fullmatch(r"capx_dinner_e01_20261204T101500_[0-9a-f]{4}", name)
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,80}", launcher.default_name({"task_id": "a/b c" * 30, "episode": 30}))   # the benchmark's rule


def _docker_double(monkeypatch, docker_workflow, deployment, namespace, base: Path, image: str, host: str, name: str):
    """Docker, doubled: the image's id, the per-run caches its CPU-only container prepares on the host. Returns what
    the launcher's `run` does (the preparation's effect), for `serve_command`."""
    caches = base / "native_deployments" / name
    expected_prepare = namespace.command(base, image, "prepare-native", name=name)  # as the benchmark prepares, before anything is
    monkeypatch.setattr(docker_workflow, "image_id", lambda asked, where: image)
    monkeypatch.setattr(deployment, "validate", lambda runtime, episode, *, image, sdk_site: {
        "record": {}, "root": caches, "metadata": caches / "deployment.json", "sha256": "f" * 64,
        "icd": caches / "graphics" / "nvidia_original_icd.json",
        "mounts": ((caches / "cache/kit", "/kit"), (caches / "cache/mdl_search", "/mdl"))})
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    prepared: list[list[str]] = []

    def prepare(argv, **_):                       # the CPU-only container's effect on the host: the per-run caches
        prepared.append(argv)
        for directory in ("cache/kit", "cache/mdl_search", "graphics"):
            (caches / directory).mkdir(parents=True)
        (caches / "graphics" / "nvidia_original_icd.json").write_text("{}")

    return expected_prepare, prepared, prepare


def _split_command(command: list, image: str, cut_at: int) -> tuple[list, set, list]:
    """(the benchmark's container prefix, its mounts, what follows the image), without the random container name."""
    cut = command.index(image)
    assert cut > cut_at
    head, mounts, k = [], [], 0
    while k < cut:
        if command[k] == "--mount":
            mounts.append(command[k + 1])
            k += 2
        elif command[k] == "--name":
            k += 2
        else:
            head.append(command[k])
            k += 1
    return head, set(mounts), command[cut:]


@pytest.mark.skipif(not os.environ.get("ROBOTAGENTBENCH_ROOT"), reason="set ROBOTAGENTBENCH_ROOT to a RobotAgentBench checkout")
def test_the_launcher_builds_the_benchmarks_own_container_command(tmp_path: Path, monkeypatch) -> None:
    """With ROBOTAGENTBENCH_ROOT: the command the launcher assembles is the benchmark's own worker command (its
    `worker_command`, for the same selection) up to the image, with two read-only mounts more, and it ends in the
    harness's scene server with the arguments the benchmark's own worker gets. Docker itself is doubled: the image id
    and the per-run caches."""
    root = os.environ["ROBOTAGENTBENCH_ROOT"]
    sys.path.append(str(Path(root) / "src"))
    try:
        from robotagentbench import namespace
        from robotagentbench.model_examples import docker_workflow
        from robotagentbench.simulation import native_deployment as deployment
    finally:
        sys.path.remove(str(Path(root) / "src"))
    launcher = _load("rab_scene_launch_real", ROOT / "scripts" / "rab_scene_launch.py")
    base, source, launch, selection = _deployment_world(tmp_path)
    assert launcher.describe(selection) == {
        "selection": str(selection), "task_id": "dinner", "episode": 1, "actual_seed": 7, "runtime": str(base),
        "source_root": str(source), "launch": str(launch), "launch_schema": "openend.coding_room.launch.v1",
        "launch_task_name": "openend", "public_input": True,
        "output_root": str(source / "short_tasks/agent_probe_v1/cap_v1/native_tools/openend_control_adapter_v1/model_runs"),
        "container_started": False, "native_started": False}

    image, host = "sha256:" + "a" * 64, "unix:///var/run/docker.sock"
    name, gpu = "capx_dinner_e01_20261204T101500_ab12", 0
    expected_prepare, prepared, prepare = _docker_double(monkeypatch, docker_workflow, deployment, namespace, base, image, host, name)
    locks, robot_dir = tmp_path / "locks", tmp_path / "robot"
    locks.mkdir()
    robot_dir.mkdir()

    def serve(run_identity=name):
        return launcher.serve_command(selection, name=run_identity, gpu=gpu, lock_root=locks, harness=ROOT,
                                      robot_dir=robot_dir, image="robotagentbench:native", docker_host=host, run=prepare)

    cmd = serve()
    without_name = lambda command: [x for i, x in enumerate(command) if i == 0 or command[i - 1] != "--name"]
    assert len(prepared) == 1 and prepared[0][:3] == ["docker", "--host", host]     # its Docker socket
    assert without_name(prepared[0][3:]) == without_name(expected_prepare[1:])      # the benchmark's own preparation
    assert "--gpus" not in prepared[0] and prepared[0][prepared[0].index("--runtime") + 1] == "runc"   # CPU-only
    assert prepared[0][prepared[0].index(image) + 1:][:5] == [
        "/usr/local/bin/python3.11", "-B", "-m", "robotagentbench.simulation.native_deployment", "prepare"]

    # what the benchmark starts for its own agents on the same selection, from the same helpers
    config = tmp_path / "config"
    config.mkdir()
    run_json = config / "run.json"
    theirs = docker_workflow.worker_command(run_json, {"worker": {
        "agent": "internvla", "runtime": str(base), "image": image, "name": name, "gpu": gpu, "lock_root": str(locks),
        "docker_host": host, "selection": str(selection)}})

    mine_head, mine_mounts, mine_tail = _split_command(cmd, image, 0)
    their_head, their_mounts, their_tail = _split_command(theirs, image, 0)
    assert mine_head == their_head and head_is_theirs(their_head)
    assert mine_mounts - their_mounts == {f"type=bind,src={ROOT},dst={ROOT},readonly",
                                          f"type=bind,src={robot_dir},dst={robot_dir},readonly"}
    assert their_mounts - mine_mounts == {f"type=bind,src={config},dst={config},readonly",       # its run configuration and
                                          f"type=bind,src={selection.parent},dst={selection.parent},readonly"}   # its selection: `enter` reads them; the scene server gets their paths
    owner = source / "short_tasks/agent_probe_v1/cap_v1/native_tools/openend_control_adapter_v1/model_runs"
    assert mine_tail == [image, "/usr/local/bin/python3.11", "-B", "-u", str(ROOT / launcher.SCENE_SERVER),
                         "--runtime", str(base), "--sdk-site", "/opt/robotagentbench/native", "--launch", str(launch),
                         "--output", str(owner / name), "--lock-root", "/locks", "--gpu", "0", "--input-root", str(source),
                         "--robot-dir", str(robot_dir), "--wrist-force", "joint_force", "--transport", "stdio",
                         "--deployment", name, "--image-id", image, "--execute",
                         "--public-input-binding", str(launch.parent / "public_input_binding.json")]
    assert their_tail == [image, "/usr/local/bin/python3.11", "-B", "-u", "-m", "robotagentbench.model_examples.docker_workflow",
                          "enter", str(run_json)]
    (owner / name).mkdir(parents=True)                                  # the run identity was consumed
    with pytest.raises(ValueError, match="already consumed"):
        serve()
    (owner / name).rmdir()                                              # a run that never started frees its identity:
    again = serve()                                                     # the prepared caches are reused, not prepared twice
    assert len(prepared) == 1 and again[again.index("--deployment") + 1] == name


@pytest.mark.skipif(not os.environ.get("ROBOTAGENTBENCH_ROOT"), reason="set ROBOTAGENTBENCH_ROOT to a RobotAgentBench checkout")
def test_the_launcher_starts_the_benchmarks_own_worker_unmodified(tmp_path: Path, monkeypatch) -> None:
    """With ROBOTAGENTBENCH_ROOT: `--lines benchmark` is the benchmark's own worker command up to the image, with no
    mount more (nothing of the harness is in the container), and it ends in the benchmark's own native worker with the
    arguments its `enter` gives it. The harness is an outside client then, as the benchmark's own Codex agent is. And
    the launcher states the run in a receipt, because the lines carry neither its identity nor its output directory."""
    root = os.environ["ROBOTAGENTBENCH_ROOT"]
    sys.path.append(str(Path(root) / "src"))
    try:
        from robotagentbench import namespace
        from robotagentbench.model_examples import docker_workflow
        from robotagentbench.simulation import native_deployment as deployment
    finally:
        sys.path.remove(str(Path(root) / "src"))
    launcher = _load("rab_scene_launch_real", ROOT / "scripts" / "rab_scene_launch.py")
    base, source, launch, selection = _deployment_world(tmp_path)
    image, host = "sha256:" + "b" * 64, "unix:///var/run/docker.sock"
    name, gpu = "capx_dinner_e01_20261204T101500_cd34", 0
    expected_prepare, prepared, prepare = _docker_double(monkeypatch, docker_workflow, deployment, namespace, base, image, host, name)
    locks = tmp_path / "locks"
    locks.mkdir()
    config = tmp_path / "config"
    config.mkdir()
    run_json = config / "run.json"
    cmd = launcher.serve_command(selection, name=name, gpu=gpu, lock_root=locks, image="robotagentbench:native", docker_host=host,
                                 lines="benchmark", run=prepare)          # prepares the per-run caches on the host, first
    theirs = docker_workflow.worker_command(run_json, {"worker": {    # what the benchmark starts for its own agents, from the same helpers
        "agent": "internvla", "runtime": str(base), "image": image, "name": name, "gpu": gpu, "lock_root": str(locks),
        "docker_host": host, "selection": str(selection)}})
    mine_head, mine_mounts, mine_tail = _split_command(cmd, image, 0)
    their_head, their_mounts, their_tail = _split_command(theirs, image, 0)
    assert mine_head == their_head and head_is_theirs(their_head)
    assert not (mine_mounts - their_mounts)                    # nothing of the harness: no checkout, no robot model
    assert their_mounts - mine_mounts == {f"type=bind,src={config},dst={config},readonly",       # its run configuration and
                                          f"type=bind,src={selection.parent},dst={selection.parent},readonly"}   # its selection: `enter` reads them, the worker does not
    owner = source / "short_tasks/agent_probe_v1/cap_v1/native_tools/openend_control_adapter_v1/model_runs"
    python = "/usr/local/bin/python3.11"
    assert mine_tail == [image, python, "-B", "-u", "-m", "robotagentbench.model_examples.native_worker",
                         "--runtime", str(base), "--sdk-site", "/opt/robotagentbench/native", "--launch", str(launch),
                         "--output", str(owner / name / "native"),       # where the benchmark's own `enter` puts its worker's output
                         "--lock-root", "/locks", "--gpu", "0", "--input-root", str(source), "--execute",
                         "--public-input-binding", str(launch.parent / "public_input_binding.json")]
    assert mine_tail[1:5] == their_tail[1:5] and launcher.NATIVE_WORKER == "robotagentbench.model_examples.native_worker"
    assert len(prepared) == 1 and prepared[0][1:3] == ["--host", host]       # the same per-run caches either way
    with pytest.raises(ValueError, match="needs --harness and --robot-dir"):
        launcher.serve_command(selection, name=name, gpu=gpu, lock_root=locks, image="robotagentbench:native", docker_host=host,
                               lines="harness", run=prepare)
    with pytest.raises(ValueError, match="lines is one of"):
        launcher.serve_command(selection, name=name, gpu=gpu, lock_root=locks, image="robotagentbench:native", docker_host=host,
                               lines="socket", harness=ROOT, robot_dir=locks, run=prepare)

    # the receipt, as main writes it before the container starts (the identity's directory is the output's parent on
    # these lines): the run's identity and where the benchmark's output goes
    output = Path(cmd[cmd.index("--output") + 1])
    receipt = tmp_path / "episode" / "robotagentbench" / "scene_receipt.json"
    launcher.write_receipt(receipt, cmd, selection=selection, lines="benchmark", output=output, run=output.parent,
                           image="robotagentbench:native")
    stated = json.loads(receipt.read_text())
    assert (stated["schema"], stated["lines"], stated["output"], stated["run"], stated["selection"], stated["image"]) == (
        "captain-rab-scene-receipt/v1", "benchmark", str(owner / name / "native"), str(owner / name), str(selection),
        "robotagentbench:native")
    assert stated["container_name"] == cmd[cmd.index("--name") + 1] and stated["command"] == cmd
    launcher.write_receipt(None, cmd, selection=selection, lines="benchmark", output=output, run=output.parent, image="i")
    assert (tmp_path / "episode" / "robotagentbench" / "scene_receipt.json") == receipt     # nothing else was written


def test_the_launcher_states_the_run_for_a_harness_scene_server_too(tmp_path: Path) -> None:
    """`--lines harness` keeps the scene server's command: what the launcher adds for the worker is a branch, not a change."""
    launcher = _load("rab_scene_launch_receipt", ROOT / "scripts" / "rab_scene_launch.py")
    cmd = ["docker", "--host", "unix:///var/run/docker.sock", "--name", "rab-example-0123456789abcdef", "--mount", "type=bind,src=/a",
           "sha256:" + "c" * 64, "/usr/local/bin/python3.11", "-B", "-u", "/h/scene_server.py", "--output", "/owner/run", "--execute"]
    receipt = tmp_path / "kept" / "scene_receipt.json"
    launcher.write_receipt(receipt, cmd, selection=Path("/sel/selection.json"), lines="harness", output=Path("/owner/run"),
                           run=Path("/owner/run"), image="robotagentbench:native")
    stated = json.loads(receipt.read_text())
    assert (stated["lines"], stated["output"], stated["run"], stated["container_name"]) == (
        "harness", "/owner/run", "/owner/run", "rab-example-0123456789abcdef")
    assert launcher.LINES == ("harness", "benchmark")


def head_is_theirs(head: list) -> bool:
    """The benchmark's container prefix as its `namespace.command` states it: no network, interactive, read-only, unprivileged."""
    return ("--network" in head and head[head.index("--network") + 1] == "none" and "--interactive" in head
            and "--read-only" in head and "--cap-drop" in head and head[head.index("--cap-drop") + 1] == "ALL"
            and "--runtime" in head and head[head.index("--runtime") + 1] == "nvidia" and "--gpus" in head)


def test_round_robin_order(tmp_path: Path) -> None:
    jobs = _load("run_jobs", TRANSFER / "run_jobs.py")
    lines = [{"name": f"capgym_{t}_0_seed-{s}", "suite": f"capgym_{t}", "seed": s} for t in ("lift", "stack") for s in range(3)]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    order = [name for name, _ in jobs.load_tasks("capbench", path)]
    assert order[:4] == ["capgym_lift_0_seed-0", "capgym_stack_0_seed-0", "capgym_lift_0_seed-1", "capgym_stack_0_seed-1"]


def test_robotwin2_summary_on_synthetic_rows(tmp_path: Path) -> None:
    rows = [{"instance": "click_bell_s100000", "task": "click_bell", "ever": True, "host": True, "strict": True,
             "finished": True, "false_finish": False},
            {"instance": "click_bell_s100001", "task": "click_bell", "ever": True, "host": False, "strict": False,
             "finished": False, "false_finish": False}]
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(rows))
    out = subprocess.run([sys.executable, str(TRANSFER / "summarize.py"), "robotwin2", "--rows", str(path)],
                         capture_output=True, text=True, check=True)
    summary = json.loads(out.stdout)
    assert summary["all"]["n"] == 2 and summary["all"]["ever"] == 100.0 and summary["all"]["host"] == 50.0


@pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="mujoco not installed")
def test_transfer_modules_import() -> None:
    import mujoco

    if not hasattr(mujoco, "MjSpec"):
        pytest.skip("the kinematic twins need MuJoCo >= 3 (requirements-transfer.txt)")
    for module in ("captain_harness.adapters.robotwin2.episode", "captain_harness.adapters.simplerenv.episode",
                   "captain_harness.adapters.robodojo.episode", "captain_harness.adapters.robodojo.dual_arm",
                   "captain_harness.adapters.hardware.episode"):
        __import__(module)
