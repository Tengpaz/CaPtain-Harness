"""CPU-only checks of the transfer-benchmark wiring (no simulator, no GPU, no model)."""
from __future__ import annotations

import importlib.util
import json
import os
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
    assert (scene.LAUNCH_ENV, scene.OUTPUT_ENV, scene.ROBOT_DIR_ENV, scene.PORT_ENV, scene.TOKEN_ENV) == tuple(scene.EPISODE_VARIABLES)
    assert scene.LAUNCH_PLACEHOLDER.search("--launch=$ROBOTAGENTBENCH_LAUNCH") and scene.LAUNCH_PLACEHOLDER.search("${ROBOTAGENTBENCH_LAUNCH}")
    assert not scene.LAUNCH_PLACEHOLDER.search("$ROBOTAGENTBENCH_LAUNCH_DIR/x.json")      # another variable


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
    summary = scorer.robotagentbench_report(run)
    assert summary["prepare_coffee"] == {"n": 2, "host": 100.0, "host_ci95": scorer.wilson(2, 2), "strict": 50.0,
                                         "ever": 100.0, "finish_called": 1, "false_finish": 0,
                                         "terminated": ["agent", "request_cap"]}
    assert summary["bake_bread"] == {"n": 1, "host": 0.0, "host_ci95": scorer.wilson(0, 1), "strict": 0.0, "ever": 0.0,
                                     "finish_called": 1, "false_finish": 1, "terminated": ["agent"]}
    assert summary["task_mean_host"] == 50.0
    assert summary["_counts"] == {"tasks": 2, "episodes": 3, "success_flag_unreadable": 1}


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
