#!/usr/bin/env python
"""First run of the RobotAgentBench scene server on a GPU machine: what to look at before any agent is started.

With the backend config of the robotagentbench_capx suite this launches the scene server on the launch the config
names, or on the one a task JSON names with `--task` (its rab_launch: the same rule as a benchmark episode): under the
benchmark's Isaac Sim Python, or in the benchmark's own container over its stdin and stdout (the container template; on
a CPU the mock scene server, over either transport), and prints, step by step, what the first GPU run has to establish
(docs/harness.md, "The first run on a GPU machine"):

  init      the episode, the benchmark's public task context, the cameras' calibration, the joint limits, both hands
  frames    one frame per camera, written to --out as PNG and NPY: check the intrinsics against a point you know
  hold      five control intervals with everything held: the measured joints should not move
  arm       one arm 2 cm along the base's +x through the driver's IK: where the TCP was asked to go, where it is
  hand      the jaw open and shut, the pads read at both: the benchmark publishes no hand geometry, so these readings
            are the calibration's tcp_offset_local_m, gripper.max_width_m and gripper.fingertip_depth_m, and they show
            the closing axis the twin assumes (the TCP's x)
  base      a short straight move of the mobile base
  result    the benchmark's private result and its own output directory

  --calibrate   on a throwaway episode with a complete config: the stack's per-episode wrist-force calibration, written
            as the static file every later episode loads (control.force_calibration_file), so that a benchmark run
            spends no control step before the agent's first call
  --camera-file write the camera calibration of the other connection (configs/benchmarks/robotagentbench_g1_capx_worker.json:
            the benchmark's own worker, whose lines carry no calibration): each camera's intrinsics and its optical
            frame in its link, for scene.camera_calibration_file. With it the run turns the head and reads the head
            camera again: the pose in the link has to be the same (camera_in_link.max_abs_diff), which it is only if
            the benchmark's public robot model puts the link where the simulator does

    python scripts/rab_scene_smoke.py --config configs/benchmarks/robotagentbench_g1_capx.rendered.json --out runs/rab-smoke
    python scripts/rab_scene_smoke.py --config ... --out runs/rab-smoke --calibrate --force-file runs/rab-smoke/force_calibration.json
    python scripts/rab_scene_smoke.py --config ... --out runs/rab-smoke --camera-file runs/rab-smoke/camera_calibration.json

Nothing is asserted blindly: every step prints what was measured and the script stops at the first refusal with the
scene's own reason. Exit status 0 means every step ran, not that the numbers are right.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from captain_harness.adapters.robotagentbench.contract import MAX_STEPS_PER_CALL, base_profile  # noqa: E402
from captain_harness.adapters.robotagentbench.kinematics import export_robot_model  # noqa: E402


def _plain(value, digits: int = 5):
    """Numbers as plain JSON, arrays as lists rounded to `digits`: a report a person reads."""
    if isinstance(value, dict):
        return {str(key): _plain(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item, digits) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), digits)
    if isinstance(value, (bool, np.bool_)) or value is None:
        return bool(value) if value is not None else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) if np.isfinite(value) else None
    return str(value)


def _show(title: str, value) -> None:
    print(f"--- {title}")
    print(json.dumps(_plain(value), indent=2))


def _grasp_centre(pads: dict) -> list[float]:
    """The jaw-gap centre in the TCP frame: midway between the two pads, at the middle of the approach-axis length
    they share. The stack's `tcp_offset_local_m`: where a grasped object sits, which its grasp tools aim at."""
    centre = (np.asarray(pads["inner"]["centre_tcp_m"], float) + np.asarray(pads["outer"]["centre_tcp_m"], float)) / 2
    low = max(pads[part]["min_tcp_m"][2] for part in pads)
    high = min(pads[part]["max_tcp_m"][2] for part in pads)
    if low <= high:
        centre[2] = (low + high) / 2
    return [round(float(value), 4) for value in centre]


def smoke(config: dict, task: dict, out: Path, *, seed: int, camera_file: Path | None = None) -> dict:
    from captain_harness.adapters.robotagentbench.capx_episode import ARMS, SCENE_CAMERA, build_world
    from captain_harness.adapters.robotagentbench.twin import CAMERA_LINK_BODIES
    from captain_harness.adapters.robotagentbench.worker_scene import LinkKinematics, calibration_record

    root = (config.get("robotagentbench") or {}).get("root")
    robot_dir = None
    if root:
        robot_dir = out / "robot"
        export_robot_model(os.path.expandvars(str(root)), robot_dir)
    world = build_world(config, task, seed=seed, output_dir=out / "scene", robot_dir=robot_dir)
    sim, primary = world.sim, sim_primary(config)
    report: dict = {}
    try:
        cameras = config["cameras"]
        frames_dir = out / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        report["init"] = {
            "episode_id": sim.episode_id, "instruction": sim.instruction, "context": sim.context,
            "control_hz": sim.control_frequency, "control_steps_at_init": sim.state["control_index"],
            "base_limits": {"max_abs": sim.max_abs, "max_acceleration": sim.max_acceleration},
            "cameras": sim.camera_info, "hand_at_init": sim.hand, "robot_arm_joints": sim.robot.arm_joints(primary),
            "twin_files": {arm: str(path) for arm, path in world.twin_paths.items()}}
        _show("init", report["init"])
        report["frames"] = {}
        stated = {}                      # what the scene stated per camera, for the calibration file
        joints_at_init = dict(sim.state["joints"])
        for name, camera in cameras.items():
            raw = sim.frames([camera["scene_camera"]])[camera["scene_camera"]]
            stated[camera["scene_camera"]] = {"rgb": np.asarray(raw["rgb"]), "intrinsics": raw["intrinsics"],
                                              "optical_in_robot_base": raw["optical_in_robot_base"]}
            rgb, depth = np.asarray(raw["rgb"]), raw["depth"]
            Image.fromarray(rgb).save(frames_dir / f"{name}.png")
            if depth is not None:
                np.save(frames_dir / f"{name}_depth.npy", np.asarray(depth, np.float32))
            finite = np.isfinite(depth) & (np.asarray(depth) > 0) if depth is not None else None
            report["frames"][name] = {
                "scene_camera": camera["scene_camera"], "rgb": list(rgb.shape), "depth": None if depth is None else list(depth.shape),
                "depth_valid_fraction": None if finite is None else float(finite.mean()),
                "depth_m": None if depth is None else [float(np.nanmin(depth)), float(np.nanmax(depth))],
                "intrinsics": raw["intrinsics"], "optical_in_robot_base": raw["optical_in_robot_base"],
                "files": [str(frames_dir / f"{name}.png")] + ([str(frames_dir / f"{name}_depth.npy")] if depth is not None else [])}
            _show(f"frame {name}", report["frames"][name])

        if camera_file is not None:
            # the head camera's pose in its link, read twice: at init, and with the head turned. The worker connection
            # takes that transform as fixed and follows the measured joints with the public robot model
            links = LinkKinematics(sim.robot.xml)
            scene_camera = cameras[SCENE_CAMERA]["scene_camera"]
            link = CAMERA_LINK_BODIES[scene_camera]
            in_link = lambda frame: np.linalg.inv(links.pose(sim.state["joints"], link)) @ np.asarray(  # noqa: E731
                frame["optical_in_robot_base"], float)
            at_init = in_link(stated[scene_camera])
            yaw = "idx11_head_joint1"
            low, high = sim.limits[yaw]
            before = float(sim.state["joints"][yaw])
            sim.step({}, ticks=12, trunk={yaw: min(max(before + 0.3, low), high)})
            turned = in_link(sim.frames([scene_camera])[scene_camera])
            turned_by = float(sim.state["joints"][yaw])
            sim.step({}, ticks=12, trunk={yaw: before})
            report["camera_in_link"] = {"scene_camera": scene_camera, "link": link, "at_init": at_init, "head_turned": turned,
                                        "max_abs_diff": float(np.abs(turned - at_init).max()),
                                        "head_joint_rad": [before, turned_by],
                                        "note": "the optical frame in the camera's link, from the stage, at two head poses. "
                                                "Near zero diff: the public robot model's link is the simulator's, and the "
                                                "worker connection may follow the joints with it. Not zero: it may not; "
                                                "the model's head_link2 is not the stage's"}
            _show("camera in its link", report["camera_in_link"])
            camera_file.parent.mkdir(parents=True, exist_ok=True)
            camera_file.write_text(json.dumps(_plain(calibration_record(sim.robot, joints_at_init, stated), 9)) + "\n",
                                   encoding="utf-8")
            print(f"camera calibration for {', '.join(stated)} written to {camera_file}")

        # hold: nothing commanded, five control intervals
        before = {arm: np.asarray(sim.state["arms"][arm]["q"]) for arm in ARMS}
        trunk_before = {name: float(value) for name, value in sim.state["joints"].items()
                        if name not in sim.robot.arm_joints("left") + sim.robot.arm_joints("right")}
        state = sim.step({}, ticks=5)
        report["hold"] = {
            "control_steps": state["control_index"] - report["init"]["control_steps_at_init"],
            "max_abs_joint_change_rad": max(float(np.abs(np.asarray(state["arms"][arm]["q"]) - before[arm]).max()) for arm in ARMS),
            "max_abs_trunk_change": max(abs(float(state["joints"][name]) - value) for name, value in trunk_before.items()),
            "wrist_force_base_n": {arm: state["arms"][arm]["wrist_force_base"] for arm in ARMS},
            "note": "joints that drift under a hold are the benchmark's own drives; the wrist force should read near zero"}
        _show("hold", report["hold"])

        # arm: 2 cm along the base's +x through the driver's IK, the jaw open
        driver = world.drivers[primary]
        start = driver.read()
        goal = driver.fk(start.joints)
        goal[0, 3] += 0.02
        for _ in range(12):
            state = driver.command(goal, -1.0)
            reached = driver.fk(np.asarray(state.joints))
            if np.linalg.norm(reached[:3, 3] - goal[:3, 3]) < 0.002:
                break
        report["arm"] = {"arm": primary, "asked_tcp_m": goal[:3, 3], "measured_tcp_m": reached[:3, 3],
                         "error_m": float(np.linalg.norm(reached[:3, 3] - goal[:3, 3])),
                         "joint_change_rad": np.asarray(state.joints) - np.asarray(start.joints),
                         "note": "a tracking error here is the benchmark's drives following joint targets: the guarded "
                                 "motion tools stop on it (tracking_error_limit), so note the step size they may take"}
        _show(f"arm {primary}", report["arm"])

        # hand: the jaw open and shut, the pads read at both
        q = np.asarray(state.joints)
        sim.step({primary: {"q": q, "open": 1.0}}, ticks=12)
        opened = sim.hand_geometry()
        sim.step({primary: {"q": q, "open": 0.0}}, ticks=12)
        shut = sim.hand_geometry()
        sim.step({primary: {"q": q, "open": 1.0}}, ticks=12)
        report["hand"] = {"pads_jaw_open": opened, "pads_jaw_shut": shut}
        for arm in ARMS:
            if opened and shut and opened.get(arm) and shut.get(arm):
                pad = opened[arm]["pads"]["outer"]
                both = list(opened[arm]["pads"].values())
                inner = opened[arm]["pads"]["inner"]                           # the two faces that meet when the jaw shuts
                width = inner["min_tcp_m"][0] - pad["max_tcp_m"][0] if inner["centre_tcp_m"][0] > pad["centre_tcp_m"][0] \
                    else pad["min_tcp_m"][0] - inner["max_tcp_m"][0]
                report["hand"].setdefault("suggested", {})[arm] = {
                    "tcp_offset_local_m": _grasp_centre(opened[arm]["pads"]),
                    "gripper.max_width_m": round(float(width), 4),
                    "gripper.fingertip_depth_m": round(max(p["max_tcp_m"][2] for p in both), 4),
                    "gripper.behind_tcp_m": round(-min(p["min_tcp_m"][2] for p in both), 4),
                    # the twin's shape, as the pads are: thick across the closing axis, wide along its normal (the larger
                    # pad: the outer one carries more of the finger), long along the approach axis where both pads are
                    "gripper.finger_thickness_m": round(max(p["max_tcp_m"][0] - p["min_tcp_m"][0] for p in both), 4),
                    "gripper.finger_width_m": round(max(p["max_tcp_m"][1] - p["min_tcp_m"][1] for p in both), 4),
                    "gripper.pad_height_m": round(min(p["max_tcp_m"][2] for p in both) - max(p["min_tcp_m"][2] for p in both), 4),
                    "closing_axis_tcp": opened[arm]["closing_axis_tcp"],
                    "note": "for the backend config's calibration: the grasp centre in the TCP frame; the opening between "
                            "the pads' facing surfaces with the jaw open; how far the pads reach beyond the TCP along the "
                            "approach axis, and behind it (negative: the benchmark's TCP sits ahead of the finger tips); "
                            "and the pads' own three lengths, for the twin's stand-in. The closing axis should be the "
                            "TCP's x (the twin's assumption), the sign does not matter"}
        _show("hand", report["hand"])

        # base: a short straight move
        pose = sim.state["base"]
        where = [float(pose["position_world_m"][0]), float(pose["position_world_m"][1]), float(pose["yaw_world_unwrapped_rad"])]
        rows, cruise = base_profile(0.05, 0.0, 40, before=(0.0, 0.0),
                                    accel_step=tuple(value / sim.control_frequency for value in sim.max_acceleration))
        executed = sim.navigate(rows)
        pose = sim.state["base"]
        report["base"] = {"rows": len(rows), "executed": executed, "cruise_m_s": cruise,
                          "before_xy_yaw": where,
                          "after_xy_yaw": [float(pose["position_world_m"][0]), float(pose["position_world_m"][1]),
                                           float(pose["yaw_world_unwrapped_rad"])],
                          "moved_m": float(np.hypot(pose["position_world_m"][0] - where[0], pose["position_world_m"][1] - where[1])),
                          "measured_speed_m_s": list(pose["linear_velocity_world_m_s"]),
                          "note": "the base has to be at rest when the move ends (the benchmark requires it before arm IK)"}
        _show("base", report["base"])
        report["result"] = sim.result()
        _show("the benchmark's result", report["result"])
        return report
    finally:
        world.drivers[primary].close()       # the primary driver owns the scene server


def sim_primary(config: dict) -> str:
    return str(config.get("primary_arm", "right"))


def calibrate(config_path: Path, task_path: Path | None, out: Path, force_file: Path, *, seed: int) -> None:
    """The stack's per-episode free-space calibration, on a throwaway episode, kept as the static file."""
    from captain_harness.adapters.robotagentbench.capx_episode import ARMS, build_robotagentbench_capx_episode
    from captain_harness.server import env_server

    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.get("control", {}).pop("force_calibration_file", None)        # measure, do not load
    rendered = out / "calibration_config.json"
    out.mkdir(parents=True, exist_ok=True)
    rendered.write_text(json.dumps(config, indent=2), encoding="utf-8")
    argv = ["--suite", "robotagentbench_capx", "--task-id", "0", "--seed", str(seed), "--output-dir", str(out / "episode"),
            "--rab-config", str(rendered), "--contact-calibration"]
    if task_path is not None:
        argv += ["--rab-task", str(task_path)]
    logs: list[str] = []
    built = build_robotagentbench_capx_episode(env_server.build_parser().parse_args(argv), out / "episode", logs.append)
    try:
        arms = {arm: robot._force_calibration.to_json() for arm, robot in built.adapter._robots.items()}
        if set(arms) != set(ARMS) or any(value is None for value in arms.values()):
            raise RuntimeError("the per-episode calibration did not produce a calibration for both arms: " + " | ".join(logs))
        static = {"arms": arms, "measured_on": f"{built.env._driver.sim.episode_id}, per-episode free-space calibration",
                  "script": "scripts/rab_scene_smoke.py --calibrate"}
        force_file.parent.mkdir(parents=True, exist_ok=True)
        force_file.write_text(json.dumps(static, indent=2) + "\n", encoding="utf-8")
        print(f"wrist force calibration for {', '.join(arms)} written to {force_file}")
        for arm, value in arms.items():
            print(f"  {arm}: bias {np.round(value['bias_world_n'], 3).tolist()} N, "
                  f"sigma {np.round(value['sigma_axis_n'], 3).tolist()} N, {value['notes']}")
        print("put it in the backend config: control.force_calibration_file = " + json.dumps(str(force_file)))
    finally:
        built.env.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the backend config, rendered (no ${VAR} left)")
    parser.add_argument("--task", type=Path, help="a task JSON (its rab_launch names the prepared launch)")
    parser.add_argument("--out", type=Path, required=True, help="where to write the frames and the report")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibrate", action="store_true", help="measure the wrist-force calibration instead of the smoke run")
    parser.add_argument("--force-file", type=Path, help="with --calibrate: the static calibration file to write")
    parser.add_argument("--camera-file", type=Path,
                        help="write the camera calibration file of the worker connection (scene.camera_calibration_file)")
    args = parser.parse_args(argv)
    if args.calibrate and args.force_file is None:
        parser.error("--calibrate needs --force-file")
    task = json.loads(args.task.read_text(encoding="utf-8")) if args.task is not None else {}
    if args.calibrate:
        calibrate(args.config, args.task, args.out, args.force_file, seed=args.seed)
        return 0
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = smoke(config, task, args.out, seed=args.seed, camera_file=args.camera_file)
    report["bounds"] = {"max_steps_per_call": MAX_STEPS_PER_CALL}
    (args.out / "report.json").write_text(json.dumps(_plain(report), indent=2) + "\n", encoding="utf-8")
    print(f"report written to {args.out / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
