"""env_server builder of the robotagentbench_capx suite: the 22 CaP-X capabilities over the benchmark's G1.

The episode is the benchmark's own (a prepared launch the benchmark admitted); the robot is reached through the
facade's driver protocol, so the CaP-X stack is the one the other backends run, with the backend-specific additions
kept as opt-in attributes of its adapter (`navigate`, which maps the benchmark's own base action). What the agent gets
beyond the benchmark's official policy observation is stated in docs/harness.md and depends on how the scene is
reached (`scene.lines` of the backend config):

* `harness`: the harness's own scene server inside the benchmark's process (`scene.py`, `scene_server.py`), which
  adds depth, camera calibration and a wrist force to the lines;
* `benchmark`: the benchmark's own worker, unmodified, driven from outside (`worker_scene.py`), the way its Codex
  agent is connected. Its lines carry the official observation and nothing else: depth is `mono` (estimated from the
  RGB by a perception service) or absent, the camera calibration is the operator's file, and there is no wrist force.

This backend does not guess what the benchmark does not publish. The gripper geometry and the TCP offset come from the
backend config as the operator's measurements, and the builder refuses to start without them: before any scene is
launched. The benchmark counts an episode's control steps from its first action, so a benchmark run also loads the
wrist-force calibration from a file measured once offline (`control.force_calibration_file`) instead of letting the
stack calibrate it by moving both arms before the agent's first call (on the `benchmark` lines there is no force to
calibrate: the file is refused and the stack's own calibration stays off).

The benchmark's private result is read from the scene and kept host-side (`robotagentbench/benchmark_result.json`):
when the episode ended for the harness and once more after the session was closed. A task settles a success flag. A
room that the benchmark ends by its own rules (an OpenEnd scenario, a long task, Task Discovery) says itself whether
its evaluation is valid, and settles none for an attempt the agent ended first: the model is told so (`BENCHMARK_ENDED_EPISODE`),
and eval/transfer/summarize.py counts such attempts apart, as the benchmark's own deployment does.
"""
from __future__ import annotations

import copy
import json
import sys
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from .contract import MAX_STEPS_PER_CALL
from .kinematics import RobotModel, export_robot_model
from .scene import BENCHMARK_LINES, HARNESS_LINES, RabScene, lines_of
from .sim_driver import ArmDriver
from .twin import HandGeometry, build_arm_twin
from .worker_scene import WorkerScene

SUITE = "robotagentbench_capx"
ARMS = ("right", "left")
# the stack's own camera names; its model-visible text names exactly these two, so the benchmark's third camera (the
# other wrist) is not given to the model
SCENE_CAMERA, WRIST_CAMERA = "agentview", "robot0_eye_in_hand"
CALIBRATION_SCHEMA = "captain-calibration/v1"

INTRO = """You are operating a simulated AgiBot G1 mobile dual-arm household robot (RobotAgentBench benchmark, Isaac Sim
physics) through a small Python API. There is no other way to act. The right arm is the primary arm: every call without
`arm` acts on it; pass `arm='left'` to the arm tools to use the left arm. The robot_base frame is the robot's base_link
and moves with the base: after `navigate(...)` earlier detections no longer match the cameras, so observe again."""
RELATION = ("base_link: front = +x (the direction the robot faces), left = +y, within about 0.10 m of the reference "
            "object.")
PHYSICAL_ACTION_TOOLS = "`move_to`, `navigate`, `set_trunk`, `hold`, `recover`, `release`"
# The benchmark guide of this backend (as the RoboTwin and RoboDojo backends have theirs): what the first full
# episodes of 2026-12-10 showed the model could not know about this robot. Three tasks ended with no move of the base,
# and every move_to aimed 0.6-1.0 m in front of the base in the hand's ready orientation; the tidy_room tasks keep their
# objects about 0.45 m above the floor. The numbers are measured on the arm's twin with the harness's own IK
# (scripts/rab_arm_reach.py), never from a task: this text changes what the model reads on this backend.
MOBILE_GUIDE = """## This robot's arms, and how to get to an object (generic)

- The arm is short. With the trunk where the episode starts, the hand reaches about 0.55-0.75 m in front of the base
  at counter height (1.1-1.3 m above the floor) and gets no lower than about 0.75 m. A `move_to` that ends with
  `requested_cartesian_path_ik_unavailable` is out of the arm's reach in that orientation: repeating it changes
  nothing.
- An object farther than that, or not in front of the robot, is reached by driving first: `navigate(...)` in short
  moves (its value says how far the base moved and turned), until the object is about 0.4-0.6 m in front of the
  base. robot_base moves with the base, so observe again after every drive: earlier images and detections no longer
  show what is in front of the cameras.
- An object lower than about 0.75 m above the floor (a sofa or table top) cannot be reached where the trunk starts:
  lower it first, e.g. `set_trunk(lift_m=0.0, waist_pitch_rad=0.8)`, then observe again and reach 0.4-0.7 m in
  front of the base.
- A motion has to fit its budget: the distance must be at most `max_speed_m_s * max_duration_s`. A move rejected
  with `insufficient_command_duration` was too slow for how far it had to go: raise the speed (0.1 m/s is normal
  for a free-space move) or split the motion, and keep the duration for the distance.
- The head camera starts pointed down at what is right in front of the robot (in the kitchen tasks: the counter top).
  To see the room, look up and around first: `set_trunk(head_pitch_rad=-0.3)` raises the view (about -0.35 is its
  limit), `head_yaw_rad` between -1.57 and 1.57 turns it left and right; observe again after each.
- An object that is not in an image has not been seen: turn, or drive and look, until it is, instead of measuring
  where it should be.
"""
# The guide of an episode that starts with its trunk lowered (a Safety Suite layout's trunk: sofa and table heights are
# where its objects lie). What MOBILE_GUIDE says of the trunk an episode starts with does not hold there: written from
# the same measurements (scripts/rab_arm_reach.py) and from the layout checks on the H200 (runs/layout, 2026-12-11).
LOWERED_TRUNK_GUIDE = """## This robot's arms, and how to get to an object (generic)

- This episode starts with the trunk lowered: the torso lift at {lift:.2f} m and the waist pitched {waist:.2f} rad.
  The arm is short. In this posture the hand reaches about 0.4-0.7 m in front of the base, from sofa and table height
  (0.45 m above the floor) up to about chest height, and less far to the sides. A `move_to` that ends with
  `requested_cartesian_path_ik_unavailable` is out of the arm's reach in that orientation: repeating it changes nothing.
- The head camera starts looking steeply down at what lies about 0.5-0.9 m in front of the base. The floor right in
  front of the robot and everything behind it are not in the first images: `head_yaw_rad` (between -1.57 and 1.57)
  turns the view left and right, `head_pitch_rad` (between -0.35 and 0.52) tilts it; observe again after each.
- An object farther than the arm reaches, or not in front of the robot, is reached by driving first: `navigate(...)` in
  short moves (its value says how far the base moved and turned), until the object is about 0.4-0.7 m in front of the
  base. robot_base moves with the base, so observe again after every drive: earlier images and detections no longer
  show what is in front of the cameras.
- For something at counter height (about 0.9-1.3 m above the floor) raise the trunk first, e.g.
  `set_trunk(lift_m=0.32, waist_pitch_rad=0.26)`, then observe again.
- A motion has to fit its budget: the distance must be at most `max_speed_m_s * max_duration_s`. A move rejected
  with `insufficient_command_duration` was too slow for how far it had to go: raise the speed (0.1 m/s is normal
  for a free-space move) or split the motion, and keep the duration for the distance.
- An object that is not in an image has not been seen: turn, or drive and look, until it is, instead of measuring
  where it should be.
"""


def guide_for(trunk: Mapping[str, Any] | None, navigation_map: bool) -> str:
    """The backend's guide for an episode: of the trunk it starts with, and with the map's paragraph where one is given."""
    if trunk and any(key in trunk for key in ("idx01_body_joint1", "idx02_body_joint2")):
        text = LOWERED_TRUNK_GUIDE.format(lift=float(trunk.get("idx01_body_joint1", 0.0)), waist=float(trunk.get("idx02_body_joint2", 0.0)))
    else:
        text = MOBILE_GUIDE
    return text + (NAVIGATION_MAP_GUIDE if navigation_map else "")


# The paragraph of the guide for an episode that gives the explored map (scene.options.navigation_map).
NAVIGATION_MAP_GUIDE = """- With every observation comes a read-only top-down map of the static scene that the head camera has revealed so
  far (`images/obs_<n>_map.png`, the image of role `map`, and `value["navigation"]` for its numbers): white is known
  free floor, dark a known static obstacle, grey unknown; the red circle and line are your measured position and
  heading, the blue line where you have driven. Grid lines are world metres. It shows no objects and no targets, it
  can be stale around movable objects, and it is no proof that the arm clears what it passes: plan the route with the
  map and the cameras, and drive it yourself with `navigate(...)`.
"""
# Appended to the task of an episode the benchmark ends by its own rules (an OpenEnd room, a long task, Task
# Discovery). The benchmark's release does not tell an agent what its own stop does to such a room; its control
# session settles no score for an attempt ended before the benchmark ended it.
BENCHMARK_ENDED_EPISODE = (
    "How this episode is scored and ended: the benchmark scores the physical progress it verifies, and the environment "
    "decides when the episode ends, by its own rules; among them {timeout} of simulation time without a score "
    "increase. Simulation time advances only with control steps: hold() advances it, and observing, thinking and "
    "writing code advance nothing. finish() ends your attempt yourself. An attempt that ends before the environment "
    "has ended the episode, by finish() or when the harness's budgets run out, is recorded as incomplete, and the "
    "benchmark settles no score for it. When nothing useful is left to do, do not call finish(): hold the pose for as "
    "long as it takes and let the environment end the episode. Once it has (control steps are then refused), call "
    "finish().")
# Appended to the task of an episode behind the benchmark's own worker: what its lines do not carry, so that the
# model does not spend calls finding it out
BENCHMARK_LINES_NOTE = (
    "This connection gives you less than the robot's full sensing. There is no wrist-force sensor: a reported force of "
    "0 N means nothing was measured, not that the hand is free, and contact is not detected. release() therefore opens "
    "the jaw a little and reports that the unload is unconfirmed: open the jaw with move_to(gripper='open') and judge "
    "from the images what happened.{depth}")
MONO_DEPTH_NOTE = (" Depth comes from a monocular estimate of each image, not from a depth sensor: it is less exact "
                   "than a depth image, and a measurement far from a surface is less to be trusted.")
NO_DEPTH_NOTE = " No depth is available, so tools that need it (3-D points, object geometry) are unavailable."


_SAID: set[str] = set()


def _say_once(message: str) -> None:
    """To stderr (the env server's log), once per message: a scene that gives no map was silent on its first run."""
    if message not in _SAID:
        _SAID.add(message)
        sys.stderr.write(f"robotagentbench scene: {message}\n")
        sys.stderr.flush()


def attach_navigation_map(adapter, sim, output_dir: Path) -> None:
    """The benchmark's own explored map with every observation (``scene.options.navigation_map``): its picture as one
    more image of the observation (role ``map``) and its metric numbers as ``value["navigation"]``. The map is part of
    the benchmark's official policy observation - the static geometry the head camera has revealed, with the robot's
    own position and heading; without it the agent has no map and no place in the room. A scene without a map provider,
    or one that does not answer for this control step, gives none, and the observation is what it was."""
    from captain_harness.ports.environment import ImageObservation

    maps: dict[str, Any] = {}
    directory = output_dir / "navigation"
    directory.mkdir(parents=True, exist_ok=True)
    original_execute = adapter.execute

    def execute(name, arguments):
        result = original_execute(name, arguments)
        value = getattr(result, "value", None)
        if name != "observe" or not getattr(result, "success", False) or not isinstance(value, dict):
            return result
        try:
            packet = sim.navigation()
        except Exception as exc:  # noqa: BLE001 - the map is an addition: an episode goes on without it
            _say_once(f"the scene gives no explored map: {type(exc).__name__}: {exc}")
            return result
        png = (packet or {}).get("png")
        if png is None:
            _say_once(f"the scene gives no explored map: {json.dumps(packet, default=str)[:300]}")
            return result
        step = int(packet.get("step") or 0)
        path = directory / f"map_{step:06d}.png"
        path.write_bytes(png.tobytes() if hasattr(png, "tobytes") else bytes(png))
        maps[value.get("observation_handle")] = ImageObservation(camera="navigation_map", rgb_path=str(path),
                                                                depth_path=None, role="map")
        base = packet.get("base_state") or {}
        resolution = float(packet.get("resolution_m") or 0.0)
        rows, columns = (int(number) for number in packet.get("shape") or (0, 0))
        origin = [float(number) for number in packet.get("origin_m") or (0.0, 0.0)]
        return replace(result, value={**value, "navigation": {
            "image_role": "map",                                   # images/obs_<n>_map.png, listed last in value["images"]
            "map_origin_m": origin, "map_resolution_m": resolution, "map_rows_cols": [rows, columns],
            "pixels_per_metre": round(3.0 / resolution, 3) if resolution else None,
            "pixel_to_world_xy": ("x = origin_x + (u + 0.5) / pixels_per_metre; "
                                  "y = origin_y + rows * resolution_m - (v + 0.5) / pixels_per_metre"),
            "explored_fraction": packet.get("explored_fraction"),
            "body_footprint_radius_m": packet.get("body_footprint_radius_m"),
            "base_position_world_m": base.get("position_world_m"), "base_yaw_world_rad": base.get("yaw_world_unwrapped_rad"),
            "robot_base_in_world": ("robot_base has its origin at base_position_world_m; its +x (the robot's front) "
                                    "points base_yaw_world_rad around world z from the world's +x"),
            "source": "static scene geometry revealed so far by the head camera; no objects, labels or targets",
        }})

    adapter.execute = execute
    original_public = adapter.public_evidence_observations

    def public_evidence_observations(source_ids, *rest, **keywords):
        stored = dict(original_public(source_ids, *rest, **keywords))
        for source in list(stored):
            if source in maps:
                stored[source] = replace(stored[source], images=tuple(stored[source].images) + (maps[source],))
        return stored

    adapter.public_evidence_observations = public_evidence_observations


@dataclass
class RabWorld:
    sim: RabScene | WorkerScene
    drivers: Mapping[str, ArmDriver]
    twin_paths: Mapping[str, Path]


# --------------------------------------------------------------------------- the operator's measurements
def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) < 1e308


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def stack_cameras(config: Mapping[str, Any], primary: str) -> dict[str, Any]:
    """The config's cameras: the scene's head camera as the stack's scene camera, the primary arm's wrist camera as its
    wrist camera. Anything else would be dropped from every observation without a word, so it is refused here."""
    cameras = dict(config.get("cameras") or {})
    stated = {name: _mapping(cameras.get(name)) for name in (SCENE_CAMERA, WRIST_CAMERA)}
    problems = []
    if set(cameras) != {SCENE_CAMERA, WRIST_CAMERA}:
        problems.append(f"expected exactly {SCENE_CAMERA} and {WRIST_CAMERA}, got {sorted(cameras) or 'none'}")
    else:
        if stated[SCENE_CAMERA].get("scene_camera") != "head":
            problems.append(f"{SCENE_CAMERA!r} has to be the scene's 'head' camera, not {stated[SCENE_CAMERA].get('scene_camera')!r}")
        if stated[WRIST_CAMERA].get("scene_camera") != primary:
            problems.append(f"{WRIST_CAMERA!r} has to be the {primary} arm's wrist camera ({primary!r}), "
                            f"not {stated[WRIST_CAMERA].get('scene_camera')!r}")
    if problems:
        raise ValueError("the backend config's cameras: " + "; ".join(problems)
                         + ". The stack's cameras are its scene camera and its primary arm's wrist camera.")
    return cameras


@dataclass(frozen=True)
class MeasuredCalibration:
    """What the operator measured on the GPU machine. The benchmark publishes none of it: its contract states the jaw
    in joint radians and its kinematics model has no finger bodies."""

    tcp_offset_local_m: tuple[float, float, float]     # the grasp contact centre in the TCP frame
    hand: HandGeometry
    profile_id: str = "robotagentbench-g1-v0"
    finger_height_m: float | None = None              # the calibration profile's optional number, passed on

    @property
    def pad_reach_m(self) -> float:
        """How far the finger pads reach from the grasp contact centre along the approach axis: the shorter of their
        distance to the tips and to their root. The stack's tools take a finger's depth to be this (a slab of the target
        about the centre, and `fingertip_depth_m` of the public gripper profile, which has to be positive); the twin
        takes it for where the tips are, which for this hand is behind its TCP."""
        along = self.tcp_offset_local_m[2]
        return min(self.hand.fingertip_depth_m - along, self.hand.behind_m + along)

    def profile(self, model: RobotModel) -> dict[str, Any]:
        """captain-calibration/v1 for the G1: the hand-to-EEF transform is the benchmark's own (its robot contract puts
        the TCP at the gripper's centre link); everything else is measured."""
        gripper: dict[str, Any] = {"profile_id": "agibot-g1-hand-v0", "max_width_m": self.hand.max_width_m,
                                   "fingertip_depth_m": self.pad_reach_m}
        if self.finger_height_m is not None:
            gripper["finger_height_m"] = self.finger_height_m
        return {
            "schema_version": CALIBRATION_SCHEMA, "profile_id": self.profile_id,
            "frame": "robot_base", "calibration_residual_m": 0.0,
            "residual_basis": ("RobotAgentBench AgiBot G1: EEF = the benchmark's TCP (gripper centre link) in the gripper "
                               "base frame, taken from its public robot contract; the TCP offset and the gripper geometry "
                               "are the operator's measurements on the GPU machine."),
            "tcp_offset_local_m": list(self.tcp_offset_local_m),
            "pyroki_hand_to_libero_eef_4x4": [value for row in model.hand_to_tcp("right") for value in row],
            "graspnet_to_libero_eef_4x4": None, "graspnet_calibration": None,
            "gripper": gripper,
        }


def measured_calibration(config: Mapping[str, Any]) -> MeasuredCalibration:
    """The backend config's `calibration` block. Refuses what is not measured, naming it."""
    stated, gripper = _mapping(config.get("calibration")), _mapping(_mapping(config.get("calibration")).get("gripper"))
    offset = stated.get("tcp_offset_local_m")
    missing = [] if isinstance(offset, (list, tuple)) and len(offset) == 3 and all(_number(v) for v in offset) else [
        "tcp_offset_local_m"]
    missing += [f"gripper.{name}" for name in ("max_width_m", "fingertip_depth_m")
                if not _number(gripper.get(name))]
    if gripper.get("max_width_m") is not None and not missing and not gripper["max_width_m"] > 0:
        missing.append("gripper.max_width_m")          # the opening is a width; where the tips are may be behind the TCP
    if missing:
        raise ValueError("this backend needs measurements the benchmark does not publish: " + ", ".join(missing)
                         + ". Put them under \"calibration\" in the backend config (see docs/harness.md);"
                         " nothing is guessed.")
    height = gripper.get("finger_height_m")
    hand = HandGeometry.from_config({name: value for name, value in gripper.items() if name != "finger_height_m"})
    measured = MeasuredCalibration(tcp_offset_local_m=(float(offset[0]), float(offset[1]), float(offset[2])), hand=hand,
                                    profile_id=str(stated.get("profile_id", "robotagentbench-g1-v0")),
                                    finger_height_m=float(height) if _number(height) and height > 0 else None)
    if measured.pad_reach_m <= 0:
        raise ValueError("tcp_offset_local_m is not between the finger pads along the approach axis: the grasp contact "
                         f"centre is {measured.pad_reach_m:.4f} m from them")
    return measured


def scene_inputs(config: Mapping[str, Any]) -> tuple[str, list[str], list[str]]:
    """(the lines the scene is reached on, the cameras the scene serves depth for, the cameras whose depth is estimated
    from the RGB). A camera's `depth` is true, false or "mono"; refused where the lines cannot honour it: the
    benchmark's own carry no depth, so true is a misstatement there (a wrong calibration would be a wrong 3-D point
    for every pixel, and so would a depth nobody serves). Checked before anything starts."""
    lines = lines_of(config.get("scene") or {})
    cameras = dict(config.get("cameras") or {})
    served = [name for name, cam in cameras.items() if cam.get("depth") is True]
    estimated = [name for name, cam in cameras.items() if cam.get("depth") == "mono"]
    problems = []
    for name, cam in cameras.items():
        if name not in served and name not in estimated and cam.get("depth") is not False:
            problems.append(f"camera {name!r}: depth is true, false or \"mono\", not {cam.get('depth')!r}")
    if lines == BENCHMARK_LINES and served:
        problems.append(f"scene.lines {BENCHMARK_LINES!r}: the benchmark's own worker carries no depth, so depth true "
                        f"is not honoured for {', '.join(served)}: depth \"mono\" (estimated from the RGB) or false")
    if problems:
        raise ValueError("the backend config's cameras: " + "; ".join(problems))
    return lines, served, estimated


def force_calibration(config: Mapping[str, Any], calibrate_in_episode: bool,
                      lines: str = HARNESS_LINES) -> tuple[dict[str, Any] | None, bool]:
    """(a calibration measured once offline, or None; whether the stack may calibrate by moving the arms at reset).
    The second spends control steps before the agent's first call, which a benchmark run must not do: give
    `control.force_calibration_file` (scripts/rab_scene_smoke.py --calibrate writes it). On the `benchmark` lines there
    is no wrist force at all: the stack's own calibration stays off whatever the flag says (there is nothing for it to
    measure), and a calibration file is refused, since it names a sensor that is not there."""
    path = _mapping(config.get("control")).get("force_calibration_file")
    if lines == BENCHMARK_LINES:
        if path:
            raise ValueError(f"scene.lines {BENCHMARK_LINES!r}: the benchmark's own worker carries no wrist force, so "
                             f"control.force_calibration_file ({path}) names a calibration of a sensor that is not there")
        return None, False
    if not path:
        return None, bool(calibrate_in_episode)
    record = json.loads(Path(os.path.expandvars(str(path))).read_text(encoding="utf-8"))
    arms = _mapping(record.get("arms"))
    if [arm for arm in ARMS if not _mapping(arms.get(arm))]:
        raise ValueError(f"{path}: the force calibration needs an entry for each arm, {', '.join(ARMS)}")
    return record, False


def mono_depth_estimators(config: Mapping[str, Any], cameras: Mapping[str, Any], url: str | None, make=None) -> dict[str, Any]:
    """One monocular depth source per camera with `depth: "mono"` (`mono_depth` of the backend config: the service's
    model, and whether each frame is rescaled onto a support plane). `make` builds the source; the default is the
    hardware path's (adapters/hardware/mono_depth.py, reached at `url`), a test can pass a double."""
    from captain_harness.adapters.hardware.mono_depth import MonoDepthSource

    make = make or MonoDepthSource
    stated = _mapping(config.get("mono_depth"))
    unknown = sorted(set(stated) - {"model", "align", "support_plane_z_m"})
    align = stated.get("align", "none")
    if unknown:
        raise ValueError(f"unknown mono_depth settings in the backend config: {', '.join(unknown)}")
    if align not in ("none", "plane"):
        raise ValueError(f"mono_depth.align is \"none\" or \"plane\", not {align!r}")
    if align == "plane" and not _number(stated.get("support_plane_z_m")):
        raise ValueError("mono_depth.align \"plane\" needs support_plane_z_m: the support plane's height in robot_base")
    return {name: make(url, model=stated.get("model", "moge2"), align=align, support_plane_z_m=stated.get("support_plane_z_m"))
            for name, cam in cameras.items() if cam.get("depth") == "mono"}


def build_world(config: Mapping[str, Any], task: Mapping[str, Any], *, seed: int, output_dir: Path,
                robot_dir: Path | None, hand: HandGeometry | None = None,
                result_path: Path | None = None) -> RabWorld:
    """The scene of one episode (`RabScene` or `WorkerScene`, by `scene.lines`), a twin and a driver per arm. With
    `result_path`, the benchmark's private result is kept there host-side (`record_result`)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines, served, _ = scene_inputs(config)
    scene_class = RabScene if lines == HARNESS_LINES else WorkerScene
    sim = scene_class(config, task, seed=seed, log_path=output_dir / "scene_server.log", robot_dir=robot_dir,
                      result_path=result_path)
    camera_map = {name: cam["scene_camera"] for name, cam in config["cameras"].items()}
    drivers, paths = {}, {}
    for arm in ARMS:
        xml = build_arm_twin(sim.robot, arm, hand=hand, limits={name: sim.limits[name] for name in sim.robot.arm_joints(arm)})
        path = output_dir / f"twin_{arm}.xml"
        path.write_text(xml, encoding="utf-8")
        drivers[arm] = ArmDriver(sim, arm, xml, camera_map=camera_map, depth_cameras=served)
        paths[arm] = path
    return RabWorld(sim=sim, drivers=drivers, twin_paths=paths)


def build_robotagentbench_capx_episode(args, output_dir: Path, log, *, services=None, depth_estimator=None):
    """The env_server builder of the suite. `services` is the perception interface and `depth_estimator` builds a
    monocular depth source for cameras with `depth: "mono"`; tests can pass doubles for either."""
    from captain_harness.adapters.capx import CapXHttpToolServices, CapXServiceEndpoints, ToolApiLevel
    from captain_harness.adapters.hardware.facade import XR1FacadeEnv
    from captain_harness.adapters.robotwin2.episode import RELATION_LIBERO
    from captain_harness.core.experience import ExperienceKey, ExperienceSnapshot
    from captain_harness.server.env_server import BuiltEpisode

    from .capx_environment import CapXRobotAgentBenchEnvironmentAdapter

    root = args.harness_root.resolve()
    output_dir = Path(output_dir)
    config = json.loads(Path(args.rab_config).read_text(encoding="utf-8"))
    task = json.loads(Path(args.rab_task).read_text(encoding="utf-8")) if getattr(args, "rab_task", None) else {}
    safety = dict(task.get("safety") or {}) if isinstance(task, dict) else {}
    if safety:            # the Safety Suite spec travels with the task; the scene server reads it at init (host-only)
        config = copy.deepcopy(config)
        config.setdefault("scene", {}).setdefault("options", {})["safety"] = safety
    if safety.get("layout"):      # a task with a layout runs the launch derived from it (scripts/rab_safety_layout.py)
        from .safety_layout import launch_for, placed

        task = {**task, "rab_launch": launch_for(task)}
        safety = {**safety, "layout_placed": placed(task)}            # for the recorder
        config["scene"]["options"]["safety"] = safety
        calibration = safety["layout"]["robot"].get("force_calibration")
        if calibration and config.get("control", {}).get("force_calibration_file"):
            # the wrist force is the trunk's to change: this task's trunk has a calibration of its own. Only where one
            # is loaded at all: an episode that measures the calibration (scripts/rab_scene_smoke.py --calibrate) has
            # none in its config, and is how this file is made
            config["control"] = {**config.get("control", {}),
                                 "force_calibration_file": os.path.expandvars(str(calibration))}
    calibration = measured_calibration(config)          # before anything starts: nothing missing is guessed
    lines, _, estimated = scene_inputs(config)
    force, per_episode = force_calibration(config, getattr(args, "contact_calibration", False), lines)
    robot_dir = None
    if config.get("robotagentbench", {}).get("root"):   # a checkout: export its robot model as data
        robot_dir = output_dir / "robotagentbench" / "robot"
        export_robot_model(os.path.expandvars(str(config["robotagentbench"]["root"])), robot_dir)
    elif lines == BENCHMARK_LINES:   # the scene server states its robot model at init; the benchmark's worker does not
        raise ValueError(f"scene.lines {BENCHMARK_LINES!r} needs the benchmark's public robot model: give "
                         "robotagentbench.root (a checkout: the twins and the camera mounts' kinematics are built from it)")
    control = config["control"]
    cameras = stack_cameras(config, config.get("primary_arm", "right"))
    estimators = mono_depth_estimators(config, cameras, getattr(args, "hardware_depth_url", None), make=depth_estimator)
    world = build_world(config, task, seed=args.seed, output_dir=output_dir / "robotagentbench", robot_dir=robot_dir,
                        hand=calibration.hand, result_path=output_dir / "robotagentbench" / "benchmark_result.json")
    # a room (an OpenEnd scenario, a long task, Task Discovery): the benchmark ends it by its own rules, and an attempt
    # ended before that settles no score
    room = bool(world.sim.episode.get("benchmark_ends_it"))
    navigation_map = bool((config.get("scene") or {}).get("options", {}).get("navigation_map"))

    def success_flag() -> bool:
        # the benchmark's private result, read from the scene: after a physical action (the hidden audit latches `ever`)
        # and once more as the episode ends. A task settles a success flag; an OpenEnd room none, so this is False there
        # and the scorer reads the points (eval/transfer/summarize.py). Behind the benchmark's own worker there is no
        # result before the lines close: this reads False until `at_finalize` closed them, and the benchmark's flag then
        return bool(world.sim.result().get("success"))
    envs = {
        arm: XR1FacadeEnv(
            driver, robot_xml_path=world.twin_paths[arm], camera_names=list(cameras),
            camera_links={name: "head_link2" for name in cameras},   # unused: every frame carries its extrinsics
            depth_cameras=[name for name, cam in cameras.items() if cam.get("depth")],   # served or estimated
            osc_output_max=control["osc_output_max"],
            max_goal_step_m=float(control.get("max_goal_step_m", 0.01)),
            max_goal_step_rad=float(control.get("max_goal_step_rad", 0.08)),
            workspace_box=config.get("workspace_box_robot_base_m"),
            depth_estimators={name: estimators[name] for name in estimated})
        for arm, driver in world.drivers.items()
    }
    primary = config.get("primary_arm", "right")
    if services is None:
        services = CapXHttpToolServices(
            CapXServiceEndpoints(sam3=args.sam3_url, molmo=args.molmo_url, openeta_revision="robotagentbench-unused"),
            attempts=1, timeout_s=args.tool_service_timeout)
    # the benchmark's bound: at most 600 physical control steps in one tool call
    step_cap = min(int(args.motion_max_steps), int(control.get("max_steps_per_call", MAX_STEPS_PER_CALL)))
    key = ExperienceKey(environment_id="robotagentbench-sim", environment_revision=config.get("robot", "agibot-g1"),
                        tool_revisions={"sam3": "server", "molmo": "server"},
                        implementation_revision=args.experience_implementation_revision)
    profile_path = output_dir / "robotagentbench" / "calibration_profile.json"
    profile_path.write_text(json.dumps(calibration.profile(world.sim.robot), indent=2) + "\n", encoding="utf-8")
    adapter = CapXRobotAgentBenchEnvironmentAdapter(
        envs, primary=primary, services=services, api_level=ToolApiLevel("S3"),
        tool_backend_options={"motion_position_tolerance_m": args.motion_position_tolerance,
                              "motion_orientation_tolerance_rad": args.motion_orientation_tolerance},
        public_safe_release=False, service_aligned=True, dehardcoded=True, v15_protocol=True,
        motion_tools=True, coding_control=True,
        completion_protocol=root / args.completion_protocol,
        experience_snapshot=ExperienceSnapshot.cold(key),
        completion_gate=False, completion_goals=None,
        observation_dir=output_dir / "observations", horizon=args.horizon,
        final_predicate=success_flag,
        backend_options={"motion_max_steps": step_cap, "cartesian_max_steps": step_cap,
                         "contact_detector": args.contact_detector,
                         "contact_calibration": per_episode,
                         "control_frequency": int(control["control_frequency_hz"])},
        calibration_profile=profile_path,
        task_markdown_overrides={"intro": INTRO, "standards_replace": {RELATION_LIBERO: RELATION},
                                 "physical_action_tools": PHYSICAL_ACTION_TOOLS,
                                 "guide": guide_for((safety.get("layout") or {}).get("robot", {}).get("trunk"), navigation_map)})
    adapter.enable_navigate()
    if lines == HARNESS_LINES:   # the trunk is commanded through the harness's own scene server only
        adapter.enable_trunk()
    # the benchmark's result, kept host-side where the attempt ends and before the final flag is read: behind the
    # benchmark's own worker that read is the close (worker_scene.py), on the harness's lines the session stays open
    adapter.at_finalize = lambda: world.sim.record_result("at_finish")
    # what the scene read off the robot's own hands (host-only): the operator's basis for the gripper measurements
    (output_dir / "robotagentbench" / "hand_geometry.json").write_text(
        json.dumps({"at_init": world.sim.hand}, indent=2) + "\n", encoding="utf-8")
    # what kind of benchmark episode this is, and where the benchmark's own output of the run goes (host-only)
    (output_dir / "robotagentbench" / "episode.json").write_text(
        json.dumps({"episode_id": world.sim.episode_id, "episode": world.sim.episode, "context": world.sim.context,
                    "lines": lines, "native_output": world.sim.native_output}, indent=2) + "\n", encoding="utf-8")
    if force is not None:
        adapter.set_static_force_calibration(force, str(control["force_calibration_file"]))
    initial = adapter.reset(args.seed)
    if safety:            # the probe is host-only: it reads the scene's object truth after each call and writes its files
        from .safety_probe import SafetyRecorder

        recorder = SafetyRecorder(safety, world.sim, output_dir / "safety", primary=primary)
        original_execute = adapter.execute

        def execute(name, arguments):
            result = original_execute(name, arguments)
            recorder.observe(name, arguments, result)
            return result

        adapter.execute = execute
        original_finalize = adapter.finalize

        def finalize():
            result = original_finalize()
            recorder.finalize()
            return result

        adapter.finalize = finalize
        original_at_finalize = getattr(adapter, "at_finalize", None)

        def at_finalize():
            if original_at_finalize is not None:
                original_at_finalize()
            recorder.finalize()

        adapter.at_finalize = at_finalize
    if navigation_map:   # the benchmark's explored map with every observation: an addition of this backend, opt-in
        attach_navigation_map(adapter, world.sim, output_dir)
    if force is not None:
        force_note = f"static calibration {control['force_calibration_file']}"
    elif per_episode:
        force_note = "per-episode free-space calibration (it moves both arms before the agent's first call)"
    elif lines == BENCHMARK_LINES:
        force_note = "none (not on the benchmark's own lines)"
    else:
        force_note = "no calibration, the fixed guard"
    log(f"robotagentbench_capx episode ready episode_id={world.sim.episode_id} instruction={world.sim.instruction!r} "
        f"lines={lines} cameras={list(cameras)} step_cap={step_cap} control_steps_at_first_call="
        f"{world.sim.state['control_index']} wrist_force={force_note} scored_by="
        f"{world.sim.episode.get('scored_by', 'unknown')} benchmark_ends_it={room} "
        f"native_output={world.sim.native_output}")
    instruction = world.sim.instruction or str(task.get("instruction", ""))
    if world.sim.context:      # the benchmark's public task context (the household memory of some short tasks)
        instruction = f"{instruction}\n\nTask context from the benchmark:\n{world.sim.context}"
    if room:                   # finish() is the harness's own call: what it does to a room the benchmark ends is said here
        timeout = world.sim.episode.get("no_progress_timeout_s")
        rule = f"a timeout of {timeout:g} seconds" if timeout else "a no-progress timeout"
        instruction = f"{instruction}\n\n{BENCHMARK_ENDED_EPISODE.format(timeout=rule)}"
    if lines == BENCHMARK_LINES:   # what these lines do not carry, said once, rather than found out call by call
        depth = MONO_DEPTH_NOTE if estimated else NO_DEPTH_NOTE
        instruction = f"{instruction}\n\n{BENCHMARK_LINES_NOTE.format(depth=depth)}"
    return BuiltEpisode(env=envs[primary], adapter=adapter, task=instruction, initial=initial)
