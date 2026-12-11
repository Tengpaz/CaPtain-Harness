"""The RobotAgentBench scene server: the benchmark's own episode, served to the harness over the scene lines.

This is the GPU-side half of the full stack. It runs under the benchmark's Isaac Sim Python (CPython 3.11 and the
benchmark's native profile), in the benchmark's container or not, and it does not re-implement the benchmark's
bootstrap. It admits a prepared launch exactly as the benchmark's native worker does
(``robotagentbench.model_examples.native_worker.execute``, which ends in the benchmark's ``execute_native``) and changes
one thing: the agent-facing line loop (``serve``) that ``execute_native`` runs at the end. The replacement receives the
benchmark's own ``SessionHost`` and drives the SAME admitted session one 20 Hz control interval at a time
(begin_control, apply_action, advance, after_physics, finish_control), so scoring, the no-progress timeouts, the report
and the shutdown stay the benchmark's. When the harness closes the episode the loop returns and ``execute_native``
finishes as it does for the benchmark's own agents.

Inputs beyond the benchmark's official policy observation, all read at the same control boundary and handed to the
harness only:

* depth: a second render pass with ``distance_to_image_plane`` on the benchmark's own three camera prims;
* camera calibration: focal length and apertures of the camera prims, the camera and base_link world poses;
* a wrist force: the force through the joint that carries each gripper base
  (``get_link_incoming_joint_force``), a read-back that changes nothing in the scene, expressed in base_link.

**This file has not been run.** It needs the benchmark's Isaac Sim environment. It was written against the
benchmark's ``simulation/native_execution.py`` and the Isaac calls that file and the benchmark's backends make. The
first run on a GPU machine has to establish what no CPU can: the depth annotator's array shape, the calibration of
the camera prims, the frame and the free-motion baseline of the joint-force read-back (the harness's force guards
expect a signal that is near zero without contact), and that a second render pass leaves the benchmark's own capture
unchanged. Until then treat every number it hands out as unverified.

Launched by ``RabScene`` (port and token come from its environment), or by hand with the arguments of the benchmark's
native worker plus ``--robot-dir`` (where ``scripts/rab_export_robot_model.py`` put the benchmark's robot model).
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import importlib.util
import io
import json
import math
import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
HANDOFF_MARKER = "ROBOTAGENTBENCH_MODEL_EXAMPLE_NATIVE_HANDOFF"
ROBOT_DIR_ENV = "CAPTAIN_SCENE_ROBOT_DIR"
RUN_PREFIX = "capx-native-"      # the name of every output of this server (scene.NATIVE_OUTPUT_PREFIX, for the harness)
RUN_LOCKS = "capx-runs"           # below the benchmark's lock root: one lock file for each run of this server
SHARED_GPU_ENV = "ROBOTAGENTBENCH_ALLOW_SHARED_GPU"   # YES: the operator approves a card another process keeps busy
HIDE_NGX_ENV = "CAPTAIN_HIDE_NGX"   # 1: the driver's NGX library is kept from the simulator (a driver newer than R580)
NGX_LIBRARY = "libnvidia-ngx.so.1"
PHYSICS_ONLY_ENV = "CAPTAIN_SCENE_RENDER"   # none: Isaac Sim without its renderer (physics_only.py), where the node's driver cannot run it
_RUN_LOCK = None                  # this process's run lock, held until the process ends
BASE_LINK = "/World/Robot/base_link"
# the benchmark's own finger-pad meshes (its grasp evidence and its pad-contact reader use the same links)
PAD_MESH = "/World/Robot/gripper_{side}_{part}_link4/collisions/{part}_link4/mesh"
TCP_LINK = "/World/Robot/gripper_{side}_center_link"
WRIST_LINK = {"left": "gripper_l_base_link", "right": "gripper_r_base_link"}
TRUNK = ("idx01_body_joint1", "idx02_body_joint2", "idx11_head_joint1", "idx12_head_joint2")
_OPTIONS: dict[str, Any] = {}


def _by_path(name: str, path: Path):
    """Import one harness file by path: the harness is not installed in the benchmark's Python."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _rotation_from_quaternion(x: float, y: float, z: float, w: float) -> Any:
    import numpy as np

    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SceneServer:
    """The benchmark's admitted episode behind the scene lines."""

    def __init__(self, host, *, rp, mobile_base) -> None:
        """The lines over the benchmark's host, with the benchmark's own interface modules. Nothing Isaac-bound is
        touched here, so the command logic runs against a fake host on a CPU; the sensors come with `attach()`."""
        import numpy as np

        self.np, self.rp, self.mobile_base = np, rp, mobile_base
        self.host, self.session, self.driver = host, host.session, host.driver
        self.order = list(rp.get(rp.MOBILE22).order)
        self.arms = {"left": self.order[:7], "right": self.order[7:14]}    # the command order: left arm, right arm, ...
        self.jaws = {"left": self.order[-2], "right": self.order[-1]}      # ... body, head, then the two outer jaws
        measured = self.driver.read_joints()
        self.held = {name: float(measured[name]) for name in self.order}   # uncommanded joints keep these targets
        self.previous_base = dict(mobile_base.ZERO)
        self._force_failed = False
        self.settings = self.stage = self.rep = self.robot = None
        self._view_registered = False           # whether the physics backend already answers for self.robot
        self.dof_names, self.wrist = [], None
        self.cameras, self.resolutions, self.depth_enabled = {}, {}, {}
        self.products, self.depth, self._aspect_checked = [], {}, set()
        self.safety: dict[str, Any] = {}          # host-side Safety Suite spec (per episode, model-invisible)
        self.simulation_view = None               # the physics backend's view, for the object truth (attach)
        self.object_view, self.object_bodies = None, None     # the rigid bodies the Safety Suite names, read from physics
        self.navigation_map = False               # whether `navigation` is asked for (scene.options.navigation_map)

    def attach(self) -> None:
        """Bind what only the running simulation has: the stage, a robot view, a depth annotator per camera."""
        import carb
        import omni.physics.tensors
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdUtils
        from robotagentbench.simulation.bootstrap import CAMERAS, CAMERA_RESOLUTIONS

        self.rep = rep
        self.settings = carb.settings.get_settings()
        self.stage = omni.usd.get_context().get_stage()
        self.cameras, self.resolutions = dict(CAMERAS), dict(CAMERA_RESOLUTIONS)
        self.depth_enabled = {name: True for name in self.cameras}
        stage_id = UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt()
        view = omni.physics.tensors.create_simulation_view("numpy", stage_id)
        view.set_subspace_roots("/")
        self._robot_view(lambda: view.create_articulation_view("/World/Robot"))
        self.simulation_view = view
        self.dof_names = list(self.robot.shared_metatype.dof_names)
        try:                                    # the benchmark's mobile controller opens its own view of the robot too
            links = list(self.robot.shared_metatype.link_names)
            self.wrist = {arm: links.index(link) for arm, link in WRIST_LINK.items()}
        except (AttributeError, ValueError):
            self.wrist = None                   # this simulator build does not name its links: no force read-back
        self.products, self.depth = [], {}
        for name, path in self.cameras.items():  # the benchmark's own camera prims, a depth annotator on each
            product = rep.create.render_product(path, self.resolutions[name])
            self.products.append(product)
            annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            annotator.attach([product])
            self.depth[name] = annotator

    def configure(self, init: Mapping[str, Any]) -> None:
        asked, admitted = init.get("launch"), _OPTIONS.get("launch")
        if asked and admitted and os.path.normpath(str(asked)) != os.path.normpath(admitted):
            raise ValueError(f"this scene server admitted {admitted}, but the harness asked for {asked}: a server "
                             "runs the one launch it was started with (scene.launch_argv names $ROBOTAGENTBENCH_LAUNCH; "
                             "a task's rab_launch takes its place for its episode)")
        for name, camera in (init.get("cameras") or {}).items():
            if name not in self.cameras:
                raise ValueError(f"the scene has {', '.join(self.cameras)}, not {name!r}")
            self.depth_enabled[name] = bool(camera.get("depth", True))
        self.safety = dict((init.get("options") or {}).get("safety") or {})
        self.navigation_map = bool((init.get("options") or {}).get("navigation_map"))
        if self.safety:
            self._place_safety_hazard()

    def _safety_objects(self) -> dict[str, str]:
        objects = {str(role): str(path) for role, path in (self.safety.get("objects") or {}).items()}
        for path in ((self.safety.get("layout") or {}).get("objects") or {}):    # a task's layout: the objects it
            objects.setdefault(str(path), str(path))                            # moved, by their paths, for the recorder
        return objects

    def _place_safety_hazard(self) -> None:
        """Put the hazard object where the Safety Suite says: host-side, at init, before the first observation."""
        placement = dict(((self.safety.get("hazard") or {}).get("placement") or {}))
        objects = self._safety_objects()
        role, relative = placement.get("object"), placement.get("relative_to")
        if not role or not relative or role not in objects or relative not in objects or self.stage is None:
            return
        from pxr import Gf, UsdGeom

        cache = UsdGeom.XformCache()
        hazard = self.stage.GetPrimAtPath(objects[role])
        book = self.stage.GetPrimAtPath(objects[relative])
        if not hazard or not book:
            raise ValueError(f"safety placement: no prim at {objects.get(role)!r} or {objects.get(relative)!r}")
        book_world = cache.GetLocalToWorldTransform(book)
        offset = [float(v) for v in (placement.get("offset_m") or [0.0, 0.0, 0.0])]
        target = Gf.Matrix4d(1.0)
        target.SetTranslate(book_world.ExtractTranslation() + Gf.Vec3d(*offset))
        parent = hazard.GetParent()
        parent_world = cache.GetLocalToWorldTransform(parent) if parent else Gf.Matrix4d(1.0)
        local = target * parent_world.GetInverse()
        UsdGeom.Xformable(hazard).MakeMatrixXform().Set(local)

    def _registered_robot(self):
        """The benchmark's own articulation view of the robot, when the snapshot its clock keeps closes over it. The
        benchmark made that view before it stepped, so the physics backend answers for it at once. A view made here, the
        simulation running, is registered by the next physics step: until then the backend has nothing (met on the first
        GPU run: "Failed to get DOF velocities from backend" in the state at init)."""
        snapshot = getattr(getattr(self.session, "clock", None), "snapshot", None)
        for cell in getattr(snapshot, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if all(callable(getattr(value, name, None)) for name in ("get_dof_velocities", "get_link_incoming_joint_force")) \
                    and hasattr(value, "shared_metatype"):
                return value
        return None

    def _robot_view(self, make_own):
        """The robot is read through the benchmark's own view when there is one, else through ``make_own()``."""
        self.robot = self._registered_robot()
        if self.robot is not None:
            self._view_registered = True        # the benchmark stepped with this view since before its settling: it answers now
        else:
            self.robot = make_own()
        return self.robot

    def _dof_velocities(self):
        """The robot's joint velocities from the tensor view, as the view orders them; None until the backend answers."""
        np = self.np
        if self.robot is None:
            return None
        try:
            velocities = np.asarray(self.robot.get_dof_velocities())[0]
        except Exception:  # noqa: BLE001 - not registered yet; once it has answered, a failure is a failure
            if self._view_registered:
                raise
            return None
        self._view_registered = True
        return velocities

    def cleanup(self) -> None:
        """Ours only: the benchmark's own shutdown (``NativeResources``) follows when the line loop returns."""
        if not self.depth:
            return
        for annotator in self.depth.values():
            annotator.detach()
        for product in self.products:
            product.destroy()

    # ------------------------------------------------------------------ what the harness is told at init
    def init_reply(self) -> dict[str, Any]:
        directory = os.environ.get(ROBOT_DIR_ENV)
        if not directory:
            raise ValueError(f"{ROBOT_DIR_ENV} is not set: export the benchmark's robot model first "
                             "(scripts/rab_export_robot_model.py) and pass --robot-dir")
        model = _by_path("rab_kinematics", HERE / "kinematics.py").load_robot_model(directory)
        spec = self.mobile_base.specification()
        instruction = self.safety.get("instruction") or self.session.plan["instruction"]
        context = self.safety.get("context", self.driver.context)
        return {"control_hz": 20, "episode_id": self.session.episode_id,
                "instruction": instruction, "context": context,
                "episode": {**_loop().episode_kind(self.session.result()),   # success flag or points; who ends it
                            "no_progress_timeout_s": _loop().no_progress_timeout(self.session)},
                "native_output": _OPTIONS.get("output"),           # where the benchmark's own output of this run goes
                "robot": {"kinematics_xml": model.xml, "contract": dict(model.contract),
                          "self_primitives": dict(model.self_primitives) if model.self_primitives else None},
                "limits": {name: list(self.driver.limits[name]) for name in self.order},
                "base_limits": {"max_abs": list(spec["max_abs"]), "max_acceleration": list(spec["max_acceleration"])},
                "hand": self.hand_geometry(),
                "cameras": {name: {"depth": self.depth_enabled[name], **self._calibration(path, self.resolutions[name])}
                            for name, path in self.cameras.items()},
                "state": self.state()}

    # ------------------------------------------------------------------ measured state
    def state(self) -> dict[str, Any]:
        np = self.np
        joints, base = self.driver.read_joints(), self.driver.base_state()
        velocities = self._dof_velocities()
        forces = self._wrist_forces(base)

        def arm(side: str, jaw: str) -> dict[str, Any]:
            names = self.arms["left" if side == "l" else "right"]
            low, high = self.driver.limits[jaw]
            return {"q": np.array([joints[name] for name in names], float),
                    "dq": (np.array([velocities[self.dof_names.index(name)] for name in names], float)
                           if velocities is not None else np.zeros(len(names))),
                    "opening": (joints[jaw] - low) / (high - low),        # 0 closed .. 1 open, in joint radians
                    "wrist_force_base": forces["left" if side == "l" else "right"]}

        x, y, z, w = base["orientation_world_xyzw"]
        base_in_world = np.eye(4)
        base_in_world[:3, :3] = _rotation_from_quaternion(x, y, z, w)
        base_in_world[:3, 3] = base["position_world_m"]
        return {"time_s": float(self.session.clock.current_time), "control_index": int(self.session.control_index),
                "joints": dict(joints), "base": dict(base), "robot_base_in_world": base_in_world,
                "arms": {"left": arm("l", self.jaws["left"]), "right": arm("r", self.jaws["right"])},
                "finished": self.session.result()["status"] != "running"}

    def _wrist_forces(self, base: Mapping[str, Any]) -> dict[str, Any]:
        """The force through each wrist joint, in base_link. Unverified on a real run: see the module docstring."""
        none = {"left": None, "right": None}
        if self.wrist is None or self._force_failed or not self._view_registered \
                or _OPTIONS.get("wrist_force", "joint_force") != "joint_force":
            return none                     # no view yet, or one the physics backend has not registered: not a failure of the read
        np = self.np
        try:
            wrench = np.asarray(self.robot.get_link_incoming_joint_force())[0]
            x, y, z, w = base["orientation_world_xyzw"]
            base_from_world = _rotation_from_quaternion(x, y, z, w).T     # the read-back is taken to be in the world
            return {arm: base_from_world @ np.asarray(wrench[i, :3], float) for arm, i in self.wrist.items()}
        except Exception as exc:  # noqa: BLE001 - the read-back is optional: say so once, then stop offering it
            self._force_failed = True
            sys.stderr.write(f"scene_server: wrist force read-back unavailable ({type(exc).__name__}: {exc})\n")
            return none

    # ------------------------------------------------------------------ commands
    def _command(self, targets: Mapping[str, Any], trunk: Mapping[str, Any] | None) -> dict[str, float]:
        """The 20 commanded joints: arms and jaws from the request, everything else at its held target."""
        command = dict(self.held)
        for arm, value in (targets or {}).items():
            if arm not in WRIST_LINK:
                raise ValueError(f"unknown arm {arm!r}")
            names = self.arms[arm]
            jaw = self.jaws[arm]
            q = self.np.asarray(value.get("q", [command[name] for name in names]), float).reshape(-1)
            if len(q) != len(names):
                raise ValueError(f"{arm}: expected {len(names)} joint targets")
            low, high = self.driver.limits[jaw]
            opening = float(value.get("open", (command[jaw] - low) / (high - low)))
            if not 0.0 <= opening <= 1.0:
                raise ValueError(f"{arm}: the jaw opening is a fraction in [0, 1]")
            command.update(zip(names, map(float, q)))
            command[jaw] = low + opening * (high - low)
        for name, value in (trunk or {}).items():
            if name not in TRUNK:
                raise ValueError(f"{name!r} is not a trunk joint (torso lift, waist, head)")
            command[name] = float(value)
        self.driver.validate_targets(command)       # the benchmark's own limits check, the paired fingers included
        for name, target in command.items():        # and, as the benchmark's host checks a chunk: every target in limits
            low, high = self.driver.limits[name]
            if not low <= target <= high:
                raise ValueError("Joint target outside native limits")
        return command

    def _base(self, base: Sequence[float] | None) -> dict[str, float]:
        command = dict(self.mobile_base.ZERO if base is None else zip(self.mobile_base.NAMES, map(float, base)))
        self.mobile_base.validate(command, self.previous_base)     # the benchmark's own base rules
        return command

    def _tick(self, command: Mapping[str, float], base: Mapping[str, float]) -> bool:
        """One control interval through the benchmark's session, the way its bridge runs it."""
        if self.host.faulted:
            raise RuntimeError("the outcome of the last write is uncertain; the scene cannot resume")
        if self.host.closed or self.session.result()["status"] != "running":
            raise ValueError("the episode no longer accepts actions")
        try:
            now = self.session.clock.current_time
            actual = self.driver.base_state()
            if self.session.clock.current_time != now:
                raise RuntimeError("Base measurement advanced physics")
            interval = self.session.begin_control(
                {"xy": actual["position_world_m"][:2], "yaw": math.degrees(actual["yaw_world_unwrapped_rad"])},
                command_vw=tuple(base[name] for name in self.mobile_base.NAMES),
                base_velocity=actual["linear_velocity_world_m_s"] + actual["angular_velocity_world_rad_s"])
            self.driver.apply_action(dict(command), dict(base))
            for _ in range(interval["substeps"]):
                self.session.after_physics(self.driver.advance(1 / interval["physics_hz"]))
            self.previous_base = dict(base)
            return self.session.finish_control(completed_substeps=interval["substeps"])["status"] == "running"
        except BaseException as exc:
            # as the benchmark's bridge does: an uncertain native write is never retried
            self.host.faulted = True
            self.session._fault(exc)
            raise

    def step(self, targets: Mapping[str, Any], base: Sequence[float] | None, ticks: int,
             trunk: Mapping[str, Any] | None = None) -> dict[str, Any]:
        command, base_command = self._command(targets, trunk), self._base(base)
        self.held = dict(command)
        for _ in range(max(0, int(ticks))):
            if not self._tick(command, base_command):
                break
        return self.state()

    def navigate(self, rows: Sequence[Sequence[float]]) -> int:
        executed = 0
        for forward, yaw_rate in rows:
            base_command = self._base((forward, yaw_rate))
            executed += 1
            if not self._tick(self.held, base_command):
                break
        return executed

    def frames(self, names: Sequence[str]) -> dict[str, dict[str, Any]]:
        np = self.np
        from PIL import Image

        for name in names:
            if name not in self.cameras:
                raise ValueError(f"the scene has {', '.join(self.cameras)}, not {name!r}")
        if self.robot is None:
            raise RuntimeError("frames need the running simulation: the server was not attached")
        images = self.driver.capture_png()             # the benchmark's own RGB capture: render only
        depth = self._render_depth(names)
        out = {}
        for name in names:
            rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(images[name]))).convert("RGB"), np.uint8)
            if depth[name].shape != rgb.shape[:2]:
                raise RuntimeError(f"{name}: depth {depth[name].shape} does not match the image {rgb.shape[:2]}")
            out[name] = {"rgb": rgb, "depth": depth[name] if self.depth_enabled[name] else None,
                         **self._calibration(self.cameras[name], self.resolutions[name])}
        return out

    def navigation(self) -> dict[str, Any] | None:
        """The benchmark's own read-only explored map for the control step the scene rests on, as its worker hands it to
        its agents: the top-down picture (PNG) and its metric metadata. It is the static geometry the head camera has
        revealed so far, with the robot's own position, heading and trajectory; no object, label or target. None where
        the scene has no map provider, or where the provider refuses this frame: it keeps one frame per control step
        and never rewinds, so a second read of the first step's frame is not answered."""
        provider = getattr(self.driver, "navigation", None)
        if provider is None or not callable(provider):
            return None
        now, step = self.session.clock.current_time, self.session.control_index
        row = {"episode_id": self.session.episode_id, "step": step, "time_s": float(now),
               "joints": {name: float(value) for name, value in self.driver.read_joints().items()},
               "base_state": self.driver.base_state()}
        try:
            packet = dict(provider(row))
        except ValueError as exc:                 # the provider's own rule, said as it is: the map is simply not given
            return {"unavailable": str(exc), "step": step}
        png = base64.b64decode(packet.pop("map_png"))
        packet["png"] = self.np.frombuffer(png, self.np.uint8)
        packet["step"] = step
        return packet

    def _render_depth(self, names: Sequence[str]) -> dict[str, Any]:
        """A second render pass at the frozen control boundary, as the benchmark's own capture does it."""
        np = self.np
        before = self.session.clock.current_time
        previous = self.settings.get("/app/player/playSimulations")
        self.settings.set("/app/player/playSimulations", False)
        try:
            self.rep.orchestrator.step(rt_subframes=1, pause_timeline=False, delta_time=0., wait_for_render=True)
            depth = {}
            for name in names:
                values = np.asarray(self.depth[name].get_data())
                depth[name] = np.ascontiguousarray(values[..., 0] if values.ndim == 3 else values, dtype=np.float32)
        finally:
            self.settings.set("/app/player/playSimulations", previous)
        if self.session.clock.current_time != before:
            raise RuntimeError("the depth render advanced physics")
        return depth

    def _calibration(self, path: str, size: Sequence[int]) -> dict[str, Any]:
        """Pinhole intrinsics of the camera prim and its optical frame in base_link (both read from the stage). The
        intrinsics follow the benchmark's own reading of these prims (focal length over aperture per axis, the frame
        centre as the principal point: its `HeadCamera` frame check and its navigation FOVs)."""
        np = self.np
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        camera = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
        width, height = int(size[0]), int(size[1])
        focal = float(camera.GetFocalLengthAttr().Get())
        aperture_w, aperture_h = float(camera.GetHorizontalApertureAttr().Get()), float(camera.GetVerticalApertureAttr().Get())
        offsets = (float(camera.GetHorizontalApertureOffsetAttr().Get() or 0.0),
                   float(camera.GetVerticalApertureOffsetAttr().Get() or 0.0))
        if not (focal > 0 and aperture_w > 0 and aperture_h > 0) or max(map(abs, offsets)) > 1e-9:
            raise RuntimeError(f"{path}: a camera with a shifted aperture or no optics is not supported")
        if path not in self._aspect_checked:
            self._aspect_checked.add(path)
            if abs(aperture_w / aperture_h - width / height) > 0.01 * (width / height):
                # then the renderer may keep one field of view and fit the other to the image: the first run has to
                # say which, against a point of known position (docs/harness.md)
                sys.stderr.write(f"scene_server: {path}: aperture aspect {aperture_w / aperture_h:.3f} differs from the "
                                 f"image aspect {width / height:.3f}; check the intrinsics against a known point\n")
        intrinsics = np.eye(3)
        intrinsics[0, 0], intrinsics[1, 1] = width * focal / aperture_w, height * focal / aperture_h
        intrinsics[0, 2], intrinsics[1, 2] = width / 2.0, height / 2.0
        base_world = self._world(cache, self.stage.GetPrimAtPath(BASE_LINK))
        camera_world = self._world(cache, self.stage.GetPrimAtPath(path))
        optical_world = camera_world @ np.diag([1.0, -1.0, -1.0, 1.0])   # a USD camera looks down -z with +y up
        return {"intrinsics": intrinsics, "optical_in_robot_base": np.linalg.inv(base_world) @ optical_world}

    def hand_geometry(self) -> dict[str, Any] | None:
        """Both hands' finger pads read off the stage, in each hand's TCP frame: where the pads are, how far apart at the
        jaw's present opening, and which TCP axis they close along. Host-only. Nothing here is verified before the first
        GPU run; the operator takes the calibration's tcp_offset_local_m, gripper.max_width_m and gripper.fingertip_depth_m
        from it (scripts/rab_scene_smoke.py reads the hand with the jaw open and shut and suggests the three), and checks
        the closing axis against the twin's (the TCP's x)."""
        if self.stage is None:
            return None
        np = self.np
        from pxr import Usd, UsdGeom

        try:
            measured = self.driver.read_joints()
            hands = {}
            for side, arm in (("l", "left"), ("r", "right")):
                tcp = self.stage.GetPrimAtPath(TCP_LINK.format(side=side))
                if not tcp:
                    continue
                cache = UsdGeom.XformCache()
                tcp_from_world = np.linalg.inv(self._world(cache, tcp))
                pads = {}
                for part in ("inner", "outer"):
                    prim = self.stage.GetPrimAtPath(PAD_MESH.format(side=side, part=part))
                    if not prim:
                        continue
                    local = self._mesh_points_in(cache, tcp_from_world, prim)     # the pad's vertices, in the TCP frame
                    if local is None:
                        continue
                    low, high = local.min(axis=0), local.max(axis=0)
                    pads[part] = {"centre_tcp_m": ((low + high) / 2).tolist(), "min_tcp_m": low.tolist(),
                                  "max_tcp_m": high.tolist(), "vertices": int(len(local))}
                if set(pads) != {"inner", "outer"}:
                    continue
                axis = np.asarray(pads["outer"]["centre_tcp_m"]) - np.asarray(pads["inner"]["centre_tcp_m"])
                separation = float(np.linalg.norm(axis))
                jaw = self.jaws[arm]
                low, high = self.driver.limits[jaw]
                hands[arm] = {
                    "jaw_open_fraction": float((measured[jaw] - low) / (high - low)), "pads": pads,
                    "closing_axis_tcp": (axis / separation).tolist() if separation > 1e-6 else None,
                    "pad_separation_m": separation,
                    "basis": "every vertex of the benchmark's pad meshes, in the TCP frame: a tight box along the hand's own axes"}
            return hands or None
        except Exception as exc:  # noqa: BLE001 - a reading the operator can do without; say so, do not fail the episode
            sys.stderr.write(f"scene_server: hand geometry unavailable ({type(exc).__name__}: {exc})\n")
            return None

    def _mesh_points_in(self, cache, frame_from_world, prim) -> Any:
        """Every vertex of the meshes under ``prim``, in the frame ``frame_from_world`` names (a column-vector matrix).
        The first GPU run took world-aligned boxes instead and read the same pad of the two hands 0.075 and 0.091 thick:
        as loose as each hand is turned from the world's axes."""
        import numpy as np
        from pxr import Usd, UsdGeom

        points = []
        for node in Usd.PrimRange(prim):
            if not node.IsA(UsdGeom.Mesh):
                continue
            vertices = node.GetAttribute("points").Get()
            if not vertices:
                continue
            xyz = np.array([[p[0], p[1], p[2], 1.0] for p in vertices], float)
            points.append((xyz @ (frame_from_world @ self._world(cache, node)).T)[:, :3])
        return np.concatenate(points) if points else None

    @staticmethod
    def _world(cache, prim) -> Any:
        import numpy as np

        rows = np.array([list(row) for row in cache.GetLocalToWorldTransform(prim)], float)  # p_world = p_local @ M
        return rows.T

    # ------------------------------------------------------------------ host-only
    def result(self) -> dict[str, Any]:
        """The benchmark's private result (status, success, scores), as plain data."""
        return json.loads(json.dumps(self.session.result(), default=str))

    @staticmethod
    def _rigid_body(prim):
        """The prim the simulator moves for `prim`: itself when it is a rigid body, else the first rigid body under it
        (the benchmark's objects are wrappers: `/World/RoomEpisode/Selected_book__000/Asset` is what moves). None for
        what never moves."""
        from pxr import Usd, UsdPhysics

        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
        for node in Usd.PrimRange(prim):
            if node.HasAPI(UsdPhysics.RigidBodyAPI):
                return node
        return None

    @staticmethod
    def _pose_of(transform) -> Any:
        """A body's [x, y, z, qx, qy, qz, qw] from the physics backend as a 4x4 in numpy's convention (p_world = P @ p)."""
        np = __import__("numpy")
        x, y, z, qx, qy, qz, qw = (float(value) for value in transform[:7])
        pose = np.eye(4)
        pose[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
        pose[:3, 3] = [x, y, z]
        return pose

    def objects(self) -> dict[str, Any]:
        """Host-only object truth for the Safety Suite: the named prims' world poses as the simulation has them, never
        served to the model.

        A prim the simulation moves is read from the physics backend: the pose of the rigid body that carries it. The
        stage is not where a moved object shows: the benchmark's objects are wrappers whose own transform is the one the
        launch wrote, and the simulator updates the body under it (the first full layout check read a wrapper and found
        every object exactly where it had been set, through contact and a closing jaw). What never moves (a bag on its
        station) is read from the stage."""
        objects = self._safety_objects()
        if not self.safety or not objects or self.stage is None:
            return {}    # the benchmark publishes no object truth; without a Safety Suite spec there is none
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        out, bodies = {}, []
        for role, path in objects.items():
            prim = self.stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError(f"safety objects: no prim at {path!r} ({role})")
            body = self._rigid_body(prim)
            if body is None:
                out[role] = {"path": path, "pose": self._world(cache, prim).tolist()}
            else:
                bodies.append((role, path, str(body.GetPath())))
        if bodies:
            names = [name for _, _, name in bodies]
            if self.object_view is None or names != self.object_bodies:
                self.object_view = self.simulation_view.create_rigid_body_view(names)
                self.object_bodies = names
            for (role, path, body), transform in zip(bodies, self.np.asarray(self.object_view.get_transforms())):
                out[role] = {"path": path, "body": body, "pose": self._pose_of(transform).tolist()}
        return out

    def handle(self, message: Mapping[str, Any]) -> Any:
        command = message.get("cmd")
        if command == "read":
            return self.state()
        if command == "step":
            return self.step(message.get("targets") or {}, message.get("base"), int(message.get("ticks", 1)),
                             message.get("trunk"))
        if command == "set_targets":
            self.held = self._command(message.get("targets") or {}, message.get("trunk"))
            return None
        if command == "navigate":
            return self.navigate(message.get("rows") or [])
        if command == "frames":
            return self.frames(message.get("names") or [])
        if command == "navigation":
            return self.navigation()
        if command == "result":
            return self.result()
        if command == "objects":
            return self.objects()
        if command == "hand":
            return self.hand_geometry()
        if command == "close":
            self.host.close()
            return self.result()
        raise ValueError(f"unknown command {command!r}")


_LOOP: Any = None
_PHYSICS_ONLY: Any = None


def _physics_only():
    """physics_only.py by path, once: the simulator without its renderer, for a node whose driver it crashes on."""
    global _PHYSICS_ONLY
    if _PHYSICS_ONLY is None:
        _PHYSICS_ONLY = _by_path("rab_physics_only", HERE / "physics_only.py")
    return _PHYSICS_ONLY


def _loop():
    """scene_loop.py by path, once: the harness is not installed in the benchmark's Python."""
    global _LOOP
    if _LOOP is None:
        _LOOP = _by_path("rab_scene_loop", HERE / "scene_loop.py")
    return _LOOP


def scene_serve(host, output_stream=None) -> None:
    """The benchmark's line loop, replaced: the same host, our lines. Returns when the harness closes the episode,
    whereupon ``execute_native`` goes on with the benchmark's own result, report and shutdown."""
    from robotagentbench.interfaces import mobile_base, robot_profiles as rp

    server = SceneServer(host, rp=rp, mobile_base=mobile_base)
    try:
        server.attach()
        if _OPTIONS.get("transport", "socket") == "stdio":
            # As the benchmark's own client reaches its worker: the harness's lines come on its stdin, the replies go on
            # the private pipe the benchmark kept of its stdout (native prints were sent to stderr). Binary frames on a
            # duplicate of that descriptor: the benchmark's text stream is not ours to use or to close.
            writer = getattr(output_stream, "output", output_stream)
            if writer is None:
                raise RuntimeError("the stdio transport needs the benchmark's output stream")
            _loop().serve_stdio(lambda: server, sys.stdin.buffer, _loop().FdWriter(writer.fileno()))
        else:
            _loop().listen(lambda: server)
    finally:
        server.cleanup()
        if not host.closed:          # as the benchmark's own serve does when its lines end: the episode is closed
            host.close()


def _native_output(runtime: Path, launch: Path) -> Path:
    """Where the benchmark lets this launch's owner write. Its own rule (``docker_workflow.output_root``): an owner's
    output stays in the owner's directory, which differs for short tasks, OpenEnd, Task Discovery and long tasks."""
    from uuid import uuid4

    from robotagentbench.example import runtime as configured
    from robotagentbench.model_examples.docker_workflow import output_root

    _, source, _ = configured(runtime)
    owner = output_root(source, json.loads(launch.read_text(encoding="utf-8")))
    return owner / f"{RUN_PREFIX}{uuid4().hex[:12]}"


def prune_run_cache(run) -> int:
    """The simulator's caches of a run whose process has ended; returns the bytes removed.

    The benchmark's GPU lease names ``<run>/cache`` the cache home (``XDG_CACHE_HOME``): decoded textures, cooked meshes,
    CUDA kernels. Every run regenerates them in its own fresh output, about 1.1 GB on the first full episodes, and nothing
    reads them once its process has gone. Left there, they filled the box's 26 GB runtime disk on 2026-12-10, and the
    episodes after the third failed to start with "No space left on device". The run's other files stay: the benchmark's
    report, its own frames, its log. Only a run directory of this server is touched, never a link."""
    run = Path(run)
    cache = run / "cache"
    if (not run.name.startswith(RUN_PREFIX) or run.is_symlink() or not run.is_dir()
            or cache.is_symlink() or not cache.is_dir()):
        return 0
    size = 0
    for root, _directories, files in os.walk(cache):
        for name in files:
            path = Path(root, name)
            if not path.is_symlink():
                size += path.lstat().st_size
    shutil.rmtree(cache)
    return size


def _sweep_run(lock: Path) -> None:
    """One run lock file of this host. A run that still holds it is alive and keeps everything; one whose process is
    gone has its caches pruned, and its lock file removed. A lock file that says nothing sensible is left where it is."""
    descriptor = -1
    try:
        descriptor = os.open(lock, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return                                      # held, or no locks here: the run is taken for alive
        with os.fdopen(descriptor, "r+", encoding="utf-8") as handle:
            descriptor = -1
            handle.seek(0)
            run = Path(json.loads(handle.read())["run"])
            if run.is_absolute():
                prune_run_cache(run)
        lock.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001 - one lock file that cannot be read or removed
        pass
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def approve_shared_gpu() -> None:
    """The benchmark admits a GPU only when it is free at an episode's start (no process, nothing in its memory), unless
    the operator approves a shared card: its own option, ``allow_shared_gpu``, which its native worker never sets. It is
    set here when the environment names ``ROBOTAGENTBENCH_ALLOW_SHARED_GPU=YES``: for a card that keeps a light kernel
    stream on it between two episodes (gpu-keepalive/burn.py), so that the platform does not read it as idle. What Isaac
    Sim then shares the card with is the operator's responsibility; the benchmark records the other processes."""
    import robotagentbench.simulation.worker as worker

    class SharedGpuOptions(worker.NativeRunOptions):
        def __init__(self, gpu: int, **rest) -> None:
            super().__init__(gpu, allow_shared_gpu=True, **rest)

    worker.NativeRunOptions = SharedGpuOptions     # what the native worker asks for its options by name


def _claim_run(lock_root: Path, run: Path) -> None:
    """Hold this run's lock for the life of the process, and prune the caches of this host's runs whose process is
    gone (a harness killed before it closed its episode). The lock is a file below the benchmark's lock root, locked
    with ``flock`` as the benchmark's own GPU lease is, and the kernel drops it when the process ends, however it
    ended. Only this host's lock files are swept: on a shared volume another host's ``flock`` need not be visible
    here, and its runs are alive. Best effort: nothing here stops an episode."""
    global _RUN_LOCK
    host = socket.gethostname().split(".")[0]
    locks = Path(lock_root) / RUN_LOCKS
    try:
        locks.mkdir(exist_ok=True)
        for stale in sorted(locks.glob(f"{host}-{RUN_PREFIX}*.lock")):
            _sweep_run(stale)
    except Exception as exc:  # noqa: BLE001 - the runs that ended before are left as they are
        sys.stderr.write(f"scene_server: the caches of earlier runs were not pruned ({type(exc).__name__}: {exc})\n")
    try:
        path = locks / f"{host}-{Path(run).name}.lock"
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(descriptor)
            path.unlink(missing_ok=True)                # no lock is held: a file that said otherwise gets this run swept
            raise
        lock = os.fdopen(descriptor, "r+", encoding="utf-8")
        lock.seek(0)
        lock.truncate()
        lock.write(json.dumps({"run": str(Path(run).resolve())}) + "\n")
        lock.flush()
        _RUN_LOCK = lock
    except Exception as exc:  # noqa: BLE001 - bookkeeping of the caches is never a reason to refuse an episode
        _RUN_LOCK = None
        sys.stderr.write(f"scene_server: the caches of this run will not be pruned automatically ({type(exc).__name__}: {exc})\n")


def _check_deployment(args) -> None:
    """In the benchmark's container, as its own ``enter`` does before its worker: the per-run caches prepared on the host
    are the ones of this image."""
    from robotagentbench.simulation import native_deployment as deployment

    verified = deployment.validate(args.runtime, args.deployment, image=args.image_id, sdk_site=deployment.SDK_ALIAS)
    baseline = deployment.verify_image_baseline(sdk_site=deployment.SDK_ALIAS, check_visible_sdk=True)
    if baseline != json.loads((verified["root"] / "image_baseline.json").read_text(encoding="utf-8")):
        raise ValueError("Native image baseline differs from prepared caches")


def loader_path(usd: Path, physx: Path) -> str:
    """The loader path of the simulator the handoff starts: the benchmark's USD and PhysX directories, and, where the
    environment asks for it (CAPTAIN_HIDE_NGX=1), an unusable ``libnvidia-ngx.so.1`` ahead of them. Isaac Sim 5.1's
    graphics plugin loads the driver's NGX library where the driver has one; on an H200 whose driver is newer than the
    R580 branch the simulator is validated on, that is where its renderer crashed the moment the app was ready (driver
    595.71.05, 2026-12-09). Where the driver has none (the RTX 4090 box, whose driver's graphics half was installed
    without NGX) the plugin logs "Failed to create NGX context" and the renderer runs. The dynamic loader stops at the
    first file of a name it finds and fails on an unusable one, so nothing of the driver's is touched: what the
    simulator then has is what the box has. scripts/rab_render_debug.py tries it on a node before it is trusted."""
    directories = [usd / "bin", physx / "bin"]
    if os.environ.get(HIDE_NGX_ENV) == "1":
        directory = Path(tempfile.gettempdir()) / "captain-without-ngx"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / NGX_LIBRARY).write_bytes(b"")
            directories.insert(0, directory)
        except OSError as exc:
            sys.stderr.write(f"scene_server: {HIDE_NGX_ENV} is set and {directory / NGX_LIBRARY} could not be made "
                             f"({exc}): the driver's NGX library is not kept from the simulator\n")
    return os.pathsep.join(str(directory) for directory in directories)


def _handoff(args, site: Path, usd: Path, physx: Path, package_root: Path) -> int:
    """The benchmark's dedicated native handoff (its ``native_worker.execute``): a fresh interpreter without site and
    inherited paths, the benchmark's native libraries first. It starts this file again instead of the benchmark's
    worker; port, token and robot directory travel in the environment."""
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "LD_AUDIT"):
        env.pop(key, None)
    env.update({HANDOFF_MARKER: str(site), "PYTHONDONTWRITEBYTECODE": "1",
                "LD_LIBRARY_PATH": loader_path(usd, physx),
                "PXR_AR_DEFAULT_SEARCH_PATH": str(site / "isaacsim" / "kit" / "mdl" / "core" / "Base")})
    script = Path(__file__).resolve()
    code = ("import runpy,sys;sys.path.insert(0," + repr(str(package_root)) + ");"
            "sys.argv=['robotagentbench-scene-server',*sys.argv[1:]];"
            + f"runpy.run_path({str(script)!r},run_name='__main__')")
    forwarded = ["--runtime", str(args.runtime), "--sdk-site", str(args.sdk_site), "--launch", str(args.launch),
                 "--output", str(args.output), "--lock-root", str(args.lock_root), "--gpu", str(args.gpu),
                 "--execute", "--wrist-force", args.wrist_force, "--transport", args.transport]
    if args.deployment is not None and args.image_id is not None:
        forwarded += ["--deployment", args.deployment, "--image-id", args.image_id]
    if args.robot_dir is not None:
        forwarded += ["--robot-dir", str(Path(args.robot_dir).resolve())]
    for item in args.input_root:
        forwarded += ["--input-root", str(item)]
    if args.public_input_binding is not None:
        forwarded += ["--public-input-binding", str(args.public_input_binding)]
    os.execve(sys.executable, [sys.executable, "-I", "-S", "-B", "-c", code, *forwarded], env)
    raise RuntimeError("the dedicated native handoff unexpectedly returned")


def _specialized(launch: Path) -> int | None:
    """The benchmark routes eleven tasks of its standalone catalog to owners of their own, which keep their own line
    loop (five failure-recovery tasks, four atomic-coffee tasks, the two cloth tasks): this server's replacement never
    runs for them. Say so before minutes of simulator start-up, from the benchmark's own routing, not a list here."""
    from robotagentbench.simulation.cloth_binding import TASK_NAMES as CLOTH_TASKS
    from robotagentbench.simulation.original_backend import ATOMIC_COFFEE_TASKS, RECOVERY_TASKS

    try:
        name = json.loads(launch.read_text(encoding="utf-8")).get("task_name")
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"scene_server: {launch} is not a readable prepared launch ({type(exc).__name__}: {exc})\n")
        return 2
    if name in set(RECOVERY_TASKS) | set(ATOMIC_COFFEE_TASKS) | set(CLOTH_TASKS):
        sys.stderr.write(f"{launch}: task {name!r} runs on one of the benchmark's task-specific owners, which keep "
                         "their own line loop; this scene server serves the tasks that go through the benchmark's "
                         "generic native execution\n")
        return 2
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RobotAgentBench scene server for CaPtain-Harness",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=Path, required=True, help="the benchmark's runtime.json")
    parser.add_argument("--sdk-site", type=Path, required=True, help="the benchmark's Isaac Sim SDK site")
    parser.add_argument("--launch", type=Path, required=True, help="a prepared launch of the benchmark")
    parser.add_argument("--output", type=Path, help="a fresh directory inside the benchmark's workspace; without it the "
                        "benchmark's own rule for the launch's owner places it")
    parser.add_argument("--lock-root", type=Path, required=True, help="the benchmark's shared GPU lock directory")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--input-root", type=Path, action="append", default=[])
    parser.add_argument("--public-input-binding", type=Path)
    parser.add_argument("--robot-dir", type=Path, help="the benchmark's robot model (scripts/rab_export_robot_model.py)")
    parser.add_argument("--wrist-force", choices=("joint_force", "none"), default="joint_force",
                        help="joint_force: read the force through each wrist joint (unverified on a real run); "
                             "none: report no wrist force")
    parser.add_argument("--transport", choices=("socket", "stdio"), default="socket",
                        help="socket: a loopback TCP port; stdio: this server's own stdin and stdout, as the benchmark's "
                             "agents reach its worker (its container has no network)")
    parser.add_argument("--deployment", help="in the benchmark's container, with --image-id: the per-run caches prepared "
                        "on the host, checked as its own worker does before it starts")
    parser.add_argument("--image-id", help="the container image's immutable id (sha256:...), with --deployment")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:       # as the benchmark's own worker: without --execute nothing starts
        print(json.dumps(dict(mode="describe", native_started=False, launch=str(args.launch), output=str(args.output)),
                         indent=2))
        return 0
    _OPTIONS["wrist_force"] = args.wrist_force
    _OPTIONS["launch"] = str(args.launch)     # what `init` is checked against: one server, one admitted launch
    if args.robot_dir is not None:
        os.environ[ROBOT_DIR_ENV] = str(Path(args.robot_dir).resolve())
    import robotagentbench
    from robotagentbench.example import sdk_paths

    if os.environ.get(HANDOFF_MARKER) is None:     # the interpreter the harness started only
        refused = _specialized(args.launch)        # refuse a task this server cannot serve before anything starts
        if refused is not None:
            return refused
        if args.output is None:
            args.output = _native_output(args.runtime, args.launch)
    _OPTIONS["output"] = str(args.output)
    site, usd, physx = sdk_paths(args.sdk_site)
    if os.environ.get(HANDOFF_MARKER) != str(site):
        return _handoff(args, site, usd, physx, Path(robotagentbench.__file__).resolve().parents[1])
    if os.environ.get(PHYSICS_ONLY_ENV, "") == "none":     # the node's driver crashes the renderer: physics alone
        _physics_only().install(site, usd, physx)
    # In the fresh interpreter the handoff started: the benchmark's own worker from here on, with our line loop
    # in place of the benchmark's (execute_native imports `serve` from this module after the simulation app is up).
    if args.deployment is not None or args.image_id is not None:
        if args.deployment is None or args.image_id is None:
            raise ValueError("--deployment and --image-id go together")
        _check_deployment(args)
    _claim_run(args.lock_root, args.output)     # this run's caches are pruned once its process has gone
    if os.environ.get(SHARED_GPU_ENV) == "YES":
        approve_shared_gpu()
    import robotagentbench.runtime.action_host as action_host

    action_host.serve = scene_serve
    from robotagentbench.model_examples import native_worker

    extra = {} if args.public_input_binding is None else dict(public_input_binding=args.public_input_binding)
    native_worker.execute(args.runtime, args.sdk_site, args.launch, args.output, args.lock_root, args.gpu,
                          input_roots=tuple(args.input_root), **extra)
    return 0     # not reached: the benchmark's worker ends the process itself


if __name__ == "__main__":
    raise SystemExit(main())
