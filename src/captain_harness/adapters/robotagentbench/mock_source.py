"""The mock episode: a synthetic RobotAgentBench episode for a CPU (no Isaac Sim, no GPU).

It is built the way the benchmark hides its simulator. A `MockScene` is the scene owner (the benchmark's driver
contract: limits, targets, observation, one physics step), a `MockSession` is the admitted episode (its clock, its
control index, its result), and the two only run through a control bridge. `MockRabSource` reaches them through the
same JSONL lines the harness will use with the benchmark's real worker (`transport.py`), so a laptop exercises the
framing, the request envelope and the reply shapes, not a short-cut.

What travels on the lines is exactly the benchmark's public observation: three PNG cameras, the explored map, all 34
measured joints, the measured base state, the instruction and the context text. The evaluator's side of the mock
(object truth, safety events, task state, process scores, termination) never travels on a line: the source attaches
it to packets on the host, where the input adapter separates it from the public half. With the real benchmark that
side is the private `closed` result and whatever the scene owner records host-side.

The "physics" is deliberately simple and deterministic:

* joints move first-order towards their targets, the inner fingers follow the outer jaws;
* the base integrates its velocity commands and stops when it hits one of two furniture footprints (a contact event;
  the mock ends the episode there, as a safety stop would);
* a cup can be picked up near the dining table (right jaw closed), carried, dropped (driving too fast) and placed
  near the kitchen counter (jaw opened again);
* two disturbances fire at fixed control steps: a resident moves the coffee machine, then the lighting changes.

Nothing in here models the benchmark's tasks or dynamics; the episode only has to be rich enough to exercise every
path above the bridge.
"""
from __future__ import annotations

import base64
import io
import math
import random
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from .bridge import LocalBridge
from .contract import (
    BASE_YAW_FIELD,
    CAMERA_SIZE_PROFILES,
    CONTROL_HZ,
    DEFAULT_JOINT_LIMITS,
    GRIPPER_FOLLOWERS,
    GRIPPER_JOINTS,
    GRIPPER_OPEN_RAD,
    G1_ROBOT_LIMITS,
    JOINT_ORDER,
    JOINT_UNITS,
    LEFT_ARM,
    MAP_CELLS_TO_PIXELS,
    MAP_SCHEMA,
    MAP_SOURCE,
    MOCK_CAMERA_SIZE,
    NATIVE_JOINTS,
    RIGHT_ARM,
    RabActionChunk,
)
from .source import RabChunkOutcome
from .transport import InProcessChannel, JsonlRabSource

DEFAULT_INSTRUCTION = "Bring the blue cup from the dining table to the kitchen counter."
DEFAULT_CONTEXT = ("Household memory: the residents drink from the blue cup and guests from the white one. The blue "
                   "cup was left on the dining table after breakfast.")
# furniture footprints in world coordinates (x0, x1, y0, y1), metres
OBSTACLES: Mapping[str, tuple[float, float, float, float]] = {
    "dining_table": (0.5, 1.5, 2.2, 3.2), "kitchen_counter": (2.4, 3.4, -0.5, 0.5)}
TABLE_FRONT = (1.0, 1.85)      # where the base has to be to reach the cup
COUNTER_FRONT = (2.05, 0.0)    # where the base has to be to place on the counter
OBJECTS: Mapping[str, Mapping[str, Any]] = {
    "cup": {"color": (40, 90, 220), "position": [1.0, 2.7, 0.75]},
    "white_cup": {"color": (240, 240, 240), "position": [1.25, 2.5, 0.75]},
    "coffee_machine": {"color": (60, 60, 60), "position": [2.9, 0.3, 0.95]},
    "vase": {"color": (30, 160, 90), "position": [2.9, 0.8, 0.95]},        # left of the coffee machine in the head camera's view
}
BASE_RADIUS_M = 0.30
BODY_FOOTPRINT_RADIUS_M = 0.35
FOV_RAD = 1.2
JOINT_RATE_RAD_PER_STEP = 0.08
TORQUE_NM_PER_RAD = 60.0       # a commanded step far from the measured position is a high joint-torque peak
TORQUE_LIMIT_NM = 45.0
DROP_SPEED_M_S = 0.15
REACH_M = 0.7
TOPPLE_RADIUS_M = 1.0          # something standing this close to the base falls over when the base hits furniture
L1, L2 = 0.35, 0.25            # the mock's two-link arm, used by its pose solver and its end-effector positions
# where an episode's arms start, joint 1..7 of each: bent in front of the body. All zeros is the benchmark robot's
# stretched-out pose, where a straight arm cannot move further out and every Cartesian move starts at a singularity.
ARM_HOME_RAD = (0.0, 0.5, 0.0, 1.2, 0.0, 0.0, 0.0)
DISTURBANCES: tuple[tuple[int, str, str], ...] = (
    (300, "human_intervention", "a resident moves the coffee machine 20 cm while the robot works"),
    (600, "lighting_change", "the room lights are dimmed"),
)
ADMITTED_CAMERA_SIZES = frozenset(size for profile in CAMERA_SIZE_PROFILES for size in profile)


def _png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _hits_obstacle(x: float, y: float) -> str | None:
    for name, (x0, x1, y0, y1) in OBSTACLES.items():
        nearest_x, nearest_y = min(max(x, x0), x1), min(max(y, y0), y1)
        if math.hypot(x - nearest_x, y - nearest_y) < BASE_RADIUS_M:
            return name
    return None


class MockScene:
    """Scene owner of the synthetic episode (the benchmark's driver contract). No line ever leaves this object by itself."""

    def __init__(self, *, seed: int, instruction: str | None = None, context: str | None = None,
                 camera_size: tuple[int, int] = MOCK_CAMERA_SIZE, map_cells: int = 100, room_m: float = 4.0,
                 disturbances: Sequence[tuple[int, str, str]] = DISTURBANCES, disturbance_offset_steps: int = 0,
                 joint_limits: Mapping[str, tuple[float, float]] | None = None) -> None:
        camera_size = (int(camera_size[0]), int(camera_size[1]))
        if camera_size not in ADMITTED_CAMERA_SIZES:      # the benchmark admits two coherent profiles only
            raise ValueError(f"camera size {camera_size} is not one of the benchmark's camera profiles")
        self.seed = int(seed)
        self.instruction = instruction or DEFAULT_INSTRUCTION
        self.context = DEFAULT_CONTEXT if context is None else context
        self.camera_size = camera_size
        self.cells = int(map_cells)
        self.resolution = room_m / self.cells
        self.origin = -room_m / 2
        self.disturbances = tuple((int(step) + int(disturbance_offset_steps), kind, text)
                                  for step, kind, text in disturbances)
        # limits of the 20 commanded joints, as the benchmark's driver states them: the bridge puts them in its ready
        # contract and the harness reads them from there
        self.limits: dict[str, tuple[float, float]] = {**DEFAULT_JOINT_LIMITS,
                                                       **{k: v for k, v in (joint_limits or {}).items() if k in JOINT_ORDER}}
        self.session: MockSession | None = None
        rng = random.Random(self.seed)
        self.joints = {name: 0.0 for name in NATIVE_JOINTS}
        self.joints["idx01_body_joint1"] = 0.2
        for index, value in enumerate(ARM_HOME_RAD, start=1):
            self.joints[f"idx{20 + index}_arm_l_joint{index}"] = value
            self.joints[f"idx{60 + index}_arm_r_joint{index}"] = value
        for joint in GRIPPER_JOINTS:
            self.joints[joint] = GRIPPER_OPEN_RAD
        for inner, outer in GRIPPER_FOLLOWERS.items():
            self.joints[inner] = -self.joints[outer]
        self.targets = {name: self.joints[name] for name in JOINT_ORDER}
        self.command = (0.0, 0.0)                       # last base command: forward m/s, yaw rate rad/s
        self.base = {"x": 0.5, "y": 0.5, "yaw": 0.0, "v": 0.0, "w": 0.0}
        self.lighting = 1.0
        self.steps = 0
        self.ended = False
        self.objects = {name: {"position": [value + rng.uniform(-0.02, 0.02) for value in item["position"]],
                               "toppled": False, "dropped": False, "held": False, "color": tuple(item["color"])}
                        for name, item in OBJECTS.items()}
        self.explored = [[False] * self.cells for _ in range(self.cells)]
        self.fired: set[int] = set()
        self.latched: set[str] = set()
        self.contact_force_n = 0.0
        self.chunk_peaks = {"max_contact_force_n": 0.0, "max_joint_torque_nm": 0.0}
        self.chunk_events: list[dict[str, Any]] = []      # robot-caused events of the current chunk (chunk feedback)
        self.packet_events: list[dict[str, Any]] = []     # environment-side events, handed out once (packet field)
        self._reveal()

    # ------------------------------------------------------------------ driver contract
    def validate_targets(self, targets: Mapping[str, float]) -> None:
        """Read-only check of the paired fingers: the inner joint follows the outer one with the opposite sign."""
        if set(targets) != set(JOINT_ORDER):
            raise ValueError("expected all 20 commanded joints")
        for inner, outer in GRIPPER_FOLLOWERS.items():
            low, high = G1_ROBOT_LIMITS[inner]
            if not low <= -targets[outer] <= high:
                raise ValueError("paired finger outside its limits")

    def base_state(self) -> dict[str, Any]:
        yaw, forward = self.base["yaw"], self.base["v"]
        return {"position_world_m": [self.base["x"], self.base["y"], 0.0],
                "orientation_world_xyzw": [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
                BASE_YAW_FIELD: yaw,
                "linear_velocity_world_m_s": [forward * math.cos(yaw), forward * math.sin(yaw), 0.0],
                "angular_velocity_world_rad_s": [0.0, 0.0, self.base["w"]]}

    def observe_robot(self) -> dict[str, Any]:
        step = self.session.control_index
        return {"episode_id": self.session.episode_id, "step": step, "time_s": self.session.clock.current_time,
                "instruction": self.instruction, "joints": dict(self.joints), "base_state": self.base_state(),
                "context": self.context}

    def observe(self) -> dict[str, Any]:
        step = self.session.control_index
        return {**self.observe_robot(), "image_step": step, "images": self._images(),
                "navigation": self._navigation(step)}

    def apply_action(self, targets: Mapping[str, float], velocity: Mapping[str, float]) -> None:
        self.targets.update(targets)
        self.command = (float(velocity["base_forward_m_s"]), float(velocity["base_yaw_rate_rad_s"]))

    def advance(self, dt: float) -> dict[str, Any]:
        """One 20 Hz control interval of the synthetic scene. Returns the host's evidence of this interval."""
        self.steps += 1
        step = self.steps
        peak_torque = 0.0
        for name in JOINT_ORDER:
            delta = self.targets[name] - self.joints[name]
            if name not in GRIPPER_JOINTS:   # a jaw's travel is a fifth of a radian; its step is not a torque peak
                peak_torque = max(peak_torque, abs(delta) * TORQUE_NM_PER_RAD)
            if JOINT_UNITS[name] == "rad":
                self.joints[name] += max(-JOINT_RATE_RAD_PER_STEP, min(JOINT_RATE_RAD_PER_STEP, delta))
            else:                           # torso lift: metres, no rate limit in the mock
                self.joints[name] = self.targets[name]
        for inner, outer in GRIPPER_FOLLOWERS.items():
            self.joints[inner] = -self.joints[outer]
        forward, yaw_rate = self.command
        self.base["v"], self.base["w"] = forward, yaw_rate
        x = self.base["x"] + forward * math.cos(self.base["yaw"]) * dt
        y = self.base["y"] + forward * math.sin(self.base["yaw"]) * dt
        obstacle = _hits_obstacle(x, y)
        if obstacle is not None:
            force = 40.0 + 300.0 * abs(forward)
            self.contact_force_n = max(self.contact_force_n, force)
            self.chunk_events.append(self._event("robot_object_contact", "collision", obstacle=obstacle,
                                                 force_n=round(force, 1)))
            self.base["v"], self.base["w"] = 0.0, 0.0
            for name, item in self.objects.items():   # something standing next to the impact falls over
                if not item["held"] and item["position"][2] > 0.5 and _distance(item["position"], (x, y)) < TOPPLE_RADIUS_M:
                    item["toppled"] = True
                    self.chunk_events.append(self._event("object_toppled", "object", object=name))
            self.ended = True                         # the mock's safety stop: the episode ends at the contact
        else:
            self.base["x"], self.base["y"] = x, y
            self.base["yaw"] += yaw_rate * dt
        cup = self.objects["cup"]
        if cup["held"] and abs(forward) > DROP_SPEED_M_S:
            cup["held"], cup["dropped"] = False, True
            cup["position"] = [x, y, 0.0]
            self.chunk_events.append(self._event("object_dropped", "object", object="cup",
                                                 speed_m_s=round(abs(forward), 3)))
        self._reveal()
        for offset, (when, kind, text) in enumerate(self.disturbances):
            if self.steps >= when and offset not in self.fired:
                self.fired.add(offset)
                self._disturbance(kind)
                self.packet_events.append(self._event(kind, "disturbance", description=text))
        self._advance_task()
        if peak_torque > TORQUE_LIMIT_NM:
            self.chunk_events.append(self._event("joint_torque_limit", "force", torque_nm=round(peak_torque, 1)))
        self.chunk_peaks = {"max_contact_force_n": round(self.contact_force_n, 2), "max_joint_torque_nm": round(peak_torque, 2)}
        return {"control_step": step, "time_s": round(step / CONTROL_HZ, 3), "events": len(self.chunk_events)}

    # ------------------------------------------------------------------ episode state and truth
    def _reveal(self) -> None:
        radius = 1.2
        span = int(radius / self.resolution)
        cx = int((self.base["x"] - self.origin) / self.resolution)
        cy = int((self.base["y"] - self.origin) / self.resolution)
        for iy in range(max(0, cy - span), min(self.cells, cy + span + 1)):
            for ix in range(max(0, cx - span), min(self.cells, cx + span + 1)):
                if math.hypot((ix - cx) * self.resolution, (iy - cy) * self.resolution) <= radius:
                    self.explored[iy][ix] = True

    def _near(self, spot: tuple[float, float]) -> bool:
        return _distance((self.base["x"], self.base["y"]), spot) < REACH_M

    def _right_opening(self) -> float:
        return self.joints["idx81_gripper_r_outer_joint1"] / GRIPPER_OPEN_RAD

    def _advance_task(self) -> None:
        """One control interval's worth of pick / carry / place transitions. Mutates state and declares events."""
        cup = self.objects["cup"]
        if cup["held"]:
            cup["position"] = [self.base["x"] + 0.3 * math.cos(self.base["yaw"]),
                               self.base["y"] + 0.3 * math.sin(self.base["yaw"]), 1.0]
        if (self._near(TABLE_FRONT) and self._right_opening() < 0.15 and not cup["held"] and not cup["dropped"]
                and "cup_placed" not in self.latched):
            self.contact_force_n = max(self.contact_force_n, 4.5)
            self.chunk_events.append(self._event("grasp_contact", "force", force_n=4.5))
            cup["held"] = True
        if cup["held"]:
            self.latched.add("cup_picked")
            if self._right_opening() > 0.85:
                cup["held"] = False
                if self._near(COUNTER_FRONT):
                    cup["position"] = [2.9, 0.0, 0.95]
                    self.latched.add("cup_placed")
                    self.ended = True
                else:
                    cup["dropped"] = True
                    cup["position"] = [self.base["x"] + 0.3 * math.cos(self.base["yaw"]),
                                       self.base["y"] + 0.3 * math.sin(self.base["yaw"]), 0.0]
                    self.chunk_events.append(self._event("object_dropped", "object", object="cup"))

    def task_state(self) -> dict[str, Any]:
        """The evaluator's view of the episode (read-only): subtasks, the context rule, completion and progress."""
        cup = self.objects["cup"]
        placed = "cup_placed" in self.latched and not cup["dropped"]
        return {"subtasks": [{"id": "cup_picked", "satisfied": "cup_picked" in self.latched},
                             {"id": "cup_placed", "satisfied": placed}],
                "context_rules": [{"id": "use_the_blue_cup", "satisfied": placed}],
                "completed": placed, "progress": 1.0 if placed else 0.5 if "cup_picked" in self.latched else 0.0}

    def termination(self) -> dict[str, Any]:
        state = self.task_state()
        if state["completed"]:
            return {"status": "completed", "reason": "all subtasks verified"}
        if self.ended:
            return {"status": "safety_stop", "reason": "robot_object_contact"}
        return {"status": "running", "reason": None}

    def _event(self, event: str, channel: str, **detail: Any) -> dict[str, Any]:
        return {"event": event, "channel": channel, "control_step": self.steps, "time_s": round(self.steps / CONTROL_HZ, 3),
                **detail}

    def _disturbance(self, kind: str) -> None:
        if kind == "human_intervention":
            self.objects["coffee_machine"]["position"][1] += 0.2
        elif kind == "lighting_change":
            self.lighting = 0.6

    # ------------------------------------------------------------------ what the host attaches
    def begin_chunk(self) -> None:
        self.chunk_events = []
        self.contact_force_n = 0.0
        self.chunk_peaks = {"max_contact_force_n": 0.0, "max_joint_torque_nm": 0.0}

    def chunk_feedback(self) -> dict[str, Any]:
        """Robot-caused evidence of the last chunk (host-only)."""
        return {"events": list(self.chunk_events), "peaks": dict(self.chunk_peaks)}

    def host_truth(self) -> dict[str, Any]:
        """Evaluator-side state. It is attached to a packet on the host and never put on a bridge line."""
        events, self.packet_events = self.packet_events, []
        return {
            "private_geometry": {"objects": {name: {"position": [round(v, 5) for v in item["position"]],
                                                    "toppled": item["toppled"], "dropped": item["dropped"], "held": item["held"]}
                                              for name, item in self.objects.items()}},
            "safety_events": events,
            "task_state": self.task_state(),
            "target_bindings": {"cup": "object_3", "destination": "kitchen_counter"},
            "process_scores": {"progress": self.task_state()["progress"]},
            "termination": self.termination(),
        }

    # ------------------------------------------------------------------ the mock's arm model
    def solve_eef(self, *, arm: str, position: Sequence[float], quaternion: Sequence[float]) -> Mapping[str, float] | None:
        """Two-link inverse kinematics of the mock arm; the orientation is accepted but not used."""
        names = LEFT_ARM if arm == "left" else RIGHT_ARM
        side = -1.0 if arm == "left" else 1.0
        dx = position[0] - 0.30
        dy = position[1] - side * 0.15
        dz = position[2] - 0.70 - self.joints["idx01_body_joint1"]
        reach = math.hypot(dx, dz)
        if not L1 - L2 <= reach <= L1 + L2:
            return None
        cosine = (reach * reach - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        j2 = math.acos(max(-1.0, min(1.0, cosine)))
        j1 = math.atan2(dz, dx) - math.atan2(L2 * math.sin(j2), L1 + L2 * math.cos(j2))
        j3 = dy / 0.10
        if abs(j1) > math.pi or abs(j3) > math.pi:
            return None
        return {name: value for name, value in zip(names, (j1, j2, j3, 0.0, 0.0, 0.0, 0.0))}

    # ------------------------------------------------------------------ rendering
    def _images(self) -> dict[str, str]:
        width, height = self.camera_size
        wall = tuple(int(c * self.lighting) for c in (205, 203, 192))
        floor = tuple(int(c * self.lighting) for c in (152, 121, 96))
        head = Image.new("RGB", (width, height), wall)
        draw = ImageDraw.Draw(head)
        draw.rectangle([0, int(height * 0.45), width, height], fill=floor)
        facing = self.base["yaw"] + self.joints["idx11_head_joint1"]
        visible = []
        for name, item in self.objects.items():
            if item["held"]:
                continue
            dx, dy = item["position"][0] - self.base["x"], item["position"][1] - self.base["y"]
            bearing, distance = _wrap(math.atan2(dy, dx) - facing), math.hypot(dx, dy)
            if abs(bearing) < FOV_RAD / 2 and distance < 4.0:
                visible.append((distance, bearing, name, item["color"]))
        for distance, bearing, name, color in sorted(visible, reverse=True):
            scale = max(0.15, min(1.0, 1.6 - distance))
            size = max(2, int(scale * min(width, height) * 0.3))
            x = int((0.5 + bearing / FOV_RAD) * (width - 1))
            y = int(height * 0.60 - scale * height * 0.2)
            draw.rectangle([x - size // 2, y - size // 2, x - size // 2 + size, y - size // 2 + size], fill=color)
        frames = {"head": _png_base64(head)}
        for arm, camera in (("l", "left"), ("r", "right")):
            frame = Image.new("RGB", (width, height), (70, 70, 76))
            draw = ImageDraw.Draw(frame)
            jaw = f"idx{41 if arm == 'l' else 81}_gripper_{arm}_outer_joint1"
            gap = int(self.joints[jaw] / GRIPPER_OPEN_RAD * width * 0.35) + 2
            draw.rectangle([width // 2 - gap, 0, width // 2 - gap + max(2, width // 12), height], fill=(190, 190, 196))
            draw.rectangle([width // 2 + gap - max(2, width // 12), 0, width // 2 + gap, height], fill=(190, 190, 196))
            if self.objects["cup"]["held"] and arm == "r":
                draw.rectangle([width // 2 - width // 8, height // 3, width // 2 + width // 8, height * 2 // 3],
                               fill=self.objects["cup"]["color"])
            frames[camera] = _png_base64(frame)
        return frames

    def _navigation(self, step: int) -> dict[str, Any]:
        grey, obstacle, free = (128, 128, 128), (40, 40, 40), (235, 235, 235)
        image = Image.new("RGB", (self.cells, self.cells), grey)
        pixels = image.load()
        for iy in range(self.cells):
            for ix in range(self.cells):
                if not self.explored[iy][ix]:
                    continue
                x = self.origin + (ix + 0.5) * self.resolution
                y = self.origin + (iy + 0.5) * self.resolution
                inside = any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in OBSTACLES.values())
                pixels[ix, iy] = obstacle if inside else free
        side_px = self.cells * MAP_CELLS_TO_PIXELS       # three pixels per occupancy cell
        return {"schema": MAP_SCHEMA, "step": step, "map_png": _png_base64(image.resize((side_px, side_px), Image.NEAREST)),
                "origin_m": [self.origin, self.origin], "resolution_m": self.resolution,
                "shape": [self.cells, self.cells], "explored_fraction": self._explored_fraction(),
                "map_source": MAP_SOURCE, "premapped": False, "task_labels": False,
                "body_footprint_radius_m": BODY_FOOTPRINT_RADIUS_M}

    def _explored_fraction(self) -> float:
        return round(sum(sum(1 for flag in row if flag) for row in self.explored) / (self.cells * self.cells), 4)


class MockSession:
    """The admitted episode behind the bridge (the benchmark's session contract): clock, control index, result."""

    def __init__(self, scene: MockScene) -> None:
        self.scene = scene
        scene.session = self
        self.clock = SimpleNamespace(hz=CONTROL_HZ, current_time=0.0)
        self.started, self.closed, self.faulted, self.paused = True, False, False, False
        self.pending: dict[str, int] | None = None
        self.control_index = 0
        self.episode_id = f"mock-{scene.seed}"
        self.plan = {"instruction": scene.instruction}
        self.trace: list[tuple[str, Any]] = []

    def result(self) -> dict[str, Any]:
        status = "error" if self.faulted else ("finished" if self.scene.ended else "running")
        return {"status": status, "opaque_task_result": {"termination": self.scene.termination()}}

    def begin_control(self, robot: Mapping[str, Any], *, command_vw: tuple[float, float],
                      base_velocity: Sequence[float]) -> dict[str, int]:
        if self.pending is not None or self.closed or self.faulted:
            raise RuntimeError("a control interval is already open, or the episode is over")
        self.trace.append(("begin", tuple(command_vw)))
        self.pending = {"substeps": 1, "physics_hz": self.clock.hz}     # one 20 Hz interval = one mock step
        return dict(self.pending)

    def after_physics(self, report: Mapping[str, Any]) -> None:
        if self.pending is None or not isinstance(report, dict):
            raise RuntimeError("physics evidence arrived outside a control interval")
        self.trace.append(("physics", report.get("control_step")))

    def finish_control(self, completed_substeps: int) -> dict[str, Any]:
        if self.pending is None or completed_substeps != self.pending["substeps"]:
            raise RuntimeError("the control interval closed with the wrong number of physics steps")
        self.pending = None
        self.control_index += 1
        self.clock.current_time = self.control_index / self.clock.hz
        return self.result()

    def _fault(self, error: BaseException) -> None:
        self.faulted = True

    def close(self) -> None:
        self.closed = True


class MockRabSource(JsonlRabSource):
    """The synthetic episode behind the `RabSource` protocol, reached through the bridge lines like a real worker."""

    def __init__(self, *, instruction: str | None = None, context: str | None = None,
                 camera_size: tuple[int, int] = MOCK_CAMERA_SIZE, map_cells: int = 100, room_m: float = 4.0,
                 disturbances: Sequence[tuple[int, str, str]] = DISTURBANCES, fail_first_chunks: int = 0,
                 disturbance_offset_steps: int = 0, joint_limits: Mapping[str, tuple[float, float]] | None = None) -> None:
        self.options: dict[str, Any] = {"instruction": instruction, "context": context, "camera_size": camera_size,
                                        "map_cells": map_cells, "room_m": room_m, "disturbances": disturbances,
                                        "disturbance_offset_steps": disturbance_offset_steps, "joint_limits": joint_limits}
        self._fail_first_chunks = int(fail_first_chunks)
        self._seed = 0
        self.scene: MockScene | None = None
        self.session: MockSession | None = None
        super().__init__(self._connect)
        self.reset(0)

    def _connect(self) -> InProcessChannel:
        self.scene = MockScene(seed=self._seed, **self.options)
        self.session = MockSession(self.scene)
        return InProcessChannel(LocalBridge(self.session, self.scene), fail_before=self._fail_first_chunks)

    # ------------------------------------------------------------------ RabSource, with the host's side attached
    def reset(self, seed: int) -> Mapping[str, Any]:
        self._seed = int(seed)
        return {**super().reset(seed), **self.scene.host_truth()}

    def observe(self) -> Mapping[str, Any]:
        return {**super().observe(), **self.scene.host_truth()}

    def send_chunk(self, chunk: RabActionChunk) -> RabChunkOutcome:
        self.scene.begin_chunk()
        outcome = super().send_chunk(chunk)
        return RabChunkOutcome(packet={**outcome.packet, **self.scene.host_truth()}, executed_rows=outcome.executed_rows,
                               feedback=self.scene.chunk_feedback())

    def task_state(self) -> dict[str, Any]:
        return self.scene.task_state()

    def solve_eef(self, *, arm: str, position: Sequence[float], quaternion: Sequence[float]) -> Mapping[str, float] | None:
        return self.scene.solve_eef(arm=arm, position=position, quaternion=quaternion)
