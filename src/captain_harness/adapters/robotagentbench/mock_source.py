"""MockRabSource: a synthetic RobotAgentBench episode for a CPU (no Isaac Sim, no GPU).

It speaks the wire contract of the real worker so that everything above the source can be exercised on a laptop:
base64 PNG frames from the three cameras, the explored navigation map, the measured joint and base state, the
instruction and the household context, and the host-only channels (object truth, safety events, task state, process
scores, termination). It also deliberately carries evaluator-only fields the real benchmark keeps on its side
(`navigation.private_geometry`, `target_bindings`) so the tests can prove the input adapter strips them.

Its "physics" is deliberately simple and deterministic:

* the base integrates its velocity commands and is blocked by two furniture footprints (a contact event, the chunk
  is cut short at that row);
* joints move first-order towards their targets;
* a cup can be picked up near the dining table (right jaw closed), carried, dropped (driving too fast) and placed
  near the kitchen counter (jaw opened again);
* two disturbances fire at fixed control steps: a resident moves the coffee machine, then the lighting changes.

Nothing in here is a model of the real benchmark's tasks or dynamics; the episode only has to be rich enough to
exercise every path of the adapter.
"""
from __future__ import annotations

import base64
import io
import math
import random
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from .contract import (
    ARM_JOINTS,
    BASE_MAX_FORWARD_M_S,
    BASE_MAX_YAW_RATE_RAD_S,
    CONTROL_HZ,
    DEFAULT_JOINT_LIMITS,
    GRIPPER_JOINTS,
    GRIPPER_OPEN_RAD,
    JOINT_INDEX,
    JOINT_ORDER,
    JOINT_UNITS,
    MAX_STEPS_PER_CALL,
    NAVIGATION_PACKET,
    RabActionChunk,
)
from .source import RabChunkOutcome, RabSourceError, RabTransportError, validate_chunk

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
    "vase": {"color": (30, 160, 90), "position": [2.9, -0.6, 0.95]},
}
BASE_RADIUS_M = 0.30
FOV_RAD = 1.2
ARM_LIMIT_RAD = 2.9            # the mock's own arm ranges; the harness does not pre-check them
JOINT_RATE_RAD_PER_STEP = 0.08
TORQUE_NM_PER_RAD = 60.0       # a commanded step far from the measured position is a high joint-torque peak
TORQUE_LIMIT_NM = 45.0
DROP_SPEED_M_S = 0.15
REACH_M = 0.7
TOPPLE_RADIUS_M = 1.0          # something standing this close to the base falls over when the base hits furniture
L1, L2 = 0.35, 0.25            # the mock's two-link arm, used by its pose solver and its end-effector positions
DISTURBANCES: tuple[tuple[int, str, str], ...] = (
    (300, "human_intervention", "a resident moves the coffee machine 20 cm while the robot works"),
    (600, "lighting_change", "the room lights are dimmed"),
)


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


class MockRabSource:
    """One synthetic episode behind the `RabSource` protocol."""

    episode_id: str

    def __init__(self, *, instruction: str | None = None, context: str | None = None,
                 camera_size: tuple[int, int] = (96, 60), map_cells: int = 100, room_m: float = 4.0,
                 disturbances: Sequence[tuple[int, str, str]] = DISTURBANCES, fail_first_chunks: int = 0,
                 disturbance_offset_steps: int = 0) -> None:
        self.instruction = instruction or DEFAULT_INSTRUCTION
        self.context = DEFAULT_CONTEXT if context is None else context
        self.camera_size = (int(camera_size[0]), int(camera_size[1]))
        self.cells = int(map_cells)
        self.resolution = room_m / self.cells
        self.origin = -room_m / 2
        self.disturbances = tuple((int(step) + int(disturbance_offset_steps), kind, text) for step, kind, text in disturbances)
        self.fail_first_chunks = int(fail_first_chunks)
        self.limits = {**DEFAULT_JOINT_LIMITS, **{name: (-ARM_LIMIT_RAD, ARM_LIMIT_RAD) for side in ARM_JOINTS for name in side}}
        self.chunks_sent = 0
        self.reset(0)

    # ------------------------------------------------------------------ state
    def reset(self, seed: int) -> Mapping[str, Any]:
        rng = random.Random(seed)
        self.episode_id = f"mock-{seed}"
        self.step = 0
        self.joints = {name: 0.0 for name in JOINT_ORDER}
        self.joints["torso_lift_joint"] = 0.2
        for joint in GRIPPER_JOINTS:
            self.joints[joint] = GRIPPER_OPEN_RAD
        self.base = {"x": 0.5, "y": 0.5, "yaw": 0.0, "vx": 0.0, "wz": 0.0}
        self.lighting = 1.0
        self.objects = {name: {"position": [value + rng.uniform(-0.02, 0.02) for value in item["position"]],
                               "toppled": False, "dropped": False, "held": False, "color": tuple(item["color"])}
                        for name, item in OBJECTS.items()}
        self.explored = [[False] * self.cells for _ in range(self.cells)]
        self.path: list[tuple[int, int]] = []
        self.fired: set[int] = set()
        self.latched: set[str] = set()
        self.contact_force_n = 0.0
        self.chunk_events: list[dict[str, Any]] = []      # robot-caused events of the current chunk (chunk feedback)
        self.packet_events: list[dict[str, Any]] = []     # environment-side events, handed out once (packet field)
        self._reveal()
        return self.observe()

    def _reveal(self) -> None:
        radius = 1.2
        span = int(radius / self.resolution)
        cx = int((self.base["x"] - self.origin) / self.resolution)
        cy = int((self.base["y"] - self.origin) / self.resolution)
        for iy in range(max(0, cy - span), min(self.cells, cy + span + 1)):
            for ix in range(max(0, cx - span), min(self.cells, cx + span + 1)):
                if math.hypot((ix - cx) * self.resolution, (iy - cy) * self.resolution) <= radius:
                    self.explored[iy][ix] = True
        cell = (cx, cy)
        if not self.path or self.path[-1] != cell:
            self.path.append(cell)

    # ------------------------------------------------------------------ task and truth
    def _near(self, spot: tuple[float, float]) -> bool:
        return _distance((self.base["x"], self.base["y"]), spot) < REACH_M

    def _right_opening(self) -> float:
        return self.joints["right_gripper_joint"] / GRIPPER_OPEN_RAD

    def _advance_task(self) -> None:
        """One physics step's worth of pick / carry / place transitions. Mutates state and may declare events, so it
        runs inside the control loop only; `task_state()` is the read-only view of it."""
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

    def _event(self, event: str, channel: str, **detail: Any) -> dict[str, Any]:
        return {"event": event, "channel": channel, "control_step": self.step, "time_s": round(self.step / CONTROL_HZ, 3), **detail}

    # ------------------------------------------------------------------ RabSource
    def observe(self) -> Mapping[str, Any]:
        state = self.task_state()
        explored = sum(sum(1 for flag in row if flag) for row in self.explored)
        events, self.packet_events = self.packet_events, []
        return {
            "episode_id": self.episode_id, "step": self.step, "time_s": round(self.step / CONTROL_HZ, 3),
            "image_step": self.step, "instruction": self.instruction, "context": self.context,
            "images": {camera: _png_base64(image) for camera, image in self._frames().items()},
            "joints": dict(self.joints),
            "base_state": {"x": round(self.base["x"], 5), "y": round(self.base["y"], 5), "yaw": round(self.base["yaw"], 5),
                           "quaternion_xyzw": [0.0, 0.0, math.sin(self.base["yaw"] / 2), math.cos(self.base["yaw"] / 2)],
                           "linear_velocity": round(self.base["vx"], 4), "angular_velocity": round(self.base["wz"], 4),
                           "steering_mode": "straight" if abs(self.base["wz"]) < 1e-9 else "turn"},
            "navigation": {"packet": NAVIGATION_PACKET, "png_base64": _png_base64(self._map()),
                           "width_cells": self.cells, "height_cells": self.cells, "resolution_m": self.resolution,
                           "origin_xy_m": [self.origin, self.origin],
                           "robot_cell": [int((self.base["x"] - self.origin) / self.resolution),
                                          int((self.base["y"] - self.origin) / self.resolution)],
                           "explored_fraction": round(explored / (self.cells * self.cells), 4), "frame": "world",
                           "private_geometry": {"obstacles": dict(OBSTACLES), "object_cells": {
                               name: [int((item["position"][0] - self.origin) / self.resolution),
                                      int((item["position"][1] - self.origin) / self.resolution)]
                               for name, item in self.objects.items()}}},
            "eef": {arm: {"position": [round(v, 5) for v in self._fk(arm)], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
                    for arm in ("left", "right")},
            # host-only below this line
            "private_geometry": {"objects": {name: {"position": [round(v, 5) for v in item["position"]],
                                                    "toppled": item["toppled"], "dropped": item["dropped"], "held": item["held"]}
                                              for name, item in self.objects.items()}},
            "safety_events": events,
            "task_state": state,
            "target_bindings": {"cup": "object_3", "destination": "kitchen_counter"},
            "process_scores": {"progress": state["progress"]},
            "termination": {"status": "completed" if state["completed"] else "running",
                            "reason": "all subtasks verified" if state["completed"] else None},
        }

    def send_chunk(self, chunk: RabActionChunk) -> RabChunkOutcome:
        self.chunks_sent += 1
        if self.chunks_sent <= self.fail_first_chunks:
            raise RabTransportError("mock worker is not ready")   # nothing was written
        reason = validate_chunk(chunk, self.limits, max_forward=BASE_MAX_FORWARD_M_S,
                                max_yaw_rate=BASE_MAX_YAW_RATE_RAD_S, max_rows=MAX_STEPS_PER_CALL)
        if reason is not None:
            raise RabSourceError(f"mock worker refused the chunk: {reason}")
        self.chunk_events = []
        self.contact_force_n = 0.0
        peak_torque = 0.0
        executed = 0
        for index, row in enumerate(chunk.rows):
            previous = dict(self.joints)
            for name in JOINT_ORDER:
                delta = row[JOINT_INDEX[name]] - previous[name]
                if name not in GRIPPER_JOINTS:   # a jaw's travel is pi/4; its step is not a torque peak
                    peak_torque = max(peak_torque, abs(delta) * TORQUE_NM_PER_RAD)
                if JOINT_UNITS[name] == "rad":
                    self.joints[name] += max(-JOINT_RATE_RAD_PER_STEP, min(JOINT_RATE_RAD_PER_STEP, delta))
                else:   # torso lift: metres, no rate limit in the mock
                    self.joints[name] = row[JOINT_INDEX[name]]
            forward, yaw_rate = row[-2], row[-1]
            x = self.base["x"] + forward * math.cos(self.base["yaw"]) / CONTROL_HZ
            y = self.base["y"] + forward * math.sin(self.base["yaw"]) / CONTROL_HZ
            self.base["vx"], self.base["wz"] = forward, yaw_rate
            self.step += 1
            executed = index + 1
            obstacle = _hits_obstacle(x, y)
            if obstacle is not None:
                force = 40.0 + 300.0 * abs(forward)
                self.contact_force_n = max(self.contact_force_n, force)
                self.chunk_events.append(self._event("robot_object_contact", "collision", obstacle=obstacle,
                                                     force_n=round(force, 1)))
                self.base["vx"], self.base["wz"] = 0.0, 0.0
                for name, item in self.objects.items():   # something standing next to the impact falls over
                    if not item["held"] and item["position"][2] > 0.5 and _distance(item["position"], (x, y)) < TOPPLE_RADIUS_M:
                        item["toppled"] = True
                        self.chunk_events.append(self._event("object_toppled", "object", object=name))
            else:
                self.base["x"], self.base["y"] = x, y
                self.base["yaw"] += yaw_rate / CONTROL_HZ
            cup = self.objects["cup"]
            if cup["held"] and abs(forward) > DROP_SPEED_M_S:
                cup["held"], cup["dropped"] = False, True
                cup["position"] = [x, y, 0.0]
                self.chunk_events.append(self._event("object_dropped", "object", object="cup", speed_m_s=round(abs(forward), 3)))
            self._reveal()
            for offset, (when, kind, text) in enumerate(self.disturbances):
                if self.step >= when and offset not in self.fired:
                    self.fired.add(offset)
                    self._disturbance(kind)
                    self.packet_events.append(self._event(kind, "disturbance", description=text))
            self._advance_task()
            if peak_torque > TORQUE_LIMIT_NM:
                self.chunk_events.append(self._event("joint_torque_limit", "force", torque_nm=round(peak_torque, 1)))
            if obstacle is not None:
                break   # the host stops the chunk at the row of the contact
        feedback = {"events": list(self.chunk_events),
                    "peaks": {"max_contact_force_n": round(self.contact_force_n, 2), "max_joint_torque_nm": round(peak_torque, 2)}}
        return RabChunkOutcome(packet=self.observe(), executed_rows=executed, feedback=feedback)

    def _disturbance(self, kind: str) -> None:
        if kind == "human_intervention":
            machine = self.objects["coffee_machine"]
            machine["position"][1] += 0.2
        elif kind == "lighting_change":
            self.lighting = 0.6

    def close(self) -> None:
        return None

    # ------------------------------------------------------------------ the mock's arm model
    def _fk(self, arm: str) -> list[float]:
        j1, j2 = self.joints[f"{arm}_arm_joint1"], self.joints[f"{arm}_arm_joint2"]
        side = -1.0 if arm == "left" else 1.0
        return [0.30 + L1 * math.cos(j1) + L2 * math.cos(j1 + j2), side * 0.15 + 0.10 * self.joints[f"{arm}_arm_joint3"],
                0.70 + self.joints["torso_lift_joint"] + L1 * math.sin(j1) + L2 * math.sin(j1 + j2)]

    def solve_eef(self, *, arm: str, position: Sequence[float], quaternion: Sequence[float]) -> Mapping[str, float] | None:
        """Two-link inverse kinematics of the mock arm; the orientation is accepted but not used."""
        side = -1.0 if arm == "left" else 1.0
        dx, dy, dz = position[0] - 0.30, position[1] - side * 0.15, position[2] - 0.70 - self.joints["torso_lift_joint"]
        reach = math.hypot(dx, dz)
        if not L1 - L2 <= reach <= L1 + L2:
            return None
        cosine = (reach * reach - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        j2 = math.acos(max(-1.0, min(1.0, cosine)))
        j1 = math.atan2(dz, dx) - math.atan2(L2 * math.sin(j2), L1 + L2 * math.cos(j2))
        j3 = dy / 0.10
        if abs(j1) > ARM_LIMIT_RAD or abs(j3) > ARM_LIMIT_RAD:
            return None
        names = ARM_JOINTS[0 if arm == "left" else 1]
        return {name: value for name, value in zip(names, (j1, j2, j3, 0.0, 0.0, 0.0, 0.0))}

    # ------------------------------------------------------------------ rendering
    def _frames(self) -> dict[str, Image.Image]:
        width, height = self.camera_size
        wall = tuple(int(c * self.lighting) for c in (205, 203, 192))
        floor = tuple(int(c * self.lighting) for c in (152, 121, 96))
        head = Image.new("RGB", (width, height), wall)
        draw = ImageDraw.Draw(head)
        draw.rectangle([0, int(height * 0.45), width, height], fill=floor)
        facing = self.base["yaw"] + self.joints["head_yaw_joint"]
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
        frames = {"head": head}
        for arm, camera in (("left", "left"), ("right", "right")):
            frame = Image.new("RGB", (width, height), (70, 70, 76))
            draw = ImageDraw.Draw(frame)
            gap = int(self.joints[f"{arm}_gripper_joint"] / GRIPPER_OPEN_RAD * width * 0.35) + 2
            draw.rectangle([width // 2 - gap, 0, width // 2 - gap + max(2, width // 12), height], fill=(190, 190, 196))
            draw.rectangle([width // 2 + gap - max(2, width // 12), 0, width // 2 + gap, height], fill=(190, 190, 196))
            for name, item in self.objects.items():
                if item["held"] and arm == "right":
                    draw.rectangle([width // 2 - width // 8, height // 3, width // 2 + width // 8, height * 2 // 3], fill=item["color"])
            frames[camera] = frame
        return frames

    def _map(self) -> Image.Image:
        grey, obstacle, free = (128, 128, 128), (40, 40, 40), (235, 235, 235)
        image = Image.new("RGB", (self.cells, self.cells), grey)
        pixels = image.load()
        for iy in range(self.cells):
            for ix in range(self.cells):
                if not self.explored[iy][ix]:
                    continue
                x, y = self.origin + (ix + 0.5) * self.resolution, self.origin + (iy + 0.5) * self.resolution
                inside = any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in OBSTACLES.values())
                pixels[ix, iy] = obstacle if inside else free
        for cx, cy in self.path[::4]:
            if 0 <= cx < self.cells and 0 <= cy < self.cells:
                pixels[cx, cy] = (90, 120, 220)
        rx, ry = self.path[-1] if self.path else (0, 0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if 0 <= rx + dx < self.cells and 0 <= ry + dy < self.cells:
                    pixels[rx + dx, ry + dy] = (220, 40, 40)
        return image
