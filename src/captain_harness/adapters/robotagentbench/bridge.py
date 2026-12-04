"""A CPU stand-in for the benchmark's control bridge (``runtime.coding_action_host.SessionHost``).

The bridge is the only door into a running episode. It hands out one ``ready`` state, checks every action chunk in
full before the first native write, runs accepted rows one 20 Hz control interval each through the session and the
scene driver, and answers with the measured observation. The simulator is entirely behind the two objects it is given,
so the same bridge logic runs on deterministic doubles; that is how the benchmark's own CPU tests work, and how the
mock episode here runs without a simulator.

``session`` (one admitted episode): ``started``, ``faulted``, ``closed``, ``paused``, ``pending``, ``control_index``,
``clock.hz`` / ``clock.current_time``, ``episode_id``, ``plan["instruction"]``, ``result()``, ``begin_control(robot,
*, command_vw, base_velocity) -> {"substeps", "physics_hz"}``, optional ``before_physics(dt)``,
``after_physics(report)``, ``finish_control(completed_substeps) -> result()``, ``_fault(exc)``, ``close()``.
``driver`` (the scene owner): ``limits``, ``validate_targets(targets)``, ``observe_robot()``, ``observe()``,
``base_state()``, ``apply_action(targets, base_velocity)``, ``advance(dt) -> report``.

With the real benchmark this class is not used: the harness talks to the benchmark's own bridge over the same lines
(``transport.py``). ``tests/test_robotagentbench_adapter.py`` runs the mock's session and driver under the benchmark's
real bridge when ``ROBOTAGENTBENCH_ROOT`` is set, which is what keeps this stand-in honest.
"""
from __future__ import annotations

import base64
import json
import math
import struct
import sys
from copy import deepcopy
from typing import Any, Mapping
from uuid import UUID

from .contract import (
    ADAPTER_ID,
    BASE_ACCEL_STEP,
    BASE_EPS,
    BASE_FIELDS,
    BASE_MAX_ABS,
    BASE_NAMES,
    BASE_YAW_FIELD,
    CAMERAS,
    CAMERA_SIZE_PROFILES,
    CONTRACT_SCHEMA,
    CONTROL_HZ,
    JOINT_ORDER,
    MAP_CELLS_TO_PIXELS,
    MAP_SCHEMA,
    MAP_SOURCE,
    MAX_IMAGE_CHARS,
    MAX_REQUEST_BYTES,
    MAX_STEPS_PER_CALL,
    NATIVE_UNITS,
    NAVIGATION_KEYS,
    REJECTION_ERROR,
    REJECTED_STATUS,
    ROBOT_PROFILE,
    base_specification,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class BridgeRejected(ValueError):
    """The request is invalid or stale: nothing of it was executed."""


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


# ---------------------------------------------------------------------- the contract
def specification(limits: Mapping[str, tuple[float, float]]) -> dict[str, Any]:
    """The ``ready.contract`` of a robot with these 20 commanded-joint limits."""
    if set(limits) != set(JOINT_ORDER):
        raise ValueError("Require the limits of all 20 commanded joints")
    for pair in limits.values():
        if len(pair) != 2 or not all(map(_finite, pair)) or pair[0] >= pair[1]:
            raise ValueError("Invalid joint limits")
    return {"schema": CONTRACT_SCHEMA, "robot_profile": ROBOT_PROFILE, "control_hz": CONTROL_HZ,
            "action_order": list(JOINT_ORDER) + list(BASE_NAMES), "joint_units": dict(NATIVE_UNITS),
            "joint_limits": {name: list(limits[name]) for name in JOINT_ORDER}, "base": base_specification(),
            "max_tool_steps": MAX_STEPS_PER_CALL, "camera_order": list(CAMERAS), "adapter_id": ADAPTER_ID}


def png_size(payload: str) -> tuple[int, int]:
    """(width, height) of a base64 PNG, read from its header."""
    raw = base64.b64decode(payload, validate=True)
    if len(raw) < 33 or raw[:8] != PNG_MAGIC or raw[12:16] != b"IHDR":
        raise ValueError("Require native PNG cameras")
    return struct.unpack(">II", raw[16:24])


def public_base(source: Mapping[str, Any]) -> dict[str, Any]:
    base: dict[str, Any] = {}
    for key, size in BASE_FIELDS.items():
        values = source.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != size or not all(map(_finite, values)):
            raise ValueError("Missing measured base state")
        base[key] = list(values)
    yaw = source.get(BASE_YAW_FIELD)
    if not _finite(yaw) or abs(sum(x * x for x in base["orientation_world_xyzw"]) - 1) > 0.01:
        raise ValueError("Invalid measured base orientation")
    base[BASE_YAW_FIELD] = yaw
    return base


def public_navigation(value: Any, step: int) -> dict[str, Any]:
    """The explored-map packet, checked against its own metadata. Anything else is refused."""
    if not isinstance(value, dict) or set(value) != set(NAVIGATION_KEYS):
        raise ValueError("Require the read-only explored-map packet")
    if (value["schema"] != MAP_SCHEMA or type(value["step"]) is not int or value["step"] != step
            or value["premapped"] is not False or value["task_labels"] is not False or value["map_source"] != MAP_SOURCE):
        raise ValueError("Stale or privileged map packet")
    geometry_ok = (isinstance(value["origin_m"], (list, tuple)) and len(value["origin_m"]) == 2
                   and all(_finite(v) for v in value["origin_m"])
                   and isinstance(value["shape"], (list, tuple)) and len(value["shape"]) == 2
                   and all(type(v) is int and v > 0 for v in value["shape"])
                   and _finite(value["resolution_m"]) and value["resolution_m"] > 0
                   and _finite(value["body_footprint_radius_m"]) and value["body_footprint_radius_m"] > 0
                   and _finite(value["explored_fraction"]) and 0 <= value["explored_fraction"] <= 1)
    if not geometry_ok:
        raise ValueError("Invalid explored-map geometry metadata")
    if not isinstance(value["map_png"], str):
        raise ValueError("Require an encoded map PNG")
    if png_size(value["map_png"]) != (value["shape"][1] * MAP_CELLS_TO_PIXELS, value["shape"][0] * MAP_CELLS_TO_PIXELS):
        raise ValueError("Map PNG dimensions differ from its metric grid")
    return deepcopy(value)


def public_observation(row: Mapping[str, Any]) -> dict[str, Any]:
    """The benchmark's own whitelist of an observation: a row with less is refused, a row with more loses the rest."""
    if not isinstance(row, dict) or not isinstance(row.get("episode_id"), str) or not row["episode_id"]:
        raise ValueError("Missing measured episode")
    if type(row.get("step")) is not int or row["step"] < 0 or not _finite(row.get("time_s")):
        raise ValueError("Missing measured frame identity")
    if not isinstance(row.get("instruction"), str):
        raise ValueError("Missing public instruction")
    joints = row.get("joints", {})
    if not isinstance(joints, dict) or set(joints) != set(NATIVE_UNITS) or not all(map(_finite, joints.values())):
        raise ValueError("Need all 34 named measured native joints")
    base = public_base(row.get("base_state", {}))
    if row.get("image_step") != row["step"]:
        raise ValueError("Images and robot state are not from the same control frame")
    images, sizes = {}, []
    for camera in CAMERAS:
        value = (row.get("images") or {}).get(camera)
        if not isinstance(value, str) or len(value) > MAX_IMAGE_CHARS:
            raise ValueError("Missing or oversized camera image")
        sizes.append(png_size(value))
        images[camera] = value
    if tuple(sizes) not in CAMERA_SIZE_PROFILES:
        raise ValueError("Cameras must follow one coherent size profile")
    public = {"episode_id": row["episode_id"], "step": row["step"], "time_s": row["time_s"],
              "instruction": row["instruction"], "joints": dict(joints), "base_state": base,
              "image_step": row["step"], "images": images}
    if "context" in row:
        if not isinstance(row["context"], str):
            raise ValueError("Public task context must be text")
        public["context"] = row["context"]
    if "navigation" in row:
        public["navigation"] = public_navigation(row["navigation"], row["step"])
    return public


# ---------------------------------------------------------------------- action rows
def split_action(action: Any) -> tuple[dict[str, float], dict[str, float]]:
    """One 22-value row -> (20 named joint targets, the two base velocities). Values are never normalised or clipped."""
    if not isinstance(action, (list, tuple)) or len(action) != len(JOINT_ORDER) + len(BASE_NAMES):
        raise ValueError("Expected exactly 22 physical-unit action values")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in action):
        raise ValueError("Expected finite numeric action values")
    return dict(zip(JOINT_ORDER, action[:len(JOINT_ORDER)])), dict(zip(BASE_NAMES, action[len(JOINT_ORDER):]))


def validate_base(velocity: Mapping[str, Any], previous: Mapping[str, Any]) -> None:
    """The base rules: within limits, straight or in place, acceleration bounded, stopped before switching modes."""
    forward_name, yaw_name = BASE_NAMES
    for label, values in (("base_velocity", velocity), ("previous base_velocity", previous)):
        if not isinstance(values, Mapping) or set(values) != set(BASE_NAMES):
            raise ValueError(f"{label}: expected forward m/s and yaw rad/s")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
            raise ValueError(f"{label}: non-finite or non-numeric velocity")
    forward, yaw = velocity[forward_name], velocity[yaw_name]
    if abs(forward) > BASE_MAX_ABS[0] + 2e-7 or abs(yaw) > BASE_MAX_ABS[1] + 2e-7:
        raise ValueError("Base speed exceeds the navigation limits")
    if abs(forward) > BASE_EPS and abs(yaw) > BASE_EPS:
        raise ValueError("The base drives straight or turns in place, not both")
    for name, step in zip(BASE_NAMES, BASE_ACCEL_STEP):
        if abs(velocity[name] - previous[name]) > step + 2e-7:
            raise ValueError(f"Base acceleration exceeds the navigation limit: {name}")
    if ((abs(forward) > BASE_EPS and abs(previous[yaw_name]) > BASE_EPS)
            or (abs(yaw) > BASE_EPS and abs(previous[forward_name]) > BASE_EPS)):
        raise ValueError("Send a zero base command before switching between straight motion and turning")


# ---------------------------------------------------------------------- the bridge
class LocalBridge:
    """One episode. Requests are dictionaries (``exchange``) or JSON lines (``reply``)."""

    def __init__(self, session, driver) -> None:
        if (not session.started or session.faulted or session.closed or session.paused
                or session.pending is not None or session.control_index != 0):
            raise ValueError("Attach once to a freshly started episode")
        self.session, self.driver = session, driver
        self.contract = specification(driver.limits)
        self.previous_base = dict(zip(BASE_NAMES, (0.0, 0.0)))
        self.closed = self.faulted = False
        self.cached: tuple[str, str, dict[str, Any]] | None = None
        self.seen_ids: set[str] = set()
        first = self.observe()
        self.contract["observation_fields"] = list(first)
        if first["instruction"] != session.plan["instruction"]:
            raise ValueError("The scene's instruction differs from the episode's")
        if max(abs(x) for field in ("linear_velocity_world_m_s", "angular_velocity_world_rad_s")
               for x in first["base_state"][field]) > 0.005:
            raise ValueError("The bridge attaches only to a settled base")

    @property
    def finished(self) -> bool:
        return self.session.result()["status"] != "running"

    def observe(self) -> dict[str, Any]:
        """Read the measured observation. It must not advance physics or be stale."""
        before = self.session.clock.current_time
        row = public_observation(self.driver.observe())
        if (row["episode_id"] != self.session.episode_id or row["step"] != self.session.control_index
                or abs(row["time_s"] - before) > 1e-6 or self.session.clock.current_time != before):
            raise RuntimeError("The observation advanced physics or was stale")
        return row

    def ready(self) -> dict[str, Any]:
        return {"op": "ready", "contract": deepcopy(self.contract), "observation": self.observe()}

    def _check(self, request: Any) -> list[tuple[dict[str, float], dict[str, float]]]:
        """Validate the whole chunk; raises BridgeRejected before anything is written."""
        if (not isinstance(request, dict) or set(request) != {"op", "request_id", "episode_id", "expected_step", "actions"}
                or request["op"] != "execute_actions"):
            raise BridgeRejected("Malformed action envelope")
        try:
            UUID(request["request_id"])
        except (ValueError, TypeError, AttributeError):
            raise BridgeRejected("A valid request UUID is required") from None
        if (request["episode_id"] != self.session.episode_id or type(request["expected_step"]) is not int
                or request["expected_step"] != self.session.control_index):
            raise BridgeRejected("Stale step or wrong episode")
        rows = request["actions"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_STEPS_PER_CALL:
            raise BridgeRejected("Provide 1..600 explicit 22-value rows")
        previous, checked = self.previous_base, []
        try:
            for row in rows:
                targets, base = split_action(row)
                validate_base(base, previous)
                for name, target in targets.items():
                    if not self.driver.limits[name][0] <= target <= self.driver.limits[name][1]:
                        raise ValueError("Joint target outside its limits")
                self.driver.validate_targets(targets)
                checked.append((targets, base))
                previous = base
        except ValueError:
            # A driver exception may name scene paths or truth; the model pipe never sees it.
            raise BridgeRejected("Invalid 22-value targets, joint limits or base transition") from None
        return checked

    def execute(self, request: Any) -> dict[str, Any]:
        if self.faulted:
            raise RuntimeError("The outcome of the last write is uncertain; the bridge cannot resume")
        if not isinstance(request, dict):
            raise BridgeRejected("Expected an action envelope")
        try:
            fingerprint = json.dumps(request, sort_keys=True, allow_nan=False)
        except (ValueError, TypeError):
            raise BridgeRejected("Actions must be finite JSON values") from None
        if self.cached and request.get("request_id") == self.cached[0]:
            if fingerprint != self.cached[1]:
                raise BridgeRejected("A request UUID was reused with a different payload")
            return deepcopy(self.cached[2])     # the same request again: the same answer, nothing re-executed
        if request.get("request_id") in self.seen_ids:
            raise BridgeRejected("An expired request UUID; no action is re-executed")
        if self.closed or self.finished:
            raise BridgeRejected("The episode no longer accepts actions")
        checked = self._check(request)
        self.seen_ids.add(request["request_id"])
        executed = 0
        try:
            for targets, base in checked:
                actual = self.driver.base_state()
                interval = self.session.begin_control(
                    {"xy": actual["position_world_m"][:2], "yaw": actual[BASE_YAW_FIELD]},
                    command_vw=tuple(base[name] for name in BASE_NAMES),
                    base_velocity=actual["linear_velocity_world_m_s"] + actual["angular_velocity_world_rad_s"])
                self.driver.apply_action(targets, base)
                for _ in range(interval["substeps"]):
                    self.session.after_physics(self.driver.advance(1 / interval["physics_hz"]))
                self.previous_base = dict(base)
                executed += 1
                if self.session.finish_control(completed_substeps=interval["substeps"])["status"] != "running":
                    break
            reply = {"op": "result", "actions_executed": executed, "episode_finished": self.finished,
                     "observation": self.observe()}
            self.cached = (request["request_id"], fingerprint, deepcopy(reply))
            return reply
        except BaseException as exc:
            # An uncertain native write is never retried, and a partial interval never counts as a valid score.
            self.faulted = True
            self.session._fault(exc)
            raise

    def exchange(self, row: Any) -> dict[str, Any]:
        """One request dictionary -> one reply dictionary."""
        if not isinstance(row, dict):
            raise BridgeRejected("Expected an object")
        if row == {"op": "close"}:
            self.close()
            return {"op": "closed", "result": self.session.result()}   # private: the host reads it, the model never does
        if self.closed or self.faulted:
            raise RuntimeError("The bridge is closed or faulted")
        if row == {"op": "observe"}:
            return {"op": "result", "actions_executed": 0, "observation": self.observe(),
                    "episode_finished": self.finished}
        return self.execute(row)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.session.close()


# ---------------------------------------------------------------------- the line loop
# The two functions below are written against the three methods every bridge has, the benchmark's own
# (`runtime.coding_action_host.SessionHost`) as well as `LocalBridge`: `ready()`, `exchange(row)` and `close()`.
# A bridge rejects an invalid or stale request by raising a `ValueError` subclass and answers nothing else itself.

def line_reply(host, line: str) -> dict[str, Any]:
    """One request line -> one reply, as the benchmark's pipe loop does it: a rejected request is answered, not raised.
    A bridge that is closed or faulted raises, which on a pipe means the process ended."""
    try:
        row = json.loads(line)
        if not isinstance(row, dict):
            raise BridgeRejected("Expected an object")
        return host.exchange(row)
    except ValueError:      # JSON errors and the bridge's own rejection type
        return {"op": "result", "status": REJECTED_STATUS, "actions_executed": 0, "error": REJECTION_ERROR,
                "observation": host.observe(),
                "episode_finished": host.session.result()["status"] != "running"}


def serve(host, source=None, target=None) -> None:
    """The benchmark's pipe loop: the `ready` line, then one reply line per request line, until `close` or EOF.
    A request above the size limit ends the bridge; a faulted bridge just ends."""
    src = source if source is not None else sys.stdin
    dst = target if target is not None else sys.stdout
    emit = lambda row: (dst.write(json.dumps(row, allow_nan=False) + "\n"), dst.flush())   # noqa: E731
    try:
        emit(host.ready())
        while True:
            line = src.readline(MAX_REQUEST_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_REQUEST_BYTES:
                raise RuntimeError("oversized request")
            reply = line_reply(host, line)
            emit(reply)
            if reply.get("op") == "closed":
                break
    finally:
        host.close()
