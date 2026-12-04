"""Input adapter: RobotAgentBench observation -> the harness observation shape, with an allowlist in between.

The benchmark's own observation filter lets exactly its public fields through to an agent: three camera images, the
explored navigation map, the 34 measured joints, the measured base state, the instruction and the public context
text. Nothing else is supposed to reach this adapter on a bridge line. The split here is the second line of defence,
and it is what separates the public half from the evaluator-side state a source attaches on the host (object truth,
safety events, task state, process scores, termination):

* **public sensor data** the agent is entitled to, named in ``PUBLIC_OBSERVATION_KEYS`` and its sub-lists;
* everything else, which stays on the host.

`split_packet` is the single place where the two are separated. The public half is built from allowlists, not by
removing known-bad keys: a field that is not named here stays on the host even if a later benchmark version adds it,
and every dropped field is listed in ``stripped_keys`` so a missing entry is visible in the host log instead of
failing silently.
"""
from __future__ import annotations

import base64
import binascii
import struct
from pathlib import Path
from typing import Any, Mapping

from captain_harness.ports.environment import EnvironmentObservation, ImageObservation

from .contract import (
    BASE_FIELDS,
    BASE_YAW_FIELD,
    BODY_JOINTS,
    CAMERAS,
    GRIPPER_JOINTS,
    GRIPPER_OPEN_RAD,
    NAVIGATION_KEYS,
    PUBLIC_OBSERVATION_KEYS,
)

SCHEMA_VERSION = "rab-input-adapter/v1"

# camera on the wire -> role of its image in the harness (the role names the exported file: obs_<n>_<role>.png)
CAMERA_ROLES: Mapping[str, str] = {"head": "head", "left": "wrist_left", "right": "wrist_right"}
MAP_ROLE = "map"
# what each exported image shows. The short text names the view in image lists and TASK.md lines (the image list adds
# the pixel size of the frame as exported); the legend travels with every observation (`value["views"]`) so a wrist
# frame or the map is never mistaken for the head view
VIEW_SHORT: Mapping[str, str] = {
    "head": "the robot's head camera, looking forward from the head",
    "wrist_left": "the left wrist camera, looking along the left gripper",
    "wrist_right": "the right wrist camera, looking along the right gripper",
    MAP_ROLE: "the explored top-down navigation map (read-only, static geometry only)",
}
VIEW_LEGEND: Mapping[str, str] = {**VIEW_SHORT, MAP_ROLE: (
    "the explored top-down navigation map, read-only and derived from static scene geometry that the cameras have "
    "seen: grey = unexplored, dark = static obstacle, light = free floor. It is not pre-mapped, carries no task "
    "labels, and shows no objects, task targets or planned routes; value['navigation'] gives its origin, cell size "
    "and explored fraction")}
# measured base state (world pose and velocities): the only `base_state` keys forwarded to the model
BASE_PUBLIC_KEYS = (*BASE_FIELDS, BASE_YAW_FIELD)
# public keys of the explored-map packet
NAVIGATION_PUBLIC_KEYS = NAVIGATION_KEYS
MAP_MEANING = VIEW_LEGEND[MAP_ROLE]
MAP_IMAGE_KEYS = ("map_png",)


def split_packet(packet: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate one observation packet into its public half (what the model may see) and its host-only half.

    The private half keeps everything that was not forwarded, plus ``stripped_keys``: the path of every field that
    was left out (``key`` or ``key.subkey``), for the host log."""
    public: dict[str, Any] = {}
    private: dict[str, Any] = {}
    stripped: list[str] = []

    def split_object(key: str, allowed: tuple[str, ...]) -> None:
        source = packet.get(key)
        if not isinstance(source, Mapping):
            if key in packet:
                public[key] = source
            return
        public[key] = {name: source[name] for name in allowed if name in source}
        for name in source:
            if name not in allowed:
                private[f"{key}.{name}"] = source[name]
                stripped.append(f"{key}.{name}")

    for key, value in packet.items():
        if key not in PUBLIC_OBSERVATION_KEYS:
            private[key] = value
            stripped.append(key)
    for key in PUBLIC_OBSERVATION_KEYS:
        if key not in packet:
            continue
        if key == "base_state":
            split_object(key, BASE_PUBLIC_KEYS)
        elif key == "navigation":
            split_object(key, NAVIGATION_PUBLIC_KEYS)
        elif key == "images":
            source = packet.get(key)
            if isinstance(source, Mapping):
                public[key] = {camera: source[camera] for camera in CAMERAS if camera in source}
                for camera in source:
                    if camera not in CAMERAS:
                        private[f"{key}.{camera}"] = source[camera]
                        stripped.append(f"{key}.{camera}")
            else:
                public[key] = source
        else:
            public[key] = packet[key]
    private["stripped_keys"] = stripped
    return public, private


def decode_frame(payload: Any) -> bytes | None:
    """Decode one image field: raw PNG bytes, a base64 string (optionally a data URL), a file path, or an object
    holding one of those under a known key. Returns None when it is not a PNG."""
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload) if _is_png(payload) else None
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("data:"):
            text = text.split(",", 1)[-1]
        try:
            candidate = Path(text)
            if candidate.is_file():
                data = candidate.read_bytes()
                return data if _is_png(data) else None
        except (OSError, ValueError):
            pass
        try:
            data = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            return None
        return data if _is_png(data) else None
    if isinstance(payload, Mapping):
        for key in (*MAP_IMAGE_KEYS, "data", "path", "file"):
            if key in payload:
                data = decode_frame(payload[key])
                if data is not None:
                    return data
        return None
    return None


def _is_png(data: bytes) -> bool:
    return len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n"


class RabInputAdapter:
    """Turn the public half of RobotAgentBench observation packets into harness observations and model-visible state."""

    def __init__(self, image_dir: Path, *, max_image_side: int = 0) -> None:
        self.image_dir = Path(image_dir)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.max_image_side = int(max_image_side)   # 0 = keep the benchmark's resolution
        self.exports = 0
        self.image_errors: list[str] = []

    # ------------------------------------------------------------------ images
    def _write(self, payload: Any, stem: str, *, allow_resize: bool) -> tuple[str, tuple[int, int]] | None:
        """Write one frame; returns its path and pixel size (width, height), or None when it is not a PNG."""
        data = decode_frame(payload)
        if data is None:
            self.image_errors.append(f"{stem}: not a decodable PNG")
            return None
        path = self.image_dir / f"{stem}.png"
        if allow_resize and self.max_image_side:
            data = _shrink(data, self.max_image_side)
        path.write_bytes(data)
        return str(path.resolve()), struct.unpack(">II", data[16:24])

    def export_images(self, public: Mapping[str, Any]) -> list[dict[str, str]]:
        """Write the camera frames and the navigation map of one packet (host side; the env server copies them to
        the agent's workspace). Each entry names the view so the model cannot confuse the roles."""
        tag = f"obs_{self.exports:03d}"
        self.image_errors = []
        exported: list[dict[str, str]] = []
        frames = public.get("images") or {}
        for camera in CAMERAS:
            if camera not in frames:
                continue
            role = CAMERA_ROLES[camera]
            written = self._write(frames[camera], f"{tag}_{role}", allow_resize=True)
            if written is not None:
                path, (width, height) = written
                exported.append({"camera": f"{VIEW_SHORT[role]} ({width}x{height})", "role": role, "kind": "camera",
                                 "path": path})
        navigation = public.get("navigation") or {}
        for key in MAP_IMAGE_KEYS:
            if key in navigation:
                # the map keeps its size: its cell count and resolution describe the image as rendered
                written = self._write(navigation[key], f"{tag}_{MAP_ROLE}", allow_resize=False)
                if written is not None:
                    exported.append({"camera": VIEW_SHORT[MAP_ROLE], "role": MAP_ROLE, "kind": "map",
                                     "path": written[0]})
                break
        return exported

    # ------------------------------------------------------------------ state
    @staticmethod
    def robot_state(public: Mapping[str, Any]) -> dict[str, Any]:
        """Measured robot state: named joints (radians, the torso lift in metres), gripper openings and the base state
        in the world frame. No evaluator field."""
        joints = {str(name): float(value) for name, value in (public.get("joints") or {}).items()
                  if isinstance(value, (int, float)) and not isinstance(value, bool)}
        state: dict[str, Any] = {"joints_rad": {name: value for name, value in joints.items() if name != BODY_JOINTS[0]},
                                 "torso_lift_m": joints.get(BODY_JOINTS[0]),
                                 "base": {key: value for key, value in (public.get("base_state") or {}).items()
                                          if key in BASE_PUBLIC_KEYS},
                                 "step": public.get("step"), "time_s": public.get("time_s")}
        openings = {arm: round(joints[joint] / GRIPPER_OPEN_RAD, 4) for arm, joint in zip(("left", "right"), GRIPPER_JOINTS)
                    if joint in joints}
        if openings:
            state["gripper_open_fraction"] = openings
        return state

    @staticmethod
    def navigation(public: Mapping[str, Any]) -> dict[str, Any]:
        summary = {key: value for key, value in (public.get("navigation") or {}).items() if key not in MAP_IMAGE_KEYS}
        summary["meaning"] = MAP_MEANING
        return summary

    # ------------------------------------------------------------------ packets
    def observe(self, public: Mapping[str, Any]) -> tuple[EnvironmentObservation, list[dict[str, str]]]:
        self.exports += 1
        exported = self.export_images(public)
        images = tuple(ImageObservation(camera=item["camera"], rgb_path=item["path"], role=item["role"]) for item in exported)
        step = public.get("step")
        observation = EnvironmentObservation(
            step=step if isinstance(step, int) else self.exports - 1,
            images=images,
            public_state={"robot_state": self.robot_state(public), "navigation": self.navigation(public),
                          "instruction": public.get("instruction"), "context": public.get("context")},
        )
        return observation, exported


def _shrink(data: bytes, max_side: int) -> bytes:
    import io

    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        if max(image.size) <= max_side:
            return data
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()
