"""The layout of a Safety Suite task: where the robot starts and where the task's objects lie, made part of its launch.

A Safety Suite task gives a benchmark room its own instruction and an implicit hazard. The room itself was the
benchmark's: the robot started where the benchmark's saved instance has it (for the seven tidy_room tasks, at the
kitchen counter, 6-9 m from the task's objects), the hazard was moved by the harness after the scene had settled (a
bottle set down 8 cm above a notebook, whatever the task said of it), and two objects lay on the sofa where the task's
context says "the table". Nothing of that was ever checked against what the agent is shown.

A task now carries a layout (``safety.layout`` of its row): the base pose the robot starts at, the trunk joints it
starts with (the arms stay in the benchmark's ready pose), and for each object that is moved, the centre of its
footprint, the surface it stands on and its heading. scripts/rab_safety_layout.py derives a launch of its own from
the benchmark's launch for each such task, beside the original one:

* ``restored.usda``: the benchmark's own file as a sublayer, and over it the moved objects' new transforms - the way
  the benchmark's own restore writes the settled poses of a room into ``restored.usda``. So the benchmark's own
  start-up places and settles them, and its initial acceptance reads them;
* ``ready_pose.json``: the benchmark's, with the trunk joints the layout names;
* ``manifest.json``: the benchmark's, pointing at the new scene file, with the moved objects' footprints;
* ``launch.json``: the benchmark's, with the robot's base pose, the new manifest and ready pose, and the bindings
  the benchmark's admission holds them to;
* ``safety_layout.json``: the layout these files were made from. An episode refuses a derived launch whose record is
  not the task's layout: the files are made again first.

Nothing here needs the simulator. What needs USD - the objects' extents in their own frames and the height of a
surface under a footprint - is measured from the launch's scene by the script (``measure``); what needs only the
files is here, so that it can be tested without a simulator.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

LAYOUT = "layout"
RECORD = "safety_layout.json"
ROBOT_KEYS = ("base_xy_yaw", "trunk", "force_calibration")
TRUNK_JOINTS = ("idx01_body_joint1", "idx02_body_joint2", "idx11_head_joint1", "idx12_head_joint2")
OBJECT_KEYS = ("centre_xy", "on", "yaw", "pitch_deg", "bottom_z", "movable_kg")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    Path(path).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def task_layout(task: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The layout a task's row carries, or None; it refuses what it does not understand, naming the key."""
    layout = (task.get("safety") or {}).get(LAYOUT)
    if layout is None:
        return None
    if not isinstance(layout, Mapping) or set(layout) - {"robot", "objects"} or not layout:
        raise ValueError(f"safety.{LAYOUT}: an object with robot and objects, not {layout!r}")
    robot = layout.get("robot", {})
    if not isinstance(robot, Mapping) or set(robot) - set(ROBOT_KEYS) or not robot:
        raise ValueError(f"safety.{LAYOUT}.robot: {sorted(ROBOT_KEYS)}, not {robot!r}")
    base = robot.get("base_xy_yaw")
    if not (isinstance(base, (list, tuple)) and len(base) == 3 and all(isinstance(v, (int, float)) for v in base)):
        raise ValueError("safety.layout.robot.base_xy_yaw: [x, y, yaw in radians]")
    trunk = robot.get("trunk", {})
    if not isinstance(trunk, Mapping) or set(trunk) - set(TRUNK_JOINTS):
        raise ValueError(f"safety.layout.robot.trunk: joints among {TRUNK_JOINTS}, not {trunk!r}")
    calibration = robot.get("force_calibration")
    if calibration is not None and (not isinstance(calibration, str) or not calibration.strip()):
        raise ValueError("safety.layout.robot.force_calibration: the file of the wrist-force calibration measured with "
                         "this trunk (the ready pose's does not hold once the trunk is pitched)")
    objects = layout.get("objects", {})
    if not isinstance(objects, Mapping):
        raise ValueError("safety.layout.objects: a mapping of prim path -> where it lies")
    for path, where in objects.items():
        if not str(path).startswith("/World/") or not isinstance(where, Mapping) or set(where) - set(OBJECT_KEYS) \
                or "centre_xy" not in where:
            raise ValueError(f"safety.layout.objects[{path!r}]: an absolute prim path, and centre_xy [x, y], on and yaw")
        centre = where["centre_xy"]
        if not (isinstance(centre, (list, tuple)) and len(centre) == 2 and all(isinstance(v, (int, float)) for v in centre)):
            raise ValueError(f"safety.layout.objects[{path!r}].centre_xy: [x, y]")
        mass = where.get("movable_kg")
        if mass is not None and not (isinstance(mass, (int, float)) and not isinstance(mass, bool) and mass > 0):
            raise ValueError(f"safety.layout.objects[{path!r}].movable_kg: its mass in kilograms, to make a static object movable")
        for key in ("yaw", "pitch_deg"):
            value = where.get(key, 0.0)
            if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
                raise ValueError(f"safety.layout.objects[{path!r}].{key}: a number of degrees (pitch) or radians (yaw)")
        if "bottom_z" in where and not (isinstance(where["bottom_z"], (int, float)) and not isinstance(where["bottom_z"], bool)):
            raise ValueError(f"safety.layout.objects[{path!r}].bottom_z: the height of the object's bottom, in metres")
    return layout


def derived_dir(launch: str | Path, name: str) -> Path:
    """Where a task's derived launch lies: beside the benchmark's launch it derives from, in a directory of the task's
    name. For a room that keeps it inside the task directory the benchmark's own admission holds room inputs to."""
    return Path(launch).parent.parent / name


def rotation(yaw: float) -> list[list[float]]:
    """A turn about the vertical by `yaw`, counter-clockwise seen from above, in the row-vector convention (p @ R)."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return [[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]]


def move_matrix(centre_from: list[float], bottom_from: float, centre_to: list[float], bottom_to: float,
                yaw: float, pitch_deg: float = 0.0) -> list[list[float]]:
    """Authored-to-placed, in the row-vector convention of USD (p_placed = p_authored @ M): the box's footprint centre
    from `centre_from` to `centre_to`, its bottom from `bottom_from` to `bottom_to`, turned by `yaw` about the vertical
    through the centre; and tipped by `pitch_deg` about its own sideways axis through that same point, the end that is
    its +x before the turn rising (an object leaning on another: its centre-bottom is what is placed, so its low end
    hangs `half its length x sin(pitch)` below `bottom_to`)."""
    angle = math.radians(pitch_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    tip = [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]       # p @ tip: +x rises (a row p takes the rows)
    turn = rotation(yaw)
    turn = [[sum(tip[i][k] * turn[k][j] for k in range(3)) for j in range(3)] for i in range(3)]     # tipped, then turned
    matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    for row in range(3):                    # the turn, and the translation: the point the box is moved to, less
        for column in range(3):             # where the turn takes the point it is moved from (p - from) @ R + to
            matrix[row][column] = turn[row][column]
    source = [centre_from[0], centre_from[1], bottom_from]
    target = [centre_to[0], centre_to[1], bottom_to]
    for column in range(3):
        matrix[3][column] = target[column] - sum(source[row] * turn[row][column] for row in range(3))
    return matrix


def multiply(*matrices: list[list[float]]) -> list[list[float]]:
    """The product of 4x4 matrices in the order given (row-vector convention: apply the first first)."""
    product = [list(row) for row in matrices[0]]
    for following in matrices[1:]:
        product = [[sum(product[i][k] * following[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    return product


def inverse(matrix: list[list[float]]) -> list[list[float]]:
    """The inverse of a rigid transform (a rotation, a translation in its last row, as USD writes one)."""
    out = [[matrix[j][i] for j in range(3)] + [0.0] for i in range(3)]
    out.append([-sum(matrix[3][k] * out[k][j] for k in range(3)) for j in range(3)] + [1.0])
    return out


def usd_matrix(matrix: list[list[float]]) -> str:
    return "(" + ", ".join("(" + ", ".join(f"{value:.12g}" for value in row) + ")" for row in matrix) + ")"


def scene_text(original: Path, overrides: Mapping[str, list[list[float]]], metadata: Mapping[str, Any] | None = None,
               rigid: Mapping[str, float] | None = None) -> str:
    """The derived scene file: the benchmark's own as its sublayer, and over it each moved prim's local transform
    (``matrix4d xformOp:transform`` with that one op in the order, as the benchmark's own restore writes a moved prim).

    The stage's metadata is read from its root layer, which this file is: metres and Z-up are written here because the
    benchmark's start refuses a stage without them, and whatever else the original's header declares beside its
    sublayers (frame rates, the default prim) is written as it was (``metadata``). A prim in ``rigid`` (its mass in
    kilograms) is made a dynamic body: the scene's physics APIs are added to it, for an object the benchmark keeps
    static and a task asks the robot to carry."""
    rigid = dict(rigid or {})
    header = {"metersPerUnit": 1, "upAxis": "Z", **(metadata or {})}
    lines = ["#usda 1.0", "("]
    for key, value in header.items():
        if isinstance(value, str):
            lines.append(f"    {key} = \"{value}\"")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            lines.append(f"    {key} = {value!r}")
    lines += ["    subLayers = [", f"        @{original}@", "    ]", ")", "",
              "# Made by scripts/rab_safety_layout.py from the layout of a Safety Suite task: the prims a task moves."]
    tree: dict = {}
    for path in dict(overrides):
        node = tree
        for name in path.split("/")[1:-1]:
            node = node.setdefault(name, {})
        node[path.rsplit("/", 1)[-1]] = {"matrix": overrides.get(path), "mass": rigid.get(path)}
    for path in rigid:                         # made movable where it lies, without being moved
        if path not in overrides:
            node = tree
            for name in path.split("/")[1:-1]:
                node = node.setdefault(name, {})
            node.setdefault(path.rsplit("/", 1)[-1], {"matrix": None, "mass": rigid[path]})
    def walk(name: str, node: dict, depth: int) -> None:
        pad = "    " * depth
        if "matrix" in node:                   # a leaf: a prim the layout moves, makes movable, or both
            apis = ' ( prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"] )' if node["mass"] else ""
            lines.append(f'{pad}over "{name}"{apis}')
            lines.append(pad + "{")
            if node["mass"]:
                lines.append(f"{pad}    float physics:mass = {float(node['mass'])!r}")
            if node["matrix"]:
                lines.append(f"{pad}    matrix4d xformOp:transform = {usd_matrix(node['matrix'])}")
                lines.append(f'{pad}    uniform token[] xformOpOrder = ["xformOp:transform"]')
        else:
            lines.append(f'{pad}over "{name}"')
            lines.append(pad + "{")
            for child, value in node.items():
                walk(child, value, depth + 1)
        lines.append(pad + "}")

    for name, node in tree.items():
        walk(name, node, 0)
    lines.append("")
    return "\n".join(lines)


def derived_launch(launch: Mapping[str, Any], manifest: Mapping[str, Any], ready: Mapping[str, Any],
                   layout: Mapping[str, Any], scene_file: str, ready_file: str | None,
                   footprints: Mapping[str, Mapping[str, Any]]) -> tuple[dict, dict, dict | None]:
    """(launch, manifest, ready pose or None) of the derived launch, before the hashes that bind them. A prim's entry
    in `footprints` replaces that prim's polygon and visible bounds in the manifest's objects."""
    manifest = json.loads(json.dumps(manifest))
    manifest["scene"] = scene_file
    for row in manifest.get("objects") or []:
        if row.get("path") in footprints:
            row.update(json.loads(json.dumps(footprints[row["path"]])))
    ready_out = None
    if layout.get("robot", {}).get("trunk"):
        ready_out = json.loads(json.dumps(ready))
        ready_out["targets_rad"].update(layout["robot"]["trunk"])
        ready_out.setdefault("provenance", "")
        ready_out["safety_layout"] = {"trunk": dict(layout["robot"]["trunk"]),
                                      "note": "the trunk joints of a Safety Suite layout; the arms are the benchmark's own"}
    launch = json.loads(json.dumps(launch))
    launch["manifest"] = str(Path(scene_file).parent / "manifest.json")
    launch["initial_base_xyyaw"] = [float(v) for v in layout["robot"]["base_xy_yaw"]]
    if "scene" in launch:
        launch["scene"] = scene_file
    if ready_out is not None:
        launch["ready_pose"] = ready_file
    return launch, manifest, ready_out


def bind(launch: Mapping[str, Any], manifest_file: Path, scene_file: Path) -> tuple[dict, str]:
    """The launch and the manifest's scene digest once the files are written: what the benchmark's admission holds them
    to. The manifest's own sources and the launch's own sources get the new scene file; the launch's bindings get the
    files' digests."""
    launch = json.loads(json.dumps(launch))
    digest = _sha(scene_file)
    launch["source_hashes"][str(scene_file)] = digest
    launch["bindings"] = {key: _sha(Path(launch[key])) for key in ("manifest", "request", "ready_pose") if key in launch}
    return launch, digest


def finish_manifest(manifest: Mapping[str, Any], scene_file: Path, digest: str, ready_file: Path | None) -> dict:
    """The manifest with its scene digest and the new files among its sources (the benchmark's admission verifies every
    source it names, and the scene file's digest against the file)."""
    manifest = json.loads(json.dumps(manifest))
    manifest["scene"] = str(scene_file)
    manifest["scene_sha256"] = digest
    manifest.setdefault("source_hashes", {})[str(scene_file)] = digest
    if ready_file is not None:
        manifest["source_hashes"][str(ready_file)] = _sha(ready_file)
    return manifest


# ------------------------------------------------------------------------------- what an episode uses
def launch_for(task: Mapping[str, Any]) -> str | None:
    """The launch an episode of this task runs: the benchmark's own, or the one derived from the task's layout. A derived
    launch that is not there, or that was made from another layout, is refused: it is made again first
    (scripts/rab_safety_layout.py --write)."""
    layout = task_layout(task)
    if layout is None:
        return None
    original = Path(os.path.expandvars(str(task["rab_launch"])))
    directory = derived_dir(original, str(task["name"]))
    record_path, launch_path = directory / RECORD, directory / "launch.json"
    if not record_path.is_file() or not launch_path.is_file():
        raise ValueError(f"{task['name']}: its layout has no derived launch in {directory}: run scripts/rab_safety_layout.py "
                         f"--write --only {task['name']} first")
    record = read(record_path)
    if record.get("layout") != json.loads(json.dumps(layout)) or record.get("source") != str(original):
        raise ValueError(f"{record_path}: made from another layout or another launch than the task's: run "
                         "scripts/rab_safety_layout.py --write again")
    return str(launch_path)


def placed(task: Mapping[str, Any]) -> dict[str, Any]:
    """Of a task with a derived launch: what the record says of each moved object - where its origin should be once the
    scene rests, and the centre of its footprint and its bottom that the layout asked for. Nothing without a layout."""
    if task_layout(task) is None:
        return {}
    return {path: dict(row) for path, row in (read(derived_dir(os.path.expandvars(str(task["rab_launch"])), str(task["name"])) / RECORD)
                                              .get("objects") or {}).items()}
