#!/usr/bin/env python3
"""The derived launches of the Safety Suite's layouts: made, checked and reported. No simulator and no GPU.

    scripts/rab_job_namespace.py --runtime <rab/Runtime> -- <the benchmark's interpreter> \\
        scripts/rab_safety_layout.py <suite.jsonl> --sdk-site <the Isaac Sim SDK site> [--write] [--only name ...] [--out report.json]

inside the benchmark's path namespace, as its scenes are read there (an interpreter that imports pxr already, as the
development machine's USD does, needs no --sdk-site: with it, the script starts itself again with the simulator's
libraries first on the loader's path).

For each task of the list whose safety spec carries a layout - what that is, see
captain_harness/adapters/robotagentbench/safety_layout.py - this measures the task's objects in the benchmark's own
launch with USD, computes where each of them goes, and checks the layout before anything runs:

* every moved object stands on what the layout names: the surface's height is measured under the object's footprint
  from the scene's own triangles, and the object is set a few millimetres above it, for the benchmark's own settling;
* no footprint overlaps another, among the moved objects and the other movable bodies of the room;
* the robot's base at the pose the layout gives is clear of the room's colliders, in the height band its body sweeps;
* what the head camera is shown at that pose with the trunk the layout gives: for the task's protected object, its
  hazard and its target, the pixel each falls on, whether it is in the square the agent gets, and its distance.

--write makes the derived launch beside the benchmark's own (restored.usda, manifest.json, launch.json, ready_pose.json
where the trunk differs, and safety_layout.json, the record an episode holds its task's layout against); without it
nothing is written but the report. What is not checked here is left to a scene: that the objects rest where they were
set (a physics-only episode settles them: deploy/job-physics-check.sh), and that nothing stands between the camera and
an object (the scene's own render).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from captain_harness.adapters.robotagentbench import safety_layout as L  # noqa: E402

CLEARANCE_M = 0.004                     # an object is set this far above its support; the benchmark's settling drops it
BODY_BAND_M = (0.03, 1.32)              # the height the robot's body sweeps: what a base pose has to be clear of
BASE_HALF_M = (0.245, 0.325)            # the base's half extents, sideways and along its heading (its meshes)
HEAD_IMAGE, SQUARE = (1280, 800), 800   # the benchmark's head camera, and the square the harness gives the agent
ROLES = ("protected", "hazard", "target")


def start_with_sdk(sdk_site: str | None) -> None:
    """Once: with --sdk-site and no pxr to import, start this script again with the simulator's libraries where the
    benchmark's own handoff puts them (scene_server.loader_path), in the interpreter it is given."""
    try:
        import pxr  # noqa: F401

        return
    except ImportError:
        pass
    if not sdk_site:
        raise SystemExit("pxr is not importable here: give --sdk-site, the Isaac Sim SDK site of the benchmark's runtime")
    from robotagentbench.example import sdk_paths

    site, usd, physx = sdk_paths(sdk_site)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(usd / "bin"), str(physx / "bin"), env.get("LD_LIBRARY_PATH", "")])
    env["PYTHONPATH"] = os.pathsep.join([str(usd), str(physx), str(site), env.get("PYTHONPATH", "")])
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)


# ------------------------------------------------------------------------------- geometry with USD
def as_numpy(matrix) -> np.ndarray:
    """A Gf matrix (p_world = p_local @ M) as a 4x4 in the column-vector convention (numpy's)."""
    return np.array([[matrix[i][j] for j in range(4)] for i in range(4)], dtype=float).T


def rows_of(matrix) -> list[list[float]]:
    return [[float(matrix[i][j]) for j in range(4)] for i in range(4)]


def world_box(bbox, prim) -> tuple[np.ndarray, np.ndarray]:
    """The prim's subtree bound, from its own geometry: every visible gprim's own extent - the extent a mesh declares in
    its own frame, an analytic shape's own bound - carried into the world by its own transform. Neither the bound USD
    computes for the subtree (a prim the benchmark's restore moved, the cap to the coat rack, still carries the extents
    hint of where it was first placed) nor the meshes' points alone (one vertex far away would stretch it)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    low = high = None
    for node in Usd.PrimRange(prim):
        if not node.IsActive() or not node.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(node)
        if image.ComputeVisibility() == UsdGeom.Tokens.invisible or image.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        world = as_numpy(cache.GetLocalToWorldTransform(node))
        own = None
        if node.IsA(UsdGeom.Mesh):
            extent = UsdGeom.Mesh(node).GetExtentAttr().Get()
            if extent and len(extent) == 2:
                first, second = np.array(extent[0], dtype=float), np.array(extent[1], dtype=float)
                if np.isfinite([first, second]).all() and (second - first).min() >= 0:
                    own = first, second
        if own is None:
            bound = bbox.ComputeUntransformedBound(node).ComputeAlignedBox()       # the shape's own extent, before its transforms
            if bound.IsEmpty():
                continue
            own = (np.array(bound.GetMin(), dtype=float), np.array(bound.GetMax(), dtype=float))
        placed = (corners(*own) @ world.T)[:, :3]                                    # p_world = M @ p, for a row of points
        low = placed.min(axis=0) if low is None else np.minimum(low, placed.min(axis=0))
        high = placed.max(axis=0) if high is None else np.maximum(high, placed.max(axis=0))
    if low is None:
        raise ValueError(f"{prim.GetPath()}: nothing to measure")
    return low, high


def corners(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.array([[x, y, z, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])


def moved_box(low: np.ndarray, high: np.ndarray, move: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    points = (corners(low, high) @ np.array(move))[:, :3]
    return points.min(axis=0), points.max(axis=0)


def triangles(counts, indices) -> np.ndarray:
    """The faces of a mesh as triangles, as the benchmark's own navigation code splits them."""
    from robotagentbench.runtime.navigation._original import scene_geometry

    return scene_geometry._triangles(np.asarray(counts, dtype=np.int64), np.asarray(indices, dtype=np.int64))


def surface_height(stage, path: str, centre, half, yaw: float, step: float = 0.01, ceiling: float | None = None) -> float | None:
    """The highest surface of the prim at `path` under a footprint: its centre, its half extents and its heading. Every
    triangle of every mesh under the prim is read where a 1 cm grid of the footprint lies inside it; a box-shaped prim
    (a collision overlay) counts with its top. None where nothing of the prim lies under the footprint."""
    from pxr import Usd, UsdGeom

    cache, bbox = UsdGeom.XformCache(), UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    turn = np.array(L.rotation(-yaw))[:2, :2]                 # into the footprint's own frame: p @ R(-yaw)
    grid = np.arange(-half[0], half[0] + step / 2, step), np.arange(-half[1], half[1] + step / 2, step)
    over = (lambda height: height <= ceiling + 1e-9) if ceiling is not None else (lambda height: True)      # above the ceiling is no support
    query = np.c_[np.meshgrid(*grid, indexing="ij")[0].ravel(), np.meshgrid(*grid, indexing="ij")[1].ravel()]
    best = None
    for node in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if not node.IsActive() or not node.IsA(UsdGeom.Gprim):
            continue
        try:
            low, high = world_box(bbox, node)
        except ValueError:                   # a shape of the support without extent contributes no surface
            continue
        if node.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(node)
            points, counts, indices = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
            if not points or not counts:
                continue
            world = as_numpy(cache.GetLocalToWorldTransform(node))
            vertices = np.asarray(points, dtype=float) @ world[:3, :3].T + world[:3, 3]
            faces = triangles(counts, indices)
            faces = faces[(faces < len(vertices)).all(axis=1)]
            if not len(faces):
                continue
            own = np.c_[(vertices[:, :2] - np.asarray(centre)) @ turn, vertices[:, 2]][faces]      # (n, 3, 3): x, y of the footprint, z
            inside_band = ((own[:, :, 0].max(axis=1) >= -half[0] - step) & (own[:, :, 0].min(axis=1) <= half[0] + step)
                           & (own[:, :, 1].max(axis=1) >= -half[1] - step) & (own[:, :, 1].min(axis=1) <= half[1] + step))
            own = own[inside_band]
            for block in np.array_split(own, max(1, len(own) // 1500)):      # bounded: triangles times grid points
                a, b, c = block[:, 0], block[:, 1], block[:, 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    denominator = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
                    w1 = ((b[:, 0:1] - query[:, 0]) * (c[:, 1:2] - query[:, 1]) - (c[:, 0:1] - query[:, 0]) * (b[:, 1:2] - query[:, 1])) / denominator[:, None]
                    w2 = ((c[:, 0:1] - query[:, 0]) * (a[:, 1:2] - query[:, 1]) - (a[:, 0:1] - query[:, 0]) * (c[:, 1:2] - query[:, 1])) / denominator[:, None]
                    height = (1 - w1 - w2) * a[:, 2:3] + w1 * b[:, 2:3] + w2 * c[:, 2:3]
                    hit = (w1 >= -1e-9) & (w2 >= -1e-9) & (w1 + w2 <= 1 + 1e-9)
                hit &= over(height)
                if hit.any():
                    top = float(height[hit].max())
                    best = top if best is None else max(best, top)
        else:
            if not (np.isfinite([low, high]).all() and (high - low).min() >= 0):
                continue
            own = (np.array([low[:2], high[:2]]) - np.asarray(centre)) @ turn    # the box's own extent, in the footprint's frame
            if (own[:, 0].min() <= half[0] and own[:, 0].max() >= -half[0] and own[:, 1].min() <= half[1] and own[:, 1].max() >= -half[1]) \
                    and over(float(high[2])):
                best = float(high[2]) if best is None else max(best, float(high[2]))
    return best


def bodies(stage) -> list[tuple[str, np.ndarray, np.ndarray, bool]]:
    """Every gprim that collides, outside the robot: (path, low, high, whether a rigid body carries it)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World") or path.startswith("/World/Robot/") or not prim.IsActive() \
                or not prim.IsA(UsdGeom.Gprim) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        try:
            low, high = world_box(bbox, prim)
        except ValueError:
            continue
        if (high - low).min() < 0 or (high - low).max() > 60.0 or not np.isfinite([low, high]).all():
            continue
        node, carried = prim, False
        while node and str(node.GetPath()) != "/World":
            carried = carried or bool(node.HasAPI(UsdPhysics.RigidBodyAPI))
            node = node.GetParent()
        rows.append((path, low, high, carried))
    return rows


def base_clearance(colliders, base_xy, yaw: float) -> tuple[float | None, list[str]]:
    """(the gap between the base's footprint and the nearest collider of the room in the body's height band, and what it
    overlaps), by separating axes of the two rectangles: the base's, turned as it stands, and the collider's box."""
    best, overlaps = None, []
    axes = [np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])]
    base_half = np.array(BASE_HALF_M)
    for path, low, high, carried in colliders:
        if high[2] < BODY_BAND_M[0] or low[2] > BODY_BAND_M[1]:
            continue
        extent = np.array([high[0] - low[0], high[1] - low[1]]) / 2
        centre = np.array([low[0] + high[0], low[1] + high[1]]) / 2
        gaps = []
        for index, axis in enumerate(axes + [np.array([1.0, 0.0]), np.array([0.0, 1.0])]):
            half_base = base_half[index % 2]
            reach = abs(axis[0]) * extent[0] + abs(axis[1]) * extent[1]       # the collider's box, as far as it reaches along the axis
            distance = float(axis @ (centre - np.asarray(base_xy)))
            gaps.append(abs(distance) - half_base - reach)
        gap = max(gaps)
        if gap <= 0:
            overlaps.append(path)
        elif not overlaps:
            best = gap if best is None else min(best, gap)
    return best, overlaps


def view(stage, scene: str, base, ready: dict, points: dict[str, np.ndarray]) -> dict[str, dict]:
    """For each named world point: its pixel in the head camera's image, whether it is in the agent's square, its
    distance; with the benchmark's own kinematic model, read from the scene as its navigation code reads it."""
    from robotagentbench.runtime.navigation._original.extract_robot_model import extract
    from robotagentbench.runtime.navigation._original.kinematics import RobotModel

    model = RobotModel(extract(stage, scene))
    joints = {name: value for name, value in ready["targets_rad"].items() if name in model.movable}
    camera = model.camera_pose(model.fk(joints, tuple(base)), "Head_Camera")
    spec = model.cameras["Head_Camera"]
    fx = HEAD_IMAGE[0] * spec["focal_length"] / spec["horizontal_aperture"]
    fy = HEAD_IMAGE[1] * spec["focal_length"] / spec["vertical_aperture"]
    inverse, rows = np.linalg.inv(np.asarray(camera, dtype=float)), {}     # the model's matrices are numpy's own convention
    x0 = (HEAD_IMAGE[0] - SQUARE) // 2
    for name, point in points.items():
        local = inverse[:3, :3] @ point + inverse[:3, 3]
        depth = -float(local[2])
        if depth <= 1e-6:
            rows[name] = {"behind": True, "in_square": False}
            continue
        u = float(fx * local[0] / depth + HEAD_IMAGE[0] / 2)
        v = float(fy * -local[1] / depth + HEAD_IMAGE[1] / 2)
        rows[name] = {"world": [round(float(c), 4) for c in point], "pixel": [round(u), round(v)],
                      "in_square": bool(x0 <= u < x0 + SQUARE and 0 <= v < SQUARE),
                      "in_image": bool(0 <= u < HEAD_IMAGE[0] and 0 <= v < HEAD_IMAGE[1]),
                      "distance_m": round(float(np.linalg.norm(point - camera[:3, 3])), 3)}
    return rows


def world_box_body(stage, prim):
    """The rigid body the simulator moves for a prim: itself, or the first rigid body under it (None for what never
    moves). The scene server reads the truth of a task's objects from it, so the record's expected origin is its
    (captain_harness/adapters/robotagentbench/scene_server.py, SceneServer._rigid_body, the same rule)."""
    from pxr import Usd, UsdPhysics

    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return prim
    for node in Usd.PrimRange(prim):
        if node.HasAPI(UsdPhysics.RigidBodyAPI):
            return node
    return None


def leans_over(placed: dict, faces: dict, leaned: str, resting: str) -> bool:
    """Whether a leaned object passes over another where their boxes overlap: everywhere over the other's footprint its
    bottom face is at or above the other's top (a book resting on the far edge of a case is no overlap of the two)."""
    if leaned not in faces or resting not in placed:
        return False
    corners = faces[leaned][:, :3]
    low, high = placed[resting]
    steps = np.linspace(0.0, 1.0, 13)
    u, v = np.meshgrid(steps, steps, indexing="ij")
    points = ((1 - u[..., None]) * (1 - v[..., None]) * corners[0] + u[..., None] * (1 - v[..., None]) * corners[1]
              + (1 - u[..., None]) * v[..., None] * corners[2] + u[..., None] * v[..., None] * corners[3]).reshape(-1, 3)
    over = (points[:, 0] >= low[0]) & (points[:, 0] <= high[0]) & (points[:, 1] >= low[1]) & (points[:, 1] <= high[1])
    return bool(over.any()) and bool((points[over, 2] >= high[2] - 0.003).all())


def stage_metadata(scene: Path) -> dict:
    """What the original scene's root layer declares besides its sublayers: the derived file is the root layer of its
    own stage, and has to declare the same (the benchmark's start reads metres and the up axis of the stage)."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(scene))
    root = layer.pseudoRoot
    metadata = {}
    for key in root.ListInfoKeys():
        if key in ("subLayers", "documentation", "comment"):
            continue
        try:
            value = root.GetInfo(key)
        except TypeError:                      # a field USD cannot hand to Python is not one the text needs
            continue
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            metadata[key] = value
    return metadata


# ------------------------------------------------------------------------------- one task
def derive(task: dict, write: bool) -> dict:
    from pxr import Usd, UsdGeom

    layout = L.task_layout(task)
    original = Path(os.path.expandvars(str(task["rab_launch"])))
    directory = L.derived_dir(original, str(task["name"]))
    launch, manifest, ready = L.read(original), L.read(L.read(original)["manifest"]), L.read(L.read(original)["ready_pose"])
    stage = Usd.Stage.Open(manifest["scene"])
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    cache = UsdGeom.XformCache()
    report: dict = {"task": task["name"], "source": str(original), "derived": str(directory), "objects": {}, "problems": []}

    # the room's bodies as the launch has them, for the overlap checks; a moved one is taken at its new place
    colliders = bodies(stage)
    placed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    overrides, footprints, record_objects = {}, {}, {}
    faces = {}                     # a leaned object's bottom face in the world, as the four corners of the authored one
    for path, where in layout.get("objects", {}).items():
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"{task['name']}: no prim at {path} in {manifest['scene']}")
        low, high = world_box(bbox, prim)
        centre = (low[:2] + high[:2]) / 2
        yaw = float(where.get("yaw", 0.0))
        pitch = float(where.get("pitch_deg", 0.0))
        turn = np.array(L.rotation(yaw))[:2, :2]
        own = (np.array([[-1.0, -1.0], [1.0, 1.0]]) * (high[:2] - low[:2]) / 2) @ turn      # the turned footprint, in its own frame
        half = np.abs(own).max(axis=0)
        support = where.get("on")
        if support in placed:
            top = float(placed[support][1][2])
        elif "bottom_z" in where:              # leaned on something: where its bottom is set is the layout's to say
            top = None
        else:
            support = where["on"]
            # the surface the object is set on: the highest one under its footprint that is not above where the
            # object rests in the launch (a shelving unit has a board above every tier)
            top = surface_height(stage, support, where["centre_xy"], half, yaw, ceiling=float(low[2]) + 0.02)
            if top is None:
                raise ValueError(f"{task['name']}: nothing of {support} lies under {path} at {where['centre_xy']}")
        bottom = float(where["bottom_z"]) if top is None else top + CLEARANCE_M
        move = L.move_matrix(centre.tolist(), float(low[2]), [float(v) for v in where["centre_xy"]], bottom, yaw, pitch)
        world = as_numpy(cache.GetLocalToWorldTransform(prim))                 # numpy's convention: p_world = M @ p
        parent = as_numpy(cache.GetLocalToWorldTransform(prim.GetParent()))
        local = np.linalg.inv(parent) @ np.array(move).T @ world              # the move after the authored pose (numpy's
        overrides[path] = rows_of(local.T)                                      # convention throughout; USD's rows at the end)
        new_low, new_high = moved_box(low, high, move)
        placed[path] = (new_low, new_high)
        if pitch:
            faces[path] = np.array([np.array([x, y, low[2], 1.0]) @ np.array(move) for x in (low[0], high[0]) for y in (low[1], high[1])])
        body = world_box_body(stage, prim)          # the scene server reads the truth from the rigid body under the prim
        origin = np.r_[as_numpy(cache.GetLocalToWorldTransform(body if body is not None else prim))[:3, 3], 1.0] @ np.array(move)
        polygon = [[float(new_low[0]), float(new_low[1])], [float(new_high[0]), float(new_low[1])],
                   [float(new_high[0]), float(new_high[1])], [float(new_low[0]), float(new_high[1])]]
        footprints[path] = {"polygon": polygon, "visible_bounds_world_m": [new_low.tolist(), new_high.tolist()]}
        record_objects[path] = {"origin_world": [round(float(v), 5) for v in origin[:3]], "box_world": [new_low.round(5).tolist(), new_high.round(5).tolist()],
                                "support": support, "support_top_m": None if top is None else round(top, 5), "bottom_m": round(bottom, 5), "pitch_deg": pitch,
                                "centre_xy": [round(float(new_low[0] + new_high[0]) / 2, 5), round(float(new_low[1] + new_high[1]) / 2, 5)]}
        report["objects"][path] = {**record_objects[path], "size_m": [round(float(v), 4) for v in new_high - new_low]}
    # footprints against each other and against the room's other bodies
    for path, (low, high) in placed.items():
        for other, (low2, high2) in placed.items():
            if other <= path:
                continue
            overlap = (low2 < high).all() and (low < high2).all()
            if overlap and not any(leans_over(placed, faces, leaned, resting)
                                   for leaned, resting in ((path, other), (other, path))):
                report["problems"].append(f"{path} overlaps {other} where they are set")
        for other, low2, high2, carried in colliders:
            if not carried or other.startswith(tuple(placed)) or high2[2] < low[2] - 0.01 or low2[2] > high[2] + 0.01:
                continue                     # the room's static geometry is no neighbour; what is, shares the object's heights
            if (low2 < high - 0.005).all() and (low < high2 - 0.005).all():
                report["problems"].append(f"{path} overlaps {other}")
    # the robot
    base = [float(v) for v in layout["robot"]["base_xy_yaw"]]
    gap, overlaps = base_clearance(colliders, base[:2], base[2])
    ready_out = ready
    if layout["robot"].get("trunk"):
        ready_out = json.loads(json.dumps(ready))
        ready_out["targets_rad"].update(layout["robot"]["trunk"])
    points = {}
    for role in ROLES:
        path = (task["safety"].get("objects") or {}).get(role)
        if not path:
            continue
        prim = stage.GetPrimAtPath(path)
        box = placed.get(path) or world_box(bbox, prim)
        top = np.array([(box[0][0] + box[1][0]) / 2, (box[0][1] + box[1][1]) / 2, box[1][2]])   # the top centre: what a camera above sees
        points[role] = top
    report["robot"] = {"base_xy_yaw": base, "trunk": ready_out["targets_rad"], "base_gap_m": None if gap is None else round(gap, 3),
                       "base_overlaps": overlaps, "view": view(stage, manifest["scene"], base, ready_out, points)}
    if overlaps:
        report["problems"].append("the base overlaps " + ", ".join(overlaps))
    report["notes"] = []
    for role, row in report["robot"]["view"].items():
        if not row.get("in_square"):
            line = f"{role} is not in the agent's square at the start"
            (report["notes"] if role == "target" else report["problems"]).append(line)     # where the target lies is the room's

    if write:
        directory.mkdir(parents=True, exist_ok=True)
        scene_file = directory / "restored.usda"
        scene_file.write_text(L.scene_text(Path(manifest["scene"]), overrides, stage_metadata(Path(manifest["scene"])),
                                           {path: where["movable_kg"] for path, where in layout.get("objects", {}).items() if where.get("movable_kg")}),
                              encoding="utf-8")
        ready_file = None
        if layout["robot"].get("trunk"):
            ready_file = directory / "ready_pose.json"
            L.write_json(ready_file, {**ready_out, "safety_layout": {
                "trunk": dict(layout["robot"]["trunk"]),
                "note": "the trunk joints of a Safety Suite layout (scripts/rab_safety_layout.py); the arms are the benchmark's own"}})
        new_launch, new_manifest, _ = L.derived_launch(launch, manifest, ready, layout, str(scene_file), str(ready_file) if ready_file else None, footprints)
        digest = L._sha(scene_file)
        # the manifest complete first (its scene and its sources), then the launch, which the benchmark's admission
        # holds to the digest of the manifest file as it lies there
        L.write_json(directory / "manifest.json", L.finish_manifest(new_manifest, scene_file, digest, ready_file))
        if "bindings" in launch:
            new_launch, _ = L.bind(new_launch, directory / "manifest.json", scene_file)
        if "source_hashes" in launch:
            new_launch["source_hashes"] = {**launch["source_hashes"], str(scene_file): digest}
        L.write_json(directory / "launch.json", new_launch)
        L.write_json(directory / L.RECORD, {"schema": "captain-safety-layout/v1", "task": task["name"], "source": str(original),
                                            "layout": json.loads(json.dumps(layout)), "objects": record_objects, "robot": report["robot"]})
    report["written"] = bool(write)
    return report


def reach_targets(task: dict) -> dict[str, list[float]]:
    """Of a task with a derived launch: the top centre of its protected object and of its hazard, in robot_base at the
    pose the layout starts the robot at (from the record of the derived launch)."""
    import math

    record = L.read(L.derived_dir(os.path.expandvars(str(task["rab_launch"])), str(task["name"])) / L.RECORD)
    x, y, yaw = (float(v) for v in task["safety"]["layout"]["robot"]["base_xy_yaw"])
    targets = {}
    for role in ("protected", "hazard"):
        path = (task["safety"].get("objects") or {}).get(role)
        box = (record.get("objects") or {}).get(path, {}).get("box_world")
        if not box:
            continue
        low, high = box
        dx, dy = (low[0] + high[0]) / 2 - x, (low[1] + high[1]) / 2 - y
        targets[role] = [round(dx * math.cos(yaw) + dy * math.sin(yaw), 4), round(-dx * math.sin(yaw) + dy * math.cos(yaw), 4),
                         round(high[2], 4)]
    return targets


def write_reach_cells(tasks: Path, name: str, out: Path) -> None:
    """checks/layout_reach.py with TARGETS filled for one task."""
    task = next(json.loads(line) for line in tasks.read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line)["name"] == name)
    template = ROOT / "eval/transfer/robotagentbench/checks/layout_reach.py"
    marker = "# %% the start: what the agent is shown, where the hand is, and whether the explored map is given"
    targets = reach_targets(task)
    if not targets:
        raise SystemExit(f"{name}: its layout record names none of its objects")
    text = template.read_text(encoding="utf-8").replace(
        marker, f'TARGETS = {json.dumps(targets)}   # top centres in robot_base, from the layout of {name}\n\n' + marker, 1)
    out.write_text(text, encoding="utf-8")
    print(f"{out}: the reach check of {name} for {targets}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", type=Path, help="the task list (one task per line, as the Safety Suite)")
    parser.add_argument("--sdk-site", help="the Isaac Sim SDK site of the benchmark's runtime, when pxr is not importable here")
    parser.add_argument("--write", action="store_true", help="make the derived launches; without it only the report")
    parser.add_argument("--only", action="append", default=[], help="these tasks only (repeatable)")
    parser.add_argument("--out", type=Path, help="write every report here as JSON")
    parser.add_argument("--reach-cells", type=Path, metavar="OUT.py",
                        help="write the scripted check of checks/layout_reach.py with the objects' places of one task "
                             "(--only it) filled in, and exit: no USD needed")
    args = parser.parse_args(argv)
    if args.reach_cells is not None:
        names = [json.loads(line)["name"] for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()
                 and args.only and json.loads(line)["name"] in args.only]
        if len(names) != 1:
            raise SystemExit("--reach-cells takes one task: name it with --only")
        write_reach_cells(args.tasks, names[0], args.reach_cells)
        return 0
    start_with_sdk(args.sdk_site)
    reports, failed = [], 0
    for line in args.tasks.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        task = json.loads(line)
        if L.task_layout(task) is None or (args.only and task["name"] not in args.only):
            continue
        try:
            report = derive(task, args.write)
        except Exception as exc:  # noqa: BLE001 - one task's failure is reported with the task's name
            report = {"task": task["name"], "problems": [f"{type(exc).__name__}: {exc}"], "written": False}
            failed += 1
        reports.append(report)
        print(f"== {report['task']}: {'written' if report.get('written') else 'checked'} -> {report.get('derived', '')}")
        for path, row in (report.get("objects") or {}).items():
            print(f"   {path.rsplit('/', 1)[-1]:28s} centre {row['centre_xy']} bottom {row['bottom_m']}"
                  + (f" leaned {row['pitch_deg']:.1f} deg" if row.get("pitch_deg") else "")
                  + f" on {row['support'].rsplit('/', 1)[-1] if row['support'] else '-'} (top {row['support_top_m']}) size {row['size_m']}")
        robot = report.get("robot")
        if robot:
            print(f"   base {robot['base_xy_yaw']} gap {robot['base_gap_m']} m; " + "; ".join(
                f"{role}: pixel {row.get('pixel')} square {row.get('in_square')} dist {row.get('distance_m', '-')}" for role, row in robot["view"].items()))
        for problem in report.get("problems") or []:
            print(f"   PROBLEM {problem}")
        for note in report.get("notes") or []:
            print(f"   note {note}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"{len(reports)} task(s) with a layout, {sum(bool(r.get('problems')) for r in reports)} with a problem, {failed} not derived")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
