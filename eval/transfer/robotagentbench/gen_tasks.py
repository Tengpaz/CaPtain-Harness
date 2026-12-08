#!/usr/bin/env python3
"""RobotAgentBench's tasks -> the tasks the harness scene server serves, one task per line.

    python3 -I eval/transfer/robotagentbench/gen_tasks.py $ROBOTAGENTBENCH_ROOT > eval/transfer/robotagentbench/standalone_23.jsonl
    python3 -I eval/transfer/robotagentbench/gen_tasks.py --release $RAB_ROOT/SavedConfigurations/release.json \
        > eval/transfer/robotagentbench/release.jsonl
    python3 -I eval/transfer/robotagentbench/gen_tasks.py --release $RAB_ROOT/SavedConfigurations/release.json \
        --launch-of-selection > <a list for a scene server started directly, after restore>

The benchmark routes eleven of the 34 standalone tasks to owners of their own (its `run_original_worker`): five
failure-recovery tasks, four atomic-coffee tasks and the two cloth tasks. Each keeps its own line loop, so the harness's
scene_server.py refuses them before Isaac Sim starts, and nothing is listed for them here. What remains are the 23 tasks
that go through the benchmark's generic native execution.

`--release` reads the benchmark's release of saved initial states (`robotagentbench.compact_initial_states.v1`: one
compact state per task and episode, 30 episodes each) and lists every instance the same generic execution serves: the
short tasks above, the four OpenEnd household scenarios (dinner, visit, outing, tidy_room), the long tasks but the cloth
one (`long_task_18`) and Task Discovery, all through the one hook the harness replaces. Each line names the `selection.json` the benchmark's own
restore writes for that instance (`scripts/rab_scene_launch.py restore`), which the container launcher then serves.
`--launch-of-selection` gives the same instances by the launch file each restored selection names instead, for the scene
server started directly (`launch_of_selections`).

The checkout and the release are read as text (json and ast: none of the benchmark's code is imported), so the checkout
stays as it is and the script runs under any Python 3. The routing of a saved instance is classified here as the
benchmark's `saved_instance_release.restore._owner` does; an opt-in test holds the two against each other.

One line is one prepared episode. `rab_launch` takes the place of `${ROBOTAGENTBENCH_LAUNCH}` in the backend config's
scene.launch_argv for that episode (RabScene): a prepared launch for a scene server started directly, the benchmark's
`selection.json` of a restored instance for the container launcher. The initial state is a saved configuration inside
the launch, and the harness's seed selects nothing on this backend: to run several configurations of a task, add one
line per launch with a distinct `name` and the same `rab_task_name`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

LAUNCH_DIR_ENV = "ROBOTAGENTBENCH_LAUNCH_DIR"
RELEASE_SCHEMA = "robotagentbench.compact_initial_states.v1"
SELECTION = "selection.json"


def assigned_strings(path: Path, name: str) -> list[str]:
    """The strings of `name = frozenset((...))`, or of `frozenset('prefix_' + n for n in (...))`, as that module has it."""
    def strings(item) -> list[str]:
        return [x.value for x in item.elts if isinstance(x, ast.Constant) and isinstance(x.value, str)]

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)):
            continue
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "frozenset"
                and len(call.args) == 1):
            break
        arg = call.args[0]
        if isinstance(arg, (ast.Tuple, ast.List, ast.Set)):
            return strings(arg)
        # `'prefix_' + n for n in (...)`: a prefix applied to short names
        prefix, source = arg.elt, arg.generators[0] if isinstance(arg, ast.GeneratorExp) else (None, None)
        if (isinstance(prefix, ast.BinOp) and isinstance(prefix.op, ast.Add) and isinstance(prefix.left, ast.Constant)
                and isinstance(prefix.right, ast.Name) and isinstance(source.target, ast.Name)
                and source.target.id == prefix.right.id and isinstance(source.iter, (ast.Tuple, ast.List, ast.Set))):
            return [prefix.left.value + x for x in strings(source.iter)]
        break
    raise SystemExit(f"{path}: could not read `{name}` as it is written now")


def split(catalog: Path, original_backend: Path, cloth_binding: Path) -> tuple[list[str], list[str]]:
    """(the standalone tasks that go through the benchmark's generic native execution, those on owners of their own)."""
    standalone = json.loads(catalog.read_text(encoding="utf-8"))["catalogs"]["standalone"]
    if not all(isinstance(name, str) for name in standalone):
        raise SystemExit(f"{catalog}: expected the standalone catalog to be a list of task names")
    owners = (set(assigned_strings(original_backend, "RECOVERY_TASKS"))
              | set(assigned_strings(original_backend, "ATOMIC_COFFEE_TASKS"))
              | set(assigned_strings(cloth_binding, "TASK_NAMES")))
    return [n for n in standalone if n not in owners], [n for n in standalone if n in owners]


SERVED = ("ordinary", "context", "task", "long", "room")     # the owners the generic native execution serves


def instance_owner(row: dict, state: dict) -> str:
    """Where the benchmark's restore routes one saved instance (`saved_instance_release.restore._owner`, read here as the
    rules it applies to the saved state). `ordinary`, `context` and `task` are short tasks, `long` the long tasks with a
    room launch (`long_task_15` launches a short task's, and is a `task`; `long_task_18` is cloth),
    `room` the four OpenEnd scenarios and Task Discovery: all go through the generic native execution. `cloth`,
    `specialized` and `composition` are the owners that keep a line loop of their own."""
    options, request = state.get("launch_options") or {}, state.get("task_parameters") or {}
    name = options.get("task_name", request.get("task_name"))
    kind = state.get("kind", row.get("kind"))
    profile = state.get("source_profile", row.get("source_profile"))     # as `describe` completes the state from its row
    if kind == "cloth" or profile == "cloth":
        return "cloth"
    if profile in ("failure_recovery", "atomic_coffee"):
        return "specialized"
    recipe = state.get("scene_recipe")
    if not isinstance(recipe, dict) or not all(key in recipe for key in ("layout", "plan")):
        raise SystemExit(f"{row.get('task_id')} episode {row.get('episode')}: the benchmark restores saved scenes only, "
                         "and this instance has no original saved scene recipe")
    if options.get("schema") == "openend.coding_room.launch.v1":
        if name and name.startswith("long_task_"):
            return "long"
        if name in ("openend", "task_discovery"):
            return "room"
        raise SystemExit(f"{row.get('task_id')}: a room-owner identity the benchmark's restore does not name")
    if options.get("schema") != "openend.short_task.launch.v1":
        raise SystemExit(f"{row.get('task_id')}: a launch schema the benchmark's restore does not serve")
    if name in ("select_drink", "select_snack", "select_trash", "select_sofa"):
        return "context"                      # short tasks that carry public task context
    policy = (recipe.get("task_scene_policy") or {}).get("task_name")
    if policy in ("microwave_heat_take", "wipe_table", "stock_wooden_tray", "stock_wooden_tray_interference"):
        return "task"                         # short tasks with a saved composition of their own
    return "composition" if policy else "ordinary"     # any other policy: the benchmark asks for an owner of its own


def state_member(entry) -> str | None:
    """Where a saved state is in its release, from the entry the release's index has for it, as the benchmark's own reader
    takes it (`saved_instance_release.restore._member`: a `path`, with the `bytes` and `sha256` it holds the file to, which
    its restore verifies). None where there is no such path, or it leads out of the release."""
    relative = entry.get("path") if isinstance(entry, dict) else None
    if (not isinstance(relative, str) or relative.startswith("/") or ".." in Path(relative).parts
            or "\\" in relative or Path(relative).as_posix() != relative):
        return None
    return relative


def release_rows(release: Path) -> tuple[list[dict], dict[str, list[str]]]:
    """One row per saved instance the generic native execution serves; and the instances it does not serve, by owner."""
    raw = release.read_bytes()
    bank = json.loads(raw)
    if bank.get("schema") != RELEASE_SCHEMA or not isinstance(bank.get("instances"), list):
        raise SystemExit(f"{release}: expected the benchmark's release of saved initial states ({RELEASE_SCHEMA})")
    digest = hashlib.sha256(raw).hexdigest()
    rows, refused, seen = [], {}, set()
    for row in bank["instances"]:
        task, episode = row.get("task_id"), row.get("episode")
        if (not isinstance(task, str) or not task or type(episode) is not int or not 1 <= episode <= 30
                or (task, episode) in seen):
            raise SystemExit(f"{release}: every instance needs one task_id and an episode from 1 through 30, once")
        seen.add((task, episode))
        relative = state_member(row.get("state"))
        if relative is None:
            raise SystemExit(f"{release}: {task} episode {episode}: the saved state must be a member of the release")
        state = json.loads((release.parent / relative).read_text(encoding="utf-8"))
        owner = instance_owner(row, state)
        if owner not in SERVED:
            refused.setdefault(owner, []).append(f"{task}_e{episode:02d}")
            continue
        name = f"{task}_e{episode:02d}"
        rows.append({"name": name, "rab_task_name": task, "rab_episode": episode, "rab_owner": owner,
                     "rab_actual_seed": row.get("actual_seed"), "rab_release_sha256": digest,
                     "rab_launch": "${" + LAUNCH_DIR_ENV + "}/" + name + "/" + SELECTION})
    order = sorted(rows, key=lambda r: (r["rab_task_name"], r["rab_episode"]))
    return order, {owner: sorted(set(names)) for owner, names in sorted(refused.items())}


def standalone(source: Path) -> tuple[list[dict], list[str]]:
    served, own = split(source / "tasks" / "catalogs.json", source / "simulation" / "original_backend.py",
                        source / "simulation" / "cloth_binding.py")
    rows = [{"name": name, "rab_task_name": name,
             "rab_launch": "${" + LAUNCH_DIR_ENV + "}/" + name + ".json"} for name in served]
    return rows, own


RESTORED_SELECTION = "robotagentbench.restored_compact_initial_state.v1"


def launch_of_selections(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """The rows with `rab_launch` the launch file each restored selection names, for a scene server started directly (it
    takes a launch; the container launcher takes the selection). Read after `scripts/rab_scene_launch.py restore`, from
    `$ROBOTAGENTBENCH_LAUNCH_DIR/<name>/selection.json` as the benchmark wrote it: nothing of it is imported. A selection
    that is not there yet, or that belongs to another runtime than `$ROBOTAGENTBENCH_RUNTIME` (the benchmark restores one
    task into a runtime of its own), leaves its row out and is named in the second list."""
    launch_dir, runtime = os.environ.get(LAUNCH_DIR_ENV), os.environ.get("ROBOTAGENTBENCH_RUNTIME")
    if not launch_dir or not runtime:
        raise SystemExit(f"--launch-of-selection needs {LAUNCH_DIR_ENV} and ROBOTAGENTBENCH_RUNTIME in the environment")
    kept, left = [], []
    for row in rows:
        try:
            selection = json.loads((Path(launch_dir) / row["name"] / SELECTION).read_text(encoding="utf-8"))
            launch = selection["launch"] if selection.get("schema") == RESTORED_SELECTION else None
            if not isinstance(launch, str) or not launch.startswith("/"):
                raise ValueError("no launch")
        except (OSError, KeyError, ValueError):
            left.append(f"{row['name']} (not restored)")
            continue
        if Path(selection.get("runtime", "")) != Path(runtime):
            left.append(f"{row['name']} (restored into another runtime)")
            continue
        kept.append({**row, "rab_launch": launch})
    return kept, left


def emit(rows: list[dict], refused: dict[str, list[str]], left: list[str] = ()) -> None:
    for row in rows:
        print(json.dumps(row))
    served = Counter(row["rab_owner"] for row in rows)
    text = (f"{len(rows)} saved instances through the generic native execution ("
            + ", ".join(f"{n} {owner}" for owner, n in sorted(served.items())) + "); not served: "
            + ("; ".join(f"{len(names)} on the {owner} owner" for owner, names in refused.items()) or "none"))
    if left:
        text += f"; no launch file for {len(left)}: " + ", ".join(left)
    sys.stderr.write(text + "\n")


def main(argv: list[str]) -> int:
    if len(argv) == 1 and not argv[0].startswith("-"):
        rows, own = standalone(Path(argv[0]).resolve() / "src" / "robotagentbench")
        for row in rows:
            print(json.dumps(row))
        sys.stderr.write(f"{len(rows) + len(own)} standalone tasks: {len(rows)} through the generic native execution, "
                         f"{len(own)} on task-specific owners ({', '.join(own)})\n")
        return 0
    if len(argv) == 2 and argv[0] == "--release":
        emit(*release_rows(Path(argv[1]).resolve()))
        return 0
    if len(argv) == 3 and argv[0] == "--release" and argv[2] == "--launch-of-selection":
        rows, refused = release_rows(Path(argv[1]).resolve())
        rows, left = launch_of_selections(rows)
        emit(rows, refused, left)
        return 0
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
