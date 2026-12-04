#!/usr/bin/env python3
"""RobotAgentBench's standalone catalog -> the tasks the harness scene server serves, one task per line.

    python3 -I eval/transfer/robotagentbench/gen_tasks.py $ROBOTAGENTBENCH_ROOT > eval/transfer/robotagentbench/standalone_23.jsonl

The benchmark routes eleven of the 34 standalone tasks to owners of their own (its `run_original_worker`): five
failure-recovery tasks, four atomic-coffee tasks and the two cloth tasks. Each keeps its own line loop, so the harness's
scene_server.py refuses them before Isaac Sim starts, and nothing is listed for them here. What remains are the 23 tasks
that go through the benchmark's generic native execution. The 23 OpenEnd scenarios go through it too, under another
launch schema (`openend.coding_room.launch.v1`); none is listed, because nothing has run one on this backend yet.

The catalog and the three sets are read from the checkout as text (ast: none of the benchmark's code is imported), so
the checkout stays as it is and the script runs under any Python 3.

One line is one prepared launch. `rab_launch` takes the place of `${ROBOTAGENTBENCH_LAUNCH}` in the backend config's
scene.launch_argv for that episode (RabScene): prepare one launch per task where the line says, or edit the path. The
initial state is a saved configuration inside the launch, and the harness's seed selects nothing on this backend: to run
several configurations of a task, add one line per launch with a distinct `name` and the same `rab_task_name`.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

LAUNCH_DIR_ENV = "ROBOTAGENTBENCH_LAUNCH_DIR"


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


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.stderr.write(__doc__)
        return 2
    source = Path(argv[0]).resolve() / "src" / "robotagentbench"
    served, own = split(source / "tasks" / "catalogs.json", source / "simulation" / "original_backend.py",
                        source / "simulation" / "cloth_binding.py")
    for name in served:
        print(json.dumps({"name": name, "rab_task_name": name,
                          "rab_launch": "${" + LAUNCH_DIR_ENV + "}/" + name + ".json"}))
    sys.stderr.write(f"{len(served) + len(own)} standalone tasks: {len(served)} through the generic native execution, "
                     f"{len(own)} on task-specific owners ({', '.join(own)})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
