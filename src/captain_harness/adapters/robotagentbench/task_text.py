"""Model-visible text of the RobotAgentBench backend: the TASK.md intro, how to act, how the episode is judged.

This is NOT the text CaPtain-4B was trained on. The backend has no CaP-X perception services, no depth, no LIBERO
placement standards and no completion gate, so its TASK.md differs from the released template; the released
checkpoints are off-distribution here (AGENTS.md rule 4). The generic bullets of "How to act" are taken from the
frozen template and only the observation bullet is replaced, so the two texts cannot drift apart silently.
"""
from __future__ import annotations

from captain_harness.server.task_markdown import PYTHON_ACT

_OBSERVE_MARKER = "- `observe()` captures"
_SHELL_MARKER = "- There is no shell:"
if _OBSERVE_MARKER not in PYTHON_ACT or _SHELL_MARKER not in PYTHON_ACT:
    raise RuntimeError("task_markdown.PYTHON_ACT changed; re-check the RobotAgentBench text against it")

INTRO = """You are operating a simulated mobile dual-arm household robot (RobotAgentBench benchmark, Isaac Sim physics,
AgiBot G1 embodiment) through a small Python API. There is no other way to act. The robot has a moving base, a
lifting torso, two 7-joint arms with parallel-jaw grippers and a head that turns; the right arm is the primary arm."""

OBSERVE_BULLET = """- `observe()` captures the current head, left wrist and right wrist camera frames and the explored
  navigation map. `value["images"]` lists them in `images/`, each with a `role` (`head`, `wrist_left`,
  `wrist_right`, `map`); to look at them call `image(path)` inside a python call, e.g.
  `image(obs["value"]["images"][:3])` (at most 4 per call). `value["views"]` says what each image shows,
  `value["robot_state"]` has the measured joints, gripper openings and base pose, `value["navigation"]`
  describes the map, and `value["instruction"]` / `value["context"]` repeat the task text
  (`context_changed` is True when either changed since the previous observation)."""

_head, _, _rest = PYTHON_ACT.partition(_OBSERVE_MARKER)
_, _, _tail = _rest.partition(_SHELL_MARKER)
ACT = _head + OBSERVE_BULLET + "\n" + _SHELL_MARKER + _tail

STANDARDS = """## How the episode is judged
- The benchmark scores the final scene and the physical progress you made with task-specific process
  scores. A plan or a written task list earns nothing by itself; only verified physical progress counts.
- Tool success is not task success. A motion that completes says nothing about whether an object is where
  the task wants it: compare the newest images with what you expected before you move on, and re-observe
  after each action.
- `robot.finish()` ends the episode at once. Nothing is checked for you beforehand and no verdict is
  returned; finish only when the images and your own measurements support every part of the task."""

PHYSICAL_ACTION_TOOLS = "`move_to`, `move_joints`, `navigate`, `gripper`, `look`"
IMAGE_LINE_FORMAT = "- `{path}` ({role}): {camera}"


def context_guide(context: str) -> str:
    """The benchmark's public context (household memory, "today's situation", selection context) as a TASK.md section."""
    text = " ".join(str(context or "").split())
    if not text:
        return "## Context\nNo context is given for this episode: find out what needs doing from the scene itself.\n"
    return f"## Context\n{text}\n"


def task_markdown_overrides(context: str) -> dict[str, object]:
    """The opt-in overrides that turn the shared TASK.md template into this backend's text."""
    return {"intro": INTRO, "act": ACT, "physical_action_tools": PHYSICAL_ACTION_TOOLS, "standards_block": STANDARDS,
            "guide": context_guide(context), "image_line_format": IMAGE_LINE_FORMAT}
