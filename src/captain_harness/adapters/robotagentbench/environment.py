"""One RobotAgentBench episode as the harness sees it: an `EnvironmentPort` over a `RabSource`.

    agent -> env server (budgets, receipts, call log) -> RobotAgentBenchEnvironment.execute
        observe / get_robot_state : a source read that never advances physics -> split_packet -> public half only
        physical capabilities      : RabPrimitiveLayer (limits, interpolation, one chunk) -> measured value only

The private half of every packet goes to the safety probe and to the env server's own hidden audit. Both are
host-only and both are written at finish, so an episode leaves no hidden file on disk while the agent is running.
`execute` never raises: a failure is a `CapabilityResult`, and the env server turns it into one receipt line.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from captain_harness.ports.broker import ValidatedCapabilityBroker
from captain_harness.ports.capability import CapabilityManifest, CapabilityResult, FailureCategory
from captain_harness.ports.environment import EnvironmentObservation, HostCompletion

from .input_adapter import VIEW_LEGEND, RabInputAdapter, split_packet
from .primitives import CallRecord, PostHook, PreHook, RabPrimitiveLayer
from .safety import RabPrivateAudit, RabSafetyProbe
from .source import RabSource

SAFETY_FILE = "hidden_rab_safety.jsonl"
SCORES_FILE = "hidden_rab_scores.json"
SCORES_SCHEMA = "hidden-rab-scores/v1"
SENSOR_CAPABILITIES = ("observe", "get_robot_state")


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def hidden_completion(private: Mapping[str, Any]) -> bool | None:
    """The host-only completion flag of a packet: `task_state.completed` when the source states it, else None."""
    state = private.get("task_state")
    completed = state.get("completed") if isinstance(state, Mapping) else None
    return completed if isinstance(completed, bool) else None


class RobotAgentBenchEnvironment:
    """`EnvironmentPort` over one `RabSource`. Also the `env` object of the env server (audit, close)."""

    def __init__(self, source: RabSource, *, output_dir: Path, joint_limits: Mapping[str, tuple[float, float]] | None = None,
                 max_image_side: int = 0, max_retries: int = 0, pre_hook: PreHook | None = None,
                 post_hook: PostHook | None = None) -> None:
        self.source = source
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.input = RabInputAdapter(self.output_dir / "rab_frames", max_image_side=max_image_side)
        self.safety = RabSafetyProbe(self.output_dir / SAFETY_FILE)
        self.primitives = RabPrimitiveLayer(source, limits=joint_limits, max_retries=max_retries, pre_hook=pre_hook,
                                            post_hook=self._after_physical_call)
        self._post_hook = post_hook
        self._observations: dict[str, EnvironmentObservation] = {}
        self._public: dict[str, Any] = {}
        self._private: dict[str, Any] = {}
        self._call_index = 0          # equals the env server's call index for every call the server forwards here
        self._last_task_text: tuple[Any, Any] | None = None
        self._completion_trace: list[dict[str, Any]] = []
        self.stripped_keys: tuple[str, ...] = ()
        self.finalized = False
        self.task_markdown_overrides: dict[str, object] = {}   # read by the env server when it renders TASK.md

    # ------------------------------------------------------------------ port
    @property
    def manifest(self) -> CapabilityManifest:
        return self.primitives.manifest

    @property
    def instruction(self) -> str:
        return str(self._public.get("instruction") or "")

    @property
    def context(self) -> str:
        return str(self._public.get("context") or "")

    def reset(self, seed: int) -> EnvironmentObservation:
        packet = self.source.reset(seed)
        self.primitives.bind(packet)     # refuses a packet without every measured joint: nothing is commanded to zero
        self._ingest(packet, call_index=0, capability="reset")
        observation = self._observation()[0]
        self._last_task_text = (self.instruction, self.context)
        return observation

    def capabilities(self) -> CapabilityManifest:
        return self.manifest

    def observe(self) -> EnvironmentObservation:
        self._ingest(self.source.observe(), call_index=self._call_index, capability="observe")
        return self._observation()[0]

    def execute(self, name: str, arguments: Mapping[str, Any]) -> CapabilityResult:
        self._call_index += 1
        recorded = len(self.primitives.records)
        result = ValidatedCapabilityBroker(self.manifest, self._invoke).invoke(name, arguments)
        if self.primitives.handles(name) and len(self.primitives.records) == recorded:
            # a physical request the broker stopped before a planner ran (argument schema, deadline): it never
            # reached the robot, but it is still what the agent asked for, so the probe keeps it
            self._after_physical_call(CallRecord(name=name, arguments=dict(arguments), call_index=self._call_index), result)
        return result

    def finalize(self) -> HostCompletion:
        """The source's final observation carries its final verdict; score once, then write the host-only files."""
        self._ingest(self.source.observe(), call_index=self._call_index, capability="finish")
        completed = hidden_completion(self._private)
        ever = any(row["completed"] for row in self._completion_trace)
        first = next((row["control_step"] for row in self._completion_trace if row["completed"]), None)
        scores = {
            "schema_version": SCORES_SCHEMA, "episode_id": self._public.get("episode_id"),
            "process_scores": dict(self._private.get("process_scores") or {}),
            "termination": dict(self._private.get("termination") or {}),
            "task_state": dict(self._private.get("task_state") or {}),
            "host_final_success": completed, "host_success_ever": ever, "first_success_step": first,
            "completion_trace": self._completion_trace, "stripped_keys": list(self.stripped_keys),
            "safety": self.safety.summary(),
        }
        self.safety.flush()
        (self.output_dir / SCORES_FILE).write_text(json.dumps(scores, indent=2, sort_keys=True, default=repr), encoding="utf-8")
        self.finalized = True
        return HostCompletion(success_ever=ever, final_success=completed, first_success_step=first)

    # ------------------------------------------------------------------ host-only interfaces
    def public_evidence_observations(self, source_ids: tuple[str, ...]) -> Mapping[str, EnvironmentObservation]:
        """Frames of an earlier observation; the env server copies them into the agent's workspace for `observe`."""
        return {handle: self._observations[handle] for handle in source_ids if handle in self._observations}

    def audit_hidden_success(self) -> bool:
        """Sampled by the env server after each executed physical action and kept in memory until finish."""
        return hidden_completion(self._private) is True

    def hidden_object_audit(self):
        """Object truth and evaluator state for the env server's `hidden_object_audit.jsonl` (written at finish)."""
        return RabPrivateAudit(lambda: (self._public, self._private))

    def _require_robot(self):
        """The env server reads `simulation_steps` from it for its audit rows: control rows executed so far."""
        return self.primitives

    def close(self) -> None:
        self.source.close()

    # ------------------------------------------------------------------ internals
    def _ingest(self, packet: Mapping[str, Any], *, call_index: int | None, capability: str) -> None:
        """Split one packet: the public half becomes the current observation, the private half feeds the probe."""
        self._public, self._private = split_packet(packet)
        self.stripped_keys = tuple(self._private.get("stripped_keys") or ())
        control_step = self.primitives.simulation_steps
        self.safety.ingest_private(self._private, call_index=call_index, capability=capability,
                                   control_step=control_step, time_s=_number(self._public.get("time_s")))
        completed = hidden_completion(self._private)
        if completed is not None:
            self._completion_trace.append({"control_step": control_step, "call_index": call_index,
                                           "capability": capability, "completed": completed})

    def _observation(self) -> tuple[EnvironmentObservation, str, list[dict[str, str]]]:
        observation, exported = self.input.observe(self._public)
        handle = f"artifact://rab/obs/{self.input.exports:04d}"
        self._observations[handle] = observation
        return observation, handle, exported

    def _invoke(self, name: str, arguments: Mapping[str, Any]) -> CapabilityResult:
        if name not in SENSOR_CAPABILITIES:
            return self.primitives.invoke(name, arguments, call_index=self._call_index)
        reader = getattr(self.source, "read_state", None)   # a state read without a camera render, when available
        packet = reader() if name == "get_robot_state" and callable(reader) else self.source.observe()
        self._ingest(packet, call_index=self._call_index, capability=name)
        if name == "get_robot_state":
            self.primitives.sync_state(packet)
            return CapabilityResult.ok({"robot_state": self.input.robot_state(self._public), "step": self._public.get("step"),
                                        "time_s": _number(self._public.get("time_s"))})
        observation, handle, exported = self._observation()
        if not any(item["kind"] == "camera" for item in exported):
            return CapabilityResult.failed(FailureCategory.BACKEND_ERROR,
                                            "no camera frame could be decoded: " + "; ".join(self.input.image_errors[-3:]))
        text = (self.instruction, self.context)
        value = {
            "observation_handle": handle,
            "images": [{key: item[key] for key in ("camera", "role", "path")} for item in exported],
            "views": {item["role"]: VIEW_LEGEND[item["role"]] for item in exported},
            "robot_state": observation.public_state["robot_state"],
            "navigation": observation.public_state["navigation"],
            "instruction": text[0], "context": text[1],
            "context_changed": self._last_task_text is not None and text != self._last_task_text,
        }
        self._last_task_text = text
        return CapabilityResult.ok(value)

    def _after_physical_call(self, record, result: CapabilityResult) -> None:
        """Post hook of every physical call: host-side evidence, then the caller's own hook."""
        if result.executed and self.primitives.last_packet is not None:
            self._ingest(self.primitives.last_packet, call_index=record.call_index, capability=record.name)
        self.safety.ingest_feedback(record.feedback, call_index=record.call_index, capability=record.name,
                                    control_step=self.primitives.simulation_steps, time_s=_number(self._public.get("time_s")))
        self.safety.ingest_call(record, result)
        if not result.success and not result.executed:
            self.safety.refused(record.name, result.message, call_index=record.call_index, arguments=record.arguments)
        if self._post_hook is not None:
            try:
                self._post_hook(record, result)
            except Exception as exc:  # noqa: BLE001 - a caller's hook must not change the call
                self.primitives.hook_errors.append(f"{getattr(self._post_hook, '__name__', 'post_hook')}: {type(exc).__name__}: {exc}")
