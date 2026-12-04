"""Transport between the harness and one RobotAgentBench control bridge: one JSON line per request.

On the GPU machine the bridge is the benchmark's own worker process, launched by the operator (its argv comes from
the backend config or the environment, never from the model). The client here speaks the benchmark's lines and, on a
CPU, speaks them to the mock worker (``python -m captain_harness.adapters.robotagentbench.mock_worker``), so the
framing, the request envelope and every reply shape are exercised without a simulator.

The lines (the benchmark's contract):

* the bridge writes one ``ready`` line when it starts (its contract and the first observation) and nothing unprompted;
* ``{"op": "observe"}`` answers ``{"op": "result", "actions_executed": 0, "episode_finished", "observation"}``;
* ``{"op": "execute_actions", "request_id": <uuid>, "episode_id", "expected_step", "actions": [[22 values], ...]}``
  with 1..600 rows answers ``{"op": "result", "actions_executed", "episode_finished", "observation"}``, or the same
  with ``status: "rejected"`` and an ``error`` when the chunk was refused as a whole (then nothing of it ran);
* ``{"op": "close"}`` answers ``{"op": "closed", "result"}``. The result is the benchmark's private one: host-only.

Two rules the client keeps: a request that was sent and not acknowledged is never replayed (its outcome is
uncertain), and there is no reset line: a new episode is a new bridge.
"""
from __future__ import annotations

import json
import os
import selectors
import subprocess
import time
from typing import Any, Callable, Mapping, Protocol
from uuid import uuid4

from .bridge import line_reply
from .contract import BASE_MAX_ABS, BASE_MAX_ACCELERATION, MAX_REPLY_BYTES, MAX_STEPS_PER_CALL, RabActionChunk
from .source import RabChunkOutcome, RabSourceError, RabTransportError


class LineChannel(Protocol):
    """How the source reaches one bridge. Lines end with a newline; None means the bridge ended."""

    def greeting(self) -> str | None:
        """The bridge's first line (``ready``)."""

    def exchange(self, line: str) -> str | None:
        """Write one request line and return the reply line."""

    def close(self) -> int | None:
        """End the bridge; returns the exit code where there is one."""


class InProcessChannel:
    """The bridge object in this process. Lines are encoded and decoded exactly as they would be on a pipe, and the
    bridge may be the benchmark's own: the channel uses only `ready`, `exchange` and `close`.

    ``fail_before`` makes the next so many chunk requests fail before they are delivered (nothing reaches the bridge):
    the one kind of failure a caller may retry.
    """

    def __init__(self, host, *, fail_before: int = 0) -> None:
        self.host = host
        self.fail_before = int(fail_before)
        self.ended = False

    def greeting(self) -> str | None:
        return self._line(self.host.ready)

    def exchange(self, line: str) -> str | None:
        if self.fail_before > 0 and '"execute_actions"' in line:
            self.fail_before -= 1
            raise RabTransportError("the bridge refused the connection before the request was delivered")
        return self._line(lambda: line_reply(self.host, line))

    def _line(self, build: Callable[[], Any]) -> str | None:
        if self.ended:
            return None
        try:
            reply = build()
        except RuntimeError:
            self.ended = True          # the bridge faulted or is closed: on a pipe this is EOF
            return None
        return json.dumps(reply, allow_nan=False) + "\n"

    def close(self) -> None:
        try:
            self.host.close()
        except RuntimeError:
            pass
        self.ended = True


class SubprocessChannel:
    """A bridge process on stdin/stdout. Its stderr goes to the server log (`stderr`, else this process's).

    The environment is filtered like the benchmark's own client filters it: credentials belong to the harness and the
    policy, never to the process that drives the robot.

    `exit_patience_s`: how long `close` lets the bridge end on its own after its stdin closed, and how long after a
    SIGTERM, before it is killed. The benchmark's own client gives its worker 30 s; a simulator's shutdown takes
    longer (the full CaP-X stack's scene gives it more: worker_scene.py).
    """

    SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
    READ_CHUNK = 65536

    def __init__(self, argv, *, env: Mapping[str, str] | None = None, timeout_s: float = 360.0, stderr=None) -> None:
        self.argv = [str(value) for value in argv]
        self.timeout_s = float(timeout_s)
        source = dict(os.environ if env is None else env)
        self.environment = {key: value for key, value in source.items()
                            if not any(marker in key.upper() for marker in self.SECRET_MARKERS)}
        self.buffer = bytearray()
        self.exit_patience_s = (30.0, 30.0)
        self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                        env=self.environment)

    def greeting(self) -> str | None:
        return self._read_line()

    def exchange(self, line: str) -> str | None:
        self.process.stdin.write(line.encode("utf-8"))
        self.process.stdin.flush()
        return self._read_line()

    def _read_line(self) -> str | None:
        selector = selectors.DefaultSelector()
        selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            deadline = time.monotonic() + self.timeout_s
            while b"\n" not in self.buffer:
                if len(self.buffer) > MAX_REPLY_BYTES:
                    raise RabSourceError("the bridge reply exceeded the transport limit", executed=True)
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("the bridge did not acknowledge in time; the request is never replayed")
                data = os.read(self.process.stdout.fileno(), self.READ_CHUNK)
                if not data:
                    return None
                self.buffer.extend(data)
            line, _, rest = self.buffer.partition(b"\n")
            self.buffer = bytearray(rest)
            return line.decode("utf-8")
        finally:
            selector.close()

    def close(self) -> int | None:
        """End the bridge: its stdin closes, it is given `exit_patience_s[0]` to end, SIGTERM, then
        `exit_patience_s[1]`, then it is killed. Returns the exit code where there is one; never raises for a bridge
        that is slow or already gone."""
        try:
            try:
                self.process.stdin.close()
                return self.process.wait(timeout=self.exit_patience_s[0])
            except subprocess.TimeoutExpired:
                pass
            self.process.terminate()
            try:
                return self.process.wait(timeout=self.exit_patience_s[1])
            except subprocess.TimeoutExpired:
                self.process.kill()
                return self.process.wait()
        except (OSError, ValueError):
            return self.process.poll()   # the bridge is already gone
        finally:
            self.process.stdout.close()


class JsonlRabSource:
    """`RabSource` over one bridge. Everything above it (input adapter, primitives, probe, receipts) is bridge-agnostic."""

    protocol = "jsonl"

    def __init__(self, channels: Callable[[], LineChannel]) -> None:
        self.channels = channels
        self.channel: LineChannel | None = None
        self.contract: dict[str, Any] = {}
        self.limits: dict[str, tuple[float, float]] = {}
        self.max_abs = BASE_MAX_ABS                 # base limits: forward m/s, yaw rad/s
        self.max_acceleration = BASE_MAX_ACCELERATION
        self.max_steps = MAX_STEPS_PER_CALL
        self.episode_id = ""
        self.step = 0
        self.finished = False
        self.final_result: Any = None               # the private result of the `closed` reply (host-only)
        self.requests = 0

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int) -> Mapping[str, Any]:
        """Start a new bridge (the seed is the operator's: it is in the bridge's launch, not on the line) and read `ready`."""
        self.close()
        self.channel = self.channels()
        ready = self._read(self.channel.greeting(), writes=False)
        contract = ready.get("contract")
        observation = ready.get("observation")
        if ready.get("op") != "ready" or not isinstance(contract, Mapping) or not isinstance(observation, Mapping):
            raise RabTransportError("the bridge did not announce a ready state")
        self.contract = dict(contract)
        limits = contract.get("joint_limits")
        if not isinstance(limits, Mapping) or not limits:
            raise RabTransportError("the ready state carried no joint limits")
        self.limits = {str(name): (float(pair[0]), float(pair[1])) for name, pair in limits.items()}
        base = contract.get("base") if isinstance(contract.get("base"), Mapping) else {}
        self.max_abs = tuple(float(v) for v in base.get("max_abs", BASE_MAX_ABS))
        self.max_acceleration = tuple(float(v) for v in base.get("max_acceleration", BASE_MAX_ACCELERATION))
        self.max_steps = int(contract.get("max_tool_steps", MAX_STEPS_PER_CALL))
        self.episode_id = str(observation["episode_id"])
        self.step = int(observation["step"])
        self.finished = False
        self.final_result = None
        return dict(observation)

    def close(self, *, end: bool = True) -> None:
        """End the episode. The bridge's private result is kept for the host; a bridge that is already gone is fine.

        With `end` false the bridge's process is left to end on its own: its `close` is not called, and the caller
        keeps the channel it made to reap the process later (a scene that reads the result where the episode ends and
        waits for the simulator's shutdown only afterwards)."""
        channel, self.channel = self.channel, None
        if channel is None:
            return
        try:
            line = channel.exchange(json.dumps({"op": "close"}) + "\n")
            if line is not None:
                reply = json.loads(line)
                if isinstance(reply, dict) and reply.get("op") == "closed":
                    self.final_result = reply.get("result")
        except (OSError, ValueError, RabTransportError, RabSourceError, TimeoutError, subprocess.TimeoutExpired):
            self.final_result = None     # the episode result is then unknown; nothing else is at stake
        finally:
            if end:
                try:
                    channel.close()
                except (OSError, ValueError):
                    pass

    # ------------------------------------------------------------------ reads and writes
    def observe(self) -> Mapping[str, Any]:
        reply = self._call({"op": "observe"}, writes=False)
        if reply.get("op") != "result" or not isinstance(reply.get("observation"), Mapping):
            raise RabSourceError(f"the bridge answered an observation request with op={reply.get('op')!r}")
        return reply["observation"]

    def send_chunk(self, chunk: RabActionChunk) -> RabChunkOutcome:
        """Execute 1..600 rows. A refusal executed nothing; anything else that goes wrong counts as executed."""
        request = {"op": "execute_actions", "request_id": str(uuid4()), "episode_id": self.episode_id,
                   "expected_step": self.step, "actions": [list(row) for row in chunk.rows]}
        reply = self._call(request, writes=True)
        observation = reply.get("observation")
        if reply.get("op") != "result" or not isinstance(observation, Mapping):
            raise RabSourceError(f"the bridge answered a chunk with op={reply.get('op')!r}")
        if reply.get("status") == "rejected":
            raise RabSourceError(f"the bridge rejected the chunk ({reply.get('error') or 'no reason given'}); "
                                 "nothing of it was executed")
        executed = reply.get("actions_executed")
        if type(executed) is not int or not 0 <= executed <= len(chunk.rows):
            raise RabSourceError("the bridge reported a number of executed rows that cannot be right")
        return RabChunkOutcome(packet=dict(observation), executed_rows=executed)

    def _call(self, request: Mapping[str, Any], *, writes: bool) -> dict[str, Any]:
        channel = self.channel
        if channel is None:
            raise RabTransportError("the bridge is not started")
        self.requests += 1
        try:
            line = channel.exchange(json.dumps(request, allow_nan=False) + "\n")
        except RabTransportError:
            raise                     # nothing was sent: the caller may retry
        except (OSError, ValueError, TimeoutError) as exc:
            if not writes:      # a read changes nothing: it may be repeated once the bridge is back
                raise RabTransportError(f"the bridge did not answer the read ({type(exc).__name__})") from exc
            # Sent, but not acknowledged. Whether it ran is unknown, so it counts as executed and is never replayed.
            raise RabSourceError(f"the bridge did not acknowledge the request ({type(exc).__name__}); whether it ran "
                                 "is unknown", executed=True) from exc
        return self._read(line, writes=writes)

    def _read(self, line: str | None, *, writes: bool) -> dict[str, Any]:
        if line is None:
            if writes:
                raise RabSourceError("the bridge ended before it acknowledged the chunk; whether it ran is unknown",
                                     executed=True)
            raise RabTransportError("the bridge ended before it replied")
        try:
            reply = json.loads(line)
        except ValueError:
            raise RabSourceError("the bridge reply was not JSON", executed=writes) from None
        if not isinstance(reply, dict) or not isinstance(reply.get("op"), str):
            raise RabSourceError("the bridge reply was malformed", executed=writes)
        observation = reply.get("observation")
        if isinstance(observation, Mapping) and type(observation.get("step")) is int:
            self.step = int(observation["step"])
        self.finished = self.finished or reply.get("episode_finished") is True
        return reply
