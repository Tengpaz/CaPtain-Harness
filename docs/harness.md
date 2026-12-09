# CaPtain-Harness reference

CaPtain-Harness is the policy-facing harness of **CaPtain: A Pipeline for Post-Training Code-as-Policy Robot Agents**.
A vision-language model controls a robot by writing Python against a fixed robot API of low-level perception and motion
primitives. CaPtain-4B and CaPtain-4B-SFT were trained in this harness on LIBERO and evaluated in it on LIBERO,
LIBERO-PRO, LIBERO-Plus, LIBERO-MAX, RoboTwin 2.0, RoboDojo, SimplerEnv and CaP-Bench. The same API runs on a real robot
through the hardware backend interface.

The model sees only:
- images;
- its own code and the code's output;
- receipts of the robot calls.

The simulator state and the success predicate never leave the host process.

```
 vLLM policy (OpenAI-compatible chat, thinking on)        SAM3 :8114        Molmo2-8B :8122
        ^  messages + images                                  ^ perception      ^
        |                                                     |                 |
 ReAct driver  (src/captain_harness/react, scripts/react_episode.py)
   - one tool: `python` = persistent Python 3.11 session in a bwrap sandbox (python-runtime/v1)
   - per-request view with context compaction (64k window), tool-output cap + spill, image budget
        |  robot.py (stdlib HTTP client): 22 capabilities + finish() installed as plain functions
        v
 environment server  (src/captain_harness/server/env_server.py), one episode per process
   - capability layer (src/captain_harness/adapters/capx): perception, IK, guarded Cartesian motion, contact / geometry evidence
   - receipts: one <=300-char line per robot call appended to the cell output
   - completion gate: finish() is checked against the agent's OWN public measurements (never simulator state)
   - LIBERO backend (src/captain_harness/adapters/libero), LIBERO-PRO / LIBERO-Plus / LIBERO-MAX variants (server/libero_variants.py)
   - transfer backends: RoboTwin 2.0, RoboDojo, SimplerEnv (adapters/robotwin2, robodojo, simplerenv), CaP-Bench (adapters/capgym)
   - hardware backend interface for real robots (adapters/hardware)
   - hidden state (host only): success predicate, object poses, per-request marks used by the RL simulator critic
```

## What the model sees

- **The `python` tool.** It is a persistent session that runs `import robot; from robot import *` at start-up.
  - Variables persist across calls.
  - Each cell times out after 600 s; a crash restarts the session.
  - There is no shell.
- **What a cell returns** (`react/python_repl.py`):
  - status and time;
  - stdout and the value of the last expression;
  - a trimmed traceback;
  - one receipt line per robot call;
  - the names of variables that changed;
  - up to 4 images attached with `image(path)`.
- **The robot API: 22 capabilities plus `finish(note)`.**
  - Capabilities: `observe`, `segment`, `select_detection`, `point`, `mark_point`, `track_target`, `read_motion_trajectory`, `get_robot_state`, `gripper_state`, `move_to` (an absolute EEF pose, or one jaw command), `hold`, `recover`, `release`, `preview_motion`, `measure_image_points`, `transform_pose`, `robot_geometry`, `check_motion`, `inspect_contact_geometry`, `compare_object_observations`, `inspect_release_geometry`, `measure_object_geometry`.
  - There are no grasp or place macros.
  - Results are dicts of the form `{success, executed, failure_category, message, value, diagnostics, budget}`; failures never raise.
- **TASK.md** is rendered by `server/task_markdown.py` and inlined into the first request. It contains:
  - the instruction;
  - how to act;
  - the standards the final scene is judged by;
  - the API signatures.
- **Budgets** (eval protocol): 60 model requests, 150 physical actions, 600 tool calls, 1080 s of wall time.
- **Completion gate** (`adapters/capx/completion_gate.py`).
  - `finish()` is accepted only if the agent's own recorded measurements support every goal: XY ≤ 2 cm, knob ≥ 0.35 rad, side ≤ 4 cm, and a fresh measurement per goal.
  - A rejection returns the numbers and the episode continues. After 2 rejections the finish passes.
  - The host then scores the final state once with the hidden LIBERO predicate. The agent never sees the verdict.
- **Context policy.**
  - The window is 65,536 tokens; compaction uses the deterministic `window` strategy: programmatic facts plus the most recent 16k tokens of whole turns.
  - Tool outputs are capped at 4,000 tokens; the full text is spilled to `.tool_output/` in the workspace.
  - At most 12 images are kept and at most 4096 output tokens are generated per request.

## Install

See [INSTALL.md](../INSTALL.md) (harness, agent Python, perception services, per-benchmark simulators) and
[`scripts/download_models.sh`](../scripts/download_models.sh) for the model weights.

## Run one evaluation episode with a served model

```bash
# policy: CaPtain-4B (or CaPtain-4B-SFT) with vLLM 0.29 (Qwen3.5 support), one GPU
services/serve_policy.sh YijiaFan/CaPtain-4B 8600          # or a local model dir

# one LIBERO episode with the paper protocol (T=1, top_p=1, 60-request cap, 1080 s, thinking on)
POLICY_URL=http://127.0.0.1:8600/v1 STUDENT_PYTHON=$STUDENT_PYTHON EGL_DEVICE=0 \
  eval/run_episode.sh libero_spatial 0 11 runs/demo
cat runs/demo/libero_spatial_0_seed-11/episode_result.json   # host_final_success, agent_finished, termination_reason, ...
```

An episode directory contains:
- `driver/transcript.jsonl`, `driver/views.jsonl` and `driver/requests.jsonl`: exactly what the model was sent and what it returned;
- `calls.jsonl`: every robot call with its receipt;
- `workspace/`: TASK.md, NOTES.md and the images;
- `server.log`;
- host-only audit files such as `hidden_*` (the model never sees them).

Seeds:
- **Seeds 11–16** select the official LIBERO init states `init_states[seed % 50]`. These are the held-out states of the paper; CaPtain training never used them.
- **Seeds ≥ 1000** select freshly sampled valid initial states from `data/libero_fresh_init/` (seed 1000+k gives state k). They are used for training-style rollouts.

## Reproduce the paper's evaluations

```bash
export POLICY_URL=http://127.0.0.1:8600/v1 STUDENT_PYTHON=~/envs/student-py311/bin/python EGL_DEVICE=0
python3 eval/run_jobs.py eval/tasks/libero_official_240.tsv     --out runs/captain-4b --parallel 8
python3 eval/run_jobs.py eval/tasks/libero_pro_postask_800.tsv  --out runs/captain-4b --parallel 8 --artifacts <CaPtain-artifacts>/eval
python3 eval/run_jobs.py eval/tasks/libero_plus700_pro160.tsv   --out runs/captain-4b --parallel 8
python3 eval/run_jobs.py eval/tasks/libero_max_160.tsv          --out runs/captain-4b --parallel 8 --artifacts <CaPtain-artifacts>/eval
python3 eval/summarize.py eval/tasks/libero_official_240.tsv runs/captain-4b
```

| Task list | Episodes | CaPtain-4B host / strict | CaPtain-4B-SFT host / strict |
|---|---|---|---|
| `libero_official_240.tsv`: LIBERO, 4 suites × 10 tasks × official states 11–16 | 240 | 73.8 / 67.5 | 55.4 / 52.1 |
| `libero_pro_postask_800.tsv`: LIBERO-PRO Pos+Task, 6-cell mean | 600 | 78.5 / 71.5 | 59.5 / 56.7 |
| same, 8-cell mean | 800 | 68.6 / 58.9 | 49.2 / 45.1 |
| `libero_plus700_pro160.tsv`: LIBERO-Plus, 7 categories | 700 | 66.1 / 59.0 | 48.6 / 44.6 |
| same: LIBERO-PRO, 4 categories | 160 | 68.8 / 60.6 | 48.8 / 48.1 |
| `libero_max_160.tsv`: LIBERO-MAX Dynamic / Base | 80 / 80 | 61.2 / 70.0 host | 40.0 / 51.2 host |

How to read the table:
- **Host success** means the hidden goal predicate holds at the end of the episode.
- **Strict success** additionally requires that the agent called `finish()` itself.
- Sampling is at T = 1, so a re-run gives numbers within the binomial noise of these values.
- `eval/summarize.py` reproduces the table from the original episode directories exactly.

Details of the LIBERO-PRO Pos+Task protocol:
- Pos uses the released `*_swap` files and Task the `*_task` files, with init states 1–10.
- 5 of the 800 starts are physically invalid and were replaced by the next valid state, by a rule fixed before any model was run.
- The frozen states and the rule are stored with sha256 hashes in `CaPtain-artifacts/eval/libero_pro_postask/manifest.json`.

Hardware and time:
- One 80 GB GPU serves the policy and runs ≤ 8 concurrent episodes. A second GPU hosts SAM3 + Molmo2-8B (≈ 30 GB) and EGL rendering.
- With CaPtain-4B an episode takes a median of ~6 min of wall time (p90 ~12 min). The official 240 episodes take about 3–4 h on 8 parallel lanes.
- Each episode also needs about one CPU core for MuJoCo and the sandboxed Python.

## Hooks used by RL training (default-off)

These hooks are used by the RL trainer of [CaPtain](https://github.com/waltstephen/CaPtain) (`rl/`) and change nothing when they are off:
- `--mark-requests` (driver): before each model request, the driver asks the server to log a host-only `hidden-request-mark/v1` row in `hidden_request_marks.jsonl`. The row holds the request index, action index, time and the hidden object state (`adapters/libero/hidden_object_audit.py`). The simulator critic is computed from these rows.
- **Live marks:** if a file `.live_request_marks` exists in the episode output directory, marks are also appended as they are taken. The RL early stop uses this.
- `CAPTAIN_FAST_LOOP=1` / `CAPTAIN_LAZY_RENDER=1`: a faster MuJoCo control loop and on-demand camera rendering. Physics, tool responses and depth are bit-identical; RGB differs by ≤ 1 intensity level on < 0.05% of pixels, the same as renderer nondeterminism.
- **Per-state visual variation** (light intensity and position, a small agentview camera jitter, material tints) is applied only for fresh-init states whose sidecar carries a `visual` list. It is used for the wide-layout RL start pool and never for official seeds.

## Tests

```bash
.venv-libero/bin/python -m pytest -q tests/test_react_*.py tests/test_server_env_server.py tests/test_import_boundaries.py tests/test_transfer_wiring.py tests/test_robotagentbench_adapter.py   # driver + server + transfer wiring + RobotAgentBench adapter, seconds
.venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py        # the 22 capabilities over the RobotAgentBench scene double, seconds
MUJOCO_GL=osmesa .venv-libero/bin/python -m pytest -q                                                                          # everything, ~20 min CPU
```

Some adapter tests in the full suite have long-standing failures that already exist in the evaluated snapshot; see [RELEASE_NOTES.md](../RELEASE_NOTES.md).

## Design rules

1. **Three layers, one direction.**
   - `adapters`/`ports` know the environment; `server` wraps one episode; `react` knows only workspaces, tools, text, images and a model API.
   - `react` must not import `server` or `adapters` and must not use robot, LIBERO or task vocabulary (`tests/test_import_boundaries.py`).
2. **Hidden state stays hidden.**
   - `check_success` appears once, at adapter construction.
   - Nothing served over HTTP carries poses, contacts or the predicate value.
   - The episode output directory, which holds the hidden audit files, is hidden from the sandbox.
3. **Budgets live in the server.** Every request counts. The driver stops on the wall deadline, the request cap, or when the model stops calling tools.
4. **Do not change model-visible text** (TASK.md, tool descriptions, receipts, request template) when you evaluate the released checkpoints. CaPtain-4B was trained on exactly this text.
   - The request template `react/prompts/captain.request.json` is a captured Codex-CLI code-mode request, including its system prompt ("You are Codex, ...").
   - The released models expect this template.

## Backends

| Suite(s) | Backend | Used for |
|---|---|---|
| `libero_spatial/object/goal/10/90` (+ `--libero-variant pro\|plus`, `--max-case`) | `adapters/libero`, `server/libero_setup.py`, `server/libero_variants.py` | training and the LIBERO / LIBERO-PRO / LIBERO-Plus / LIBERO-MAX evaluations (`eval/`) |
| `robotwin2_sim` | `adapters/robotwin2` (SAPIEN 3 scene server in RoboTwin's env) | RoboTwin 2.0, official Hard protocol ([`eval/transfer`](../eval/transfer/README.md)) |
| `robodojo_sim` | `adapters/robodojo` (Isaac Sim scene server in RoboDojo's env) | RoboDojo, official layouts and action budget |
| `simplerenv_sim` | `adapters/simplerenv` (SAPIEN 2.2 scene server in SimplerEnv's env) | SimplerEnv, WidowX visual matching (Google Robot supported) |
| `capgym_{lift,stack,restack,nut,wipe}` | `adapters/capgym` | CaP-Bench tasks rebuilt in robosuite 1.4 |
| `hardware_real` | `adapters/hardware` | a real robot arm through a user-supplied driver |
| `robotagentbench` / `robotagentbench_mock` | `adapters/robotagentbench` | RobotAgentBench input adapter: a real source's suite, and the synthetic CPU episode (below) |
| `robotagentbench_capx` | `adapters/robotagentbench` (scene server under the benchmark's Isaac Sim Python) | RobotAgentBench with the 22 CaP-X capabilities ([below](#robotagentbench-the-full-stack-robotagentbench_capx)) |

The transfer benchmarks, their install steps, official protocol settings and the extra inputs the harness uses on each
of them are described in [`eval/transfer/README.md`](../eval/transfer/README.md).

## RobotAgentBench backend (input adapter, work in progress)

RobotAgentBench ([paper](https://arxiv.org/abs/2610.34649), [code](https://github.com/AetherLabsAI/RobotAgentBench)) is an
open-world household benchmark on Isaac Sim with the AgiBot G1 mobile dual-arm robot. Everything an agent can see or do
goes through one **control bridge**, one JSON line per request. The bridge hands out a `ready` state (the robot's
contract and the first observation), answers `observe` without advancing physics, runs `execute_actions` (1..600 rows of
22 values at 20 Hz: 20 joint targets + base forward velocity and yaw rate; the whole chunk is validated before the first
write) and ends with `close`. Its simulator is entirely behind the `session` and `driver` objects it is given, which is
why the benchmark's own contract tests run on deterministic doubles and why this backend runs on a CPU.

What is in place (`adapters/robotagentbench/`, `tests/test_robotagentbench_adapter.py`):

| Module | Role |
|---|---|
| `contract.py` | the benchmark's public contract as data: 34 measured native joints, the 22-value action order, the base rules, the camera profiles, the map packet, the G1 limits (a fallback) |
| `transport.py` | `JsonlRabSource`, the client of a bridge process (pipes or in-process); a request that was sent and not acknowledged is never replayed |
| `bridge.py` | `LocalBridge`, a CPU stand-in for the benchmark's bridge, and the line loop every bridge speaks |
| `source.py` | `RabSource`, the only seam to the benchmark: `reset`, `observe`, `send_chunk`, `close`, and the harness-side statement of the bridge's rules |
| `input_adapter.py` | `split_packet`: the public half (allowlist) and the host-only half of every observation; images, map, measured state |
| `primitives.py` | the benchmark's control interface as capabilities, with pre / post hooks around every call |
| `safety.py` | the host-only safety probe: contacts, force peaks, toppled or dropped objects, disturbances, context-rule state |
| `mock_source.py`, `mock_worker.py` | a synthetic episode as scene owner and session, in-process or as a bridge subprocess |
| `environment.py`, `episode.py`, `task_text.py`, `worker.py` | the `EnvironmentPort` over a source, the env-server builder, the backend's own TASK.md text, the `--rab-source` factory of the real suite |

**Run it on a CPU** (no simulator, no GPU; `runs/` is not tracked):

```bash
python scripts/rab_mock_episode.py --out runs/rab-mock --no-sandbox        # macOS has no bwrap: development run only
python scripts/rab_mock_episode.py --out runs/rab-mock                     # Linux with bwrap
POLICY_URL=... POLICY_MODEL=... CAPTAIN_API_KEY=... \
  python scripts/rab_mock_episode.py --out runs/rab-mock                   # an OpenAI-compatible model instead of the fixed program
POLICY_URL=... POLICY_MODEL=... CAPTAIN_API_KEY=... CAPTAIN_POLICY_API=1 \
  python scripts/rab_mock_episode.py --out runs/rab-mock                   # one hosted at an API: the images a tool returns in a user message
```

The script runs the production env server (`--suite robotagentbench_mock`), the real `python` tool with `robot.py`, and
the real Loop, so the episode directory has the production layout: `calls.jsonl` (one receipt per call),
`driver/requests.jsonl`, `driver/transcript.jsonl`, `driver/views.jsonl`, and the host-only files below. Without an
endpoint a fixed program plays the model (`SCRIPTED_TURNS` in the script). On macOS there is no bwrap, so the script
refuses to run without `--no-sandbox`; that mode is for development only: nothing isolates the agent's session, and the
hidden files are protected only by being written at finish.

**Suites.** `robotagentbench` attaches to the benchmark's bridge with
`--rab-source captain_harness.adapters.robotagentbench.worker:jsonl_source` and `--rab-config` (template:
`configs/benchmarks/robotagentbench_g1.json`; `worker.argv` is the benchmark's bridge launch, paths as `${VAR}`, and the
process sees no credentials). `robotagentbench_mock` runs the synthetic episode and refuses any other. The two names keep
a synthetic episode from being mistaken for a benchmark result. The bridge has no reset line: the episode is the one the
operator prepared on that machine, and the harness attaches to it.

**What the model sees.** Seven capabilities plus `finish()`: `observe`, `get_robot_state`, `move_joints`, `move_to`,
`navigate`, `gripper`, `look`. There are no perception services on this backend (no `segment`, `point`, depth or
intrinsics). `observe()` returns the three camera frames and the map as images with the roles `head`, `wrist_left`,
`wrist_right` and `map` (`value["views"]` says what each one shows), the measured joints, gripper openings and base state,
the map metadata, and the instruction and public context (`context_changed` when either changed). Receipts are one line
of measured values, as on every backend.

| RobotAgentBench | harness capability |
|---|---|
| joint-target rows (22 values, 20 Hz) | `move_joints`: named targets, interpolated from the measured positions |
| joint targets from an IK solution | `move_to`: the Cartesian goal of one arm, solved by the source |
| base forward velocity / yaw rate | `navigate`: accelerate, cruise, stop, in one base mode |
| gripper joint | `gripper`: open, close, or an opening fraction |
| head yaw / pitch | `look` |

A physical call is one chunk. Limits are never written into the harness: they come from the bridge's `ready` contract
(the composed robot states them). They are enforced without clipping: an out-of-range target fails before anything is
written, with the reason stated by the harness, because the bridge's own refusal names none. The base drives straight or
turns in place, never both, with bounded acceleration, and a zero command has to precede a switch: `navigate` therefore
sends a trapezoidal profile that ends at rest, and a call too short for the requested speed reaches a lower one that the
receipt states. Only a request that provably never left the harness is retried (`--rab-max-retries`, default 0); a failed
native write never is. A chunk the bridge stops early (the episode ends under it) returns `controller_rejected` together
with the rows that did run. `pre_hook` / `post_hook` on the primitive layer receive every call's record (arguments, error,
retries, executed steps, physics feedback).

**Hidden state stays on the host.** `split_packet` builds the public half from allowlists: a field that is not named
there stays on the host, and every dropped field is listed in `stripped_keys` (in the env server's log and in
`hidden_rab_scores.json`). The benchmark's bridge puts only the public observation on the line; whatever a source attaches on the
host (`private_geometry`, `target_bindings`, `task_state`, `process_scores`, `termination`, `safety_events` in the
mock) never reaches a served response, and the tests scan every route and every model request for them. Host-only files, all written at finish: `hidden_rab_safety.jsonl` (one row per physical call and
one per event, in the channels `collision`, `force`, `object`, `disturbance`, `context_rule`, `request`, each carrying the
public `call_index` of `calls.jsonl`), `hidden_rab_scores.json` (process scores, termination, completion trace), and the
env server's `hidden_object_audit.jsonl` and `hidden_success_audit.jsonl`. There is no completion gate on this backend:
the benchmark owns its process scores and completion check, which the host reads once, at finish.

**Inputs beyond the benchmark's official policy observation.** None. The agent gets the benchmark's public observation
only: three RGB cameras, the explored map, the measured joints and base state, the instruction and the public context. It
gets no depth, no camera calibration, no contact or force signal (contacts and force peaks go to the host-side probe
only) and no perception services.

**Checked against the benchmark itself, without a simulator.** With `ROBOTAGENTBENCH_ROOT` pointing at a checkout, one
opt-in test imports the benchmark's stdlib-only modules (third-party code, which is why it is opt-in): it compares
`contract.py` with the benchmark's `interfaces/`, has the benchmark's own observation filter accept the mock's
observation, and runs the mock's session and driver under the benchmark's real `SessionHost` and `serve` loop, with
`JsonlRabSource` driving that real bridge. Nothing in it needs Isaac Sim, a GPU, assets or credentials.

```bash
ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench python -m pytest -q tests/test_robotagentbench_adapter.py
```

**What needs the simulator, and what does not.**
- No simulator: the contract, the bridge client, the input adapter, the primitives, the probe, receipts, budgets, the
  TASK.md text, and the benchmark's own bridge logic (all tested on a CPU).
- Linux x86_64, an NVIDIA GPU and Isaac Sim (the benchmark's own requirement): the bridge process itself, that is the
  images that react to actions, the physics, the tasks and their scores. On the harness side only `worker.argv` changes.
- Not offered by the benchmark's agent-facing interface at all, with or without a simulator: depth, camera intrinsics and
  extrinsics, a wrist contact or force signal, and perception services (SAM3, Molmo). The 22-capability CaP-X stack
  uses all four; the seven capabilities here use none. The full stack below gets them from inside the benchmark's own
  process, as declared extra inputs.

**Not done, or not verified.**
- The benchmark's bridge has not been launched from the harness (no GPU machine here): `worker.argv` is a placeholder in
  the config template, and the client is verified against the mock as a subprocess and against the benchmark's real
  bridge in-process only.
- `move_to` needs a pose solver on the source side (`solve_eef`); the mock has a toy one. The benchmark's own solver
  (starter IK on its embedded G1 kinematics; `mujoco` + `mink`) is not wired in.
- The 22-capability CaP-X stack is a second backend of its own, [`robotagentbench_capx`](#robotagentbench-the-full-stack-robotagentbench_capx),
  with its own scene server; it does not go through this bridge.
- The host-only safety channels (contacts, force peaks, toppled or dropped objects, disturbances) have no source on the
  real bridge: the benchmark's public observation carries none, and its bridge reports the task result once, at `close`.
  The mock exercises them.
- `MockRabSource` is synthetic: its "physics", task and scores are not the benchmark's.
- **The model-visible text differs from the released template.** TASK.md on this backend has its own intro, observation
  bullet, judging note and physical-tool list (opt-in overrides in `task_markdown.py`; the default rendering is unchanged
  and a hash in the tests pins it). CaPtain-4B / CaPtain-4B-SFT are off-distribution here.

## RobotAgentBench, the full stack (`robotagentbench_capx`)

The second RobotAgentBench backend. CaPtain takes the place the benchmark gives to a coding agent (the niche of its
Codex worker: Planner, Executor and Verifier in one loop) and acts with the **22 CaP-X capabilities plus `navigate`** and
`finish()`. The episode stays the benchmark's: a launch its own tooling prepared (one of its saved initial
configurations), its session, scoring, no-progress timeouts, report and shutdown. There are two ways to reach that
episode, and the backend config's `scene.lines` says which:

- **`harness`**, the default: the harness's own scene server *inside* the benchmark's process. It replaces one thing
  inside the benchmark's own worker, the agent-facing line loop that `execute_native` runs at the end. The replacement
  drives the same admitted session one 20 Hz control interval at a time and serves the scene to the harness, over a
  loopback socket or over the server's own stdin and stdout (inside the benchmark's container, which has no network),
  where each arm is an `XR1FacadeEnv` over a MuJoCo twin, as on RoboTwin 2.0 and RoboDojo.
- **`benchmark`**: the benchmark's own worker, unmodified, and the harness an *outside client* of its lines, which is
  how the benchmark's own Codex agent is connected ("The second connection", below).
  Nothing of the benchmark is replaced and nothing of the harness runs in its container. It costs the agent the extra
  inputs of the first way.

**The GPU side has never been run** (no GPU machine here); the CPU doubles run the whole stack on both connections.

| Module | Role |
|---|---|
| `scene_server.py` | GPU side, under the benchmark's Isaac Sim Python: admits the launch as the benchmark's `native_worker.execute` does, replaces `serve`, renders RGB-D with the calibration at a control boundary, reads a wrist force and the hands' pads; without `--output` it places the output where the benchmark's own deployment does, and in the benchmark's container it checks the per-run caches as the benchmark's `enter` does |
| `scene_loop.py`, `scene.py` | the line loop (token, `init`, one reply per command; over a socket, or over pipes with no token) and its client `RabScene`; `launch_command`, shared with the other connection: launches the process, resolves the episode's variables, refuses an unset one and a process that ends before it listens; `lines_of` checks that `scene.lines` and the command's `--lines` agree; keeps the benchmark's private result host-side |
| `worker_scene.py` | the second connection's scene, `WorkerScene`: a client of the benchmark's own worker over its lines (`transport.py` of the input adapter), with the surface of `RabScene`; forward kinematics of the public robot model for the camera mounts; the episode kind read from the launch file |
| `mock_scene_server.py`, `mock_worker.py` | the CPU doubles: the same lines over a synthetic scene with a ray-cast RGB-D renderer, as a task or as a room the benchmark ends (`scene.options.room`); and the input adapter's mock episode as a worker process on the benchmark's lines |
| `sim_driver.py` | `ArmDriver`, the facade's driver protocol over either scene, and `fit_frame` (the stack's 512×512 square with exact intrinsics) |
| `kinematics.py`, `twin.py`, `scripts/rab_export_robot_model.py` | the benchmark's public robot model, read at run time from `ROBOTAGENTBENCH_ROOT` (never vendored: its GenieSim resources are CC BY-NC-SA 4.0), and one arm's MuJoCo twin with the stack's finger convention |
| `capx_environment.py` | `CapXRobotAgentBenchEnvironmentAdapter`: the RoboTwin CaP-X adapter plus `navigate`, the trunk held where it was measured, a static wrist-force calibration, and the builder's hook at `finalize`, which runs before the final flag is read |
| `capx_episode.py` | the env-server builder: refuses an unmeasured calibration, misnamed cameras and a depth or a force no line carries before any scene starts; keeps the benchmark's result host-side; tells the model how a room the benchmark ends is scored and ended, and what the second connection does not carry |
| `scripts/rab_scene_smoke.py` | the first run on a GPU machine as a program (below); with `--camera-file` it writes the camera calibration the second connection needs |
| `scripts/rab_scene_launch.py` | the benchmark's own container: its `restore` for a task list, and the per-episode command that ends in the scene server or in the benchmark's own worker (`--lines`, below) |
| `configs/benchmarks/robotagentbench_g1_capx.json`, `..._docker.json`, `..._worker.json` | the backend config templates: the scene server under Isaac Sim Python, the scene server in the benchmark's container, and the benchmark's own worker driven from outside |
| `eval/transfer/robotagentbench/` | the task lists, their generator, and the scorer ([`eval/transfer/README.md`](../eval/transfer/README.md)) |

**What the agent gets beyond the benchmark's official policy observation.** A run on this backend is a run *with these
inputs* and is not comparable with the benchmark's RGB-only agents. This is the `harness` connection; the `benchmark`
connection has none of the first three rows ("The second connection", below):

| Input | Where it comes from | The official observation |
|---|---|---|
| depth, both cameras | a second render pass with `distance_to_image_plane` on the benchmark's own camera prims | RGB only |
| camera intrinsics, and each camera's pose in `robot_base` | focal length and apertures of the camera prims, the camera and `base_link` world poses read from the stage | no calibration |
| a wrist force per arm | the force through the joint that carries each gripper base (`get_link_incoming_joint_force`), in `robot_base` | no contact or force signal |
| SAM3 and Molmo2-8B | the harness's perception services (`segment`, `point`, …) | none |

`navigate` is not on that list: it maps the base forward velocity and yaw rate of the benchmark's own action interface.
What the official observation has and this backend does **not** give: the explored navigation map, the second wrist
camera, and the full camera frames. The cameras are the stack's two, `agentview` (the head camera) and
`robot0_eye_in_hand` (the primary arm's wrist camera), each the central square of the official frame at 512×512 with
intrinsics that match the crop and the resize exactly, because the stack's model-visible text names exactly these two
cameras and its LIBERO backend fixes that size. The robot's kinematics come from the benchmark's public robot model and
the hand's geometry from the operator's measurements (below): robot properties, not task state. Hidden state is where it
is on every backend: the benchmark's private result and the hand readings are written host-side only
(`robotagentbench/benchmark_result.json`, `episode.json`, `hand_geometry.json`), and the episode directory is hidden
from the sandbox. `eval/transfer/run_episode.sh` hides the benchmark's own directories from the
sandbox as well (its checkout, runtime, lock, output and launch directories: a launch holds the saved initial state,
the output the benchmark's private result), and the scene server, which runs the benchmark's code, gets the harness's
environment without its credentials. **The model-visible text differs from the released template** (TASK.md's intro,
frame and physical-tool list), so the released CaPtain-4B checkpoints are off-distribution here.

**One episode is one saved instance of the benchmark.** The benchmark's initial state is a saved configuration (30 per
task in its release of compact initial states, `robotagentbench.compact_initial_states.v1`) that its own `restore`
writes into a prepared launch; nothing is resampled, and the harness's `--seed` is recorded and selects nothing.
`scene.launch_argv` names the episode; a task's `rab_launch` takes the place of `$ROBOTAGENTBENCH_LAUNCH` for that
episode, so one rendered config serves a task list. The scene server refuses an `init` that names another launch, and it
refuses, before Isaac Sim starts, the eleven standalone tasks the benchmark routes to owners of their own (five
failure-recovery, four atomic-coffee and two cloth tasks), which keep their own line loop. Two task lists, one generator:

| List | Episodes | `rab_launch` is |
|---|---|---|
| `eval/transfer/robotagentbench/standalone_23.jsonl` | the 23 standalone tasks that go through the benchmark's generic native execution | a prepared launch of the operator's (`gen_tasks.py $ROBOTAGENTBENCH_ROOT`) |
| `gen_tasks.py --release <release.json>` | every instance of the release that the same execution serves: those short tasks, the four OpenEnd household scenarios (dinner, visit, outing, tidy_room), the long tasks but the cloth one (`long_task_18`) and Task Discovery | the `selection.json` the benchmark's restore writes for it (`$ROBOTAGENTBENCH_LAUNCH_DIR/<task>_e<episode>/selection.json`) |

The second list is read off the release as text, with the routing of the benchmark's own `saved_instance_release.restore._owner`
(an opt-in test holds the two against each other); the instances on the cloth, failure-recovery and atomic-coffee
owners are counted apart on stderr. Against the release of `saved-instances-0.2.17` (1470 saved instances, 49 tasks): 1110
served, 37 of them episode 1; 360 on the other owners.

**Rooms the benchmark ends: OpenEnd, the long tasks, Task Discovery.** These go through the same hook as the short
tasks, with another result. A short task settles a success flag, and an attempt the agent stops is a scored attempt. A
room session says itself whether its evaluation is valid: the benchmark ends a room by its own rules (for OpenEnd, 120 s
of simulation time without a score increase), and an attempt ended before that is `incomplete`, with no settled score.
The benchmark's own deployment counts such attempts neither as zeros nor as failures, and so does this backend:

- the model is told the rule in its task (`BENCHMARK_ENDED_EPISODE` in `capx_episode.py`): the environment decides when
  the episode ends, simulation time advances only with control steps (`hold()` is one), `finish()` ends the attempt
  itself and an attempt ended before the environment has ended the episode settles no score; so when nothing useful is
  left, hold the pose until the environment ends the episode, then call `finish()`. The timeout in seconds is read from
  the room's dispatcher, not written in the harness;
- the benchmark's private result is read from the scene and kept host-side when the harness's episode ended
  (`at_finish`) and once more after the session was closed (`at_close`); `episode.json` says what the scene said of the
  episode at `init` (a success flag or points, who ends it, the timeout, where the benchmark's own output went). Behind
  the benchmark's own worker the first of those reads *is* the close (below), so both hold the settled result;
- the harness's `host_final_success` is `False` for every OpenEnd episode, because there is no flag: the scorer reads the
  kept result instead ([`eval/transfer/README.md`](../eval/transfer/README.md)).

**The dedicated owners: not served, and why.** The eleven standalone tasks the scene server refuses (five
failure-recovery, four atomic-coffee, two cloth tasks; the cloth owner also owns `long_task_18`) run on the benchmark's
original task-specific interpreters, behind `robotagentbench specialized` and `robotagentbench cloth`. Read from its
code and docs, none of them can take the scene server as the generic worker does:

- each needs an operator JSON of its own schema binding *external audited source assemblies* (identity anchors only
  are in the checkout), a profile runtime of its own (`robotagentbench backends --profile atomic_coffee|failure_recovery|cloth`),
  read-only mounts it verifies through `/proc/self/mountinfo`, and "a dedicated external supervisor" for the GPU lease,
  the dispatch identity, the watchdog and the cleanup. The public package ships none of that: its own model deployment
  (`docker_workflow.restore`) refuses these instances by name, and `simulation/dedicated_delivery.py` writes a namespace
  plan and leaves the supervisor to the operator. The release restores them only with `--owner-config`.
- their line loop is the same robot22 JSONL on the process's stdin and stdout (`serve(host, output_stream=completion)`
  from each owner's own `host` module), but it runs in a grandchild the operators start with `os.execve(..., -I, -S, -B,
  -c <fixed bootstrap>)` and a PYTHONPATH of their own (atomic coffee's is three fixed roots), and `serve` is imported
  inside that interpreter. There is no seam where the harness's loop could replace it without a derived container image.

Two ways remain once an owner runs on the GPU machine under its supervisor. As a *client* of its own protocol, which is
what the benchmark's agents are and what `transport.py` of the input adapter already speaks: the official observation
only (RGB at the owner's sizes, robot state, context, the explored map), so no depth, no camera calibration and no wrist
force. That client exists now for the benchmark's generic worker (`worker_scene.py`, below); for an owner's own line
loop it would be the same client with the owner's launch, and needs the owner to run at all. Or inside, through a
derived image and a per-owner `SceneServer.attach()`, which is a change to the benchmark's deployment. Neither is started
here.

**The bounds of the benchmark's coding-agent trial, and where each lives here.**

| The benchmark's bound | On this backend |
|---|---|
| 200 model responses (`max_model_responses` of its Codex client) | `--max-requests 200` (`eval/transfer/run_episode.sh`) |
| 600 control steps in one tool call | `control.max_steps_per_call` caps each motion; a program with several motions can run longer than the benchmark allows |
| no wall time | `RAB_WALL_TIME` (3600 s): the harness's own |
| no budget of actions or perception calls | `RAB_MAX_ACTIONS`, `RAB_MAX_TOOL_CALLS` (2000 each): the harness's own, sized not to bind |
| session no-progress timeouts | the benchmark's own session, driven as its bridge drives it |

The broker's other limits (60 s, 16 rejections and 1 MB of output per tool call) belong to the harness sandbox here and
are not mapped one to one.

**The twin's assumptions.** EEF = the benchmark's TCP (`gripper_{side}_center_link`, from its public robot contract): z
towards the finger tips, x closing. Two fingers slide apart from the centre line, each by half of `gripper.max_width_m`,
so that the facade reads the jaw's opening as the stack's open fraction; the pair is excluded from self-collision, as on
the other twins. The trunk (torso lift, waist, head) is never commanded: the twin follows its measured joints, and the
stack's detached planning model holds them where the adapter measured them. The public robot model has no hand, so the
benchmark's own task code is the reference for its axes ("native jaw closing axis (hand X)", "extend toward the finger
tips (+hand Z)").

**What the operator measures on the GPU machine.** The benchmark publishes the jaw in joint radians only. The builder
refuses to start without three numbers under `calibration` in the backend config, and guesses nothing:

| Number | Meaning | From the smoke run's `hand` step |
|---|---|---|
| `tcp_offset_local_m` | the grasp centre in the TCP frame, where a held object sits | midway between the two pads, at the middle of the length they share |
| `gripper.max_width_m` | the clear opening between the pads with the jaw fully open | pad separation minus pad thickness |
| `gripper.fingertip_depth_m` | how far the pads reach beyond the TCP along the approach axis | the pads' farthest point |

and one check that is no number: the closing axis read off the pads has to be the TCP's x. If it is not, the twin's
convention does not fit the hand and the code has to change; no config value repairs it.

**The first run on a GPU machine.** In this order; every step stops at the first refusal and says whose it is. One
config file, rendered by hand once and then completed, serves the smoke run, the calibration and every episode
(`RAB_CONFIG`); `run_episode.sh` would otherwise render the template, which has no measurements in it. Either template
can be that file. With the benchmark's own Docker deployment (Isaac Sim inside its image, none on the host), render
`robotagentbench_g1_capx_docker.json`: everything below then runs through the container's stdin and stdout, and the
episode is a restored instance of its release (`restore`, below), which the smoke script takes as `--task`. With Isaac
Sim installed on the host, render `robotagentbench_g1_capx.json` instead:

```bash
export ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench ROBOTAGENTBENCH_PYTHON=<its Isaac Sim Python> \
       ROBOTAGENTBENCH_RUNTIME=<its runtime workspace, the directory holding runtime.json> \
       ROBOTAGENTBENCH_SDK_SITE=<its Isaac Sim site-packages> \
       ROBOTAGENTBENCH_LOCK_ROOT=<its GPU lock directory> ROBOTAGENTBENCH_NATIVE_OUT=<fresh, inside its workspace> \
       ROBOTAGENTBENCH_LAUNCH_DIR=<where its prepared launches are> ROBOTAGENTBENCH_GPU=0 CAPTAIN_HARNESS=$PWD
export RAB_CONFIG=$PWD/runs/rab/config.json
mkdir -p runs/rab
python3 eval/transfer/render_config.py configs/benchmarks/robotagentbench_g1_capx.json "$RAB_CONFIG"
.venv-transfer/bin/python scripts/rab_scene_smoke.py --config "$RAB_CONFIG" --out runs/rab/smoke --task <task.json> \
       --camera-file runs/rab/camera_calibration.json                                         # the file is for the second connection
.venv-transfer/bin/python scripts/rab_scene_smoke.py --config "$RAB_CONFIG" --out runs/rab/calibrate --task <task.json> \
       --calibrate --force-file runs/rab/force_calibration.json                   # step 3
```

In the benchmark's container the same three commands are:

```bash
export RAB_CONFIG=$PWD/runs/rab/config.json ROBOTAGENTBENCH_PYTHON=<the benchmark's host Python> \
       ROBOTAGENTBENCH_LOCK_ROOT=<its GPU lock directory> ROBOTAGENTBENCH_LAUNCH_DIR=<the restored selections> CAPTAIN_HARNESS=$PWD
python3 eval/transfer/render_config.py configs/benchmarks/robotagentbench_g1_capx_docker.json "$RAB_CONFIG"   # after `restore`, below
head -1 eval/transfer/robotagentbench/release.jsonl > runs/rab/first.json     # one line of the list: its rab_launch is a selection.json
.venv-transfer/bin/python scripts/rab_scene_smoke.py --config "$RAB_CONFIG" --out runs/rab/smoke --task runs/rab/first.json \
       --camera-file runs/rab/camera_calibration.json
.venv-transfer/bin/python scripts/rab_scene_smoke.py --config "$RAB_CONFIG" --out runs/rab/calibrate --task runs/rab/first.json \
       --calibrate --force-file runs/rab/force_calibration.json
```

1. **Smoke run.** Needs no calibration number; `<task.json>` names the episode's launch (`rab_launch`). What each step
   has to establish:
   - `init`: `hand_at_init` is a reading, not `null` (`scene/scene_server.log` under `--out` says why otherwise).
     `control_steps_at_init` is what the benchmark's own start-up spent (0 on the double); the stack adds none, and the
     log line of every episode repeats `control_steps_at_first_call`.
   - `frames`: PNG and depth on disk for both cameras, 512×512, depth valid where the room is; **the intrinsics against a
     point you know**: a marker at a measured position has to land on the pixel that `intrinsics` and
     `optical_in_robot_base` say. If the log warns that a camera's aperture aspect differs from its image aspect, the
     renderer may keep one field of view and fit the other; this check says which, and `_calibration` has to follow.
   - `hold`: nothing commanded, five intervals; the joints stay; **the wrist force reads near zero without contact**.
     The stack's release and contact guards are built on that: `release` succeeds only on a measured drop of the force,
     so with `--wrist-force none` every `release` reports `controller_rejected` (the jaw still opens).
   - `arm`: one arm 2 cm along base +x; the error between the asked and the measured TCP. The guarded motion tools stop
     on a tracking error, so a drive that lags limits the step they may take.
   - `hand`: the closing axis, and the three suggested numbers.
   - `base`: about 7.5 cm, at rest when the move ends.
   - `result`: the benchmark's private result.
   - `camera_in_link`, with `--camera-file`: the head camera's optical frame in `head_link2`, read at init and again with
     the head turned. **`max_abs_diff` has to be near zero** for the second connection, which takes that transform as
     fixed and follows the measured joints with the public robot model; if it is not, the model's link is not the
     simulator's and that connection's 3-D points are wrong. The file it writes is `scene.camera_calibration_file` there.
2. **The three numbers** into `calibration` in `$RAB_CONFIG`.
3. **Calibrate**, on a throwaway episode: the stack's own per-episode wrist-force calibration, kept as the static file.
   Put its path into `control.force_calibration_file` of `$RAB_CONFIG`. Without it every episode would calibrate by
   moving both arms before the agent's first call, which a benchmark run must not do.
4. **One episode**: `eval/transfer/run_episode.sh robotagentbench <task.json> runs/rab-first` (the environment of
   `eval/run_episode.sh`: `STUDENT_PYTHON`, `POLICY_URL`, `POLICY_MODEL`, `SAM3_URL`, `MOLMO_URL`), then read
   `episode_result.json`, `driver/transcript.jsonl` and `robotagentbench/scene_server.log` of the episode directory.
5. **The task list**: `python3 eval/transfer/run_jobs.py robotagentbench eval/transfer/robotagentbench/standalone_23.jsonl --out runs/captain-4b/robotagentbench --limit 2`,
   then without `--limit`; the release list (below) the same way, and `eval/transfer/summarize.py robotagentbench <run>`
   for either. One episode at a time: each holds a GPU from minutes of Isaac Sim start-up to its end.

`ROBOTAGENTBENCH_PYTHON` is the command that starts the scene server: the benchmark's Isaac Sim Python on that machine.
The server's paths (`--launch`, `--output`, `--lock-root`) are its own on that machine.

**In the benchmark's own container.** The benchmark's deployment restores its saved instances and runs them in a Docker
image whose containers have no network, so the harness's socket cannot reach a scene server in one. There the scene
lines travel on the container's stdin and stdout, as the benchmark's own agents reach its worker (`scene.transport:
stdio`: binary frames, no token). `scripts/rab_scene_launch.py` is the process the harness starts instead of the scene
server, under the benchmark's *host* Python (the one its `docker_workflow` runs under); it imports the benchmark's
deployment helpers and changes none of their rules:

```bash
export RAB_PY=<the benchmark's host Python> RAB_RUNTIME=<its runtime workspace> RAB_RELEASE=<SavedConfigurations/release.json> \
       ROBOTAGENTBENCH_LAUNCH_DIR=<a directory of your own, outside the runtime and the release's> CAPTAIN_HARNESS=$PWD
python3 -I eval/transfer/robotagentbench/gen_tasks.py --release "$RAB_RELEASE" > eval/transfer/robotagentbench/release.jsonl
"$RAB_PY" scripts/rab_scene_launch.py restore --runtime "$RAB_RUNTIME" --release "$RAB_RELEASE" \
    --tasks eval/transfer/robotagentbench/release.jsonl --output-root "$ROBOTAGENTBENCH_LAUNCH_DIR"   # resumable
"$RAB_PY" scripts/rab_scene_launch.py describe --selection "$ROBOTAGENTBENCH_LAUNCH_DIR/dinner_e01/selection.json"
```

`restore` is the benchmark's own `docker_workflow restore`, once per line of the list, into the `selection.json` the
list's `rab_launch` names. `serve`, which `scene.launch_argv` of `configs/benchmarks/robotagentbench_g1_capx_docker.json`
names, does for one episode what the benchmark's `configure` and `worker_command` do for its own agents: it checks the
selection with the benchmark's `selection()`, prepares the image's per-run caches (a CPU-only container), builds the
benchmark's container command (GPU lock, relocated resources, the per-run overlays, `--network none`, `--interactive`)
and adds two read-only mounts, the harness checkout and the exported robot model; the command ends in the harness's
scene server by path, with the arguments the benchmark's worker gets and `--transport stdio`, and the launcher becomes
the `docker` client, so the end of the harness's episode is the end of the container. Without `scene.output` the
benchmark's own rule places the output of the run (`docker_workflow.output_root`: an owner's output stays in the
owner's directory, which differs for short tasks, OpenEnd, Task Discovery and long tasks). The environment needs
`OMNI_KIT_ACCEPT_EULA=YES`, as the benchmark's own runs do. `RAB_TEMPLATE=robotagentbench_g1_capx_docker.json` makes
`run_episode.sh` render that template; then `ROBOTAGENTBENCH_PYTHON` is the benchmark's host Python, and
`[ROBOTAGENTBENCH_IMAGE]`, `[ROBOTAGENTBENCH_DOCKER_HOST]` name its image and Docker socket. The smoke run, the
calibration and `--camera-file` run over the container's lines as well, so no Isaac Sim Python is needed on the host:
give the episode's restored selection to the smoke script (`--task`, a line of the release list; the CPU tests hold both
transports). An opt-in test holds the command the launcher assembles against the benchmark's own `worker_command` for
the same selection, Docker doubled. Not run.

**The second connection: the benchmark's own worker, from outside.** `scene.lines: "benchmark"`
(`configs/benchmarks/robotagentbench_g1_capx_worker.json`, `RAB_TEMPLATE=robotagentbench_g1_capx_worker.json`) is how the
benchmark's own Codex agent is connected. The launcher's `serve --lines benchmark` builds the same container command and
ends it in the benchmark's own worker, `robotagentbench.model_examples.native_worker`, with the arguments its `enter`
gives it (its output at `<output>/native`); no harness file is mounted and nothing in the container is replaced. The
harness talks to that worker on its stdin and stdout with the benchmark's own lines (`observe`, `execute_actions` with
1..600 rows of 22 values, `close`; the client is `transport.py`, shared with the input adapter), and `WorkerScene` gives
the stack the surface `RabScene` gives it: the state is each reply's observation, a driver step is a chunk, `navigate` is
one chunk for its whole profile. One check the benchmark's `enter` repeats inside the container is not made there (that
the per-run caches are the image's): `container_prefix` makes it on the host first. `scene.lines` and the command's
`--lines` have to agree; the harness refuses a config where they differ.

What the benchmark's lines carry is its official policy observation, and that is all the agent gets from the robot.
Everything else the first connection adds is either estimated, measured once by hand, or absent:

| | First connection (`harness`) | Second connection (`benchmark`) |
|---|---|---|
| depth | rendered | a camera with `depth: "mono"` gets monocular depth estimated from the official RGB (MoGe-2 through `services/depth_server.py`, `--hardware-depth-url`): a perception service, as SAM3 and Molmo are; `depth: false` gives none. `depth: true` is refused |
| camera calibration | read off the stage at init | `scene.camera_calibration_file`: each camera's intrinsics and its optical frame in its link, written once by the smoke run (`--camera-file`); the pose in `robot_base` follows the measured joints through the public robot model (`LinkKinematics`), whose head and wrist links are the ones the benchmark mounts its cameras on. A file that does not fit the images is refused |
| wrist force | read through the wrist joint | none. The stack's state reports 0 N (nothing measured): guarded moves stop on their tracking rules alone, contact is not detected, and `release` opens the jaw by its bounded amount and ends with the unload unconfirmed (`unloaded: false`). The model is told, and told to open the jaw with `move_to(gripper='open')` (`BENCHMARK_LINES_NOTE`) |
| joint velocities | measured | none on the lines: the finite difference of the measured joints between two observations |
| hand geometry | read off the stage | none: the three calibration numbers are measured with the first connection's config |
| the result | readable at any time | only in the reply to `close`. The builder's `at_finalize` therefore **closes the lines where the attempt ends, before the final flag is read**: `host_final_success` is the benchmark's own flag for a task, a room's evaluation is settled or not by the benchmark alone, and `benchmark_result.json` holds the settled result under both `at_finish` and `at_close`. After that no action is taken; what was measured stays readable |
| episode kind | said by the scene at `init` | read from the launch file's schema, as the benchmark's own owner routes it (`openend.coding_room.launch.v1` is a room it ends); the no-progress timeout is not on the lines, so the model is told "a no-progress timeout" without the seconds |
| speed | one render per frame request | one render per reply: every control interval the driver asks for is a request, so a long motion, and a hold until a room ends, cost a render per step |
| where the benchmark's output goes | said at `init` | stated by the launcher in a receipt (`--receipt $CAPTAIN_SCENE_RECEIPT`, written before the container starts), which the scene reads |

So a run on this connection gives the agent the benchmark's official observation and perception services on it, and no
simulator depth, no simulator calibration and no force: the closest of the two to what the benchmark's own agents have,
and the one to compare with them. It needs the first connection's smoke run once, for the camera calibration file
(`ROBOTAGENTBENCH_CAMERA_CALIBRATION`) and the hand's three numbers, and the depth service running
(`CAPTAIN_DEPTH_URL`). The command is the benchmark's own up to the image (an opt-in test holds it against
`worker_command`, Docker doubled, and the receipt against what the scene reads); **no container has been started and
nothing has run against the benchmark's real worker**.

**Where jobs are containers.** A cluster may run every job as a container of an image pulled from a registry, with no
Docker inside the job and no GPU on the machine one logs into. The benchmark's own deployment does not fit such a job: it
launches a Docker container of its own, and gives an episode its paths as bind mounts of that container (`/job`, the
source tree at its authors' absolute paths, its asset libraries), which its frozen task code names. `RAB_TEMPLATE=
robotagentbench_g1_capx_job.json` fits it: the direct template's scene server behind `scripts/rab_job_namespace.py`,
which asks the benchmark's launcher for that mapping (its `--plan`, which needs neither Docker nor a GPU) and makes it
inside the job, as bind mounts where the job may mount, in a mount namespace of its own where it may not, and then starts
the server. `scripts/rab_cluster.sh` holds the settings of one installation (`scripts/rab_cluster.env`: the H cluster's
values, and three of the installation's own) and
every step as `rab <step>`: the benchmark's setup, the models, the images, the restored instances, the services job, the
node check, the smoke run and the calibration in a job, and the episode jobs. The order of things from an empty account on
is [docs/robotagentbench-cluster-runbook.md](robotagentbench-cluster-runbook.md); none of it has run on such a cluster.

- **The image**: `scripts/rab_job_image.sh` builds `scripts/rab_job_image.Dockerfile` on the benchmark's image (built
  once from its checkout as its README says, `robotagentbench:native`) and adds what an episode needs: bubblewrap,
  `vulkan-tools`, and two interpreters on the benchmark's CPython 3.11, `/opt/captain/transfer` (`requirements-transfer.txt`
  and `pytest`) and `/opt/captain/student` (`requirements-student.txt`), and the driver's paths. `--target services`
  adds `/opt/captain/services` (vLLM, `transformers`, MoGe-2: the policy, Molmo2-8B and depth services of the install
  guide); `--target sam3` adds CaP-X with its sam3 submodule, as its README installs it (`/opt/captain/capx/.venv`; needs
  `third_party/cap-x`, fetched by `scripts/setup_third_party.sh --capx`). The repository is not in the image: a job reads
  it from shared storage. Build where Docker is (the development machine), then push:

  ```bash
  scripts/rab_job_image.sh --tag registry.h.pjlab.org.cn/<project>/captain-rab:<tag> --push   # --dry-run shows the command
  ```

- **The development machine's Docker**: `rab dockerd`, as root and once, gives the daemon the shell's proxy (its way out
  of the machine: the guide's 如何在开发机上配置 Docker Daemon 使用 http/https 代理) and, where Docker Hub's anonymous
  pull limit is spent for the laboratory's shared address, a registry mirror in `daemon.json` (the earlier file kept),
  restarting Docker where no container runs; where the daemon already gets Docker Hub, it changes nothing. `rab images`
  first takes the base images the benchmark's Dockerfile pins by digest from ECR's public mirror of Docker Hub (the same
  digests), then resolves the pinned names by the daemon's own route, and says how much room Docker has (the three images
  want about 80 GB). Where the Docker socket is root's alone, `CAPTAIN_DOCKER_SUDO=1` in `env.sh` puts a `docker` first on
  PATH that is sudo's (`tools/bin/docker`), so that that command alone is root's.
- **What else the first section needed on that cluster**: `rab devpython` (the machine's image has Python 3.10 only: uv's
  standalone 3.11 lands beside `env.sh` and is named there); `scripts/rab_assets.py` before the benchmark's `assets fetch`
  (which takes one connection per archive, gives up when one stands still, and then refuses to go on over what it kept:
  the archives are fetched one connection at a time, started again where one stands still and waiting as the Hub asks on
  429, so that its fetch only verifies them); `scripts/rab_hub.py` before the Hub's CLI in `rab models`
  (`CAPTAIN_HUB_FETCH` in `scripts/models/`): huggingface_hub 2.5 downloads a file into a temporary file of its own for
  as long as its process lives and keeps nothing of it when the process ends, so a model of tens of gigabytes began
  again on every standstill; its large files are fetched one connection at a time, started again where one stands still,
  and the CLI then only checks their sha256 and writes its record; `HF_HUB_DISABLE_XET=1` in `rab models` (the Hub's xet
  route stands still behind the laboratory's proxy, its HTTP route moves); the caches and temporary files on the cloud
  disk, never the system disk (`env.sh`); and the restore as root, the user a job runs as: the scene server in the job
  validates the prepared deployment with `native_deployment.validate`, which refuses one owned by another user.
- **A last bit matters: the BLAS kernel.** The benchmark's first restore there (episode 1 of every task, 37 saved
  instances) restored 30 and refused six long tasks with a room launch, `Registered support geometry changed:
  …/ConstructorKitchen/MetricScale/RightEnd300/Module/Body/Worktop`, and `wipe_table`, `Recomposed stain geometry or
  scoring layout differs`. Its composer holds every support surface to a sha256 of its world-space triangles
  (`surface_registry.geometry_signature`: numpy matrix products against the USD transforms), and that task's transform
  to what it saved (`table_transform`, from `np.linalg.svd`). Of the 16 registered surfaces of that layout, 13 matched
  and 3 did not, the same three under every glibc maths variant and thread count; with numpy's Haswell BLAS kernels all
  16 matched but `wipe_table` still did not; with its SkylakeX kernels both were restored: those are the kernels the
  registry was computed with. numpy's OpenBLAS picks its kernels by the CPU: on the development machine's (a Sapphire
  Rapids Xeon) it takes another, and a product differs in the last bit. So the job images set
  `ENV OPENBLAS_CORETYPE=SkylakeX` (`scripts/rab_job_image.Dockerfile`; those kernels need AVX-512, which every Xeon
  Scalable and every Zen 4 has), `scripts/rab_cluster.sh` puts Haswell's in place of them where a CPU has none, for what
  it starts, and `rab restore` runs the benchmark's containers from the episode jobs' image, where they get it too.
  `rab restore` goes on past a refused instance, writes the task list of those restored, and ends with one line that
  counts them and names the others (false where there are others).

- **The node check**: `scripts/rab_job_check.py`, run in a worker of that image before the first episode. Each check ends
  `PASS`, `FAIL`, `WARN` or `SKIP`, and `report.json` keeps the details: the GPUs `nvidia-smi` lists and whether other
  jobs' processes are on them (the benchmark admits a GPU only when nothing runs on it yet); torch's CUDA devices mapped
  to `nvidia-smi` indices, which is what `--gpu` takes; the Vulkan loader and the NVIDIA driver's ICD (one is written and
  tried when the container runtime has mounted none); the agent's sandbox, with the command the driver runs; the agent's
  interpreter in it, on the harness's own runtime probe; the transfer interpreter's libraries; the benchmark's Isaac Sim
  profile; and, with `--with-driver-check`, the real driver's dry run of this checkout. The default mode then starts Isaac
  Sim headless (`scripts/rab_isaac_render.py`: an emissive cube rendered to an image, minutes on a job's first start) and
  logs `nvidia-smi` power around it.

  ```bash
  export CAPTAIN_TRANSFER_PYTHON=/opt/captain/transfer/bin/python STUDENT_PYTHON=/opt/captain/student/bin/python \
         ROBOTAGENTBENCH_PYTHON=/usr/local/bin/python3.11 ROBOTAGENTBENCH_SDK_SITE=/opt/robotagentbench/native \
         OMNI_KIT_ACCEPT_EULA=YES
  /opt/captain/transfer/bin/python scripts/rab_job_check.py --out <dir on shared storage> --with-driver-check
  /opt/captain/transfer/bin/python scripts/rab_job_check.py power --out <dir> --interval 5   # logs until Ctrl-C
  ```

  `power` alone logs a real episode or a service until it is stopped, then summarises each GPU against `--min-watts`
  (400 by default: half of an H200's limit, one laboratory's rule, measured here and not enforced).
- **What else a job needs**: the benchmark's directories of the direct template above (`ROBOTAGENTBENCH_ROOT`,
  `ROBOTAGENTBENCH_RUNTIME`, `ROBOTAGENTBENCH_LAUNCH_DIR`, `ROBOTAGENTBENCH_LOCK_ROOT`; not `ROBOTAGENTBENCH_NATIVE_OUT`,
  the job template lets the scene server place its output by the benchmark's own rule), on shared storage and by canonical
  paths; `ROBOTAGENTBENCH_GPU`, an `nvidia-smi` index inside the job (`scripts/rab_job_check.py gpu-index` names it from
  what the scheduler gave the job); `CAPTAIN_HARNESS`.
- **The services on a GPU of their own**: the benchmark admits a GPU only when nothing runs on it, so the policy server
  cannot share an episode's. One job runs the services of the install guide (`VLLM_BIN=/opt/captain/services/bin/vllm`,
  `TOOLS_PYTHON=/opt/captain/capx/.venv/bin/python`) and binds them on ports the cluster leaves to its jobs (its
  documentation says which to avoid); the episode jobs reach them by its node's name (`POLICY_URL`, `SAM3_URL`,
  `MOLMO_URL`, `CAPTAIN_DEPTH_URL`). `services/*.sh` keep a `CUDA_VISIBLE_DEVICES` the scheduler set and move only when
  `POLICY_GPU`, `SAM3_GPU` or `MOLMO_GPU` says so. Where the coding model is an OpenAI-compatible API elsewhere
  (`CAPTAIN_POLICY_API=1`, `POLICY_URL`, `POLICY_MODEL` in `env.sh`), CaPtain-4B is neither fetched nor served, the job
  starts the two perception services only, and each episode job asks the API with `Authorization: Bearer $CAPTAIN_API_KEY`.
  The key is written nowhere, `env.sh` included: it is exported in the shell that submits, and `rab shell` and
  `rab submit-episodes` give it, with rjob's own `-e`, to the jobs that ask the model alone (so it is in their
  description). An episode names it to the driver (`--api-key-env`), reaches an `https` API through the proxy the job has
  (the chat client tunnels through `https_proxy` unless the host is in `no_proxy`; an `http` endpoint is direct, as
  before), and waits until the API has answered once. Three things are set for an API model that are not CaPtain-4B's
  (`eval/transfer/run_episode.sh`, from `CAPTAIN_POLICY_API`): the images a tool returns go into a user message after the
  tool messages (`--hoist-tool-images`: the API tried, GPT-6 Astra, drops them from a tool message without a word: asked
  at one, it answered that no image was attached, and located the cup by reading the image files with PIL); no `chat_template_kwargs`; 16384 completion tokens
  (`CAPTAIN_POLICY_OUTPUT_TOKENS`), which hold the reasoning tokens it is charged.
- **What it rests on, and what is not verified**: on that cluster's development machine (December 2026) the first
  section of the runbook has run: the benchmark's image and both job images were built there (19, 19.9 and 38.8 GB; the
  services one, with vLLM and CaP-X's SAM 3, once its build took a mirror of PyPI, CaP-X's lock as it is and a C
  compiler, each of which it asked for in turn) and pushed to the registry, where each is the image that was built, by
  the digest of its manifest (2026-12-09: 9.6 and 19.0 GB compressed in 100 minutes at 1–6 MB/s, the registry's store
  being the limit; the second push sends the benchmark's 9 GB layer again, that registry mounting no layer from one
  repository into another); the restore of episode 1 restored all 37 saved instances (the six long tasks and
  `wipe_table` only with the BLAS kernel told above); 36 of them have a launch file in the runtime, the other one
  is restored into a runtime of its own. No job has run yet: Isaac Sim has never run natively in a job, bubblewrap has
  never run in a job container, the benchmark's paths have never been made inside a job (the tool falls back from bind
  mounts to a mount namespace to symlinks, and symlinks cannot stand in for the one nested mapping), and the power of
  these workloads is unmeasured. The node check is the first thing to run on such a cluster, and its `report.json`
  decides the first three.

**Checked on a CPU.**

```bash
.venv-transfer/bin/python -m pytest -q tests/test_rab_job_check.py                                        # the node check's GPU, Vulkan and power paths over a fake nvidia-smi and a fake vulkaninfo, its sandbox and student probes unisolated, the image's build prepared without Docker, the service scripts keeping the scheduler's GPUs, and the GPU index an episode gives the benchmark
.venv-transfer/bin/python -m pytest -q tests/test_rab_cluster.py                                          # the benchmark's paths as symlinks behind a stand-in launcher (a nested one refused), every step of scripts/rab_cluster.sh: in a dry run, with a `rjob` that only records and with a `docker` and a `sudo` that only record (Docker as the user's, and as sudo's only where it is root's), the machine's Docker, the benchmark's asset archives and a Hub model's large files over stand-ins for the machine and for the Hub, the restore's last line, the config rendered and completed for real, and the SAM 3 download behind a stand-in for ModelScope's CLI
.venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py                                       # the stack over the double: every capability once, over the socket and over pipes; a room the benchmark ends; the whole stack again over the mock worker on the benchmark's own lines; and the real driver's dry run over the double on either connection, its environment server started as its own process where eval/transfer/run_episode.sh starts it
ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench .venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py    # and over the benchmark's real G1 kinematics, its real OpenEnd control session and SessionHost, its own output rule, and the second connection against its real SessionHost and pipe loop
ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench .venv-transfer/bin/python -m pytest -q tests/test_transfer_wiring.py      # and the launcher's two container commands against the benchmark's own
```

**Not verified, or not done.**
- Everything Isaac-bound in `scene_server.py` has never been run: the depth annotator's array shape, the intrinsics
  against Kit's aperture policy, the frame and the free-motion baseline of the wrist-force read-back, the hand reading
  (its bounding-box purposes), and that a second render pass leaves the benchmark's own capture unchanged.
- The scene server inside the benchmark's Docker image: the launcher's command is the benchmark's own up to the image,
  and nothing has started a container. The first run has to establish that the image accepts the scene server's path
  inside it, that the lines survive `docker run --interactive`, and that the container ends with the harness's close.
- The second connection against the real worker: that its `ready` contract and replies are as its code reads (an opt-in
  test runs the harness's scene against the benchmark's real `SessionHost` and pipe loop, over the mock's session); that
  the public robot model's link frames are the simulator's, which `camera_in_link.max_abs_diff` of the smoke run says;
  how good the monocular depth is for the 3-D tools; and what one render per reply costs over an episode.
- No model has run on it: neither a GPT trial nor a CaPtain checkpoint. The Linux sandbox (bwrap) was not exercised on
  this backend.
- The eleven tasks on the dedicated owners are not served (above: their owners need what the public package does not
  ship, and offer no seam for the scene server).
- The real release's content was not available here: which task ids its four OpenEnd scenarios have, and whether a
  CaPtain model can end an OpenEnd attempt the way its rule asks (hold until the benchmark ends the room), are open
  until the first runs on a GPU machine.
- `track_target` and `compare_object_observations` need OpenCV (`requirements-transfer.txt` declares it); they were not
  run here.

## Hardware backend (real robots)

`adapters/hardware/facade.py` defines the driver protocol (`XR1Driver`): `reset()`, `read()` (measured joints, joint
velocities, gripper opening, optional wrist force in robot_base), `command(grip_site_goal_4x4, gripper_action)` for one
control tick, `hold()` and `frames(camera_names)` (RGB, metric depth or None, intrinsics, optional extrinsics).
`XR1FacadeEnv` wraps such a driver into the environment the LIBERO action backend drives, with a MuJoCo kinematic twin
(MJCF of the arm, robosuite joint/site names) that is updated from the measured joints, so the tools, receipts, guards
and TASK.md are exactly those of the simulation runs. The RoboTwin 2.0, RoboDojo and SimplerEnv backends are drivers of
this interface. For a real arm, write a driver and a config (twin MJCF path, cameras with their links and depth source,
control rate, workspace box, calibration profile) and run:

```bash
CAPTAIN_PYTHON=.venv-transfer/bin/python eval/run_episode.sh hardware_real 0 0 runs/robot --server-arg=--hardware-config --server-arg=robot.json \
  --server-arg=--hardware-task --server-arg=task.json --server-arg=--hardware-driver --server-arg=my_robot.driver:make_driver
```

Cameras without a depth sensor can use a monocular metric-depth service (`depth: "mono"`, `adapters/hardware/mono_depth.py`):
`services/depth_server.py` serves MoGe-2 (`scripts/models/download_moge.sh`) on port 8130, which the env server reaches
through `--hardware-depth-url` (default `$CAPTAIN_DEPTH_URL` or `http://127.0.0.1:8130`).
There is no success predicate on a real robot; the outcome is labelled after the episode. In the paper, the real-robot
episodes used a driver for an XR1 arm (a head RGB-D camera, a wrist camera, safety guards on the robot side) and a
checkpoint adapted to that embodiment in a coarse twin simulation; that robot driver and checkpoint are not part of
this release.

## License

MIT (see [LICENSE](../LICENSE)). Upstream components (LIBERO, CaP-X lineage, SAM 3, Molmo2, LIBERO-PRO/Plus/MAX task files, the
transfer benchmarks) keep their own licenses; see [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md).
