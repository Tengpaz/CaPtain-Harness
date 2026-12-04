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
  uses all four; the seven capabilities here use none.

**Not done, or not verified.**
- The benchmark's bridge has not been launched from the harness (no GPU machine here): `worker.argv` is a placeholder in
  the config template, and the client is verified against the mock as a subprocess and against the benchmark's real
  bridge in-process only.
- `move_to` needs a pose solver on the source side (`solve_eef`); the mock has a toy one. The benchmark's own solver
  (starter IK on its embedded G1 kinematics; `mujoco` + `mink`) is not wired in.
- The 22-capability CaP-X stack (`CapXXR1EnvironmentAdapter`, with its RGB-D, wrist-force and perception inputs) is not
  bound to this backend.
- The host-only safety channels (contacts, force peaks, toppled or dropped objects, disturbances) have no source on the
  real bridge: the benchmark's public observation carries none, and its bridge reports the task result once, at `close`.
  The mock exercises them.
- `MockRabSource` is synthetic: its "physics", task and scores are not the benchmark's.
- **The model-visible text differs from the released template.** TASK.md on this backend has its own intro, observation
  bullet, judging note and physical-tool list (opt-in overrides in `task_markdown.py`; the default rendering is unchanged
  and a hash in the tests pins it). CaPtain-4B / CaPtain-4B-SFT are off-distribution here.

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
