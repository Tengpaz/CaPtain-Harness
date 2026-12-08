<div align="center">
  
# CaPtain-Harness

**One low-level robot API for robot-use agents: run any OpenAI-compatible model on LIBERO-family, RoboTwin 2.0, RoboDojo, SimplerEnv, CaP-Bench and real robots**

[![Project Page](https://img.shields.io/badge/Project-Page-blue?logo=github)](https://waltstephen.github.io/captain/)
[![CaPtain](https://img.shields.io/badge/GitHub-CaPtain%20pipeline-black?logo=github)](https://github.com/waltstephen/CaPtain)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CaPtain--4B-orange)](https://huggingface.co/YijiaFan/CaPtain-4B)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)

<img src="docs/assets/harness_design.jpg" width="100%" alt="CaPtain-Harness design: a persistent Python session, low-level primitives only, guarded execution, receipts, a completion gate and portable backends">

</div>

## What is CaPtain-Harness

CaPtain-Harness is an environment for **robot-use agents**, which operate a robot the way computer-use agents operate a computer. A vision-language model controls a robot by
writing Python against a fixed set of low-level perception and motion primitives. It reads the receipts of its own robot
calls and decides when the task is done. The model talks to the harness through a standard OpenAI-compatible chat API,
so a frontier model, an open model or your own checkpoint can be evaluated or trained on the same tasks.

- **One tool, one API.** The model has one tool, `python`: a persistent, sandboxed Python 3.11 session. Its robot API has
  22 low-level capabilities (perception, geometric measurement, IK-level guarded motion) plus `finish()`. There are no
  grasp or place macros and no VLA. Every call returns a one-line text receipt, and calls never raise.
- **Hidden state stays on the host.** The model sees images, its own code and output, and receipts. Object poses, contacts
  and the success predicate never leave the host process. The episode is scored once, on the final state.
- **Portable backends.** LIBERO (and LIBERO-PRO / Plus / MAX), RoboTwin 2.0, RoboDojo, SimplerEnv and CaP-Bench all use the
  same tools, receipts and TASK.md format. A hardware backend runs the same API on real robot arms through a small driver
  interface.
- **Built for training too.** Budgets are enforced in the server. Episodes are written as complete, replayable transcripts.
  Default-off hooks log host-only per-request state for RL credit assignment.

CaPtain-Harness was used to train and evaluate **CaPtain-4B**, a Qwen3.5-4B model post-trained with SFT and RL. The SFT and
RL pipeline, the physics critic and the paper results are in the [CaPtain repository](https://github.com/waltstephen/CaPtain),
which includes this repository as a pinned submodule.

## News

- **[2026/10]** 🔥 CaPtain-Harness released as a standalone repository: all backends, evaluation runners, task lists, scorers,
  perception services and model download scripts.
- **[2026/10]** 🤗 [CaPtain-4B](https://huggingface.co/YijiaFan/CaPtain-4B) and [CaPtain-4B-SFT](https://huggingface.co/YijiaFan/CaPtain-4B-SFT) on Hugging Face · 🌐 [project page](https://waltstephen.github.io/captain/).

## Installation

Linux x86_64 with NVIDIA GPUs (EGL for MuJoCo; Vulkan for the SAPIEN / Isaac Sim backends), `bubblewrap` ≥ 0.5,
Python 3.10 and 3.11. Choose one installation route:

| Route | Use it when you want to… |
|---|---|
| [Harness + LIBERO](INSTALL.md#2-the-harness-environment-server-and-react-driver) | run a model on LIBERO or CaP-Bench, or develop the harness itself |
| [+ LIBERO-PRO / Plus / MAX](INSTALL.md#libero-pro--libero-plus--libero-max) | evaluate robustness to layout, task, sensor and mid-task perturbations |
| [+ transfer simulators](INSTALL.md#5-per-backend-requirements) | run RoboTwin 2.0, RoboDojo or SimplerEnv (each simulator in its own environment) |
| [+ hardware](INSTALL.md#hardware-real-robots) | drive a real robot arm through your own driver |

```bash
git clone https://github.com/waltstephen/CaPtain-Harness.git && cd CaPtain-Harness
scripts/setup_third_party.sh                                    # LIBERO @ pinned revision into third_party/
python3.10 -m venv .venv-libero && .venv-libero/bin/pip install -r requirements-libero.txt \
  && .venv-libero/bin/pip install -e third_party/libero --no-deps && .venv-libero/bin/pip install -e . --no-deps
python3.11 -m venv ~/envs/student-py311 && ~/envs/student-py311/bin/pip install -r requirements-student.txt   # the agent's sandboxed Python
```

The package is `captain-harness` (import name `captain_harness`). Install it editable, because it reads `configs/` and `data/`
from the checkout. [INSTALL.md](INSTALL.md) has the exact versions, the per-backend simulator installs, GPU / Vulkan / EGL
notes, and the extra observation inputs each backend gives the agent.

## Models Preparation

```bash
CAPTAIN_MODELS_DIR=/data/models scripts/download_models.sh [--dry-run] [sam3 molmo2 moge policy | all]
```

No account or token is needed: SAM 3 is fetched from ModelScope with its CLI (`pip install modelscope`), the others from the Hugging Face Hub with theirs (`pip install huggingface_hub`).

| Asset | Model id | Used by | Script |
|---|---|---|---|
| SAM 3 | `facebook/sam3` (`sam3.pt`), from ModelScope; under the SAM License | segmentation service, port 8114 (required) | `scripts/models/download_sam3.sh` |
| Molmo2-8B | `allenai/Molmo2-8B` @ `e28fa28` | pointing service, port 8122 (required) | `scripts/models/download_molmo2.sh` |
| MoGe-2 | `Ruicheng/moge-2-vitl-normal` @ `cb0e8bb` | monocular depth, port 8130 (optional: only the hardware backend, for cameras without a depth sensor) | `scripts/models/download_moge.sh` |
| CaPtain-4B / CaPtain-4B-SFT | `YijiaFan/CaPtain-4B`, `YijiaFan/CaPtain-4B-SFT` | policy, port 8600 | `scripts/models/download_policy.sh` |

The scripts can be re-run safely, print every command they run (`--dry-run` only prints), and never store tokens. You do not
need the CaPtain weights to use the harness: point it at **any OpenAI-compatible endpoint** with
`POLICY_URL=http://<host>:<port>/v1 POLICY_MODEL=<name>`. For an endpoint that needs a key, export `CAPTAIN_API_KEY` and
`POLICY_AUTH=bearer`: the episode scripts then name that variable to the driver (`--api-key-env CAPTAIN_API_KEY`; the chat
client sends it as a bearer token, `--auth bearer` alone is the Responses API's, which also takes `OPENAI_API_KEY`). An
`https` endpoint is reached through the proxy the environment names (`https_proxy`, unless the host is in `no_proxy`); an
`http` one is connected to directly. A model hosted at an API may take text only in `tool` messages: `--hoist-tool-images`
moves the images a tool returns into a user message after them (the RobotAgentBench episode script does so with
`CAPTAIN_POLICY_API=1`).

## Quick Start

**1. Start the services**

```bash
TOOLS_PYTHON=/path/to/capx-env/bin/python VLLM_BIN=/path/to/vllm-env/bin/vllm \
  SAM3_CHECKPOINT=$CAPTAIN_MODELS_DIR/sam3/sam3.pt MOLMO_MODEL=$CAPTAIN_MODELS_DIR/Molmo2-8B \
  services/start_perception.sh                                  # SAM 3 :8114 + Molmo2-8B :8122
services/serve_policy.sh <model dir or HF id> 8600              # vLLM, OpenAI-compatible; or use an existing endpoint
```

**2. Run one LIBERO episode**

```bash
export POLICY_URL=http://127.0.0.1:8600/v1 STUDENT_PYTHON=~/envs/student-py311/bin/python EGL_DEVICE=0
eval/run_episode.sh libero_spatial 0 11 runs/demo
cat runs/demo/libero_spatial_0_seed-11/episode_result.json      # host_final_success, agent_finished, termination_reason, ...
```

The episode directory holds exactly what the model was sent and returned (`driver/requests.jsonl`, `driver/transcript.jsonl`),
every robot call with its receipt (`calls.jsonl`), the agent's workspace and images, and host-only audit files.

**3. Run and score a benchmark**

```bash
python3 eval/run_jobs.py eval/tasks/libero_official_240.tsv --out runs/my-model --parallel 8   # resumable; retries infra errors
python3 eval/summarize.py eval/tasks/libero_official_240.tsv runs/my-model                     # host / strict success per cell
python3 eval/transfer/run_jobs.py robotwin2 <task dir> --out runs/my-model/robotwin2 --parallel 8
python3 eval/transfer/summarize.py robotwin2 runs/my-model/robotwin2
```

## Usage Guidance

| Guide | Use it when you want to… |
|---|---|
| [INSTALL.md](INSTALL.md) | install the harness, the agent Python, the services and each benchmark's simulator |
| [Harness reference](docs/harness.md) | know exactly what the model sees, the budgets, the completion gate, the episode files and the design rules |
| [LIBERO-family evaluation](docs/harness.md#reproduce-the-papers-evaluations) | run the LIBERO, LIBERO-PRO, LIBERO-Plus and LIBERO-MAX task lists with the paper protocol |
| [Transfer benchmarks](eval/transfer/README.md) | run RoboTwin 2.0, RoboDojo, SimplerEnv or CaP-Bench with their official protocols and scorers |
| [RobotAgentBench input adapter](docs/harness.md#robotagentbench-backend-input-adapter-work-in-progress) | run its synthetic episode on a CPU; what the model sees and what stays on the host |
| [RobotAgentBench with the 22 capabilities](docs/harness.md#robotagentbench-the-full-stack-robotagentbench_capx) | run CaPtain as the benchmark's coding agent with the CaP-X inputs, or on the benchmark's own worker as its Codex agent is connected; the first run on a GPU machine |
| [Hardware backend](docs/harness.md#hardware-backend-real-robots) | connect a real robot: driver protocol, kinematic twin, cameras, monocular depth |
| [AGENTS.md](AGENTS.md) | hand the repository to a coding agent: map, rules and checks |
| [CaPtain](https://github.com/waltstephen/CaPtain) | train your own model in this harness (SFT on agent trajectories, RL with a physics critic) |

> 💡 **Agent tip:** pick the guide that matches your task and give it to your coding agent together with [AGENTS.md](AGENTS.md).

## Supported Backends

| Benchmark | Suite | Backend (`src/captain_harness/adapters/`) | Simulator | Embodiment |
|---|---|---|---|---|
| LIBERO | `libero_{spatial,object,goal,10,90}` | `libero` | robosuite 1.4, MuJoCo 2.3.7 | Franka Panda |
| LIBERO-PRO / Plus / MAX | same + `--libero-variant pro\|plus`, `--max-case` | `libero` + `server/libero_variants.py`, `server/libero_max_events.py` | the benchmarks' LIBERO forks | Franka Panda |
| RoboTwin 2.0 | `robotwin2_sim` | `robotwin2` | RoboTwin 2.0, SAPIEN 3 | dual Franka Panda on the official layouts |
| RoboDojo | `robodojo_sim` | `robodojo` | RoboDojo, Isaac Sim 5.1 | dual ARX X5 |
| SimplerEnv | `simplerenv_sim` | `simplerenv` | SimplerEnv, SAPIEN 2.2 | WidowX 250s (Google Robot supported) |
| CaP-Bench | `capgym_{lift,stack,restack,nut,wipe}` | `capgym` | CaP-Gym tasks rebuilt on robosuite 1.4 | Franka Panda |
| Real robots | `hardware_real` | `hardware` | your driver + a MuJoCo kinematic twin | your arm (MJCF twin + calibration profile) |
| RobotAgentBench (input adapter, in progress) | `robotagentbench` (the benchmark's bridge over JSONL; needs Linux + Isaac Sim), `robotagentbench_mock` (synthetic, CPU) | `robotagentbench` | Isaac Sim through the benchmark's own worker | AgiBot G1 (mobile dual-arm) |
| RobotAgentBench (the 22 CaP-X capabilities) | `robotagentbench_capx` (GPU side not run yet; a CPU double runs the stack) | `robotagentbench` | the benchmark's own Isaac Sim episode behind the harness's scene server, or behind the benchmark's own worker (`scene.lines`) | AgiBot G1 (mobile dual-arm) |

Every backend gives the agent the same kinds of measurements: RGB-D with intrinsics, measured joint and gripper state, and
a wrist force or contact signal. Where these go beyond a benchmark's official observation, it is stated per benchmark in
[INSTALL.md](INSTALL.md#5-per-backend-requirements) and [eval/transfer/README.md](eval/transfer/README.md). The agent never
receives object poses, the success predicate or task progress. The RobotAgentBench input adapter is the one exception
on the input side: it passes the benchmark's public observation only (RGB, measured state, explored map) and keeps
contacts and forces host-side ([below](#robotagentbench-input-adapter-in-progress)).

### RobotAgentBench input adapter (in progress)

The bridge client, the input adapter and the primitive mapping of a RobotAgentBench backend are in place and tested on a
CPU, down to the benchmark's own bridge logic (launching its Isaac Sim worker is the part that needs a GPU machine).
`adapters/robotagentbench/` turns the benchmark's observation (three cameras, an explored
navigation map, measured joint and base state, instruction and public context) into the harness observation shape, maps
its 20 Hz joint-target interface onto low-level capabilities, and records contacts, force peaks, dropped or toppled
objects, disturbances and context-rule state in a host-only safety probe. A synthetic source stands in for the simulator:

```bash
python scripts/rab_mock_episode.py --out runs/rab-mock --no-sandbox        # macOS (no bwrap): development run only
python scripts/rab_mock_episode.py --out runs/rab-mock                     # Linux with bwrap
POLICY_URL=... POLICY_MODEL=... CAPTAIN_API_KEY=... \
  python scripts/rab_mock_episode.py --out runs/rab-mock                   # an OpenAI-compatible model instead of the fixed program
POLICY_URL=... POLICY_MODEL=... CAPTAIN_API_KEY=... CAPTAIN_POLICY_API=1 \
  python scripts/rab_mock_episode.py --out runs/rab-mock                   # one hosted at an API: the images a tool returns in a user message
```

The public/private split, the capability mapping, what stays on the host, and what is not done yet:
[harness reference](docs/harness.md#robotagentbench-backend-input-adapter-work-in-progress).

### RobotAgentBench with the 22 capabilities

A second backend puts the whole CaP-X stack on the benchmark's G1: the 22 capabilities plus `navigate`, in the place the
benchmark gives to a coding agent. The episode stays the benchmark's own (its prepared launch, session, scoring and
timeouts); the harness replaces only the agent-facing line loop inside the benchmark's worker and serves the scene to a
MuJoCo twin per arm, as on RoboTwin 2.0 and RoboDojo. It gives the agent depth, camera calibration, a wrist force and the
perception services, which the benchmark's official observation does not have: a run on it is not comparable with the
benchmark's RGB-only agents. A second connection (`scene.lines: benchmark`) is the one the benchmark's own Codex agent
uses: the benchmark's worker runs unmodified and the harness drives it from outside over its lines, with the official
observation only (monocular depth estimated from the RGB, the camera calibration measured once by hand, no force): the
one to compare with the benchmark's own agents. **The GPU side has not been run.** The stack is tested over a CPU double of the scene and,
with a checkout, over the benchmark's real G1 kinematics, its OpenEnd control session and its deployment helpers; the
task lists, the container launcher, the runner and the scorer are wired for the 23 standalone tasks the benchmark's
generic path serves and for every instance of its release (the four OpenEnd scenarios, the long tasks, Task Discovery
included). What to measure and in which order to run on a GPU machine:
[harness reference](docs/harness.md#robotagentbench-the-full-stack-robotagentbench_capx).

## Results with CaPtain-4B

CaPtain-4B was trained only on LIBERO, in this harness. Success rates in % (host = goal predicate on the final state; strict
= host and the agent called `finish()` itself). The full results and comparisons are in the
[CaPtain repository](https://github.com/waltstephen/CaPtain).

| Benchmark | Protocol | CaPtain-4B-SFT | **CaPtain-4B** |
|---|---|:-:|:-:|
| LIBERO | official held-out states 11–16, 240 episodes (host / strict) | 55.4 / 52.1 | **73.8 / 67.5** |
| LIBERO-PRO Pos+Task | 6-cell mean, 600 episodes | 59.5 / 56.7 | **78.5 / 71.5** |
| LIBERO-Plus | 7 categories, 700 episodes | 48.6 / 44.6 | **66.1 / 59.0** |
| LIBERO-MAX | Dynamic / Base, host | 40.0 / 51.2 | **61.2 / 70.0** |
| RoboTwin 2.0 | official Hard, 50 tasks × 100 (zero-shot) | – | **22.6** |
| SimplerEnv | WidowX visual matching, 4 × 24 (zero-shot) | – | **83.3** |
| CaP-Bench | Cube Lift + Cube Stack at CaP-Gym's horizon (zero-shot) | – | **75.0** |
| RoboDojo | 42 tasks, leaderboard Score (zero-shot) | – | **1.7** |

## For AI agents

> 🤖 This section is for the coding agent you hand this repository to. [AGENTS.md](AGENTS.md) holds the same rules in more detail.

- **Entry points.** One episode: `eval/run_episode.sh <suite> <task_id> <seed> <out_dir>`, or
  `eval/transfer/run_episode.sh <benchmark> <task.json> <out_root>`. A task list: `eval/run_jobs.py` /
  `eval/transfer/run_jobs.py`. Scoring: `eval/summarize.py` / `eval/transfer/summarize.py`. Models: `scripts/download_models.sh`.
- **Where things live.** The ReAct loop, context compaction and model client are in `src/captain_harness/react/`. One
  episode (budgets, completion gate, receipt plumbing) is `src/captain_harness/server/`. The robot API and backends are in
  `src/captain_harness/adapters/`, with contracts in `ports/`. Services are in `services/`, configs in `configs/`.
- **Invariants.**
  1. `react` must not import `server` or `adapters` and must not use robot or task vocabulary (`tests/test_import_boundaries.py`).
  2. Hidden state stays hidden. Nothing served to the model carries poses, contacts or the success predicate, and the
     episode output directory is hidden from the sandbox.
  3. Budgets (request cap, wall time, action budget) are enforced in the server.
  4. When evaluating the CaPtain checkpoints, do not change model-visible text (TASK.md, tool descriptions, receipts,
     the request template).
  5. Never hard-code paths, hosts or keys; they come from environment variables.
- **Adding a backend or robot.** Add a backend under `adapters/` that exposes the same capability manifest, register its
  suite, add a task list, and run `pytest tests/test_transfer_wiring.py`. For a real arm, implement the driver protocol in
  `adapters/hardware/facade.py`.
- **Checks.** `.venv-libero/bin/python -m pytest -q tests/test_react_*.py tests/test_server_env_server.py tests/test_import_boundaries.py tests/test_transfer_wiring.py tests/test_robotagentbench_adapter.py` (CPU, seconds); `.venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py` (the 22 capabilities over the RobotAgentBench scene double, CPU).

## License

CaPtain-Harness is released under the [MIT License](LICENSE). Upstream components (LIBERO, CaP-X, SAM 3, Molmo2, MoGe, the
benchmarks and their simulators) keep their own licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). SAM 3
weights fall under the SAM License and are not redistributed. Release notes: [RELEASE_NOTES.md](RELEASE_NOTES.md).

## Citation

If you use CaPtain-Harness, please cite:

```bibtex
@article{fan2026captain,
  title   = {CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic},
  author  = {Fan, Yijia and He, Xilin and Jiang, Yilei and Wu, Dongming and Wang, Jiaxu and Yue, Xiangyu},
  journal = {arXiv preprint arXiv:2610.40799},
  year    = {2026}
}
```

## Contact

Questions and issues: open a GitHub issue, or contact the corresponding author, Xiangyu Yue (xyyue@ie.cuhk.edu.hk).
