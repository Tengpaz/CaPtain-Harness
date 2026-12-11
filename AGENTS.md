# AGENTS.md — guide for coding agents working in this repository

This file is for AI coding agents (Codex, Claude Code, Cursor, …). Humans: see [README.md](README.md).

## What this repository is

CaPtain-Harness is the environment a code-as-policy agent acts in. A vision-language model, served behind an
OpenAI-compatible chat endpoint, controls a robot by writing Python in a persistent sandboxed session. The session gives it
22 low-level capabilities plus `finish()`, and every robot call returns a text receipt. The same API runs on LIBERO
(+ PRO / Plus / MAX), RoboTwin 2.0, RoboDojo, SimplerEnv, CaP-Bench and real robots. CaPtain-4B was trained and evaluated
in it; the training pipeline lives in [CaPtain](https://github.com/waltstephen/CaPtain), which includes this repository as a
pinned submodule at `harness/`.

## Map

| You want to… | Go to |
|---|---|
| run one episode | `eval/run_episode.sh <suite> <task_id> <seed> <out_dir>`; transfer benchmarks: `eval/transfer/run_episode.sh <benchmark> <task.json> <out_root>` |
| run / score a task list | `eval/run_jobs.py <tasks.tsv> --out <dir>`, `eval/summarize.py <tasks.tsv> <dir>`; `eval/transfer/{run_jobs,summarize}.py <benchmark> ...` |
| change the agent loop, context compaction, model client | `src/captain_harness/react/` (driver entry point `scripts/react_episode.py`) |
| change what one episode does (budgets, completion gate, receipts plumbing, HTTP API) | `src/captain_harness/server/` (`env_server.py`, `episode_launch.py`, `task_markdown.py`) |
| change robot tools, receipts, the completion gate rules | `src/captain_harness/adapters/capx/`, contracts in `src/captain_harness/ports/` |
| change a simulator backend | `src/captain_harness/adapters/{libero,robotwin2,robodojo,simplerenv,capgym}/`; LIBERO variants in `server/libero_variants.py`, `server/libero_max_events.py` |
| the RobotAgentBench input adapter (in progress) | `src/captain_harness/adapters/robotagentbench/` (`source.py` is the only seam to the benchmark, `transport.py` speaks its bridge lines), `scripts/rab_mock_episode.py`, [docs/harness.md](docs/harness.md#robotagentbench-backend-input-adapter-work-in-progress) |
| RobotAgentBench with the 22 CaP-X capabilities (GPU side not run yet) | same directory: `scene_server.py` runs under the benchmark's Isaac Sim Python, in its container or not, `scene.py` is its client (socket or pipes), `capx_episode.py` the builder; `worker_scene.py` is the second connection (`scene.lines: benchmark`: the benchmark's own worker, unmodified, driven from outside over its lines, as its Codex agent is); `scripts/rab_scene_smoke.py` (the first GPU run), `scripts/rab_scene_launch.py` (the benchmark's own container: restore, serve; `--lines` picks what it ends in), `eval/transfer/robotagentbench/` (task lists, generator), [docs/harness.md](docs/harness.md#robotagentbench-the-full-stack-robotagentbench_capx) |
| RobotAgentBench where jobs are containers (no Docker in a job; its development-machine steps have run on the H cluster, no job yet) | `scripts/rab_cluster.sh` + `scripts/rab_cluster.env` (the settings of one installation and every step as `rab <step>`, the job entries included), `scripts/rab_assets.py` (the benchmark's asset archives fetched so that its own `assets fetch` only verifies them), `scripts/rab_hub.py` (a Hub model's large files fetched the same way, for `scripts/models/` through `CAPTAIN_HUB_FETCH`), `scripts/rab_job_namespace.py` (the benchmark's own paths made inside a job, behind `configs/benchmarks/robotagentbench_g1_capx_job.json`), `scripts/rab_config.py` (that backend config, rendered and completed), `scripts/rab_job_image.sh` + `scripts/rab_job_image.Dockerfile` (the job images), `scripts/rab_job_check.py` + `scripts/rab_isaac_render.py` (what a node has to be able to do, checked in the job), `scripts/rab_launch_status.py` (what `rab shell` shows while its job is waited for: the launcher's lines once each, with what they mean, and one line of where the job is), `tests/test_rab_job_check.py`, `tests/test_rab_cluster.py`, `tests/test_rab_launch_status.py`, [docs/robotagentbench-cluster-runbook.md](docs/robotagentbench-cluster-runbook.md) (from an empty account on) |
| the Safety Suite's layouts (a task's robot start and where its objects lie), and Isaac Sim where nothing can render | `eval/transfer/robotagentbench/safety_suite.jsonl` (`safety.layout` of a task), `adapters/robotagentbench/safety_layout.py` (what a layout is, the derived launch an episode runs), `scripts/rab_safety_layout.py` (makes the derived launches beside the benchmark's own and checks the layouts with USD: no simulator), `adapters/robotagentbench/physics_only.py` (Isaac Sim without its renderer, `CAPTAIN_SCENE_RENDER=none`: physics and everything that needs no image, black frames), `eval/transfer/robotagentbench/checks/layout_reach.py` (a scripted reach check of a layout), [docs/robotagentbench-cluster-runbook.md](docs/robotagentbench-cluster-runbook.md) section 6 |
| connect real hardware | driver protocol in `src/captain_harness/adapters/hardware/facade.py`, episode builder `adapters/hardware/episode.py` |
| configs | `configs/benchmarks/` (templates with `${VAR}` paths), `configs/calibration/` (per-robot profiles), `configs/protocols/` |
| perception / policy / depth services | `services/start_perception.sh`, `services/serve_policy.sh`, `services/depth_server.py` |
| model weights | `scripts/download_models.sh`, one script per asset in `scripts/models/` |
| install a benchmark | `INSTALL.md` (one section per backend), `eval/transfer/README.md` (official protocols) |
| task lists | `eval/tasks/*.tsv` (LIBERO family), `eval/transfer/<benchmark>/` |
| tests | `tests/` |

## Rules (do not break these)

1. **Layering.** `adapters`/`ports` know the environment; `server` wraps one episode; `react` knows only workspaces, tools,
   text, images and a model API. `react` must not import `server` or `adapters` and must not contain robot, LIBERO or task
   vocabulary. `tests/test_import_boundaries.py` enforces this. The `server` package may touch `check_success` only at
   adapter construction, so backend-specific episode builders live in `adapters/<backend>/episode.py`.
2. **Hidden state stays hidden.** Nothing served to the model (HTTP responses, receipts, TASK.md, images) may carry object
   poses, contacts or the success predicate. `check_success` is wired once, at adapter construction. The episode output
   directory holds hidden audit files (`hidden_*`), so it is hidden from the sandbox (`--sandbox-hide`). The completion gate
   checks `finish()` only against the agent's own recorded measurements.
3. **Budgets live in the server.** The request cap, wall time and action budget are enforced server-side,
   and every request counts. The driver stops on the deadline, the cap, or when the model stops calling tools.
4. **Model-visible text is frozen for the released checkpoints.** When evaluating CaPtain-4B / CaPtain-4B-SFT, do not edit
   TASK.md templates (`server/task_markdown.py`), tool descriptions, receipts or `react/prompts/captain.request.json`.
   The template is a captured Codex-CLI request, including its system prompt, and the models were trained on exactly this
   text. If you change it for a new model, say so; the released checkpoints are then off-distribution.
5. **No hard-coded machines.** Paths, hosts and keys come from environment variables (`POLICY_URL`, `POLICY_MODEL`,
   `STUDENT_PYTHON`, `EGL_DEVICE`, `SIM_GPU`, `CAPTAIN_MODELS_DIR`, `CAPTAIN_BENCHMARKS_HOME`, `ROBOTWIN_ROOT`,
   `SIMPLERENV_ROOT`, `ROBODOJO_ROOT`, `ROBOTAGENTBENCH_ROOT`, `ROBOTAGENTBENCH_LAUNCH_DIR`, `CAPTAIN_DEPTH_URL`,
   `CAPTAIN_API_KEY`, `HF_TOKEN`, …). Benchmark configs use `${VAR}` placeholders rendered by `eval/transfer/render_config.py`;
   the few that the harness resolves when it launches a scene server are written `$VAR` without braces
   (`RabScene.EPISODE_VARIABLES`). Never commit keys, tokens or weights. Nothing of a third-party benchmark is vendored:
   read it at run time from its checkout.
6. **RL hooks are default-off.** `--mark-requests`, live marks (`.live_request_marks`), `CAPTAIN_FAST_LOOP` and
   `CAPTAIN_LAZY_RENDER` must not change behaviour when off.
7. **Backend options are opt-in.** Shared LIBERO / CaP-X modules carry backend-specific behaviour (for example the RoboDojo
   force model and IK-branch check) as attributes that are inactive unless that backend's builder sets them. Keep the
   LIBERO code path unchanged when adding options for another backend.

## Adding a backend (simulator or benchmark)

1. Put the scene side in its own environment if its dependencies clash with the harness. RoboTwin, RoboDojo and SimplerEnv
   run a scene server under the simulator's own Python and talk to the harness over a pipe; RobotAgentBench, whose worker
   runs in a container, over a published loopback socket. Implement the **driver protocol** of
   `adapters/hardware/facade.py`: `reset`, `read`, `command` (one control tick), `hold`, `frames` (RGB,
   metric depth or None, intrinsics, optional extrinsics). Reuse `XR1FacadeEnv` with a MuJoCo kinematic twin of the robot.
2. Write `adapters/<backend>/episode.py`, which builds the adapter and wires `check_success` once. Then register the suite in
   the env server's `episode_builder(suite)` dispatch and add `--<backend>-*` arguments.
3. Add a calibration profile in `configs/calibration/` and a config template in `configs/benchmarks/`, with paths as `${VAR}`.
4. Add the task list and a scorer to `eval/transfer/` (`run_episode.sh`, `run_jobs.py`, `summarize.py`), following the
   benchmark's own official protocol, and document it in `eval/transfer/README.md` and `INSTALL.md`. That documentation
   must state plainly which inputs go beyond the benchmark's official policy observation.
5. Extend `tests/test_transfer_wiring.py` and run the checks below.

## Adding a real robot

Write a driver object with the protocol above for your robot SDK and a factory `module:make_driver`. Then write a robot
config (twin MJCF, cameras with their links and depth source `sensor` or `mono`, control rate, workspace box, calibration
profile) and a task file, and run `eval/run_episode.sh hardware_real 0 0 <out> --server-arg=--hardware-config ...`
(see `docs/harness.md`). Safety limits belong in the driver and on the robot side. There is no success predicate, so
outcomes are labelled after the episode.

## Checks before you hand back

```bash
.venv-libero/bin/python -m pytest -q tests/test_react_*.py tests/test_server_env_server.py \
  tests/test_import_boundaries.py tests/test_transfer_wiring.py        # seconds, CPU
  tests/test_robotagentbench_adapter.py                                # synthetic episode over real HTTP, seconds
ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench <python> -m pytest -q tests/test_robotagentbench_adapter.py \
                                                                          # also against the benchmark's real bridge (opt-in)
ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench <python> -m pytest -q tests/test_transfer_wiring.py \
                                                                          # also its saved-instance routing and both container commands (opt-in)
.venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py \
                                                                          # the 22 CaP-X capabilities over the scene double, and over a mock worker on the benchmark's own lines; seconds
ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench .venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py \
                                                                          # also the benchmark's real G1 kinematics, OpenEnd session, output rule and real session host (opt-in)
.venv-transfer/bin/python -m pytest -q tests/test_rab_job_check.py \
                                                                          # the node check over a fake nvidia-smi and vulkaninfo, its probes unisolated, and the image's build prepared without Docker; seconds
python3 -m pytest -q tests/test_rab_cluster.py \
                                                                          # the benchmark's paths behind a stand-in launcher, every step of scripts/rab_cluster.sh in a dry run (with a `rjob`, a `docker` and a `sudo` that only record: Docker as the user's, and as sudo's only where it is root's), the machine's Docker, the benchmark's asset archives and a Hub model's large files over stand-ins for the machine and for the Hub, the restore's last line, the SAM 3 download behind a stand-in for ModelScope's CLI, and the coding model asked at an API (what the driver is then given, its key given to the jobs that ask the model and said to no one); seconds
python3 -m pytest -q tests/test_rab_launch_status.py \
                                                                          # `rab shell` waiting for its job under a terminal of the test's own: the launcher's lines once each and what is said of them, the line of where the job is (read of a stand-in for the platform's tool), a burst of lines folded, the key never printed, Ctrl-C, the job's terminal joined and the test's own given back; seconds
MUJOCO_GL=osmesa .venv-libero/bin/python -m pytest -q                  # full suite, ~20 min CPU (known failures: RELEASE_NOTES.md)
for f in scripts/*.sh scripts/models/*.sh services/*.sh eval/*.sh eval/transfer/*.sh; do bash -n "$f" || echo "FAIL $f"; done
scripts/download_models.sh --dry-run all
```

## Conventions

- Python 3.10 for the LIBERO harness interpreter (`.venv-libero`), Python 3.11 for the transfer harness interpreter
  (`.venv-transfer`) and for the agent's sandboxed interpreter (exact versions in `requirements-student.txt`).
- Success metrics: *host* = goal predicate on the final state; *strict* = host and the agent called `finish()`.
- Receipts are one line (≤ 300 characters) and factual; the policy learns from them.
- Episode outputs, logs and weights stay out of git (`runs/`, `logs/`, `models/`).
