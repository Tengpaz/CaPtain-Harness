# Installing CaPtain-Harness

This page covers the harness itself, the agent's sandboxed Python, the perception services and the policy server, then
one section per backend. Every backend uses the same harness, agent Python and services; only the simulator side differs.
Run the commands from the repository root (`<harness>` = this checkout). Model weights are covered in
[Models](#4-models-and-perception-services); `scripts/download_models.sh` downloads them.

| Backend | Suite(s) | Harness interpreter | Simulator environment | GPU / rendering |
|---|---|---|---|---|
| [LIBERO](#libero) | `libero_{spatial,object,goal,10,90}` | `.venv-libero` (Python 3.10) | the same venv (robosuite 1.4, MuJoCo 2.3.7) | NVIDIA EGL |
| [LIBERO-PRO / Plus / MAX](#libero-pro--libero-plus--libero-max) | same suites + `--libero-variant`, `--max-case` | `.venv-libero` | `.venv-libero-pro`, `.venv-libero-plus` (Python 3.10) | NVIDIA EGL |
| [RoboTwin 2.0](#robotwin-20) | `robotwin2_sim` | `.venv-transfer` (Python 3.11) | RoboTwin @ ea8b211, SAPIEN 3 (Python 3.10) | Vulkan |
| [RoboDojo](#robodojo) | `robodojo_sim` | `.venv-transfer` | RoboDojo @ cb2a37d, Isaac Sim 5.1 + Isaac Lab (Python 3.11) | Vulkan raster |
| [SimplerEnv](#simplerenv) | `simplerenv_sim` | `.venv-transfer` | SimplerEnv @ eddb569, ManiSkill2_real2sim @ ef7a4d4, SAPIEN 2.2.2 (Python 3.11) | Vulkan + EGL |
| [CaP-Bench](#cap-bench) | `capgym_{lift,stack,restack,nut,wipe}` | `.venv-libero` | none (rebuilt on robosuite 1.4) | NVIDIA EGL |
| [Hardware](#hardware-real-robots) | `hardware_real` | `.venv-transfer` | your robot driver | none for the harness |

## 1. System requirements

- Linux x86_64. The paper used NVIDIA GPUs (80 GB for the policy server; one more GPU for perception and rendering).
- `git`, Python 3.10 and Python 3.11 (3.11.16 for the agent's interpreter).
- `bubblewrap` ≥ 0.5 (`bwrap`). The agent's Python runs in a bwrap sandbox, which needs `--clearenv`.
- An NVIDIA driver with EGL for MuJoCo. If your system's glvnd lists only Mesa, point
  `__EGL_VENDOR_LIBRARY_FILENAMES` at an NVIDIA vendor file. `~/.config/glvnd/10_nvidia.json` is picked up automatically.
- Vulkan (the NVIDIA ICD) only for the SAPIEN and Isaac Sim backends.
- About one CPU core per running episode, for MuJoCo and the sandboxed Python.

## 2. The harness (environment server and ReAct driver)

```bash
git clone https://github.com/waltstephen/CaPtain-Harness.git && cd CaPtain-Harness
scripts/setup_third_party.sh                       # LIBERO @ 8f1084e into third_party/libero (--capx: also CaP-X + sam3, for the SAM 3 service)

python3.10 -m venv .venv-libero
.venv-libero/bin/pip install -r requirements-libero.txt          # pinned: mujoco 2.3.7, robosuite 1.4.0, bddl 1.0.1, torch 2.6.0, numpy 2.2.6, ...
.venv-libero/bin/pip install -e third_party/libero --no-deps
.venv-libero/bin/pip install -e . --no-deps                      # package captain-harness, import name captain_harness
```

The install must be editable (`pip install -e .`), because the harness reads `configs/`, `data/` and `third_party/` from
the checkout. The extras `.[simulator]`, `.[transfer]` and `.[test]` list the same dependencies loosely; the
`requirements-*.txt` files hold the exact versions of the paper runs. LIBERO writes its `config.yaml` to
`<harness>/.libero-config` on the first episode, or to `$LIBERO_CONFIG_PATH` if that is set.

## 3. The agent's Python (sandboxed interpreter)

The model's `python` tool runs this interpreter inside bwrap. CaPtain-4B was trained and evaluated with these exact
versions, and the driver checks them before every episode.

```bash
python3.11 -m venv ~/envs/student-py311 && ~/envs/student-py311/bin/pip install -r requirements-student.txt  # numpy 1.26.4, scipy 1.13.1, Pillow 10.4.0
export STUDENT_PYTHON=~/envs/student-py311/bin/python
```

## 4. Models and perception services

| Service | Port | Model | Download | Needed for |
|---|---|---|---|---|
| SAM 3 segmentation (CaP-X FastAPI server) | 8114 | `facebook/sam3` (`sam3.pt`), from ModelScope (SAM License) | `scripts/models/download_sam3.sh` | every backend |
| Molmo2-8B pointing (vLLM) | 8122 | `allenai/Molmo2-8B` @ `e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b` | `scripts/models/download_molmo2.sh` | every backend |
| Policy (vLLM, OpenAI-compatible) | 8600 | CaPtain-4B / CaPtain-4B-SFT, or any model | `scripts/models/download_policy.sh` | every backend |
| MoGe-2 monocular depth | 8130 | `Ruicheng/moge-2-vitl-normal` @ `cb0e8bbd6b1e243589717c78e750b1ba4c093acf` | `scripts/models/download_moge.sh` | only `hardware_real` cameras without a depth sensor |

```bash
pip install modelscope huggingface_hub             # the two CLIs: ModelScope serves sam3, the Hugging Face Hub the rest
CAPTAIN_MODELS_DIR=/data/models scripts/download_models.sh            # sam3 + molmo2 (default); add `moge` / `policy`; --dry-run prints only
```

The scripts can be re-run safely: a finished download is skipped (`FORCE=1` downloads again). No default repository needs a
token: SAM 3 comes from ModelScope (modelscope.cn/facebook/sam3, gated on the Hugging Face Hub), which serves the file used
for the paper. A token one of them reads (`HF_TOKEN`, for a gated repository named through its variables) is never stored.
`sam3.pt` and MoGe's `model.pt` are checked against the sha256 of the files used for the paper.

**SAM 3 service.** It needs an environment with CaP-X and its `sam3` submodule (`scripts/setup_third_party.sh --capx`;
install as described in `third_party/cap-x/README.md`). **Molmo2-8B** needs a vLLM environment that supports it.

```bash
TOOLS_PYTHON=/path/to/capx-env/bin/python VLLM_BIN=/path/to/vllm-env/bin/vllm \
  SAM3_CHECKPOINT=$CAPTAIN_MODELS_DIR/sam3/sam3.pt MOLMO_MODEL=$CAPTAIN_MODELS_DIR/Molmo2-8B \
  SAM3_GPU=1 MOLMO_GPU=1 services/start_perception.sh                 # SAM 3 :8114 + Molmo2-8B :8122, ~30 GB together
```

**Policy server.** vLLM 0.29.0 (cu129, torch 2.13) with transformers 5.17 was used for Qwen3.5-based models:

```bash
VLLM_BIN=/path/to/vllm-env/bin/vllm POLICY_GPU=0 services/serve_policy.sh $CAPTAIN_MODELS_DIR/CaPtain-4B 8600
```

Instead of serving a local model, you can use any OpenAI-compatible chat endpoint: set `POLICY_URL=http://<host>:<port>/v1`
and `POLICY_MODEL=<served name>`. If the endpoint needs a key, export `CAPTAIN_API_KEY` and `POLICY_AUTH=bearer`: the
episode scripts then name that variable to the driver (`--api-key-env CAPTAIN_API_KEY`, whose chat client sends it as a
bearer token). An `https` endpoint is reached through the proxy the environment names (`https_proxy`, unless the host is
in `no_proxy`); an `http` one is connected to directly.

**MoGe-2 depth service** (optional). It needs torch, the MoGe code, fastapi and uvicorn:

```bash
pip install "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" fastapi uvicorn
python services/depth_server.py --checkpoint $CAPTAIN_MODELS_DIR/moge-2-vitl-normal/model.pt --port 8130 --device cuda:0
```

## 5. Per-backend requirements

### LIBERO

- **Environment.** `.venv-libero` from section 2, with LIBERO at the commit pinned in `third_party/manifest.json`. LIBERO's
  assets ship with the repository. The official init states come from LIBERO.
- **Seeds.** Seeds 11–16 select the official init states (`init_states[seed % 50]`), which are the paper's held-out
  states. Seeds ≥ 1000 select the fresh initial states in `data/libero_fresh_init/`, which are used for training-style rollouts.
- **Rendering.** MuJoCo renders headless through EGL (`EGL_DEVICE` picks the GPU).
- **Inputs the agent uses.** LIBERO's agentview and wrist RGB-D cameras with intrinsics and extrinsics, measured joint
  state and gripper opening, and a calibrated wrist force signal (`configs/calibration/libero_franka_v*.json`).

### LIBERO-PRO / LIBERO-Plus / LIBERO-MAX

Each of these forks is a drop-in `libero` package in its own Python 3.10 venv. The harness looks for checkouts and venvs under
`$CAPTAIN_BENCHMARKS_HOME` (default `~/benchmarks`), or in `.venv-libero-pro` / `.venv-libero-plus` at the harness root.

```bash
export CAPTAIN_BENCHMARKS_HOME=~/benchmarks && mkdir -p $CAPTAIN_BENCHMARKS_HOME && cd $CAPTAIN_BENCHMARKS_HOME
# LIBERO-PRO (evaluated at eafdb80); bddl_files + init_files from the HF dataset zhouxueyang/LIBERO-Pro, as in its README
git clone https://github.com/Zxy-MLlab/LIBERO-PRO && git -C LIBERO-PRO checkout eafdb809426b13153aa1e4c42d6601844217dfec
python3.10 -m venv .venv-libero-pro && .venv-libero-pro/bin/pip install -r <harness>/requirements-libero.txt \
  && .venv-libero-pro/bin/pip install -e LIBERO-PRO --no-deps
# LIBERO-plus @ 4976dc3; assets.zip from the HF dataset Sylvest/LIBERO-plus unzipped into LIBERO-plus/libero/libero
git clone https://github.com/sylvestf/LIBERO-plus && git -C LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
python3.10 -m venv .venv-libero-plus && .venv-libero-plus/bin/pip install -r <harness>/requirements-libero.txt wand==0.7.2 \
  && .venv-libero-plus/bin/pip install -e LIBERO-plus --no-deps
# LIBERO-MAX (evaluated at 01625e2): imported from the checkout, runs in the LIBERO-plus venv
git clone https://github.com/liberomax/LIBERO-MAX && git -C LIBERO-MAX checkout 01625e290b1aa07511bdc820781e635e851353cc
```

- **LIBERO-plus.** Its sensor-noise perturbation needs ImageMagick 6 for `wand`. Use the system package, or unpack the
  libraries under `~/local/magick` (see `server/libero_variants.variant_env`). With numpy 2, two numpy-1 idioms in
  `libero/libero/envs/env_wrapper.py` must be replaced: `np.fromstring` → `np.frombuffer` and `np.float_` → `np.float64`.
- **Frozen assets.** The PRO Pos+Task frozen init states (800 `.npy` files, sha256 in the task list) and the 80 LIBERO-MAX
  cases come from the CaPtain artifacts (`eval/`, released with the CaPtain models). Pass them with
  `eval/run_jobs.py --artifacts <dir>`. `$LIBERO_MAX_ROOT` overrides the location of the LIBERO-MAX checkout.
- **Inputs the agent uses.** The same as LIBERO. The perturbation is applied by the fork; the agent is not told which one.

### RoboTwin 2.0

- **Environment.** RoboTwin @ `ea8b211` in a Python 3.10 venv with torch 2.4.1 / torchvision 0.19.1 and RoboTwin's
  `scripts/requirements.txt`.
  - Apply `eval/transfer/robotwin2/robotwin.patch` and run `patch_unstable.py`.
  - Apply RoboTwin's own sapien `urdf_loader` / mplib source fixes.
  - Unzip `embodiments.zip` + `objects.zip` from the HF dataset `TianxingChen/RoboTwin2.0` into `assets/`.
- **cuRobo.** cuRobo v0.7.8 is needed only to rebuild the official seed list (`make_official_tasks.sh`, RoboTwin's expert check).
- **Harness side.** `.venv-transfer` (below), and `ROBOTWIN_ROOT` / `ROBOTWIN_PYTHON` set.
- **GPU.** SAPIEN 3 renders with Vulkan (`SIM_GPU`).
- **Inputs the agent uses**, beyond RoboTwin's official observation:
  - simulated depth from the head and wrist cameras;
  - joint velocities;
  - the measured finger opening;
  - a wrist contact-force signal (summed contact impulses on the gripper links);
  - SAM 3 + Molmo2-8B.
- **Embodiment.** Two Franka Pandas (RoboTwin's `franka-panda` embodiment) are placed on the official instances.

```bash
python3.11 -m venv .venv-transfer && .venv-transfer/bin/pip install -r requirements-transfer.txt pytest   # mujoco 3.3.7 for the kinematic twins; pytest, which the requirements do not bring, for the checks
```

### RoboDojo

- **Environment.**
  - Isaac Sim 5.1 in a Python 3.11 venv: `pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com`.
  - RoboDojo @ `cb2a37d` with the Isaac Lab and cuRobo revisions it pins, installed into that venv as described in RoboDojo's README.
  - RoboDojo's assets from Hugging Face, including `Assets/Eval_Layout/RoboDojo/arx_x5/0`.
  - A small script that activates the venv and puts the RoboDojo checkout on `PYTHONPATH`; pass it as `ROBODOJO_ENV_SH`. Also set `ROBODOJO_ROOT`.
- **Harness side.** `.venv-transfer`.
- **GPU.** One per episode process. Isaac Sim's camera annotators need a GPU with Vulkan raster support; GPUs without it need
  a vendor-specific workaround that is not included. Isaac Sim writes logs to `$TMPDIR` (`RD_TMPDIR`, default `~/robodojo/tmp`).
- **Inputs the agent uses**, beyond RoboDojo's official observation:
  - simulated depth images;
  - camera intrinsics and extrinsics;
  - a simulated wrist force/torque reading (the PhysX joint-6 wrench; the X5 has no wrist sensor);
  - the measured gripper aperture;
  - SAM 3 + Molmo2-8B.
- **Budgets.** 120 model requests and 3,600 s per episode.

### SimplerEnv

- **Environment.**
  - SimplerEnv @ `eddb569` (with `--recurse-submodules`) and ManiSkill2_real2sim @ `ef7a4d4`, in a Python 3.11 venv.
  - Install `"setuptools<70" -r eval/transfer/simplerenv/requirements-simplerenv.txt` (sapien 2.2.2, numpy 1.24.4, gymnasium 0.29.1), then `pip install -e` both checkouts.
  - Set `SIMPLERENV_ROOT` / `SIMPLERENV_PYTHON`, and optionally `SIMPLERENV_EGL_VENDOR_FILE`.
- **Harness side.** `.venv-transfer`.
- **GPU.** SAPIEN 2.2 needs the NVIDIA Vulkan ICD and the glvnd EGL vendor file.
- **Inputs the agent uses**, beyond SimplerEnv's single RGB camera:
  - the rendered depth of that camera, with its intrinsics and extrinsics;
  - an **added simulated wrist camera** (512×512, fovy 75°, RGB-D; not part of the official protocol);
  - a wrist contact-force signal;
  - SAM 3 + Molmo2-8B.
- **Control.** The official delta end-effector controller is bypassed. The harness commands joint targets through the robot's own PD drives.

### CaP-Bench

- **Environment.** Nothing extra: the five single-arm CaP-Gym tasks are rebuilt on robosuite 1.4 (`adapters/capgym`) and
  run in `.venv-libero`. CaP-X itself pins robosuite 1.5, which conflicts with LIBERO.
- **GPU.** EGL, as for LIBERO.
- **Inputs the agent uses.** The LIBERO harness inputs: head RGB-D at CaP-Gym's camera pose, robosuite's wrist camera, and
  calibrated wrist force. No privileged poses.

### RobotAgentBench (input adapter, in progress)

- **Environment.** Nothing extra for the synthetic episode: it needs only the harness dependencies (the base
  requirements of `pip install -e .`). The benchmark itself (Isaac Sim in Docker, its asset release) is not needed
  except for its bridge process; until a GPU machine runs it, the adapter runs against `MockRabSource`.
- **Checked against the benchmark without a simulator.** With a checkout of the benchmark,
  `ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench python -m pytest -q tests/test_robotagentbench_adapter.py` also runs
  one opt-in test against its stdlib-only modules (its public contract and its real bridge). It is opt-in because it
  executes third-party code.
- **Run.** `python scripts/rab_mock_episode.py --out runs/rab-mock` on Linux with bwrap; add `--no-sandbox` on macOS
  (development only: no isolation there).
- **Inputs the agent uses.** The benchmark's public observation only: RGB from the head and two wrist cameras, the
  explored navigation map, measured joints and base state, the instruction and the public context. No depth, no
  camera calibration, no contact or force signal, no perception services.

### RobotAgentBench (the 22 CaP-X capabilities)

- **Environment.** `.venv-transfer` (MuJoCo 3 for the twins; OpenCV, which it declares, for `track_target` and
  `compare_object_observations`) and the perception services, as for the other transfer benchmarks. The environment
  server runs in `.venv-transfer` as well: `eval/transfer/run_episode.sh` sets `CAPTAIN_SERVER_PYTHON` for this backend,
  since the driver would otherwise start every suite's server in the LIBERO venv. The benchmark's own
  native environment as its README installs it (Linux x86_64, Docker, the NVIDIA Container Toolkit, an Isaac
  Sim-compatible GPU, its asset release and configuration bank): its Isaac Sim episode runs there unchanged. The scene
  server (`adapters/robotagentbench/scene_server.py`) runs inside that environment, under the benchmark's Isaac Sim
  Python, and needs nothing beyond the benchmark's pinned native profile (numpy 1.26, Pillow 11.3; the rest is Isaac
  Sim's own). A checkout of the benchmark is read at run time for its public robot model (`ROBOTAGENTBENCH_ROOT`);
  nothing of it is vendored (its GenieSim robot resources are CC BY-NC-SA 4.0).
- **Checked without a simulator.** `.venv-transfer/bin/python -m pytest -q tests/test_robotagentbench_capx.py` runs the
  whole stack (facade, CaP-X adapter, scene lines) over a CPU double of the scene, every capability once, over a socket
  and over pipes, and a room the benchmark ends; and once more over a mock worker on the benchmark's own lines, the
  second connection. With `ROBOTAGENTBENCH_ROOT=/path/to/RobotAgentBench` the same file also runs it over the
  benchmark's real G1 kinematics, its real OpenEnd control session and session host, checks the scene server's commands
  against its real interface modules, and runs the second connection's scene against its real session host and pipe
  loop; `tests/test_transfer_wiring.py` then holds the generator's routing and both container commands of the launcher
  against the benchmark's own (opt-in: that executes third-party code).
- **Measure once on the GPU machine.** The benchmark publishes no hand geometry: three calibration numbers and one
  static wrist-force calibration come from `scripts/rab_scene_smoke.py`. The order of the first run, and what each step
  has to establish, is in [docs/harness.md](docs/harness.md#robotagentbench-the-full-stack-robotagentbench_capx).
  **Nothing on the GPU side has been run yet.**
- **Run.** `eval/transfer/run_episode.sh robotagentbench <task.json> <out_root>`, then `eval/transfer/run_jobs.py` and
  `eval/transfer/summarize.py` as in [`eval/transfer/README.md`](eval/transfer/README.md#robotagentbench-the-22-cap-x-capabilities).
  One episode is one saved instance the benchmark prepared. In the benchmark's own container (its deployment, with no
  network in it): `scripts/rab_scene_launch.py` restores a task list with the benchmark's own restore and starts each
  episode's container with the harness's scene server on its stdin and stdout; `RAB_TEMPLATE=robotagentbench_g1_capx_docker.json`
  selects that config. Not run.
- **The second connection: the benchmark's own worker, from outside.** `RAB_TEMPLATE=robotagentbench_g1_capx_worker.json`
  (`scene.lines: benchmark`) is how the benchmark's own Codex agent is connected: the container runs the benchmark's
  worker unmodified and the harness drives it over its lines. It needs the monocular depth service
  (`services/depth_server.py`, reached through `CAPTAIN_DEPTH_URL`) and the camera calibration file the smoke run writes
  with `--camera-file` (`ROBOTAGENTBENCH_CAMERA_CALIBRATION`), and nothing of the harness is installed in the container.
  It gives the agent the official observation and no simulator depth, calibration or force
  ([docs/harness.md](docs/harness.md#robotagentbench-the-full-stack-robotagentbench_capx)). Not run.
- **Where jobs are containers** (a cluster with no Docker inside its jobs): `scripts/rab_job_image.sh` builds the images
  from the benchmark's own, with the harness's two interpreters and bubblewrap in it, and Isaac Sim then runs natively in
  the job behind `scripts/rab_job_namespace.py` (`RAB_TEMPLATE=robotagentbench_g1_capx_job.json`), which makes the
  benchmark's own paths inside the job; `scripts/rab_job_check.py`, run in a job of it, says what that node can do (its
  GPUs, Vulkan, the sandbox, the interpreters, Isaac Sim rendering, power). `scripts/rab_cluster.sh` holds the settings of
  one installation and every step as `rab <step>`. `.venv-transfer/bin/python -m pytest -q tests/test_rab_job_check.py
  tests/test_rab_cluster.py` covers them without a GPU. None of it has been run on such a cluster yet
  ([docs/harness.md](docs/harness.md#robotagentbench-the-full-stack-robotagentbench_capx)); the order of things from an
  empty account on is [docs/robotagentbench-cluster-runbook.md](docs/robotagentbench-cluster-runbook.md).
- **Inputs the agent uses.** Beyond the benchmark's official observation: rendered depth (head and the primary arm's
  wrist), camera intrinsics/extrinsics, a wrist force read through the joint that carries each gripper, and SAM3 +
  Molmo2-8B. Not given: the navigation map and the second wrist camera; the frames are each camera's central square at
  512x512. A run on this backend is not comparable with the benchmark's RGB-only agents. On the second connection the
  agent gets no simulator depth, no simulator calibration and no force: depth is a monocular estimate of the official RGB
  and the camera calibration a file measured once with the other connection.

### Hardware (real robots)

- **Environment.** `.venv-transfer` (MuJoCo 3 for the kinematic twin) plus your robot's own SDK.
- **Driver.** You write a driver for the protocol in `adapters/hardware/facade.py`: `reset`, `read` (measured joints,
  velocities, gripper opening, optional wrist force), `command` (one control tick), `hold` and `frames` (RGB, metric
  depth or None, intrinsics, optional extrinsics).
- **Config.** Write a robot config (twin MJCF, cameras with their links and depth source, control rate, workspace box,
  calibration profile) and a task file. Load the driver with `--hardware-driver module:factory`.
- **Depth.** Cameras without a depth sensor can use `"depth": "mono"`: the MoGe-2 service (`services/depth_server.py`,
  port 8130, `--hardware-depth-url` or `$CAPTAIN_DEPTH_URL`). One scale per frame is fitted to the support plane.
- **Inputs the agent uses.** Whatever your driver returns: RGB, depth (sensor or MoGe-2), intrinsics/extrinsics, measured
  joints and gripper, and optional wrist force. There is no success predicate; label outcomes after the episode.

## 6. Check the install

```bash
.venv-libero/bin/python -m pytest -q tests/test_react_*.py tests/test_server_env_server.py \
  tests/test_import_boundaries.py tests/test_transfer_wiring.py         # CPU, seconds
scripts/download_models.sh --dry-run all                                # what the model scripts would do
curl -s http://127.0.0.1:8600/v1/models                                 # the policy server is up
```
