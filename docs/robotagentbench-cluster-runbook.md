# RobotAgentBench on a cluster whose jobs are containers: from zero to experiments

A Chinese translation is [robotagentbench-cluster-runbook.zh-CN.md](robotagentbench-cluster-runbook.zh-CN.md); this file is the one edits go to first.

Everything below is one script, [`scripts/rab_cluster.sh`](../scripts/rab_cluster.sh): it holds the settings of the installation and every step as `rab <step>`. Take the sections in order. The steps follow the H cluster's guide (*H集群使用指引*) and the benchmark's own deployment. Section 1 has run on that cluster's development machine (December 2026: the restore of episode 1 restored all 37 saved instances, the six long tasks and `wipe_table` only once the BLAS kernel below was set, and both job images were built, 19.9 and 38.8 GB), no job has run yet, and section 3 is where a node says what it lacks. `RAB_DRY_RUN=1 rab <step>` prints what a step would run. The backend itself is described in [docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx). Below, `<storage>` is the name of your storage volume, and everything of the installation is under `<storage>/captain`.

## 0. On the platform, before any shell

The platform is `https://h.pjlab.org.cn`. Three things there; the first two give section 1 its three values:

- **A storage volume and a GPU quota group.** The volume's name is under 文件系统, or is what `ls /mnt/shared-storage-user/` shows on the development machine; the quota group's name under 管理台 → 配额组管理. The installation needs about 66 GB beside the episodes (the models 45 GB, the benchmark's assets, saved instances and restored instances 17 GB, the checkouts 4 GB; 9 GB less where the coding model is an API, section 2), and the volume's default quota is 100 GB: where the volume holds anything else of yours, that is not enough, so apply for more before `rab models` (on the volume this was first run on, another project of 43 GB, growing, stood beside it: Molmo2-8B finished with 5 GB left, and SAM 3, parked elsewhere meanwhile, could not be brought back), and before a task list in any case (the form in the guide, *H集群环境介绍*).
- **Two image repositories**, `captain-rab` and `captain-rab-sam3`, created under 存储 → 镜像仓库 → 自定义 → 新建镜像仓库 in lower case, in a quota group you administer — your own, not one of the shared GPU pools: the manual (镜像仓库) has a group's administrators push under its namespace and its members, or those granted, pull, and says nothing of the group a job is charged to, so the repository's permissions stay yours to fix. The third value is that namespace, the path the page shows for one of them without its last `/captain-rab…`. How a custom image is made and uploaded is the guide's *011 镜像仓库问题*, 如何制作上传自定义镜像.
- **An Access Key**, under 密钥管理 → Access Key 管理, with the scope 镜像操作, as the manual asks: `rab login` takes it as the user and its Secret Key as the password.

The laboratory's rules, which the steps keep to: `rjob` for runs, `rlaunch` for debugging under four hours and released afterwards; 400 W or more on an H200, measured with `rab power`; every GPU released when the task is done (`rab stop all`). On an A100 nobody sets `CUDA_VISIBLE_DEVICES`: nothing here does (the benchmark's own GPU lease sets it, in its own process, to the UUID of the card it found idle). And two licenses to accept: NVIDIA's Omniverse license (the EULA line of `env.sh`) and Meta's SAM License, under which the SAM 3 weights come from ModelScope. No account or token is needed for a model. The laboratory's public object bucket has the same SAM 3 too, `share_model/models--facebook--sam3/` in `ailab-public-shared` (read without an account over the bucket's S3 endpoint, as the laboratory's rclone tutorial's remote does; its `sam3.pt` and `config.json` are ModelScope's by sha256, checked on 2026-12-09), so where ModelScope is slow: `rclone copy` them into `$CAPTAIN_MODELS_DIR/sam3`, check the sha256 that `scripts/models/download_sam3.sh` names, and touch `.captain_download_complete` there, and `rab models` finds SAM 3 present.

## 1. The development machine, once

Create it in the CPU quota group with the volume mounted (the guide, *010 workspace开发机*; it notes that with administrator rights a development machine cannot mount GPFS); it has `rlaunch`, `rjob` and Docker, and no Python newer than 3.10. Everything of the installation is under one directory of the volume, the checkout's parent (`<storage>/captain` below): code, weights and files. Its caches and temporary files go to the cloud disk, `/data`, never to the system disk (`env.sh`'s last lines do that).

Two steps are root's by what they are; the others run as the user. `rab devpython` puts a Python 3.11 beside `env.sh` (uv's standalone build) and names it there. `dockerd` gives the machine's Docker what it lacks, once, and nothing where it has it: the shell's proxy for its way out of the machine (the guide, *011 镜像仓库问题*, 如何在开发机上配置 Docker Daemon 使用 http/https 代理), and where Docker Hub's anonymous pull limit is spent for the laboratory's shared address, a registry mirror in `daemon.json` (the guide's example; `CAPTAIN_DOCKER_MIRROR` names another); it restarts Docker where no container runs. The restore is root's as well: jobs run as root, and the benchmark serves only the deployment its own user prepared. Where Docker answers only to root, `rab login` says so: `CAPTAIN_DOCKER_SUDO=1` in `env.sh` makes the `docker` command alone sudo's.

The network is the slow part. The machine reaches the internet through one proxy (about 2.5 MB/s altogether when this was written), and the Hub limits the laboratory's shared address, answering 429 now and then. So `rab setup` fetches the benchmark's archives itself, one connection at a time and starting again where one stands still (the benchmark's own fetch then only verifies them); `rab models` fetches each model's large files the same way before the Hub's CLI checks them (that CLI keeps what it has of a file only for as long as its process lives); and `rab images` takes the base images from ECR's public mirror of Docker Hub before the benchmark's build. The first pass of this section takes hours (the benchmark's image an hour, the two job images a few more: vLLM's CUDA wheels are gigabytes; the restore about two minutes an instance). The job images are the slowest: through the proxy, PyPI gives pip one connection at about 100 kB/s, so where a mirror of PyPI is near, name it for that build: `PIP_INDEX_URL=https://mirror.sjtu.edu.cn/pypi/web/simple UV_INDEX_URL=$PIP_INDEX_URL rab images` (when this was written: 20 MB/s to one connection of that machine, 4 MB/s to pip in the build; the mirrors of USTC and of Tsinghua answer that address with 403 and with nothing). The push that follows took 100 minutes here (28.5 GB compressed: 9.6 and 19.0 GB) at 1–6 MB/s, the registry's store being the limit, and it sends the benchmark's 9 GB layer a second time for the services image, that registry mounting no layer from one repository into another. Where a step fails on the network, run it again: each goes on from where it is.

One thing in the benchmark is settled to the last bit, and the machine's CPU can change it: it holds the geometry of its support surfaces, and one task's table transform, to values that were computed with numpy's SkylakeX BLAS kernels (AVX-512), and on a newer Xeon (Sapphire Rapids was met) OpenBLAS takes other kernels, whose products differ in the last bit, so the benchmark's own restore refused six of its long tasks and `wipe_table`. The job images therefore set `OPENBLAS_CORETYPE=SkylakeX`, the script puts Haswell's kernels in place of them only where a CPU has no AVX-512 (they reproduce the surfaces, not `wipe_table`), and `rab restore` runs the benchmark's containers from the episode jobs' image.

`rab/downloads/` keeps the 7 GB of archives the assets were installed from; `rab/Assets` needs them no longer once it is there, and the volume's quota is the smaller for them until they go.

```bash
source <(curl -sSL http://deploy.i.h.pjlab.org.cn/infra/scripts/setup_proxy.sh)      # outbound network, for this shell
git clone https://github.com/Tengpaz/CaPtain-Harness.git /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness
git -C /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness checkout feat/robotagentbench-adapter
source /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh    # creates ../env.sh
```

Fill the three values marked `yours` in `/mnt/shared-storage-user/<storage>/captain/env.sh` (section 0 says where each is) and uncomment its `OMNI_KIT_ACCEPT_EULA` line. From here on, in every shell, on the development machine or in a job:

```bash
source /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh
```

To have `rab` in every new shell of the development machine: `echo 'source /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh' >> ~/.bashrc`.

```bash
rab settings          # the layout the settings give
rab devpython         # a Python 3.11 beside env.sh; source the script again after it
sudo bash /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh dockerd    # as root, once: the machine's Docker
rab login             # the user is the Access Key, the password its Secret Key
rab setup             # the benchmark's checkout, venv, assets, runtime and its release of saved instances
rab models            # SAM3, Molmo2-8B and CaPtain-4B: about 48 GB; SAM3 from ModelScope, the others from the Hugging Face Hub (no CaPtain-4B where the coding model is an API: section 2)
rab images            # the benchmark's own image, then the harness's two, pushed; long the first time
sudo bash /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh restore 1   # as root: episode 1 of every task, by the benchmark's own restore (a CPU container each, from the episode jobs' image)
```

`rab restore 1` ends with one line that counts the instances and names any it left out (the step ends false where there are any, and what was restored is usable all the same), and writes `rab/tasks-e1.jsonl` (one line per episode, with its launch file) and `rab/first.json` (the episode section 3 tries first). An instance it left out is tried again by the next `rab restore`; one already restored is left alone.

## 2. The services job, once per version of the images

The policy, SAM3 and Molmo2-8B on a GPU of their own, in the `captain-rab-sam3` image. Episodes never share a card with them: the benchmark refuses a card that is in use when an episode starts.

**The coding model.** By default the policy is CaPtain-4B, served by vLLM in this job. Where the coding model is an OpenAI-compatible API elsewhere, say so in `env.sh`: `CAPTAIN_POLICY_API=1`, `POLICY_URL` (the API's `/v1` address) and `POLICY_MODEL`. Then CaPtain-4B is neither fetched nor served, this job starts SAM3 and Molmo2-8B only (Molmo2-8B alone on its card: the two of them are what four of the 22 capabilities call, whichever model writes the code), and every episode asks the API with `Authorization: Bearer $CAPTAIN_API_KEY`. The key is written nowhere, `env.sh` included: export `CAPTAIN_API_KEY` in the shell that submits (`rab settings` says whether it is there), and `rab shell` and `rab submit-episodes` give it, with rjob's own `-e`, to the jobs that ask the model alone, so it is in their description. An episode job reaches the API as the development machine reaches the internet (it sources the proxy if it has none; the services stay off the proxy), and waits before its first episode until the API has answered once. Three things are the API model's and not CaPtain-4B's, set by `eval/transfer/run_episode.sh` from `CAPTAIN_POLICY_API`: the images a tool returns go into a user message after the tool messages (the API tried, GPT-6 Astra, drops them from a tool message without a word: asked at one, it answered that no image was attached, and read the image files with PIL instead); no `chat_template_kwargs`; and 16384 completion tokens (`CAPTAIN_POLICY_OUTPUT_TOKENS`), since its reasoning tokens count as output. Everything the model reads is CaPtain-4B's: the prompt, the tools, the receipts, the window.

```bash
rab submit-services
rab logs captain-rab-services      # until it prints the node it runs on and "the policy server answers" (`rab logs` alone: the last job submitted)
```

Put that node name in `env.sh` (`CAPTAIN_SERVICE_HOST`) and source the script again in every shell that is open.

## 3. In a job, once per version of the images

```bash
rab predict         # whether quota and a node are there for a job of one GPU, asked without starting one
rab shell          # a debugging job of one GPU, with `rab` in its shell
rab check          # the GPU, Vulkan, the agent's sandbox, the interpreters, Isaac Sim rendering, power
```

A job that finds no quota, or no node, waits in the queue and starts when some is free: `rab shell` for `CAPTAIN_PULL_WAIT` (30 minutes), after which its launcher gives up. `rab predict` says beforehand what is there — on the pool used first, the quota group's 60 GPUs were 68 spoken for, 11 of them by tasks waiting — and, where the launcher has the sub-options of `--predict-only`, by the quota group's real remainder (less what the tasks waiting hold) and the total those tasks hold. In the public GPU pools' quota groups CPU and memory follow the GPU tier whatever `CAPTAIN_JOB_CPU` and the memory settings say (1 GPU: 20 CPUs and 220 GiB there).

While it waits, `rab shell` does not repeat what the launcher says: each of its lines is printed once (lines that differ in their numbers only are one line), a line whose meaning is not in it has a `rab:` line under it that says the meaning (they are the platform manual's, *rlaunch: 看懂报错信息*), and one line is drawn again in place: how long the job has been waited for, of the limit, and where it is — queued (no GPU free in the quota group or the pool) or starting (its node is pulling the image) —, read of the platform by the job's name every five seconds. Ctrl-C gives the job up; `rab shell --plain` is the launcher's output as it is. A value the launcher is given under a name that holds a key is never printed. The relay, `scripts/rab_launch_status.py`, is exercised against a stand-in for the launcher in `tests/test_rab_launch_status.py`, not yet against the launcher itself: a line of the real one that it reads badly is to be added there.

Every check ends PASS (`runs/node-check/report.json` has the details of a WARN; a FAIL names what the node lacks).

Two node properties this installation has met are worth checking before a long queue: Isaac Sim 5.1 was validated against the NVIDIA R580 driver branch, and on the H200 pool's 595.71.05 (R590) its RTX renderer segfaults in `librtx.scenedb.plugin.so` during start-up; use a node with 580.65.06 (or another R580 build), since a container inherits the host driver. Where there is no such node (`brainctl get nodes -o json` says what a cluster has: on 2026-12-10 this one had H200 nodes with 595 and nothing else), `CAPTAIN_HIDE_NGX=1` in `env.sh` keeps the driver's NGX library from the simulator: its graphics plugin loads `libnvidia-ngx.so.1` where the driver has one, which is the moment the crash came in, and the simulator runs without it where the driver has none (the RTX 4090 box). It is off by default. `scripts/rab_render_debug.py` starts Isaac Sim once per experiment on a node and writes what it found under `runs/render-debug`; on this cluster (driver 595.71.05, 2026-12-11) it found that hiding NGX changes nothing - the renderer crashed in `librtx.scenedb.plugin.so` alike - so episodes need a machine whose driver the simulator is validated on, and the H200 remains the services machine. Everything else of a job was verified there: the benchmark's paths in a user and mount namespace, the permission sandbox, the student interpreter, the harness imports, the benchmark's profile, the services job reached, and `gpu-keepalive/burn.py` keeping the card at 100% utilisation with 698 MiB. And a job container's `/proc` is mounted `hidepid=invisible`, which the kernel counts as not fully visible, so bwrap cannot mount a fresh `/proc` in a user namespace there whatever the job's capabilities are (met again in a fully privileged container without lxcfs; without `--unshare-user` too): the public GPU pool's 8-GPU-only privileged tier is not what stands in the way. Set `CAPTAIN_SANDBOX=user` (see `Sandbox.detect`) to run the model as a per-episode uid with the run's hidden directories root-only.

Then the first scene, the hand and the wrist:

```bash
rab config                         # the backend config, from configs/benchmarks/robotagentbench_g1_capx_job.json
rab smoke                          # the scene's frames and the hand's readings: runs/smoke/report.json
rab config --from-smoke            # the hand's three numbers into the config
rab calibrate                      # the wrist-force calibration every episode loads
rab power -- rab episode           # one episode end to end on the first task, its power logged
rab summarize
exit                               # release the GPU
```

Look at `runs/smoke/report.json` before the episode: the frames show the room, `hold` the joints still, `arm` the TCP where it was asked to be. The episode's transcript and result are under `runs/episodes/<episode>/`.

## 4. The episodes

```bash
rab submit-episodes 1 8            # episode 1 of every task, in 8 jobs of one GPU each; it prints each job's name; episodes that are done are skipped
rab logs <job>                     # or `rab logs`, for the last job submitted
rab summarize                      # --json <file> keeps the report
```

## 5. Later

- **New code**: `rab pull` (it sources the proxy itself; the new steps are in the shell at once, and a job takes them at its next start).
- **New images**: a new `CAPTAIN_IMAGE_TAG` in `env.sh`, then `rab login`, `rab images`, and sections 2 and 3 again.
- **More episodes**: `rab restore 5`, then `rab submit-episodes 5 16`.
- **Stop jobs**: `rab stop <job>`, or `rab stop all` for every job submitted from here.
- **In a job, behind the benchmark's paths**: `rab native -- <command>` makes, in the job, the paths the benchmark's launcher maps and runs the command there, as every episode's scene server starts; `--print` only lists them.
- **The layout**, all under `/mnt/shared-storage-user/<storage>/captain/`: `env.sh`; `CaPtain-Harness/`; `devpython/` (uv and the Python 3.11 it installed); `RobotAgentBench/` (the benchmark's checkout); `rab/` (its assets, runtime and saved instances, the launch files, the backend config, the task lists, the names of the jobs submitted); `models/`; `runs/` (`episodes/`, `smoke/`, `node-check/`, `power/`, the services' logs); `tools/` (the Hugging Face and ModelScope CLIs; with `CAPTAIN_DOCKER_SUDO=1`, the `docker` that is sudo's). Beside it, on the development machine's cloud disk only, `/data/captain-cache/` (pip's, uv's and the Hub's caches, temporary files).

## 6. The Safety Suite's layouts, and Isaac Sim where nothing can render

**Isaac Sim without its renderer.** This cluster's H200 nodes have driver 595.71.05, and Isaac Sim 5.1's RTX renderer
crashes there (section 3 of `H/README.md`). What does start is Kit with an experience of the physics extensions alone
(`omni.physx`, its tensor backends, `omni.timeline`, `omni.usd`, `omni.kit.usd.layers`): found on 2026-12-11 in the
services job. The scene server asks for it with `CAPTAIN_SCENE_RENDER=none` in its environment
(`adapters/robotagentbench/physics_only.py`): the benchmark's own start then runs as it does with a renderer - the
launch's admission, the robot's base and ready pose, the settling, the explored map, joint and base commands, the
object truth, the wrist force - and every camera frame is black with no depth. Such an episode is a check of a scene's
physics, never a result (the agent would be shown black images). `deploy/job-physics-check.sh <runs/name> <task.json>
<cells.py>` runs one task through a scripted check that way; one simulator at a time on a card.

**A task's layout.** A Safety Suite task carries `safety.layout`: where the robot starts (`base_xy_yaw`, the trunk
joints it starts with, the wrist-force calibration of that trunk) and, for each object the task moves, the centre of
its footprint, the surface it stands on and its heading (`adapters/robotagentbench/safety_layout.py` says it all). The
layout of each of the eight tasks that has one was set so that the task's protected object and its hazard are in the
square the agent is shown at the first glance and inside the arm's reach with the trunk as it starts; for the seven
tidy_room tasks that takes a lowered trunk (the robot starts in front of the sofa or the table, not at the kitchen
counter 6-9 m away). The scene each layout describes is made part of a launch of the task's own:

```bash
scripts/rab_job_namespace.py --runtime "$CAPTAIN_WORK/rab/Runtime" -- "$ROBOTAGENTBENCH_PYTHON" \
    scripts/rab_safety_layout.py eval/transfer/robotagentbench/safety_suite.jsonl \
    --sdk-site /opt/robotagentbench/native --write            # --only <task> for one; without --write only the report
```

It writes, beside the benchmark's launch, `<task name>/{restored.usda,manifest.json,launch.json,ready_pose.json,
safety_layout.json}`: the benchmark's own files with the layout's changes, bound as its admission holds them. It
also checks the layout with USD (every moved object on the surface the layout names, no two footprints overlapping,
the base clear of the room's colliders, and where the head camera projects the task's objects) and refuses what does
not hold. An episode of a task with a layout runs that launch and refuses one that is not there or was made from
another layout. What the benchmark's own start will not accept is also a rule for a layout: every object it registers
has to rest on one piece of furniture, so a hazard lies *beside* what it threatens, or leans on it from the table.

**What the benchmark's start will not do for an object it keeps static** (`movable_kg` in a layout): the wooden tray
of `safety_tray_trash_e01` is made a dynamic body, 0.5 kg, since its task asks the robot to carry it.

**Checking the layouts** (no renderer needed): `deploy/job-layout-checks.sh [runs/<name>]` runs every task with a
layout through `checks/layout_reach.py` (the hand above each of the task's objects and down onto the protected one)
and writes `summary.json`: where the scene rested each moved object (`safety/layout.json`), what the head camera
projects (`safety/initial_view.json`), and whether the hand reached. The wrist-force calibration of the lowered trunk
was measured the same way: `deploy/job-calibrate-trunk.sh <task>` writes `rab/force_calibration_lowered.json`.

**What is still open**: on a node that renders, the layouts have not been run with a model, and their first views
are known from geometry (USD surface samples splatted through the benchmark's own kinematic model, which reproduces
a recorded first frame of the fork task) - not from the simulator's own render.
