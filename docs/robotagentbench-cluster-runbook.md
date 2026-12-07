# RobotAgentBench on a cluster whose jobs are containers: from zero to experiments

A Chinese translation is [robotagentbench-cluster-runbook.zh-CN.md](robotagentbench-cluster-runbook.zh-CN.md); this file is the one edits go to first.

The order of things to do, from an empty account to a task list, on a cluster where a job is a container of an image
pulled from a registry and the machine one logs into has no GPU. The commands are those of one such cluster (the H
cluster: `rlaunch`, `rjob`, GPFS, a development machine with Docker), as its guides give them. What is true of every
such cluster is said without them.

**Where this stands.** Nothing below has been run on the cluster. Read the table before planning time.

| Stage | State |
|---|---|
| 1–3: the development machine, the benchmark's own setup, the two images | steps as the cluster's and the benchmark's guides give them; none has been run |
| 4: the node check (`scripts/rab_job_check.py`) | written and tested on a CPU with stand-ins for the GPU tools; never run in a job |
| 5: one episode of the benchmark inside a job | **not possible yet.** What is missing is in section 5, and the first job is what tells how to build it |
| 6: the services, episodes, a task list in jobs | the episode commands exist ([`eval/transfer/README.md`](../eval/transfer/README.md#robotagentbench-the-22-cap-x-capabilities)); there are no job scripts yet |

The backend itself, its two connections and what the agent gets on each are in
[docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx).

## 0. What you need

- A GPU quota group for jobs and the CPU one the development machine lives in; a GPFS volume; a project path on the
  image registry; an Access Key for its `docker login`; an SSH key for the development machine.
- One mount point for the volume, the same on the development machine and in every job. Everything lives under it
  (two checkouts, the benchmark's assets and runtime, the models, the outputs), because a job sees nothing of the
  development machine's disks. The benchmark records absolute paths, so a second path to the same files is a refusal.
- Room on the volume. Its default quota is 100 GB. The benchmark is about 7 GB of downloads, as much again installed,
  its runtime's libraries and 260 MB of saved configurations; the models are about 50 GB (`Molmo2-8B` alone ~35 GB).
  Ask for quota, or keep what the cluster's public model directory already has.
- A `HF_TOKEN` for the gated `facebook/sam3`, and your own acceptance of NVIDIA's Omniverse license.

Names used below, set once in every shell:

```bash
WORK="/mnt/shared-storage-user/<storage>"      # the volume's default mount point, the same everywhere
GPU_GROUP="<gpu quota group>"                  # under 管理 → 配额组管理
REGISTRY="<registry host>/<project>"           # where the images go
IMAGE="$REGISTRY/captain-rab:<tag>"           # the jobs' image (section 3)
```

Paths in the benchmark's world: nothing may be reached through a symlink, and files are checked against the user that
made them. Create everything as the user the jobs run as, or expect `Canonical ... required` and `Owned ... required`.

## 1. The development machine

Create it in the CPU quota group with the volume mounted at its default path, and get in over SSH. External network
(huggingface.co, pypi.org, github.com, the Isaac Sim wheels) goes through the cluster's proxy, in every shell:

```bash
source <(curl -sSL http://deploy.i.h.pjlab.org.cn/infra/scripts/setup_proxy.sh)
docker info > /dev/null && nvidia-smi; echo "nvidia-smi exit $?     # Docker yes, GPU no: as it should be"
docker info | grep "Docker Root Dir"; df -h / /mnt     # then df -h on that directory
```

The two images are tens of GB each and share their layers. If Docker keeps them on a ~100 GiB system disk, ask for
them to go to the data disk (Docker's `data-root`) before the first build, not after it has filled the disk.

A Python 3.11 or newer for the benchmark's own tools: `python3 --version`, and conda or uv if the machine's is older.

## 2. The benchmark, as its own guides set it up

All of this is CPU work on the development machine: its code, its assets (7 GB), its runtime, and the release of saved
initial configurations that the harness's episodes are instances of. The commands are those of its shared setup
(`docs/MODEL_QUICKSTART.md` of the benchmark); the destinations are beside its checkout instead of inside it, so that
the checkout stays as it was cloned, which is also this harness's rule for third-party code.

```bash
mkdir -p $WORK/captain && cd $WORK/captain
git clone --branch main https://github.com/AetherLabsAI/RobotAgentBench.git
export RAB_ROOT=$WORK/captain/RobotAgentBench RAB_HOME=$WORK/captain/rab
python3.11 -m venv $RAB_ROOT/.venv && export RAB_PY=$RAB_ROOT/.venv/bin/python
cd $RAB_ROOT && $RAB_PY -m pip install . && $RAB_PY -m robotagentbench --version
mkdir -p $RAB_HOME/locks $RAB_HOME/launches
$RAB_PY -m robotagentbench assets fetch resources/assets-0.1.7.json --cache $RAB_HOME/downloads
$RAB_PY -m robotagentbench assets install resources/assets-0.1.7.json --cache $RAB_HOME/downloads --destination $RAB_HOME/Assets
$RAB_PY -m robotagentbench assets configure resources/assets-0.1.7.json --destination $RAB_HOME/Assets --runtime $RAB_HOME/Runtime --profile room
$RAB_PY -m robotagentbench.simulation.saved_instance_release.download --manifest resources/saved-instances-0.2.17.json \
    --cache $RAB_HOME/downloads/configurations --destination $RAB_HOME/SavedConfigurations
```

What the harness calls these directories, on the development machine and in every job. Keep them in one file on the
volume and source it wherever they are needed, jobs included:

```bash
cat > $WORK/captain/env.sh <<'SH'
export WORK="/mnt/shared-storage-user/<storage>"
export RAB_ROOT=$WORK/captain/RobotAgentBench RAB_HOME=$WORK/captain/rab RAB_PY=$RAB_ROOT/.venv/bin/python
export ROBOTAGENTBENCH_ROOT=$RAB_ROOT ROBOTAGENTBENCH_RUNTIME=$RAB_HOME/Runtime \
       ROBOTAGENTBENCH_LOCK_ROOT=$RAB_HOME/locks ROBOTAGENTBENCH_LAUNCH_DIR=$RAB_HOME/launches
SH
source $WORK/captain/env.sh
```

The release has 30 saved initial configurations per task. Each is restored into a `selection.json` by the benchmark's
own restore, a CPU-only container, which runs on the development machine, as a user that can talk to Docker, for a
whole task list at once:

```bash
git clone -b feat/robotagentbench-adapter <your fork>/CaPtain-Harness.git $WORK/captain/CaPtain-Harness
cd $WORK/captain/CaPtain-Harness
python3 -I eval/transfer/robotagentbench/gen_tasks.py --release $RAB_HOME/SavedConfigurations/release.json > $RAB_HOME/release.jsonl
"$RAB_PY" scripts/rab_scene_launch.py restore --runtime "$ROBOTAGENTBENCH_RUNTIME" --release $RAB_HOME/SavedConfigurations/release.json \
    --tasks $RAB_HOME/release.jsonl --output-root "$ROBOTAGENTBENCH_LAUNCH_DIR"     # after section 3: it starts containers
```

The list has one line per task and episode; `head -1 $RAB_HOME/release.jsonl > $RAB_HOME/first.json` is the first
episode to try.

## 3. Two images

The benchmark's own first, from its checkout: Isaac Sim and its Python are in it. Then the harness's, which is that
image plus the harness's interpreters and bubblewrap ([scripts/rab_job_image.sh](../scripts/rab_job_image.sh)):

```bash
cd $RAB_ROOT && docker build --platform linux/amd64 -f docker/Dockerfile -t robotagentbench:native .
docker image inspect --format '{{.Id}}' robotagentbench:native          # keep it: episodes are sealed to this ID
"$RAB_PY" -m robotagentbench.namespace --runtime $RAB_HOME/Runtime --image robotagentbench:native --plan   # a CPU-only container
cd $WORK/captain/CaPtain-Harness
scripts/rab_job_image.sh --dry-run                                         # the command, nothing else
docker login "$REGISTRY"                                                 # user: the Access Key
scripts/rab_job_image.sh --tag $IMAGE --push
scripts/rab_job_image.sh --target services --tag $REGISTRY/captain-rab-services:<tag> --push     # for section 6
```

The build needs the proxy in the shell it runs in: the script passes it to Docker. The first build downloads the Isaac
Sim wheels and takes a long time; `--max-wait-duration` below is for the jobs that then pull the result.

## 4. The first job: the node check

A debugging job of one GPU, with the volume where it is on the development machine:

```bash
cd $WORK/captain/CaPtain-Harness
rlaunch --charged-group=$GPU_GROUP --private-machine=group --gpu=1 --cpu=8 --memory=64000 \
  --image=$IMAGE --image-pull-policy=IfNotPresent --max-wait-duration=30m \
  --mount=gpfs://gpfs1/<storage>:$WORK --enable-sshd -e OMNI_KIT_ACCEPT_EULA=YES -- bash
```

In the worker, `source $WORK/captain/env.sh`, then:

```bash
/opt/captain/transfer/bin/python scripts/rab_job_check.py --out $WORK/captain/runs/node-check --with-driver-check
/opt/captain/transfer/bin/python scripts/rab_job_check.py power --out $WORK/captain/runs/power &      # while anything else runs
```

| Its line | Decides |
|---|---|
| `identity` | `CAP_SYS_ADMIN held` or not: whether a job may make bind mounts, which section 5 needs |
| `gpu`, `cuda` | the card is visible and computes; the `nvidia-smi` index to give the episodes as `SIM_GPU`; whether other jobs' processes are on it (the benchmark refuses a card that is not idle when an episode starts) |
| `vulkan`, `render` | Isaac Sim renders in a job: the first `render` compiles shaders for minutes, and its line carries the power it drew |
| `bwrap`, `student` | the agent's sandbox works in a job, and the agent's interpreter in it. When `bwrap` fails, run once more with `--no-sandbox` to have the rest |
| `harness`, `benchmark`, `driver` | the interpreters and the benchmark's Isaac Sim profile are as the image intends; the real driver starts both connections |

Keep `report.json` and the terminal output: they are what the next section is decided on. Leave the worker with `exit`
when done; a debugging job is for hours, not days.

## 5. What blocks the first episode

The benchmark's own deployment is Docker. Its launcher starts every episode as a container and, with bind mounts,
maps the locally installed resources onto paths its tasks know: `/job`, the source tree at its authors' absolute paths
(`/home/lingjun/robot_agent_arena/...`, `/workspace/lukun/...`), its asset libraries at theirs, the legacy data
directory. Its frozen task modules name those paths literally (65 files of its checkout at the revision read here),
and "no legacy directories are created on the host": inside the container is the only place they exist.

A job of this cluster is a container itself, with no Docker in it. Isaac Sim can run in it natively (section 4 says
whether it renders), but nothing gives the episode those paths yet. So, in this order:

1. **The logical paths inside the job.** The benchmark prints the mapping its launcher would make, without starting
   anything; `--plan` needs neither Docker nor a GPU, so it runs in the worker of section 4:

   ```bash
   /usr/local/bin/python3.11 -B -m robotagentbench.namespace --runtime $ROBOTAGENTBENCH_RUNTIME --image robotagentbench:native \
       --plan --print-command
   ```

   It prints the container command, one `--mount type=bind,src=<on the volume>,dst=<logical path>[,readonly]` per
   mapping. The harness has no tool that recreates the mapping inside a job. Bind mounts are the faithful way and need
   `CAP_SYS_ADMIN`; symlinks are the fallback, and the mapping is nested in places, where they do not work.
2. **Launch files for the scene server run directly.** The release list names each episode by its `selection.json`,
   which the container launcher reads. Started directly, the scene server takes the launch file that selection names.
   The task generator has no option for that list yet.
3. **Job scripts**: one for the service job, one per episode job. `eval/transfer/run_jobs.py` gives all its parallel
   episodes one GPU and has no shard option; a task list is split by hand into one file per job.
4. **What only the first run shows**: Isaac Sim starting from the image's own directory, without the private copy the
   benchmark prepares per run in a container (the direct scene server uses none); which user the jobs run as against
   the files the development machine made; the power of an episode against the laboratory's minimum.

Until 1 and 2 exist, the harness's smoke run, the calibration and every episode stop before Isaac Sim starts.

## 6. After that: the services, one episode, the task list

The layout, so that 1–3 of section 5 are built towards something:

- **Models**, once, from the development machine (the proxy; `HF_TOKEN` in the environment, never in a file; the
  scripts use the Hugging Face CLI):
  `CAPTAIN_MODELS_DIR=$WORK/captain/models scripts/download_models.sh policy sam3 molmo2 moge`. Check whether the
  cluster's public model directory already has them.
- **One service job** on a GPU of its own, from the `services` image: the policy, SAM3, Molmo2-8B and, for the second
  connection, depth, bound on `0.0.0.0` at their ports (8600, 8114, 8122, 8130; the cluster reserves 0–1000 and
  30000–32768), with `VLLM_BIN=/opt/captain/services/bin/vllm` and `TOOLS_PYTHON=/opt/captain/capx/.venv/bin/python`.
  The benchmark admits a GPU only when nothing runs on it, so this GPU is never an episode's. Every episode job reaches
  the services by that job's node name: `POLICY_URL=http://<node>:8600/v1`, `SAM3_URL=http://<node>:8114`,
  `MOLMO_URL=http://<node>:8122/v1`, `CAPTAIN_DEPTH_URL=http://<node>:8130`.
- **The first harness episode**, in the order of [the first run on a GPU machine](harness.md#robotagentbench-the-full-stack-robotagentbench_capx):
  the backend config (`RAB_CONFIG`), the smoke run (`scripts/rab_scene_smoke.py`), the hand's three numbers, the
  wrist-force calibration, then `eval/transfer/run_episode.sh robotagentbench <task.json> <out>` in a job of the
  `base` image, with `CAPTAIN_TRANSFER_PYTHON=/opt/captain/transfer/bin/python`,
  `STUDENT_PYTHON=/opt/captain/student/bin/python`, the node check's index as `SIM_GPU` (the runner passes it to the
  benchmark), and the URLs above.
  One episode is one `rjob` of one GPU; keep each job on one GPU until the power is measured.
- **The task list**: `$RAB_HOME/release.jsonl` split into one file per job, every job with the same `--out` on the
  volume (`eval/transfer/run_jobs.py robotagentbench <file> --out <dir>`; it skips the episodes that are done), then
  `eval/transfer/summarize.py robotagentbench <dir>` once. The other list, `standalone_23.jsonl`, needs a launch per
  task that an operator prepares with the benchmark's own tooling, and its public example prepares `prepare_coffee`
  only; the release is where every task has its instances. Measure one episode's power first (`power` mode of the node
  check, around it): the laboratory asks for 400 W on an H200, and the benchmark's rule is one episode per card, since
  it refuses a card that is in use. Whether one episode reaches 400 W is to be measured; if it does not, the choice is
  the benchmark's `allow_shared_gpu`, which the harness does not expose, or other work on the card.
