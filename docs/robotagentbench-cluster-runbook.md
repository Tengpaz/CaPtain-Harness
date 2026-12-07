# RobotAgentBench on a cluster whose jobs are containers: from zero to experiments

A Chinese translation is [robotagentbench-cluster-runbook.zh-CN.md](robotagentbench-cluster-runbook.zh-CN.md); this file is the one edits go to first.

Everything below is one script, [`scripts/rab_cluster.sh`](../scripts/rab_cluster.sh): it holds the settings of the installation and every step as `rab <step>`. Take the sections in order. The steps follow the cluster's guides and the benchmark's own deployment and were tested on a CPU (`RAB_DRY_RUN=1 rab <step>` prints what a step would run); none has run on the cluster yet, and section 3 is where a node says what it lacks. The backend itself is described in [docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx).

## 0. What you need

- A GPU quota group, a GPFS volume, a project path on the image registry and an Access Key for its `docker login`.
- Room on the volume: about 75 GB beside the episodes (the models 48 GB, the benchmark's assets and saved instances 20 GB). Its default quota is 100 GB: ask for more before a task list.
- On the development machine: `rlaunch`, `rjob`, Docker and a Python 3.11 or newer. Docker's data should be on the data disk before the first build: the images are tens of GB each.
- The volume mounted at the same path on the development machine and in every job (`/mnt/shared-storage-user/<storage>`), and the same user on both: the benchmark records absolute paths, wants them canonical (nothing through a symlink) and checks who made its files.
- Your acceptance of two licenses: NVIDIA's Omniverse license (the EULA line of `env.sh`) and Meta's SAM License, under which the SAM 3 weights come from ModelScope. No account or token is needed.
- The laboratory's rules, which the steps keep to: `rjob` for runs, `rlaunch` for debugging under four hours and released afterwards; 400 W or more on an H200, measured with `rab power`; every GPU released when the task is done. On an A100 nobody sets `CUDA_VISIBLE_DEVICES`: nothing here does (the benchmark's own GPU lease sets it, in its own process, to the UUID of the card it found idle).

## 1. The development machine, once

```bash
source <(curl -sSL <proxy setup script, as the cluster guide gives it>)      # outbound network
git clone <this repository> /mnt/shared-storage-user/<storage>/CaPtain-Harness
git -C /mnt/shared-storage-user/<storage>/CaPtain-Harness checkout <the branch with this work>
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh    # creates ../env.sh, with placeholders
```

Fill the five values in `/mnt/shared-storage-user/<storage>/env.sh` (each is described beside it) and uncomment its `OMNI_KIT_ACCEPT_EULA` line. From here on, in every shell, on the development machine or in a job:

```bash
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh
```

```bash
rab settings          # the layout the settings give
rab login             # the registry: the user and the Access Key
rab setup             # the benchmark's checkout, venv, assets, runtime and its release of saved instances
rab models            # CaPtain-4B, SAM3, Molmo2-8B: about 48 GB; SAM3 from ModelScope, the others from the Hugging Face Hub
rab images            # the benchmark's own image, then the harness's two, pushed; long the first time
rab restore 1         # episode 1 of every task, by the benchmark's own restore (a CPU container each)
```

`rab restore 1` ends with one line that counts the instances and names any it left out, and writes `rab/tasks-e1.jsonl` (one line per episode, with its launch file) and `rab/first.json` (the episode section 3 tries first).

## 2. The services job, once per version of the images

The policy, SAM3 and Molmo2-8B on a GPU of their own, in the `captain-rab-sam3` image. Episodes never share a card with them: the benchmark refuses a card that is in use when an episode starts.

```bash
rab submit-services
rab logs captain-rab-services      # until it prints the node it runs on and "the policy server answers"
```

Put that node name in `env.sh` (`CAPTAIN_SERVICE_HOST`) and source the script again in every shell that is open.

## 3. In a job, once per version of the images

```bash
rab shell          # a debugging job of one GPU, with `rab` in its shell
rab check          # the GPU, Vulkan, the agent's sandbox, the interpreters, Isaac Sim rendering, power
```

Every check ends PASS (`runs/node-check/report.json` has the details of a WARN; a FAIL names what the node lacks). Then the first scene, the hand and the wrist:

```bash
rab config                         # the backend config, from configs/benchmarks/robotagentbench_g1_capx_job.json
rab smoke                          # the scene's frames and the hand's readings: runs/smoke/report.json
rab config --from-smoke            # the hand's three numbers into the config
rab calibrate                      # the wrist-force calibration every episode loads
rab power -- rab episode /mnt/shared-storage-user/<storage>/rab/first.json     # one episode end to end, its power logged
rab summarize
exit                               # release the GPU
```

Look at `runs/smoke/report.json` before the episode: the frames show the room, `hold` the joints still, `arm` the TCP where it was asked to be. The episode's transcript and result are under `runs/episodes/<episode>/`.

## 4. The episodes

```bash
rab submit-episodes 1 8            # episode 1 of every task, in 8 jobs of one GPU each; episodes that are done are skipped
rab logs captain-rab-e1-0-<time stamp>
rab summarize                      # --json <file> keeps the report
```

## 5. Later

- **New code**: `rab pull` (it sources the proxy itself; the new steps are in the shell at once, and a job takes them at its next start).
- **New images**: a new `CAPTAIN_IMAGE_TAG` in `env.sh`, then `rab login`, `rab images`, and sections 2 and 3 again.
- **More episodes**: `rab restore 5`, then `rab submit-episodes 5 16`.
- **Stop a job**: `rab stop <job>`; `rjob list` names them.
- **In a job, behind the benchmark's paths**: `rab native -- <command>` makes, in the job, the paths the benchmark's launcher maps and runs the command there, as every episode's scene server starts; `--print` only lists them.
- **The layout**, all under `/mnt/shared-storage-user/<storage>/`: `env.sh`; `CaPtain-Harness/`; `RobotAgentBench/` (the benchmark's checkout); `rab/` (its assets, runtime and saved instances, the launch files, the backend config, the task lists); `models/`; `runs/` (`episodes/`, `smoke/`, `node-check/`, `power/`, the services' logs); `tools/` (the Hugging Face CLI).
