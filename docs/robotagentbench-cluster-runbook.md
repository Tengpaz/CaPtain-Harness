# RobotAgentBench on a cluster whose jobs are containers: from zero to experiments

A Chinese translation is [robotagentbench-cluster-runbook.zh-CN.md](robotagentbench-cluster-runbook.zh-CN.md); this file is the one edits go to first.

Everything below is one script, [`scripts/rab_cluster.sh`](../scripts/rab_cluster.sh): it holds the settings of the installation and every step as `rab <step>`. Take the sections in order. The steps follow the H cluster's guide (*H集群使用指引*) and the benchmark's own deployment and were tested on a CPU (`RAB_DRY_RUN=1 rab <step>` prints what a step would run); none has run on the cluster yet, and section 3 is where a node says what it lacks. The backend itself is described in [docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx). Below, `<storage>` is the name of your storage volume.

## 0. On the platform, before any shell

The platform is `https://h.pjlab.org.cn`. Three things there; the first two give section 1 its three values:

- **A storage volume and a GPU quota group.** The volume's name is under 文件系统, or is what `ls /mnt/shared-storage-user/` shows on the development machine; the quota group's name under 管理台 → 配额组管理. The volume needs about 75 GB beside the episodes (the models 48 GB, the benchmark's assets and saved instances 20 GB), and its default quota is 100 GB: apply for more before a task list (the form in the guide, *H集群环境介绍*).
- **Two image repositories**, `captain-rab` and `captain-rab-sam3`, created under 存储 → 镜像仓库 in lower case. The third value is the path the page shows for one of them without its last `/captain-rab…`. How a custom image is made and uploaded is the guide's *011 镜像仓库问题*, 如何制作上传自定义镜像.
- **An Access Key**, under 密钥管理 → Access Key 管理: `rab login` takes it as the user and its Secret Key as the password.

The laboratory's rules, which the steps keep to: `rjob` for runs, `rlaunch` for debugging under four hours and released afterwards; 400 W or more on an H200, measured with `rab power`; every GPU released when the task is done (`rab stop all`). On an A100 nobody sets `CUDA_VISIBLE_DEVICES`: nothing here does (the benchmark's own GPU lease sets it, in its own process, to the UUID of the card it found idle). And two licenses to accept: NVIDIA's Omniverse license (the EULA line of `env.sh`) and Meta's SAM License, under which the SAM 3 weights come from ModelScope. No account or token is needed for a model.

## 1. The development machine, once

Create it in the CPU quota group with the volume mounted (the guide, *010 workspace开发机*; it notes that with administrator rights a development machine cannot mount GPFS); it has `rlaunch`, `rjob` and Docker, and needs a Python 3.11 or newer (another one is named as `CAPTAIN_DEV_PYTHON` in `env.sh`).

No step needs `sudo` (the guide does not say whether the machine's user has it), and nothing is done as root: what is made as root, the platform's VS Code cannot open, as the guide says. Two things are the machine's Docker's own, and `rab images` says both: whether its daemon can leave the machine, which it must to pull the benchmark's three base images from Docker Hub (a setting of the machine, made once by whoever administers it, with `sudo`: the guide, *011 镜像仓库问题*, 如何在开发机上配置 Docker Daemon 使用 http/https 代理; the images can also be built in a job without Docker, the guide's 如何保存rlaunch的环境为镜像, 方式2, for which `rab` has no step yet), and how much room it has (the three images want about 80 GB; the data disk's size is set when the machine is created). Where Docker answers only to root, `rab login` says so: put `CAPTAIN_DOCKER_SUDO=1` in `env.sh`, and the `docker` command alone runs as sudo.

```bash
source <(curl -sSL http://deploy.i.h.pjlab.org.cn/infra/scripts/setup_proxy.sh)      # outbound network, for this shell
git clone https://github.com/Tengpaz/CaPtain-Harness.git /mnt/shared-storage-user/<storage>/CaPtain-Harness
git -C /mnt/shared-storage-user/<storage>/CaPtain-Harness checkout feat/robotagentbench-adapter
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh    # creates ../env.sh
```

Fill the three values marked `yours` in `/mnt/shared-storage-user/<storage>/env.sh` (section 0 says where each is) and uncomment its `OMNI_KIT_ACCEPT_EULA` line. From here on, in every shell, on the development machine or in a job:

```bash
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh
```

To have `rab` in every new shell of the development machine: `echo 'source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh' >> ~/.bashrc`.

```bash
rab settings          # the layout the settings give
rab login             # the user is the Access Key, the password its Secret Key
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
rab logs captain-rab-services      # until it prints the node it runs on and "the policy server answers" (`rab logs` alone: the last job submitted)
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
- **The layout**, all under `/mnt/shared-storage-user/<storage>/`: `env.sh`; `CaPtain-Harness/`; `RobotAgentBench/` (the benchmark's checkout); `rab/` (its assets, runtime and saved instances, the launch files, the backend config, the task lists, the names of the jobs submitted); `models/`; `runs/` (`episodes/`, `smoke/`, `node-check/`, `power/`, the services' logs); `tools/` (the Hugging Face and ModelScope CLIs; with `CAPTAIN_DOCKER_SUDO=1`, the `docker` that is sudo's).
