# RobotAgentBench 在"作业即容器"的集群上：从零到实验

本文是 [robotagentbench-cluster-runbook.md](robotagentbench-cluster-runbook.md) 的中文翻译。英文版是源文件，改动先落在那里。

要做的事情的顺序，从一个空账号到一张任务表，面向这样的集群：作业是从镜像仓库拉取的镜像所启动的容器，而登录用的那台机器没有
GPU。命令取自其中一个这样的集群（H 集群：`rlaunch`、`rjob`、GPFS、带 Docker 的开发机），按它自己的使用指引给出。凡是对这类集群都成立的结论，都不借助这些命令来讲。

**当前进度。** 下面的内容没有一项在集群上跑过。安排时间之前先看这张表。

| 阶段 | 状态 |
|---|---|
| 1–3：开发机、benchmark 自己的安装、两个镜像 | 步骤取自集群和 benchmark 各自的指引；一项都没跑过 |
| 4：节点检查（`scripts/rab_job_check.py`） | 已写好，在 CPU 上用替代 GPU 工具的假程序测过；从未在作业里跑过 |
| 5：在作业里跑 benchmark 的一个 episode | **目前还做不到。** 缺什么见第 5 节，而第一个作业的结果决定该怎么补 |
| 6：作业里的服务、episode、任务表 | episode 的命令已经有了（[`eval/transfer/README.md`](../eval/transfer/README.md#robotagentbench-the-22-cap-x-capabilities)）；还没有作业脚本 |

后端本身、它的两种连接方式，以及每种连接下 agent 能拿到什么，见
[docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx)。

## 0. 需要准备的东西

- 一个用来提交作业的 GPU 配额组，以及开发机所在的 CPU 配额组；一个 GPFS 存储卷；镜像仓库里的一个项目路径；用于 `docker login`
  的 Access Key；登录开发机用的 SSH 公钥。
- 存储卷只用一个挂载点，开发机和每个作业里都一样。所有东西都放在它下面（两个代码仓库、benchmark 的资产和 runtime、模型、输出），因为作业看不到开发机的任何磁盘。
  benchmark 记录的是绝对路径，所以同一批文件一旦有了第二个路径，就会被拒绝。
- 存储卷上的空间。默认配额是 100 GB。benchmark 的下载约 7 GB，装好后差不多再占这么多，另外还有 runtime 的库和 260 MB
  的保存配置；模型约 50 GB（仅 `Molmo2-8B` 就约 35 GB）。要么申请扩容，要么看集群的公共模型目录里已经有哪些。
- 一个能访问 gated 仓库 `facebook/sam3` 的 `HF_TOKEN`，以及你自己对 NVIDIA Omniverse 许可协议的接受。

下文用到的名字，在每个 shell 里设一次：

```bash
WORK="/mnt/shared-storage-user/<storage>"      # 存储卷的默认挂载点，处处相同
GPU_GROUP="<gpu quota group>"                  # 在 管理 → 配额组管理 里查看
REGISTRY="<registry host>/<project>"           # 镜像存放的位置
IMAGE="$REGISTRY/captain-rab:<tag>"            # 作业用的镜像（第 3 节）
```

benchmark 那边的路径规矩：任何路径都不能经过符号链接访问，文件还会被核对是不是当前用户创建的。所有东西都用作业运行时的那个用户来创建，否则会遇到
`Canonical ... required` 和 `Owned ... required`。

## 1. 开发机

在 CPU 配额组里创建，把存储卷挂在它的默认路径上，通过 SSH 登进去。外网（huggingface.co、pypi.org、github.com、Isaac Sim 的 wheel）走集群的代理，每个
shell 里都要设：

```bash
source <(curl -sSL http://deploy.i.h.pjlab.org.cn/infra/scripts/setup_proxy.sh)
docker info > /dev/null && nvidia-smi; echo "nvidia-smi exit $?     # 有 Docker、没有 GPU：符合预期"
docker info | grep "Docker Root Dir"; df -h / /mnt     # 再对那个目录执行 df -h
```

两个镜像各有几十 GB，但共享底层。如果 Docker 把它们放在约 100 GiB 的系统盘上，要在第一次构建之前就让它们放到数据盘上（Docker 的 `data-root`），别等它把盘占满。

benchmark 自己的工具需要 Python 3.11 或更新的版本：先看 `python3 --version`，机器自带的版本更低就用 conda 或 uv。

## 2. benchmark：按它自己的指引安装

这些全是在开发机上做的 CPU 工作：它的代码、资产（7 GB）、runtime，以及那份保存初始配置的 release，harness 的 episode 就是它的实例。命令取自它的共享设置流程（benchmark
的 `docs/MODEL_QUICKSTART.md`）；目标目录放在它的代码仓库旁边而不是里面，这样仓库保持 clone 下来的原样，这也是本 harness 对第三方代码的规矩。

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

下面是 harness 对这些目录的叫法，开发机和每个作业里都一样。把它们放在存储卷上的一个文件里，哪里需要就在哪里 source，作业里也一样：

```bash
cat > $WORK/captain/env.sh <<'SH'
export WORK="/mnt/shared-storage-user/<storage>"
export RAB_ROOT=$WORK/captain/RobotAgentBench RAB_HOME=$WORK/captain/rab RAB_PY=$RAB_ROOT/.venv/bin/python
export ROBOTAGENTBENCH_ROOT=$RAB_ROOT ROBOTAGENTBENCH_RUNTIME=$RAB_HOME/Runtime \
       ROBOTAGENTBENCH_LOCK_ROOT=$RAB_HOME/locks ROBOTAGENTBENCH_LAUNCH_DIR=$RAB_HOME/launches
SH
source $WORK/captain/env.sh
```

这份 release 每个任务有 30 个保存的初始配置。每一个都由 benchmark 自己的 restore 恢复成一个 `selection.json`；restore 是一个纯 CPU 的容器，在开发机上以能用
Docker 的用户运行，一次处理整张任务表：

```bash
git clone -b feat/robotagentbench-adapter <your fork>/CaPtain-Harness.git $WORK/captain/CaPtain-Harness
cd $WORK/captain/CaPtain-Harness
python3 -I eval/transfer/robotagentbench/gen_tasks.py --release $RAB_HOME/SavedConfigurations/release.json > $RAB_HOME/release.jsonl
"$RAB_PY" scripts/rab_scene_launch.py restore --runtime "$ROBOTAGENTBENCH_RUNTIME" --release $RAB_HOME/SavedConfigurations/release.json \
    --tasks $RAB_HOME/release.jsonl --output-root "$ROBOTAGENTBENCH_LAUNCH_DIR"     # 在第 3 节之后做：它会启动容器
```

这张表每个任务的每个 episode 一行；`head -1 $RAB_HOME/release.jsonl > $RAB_HOME/first.json` 就是第一个要试的 episode。

## 3. 两个镜像

先构建 benchmark 自己的，在它的代码仓库里：Isaac Sim 和它的 Python 都在这个镜像里。然后是 harness 的，它是在那个镜像上加了 harness 的解释器和
bubblewrap（[scripts/rab_job_image.sh](../scripts/rab_job_image.sh)）：

```bash
cd $RAB_ROOT && docker build --platform linux/amd64 -f docker/Dockerfile -t robotagentbench:native .
docker image inspect --format '{{.Id}}' robotagentbench:native          # 留着它：episode 是封存在这个 ID 上的
"$RAB_PY" -m robotagentbench.namespace --runtime $RAB_HOME/Runtime --image robotagentbench:native --plan   # 一个纯 CPU 的容器
cd $WORK/captain/CaPtain-Harness
scripts/rab_job_image.sh --dry-run                                         # 只看命令，不做别的
docker login "$REGISTRY"                                                   # 用户名填 Access Key
scripts/rab_job_image.sh --tag $IMAGE --push
scripts/rab_job_image.sh --target services --tag $REGISTRY/captain-rab-services:<tag> --push     # 第 6 节用
```

构建需要运行它的那个 shell 里设好代理：脚本会把它传给 Docker。第一次构建要下载 Isaac Sim 的 wheel，要很久；下面用到的 `--max-wait-duration` 是给之后拉取这个镜像的作业准备的。

## 4. 第一个作业：节点检查

一个单 GPU 的调试作业，存储卷挂在它在开发机上的那个位置：

```bash
cd $WORK/captain/CaPtain-Harness
rlaunch --charged-group=$GPU_GROUP --private-machine=group --gpu=1 --cpu=8 --memory=64000 \
  --image=$IMAGE --image-pull-policy=IfNotPresent --max-wait-duration=30m \
  --mount=gpfs://gpfs1/<storage>:$WORK --enable-sshd -e OMNI_KIT_ACCEPT_EULA=YES -- bash
```

在 worker 里先 `source $WORK/captain/env.sh`，然后：

```bash
/opt/captain/transfer/bin/python scripts/rab_job_check.py --out $WORK/captain/runs/node-check --with-driver-check
/opt/captain/transfer/bin/python scripts/rab_job_check.py power --out $WORK/captain/runs/power &      # 在跑别的东西时挂着
```

| 它的输出行 | 决定什么 |
|---|---|
| `identity` | 有没有 `CAP_SYS_ADMIN held`：作业能不能做 bind mount，第 5 节要用到 |
| `gpu`、`cuda` | 显卡可见且能计算；给 episode 用的 `nvidia-smi` 编号（`SIM_GPU`）；卡上有没有别的作业的进程（episode 启动时，benchmark 会拒绝一张不空闲的卡） |
| `vulkan`、`render` | Isaac Sim 能不能在作业里渲染：第一次 `render` 要编译着色器，要几分钟，这一行还带着它消耗的功率 |
| `bwrap`、`student` | agent 的沙箱在作业里能不能用，以及里面的 agent 解释器。`bwrap` 失败时，加 `--no-sandbox` 再跑一次，把其余的检查拿到 |
| `harness`、`benchmark`、`driver` | 各个解释器和 benchmark 的 Isaac Sim profile 与镜像的预期一致；真正的 driver 能在两种连接下启动 |

把 `report.json` 和终端输出留好：下一节就靠它们来决定。做完就 `exit` 离开 worker；调试作业是以小时计的，不是以天。

## 5. 是什么卡住了第一个 episode

benchmark 自己的部署方式是 Docker。它的启动器把每个 episode 都作为容器启动，并用 bind mount 把本地安装的资源映射到它的任务认识的路径上：`/job`、位于作者绝对路径下的源码树（`/home/lingjun/robot_agent_arena/...`、`/workspace/lukun/...`）、位于作者路径下的资产库、legacy
数据目录。它冻结的任务模块把这些路径原样写在代码里（这里读到的版本里有 65 个文件），而且"不会在宿主机上创建 legacy 目录"：这些路径只存在于容器里面。

这个集群的作业本身就是一个容器，里面没有 Docker。Isaac Sim 可以在里面原生运行（能不能渲染由第 4 节说明），但目前没有任何东西把这些路径提供给
episode。所以，按这个顺序：

1. **作业里的逻辑路径。** benchmark 能打印出它的启动器将要做的映射，不启动任何东西；`--plan` 既不需要 Docker 也不需要 GPU，所以在第 4 节的 worker
   里就能跑：

   ```bash
   /usr/local/bin/python3.11 -B -m robotagentbench.namespace --runtime $ROBOTAGENTBENCH_RUNTIME --image robotagentbench:native \
       --plan --print-command
   ```

   它打印出容器命令，每个映射对应一个 `--mount type=bind,src=<存储卷上的路径>,dst=<逻辑路径>[,readonly]`。harness 还没有在作业里重建这份映射的工具。bind
   mount 是忠实的做法，需要 `CAP_SYS_ADMIN`；符号链接是退路，而这份映射在有些地方是嵌套的，符号链接在那里行不通。
2. **直接启动的 scene server 用的 launch 文件。** release 任务表用 `selection.json` 指代每个 episode，那是给容器启动器读的。直接启动时，scene server
   要的是这份 selection 所指名的 launch 文件。任务表生成脚本还没有生成这种表的选项。
3. **作业脚本**：服务作业一个，episode 作业一个。`eval/transfer/run_jobs.py` 让它所有并行的 episode 共用一块 GPU，也没有分片选项；一张任务表要手工拆成每个作业一个文件。
4. **只有第一次运行才会知道的**：Isaac Sim 从镜像自带的目录启动，没有 benchmark 在容器里为每次运行准备的那份私有副本（直接启动的 scene server
   不用它）；作业以哪个用户运行，相对于开发机上创建这些文件的用户；一个 episode 的功率相对于实验室的最低要求。

在第 1、2 项存在之前，harness 的 smoke run、标定和每一个 episode 都会在 Isaac Sim 启动之前停下。

## 6. 在那之后：服务、一个 episode、任务表

整体布局，第 5 节的 1–3 项就是朝着它去补的：

- **模型**，在开发机上下载一次（代理；`HF_TOKEN` 放在环境变量里，绝不写进文件；这些脚本用的是 Hugging Face CLI）：
  `CAPTAIN_MODELS_DIR=$WORK/captain/models scripts/download_models.sh policy sam3 molmo2 moge`。先看看集群的公共模型目录里是不是已经有了。
- **一个服务作业**，独占一块 GPU，用 `services` 镜像：policy、SAM3、Molmo2-8B，以及第二种连接要用的 depth，绑定在 `0.0.0.0`
  的各自端口上（8600、8114、8122、8130；集群保留了 0–1000 和 30000–32768），用 `VLLM_BIN=/opt/captain/services/bin/vllm` 和
  `TOOLS_PYTHON=/opt/captain/capx/.venv/bin/python`。benchmark 只在显卡上什么都没跑的时候才接受它，所以这块 GPU 永远不拿去跑 episode。每个 episode
  作业都通过那个作业所在节点的名字访问服务：`POLICY_URL=http://<node>:8600/v1`、`SAM3_URL=http://<node>:8114`、`MOLMO_URL=http://<node>:8122/v1`、`CAPTAIN_DEPTH_URL=http://<node>:8130`。
- **harness 的第一个 episode**，按 [GPU 机器上的第一次运行](harness.md#robotagentbench-the-full-stack-robotagentbench_capx)
  的顺序：后端配置（`RAB_CONFIG`）、smoke run（`scripts/rab_scene_smoke.py`）、手的三个数、腕力标定，然后在一个用 `base` 镜像的作业里跑
  `eval/transfer/run_episode.sh robotagentbench <task.json> <out>`，带上 `CAPTAIN_TRANSFER_PYTHON=/opt/captain/transfer/bin/python`、`STUDENT_PYTHON=/opt/captain/student/bin/python`、节点检查给出的编号作为
  `SIM_GPU`（runner 会把它传给 benchmark），以及上面那些 URL。一个 episode 就是一个单 GPU 的 `rjob`；在功率量出来之前，每个作业只占一块 GPU。
- **任务表**：把 `$RAB_HOME/release.jsonl` 拆成每个作业一个文件，所有作业用存储卷上同一个 `--out`
  （`eval/transfer/run_jobs.py robotagentbench <file> --out <dir>`；它会跳过已经跑完的 episode），最后跑一次 `eval/transfer/summarize.py robotagentbench <dir>`。另一张表
  `standalone_23.jsonl` 的每个任务都需要一份 launch，要由操作者用 benchmark 自己的工具准备，而它公开的示例只会准备 `prepare_coffee`；每个任务都有实例的是
  release。先量一个 episode 的功率（节点检查的 `power` 模式，围着它跑）：实验室要求 H200 上达到 400 W，而 benchmark 的规则是一张卡一个
  episode，因为卡上有东西在跑它就拒绝。一个 episode 够不够 400 W 要实测；如果不够，要么用 benchmark 的 `allow_shared_gpu`（harness
  没有把它开放出来），要么在这张卡上跑别的东西。
