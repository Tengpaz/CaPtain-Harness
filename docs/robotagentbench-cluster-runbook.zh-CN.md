# RobotAgentBench 在"作业即容器"的集群上：从零到实验

本文是 [robotagentbench-cluster-runbook.md](robotagentbench-cluster-runbook.md) 的中文翻译。英文版是源文件，改动先落在那里。

下面的一切都在一个脚本里：[`scripts/rab_cluster.sh`](../scripts/rab_cluster.sh)。它保存这次安装的设置，并把每一步都做成 `rab <步骤>`。按小节顺序做即可。这些步骤依照集群的指引和 benchmark 自己的部署方式写成，在 CPU 上测过（`RAB_DRY_RUN=1 rab <步骤>` 只打印这一步会执行的命令）；还没有一步在集群上跑过，第 3 节就是节点自己说出缺什么的地方。后端本身的说明见 [docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx)。

## 0. 需要准备的东西

- 一个 GPU 配额组、一个 GPFS 存储卷、镜像仓库里的一个项目路径，以及用于 `docker login` 的 Access Key。
- 存储卷上的空间：除了 episode 之外约 75 GB（模型 48 GB，benchmark 的资产和保存的实例 20 GB）。默认配额是 100 GB：跑任务表之前先申请扩容。
- 开发机上要有 `rlaunch`、`rjob`、Docker 和 3.11 或更新的 Python。第一次构建之前，先让 Docker 的数据放在数据盘上：每个镜像都有几十 GB。
- 存储卷在开发机和每个作业里挂载到同一个路径（`/mnt/shared-storage-user/<storage>`），两边用同一个用户：benchmark 记录的是绝对路径，要求它们是规范路径（不能经过符号链接），还会核对文件是谁创建的。
- 你自己对两份许可协议的接受：NVIDIA Omniverse 许可协议（`env.sh` 里那一行 EULA）和 Meta 的 SAM License（SAM 3 的权重受它约束，从 ModelScope 获取）。不需要任何账号或 token。
- 实验室的规范，这些步骤都遵守：正式跑用 `rjob`，`rlaunch` 只用于四小时以内的调试、用完即释放；H200 上功率不低于 400 W，用 `rab power` 测；任务做完把每张 GPU 都释放掉。A100 上任何人都不得设置 `CUDA_VISIBLE_DEVICES`：这里没有任何地方设置它（benchmark 自己的 GPU 租约会在它自己的进程里，把它设成那张被确认空闲的卡的 UUID）。

## 1. 开发机，做一次

```bash
source <(curl -sSL <代理设置脚本的地址，按集群指引>)      # 访问外网
git clone <本仓库> /mnt/shared-storage-user/<storage>/CaPtain-Harness
git -C /mnt/shared-storage-user/<storage>/CaPtain-Harness checkout <带有这项工作的分支>
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh    # 会创建 ../env.sh，里面是占位符
```

填写 `/mnt/shared-storage-user/<storage>/env.sh` 里的五个值（每个值的含义就写在旁边），并去掉它那行 `OMNI_KIT_ACCEPT_EULA` 前面的注释。从这里开始，每个 shell 里都要执行这一句，开发机和作业里都一样：

```bash
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh
```

```bash
rab settings          # 这些设置推导出的目录布局
rab login             # 镜像仓库：用户名和 Access Key
rab setup             # benchmark 的代码仓库、venv、资产、runtime，以及它发布的保存实例
rab models            # CaPtain-4B、SAM3、Molmo2-8B：约 48 GB；SAM3 来自 ModelScope，其余来自 Hugging Face Hub
rab images            # benchmark 自己的镜像，然后是本 harness 的两个镜像并推送；第一次很慢
rab restore 1         # 每个任务的第 1 个 episode，由 benchmark 自己的 restore 完成（每个是一个 CPU 容器）
```

`rab restore 1` 最后一行会统计实例的数量、点名被排除的实例；它还会写出 `rab/tasks-e1.jsonl`（每个 episode 一行，带着它的 launch 文件）和 `rab/first.json`（第 3 节最先试的那个 episode）。

## 2. services 作业，每个镜像版本做一次

策略模型、SAM3 和 Molmo2-8B 放在单独的一张 GPU 上，用 `captain-rab-sam3` 镜像。episode 永远不和它们共用一张卡：episode 开始时，如果这张卡正在被使用，benchmark 会拒绝它。

```bash
rab submit-services
rab logs captain-rab-services      # 直到它打印出自己所在的节点，以及 "the policy server answers"
```

把这个节点名写进 `env.sh`（`CAPTAIN_SERVICE_HOST`），然后在所有已经打开的 shell 里重新 source 一次脚本。

## 3. 作业里，每个镜像版本做一次

```bash
rab shell          # 一个单 GPU 的调试作业，它的 shell 里已经有 `rab`
rab check          # GPU、Vulkan、agent 的沙箱、各个解释器、Isaac Sim 渲染、功率
```

每一项检查都以 PASS 结束（WARN 的细节在 `runs/node-check/report.json`；FAIL 会指出节点缺什么）。接着是第一个场景、手和手腕：

```bash
rab config                         # 后端配置，来自 configs/benchmarks/robotagentbench_g1_capx_job.json
rab smoke                          # 场景的画面和手的读数：runs/smoke/report.json
rab config --from-smoke            # 把手的三个数字写进配置
rab calibrate                      # 每个 episode 都会加载的腕力标定
rab power -- rab episode /mnt/shared-storage-user/<storage>/rab/first.json     # 端到端跑一个 episode，并记录功率
rab summarize
exit                               # 释放 GPU
```

跑 episode 之前先看 `runs/smoke/report.json`：画面里是房间，`hold` 里关节不动，`arm` 里 TCP 到了被要求去的位置。episode 的对话记录和结果在 `runs/episodes/<episode>/` 下面。

## 4. episode

```bash
rab submit-episodes 1 8            # 每个任务的第 1 个 episode，分成 8 个作业、每个一张 GPU；已完成的 episode 会跳过
rab logs captain-rab-e1-0-<时间戳>
rab summarize                      # 加 --json <文件> 可以把报告存下来
```

## 5. 之后

- **更新代码**：`rab pull`（它自己会 source 代理；新版本的步骤立刻就在当前 shell 里，作业则在下次启动时用上）。
- **更新镜像**：在 `env.sh` 里换一个新的 `CAPTAIN_IMAGE_TAG`，然后 `rab login`、`rab images`，再把第 2、3 节做一遍。
- **更多 episode**：`rab restore 5`，然后 `rab submit-episodes 5 16`。
- **停掉一个作业**：`rab stop <作业名>`；`rjob list` 会列出它们。
- **在作业里、benchmark 的路径就位之后运行命令**：`rab native -- <命令>` 会先在作业里做好 benchmark 启动器所映射的路径，再在那里运行命令，每个 episode 的场景服务器就是这样启动的；只加 `--print` 则只是列出这些路径。
- **目录布局**，全部在 `/mnt/shared-storage-user/<storage>/` 下：`env.sh`；`CaPtain-Harness/`；`RobotAgentBench/`（benchmark 的代码仓库）；`rab/`（它的资产、runtime 和保存的实例，launch 文件，后端配置，任务表）；`models/`；`runs/`（`episodes/`、`smoke/`、`node-check/`、`power/`、services 的日志）；`tools/`（Hugging Face 命令行）。
