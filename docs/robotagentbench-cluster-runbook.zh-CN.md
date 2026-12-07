# RobotAgentBench 在"作业即容器"的集群上：从零到实验

本文是 [robotagentbench-cluster-runbook.md](robotagentbench-cluster-runbook.md) 的中文翻译。英文版是源文件，改动先落在那里。

下面的一切都在一个脚本里：[`scripts/rab_cluster.sh`](../scripts/rab_cluster.sh)。它保存这次安装的设置，并把每一步都做成 `rab <步骤>`。按小节顺序做即可。这些步骤依照 H 集群的指引（《H集群使用指引》）和 benchmark 自己的部署方式写成，在 CPU 上测过（`RAB_DRY_RUN=1 rab <步骤>` 只打印这一步会执行的命令）；还没有一步在集群上跑过，第 3 节就是节点自己说出缺什么的地方。后端本身的说明见 [docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx)。下文用 `<storage>` 代表你的存储卷名。

## 0. 先在平台上准备（进 shell 之前）

平台地址是 `https://h.pjlab.org.cn`。要在上面办三件事，前两件就是第 1 节要填的三个值：

- **一个存储卷和一个 GPU 配额组。** 存储卷的名字在平台的「文件系统」页面里能看到，也就是在开发机上执行 `ls /mnt/shared-storage-user/` 看到的目录名；配额组的名字在「管理台 → 配额组管理」里。存储卷上除了 episode 之外还需要约 75 GB（模型 48 GB，benchmark 的资产和保存的实例 20 GB），而默认配额是 100 GB：跑任务表之前先申请扩容（指引《H集群环境介绍》里的申请表）。
- **两个镜像仓库**：`captain-rab` 和 `captain-rab-sam3`，在「存储 → 镜像仓库」里创建，名字只能用小写。第三个值就是页面上为其中一个显示的路径、去掉最后的 `/captain-rab…`。自定义镜像怎么做、怎么传，见指引「011 镜像仓库问题」的《如何制作上传自定义镜像》。
- **一个 Access Key**：右上角「密钥管理 → Access Key 管理」里创建。`rab login` 时用户名填 Access Key，密码填它的 Secret Key。

实验室的规范，这些步骤都遵守：正式跑用 `rjob`，`rlaunch` 只用于四小时以内的调试、用完即释放；H200 上功率不低于 400 W，用 `rab power` 测；任务做完把每张 GPU 都释放掉（`rab stop all`）。A100 上任何人都不得设置 `CUDA_VISIBLE_DEVICES`：这里没有任何地方设置它（benchmark 自己的 GPU 租约会在它自己的进程里，把它设成那张被确认空闲的卡的 UUID）。另外要接受两份许可协议：NVIDIA Omniverse 许可协议（`env.sh` 里那一行 EULA）和 Meta 的 SAM License（SAM 3 的权重受它约束，从 ModelScope 获取）。模型方面不需要任何账号或 token。

## 1. 开发机，做一次

开发机建在 CPU 配额组里，并挂载存储卷（指引「010 workspace开发机」；指引注明“管理员权限不允许挂载 GPFS”）；上面有 `rlaunch`、`rjob` 和 Docker，还需要 3.11 或更新的 Python（机器上的版本更旧的话，在 `env.sh` 里用 `CAPTAIN_DEV_PYTHON` 指定另一个）。

没有任何一步需要 `sudo`（指引没有说这台机器的用户有没有它），也没有任何东西以 root 的身份做：指引说过，root 建的东西平台网页版 VS Code 打不开。只有两件事取决于这台机器的 Docker，`rab images` 都会说出来：一是它的 daemon 能不能出这台机器，拉取 benchmark 的三个基础镜像需要它（这是机器级的一次性设置，由管理这台机器的人用 `sudo` 做：指引「011 镜像仓库问题」的《如何在开发机上配置 Docker Daemon 使用 http/https 代理》；指引《如何保存rlaunch的环境为镜像》的方式 2 还给出了不用 Docker、在作业里构建的办法，`rab` 目前没有对应的步骤）；二是它还剩多少空间（三个镜像约 80 GB；数据盘的大小在建开发机时定）。如果 Docker 只响应 root，`rab login` 会说出来：在 `env.sh` 里写上 `CAPTAIN_DOCKER_SUDO=1`，这样只有 `docker` 这一个命令以 sudo 运行。

```bash
source <(curl -sSL http://deploy.i.h.pjlab.org.cn/infra/scripts/setup_proxy.sh)      # 访问外网，仅对当前 shell 生效
git clone https://github.com/Tengpaz/CaPtain-Harness.git /mnt/shared-storage-user/<storage>/CaPtain-Harness
git -C /mnt/shared-storage-user/<storage>/CaPtain-Harness checkout feat/robotagentbench-adapter
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh    # 会创建 ../env.sh
```

填写 `/mnt/shared-storage-user/<storage>/env.sh` 里三个标着 `yours` 的值（各在哪儿找见第 0 节），并去掉它那行 `OMNI_KIT_ACCEPT_EULA` 前面的注释。从这里开始，每个 shell 里都要执行这一句，开发机和作业里都一样：

```bash
source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh
```

想让开发机每个新 shell 自带 `rab`：`echo 'source /mnt/shared-storage-user/<storage>/CaPtain-Harness/scripts/rab_cluster.sh' >> ~/.bashrc`。

```bash
rab settings          # 这些设置推导出的目录布局
rab login             # 用户名是 Access Key，密码是它的 Secret Key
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
rab logs captain-rab-services      # 直到它打印出自己所在的节点，以及 "the policy server answers"（只写 `rab logs` 则是最近提交的作业）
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
rab power -- rab episode           # 在第一个任务上端到端跑一个 episode，并记录功率
rab summarize
exit                               # 释放 GPU
```

跑 episode 之前先看 `runs/smoke/report.json`：画面里是房间，`hold` 里关节不动，`arm` 里 TCP 到了被要求去的位置。episode 的对话记录和结果在 `runs/episodes/<episode>/` 下面。

## 4. episode

```bash
rab submit-episodes 1 8            # 每个任务的第 1 个 episode，分成 8 个作业、每个一张 GPU；它会打印每个作业的名字；已完成的 episode 会跳过
rab logs <作业名>                   # 或者只写 `rab logs`，看最近提交的那个
rab summarize                      # 加 --json <文件> 可以把报告存下来
```

## 5. 之后

- **更新代码**：`rab pull`（它自己会 source 代理；新版本的步骤立刻就在当前 shell 里，作业则在下次启动时用上）。
- **更新镜像**：在 `env.sh` 里换一个新的 `CAPTAIN_IMAGE_TAG`，然后 `rab login`、`rab images`，再把第 2、3 节做一遍。
- **更多 episode**：`rab restore 5`，然后 `rab submit-episodes 5 16`。
- **停作业**：`rab stop <作业名>`，或者 `rab stop all` 停掉从这里提交过的所有作业。
- **在作业里、benchmark 的路径就位之后运行命令**：`rab native -- <命令>` 会先在作业里做好 benchmark 启动器所映射的路径，再在那里运行命令，每个 episode 的场景服务器就是这样启动的；只加 `--print` 则只是列出这些路径。
- **目录布局**，全部在 `/mnt/shared-storage-user/<storage>/` 下：`env.sh`；`CaPtain-Harness/`；`RobotAgentBench/`（benchmark 的代码仓库）；`rab/`（它的资产、runtime 和保存的实例，launch 文件，后端配置，任务表，提交过的作业名）；`models/`；`runs/`（`episodes/`、`smoke/`、`node-check/`、`power/`、services 的日志）；`tools/`（Hugging Face 和 ModelScope 的命令行；设了 `CAPTAIN_DOCKER_SUDO=1` 时，还有一个走 sudo 的 `docker`）。
