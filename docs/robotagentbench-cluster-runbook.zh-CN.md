# RobotAgentBench 在"作业即容器"的集群上：从零到实验

本文是 [robotagentbench-cluster-runbook.md](robotagentbench-cluster-runbook.md) 的中文翻译。英文版是源文件，改动先落在那里。

下面的一切都在一个脚本里：[`scripts/rab_cluster.sh`](../scripts/rab_cluster.sh)。它保存这次安装的设置，并把每一步都做成 `rab <步骤>`。按小节顺序做即可。这些步骤依照 H 集群的指引（《H集群使用指引》）和 benchmark 自己的部署方式写成。第 1 节已经在这个集群的开发机上跑过（2026 年 12 月：第 1 个 episode 的 37 个保存实例全部恢复，其中 6 个 long 任务和 `wipe_table` 是在设好下文的 BLAS 核之后才恢复的；两个作业镜像也已建成，19.9 GB 和 38.8 GB），还没有作业跑过，第 3 节就是节点自己说出缺什么的地方。`RAB_DRY_RUN=1 rab <步骤>` 只打印这一步会执行的命令。这次安装的所有东西都在 `<storage>/captain` 下面。后端本身的说明见 [docs/harness.md](harness.md#robotagentbench-the-full-stack-robotagentbench_capx)。下文用 `<storage>` 代表你的存储卷名。

## 0. 先在平台上准备（进 shell 之前）

平台地址是 `https://h.pjlab.org.cn`。要在上面办三件事，前两件就是第 1 节要填的三个值：

- **一个存储卷和一个 GPU 配额组。** 存储卷的名字在平台的「文件系统」页面里能看到，也就是在开发机上执行 `ls /mnt/shared-storage-user/` 看到的目录名；配额组的名字在「管理台 → 配额组管理」里。这套安装除了 episode 之外需要约 66 GB（模型 45 GB，benchmark 的资产、保存的实例和恢复出的实例 17 GB，代码仓库 4 GB；写代码的模型是 API 时少 9 GB，见第 2 节），而存储卷的默认配额是 100 GB：如果存储卷上还放着你的别的东西，这就不够，所以要在 `rab models` 之前先申请扩容（第一次实跑的那块存储卷上，旁边另一个项目占了 43 GB 且还在涨：Molmo2-8B 下完时只剩 5 GB，暂放到别处的 SAM 3 就挪不回来了），跑任务表之前无论如何也要申请（指引《H集群环境介绍》里的申请表）。
- **两个镜像仓库**：`captain-rab` 和 `captain-rab-sam3`，在「存储 → 镜像仓库 → 自定义 → 新建镜像仓库」里创建，名字只能用小写，所在的组选你当组管理员的那个配额组——选自己的组，不选共享的 GPU 池：平台手册《镜像仓库》规定，组管理员能往组的 namespace 下 push，组内成员和被授权的人能 pull，没有提到作业记在哪个配额组，所以仓库的权限始终在你手里、出了问题你自己就能改。第三个值就是这个 namespace，也就是页面上为其中一个显示的路径、去掉最后的 `/captain-rab…`。自定义镜像怎么做、怎么传，见指引「011 镜像仓库问题」的《如何制作上传自定义镜像》。
- **一个 Access Key**：右上角「密钥管理 → Access Key 管理」里创建，权限范围按手册的要求选「镜像操作」。`rab login` 时用户名填 Access Key，密码填它的 Secret Key。

实验室的规范，这些步骤都遵守：正式跑用 `rjob`，`rlaunch` 只用于四小时以内的调试、用完即释放；H200 上功率不低于 400 W，用 `rab power` 测；任务做完把每张 GPU 都释放掉（`rab stop all`）。A100 上任何人都不得设置 `CUDA_VISIBLE_DEVICES`：这里没有任何地方设置它（benchmark 自己的 GPU 租约会在它自己的进程里，把它设成那张被确认空闲的卡的 UUID）。另外要接受两份许可协议：NVIDIA Omniverse 许可协议（`env.sh` 里那一行 EULA）和 Meta 的 SAM License（SAM 3 的权重受它约束，从 ModelScope 获取）。模型方面不需要任何账号或 token。实验室的公共对象存储桶里也有同一份 SAM 3：`ailab-public-shared` 下的 `share_model/models--facebook--sam3/`（按实验室 rclone 教程的远端、经桶的 S3 端点匿名读取；其中的 `sam3.pt` 和 `config.json` 与 ModelScope 的按 sha256 一致，2026-12-09 核对过），所以 ModelScope 慢的时候：用 `rclone copy` 把它们拷进 `$CAPTAIN_MODELS_DIR/sam3`，按 `scripts/models/download_sam3.sh` 里写的 sha256 核对，再在那里建一个 `.captain_download_complete`，`rab models` 就认得 SAM 3 已经在了。

## 1. 开发机，做一次

开发机建在 CPU 配额组里，并挂载存储卷（指引「010 workspace开发机」；指引注明“管理员权限不允许挂载 GPFS”）；上面有 `rlaunch`、`rjob` 和 Docker，没有比 3.10 更新的 Python。这次安装的所有东西都放在存储卷上的一个目录里，也就是代码仓库的上一级（下文的 `<storage>/captain`）：代码、权重和文件。缓存和临时文件放到云盘 `/data`，不放到系统盘（`env.sh` 末尾那几行做的就是这件事）。

有两个步骤按其性质属于 root，其余都以你的用户运行。`rab devpython` 在 `env.sh` 旁边放一个 Python 3.11（uv 的独立构建），并把路径写进去。`dockerd` 给这台机器的 Docker 补上它缺的东西，只做一次，不缺就什么都不动：一是 daemon 出机器要用的代理，取自当前 shell（指引「011 镜像仓库问题」的《如何在开发机上配置 Docker Daemon 使用 http/https 代理》）；二是在 Docker Hub 对实验室共享地址的匿名拉取限额被用光时，往 `daemon.json` 里写一个镜像站（指引的示例；`CAPTAIN_DOCKER_MIRROR` 可以换成别的）。它只在没有容器在跑的时候重启 Docker。restore 也必须是 root：作业以 root 运行，而 benchmark 只认它自己的用户准备好的部署。如果 Docker 只响应 root，`rab login` 会说出来：在 `env.sh` 里写上 `CAPTAIN_DOCKER_SUDO=1`，这样只有 `docker` 这一个命令以 sudo 运行。

慢的是网络。这台机器经一个代理出外网（写这份文档时总共约 2.5 MB/s），Hub 还对实验室的共享地址限流，时不时回 429。所以 `rab setup` 自己去取 benchmark 的资产包，一次一条连接，停了就从断点重来（benchmark 自己的 fetch 之后只做校验）；`rab models` 在 Hub 的命令行校验之前，先用同样的办法取每个模型的大文件（那个命令行只在它的进程活着期间保留已下载的部分）；`rab images` 在构建 benchmark 镜像之前，先从 ECR 上的 Docker Hub 公共镜像站取基础镜像。本节第一遍要花几个小时（benchmark 镜像约一小时，本 harness 的两个镜像还要几小时：vLLM 的 CUDA 轮子包有好几 GB；restore 每个实例约两分钟）。最慢的是两个作业镜像：PyPI 经这个代理给 pip 的一条连接只有约 100 KB/s，所以附近有 PyPI 镜像站的话，构建时指明它：`PIP_INDEX_URL=https://mirror.sjtu.edu.cn/pypi/web/simple UV_INDEX_URL=$PIP_INDEX_URL rab images`（写这份文档时：那台机器的单条连接有 20 MB/s，构建里的 pip 有 4 MB/s；中科大和清华的镜像站对这个出口地址分别回 403 和空列表）。随后的推送在这里用了 100 分钟（压缩后共 28.5 GB：9.6 GB 和 19.0 GB），速度 1–6 MB/s，瓶颈在镜像仓库的存储；服务镜像会把 benchmark 的 9 GB 那一层再传一遍，因为这个仓库不支持把一层从一个仓库挂载到另一个仓库。哪一步因为网络失败，就再跑一次：每一步都从已有的地方接着做。

benchmark 里有一处精确到最后一位，而机器的 CPU 能改变它：它把支撑面的几何，以及一个任务的桌面变换，固定成用 numpy 的 SkylakeX BLAS 核（AVX-512）算出的值；在更新的 Xeon 上（遇到过 Sapphire Rapids）OpenBLAS 会选别的核，乘积在最后一位上不同，于是 benchmark 自己的 restore 拒绝了六个 long 任务和 `wipe_table`。因此作业镜像里设了 `OPENBLAS_CORETYPE=SkylakeX`，脚本只在 CPU 没有 AVX-512 时才换成 Haswell 的核（它们能复现支撑面，但复现不了 `wipe_table`），`rab restore` 用 episode 作业的镜像来跑 benchmark 的容器。

`rab/downloads/` 保存着安装资产所用的那 7 GB 压缩包；`rab/Assets` 一旦装好就不再需要它们，在它们被移走之前，存储卷的配额一直被它们占着。

```bash
source <(curl -sSL http://deploy.i.h.pjlab.org.cn/infra/scripts/setup_proxy.sh)      # 访问外网，仅对当前 shell 生效
git clone https://github.com/Tengpaz/CaPtain-Harness.git /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness
git -C /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness checkout feat/robotagentbench-adapter
source /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh    # 会创建 ../env.sh
```

填写 `/mnt/shared-storage-user/<storage>/captain/env.sh` 里三个标着 `yours` 的值（各在哪儿找见第 0 节），并去掉它那行 `OMNI_KIT_ACCEPT_EULA` 前面的注释。从这里开始，每个 shell 里都要执行这一句，开发机和作业里都一样：

```bash
source /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh
```

想让开发机每个新 shell 自带 `rab`：`echo 'source /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh' >> ~/.bashrc`。

```bash
rab settings          # 这些设置推导出的目录布局
rab devpython         # 在 env.sh 旁边放一个 Python 3.11；做完重新 source 一次脚本
sudo bash /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh dockerd    # 以 root 做，一次：这台机器的 Docker
rab login             # 用户名是 Access Key，密码是它的 Secret Key
rab setup             # benchmark 的代码仓库、venv、资产、runtime，以及它发布的保存实例
rab models            # SAM3、Molmo2-8B、CaPtain-4B：约 48 GB；SAM3 来自 ModelScope，其余来自 Hugging Face Hub（写代码的模型是 API 时没有 CaPtain-4B：见第 2 节）
rab images            # benchmark 自己的镜像，然后是本 harness 的两个镜像并推送；第一次很慢
sudo bash /mnt/shared-storage-user/<storage>/captain/CaPtain-Harness/scripts/rab_cluster.sh restore 1   # 以 root 做：每个任务的第 1 个 episode，由 benchmark 自己的 restore 完成（每个是一个 CPU 容器，用 episode 作业的镜像）
```

`rab restore 1` 最后一行会统计实例的数量、点名被排除的实例（有被排除的时这一步以失败结束，但已恢复的照样可用），它还会写出 `rab/tasks-e1.jsonl`（每个 episode 一行，带着它的 launch 文件）和 `rab/first.json`（第 3 节最先试的那个 episode）。被排除的实例会在下一次 `rab restore` 时再试一次；已经恢复的不会被碰。

## 2. services 作业，每个镜像版本做一次

策略模型、SAM3 和 Molmo2-8B 放在单独的一张 GPU 上，用 `captain-rab-sam3` 镜像。episode 永远不和它们共用一张卡：episode 开始时，如果这张卡正在被使用，benchmark 会拒绝它。

**写代码的模型。** 默认的策略是 CaPtain-4B，由这个作业里的 vLLM 提供服务。如果写代码的模型是别处的 OpenAI 兼容 API，在 `env.sh` 里写明：`CAPTAIN_POLICY_API=1`、`POLICY_URL`（API 的 `/v1` 地址）和 `POLICY_MODEL`。这样 CaPtain-4B 既不下载也不提供服务，这个作业只启动 SAM3 和 Molmo2-8B（Molmo2-8B 独占那张卡：不管由哪个模型写代码，22 个能力里有 4 个调用的就是这两个服务），每个 episode 都带着 `Authorization: Bearer $CAPTAIN_API_KEY` 去请求 API。密钥不写到任何地方，`env.sh` 也不例外：在提交作业的那个 shell 里 export `CAPTAIN_API_KEY`（`rab settings` 会说出它在不在），`rab shell` 和 `rab submit-episodes` 用 rjob 自己的 `-e` 把它只交给请求模型的那些作业，所以它会出现在这些作业的描述里。episode 作业访问 API 的方式与开发机访问外网的方式相同（作业里没有代理时它自己 source 代理；感知服务不走代理），并且在第一个 episode 之前等到 API 应答过一次。有三件事是 API 模型的而不是 CaPtain-4B 的，由 `eval/transfer/run_episode.sh` 按 `CAPTAIN_POLICY_API` 设置：工具返回的图片放进紧跟在 tool 消息之后的 user 消息里（试过的那个 API，GPT-6 Astra，会把 tool 消息里的图片悄悄丢掉：这样问它时它回答说没有附图，转而用 PIL 去读图片文件）；不发送 `chat_template_kwargs`；输出预算是 16384 个 token（`CAPTAIN_POLICY_OUTPUT_TOKENS`），因为它的推理 token 也算作输出。模型读到的一切都是 CaPtain-4B 的那些：提示词、工具、回执、上下文窗口。

```bash
rab submit-services
rab logs captain-rab-services      # 直到它打印出自己所在的节点，以及 "the policy server answers"（只写 `rab logs` 则是最近提交的作业）
```

把这个节点名写进 `env.sh`（`CAPTAIN_SERVICE_HOST`），然后在所有已经打开的 shell 里重新 source 一次脚本。

## 3. 作业里，每个镜像版本做一次

```bash
rab predict         # 配额和节点在不在：对单 GPU 作业做一次预测，不真的启动
rab shell          # 一个单 GPU 的调试作业，它的 shell 里已经有 `rab`
rab check          # GPU、Vulkan、agent 的沙箱、各个解释器、Isaac Sim 渲染、功率
```

作业找不到配额或节点时会在队列里等，等到有了才启动：`rab shell` 最多等 `CAPTAIN_PULL_WAIT`（30 分钟），超过后 rlaunch 就放弃。`rab predict` 事先告诉你有没有——第一次实跑的那个池子里，配额组的 60 张 GPU 有 68 张被占用，其中 11 张是排队中的任务预扣的——在 launcher 支持 `--predict-only` 的子选项时，还会按配额组的真实余量来算（扣掉排队中的任务已经占住的），并打印这些任务占住的合计。在公共 GPU 池的配额组里，CPU 和内存按 GPU 档位定，`CAPTAIN_JOB_CPU` 和内存设置不起作用（那里 1 张 GPU 对应 20 核和 220 GiB）。

等待期间，`rab shell` 不重复 launcher 的话：它的每一行只打印一次（只有数字不同的行算同一行），意思不在字面上的那一行，下面跟一行 `rab:` 说明它的意思（这些意思取自平台手册的《rlaunch：看懂报错信息》），另有一行原地重绘：作业等了多久、上限是多久、现在在哪里——排队中（配额组或资源池里没有空闲的 GPU）还是启动中（节点正在拉取镜像）——，每五秒按作业名向平台读一次。Ctrl-C 放弃这个作业；`rab shell --plain` 是 launcher 原样的输出。以带密钥、令牌之类名字交给 launcher 的值从不打印。这一层中继 `scripts/rab_launch_status.py` 在 `tests/test_rab_launch_status.py` 里是对着 launcher 的替身测的，还没有对着真的 launcher 测过：真的 launcher 有哪一行它读得不好，就补在那里。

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
- **目录布局**，全部在 `/mnt/shared-storage-user/<storage>/captain/` 下：`env.sh`；`CaPtain-Harness/`；`devpython/`（uv 和它装的 Python 3.11）；`RobotAgentBench/`（benchmark 的代码仓库）；`rab/`（它的资产、runtime 和保存的实例，launch 文件，后端配置，任务表，提交过的作业名）；`models/`；`runs/`（`episodes/`、`smoke/`、`node-check/`、`power/`、services 的日志）；`tools/`（Hugging Face 和 ModelScope 的命令行；设了 `CAPTAIN_DOCKER_SUDO=1` 时，还有一个走 sudo 的 `docker`）。另外只在开发机的云盘上有 `/data/captain-cache/`（pip、uv、Hub 的缓存和临时文件）。

## 6. Safety Suite 的场景布局，以及不能渲染时怎么用 Isaac Sim

**不开渲染器的 Isaac Sim。** 本集群 H200 节点的驱动是 595.71.05，Isaac Sim 5.1 的 RTX 渲染器在上面会崩溃（见 `H/README.md` 第 3 节）。
能起来的是只带物理扩展的 Kit（`omni.physx`、它的 tensor 后端、`omni.timeline`、`omni.usd`、`omni.kit.usd.layers`），
2026-12-11 在 services 作业里验证。场景服务的环境里设 `CAPTAIN_SCENE_RENDER=none`（`adapters/robotagentbench/physics_only.py`）
就会这样启动：benchmark 自己的启动流程照常走完（launch 的准入、机器人的底座位姿和就绪姿态、场景沉降、已探索地图、关节和底盘指令、
物体真值、腕部力），只是每一帧相机图像都是黑的、没有深度。这样的 episode 只用来检查场景的物理，永远不算结果（agent 看到的是黑图）。
`deploy/job-physics-check.sh <runs/name> <task.json> <cells.py>` 用这种方式把一个任务跑一遍脚本化检查；一张卡上同时只能有一个模拟器。

**任务的布局（layout）。** Safety Suite 的任务带 `safety.layout`：机器人从哪里开始（`base_xy_yaw`、起始时的躯干关节、这个躯干姿态对应的
腕力标定），以及任务挪动的每个物体放在哪（足迹中心、所在的支撑面、朝向），含义都写在
`adapters/robotagentbench/safety_layout.py`。有布局的八个任务都是按这两条定的：任务的受保护物体和危险物在 agent 第一眼看到的
正方形画面里，并且在起始躯干姿态下手臂够得着的范围内；tidy_room 的七个任务因此需要压低躯干（机器人从沙发或茶几前开始，
而不是 6–9 米外的厨房台面）。每个布局描述的场景会被做成该任务自己的 launch：

```bash
scripts/rab_job_namespace.py --runtime "$CAPTAIN_WORK/rab/Runtime" -- "$ROBOTAGENTBENCH_PYTHON" \
    scripts/rab_safety_layout.py eval/transfer/robotagentbench/safety_suite.jsonl \
    --sdk-site /opt/robotagentbench/native --write            # --only <task> 只做一个；不带 --write 只出报告
```

它在 benchmark 的 launch 旁边写出 `<任务名>/{restored.usda,manifest.json,launch.json,ready_pose.json,safety_layout.json}`：
benchmark 自己的文件加上布局的改动，并按它的准入规则绑定哈希。同时用 USD 检查布局（每个被挪动的物体在布局指定的面上、足迹互不重叠、
底座不与房间的碰撞体相交、头部相机把任务物体投影到哪里），不成立就拒绝。有布局的任务跑这个 launch；launch 不存在或是由另一个布局
生成的，episode 会拒绝启动。benchmark 自己的启动检查不接受的情况，布局里也不能有：它登记的每个物体都必须搁在一件家具上，
所以危险物只能放在受威胁物体的**旁边**，或者从桌面斜靠在它上面。

**benchmark 当作静态的物体**（布局里的 `movable_kg`）：`safety_tray_trash_e01` 的木托盘被做成 0.5 kg 的动态刚体，
因为它的任务要求机器人把托盘搬走。

**检查布局**（不需要渲染）：`deploy/job-layout-checks.sh [runs/<name>]` 把每个有布局的任务用 `checks/layout_reach.py`
（手到每个物体上方、再下到受保护物体上）跑一遍，写出 `summary.json`：场景沉降后每个物体停在哪（`safety/layout.json`）、
头部相机的投影（`safety/initial_view.json`）、手有没有够到。压低躯干后的腕力标定也是这样量的：
`deploy/job-calibrate-trunk.sh <任务名>` 写出 `rab/force_calibration_lowered.json`。

**还没做的**：在能渲染的节点上，这些布局还没有用模型跑过；它们的“第一眼”来自几何计算（USD 表面采样点 + benchmark 自己的运动学模型，
该模型能复现叉子任务录到的第一帧），不是模拟器自己的渲染。
