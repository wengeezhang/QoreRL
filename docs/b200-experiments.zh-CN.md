# B200 实验：Qwen3-1.7B，从 BF16 到动态 SmoothQuant

[English](b200-experiments.md) · **简体中文**

第一轮验证的是**原生链路能否运行，以及数值行为是否符合预期**。顺序为 BF16 → 直接 MXFP8 → 动态 SmoothQuant，每组独立从同一个固定版本的 base model 开始，不继承上一组训练后的权重。前一组验收失败或证据不足，脚本就停止。

**GPU 状态（2026-11-29）：**首次单卡 B200 BF16 试跑完成 10 批、2 次真实优化器更新，设备显存采样峰值 79.60 GiB，driver 运行 316.01 秒。两端 preflight 和 checkpoint 检查通过，但同快照 token log-prob 一致性失败（最大差 1.3100，预设阈值 0.1）。未继续运行 MXFP8 和 SmoothQuant。[实测结果、修复与源码版本](experiments/2026-11-29-b200-bf16-pilot/README.zh-CN.md)。

## 1. 先在 CPU 上构建，再租 GPU

### 已检查的基础镜像及必需的源码修复

代码版本 `fafc6f0650498d539c103de2412b5e3c9c9fac42` 已[通过 CPU 构建与检查](https://github.com/wengeezhang/QoreRL/actions/runs/46169688794)。本轮使用以下固定基础镜像，然后应用下述源码修复：

```text
ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a
```

已验证 registry 可匿名访问。镜像**压缩后约 14.7 GiB，解包后约 28.2 GiB**，包含固定版本的 Qwen3-1.7B 快照。Pod 启动时仍需要拉取、解包和初始化模型；依赖安装及 CUDA 扩展编译已提前完成。[保留的 CPU 验收记录](experiments/b200-cpu-image.json) 包含镜像、源码、模型身份，依赖锁及权重分片哈希，以及实际导入检查结果。CPU 记录中 TE 和 Megatron 因 runner 没有 `libcuda.so.1` 而标记待验证；随后两种后端已在 B200 试跑中实际执行。每次部署开始训练前仍必须通过 GPU preflight。

**原镜像缺少本轮发现的四个启动修复。**请从 `682547a708784a3e01dd811878e49eed95011206` 或更新源码重建，或像[本轮试跑](experiments/2026-11-29-b200-bf16-pilot/README.zh-CN.md)一样覆盖完整源码归档到 `/opt/QoreRL`，并同步 `.source-revision`；不要原样重试旧镜像。

先执行**第 2–3 节的 10 批 BF16 试跑**，用实际初始化和逐批耗时决定后续完整三组实验的预算。

### 环境或应用变化后重新构建

手动触发的 [CPU 构建工作流](../.github/workflows/b200-image.yml) 使用公开仓库的 GitHub 标准 Linux x86_64 runner，编译两套环境、预下载固定版本的完整模型快照，检查包版本以及配置/tokenizer/权重的离线可用性，并测试真实 SSH 登录和重启，通过后才发布带代码版本标签的 GHCR 镜像和 digest。编译后的依赖层单独缓存，后续只修改应用时可以复用。本机 Mac 只负责操作，不执行模拟构建，也不租 GPU。需要 NVIDIA 驱动注入才能完成的原生模块导入会记为待验证，CPU 构建不等于通过 GPU 验收。

[Dockerfile](../environments/b200/Dockerfile) 固定了 `nvidia/cuda:13.0.2-devel-ubuntu24.04` 的镜像 digest、Python **3.12.13** 和 uv **0.12.3**。在 **Linux x86_64** 上构建；编译 CUDA 扩展不需要 GPU，但需要足够的 CPU、内存和磁盘。不建议用 ARM Mac 模拟整个构建。运行主机需要支持 CUDA 13 的 NVIDIA 驱动，通常为 **R580 或更新版本**，以及 NVIDIA 容器运行时；具体兼容关系参见 [NVIDIA 文档](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

| 依赖 | Learner / driver | Rollout |
| --- | --- | --- |
| PyTorch | 2.13.0，CUDA 13.0 | 2.13.0，CUDA 13.0 |
| Ray | 2.49.2 | 2.49.2 |
| Transformer Engine、CUDA 库和 PyTorch 扩展 | 2.18.0 | 2.18.0 |
| Megatron Bridge / Core | 0.6.2 / 0.19.2 | — |
| vLLM | — | 0.32.0 |
| Transformers | 5.12.1 | 5.19.0 |
| FlashInfer | 0.6.8.post1 | 0.7.0.post1 |

Bridge 和 vLLM 的 Transformers、FlashInfer 要求冲突，因此使用**两个虚拟环境**，通过 Ray 的 `runtime_env.py_executable` 指定各 actor 的解释器。Python、PyTorch、Ray、cloudpickle 版本保持一致。依赖依据：[Bridge 发布元数据](https://pypi.org/pypi/megatron-bridge/0.6.2/json)、[vLLM 发布元数据](https://pypi.org/pypi/vllm/0.32.0/json)。

[`learner.txt`](../environments/b200/learner.txt) 和 [`rollout.txt`](../environments/b200/rollout.txt) 固定全部已解析的 Python 依赖及下载哈希；`.in` 文件记录直接依赖选择。`uv.toml` 使用对应版本在 PyPI 发布的 CUDA 源码包元数据，使本机无需编译 CUDA 即可解析依赖。安装时先装固定的构建工具、PyTorch 等依赖，再关闭构建隔离编译 CUDA 扩展，最后执行 `uv pip check`。不要用仓库的 CPU `uv.lock` 更新这两个环境。

```bash
# 在 Linux amd64 构建机上，从仓库根目录运行：
docker build --platform linux/amd64 \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" \
  -f environments/b200/Dockerfile -t qorerl-b200:pilot .
```

使用 Runpod 时，选择已发布的**镜像 digest**，开放 **TCP 22**，选择有公网 IP 的主机，并通过 `PUBLIC_KEY` 提供自己的 SSH 公钥。保留镜像默认启动命令，或显式设置 `bash /opt/QoreRL/scripts/b200/start.sh`。它启动仅允许公钥登录的 SSH 服务，训练由你另行执行命令启动。使用 Runpod Connect 面板中的 **SSH over exposed TCP** 连接，可用于 SCP 和可视化隧道。[Runpod SSH 要求](https://docs.runpod.io/pods/configuration/use-ssh)。镜像不包含 Jupyter 或 HTTP 终端。CPU 工作流会检查真实 SSH 登录及同一容器重启后的连接；Runpod 网络仍需部署后验证。如果 GHCR 将新镜像包设为私有，先配置 registry 读取凭证或将这个公开源码镜像设为公开，再租 GPU。

构建镜像与启动付费 GPU 是两个步骤。如果已经在对应 CUDA 开发镜像内，可执行 `bash scripts/b200/install.sh /opt/qorerl/envs`，再分别用 `uv pip install --python …/bin/python --no-deps --no-build-isolation -e .` 把仓库装入两个环境。Fast Hadamard 1.1.0 使用固定提交和哈希的上游完整源码编译，因为 PyPI 源码包漏掉了 C++ 文件。Transformer Engine 从固定版本的 NVIDIA wheel 中读取 cuDNN 等头文件。

第一轮建议资源：**1 张 B200、至少 128 GB 主机内存（优先 192 GB 以上）、500 GB 可写空闲磁盘**，并给 Ray 足够的 `/dev/shm`。本地 Docker 启动示例：

```bash
mkdir -p workspace
docker run --gpus 'device=0' --shm-size=32g --rm -it \
  -v "$PWD/workspace:/workspace" qorerl-b200:pilot bash
```

这里训练仍保存 BF16 参数、FP32 master 参数和 Adam 状态。本轮 1.7B BF16 checkpoint 实测为：**初始 10.324 GB，完成两次优化器更新后 24.088 GB**（十进制）。脚本只定期保留初始/最终 checkpoint，SmoothQuant 接受候选时还会保存修改前后的 checkpoint；完整证据可能占用数百 GB。运行前检查 `df -h /workspace /dev/shm`，不要删除验收或恢复所需的证据。单卡共置只是调度资源共享，没有切分显存，也没有自动卸载模型。

## 2. 下载固定模型，生成三组配置

在容器内执行：

```bash
cd /opt/QoreRL
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/opt/qorerl/model-cache
export PY=/opt/qorerl/envs/learner/bin/python
export SUITE=/workspace/results/b200-1p7b-001

# CPU 构建已包含模型；这里离线检查缓存，不再下载。
HF_HUB_OFFLINE=1 $PY scripts/b200/experiment.py download

$PY scripts/b200/experiment.py prepare --suite "$SUITE" \
  --steps 10 --calibration-every 5 --evaluation-scope model_logits \
  --approval auto --max-logprob-gap 0.1
```

首次试跑配置为 **10 个训练批次，只启动 BF16**，先测加载和逐批耗时。校准间隔 5 只用于生成尚不运行的 SmoothQuant 模板；完整三组实验前另建 60 批的 suite。

模型固定为 `Qwen/Qwen3-1.7B`，revision 为 **`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`**。三组统一使用 seed 42、4 个 prompt × 每个 4 个回答、microbatch 1、每批 1 次更新 epoch、学习率 `1e-6`、回答上限 64 token、上下文上限 512、一个 learner 和一个 rollout 共置，vLLM 显存比例 0.2。

| 阶段 | 低精度范围 | SmoothQuant 行为 |
| --- | --- | --- |
| `bf16` | 无 | 无 |
| `mxfp8` | 第 `[7,15,20,25]` 层的 `mlp.down_proj` | 无 |
| `smoothquant` | 同样的四层 | 起初在 `[7,15,20]` 启用 S，可扩展到 25 |

层号从 0 开始，其余投影保持 BF16。没有离线 artifact 时，初始 S 是全 1；此实验测试的是**训练中拟合并应用 S**，不声称从预先校准的方案开始。三组 recipe 身份不同，不能把前一组的 checkpoint 直接 resume 为后一组。

`--approval auto` 是本次实验明确选择的自动批准方式，脚本默认仍为 manual。联合候选必须在固定权重、同一组留出 token 位置上，使相对完整 BF16 重放的 logits relative L2 **相对降低至少 1%**。`0.1` 是 learner/rollout 采样 token 最大绝对 log-prob 差异的**暂定冒烟停止阈值**，不是普适数值质量标准。若要改变阈值，应新建实验并记录理由，不能为通过验收而事后放宽。此次没有设置 logits 误差绝对上限。

`prepare` 会生成三个完整配置和 `experiment.json`，记录模型版本、代码 revision、配置哈希、依赖锁哈希和 log-prob 阈值。修改配置需创建新 suite。后续比较局部候选筛选时，可保持训练参数一致，用 `--evaluation-scope local` 新建一组实验；它不能替代联合 logits 验证。

## 3. 按顺序运行，逐组验收

```bash
$PY scripts/b200/experiment.py run --suite "$SUITE" --stage bf16
```

BF16 试跑后，查看 `01-bf16/run/summary.json` 的 `seconds`（包含初始化和 checkpoint），以及 `metrics.jsonl` 中的 `rollout_seconds`、`train_seconds`、`sync_seconds`。分开看第一批与后续批次的耗时，按实测决定后续预算。第一批可能有编译/初始化开销，不能直接当成稳定吞吐；三个逐批耗时字段之和也不包括启动和 checkpoint 开销。

准备完整对照时，新建另一组实验：

```bash
export SUITE=/workspace/results/b200-1p7b-full-001
$PY scripts/b200/experiment.py prepare --suite "$SUITE" \
  --steps 60 --calibration-every 20 --evaluation-scope model_logits \
  --approval auto --max-logprob-gap 0.1
$PY scripts/b200/experiment.py run --suite "$SUITE" --stage all
```

每组先核对已安装版本和 B200，再分别预检两个环境，执行训练，最后调用现有验收工具：`--min-updates 2 --check-checkpoints --max-logprob-gap 0.1`。SmoothQuant 额外要求 `--require-calibration`。输出目录不能已存在；前一阶段未通过就不会运行下一阶段。失败后先诊断，再准备新 suite，避免沿用旧验收结果。

```text
$SUITE/
  experiment.json, bf16.json, mxfp8.json, smoothquant.json
  01-bf16/                 # 02-mxfp8/、03-smoothquant/ 结构相同
    environment-*.log      # 实际安装版本、硬件检查
    preflight-*/           # 每个角色的 report.json、report.md
    train.log              # 原生训练日志
    *.command.json         # 命令、耗时、退出码
    gpu.csv                # 每 2 秒整卡显存、利用率、功耗
    run/                   # 配置、指标、轨迹、checkpoint、发布记录、summary
    audit/                 # 验收 report.json、report.md
  03-smoothquant/calibration.html
```

等待期间可在另一个终端执行 `tail -f "$SUITE/01-bf16/train.log"`。`gpu.csv` 是整卡采样，会包含其他进程，也可能漏掉短于采样间隔的峰值；实验期间保持卡独占，同时保留原生报告中的各进程 allocator 峰值。

| 关卡 | 必须具备的证据 |
| --- | --- |
| BF16 | 原生运行完成；至少两次真实 optimizer update；checkpoint 参数有限且发生变化、存在优化器状态；发布确认和采样版本一致；log-prob gap 不超过声明的阈值 |
| 直接 MXFP8 | 同上，并通过 TE 原生格式/API 预检，实际运行选定层的低精度训练路径 |
| 动态 SmoothQuant | 同上，并有关联的校准比较、合格联合候选、apply/发布后变化的 recipe 身份，以及使用该身份的后续采样 |

退出码 `0` 表示冒烟验收通过，`1` 表示失败，`2` 表示证据不足。训练自身可能在 **awaiting_review** 时正常退出，不能据此算通过。如果算术回答全对或全错，组内优势为零，Adam 就不更新；校准按**真实 optimizer update** 计数，60 批不保证触发三次校准。此时应检查任务难度和奖励区分度。`no_gain` 也是有效实验结果，但不能满足“候选已应用”的验收条件。如果候选只在最后一批应用，没有后续采样，同样不能单凭它验收通过。

独立验收命令如下，诊断后重做验收时使用新的输出目录：

```bash
$PY -m qorerl.cli validate-run --run "$SUITE/03-smoothquant/run" \
  --out "$SUITE/sq-audit-002" --min-updates 2 --check-checkpoints \
  --max-logprob-gap 0.1 --require-calibration
```

BF16/MXFP8 换成对应路径，并去掉 `--require-calibration`。通过只说明冒烟检查满足要求，不代表奖励提高、恢复一致性、独立 refit 正确性或性能收益。[完整验收边界](gpu-validation.zh-CN.md)。三个独立训练的策略会生成不同样本，因此不能把它们各自的 loss 或校准误差直接当成同输入消融；**同一次校准窗口内**的 current/candidate/BF16 logits 才是配对比较。

## 4. 展示证据，或选择人工审核

```bash
$PY -m qorerl.cli inspect --run "$SUITE/03-smoothquant/run" --view calibration --port 8765
$PY -m qorerl.cli report --run "$SUITE/03-smoothquant/run" --view calibration \
  --out "$SUITE/smoothquant.html"
```

通过 SSH 隧道访问 8765。HTML/SVG/PNG 导出复用 `calibration.jsonl`，不会重新跑 GPU。查看各窗口的整模型 `current_relative_l2`、`candidate_relative_l2`、目标层、决策和发布后的 recipe 身份。[校准实现与 BF16 对照语义](smoothquant-calibration.zh-CN.md)。

如需人工审核，准备时使用 `--approval manual`。从 `summary.json` 读取 `checkpoint`、`candidate_id`，检查 `candidate.json`，再明确恢复：

```bash
$PY -m qorerl.cli train --config "$SUITE/smoothquant.json" \
  --resume CHECKPOINT_PATH --accept-candidate CANDIDATE_ID \
  --out "$SUITE/sq-resumed"
$PY -m qorerl.cli validate-run --run "$SUITE/sq-resumed" \
  --related-run "$SUITE/03-smoothquant/run" --out "$SUITE/sq-resumed-audit" \
  --min-updates 2 --check-checkpoints --max-logprob-gap 0.1 --require-calibration
```

拒绝时换成 `--reject-candidate`。后续候选可能再次暂停；验收和展示时用多个 `--related-run` 关联所需历史。恢复后的这一段本身也需要至少两次更新；脚本不会替你批准等待人工确认的候选。

## 5. 先用 BF16 实测决定预算

先在 CPU 上完成镜像构建和检查，再租 B200。公开仓库使用 GitHub 标准 runner 的计算免费，此工作流不使用收费的大型 runner。[GitHub 官方规则](https://docs.github.com/en/actions/reference/runners/github-hosted-runners#standard-github-hosted-runners-for-public-repositories)。

按 **$8.99 / GPU 小时**，首轮先预留 **2–3 个 GPU 小时，即 $17.98–26.97**，从 10 批 BF16 试跑开始。先充 **$30–50** 即可起步，另计磁盘等费用。这是开销预留，不保证所有阶段或首次兼容性问题都能在其中完成；随后依据实际加载、逐批训练、checkpoint 和同步耗时再调整预算。

先前的 6–10 小时包含环境准备、可能的联调和重跑，不是实测训练耗时，也不应视为必须租用 GPU 的时长。镜像拉取、首次模型加载和 GPU 专属内核初始化仍需要时间。若排查问题要花较长时间修改代码，先保存证据并停止实例，避免让卡空转。本次准备不执行充值或租用 GPU。
