# QoreRL

[English](README.md) · **简体中文**

<img src="docs/assets/branding/qorerl-lockup.png" alt="QoreRL — Low precision, more control." width="640">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qorerl-overview-dark.zh-CN.svg">
  <img src="docs/assets/qorerl-overview-light.zh-CN.svg" alt="QoreRL 的项目目标。把量化和误差缓解研究做成可验证、可组合的 recipe，在训练中观测、暂停、调整和恢复，长期探索自动调整精度。" width="1440">
</picture>

QoreRL 是一个**以量化为核心（Quantization-Native）的大模型强化学习框架**。它将前沿低精度量化与误差缓解研究做成可复现、可组合的 **recipe**，让用户可以在真实 RL 训练中使用、观测并公平比较这些方法。

框架围绕三大核心支柱构建：**可验证、可组合的低精度 Recipe 库**（涵盖 `MXFP8`、`NVFP4`、正交旋转、通道缩放与训推偏差修正等）、**数值诊断与带证据的引导式训练恢复**（观测训练、在配置告警时保存可恢复检查点、审阅实测证据并调整 recipe 后可靠续训），以及**面向自动精度适应的长期研究**。

> **当前实现（`v0.1.0`）。** 基于 Ray 的同步 GRPO（**Megatron-Core / Transformer Engine 2.18 + vLLM**）支持在 MLP 下投影（`*-mlp-down-v1`）或全 36 层完整 MLP（`*-mlp-v1`：`gate_up_proj + down_proj`，覆盖 `78.3%` 线性 FLOPs）上执行低精度计算（默认 `MXFP8`，支持原生 `NVFP4`）、固定分块 Hadamard 旋转，以及首个动态校准 recipe——选择性 Policy-KL 动态 SmoothQuant（含固定输入集 KL 漂移探针、抗过拟合跨题组一致性过滤、`min(bf16, live)` 幽灵尖峰排重、两阶段精搜与 `<2s` 按需漂移触发）。支持人工暂停审核续训或自动审批发布。单卡 B200 单随机种子实测记录见下方；多种子、长思考链任务及更多 RL 误差缓解 recipe 正在持续推进中。

第一份 recipe 指南给出了可直接对照的 BF16、MXFP8、MXFP8 + Hadamard 三组配置，以及适用算子、已知开销和 GPU 验证步骤。[固定 Hadamard 使用指南](docs/recipes/mxfp8-hadamard.zh-CN.md)

Recipe Insights 逐层展示每种方案的开销和数值效果：启用算子探针后可在同一组训练输入和权重上对比 BF16、MXFP8 与 Hadamard，Calibration Evidence 则在独立留出集与固定输入集上审计每一次校准提案。用户可在本地实时查看看板（`qorerl inspect`）或导出离线交互报告（`qorerl report`）。[使用方法和测量范围](docs/recipe-insights.zh-CN.md)

<img src="docs/assets/calibration-evidence-b200-nvfp4.png" alt="单卡 B200 Qwen3-8B 全 36 层完整 MLP NVFP4 真实校准证据报告（Step 1）：only_L2_down:power_of_two@a0.5 将留出集整模型策略 KL 降低 -62.7%，包含离群值图与带 Show all 开关的逐层 Top-8 对照表。" width="1440">

*单卡 B200 真实校准报告截图（`Qwen3-8B` 全 36 层完整 MLP `NVFP4`，Step 1：`only_L2_down:power_of_two@a0.5`，留出集策略 KL `-62.7%`）——点击打开免 GPU 可交互的 [离线 HTML 报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)。*

**真实 GPU 记录：**
- **最新阶段性成果（2026-12-07 v3 · 全 36 层完整 MLP `NVFP4`：固定 Hadamard vs 提速版按需漂移触发 Selective SmoothQuant）：**[单卡 B200 `Qwen3-8B` 路线 B 同台对照报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md)（[English Report](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md) · 免 GPU 直接打开的 [`03-nvfp4-selective-sq` 报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)）在同一张物理 B200 上背靠背对比全 36 层 `Fixed Hadamard`（`hadamard-mlp-v1`，72 目标，`block_size=128`）与提速版 `Selective SmoothQuant`（`smoothquant-mlp-v1`，`seed=42`，60 步 GSM8K，`78.3%` 线性 FLOPs 原生 `NVFP4`；同条件 [v2 `Direct NVFP4` 基线](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) 为终局 `86.0%` / `172/200`，Step 40 停滞在 `72.5%`）：
  - **准确率与训推失配**：`nvfp4_hadamard` 打破了 `direct_nvfp4` 的中期停滞（Step 40 `82.5%`，终局 `86.5%` / `173/200`，后 20 步训练 Reward `83.1%`），但在全部 72 层上先做 128 通道混合再进入 `NVFP4` `block-16` 微块量化，反而使均值训推失配 `|Δlog p|` 升至 `0.08499`（高出 `+31.8%`）、裁剪率升至 `1.464%`；保持 71 个健康层原样不动的 `nvfp4_selective_sq` 取得 **`89.5%`（`179/200`）**（Step 40 `87.5%`，后 20 步训练 Reward `86.7%`），且 `|Δlog p|`（**`0.06447`**）与裁剪率（**`0.987%`**）更低。
  - **校准提速与 `<2s` 漂移哨兵**：两阶段粗到细精搜（候选数 `36 → 12~14`）+ `min(bf16, live)` 幽灵尖峰排重将 6 窗校准累计耗时大砍 **`70%`**（`660s → 199s`），3 个平稳中段窗口平均仅花 **`1.92s`** 快速跳过（提速 **`57×`**），并在 Step 47 捕获 `+46.4%` 固定探针 KL 回弹自动唤醒应用 `only_L35_down:continuous@a0.5`（独立 Step-1 固定探针再降 `-7.0%`）。同机端到端总耗时 **`70.9m` vs `91.4m`**（单种子方向性证据；当前 `hadamard-mlp-v1` 采用 PyTorch FP32 蝶形算子）。
  - **该首个动态校准 Recipe 的适用定位**：与其每隔固定步数盲目重拟合，选择性 Policy-KL SmoothQuant 更核心的落地场景是帮助未经 4-bit 预训练的 `BF16` / SFT 检查点免人工离线 PTQ 直入 `NVFP4` RL（首步自动抚平冷启动断崖、保持 `71/72` 层零额外算子开销，并靠轻量哨兵兜底长程漂移；其底座同样可独立用于白盒离线 PTQ 校准）。

<details>
<summary><b>前序 B200 实验归档（2026-11-29 → 2026-12-05：NVFP4 v1/v2、MXFP8 策略 KL vs L2、选择性 vs 局部校准）</b></summary>

- **全 36 层 MLP `NVFP4` 逆转基线（2026-12-05 v2 · 72 目标，`78.3%` 线性 FLOPs）：**[中文报告](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md)（[English](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html)）—— 扩容至全 36 层 MLP 后 `direct_nvfp4` 前 40 步停滞在 `72.5%`（终局 `86.0%`）；抗过拟合 `nvfp4_selective_sq` 在 Step 1 命中 `only_L2_down:power_of_two@a0.5`（留出 KL `-62.7%`）、终局 `88.5%`（`177/200`），并抓出 `L16.down_proj` BF16 `2,951×` vs 实网 `17.9×` 的 SwiGLU 幽灵尖峰。
- **Scoped `NVFP4` 诊断实验（2026-12-05 v1 · 12 层 `down_proj`，`8.7%` 线性 FLOPs）：**[中文报告](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md)（[English](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/report-nvfp4-selective-sq.html)）—— 固定输入集 KL 探针定位出 `8.7%` FLOPs（`91.3%` BF16 残差缓冲）与 64-token `select` 切分导致 `all_fitted` 在 Step 41 过拟合劫持（`select -85.3%` / `heldout +52.3%`）。
- **策略 KL 门控 `MXFP8` 复测（2026-12-04）：**[中文报告](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.zh-CN.md)（[English](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md) · [HTML](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html)）—— 升级为 `logits_metric="kl"` 后实现 `-32.37%` 与 `-52.02%` 留出集策略 KL 下降（`92.5%` vs `direct_mxfp8` `91.0%`）。
- **四组 L2 门控 `MXFP8` 对照（2026-12-03）：**[中文深度报告](docs/b200-qwen3-8b-4arms-report.zh-CN.md)（[English](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) · [HTML](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html)）—— 完成 `bf16`（`183/200`）/ `direct_mxfp8`（`182/200`）/ `local_sq`（`180/200`）/ `selective_sq`（`181/200`）对照，实测揭示全词表 logits L2（`-16.71%`）与策略 KL（`+95.2%`）的反向变动。
- **机制验证与早期基线（2026-12-02 & 2026-11-29）：**[2026-12-02 `Qwen3-1.7B` 选择性 vs 局部校准](docs/b200-selective-calibration-report.zh-CN.md) · [2026-11-29 首轮基线](docs/experiments/2026-11-29-b200-calibration/README.zh-CN.md) · [实验价值与设计收获](docs/experiment-lessons.zh-CN.md)。

</details>

## Recipe 目录与路线图

下表涵盖 QoreRL 已实现、计划引入和研究中的量化方法、误差缓解技术和 RL 修正方法。状态描述的是 **QoreRL 的集成进度**。最近一次评估为 **2026-12-08**。

- **已实现，待 GPU 验证**。实现和本地测试已完成，仍需验证原生 GPU 执行、学习效果和性能。
- **已有单卡 B200 实测（单种子）**。已完成原生 B200 端到端执行与方向性对照归档；多种子与长链推理验收仍在进行。
- **已通过 GPU 验证**。已在有记录的工作负载上完成多种子质量与成本验收。
- **计划中**。已选定要实现的方法。
- **研究中**。仍需评估是否值得集成。

**当前重点**是从单种子短链 GSM8K 迈向多种子、长思考链数学任务（如 `DAPO-Math-17k`），落地针对 4-bit 残余训推概率偏移（`|Δlog p|`）的 RL 修正 recipe（如 `Calibrated Clipping` / `TRIAGE`），并开放支持静态权重折叠的独立离线校准入口。

| Recipe 或技术 | 状态 | 目标 | 适用范围与来源 |
| --- | --- | --- | --- |
| **BF16 对照** | 已有单卡 B200 实测（单种子） | 为学习质量、数值表现和成本提供相同条件下的参照 | 单 rank、稠密 Qwen3、Megatron + vLLM。[配置与指南](docs/recipes/mxfp8-hadamard.zh-CN.md) |
| **指定层 / 全 MLP 使用 MXFP8 & NVFP4** | 已有单卡 B200 实测（单种子） | 在训练与采样两端为 MLP 下投影（`mlp-down-v1`）或全 36 层完整 MLP（`mlp-v1`：`gate_up_proj + down_proj`，`78.3%` 线性 FLOPs）指定基础精度 | 默认 MXFP8；可通过 `recipe_options.precision="nvfp4"` 选用原生 NVFP4。[全 36L NVFP4 v3 报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md) · [NVFP4 环境要求](docs/ray-grpo.zh-CN.md#原生-nvfp4-需要什么) |
| **固定 Hadamard + MXFP8 / NVFP4** | 已有单卡 B200 实测（单种子） | 用固定的随机分块旋转把激活离群值分散到多个通道，对权重施加配套变换 | 支持 MLP 下投影（`hadamard-mlp-down-v1`）与完整 MLP（`hadamard-mlp-v1`）。[全 36L NVFP4 同台报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md) · [使用指南](docs/recipes/mxfp8-hadamard.zh-CN.md) · [QuaRot](https://arxiv.org/abs/2404.00456) |
| **动态 SmoothQuant（选择性 Policy-KL）** | 已有单卡 B200 实测（单种子） | 面向 `BF16 → NVFP4 / MXFP8` 冷启动在首步在线消除关键层离群断崖，并以 `<2s` 漂移哨兵按需守护长程 RL，保持非瓶颈层无扰动（亦可用于白盒离线 PTQ） | 支持 MLP 下投影（`smoothquant-mlp-down-v1`）与完整 MLP（`smoothquant-mlp-v1`）。[选择性校准设计](docs/smoothquant-selective-calibration.zh-CN.md) · [运行流程](docs/recipes/dynamic-smoothquant.zh-CN.md) · [SmoothQuant 原文](https://arxiv.org/abs/2211.10438) |
| **可学习旋转与基于 Hadamard 的变换** | 计划中 | 通过学习优化旋转变换而非依赖单一固定正交矩阵 | [SpinQuant](https://arxiv.org/abs/2405.16406) 学习正交旋转，[HARP](https://arxiv.org/abs/2605.29843) 用 Hadamard 初始化结构化变换，需适配 RL 训练流。 |
| **Calibrated Clipping** | 计划中 | 校准 PPO 的裁剪边界，减少低精度概率比失真对有效更新的抑制 | 定期对当前和旧策略做仅前向的 BF16 影子评估以校准裁剪边界。[UW–Madison / ByteDance Seed 论文](https://arxiv.org/abs/2609.22870) |
| **TRIAGE 训推偏差修正** | 研究中 | 结合优势值和训推 log-prob 差异为轨迹片段重新加权，限制放大偏差的更新 | 面向原生 NVFP4 W4A4 训练与采样，直接对应全 36L NVFP4 实测中观测到的 `~0.064` 基础 `\|Δlog p\|`。[TRIAGE](https://arxiv.org/abs/2610.07043) |

<details>
<summary><b>展开更多研究中的候选技术（13 项持续评估的前沿论文方法）</b></summary>

| Recipe 或技术 | 状态 | 目标 | 适用范围与来源 |
| --- | --- | --- | --- |
| **FourSight 轨迹筛选** | 研究中 | 筛掉训练端评估下包含过多或连续低概率 token 的轨迹 | FP4 RL 中的数据选择方法。[FourSight](https://arxiv.org/abs/2611.04887) |
| **FourSight 稀疏 BF16 补偿** | 研究中 | 主体计算使用 NVFP4，用稀疏 BF16 分支保留高方差激活通道贡献 | 使用 SpliceGEMM，需集成相应内核。[FourSight](https://arxiv.org/abs/2611.04887) |
| **QUADS 双端误差对齐** | 研究中 | 在训练端对权重做伪量化，在采样端补偿激活残差 | 面向 NVFP4 MoE RL（训练 W4A16 vs 采样 W4A4 + FP4 残差）。[QUADS](https://arxiv.org/abs/2607.15810) |
| **Quaff 自适应离群通道缩放** | 研究中 | 利用离群通道位置相对稳定的特点，用动量机制跟踪幅值变化 | 源自量化 PEFT，全参数 RL 需单独验证。[Quaff](https://arxiv.org/abs/2505.14742) |
| **Smooth-SwiGLU** | 研究中 | 对 SwiGLU 计算成对重新缩放并补偿，抑制 `down_proj` 前离群值放大 | [Scaling FP8 training to trillion-token LLMs](https://arxiv.org/abs/2409.12517) |
| **Attention 输出门控** | 研究中 | 让 attention head 直接减弱自身更新，降低产生极端激活或 sink 的需求 | [Quantizable Transformers](https://arxiv.org/abs/2306.12929) · [Gated Attention](https://arxiv.org/abs/2505.06708) |
| **Clipped softmax** | 研究中 | 允许注意力概率取零，使 head 可以不产生更新 | [Quantizable Transformers](https://arxiv.org/abs/2306.12929) |
| **面向 sink 的归一化：PreAffine / GatedNorm** | 研究中 | 提供显式缩放手段，减少依靠残差离群值调节归一化表示的需求 | [A Unified View of Attention and Residual Sinks](https://arxiv.org/abs/2601.22966) |
| **HALO 前向与反向旋转** | 研究中 | 降低前向和反向矩阵乘法中由离群值引起的量化误差 | [HALO](https://arxiv.org/abs/2501.02625) |
| **Four Over Six 自适应 NVFP4 分块缩放** | 研究中 | 为每个块选择缩放使峰值靠近 FP4 的 4 或 6，降低块峰值截断误差 | [Four Over Six](https://arxiv.org/abs/2512.02010) |
| **Quartet II / MS-EDEN** | 研究中 | 用无偏微缩放量化改善 NVFP4 梯度估计 | [Quartet II](https://proceedings.mlr.press/v306/panferov26a.html) · [NVFP4 配方比较](https://arxiv.org/abs/2610.24343) |
| **可学习的 NVFP4 分块缩放** | 研究中 | 在校准后继续学习权重量化的分块 scale | [NVIDIA Model Optimizer scale learning](https://nvidia.github.io/Model-Optimizer/announcements/20260916-scale-learning.html) |
| **COAT 优化器状态与激活压缩** | 研究中 | 量化优化器状态和反向保存激活，进一步降低训练显存 | [COAT](https://arxiv.org/abs/2410.19313) |

</details>

改变前向策略的方法需要训练、权重导出和采样三端协同；仅用于反向传播的方法保留在训练端。Recipe Insights 是各 recipe 共用的测量工具而非单一量化方法；每种 recipe 在给出正式推荐使用范围前，都会补充对应工作负载上的质量、成本和兼容性实测证据。

## QoreRL 在做什么

### 1. 把研究方法做成可复现、可配置的 recipe

选取已有和新发表的低精度与误差缓解研究，复现并封装为独立选项或经过测试的组合。一份 **precision recipe** 明确指定前向（Fprop）、激活梯度（Dgrad）、权重梯度（Wgrad）、权重导出、采样或配套 RL 修正所使用的数值方法，并记录原生内核证据、软硬件兼容性以及训练质量/显存/端到端耗时取舍。遇到不支持的组合在配置校验阶段显式报错，绝不静默回退。

### 2. 诊断数值问题，让用户带着证据恢复训练

出现异常或需要干预计量时，帮助用户区分**测到的现象、可能的原因与候选操作**，并将安全边界处的完整**恢复检查点**（模型与优化器、进度与随机数、当前 recipe 及变换内部状态）与异常现场快照分离保存。修改涉及前向策略的 recipe 时，框架自动校验兼容性并协调重建训练与采样双端状态后继续训练。

### 3. 持续研究自动精度适应

在可用的多 recipe 训练与诊断底座上，沿着**人工依据证据调整 → 受控候选比较与推荐 → 在明确验证过的条件和预算内自动适应精度**的路径演进。每一次干预都完整保留触发证据、配置变化与实测结果，不预先假设任何数值变换天然无害。

<details>
<summary><b>校准流程用法与评估原则</b></summary>

### 怎样使用校准流程

选定低精度目标范围（局部 `*-mlp-down-v1` 或全 36 层完整 MLP `*-mlp-v1`）。在触发校准的窗口中，训练端在留出激活集上比较现行方案与候选方案。人工审核模式（`approval: "manual"`）下训练保存提案与检查点后暂停退出，用户可通过 `--accept-candidate <ID>` 批准同步至训练与采样双端，或 `--reject-candidate <ID>` 拒绝并沿用原参数；自动模式（`approval: "auto"`）走完全相同的证据门控、检查点与发布链路。详见 [动态 SmoothQuant 运行指南](docs/recipes/dynamic-smoothquant.zh-CN.md)。

### 评估原则

- **不只看张量误差**：同时衡量算子输出、梯度表现、训推 `|Δlog p|` 与端到端 RL 学习质量。
- **区分证据与假设**：离群值变小或欧氏 logits L2 下降并不自动等价于策略分布 KL 改善或更高训练奖励。
- **覆盖真实执行路径并计入完整成本**：在原生内核（`MXFP8` / `NVFP4`）上计入观测、候选评估、变换税、权重同步、显存与总墙钟耗时。
- **保留基线与回退方案**：候选筛选与验收门控严格分离观测样本，并直接测试检查点恢复链路本身。

</details>

## 开发

- **快速验证**：`uv sync`、`uv run ruff check qorerl tests` 与 `uv run pytest -q`。
- **指南与设计**：[B200 实验手册](docs/b200-experiments.zh-CN.md) · [开发指南](docs/ray-grpo.zh-CN.md) · [设计原则](design.zh-CN.md) · [开发计划（英文）](todo.md)。
- **双语文档**：项目首页、设计和核心指南均提供英文与简体中文对照，可在各页顶部切换。
- **社区交流**：欢迎通过 [GitHub Issues](https://github.com/wengeezhang/QoreRL/issues) 讨论设计、提出实验方案。
