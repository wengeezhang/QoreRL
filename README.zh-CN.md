# QoreRL

[English](README.md) · **简体中文**

<img src="docs/assets/branding/qorerl-lockup.png" alt="QoreRL — Low precision, more control." width="640">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qorerl-overview-dark.zh-CN.svg">
  <img src="docs/assets/qorerl-overview-light.zh-CN.svg" alt="QoreRL：可组合的低精度 RL Recipe、白盒校准证据与在线 Policy-KL 漂移守护。" width="1440">
</picture>

**QoreRL**（`v0.1.0`）是一个基于 **Megatron-Core / Transformer Engine 2.18 + vLLM + Ray** 构建的**量化原生强化学习与白盒校准框架**。

绝大多数后训练团队都是拿着未经 4-bit 预训练的 `BF16`（或 SFT 后的 `BF16`）检查点切入 RL（GRPO / PPO）。一旦直接启用 Blackwell 原生 **`NVFP4`**（`e2m1-e4m3-block16`，单块非零动态跨度仅 `12×`），第 `0 → 1` 步就会撞上严重的**冷启动量化精度断崖**。QoreRL 让模型无需任何人工离线 PTQ 脚本即可无痛跨入 4-bit RL：

- **零准备首步在线自校准（Zero-Prep Step-1 Auto-Calibration）**：直接利用 Step 1 采出的真实 On-Policy CoT 轨迹，基于**全模型输出 Policy-KL**、`min(bf16, live)` 双流形防幽灵尖峰排序、跨题组一致性过滤与锁定 `held-out` 集门控自动消峰，并在内存中一键热同步 Megatron 与 vLLM。
- **稀疏缩放、零运行时算子税**：精准锁定全网真正卡脖子的 `1 / 72` 个线性层（如 `L2.mlp.down_proj`）而非盲目变换全网，让其余 **`71 / 72` 个线性层全程保持 100% 纯原生、零额外开销的 `NVFP4` GEMM**。
- **`<2s` 静默漂移哨兵与白盒体检单**：后续训练由零开销在线指标（`|Δlog p|`、`clip_fraction`）+ 64-row 固定输入探针静默站岗（平稳窗口 `~1.9s` 快速跳过，真实漂移超阈值才按需唤醒），并自动导出可离线交互的 HTML 量化准入报告（`qorerl inspect` / `qorerl report`）。

---

## 单卡 B200 原生基准：全 36 层完整 MLP `NVFP4`（`78.3%` 线性 FLOPs）

在 **`Qwen/Qwen3-8B`** 上将原生 TE `2.18.0` `NVFP4` 覆盖**全部 36 层完整 MLP**（`gate_up_proj + down_proj` = **72 个线性目标**，占 Transformer 线性层 FLOPs 的 **`78.3%`**），运行同条件 60 步 GSM8K GRPO（`seed=42`，`8 题 × 4 回复`，每 20 步评测独立 `Test-200`）。详见 [**2026-12-07 v3 路线 B 判决报告**](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md)（[English](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md) · [可交互 HTML 校准证据报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)）。

| 实验组（全 72 目标 `NVFP4`） | `Test-200` 曲线（`Step 0 → 20 → 40 → 60`） | `Test-200` 最终 | 训练 Reward（前 20 → 后 20） | 均值 `\|Δlog p\|` | 均值 Clip % | 校准放行 / 窗口（耗时） | 同机总耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Direct NVFP4`（`mlp-v1`，[v2 基线](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md)） | `65.0% → 72.5% → 72.5% → 86.0%` | `86.0%`（172/200） | `67.0% → 74.4%` | `0.06386` | `1.123%` | `0 / 0` | — *（宿主机 A：`42.6m`）* |
| `Full-36L Fixed Hadamard`（`hadamard-mlp-v1`，`block-128`） | `63.0% → 73.0% → 82.5% → 86.5%` | `86.5%`（173/200） | `73.0% → 83.1%` | `0.08499` | `1.464%` | `0 / 0` | `91.4m` *（宿主机 B）* |
| **`Fast Selective SmoothQuant (v3)`**（`smoothquant-mlp-v1`） | **`64.0% → 78.0% → 87.5% → 89.5%`** | **`89.5%`（179/200）** | **`68.4% → 86.7%`** | **`0.06447`** | **`0.987%`** | **`3 / 6`（平稳窗 `1.9s` · 共 `3.3m`）** | **`70.9m`** *（宿主机 B，快 `22.4%`）* |

### 核心实测结论

1. **稀疏 `1/72` 校准在精度与训推一致性上双双击败全 72 层 `Fixed Hadamard`**：全层 `block-128` 正交旋转虽然打破了 `Direct NVFP4` 前 40 步 `72.5%` 的停滞（Step 40 `82.5%`），但对原本健康的 **71 个无尖峰层**强行做 128 通道混合后再送入 `NVFP4` **16 通道微块（`block-16`）**，反而抬高了小通道量化底噪，使训推概率偏移 `|Δlog p|` 升高 **`+31.8%`**（`0.08499` vs `0.06447`）、PPO 裁剪率升高 **`+48.3%`**（`1.464%` vs `0.987%`）。**“知道哪 71 层不该动”不仅省算力，4-bit 数值流形也更干净（`89.5%` vs `86.5%`）。**
2. **平稳期 `~1.9s` 静默跳过 + 真漂移自动唤醒（校准总开销大砍 `70%`）**：两阶段粗到细搜索（候选从 `36` 减至 `12–14`）在 Step 1 分毫不差复现最优解 `only_L2_down:power_of_two@a0.5`（留出集 KL `-62.7%`）；中段 3 个平稳窗口平均仅花 **`1.92s`** 快速放行（较 v2 `110.0s` 提速 **`57×`**）；后段 Step 47 固定探针 KL 回弹 `+46.4%` 时哨兵自动唤醒，挖出新瓶颈 `only_L35_down:continuous@a0.5`（独立 Step-1 固定探针再降 `-7.0%`）。
3. **识破 BF16「幽灵尖峰（Phantom Spike）」**：`L16.mlp.down_proj` 在干净 BF16 前向下呈现 `2,951×` 的惊人 SwiGLU 尖峰，但在真实 72 层 `NVFP4` 流形下仅 `17.9×`；强行平滑它反而使全网 Policy-KL 恶化 `+6% ~ +33%`。`min(outlier_bf16, outlier_live)` 双流形排序零额外前向即可将其前置剔除。

> *边界说明：以上为单随机种子（`seed=42`）成对对照（Step 0 存在 `63.0%–67.5%` 采样波动）。总耗时对比（`70.9m` vs `91.4m`，Rollout 快 `1.88×`）测自同一张物理 B200（宿主机 B）；当前 `hadamard-mlp-v1` 为 PyTorch FP32 蝶形算子，若换融合 CUDA 核可缩小单层旋转耗时，但 `72/72` 层永久变换税 vs `71/72` 层原生 `NVFP4` GEMM 的结构性优势不变。*

<img src="docs/assets/calibration-evidence-b200-nvfp4.png" alt="单卡 B200 Qwen3-8B 全 36 层完整 MLP NVFP4 真实校准证据报告（Step 1）：only_L2_down:power_of_two@a0.5 将留出集整模型策略 KL 降低 -62.7%。" width="1440">

*单卡 B200 真实校准证据界面（`Qwen3-8B` 全 36 层 MLP `NVFP4`，Step 1 留出集策略 KL `-62.7%`）——点击打开免 GPU 可交互的 [离线 HTML 报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)。*

<details>
<summary><b>早期 B200 实验归档（2026-11-29 → 2026-12-05：NVFP4 v1/v2、MXFP8 策略 KL vs L2、选择性 vs 局部校准）</b></summary>

- **2026-12-05（`NVFP4` v2 · 全 36 层 MLP 穷举校准基线）：**[中文报告](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) · [English](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html) —— 首次在 `78.3%` FLOPs 全 MLP 范围实现对 `Direct NVFP4` 的全面逆转（`88.5%` vs `86.0%`，Step 40 领先 `+14.5 pp`），抓出 `L16` `2,951×` BF16 幽灵尖峰并催生 v3 提速改造。
- **2026-12-05（`NVFP4` v1 · 12 层 `down_proj` 诊断实验）：**[中文报告](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md) · [English](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/report-nvfp4-selective-sq.html) —— 固定输入集 KL 探针定位出 `8.7%` FLOPs（`91.3%` BF16 缓冲）与 64-token 小 `select` 集导致 `all_fitted` 过拟合（`select -85.3%` / `heldout +52.3%`）的双重根因。
- **2026-12-04（`MXFP8` 策略 KL 门控复测）：**[中文报告](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.zh-CN.md) · [English](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md) · [HTML](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html) —— 将门控从欧氏 L2 切换为 `logits_metric="kl"` 后斩获 `-32.4%` 与 `-52.0%` 留出集策略 KL 下降（`92.5%` vs `direct_mxfp8` `91.0%`）。
- **2026-12-03（`MXFP8` 四组 L2 门控基准）：**[中文深度报告](docs/b200-qwen3-8b-4arms-report.zh-CN.md) · [English](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) · [HTML](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html) —— 实测揭示全词表 logits `Relative L2`（`-16.7%`）与策略分布 `KL`（`+95.2%`）的反向背离。
- **2026-12-02 & 2026-11-29（`Qwen3-1.7B` 机制闭环与改版前基线）：**[2026-12-02 深度分析](docs/b200-selective-calibration-report.zh-CN.md) · [2026-11-29 首轮基线](docs/experiments/2026-11-29-b200-calibration/README.zh-CN.md) · [实验价值与设计收获](docs/experiment-lessons.zh-CN.md)。

</details>

---

## 快速上手与 CLI 工作流

```bash
# 本地开发环境安装与全量单元测试（Python 3.12+）
uv sync
uv run pytest -q

# 免 GPU 生成合成演示数据并启动本地交互式看板
uv run qorerl demo-report --out /tmp/qorerl-demo
uv run qorerl inspect --run /tmp/qorerl-demo --port 8765
```

在 Blackwell GPU 环境中（详见 [B200 环境安装与锁版本说明](docs/b200-experiments.zh-CN.md)）：

```bash
# 1. 训练前校验 Megatron / TE 2.18 与 vLLM 原生低精度算子可用性
qorerl gpu-preflight --config config.json --role all --out preflight/

# 2. 启动带在线 Policy-KL 首步自校准与漂移哨兵的同步 GRPO 训练
qorerl train --config config.json --out runs/qwen3-8b-nvfp4

# （可选人工审核模式：检查 candidate.json 后批准并无缝续训）
qorerl train --config config.json --out runs/qwen3-8b-nvfp4-resumed \
  --resume runs/qwen3-8b-nvfp4/checkpoints/step-1 --accept-candidate <CANDIDATE_ID>

# 3. 实时查看逐层诊断看板或导出独立 HTML 量化质量准入报告
qorerl inspect --run runs/qwen3-8b-nvfp4 --view calibration --port 8765
qorerl report  --run runs/qwen3-8b-nvfp4 --view calibration --out calibration-report.html
```

---

## 已支持 Recipe 与下一阶段路线图

状态反映 **QoreRL 框架集成与原生 GPU 实测进度**（最近更新：**2026-12-08**）。

| Recipe / 核心能力 | 预设 ID | 当前状态 | 能力说明与文档 |
| --- | --- | --- | --- |
| **BF16 基准对照** | `bf16-baseline-v1` | 已有单卡 B200 实测（单种子） | 同条件标准 BF16 Megatron + vLLM 参照基线。[使用指南](docs/recipes/mxfp8-hadamard.zh-CN.md) |
| **原生 MXFP8 / NVFP4 直跑** | `mlp-down-v1` · `mlp-v1` | 已有单卡 B200 实测（单种子） | 支持局部 `down_proj` 或全 36 层完整 MLP（`gate_up_proj + down_proj`，`78.3%` FLOPs）；设 `precision: "nvfp4"` 启用原生 FP4。[环境要求](docs/ray-grpo.zh-CN.md#原生-nvfp4-需要什么) |
| **固定分块 Hadamard 旋转** | `hadamard-mlp-down-v1` · `hadamard-mlp-v1` | 已有单卡 B200 实测（单种子） | 训练与采样双端一致的随机符号分块 Walsh-Hadamard 旋转（`block_size=128`）。[使用指南](docs/recipes/mxfp8-hadamard.zh-CN.md) |
| **选择性 Policy-KL SmoothQuant + 漂移哨兵** | `smoothquant-mlp-down-v1` · `smoothquant-mlp-v1` | **默认推荐（`BF16 → NVFP4`）** · 已有 B200 实测 | 首步在线冷启动消峰、`min(bf16, live)` 幽灵尖峰过滤、两阶段粗到细精搜与 `<2s` 固定探针漂移哨兵。[架构设计](docs/smoothquant-selective-calibration.zh-CN.md) · [运行流程](docs/recipes/dynamic-smoothquant.zh-CN.md) |
| **独立白盒离线校准与静态权重折叠（`qorerl calibrate`）** | 计划中（`v0.2`） | 计划中 | 将稀疏 Policy-KL 缩放系数 100% 静态折叠进上游 `RMSNorm` / `up_proj` 权重，直接导出零侵入标准 HuggingFace 模型 + HTML 量化体检单，服务 `vLLM / SGLang / TRT-LLM` 4-bit 推理部署。 |
| **训推失配修正与长链多 Seed 正式基准** | 计划中（`v0.2`） | 计划中 | 引入 [Calibrated Clipping](https://arxiv.org/abs/2609.22870) / [TRIAGE](https://arxiv.org/abs/2610.07043) 修正 4-bit 固有训推概率偏移（`\|Δlog p\| ≈ 0.064`）与顽固单层动态混合精度回退；推进 `DAPO-Math-17k` 长思考链多种子验收。 |

<details>
<summary><b>扩展研究目录（持续跟踪评估的 15 项前沿低精度候选技术）</b></summary>

| 候选技术 | 类别 | 核心思路与参考文献 |
| --- | --- | --- |
| **可学习旋转（`SpinQuant` / `HARP`）** | 变换优化 | 学习正交旋转或以 Hadamard 初始化结构化变换（[SpinQuant](https://arxiv.org/abs/2405.16406)、[HARP](https://arxiv.org/abs/2605.29843)）。 |
| **TRIAGE** | RL 偏差修正 | 结合优势值与训推 `\|Δlog p\|` 为原生 W4A4 轨迹片段重加权（[TRIAGE](https://arxiv.org/abs/2610.07043)）。 |
| **FourSight（轨迹筛选）** | RL 数据过滤 | 筛除训练端评估下低概率 token 过多或连续出现的异常轨迹（[FourSight](https://arxiv.org/abs/2611.04887)）。 |
| **FourSight（稀疏 BF16 补偿）** | 混合算子 | 主体走 NVFP4，通过 SpliceGEMM 稀疏 BF16 分支保留高方差通道（[FourSight](https://arxiv.org/abs/2611.04887)）。 |
| **QUADS** | MoE 双端对齐 | 训练侧 W4A16 伪量化配合采样侧 W4A4 + FP4 残差补偿（[QUADS](https://arxiv.org/abs/2607.15810)）。 |
| **Quaff** | 动态缩放 | 利用离群通道位置稳定性，用动量机制跟踪幅值演化（[Quaff](https://arxiv.org/abs/2505.14742)）。 |
| **Smooth-SwiGLU** | 结构重缩放 | 在 `down_proj` 前成对重缩放 SwiGLU 激活抑制乘积尖峰（[FP8 万亿 Token 训练](https://arxiv.org/abs/2409.12517)）。 |
| **Attention 输出门控** | 结构改进 | 引入可学习头门控，减少靠极端残差 / attention sink 抑制更新的需求（[Quantizable Transformers](https://arxiv.org/abs/2306.12929)、[Gated Attention](https://arxiv.org/abs/2505.06708)）。 |
| **Clipped Softmax** | 注意力机制 | 允许注意力概率精确取零以支持空操作头（[Quantizable Transformers](https://arxiv.org/abs/2306.12929)）。 |
| **PreAffine / GatedNorm** | 归一化 | 提供显式重缩放机制，解耦残差 sink 与归一化表示调节（[Attention & Residual Sinks](https://arxiv.org/abs/2601.22966)）。 |
| **HALO** | 前反向旋转 | 在更广位置同时布置前向与反向 Hadamard 变换（[HALO](https://arxiv.org/abs/2501.02625)）。 |
| **Four Over Six** | NVFP4 量化器 | 自适应令每块峰值对齐 FP4 的 `4` 或 `6` 以降低截断误差（[Four Over Six](https://arxiv.org/abs/2512.02010)）。 |
| **Quartet II / MS-EDEN** | NVFP4 梯度 | 基于无偏微缩放量化改善 Blackwell 反向梯度估计（[Quartet II](https://proceedings.mlr.press/v306/panferov26a.html)、[NVFP4 配方比较](https://arxiv.org/abs/2610.24343)）。 |
| **可学习 NVFP4 块缩放** | QAT / QAD | 联合学习或微调每块权重量化 scale（[NVIDIA ModelOpt](https://nvidia.github.io/Model-Optimizer/announcements/20260916-scale-learning.html)）。 |
| **COAT** | 显存压缩 | 进一步量化优化器状态与反向保存激活（[COAT](https://arxiv.org/abs/2410.19313)）。 |

</details>

---

## 文档导航与参与开发

- **核心指南**：[Policy-KL 选择性校准架构设计](docs/smoothquant-selective-calibration.zh-CN.md) · [动态 SmoothQuant 运行指南](docs/recipes/dynamic-smoothquant.zh-CN.md) · [固定 Hadamard 指南](docs/recipes/mxfp8-hadamard.zh-CN.md) · [Recipe Insights 观测工具](docs/recipe-insights.zh-CN.md)
- **GPU 与设计原理**：[B200 实验手册](docs/b200-experiments.zh-CN.md) · [Ray GRPO 与原生 NVFP4 开发指南](docs/ray-grpo.zh-CN.md) · [实验价值与设计收获](docs/experiment-lessons.zh-CN.md) · [设计原则](design.zh-CN.md)
- **本地验证**：提交变更前请运行 `uv run ruff check qorerl tests` 与 `uv run pytest -q`。核心文档均提供中英文对照版本。
- **问题与交流**：欢迎通过 [GitHub Issues](https://github.com/wengeezhang/QoreRL/issues) 反馈问题、讨论设计与实验方案。
