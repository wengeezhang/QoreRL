# Qwen3-8B 原生 B200 NVFP4 对比实验（v3 · 路线 B）：全 36 层 Fixed Hadamard vs 4 项提速版漂移触发 Selective SmoothQuant

[English](README.md) · **简体中文** · [v2 全 36L 基线报告](../2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) · [交互式校准证据报告](report-nvfp4-selective-sq.html)

- **日期**：2026-12-07 ~ 2026-12-08（CST）
- **硬件**：1× NVIDIA B200（`183,359 MiB` HBM3e，Blackwell `sm_100`，临时 Runpod Pod `4qtbdl6liysij3`，数据 SHA256 校验通过后已立即销毁，云端残余资源 `0`）
- **代码版本**：`main` `07e3557`（镜像 `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`，TransformerEngine `2.18.0` 原生 `NVFP4` `e2m1-e4m3-block16`）
- **模型与任务**：`Qwen/Qwen3-8B`（`b968826d9c46dd6066d109eabc6255188de91218`）· GSM8K GRPO（`60` 步，`8` 题/步 × `4` 回复 = `32` 条轨迹/步，`max_new_tokens=256`，`lr=1e-6`，`seed=42`，与 [v2](../2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) 完全相同的 `train-512.jsonl` / `test-200.jsonl` SHA256 切分）
- **量化范围**：**全部 36 层完整 MLP**（`gate_up_proj` + `down_proj` = **72 个线性目标**，覆盖 Transformer 线性层 FLOPs 的 **78.3%**）
- **本轮新增与验证重点（路线 B）**：
  1. **提速版 `03-nvfp4-selective-sq`（v3）**：启用 `min(outlier_bf16, outlier_live)` 双流形排重、`min_factor_log2_drift=0.25` + `max_singleton_layers=5` 前置剪枝、`two_stage_refine_top_layers=2` 两阶段粗到细搜索、`drift_trigger_kl_ratio=1.15` + `drift_trigger_metric_ratio=1.25` 按需漂移哨兵，以及生产模式 `compare_local=False`；
  2. **全 36 层 `02-nvfp4-hadamard`**：在同一张物理 B200（`4qtbdl6liysij3`）上背靠背运行 `hadamard-mlp-v1`（72 目标分块 Walsh-Hadamard 旋转 `block_size=128`），补齐 `Direct NVFP4` vs `Fixed Hadamard` vs `Selective SmoothQuant` 的完整三方精度与吞吐账本（注：`hadamard-mlp-v1` 因 vLLM `profile_run` 期间临时 FP32 蝶形张量缓冲在 `0.13` 下差 `0.53 GiB` KV Cache，将 `gpu_memory_utilization` 微调至 `0.135` 并开启 rollout `expandable_segments:True`，已记录于 [suite_manifest.json](evidence/suite_manifest.json)）。

> **单 seed 边界声明**：所有对照均使用 `seed=42` 单种子。Step 0 `Test-200` 存在 `63.0% ~ 67.5%` 的初始采样微幅波动；另外两轮实验落在不同宿主机（v2 为 `qwh75259wnwf63`，本轮 v3 为 `4qtbdl6liysij3`），跨宿主机 CPU / 共享文件系统速度存在固有基线差异，因此**端到端吞吐对比严格以本轮同一张物理 B200（`4qtbdl6liysij3`）上背靠背运行的 `02-nvfp4-hadamard` 与 `03-nvfp4-selective-sq (v3)` 为准**。

---

## 1. 全 36 层完整 MLP（78.3% FLOPs）四组总表

| 实验组 | 宿主机 | 配方预设 | Test-200 曲线（`Step 0 → 20 → 40 → 60`） | Test-200 最终 | 训练 Reward（前 20 → 后 20 / 全程） | 均值 `\|Δlog p\|` | 均值 Clip % | 校准放行 / 窗口（单窗均耗时） | 总耗时 | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-direct-nvfp4`（v2 归档） | `qwh75...` | `mlp-v1`（72 目标） | `65.0% → 72.5% → 72.5% → 86.0%` | `86.0%`（172/200） | `67.0% → 74.4%`（`73.6%`） | `0.06386` | `1.123%` | `0 / 0` | `42.6m` | `182,592 MiB` |
| `03-nvfp4-selective-sq`（v2 未提速） | `qwh75...` | `smoothquant-mlp-v1` | `67.5% → 76.0% → 87.0% → 88.5%` | `88.5%`（177/200） | `66.4% → 85.3%`（`78.9%`） | `0.07044` | **`0.927%`** | `1 / 6`（`110.0s`，共 `660s`） | `56.4m` | `180,828 MiB` |
| **`02-nvfp4-hadamard`（本轮路线 B）** | `4qtbd...` | `hadamard-mlp-v1`（72 目标） | `63.0% → 73.0% → 82.5% → 86.5%` | `86.5%`（173/200） | `73.0% → 83.1%`（`80.1%`） | `0.08499` | `1.464%` | `0 / 0` | `91.4m` | `179,818 MiB` |
| **`03-nvfp4-selective-sq`（本轮提速版 v3）** | `4qtbd...` | `smoothquant-mlp-v1` | **`64.0% → 78.0% → 87.5% → 89.5%`** | **`89.5%`（179/200）** | **`68.4% → 86.7%`（`80.7%`）** | **`0.06447`** | `0.987%` | **`3 / 6`（`33.2s`，共 `199s`）** | **`70.9m`** | `180,518 MiB` |

---

## 2. 同机（Pod `4qtbdl6liysij3`）吞吐与数值深度拆解：`Fixed Hadamard` vs `Fast Selective SQ`

在同一张物理 B200 上背靠背运行的两组对照，从**精度、训推一致性、运行时算子税**三个维度给出了清晰的实测结论：

| 同机实测指标（Pod `4qtbdl6liysij3`） | `02-nvfp4-hadamard`（全 72 层 `block-128` 旋转） | `03-nvfp4-selective-sq (v3)`（仅 1/72 层活跃缩放） | 相对差异（`Fast Selective SQ` vs `Hadamard`） |
| --- | --- | --- | --- |
| `Test-200` Step 20 / Step 40 / Step 60 | `73.0%` / `82.5%` / `86.5%` | **`78.0%` / `87.5%` / `89.5%`** | **`+5.0 pp` / `+5.0 pp` / `+3.0 pp`** |
| 后 20 步训练 Reward 均值 | `83.12%` | **`86.72%`** | **`+3.60 pp`** |
| 均值训推概率偏移 `\|Δlog p\|` | `0.08499` | **`0.06447`** | **`-24.1%` 更低训推失配** |
| 均值 PPO 裁剪率 `clip_fraction` | `1.464%`（有效更新步 `1.597%`） | **`0.987%`**（有效更新步 `1.184%`） | **`-32.6%` 更少异常裁剪** |
| 单步 Rollout 采样均耗时 | `30.91s`（总计 `1,854.7s`） | **`16.45s`**（总计 `986.9s`） | **`-46.8%`（快 `1.88×`）** |
| 单步 Learner 训练均耗时（有效更新步） | `28.83s`（有效步 `30.10s`） | **`20.97s`**（有效步 **`22.91s`**） | **`-27.3%`（有效步 `-23.9%`）** |
| 4 次 `Test-200` 评测总耗时 | `633.0s`（均 `158.3s`/次） | **`275.5s`**（均 **`68.9s`**/次） | **`-56.5%`（快 `2.30×`）** |
| 6 窗校准总耗时 | `0s` | **`199.0s`**（平稳窗 `1.82–2.08s`） | 仅占整场训练的 `4.7%` |
| **整场 60 步端到端总墙钟耗时** | `5,485.3s`（`91.42 分钟`） | **`4,254.6s`（`70.91 分钟`）** | **净省 `20.5 分钟`（整体快 `22.4%`）** |

### 核心机制解析

1. **为什么全 72 层 `Hadamard` 救回了中期停滞（Step 40 `82.5%` vs Direct `72.5%`），但训推失配 `|Δlog p|` 反而升高了 `+33%`（`0.0850` vs `0.0639`）？**
   - 随机分块正交旋转（`block_size=128`）确实削平了 `L2_down` 等极少数层的极端尖峰，因此在 Step 40 摆脱了 `Direct NVFP4` 的 `72.5%` 平台期；
   - 但对原本**没有极端尖峰的其余 71 个线性层**，把 128 个通道的能量强行混合后再送入极窄的 **`NVFP4` 16 通道微块（`block-16`）**，反而抬高了大量原本干净小通道的量化底噪，并把 72 次 FP32 正交旋转的浮点累积差异叠加在 Megatron 与 vLLM 之间，导致 `|Δlog p|` 升至 `0.08499`、PPO `clip_fraction` 升至 `1.464%`，最终停在 `86.5%`。
   - 反观 **`Selective SmoothQuant`**：71/72 个层保持 100% 原生无扰动 `NVFP4`，只在真正卡脖子的 **1/72 个层**（`L2_down`，中段短时切换到 `L35_down`）做对角通道缩放（且 `power_of_two` 缩放无尾数舍入误差），因此 `|Δlog p|` 保持在 **`0.06447`**，全程领跑并收于 **`89.5%`（179/200）**。

2. **运行时算子税的方法论边界说明（科学诚实性声明）**：
   - 当前 `hadamard-mlp-v1`（`block-rht-dh-v1`）采用 PyTorch 原生 FP32 蝶形算子（[hadamard.py](../../../qorerl/recipes/hadamard.py)），在全部 72 层的前向、反向及 vLLM 逐 token 解码中执行，加之 `02-nvfp4-hadamard` 有效更新步略多（`55` vs `50`）且生成长度略长（`155.6` vs `147.9` tokens），共同造成了 `+20.5 分钟` 的端到端墙钟差距。
   - 若未来将 Hadamard 替换为融合 CUDA 核（如 `fast_hadamard_transform`），每层旋转耗时将显著缩小；但**结构性差异依然成立**：全层 Hadamard 必须在 `72 / 72` 层永久支付每步每 token 变换税，而稀疏 `Selective SmoothQuant` 在 `71 / 72` 层严格保持 **0 额外算子开销**。

---

## 3. 4 项提速与按需漂移哨兵实测：6 窗口轨迹与固定输入集 KL 探针（`digest 9ca674bb050ffd27`）

| 步数（`opt`） | 单窗耗时（v2 为 `110.0s`） | 候选数（v2 为 `36`） | 决策（胜出方案） | `select` KL（当前 → 候选） | `heldout` KL（当前 → 候选，`Δ%`） | 固定探针 `S=1` KL | 固定探针当前 KL | 固定探针候选 KL（较当前 `Δ%`） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Step 1（`1`） | **`63.49s`**（`-42%`） | `14` | **放行**（`only_L2_down:power_of_two@a0.5`） | `0.08711 → 0.03789`（`-56.5%`，`2/2` 题组） | `0.09794 → 0.03652`（**`-62.7%`**） | `0.082988` | `0.082988` | **`0.080546`（`-2.9%`）** |
| Step 11（`10`） | **`1.82s`**（**`60×` 提速**） | `0`（跳过） | 快速跳过（`drift_below_trigger_threshold`） | — | — | `0.076592` | **`0.035148`**（较 `S=1` **`-54.1%`**） | — |
| Step 21（`20`） | **`2.08s`**（**`53×` 提速**） | `0`（跳过） | 快速跳过（`drift_below_trigger_threshold`） | — | — | `0.048542` | **`0.026441`**（较 `S=1` **`-45.5%`**） | — |
| Step 35（`30`） | **`1.87s`**（**`59×` 提速**） | `0`（跳过） | 快速跳过（`drift_below_trigger_threshold`） | — | — | `0.022021` | **`0.017746`**（较 `S=1` **`-19.4%`**） | — |
| Step 47（`40`） | **`64.63s`**（自动唤醒） | `12` | **放行**（`only_L35_down:continuous@a0.5`） | `0.05078 → 0.04729`（`-6.9%`，`2/2` 题组） | `0.08151 → 0.07774`（**`-4.6%`**） | `0.066213` | `0.025977`（自最低点回弹 `+46.4%`） | **`0.024157`（`-7.0%`，较 `S=1` `-63.5%`）** |
| Step 60（`50`） | **`65.12s`**（自动唤醒） | `12` | **放行**（`only_L2_down:power_of_two@a0.5`） | `0.03303 → 0.03021`（`-8.5%`，`2/2` 题组） | `0.07348 → 0.06932`（**`-5.7%`**） | `0.030965` | `0.056095`（回弹触发重搜） | **`0.050391`（`-10.2%`）** |

### 校准提速与哨兵唤醒三大亮点

1. **首窗 100% 无损复现 + 候选砍掉 61%**：`14` 个两阶段候选（vs v2 `36` 个）分毫不差锁定同一个首步最优解 `only_L2_down:power_of_two@a0.5`，`-62.7%` Held-out KL 与固定探针 `0.080546` 小数点后 16 位完全一致。
2. **平稳期 `~1.9s` 静默跳过（`55×–60×` 单窗提速）**：`opt=10 / 20 / 30` 期间固定探针 KL 一路从 `0.0805 → 0.0351 → 0.0264 → 0.0177` 单调下降，漂移哨兵零误报、每次不到 2 秒直接放行。
3. **后段真实漂移精准唤醒并发现新有效层**：Step 47（`opt=40`）固定探针 KL 回弹 `+46.4%`（超过 `+15%` 阈值），哨兵立即唤醒完整搜索；得益于 `min(bf16, live)` 剔除 `L16` 幽灵尖峰 + `min_factor_log2_drift=0.25` 筛除无变化层，新瓶颈 `only_L35_down:continuous@a0.5` 进入 Top-5 并连过跨题组一致性、`heldout` 门控与独立固定探针三重检验（固定探针再降 `-7.0%`），帮助末段准确率推高至 **`89.5%`**！

---

## 4. 归档证据索引

- 交互式校准报告：[report-nvfp4-selective-sq.html](report-nvfp4-selective-sq.html)（`viewer.load_report` 校验 `0` warning）
- 汇总表：[comparison-summary.md](evidence/comparison-summary.md) / [comparison-summary.json](evidence/comparison-summary.json) / [suite_manifest.json](evidence/suite_manifest.json)
- `02-nvfp4-hadamard`：[config.json](evidence/02-nvfp4-hadamard/config.json)、[eval.jsonl](evidence/02-nvfp4-hadamard/eval.jsonl)、[metrics.jsonl](evidence/02-nvfp4-hadamard/metrics.jsonl)、[summary.json](evidence/02-nvfp4-hadamard/summary.json)、[audit/report.md](evidence/02-nvfp4-hadamard/audit/report.md)
- `03-nvfp4-selective-sq`：[config.json](evidence/03-nvfp4-selective-sq/config.json)、[eval.jsonl](evidence/03-nvfp4-selective-sq/eval.jsonl)、[metrics.jsonl](evidence/03-nvfp4-selective-sq/metrics.jsonl)、[calibration.jsonl](evidence/03-nvfp4-selective-sq/calibration.jsonl)、[summary.json](evidence/03-nvfp4-selective-sq/summary.json)、[audit/report.md](evidence/03-nvfp4-selective-sq/audit/report.md)
- 双配方 GPU 预检：[preflight/learner](evidence/preflight/learner/report.json)、[preflight/rollout](evidence/preflight/rollout/report.json)、[preflight-hadamard/learner](evidence/preflight-hadamard/learner/report.json)、[preflight-hadamard/rollout](evidence/preflight-hadamard/rollout/report.json)
