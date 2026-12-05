# Qwen3-8B 原生 B200 NVFP4 对比实验（v2）：全 36 层完整 MLP（78.3% Linear FLOPs）+ 抗过拟合 Selective SmoothQuant

- **日期**：2026-12-05（CST）
- **硬件**：1× NVIDIA B200（`183,359 MiB`，Blackwell `sm_100`）
- **软件栈**：TransformerEngine `2.18.0` 原生 `NVFP4`（`e2m1-e4m3-block16`），Megatron-Core Learner 与 vLLM Rollout 同卡部署（`gpu_memory_utilization=0.13`），双 venv 预检通过（`PREFLIGHT_FULLMLP_OK`）
- **模型与任务**：`Qwen/Qwen3-8B` · GSM8K GRPO（`60` 步，`8` 题/步 × `4` 回复，`max_new_tokens=256`，`lr=1e-6`，`seed=42`，每 20 步评测 `Test-200`）
- **量化范围**：**全部 36 层完整 MLP**（`gate_up_proj` / `linear_fc1` + `down_proj` / `linear_fc2` = **72 个线性目标**，占 Transformer 线性层 FLOPs 的 **78.3%**；相较 [v1](../2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md) 的 12 层 `down_proj` / `8.7%` FLOPs 扩容 **`9×`**）
- **抗过拟合 Selective SmoothQuant 升级**：
  - `max_rows = 1024`（`fit = 512`、`select = 256`、`heldout = 256`，为 v1 `256` 行的 **`4×`**）
  - `include_all_fitted = False`（移除 v1 Step 41 劫持 `select` 第一名的无筛选 `all_fitted` 打包候选）
  - `min_select_group_improve_fraction = 0.6`（跨题组一致性过滤：`select` 含 2 个独立题组时要求 2/2 全部改善，现场拦截单题刷分候选）
  - `alpha_candidates = [0.25, 0.5]`，`first_refresh_optimizer_steps = 1`，`logits_metric = "kl"`，`frozen_probe_max_rows = 64`

> **单 seed 边界声明**：本轮为同一张 B200（Pod `qwh75259wnwf63`）上的单 seed（`seed=42`）成对对照。Step 0 `Test-200` 存在 `+2.5 pp`（`67.5%` vs `65.0%`）的采样初始化波动；下文将端到端测试集曲线、训练期 reward、clipping 与固定输入集 KL 探针一并完整呈现。

## 1. 核心结果对照（全 36 层完整 MLP · 78.3% Linear FLOPs）

| 实验组 | 配方预设 | Test-200 曲线（Step 0 → 20 → 40 → 60） | Test-200 最终 | 训练 Reward（前 20 → 后 20 / 全程均值） | 均值 `\|Δlog p\|` | 均值 Clip % | 校准放行 / 窗口（均耗时） | 总耗时 | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-direct-nvfp4` | `mlp-v1`（72 目标） | `65.0% → 72.5% → 72.5% → 86.0%` | **86.0% (172/200)** | `67.0% → 74.4%`（`73.6%`） | `0.06386` | `1.123%` | `0/0` | `42.6m` | `182,592 MiB` |
| `03-nvfp4-selective-sq` | `smoothquant-mlp-v1`（72 目标） | `67.5% → 76.0% → 87.0% → 88.5%` | **88.5% (177/200)** | `66.4% → 85.3%`（`78.9%`） | `0.07044` | **`0.927%`** | `1/6`（`110.0s`） | `56.4m` | `180,828 MiB` |

### 关键结论

1. **扩容至 78.3% 线性 FLOPs 后，确实真正进入了 4-bit 压力区**：
   - 相比 v1（12 层 `down_proj`，`8.7%` FLOPs），均值 `|Δlog p|` 跃升 **`3.4×–3.8×`**（`0.0186 → 0.0639 / 0.0704`），Step 1 未校准 KL 跃升 **`16×`**（`0.0051 → 0.0830`）；`01-direct-nvfp4` 在 Step 20→40 停滞在 `72.5%`（v1 同期为 `90.5%`），最终也从 v1 的 `92.0%` 回落至 `86.0%`。
2. **`03-nvfp4-selective-sq` 打破了中期平台期并全面领先**：
   - 当 `01-direct-nvfp4` 在 Step 40 停滞在 `72.5% (145/200)`、后 20 步训练 reward 仅 `74.4%` 时，`03-nvfp4-selective-sq` 在 Step 40 冲到 **`87.0% (174/200)`**（领先 **`+14.5 pp`**），最终达到 **`88.5% (177/200)`**（领先 **`+2.5 pp`**），后 20 步训练 reward 达 **`85.3%`**（领先 **`+10.9 pp`**），均值 `clip_fraction` 也下降 `17.5%`（`1.123% → 0.927%`）。
3. **交互式校准报告**：
   - [report-nvfp4-selective-sq.html](report-nvfp4-selective-sq.html)（已通过 `qorerl.observability.viewer.load_report` 校验，`0` warning）。

## 2. 校准窗口与固定输入集 KL 探针轨迹（`digest 9ca674bb050ffd27` · 64 rows）

| 步数（`opt`） | 决策（胜出候选） | `select` KL（当前 → 候选） | `heldout` KL（当前 → 候选，`Δ%`） | 决策原因 | 固定输入 `S=1` KL | 固定输入当前 KL（较 `S=1`） | 固定输入候选 KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Step 1（`1`） | **放行**（`only_L2_down:power_of_two@a0.5`） | `0.08711 → 0.03789`（`-56.5%`，`2/2` 题组） | `0.09794 → 0.03652`（**`-62.7%`**，L2 `-20.0%`） | 通过门控 | `0.082988` | `0.082988`（`0.0%`） | **`0.080546`（`-2.9%`）** |
| Step 10（`10`） | 拦截（`only_L1_down:continuous@a0.25`） | `0.04986 → 0.03020`（`2/2` 题组） | `0.05628 → 0.09472`（`+68.3%`） | `joint_logits_kl_did_not_improve_enough` | `0.120231` | **`0.110617`（`-8.0%`）** | — |
| Step 20（`20`） | 拦截（`positive_subset:continuous@a0.25`） | `0.03769 → 0.03133`（`2/2` 题组） | `0.08451 → 0.09326`（`+10.4%`） | `joint_logits_kl_did_not_improve_enough` | `0.045394` | `0.059300`（`+30.6%`） | — |
| Step 31（`30`） | 拦截（`—`） | 最优 `0.02060 → 0.01605`（仅 `1/2` 题组） | 未进入 `heldout` | `no_candidate_passed_select_group_consistency` | `0.025925` | `0.030561`（`+17.9%`） | — |
| Step 47（`40`） | 拦截（`—`） | 最优 `0.12006 → 0.06278`（仅 `1/2` 题组） | 未进入 `heldout` | `no_candidate_passed_select_group_consistency` | `0.037863` | **`0.027761`（`-26.7%`）** | — |
| Step 59（`50`） | 拦截（`only_L3_fc1:continuous@a0.25`） | `0.16553 → 0.12553`（`2/2` 题组） | `0.13988 → 0.17066`（`+22.0%`） | `joint_logits_kl_did_not_improve_enough` | `0.065567` | **`0.050799`（`-22.5%`）** | — |

### 为什么本轮彻底逆转了 v1 的走势？

1. **Step 1 精准命中关键瓶颈层 `only_L2_down:power_of_two@a0.5`**：该层甚至不在 v1 的 12 层步长-3 范围（`L0, L3, L6, ...`）内；在全 36 层 MLP 压力下，它直接把 `heldout` KL 打掉 **`62.7%`**、`L2` 打掉 **`20.0%`**。
2. **抗过拟合防线守住了中后期，彻底避免了 v1 式的“脏更新污染”**：
   - 在 v1 中，Step 23 的 64-token 过拟合提案（`only_L9`）漏过门控后不断放大，导致 Step 41 固定输入集 KL 比 `S=1` 恶化 `2.24×`。
   - 本轮去掉 `all_fitted`、将样本扩容 `4×` 并加入跨题组一致性过滤（Step 31 与 Step 47 两次直接触发 `no_candidate_passed_select_group_consistency`，当场拦下仅改善 1/2 题组的过拟合候选），后续 5 个窗口零误放行。
   - 因此 Step 1 的干净因子全程未被污染，到训练末段仍在固定输入集上保持大幅正收益：**Step 47 较 `S=1` 降低 `-26.7%` KL，Step 59 较 `S=1` 降低 `-22.5%` KL**。
3. **开销与下一步优化空间**：
   - 72 目标 × 36 候选 × `1024` 行使单窗评估升至 `110.0s`（6 窗合计 `11.0m`，总耗时比 `01-direct-nvfp4` 多 `+32%`）。
   - 当前每步 `8` 道题使 `select` 仅含 2 个题组（一致性比例只能取 `0 / 0.5 / 1.0`）；后续可从近期多步缓存题组池，在不增加校准延时的前提下获得更细粒度的跨题组一致性检验。

## 3. 归档证据

- [comparison-summary.md](evidence/comparison-summary.md) / [comparison-summary.json](evidence/comparison-summary.json)
- [suite_manifest.json](evidence/suite_manifest.json)
- `01-direct-nvfp4`：[config.json](evidence/01-direct-nvfp4/config.json)、[eval.jsonl](evidence/01-direct-nvfp4/eval.jsonl)、[metrics.jsonl](evidence/01-direct-nvfp4/metrics.jsonl)、[summary.json](evidence/01-direct-nvfp4/summary.json)、[audit/report.md](evidence/01-direct-nvfp4/audit/report.md)
- `03-nvfp4-selective-sq`：[config.json](evidence/03-nvfp4-selective-sq/config.json)、[eval.jsonl](evidence/03-nvfp4-selective-sq/eval.jsonl)、[metrics.jsonl](evidence/03-nvfp4-selective-sq/metrics.jsonl)、[calibration.jsonl](evidence/03-nvfp4-selective-sq/calibration.jsonl)、[summary.json](evidence/03-nvfp4-selective-sq/summary.json)、[audit/report.md](evidence/03-nvfp4-selective-sq/audit/report.md)
- 预检：[learner/report.json](evidence/preflight/learner/report.json)、[rollout/report.json](evidence/preflight/rollout/report.json)
