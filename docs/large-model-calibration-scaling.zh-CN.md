# 超大模型（60+ 层）动态校准耗时推演与四级加速架构

在完成单卡 B200（`Qwen/Qwen3-1.7B`，28 层，4 个目标层）的选择性整模型校准实测后（详见 [B200 选择性校准阶段性报告](b200-selective-calibration-report.zh-CN.md)），一个直接面向生产的工程问题是：**当模型规模扩展至 60 层以上超大模型（如 32B～70B 级稠密模型，甚至全部 60 层均纳入校准范围）时，当前的 `selective + both` 评估流程是否会导致校准耗时过长？如何将单次校准控制在秒级？**

本文给出基于 B200 实测锚点的精确复杂度拆解、60 层大模型耗时外推，以及四项正交加速方案的设计与落地说明。

---

## 1. 现有候选复杂度澄清：严格线性 $O(K)$，而非指数爆炸 $2^K$

在 `selective` 校准策略（`qorerl/recipes/smoothquant_model.py`）中，`positive_subset` **并非枚举所有层子集**，而是每种因子模式（`continuous` 与 `power_of_two`）最多只构造 **1 个**聚合子集（即把单层测试中在 `select` 集优于当前基线的层合并评估一次）。

设进入本轮拟合且因子发生变化的待校准层数为 $K$，在同时开启 `factor_mode = "both"` 与 `compare_local = true` 时，未裁剪前的整模型重放轮数 $P(K)$ 关于 $K$ 严格线性增长：

$$P(K) = \underbrace{2}_{\text{BF16 参考 + 当前基线}} + \underbrace{1}_{\text{local 影子对照}} + \underbrace{2K}_{\text{单层 only\_L*}} + \underbrace{2}_{\text{positive\_subset}} + \underbrace{2}_{\text{all\_fitted}} = 2K + 7 \text{ 轮}$$

- **B200 实测锚点（`Qwen3-1.7B`，28 层，$K = 4$）**：
  单窗口共执行 `14` 轮重放（3 轮基准/对照 + 11 个有效候选），热态总耗时 **`3.92 ~ 4.14` 秒**（首窗口含 CUDA 内核首次编译/预热为 `6.07` 秒），折合**每轮 `_run_replay` 约 `0.28` 秒**。

---

## 2. 未优化代码在 60 层大模型（32B～70B）上的耗时外推

在未优化前的初版实现中，每轮 `_run_replay` 会以 **`batch_size = 1` 按条串行循环**重放窗口内的全部序列（含 `fit + select + heldout` 三个切分，约 5～10 条长度 ~160 的序列）。

当模型扩展到 **60 层（32B～70B 级，BF16 权重体量达 64～140 GB）** 时，单条短序列（$M \approx 160$）前向完全受限于 **HBM 权重重复读取带宽**与 **2.1 倍层数的算子启动开销**，单轮重放耗时将从 `0.28` 秒上升至 **`1.0 ~ 2.0` 秒**（若将校准预算扩至 8 题 `max_rows = 256`，单轮约 **`2.0 ~ 3.8` 秒**）：

| 60 层大模型使用场景 | 目标层数 $K$ | 未裁剪重放轮数 $2K+7$ | `max_rows=128`（4 题）外推耗时 | `max_rows=256`（8 题）外推耗时 | 工程评估 |
| --- | --- | --- | --- | --- | --- |
| **场景 A：仅校准最严重的 Top-8 离群层** | $K = 8$ | **23 轮** | 约 **`23 ~ 45` 秒** | 约 **`45 ~ 85` 秒** | 每 20 步暂停约 1 分钟，偏慢 |
| **场景 B：校准半数层（30 层）** | $K = 30$ | **67 轮** | 约 **`1.1 ~ 2.2` 分钟** | 约 **`2.2 ~ 4.2` 分钟** | 显著拖慢训练迭代 |
| **场景 C：60 层全量逐层校准** | $K = 60$ | **127 轮** | 约 **`2.1 ~ 4.2` 分钟** | 约 **`4.2 ~ 8.0` 分钟** | **不可接受**；若扩至 16 题 `max_rows=512` 将超过 10 分钟 |

---

## 3. 根因诊断与四级正交加速方案（综合提速 **15× ~ 40×**）

深入拆解耗时构成为何在 60 层模型上放大到数分钟，可以发现 **85%～95% 的计算属于可无损消除的工程冗余或前缀重复计算**。我们设计并落地以下四级正交加速提案：

### 提案 1：按需分阶段重放（`select`-only 初筛 + 唯一冠军 `heldout` 门控）—— **零算法改变，立省 ~4×**
- **原实现冗余**：初版为了在 `inspect` 计分板上同时展示“落选候选在 `heldout` 上的参考分”，对全部 $2K+4$ 个候选（60 层即 124 个候选）都完整重放了 **`fit`（占 50% 序列）+ `select`（占 25%）+ `heldout`（占 25%）**。但实际上：
  1. `fit` 序列仅在第 1 轮（BF16 参考抓 `X_bf16`）与第 2 轮（当前策略抓 `X_live`）需要执行；
  2. 所有候选初筛只需计算 **`select`（25% 序列）** 上的 logits；
  3. 只有 `select` 排名第 1 的**唯一胜出者（`winner`）**才需要计算 **`heldout`（25% 序列）** 上的 logits 与 KL 过最终门控！
- **收益**：候选评估阶段的 token 重放量直接削减 **75%**，且最终选出的候选、门控结论与更新产物 **100% 逐比特等价**（若调试小模型需要查看全量落选候选的 `heldout` 分数，可通过显式配置开关按需开启，默认走极速路径）。

### 提案 2：多序列 Padding 组批单次前向（Batched Replay Forward）—— **零算法改变，再省 3× ~ 5×**
- **原实现冗余**：`for tokens, shared in self.sequences` 每次以 `[1, seq_len]` 串行调用模型前向。对 70B 模型而言，串行跑 8 条 160 token 序列会把 140 GB 权重从 HBM 重复读取 8 遍，算术强度远低于 B200 的计算屋脊点（~280 FLOPs/Byte）。
- **加速机制**：在重放无激活捕获需求的纯评估阶段（`select` 初筛与 `heldout` 验收），将同一切分内的多条序列右侧对齐 padding（配合因果掩码，由于严格无 padding 混入有效前缀，因果位置输出保持不变）合并为单次 `[B, L_max]` 批量前向，一次权重读取即可并行算完整个切分的所有序列，消除 70%～85% 的权重带宽搬运与内核启动开销。

### 提案 3：单层候选前缀隐藏状态缓存与后缀子网重放（Prefix Hidden-State Caching）—— **60 层专属加速，再省 ~2×**
- **原实现冗余**：在评估单层候选 `only_L45`（仅修改第 45 层平滑因子 `S`）时，**第 `0 ~ 44` 层的权重、量化配置与输入跟当前基线完全一致**，从第 0 层 Embedding 重新计算前 45 层纯属重复劳动。
- **加速机制**：在执行当前策略基线对 `select` 序列的前向时，按层记录进入各 Transformer Block 前的输入隐藏状态（及配套的位置编码/掩码上下文）。评估修改最浅层为 $\ell_{\min}$ 的候选（尤其是单层候选 `only_L\ell`）时，直接从第 $\ell_{\min}$ 层的缓存输入起算，仅重放 **第 $\ell_{\min} \dots L-1$ 层 + Final Norm + LM Head**：
  - 测 `only_L59` 仅需跑 **1/60** 个模型；
  - 测 `only_L30` 仅需跑 **1/2** 个模型；
  - 对均匀分布的 60 层单层候选，平均前向层数直接减半（**省 50% 层计算**），而缓存 64～128 个 `select` 位置的隐藏状态仅占数十 MB 显存。

### 提案 4：基于“离群度 × 平滑因子漂移量”的活跃层 Top-$M$ 单层预筛（`max_singleton_layers`）—— **将 $O(K)$ 封顶为常数 $O(M)$**
- **算法洞察**：在 60 层大模型中，拟合全部 60 层的候选平滑因子 `S` 只需对已捕获的激活求通道极值，耗时不足 `20 ms`。真正需要做 `only_L*` 逐层隔离排查的，是当前窗口**激活离群严重且平滑因子发生显著相对漂移**（$\max_c |\log_2(S_{\text{new}, c} / S_{\text{old}, c})|$ 较大）的活跃层；其余变化极微弱的层无需逐一消耗整模型前向。
- **加速机制**：引入可配置的 `max_singleton_layers`（如设为 `8` 或 `12`；默认 `null` 表示不裁剪以保持小模型全量遍历）：
  - 当待校准层数 $K > M$ 时，按 **`outlier_score × 因子对数漂移幅度`** 选出最关键的 Top-$M$ 层执行 `only_L*` 单层评估与 `positive_subset` 组合，同时**完整保留包含全部 $K$ 层的 `all_fitted` 候选**参与同台竞选；
  - 这样既不丢失全层联合更新能力，又将单层搜索开销严格封顶在常数 $2M$ 次以内，彻底与模型总层数（60 层、80 层或 120 层）解耦。
  - 同时，日常大规模训练可关闭科研对照开关 `compare_local: false`，再省去 `local_shadow` 重放。

---

## 4. 优化前后耗时总账对比（以 60 层 70B 模型、`max_rows=256` 为例）

| 阶段方案 | 60 层全开 ($K=60$) 单次校准耗时 | 占每 20 步 RL 训练总时长比例 | 选优精度影响 |
| --- | --- | --- | --- |
| 原始未优化实现 | 约 **`4 ~ 8` 分钟** | 30% ～ 80%（严重阻塞） | 基准 |
| **落地提案 1 + 提案 2**（按需 `select` 重放 + 多序列组批前向） | 约 **`15 ~ 28` 秒** | ~3% | **零损等价（100% 相同候选结论）** |
| **叠加提案 3**（单层候选前缀隐藏状态缓存，跳过前 $\ell$ 层） | 约 **`8 ~ 15` 秒** | ~1.5% | **零损等价（纯跳过未改动前缀层）** |
| **叠加提案 4**（`max_singleton_layers = 10` + 保留 60 层 `all_fitted`） | 约 **`3 ~ 5` 秒** | **< 1%（几乎无感）** | 聚焦高漂移/高离群关键层，保留全层兜底 |

---

## 5. 代码落地位置与配置指南

上述四项加速提案已全部在主干落地，其中**提案 1、提案 2、提案 3 默认自动开启**（对所有现有配置零损提速），**提案 4（`max_singleton_layers`）** 可在大模型或多层全量校准时按需配置：

### 5.1 核心实现模块
- **`qorerl/recipes/calibration.py`（`CalibrationConfig`）**：
  - `evaluate_all_heldout: bool = False`（默认 `False`：初筛仅跑 `select` 切分，仅对第 1 名 `winner` 执行一次 `heldout` 门控；小模型调试若需全表 `heldout` 诊断分可设 `true`）；
  - `cache_prefix_activations: bool = True`（默认 `True`：在 `Current` 基线跑 `select / heldout` 批次时自动按需缓存候选边界层隐藏状态，后续候选跳过未改动的前缀层 `0 .. start_layer - 1`，校准结束时在 `finally` 中立即释放显存）；
  - `max_singleton_layers: int | None = None`（默认 `None` 全测；设为正整数 $M$ 时按 `outlier_score * max_abs_log2_drift` 选取 Top-$M$ 活跃层做单层拆解，同时完整保留全 $K$ 层的 `all_fitted` 候选）。
- **`qorerl/engines/calibration_replay.py`（`CalibrationReplay.run_selective`）**：
  - 将 `select` 与 `heldout` 切分各自组装为右侧对齐的二维 `[B, S_max]` 批量前向，彻底消除 `batch_size = 1` 逐序列重复读权重的瓶颈；
  - 同时支持 `Megatron`（`decoder.layers` 关键字参数元组输出契约）与本地 `TestLM` 的前缀隐藏状态捕获与后缀子网重放。
- **`qorerl/recipes/smoothquant_model.py`**：
  - 在第 1 轮 BF16 激活捕获后提前完成双模式因子拟合与 `singleton_targets` 预筛，精准计算需缓存的最小边界层集合（将显存开销严格限制在 $O(M)$ 个边界张量内），并执行两阶段 `select → winner heldout` 门控。
- **`qorerl/observability/calibration.py` 与 `calibration.html`**：
  - 兼容校验 `select`-only 落选候选（`heldout_relative_l2: null`）与历史全量日志，并在 `inspect` 界面清晰标注 `Skipped (select-only)` 与 `Pruned (top-M filter)`。

### 5.2 面向 60+ 层大模型的推荐配置示例

```json
{
  "prompts_per_step": 8,
  "recipe_calibration": {
    "refresh_every_optimizer_steps": 20,
    "discover_outliers": true,
    "approval": "manual",
    "evaluation_scope": "model_logits",
    "sampling_strategy": "balanced",
    "candidate_strategy": "selective",
    "factor_mode": "both",
    "max_rows": 256,
    "max_singleton_layers": 10,
    "compare_local": false,
    "evaluate_all_heldout": false,
    "cache_prefix_activations": true,
    "min_relative_improvement": 0.01
  }
}
```
