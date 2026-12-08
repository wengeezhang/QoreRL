# SmoothQuant 动态校准改版前后对比分析：从全层捆绑到选择性整模型校准与同台观测

[English](smoothquant-selective-calibration.md) · **简体中文**

编写日期：2026-12-02（2026-12-03 增补 8B 四组实验边界；2026-12-04 升级为 **Policy-KL 选拔与门控方案**；2026-12-07 增补原生 B200 `NVFP4` v1/v2 全 36 层完整 MLP 实测、固定输入集 KL 探针、SwiGLU 幽灵尖峰 `min(bf16, live)` 排重与 4 项校准提速改造）。本文梳理 QoreRL 动态 SmoothQuant 校准在 B200 原生实验暴露出的核心瓶颈、底层概念（`row` vs `sample`、`X_live` vs `X_bf16`、$2^k$ 无损尾数缩放），以及最新 `logits_metric="kl"` 选择性整模型方案的完整机制、代码映射与方法论边界。

---

## 1. 背景与动机：为什么原版校准在 B200 上没能闭环？

在 2026-11-29 的 B200 原生实验中（Qwen3-1.7B，第 `[7, 15, 20, 25]` 层 `mlp.down_proj` 开启 MXFP8，其中 `[7, 15, 20]` 初始启用全 `1` 的 SmoothQuant，允许向第 `25` 层扩展），跨恢复共运行 10 个批次、7 次真实优化器更新，触发了 Step 5、7、9 三次整模型校准评估，但**三次候选全部因整模型误差变大而被拒绝（全程 `0` 次 `applied`）**。

将事后诊断（[step-000005/result.json](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000005/result.json)、[step-000007/result.json](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000007/result.json)、[step-000009/result.json](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000009/result.json)）中的**三种误差**对齐到同一张表中（均为相对对应 BF16 参考的 Relative L2，越低越好，负百分比代表改善，`alpha = 0.5`）：

| 窗口（实际更新数） | 层（动作 · Outlier） | ① 局部算子 MXFP8 误差 (`local`) | ② 只改该层的整模型 Logits 误差 (`only_L*`) | ③ 4 层全改的整模型 Logits 误差 (`joint`) |
| --- | --- | ---: | ---: | ---: |
| **Step 5**（2 次） | **L7**（refresh · `46.71`） | `0.037043 → 0.036955`（`-0.24%`） | `0.018939 → 0.018370`（**`-3.01%`**） | `0.018939 → 0.019097`（`+0.84%`） |
| **Step 5**（2 次） | **L15**（refresh · `11.64`） | `0.037023 → 0.036802`（`-0.60%`） | `0.018939 → 0.019091`（`+0.80%`） | 同上（`+0.84%`） |
| **Step 5**（2 次） | **L20**（refresh · `33.65`） | `0.035148 → 0.035308`（`+0.46%`） | `0.018939 → 0.019007`（`+0.36%`） | 同上（`+0.84%`） |
| **Step 5**（2 次） | **L25**（activate · `36.28`） | `0.030966 → 0.031297`（`+1.07%`） | `0.018939 → 0.019329`（`+2.06%`） | 同上（`+0.84%`） |
| **Step 7**（4 次） | **L7**（refresh · `50.49`） | `0.035986 → 0.035981`（`-0.01%`） | `0.021743 → 0.021891`（`+0.68%`） | `0.021743 → 0.022866`（`+5.16%`） |
| **Step 7**（4 次） | **L15**（refresh · `12.92`） | `0.036823 → 0.036717`（`-0.29%`） | `0.021743 → 0.022384`（`+2.95%`） | 同上（`+5.16%`） |
| **Step 7**（4 次） | **L20**（refresh · `27.48`） | `0.034996 → 0.034867`（`-0.37%`） | `0.021743 → 0.021471`（**`-1.25%`**） | 同上（`+5.16%`） |
| **Step 7**（4 次） | **L25**（activate · `29.66`） | `0.030983 → 0.031282`（**`+0.96%`**） | `0.021743 → 0.020364`（**`-6.34%`**） | 同上（`+5.16%`） |
| **Step 9**（6 次） | **L7**（refresh · `51.53`） | `0.036252 → 0.037045`（`+2.19%`） | `0.023027 → 0.030681`（`+33.24%`） | `0.023027 → 0.029847`（`+29.62%`） |
| **Step 9**（6 次） | **L15**（refresh · `11.98`） | `0.036560 → 0.036430`（`-0.36%`） | `0.023027 → 0.026232`（`+13.92%`） | 同上（`+29.62%`） |
| **Step 9**（6 次） | **L20**（refresh · `35.98`） | `0.034605 → 0.035467`（`+2.49%`） | `0.023027 → 0.024526`（`+6.51%`） | 同上（`+29.62%`） |
| **Step 9**（6 次） | **L25**（activate · `44.65`） | `0.030714 → 0.030714`（`-0.00%`） | `0.023027 → 0.024126`（`+4.77%`） | 同上（`+29.62%`） |

这张表直接暴露了原版设计与观测链路的四个核心问题：

1. **单层局部误差（第 ① 列）与整模型最终误差（第 ② 列）方向经常相反**：
   - 例如 Step 7 的 **L25** 在单层局部 MXFP8 上误差变大了 `+0.96%`，单独装进整模型却让最终词表 logits 误差大幅下降 **`-6.34%`**；反过来 Step 7 的 L15 局部误差微降 `-0.29%`，装进整模型反而让最终 logits 恶化 `+2.95%`。局部算子 L2 看不到残差流叠加后下游层对不同通道误差方向的放大或抵消，不能单独充当最终发布裁判。
2. **原版 `model_logits` 强行“全层捆绑（All-or-nothing）”埋没了有效单层候选**：
   - 第 ② 列里原本有 3 个单层候选超过 `1%` 改善门槛（Step 5 `only_L7` `-3.01%`、Step 7 `only_L20` `-1.25%`、Step 7 `only_L25` `-6.34%`），但原版把所有超过 outlier 阈值的层强行绑成第 ③ 列的 4 层整包，全部被负向层拖垮拒绝。
3. **非 $2^k$ 实数平滑因子在 BF16 下引入了可观的尾数截断税**：
   - 每改一层非 $2^k$ 的 `S` 会引入约 `0.3%` 的纯 BF16 变换误差，4 层叠加即使不开 MXFP8 也会使整模型 logits 偏离 `1.36% ~ 1.64%`。
4. **`qorerl inspect` 展示割裂且缺乏采样覆盖可见性**：
   - 原版跑 `model_logits` 时逐层误差列全为 `null`（页面显示 `—`），既看不到 `local` 与 `model_logits` 在同一窗口下的分歧，也看不出 `max_rows = 128` 预算其实全耗在了第 1 道题的题干（prompt）上。

---

## 2. 核心底层概念对齐

### 2.1 “1 行（row）” vs “1 个样本（sample）”

在 QoreRL 校准代码中，**1 行（row）指的是 1 个 token 位置的激活向量 `[1, hidden_dim]`，而不是 1 条完整的问答样本（sample）**。

`max_rows = 128` 是**整个校准窗口跨全 batch 的总 token 预算**，不是每条样本各取 128 个 token。以 B200 Step 9 为例：该 batch 共有 4 道题 × 4 个回答 = 16 条样本，但第 1 条样本光是题干（prompt）就长达 126 个 token：

```text
【原版顺序截取：第 1 个样本（题 0 · 回答 0）】总长 300+ 个 token：
┌─────────────────────────┬───────────────────────────┬──────────────────┐
│ token 0 ~ 63 (共64个词) │ token 64 ~ 127 (共64个词) │ token 128 往后... │
│   全是这道题的前半段题干  │ 62个后半段题干 + 2个回答词 │   直接被丢弃！    │
└───────────┬─────────────┴─────────────┬─────────────┴──────────────────┘
            ▼                           ▼
     前 64 行拿去做 fit           后 64 行拿去做 heldout

【第 2 ~ 16 个样本（包括题 1、题 2、题 3 的所有样本）】：
  ──► 因为 128 个 token 总预算在第 1 个样本内就耗尽，后面 15 个样本完全未被采样。
```

### 2.2 三个核心张量：`X_live`、`X_bf16`、`Z_bf16`

以目标层 `[7, 15, 20, 25]` 开启 MXFP8 为例，区分单层输出（hidden 维度 `[rows, hidden_size]`）与整模型最终输出头之后的词表分数 **`Z`（logits，维度 `[rows, vocab_size]`）**：

- **`X_live`（真实量化路径下的层输入激活）**：保持 7、15、20、25 层的 **MXFP8 量化开启**（即线上训练/采样的真实运行状态），在前向到达目标层 `down_proj` 自身平滑变换前抓下的输入。例如第 25 层的 `X_live` 已经包含了上游第 7、15、20 层 MXFP8 量化带来的分布偏移。`evaluation_scope: "local"` 采集的就是 `X_live`。
- **`X_bf16`（临时回退纯 BF16 路径下的层输入激活）**：把全部低精度目标层**临时切回原版 BF16 算子**跑整模型前向时，在各目标层入口抓下的输入，不含上游量化影响。
- **`Z_bf16`（整模型纯 BF16 最终词表参考 logits）**：上述纯 BF16 整模型前向到达 `lm_head` 后的词表输出，用作衡量当前低精度方案与各候选方案整模型保真度的黄金参考。

*(注：评估单层候选如 `only_L25` 时，并非把另外三层退回 BF16，而是让 L7、L15、L20 保持当前的 MXFP8 状态不变，仅给 L25 装上新拟合的 `S_25` 跑完整模型，再将最终词表输出与 `Z_bf16` 对比。)*

### 2.3 为什么 2 的整数次幂平滑因子（$S = 2^k$）没有 BF16 舍入误差？

按 IEEE-754 标准，规格化二进制浮点数由符号位 $S_{\text{sign}}$、$e$ 位无符号指数域 $E$、$m$ 位无符号尾数整数 $M$ 三段组成（BF16 中 $e = 8, \text{bias} = 127, m = 7$）：

$$v = (-1)^{S_{\text{sign}}} \times 2^{E - \text{bias}} \times \left(1 + \frac{M}{2^m}\right) = (-1)^{S_{\text{sign}}} \times (1.\underbrace{b_1 b_2 \dots b_m}_{m\text{ 位二进制尾数}})_2 \times 2^{E - \text{bias}}$$

其中下标 `2` 表示括号内为二进制小数（小数点后第 $i$ 位权重为 $2^{-i}$；例如当 BF16 的 $m=7, M=7$ 时，左边补零凑满 7 位二进制即 `(1.0000111)_2 = 1 + 7/128 = 1.0546875`；十进制 `3.0` 对应 $E=128, M=64$，即 `(1.1000000)_2 × 2^1 = 1.5 × 2 = 3.0`）。

在 [qorerl/recipes/state.py](../qorerl/recipes/state.py) 中，平滑变换先在 FP32 下计算再转回 BF16：

```python
x_smooth = (x / S).to(torch.bfloat16)
w_smooth = (w * S).to(torch.bfloat16)
```

- **当 $S$ 是普通实数（如 `3.0` 或 `3.1803`）时**：相除/相乘会产生超过 7 位的有效二进制尾数（如 `1.0 / 3.0` 在二进制下是无限循环小数 `(1.010101...)_2 × 2^{-2}`，因为 $2^7 = 128$ 除不尽 $3$），转回 BF16 时必须把第 7 位之后的尾数四舍五入截断，导致 $(x/S)_{\text{bf16}} \cdot (w \cdot S)_{\text{bf16}} \neq x \cdot w$。
- **当 $S = 2^k$（$k \in \mathbb{Z}$）时**：尾数整数 **`M` 一个比特都不用动**，硬件效果等价于仅把指数段 `E` 改为 `E - k` 和 `E + k`（只要仍在规格化指数范围 $[-126, +127]$ 内，常规平滑系数 $k \in [-1, 6]$ 远在安全区内）。转回 BF16 零截断，内积时 $(-k) + (+k) = 0$ 精确抵消，纯 BF16 对照误差恒为 **`0`**；同时因为不同通道 $j$ 使用不同的 $2^{k_j}$，依然能重排 32 元素 MXFP8 块内的动态范围。

---

## 3. 改版前 vs 改版后机制对比

### 3.1 改版前：原版 `local` 与原版 `model_logits`

- **原版 `evaluation_scope: "local"`**：不回退 BF16，顺序采 128 个 token 的 `X_live`，对半切成 `fit`（前 64 行）和 `heldout`（后 64 行）；逐层独立比较单层 `mxfp8_linear` 相对本层 `F.linear` 的输出误差，把单层改善达标的层直接打包输出，不测整模型最终词表 logits。
- **原版 `evaluation_scope: "model_logits"`**：
  1. 顺序采 128 个 token，对半切成 `fit`（前 64 行）和 `heldout`（后 64 行）；
  2. 第 1 遍纯 BF16 前向：抓前 64 行 `X_bf16` 给所有超阈值层拟合连续实数 `S`，存后 64 行标准答案 `Z_bf16`；
  3. 第 2 遍当前量化模型前向：算后 64 行基线 `Z_current` 相对 `Z_bf16` 的误差；
  4. 第 3 遍候选前向：**把所有拟合层强行绑成一包**算 `Z_candidate` 误差，不达标则整包拒绝。

### 3.2 改版后：正交配置开关与 Policy-KL 选拔/门控升级

在保持向后兼容的前提下，2026-12-04 起 **`logits_metric` 默认切为 `"kl"`**（提交 `f979e66`、`df40902`），以解决 2026-12-03 实测暴露出的全词表欧氏 `L2` 与策略分布 `KL` 反向变动问题（`"relative_l2"` 仍保留为显式可选项）：

| 配置字段 | 可选值（粗体为默认） | 解决的问题与运行机制 |
| --- | --- | --- |
| `logits_metric` | **`"kl"`** \| `"relative_l2"` | 指定 `model_logits` 路径下用于 `select` 排序、`positive_subset` 组装与锁定 `heldout` 验收门控的主目标函数。`"kl"` 直接优化 softmax 策略分布散度 $\mathrm{KL}(P_{\text{bf16}} \,\|\, P_{\text{cand}})$（单位 nats）；`"relative_l2"` 使用全词表欧氏相对 L2。两个指标均会同时落盘留痕。 |
| `max_logits_kl` | **`null`** \| `float > 0` | 可选的留出集候选 `KL(P_bf16 \|\| P_cand)` 绝对上限（仅适用于 `model_logits`，与 `max_logits_relative_l2` 对偶）。 |
| `sampling_strategy` | **`"prefix"`** \| `"balanced"` | `"balanced"` 将 `max_rows` 预算按不同题目 `group_id` 水位均衡平分，且每题优先截取模型生成的 **response 区域**（保留完整题干前向以维持正确因果注意力，但仅将回答位置计入采样窗口），解决第 1 题题干独吞预算的问题。 |
| `candidate_strategy` | **`"all"`** \| `"selective"` | `"selective"` 将数据按独立题组切成互不重叠的三段（`fit` 拟合集 / `select` 半决赛选拔集 / `heldout` 决赛验收集）；枚举各单层 `only_L*`、正向单层并集 `positive_subset` 与全层 `all_fitted`，**严格只在 `select` 上按 `logits_metric` 选出唯一冠军 `winner`，再送入锁定的 `heldout` 做一次性门控验收**，既救回单层有效候选，又杜绝在验收集上挑赢家。 |
| `factor_mode` | **`"continuous"`** \| `"power_of_two"` \| `"both"` | 支持只用连续实数 `S`、只用无尾数舍入损耗的 $2^k$ `S`，或在 `"selective"` 下开启 `"both"` 让两类因子一并进入 `select` 池同场竞选。 |
| `compare_local` | **`false`** \| `true` | **方案 B 影子对照（仅记录证据，不改变主训练决策）**：利用第 2 遍基线前向零额外整模型开销抓下的真实 `X_live`，运行原版 `local` 校准，并将 `local` 挑出的层组合放到同一个 `heldout` 整模型参考 `Z_bf16` 下测算真实得分。生产 B200 脚本默认关闭（`--compare-local` 按需开启）。 |
| `alpha_candidates` | **`null`** \| `tuple[float, ...]` | 多 `alpha` 候选网格（如 `(0.25, 0.5)`），一并进入 `selective` 选拔池，让更温和的 4-bit 迁移指数与 `0.5` 同场竞争。 |
| `first_refresh_optimizer_steps` | **`null`** \| `int ≥ 1` | 可选的早期首次校准触发步数（如第 `1` 次更新即触发首窗），之后再按 `refresh_every_optimizer_steps` 周期检查，第一时间捕获 Step 1 的 4-bit 瓶颈层。 |
| `frozen_probe_max_rows` | **`0`** \| `int > 0` | 锁定一套跨全训练窗口不变的 `N` 行固定输入集探针（如 `64` 行），在不干预门控的前提下剥离“纯权重漂移（`S=1` KL）”与“平滑因子老化（`current` KL）”。 |
| `include_all_fitted` | **`true`** \| `false` | 设为 `false` 时从 `select` 池移除无筛选全量捆绑的 `all_fitted` 候选，消除 NVFP4 v1 Step 41 中暴露的头号小样本过拟合源。 |
| `min_select_group_improve_fraction` | **`0.0`** \| `float ∈ [0, 1]` | `select` 内部跨题组一致性过滤：要求胜出候选至少在该比例（如 `0.6`）的独立题组上同步改善，零额外前向拦截单题刷分候选。 |
| `min_factor_log2_drift` | **`0.0`** \| `float ≥ 0` | 前置低变化剪枝：在 Top-M 排序前直接剔除 `max(\|log2(factor / current)\|)` 低于阈值（如 `0.25`，最大通道变动 `<19%`）的层；排序采用 `min(outlier_bf16, outlier_live) × log2-drift` 同步压掉 BF16 幽灵尖峰。 |
| `two_stage_refine_top_layers` | **`null`** \| `int ≥ 1` | 两阶段粗到细精搜：第一阶段只用主规格（`power_of_two@alpha`）扫完 Top-M；第二阶段只对前 `K`（如 `2`）个胜出层展开其余 `factor_mode` / `alpha_candidates`，单层候选前向约砍掉 `3×`。 |
| `drift_trigger_kl_ratio` / `drift_trigger_metric_ratio` | **`null`** \| `float ≥ 1.0` | 第 1 窗后的按需漂移触发器：在线零开销盯紧 `abs_log_ratio_mean` / `clip_fraction`（抬升 `≥ ratio` 如 `1.25` 强制刷新），否则先跑 `<1s` 的 64 行固定探针——若 `cur_kl < running_min_kl × ratio`（如 `1.15`）直接快跳整窗搜索。 |

此外，当采用自动审批模式（`approval="auto"` 且 `save_learner_weights=false`，提交 `980edb8`）时，校准边界会跳过写入约 98 GB 的 `learner.pt` 审查权重（仅 `approval="manual"` 暂停续训时落盘），使 `Qwen3-8B` 60 步套件磁盘占用压至 `26 MB`、端到端耗时控制在 `Direct MXFP8` 的 `+2.1 分钟`（`+4.6%`）以内。

### 3.3 改版后 `smoothquant_model.prepare_candidate` 完整执行流

![选择性整模型 SmoothQuant 校准：跨题回答采样、三段独立切分、真 local 影子对照与 select/heldout 两阶段选优门控](assets/social/smoothquant-calibration/selective-model-logits.zh-CN.png)

*图 1：升级后的选择性整模型 SmoothQuant 校准全景流。同一批轨迹按独立题组拆为 `fit / select / heldout` 三份互斥数据，既避免首题题干独吞预算，又支持单层/正向子集/全层双因子模式竞选与一次性无偏门控。[SVG 源文件](assets/social/smoothquant-calibration/selective-model-logits.zh-CN.svg)。*

对应的代码执行步序拆解如下：

```text
输入：当前刚训练完的 1 个 batch（例如 4 道题：题 0, 1, 2, 3）
 │
 ├─► [1. 采样与切分] (calibration_replay.py)
 │     balanced 抽样 → 题 0,1 归 fit ｜ 题 2 归 select ｜ 题 3 归 heldout
 │     同时统计每段包含的题目组数、prompt 行数与 response 行数写入 coverage
 │
 ├─► [2. 第 1 遍整模型前向：纯 BF16]
 │     拿到：各层的 X_bf16（题 0,1） + 标准答案 Z_bf16（题 2 select & 题 3 heldout）
 │
 ├─► [3. 第 2 遍整模型前向：当前量化模型]
 │     拿到：当前基线误差 current_l2 / current_kl（题 2 & 题 3）
 │     若 compare_local=true，顺手零额外前向抓出各层真实的 X_live
 │
 ├─► [4. 若 compare_local=true：真 local 影子对照] (只记日志，不干预正式决策)
 │     用 X_live(题0,1) 拟合 S_local → 按题 2 的【单层算子误差】选层
 │     → 若选出非空层组合，补跑 1 次重放测其在【题 3 Z_bf16】上的整模型 L2 与 KL
 │
 └─► [5. model_logits 正式选优与门控]
       ├─ (a) 用 X_bf16(题0,1) 拟合各层 S（按 factor_mode 生成 continuous / power_of_two）
       ├─ (b) 若 candidate_strategy == "selective"：
       │        评估 [各单层 only_L* / 正向子集 positive_subset / 全层 all_fitted]
       │        严格只按【题 2 select】上的主指标（`logits_metric`，默认 `kl`）选出唯一冠军 winner
       └─ (c) 拿唯一 winner 在锁定的【题 3 heldout】上对比 Z_bf16：
                主指标降幅 ≥ min_relative_improvement 且未超上限？
                  ├── 是 ──► 仅打包 winner 所含层生成正式候选（进入 awaiting_review / applied）
                  └── 否 ──► 拒绝，保持当前模型不变（绝不反悔去换题 3 上分更高的落选候选）
```

---

## 4. 代码入口、`inspect` 展示升级与复现命令

### 4.1 修改与新增的文件映射

| 模块职责 | 文件路径 |
| --- | --- |
| 校准配置项与参数校验 | [qorerl/recipes/calibration.py](../qorerl/recipes/calibration.py) |
| 跨题均衡水位采样 | [qorerl/engines/single_rank_learner.py](../qorerl/engines/single_rank_learner.py)（`calibration_sequences`） |
| `fit / select / heldout` 独立切分与覆盖统计 | [qorerl/engines/calibration_replay.py](../qorerl/engines/calibration_replay.py)（`CalibrationReplay`、`_assign_splits`） |
| $2^k$ 因子拟合、选择性搜索、KL 与 `local_shadow` | [qorerl/recipes/smoothquant.py](../qorerl/recipes/smoothquant.py)、[qorerl/recipes/smoothquant_model.py](../qorerl/recipes/smoothquant_model.py) |
| 日志校验（含防伪造 `select` 门控检查）与同屏可视化 | [qorerl/observability/calibration.py](../qorerl/observability/calibration.py)、[qorerl/observability/calibration.html](../qorerl/observability/calibration.html) |
| CPU / 单卡 GPU 示例配置 | [configs/grpo_cpu_smoothquant_selective.json](../configs/grpo_cpu_smoothquant_selective.json)、[configs/grpo_single_gpu_smoothquant_selective.json](../configs/grpo_single_gpu_smoothquant_selective.json) |
| 单元与端到端 Ray 工作流测试 | [tests/test_model_calibration.py](../tests/test_model_calibration.py)、[tests/test_calibration_viewer.py](../tests/test_calibration_viewer.py)、[tests/test_calibration_workflow.py](../tests/test_calibration_workflow.py) |

### 4.2 `qorerl inspect` 页面新增的同屏视图

当运行记录包含 `selective` 或 `local_shadow` 字段时，`inspect` 页面及导出的离线 HTML / SVG / PNG 会自动呈现（打开历史 B200 日志则保持原版展示，零警告兼容）：

1. **顶部摘要卡**：同时展示 `heldout` 整模型 logits L2 变化与 **KL 变化**、`model_logits` 与 `local_shadow` 各自选中的层数及留出表现、`select` 胜出候选名称，以及按题切分的采样覆盖度（`prompt_groups`、各段 `prompt / response` 行数）。
2. **左侧主对比柱状图**：在同一条 `heldout` 整模型参考基准虚线下，并排绘制 `Current`（灰）、`True local shadow`（琥珀色）、`★ Selected` 胜出模型候选（青色）与其余落选单层/全层候选（浅蓝灰）。
3. **逐层离群值与单层 Logits 对照表（`Per-layer outliers & single-layer logits KL/L2 comparison`）**：显式区分投影名称（`L1 down` / `L1 fc1`），并列 `Action · BF16 outlier`、**`① Local layer error (X_live)`**、**`② Only-this-layer select KL/logits`**、**`③ Only-this-layer held-out KL/logits`** 与最终入选状态；存在 Top-M 剪枝层时默认仅展示实际参与评估的 Top-M 目标，并在表格上方提供 **`Show all N layers`** 一键展开/收起切换按钮。
4. **候选方案横向对比表（`Candidate comparison (select & held-out splits)`）与跨段历史**：按 `Candidate (select rank)` 完整列出基线、可选 `local` 影子提案及所有单层/组合候选在 `select` 与 `heldout` 上的 L2/KL 得分，支持跨段点击回看。

### 4.3 本地 CPU 一键复现与查看命令

```bash
# 1. 训练第 1 步触发选择性校准，生成候选并暂停等待审核
uv run qorerl train \
  --config configs/grpo_cpu_smoothquant_selective.json \
  --out results/selective-demo/paused

# 2. 读取待审检查点与候选 ID，批准发布并继续训练到第 3 步
CP=$(uv run python -c 'import json; print(json.load(open("results/selective-demo/paused/summary.json"))["checkpoint"])')
ID=$(uv run python -c 'import json; print(json.load(open("results/selective-demo/paused/summary.json"))["candidate_id"])')
uv run qorerl train \
  --config configs/grpo_cpu_smoothquant_selective.json \
  --resume "$CP" --accept-candidate "$ID" \
  --out results/selective-demo/accepted

# 3. 启动实时 inspect 页面（或用 qorerl report 导出离线 HTML）
uv run qorerl inspect \
  --run results/selective-demo/accepted \
  --related-run results/selective-demo/paused \
  --view calibration --port 8765
```

在这轮 3 步 CPU 演示中，三个校准窗口依次呈现了三种典型决策场景：
- **Step 1（`Applied`）**：L0、L1 均有高 outlier，双层捆绑 `all_fitted` 留出误差为 `0.032749`，而 `selective` 选出单层 `only_L0:continuous`，在独立 `heldout` 题组上将整模型误差从 `0.047134` 降至 **`0.030566`（`-35.15%`）**、KL 散度降低 **`-61.0%`**，随后批准发布到 rollout 生效。
- **Step 2（`Kept current`）**：真 `local` 校准在 `X_live` 上看到 L1 单层局部误差微降 `-1.72%` 从而提议刷新 L1，但该提案在独立 `heldout` 整模型参考上反而使 logits 误差**恶化 `+5.91%`**（KL 恶化 `+13.2%`）；`model_logits` 留出门控拦住了退化，保留了 Step 1 已生效的好方案。
- **Step 3（`Kept current`）**：`select` 集微弱胜出的 `only_L1:power_of_two` 在独立 `heldout` 集上未达 `1%` 改善门槛被拒，框架严格遵守规则不回头挑选在 `heldout` 上表现更好的落选候选。

---

## 5. 已知方法论边界与后续演进方向

为保持证据边界清晰，以下几点在解读实验结果和后续迭代时需明确区分：

1. **主路径与 `local_shadow` 之间的多变量差异**：
   - 当前主路径沿用原版 `model_logits` 在纯 BF16 激活 `X_bf16` 上拟合 `S` 并支持 `selective` 子集搜索与 `both` 因子模式；而 `local_shadow` 复刻原版 `local` 在 `X_live` 上拟合连续 `S`、按单层误差筛选后整包合并，并复用了同一个 `min_relative_improvement` 配置值。
   - 因此 `compare_local` 对比的是**“完整的原版 `local` 规则” vs “升级后的 `selective model_logits` 规则”**的端到端结果；若要单独剥离“拟合输入用 `X_live` 还是 `X_bf16` 更优”（尤其只更新下游单层如 L25 时，线上真实输入其实是上游带 MXFP8 的 `X_live`），后续可增加控制单一变量的消融对照。
2. **面向 60+ 层大模型的四级加速已落地**：
   - 已实现 `select`-only 按需初筛（`evaluate_all_heldout = false` 默认开启，仅对唯一 `winner` 执行 `heldout`）、多序列二维组批前向、未改动前缀层隐藏状态缓存跳过（`cache_prefix_activations = true` 默认开启），以及按 `outlier × log2 因子漂移` 预筛的 `max_singleton_layers` 开关，详见 [超大模型（60+ 层）动态校准耗时推演与四级加速架构](large-model-calibration-scaling.zh-CN.md)。
3. **首个回答 token 的预测位偏移**：
   - Causal LM 中预测第 1 个回答 token `response_ids[0]` 的前向位置位于 `pos = len(prompt_ids) - 1`（题干最后一个 token 处），当前沿用既有口径以 `pos >= len(prompt_ids)` 统计 `response` 输入行（即从预测第 2 个回答 token 起算）。
4. **原生 B200 真机验证与严格结论边界（2026-12-02 `1.7B` 与 2026-12-03 `8B`）**：
   - 本文第 4.3 节来自 CPU 模拟算子；2026-12-02 在单张 NVIDIA B200（`Qwen3-1.7B + GSM8K` 10 步同条件对照）上完成了 QoreRL 项目内首次动态校准审批、发布与续训采样闭环验证（详见 [2026-12-02 B200 选择性校准分析与问答](b200-selective-calibration-report.zh-CN.md) 与 [report.html](experiments/2026-12-02-b200-selective-calibration/report.html)）：Step 5 `positive_subset:power_of_two`（`L7 + L25`）在独立 `heldout` 题组降低整模型 logits L2 **`-4.96%`**（同期真 `local` 为 `0%`、4 层连续捆绑恶化 `+5.25%`），Step 7 留出门控拦截了在 `heldout` 恶化 `+0.66%` 的候选，Step 9 `all_fitted:continuous` 降低 **`-12.94%`**。
   - 2026-12-03 进一步在单张 B200 上完成 `Qwen3-8B` 四组 60 批次 GSM8K 单随机种子对照（详见 [2026-12-03 8B 四组对比报告](b200-qwen3-8b-4arms-report.zh-CN.md) 与 [report-selective-sq.html](experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html)）：在 `relative_l2` 门控下，4 个校准窗口（单次评估均耗 `6.19s`，获批更新另含约 `14.8s` 应用发布）中通过 2 次（Step 10 `only_L3:power_of_two` 留出 logits L2 **`-16.71%`**、Step 21 `only_L9:continuous` **`-1.78%`**）、拦截 2 次 `heldout` 未达标候选（Step 38 `+2.97%`、Step 58 `+2.05%`）。**但该实验揭示了欧氏 L2 与策略 KL 的目标错位**：Step 10 与 Step 21 在降低 L2 的同时，`KL(P_bf16 || P_cand)` 反而分别恶化 **`+95.2%`** 和 **`+54.9%`**，终局 `Test-200` 为 `bf16` `183/200`、`direct_mxfp8` `182/200`、`selective_sq` `181/200`、`local_sq` `180/200`。
   - **2026-12-04 策略 KL 门控同机复测（[2026-12-04 复测报告](experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.zh-CN.md) 与 [report-selective-sq-kl.html](experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html)）**：将 `select` 排序与 `heldout` 门控统一升级为 `logits_metric="kl"` 后，在单张 B200 同机复测 `seed=42` 60 批次 GSM8K，形成了与前一日完全镜像的反向印证：
     - **低 KL 窗口精准拦截（Step 10、Step 40）**：`only_L34:continuous`（`heldout_kl +70.44%`）与 `only_L24:continuous`（`+67.10%`）均被门控拒之门外，消除了前一日 Step 10 误更新带来的早中期掉点（Step 20 `Test-200` 保持 `88.5%`，`177/200`）。
     - **中后期窗口斩获真实留出集 KL 大降（Step 21、Step 58）**：`only_L3:power_of_two` 将留出集 `KL` 压低 **`-32.37%`**（`0.001712 → 0.001158`），5 层 `positive_subset:continuous`（`[L3, L27, L30, L33, L34]`）将留出集 `KL` 压低 **`-52.02%`**（`0.001962 → 0.000941`）——**而这两次有效更新的欧氏 `heldout_l2` 反而升高了 `+3.74%` 和 `+31.78%`（旧版 L2 门控会将两者全部误杀）**。（注：跨窗口同时包含权重更新与当轮在线采样输入变化，未固定输入做纯权重漂移的单独因果拆解。）
     - **同机 `Test-200` 与耗时（单随机种子）**：同机 `direct_mxfp8` 在 4 个评测点复现了昨日得分（`46.0 → 88.5 → 92.0 → 91.0%`，`182/200`，耗时 `45.5m`），`KL` 门控 `selective_sq` 达 **`92.5%`（`185/200`）**，耗时 `47.6m`（仅 `+2.1m` 额外开销）。单随机种子 200 题上的 `185 vs. 182` 属于积极方向性证据而非跨种子统计证明；确定性结论是四窗口 `KL` 与 `L2` 的反向机制验证。
5. **原生 B200 `NVFP4`（`e2m1-e4m3-block16`）v1 → v2 实测演进、SwiGLU 幽灵尖峰与校准提速改造**：
   - **量化物理差异**：在 `MXFP8`（`E4M3` + `block-32 E8M0`）下，块内非零动态跨度 `>256×`，`Direct MXFP8` 本身已接近 `BF16`（`91.0%` vs `91.5%`）。进入 **`NVFP4`**（`E2M1` + `block-16 E4M3` + 全局 `FP32`）后，非负码字骤缩至 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`（块内非零动态跨度仅 **`12×`**，低于块峰值 `1/24` 即直接归零）。
   - **NVFP4 v1 诊断实验（[2026-12-05 v1 报告](experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md)，12 层 `down_proj` = `8.7%` 线性 FLOPs）**：`direct_nvfp4` 取得 `92.0%`（`184/200`，`35.5m`），`nvfp4_selective_sq` 为 `89.0%`（`178/200`，`37.0m`，单种子）。64 行固定输入集 KL 探针（`digest d3ea736bd9df5023`）定位出两大根因：① 12 层 `down_proj` 仅占 `8.7%` 线性 FLOPs，剩余 `91.3%` 纯 BF16 残差缓冲掩盖了 4-bit 误差；② 64-token 小 `select` 集让无筛选 12 层 `all_fitted` 在 Step 41 抢走第 1 名（`select -85.3%`、`heldout +52.3%`、`L2 +195%`），同时旧因子在固定输入集上退化至 `S=1` 的 `2.24×`。
   - **NVFP4 v2 全 36 层完整 MLP 逆转（[2026-12-05 v2 报告](experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md)、[离线 report.html](experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html)，72 目标 = `78.3%` 线性 FLOPs）**：将 NVFP4 扩容至全部 36 层 `gate_up_proj + down_proj` 后，均值 `|Δlog p|` 较 v1 放大 `3.4×–3.8×`（`0.0639 / 0.0704`）、Step 1 基线 KL 放大 `16×`（`0.0830`），`direct_nvfp4` 在 Step 20→40 停滞在 `72.5%`、终局回落至 `86.0%`（`172/200`，后 20 步训练 Reward `74.4%`，Clip `1.123%`）；开启 `max_rows=1024`、`include_all_fitted=False` 与 `min_select_group_improve_fraction=0.6` 后，Step 1 精准命中 `only_L2_down:power_of_two@a0.5`（留出 KL **`-62.7%`**），后续 5 窗被跨题组一致性与留出门控零误放行拦截，`nvfp4_selective_sq` 在 Step 40 冲至 **`87.0%`（`+14.5 pp`）**、终局 **`88.5%`（`177/200`，`+2.5 pp`）**（后 20 步训练 Reward **`85.3%`**、`+10.9 pp`，Clip 降至 `0.927%`），且固定输入集 KL 到 Step 47 / 59 仍比 `S=1` 低 **`-26.7%` / `-22.5%`**（单种子方向性结果，Step 0 起点含 `+2.5 pp` 采样波动）。
   - **SwiGLU 幽灵尖峰（`L16.down_proj`）与 `min(bf16, live)` 排重**：在完全相同的 512 行 `fit` 样本上，`L16.down_proj` 在 `full_model_bf16` 中飙到 `2,951×`（Step 1）和 `2,098×`（Step 10），但在真实 `NVFP4` 前向中全程仅 **`11–19×`**（上游 4-bit 量化打散了脆弱的 SwiGLU 共振，Step 20 后连 BF16 权重里也消失了）；强行平滑 `L16` 反而使 Step 10 KL 恶化 `+6%–+33%`，而 Policy-KL 门控绕开它选中了真实高离群层 `L2.down_proj`（BF16 `174×` / live `150×`）。现已合入“保留干净 BF16 激活拟合 `s` + Top-M 排序改用 `min(outlier_bf16, outlier_live) × log2-drift`”的无耦合方案。
   - **4 项校准提速与全 36L Hadamard 同机判决实测（[2026-12-07 v3 路线 B 报告](experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md)、[离线 report.html](experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)）**：启用 `min_factor_log2_drift=0.25` + `Top-5`、`two_stage_refine_top_layers=2`（候选 `36 → 12~14`）、`drift_trigger_kl_ratio=1.15` / `drift_trigger_metric_ratio=1.25` 与生产默认 `compare_local=False` 后，6 窗累计校准耗时大降 **`70%`**（`660s → 199s`；3 个平稳窗口平均仅 **`1.92s`**，较 v2 `110.0s` 提速 **`57×`**），首步分毫不差复现 `only_L2_down:power_of_two@a0.5`，并在 Step 47 捕获 `+46.4%` 固定探针回弹自动唤醒命中新有效层 `only_L35_down:continuous@a0.5`（独立固定探针再降 `-7.0%`），同机 `Test-200` 达 **`89.5%`（`179/200`，总耗时 `70.9m`，`|Δlog p| = 0.06447`）**，全面领先同机背靠背运行的 **全 72 层 `Fixed Hadamard` `86.5%`（`173/200`，总耗时 `91.4m`，`|Δlog p| = 0.08499`）**（单种子）。下一阶段将推进长思考链数学任务（`DAPO-Math-17k`）多种子验收。
