# B200 原生四组对比：`Qwen3-8B` 真实 GSM8K 60 步训练与校准方案对照报告

[English](experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) · **简体中文** · [实验原始归档目录](experiments/2026-12-03-b200-qwen3-8b-4arms/README.zh-CN.md) · [`04-selective-sq` 可视化报告](experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html) · [`03-local-sq` 可视化报告](experiments/2026-12-03-b200-qwen3-8b-4arms/report-local-sq.html)

本报告记录在单张 NVIDIA B200（`183 GiB` HBM3e）上，使用 **`Qwen/Qwen3-8B`（36 层，81.9 亿参数）** 在真实 **GSM8K** 数据集上完成的 **四组严格同起点（`seed=42`）× 60 步同步 GRPO 对照实验**：

1. **`01-bf16`**：纯 BF16 黄金参考天花板（`bf16-baseline-v1`）
2. **`02-direct-mxfp8`**：12 层 `mlp.down_proj` 直接 MXFP8（`mlp-down-v1`，不加 SmoothQuant）
3. **`03-local-sq`**：旧版单层局部校准 SmoothQuant（`evaluation_scope: "local"`，每 10 次优化器更新自动刷新）
4. **`04-selective-sq`**：升级版整模型选择性校准 SmoothQuant（`evaluation_scope: "model_logits"` + `balanced` 跨题回答采样 + `selective` 单层/子集搜索 + `continuous / power_of_two` 双模式 + `compare_local` 影子对照 + 4 级大模型校准加速全开）

---

## 1. 实验协议与评估指标设计

### 1.1 硬件、环境与严格受控变量

- **硬件与实例**：单卡 NVIDIA B200（`183,359 MiB` HBM3e，Driver `595.112.07`，CUDA `13.2`，Runpod `US-NE-1` 临时实例 `2qgvscp0up1rix`；全量证据拉回校验后已立即销毁，确认 `pod / network-volume / serverless` 均为 `[]`、`\$0.00/hr`）。
- **固化镜像与源码**：基础镜像 `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`，源码版本 `c10285e`；同卡并置 Megatron Core `0.19.2` / Transformer Engine `2.18` 训练器与 vLLM `0.32` 采样器（`VLLM_BATCH_INVARIANT=1`，`gpu_memory_utilization=0.12`）。
- **模型与低精度范围**：`Qwen/Qwen3-8B`（快照 `b968826d9c46dd6066d109eabc6255188de91218`，共 36 层）。三组低精度方案统一将均匀分布的 **12 层 `mlp.down_proj`**（`[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 34]`）置于原生 MXFP8（`e4m3-e8m0-block32`）；两组 SmoothQuant 方案初始在 `[6, 12, 18, 24, 30]` 启用全 `1.0` 平滑因子，允许向其余 7 个授权层动态扩展（`allow_layer_expansion: true`），改善硬门槛固定为 `min_relative_improvement = 0.01`（`1%`）。
- **训练与独立评测切分**：
  - **训练集**：从 GSM8K `train` 固定抽样 512 题（`seed=42`，SHA256 `ac6ad149...`），每步 `8 prompts × 4 rollouts = 32` 条轨迹，60 步共覆盖 **480 道不重复训练题（1,920 条采样轨迹）**，`micro_batch_size=1`，`update_epochs=1`，`lr=1e-6`，`max_new_tokens=256`，`max_model_len=512`。
  - **独立留出评测集（`Test-200`）**：从 GSM8K 官方 `test` 固定抽样 **200 道与训练集严格零交集的测试题**（SHA256 `61f293ab...`），在 `Step 0, 20, 40, 60` 使用贪婪解码（`temperature=0.0, n=1, max_new_tokens=256`）实测真实 Pass@1 准确率。

### 1.2 为什么不能直接比同步 GRPO 的标量 `loss`？（实测再次验证）

在 `update_epochs = 1` 的同步 on-policy GRPO 中，重要性比率 $\text{ratio}_t = \frac{\pi_{\text{learner}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)} \approx 1$，而同一题组内标准化后的优势函数满足 $\sum_{i=1}^{G} A_i = 0$。因此理想无偏差引擎下的期望 `grpo_loss` 恒接近 `0`，**并非随训练单调下降的交叉熵损失**。本次四组各 60 步的实测 `loss_mean` 全部落在 `+0.000032 ~ +0.000090` 之间（见下表），直接印证了这一理论性质。因此我们从 **独立测试集准确率、整模型留出集 Logits 误差、训练—采样数值一致性、墙钟/显存效率** 四个正交硬指标进行评判。

---

## 2. 四组 60 步核心总榜

| 实验组 | `Test-200` `Step 0` | `Test-200` `Step 20` | `Test-200` `Step 40` | `Test-200` `Step 60`（终局） | `Test-200` 峰值 | 训练集合计正确率（前 20 → 后 20 步） | Mean `\|Δlog p\|`（越低越准） | Mean Clip % | GRPO `loss` 均值 | 校准采纳 / 总窗口（单次均耗） | 全程墙钟耗时 | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`01-bf16`**（纯 BF16 天花板） | `42.5%` (85) | `85.5%` (171) | `91.0%` (182) | **`91.5%` (183)** | `91.5%` | `84.4%` (`70.9% → 90.9%`) | **`0.00578`** | **`0.052%`** | `+0.000032` | `0 / 0` | **`31.8 min`** | **`175,610 MiB`** |
| **`02-direct-mxfp8`**（直接 MXFP8） | `46.0%` (92) | `88.5%` (177) | **`92.0%` (184)** | `91.0%` (182) | **`92.0%`** | **`84.9%`** (`71.1% → 92.3%`) | `0.00975` | `0.099%` | `+0.000090` | `0 / 0` | `36.0 min` | `178,968 MiB` |
| **`03-local-sq`**（旧版单层局部校准） | `46.0%` (92) | `86.0%` (172) | `91.0%` (182) | `90.0%` (180) | `91.0%` | `84.9%` (`70.8% → 91.9%`) | `0.00926` | `0.103%` | `+0.000083` | `3 / 3`（全放行） | `72.0 min` | `178,146 MiB` |
| **`04-selective-sq`**（新版整模型选择性校准） | `46.0%` (92) | `84.5%` (169) | `91.0%` (182) | **`90.5%` (181)** | `91.0%` | `84.0%` (`71.1% → 91.9%`) | `0.00932` | `0.104%` | `+0.000082` | **`2 / 4`（`6.19s`/次）** | **`60.7 min`** | **`175,688 MiB`** |

> [!NOTE]
> `Test-200` 每 1 道题对应 `0.5%` 准确率：本轮单随机种子（`seed=42`）终局四组分别答对 **183 / 182 / 180 / 181** 题；因满分或零分题组跳过梯度更新，60 个训练批次在四组中实际执行的优化器更新次数分别为 `37 / 39 / 38 / 41` 次。单种子 200 题结果仅反映本次运行观测，不足以单独确立跨种子的通用方法优劣排序。

---

## 3. 核心实验发现与逐窗深度拆解

### 3.1 `04-selective-sq` vs `03-local-sq`：两套校准门控与重放机制的实测行为对比

对比两套动态 SmoothQuant 机制在 36 层 `Qwen3-8B` 上的窗口记录：

1. **旧版 `03-local-sq` 三轮全部通过单层局部门槛并发布，末期观测到 `Test-200` 为 `90.0%`（180/200）**：
   - `Step 10`（`opt=10`）：单层局部准则提议并应用 `[L33]`（局部 L2 改善 `1.22%`）；
   - `Step 21`（`opt=20`）：提议并应用 `[L9, L34]`（局部改善 `1.48%`、`2.67%`）；
   - `Step 42`（`opt=30`）：提议并应用 `[L3, L27, L33]`（每次采纳另含约 `14.6s` 应用与权重重发布耗时）；该组 `Test-200` 在 `Step 40` 为 `91.0%`（182/200）、`Step 60` 为 `90.0%`（180/200）。（注：由于 `Step 10` 后各组轨迹已自然分叉，不同组之间的准确率差异属于端到端路径观测，不能把单一窗口更新直接表述为严格反事实因果证明。）
2. **新版 `04-selective-sq` 完成“前两轮单层入选 + 后两轮留出门控拦截”**：
   - 全部 4 个校准窗口均在 **8 个独立题组纯回答区**（`fit = 128` / `select = 64` / `heldout = 64` response tokens，`0` 行题干）上评估，候选评估本身平均耗时 **`6.19s`**（获批的 2 个窗口另含约 `14.8s` 应用与重发布耗时）：

| 校准窗口（批次 · 优化步 · 评估耗时） | `compare_local` 真局部影子提案在 `heldout` 整模型表现 | 多层组合（`positive_subset` / `all_fitted`）在 `select` 表现 | `selective + both` 选出冠军及在独立 `heldout` 整模型表现 | 最终门控决策 |
| --- | --- | --- | --- | --- |
| **窗口 1：`Step 10`**（`opt=10` · `6.03s`） | 选出 `[L34]`<br>`heldout`: `0.027792 → 0.028584`（**`+2.85%` 恶化**） | `positive_subset:continuous`（7 层）在 **`select`** 上 **`+4.57%` 恶化** | **`only_L3:power_of_two`**（`L3` 原始 `outlier_score = 152.3`）<br>`select`: `-9.83%` · **`heldout`: `0.027792 → 0.023147`（`-16.71%` 改善）** | **`Applied`**（激活 `L3` 的 $2^k$ 缩放；另加 `14.82s` 发布） |
| **窗口 2：`Step 21`**（`opt=20` · `6.23s`） | 选出 `[L3, L34]`<br>`heldout`: `0.023104 → 0.024097`（**`+4.30%` 恶化**） | `all_fitted:continuous / power_of_two` 在 **`select`** 上 **`+24.53% / +25.59%` 恶化** | **`only_L9:continuous`**（单层微调）<br>`select`: `-1.82%` · **`heldout`: `0.023104 → 0.022693`（`-1.78%` 改善）** | **`Applied`**（激活 `L9`；另加 `14.85s` 发布） |
| **窗口 3：`Step 38`**（`opt=30` · `6.30s`） | 提议 `[L34]`（`heldout` `-5.04%`） | `all_fitted:power_of_two` 在 `select` `+20.03%` 恶化 | `select` 头名为 `only_L33:continuous`（`select` `-9.43%`），但在独立 `heldout` 上 `0.019796 → 0.020384`（**`+2.97%` 恶化**） | **`Rejected`（未达 `heldout` 门槛，保持现行配置）** |
| **窗口 4：`Step 58`**（`opt=40` · `6.19s`） | 提议 `[L12]`（`heldout` `-5.69%`） | `all_fitted:power_of_two` 在 `select` `+12.39%` 恶化 | `select` 头名为 `all_fitted:continuous`（`select` `-12.20%`），但在独立 `heldout` 上 `0.021975 → 0.022426`（**`+2.05%` 恶化**，`KL` 升至 `3.8×`） | **`Rejected`（未达 `heldout` 门槛，保持现行配置）** |

3. **四级大模型重放加速实测耗时**：
   - 开启 `evaluate_all_heldout=False` + 二维 Padding 批处理 + `cache_prefix_activations=True` + `max_singleton_layers=8` 后，**36 层 `8B` 单轮 20 个候选的整模型评估仅耗时 `6.03s ~ 6.30s`**。两组全程墙钟差异（`60.7 min` vs `72.0 min`）同时受生成长度、优化器更新次数、重发布次数以及旧版 `local` 逐序列无批处理激活采样等因素共同影响；两组实测峰值显存分别为 `175,688 MiB`（`171.6 GiB`）与 `178,146 MiB`（`174.0 GiB`）。

---

### 3.2 关键实测发现：本轮未观察到相对直接 MXFP8 的准确率增益，且词表 `Relative L2` 与策略 `KL` 反向变动

如实审视本轮单种子四组终局得分（`bf16` `183/200`、`direct_mxfp8` `182/200`、`selective_sq` `181/200`、`local_sq` `180/200`），可提炼出两点明确观测：

1. **在本轮单种子 12 层 `MXFP8` 设定下，未观察到动态 SmoothQuant 相对 `02-direct-mxfp8` 的任务准确率提升**：
   - `02-direct-mxfp8`（`e4m3-e8m0-block32`）在本轮已测得 `182/200`（`91.0%`，`Step 40` 曾达 `184/200`），与 `bf16`（`183/200`）仅差 1 题；数值诊断上，`02-direct-mxfp8` 的训练—采样 `|Δlog p|` 均值比 `bf16` 高出 **`+68.7%`**（`0.00975` vs `0.00578`），两组 SmoothQuant 将该均值小幅收窄约 `4.5% ~ 5.0%`（`0.00926 ~ 0.00932`）。
2. **直接实测到的指标背离：全词表 Logits `Relative L2` 下降的同时，策略分布 `KL(P_bf16 || P_cand)` 反向上升**：
   - 查看 `04-selective-sq` 前两次获批窗口同步记录的标量指标：
     - **窗口 1（`Step 10`，`only_L3:power_of_two`）**：留出集整模型 Logits `Relative L2` 下降 **`-16.71%`**（`0.02779 → 0.02315`），但同一批位置上的 **`KL(P_bf16 || P_cand)` 从 `0.000783` 上升至 `0.001529`（`+95.2%`）**；
     - **窗口 2（`Step 21`，`only_L9:continuous`）**：Logits `Relative L2` 下降 **`-1.78%`**（`0.02310 → 0.02269`），但 **`KL(P_bf16 || P_cand)` 从 `0.001033` 上升至 `0.001600`（`+54.9%`）**。
   - **机制含义**：在 `151,936` 维词表上对未归一化 logits 计算等权欧氏 `Relative L2`，受到大量低概率词表维度的共同影响，其下降**并不等价于 softmax 采样概率分布接近度的改善**。

> [!IMPORTANT]
> **后续待验证实验方向（非已证实结论）**：由于 `CalibrationReplay` 已同步计算 `current_kl` 与 `candidate_kl`，下一步可实验将 `selective` 选优与 `heldout` 门控改为基于 $\mathrm{KL}(P_{\text{BF16}} \,\|\, P_{\text{cand}})$（或 `KL` + `L2` 双重约束），并在多随机种子以及量化损失更显著的 **NVFP4（`e2m1-e4m3-block16`）或全层量化** 场景下检验是否能取得端到端任务收益。

---

## 4. 本轮落地的单卡 `8B` 系统工程突破

为了让 `Qwen3-8B`（Megatron + vLLM 同卡并置）在单张 `183,359 MiB`（`179.1 GiB`）B200 上稳定跑完四组各 60 个批次，本轮定位并合入了三项无损底层优化（提交 `419636d`、`ab8ff66`、`c10285e`）：

1. **`AdamW(fused=True)` 消除约 `30.5 GiB` 临时缓冲**：规避 PyTorch 默认 `_multi_tensor_adam`（`_foreach_sqrt`）在首次 `optimizer.step()` 额外分配整网 FP32 平方根张量列表。
2. **`register_post_accumulate_grad_hook` 流式梯度累加省去约 `15.3 GiB` 双份梯度峰值**：反向传播逐层算完 BF16 `param.grad` 立即原地累加进 FP32 `master.grad` 并置空，使 8B 双引擎实测峰值显存稳控在 `175,610 ~ 178,968 MiB`（`171.5 ~ 174.8 GiB` / `179.1 GiB`）。
3. **GPU 直出 + `/dev/shm` `mmap` 零拷贝权重同步（`sync_seconds` 从 `62.01s` 降至 `13.37s`，提速 `4.6×`）**：缓存 `Megatron AutoBridge.get_conversion_tasks`（GPU 导出仅 `0.02s`），在 B200 HBM3e 带宽下用 `0.002s` 完成 `isfinite` 校验后直接流式写入 `/dev/shm` 共享内存映射，免除单线程 CPU 扫描 80 亿 BF16 参数（原耗 `~37s`）与中间克隆（原耗 `21.6s`），使单步总耗时从 `84.1s` 压缩至 **`~32s`**。

---

## 5. 归档文件索引

- 实验完整配置与机器可读汇总：[evidence/suite_manifest.json](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/suite_manifest.json)、[evidence/comparison-summary.json](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/comparison-summary.json)、[evidence/comparison-summary.md](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/comparison-summary.md)
- 免 GPU 离线交互式校准分析面板：
  - 新版选择性校准（`04-selective-sq`）：[report-selective-sq.html](experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html)
  - 旧版单层局部校准（`03-local-sq`）：[report-local-sq.html](experiments/2026-12-03-b200-qwen3-8b-4arms/report-local-sq.html)
- 四组逐组原始指标（`eval.jsonl`、`metrics.jsonl`、`calibration.jsonl`、`publications.jsonl`、`audit/`、`device-memory.json`）：[experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/)
- 复现编排脚本：[scripts/b200/compare_8b_4arms.py](../scripts/b200/compare_8b_4arms.py)
