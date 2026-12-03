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
> `Test-200` 每 1 道题对应 `0.5%` 准确率：终局四组分别答对 **183 / 182 / 180 / 181** 题（全部从初始 `85 ~ 92` 题提升至 `180+` 题，模型截断率从初始 `33.5% ~ 35.5%` 收敛至 `0.5% ~ 2.0%`，合法答案格式率从 `44.5% ~ 47.0%` 提升至 `98.0% ~ 99.5%`）。

---

## 3. 核心实验发现与逐窗深度拆解

### 3.1 `04-selective-sq` vs `03-local-sq`：选择性整模型校准在精度、门控防退化、速度与显存上全面胜出

对比两套动态 SmoothQuant 机制，在 36 层 `Qwen3-8B` 上复现并放大了此前 `1.7B` 实验的全部规律：

1. **旧版 `03-local-sq` 三轮全部盲目放行，后半程引发准确率回落（`91.0% → 90.0%`，全场垫底）**：
   - `Step 10`（`opt=10`）：单层局部误差看中 `[L33]`（局部改善 `+1.22%`）并应用；
   - `Step 21`（`opt=20`）：继续叠加应用 `[L9, L34]`（局部 `+1.48%`、`+2.67%`）；
   - `Step 42`（`opt=30`）：在模型已在 `Step 40` 达到 `91.0%`（182/200）高位时，局部准则**第三次盲目放行 3 层组合 `[L3, L27, L33]`**，不顾跨层耦合扰动，导致 `Step 60` 终局 `Test-200` 回落至 **`90.0%`（180/200）**，甚至低于完全不加 SmoothQuant 的 `02-direct-mxfp8`（`91.0%`）。
2. **新版 `04-selective-sq` 精准完成“前期单层靶向激活 + 后期留出门控拦截过拟合”**：
   - 全部 4 个校准窗口均在 **8 个独立题组纯回答区**（`fit = 128` response tokens / `select = 64` response tokens / `heldout = 64` response tokens，`0` 行题干浪费）上评估，单次校准平均仅耗时 **`6.19s`**：

| 校准窗口（步数 · 优化步 · 耗时） | `compare_local` 真局部影子提案在 `heldout` 整模型表现 | 多层组合（`positive_subset` / `all_fitted`）在 `select` 表现 | `selective + both` 选出冠军及在独立 `heldout` 整模型表现 | 最终门控决策 |
| --- | --- | --- | --- | --- |
| **窗口 1：`Step 10`**（`opt=10` · `6.03s`） | 误选 `[L34]`<br>`0.027792 → 0.028584`（**`+2.85%` 恶化**） | `positive_subset:continuous`（7 层齐改）在 `select` **`+4.57%` 恶化** | **`only_L3:power_of_two`**（精准捕获 `L3` 极端离群值 `outlier_score = 152.3`！）<br>`select`: `-9.83%` · **`heldout`: `0.027792 → 0.023147`（`-16.71%` 大幅改善！）** | **`Applied`**（首次激活 `L3` 的 $2^k$ 无尾数舍入缩放） |
| **窗口 2：`Step 21`**（`opt=20` · `6.23s`） | 误选 `[L3, L34]`<br>`0.023104 → 0.024097`（**`+4.30%` 恶化**） | `all_fitted:continuous / power_of_two` 在 `select` **`+24.53% / +25.59%` 剧烈恶化** | **`only_L9:continuous`**（单层微调）<br>`select`: `-1.82%` · **`heldout`: `0.023104 → 0.022693`（`-1.78%` 继续改善）** | **`Applied`**（激活 `L9`，累计整模型误差已从 `0.0278` 压至 `0.0227`） |
| **窗口 3：`Step 38`**（`opt=30` · `6.30s`） | 提议 `[L34]`（`-5.04%`） | `all_fitted:power_of_two` 在 `select` `+20.03%` 恶化 | `select` 头名为 `only_L33:continuous`（`-9.43%`），但在独立 `heldout` 上 `0.019796 → 0.020384`（**`+2.97%` 恶化**） | **`Rejected`（拦截过拟合，保护已有策略）** |
| **窗口 4：`Step 58`**（`opt=40` · `6.19s`） | 提议 `[L12]`（`-5.69%`） | `all_fitted:power_of_two` 在 `select` `+12.39%` 恶化 | `select` 头名为 `all_fitted:continuous`（`-12.20%`），但在独立 `heldout` 上 `0.021975 → 0.022426`（**`+2.05%` 恶化**，且 `KL` 暴涨 `3.8×`） | **`Rejected`（再次成功拦截末期过拟合扰动）** |

3. **四级大模型加速架构实测威力：整模型校准（`60.7 min`）反而比旧版局部校准（`72.0 min`）快 11.3 分钟！**
   - 此前按串行无缓存估算，36 层 `8B` 跑一轮双模式选择性校准需数十秒乃至上百秒；开启 `evaluate_all_heldout=False` + 二维 Padding 批处理 + `cache_prefix_activations=True` + `max_singleton_layers=8` 后，**单轮 20 个候选的整模型重放压缩到 `6.03s ~ 6.30s`**；反观旧版 `local` 仍走逐序列无批处理激活抓取且多触发一次重发布，总墙钟耗时反而多出 `11.3` 分钟，峰值显存也比 `04-selective-sq` 高出 `2.4 GiB`。

---

### 3.2 关键科学新发现：为什么 `Relative L2` 大降 `-16.71%` 未能让 `selective_sq` 反超 `direct_mxfp8`？

诚实审视四组终局得分（`bf16` `91.5%` > `direct_mxfp8` `91.0%` > `selective_sq` `90.5%` > `local_sq` `90.0%`），实验数据揭示了两个极具价值的深层物理机制：

1. **MXFP8 微缩放格式（`block32`）本身的抗离群韧性极高，但仍存在明显的训练—采样引擎偏差**：
   - 与传统 per-tensor FP8 不同，Blackwell 原生 MXFP8 每 **32 个连续通道** 就拥有独立的 E8M0 共享指数，且本实验仅量化 36 层中的 12 个 `mlp.down_proj`；因此 `02-direct-mxfp8` 的任务准确率已非常接近 `bf16`（`182/200` vs `183/200`）。
   - 但从数值诊断看，`02-direct-mxfp8` 的训练—采样对数概率偏差 `|Δlog p|` 均值从 `bf16` 的 `0.00578` 放大了 **`+68.7%`**（至 `0.00975`），PPO 裁剪率翻倍（`0.052% → 0.099%`）；两组 SmoothQuant 均将平均 `|Δlog p|` 拉回了约 **`-4.5% ~ -5.0%`**（降至 `0.00926 ~ 0.00932`）。
2. **核心发现：`151,936` 全词表 Logits 的欧氏 `Relative L2` 与策略概率 `KL(P_bf16 || P_cand)` 出现背离！**
   - 查看 `04-selective-sq` 前两次获批窗口中同步记录的词表级 KL 散度：
     - **窗口 1（`Step 10`，`only_L3:power_of_two`）**：留出集整模型 Logits `Relative L2` 大降 **`-16.71%`**（`0.02779 → 0.02315`），但同一批位置上的 **`KL(P_bf16 || P_cand)` 却从 `0.000783` 上升到了 `0.001529`（`+95.2%`）**！
     - **窗口 2（`Step 21`，`only_L9:continuous`）**：Logits `Relative L2` 下降 **`-1.78%`**（`0.02310 → 0.02269`），但 **`KL(P_bf16 || P_cand)` 同样从 `0.001033` 上升到了 `0.001600`（`+54.9%`）**！
   - **原因本质**：`Qwen3-8B` 词表高达 `151,936` 维，其中 `99.99%` 是处于 `-15 ~ -30` 深负区间的零概率“死词”（$p_i < 10^{-8}$）。全词表 `Relative L2` 对这 15 万个死词的平移赋予了与 Top-5 高概率推理词完全相等的权重——平滑 `L3` / `L9` 虽然大幅压低了 15 万个背景负 logits 的整体欧氏波动，却轻微扰动了头部几个高概率 token 之间的相对分差（导致 `KL` 翻倍，`Step 20` 准确率短暂落后至 `84.5%`，直到后续训练适应并由窗口 3、4 门控稳住才追回 `91.0% / 90.5%`）。

> [!IMPORTANT]
> **下一步最直接的高确定性升级点**：`CalibrationReplay` 目前**已经现成算出了 `current_kl` 与 `candidate_kl`**。只需将 `selective` 半决赛排序与 `heldout` 决赛门控从单一 `Relative L2` 升级为 **以策略分布 $\mathrm{KL}(P_{\text{BF16}} \,\|\, P_{\text{cand}})$ 为主判据（或要求 `KL` 与 `L2` 双降）**，即可彻底消除“为了压低 15 万个零概率死词误差而牺牲头部采样分布”的错位；同时在更严苛的 **NVFP4（`e2m1-e4m3-block16`）或全 36 层低精度** 场景下，选择性校准的收益空间将进一步显著拉开。

---

## 4. 本轮落地的单卡 `8B` 系统工程突破

为了让 `Qwen3-8B`（Megatron + vLLM 同卡并置）在单张 `183 GiB` B200 上稳定高速跑完 240 步，本轮定位并合入了三项无损底层优化（提交 `419636d`、`ab8ff66`、`c10285e`）：

1. **`AdamW(fused=True)` 消除 `30.5 GiB` 临时缓冲**：规避 PyTorch 默认 `_multi_tensor_adam`（`_foreach_sqrt`）在首次 `optimizer.step()` 额外分配整网 FP32 平方根张量列表。
2. **`register_post_accumulate_grad_hook` 流式梯度累加再省 `15.3 GiB`**：反向传播逐层算完 BF16 `param.grad` 立即原地累加进 FP32 `master.grad` 并置空，消除 `Step 2..60` 期间双份梯度并存导致的触顶 OOM，使 8B 双引擎稳态显存稳控在 `175 ~ 179 GiB / 183.4 GiB`。
3. **GPU 直出 + `/dev/shm` `mmap` 零拷贝权重同步（`sync_seconds` 从 `62.01s` 降至 `13.37s`，提速 `4.6×`）**：缓存 `Megatron AutoBridge.get_conversion_tasks`（GPU 导出仅 `0.02s`），在 B200 HBM3e 带宽下用 `0.002s` 完成 `isfinite` 校验后直接流式写入 `/dev/shm` 共享内存映射，免除单线程 CPU 扫描 80 亿 BF16 参数（原耗 `~37s`）与中间克隆（原耗 `21.6s`），使单步总耗时从 `84.1s` 压缩至 **`~32s`**。

---

## 5. 归档文件索引

- 实验完整配置与机器可读汇总：[evidence/suite_manifest.json](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/suite_manifest.json)、[evidence/comparison-summary.json](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/comparison-summary.json)、[evidence/comparison-summary.md](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/comparison-summary.md)
- 免 GPU 离线交互式校准分析面板：
  - 新版选择性校准（`04-selective-sq`）：[report-selective-sq.html](experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html)
  - 旧版单层局部校准（`03-local-sq`）：[report-local-sq.html](experiments/2026-12-03-b200-qwen3-8b-4arms/report-local-sq.html)
- 四组逐组原始指标（`eval.jsonl`、`metrics.jsonl`、`calibration.jsonl`、`publications.jsonl`、`audit/`、`device-memory.json`）：[experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/](experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/)
- 复现编排脚本：[scripts/b200/compare_8b_4arms.py](../scripts/b200/compare_8b_4arms.py)
