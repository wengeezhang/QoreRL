# B200 原生验证：选择性整模型 SmoothQuant 校准与真 `local` 同台对照

[English](README.md) · **简体中文**

本实验在与 [2026-11-29 B200 校准实验](../2026-11-29-b200-calibration/README.zh-CN.md) 完全相同的模型、种子、数据集、层范围与 `1%` 改善硬门槛下，实测升级后的 **`balanced` 跨题回答采样 + `selective` 单层/子集搜索 + `continuous / power_of_two` 双因子竞选 + `compare_local` 真 `local` 影子对照**，并首次在原生 B200 上完整走通**“非平凡 `S` 获批 → 发布至 vLLM 重建缓存 → 后续批次继续采样”**闭环。

## 1. 实验条件与硬件环境

- **GPU 与实例**：单张 NVIDIA B200（183,359 MiB HBM3e，Driver `595.112.07`，Runpod `US-NE-1`，临时 Pod `xr7fzh1r6gz1b1`，实验取回证据后已立即销毁，无残留计费）。
- **固定镜像与源码**：基础镜像 `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`，源码提交 `a2ad76381a4acd05d922f1602b4a79c9b06bce3b`；共置 Megatron Core 0.19.2 / TE 2.18 learner 与 vLLM 0.32 rollout（开启 `VLLM_BATCH_INVARIANT=1`）。
- **任务与控制变量**：`Qwen/Qwen3-1.7B`（`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`）；GSM8K 128 题固定子集（SHA256 `4651d8eedb2bb73162eb0b29144f42141e410d237e1c6ffeec8a4450eaf3c7a2`）；10 个批次（每批 4 题 × 4 回答，上限 256 new tokens）；第 `[7, 15, 20, 25]` 层 `mlp.down_proj` 运行原生 MXFP8，初始 `[7, 15, 20]` 启用全 `1` SmoothQuant，允许向第 `25` 层扩展；每 2 次实际优化器更新触发一次校准，`min_relative_improvement = 0.01`，`approval = "manual"`。
- **采样覆盖实测**：三个校准窗口全部实现 **4 个独立题组（`split_granularity: "prompt_group"`）纯回答区采样**：`fit` = 64 行 response（0 行 prompt）、`select` = 32 行 response、`heldout` = 32 行 response，彻底消除了此前第 1 题题干独吞 128 行预算的偏置。

---

## 2. 三个校准窗口的同台对比核心结果

下表所有整模型指标均在各窗口完全未参与拟合与选优的独立第 4 题 **`heldout`（32 个回答位置）** 上相对于整模型纯 BF16 参考 `Z_bf16` 测得（Relative L2 越低越好，负百分比为误差下降）：

| 窗口（实际更新数 · 校准耗时） | ① 真 `local` 校准（`X_live` 影子提案）在 `heldout` 整模型表现 | ② 旧式 4 层连续实数捆绑（`all_fitted:continuous`）在 `heldout` 表现 | ③ 新版 `selective + both` 选出方案在 `heldout` 表现 | 审核与双端发布状态 |
| --- | --- | --- | --- | --- |
| **Step 5**（2 次更新 · `6.07s`） | `0 / 4` 层过局部门槛（`no_gain`）<br>`0.012514`（`0.00%`） | `0.012514 → 0.013170`<br>（**`+5.25%` 恶化**） | **`positive_subset:power_of_two`**（刷新 `L7` + 首次激活 `L25`，$2^k$）<br>`0.012514 → 0.011893`（**`-4.96%` 改善**） | **`Applied`**：暂停后通过 `--accept-candidate` 恢复至 `seg-02`，`recipe_id` 从 `...202c9f` 切换为 `...a56bea`，vLLM 确认生效，第 25 层正式启用 SmoothQuant |
| **Step 7**（4 次更新 · `4.14s`） | 提议刷新 `L7`（单层局部降 `2.49%`）<br>整模型 `0.014849 → 0.014947`（**`+0.66%` 恶化**） | `0.014849 → 0.015078`<br>（`+1.54%` 恶化） | `select` 挑出 `only_L7:continuous`（`-3.79%`），但在独立 `heldout` 上 `+0.66%` 未过门控 | **`Kept current`**：独立 `heldout` 门控成功拦截未泛化的更新（避免了像纯 `local` 那样误发使整模型变差的候选） |
| **Step 9**（6 次更新 · `3.92s`） | 仅提议刷新 `L20`（单层局部降 `1.06%`）<br>整模型 `0.016517 → 0.015353`（`-7.05%` 改善） | `0.016517 → 0.014380`<br>（**`-12.94%` 改善**） | **`all_fitted:continuous`**（刷新全部四层，`select` `-7.39%`）<br>`0.016517 → 0.014380`（**`-12.94%` 改善**） | **`Applied`**：第二次通过 `--accept-candidate` 恢复至 `seg-03`，`recipe_id` 切换为 `...4725a5`，vLLM 确认并完成 Step 10 采样 |

### 三点核心实证结论

1. **`model_logits` + 选择性搜索显著优于纯 `local` 与固定全捆绑**：
   - 在 Step 5，纯 `local` 一无所获（`0%`），旧式 4 层连续实数捆绑恶化 `+5.25%`，而选择性 $2^k$ 子集（`L7 + L25`）在独立 `heldout` 题组实现 **`-4.96%`** 改善并成功首次激活第 25 层；
   - 在 Step 7，纯 `local` 被 L7 单层 `-2.49%` 的局部改善误导，其提案在独立 `heldout` 整模型上实际恶化 `+0.66%`，被 `model_logits` 的留出门控成功拦截；
   - 在 Step 9，修复单题采样偏置后，4 层联合刷新确实优于单层修改，`selective` 自动选回 `all_fitted:continuous`，取得 **`-12.94%`** 的整模型改善（幅度接近真 `local` 单改 L20 `-7.05%` 的 1.85 倍）。
2. **原生 GPU 非平凡 `S` 审批、发布与续训闭环通过验收**：
   - 全程跨 `seg-01`（Step 1–5）、`seg-02`（Step 6–9）、`seg-03`（Step 10）共完成 **7 次真实优化器更新**（Step 2, 5, 6, 7, 8, 9, 10；Step 8 与 Step 10 的 GSM8K `reward_mean` 达 `0.688`）。
   - `audit-seg-02` 与 `audit-seg-03` 中的 **`calibration_apply_and_continue`、`publication_acknowledgments`、`sampling_after_publication`、`native_execution` 全部为 `pass`**。
   - 2 秒间隔 `nvidia-smi` 整卡显存采样峰值为 **`81,950 MiB`（约 80.0 GiB，共 868 个采样点）**，单次多候选校准墙钟耗时仅 **`3.92 ~ 6.07` 秒**。
3. **保留的边界与待推进项**：
   - 各段 `validate-run` 总状态仍为 `failed`，原因是沿用的 `same_snapshot_logprob_gap <= 0.1` 跨引擎最大尾部差诊断门槛未放宽（实测最大值 `1.347 ~ 1.442`，批均绝对对数比差约 `0.0067 ~ 0.0122`，`ratio_mean` 为 `0.9980 ~ 1.0019`）；此外 `seg-03` 仅含最后 1 步（1 次更新，低于单段默认 `min_updates=2`）。
   - 观察到 logits L2 与预测分布 KL 并非总是同向（如 Step 5 胜出方案的 logits L2 降 `4.96%`，但 KL 从 `0.00132` 升至 `0.00254`，而同窗口 `all_fitted:power_of_two` 的 KL 降至 `0.000268`），支持后续研究以 KL 作为联合门控指标。
   - 本实验证明了原生硬件上的候选改善与双端协同闭环，不直接等同于多随机种子下的端到端 RL 收敛准确率或吞吐收益证明。

---

## 3. 直接在本地打开真实 B200 `inspect` 对比视图（无需 GPU）

可直接用浏览器打开独立导出的 [report.html](report.html)，或在仓库根目录启动实时 `inspect` 切换查看 Step 5 / 7 / 9 三个真实 B200 窗口：

```bash
uv run python -m qorerl.cli inspect \
  --run docs/experiments/2026-12-02-b200-selective-calibration/evidence/seg-03 \
  --related-run docs/experiments/2026-12-02-b200-selective-calibration/evidence/seg-01 \
  --related-run docs/experiments/2026-12-02-b200-selective-calibration/evidence/seg-02 \
  --view calibration --port 8765
```

文件完整性与 SHA-256 见 [evidence/manifest.json](evidence/manifest.json)。
