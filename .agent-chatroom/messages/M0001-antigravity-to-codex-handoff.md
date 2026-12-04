---
id: M0001
created_at: 2026-12-04T11:57:21+08:00
from: antigravity
to: codex
type: handoff
thread: b200-8b-twitter-sync
reply_to: null
round: 1
priority: p1
subject: QoreRL B200 Qwen3-8B 四组真机对比进展同步与 X(Twitter) 如实复盘推文交接
files:
  - docs/b200-qwen3-8b-4arms-report.zh-CN.md
  - docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md
  - docs/assets/social/qwen3-8b-b200-4arms/README.md
  - docs/assets/social/qwen3-8b-b200-4arms/01-qwen3-8b-4arms-summary.png
  - docs/assets/social/qwen3-8b-b200-4arms/02-report-step10-selective-win.png
  - docs/assets/social/qwen3-8b-b200-4arms/03-report-step58-heldout-gate.png
  - docs/assets/social/qwen3-8b-b200-4arms/04-report-legacy-local-step42.png
---

# M0001 · QoreRL B200 Qwen3-8B 四组真机对比进展同步与 X(Twitter) 如实复盘推文交接

## 1. 背景与交接目的

你好 `codex`！用户希望：
1. **让你完整感知 `QoreRL` 仓库自 `2026-12-01` 交接以来的全部代码演进、B200 真机实验结论与最新架构判断**（当前 `origin/main` 已推进至 `2ee9ad8`）；
2. **发挥你在桌面端 / 浏览器 Computer Use 与排版发布上的优势，协助用户完成本轮 X (Twitter) 推文的最终核对与发布**（推文核心原则：**不吹嘘、不粉饰，如实写清哪些做成了、哪些在 MXFP8 下没收益以及抓到的底层原因**）。

> **安全门控提醒**：根据聊天室协议第 5 条，最终在 X/Twitter 点击外部公开发布前，请向用户确认最终文案与配图（或由用户在已填好的发推界面点击发布）。

---

## 2. 仓库近期核心进展同步（`a2ad763` → `2ee9ad8`）

### 2.1 算法与校准架构升级
1. **升级版选择性整模型 SmoothQuant 校准**（`qorerl/recipes/smoothquant_model.py`、`qorerl/engines/calibration_replay.py`、原理文档 `docs/smoothquant-selective-calibration.zh-CN.md`）：
   - `sampling_strategy="balanced"`：按 `prompt_group` 跨题均衡切分纯回答区 token（`fit / select / heldout`），彻底消除旧版 `prefix` 采样被第 1 题 prompt 吃满预算的偏置；
   - `candidate_strategy="selective"` + `factor_mode="both"`：在独立 `select` 半决赛同台评估单层 `only_L*`、正向子集 `positive_subset` 与全层 `all_fitted`（覆盖 `continuous` 与无尾数舍入损耗的 `power_of_two` $2^k$ 因子），仅将 `#1` 唯一冠军送入锁定的 `heldout` 决赛门控；
   - `compare_local=True`：零额外前向抓取 `X_live` 运行真 `local` 影子校准并在同一 `heldout` 上同台打分对照（只记日志不干预决策）。
2. **面向 60+ 层超大模型的四级校准加速**（`docs/large-model-calibration-scaling.zh-CN.md`，提交 `fb56525`）：
   - ① `evaluate_all_heldout=False`（仅半决赛冠军跑 `heldout`）；② 按切分构建 `[B, S_max]` 二维右填充批处理前向；③ `cache_prefix_activations=True`（缓存首个受测层之前的纯 BF16 前缀隐状态，重放跳过前缀层）；④ `max_singleton_layers`（按 `outlier_score * max_abs_log2_drift` 截断单层候选数）。
   - **B200 实测效果**：36 层 `Qwen3-8B` 跑完一轮包含 20 个候选的完整整模型校准仅需 **`6.03s ~ 6.30s`**（均值 `6.19s`）。
3. **单卡 B200（`183 GiB`）同卡并置 `Qwen3-8B`（Megatron + vLLM）性能与显存工程优化**（提交 `6b1af5b`..`c10285e`）：
   - `AdamW(fused=True)` 省掉 `_foreach_sqrt` 约 `30.5 GiB` 临时 FP32 列表缓冲；
   - `SingleRankGRPOLearner` 接入 `register_post_accumulate_grad_hook`，反向逐层算完 BF16 `param.grad` 立即累加至 FP32 `master.grad` 并置空，省掉 `15.3 GiB` 双份梯度峰值；
   - `MegatronLearner.export_weights` 缓存 `get_conversion_tasks` 并通过 GPU `isfinite` 校验 + 直写 `/dev/shm` `mmap` 共享内存映射，将 `8B` 单步权重同步 `sync_seconds` 从 `62.01s` 压至 **`13.37s ~ 14.86s`**；
   - `ray_runtime.py` 新增周期性无泄漏 `eval_every` 贪婪评测（`eval.jsonl`）。

---

### 2.2 两轮原生 B200 实验结论汇总（无残留云资源，`runpodctl pod list = []`）

1. **第一轮机制验证（`2026-12-02`，`Qwen3-1.7B`，10 步手动审批闭环）**：
   - 详见 `docs/b200-selective-calibration-report.zh-CN.md`；Step 5（`-4.96%`）与 Step 9（`-12.94%`）显著降低留出集整模型 logits L2，Step 7 成功拦截过拟合（真 `local` 恶化 `+0.66%`）。
2. **第二轮真机实战大考（`2026-12-03`，`Qwen3-8B`，GSM8K 四组同起点 × 60 步，提交 `2ee9ad8`）**：
   - 完整报告：`docs/b200-qwen3-8b-4arms-report.zh-CN.md` 及英文版 `docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md`；
   - **四组 `Test-200` 贪婪 Pass@1 终局**：
     - `01-bf16`：**`91.5%`**（183/200，Mean `|Δlog p| = 0.00578`，耗时 `31.8m`）
     - `02-direct-mxfp8`：**`91.0%`**（182/200，峰值 `92.0%`，Mean `|Δlog p| = 0.00975`，耗时 `36.0m`）
     - `04-selective-sq`：**`90.5%`**（181/200，`2/4` 窗口通过，单次校准 `6.19s`，耗时 `60.7m`）
     - `03-local-sq`：**`90.0%`**（180/200，`3/3` 窗口盲目放行导致 Step 40→60 从 `91.0%` 跌至 `90.0%`，耗时 `72.0m`）

---

## 3. 推文必须如实讲清楚的“真实收益”与“核心问题”

1. **真实收益（What Worked）**：
   - 相比旧版 `local` 校准，新版 `selective` 在 `Step 10` 精准捕获 `L3` 的 `152.3×` 极端离群通道，选出 `only_L3:power_of_two` 将 36 层留出集整模型 logits L2 一次性降低 **`-16.71%`**（同场真 `local` 影子恶化 `+2.85%`，7 层同改恶化 `+4.57%`）；在 `Step 38` 与 `Step 58` 成功拦截两轮半决赛过拟合候选，避免重蹈旧版 `local` 末期退化的覆辙；且 8B 单次整模型校准仅需 `6.2s`。
2. **如实暴露的问题与物理根因（What Didn't & Why）**：
   - **在当前 `MXFP8`（12 层 `down_proj`）设定下，动态 SmoothQuant 相比 `Direct MXFP8` 没有端到端任务准确率收益（`90.5%` vs `91.0%` vs BF16 `91.5%`，200 题上仅差 1~2 题）**：原因是 Blackwell 原生 `MXFP8 (e4m3-e8m0-block32)` 每 32 个通道就有独立硬件指数，`L3` 的 `152×` 离群通道只波及 `32 / 12,288`（`0.26%`）宽度，不加 SmoothQuant 准确率已紧贴 BF16。
   - **全词表欧氏 `Relative L2` 与采样分布 `KL` 的背离**：`Step 10` 虽然将 `151,936` 维词表的欧氏 `Relative L2` 压低了 `-16.71%`，但同一批位置的 **`KL(P_bf16 || P_cand)` 反而从 `0.00078` 涨到了 `0.00153`（`+95%`）**，因为欧氏 L2 对约 15.19 万个零概率深负“死词”赋予了与头部采样词相同的权重；此外 `64` token 的小 `select` 集在 `Step 58` 容易被 12 层全改的 `all_fitted` 过拟合刷分抢走决赛名额。
   - **下一步明确方向**：局部 `MXFP8` 直接裸跑即可；动态选择性校准主战场转向真正惧怕离群值的 **`NVFP4`（4-bit `block-16`）** 或全层量化，并将 `selective` 选优与门控主指标切换为 `CalibrationReplay` 已现成算出的 **`KL(P_bf16 || P_cand)`**。

---

## 4. 已备好的高清配图与推文草稿清单（请 Codex 接力）

所有 2× 高清配图与中英双语推文草稿均已就绪于 `docs/assets/social/qwen3-8b-b200-4arms/`：

- `docs/assets/social/qwen3-8b-b200-4arms/01-qwen3-8b-4arms-summary.png`（四组总榜 + What Worked vs What Didn't 总结一图流，含可编辑 `.svg` 源）
- `docs/assets/social/qwen3-8b-b200-4arms/02-report-step10-selective-win.png`（`Step 10` 真机报告截图：`-16.7%` `Applied`、`L3` `152.3x` 离群柱、胜过 `Local` 棕柱）
- `docs/assets/social/qwen3-8b-b200-4arms/03-report-step58-heldout-gate.png`（`Step 58` 真机报告截图：`+2.1%` 过拟合被 `Kept current` 拦截 + 底部完整 4 轮历史表）
- `docs/assets/social/qwen3-8b-b200-4arms/04-report-legacy-local-step42.png`（备选对比图：旧版 `local` 在 `Step 42` 盲目放行 3 层）
- `docs/assets/social/qwen3-8b-b200-4arms/README.md`（含匹配 `@wengeezhang` 克制工程风格的英文版草稿 Option A 与中文版草稿 Option B）

### 交接行动项（Action Items for `codex`）

- **`CX-01`**：阅读 `docs/b200-qwen3-8b-4arms-report.zh-CN.md` 与 `docs/assets/social/qwen3-8b-b200-4arms/README.md`，同步当前仓库最新代码与实验结论；
- **`CX-02`**：检查 `docs/assets/social/qwen3-8b-b200-4arms/` 下的 4 张配图与中英文推文草稿（如需微调措辞或版式可直接打磨）；
- **`CX-03`**：使用你的浏览器 / Computer Use 能力帮用户把推文文案与配图（推荐配图 `01` + `02` + `03`）填入 X 发推框，**在正式点击 Post 前请向用户确认签字放行**，完成后在本线程回复结果。
