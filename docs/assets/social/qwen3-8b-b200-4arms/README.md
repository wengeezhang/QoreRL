# Qwen3-8B 4-Arm B200 Benchmark — X / Twitter Assets & Drafts

Visual assets and candid X/Twitter post drafts for the [2026-12-03 Native B200 4-Arm `Qwen3-8B` 60-Step GSM8K Benchmark](../../../experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) ([简体中文深度分析报告](../../../b200-qwen3-8b-4arms-report.zh-CN.md)).

## Included Visuals (2× Retina PNGs)

1. **`01-qwen3-8b-4arms-summary.png`** ([editable SVG](01-qwen3-8b-4arms-summary.svg)): Single-glance 4-arm scoreboard (`BF16` vs. `Direct MXFP8` vs. `Legacy Local SQ` vs. `Selective Model-Logits SQ`, including `37/39/38/41` actual optimizer updates) + side-by-side breakdown of **What Worked** vs. **What Didn't (Honest Diagnosis)** aligned with rigorous 1-seed scoping.
2. **`02-report-step10-selective-win.png`**: Real B200 `Recipe Insights` snapshot at **Step 10 (`updates 10`)**, where `only_L3:power_of_two` isolates `L3`'s `152.3×` channel outlier and reduces held-out 36-layer full-model logits Relative L2 by **`-16.71%`** (`6.03s` eval), while `True local shadow` (`[L34]`) regresses held-out logits by **`+2.85%`** and 7-layer `positive_subset` regresses `select` logits by **`+4.57%`**.
3. **`03-report-step58-heldout-gate.png`**: Real B200 `Recipe Insights` snapshot at **Step 58 (`updates 40`)**, showing both the **4-window publication timeline** (`Step 10 Applied` → `Step 21 Applied` → `Step 38 Kept current` → `Step 58 Kept current`) and the honest late-stage failure mode: 12-layer `all_fitted:continuous` overfit the 64-token `select` split (`-12.2%`), pushed `KL` up `+279%`, and was rejected on `heldout` (`+2.05%`).
4. **`04-report-legacy-local-step42.png`**: Legacy `local` SmoothQuant snapshot at **Step 42 (`updates 30`)**, passing its configured local gate (`-0.3%` mean local L2, no full-model gate) during the second half of the run where held-out GSM8K Test-200 moved from `91.0%` to `90.0%`.
5. **`05-mxfp8-two-factors-diagnosis.png`** ([editable SVG](05-mxfp8-two-factors-diagnosis.svg)): Post-experiment diagnostic card separating **(1) Measured Finding** — full-vocabulary Euclidean `Relative L2` (`V = 151,936`) moved opposite to probability-weighted `KL(P_bf16 || P_cand)` in both accepted windows (`-16.71%` L2 vs. `+95.2%` KL at Step 10 against the pre-update `S=1` baseline; `-1.78%` L2 vs. `+54.9%` KL at Step 21 against the active `L3`-updated recipe; rejected windows at Steps 38/58 also showed higher KL against the active `L3,L9` recipe) — from **(2) Hardware Hypothesis** comparing TE 2.18 `MXFP8` (`E4M3` + single-level `E8M0` 1D `1×32`/`32×1` block-32) against `NVFP4` (`E2M1` + two-level `E4M3 × per-tensor FP32`, `1×16` activation / `16×16` 2D weight blocks) as proposed next ablations alongside `KL` gating and `select_kl` candidate ranking.

---

## Option A — Concise Single-Post X Draft (English, `@wengeezhang` tone, aligned with publication review `R-01..R-07`)

**Post 1 (Attach `02-report-step10-selective-win.png`, `03-report-step58-heldout-gate.png`, optional `01-qwen3-8b-4arms-summary.png`):**

> Ran a 4-arm Qwen3-8B GSM8K GRPO check on 1x B200 (60 batches, seed=42, Test-200):
> BF16 91.5% (183/200) | Direct MXFP8 91.0% (182, best 92.0%) | Selective SQ 90.5% (181) | Local SQ 90.0% (180)
>
> Selective SQ worked mechanically (6.19s mean 20-candidate 36L replay; Step 10 L3 152x outlier -> -16.71% held-out logits L2; Steps 38/58 rejected +2.97%/+2.05% overfit updates), yet gave no Test-200 gain over Direct MXFP8 in this 1-seed run:
> - Step 10/21 cut held-out logits L2 (-16.71%, -1.78%) while raising KL(P_bf16||P_cand) (+95.2%, +54.9%)
> - Direct MXFP8 (block-32) already hit 91.0% / 92.0% best here
>
> Next ablations: KL-gated selection & NVFP4 (block-16).
> https://github.com/wengeezhang/QoreRL/blob/main/docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md

---

## Option B — 中文版推文草稿（真实坦诚复盘风，配图 01 + 02 + 03）

> 在单张 B200 上跑完了 QoreRL 的 Qwen3-8B 四组同起点（60 个 rollout batch、`seed=42`、GSM8K 同步 GRPO）实机对比，如实汇报当前的真实进展与暴露出来的问题：
>
> 📊 Test-200 贪婪评测终局（单随机种子 200 题）：
> BF16 `91.5%` (183/200, 37 upd) ｜ Direct MXFP8 `91.0%` (182, 峰值 `92.0%`, 39 upd) ｜ 新版选择性校准 `90.5%` (181, 41 upd) ｜ 旧版局部校准 `90.0%` (180, 38 upd)
>
> ✅ 跑通并验证有效的机制：
> 1. 选择性整模型搜索与留出集门控按设计闭环工作：Step 10 抓出 L3 的 152.3× 离群通道，用 `only_L3:2^k` 将 36 层 `heldout` 整模型 logits L2 压低 `-16.71%`（同窗口 `True local shadow` 在 `heldout` 恶化 `+2.85%`，7 层 `positive_subset` 在 `select` 恶化 `+4.57%`）；Step 38/58 拦截了两轮在 `select` 刷分但在 `heldout` 倒退（`+2.97%` / `+2.05%`）的更新；
> 2. 4 级加速重放下，8B 单轮 20 候选 36 层评估耗时 `6.19s`（命中采纳时外加 `~14.8s` 权重转换发布）。
>
> ⚠️ 如实暴露的两个关键发现：
> 1. 在本次单随机种子 60 batch 实验中，动态 SmoothQuant 相比 Direct MXFP8 未观测到端到端准确率正收益（`180–183/200` 仅差 1–3 题，假设与 MXFP8 `block-32` 局部共享指数已限制单离群通道受影响范围有关）；
> 2. 实测指标方向背离：Step 10 / 21 虽然降低了全词表 `heldout` `Relative L2`（`-16.71%` / `-1.78%`），但 `KL(P_bf16 || P_cand)` 反而升高（`+95.2%` / `+54.9%`）；且 64 token 的小 `select` 集在 Step 58 出现了 12 层全改过拟合挤出单层候选的现象。
>
> 下一步待验证方向：在当前配置下优先直接用 Direct MXFP8；下一步实验聚焦基于已记录 `candidate_kl` 的策略 KL 门控消融，以及硬件量化粒度更受限的 NVFP4（`block-16` 4-bit）。
>
> 完整报告与离线面板：https://github.com/wengeezhang/QoreRL/blob/main/docs/b200-qwen3-8b-4arms-report.zh-CN.md
