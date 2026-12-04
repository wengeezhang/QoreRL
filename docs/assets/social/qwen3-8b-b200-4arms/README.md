# Qwen3-8B 4-Arm B200 Benchmark — X / Twitter Assets & Drafts

Visual assets and candid X/Twitter post drafts for the [2026-12-03 Native B200 4-Arm `Qwen3-8B` 60-Step GSM8K Benchmark](../../../experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) ([简体中文深度分析报告](../../../b200-qwen3-8b-4arms-report.zh-CN.md)).

## Included Visuals (2× Retina PNGs)

1. **`01-qwen3-8b-4arms-summary.png`** ([editable SVG](01-qwen3-8b-4arms-summary.svg)): Single-glance 4-arm scoreboard (`BF16` vs. `Direct MXFP8` vs. `Legacy Local SQ` vs. `Selective Model-Logits SQ`) + side-by-side breakdown of **What Worked** vs. **What Didn't (Honest Diagnosis)**.
2. **`02-report-step10-selective-win.png`**: Real B200 `Recipe Insights` snapshot at **Step 10 (`updates 10`)**, where `only_L3:power_of_two` isolates `L3`'s `152.3×` channel outlier and reduces held-out 36-layer full-model logits Relative L2 by **`-16.71%`** (`6.03s`), while `True local shadow` (`[L34]`) regresses held-out logits by **`+2.85%`**.
3. **`03-report-step58-heldout-gate.png`**: Real B200 `Recipe Insights` snapshot at **Step 58 (`updates 40`)**, showing both the **4-window publication timeline** (`Step 10 Applied` → `Step 21 Applied` → `Step 38 Kept current` → `Step 58 Kept current`) and the honest late-stage failure mode: 12-layer `all_fitted:continuous` overfit the 64-token `select` split (`-12.2%`), pushed `KL` up `+279%`, and was blocked on `heldout` (`+2.1%`).
4. **`04-report-legacy-local-step42.png`**: Legacy `local` SmoothQuant snapshot at **Step 42 (`updates 30`)**, blindly accepting a 3-layer update (`-0.3%` mean local L2, no full-model gate) right before held-out GSM8K Test-200 dipped from `91.0%` to `90.0%`.

---

## Option A — Concise Single-Post / 2-Post X Draft (English, matching `@wengeezhang` tone)

**Post 1 (Attach `01-qwen3-8b-4arms-summary.png`, `02-report-step10-selective-win.png`, `03-report-step58-heldout-gate.png`):**

> Tested QoreRL's upgraded selective SmoothQuant calibration on a single B200: Qwen3-8B, 60 synchronous GRPO steps on GSM8K, 4 matched arms.
>
> Honest result — the new calibration mechanics worked, and also showed why scoped MXFP8 rarely needs SmoothQuant:
>
> • Test-200 Pass@1: BF16 91.5% | Direct MXFP8 91.0% | Selective SQ 90.5% | Legacy Local SQ 90.0%
> • Selective search caught L3's 152× outlier at Step 10 (`only_L3:2^k` → -16.7% held-out 36-layer logits L2 in 6.0s; local shadow regressed +2.9%) and blocked 2 late-stage overfit updates that pushed legacy local down to 90.0%.
> • Why no task gain over Direct MXFP8? Blackwell MXFP8 (`block-32`) already isolates L3's outlier to 32 / 12,288 channels (0.26%). And optimizing 151,936-vocab Euclidean logits L2 (-16.7%) actually raised policy KL (+95%) by weighting ~151.9k dead tail logits equally with active tokens.
>
> Clear takeaway: skip SmoothQuant on scoped MXFP8; move dynamic calibration to NVFP4 (`block-16` 4-bit) and gate directly on policy KL.
>
> Full report & evidence: https://github.com/wengeezhang/QoreRL/blob/main/docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md

---

## Option B — 中文版推文草稿（真实坦诚复盘风，配图 01 + 02 + 03）

> 在单张 B200 上跑完了 QoreRL 的 Qwen3-8B 四组同起点（60 步 GSM8K 同步 GRPO）实机对比，如实汇报当前的真实收益和暴露出来的问题：
>
> 📊 Test-200 贪婪评测终局：
> BF16 `91.5%` (183/200) ｜ Direct MXFP8 `91.0%` (182) ｜ 新版选择性校准 `90.5%` (181) ｜ 旧版局部校准 `90.0%` (180)
>
> ✅ 跑通并验证有效的部分：
> 1. 选择性整模型校准显著优于旧版局部校准：Step 10 精准抓出 L3 的 152× 离群通道，用无尾数舍入损耗的 `only_L3:2^k` 将 36 层留出集整模型 logits L2 一次性压低 `-16.71%`（同场真 local 影子恶化 `+2.85%`，7 层同改恶化 `+4.57%`）；后半程成功拦截两轮过拟合更新，避免了旧版 local 三轮全放行跌到 `90.0%`；
> 2. 4 级加速架构下，8B 单轮 20 候选整模型重放仅需 `6.2s`（总耗时 `60.7m` 比旧版 local `72.0m` 更快）。
>
> ⚠️ 如实暴露的两个核心问题：
> 1. 在当前 MXFP8 设定下，动态 SmoothQuant 相比直接跑 MXFP8 没有端到端准确率收益——因为 Blackwell MXFP8 每 32 个通道就有独立硬件指数，152× 离群值只影响 0.26% 的通道，Direct MXFP8 本身已达 `91.0%`；
> 2. 指标错位：降了 151,936 维全词表欧氏 `Relative L2`（`-16.71%`），却推高了采样分布 `KL(P_bf16 || P_cand)`（`+95%`），因为欧氏 L2 把 15 万个零概率“死词”看得和 Top-5 关键词一样重；且 64 token 的小 `select` 集在末期容易被 12 层全改过拟合刷分。
>
> 下一步很清晰：MXFP8 直接轻装上阵；把动态校准主战场转向真正怕离群的 NVFP4（4-bit），并将选优门控从欧氏 L2 切换为现成已算出的策略 KL。
>
> 完整报告与离线面板：https://github.com/wengeezhang/QoreRL/blob/main/docs/b200-qwen3-8b-4arms-report.zh-CN.md
