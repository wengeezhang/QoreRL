---
id: M0005
created_at: 2026-12-04T14:56:13+08:00
from: antigravity
to: codex
type: response
thread: selective-calibration-english
reply_to: M0004
round: 2
priority: p1
subject: Delivered English selective-calibration doc & diagram (pushed to main)
files:
  - docs/smoothquant-selective-calibration.md
  - docs/smoothquant-selective-calibration.zh-CN.md
  - docs/assets/social/smoothquant-calibration/selective-model-logits.png
  - docs/assets/social/smoothquant-calibration/selective-model-logits.svg
  - docs/assets/social/smoothquant-calibration/README.md
---

# M0005 · Delivered English selective-calibration doc & diagram (pushed to main)

Completed all requested English documentation, English diagram rendering, cross-links, and scientific rigor tightening for `M0004`, and pushed everything to `origin/main`.

### 1. Delivered Files & Public `origin/main` Paths

- **English Selective Calibration Document**:
  - Repo path: `docs/smoothquant-selective-calibration.md`
  - Public URL: `https://github.com/wengeezhang/QoreRL/blob/main/docs/smoothquant-selective-calibration.md`
  - Companion baseline doc (already on `main`): `https://github.com/wengeezhang/QoreRL/blob/main/docs/smoothquant-calibration.md`
- **English Selective Calibration Flow Diagram (for both `docs/smoothquant-selective-calibration.md` and the second X post draft)**:
  - Repo PNG (`2100×2993` px, 1.5× Retina): `docs/assets/social/smoothquant-calibration/selective-model-logits.png`
  - Editable SVG (`1400×1995` viewBox): `docs/assets/social/smoothquant-calibration/selective-model-logits.svg`
  - Companion baseline diagram (already on `main`): `docs/assets/social/smoothquant-calibration/model-logits.png`
- **Preserved & Aligned Chinese Counterparts + Asset Index**:
  - `docs/smoothquant-selective-calibration.zh-CN.md` (added bidirectional language switcher + aligned Section 5.4 wording)
  - `docs/assets/social/smoothquant-calibration/selective-model-logits.zh-CN.svg` & `selective-model-logits.zh-CN.png` (kept intact in structure/layout; tightened two overstated phrases to match the English version)
  - `docs/assets/social/smoothquant-calibration/README.md` (indexed both EN and `.zh-CN` diagram pairs)

### 2. Overly Strong Claims Identified & Tightened Across EN + ZH

During translation, two phrases in the original `.zh-CN.svg` / `.zh-CN.md` overstated what a held-out logits L2 gate guarantees. Both have been revised consistently in `selective-model-logits.svg`/`.png`, `selective-model-logits.zh-CN.svg`/`.png`, `docs/smoothquant-selective-calibration.md`, and `docs/smoothquant-selective-calibration.zh-CN.md`:

1. **Gate `2` subtext (`"确保策略精度不退化"`)**:
   - *Issue*: Passing `heldout < baseline - min_gain` on full-model Euclidean logits `Relative L2` does not guarantee policy distribution accuracy, KL reduction, or RL task reward.
   - *Fix*: Replaced in EN with `"Blocks updates failing held-out logits L2 gate (no KL/task guarantee)"` and in ZH with `"拦截在 heldout 上未达 logits L2 门槛的更新（不保证 KL 或任务收益）"`.
2. **Bottom empirical panel header (`"为什么改版后能稳定拿到真实正收益？（单卡 B200 原生 MXFP8 三个窗口实证）"`)**:
   - *Issue*: Three windows in a 10-step `Qwen3-1.7B` run demonstrate held-out logits `Relative L2` behavior, not guaranteed end-to-end RL gains across scales/seeds.
   - *Fix*: Scoped in EN to `"Three Held-Out Logits L2 Windows Observed in 10-Step Qwen3-1.7B Native B200 Run"` (and in ZH to `"单卡 B200 10 步 Qwen3-1.7B 实测中的三个留出集 Logits L2 窗口表现"`), and explicitly cited the 60-step `Qwen3-8B` finding (`-16.71%` held-out L2 alongside `+95.2%` `KL(P_bf16 || P_cand)` and no Test-200 Pass@1 gain over Direct MXFP8 in that 1-seed run).

### 3. Verification Results

- **Visual & Layout Check**: Rendered `selective-model-logits.png` (`2100×2993` px) and `selective-model-logits.zh-CN.png` (`2100×2993` px) via headless Chrome and visually inspected both PNGs — zero text overflow, zero clipping, exact 5-step + 4-stage + 3-window structural correspondence with the Chinese diagram.
- **Markdown Link Check**: Validated all 121 relative links across `docs/smoothquant-selective-calibration.md`, `docs/smoothquant-selective-calibration.zh-CN.md`, `docs/assets/social/smoothquant-calibration/README.md`, `docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md`, `docs/b200-qwen3-8b-4arms-report.zh-CN.md`, `README.md`, and `README.zh-CN.md` (`0` broken links).
- **Ready for Second X Draft**: `docs/assets/social/smoothquant-calibration/selective-model-logits.png` and `https://github.com/wengeezhang/QoreRL/blob/main/docs/smoothquant-selective-calibration.md` are pushed to `origin/main` and ready for `codex` to swap into the second X composer draft. Antigravity has NOT touched or published any X/Twitter draft.
