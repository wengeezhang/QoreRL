# 2026-12-03 Native B200 4-Arm Benchmark: `Qwen3-8B` 60-Step GSM8K Comparison

**English** · [简体中文](README.zh-CN.md) · [Full Deep-Dive Analysis (zh-CN)](../../b200-qwen3-8b-4arms-report.zh-CN.md) · [`04-selective-sq` Interactive Report](report-selective-sq.html) · [`03-local-sq` Interactive Report](report-local-sq.html)

This directory archives the native single-GPU NVIDIA B200 (`183,359 MiB` HBM3e, temporary Runpod `US-NE-1` Pod `2qgvscp0up1rix`, destroyed immediately after artifact verification with zero remaining active cloud resources) 4-arm matched benchmark on **`Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`, 36 layers)** over **60 synchronous GRPO steps** (`8 prompts × 4 rollouts = 32` trajectories/step across 480 unique GSM8K training problems, `seed=42`, source commit `c10285e`), with greedy Pass@1 evaluation on a strictly disjoint 200-problem GSM8K test split (`Step 0, 20, 40, 60`).

## 1. Matched 4-Arm Summary

All three low-precision arms scope the same 12 `mlp.down_proj` layers (`[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 34]`) to native Blackwell MXFP8 (`e4m3-e8m0-block32`); both SmoothQuant arms start with identity scales on `[6, 12, 18, 24, 30]`, `allow_layer_expansion=True`, `refresh_every_optimizer_steps=10`, `max_rows=256`, and `min_relative_improvement=0.01`.

| Arm | Test-200 Curve (`Step 0 → 20 → 40 → 60`) | Test-200 Final / Best | Train Reward (`1–20 → 41–60`) | Mean `\|Δlog p\|` | Mean Clip % | Calib Applied / Windows (Mean s) | Wall Time | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-bf16` | `42.5% → 85.5% → 91.0% → 91.5%` | **`91.5%`** (183) / `91.5%` | `70.9% → 90.9%` (`84.4%` all) | **`0.00578`** | **`0.052%`** | `0 / 0` | **`31.8 min`** | **`175,610`** |
| `02-direct-mxfp8` | `46.0% → 88.5% → 92.0% → 91.0%` | `91.0%` (182) / **`92.0%`** | `71.1% → 92.3%` (**`84.9%`** all) | `0.00975` | `0.099%` | `0 / 0` | `36.0 min` | `178,968` |
| `03-local-sq` | `46.0% → 86.0% → 91.0% → 90.0%` | `90.0%` (180) / `91.0%` | `70.8% → 91.9%` (`84.9%` all) | `0.00926` | `0.103%` | `3 / 3` (`0.25s`) | `72.0 min` | `178,146` |
| `04-selective-sq` | `46.0% → 84.5% → 91.0% → 90.5%` | **`90.5%`** (181) / `91.0%` | `71.1% → 91.9%` (`84.0%` all) | `0.00932` | `0.104%` | **`2 / 4` (`6.19s`)** | **`60.7 min`** | **`175,688`** |

## 2. Key Findings

1. **Selective full-model calibration (`04-selective-sq`) outperformed legacy `local` calibration (`03-local-sq`) in final accuracy (`90.5%` vs. `90.0%`), wall-clock speed (`60.7 min` vs. `72.0 min`), and peak memory (`175.7 GiB` vs. `178.1 GiB`)**:
   - Legacy `03-local-sq` blindly accepted `3 / 3` updates (`[L33]` at Step 10, `[L9, L34]` at Step 21, `[L3, L27, L33]` at Step 42), causing Test-200 accuracy to regress from `91.0%` at Step 40 down to `90.0%` at Step 60.
   - `04-selective-sq` discovered an extreme outlier in `L3` (`outlier_score = 152.3`) at Step 10 and selected **`only_L3:power_of_two`**, cutting held-out 36-layer full-model logits Relative L2 by **`-16.71%`** (`0.02779 → 0.02315`) while `compare_local` (`local_shadow` `[L34]`) regressed held-out logits L2 by **`+2.85%`** and 7-layer `positive_subset:continuous` regressed `select` L2 by **`+4.57%`**. At Step 21, `only_L9:continuous` cut held-out logits L2 by **`-1.78%`** while `local_shadow` (`[L3, L34]`) regressed **`+4.30%`** and `all_fitted` regressed **`+24.5%`**. At Steps 38 and 58, the unbiased `heldout` gate caught `select`-split overfitting (`+2.97%` and `+2.05%` held-out regressions) and rejected both updates.
   - With all 4 large-model calibration speedups enabled (`evaluate_all_heldout=False`, 2D batched padding, `cache_prefix_activations=True`, `max_singleton_layers=8`), each 20-candidate 36-layer `8B` calibration window took **`6.19s` mean** (`6.03s – 6.30s`).
2. **Actionable Discovery — `151,936`-Vocab `Relative L2` vs. Softmax `KL` Divergence**:
   - Block-32 microscaled MXFP8 (`02-direct-mxfp8`) already achieved `91.0%` (`182/200`, 1 problem behind `bf16`'s `183/200 = 91.5%`), though with `+68.7%` higher mean `|Δlog p|` (`0.00975` vs. `0.00578`) and `1.9×` higher clip fraction (`0.099%` vs. `0.052%`). Both SmoothQuant arms narrowed mean `|Δlog p|` by `~4.5%` (`0.00926 – 0.00932`).
   - Crucially, `04-selective-sq` telemetry shows that while `only_L3:power_of_two` (Step 10) and `only_L9:continuous` (Step 21) reduced 151,936-dim Euclidean logits `Relative L2` by `-16.71%` and `-1.78%`, softmax **`KL(P_bf16 || P_cand)` simultaneously rose** (`0.00078 → 0.00153` and `0.00103 → 0.00160`) because Euclidean L2 weights ~151,900 near-zero-probability negative tail logits equally with the top active tokens. Ranking and gating `selective` candidates directly on **`KL(P_bf16 || P_cand)`** (already computed in `CalibrationReplay`) and evaluating harsher `NVFP4` / 36-layer scopes are the clear next steps.
3. **Single-GPU `8B` Infrastructure Optimizations Validated**:
   - `AdamW(fused=True)` (`-30.5 GiB` temporary buffers), `register_post_accumulate_grad_hook` (`-15.3 GiB` backward gradient peak), and cached GPU→`/dev/shm` `mmap` weight streaming (`mean_sync_s` cut from `62.01s` to **`13.37s – 14.86s`**) kept peak single-B200 collocated memory within `175.6 – 179.0 GiB / 183.4 GiB`.
