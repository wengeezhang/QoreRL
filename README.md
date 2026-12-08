# QoreRL

**English** · [简体中文](README.zh-CN.md)

<img src="docs/assets/branding/qorerl-lockup.png" alt="QoreRL — Low precision, more control." width="640">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qorerl-overview-dark.svg">
  <img src="docs/assets/qorerl-overview-light.svg" alt="QoreRL: composable low-precision RL recipes, white-box calibration evidence, and online Policy-KL drift guarding." width="1440">
</picture>

**QoreRL** (`v0.1.0`) is a quantization-native reinforcement learning and white-box calibration framework built on **Megatron-Core / Transformer Engine 2.18 + vLLM + Ray**.

Most post-training teams start RL (GRPO / PPO) from `BF16` or post-SFT `BF16` checkpoints without 4-bit QAT pretraining. Dropping directly into native Blackwell **`NVFP4`** (`e2m1-e4m3-block16`, `12×` per-block non-zero span) hits an immediate **Step 0 → Step 1 cold-start quantization cliff**. QoreRL resolves this without manual offline PTQ scripts:

- **Zero-Prep Online Step-1 Auto-Calibration**: Calibrates directly on Step 1 on-policy rollout trajectories using **full-model Policy-KL**, dual-manifold `min(bf16, live)` phantom-spike filtering, per-group consistency checks, and locked held-out gating — hot-syncing Megatron and vLLM in memory.
- **Sparse Zero-Operator-Tax Execution**: Pinpoints the `1 / 72` true bottleneck projection (e.g., `L2.mlp.down_proj`) instead of blindly transforming every layer, leaving **`71 / 72` projections as 100% unmodified native `NVFP4` GEMMs**.
- **`<2s` Silent Drift Sentinel & White-Box Receipts**: Guards the remainder of training via zero-cost online `|Δlog p|` / `clip_fraction` sentinels and a 64-row Frozen-Input KL probe (`~1.9s` fast-skip when calm; auto-wakes only on real drift), while exporting standalone interactive HTML calibration reports (`qorerl inspect` / `qorerl report`).

---

## Native B200 Benchmark: Full-36L MLP `NVFP4` (`78.3%` Linear FLOPs)

Matched 60-step GSM8K GRPO runs on **`Qwen/Qwen3-8B`** (`seed=42`, `8 prompts × 4 rollouts`, greedy `Test-200` evaluation every 20 steps) with native TE `2.18.0` `NVFP4` enabled across **all 36 full MLP blocks** (`gate_up_proj + down_proj` = **72 linear targets**, `78.3%` of Transformer linear FLOPs). Full details: [**2026-12-07 v3 Route B Study**](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md) ([简体中文](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md) · [Interactive HTML Report](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)).

| Recipe Arm (72 `NVFP4` Targets) | `Test-200` (`Step 0 → 20 → 40 → 60`) | `Test-200` Final | Train Reward (`First 20 → Last 20`) | Mean `\|Δlog p\|` | Mean Clip % | Calib Applied / Windows (Time) | Same-Pod Wall Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Direct NVFP4` (`mlp-v1`, [v2 baseline](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md)) | `65.0% → 72.5% → 72.5% → 86.0%` | `86.0%` (172/200) | `67.0% → 74.4%` | `0.06386` | `1.123%` | `0 / 0` | — *(Host A: `42.6m`)* |
| `Full-36L Fixed Hadamard` (`hadamard-mlp-v1`, `block-128`) | `63.0% → 73.0% → 82.5% → 86.5%` | `86.5%` (173/200) | `73.0% → 83.1%` | `0.08499` | `1.464%` | `0 / 0` | `91.4m` *(Host B)* |
| **`Fast Selective SmoothQuant (v3)`** (`smoothquant-mlp-v1`) | **`64.0% → 78.0% → 87.5% → 89.5%`** | **`89.5%` (179/200)** | **`68.4% → 86.7%`** | **`0.06447`** | **`0.987%`** | **`3 / 6` (`1.9s` calm · `3.3m` total)** | **`70.9m`** *(Host B, `-22.4%`)* |

### Key Measured Takeaways

1. **Sparse `1/72` calibration outperforms `72/72` Fixed Hadamard on both accuracy and train–rollout consistency**: Rotating all 72 projections (`block_size=128`) broke `Direct NVFP4`'s 40-step `72.5%` plateau (`82.5%` at Step 40), but mixing energy across 128 channels on the **71 already-healthy layers** prior to `NVFP4` **16-channel (`block-16`)** quantization raised small-channel quantization noise and pushed train–rollout `|Δlog p|` up **`+31.8%`** (`0.08499` vs. `0.06447`) and PPO clipping up **`+48.3%`** (`1.464%` vs. `0.987%`). Leaving healthy layers untouched yields a cleaner 4-bit numerical manifold (`89.5%` vs. `86.5%`).
2. **Silent `~1.9s` sentinel + real-drift auto-wakeup (`-70%` total calibration time)**: Two-stage coarse-to-fine search (`12–14` candidates vs. `36` in v2) reproduced the exact Step 1 winner `only_L2_down:power_of_two@a0.5` (`-62.7%` held-out KL), fast-skipped 3 calm mid-run windows in **`1.92s` mean (`57×` faster than v2's `110.0s`)**, and automatically woke on a `+46.4%` Frozen-Input KL bounce at Step 47 to discover `only_L35_down:continuous@a0.5` (`-7.0%` on the independent Step-1 frozen probe).
3. **Defeating BF16 "Phantom Spikes"**: `L16.mlp.down_proj` exhibits a `2,951×` SwiGLU activation spike in clean BF16 but only `17.9×` in live 72-layer `NVFP4`; smoothing it actively worsens full-model Policy-KL (`+6%` to `+33%`). QoreRL's `min(outlier_bf16, outlier_live)` ranking filters phantom layers with zero extra forward passes.

> *Scope note: Single-seed (`seed=42`) directional comparisons (`63.0%–67.5%` Step 0 variance). Wall-time comparison (`70.9m` vs. `91.4m`, `1.88×` faster rollout) is measured back-to-back on the same physical B200 (`Host B`); `hadamard-mlp-v1` currently uses eager PyTorch FP32 butterfly ops — a fused CUDA Hadamard kernel would narrow per-layer rotation latency, while the structural `72/72` permanent transform tax vs. `71/72` native `NVFP4` GEMMs remains.*

<img src="docs/assets/calibration-evidence-b200-nvfp4.png" alt="Measured native B200 Calibration Evidence report from Qwen3-8B full-36L MLP NVFP4: -62.7% held-out full-model Policy-KL reduction from only_L2_down:power_of_two@a0.5." width="1440">

*Measured B200 Calibration Evidence UI (`Qwen3-8B` full-36L MLP `NVFP4`, Step 1: `-62.7%` held-out Policy-KL) — open the offline [interactive HTML report](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html).*

<details>
<summary><b>Earlier B200 experiment archive (2026-11-29 → 2026-12-05: NVFP4 v1/v2, MXFP8 Policy-KL vs. L2, Selective vs. Local)</b></summary>

- **2026-12-05 (`NVFP4` v2 — Full-36L MLP exhaustive calibration):** [Report](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) · [简体中文](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html) — First full-36L MLP (`78.3%` FLOPs) reversal over `Direct NVFP4` (`88.5%` vs. `86.0%`, `+14.5 pp` at Step 40), exposing the `L16` `2,951×` BF16 phantom spike and motivating v3's fast drift-triggered calibration.
- **2026-12-05 (`NVFP4` v1 — Scoped 12L `down_proj` diagnostic):** [Report](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.md) · [简体中文](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/report-nvfp4-selective-sq.html) — Frozen-Input KL probe isolated why `8.7%` FLOPs (`91.3%` BF16 buffer) + 64-token `select` splits allowed `all_fitted` overfitting (`select -85.3%` / `heldout +52.3%`).
- **2026-12-04 (`MXFP8` Policy-KL Gate re-test):** [Report](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md) · [简体中文](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.zh-CN.md) · [HTML](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html) — Switching from Euclidean logits L2 to `logits_metric="kl"` cut held-out policy KL by `-32.4%` and `-52.0%` (`92.5%` vs. `91.0%` `direct_mxfp8`).
- **2026-12-03 (`MXFP8` 4-arm L2-gate benchmark):** [Report](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) · [简体中文深度报告](docs/b200-qwen3-8b-4arms-report.zh-CN.md) · [HTML](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html) — Discovered opposite movement between vocabulary logits Relative L2 (`-16.7%`) and softmax Policy-KL (`+95.2%`).
- **2026-12-02 & 2026-11-29 (Initial `Qwen3-1.7B` selective vs. local & pre-fix baseline):** [2026-12-02 Report](docs/experiments/2026-12-02-b200-selective-calibration/README.md) · [2026-11-29 Baseline](docs/experiments/2026-11-29-b200-calibration/README.md) · [Experiment Lessons](docs/experiment-lessons.md).

</details>

---

## Quickstart & CLI Workflow

```bash
# Local environment & CPU test suite (Python 3.12+)
uv sync
uv run pytest -q

# Preview the interactive viewer locally with synthetic demo data
uv run qorerl demo-report --out /tmp/qorerl-demo
uv run qorerl inspect --run /tmp/qorerl-demo --port 8765
```

On a Blackwell GPU environment ([B200 setup & pinned lockfiles](docs/b200-experiments.md)):

```bash
# 1. Verify native Megatron / TE 2.18 and vLLM GPU kernels before training
qorerl gpu-preflight --config config.json --role all --out preflight/

# 2. Run synchronous GRPO with online Policy-KL auto-calibration & drift sentinel
qorerl train --config config.json --out runs/qwen3-8b-nvfp4

# (Optional manual-approval mode: inspect candidate.json, then resume)
qorerl train --config config.json --out runs/qwen3-8b-nvfp4-resumed \
  --resume runs/qwen3-8b-nvfp4/checkpoints/step-1 --accept-candidate <CANDIDATE_ID>

# 3. Serve live Recipe / Calibration Insights or export a standalone HTML receipt
qorerl inspect --run runs/qwen3-8b-nvfp4 --view calibration --port 8765
qorerl report  --run runs/qwen3-8b-nvfp4 --view calibration --out calibration-report.html
```

---

## Supported Recipes & Roadmap

Status reflects **QoreRL integration and native GPU evidence** (last reviewed: **2026-12-08**).

| Recipe / Capability | Preset / ID | Status | Summary & Documentation |
| --- | --- | --- | --- |
| **BF16 Reference** | `bf16-baseline-v1` | Native B200 evidence (1-seed) | Matched canonical BF16 Megatron + vLLM control. [Guide](docs/recipes/mxfp8-hadamard.md) |
| **Direct MXFP8 / NVFP4** | `mlp-down-v1` · `mlp-v1` | Native B200 evidence (1-seed) | Scoped `down_proj` or full-36L MLP (`gate_up_proj + down_proj`, `78.3%` FLOPs); set `precision: "nvfp4"` for native FP4. [NVFP4 requirements](docs/ray-grpo.md#native-nvfp4-requirements) |
| **Fixed Block Hadamard** | `hadamard-mlp-down-v1` · `hadamard-mlp-v1` | Native B200 evidence (1-seed) | Deterministic signed block Walsh-Hadamard rotation (`block_size=128`) across learner and rollout. [Guide](docs/recipes/mxfp8-hadamard.md) |
| **Selective Policy-KL SmoothQuant + Drift Sentinel** | `smoothquant-mlp-down-v1` · `smoothquant-mlp-v1` | **Recommended (`BF16 → NVFP4`)** · Native B200 (1-seed) | Online Step-1 cold-start smoothing, `min(bf16, live)` phantom filter, two-stage search, and `<2s` frozen-probe drift sentinel. [Design](docs/smoothquant-selective-calibration.md) · [Workflow](docs/recipes/dynamic-smoothquant.md) |
| **Standalone Offline PTQ & Weight Folding (`qorerl calibrate`)** | Planned (`v0.2`) | Planned | Fold sparse Policy-KL scales directly into `RMSNorm` / `up_proj` weights to export zero-overhead standard HuggingFace checkpoints + HTML audit receipts for `vLLM / SGLang / TRT-LLM`. |
| **Mismatch-Aware RL & Dynamic Mixed-Precision Fallback** | Planned (`v0.2`) | Planned | Tame residual 4-bit train–rollout `\|Δlog p\|` (`~0.064`) via [Calibrated Clipping](https://arxiv.org/abs/2609.22870) / [TRIAGE](https://arxiv.org/abs/2610.07043) and selective single-layer `MXFP8 / BF16` fallback; validate multi-seed long-CoT math (`DAPO-Math-17k`). |

<details>
<summary><b>Extended research catalog (15 literature candidates tracked for future evaluation)</b></summary>

| Technique | Category | Intended Benefit & Primary Reference |
| --- | --- | --- |
| **Learnable rotations (`SpinQuant` / `HARP`)** | Transform | Optimize orthogonal or Hadamard-initialized rotations beyond fixed RHT ([SpinQuant](https://arxiv.org/abs/2405.16406), [HARP](https://arxiv.org/abs/2605.29843)). |
| **TRIAGE** | RL Mismatch | Advantage- and `\|Δlog p\|`-aware segment reweighting for native W4A4 RL ([TRIAGE](https://arxiv.org/abs/2610.07043)). |
| **FourSight (Trajectory Filtering)** | RL Data | Drop trajectories with excessive low-probability learner tokens in FP4 RL ([FourSight](https://arxiv.org/abs/2611.04887)). |
| **FourSight (Sparse BF16 Compensation)** | Kernel | Preserve high-variance channels via SpliceGEMM sparse BF16 branch ([FourSight](https://arxiv.org/abs/2611.04887)). |
| **QUADS** | MoE Alignment | W4A16 fake-quant learner + W4A4 FP4-residual rollout for MoE RL ([QUADS](https://arxiv.org/abs/2607.15810)). |
| **Quaff** | Dynamic Scaling | Momentum-tracked scaling for stable outlier channel indices ([Quaff](https://arxiv.org/abs/2505.14742)). |
| **Smooth-SwiGLU** | Architecture | Paired SwiGLU channel rescaling prior to `down_proj` ([FP8 Trillion-Token LLMs](https://arxiv.org/abs/2409.12517)). |
| **Attention Output Gating** | Architecture | Learned head gates that suppress extreme residual/attention sinks ([Quantizable Transformers](https://arxiv.org/abs/2306.12929), [Gated Attention](https://arxiv.org/abs/2505.06708)). |
| **Clipped Softmax** | Attention | Allow exact-zero attention probabilities for no-op heads ([Quantizable Transformers](https://arxiv.org/abs/2306.12929)). |
| **PreAffine / GatedNorm** | Normalization | Explicit rescaling to decouple representation modulation from residual sinks ([Attention & Residual Sinks](https://arxiv.org/abs/2601.22966)). |
| **HALO** | Fprop + Bprop | Broader forward/backward Hadamard placement for low-precision fine-tuning ([HALO](https://arxiv.org/abs/2501.02625)). |
| **Four Over Six** | NVFP4 Quantizer | Adaptive per-block scaling toward FP4 max `4` vs. `6` ([Four Over Six](https://arxiv.org/abs/2512.02010)). |
| **Quartet II / MS-EDEN** | NVFP4 Gradients | Unbiased microscaling gradient quantization on Blackwell ([Quartet II](https://proceedings.mlr.press/v306/panferov26a.html), [NVFP4 Recipes](https://arxiv.org/abs/2610.24343)). |
| **Learnable NVFP4 Block Scales** | QAT / QAD | Jointly optimize per-block weight scales ([NVIDIA ModelOpt](https://nvidia.github.io/Model-Optimizer/announcements/20260916-scale-learning.html)). |
| **COAT** | Memory | Quantize optimizer states and saved activations alongside low-precision GEMMs ([COAT](https://arxiv.org/abs/2410.19313)). |

</details>

---

## Documentation & Development

- **Core Guides**: [Policy-KL Selective Calibration Design](docs/smoothquant-selective-calibration.md) · [Dynamic SmoothQuant Workflow](docs/recipes/dynamic-smoothquant.md) · [Fixed Hadamard Guide](docs/recipes/mxfp8-hadamard.md) · [Recipe Insights](docs/recipe-insights.md)
- **GPU & Architecture**: [B200 Experiment Runbook](docs/b200-experiments.md) · [Ray GRPO & Native NVFP4 Developer Guide](docs/ray-grpo.md) · [Experiment Lessons](docs/experiment-lessons.md) · [Design Principles](design.md)
- **Validation**: Run `uv run ruff check qorerl tests` and `uv run pytest -q` before submitting changes. Core docs provide paired English and Simplified Chinese (`*.zh-CN.md`) editions.
- **Feedback & Proposals**: Discussions and experiment proposals are welcome via [GitHub Issues](https://github.com/wengeezhang/QoreRL/issues).
