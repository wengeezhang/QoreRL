# QoreRL

**English** · [简体中文](README.zh-CN.md)

<img src="docs/assets/branding/qorerl-lockup.png" alt="QoreRL — Low precision, more control." width="640">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qorerl-overview-dark.svg">
  <img src="docs/assets/qorerl-overview-light.svg" alt="QoreRL project vision: turn quantization and error-mitigation research into tested, composable recipes; observe, pause, adjust, and resume training; explore automatic precision adaptation as a long-term goal." width="1440">
</picture>

QoreRL is a quantization-native reinforcement learning framework being built to make low-precision methods easier to reproduce, compare, and use in practical RL training.

It organizes low-precision RL around three pillars: **tested, composable precision recipes** (`MXFP8`, `NVFP4`, rotations, scaling, and mismatch corrections), **numerical diagnostics with guided checkpoint recovery** (observe a run, preserve recoverable state when alerts trigger, review measured evidence, and adjust the recipe before resuming), and **long-term research toward automatic precision adaptation**.

> **Current implementation (`v0.1.0`).** Synchronous GRPO on Ray (**Megatron-Core / Transformer Engine 2.18 + vLLM**) supports scoped low-precision execution (`MXFP8` by default, native `NVFP4` selectable) on either MLP down projections (`*-mlp-down-v1`) or full Transformer MLPs (`*-mlp-v1`: `gate_up_proj + down_proj`, `78.3%` linear FLOPs), fixed block Hadamard rotations, and selective Policy-KL dynamic SmoothQuant (with Frozen-Input drift probing, anti-overfitting group consistency, `min(bf16, live)` phantom-spike filtering, two-stage refinement, and `<2s` drift-triggered refresh). Users can pause with measured evidence and resume after review, or run auto-approved calibration. Single-seed native B200 evidence is archived below; multi-seed, long-CoT, and additional RL-mismatch recipes remain ongoing.

The [first recipe guide](docs/recipes/mxfp8-hadamard.md) includes matched BF16 / MXFP8 / MXFP8 + Hadamard configurations, execution scope, known costs, and the GPU validation procedure.

Recipe Insights makes each recipe's costs and numerical effects visible, layer by layer. Opt-in probes compare BF16, MXFP8, and MXFP8 + Hadamard on the same sampled learner inputs and weights, and Calibration Evidence audits every SmoothQuant proposal on held-out and frozen token splits. View the accumulating evidence locally (`qorerl inspect`) or export a standalone HTML report (`qorerl report`). [Usage and measurement scope](docs/recipe-insights.md).

<img src="docs/assets/calibration-evidence-b200-nvfp4.png" alt="Real native B200 Calibration Evidence report from the Qwen3-8B full-36L MLP NVFP4 run (Step 1): -62.7% held-out full-model policy KL reduction from only_L2_down:power_of_two@a0.5, outlier chart, and per-layer Top-8 breakdown with Show All toggle." width="1440">

*Measured native B200 calibration evidence (`Qwen3-8B` full-36L MLP `NVFP4`, Step 1: `only_L2_down:power_of_two@a0.5`, `-62.7%` held-out policy KL) — open the interactive [standalone HTML report](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html).*

**Measured GPU evidence:**
- **Latest milestone (2026-12-07 v3 — Full-36L MLP `NVFP4` Fixed Hadamard vs. Fast Drift-Triggered Selective SmoothQuant):** [Native B200 `Qwen3-8B` Route B Study](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md) ([简体中文报告](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.zh-CN.md) · [`03-nvfp4-selective-sq` report.html](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html)) compares full-36L `Fixed Hadamard` (`hadamard-mlp-v1`, 72 targets, `block_size=128`) head-to-head against fast drift-triggered `Selective SmoothQuant` (`smoothquant-mlp-v1`) back-to-back on the same physical B200 (`seed=42`, 60 GSM8K steps, `78.3%` linear FLOPs in native `NVFP4`, alongside the matched [v2 `Direct NVFP4` baseline](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) at `86.0%` / `172/200`, `72.5%` at Step 40):
  - **Accuracy & train–rollout mismatch**: `nvfp4_hadamard` broke `direct_nvfp4`'s mid-training plateau (`82.5%` at Step 40, `86.5%` / `173/200` final, `83.1%` last-20 reward), but rotating all 72 projections across 128 channels prior to `NVFP4` `block-16` quantization raised mean `|Δlog p|` to `0.08499` (`+31.8%` higher) and `clip_fraction` to `1.464%`. Leaving 71 healthy projections untouched, `nvfp4_selective_sq` reached **`89.5%` (`179/200`)** (`87.5%` at Step 40; `86.7%` last-20 reward) with lower `|Δlog p|` (**`0.06447`**) and clipping (**`0.987%`**).
  - **Fast calibration & `<2s` drift sentinel**: Two-stage coarse-to-fine search (`12–14` candidates vs. `36` in v2) + `min(bf16, live)` phantom-spike filtering cut total 6-window calibration time by **`70%`** (`660s → 199s`), fast-skipped 3 calm mid-run windows in **`1.92s` mean (`57×` faster)**, and auto-woke on a `+46.4%` Frozen-Input KL bounce at Step 47 to apply `only_L35_down:continuous@a0.5` (`-7.0%` on the independent Step-1 frozen probe). Same-pod wall time was **`70.9m` vs. `91.4m`** for `nvfp4_hadamard` (1-seed directional evidence; `hadamard-mlp-v1` uses PyTorch FP32 butterfly ops).
  - **Practical positioning of this first calibrated recipe**: Rather than periodic blind refitting, selective Policy-KL SmoothQuant serves `BF16` / post-SFT checkpoints entering `NVFP4` RL without offline PTQ (resolving the Step-1 cold-start cliff while keeping `71/72` layers as zero-overhead native `NVFP4` GEMMs, and double-serving as a white-box offline calibration framework).

<details>
<summary><b>Earlier B200 experiment archive (2026-11-29 → 2026-12-05: NVFP4 v1/v2, MXFP8 Policy-KL vs. L2, Selective vs. Local)</b></summary>

- **Full-36L MLP `NVFP4` reversal (2026-12-05 v2 — 72 targets, 78.3% linear FLOPs):** [Report](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) ([简体中文](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html)) — Expanding `NVFP4` to all 36 MLPs stalled `direct_nvfp4` at `72.5%` through Step 40 (`86.0%` final); anti-overfitting `nvfp4_selective_sq` caught `only_L2_down:power_of_two@a0.5` (`-62.7%` held-out KL), reached `88.5%` (`177/200`), and exposed the `2,951×` BF16 vs. `17.9×` live-NVFP4 SwiGLU phantom spike in `L16.down_proj`.
- **Scoped `NVFP4` diagnostic study (2026-12-05 v1 — 12L `down_proj`, 8.7% linear FLOPs):** [Report](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.md) ([简体中文](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md) · [HTML](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/report-nvfp4-selective-sq.html)) — Frozen-Input KL probe isolated why `8.7%` FLOPs (`91.3%` BF16 residual buffer) + 64-token `select` splits allowed unscreened `all_fitted` to hijack Step 41 (`-85.3%` select / `+52.3%` held-out).
- **Policy-KL gate `MXFP8` re-test (2026-12-04):** [Report](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md) ([简体中文](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.zh-CN.md) · [HTML](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html)) — Switching `select` and `heldout` gating to `logits_metric="kl"` reduced held-out policy KL by `-32.37%` and `-52.02%` (`92.5%` vs. `91.0%` `direct_mxfp8`).
- **4-arm L2-gate `MXFP8` study (2026-12-03):** [Report](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) ([简体中文完整报告](docs/b200-qwen3-8b-4arms-report.zh-CN.md) · [HTML](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html)) — Compared `bf16` (`183/200`), `direct_mxfp8` (`182/200`), `local_sq` (`180/200`), and `selective_sq` (`181/200`), revealing opposite movement between vocabulary logits L2 (`-16.71%`) and policy KL (`+95.2%`).
- **Mechanism validation & baseline (2026-12-02 & 2026-11-29):** [2026-12-02 `Qwen3-1.7B` Selective vs. Local](docs/experiments/2026-12-02-b200-selective-calibration/README.md) · [2026-11-29 Pre-fix Baseline](docs/experiments/2026-11-29-b200-calibration/README.md) · [What the experiments taught QoreRL](docs/experiment-lessons.md).

</details>

## Recipe catalog and roadmap

This catalog tracks quantization methods, error-mitigation techniques, and RL corrections available or planned for QoreRL recipes, along with research candidates. Status refers to **QoreRL integration**, not the maturity of the original paper. Last reviewed: **2026-12-08**.

- **Code ready · GPU unvalidated:** implementation and local tests are complete; native GPU execution, learning quality, and performance have not been validated.
- **Native B200 evidence (1-seed):** native execution and directional comparisons are archived on 1× B200; multi-seed and long-CoT acceptance remain open.
- **GPU validated:** native execution and multi-seed quality/cost results have been verified for a documented workload.
- **Planned:** selected for implementation, but not available yet.
- **Research:** a candidate to evaluate before committing to an implementation.

**Current focus.** Move from single-seed GSM8K studies to multi-seed, longer-CoT math workloads (e.g. `DAPO-Math-17k`), implement mismatch-aware RL corrections (`Calibrated Clipping` / `TRIAGE`) for residual 4-bit train–rollout `|Δlog p|`, and expose standalone offline calibration with static weight folding.

| Recipe / technique | Status | What it is intended to improve | Scope and source |
| --- | --- | --- | --- |
| **BF16 reference** | Native B200 evidence (1-seed) | Provide a matched reference for learning quality, numerical behavior, and cost. | Single-rank dense Qwen3, Megatron + vLLM. [Configurations and guide](docs/recipes/mxfp8-hadamard.md). |
| **Scoped / Full-MLP MXFP8 & NVFP4** | Native B200 evidence (1-seed) | Configure the base format for MLP down projections (`mlp-down-v1`) or all full MLPs (`mlp-v1`: `gate_up_proj + down_proj`, 78.3% linear FLOPs) in both training and rollout. | MXFP8 is the default; select NVFP4 with `recipe_options.precision="nvfp4"`. [Full-36L NVFP4 v3 study](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md) · [NVFP4 requirements](docs/ray-grpo.md#native-nvfp4-requirements). |
| **Fixed Hadamard + MXFP8 / NVFP4** | Native B200 evidence (1-seed) | Spread activation outliers across channels using a fixed randomized block rotation and a matching weight transform. | Supports MLP down projections (`hadamard-mlp-down-v1`) and full MLPs (`hadamard-mlp-v1`). [Full-36L NVFP4 comparison](docs/experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md) · [Guide](docs/recipes/mxfp8-hadamard.md) · [QuaRot](https://arxiv.org/abs/2404.00456). |
| **Dynamic SmoothQuant (Selective Policy-KL)** | Native B200 evidence (1-seed) | Resolve `BF16 → NVFP4 / MXFP8` cold-start outlier cliffs on Step 1 and guard long RL runs via `<2s` drift-triggered Policy-KL calibration while leaving non-bottleneck layers untouched (also usable for white-box offline PTQ). | Scoped MLP down projections (`smoothquant-mlp-down-v1`) and full MLPs (`smoothquant-mlp-v1`). [Selective calibration design](docs/smoothquant-selective-calibration.md) · [Run the workflow](docs/recipes/dynamic-smoothquant.md) · [Original SmoothQuant](https://arxiv.org/abs/2211.10438). |
| **Learnable rotations / Hadamard-based transforms** | Planned | Optimize the rotation rather than relying on one fixed transform. | [SpinQuant](https://arxiv.org/abs/2405.16406) learns orthogonal rotations; [HARP](https://arxiv.org/abs/2605.29843) uses structured, Hadamard-initialized transforms. Both need adaptation from post-training quantization to RL. |
| **Calibrated Clipping** | Planned | Adjust PPO clipping bounds so low-precision ratio distortion does not excessively suppress useful updates. | [UW–Madison / ByteDance Seed](https://arxiv.org/abs/2609.22870): periodic BF16 forward-only shadow passes for current and old policies to calibrate clipping bounds. |
| **TRIAGE: mismatch-aware RL correction** | Research | Reweight trajectory segments using advantage and train–rollout log-probability gaps, with bounded correction for mismatch-amplifying updates. | [TRIAGE](https://arxiv.org/abs/2610.07043) targets native NVFP4 W4A4 learners and samplers. Directly relevant to the residual `~0.064` `\|Δlog p\|` observed in 72-target NVFP4 runs. |

<details>
<summary><b>Extended research catalog (13 additional literature candidates under evaluation)</b></summary>

| Recipe / technique | Status | What it is intended to improve | Scope and source |
| --- | --- | --- | --- |
| **FourSight: trajectory filtering** | Research | Filter trajectories with too many or consecutive tokens assigned very low probability by the learner. | Data-selection component of [FourSight](https://arxiv.org/abs/2611.04887), studied in FP4 RL. |
| **FourSight: sparse BF16 compensation** | Research | Preserve high-variance activation channels through a sparse BF16 contribution while keeping bulk computation in NVFP4. | Numerical component of [FourSight](https://arxiv.org/abs/2611.04887) using SpliceGEMM; requires kernel integration. |
| **QUADS: dual-side error alignment** | Research | Combine weight-only fake quantization in the learner with residual activation compensation in rollout. | [QUADS](https://arxiv.org/abs/2607.15810) studies NVFP4 MoE RL (W4A16 learner vs. W4A4 rollout with FP4 residual). |
| **Quaff: adaptive outlier-channel scaling** | Research | Track changing outlier magnitudes while exploiting relatively stable outlier channel locations. | [Quaff](https://arxiv.org/abs/2505.14742) momentum-based scaling in quantized PEFT; full-parameter RL needs evaluation. |
| **Smooth-SwiGLU** | Research | Rescale SwiGLU computations with compensation to reduce outlier amplification before `down_proj`. | [Scaling FP8 training to trillion-token LLMs](https://arxiv.org/abs/2409.12517). |
| **Attention output gating** | Research | Let an attention head suppress its update directly, reducing pressure to create extreme activations or sinks. | [Quantizable Transformers](https://arxiv.org/abs/2306.12929) · [Gated Attention](https://arxiv.org/abs/2505.06708). |
| **Clipped softmax** | Research | Allow attention probabilities to reach zero and support no-op heads. | [Quantizable Transformers](https://arxiv.org/abs/2306.12929); changes attention semantics and kernel requirements. |
| **Sink-aware normalization: PreAffine / GatedNorm** | Research | Provide explicit rescaling mechanisms instead of relying on residual outliers to modulate normalized representations. | [A Unified View of Attention and Residual Sinks](https://arxiv.org/abs/2601.22966). |
| **HALO: forward and backward rotations** | Research | Reduce outlier-related quantization error in both forward and backward matrix multiplications. | [HALO](https://arxiv.org/abs/2501.02625); broader transform placement than MLP-only recipes. |
| **Four Over Six: adaptive NVFP4 block scaling** | Research | Select per-block scaling toward FP4 values 4 or 6 to reduce quantization error near a block's maximum. | [Four Over Six](https://arxiv.org/abs/2512.02010); requires consistent rules across learner, export, and rollout. |
| **Quartet II / MS-EDEN** | Research | Improve NVFP4 gradient estimation with an unbiased microscaling quantization routine. | [Quartet II](https://proceedings.mlr.press/v306/panferov26a.html) · [NVFP4 recipe comparison](https://arxiv.org/abs/2610.24343). |
| **Learnable NVFP4 block scales** | Research | Learn weight quantization scales, either alone or jointly with weights, rather than fixing them after calibration. | [NVIDIA Model Optimizer scale learning](https://nvidia.github.io/Model-Optimizer/announcements/20260916-scale-learning.html). |
| **COAT: optimizer and activation compression** | Research | Reduce training memory by quantizing optimizer states and saved activations, beyond low-precision GEMMs alone. | [COAT](https://arxiv.org/abs/2410.19313). |

</details>

Methods that alter the forward policy must be supported consistently by training, export, and rollout; backward-only methods remain learner-specific. Recipe Insights is shared measurement tooling across recipes rather than another quantization recipe, and each implemented recipe gains measured quality/cost comparisons and a documented compatibility scope before being recommended.

## What QoreRL is building

### 1. Reproducible methods and configurable recipes

Implement selected methods from existing and emerging research, reproduce their behavior, and expose them as individual options or tested combinations. A **precision recipe** specifies which computations use which numerical methods, together with any transformations and execution requirements (scope across Fprop/Dgrad/Wgrad/rollout, measured native-kernel evidence, hardware/engine compatibility, and quality/memory/wall-time tradeoffs). Unsupported combinations fail configuration validation rather than silently falling back.

### 2. Numerical diagnostics and guided recovery

Help users understand what happened, preserve useful training progress, and try supported adjustments without rebuilding their experiment by hand. Reports separate **measured symptoms**, **possible causes**, and **candidate actions**, while preserving clean **recovery checkpoints** (model, optimizer, scheduler, RNG/data, and active recipe transform state) separately from anomaly **incident artifacts**. Forward-policy recipe changes validate compatibility and coordinate learner and rollout state before resuming.

### 3. Continuous research toward automatic adaptation

Progress from **human-selected adjustments**, to **controlled candidate comparisons and recommendations**, and toward **automatic actions within explicitly validated conditions and budgets** — preserving triggering evidence, configuration changes, and measured outcomes at every step. No intervention is assumed harmless before measurement.

<details>
<summary><b>Using the calibration workflow & evaluation principles</b></summary>

### Using the calibration workflow

Choose the low-precision target scope (`*-mlp-down-v1` with `recipe_options.layers` or `*-mlp-v1` across all 36 full MLPs). During calibration windows, the learner evaluates active vs. candidate transforms on held-out activation rows. In manual mode (`approval: "manual"`), training saves the proposal with a recovery checkpoint and exits; resume with `--accept-candidate <ID>` to synchronize across learner and rollout workers, or `--reject-candidate <ID>` to continue unchanged. Automatic mode (`approval: "auto"`) uses the exact same evidence, gating, checkpoint, and publication path. See the [Dynamic SmoothQuant workflow guide](docs/recipes/dynamic-smoothquant.md).

### Evaluation principles

- **Measure more than tensor error**: include operator outputs, gradient behavior, train–rollout `|Δlog p|`, and end-to-end RL learning quality.
- **Separate evidence from hypotheses**: smaller outliers or lower Euclidean logits L2 do not automatically imply lower softmax Policy-KL or better RL reward.
- **Use real execution paths & count the full cost**: measure native kernels (`MXFP8` / `NVFP4`), observation, candidate evaluation, transform overhead, weight refit/sync, memory, and total wall-clock time.
- **Keep a baseline and a fallback**: selection and acceptance splits remain strictly separated, and recovery itself is tested.

</details>

## Development

- **Quick validation**: `uv sync`, `uv run ruff check qorerl tests`, and `uv run pytest -q`.
- **Guides & design**: [B200 experiment runbook](docs/b200-experiments.md) · [Developer guide](docs/ray-grpo.md) · [Design principles](design.md) · [Implementation TODOs](todo.md).
- **Bilingual docs**: Project overview, design, and core guides provide paired English and Simplified Chinese editions linked at the top of each page.
- **Community**: Design discussions and experiment proposals are welcome through [GitHub Issues](https://github.com/wengeezhang/QoreRL/issues).
