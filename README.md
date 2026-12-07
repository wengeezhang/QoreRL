# QoreRL

**English** · [简体中文](README.zh-CN.md)

<img src="docs/assets/branding/qorerl-lockup.png" alt="QoreRL — Low precision, more control." width="640">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qorerl-overview-dark.svg">
  <img src="docs/assets/qorerl-overview-light.svg" alt="QoreRL project vision: turn quantization and error-mitigation research into tested, composable recipes; observe, pause, adjust, and resume training; explore automatic precision adaptation as a long-term goal." width="1440">
</picture>

QoreRL is an early-stage, quantization-native reinforcement learning framework being built to make low-precision methods easier to reproduce, compare, and use in training.

The first milestone focuses on configurable precision recipes, numerical diagnostics, and a guided recovery workflow: observe a run, preserve recoverable state when problems arise, present evidence and supported options, and let the user adjust the configuration before resuming. Automatic precision adaptation remains an ongoing research goal, not a prerequisite for a useful first release.

> **Current implementation.** Synchronous GRPO on Ray supports scoped low-precision execution (`MXFP8` by default, native `NVFP4` selectable) on either MLP down projections (`*-mlp-down-v1`) or full Transformer MLPs (`*-mlp-v1`: `gate_up_proj + down_proj`), fixed Hadamard, and selective Policy-KL dynamic SmoothQuant (with Frozen-Input drift probing, anti-overfitting group consistency, phantom-spike-aware `min(bf16, live)` ranking, two-stage candidate refinement, and drift-triggered refresh). Users can pause with measured evidence and resume after review, or run auto-approved calibration. Single-seed native B200 evidence is archived below; multi-seed and long-CoT validation remain ongoing.

The [first recipe guide](docs/recipes/mxfp8-hadamard.md) includes matched BF16 / MXFP8 / MXFP8 + Hadamard configurations, execution scope, known costs, and the GPU validation procedure. These are experimental implementations, not yet validated recommendations.

Recipe Insights makes each recipe's costs and numerical effects visible, layer by layer. Opt-in probes compare BF16, MXFP8, and MXFP8 + Hadamard on the same sampled learner inputs and weights. View the accumulating evidence locally, inspect individual layers, and export a report or chart for sharing. [Usage and measurement scope](docs/recipe-insights.md).

<img src="docs/assets/calibration-evidence-b200-nvfp4.png" alt="Real native B200 Calibration Evidence report from the Qwen3-8B full-36L MLP NVFP4 run (Step 1): -62.7% held-out full-model policy KL reduction from only_L2_down:power_of_two@a0.5, outlier chart, and per-layer Top-8 breakdown with Show All toggle." width="1440">

*Measured native B200 calibration evidence (`Qwen3-8B` full-36L MLP `NVFP4`, Step 1: `only_L2_down:power_of_two@a0.5`, `-62.7%` held-out policy KL) — open the interactive [standalone HTML report](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html).*

**Measured GPU evidence:**
- **Latest milestone (2026-12-05 v2 — Full-36L MLP `NVFP4`, 78.3% linear FLOPs):** [Native B200 `Qwen3-8B` Full-36L MLP NVFP4 Study](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) ([简体中文报告](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.zh-CN.md) · [`03-nvfp4-selective-sq` report.html](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html)) expands native TE `2.18.0` `NVFP4` to all 36 layers of `gate_up_proj + down_proj` (72 targets, **`78.3%`** of Transformer linear FLOPs) on 1× B200 (`seed=42`, 60 steps, `gpu_memory_utilization=0.13`) and pairs it with anti-overfitting selective SmoothQuant (`max_rows=1024`, `include_all_fitted=False`, `min_select_group_improve_fraction=0.6`). Mean `|Δlog p|` jumped `3.4×–3.8×` vs. v1 (`0.0639 / 0.0704`) and Step 1 uncalibrated KL jumped `16×` (`0.0830`), stalling `direct_nvfp4` at `72.5%` through Step 40 (`86.0%` final, `172/200`; `74.4%` last-20 train reward; `1.123%` clip; `42.6m`). `nvfp4_selective_sq` caught `only_L2_down:power_of_two@a0.5` at Step 1 (`-62.7%` held-out KL), blocked all 5 later noisy windows (`0` false positives), broke out to **`87.0%` (`174/200`, `+14.5 pp`) at Step 40** and **`88.5%` (`177/200`, `+2.5 pp`) final** (`85.3%` last-20 train reward, `+10.9 pp`; `0.927%` clip; `56.4m`), and held Frozen-Input KL **`-26.7%` / `-22.5%` below `S=1`** at Steps 47 & 59. Logs also exposed a `2951×` BF16 vs. `17.9×` live-NVFP4 SwiGLU phantom spike in `L16.down_proj`, leading to `min(bf16, live)` ranking and 4 fast-calibration speedups (unit-tested; GPU timing & multi-seed / long-CoT validation next; 1-seed study with `+2.5 pp` Step 0 variance).
- **Scoped `NVFP4` diagnostic study (2026-12-05 v1 — 12L `down_proj`, 8.7% linear FLOPs):** [Native B200 `Qwen3-8B` NVFP4 v1 Study](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.md) ([简体中文报告](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.zh-CN.md) · [`03-nvfp4-selective-sq` report.html](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/report-nvfp4-selective-sq.html)) compared 12-layer `down_proj` `NVFP4` (`direct_nvfp4` `92.0%` / `184/200` in `35.5m` vs. `nvfp4_selective_sq` `89.0%` / `178/200` in `37.0m`, 1 seed). The 64-row Frozen-Input KL probe pinpointed both causes: `12L down_proj` covered only `8.7%` of linear FLOPs (`91.3%` BF16 residual buffer), and 64-token `select` splits allowed unscreened `all_fitted` to hijack Step 41 (`-85.3%` select / `+52.3%` held-out) while stale `L3+L9` factors drifted to `2.24×` worse Frozen-Input KL than `S=1` — directly motivating the v2 fixes above.
- **Policy-KL gate `MXFP8` re-test (2026-12-04):** [Native B200 `Qwen3-8B` Policy-KL Gate Re-Test](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md) ([简体中文报告](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.zh-CN.md) · [Updated Policy-KL selective calibration design](docs/smoothquant-selective-calibration.md) · [`04-selective-sq` KL report.html](docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html)) switches `select` ranking and `heldout` gating to `logits_metric="kl"` on a matched 1× B200 pod (`seed=42`, 60 batches): `2/4` low-KL windows were rejected (`+70.44%`, `+67.10%` heldout KL) and `2/4` windows reduced held-out policy KL by **`-32.37%`** (`only_L3:power_of_two`) and **`-52.02%`** (5-layer `positive_subset:continuous`) even as Euclidean L2 rose `+3.74%` and `+31.78%`. Same-pod greedy `Test-200` reached **`92.5%` (`185/200`, `47.6m`)** vs. **`91.0%` (`182/200`, `45.5m`)** for `direct_mxfp8` (1-seed directional evidence).
- **Prior 4-arm L2-gate study (2026-12-03):** [Native B200 4-Arm `Qwen3-8B` 60-Step GSM8K Benchmark](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md) ([简体中文完整深度报告](docs/b200-qwen3-8b-4arms-report.zh-CN.md) · [Selective calibration design](docs/smoothquant-selective-calibration.md) · [`04-selective-sq` report.html](docs/experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html)) compares `bf16` (`183/200`), `direct_mxfp8` (`182/200`), `local_sq` (`180/200`), and `selective_sq` (`181/200`) on disjoint GSM8K `Test-200` over 60 batches (`seed=42`) on 1× B200 (`171.5 – 174.8 GiB` peak): selective search reduced held-out 36-layer logits L2 by `-16.71%` at Step 10 (`6.19s`/window mean evaluation) and rejected 2 later non-generalizing candidates, while showing no observed accuracy gain over direct MXFP8 in this single-seed run and revealing opposite movement between vocabulary logits L2 (`-16.71%`) and policy KL (`+95.2%`).
- **Mechanism validation (2026-12-02):** [Native B200 Selective SmoothQuant Calibration vs. True Local](docs/experiments/2026-12-02-b200-selective-calibration/README.md) ([简体中文深度分析与问答](docs/b200-selective-calibration-report.zh-CN.md) · [Selective calibration design](docs/smoothquant-selective-calibration.md) · standalone [report.html](docs/experiments/2026-12-02-b200-selective-calibration/report.html)) achieves **`-4.96%`** (Step 5) and **`-12.94%`** (Step 9) held-out full-model logits error reductions under identical B200 conditions and completes QoreRL's manual approval, vLLM publication, and resumed sampling loop; cross-engine tail log-prob bounds remain open.
- **Initial baseline (2026-11-29):** [Initial B200 SmoothQuant calibration](docs/experiments/2026-11-29-b200-calibration/README.md) records the three pre-fix candidate evaluations that regressed logits error and were rejected.

[What the experiments taught QoreRL](docs/experiment-lessons.md) connects measured results to recipe design and the next validation priorities.

## Recipe catalog and roadmap

This catalog tracks quantization methods, error-mitigation techniques, and RL corrections available or planned for QoreRL recipes, along with research candidates. Status refers to **QoreRL integration**, not the maturity of the original paper. Last reviewed: **2026-12-07**.

- **Code ready · GPU unvalidated:** implementation and local tests are complete; native GPU execution, learning quality, and performance have not been validated.
- **Native B200 evidence (1-seed):** native execution and directional comparisons are archived on 1× B200; multi-seed and long-CoT acceptance remain open.
- **GPU validated:** native execution and multi-seed quality/cost results have been verified for a documented workload.
- **Planned:** selected for implementation, but not available yet.
- **Research:** a candidate to evaluate before committing to an implementation.

**Current focus.** Move from single-seed GSM8K studies to harder, longer-CoT math workloads (e.g. `DAPO-Math-17k`) and validate end-to-end speed + accuracy across `BF16`, `Direct NVFP4`, `NVFP4 Hadamard`, and fast `NVFP4 Selective SmoothQuant`.

| Recipe / technique | Status | What it is intended to improve | Scope and source |
| --- | --- | --- | --- |
| **BF16 reference** | Native B200 evidence (1-seed) | Provide a matched reference for learning quality, numerical behavior, and cost. | Single-rank dense Qwen3, Megatron + vLLM. [Configurations and guide](docs/recipes/mxfp8-hadamard.md). |
| **Scoped MXFP8 / NVFP4** | Native B200 evidence (1-seed) | Configure the base format for MLP down projections (`mlp-down-v1`) or all full MLPs (`mlp-v1`: `gate_up_proj + down_proj`, 78.3% linear FLOPs) in both training and rollout. | MXFP8 is the default; select NVFP4 with `recipe_options.precision="nvfp4"`. [Full-36L NVFP4 study](docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) · [NVFP4 requirements](docs/ray-grpo.md#native-nvfp4-requirements). |
| **Fixed Hadamard + MXFP8 / NVFP4** | Code ready · GPU unvalidated | Spread activation outliers across channels using a fixed randomized block rotation and a matching weight transform. | Supports MLP down projections (`hadamard-mlp-down-v1`) and full MLPs (`hadamard-mlp-v1`). [Guide](docs/recipes/mxfp8-hadamard.md) · [QuaRot](https://arxiv.org/abs/2404.00456). |
| **Learnable rotations / Hadamard-based transforms** | Planned | Optimize the rotation rather than relying on one fixed transform. | [SpinQuant](https://arxiv.org/abs/2405.16406) learns orthogonal rotations; [HARP](https://arxiv.org/abs/2605.29843) uses structured, Hadamard-initialized transforms. Both need adaptation from post-training quantization to RL; a standard Hadamard matrix itself is fixed. |
| **Dynamic SmoothQuant (Selective Policy-KL)** | Native B200 evidence (1-seed) | Add or refresh per-channel smoothing factors within the user’s fixed low-precision layer set using full-model Policy-KL gating, per-group consistency, `min(bf16, live)` phantom-spike filtering, two-stage refinement, and drift-triggered refresh. | Scoped MLP down projections (`smoothquant-mlp-down-v1`) and full MLPs (`smoothquant-mlp-v1`). [Selective calibration design](docs/smoothquant-selective-calibration.md) · [Run the workflow](docs/recipes/dynamic-smoothquant.md) · [Original SmoothQuant](https://arxiv.org/abs/2211.10438). |
| **Calibrated Clipping** | Planned | Adjust PPO clipping bounds so FP8 ratio distortion does not excessively suppress useful updates. | [UW–Madison / ByteDance Seed](https://arxiv.org/abs/2609.22870): two BF16 forward-only shadow passes, for current and old policies, every 20 steps in the paper. This calibrates clipping, not gradients or a BF16 optimizer step. |
| **TRIAGE: mismatch-aware RL correction** | Research | Reweight trajectory segments using advantage and train–rollout log-probability gaps, with bounded correction for mismatch-amplifying updates. | [TRIAGE](https://arxiv.org/abs/2610.07043) targets native NVFP4 W4A4 learners and samplers. Requires behavior log-probabilities and loss integration; does not certify the true gradient direction. |
| **FourSight: trajectory filtering** | Research | Filter trajectories with too many or consecutive tokens assigned very low probability by the learner. | The data-selection component of [FourSight](https://arxiv.org/abs/2611.04887), studied in FP4 RL. Evaluate retained data, sampling cost, and learning quality together. |
| **FourSight: sparse BF16 compensation** | Research | Preserve high-variance activation channels through a sparse BF16 contribution while keeping the bulk computation in NVFP4. | The numerical component of [FourSight](https://arxiv.org/abs/2611.04887), using SpliceGEMM. A separate candidate from trajectory filtering; requires kernel integration. |
| **QUADS: dual-side error alignment** | Research | Combine weight-only fake quantization in the learner with residual activation compensation in rollout. | [QUADS](https://arxiv.org/abs/2607.15810) studies NVFP4 MoE RL: W4A16 learner versus W4A4 rollout with an additional FP4 residual term. Requires MoE support; not native W4A4 training. |
| **Quaff: adaptive outlier-channel scaling** | Research | Track changing outlier magnitudes while exploiting relatively stable outlier channel locations. | [Quaff](https://arxiv.org/abs/2505.14742) studies quantized parameter-efficient fine-tuning. Its momentum-based scaling is relevant to dynamic scaling; full-parameter RL needs separate evaluation. |
| **Smooth-SwiGLU** | Research | Rescale SwiGLU computations with compensation to reduce outlier amplification before the MLP down projection. | [Scaling FP8 training to trillion-token LLMs](https://arxiv.org/abs/2409.12517) studies long pretraining runs. Its value under MXFP8 block scaling and RL must be measured separately. |
| **Attention output gating** | Research | Let an attention head suppress its update directly, reducing pressure to create extreme activations or attention sinks. | [Quantizable Transformers](https://arxiv.org/abs/2306.12929) · [Gated Attention](https://arxiv.org/abs/2505.06708). Adds a learned gate; existing checkpoints need architectural adaptation and training. |
| **Clipped softmax** | Research | Allow attention probabilities to reach zero and support no-op heads. | A separate intervention in [Quantizable Transformers](https://arxiv.org/abs/2306.12929). Changes attention semantics and kernel requirements; not PPO clipping. |
| **Sink-aware normalization: PreAffine / GatedNorm** | Research | Provide explicit rescaling mechanisms instead of relying on residual outliers to modulate normalized representations. | [A Unified View of Attention and Residual Sinks](https://arxiv.org/abs/2601.22966). Requires normalization/architecture changes; the paper does not advocate indiscriminately deleting sinks. |
| **HALO: forward and backward rotations** | Research | Reduce outlier-related quantization error in both forward and backward matrix multiplications. | [HALO](https://arxiv.org/abs/2501.02625) demonstrates low-precision fine-tuning with broader transform placement than our current MLP-down recipe. Needs Megatron/RL adaptation. |
| **Four Over Six: adaptive NVFP4 block scaling** | Research | Select per-block scaling toward FP4 values 4 or 6 to reduce quantization error near a block's maximum. | [Four Over Six](https://arxiv.org/abs/2512.02010) has pretraining/inference evidence. A quantizer option requiring consistent scale rules across training, export, and rollout. |
| **Quartet II / MS-EDEN** | Research | Improve NVFP4 gradient estimation with an unbiased microscaling quantization routine, as an alternative to stochastic rounding. | [Quartet II](https://proceedings.mlr.press/v306/panferov26a.html) provides pretraining evidence and Blackwell kernels; see also the [NVFP4 recipe comparison](https://arxiv.org/abs/2610.24343). Quantizer unbiasedness does not guarantee unbiased RL gradients or convergence. |
| **Learnable NVFP4 block scales** | Research | Learn weight quantization scales, either alone or jointly with weights, rather than fixing them after calibration. | [NVIDIA Model Optimizer scale learning](https://nvidia.github.io/Model-Optimizer/announcements/20260916-scale-learning.html) supports per-block weight scales in QAT/QAD. RL optimization and export/refit support need validation. |
| **COAT: optimizer and activation compression** | Research | Reduce training memory by quantizing optimizer states and saved activations, beyond low-precision GEMMs alone. | [COAT](https://arxiv.org/abs/2410.19313) has pretraining/fine-tuning evidence. Needs Megatron optimizer, activation-storage, and checkpoint/recovery integration. |

Methods that alter the forward policy must be supported consistently by training, export, and rollout. Backward-only methods remain learner-specific. Architecture changes, deployment-oriented quantization, and native low-precision training have different integration requirements; appearing in this table does not make them interchangeable or guarantee that combining them will help.

Recipe Insights is shared measurement tooling, not another quantization recipe. Its current periodic BF16 operator probes do **not** implement Calibrated Clipping or automatic repair. Each implemented recipe will gain measured quality/cost comparisons and a documented compatibility scope before being recommended.

## What QoreRL is building

### 1. Reproducible methods and configurable recipes

Implement selected methods from existing and emerging research, reproduce their behavior, and expose them as individual options or tested combinations. A **precision recipe** specifies which computations use which numerical methods, together with any transformations and execution requirements.

Each method or recipe should document:

- **Scope:** forward propagation (Fprop), activation gradients (Dgrad), weight gradients (Wgrad), weight export, rollout, or an associated RL correction.
- **Evidence:** source paper or implementation, reproducible configuration, tested models and workloads, and whether results use emulation or native kernels.
- **Compatibility:** supported hardware and engine versions, tested combinations, and unsupported or conflicting settings.
- **Tradeoffs:** training quality, numerical behavior, memory use, and end-to-end execution cost.

Experimental options must remain distinguishable from recipes validated for a stated workload. Two individually successful methods are not automatically a validated combination. Unsupported combinations should fail configuration validation rather than silently fall back to different behavior.

### 2. Numerical diagnostics and guided recovery

Help users understand what happened, preserve useful training progress, and try supported adjustments without rebuilding their experiment by hand.

Observations may include non-finite values, quantization statistics, gradient behavior, train-rollout probability mismatch, and training-quality trends. Reports should separate **measured symptoms**, **possible causes**, and **candidate actions**. An outlier or a negative gradient cosine alone does not establish a failure or prove that a particular intervention will help.

Pause rules should be explicit and configurable. Clear invalid states can block an optimizer update; weaker signals can produce warnings or request additional observations. When a pause is required, retain diagnostic artifacts and stop at a safe boundary.

The recovery workflow will distinguish:

- **Recovery checkpoints:** complete training state from a boundary that passed the configured checks, including model and optimizer state, scheduler and progress state, RNG/data state, and the active precision recipe and its state.
- **Incident artifacts:** observations and, where useful, tensor or state snapshots from the anomaly. An incident snapshot does not replace the previous recovery checkpoint.

For the first milestone, recovery means editing the configuration and restarting from a compatible checkpoint. The framework should validate the change, rebuild required engine state, and record the new recipe version. Forward-policy changes require coordinated training and rollout configuration; the initial recovery path will discard pending rollout data and collect fresh trajectories. Backward-only choices remain training-specific.

### 3. Continuous research toward automatic adaptation

Continue studying sensitivity analysis, selective higher precision, channel scaling, rotations, and other numerical interventions alongside the practical training workflow.

Automation will progress from **human-selected adjustments**, to **controlled candidate comparisons and recommendations**, and eventually to **automatic actions within explicitly validated conditions and budgets**. Each adjustment should preserve its triggering evidence, configuration change, and measured outcome so that manual experiments can inform future automation.

No intervention is assumed harmless. The ability to reproduce and evaluate a method is useful even before an automatic selection rule has been established.

## Why QoreRL?

Lower precision can reduce memory use and computation cost, but the benefits depend on where quantization is applied and how errors propagate through training. A large activation outlier does not necessarily imply a sensitive layer, and reducing tensor error does not automatically improve training quality.

Developers need answers to practical questions:

- Can I reproduce a published low-precision method on my training stack?
- Which methods can I combine, and what evidence supports that combination?
- When a run behaves abnormally, what is known and what can I change?
- Can I preserve progress, adjust the recipe, and resume reliably?
- Does the new configuration improve quality or cost once monitoring and recovery overhead are included?

QoreRL aims to make this process reproducible and manageable while building evidence for increasingly automated decisions.

## Using the calibration workflow

Choose the low-precision layers first. For example, set `recipe_options.layers` to `[7, 15, 20, 25]` and `smoothquant_layers` to `[7, 15, 20]`. All four down projections run MXFP8 from the first batch. With `allow_layer_expansion: true`, layer 25 can later acquire SmoothQuant if it passes calibration. Layers outside the list keep their BF16 execution. You can also calibrate known layers directly or import fitted smoothing factors before the first rollout.

For a periodic change, the trainer records the active and candidate errors on held-out activation rows. In manual mode it saves the proposal with a recovery checkpoint and exits. Accept it to synchronize the selected smoothing factors across the learner and rollout replicas, or reject it to continue with the existing factors. Automatic approval uses the same evidence, checkpoint, and publication path. [CPU walkthrough and native configuration](docs/recipes/dynamic-smoothquant.md).

Matching training and rollout configuration does not guarantee matching numerics. Recipes must be checked using actual engine execution, including relevant batching and prefill/decode behavior. Trajectories must retain the weight and recipe versions that produced them.

Changing a recipe affects future execution; it does not undo previous optimizer updates. Restoring an earlier checkpoint is a separate recovery action. A restart under a different recipe is a new continuation of the experiment, not a promise of identical training behavior.

## Evaluation principles

- **Measure more than tensor error.** Include operator outputs, gradient behavior, and end-to-end training quality.
- **Separate evidence from hypotheses.** A warning is not a root-cause diagnosis, and a closer BF16 gradient is not proof of better learning.
- **Check train-rollout mismatch directly.** Compare log probabilities on matched inputs and model snapshots, with numerical finiteness checks and attention to tail errors.
- **Validate combined changes.** Individually acceptable repairs can interact when enabled together.
- **Use real execution paths.** Simulated quantization is useful for screening; final validation must cover the intended kernels and precision semantics.
- **Count the full cost.** Include observation, candidate evaluation, transformations, synchronization, checkpoint/recovery overhead, memory, and wall-clock time to a stated quality target.
- **Test recovery itself.** Verify that a supported configuration change resumes from a compatible checkpoint with the intended numerical behavior.
- **Keep a baseline and a fallback.** No transformation is assumed beneficial merely because it produces smaller outliers.

Multiple observation batches improve coverage but do not guarantee an unbiased view of future workloads. Candidate selection and acceptance evaluation should use separate observations. Paired numerical comparisons use the same model snapshot and token sequences to distinguish execution differences from policy changes.

## Initial scope and roadmap

The first native stack is **Megatron Core / Transformer Engine + vLLM**, targeting single-rank dense Qwen3. The default native recipe runs direct MXFP8 on selected MLP down projections. Set `recipe_id` to `bf16-baseline-v1` for a BF16 control. For native NVFP4, set `recipe_options.precision` to `nvfp4` with `mlp-down-v1` / `hadamard-mlp-down-v1` / `smoothquant-mlp-down-v1` (scoped `down_proj`) or `mlp-v1` / `hadamard-mlp-v1` / `smoothquant-mlp-v1` (all 36L full MLP: `gate_up_proj + down_proj`, `78.3%` linear FLOPs). Both MXFP8 and NVFP4 now have single-seed native B200 execution evidence on `Qwen3-8B` GSM8K; multi-seed, full-36L `Hadamard`, and longer-CoT math (`DAPO-Math-17k`) validation remain next. Native MoE, model-parallel training, **SGLang**, and broader model coverage remain later work.

QoreRL will reuse existing training and inference infrastructure. Its initial engineering focus is precision configuration, evidence collection, and recovery across those engines rather than rebuilding their execution or distributed scheduling systems.

### First milestone: usable, observable, recoverable training

The [B200 experiment runbook](docs/b200-experiments.md) provides pinned learner/rollout environments and a gated Qwen3-1.7B sequence: BF16 → direct MXFP8 → dynamic SmoothQuant. Native execution has been observed; numerical acceptance and benefit validation remain open.

- [x] Implement a Ray GRPO loop with versioned trajectories and acknowledged weight publication.
- [x] Implement Megatron/vLLM adapters and explicit CPU integration engines.
- [x] Verify grouping, loss normalization, optimizer updates, and same-configuration checkpoint/resume locally.
- [ ] Validate the native BF16 scenario on GPUs, including train-rollout log probabilities and refits.
- [ ] Establish one native MXFP8 training/rollout baseline and measure quality and cost.
- [x] Implement experimental MXFP8 MLP down-projection recipes, with optional fixed Hadamard and matching configurations.
- [x] Record recipe identities and transform state; reject incompatible refits and checkpoint restores.
- [x] Implement opt-in paired layer probes, a live local comparison viewer, and standalone report/chart export; GPU measurements pending.
- [ ] Package selected research methods as documented options and tested recipes.
- [ ] Complete native paired train-rollout checks, including tail errors and post-refit behavior.
- [ ] Add numerical diagnostics, configurable warning/pause rules, and incident reports.
- [x] Resume after accepting or rejecting a scoped SmoothQuant proposal.
- [ ] Extend compatible changes and recovery to additional recipes.
- [ ] Publish reproducible comparisons and recovery examples, including unsuccessful adjustments.

### Ongoing research and later automation

- [ ] Validate the Wgrad activation intervention on native kernels, including its memory and execution costs.
- [ ] Study selective scaling, rotations, precision changes, and their combinations.
- [ ] Evaluate sensitivity probes and candidate comparisons on representative RL workloads.
- [ ] Recommend adjustments from measured evidence, with user approval before activation.
- [ ] Automate bounded, validated adjustments with post-change monitoring and recovery.

Research continues alongside the first milestone. A general automatic-repair solution is not a release requirement.

## Development

Development has two parallel tracks: building the practical recipe/diagnostic/recovery workflow, and continuing controlled numerical experiments. Use `uv run ruff check qorerl tests` and `uv run pytest -q` for validation.

Documentation defaults to English. The project overview, design, and core guides also have Simplified Chinese editions linked at the top of each page.

See the [design principles](design.md), [implementation TODOs](todo.md), and [developer guide](docs/ray-grpo.md).

Design discussions and experiment proposals are welcome through [GitHub Issues](https://github.com/wengeezhang/QoreRL/issues).
