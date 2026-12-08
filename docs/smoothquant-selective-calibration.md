# SmoothQuant Dynamic Calibration Before and After: From All-or-Nothing Bundling to Selective Full-Model Search

**English** · [简体中文](smoothquant-selective-calibration.zh-CN.md)

First drafted on 2026-12-02; updated through 2026-12-07 with native B200 Policy-KL `MXFP8` and full-36L MLP `NVFP4` v1/v2 evidence, Frozen-Input drift probing, SwiGLU phantom-spike filtering (`min(bf16, live)`), and 4 fast-calibration speedups. This document explains the bottlenecks exposed by QoreRL's initial native B200 SmoothQuant calibration run, defines the underlying concepts (`row` vs. `sample`, `X_live` vs. `X_bf16`, mantissa-exact $2^k$ scaling), maps the upgraded selective full-model **Policy-KL** workflow (`logits_metric="kl"`) to code, and states the exact methodological boundaries and `MXFP8` vs. `NVFP4` design implications.

---

## 1. Background and Motivation: Why Did the Original Design Reject Every B200 Proposal?

In the [2026-11-29 native B200 calibration run](experiments/2026-11-29-b200-calibration/README.md) (`Qwen/Qwen3-1.7B`, native MXFP8 on `mlp.down_proj` layers `[7, 15, 20, 25]`, initial identity SmoothQuant on `[7, 15, 20]`, `allow_layer_expansion = true`), the learner executed 10 training batches across a checkpoint resume, 7 actual optimizer updates, and 3 full-model calibration windows (Steps 5, 7, and 9). **All three candidate bundles increased full-model logits error and were rejected (`0` applied updates).**

Aligning the three post-hoc factor-diagnosis artifacts ([step-000005/result.json](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000005/result.json), [step-000007/result.json](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000007/result.json), [step-000009/result.json](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000009/result.json)) puts three distinct error measurements side by side (all Relative L2 against their respective BF16 references; lower is better, negative percentages indicate error reduction, `alpha = 0.5`):

| Window (optimizer updates) | Layer (action · outlier) | ① Local MXFP8 projection L2 (`local`) | ② Single-layer full-model logits L2 (`only_L*`) | ③ 4-layer joint full-model logits L2 (`joint`) |
| --- | --- | ---: | ---: | ---: |
| **Step 5** (2 updates) | **L7** (refresh · `46.71`) | `0.037043 → 0.036955` (`-0.24%`) | `0.018939 → 0.018370` (**`-3.01%`**) | `0.018939 → 0.019097` (`+0.84%`) |
| **Step 5** (2 updates) | **L15** (refresh · `11.64`) | `0.037023 → 0.036802` (`-0.60%`) | `0.018939 → 0.019091` (`+0.80%`) | same (`+0.84%`) |
| **Step 5** (2 updates) | **L20** (refresh · `33.65`) | `0.035148 → 0.035308` (`+0.46%`) | `0.018939 → 0.019007` (`+0.36%`) | same (`+0.84%`) |
| **Step 5** (2 updates) | **L25** (activate · `36.28`) | `0.030966 → 0.031297` (`+1.07%`) | `0.018939 → 0.019329` (`+2.06%`) | same (`+0.84%`) |
| **Step 7** (4 updates) | **L7** (refresh · `50.49`) | `0.035986 → 0.035981` (`-0.01%`) | `0.021743 → 0.021891` (`+0.68%`) | `0.021743 → 0.022866` (`+5.16%`) |
| **Step 7** (4 updates) | **L15** (refresh · `12.92`) | `0.036823 → 0.036717` (`-0.29%`) | `0.021743 → 0.022384` (`+2.95%`) | same (`+5.16%`) |
| **Step 7** (4 updates) | **L20** (refresh · `27.48`) | `0.034996 → 0.034867` (`-0.37%`) | `0.021743 → 0.021471` (**`-1.25%`**) | same (`+5.16%`) |
| **Step 7** (4 updates) | **L25** (activate · `29.66`) | `0.030983 → 0.031282` (**`+0.96%`**) | `0.021743 → 0.020364` (**`-6.34%`**) | same (`+5.16%`) |
| **Step 9** (6 updates) | **L7** (refresh · `51.53`) | `0.036252 → 0.037045` (`+2.19%`) | `0.023027 → 0.030681` (`+33.24%`) | `0.023027 → 0.029847` (`+29.62%`) |
| **Step 9** (6 updates) | **L15** (refresh · `11.98`) | `0.036560 → 0.036430` (`-0.36%`) | `0.023027 → 0.026232` (`+13.92%`) | same (`+29.62%`) |
| **Step 9** (6 updates) | **L20** (refresh · `35.98`) | `0.034605 → 0.035467` (`+2.49%`) | `0.023027 → 0.024526` (`+6.51%`) | same (`+29.62%`) |
| **Step 9** (6 updates) | **L25** (activate · `44.65`) | `0.030714 → 0.030714` (`-0.00%`) | `0.023027 → 0.024126` (`+4.77%`) | same (`+29.62%`) |

This breakdown exposed four structural limitations in the initial calibration and observability pipeline:

1. **Single-layer local error (column ①) and full-model logits error (column ②) frequently move in opposite directions**:
   - At Step 7, **L25** worsened local projection L2 by `+0.96%`, yet applying `S_25` alone reduced final vocabulary logits L2 by **`-6.34%`**. Conversely, L15 improved locally by `-0.29%` while worsening full-model logits L2 by `+2.95%`. Local projection L2 cannot see how downstream residual blocks amplify or cancel directional perturbations across channels.
2. **All-or-nothing bundling in the initial `model_logits` mode buried valid single-layer candidates**:
   - Column ② contained three single-layer candidates exceeding the `1%` improvement threshold (Step 5 `only_L7` `-3.01%`, Step 7 `only_L20` `-1.25%`, Step 7 `only_L25` `-6.34%`), yet forcing every discovered layer into one 4-layer bundle (column ③) caused regressing layers to drag down the entire proposal.
3. **Arbitrary real-valued smoothing factors incur a measurable BF16 mantissa rounding tax**:
   - Non-$2^k$ factors introduce roughly `0.3%` pure BF16 rescaling drift per layer; stacking four layers shifted full-model BF16 logits by `1.36% – 1.64%` even before MXFP8 quantization.
4. **Fragmented `qorerl inspect` views and hidden sampling bias**:
   - Under `model_logits`, per-layer error columns were `null` (`—`), hiding disagreements between `local` and `model_logits` and obscuring the fact that `max_rows = 128` was exhausted inside the very first prompt of the batch.

---

## 2. Core Underlying Concepts

### 2.1 "1 Row" vs. "1 Sample"

In QoreRL's calibration code, **1 row is a single token position's activation vector `[1, hidden_dim]`, not a complete prompt–response trajectory (sample)**.

`max_rows = 128` bounds **total captured token positions across the entire calibration window**, not 128 tokens per trajectory. At B200 Step 9, the batch contained 4 prompts × 4 rollouts = 16 trajectories, and the first prompt alone had 126 tokens:

```text
[Original prefix scan: Trajectory 0 (Prompt 0 · Rollout 0)] 300+ total tokens:
┌───────────────────────────┬─────────────────────────────┬────────────────────┐
│ tokens 0..63 (64 rows)    │ tokens 64..127 (64 rows)    │ tokens 128+ ...    │
│   first half of Prompt 0  │ 62 prompt + 2 response rows │   discarded        │
└─────────────┬─────────────┴──────────────┬──────────────┴────────────────────┘
              ▼                            ▼
     first 64 rows → fit          next 64 rows → heldout

[Trajectories 1..15 (including all rollouts of Prompts 1, 2, and 3)]:
  ──► 0 rows sampled because the 128-row budget was already exhausted in Trajectory 0.
```

### 2.2 Three Core Tensors: `X_live`, `X_bf16`, and `Z_bf16`

With MXFP8 scoped to `mlp.down_proj` in layers `[7, 15, 20, 25]`, QoreRL distinguishes per-projection hidden inputs (`[rows, hidden_size]`) from final vocabulary logits **`Z` (`[rows, vocab_size]`)**:

- **`X_live` (layer input under the active low-precision recipe)**: Captured right before a target `down_proj`'s own SmoothQuant transform while upstream layers `[7, 15, 20, 25]` **keep executing active MXFP8**. For example, `X_live` at L25 already reflects upstream quantization shifts from L7, L15, and L20. `evaluation_scope: "local"` captures `X_live`.
- **`X_bf16` (layer input under temporary full-model BF16 replay)**: Captured at each target `down_proj` entrance while all scoped low-precision projections **temporarily bypass quantization and execute native BF16**, excluding upstream quantization drift.
- **`Z_bf16` (full-model BF16 reference logits)**: Final `lm_head` vocabulary logits produced by that temporary all-BF16 forward pass on the current model weights, used as the reference when scoring the active recipe and candidate recipes on identical token positions.

*(Note: Evaluating a singleton candidate such as `only_L25` does **not** revert L7, L15, or L20 to BF16; those layers keep their currently active MXFP8 state while only L25 receives the newly fitted `S_25` during full-model replay against `Z_bf16`.)*

### 2.3 Why Integer Powers of Two ($S = 2^k$) Eliminate BF16 Mantissa Rounding Error

Under IEEE-754, a normalized binary floating-point value consists of a sign bit $S_{\text{sign}}$, an $e$-bit unsigned exponent field $E$, and an $m$-bit significand integer $M$ (for BF16: $e = 8, \text{bias} = 127, m = 7$):

$$v = (-1)^{S_{\text{sign}}} \times 2^{E - \text{bias}} \times \left(1 + \frac{M}{2^m}\right) = (-1)^{S_{\text{sign}}} \times (1.\underbrace{b_1 b_2 \dots b_m}_{m\text{ binary fraction bits}})_2 \times 2^{E - \text{bias}}$$

In [qorerl/recipes/state.py](../qorerl/recipes/state.py), SmoothQuant applies channel-wise rescaling in FP32 and casts back to BF16 before MXFP8 quantization:

```python
x_smooth = (x / S).to(torch.bfloat16)
w_smooth = (w * S).to(torch.bfloat16)
```

- **When $S$ is an arbitrary real number (e.g., `3.0` or `3.1803`)**: Division and multiplication produce significands wider than 7 fraction bits (for instance, `1.0 / 3.0` is the repeating binary fraction `(1.010101...)_2 × 2^{-2}`), forcing round-to-nearest-even truncation on cast back to BF16 so that $(x/S)_{\text{bf16}} \cdot (w \cdot S)_{\text{bf16}} \neq x \cdot w$.
- **When $S = 2^k$ ($k \in \mathbb{Z}$)**: Every significand bit $M$ stays **unchanged**; only the exponent field shifts to $E - k$ and $E + k$ (well inside BF16's normal exponent range $[-126, +127]$ for typical $k \in [-1, 6]$). Casting back to BF16 incurs zero mantissa rounding, $(-k) + (+k) = 0$ cancels exactly in pure BF16 dot products, and distinct per-channel exponents $2^{k_j}$ still rebalance dynamic range inside each 32-element MXFP8 microscaling block.

---

## 3. Pre-Upgrade vs. Post-Upgrade Calibration Design

### 3.1 Pre-Upgrade Modes (`local` and Original `model_logits`)

- **Original `evaluation_scope: "local"`**: Scans up to `max_rows` prefix tokens under the live recipe (`X_live`), splits them 50/50 into `fit` and `heldout`, evaluates each projection independently against its local `F.linear` BF16 output, and bundles every locally qualifying layer without checking full-model vocabulary logits.
- **Original `evaluation_scope: "model_logits"`**:
  1. Scans up to `max_rows` prefix tokens and splits them 50/50 into `fit` and `heldout`;
  2. Pass 1 (full-model BF16): captures `fit` `X_bf16` to fit continuous `S` on all outlier layers and stores `heldout` `Z_bf16`;
  3. Pass 2 (current recipe): measures baseline `Z_current` vs. `Z_bf16` on `heldout`;
  4. Pass 3 (candidate recipe): **bundles all fitted layers together** to measure `Z_candidate` vs. `Z_bf16`, rejecting the entire set if the joint bundle misses the gate.

### 3.2 Post-Upgrade: Orthogonal Configuration Switches (Including Policy-KL Selection & Gating)

Most new options remain opt-in for backward compatibility, while **`logits_metric` now defaults to `"kl"`** (commits `f979e66`, `df40902`) after the 2026-12-03 B200 run demonstrated opposite movement between vocabulary Euclidean L2 and softmax policy KL (`relative_l2` remains available as an explicit option):

| Config field | Allowed values (default in **bold**) | Mechanism and role |
| --- | --- | --- |
| `logits_metric` | **`"kl"`** \| `"relative_l2"` | Selects the primary full-model objective used for `select`-split ranking, `positive_subset` assembly, and the locked `heldout` acceptance gate. `"kl"` evaluates softmax policy divergence $\mathrm{KL}(P_{\text{bf16}} \,\|\, P_{\text{cand}})$ in nats; `"relative_l2"` evaluates full-vocabulary Euclidean relative L2. Both metrics are always logged for cross-checking. |
| `max_logits_kl` | **`null`** \| `float > 0` | Optional absolute upper bound on held-out candidate `KL(P_bf16 || P_cand)` when `evaluation_scope == "model_logits"` (analogous to `max_logits_relative_l2`). |
| `sampling_strategy` | **`"prefix"`** \| `"balanced"` | `"balanced"` distributes `max_rows` evenly across distinct prompt `group_id`s and prioritizes generated **response positions** (running full prompts so causal attention stays exact, while counting only response rows toward the window budget). |
| `candidate_strategy` | **`"all"`** \| `"selective"` | `"selective"` partitions prompt groups into three disjoint splits (`fit` / `select` / `heldout`), evaluates singletons `only_L*`, the union of individually positive layers `positive_subset`, and the full bundle `all_fitted`, **selects a single `#1` winner strictly on `select` under `logits_metric`, and tests only that winner once on `heldout`**. |
| `factor_mode` | **`"continuous"`** \| `"power_of_two"` \| `"both"` | Fits continuous real-valued `S`, mantissa-exact $2^k$ `S`, or (`"both"` under `"selective"`) enters both families into the `select` pool head-to-head. |
| `compare_local` | **`false`** \| `true` | **Shadow comparison (observability only; never alters training decisions)**: reuses `X_live` captured during Pass 2 at zero extra baseline forward cost, runs the original `local` rule, and scores any non-empty local proposal on the exact same `heldout` `Z_bf16` reference for side-by-side inspection. Defaults to `false` in production B200 runs (`--compare-local` opts in). |
| `alpha_candidates` | **`null`** \| `tuple[float, ...]` | Multi-alpha candidate grid (e.g., `(0.25, 0.5)`) entered into the `selective` `select`-split pool so milder 4-bit migration exponents compete head-to-head with `0.5`. |
| `first_refresh_optimizer_steps` | **`null`** \| `int ≥ 1` | Optional early first calibration trigger (e.g., `1` optimizer update) before switching to periodic `refresh_every_optimizer_steps`, catching Step 1 4-bit bottlenecks immediately. |
| `frozen_probe_max_rows` | **`0`** \| `int > 0` | Locks a deterministic `N`-row evaluation plan (e.g., `64` rows) across all calibration windows to separate pure weight drift (`S=1` uncalibrated KL) from factor staleness (`current` KL) without altering gating decisions. |
| `include_all_fitted` | **`true`** \| `false` | When `false`, drops the unscreened `all_fitted` bundle of all threshold-exceeding layers from the `select` pool (eliminating the primary small-split overfitting source observed in NVFP4 v1 Step 41). |
| `min_select_group_improve_fraction` | **`0.0`** \| `float ∈ [0, 1]` | Per-group consistency filter on `select`: requires the winning candidate to improve at least this fraction of independent prompt groups (e.g., `0.6`), blocking single-prompt overfitters at zero extra forward cost. |
| `min_factor_log2_drift` | **`0.0`** \| `float ≥ 0` | Pre-prunes layers whose `max(\|log2(factor / current)\|)` is below this threshold (e.g., `0.25`, `<19%` max shift) before Top-M singleton ranking (which ranks by `min(outlier_bf16, outlier_live) × log2-drift` to demote BF16-only phantom spikes). |
| `two_stage_refine_top_layers` | **`null`** \| `int ≥ 1` | Two-stage coarse-to-fine search: Stage 1 sweeps Top-M singletons under the primary spec (`power_of_two@alpha`); Stage 2 refines only the top `K` winning layers (e.g., `2`) across secondary `factor_mode` / `alpha_candidates`, cutting candidate forwards `~3×`. |
| `drift_trigger_kl_ratio` / `drift_trigger_metric_ratio` | **`null`** \| `float ≥ 1.0` | On-demand drift triggers after Window 1: skips full candidate search in `<1s` when the 64-row Frozen-Input KL stays below `running_min_kl × ratio` (e.g., `1.15`) unless online `abs_log_ratio_mean` / `clip_fraction` spiked (`≥ ratio`, e.g., `1.25`). |

In addition, auto-approved calibration boundaries (`approval="auto"` with `save_learner_weights=false`, commit `980edb8`) skip writing the ~98 GB `learner.pt` review checkpoint (only `approval="manual"` needs `learner.pt` on disk for resume), keeping end-to-end 60-batch 8B wall time within `+2.1m` (`+4.6%`) of `Direct MXFP8` on MooseFS-backed storage (`26 MB` total suite artifacts).

### 3.3 Upgraded `smoothquant_model.prepare_candidate` Execution Flow

![Selective full-model SmoothQuant calibration: balanced cross-group response sampling, three-way split, parallel true-local shadow check, and two-stage select/heldout gating](assets/social/smoothquant-calibration/selective-model-logits.png)

*Figure 1. Upgraded selective full-model SmoothQuant calibration workflow. Recorded trajectories are split by prompt group into disjoint `fit / select / heldout` sets, avoiding single-prompt budget exhaustion while supporting singleton/subset/full-bundle screening across continuous and $2^k$ factors before a one-shot locked held-out logits L2 gate. [SVG source](assets/social/smoothquant-calibration/selective-model-logits.svg).*

Step-by-step execution order in code:

```text
Input: just-completed rollout batch (e.g., 4 prompt groups: G0, G1, G2, G3)
 │
 ├─► [1. Sampling & group split] (calibration_replay.py)
 │     balanced sampling → G0, G1 to fit | G2 to select | G3 to heldout
 │     Record group count, prompt rows, and response rows per split in coverage
 │
 ├─► [2. Pass 1 — Full-model BF16 reference]
 │     Capture per-layer X_bf16 (G0, G1) + reference logits Z_bf16 (G2 select & G3 heldout)
 │
 ├─► [3. Pass 2 — Current quantized recipe]
 │     Measure baseline current_l2 / current_kl (G2 & G3) + cache prefix hidden states H_l
 │     If compare_local=true, capture live X_live at zero extra full-model pass
 │
 ├─► [4. If compare_local=true: true-local shadow check] (logged only; never alters decision)
 │     Fit continuous S_local on X_live (G0, G1) → filter layers by G2 local operator L2
 │     → if non-empty, run 1 replay pass to score full-model L2 & KL against G3 Z_bf16
 │
 └─► [5. Primary model_logits selection & gate]
       ├─ (a) Fit per-layer S on X_bf16 (G0, G1) under factor_mode (continuous / power_of_two)
       ├─ (b) If candidate_strategy == "selective":
       │        Evaluate [singletons only_L* / positive_subset / all_fitted] on G2 (select)
       │        Rank strictly by G2 primary metric (`logits_metric`, default `kl`) → pick sole #1 winner
       └─ (c) Test sole winner once on locked G3 (heldout) against Z_bf16:
                relative reduction on `logits_metric` ≥ min_relative_improvement & within cap?
                  ├── Yes ──► package only winner's layers (enter awaiting_review / applied)
                  └── No  ──► reject & keep current recipe (never swap in a G3 runner-up)
```

---

## 4. Code Map, `qorerl inspect` Views, and Local Reproduction

### 4.1 Modified and Added Modules

| Responsibility | File path |
| --- | --- |
| Calibration config schema & validation | [qorerl/recipes/calibration.py](../qorerl/recipes/calibration.py) |
| Balanced cross-group response sampling | [qorerl/engines/single_rank_learner.py](../qorerl/engines/single_rank_learner.py) (`calibration_sequences`) |
| Disjoint `fit / select / heldout` split, 2D batching & prefix cache | [qorerl/engines/calibration_replay.py](../qorerl/engines/calibration_replay.py) (`CalibrationReplay`, `_assign_splits`) |
| $2^k$ factor fitting, selective search, KL & `local_shadow` | [qorerl/recipes/smoothquant.py](../qorerl/recipes/smoothquant.py), [qorerl/recipes/smoothquant_model.py](../qorerl/recipes/smoothquant_model.py) |
| Schema validation (including anti-peeking `select` checks) & viewer | [qorerl/observability/calibration.py](../qorerl/observability/calibration.py), [qorerl/observability/calibration.html](../qorerl/observability/calibration.html) |
| CPU & single-GPU example configs | [configs/grpo_cpu_smoothquant_selective.json](../configs/grpo_cpu_smoothquant_selective.json), [configs/grpo_single_gpu_smoothquant_selective.json](../configs/grpo_single_gpu_smoothquant_selective.json) |
| Unit & end-to-end Ray workflow tests | [tests/test_model_calibration.py](../tests/test_model_calibration.py), [tests/test_calibration_viewer.py](../tests/test_calibration_viewer.py), [tests/test_calibration_workflow.py](../tests/test_calibration_workflow.py) |

### 4.2 Head-to-Head Panels in `qorerl inspect`

When a run records `selective` or `local_shadow` evidence, `qorerl inspect` and standalone HTML / SVG / PNG exports render four coordinated views (while remaining backward-compatible with earlier logs):

1. **Top KPI cards**: Held-out full-model logits Relative L2 change alongside **KL change**, proposed/observed layer counts for both `model_logits` and `local_shadow`, the `select`-split winner label, and group/row sampling coverage.
2. **Head-to-head bar chart**: Plots `Current` (slate), `True local shadow` (amber), `★ Selected` model candidate (teal), and any other held-out-evaluated candidates against the dashed baseline.
3. **Per-layer outliers & single-layer logits KL/L2 comparison**: Aligns explicit projection labels (`L1 down` / `L1 fc1`), `Action · BF16 outlier`, **`① Local layer error (X_live)`**, **`② Only-this-layer select KL/logits`**, **`③ Only-this-layer held-out KL/logits`**, and bundle gate membership side by side. When Top-M pruning is active (e.g., 72 full-MLP targets), defaults to showing only evaluated Top-M targets with a **`Show all N layers`** toggle directly above the table.
4. **Candidate comparison (`select` & `held-out` splits) & cross-segment timeline**: Lists baseline, optional local shadow, and every evaluated candidate ordered by `Candidate (select rank)`, plus clickable chronological history across run segments.

### 4.3 Local CPU Walkthrough (Simulation, Not GPU Validation)

```bash
# 1. Trigger selective calibration at Step 1 and pause for manual review
uv run qorerl train \
  --config configs/grpo_cpu_smoothquant_selective.json \
  --out results/selective-demo/paused

# 2. Read the saved checkpoint & candidate ID, accept, and continue to Step 3
CP=$(uv run python -c 'import json; print(json.load(open("results/selective-demo/paused/summary.json"))["checkpoint"])')
ID=$(uv run python -c 'import json; print(json.load(open("results/selective-demo/paused/summary.json"))["candidate_id"])')
uv run qorerl train \
  --config configs/grpo_cpu_smoothquant_selective.json \
  --resume "$CP" --accept-candidate "$ID" \
  --out results/selective-demo/accepted

# 3. Launch the live Recipe Insights viewer (or export standalone HTML via `qorerl report`)
uv run qorerl inspect \
  --run results/selective-demo/accepted \
  --related-run results/selective-demo/paused \
  --view calibration --port 8765
```

Across the three simulated CPU windows, this walkthrough exercises all three decision outcomes:
- **Step 1 (`Applied`)**: Both L0 and L1 show high outliers; the 2-layer `all_fitted` bundle lands at `0.032749` held-out L2, whereas `selective` picks `only_L0:continuous`, reducing held-out logits L2 from `0.047134` to **`0.030566` (`-35.15%`)** and KL by **`-61.0%`**, then publishes the change on resume.
- **Step 2 (`Kept current`)**: `local_shadow` sees a `-1.72%` local improvement on L1 and proposes refreshing L1, which actually worsens held-out full-model logits L2 by **`+5.91%`** (KL `+13.2%`); the `model_logits` gate rejects the update and keeps the Step 1 state.
- **Step 3 (`Kept current`)**: The narrow `select` winner `only_L1:power_of_two` misses the `1%` improvement gate on `heldout` and is rejected without swapping in a held-out runner-up.

---

## 5. Methodological Scope, Native B200 Evidence, and Open Limitations

To keep experimental claims exact, separate what the upgraded calibration mechanism measures from what it does **not** establish:

1. **End-to-end rule comparison vs. single-variable `X_live` / `X_bf16` ablation**:
   - The primary path fits factors on `X_bf16` with `selective` subset search and `both` factor modes, whereas `local_shadow` reproduces the legacy `local` rule (continuous factors fitted on `X_live`, filtered by per-layer local L2). `compare_local` therefore compares the **complete legacy `local` workflow against the upgraded `selective model_logits` workflow**, rather than isolating activation source (`X_live` vs. `X_bf16`) alone.
2. **Four-stage large-model replay speedups**:
   - `evaluate_all_heldout = false` (default ON: `select`-only screening, running `heldout` once on the `#1` winner), 2D right-padded `[B, S_max]` batched forwards, `cache_prefix_activations = true` (default ON: skipping unchanged prefix decoder layers before the earliest modified layer), and `max_singleton_layers` (`outlier_score × max_abs_log2_drift` pre-filtering) are implemented for deep models; see [large-model-calibration-scaling.zh-CN.md](large-model-calibration-scaling.zh-CN.md).
3. **First response-token prediction offset**:
   - In a causal LM, logits predicting `response_ids[0]` are emitted at `pos = len(prompt_ids) - 1` (the final prompt token). Sampling coverage follows QoreRL's existing convention of counting positions `pos >= len(prompt_ids)` as response input rows (i.e., from the second response token onward).
4. **Native B200 results and strict interpretation boundaries**:
   - **10-step `Qwen3-1.7B` loop verification ([2026-12-02 report](experiments/2026-12-02-b200-selective-calibration/README.md), [standalone HTML](experiments/2026-12-02-b200-selective-calibration/report.html))**: Verified QoreRL's native B200 manual-review, vLLM publication, and resumed-sampling loop under matched conditions with 2026-11-29. Held-out full-model logits L2 changed by **`-4.96%`** at Step 5 (`positive_subset:power_of_two` on `L7 + L25`, vs. `+5.25%` for 4-layer continuous `all_fitted`), was gated at Step 7 (`Kept current`, where `local` shadow regressed `+0.66%` on `heldout`), and changed by **`-12.94%`** at Step 9 (`all_fitted:continuous`).
   - **60-step 4-arm `Qwen3-8B` GSM8K comparison under `relative_l2` ([2026-12-03 report](experiments/2026-12-03-b200-qwen3-8b-4arms/README.md), [standalone HTML](experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html))**: Across 4 calibration windows (`6.19s` mean evaluation time; `~14.8s` apply+publish when accepted), `selective` accepted 2 updates (`only_L3:power_of_two` at Step 10 with **`-16.71%`** held-out logits L2, and `only_L9:continuous` at Step 21 with **`-1.78%`**) and rejected 2 later `select` winners that regressed on `heldout` (`+2.97%` at Step 38 and `+2.05%` at Step 58). **However, lower held-out logits L2 moved opposite to policy KL**: at Step 10, held-out `KL(P_bf16 || P_cand)` rose **`+95.2%`** (`0.00078 → 0.00153`), and at Step 21 it rose **`+54.9%`** (`0.00103 → 0.00160`), with final greedy Test-200 scores of `183/200` (`bf16`), `182/200` (`direct_mxfp8`), `181/200` (`selective_sq`), and `180/200` (`local_sq`).
   - **60-step `Qwen3-8B` Policy-KL Gate re-test ([2026-12-04 report](experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md), [standalone HTML](experiments/2026-12-04-b200-qwen3-8b-kl-gate/report-selective-sq-kl.html))**: Switching both `select` ranking and `heldout` gating to `logits_metric="kl"` on a matched single-B200 pod (`seed=42`) produced an exact mirror-image confirmation of the `L2` vs. `KL` mismatch:
     - **Low-KL windows rejected (`Steps 10 & 40`)**: `only_L34:continuous` (`+70.44%` heldout KL) and `only_L24:continuous` (`+67.10%` heldout KL) were cleanly blocked (`no_gain`), eliminating the early Step 10 regression (`Step 20` Test-200 stayed at `88.5%`, `177/200`).
     - **Genuine out-of-sample KL wins (`Steps 21 & 58`)**: `only_L3:power_of_two` cut held-out `KL` by **`-32.37%`** (`0.001712 → 0.001158`) and 5-layer `positive_subset:continuous` (`[L3, L27, L30, L33, L34]`) cut held-out `KL` by **`-52.02%`** (`0.001962 → 0.000941`) — **even though both updates increased Euclidean `heldout_l2` (`+3.74%` and `+31.78%`) and would have been rejected under an `L2` gate**. (Note: both weights and per-window rollout inputs vary across windows, so pure weight-drift vs. input-shift causality is not isolated without frozen-input cross-evaluation.)
     - **Matched Test-200 & overhead (`1 seed`)**: Same-pod `direct_mxfp8` matched all four `Test-200` scores from 2026-12-03 (`46.0 → 88.5 → 92.0 → 91.0%`, `182/200`, `45.5m`), while `KL`-gated `selective_sq` finished at **`92.5%` (`185/200`)** in `47.6m` (`+2.1m` overhead after commit `980edb8`). As a single-seed 200-item comparison, `185 vs. 182/200` is encouraging directional evidence rather than multi-seed statistical proof; what is directly established is the 4-window `KL` vs. `L2` inversion.
5. **Native B200 `NVFP4` (`e2m1-e4m3-block16`) v1 → v2 evidence, SwiGLU phantom spike, and fast-calibration upgrades**:
   - **Quantization physics**: Under `MXFP8` (`E4M3` + `block-32 E8M0`), each block spans `>256×` non-zero dynamic range, so `Direct MXFP8` already tracks `BF16` (`91.0%` vs. `91.5%`). Under **`NVFP4`** (`E2M1` + `block-16 E4M3` + global `FP32`), non-negative codepoints shrink to `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` (**`12×` dynamic span**; values `< 1/24` of the block max round to `0.0`).
   - **NVFP4 v1 diagnostic study ([2026-12-05 v1 report](experiments/2026-12-05-b200-qwen3-8b-nvfp4/README.md), 12L `down_proj` = `8.7%` linear FLOPs)**: `direct_nvfp4` held `92.0% (184/200, 35.5m)` vs. `nvfp4_selective_sq` `89.0% (178/200, 37.0m)` (1 seed). Our 64-row Frozen-Input KL probe (`digest d3ea736bd9df5023`) exposed two root causes: (a) `8.7%` FLOPs left a `91.3%` pure-BF16 linear buffer masking 4-bit error, and (b) 64-token `select` splits allowed unscreened 12L `all_fitted` to steal Step 41 (`select -85.3%`, `heldout +52.3%`, `L2 +195%`) while stale `L3+L9` factors drifted to `2.24×` worse Frozen-Input KL than `S=1`.
   - **NVFP4 v2 full-36L MLP reversal ([2026-12-05 v2 report](experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md), [standalone HTML](experiments/2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/report-nvfp4-selective-sq.html), 72 targets = `78.3%` linear FLOPs)**: Expanding NVFP4 to all 36 layers of `gate_up_proj + down_proj` amplified mean `|Δlog p|` `3.4×–3.8×` (`0.0639 / 0.0704`) and Step 1 uncalibrated KL `16×` (`0.0830`), causing `direct_nvfp4` to flatline at `72.5%` through Step 40 (`86.0%` final, `172/200`; `74.4%` last-20 reward; `1.123%` clip). Adding `max_rows=1024`, `include_all_fitted=False`, and `min_select_group_improve_fraction=0.6` reversed v1: Step 1 caught `only_L2_down:power_of_two@a0.5` (`-62.7%` held-out KL), per-group & held-out gates blocked all 5 later noisy windows (`0` false positives), `nvfp4_selective_sq` reached **`87.0% (+14.5 pp)` at Step 40** and **`88.5% (177/200, +2.5 pp)` final** (`85.3%` last-20 reward, `+10.9 pp`; `0.927%` clip), and Frozen-Input KL stayed **`-26.7%` / `-22.5%` below `S=1`** at Steps 47 & 59 (1-seed directional evidence; Step 0 differed `+2.5 pp`).
   - **SwiGLU phantom spike (`L16.down_proj`) & `min(bf16, live)` ranking**: On identical 512-row fit splits, `L16.down_proj` spiked to `2,951×` (Step 1) and `2,098×` (Step 10) in `full_model_bf16` yet stayed flat at **`11–19×` in live NVFP4** (upstream 4-bit quantization broke the fragile SwiGLU resonance, and RL erased it in BF16 by Step 20). Smoothing `L16` worsened Step 10 KL (`+6%` to `+33%`), while KL gating picked real outlier `L2.down_proj` (`174×` BF16 / `150×` live). QoreRL now keeps clean BF16 activations for fitting `s` (avoiding path-dependency) while ranking Top-M singletons by `min(outlier_bf16, outlier_live) × log2-drift`.
   - **Fast-calibration & full-36L Hadamard head-to-head validated on B200 ([2026-12-07 v3 Route B report](experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/README.md), [standalone HTML](experiments/2026-12-07-b200-qwen3-8b-nvfp4-routeb/report-nvfp4-selective-sq.html))**: Enabling `min_factor_log2_drift=0.25` + `Top-5`, `two_stage_refine_top_layers=2` (`12–14` candidates vs. `36`), `drift_trigger_kl_ratio=1.15` / `drift_trigger_metric_ratio=1.25`, and `compare_local=False` cut total 6-window calibration time by **`70%`** (`660s → 199s`; `1.92s` mean across 3 calm windows = **`57×` faster** than v2's `110.0s`), reproduced the exact Step 1 `only_L2_down:power_of_two@a0.5` winner, and auto-woke on a `+46.4%` Frozen-Input KL bounce at Step 47 to apply `only_L35_down:continuous@a0.5` (`-7.0%` on the independent frozen probe), finishing at **`89.5%` (`179/200`, `70.9m`)** vs. same-pod **`Full-36L Fixed Hadamard` `86.5%` (`173/200`, `91.4m`, `|Δlog p| = 0.08499` vs. `0.06447`)** (1 seed). Next GPU validation targets multi-seed long-CoT math (`DAPO-Math-17k`).
