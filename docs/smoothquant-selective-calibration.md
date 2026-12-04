# SmoothQuant Dynamic Calibration Before and After: From All-or-Nothing Bundling to Selective Full-Model Search

**English** · [简体中文](smoothquant-selective-calibration.zh-CN.md)

First drafted on 2026-12-02; updated with native B200 evidence through 2026-12-03. This document explains the bottlenecks exposed by QoreRL's initial native B200 SmoothQuant calibration run, defines the underlying concepts (`row` vs. `sample`, `X_live` vs. `X_bf16`, mantissa-exact $2^k$ scaling), maps the upgraded selective full-model workflow to code, and states the exact methodological boundaries of held-out logits gating.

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

### 3.2 Post-Upgrade: Four Orthogonal Configuration Switches

All new options default to the pre-upgrade behavior (preserving full backward compatibility with existing configs and historical logs) and can be enabled under `recipe_calibration`:

| Config field | Allowed values (default in **bold**) | Mechanism and role |
| --- | --- | --- |
| `sampling_strategy` | **`"prefix"`** \| `"balanced"` | `"balanced"` distributes `max_rows` evenly across distinct prompt `group_id`s and prioritizes generated **response positions** (running full prompts so causal attention stays exact, while counting only response rows toward the window budget). |
| `candidate_strategy` | **`"all"`** \| `"selective"` | `"selective"` partitions prompt groups into three disjoint splits (`fit` / `select` / `heldout`), evaluates singletons `only_L*`, the union of individually positive layers `positive_subset`, and the full bundle `all_fitted`, **selects a single `#1` winner strictly on `select`, and tests only that winner once on `heldout`**. |
| `factor_mode` | **`"continuous"`** \| `"power_of_two"` \| `"both"` | Fits continuous real-valued `S`, mantissa-exact $2^k$ `S`, or (`"both"` under `"selective"`) enters both families into the `select` pool head-to-head. |
| `compare_local` | **`false`** \| `true` | **Shadow comparison (observability only; never alters training decisions)**: reuses `X_live` captured during Pass 2 at zero extra baseline forward cost, runs the original `local` rule, and scores any non-empty local proposal on the exact same `heldout` `Z_bf16` reference for side-by-side inspection. |

In addition, `model_logits` records mean vocabulary KL divergence $\mathrm{KL}(P_{\text{bf16}} \,\|\, P_{\text{model}})$ (in nats) alongside Relative L2 as a diagnostic of softmax sampling shift.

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
       │        Rank strictly by G2 full-model logits L2 → pick sole #1 winner (must beat current)
       └─ (c) Test sole winner once on locked G3 (heldout) against Z_bf16:
                relative L2 reduction ≥ min_relative_improvement & within cap?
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
3. **Unified per-layer table**: Aligns `Action · BF16 outlier`, **`① Local layer error (X_live)`**, **`② Only-this-layer select logits`**, **`③ Only-this-layer held-out logits`**, and bundle gate membership side by side.
4. **Candidate scoreboard & cross-segment timeline**: Lists every evaluated candidate ordered by `select` rank plus clickable chronological history across run segments.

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
   - **60-step 4-arm `Qwen3-8B` GSM8K comparison ([2026-12-03 report](experiments/2026-12-03-b200-qwen3-8b-4arms/README.md), [standalone HTML](experiments/2026-12-03-b200-qwen3-8b-4arms/report-selective-sq.html))**: Across 4 calibration windows (`6.19s` mean evaluation time; `~14.8s` apply+publish when accepted), `selective` accepted 2 updates (`only_L3:power_of_two` at Step 10 with **`-16.71%`** held-out logits L2, and `only_L9:continuous` at Step 21 with **`-1.78%`**) and rejected 2 later `select` winners that regressed on `heldout` (`+2.97%` at Step 38 and `+2.05%` at Step 58). **However, lower held-out logits L2 did not translate into lower policy KL or a task-accuracy gain in this single-seed (`seed=42`) 200-question evaluation**: at Step 10, held-out `KL(P_bf16 || P_cand)` rose by **`+95.2%`** (`0.00078 → 0.00153`), and final greedy Test-200 scores were `183/200` (`bf16`), `182/200` (`direct_mxfp8`), `181/200` (`selective_sq`), and `180/200` (`local_sq`). Passing a held-out logits L2 gate verifies numerical closeness on sampled logits for the current weights; it is **not** a guarantee of lower policy divergence or improved RL training reward.
