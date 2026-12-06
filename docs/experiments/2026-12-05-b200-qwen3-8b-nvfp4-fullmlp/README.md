# Qwen3-8B Native B200 NVFP4 Study (v2): Full 36-Layer MLP (78.3% Linear FLOPs) + Anti-Overfit Selective SmoothQuant

- **Date**: 2026-12-05 (CST)
- **Hardware**: 1× NVIDIA B200 (`183,359 MiB`, Blackwell `sm_100`)
- **Stack**: TransformerEngine `2.18.0` native `NVFP4` (`e2m1-e4m3-block16`), Megatron-Core learner + vLLM rollout collocated (`gpu_memory_utilization=0.13`), dual-venv preflight passed (`PREFLIGHT_FULLMLP_OK`)
- **Model & Task**: `Qwen/Qwen3-8B` on GSM8K GRPO (`60` steps, `8` prompts/step × `4` responses, `max_new_tokens=256`, `lr=1e-6`, `seed=42`, `Test-200` eval every 20 steps)
- **Quantization Scope**: **All 36 Transformer layers, full MLP** (`gate_up_proj` / `linear_fc1` + `down_proj` / `linear_fc2` = **72 linear targets**, **78.3%** of Transformer linear FLOPs — up from `8.7%` / 12 `down_proj` targets in [v1](../2026-12-05-b200-qwen3-8b-nvfp4/README.md))
- **Anti-Overfit Selective SmoothQuant Upgrades**:
  - `max_rows = 1024` (`fit = 512`, `select = 256`, `heldout = 256` — `4×` larger than v1's `256` rows)
  - `include_all_fitted = False` (removes the unscreened bundle of all threshold-exceeding layers that hijacked `select` at Step 41 in v1)
  - `min_select_group_improve_fraction = 0.6` (Per-Group Consistency filter: with 2 prompt groups in `select`, a candidate must improve both groups, blocking single-prompt overfitting)
  - `alpha_candidates = [0.25, 0.5]`, `first_refresh_optimizer_steps = 1`, `logits_metric = "kl"`, `frozen_probe_max_rows = 64`

> **Single-seed scope note**: This is a 1-seed (`seed=42`) paired comparison on a single B200 pod (`qwh75259wnwf63`). Step 0 `Test-200` differed by `+2.5 pp` (`67.5%` vs `65.0%`) due to non-deterministic GPU/vLLM sampling before any optimizer update; both arms are reported transparently alongside mid-training trajectories, training reward, clipping, and the Frozen-Input KL probe.

## 1. Head-to-Head Results (Full 36-Layer MLP, 78.3% Linear FLOPs)

| Arm | Preset | Test-200 Curve (Step 0 → 20 → 40 → 60) | Test-200 Final | Train Reward (First 20 → Last 20 / Mean) | Mean `\|Δlog p\|` | Mean Clip % | Calib Applied / Windows (Mean s) | Wall Time | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-direct-nvfp4` | `mlp-v1` (72 targets) | `65.0% → 72.5% → 72.5% → 86.0%` | **86.0% (172/200)** | `67.0% → 74.4%` (`73.6%`) | `0.06386` | `1.123%` | `0/0` | `42.6m` | `182,592` |
| `03-nvfp4-selective-sq` | `smoothquant-mlp-v1` (72 targets) | `67.5% → 76.0% → 87.0% → 88.5%` | **88.5% (177/200)** | `66.4% → 85.3%` (`78.9%`) | `0.07044` | **`0.927%`** | `1/6` (`110.0s`) | `56.4m` | `180,828` |

### Key Observations

1. **Expanding to 78.3% linear FLOPs genuinely enters the 4-bit stress regime**:
   - Compared to v1 (`12L down_proj`, `8.7%` linear FLOPs), mean `|Δlog p|` jumped **`3.4×–3.8×`** (`0.0186 → 0.0639 / 0.0704`), Step 1 uncalibrated KL jumped **`16×`** (`0.0051 → 0.0830`), and `01-direct-nvfp4` stalled at `72.5%` through Step 40 (vs `90.5%` at Step 40 in v1) and finished at `86.0%` (vs `92.0%` in v1).
2. **`03-nvfp4-selective-sq` broke out of the mid-training plateau**:
   - While `01-direct-nvfp4` stalled at `72.5% (145/200)` at Step 40 and `74.4%` training reward over the last 20 steps, `03-nvfp4-selective-sq` reached **`87.0% (174/200)`** at Step 40 (**`+14.5 pp`**), finished at **`88.5% (177/200)`** (**`+2.5 pp`**), achieved **`85.3%`** training reward over the last 20 steps (**`+10.9 pp`**), and reduced mean PPO/GRPO clipping from `1.123%` to **`0.927%`** (`-17.5%`).
3. **Interactive Calibration Report**:
   - [report-nvfp4-selective-sq.html](report-nvfp4-selective-sq.html) (validated via `qorerl.observability.viewer.load_report` with `0` warnings).

## 2. Calibration Windows & Frozen-Input KL Probe (`digest 9ca674bb050ffd27`, 64 rows)

| Step (`opt`) | Decision (`Selected`) | `select` KL (`cur → cand`) | `heldout` KL (`cur → cand`, `Δ%`) | Reason | Frozen `S=1` KL | Frozen Current KL (vs `S=1`) | Frozen Cand KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Step 1 (`1`) | **Applied** (`only_L2_down:power_of_two@a0.5`) | `0.08711 → 0.03789` (`-56.5%`, `2/2` groups) | `0.09794 → 0.03652` (**`-62.7%`**, L2 `-20.0%`) | accepted | `0.082988` | `0.082988` (`0.0%`) | **`0.080546` (`-2.9%`)** |
| Step 10 (`10`) | Rejected (`only_L1_down:continuous@a0.25`) | `0.04986 → 0.03020` (`2/2` groups) | `0.05628 → 0.09472` (`+68.3%`) | `joint_logits_kl_did_not_improve_enough` | `0.120231` | **`0.110617` (`-8.0%`)** | — |
| Step 20 (`20`) | Rejected (`positive_subset:continuous@a0.25`) | `0.03769 → 0.03133` (`2/2` groups) | `0.08451 → 0.09326` (`+10.4%`) | `joint_logits_kl_did_not_improve_enough` | `0.045394` | `0.059300` (`+30.6%`) | — |
| Step 31 (`30`) | Rejected (`—`) | best `0.02060 → 0.01605` (only `1/2` groups) | not promoted | `no_candidate_passed_select_group_consistency` | `0.025925` | `0.030561` (`+17.9%`) | — |
| Step 47 (`40`) | Rejected (`—`) | best `0.12006 → 0.06278` (only `1/2` groups) | not promoted | `no_candidate_passed_select_group_consistency` | `0.037863` | **`0.027761` (`-26.7%`)** | — |
| Step 59 (`50`) | Rejected (`only_L3_fc1:continuous@a0.25`) | `0.16553 → 0.12553` (`2/2` groups) | `0.13988 → 0.17066` (`+22.0%`) | `joint_logits_kl_did_not_improve_enough` | `0.065567` | **`0.050799` (`-22.5%`)** | — |

### Why This Reversed the v1 Outcome

1. **Step 1 discovered a high-leverage layer (`only_L2_down:power_of_two@a0.5`)** — which v1's 12-layer stride-3 scope (`L0, L3, L6, ...`) never even touched — cutting held-out KL by **`62.7%`** and L2 by **`20.0%`**.
2. **The anti-overfitting guard prevented mid-training corruption**:
   - In v1, an overfit Step 23 update (`only_L9`) slipped through a 64-token `heldout` split, compounding into `2.24×` worse Frozen-Input KL than `S=1` by Step 41.
   - Here, `include_all_fitted=False`, `256`-token `select`/`heldout` splits, and the Per-Group Consistency filter (which actively blocked single-group overfitters at Steps 31 and 47) kept every false positive out.
   - As a result, the clean Step 1 `L2_down` factor remained beneficial late into training: **`-26.7%` lower Frozen-Input KL than `S=1` at Step 47** and **`-22.5%` lower at Step 59**.
3. **Observed overhead & next tuning opportunities**:
   - Evaluating 36 candidates over `1024` rows across 72 targets took `110.0s/window` (`11.0m` total across 6 windows, `+32%` wall time vs `01-direct-nvfp4`).
   - With `prompts_per_step=8`, `select` holds only 2 prompt groups (`grp_frac ∈ {0.0, 0.5, 1.0}`); caching or pooling prompt groups across recent steps (or increasing `prompts_per_step`) would give finer-grained consistency filtering without adding calibration latency.

## 3. Evidence Files

- [comparison-summary.md](evidence/comparison-summary.md) / [comparison-summary.json](evidence/comparison-summary.json)
- [suite_manifest.json](evidence/suite_manifest.json)
- `01-direct-nvfp4`: [config.json](evidence/01-direct-nvfp4/config.json), [eval.jsonl](evidence/01-direct-nvfp4/eval.jsonl), [metrics.jsonl](evidence/01-direct-nvfp4/metrics.jsonl), [summary.json](evidence/01-direct-nvfp4/summary.json), [audit/report.md](evidence/01-direct-nvfp4/audit/report.md)
- `03-nvfp4-selective-sq`: [config.json](evidence/03-nvfp4-selective-sq/config.json), [eval.jsonl](evidence/03-nvfp4-selective-sq/eval.jsonl), [metrics.jsonl](evidence/03-nvfp4-selective-sq/metrics.jsonl), [calibration.jsonl](evidence/03-nvfp4-selective-sq/calibration.jsonl), [summary.json](evidence/03-nvfp4-selective-sq/summary.json), [audit/report.md](evidence/03-nvfp4-selective-sq/audit/report.md)
- Preflight: [learner/report.json](evidence/preflight/learner/report.json), [rollout/report.json](evidence/preflight/rollout/report.json)
