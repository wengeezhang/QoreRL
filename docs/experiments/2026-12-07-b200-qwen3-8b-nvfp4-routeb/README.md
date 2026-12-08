# Qwen3-8B Native B200 NVFP4 Study (v3 · Route B): Full-36L Fixed Hadamard vs. Fast Drift-Triggered Selective SmoothQuant

**English** · [简体中文](README.zh-CN.md) · [v2 Full-36L Baseline Report](../2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md) · [Interactive Calibration Evidence Report](report-nvfp4-selective-sq.html)

- **Date**: 2026-12-07 – 2026-12-08 (CST)
- **Hardware**: 1× NVIDIA B200 (`183,359 MiB` HBM3e, Blackwell `sm_100`, temporary Runpod Pod `4qtbdl6liysij3`, destroyed immediately after SHA256 artifact verification with zero remaining cloud resources)
- **Source Revision**: `main` `07e3557` (container `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`, TransformerEngine `2.18.0` native `NVFP4` `e2m1-e4m3-block16`)
- **Model & Task**: `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`) · GSM8K GRPO (`60` steps, `8` prompts/step × `4` rollouts = `32` trajectories/step, `max_new_tokens=256`, `lr=1e-6`, `seed=42`, bit-identical `train-512.jsonl` and `test-200.jsonl` SHA256 splits as [v2](../2026-12-05-b200-qwen3-8b-nvfp4-fullmlp/README.md))
- **Quantization Scope**: **All 36 full MLP blocks** (`gate_up_proj` + `down_proj` = **72 linear targets**, covering **78.3%** of Transformer linear FLOPs)
- **Route B Verification Scope**:
  1. **Fast Drift-Triggered `03-nvfp4-selective-sq` (v3)**: validates `min(outlier_bf16, outlier_live)` phantom-spike filtering, `min_factor_log2_drift=0.25` + `max_singleton_layers=5` pre-pruning, `two_stage_refine_top_layers=2` coarse-to-fine search, `drift_trigger_kl_ratio=1.15` + `drift_trigger_metric_ratio=1.25` on-demand drift sentinels, and `compare_local=False`;
  2. **Full-36L `02-nvfp4-hadamard`**: runs `hadamard-mlp-v1` (72-target signed block Walsh-Hadamard rotation, `block_size=128`) back-to-back on the **exact same physical B200 (`4qtbdl6liysij3`)** to complete the full-MLP `Direct NVFP4` vs. `Fixed Hadamard` vs. `Selective SmoothQuant` accuracy and throughput matrix (note: `gpu_memory_utilization` was adjusted `0.13 → 0.135` with rollout `expandable_segments:True` for `hadamard-mlp-v1` because transient FP32 butterfly buffers during vLLM `profile_run` left `-0.53 GiB` KV cache at `0.13`; recorded in [suite_manifest.json](evidence/suite_manifest.json)).

> **Single-Seed & Host Scope Note**: All runs use a single seed (`seed=42`, Step 0 `Test-200` initial variation `63.0%–67.5%`). Because v2 (`qwh75259wnwf63`) and Route B v3 (`4qtbdl6liysij3`) ran on two different Runpod physical hosts with different CPU / network-filesystem baseline speeds, **all throughput and wall-time comparisons between `Fixed Hadamard` and `Fast Selective SmoothQuant` are evaluated strictly within the same physical B200 pod (`4qtbdl6liysij3`)**.

---

## 1. Full-36L Complete MLP (78.3% Linear FLOPs) 4-Run Summary

| Run Arm | Host Pod | Recipe Preset | Test-200 Curve (`Step 0 → 20 → 40 → 60`) | Test-200 Final | Train Reward (`First 20 → Last 20` / Overall) | Mean `\|Δlog p\|` | Mean Clip % | Calib Applied / Windows (Mean s) | Wall Time | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-direct-nvfp4` (v2 archive) | `qwh75...` | `mlp-v1` (72 targets) | `65.0% → 72.5% → 72.5% → 86.0%` | `86.0%` (172/200) | `67.0% → 74.4%` (`73.6%`) | `0.06386` | `1.123%` | `0 / 0` | `42.6m` | `182,592` |
| `03-nvfp4-selective-sq` (v2 exhaustive) | `qwh75...` | `smoothquant-mlp-v1` | `67.5% → 76.0% → 87.0% → 88.5%` | `88.5%` (177/200) | `66.4% → 85.3%` (`78.9%`) | `0.07044` | **`0.927%`** | `1 / 6` (`110.0s`, `660s` total) | `56.4m` | `180,828` |
| **`02-nvfp4-hadamard` (Route B)** | `4qtbd...` | `hadamard-mlp-v1` (72 targets) | `63.0% → 73.0% → 82.5% → 86.5%` | `86.5%` (173/200) | `73.0% → 83.1%` (`80.1%`) | `0.08499` | `1.464%` | `0 / 0` | `91.4m` | `179,818` |
| **`03-nvfp4-selective-sq` (Route B Fast v3)** | `4qtbd...` | `smoothquant-mlp-v1` | **`64.0% → 78.0% → 87.5% → 89.5%`** | **`89.5%` (179/200)** | **`68.4% → 86.7%` (`80.7%`)** | **`0.06447`** | `0.987%` | **`3 / 6` (`33.2s`, `199s` total)** | **`70.9m`** | `180,518` |

---

## 2. Same-Host (`4qtbdl6liysij3`) Head-to-Head: `Full-36L Fixed Hadamard` vs. `Fast Selective SQ`

| Same-Pod Metric (Pod `4qtbdl6liysij3`) | `02-nvfp4-hadamard` (72/72 `block-128` RHT) | `03-nvfp4-selective-sq (v3)` (1/72 active scale) | Delta (`Fast Selective SQ` vs. `Hadamard`) |
| --- | --- | --- | --- |
| `Test-200` at Step 20 / Step 40 / Step 60 | `73.0%` / `82.5%` / `86.5%` | **`78.0%` / `87.5%` / `89.5%`** | **`+5.0 pp` / `+5.0 pp` / `+3.0 pp`** |
| Last-20-Step Train Reward | `83.12%` | **`86.72%`** | **`+3.60 pp`** |
| Mean Train–Rollout `\|Δlog p\|` | `0.08499` | **`0.06447`** | **`-24.1%` lower mismatch** |
| Mean PPO `clip_fraction` | `1.464%` (`1.597%` active steps) | **`0.987%`** (`1.184%` active steps) | **`-32.6%` lower clipping** |
| Mean Rollout Latency / Step | `30.91s` (`1,854.7s` total) | **`16.45s`** (`986.9s` total) | **`-46.8%` (`1.88×` faster)** |
| Mean Learner Latency / Step (Active Steps) | `28.83s` (`30.10s` active) | **`20.97s`** (**`22.91s`** active) | **`-27.3%` (`-23.9%` active)** |
| 4× `Test-200` Greedy Eval Total | `633.0s` (`158.3s` mean) | **`275.5s`** (**`68.9s`** mean) | **`-56.5%` (`2.30×` faster)** |
| 6-Window Calibration Total | `0s` | **`199.0s`** (`1.82–2.08s` calm windows) | Only `4.7%` of total wall time |
| **Total 60-Step End-to-End Wall Time** | `5,485.3s` (`91.42 min`) | **`4,254.6s` (`70.91 min`)** | **Saves `20.5 min` (`22.4%` faster)** |

### Key Technical Findings

1. **Why Full-72-Layer `Fixed Hadamard` broke the mid-training plateau (`82.5%` vs. `72.5%` at Step 40) yet raised `|Δlog p|` by `+33%` (`0.0850` vs. `0.0639`)**:
   - Rotating all 72 projections (`block_size=128`) successfully dispersed the severe outlier channels in bottleneck layers like `L2_down`, breaking `Direct NVFP4`'s 40-step `72.5%` stall.
   - However, across the remaining **71 clean targets without severe spikes**, mixing energy across 128-channel Hadamard blocks prior to **`NVFP4` 16-channel (`block-16`) quantization** elevated the quantization noise floor for small channels and compounded 72 FP32 butterfly rounding paths between Megatron and vLLM, pushing `|Δlog p|` up to `0.08499` and `clip_fraction` to `1.464%` (`86.5%` final).
   - By contrast, **Sparse `Selective SmoothQuant`** leaves **`71 / 72` targets as 100% unmodified native `NVFP4` GEMMs** and scales only the single active bottleneck (`L2_down`, switching to `L35_down` at Step 47), keeping `|Δlog p|` at **`0.06447`** and reaching **`89.5%` (`179/200`)**.

2. **Throughput Methodology Boundary**:
   - `hadamard-mlp-v1` (`block-rht-dh-v1`) currently executes PyTorch FP32 butterfly rotations ([hadamard.py](../../../qorerl/recipes/hadamard.py)), and `02-nvfp4-hadamard` also executed `55` active optimizer updates vs. `50` (`155.6` vs. `147.9` mean response tokens). Replacing eager butterfly ops with a fused CUDA kernel (`fast_hadamard_transform`) would substantially shrink the per-layer Hadamard latency gap, though the structural `72 / 72` permanent transform tax vs. `71 / 72` zero-overhead native `NVFP4` GEMMs remains.

---

## 3. Fast Drift-Triggered Calibration & Frozen-Input KL Probe Trajectory (`digest 9ca674bb050ffd27`)

| Step (`opt`) | Window Time (v2: `110.0s`) | Cands (v2: `36`) | Decision (`Selected`) | `select` KL (`Cur → Cand`) | `heldout` KL (`Cur → Cand`, `Δ%`) | Frozen `S=1` KL | Frozen Current KL | Frozen Candidate KL (`Δ%` vs. Cur) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Step 1 (`1`) | **`63.49s`** (`-42%`) | `14` | **Applied** (`only_L2_down:power_of_two@a0.5`) | `0.08711 → 0.03789` (`-56.5%`, `2/2` groups) | `0.09794 → 0.03652` (**`-62.7%`**) | `0.082988` | `0.082988` | **`0.080546` (`-2.9%`)** |
| Step 11 (`10`) | **`1.82s`** (**`60×` faster**) | `0` (skip) | Fast-skipped (`drift_below_trigger_threshold`) | — | — | `0.076592` | **`0.035148`** (**`-54.1%`** vs. `S=1`) | — |
| Step 21 (`20`) | **`2.08s`** (**`53×` faster**) | `0` (skip) | Fast-skipped (`drift_below_trigger_threshold`) | — | — | `0.048542` | **`0.026441`** (**`-45.5%`** vs. `S=1`) | — |
| Step 35 (`30`) | **`1.87s`** (**`59×` faster**) | `0` (skip) | Fast-skipped (`drift_below_trigger_threshold`) | — | — | `0.022021` | **`0.017746`** (**`-19.4%`** vs. `S=1`) | — |
| Step 47 (`40`) | **`64.63s`** (woken) | `12` | **Applied** (`only_L35_down:continuous@a0.5`) | `0.05078 → 0.04729` (`-6.9%`, `2/2` groups) | `0.08151 → 0.07774` (**`-4.6%`**) | `0.066213` | `0.025977` (`+46.4%` bounce) | **`0.024157` (`-7.0%`, `-63.5%` vs. `S=1`)** |
| Step 60 (`50`) | **`65.12s`** (woken) | `12` | **Applied** (`only_L2_down:power_of_two@a0.5`) | `0.03303 → 0.03021` (`-8.5%`, `2/2` groups) | `0.07348 → 0.06932` (**`-5.7%`**) | `0.030965` | `0.056095` (bounce trigger) | **`0.050391` (`-10.2%`)** |

---

## 4. Archived Evidence

- Interactive HTML report: [report-nvfp4-selective-sq.html](report-nvfp4-selective-sq.html) (`0` warnings under `viewer.load_report`)
- Suite summaries: [comparison-summary.md](evidence/comparison-summary.md) / [comparison-summary.json](evidence/comparison-summary.json) / [suite_manifest.json](evidence/suite_manifest.json)
- `02-nvfp4-hadamard`: [config.json](evidence/02-nvfp4-hadamard/config.json), [eval.jsonl](evidence/02-nvfp4-hadamard/eval.jsonl), [metrics.jsonl](evidence/02-nvfp4-hadamard/metrics.jsonl), [summary.json](evidence/02-nvfp4-hadamard/summary.json), [audit/report.md](evidence/02-nvfp4-hadamard/audit/report.md)
- `03-nvfp4-selective-sq`: [config.json](evidence/03-nvfp4-selective-sq/config.json), [eval.jsonl](evidence/03-nvfp4-selective-sq/eval.jsonl), [metrics.jsonl](evidence/03-nvfp4-selective-sq/metrics.jsonl), [calibration.jsonl](evidence/03-nvfp4-selective-sq/calibration.jsonl), [summary.json](evidence/03-nvfp4-selective-sq/summary.json), [audit/report.md](evidence/03-nvfp4-selective-sq/audit/report.md)
- Dual-recipe GPU preflight: [preflight/learner](evidence/preflight/learner/report.json), [preflight/rollout](evidence/preflight/rollout/report.json), [preflight-hadamard/learner](evidence/preflight-hadamard/learner/report.json), [preflight-hadamard/rollout](evidence/preflight-hadamard/rollout/report.json)
