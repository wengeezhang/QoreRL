# 2026-12-05 Native B200 `Qwen3-8B` `NVFP4` Plan B Study (`Direct NVFP4` vs. `NVFP4 + Selective SQ [KL]`)

**English** · [简体中文](README.zh-CN.md) · [Prior `MXFP8` Policy-KL Run (`2026-12-04`)](../2026-12-04-b200-qwen3-8b-kl-gate/README.md) · [Standalone `NVFP4` Calibration Dashboard](report-nvfp4-selective-sq.html)

---

## 1. Executive Summary & Two Unexpected Discoveries

We ran a matched same-pod native **Blackwell `NVFP4`** (`e2m1-e4m3-block16` + per-tensor `FP32` global scale via Transformer Engine 2.18.0 on both Megatron learner and vLLM rollout) comparison on a single NVIDIA B200 (`pc0szmta433w90`, `183,359 MiB` / `179.1 GiB` total VRAM, `seed=42`, identical GSM8K `train-512` `16ce54a4...` and `test-200` `9f391342...` splits, 12 scoped `mlp.down_proj` layers, commit `5e1bfe4`).

`nvfp4_selective_sq` enabled three new capabilities introduced in commit `5e1bfe4`: multi-alpha candidate screening (`alpha_candidates=[0.25, 0.5]`), early first-window triggering (`first_refresh_optimizer_steps=1`), and our **diagnostic-only `Frozen-Input` KL probe** (`64` fixed tokens, `8` sequences, `digest d3ea736bd9df5023`).

### Key Findings

1. **Scoped `Direct NVFP4` trained cleanly, fast, and competitively (`92.0%` / `184/200` in `35.5m`)**:
   - Despite `5×–6×` higher Step 1 `BF16` policy `KL` (`0.00409–0.00508` vs. `MXFP8` `0.00078`) and `~2×` higher mean train-rollout `|Δlog p|` (`0.01859` vs. `MXFP8` `0.00975`), uncalibrated scoped `Direct NVFP4` converged smoothly across 60 GRPO batches (`39` optimizer updates) to **`92.0%` (`184/200`)** on `Test-200` in **`35.5m`** (`10.0m` faster than same-config `Direct MXFP8` `45.5m`).
2. **Why `NVFP4 + Selective SQ [KL]` trailed (`89.0%` / `178/200`, Best `91.5%`) — Caught Red-Handed by the `Frozen-Input` KL Probe**:
   - **Pure RL weight drift is real on `NVFP4`**: On the **exact same 64 frozen input tokens** (`S=1` uncalibrated `NVFP4`), `uncalibrated_kl` rose **`2.52×`** from `0.005083` (Step 1) to `0.012809` (Step 41), isolating pure weight-update quantization drift from rollout input shift.
   - **The "One-Way Ratchet" / Stale SmoothQuant Factor Aging Trap**:
     - At **Step 1 (`opt=1`)**, `only_L3:power_of_two@a0.5` delivered a genuine, immediate improvement on **both** online held-out (`-30.30%` `KL`, `0.004092 → 0.002852`) and the frozen probe (`-20.51%` `KL`, `0.005083 → 0.004040`).
     - **By Step 11 (`opt=10`)**, after just 9 RL updates, that frozen Step-1 `L3` scale had already aged slightly worse than `S=1` (`Frozen Current KL = 0.004878` vs. `Frozen Uncalibrated S=1 = 0.004597`).
     - At **Step 23 (`opt=20`)**, `only_L9:power_of_two@a0.25` passed on the small 64-token online `heldout` split (`-13.35%` `KL`) while **worsening the frozen probe (`0.008587 → 0.009110`, already worse than `S=1`'s `0.007204`)**.
     - **By Step 41 (`opt=30`)**, the stale accumulated `L3 + L9` factors had aged to **`Frozen Current KL = 0.028651` — `2.24×` WORSE than simply turning SmoothQuant OFF (`S=1` `uncalibrated_kl = 0.012809`)**, and stayed `1.72×` worse at Step 58 (`0.012293` vs. `0.007153`)!
     - **Algorithmic root cause**: Our selective search candidate pool only evaluates *adding or refreshing* SmoothQuant factors (`only_L*`, `positive_subset`, `all_fitted`) — it **never includes `reset_to_unit` (`S=1`) or per-layer `revert_L*` candidates**. Once `L3` and `L9` aged under RL weight updates, the gate rejected noisy forward updates, leaving the run trapped carrying stale `2.24×`-worse factors through Step 60.

> [!IMPORTANT]
> **Methodological Scope (`1 seed`, `200` greedy items)**: As with our prior B200 runs, single-seed `Test-200` scores (`184/200` vs. `178/200`) are directional rather than multi-seed statistical proof. What *is* directly established with zero ambiguity is the **mechanistic frozen-probe trajectory**: (1) pure RL weight updates increased uncalibrated `NVFP4` KL by `2.52×` on fixed inputs (`0.005083 → 0.012809`), and (2) fixed SmoothQuant factors installed early aged to `2.24×` worse than `S=1` under subsequent 4-bit RL weight updates without a `reset_to_unit` / `revert_L*` escape hatch.

---

## 2. Same-Pod Matched Scoreboard (`1× B200`, `Qwen/Qwen3-8B`, 60 Batches, `seed=42`)

*(Prior `2026-12-04` `MXFP8` and `2026-12-03` `BF16` matched-seed rows included below for reference.)*

| Arm (`Qwen3-8B`, 12L `mlp.down_proj`) | Opt Updates | `Test-200` (`0 → 20 → 40 → 60`) | Final (`Best`) | Train Reward (`First 20 → Last 20`) | Mean `\|Δlog p\|` | Mean Clip % | Calib Applied (`Mean Eval s`) | Wall Time | Peak GPU VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`01-direct-nvfp4` (this pod)** | `39` | `52.5 → 91.0 → 90.5 → 92.0%` | **`92.0%` (`92.0%`)** (`184/200`) | `76.6% → 89.5%` | `0.01859` | `0.245%` | `0 / 0` | **`35.5m`** | `175,490 MiB` (`171.4 GiB`) |
| **`03-nvfp4-selective-sq` (this pod, `KL`)** | `41` | `51.5 → 87.0 → 91.5 → 89.0%` | `89.0%` (`91.5%`) (`178/200`) | `72.5% → 89.4%` | `0.01936` | `0.290%` | `2 / 5` (`22.02s`) | `37.0m` | `175,492 MiB` (`171.4 GiB`) |
| *Ref (`2026-12-04`): `04-selective-sq` (`MXFP8`, `KL`)* | *`41`* | *`46.0 → 88.5 → 90.0 → 92.5%`* | *`92.5%` (`92.5%`) (`185/200`)* | *`71.1% → 91.6%`* | *`0.00989`* | *`0.105%`* | *`2 / 4` (`15.98s`)* | *`47.6m`* | *`175,686 MiB` (`171.6 GiB`)* |
| *Ref (`2026-12-04`): `02-direct-mxfp8`* | *`39`* | *`46.0 → 88.5 → 92.0 → 91.0%`* | *`91.0%` (`92.0%`) (`182/200`)* | *`71.1% → 92.3%`* | *`0.00975`* | *`0.099%`* | *`0 / 0`* | *`45.5m`* | *`178,970 MiB` (`174.8 GiB`)* |
| *Ref (`2026-12-03`): `01-bf16`* | *`37`* | *`42.5 → 85.5 → 91.0 → 91.5%`* | *`91.5%` (`91.5%`) (`183/200`)* | *`70.9% → 90.9%`* | *`0.00578`* | *`0.052%`* | *`0 / 0`* | *`31.8m`* | *`175,610 MiB` (`171.5 GiB`)* |

---

## 3. Five-Window Calibration & `Frozen-Input` KL Drift Trajectory (`evidence/03-nvfp4-selective-sq/run/calibration.jsonl`)

*(Frozen probe locked at Step 1: `64` rows across `8` sequences, `digest = d3ea736bd9df5023`, strictly observational.)*

| Step (`opt`) | `select_kl` #1 Winner | Online `heldout_kl` (`Δ%`) | Online `heldout_l2` (`Δ%`) | Gate Decision | **Frozen Uncal (`S=1`) KL** | **Frozen Current KL** | **Frozen Cand KL** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 1 (`1`)** | `only_L3:power_of_two@a0.5` | `0.004092 → 0.002852` (**`-30.30%`**) | `0.0891 → 0.0766` (`-14.00%`) | **Applied** | `0.005083` | `0.005083` | **`0.004040` (`-20.51%`)** |
| **Step 11 (`10`)** | `only_L34:continuous@a0.5` | `0.008378 → 0.008794` (`+4.97%`) | `0.0685 → 0.0811` (`+18.35%`) | Rejected | **`0.004597`** | `0.004878` | — |
| **Step 23 (`20`)** | `only_L9:power_of_two@a0.25` | `0.023980 → 0.020778` (**`-13.35%`**) | `0.0632 → 0.0625` (`-1.14%`) | **Applied** | **`0.007204`** | `0.008587` | `0.009110` (`+6.08%`) |
| **Step 41 (`30`)** | `all_fitted:power_of_two@a0.25` | `0.004169 → 0.006347` (`+52.25%`) | `0.0727 → 0.2141` (`+194.6%`) | Rejected | **`0.012809`** | **`0.028651` (`2.24× S=1`!)** | — |
| **Step 58 (`40`)** | `only_L6:continuous@a0.5` | `0.008168 → 0.008752` (`+7.15%`) | `0.1128 → 0.1265` (`+12.15%`) | Rejected | **`0.007153`** | **`0.012293` (`1.72× S=1`!)** | — |

---

## 4. Concrete Design Improvements Directly Motivated by This Run

1. **Eliminate the One-Way Ratchet (`reset_to_unit` & `revert_L*` candidates)**: Always enter `reset_to_unit` (`S=1` across all layers) and per-layer `revert_L*` (resetting an already-active non-unit layer back to `1.0`) into the `select_kl` candidate pool so stale SmoothQuant factors can be automatically rolled back whenever RL weight updates make `S=1` superior.
2. **Larger Held-Out Sample Size / Variance Control for 4-bit Gating**: Under `NVFP4`, token-level `KL` variance is `5×–10×` higher than `MXFP8`; increasing `max_rows` (e.g., `512`, giving `128+` `select` and `128+` `heldout` rows across more prompt groups) or requiring improvement on both online `heldout` and a rolling validation buffer will prevent Step-23-style small-split overfitting (`-13.35%` online vs. `+6.08%` frozen).
3. **Test `NVFP4 + Hadamard` (stateless, zero aging!) & Full-Model `NVFP4` Scope**: Because fixed orthogonal Hadamard rotation is input-independent, it cannot suffer from SmoothQuant factor aging; testing `NVFP4 + Hadamard` alongside rollback-enabled `Selective SQ [KL]` (and expanding `NVFP4` scope beyond 12 `mlp.down_proj` layers to all 36 layers / attention projections) is the direct next step.

---

## 5. Archived Evidence & Shutdown Verification

- [comparison-summary.json](evidence/comparison-summary.json) & [comparison-summary.md](evidence/comparison-summary.md)
- [suite_manifest.json](evidence/suite_manifest.json) (source revision `5e1bfe4`, archive SHA256 `3a7b6e74feb298b0aa4bcc0f39fc09247484341cace90b4038f02e8682ea87c4`)
- [report-nvfp4-selective-sq.html](report-nvfp4-selective-sq.html) — standalone interactive calibration dashboard (`0` schema warnings in `viewer.load_report`)
- [03-nvfp4-selective-sq/run/calibration.jsonl](evidence/03-nvfp4-selective-sq/run/calibration.jsonl), [eval.jsonl](evidence/03-nvfp4-selective-sq/run/eval.jsonl), [metrics.jsonl](evidence/03-nvfp4-selective-sq/run/metrics.jsonl)
- [01-direct-nvfp4/run/eval.jsonl](evidence/01-direct-nvfp4/run/eval.jsonl), [metrics.jsonl](evidence/01-direct-nvfp4/run/metrics.jsonl)
- Cloud shutdown verified: Pod `pc0szmta433w90` deleted immediately after SHA256 check (`pods = []`, `network-volumes = []`, `\$0.00/hr`).
