# 2026-12-04 Native B200 `Qwen3-8B` Policy-KL Gate Re-Test (`Direct MXFP8` vs. `Selective SQ [KL]`)

**English** · [简体中文](README.zh-CN.md) · [Prior 4-Arm L2-Gate Run (`2026-12-03`)](../2026-12-03-b200-qwen3-8b-4arms/README.md) · [Standalone KL Calibration Dashboard](report-selective-sq-kl.html)

![2026-12-04 B200 Qwen3-8B Policy-KL Gate Re-Test Summary](../../assets/social/qwen3-8b-kl-gate/01-qwen3-8b-kl-gate-results.svg)

---

## 1. Purpose & Pre-Run Prediction vs. Observed Outcome

In the [2026-12-03 4-arm `Qwen3-8B` run](../2026-12-03-b200-qwen3-8b-4arms/README.md), `selective_sq` ranked candidates and gated updates using full-vocabulary Euclidean `Relative L2` (`V = 151,936`), which moved opposite to softmax policy `KL(P_bf16 || P_cand)` in both accepted windows (`-16.71%` L2 vs. `+95.2%` KL at Step 10; `-1.78%` L2 vs. `+54.9%` KL at Step 21) and finished at `90.5%` (`181/200`) vs. `Direct MXFP8` `91.0%` (`182/200`).

After switching both `select`-split ranking and `heldout`-split gating to softmax policy **`KL(P_bf16 || P_cand)`** (`logits_metric="kl"`, commits `f979e66` / `df40902` / `980edb8`), we ran a matched same-pod comparison on a single NVIDIA B200 (`l5gori0qgpx8ab`, `183,359 MiB` / `179.1 GiB` total VRAM, `seed=42`, identical GSM8K `train-512` & `test-200` SHA256 digests).

- **Pre-run prediction**: Because Step 10's pre-update `KL` on scoped `MXFP8` was only `0.000783` nats/token, we predicted that `KL` gating would likely reject most or all calibration windows (`~0/4` applied).
- **Actual B200 result (partially confirming, partially falsifying our prediction)**:
  1. **Confirmed when `KL` was already low (`Steps 10 & 40` rejected)**: At Step 10 (`0.000783` baseline KL) and Step 40 (`0.001069` active-recipe KL), `select_kl` winners regressed on `heldout_kl` (`+70.44%` and `+67.10%`) and were **cleanly rejected** (`no_gain`), avoiding the Step 10 regression seen under `L2` gating (`Step 20` Test-200 stayed at `88.5%`, `177/200`, vs. `84.5%` yesterday).
  2. **Higher `KL` on later windows & genuine `KL` wins (`Steps 21 & 58` applied)**: At Steps 21 and 58 (where both updated policy weights and fresh per-window rollout tokens vary relative to Step 10, so pure weight-drift causality is not isolated), baseline `heldout_kl` against `BF16` stood higher (`0.001712` at Step 21; `0.001962` at Step 58). At those two windows, `KL`-ranked search found updates that substantially reduced out-of-sample `heldout_kl` (**`-32.37%`** at Step 21 via `only_L3:power_of_two`; **`-52.02%`** at Step 58 via 5-layer `positive_subset:continuous`) — **even though both updates increased Euclidean `heldout_l2` (`+3.74%` and `+31.78%`) and would have been rejected by an `L2` gate**.
  3. **End-to-end Test-200 (`seed=42`, 1 seed)**: Matched same-pod `direct_mxfp8` matched all four `Test-200` checkpoint scores from yesterday (`46.0% → 88.5% → 92.0% → 91.0%`, `182/200`), while `KL`-gated `selective_sq` reached **`92.5%` (`185/200`)** at Step 60 (`46.0% → 88.5% → 90.0% → 92.5%`).

> [!IMPORTANT]
> **Methodological Scope (`1 seed`, `200` greedy test items)**: While `185/200` (`92.5%`) vs. `182/200` (`91.0%` on matched `direct_mxfp8`) and `181/200` (`90.5%` on prior `L2`-gated `selective_sq`) is an encouraging directional improvement, a 3–4 item difference on a single 200-question greedy split does not by itself establish statistically significant task superiority across seeds. What *is* directly established with zero ambiguity is the **mechanistic calibration behavior**: `KL` selection + gating eliminated `KL`-worsening updates and surfaced genuine out-of-sample `KL`-reducing updates (`-32.37%`, `-52.02%`) whose Euclidean `L2` moved in the opposite direction (`+3.74%`, `+31.78%`).

---

## 2. Same-Pod Matched Scoreboard (`1× B200`, `Qwen/Qwen3-8B`, 60 Batches, `seed=42`)

*(Prior `2026-12-03` matched-seed `bf16` and `selective_sq [L2]` rows included below for reference; `direct_mxfp8` reproduced bit-for-bit across both pods.)*

| Arm (`Qwen3-8B`, 36L) | Gate Metric | Opt Updates | Test-200 (`0 → 20 → 40 → 60`) | Final (`Best`) | Train Reward (`First 20 → Last 20`) | Mean `\|Δlog p\|` | Mean Clip % | Calib Applied (`Eval s` + `Pub s`) | Wall Time | Peak GPU VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`02-direct-mxfp8` (this pod)** | — | `39` | `46.0 → 88.5 → 92.0 → 91.0%` | `91.0%` (`92.0%`) | `71.1% → 92.3%` | `0.00975` | `0.099%` | `0 / 0` | `45.5m` | `178,970 MiB` (`174.8 GiB`) |
| **`04-selective-sq` (this pod, `KL`)** | **`kl`** | `41` | `46.0 → 88.5 → 90.0 → 92.5%` | **`92.5%` (`92.5%`)** | `71.1% → 91.6%` | `0.00989` | `0.105%` | **`2 / 4`** (`15.98s` + `19.55s`) | `47.6m` | `175,686 MiB` (`171.6 GiB`) |
| *Ref (`2026-12-03`): `04-selective-sq` (`L2`)* | *`relative_l2`* | *`41`* | *`46.0 → 84.5 → 91.0 → 90.5%`* | *`90.5%` (`91.0%`)* | *`71.1% → 91.9%`* | *`0.00932`* | *`0.104%`* | *`2 / 4` (`6.19s` + `~14.8s`)* | *`60.7m`* | *`175,688 MiB` (`171.6 GiB`)* |
| *Ref (`2026-12-03`): `01-bf16`* | — | *`37`* | *`42.5 → 85.5 → 91.0 → 91.5%`* | *`91.5%` (`91.5%`)* | *`70.9% → 90.9%`* | *`0.00578`* | *`0.052%`* | *`0 / 0`* | *`31.8m`* | *`175,610 MiB` (`171.5 GiB`)* |

*(Note: skipping the ~98 GB `learner.pt` checkpoint write on auto-approved calibration boundaries in commit `980edb8` reduced total `suite` disk usage to `26 MB` and brought `selective_sq` wall time to `47.6m`, within `2.1m` of `direct_mxfp8` `45.5m` on the same MooseFS-backed pod.)*

---

## 3. Four-Window `KL` vs. `Relative L2` Breakdown (`evidence/04-selective-sq/run/calibration.jsonl`)

| Window & Baseline State | `select_kl` Winner (Layers) | `select` `KL` (`Δ%`) | `heldout` `KL(P_bf16 \|\| P_cand)` (`Δ%`) | `heldout` `Relative L2` (`Δ%`) | `local_shadow` `heldout` `KL` | `KL` Gate Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Step 10 (`opt=10`)**<br>Pre-update baseline (`S=1`) | `only_L34:continuous`<br>(`[L34]`) | `0.001083 → 0.000532`<br>(`-50.90%`) | `0.000783 → 0.001335`<br>(**`+70.44%` worse**) | `0.027792 → 0.027915`<br>(`+0.44%`) | `0.001034`<br>(`+32.0%` worse) | **Rejected** (`no_gain`) |
| **Step 21 (`opt=20`)**<br>Pre-update baseline (`S=1`) | `only_L3:power_of_two`<br>(`[L3]`) | `0.002512 → 0.000216`<br>(`-91.39%`) | **`0.001712 → 0.001158`**<br>(**`-32.37%` better**) | `0.023123 → 0.023987`<br>(**`+3.74%` worse L2**) | `0.002637`<br>(`+54.0%` worse) | **Applied** (`19.55s` pub) |
| **Step 40 (`opt=30`)**<br>Active recipe (`L3` updated) | `only_L24:continuous`<br>(`[L24]`) | `0.002224 → 0.001090`<br>(`-50.99%`) | `0.001069 → 0.001787`<br>(**`+67.10%` worse**) | `0.021090 → 0.021363`<br>(`+1.30%`) | `0.000724`<br>(`select_kl` `+46.5%` worse) | **Rejected** (`no_gain`) |
| **Step 58 (`opt=40`)**<br>Active recipe (`L3` updated) | `positive_subset:continuous`<br>(`[L3, L27, L30, L33, L34]`) | `0.001811 → 0.001011`<br>(`-44.16%`) | **`0.001962 → 0.000941`**<br>(**`-52.02%` better**) | `0.020174 → 0.026586`<br>(**`+31.78%` worse L2**) | `0.001657`<br>(`-15.5%` vs `-52.0%`) | **Applied** (`19.55s` pub) |

### Key Mechanistic Takeaways

1. **Exact mirror-image proof of the `L2` vs. `KL` mismatch**:
   - Under `L2` gating yesterday, accepted updates decreased `heldout_l2` (`-16.71%`, `-1.78%`) while **increasing `heldout_kl` (`+95.2%`, `+54.9%`)**.
   - Under `KL` gating today, both accepted updates **decreased `heldout_kl` (`-32.37%`, `-52.02%`)** while **increasing `heldout_l2` (`+3.74%`, `+31.78%`)** — and at Step 58, hypothetical `select_l2` #1 (`only_L6:power_of_two`, `select_l2 = 0.016613`) would have worsened `select_kl` (`0.001811 → 0.001972`).
2. **Higher `KL` on later windows during online RL on `MXFP8`**:
   - While Step 10 measured `0.000783` `heldout_kl`, Steps 21 and 58 measured `0.001712` and `0.001962` (reflecting the combined effect of updated RL weights and fresh per-window rollout samples; pure weight-drift vs. input-shift causality is not isolated without frozen-input cross-evaluation). That gave `KL`-guided selective calibration meaningful headroom on those windows before moving our next experiment to **`NVFP4`** (`block-16` `E2M1` + two-level `E4M3 × FP32` scaling).

---

## 4. Archived Evidence Index

- [comparison-summary.json](evidence/comparison-summary.json) & [comparison-summary.md](evidence/comparison-summary.md)
- [suite_manifest.json](evidence/suite_manifest.json) (source revision `980edb8`, archive SHA256 `bbf3c07bdf93cba58806ea71e045ee4c01a081a7ad6fb4a38f3978439e282f10`)
- [report-selective-sq-kl.html](report-selective-sq-kl.html) — standalone interactive calibration viewer for `04-selective-sq` (`logits_metric="kl"`)
- [04-selective-sq/run/calibration.jsonl](evidence/04-selective-sq/run/calibration.jsonl), [eval.jsonl](evidence/04-selective-sq/run/eval.jsonl), [metrics.jsonl](evidence/04-selective-sq/run/metrics.jsonl), [publications.jsonl](evidence/04-selective-sq/run/publications.jsonl)
- [02-direct-mxfp8/run/eval.jsonl](evidence/02-direct-mxfp8/run/eval.jsonl), [metrics.jsonl](evidence/02-direct-mxfp8/run/metrics.jsonl)
- Cloud shutdown verified: Pod `l5gori0qgpx8ab` deleted immediately after SHA256 check (`pods = []`, `volumes = []`, `serverless = []`).
