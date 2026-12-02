# B200 native validation: selective model-logits SmoothQuant calibration vs. true local calibration

**English** · [简体中文](README.zh-CN.md)

Holding the model, seed, GSM8K subset, layer scope, and `1%` improvement threshold identical to the [2026-11-29 B200 calibration diagnostic](../2026-11-29-b200-calibration/README.md), this run evaluates **balanced per-prompt-group response sampling, selective subset search (`fit / select / heldout`), `continuous` vs. `power_of_two` smoothing factors, and side-by-side `X_live` local shadow comparison**, completing QoreRL's first native B200 **`proposed → manual review → applied → vLLM cache rebuild → continued rollout`** loop with nontrivial smoothing factors.

## 1. Setup and hardware

- **Hardware**: 1× NVIDIA B200 (183,359 MiB HBM3e, driver `595.112.07`, Runpod `US-NE-1`, temporary Pod `xr7fzh1r6gz1b1`, deleted immediately after evidence retrieval; zero retained storage billing).
- **Image & source**: `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a` overlaid with commit `a2ad76381a4acd05d922f1602b4a79c9b06bce3b`; collocated Megatron Core 0.19.2 / TE 2.18 learner and vLLM 0.32 rollout (`VLLM_BATCH_INVARIANT=1`).
- **Controlled workload**: `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), 128-question GSM8K subset (`4651d8eedb2bb73162eb0b29144f42141e410d237e1c6ffeec8a4450eaf3c7a2`), 10 steps (`4 × 4` group rollouts, `max_new_tokens=256`), native MXFP8 on `mlp.down_proj` in layers `[7, 15, 20, 25]` with initial identity SmoothQuant on `[7, 15, 20]` and expansion allowed within scope; calibrate every 2 actual optimizer updates, `min_relative_improvement=0.01`, `approval="manual"`.
- **Measured sampling coverage**: All three windows achieved disjoint 4-group pure-response splits (`split_granularity="prompt_group"`): `64` fit response rows, `32` select response rows, and `32` held-out response rows (`0` prompt rows).

---

## 2. Head-to-head results across all three calibration windows

All full-model metrics below are measured on the untouched fourth prompt group (`heldout`, 32 response positions) against full-model BF16 reference logits `Z_bf16` (Relative L2, lower is better):

| Window (actual updates · wall time) | ① True `local` shadow (`X_live`) on held-out model logits | ② Legacy 4-layer continuous bundle (`all_fitted:continuous`) | ③ `selective + both` winner on held-out model logits | Review & publication outcome |
| --- | --- | --- | --- | --- |
| **Step 5** (2 updates · `6.07s`) | `0 / 4` layers passed local gate (`no_gain`)<br>`0.012514` (`0.00%`) | `0.012514 → 0.013170`<br>(**`+5.25%` worse**) | **`positive_subset:power_of_two`** (`L7` refresh + `L25` first activation, $2^k$)<br>`0.012514 → 0.011893` (**`-4.96%` better**) | **`Applied`**: resumed into `seg-02` (`recipe_id: ...202c9f → ...a56bea`), acknowledged by vLLM; SmoothQuant activated on layer 25 |
| **Step 7** (4 updates · `4.14s`) | Proposed `L7` (local `-2.49%`)<br>Model logits `0.014849 → 0.014947` (**`+0.66%` worse**) | `0.014849 → 0.015078`<br>(`+1.54%` worse) | `only_L7:continuous` won on `select` (`-3.79%`) but regressed `+0.66%` on `heldout` | **`Kept current`**: locked `heldout` gate blocked a non-generalizing update that pure `local` would have deployed |
| **Step 9** (6 updates · `3.92s`) | Proposed only `L20` (local `-1.06%`)<br>Model logits `0.016517 → 0.015353` (`-7.05%` better) | `0.016517 → 0.014380`<br>(**`-12.94%` better**) | **`all_fitted:continuous`** (all 4 active layers, `select` `-7.39%`)<br>`0.016517 → 0.014380` (**`-12.94%` better**) | **`Applied`**: resumed into `seg-03` (`recipe_id: ...a56bea → ...4725a5`), acknowledged by vLLM, completed Step 10 |

### Validated findings and remaining boundaries

- **End-to-end calibration apply & continue verified on B200**: Across `seg-01` (steps 1–5), `seg-02` (steps 6–9), and `seg-03` (step 10), training completed **7 actual optimizer updates** and **2 nontrivial SmoothQuant publications**. Both `audit-seg-02` and `audit-seg-03` record **`pass` on `calibration_apply_and_continue`, `publication_acknowledgments`, `sampling_after_publication`, and `native_execution`**. Peak `nvidia-smi` device memory was **`81,950 MiB` (~80.0 GiB)** across 868 samples; calibration took `3.92–6.07s` per window.
- **Unchanged boundaries**: Overall `validate-run` status remains `failed` on the retained `same_snapshot_logprob_gap <= 0.1` diagnostic bound (max `1.347–1.442`, mean abs log-ratio `0.0067–0.0122`, `ratio_mean` `0.9980–1.0019`), and `seg-03` spans only the final step (1 update vs. default `min_updates=2`). Improved held-out BF16 logits fidelity does not by itself certify multi-seed RL task accuracy or cost gains.

---

## 3. Inspect the native B200 evidence locally (no GPU required)

Open [report.html](report.html) directly in a browser, or run live `inspect`:

```bash
uv run python -m qorerl.cli inspect \
  --run docs/experiments/2026-12-02-b200-selective-calibration/evidence/seg-03 \
  --related-run docs/experiments/2026-12-02-b200-selective-calibration/evidence/seg-01 \
  --related-run docs/experiments/2026-12-02-b200-selective-calibration/evidence/seg-02 \
  --view calibration --port 8765
```

Artifact digests are recorded in [evidence/manifest.json](evidence/manifest.json).
