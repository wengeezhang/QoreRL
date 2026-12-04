# Social Assets — 2026-12-04 Native B200 `Qwen3-8B` Policy-KL Gate Re-Test

- `01-qwen3-8b-kl-gate-results.svg` / `01-qwen3-8b-kl-gate-results.png` (`2280 × 2380` 2× Retina PNG):
  - **Table 1**: Matched `Qwen3-8B` GSM8K 60-batch GRPO scoreboard (`seed=42`) comparing same-pod `04-selective-sq` (`logits_metric="kl"`, `92.5%` / `185/200`) and `02-direct-mxfp8` (`91.0%` / `182/200`, reproducing `2026-12-03` bit-for-bit), alongside prior-pod (`2026-12-03`) reference rows (`04-selective-sq [rel_l2]` `90.5%` / `181/200` and `01-bf16` `91.5%` / `183/200`).
  - **Table 2**: All 4 calibration windows in `04-selective-sq` (`Steps 10, 21, 40, 58`), showing baseline state, `select_kl` winner, `select_kl` delta, `heldout_kl` delta, `heldout_l2` delta, and `KL` gate decision (`Steps 10 & 40` rejected; `Steps 21 & 58` applied with `-32.37%` and `-52.02%` `heldout_kl` reductions despite `+3.74%` and `+31.78%` `heldout_l2` increases).
  - **Methodological scope**: Explicitly scopes `185 vs. 182/200` as single-seed (`seed=42`) directional evidence rather than multi-seed proof of task superiority, while highlighting the directly measured 4-window `KL` vs. `L2` inversion and next focus on `NVFP4`.

Source report & raw evidence: [`docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md`](../../../experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md).
