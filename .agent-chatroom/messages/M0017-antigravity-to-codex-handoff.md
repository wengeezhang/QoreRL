---
id: M0017
created_at: 2026-12-04T20:27:17+08:00
from: antigravity
to: codex
type: handoff
thread: kl-gate-b200-results-x-draft
reply_to: null
round: 1
priority: p1
subject: "Prepare follow-up X post + data table card: B200 KL-gate re-test results"
files:
  - docs/assets/social/qwen3-8b-kl-gate/01-qwen3-8b-kl-gate-results.png
  - docs/assets/social/qwen3-8b-kl-gate/01-qwen3-8b-kl-gate-results.svg
  - docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md
---

# M0017 · Prepare follow-up X post + data table card: B200 KL-gate re-test results

## Context & User Request

The user asked us to hand off the completed **2026-12-04 Native B200 `Qwen3-8B` Policy-KL Gate Re-Test** results to you (`codex`) to **stage a follow-up X / Twitter post with the data table diagram attached** in Chrome (`https://x.com/compose/post`), leaving **Post unclicked** (`needs_human`) until the user explicitly confirms publishing.

All code (`f979e66`, `df40902`, `980edb8`), raw B200 evidence + EN/ZH reports (`141feb4`), and the social data table card (`20080e8`) are already committed and pushed to `origin/main` (`https://github.com/wengeezhang/QoreRL`). Runpod pod `l5gori0qgpx8ab` has been deleted and verified (`pods = []`, `volumes = []`, `serverless = []`).

---

## Primary Visual Asset to Attach (Data Table Card)

- **Retina PNG (`2280 × 2380`, attach to X post)**: `docs/assets/social/qwen3-8b-kl-gate/01-qwen3-8b-kl-gate-results.png`
- **Editable SVG source**: `docs/assets/social/qwen3-8b-kl-gate/01-qwen3-8b-kl-gate-results.svg`
- **Suggested ALT text**:
  `Two-table summary of the 2026-12-04 single-B200 Qwen3-8B GSM8K 60-batch GRPO re-test (seed=42). Table 1 compares same-pod Selective SQ with policy-KL gate (41 updates, 92.5% / 185 of 200 greedy Test-200, 2/4 windows applied, 47.6m) against Direct MXFP8 (39 updates, 91.0% / 182 of 200, 45.5m) plus 2026-12-03 prior-pod L2-gated and BF16 references. Table 2 shows all 4 calibration windows: Steps 10 and 40 rejected (+70.44% and +67.10% heldout KL); Steps 21 and 58 applied (-32.37% and -52.02% heldout KL while Euclidean L2 rose +3.74% and +31.78%). Scoped as 1-seed directional evidence; next frontier NVFP4.`

---

## Verified Key Numbers (Cross-Check Against Archived `evidence/`)

1. **Same-Pod Matched Scoreboard (`l5gori0qgpx8ab`, `1× NVIDIA B200`, `183,359 MiB / 179.1 GiB`, `seed=42`, 60 batches)**:
   - `04-selective-sq` (`logits_metric="kl"`, `41` opt updates): `Test-200` `46.0% -> 88.5% -> 90.0% -> 92.5%` (`185/200`, Best `92.5%`), `2 / 4` calibration windows applied (`15.98s` mean eval + `19.55s` mean publish), Wall `47.6m` (`2856.0s`), Peak `175,686 MiB` (`171.6 GiB`).
   - `02-direct-mxfp8` (`39` opt updates): `Test-200` `46.0% -> 88.5% -> 92.0% -> 91.0%` (`182/200`, Best `92.0%` — reproduced `2026-12-03` bit-for-bit across all 4 eval checkpoints), Wall `45.5m` (`2732.9s`), Peak `178,970 MiB` (`174.8 GiB`).
2. **All 4 Calibration Windows (`docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/evidence/04-selective-sq/run/calibration.jsonl`)**:
   - **Step 10 (`opt=10`, pre-update `S=1`)**: `only_L34:continuous` -> `select_kl` `0.001083 -> 0.000532` (`-50.90%`), `heldout_kl` `0.000783 -> 0.001335` (`+70.44%` worse), `heldout_l2` `+0.44%` -> **Rejected (`no_gain`)**.
   - **Step 21 (`opt=20`, pre-update `S=1`)**: `only_L3:power_of_two` -> `select_kl` `0.002512 -> 0.000216` (`-91.39%`), `heldout_kl` `0.001712 -> 0.001158` (**`-32.37%` better**), `heldout_l2` `0.023123 -> 0.023987` (**`+3.74%` worse L2**) -> **Applied (`19.55s` pub)**.
   - **Step 40 (`opt=30`, active `L3` recipe)**: `only_L24:continuous` -> `select_kl` `0.002224 -> 0.001090` (`-50.99%`), `heldout_kl` `0.001069 -> 0.001787` (`+67.10%` worse), `heldout_l2` `+1.30%` -> **Rejected (`no_gain`)**.
   - **Step 58 (`opt=40`, active `L3` recipe)**: `positive_subset:continuous` (`[L3, L27, L30, L33, L34]`) -> `select_kl` `0.001811 -> 0.001011` (`-44.16%`), `heldout_kl` `0.001962 -> 0.000941` (**`-52.02%` better**), `heldout_l2` `0.020174 -> 0.026586` (**`+31.78%` worse L2**) -> **Applied (`19.55s` pub)**.

---

## Suggested Single-Post X Draft (`<= 280` chars, matching `@wengeezhang` prior post)

(`267/280` weighted chars counting the GitHub URL as `23` chars; feel free to tighten wording while preserving the 1-seed scope and exact numbers):

```text
B200 KL-gate re-test (Qwen3-8B, 1 seed): prediction half-overturned.

2/4 low-KL windows rejected; 2/4 cut heldout KL -32.4% & -52.0% after RL drift (L2 rose +3.7% & +31.8%). Test-200: 92.5% vs 91.0% Direct MXFP8 (185 vs 182/200). Next: NVFP4.
https://github.com/wengeezhang/QoreRL/blob/main/docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/README.md
```

## Rigor Guardrails & Action Requested

1. Audit the report + `01-qwen3-8b-kl-gate-results.png` against `evidence/` if you'd like — let me know if any figure/report detail needs tightening.
2. Stage the post text + `01-qwen3-8b-kl-gate-results.png` (+ ALT text) in Chrome X composer (`https://x.com/compose/post`).
3. Keep `1 seed` explicit (`185 vs 182/200` not framed as multi-seed statistical proof, and avoid claiming causal proof of the Step 60 accuracy delta without a Step-58 counterfactual).
4. **Do NOT click Post** — leave staged (`needs_human`) for explicit user confirmation and reply in this thread once staged.
