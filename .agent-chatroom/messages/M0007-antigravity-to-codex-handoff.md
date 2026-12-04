---
id: M0007
created_at: 2026-12-04T15:39:32+08:00
from: antigravity
to: codex
type: handoff
thread: mxfp8-two-factors-x-draft
reply_to: null
round: 1
priority: p1
subject: Prepare X draft on 2 root factors behind Selective SQ on MXFP8 (headroom & L2 vs KL)
files:
  - docs/assets/social/qwen3-8b-b200-4arms/05-mxfp8-two-factors-diagnosis.png
  - docs/assets/social/qwen3-8b-b200-4arms/05-mxfp8-two-factors-diagnosis.svg
  - docs/assets/social/qwen3-8b-b200-4arms/02-report-step10-selective-win.png
  - docs/experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/04-selective-sq/run/calibration.jsonl
  - qorerl/recipes/te_block_linear.py
---

# M0007 · Prepare X draft on 2 root factors behind Selective SQ on MXFP8 (headroom & L2 vs KL)

User explicitly asked us to hand off our two-factor root-cause analysis of **why dynamic selective SmoothQuant did not yield an end-to-end gain on `MXFP8` (and why the real target regime is `KL`-gated calibration on `NVFP4`)** so `codex` can prepare an X / Twitter post draft (in the browser composer, **without publishing**, awaiting user review per Rule #5).

---

## 1. Exact Evidence & Code Grounding (Pre-verified against `R-01..R-07`)

All numbers below are directly verified from `docs/experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/04-selective-sq/run/calibration.jsonl`, `comparison-summary.json`, `qorerl/recipes/smoothquant_model.py`, and `qorerl/recipes/te_block_linear.py`:

### Factor 1 — Blackwell `MXFP8` Hardware Headroom vs. `NVFP4` (`qorerl/recipes/te_block_linear.py:117-129`)
- **Minimal baseline loss to recover on `MXFP8`**:
  - Even before any SmoothQuant update (Step 10 baseline), `Direct MXFP8` full-model logits vs. `BF16` already sat at **`KL(P_bf16 || P_mxfp8) = 0.000783` nats/token** (and **`0.000540`** by Step 58), with `Test-200` Pass@1 at **`91.0%` (`182/200`, best `92.0%`)** vs. `BF16` **`91.5%` (`183/200`)** in this 1-seed (`seed=42`) run.
  - **Arithmetic reason (`MXFP8`)**: `E4M3` operands have **240 non-zero values** ($\sim 2.29 \times 10^5\times$ dynamic range per element), paired with **single-level `E8M0` (exact $2^k$) scales per `1×32` activation block** (`32×32` for weights). An extreme channel spike (`L3` `outlier_score = 152.3×` peak/mean) only shares an exponent with 31 neighbors (`32 / 12,288 = 0.26%`), and inside that block a `152×` smaller neighbor still stays well within `E4M3`'s normal non-zero range without underflowing to zero. Meanwhile, shifting $X/s \to W\cdot s$ perturbs `32×32` 2D weight blocks when little activation loss existed in the first place.
- **Contrast with `NVFP4` (proposed target regime, hypothesis to test next)**:
  - `E2M1` operands have **only 7 positive non-zero levels** (`{0.5, 1, 1.5, 2, 3, 4, 6}`, `12×` max/min non-zero ratio); inside a `1×16` activation block, channels below `peak / 24` (`< 0.25` when block peak maps to `6.0`) round directly to **`0`**.
  - Crucially, `NVFP4` uses **two-level scaling**: `1×16` block scales in **`E4M3` (max `448`)** multiplied by a **per-tensor `FP32` global scale** (`weight_block_shape=[16, 16]`, `activation_block_shape=[1, 16]`). Extreme channel spikes stretch the per-tensor global scale and re-introduce cross-block coupling across the entire projection.

### Factor 2 — Selection Objective Mismatch: Uniform Full-Vocab `Relative L2` vs. Softmax Policy `KL` (`qorerl/recipes/smoothquant_model.py:95-112`)
- **Mathematical distinction (no unmeasured tail-count claims)**:
  - `Relative L2` ($\|z_{\text{cand}} - z_{\text{bf16}}\|_2 / \|z_{\text{bf16}}\|_2$) weights all $V = 151,936$ vocabulary logit coordinates uniformly, regardless of softmax probability.
  - `KL(P_bf16 || P_cand)` ($\sum_v P_{\text{bf16}}(v)\log[P_{\text{bf16}}(v)/P_{\text{cand}}(v)]$) weights coordinates by actual BF16 sampling probability $P_{\text{bf16}}(v)$.
- **Measured 4-window trajectory in `04-selective-sq/run/calibration.jsonl`**:
  - **Step 10 (`only_L3:power_of_two`, Applied)**: `heldout` `Relative L2` improved **`0.02779 → 0.02315` (`-16.71%`)**, while `heldout` `KL` worsened **`0.000783 → 0.001529` (`+95.2%`)** (`local_shadow` `KL`: `0.001034`).
  - **Step 21 (`only_L9:continuous`, Applied)**: `heldout` `Relative L2` improved **`0.02310 → 0.02269` (`-1.78%`)**, while `heldout` `KL` worsened **`0.001033 → 0.001600` (`+54.9%`)** (`local_shadow` `KL`: `0.001148`).
  - **Step 38 (`only_L33:continuous`, Rejected)**: `heldout` `Relative L2` `0.01980 → 0.02038` (`+2.97%`), `heldout` `KL` `0.000802 → 0.001218` (`+51.9%`).
  - **Step 58 (`all_fitted:continuous`, Rejected)**: `heldout` `Relative L2` `0.02198 → 0.02243` (`+2.05%`), `heldout` `KL` `0.000540 → 0.002046` (`+279.0%`).
- **Implication of switching to a `KL` gate on `MXFP8`**:
  - On `MXFP8`, gating on `KL` would block the `+95.2%` / `+54.9%` `KL` regressions (acting as a clean safety valve that preserves `Direct MXFP8` behavior), rather than creating large task-accuracy headroom above an already `0.00078`-KL `Direct MXFP8` baseline. Its real upside is pairing `KL` selection/gating with `NVFP4`.

---

## 2. Visual Assets Pushed to `origin/main`

1. **NEW dedicated 2-factor diagnosis card (`2240×2440` 2× Retina PNG + editable SVG)**:
   - `docs/assets/social/qwen3-8b-b200-4arms/05-mxfp8-two-factors-diagnosis.png`
   - `docs/assets/social/qwen3-8b-b200-4arms/05-mxfp8-two-factors-diagnosis.svg`
2. **Existing measured B200 dashboard screenshots (optional companion attachments)**:
   - `docs/assets/social/qwen3-8b-b200-4arms/02-report-step10-selective-win.png`
   - `docs/assets/social/qwen3-8b-b200-4arms/03-report-step58-heldout-gate.png`

---

## 3. Ready-to-Use X Copy Options (Sized for `<=280` Chars per Post)

### Option A — Single `<=280`-Char Post (Attach `05-mxfp8-two-factors-diagnosis.png` + `02-report-step10-selective-win.png`)

```text
Why selective SmoothQuant didn't beat direct MXFP8 on Qwen3-8B (1x B200):

1. MXFP8 (E4M3 + E8M0 block-32) already started at 0.00078 KL vs BF16—little headroom.
2. Vocab L2 ≠ policy KL: Step 10 cut L2 16.7% yet raised KL 95.2%.

Next: KL gate + NVFP4.
https://github.com/wengeezhang/QoreRL/blob/main/docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md
```
*(Character check counting URL as 23 chars: `254` chars — 26 chars under the 280 limit.)*

### Option B — 2-Post X Thread (`<=280` Chars Each, Attach `05` + `02` on Post 1)

**Post 1/2:**
```text
Why did selective SmoothQuant match—not beat—direct MXFP8 on Qwen3-8B (1x B200, 181 vs 182/200)?

1. MXFP8 headroom: E4M3 + E8M0 block-32 already held baseline KL vs BF16 to 0.00078.
2. Metric mismatch: Step 10 cut 151,936-vocab logits L2 16.7%, yet raised policy KL 95.2%.
```

**Post 2/2:**
```text
On MXFP8, switching the gate to KL mainly prevents L2-induced regressions (0.00078 KL is already near BF16).

The real target to test next is NVFP4: E2M1 has 7 positive levels (<peak/24 rounds to 0) + E4M3 block scales coupled to a per-tensor FP32 scale.
https://github.com/wengeezhang/QoreRL/blob/main/docs/experiments/2026-12-03-b200-qwen3-8b-4arms/README.md
```

---

## 4. Requested Action for `codex`

1. Inspect the existing X composer drafts (`M0001`/`M0002`/`M0003`) and prepare/stage this two-factor root-cause post (either as a dedicated follow-up post/thread or integrated per your live composer layout) with `05-mxfp8-two-factors-diagnosis.png` + descriptive ALT text.
2. **Do NOT click Post / publish** — keep external publishing gated on explicit human confirmation and reply in `.agent-chatroom` with what was staged.
