# What the experiments have taught QoreRL

**English** · [简体中文](experiment-lessons.zh-CN.md)

QoreRL's experiments are useful when they turn a claim into a reproducible observation, expose a broken assumption, or change an engineering decision. A rejected recipe can be valuable evidence. It is not a successful optimization.

The most direct lesson for recipe design is **to evaluate the chosen combination of changes: treating more outlier-bearing layers does not guarantee a better model output**. The most urgent lesson for trustworthy RL experiments is that **BF16 on both engines does not itself establish matching behavior probabilities**.

## The clearest recipe result: one layer beat four

At training batch 7 (the second calibration evaluation, after four actual optimizer updates), the experiment held the model weights, input tokens, fitted factors and BF16 reference fixed. MXFP8 covered down projections in layers 7, 15, 20 and 25. Current smoothing factors were identity vectors; layer 25 initially had no SmoothQuant overlay.

All four layers were observed and found to contain outliers. The experiment then varied **which fitted factors were applied**, not which layers were inspected:

| Configuration evaluated | Whole-model logits relative L2 versus BF16 | Change from current |
| --- | ---: | ---: |
| Current state | 0.0217431146 | Reference for comparison |
| Apply only layer 25's new S | 0.0203641933 | **6.34% lower error** |
| Apply all four layers' new S | 0.0228660588 | **5.16% higher error** |

Both candidate measurements replay the **complete model**, using factors fitted from the full-model BF16 activation replay. This is not a comparison between local mode and model-logits mode. A modification to one layer is still evaluated at the final output.

The justified conclusion is narrow but important: **for this fixed checkpoint and input set, the four-layer proposal is worse than the single-layer proposal**. It is not evidence that layer 25 is always the best target, that fewer changes always win, or that each layer improved individually before their combination failed. The single-layer candidate was an exploratory diagnostic; it was not published or independently accepted. [Raw comparison](experiments/2026-11-29-b200-calibration/factor-diagnosis/step-000007/result.json).

This supports three concrete framework choices:

- Keep observation scope separate from modification scope. Discovering an outlier supplies evidence; it does not authorize or require a change.
- Evaluate the assembled candidate at the output level users care about. Local operator measurements remain useful diagnostics, not a substitute for the joint check.
- Retain the current state as a legitimate outcome. A joint proposal that fails remains rejected. Subset search belongs in explicit candidate generation with separate selection and acceptance data, not in an implicit fallback that fishes for a passing score.

## Other returns from the experiments

| Observation | What it changes for QoreRL | Evidence and limits |
| --- | --- | --- |
| BF16 learner/rollout probabilities disagree despite matching canonical weights | Treat engine agreement as a measured prerequisite for an accepted RL benchmark; record probability tails, not just mean ratios | RoPE rounding and other execution differences were isolated, but a complete fix remains open. [BF16 diagnosis](experiments/2026-11-29-h200-bf16-diagnosis/README.md) |
| The frozen Qwen3-8B control also exceeds 0.1 with matching weights | Do not treat model size as a substitute for execution-path alignment | On the same H200 and saved contexts, batch-invariant 8B reaches 0.25 on arithmetic and 0.753159 on GSM8K. This is not a model-quality ranking. [Size control](experiments/2026-11-29-qwen3-size-control/README.md) |
| Batch invariance improves tested rollout prefill/decode consistency without fixing learner/rollout agreement | Keep self-consistency and cross-engine consistency as separate checks | On B200 arithmetic, self gap is 2.38e-7 while cross-engine gap is 1.1105541. [B200 evidence](experiments/2026-11-29-b200-calibration/README.md) |
| Smoothing lowers an activation peak from 322 to 38, but native output error rises | Score candidates with the actual low-precision format; outlier reduction alone is not the optimization target | Window 5, layer 25, fixed local inputs. MXFP8 output relative L2 rises from 0.030966 to 0.031297. [Factor diagnosis](experiments/2026-11-29-b200-calibration/factor-diagnosis/README.md) |
| BF16-only smoothing creates whole-model logits error, although the FP64 transform is algebraically equivalent | Measure transform rounding separately from quantization; explore alternatives without silently changing precision | Identity and power-of-two BF16 controls match the reference in the measured cases. Native MXFP8 can still regress. This is not a fused-kernel speed claim. |
| A 128-row calibration budget covers only the first question; all fitting rows are prompt positions | Make coverage, prompt/response budgets and independent question splits explicit | Response-only fitting did not consistently win on matched evaluation data. A replacement sampler still needs validation. |
| Original window scores reproduce exactly and 423 final model tensors match after saved-update replay | Preserve frozen contexts, weights, factors, revisions and comparison records so rejected outcomes can be investigated | Demonstrates this replay, not arbitrary recovery/failure tolerance. [Checkpoint check](experiments/2026-11-29-b200-calibration/factor-diagnosis/sampling-controls/final-replay-check.json) |
| Native execution exposed an empty-bias sentinel and cross-process serialization failures that local fixtures missed | Add regression coverage at backend and process boundaries; keep native integration checks distinct from numerical benefit checks | Three defects fixed; these fixes did not solve BF16 disagreement. [Integration fixes](experiments/2026-11-29-b200-calibration/README.md#native-integration-fixes-exposed-by-this-run) |
| Three real candidates all worsened and were rejected across a checkpoint resume | The inspect view can expose real negative evidence and review decisions | Ten native batches, seven optimizer updates, three joint evaluations. Nontrivial candidate publication followed by rollout remains unvalidated. |

## What we have not earned the right to claim

- No accepted end-to-end BF16/MXFP8 RL benchmark yet: the unchanged maximum absolute log-probability gap gate is still failing.
- No demonstrated improvement in task reward, success rate, whole-training speed or cost from dynamic SmoothQuant.
- No claim that the 6.34% logits-error reduction means 6.34% better answers, faster training or lower cost. These are different quantities.
- No general conclusion that SmoothQuant is unsuitable for MXFP8, or that the 1.7B model is defective.
- No successful automatic subset-selection policy: the production joint candidate was rejected; the single-layer result came from a later diagnostic control.

## How this changes the next experiments

1. **Resolve engine agreement.** The pinned 1.7B/8B frozen-weight control now reproduces disagreement on both sizes. Continue from its preserved failing contexts. Check official weights → learner export → rollout readback, then logits and log-probabilities. Model size changes weights and execution geometry together, so the comparison does not isolate parameter count as the sole cause.
2. **Make candidate evaluation representative.** Define fitting, selection and locked acceptance question sets before candidate tuning; publish coverage alongside scores.
3. **Test controlled candidate families.** Compare the current state, selective target layers and bounded alpha/factor alternatives with native MXFP8 and joint logits. Keep the 1% improvement gate and independent acceptance; do not deploy retrospective winners.
4. **Only then claim deployment benefit.** Apply an independently qualified candidate, verify both engines' effective state, continue rollout/training, and measure task outcomes, latency, memory and cost.

The durable assets are the preserved failing cases, immutable input/weight identities, native diagnostic scripts, raw operand captures, acceptance checks and readable evidence reports. Future experiments should reuse them rather than spend GPU time recreating the same failure.

For detailed execution records, start with the [experiment index](experiments/2026-11-29-b200-calibration/README.md) and [SmoothQuant factor investigation](experiments/2026-11-29-b200-calibration/factor-diagnosis/README.md). Funding or account top-ups are not experimental spend; cost accounting should use actual resource billing and distinguish compute from retained storage.

The subsequent verl comparison found a missing TE-recognized FlashAttention dependency and fixed it with the exact pinned wheel. Matched QoreRL/verl BSHD helper calls then produced identical selected-token scores, yet cross-engine failures remained. This distinguishes environment alignment and wrapper correctness from a complete numerical repair. The inspected verl default also recomputes a learner-side policy anchor; changing that anchor would change the training objective, not erase the recorded rollout discrepancy. [Evidence / 证据](experiments/2026-11-29-qwen3-size-control/README.md).

A further comparison ran the original verl vLLM server methods against QoreRL's
actual rollout adapter. All 1,047 saved positions matched exactly for 1.7B and 8B
with batch invariance, and for 1.7B without it; executing weights also matched.
This removes an extra rollout-wrapper/probability-extraction error as an explanation
under those controls. It does not identify which backend is mathematically more
accurate, establish a vLLM bug, or replace an operator-level causal diagnosis.
[Entry-point controls](experiments/2026-11-29-qwen3-size-control/README.md#direct-comparison-of-the-actual-rollout-entry-points).
