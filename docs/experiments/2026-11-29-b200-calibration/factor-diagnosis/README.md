# Why did the SmoothQuant candidates regress?

**English** · [简体中文](README.zh-CN.md)

The three rejections are reproducible. We found no reversed transform, wrong channel axis, accidental canonical-weight update, or stochastic-forward explanation in these controls. We did find an unrepresentative calibration split, substantial rounding from the BF16 smoothing transform, and candidate gains that depend on layers and evaluation contexts. **The evidence does not establish that SmoothQuant is universally unsuitable for MXFP8, or that changing alpha/sampling alone fixes this workload.** No diagnostic candidate was approved or published; the 1% improvement gate and 0.1 cross-engine log-probability gate are unchanged.

## BF16 engine agreement remains unresolved

Canonical learner and rollout weights matched exactly in the [frozen investigation](../../2026-11-29-bf16-logprob-diagnosis/README.md). [H200 operator captures](../../2026-11-29-h200-bf16-diagnosis/README.md) reproduce different RoPE rounding paths; residual/norm materialization affects the result; attention can differ on identical inputs. Batch invariance fixes the tested vLLM prefill/decode self-consistency, but none of the tested combinations passes the unchanged 0.1 cross-engine maximum log-probability gate on all frozen failures.

On B200, rollout self-consistency reaches a maximum gap of 2.3841858e-7 on the 162-token arithmetic replay, while learner-versus-rollout still reaches **1.1105541**. The separate native GSM8K BF16 run reaches **0.6161676**. These are different experiments, not before/after measurements on the same inputs. [Evidence](../README.md#what-is-causing-the-bf16-discrepancy).

Closing that investigation requires causal replacement of corresponding operations on the still-failing contexts, a minimal combined change that removes the final discrepancy, regression on arithmetic and GSM8K including prefill/decode/batching, and native BF16 acceptance at initial and updated weights. Whole-model FP32 is a diagnostic control, not BF16 acceptance. The SmoothQuant comparisons below are **within the learner**, so they neither depend on nor resolve learner/rollout agreement.

## Exact reproduction before ablation

Restore the post-batch-5 checkpoint and replay saved batches 6–10 without generating new trajectories. Both diagnostic passes reproduce the recorded loss, gradient norm and pre-update maximum log-ratio with zero differences. The second pass additionally compares the final checkpoint: **423 model tensors match bitwise**, and both runs report seven optimizer updates. [Update replay](update-replay.json), [final checkpoint comparison](sampling-controls/final-replay-check.json), [environment](sampling-controls/environment.json), [manifest](manifest.json).

| Batch | Current logits relative L2 | Original candidate relative L2 | Error increase |
| --- | ---: | ---: | ---: |
| 5 | 0.0189391582 | 0.0190974694 | 0.84% |
| 7 | 0.0217431146 | 0.0228660588 | 5.16% |
| 9 | 0.0230269556 | 0.0298471826 | 29.62% |

All six original values reproduce exactly. Repeated current forwards are bitwise equal; canonical projection weights and live recipe identity remain unchanged after each diagnostic window. Raw inputs, canonical weights and fitted S were saved this time; the original rejection logs did not retain those tensors. [Window 5](step-000005/result.json), [window 7](step-000007/result.json), [window 9](step-000009/result.json).

The first diagnostic pass completed all windows but its final checker incorrectly assumed every TE state-dict entry was a tensor. One entry is `None`. The checker was corrected and the second replay completed the checkpoint comparison; this was a diagnostic-tool error, not a calibration failure.

## 1. The transform is algebraically correct, but BF16 rounding is real

The implementation computes `X / S` and `W * S` along matching input channels, then casts both results back to BF16 before native MXFP8 quantization. FP64 evaluation of the same saved operands reproduces the original linear output to roughly 4e-17 relative L2. This rules out a sign/axis error on the measured operands; it does not make the BF16 transform numerically exact.

To isolate that rounding, replace only the four recipe linear kernels with `torch.nn.functional.linear`. Identity factors exactly match the full-model BF16 reference in all three windows, so the GEMM backend substitution itself introduces no observed difference in this control.

| Batch | Identity S, BF16 only | Fitted S, BF16 only | Power-of-two S, BF16 only |
| --- | ---: | ---: | ---: |
| 5 | 0 | 0.0136417135 | 0 |
| 7 | 0 | 0.0136202666 | 0 |
| 9 | 0 | 0.0163509803 | 0 |

These are complete logits relative L2 errors against BF16. With fixed local inputs, fitted-S BF16 output errors are about 0.27–0.31%; downstream computation changes the final logits further. Power-of-two factors preserve BF16 mantissas in the tested range and give an exact BF16-only control. They **also change the candidate**, so they are not an isolated repair of the original S. With MXFP8 enabled, power-of-two candidates still regress by 12.44% in window 9. Rounding is one mechanism, not a complete explanation; these error norms cannot be subtracted as independent contributions.

## 2. Smaller activation peaks do not imply better MXFP8 output

For window 5, layer 25's held-out activation maximum falls from **322 to 38**, yet activation quantization/dequantization relative L2 rises from **0.026324 to 0.026708**. The fixed-input native linear output error rises from **0.030966 to 0.031297**. Its weight block peak/mean median grows from 2.94 to 4.13. The transform successfully redistributes dynamic range, but this does not ensure a better quantized product.

SmoothQuant was introduced for W8A8 quantization. MXFP8 already gives each block of 32 E4M3 elements its own E8M0 power-of-two scale. A global channel-outlier score is therefore not the same objective as MXFP8 block quantization error or final logits similarity. This is a reason to evaluate the actual format, not proof that smoothing cannot help. [SmoothQuant paper](https://arxiv.org/abs/2211.10438), [NVIDIA MXFP8 description](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/mxfp8/mxfp8.html).

## 3. Layer selection and alpha matter; local improvements do not add up

In window 7, changing **only layer 25** reduces whole-model logits error from 0.0217431 to 0.0203642 (**6.34% improvement**); changing all four layers increases it to 0.0228661. On fixed BF16 local inputs, however, layer 25's own linear error rises from 0.0309832 to 0.0312819. Local error is a useful measurement, but does not predict the sign of the final-model change.

The exploratory alpha grid also has no universal winner. Alpha 0.25 improves window 5 by 2.85%; every tested alpha in `{0, 0.25, 0.5, 0.75, 1}` is worse than current in window 9. This is retrospective comparison on the same evaluation rows, **not independent validation or a proposal to select the best alpha on the acceptance set**.

## 4. Sampling is too narrow, but replacing it is not a proven fix

| Batch | First prompt length | Fitting rows: prompt / response | Held-out rows: prompt / response | Prompt groups covered |
| --- | ---: | ---: | ---: | ---: |
| 5 | 100 | 64 / 0 | 36 / 28 | 1 of 4 |
| 7 | 119 | 64 / 0 | 55 / 9 | 1 of 4 |
| 9 | 126 | 64 / 0 | 62 / 2 | 1 of 4 |

`_calibration_prefixes` counts prompt rows against the 128-row budget and consumes trajectories in order. The first sequence exhausts the budget in every window. `activation_windows` fits on the first half and evaluates on the second half. Deduplication separates identical contexts, but does not balance questions or reserve response rows. Window 9's evaluation is almost entirely prompt positions. [Coverage](sampling-coverage.json).

An exploratory response-only control uses four questions, 64 response-input rows each, with two questions for fitting and two different questions for evaluation. Alpha 0.5 improves the new evaluation by **4.28%, 5.09% and 5.35%** in the three windows. However, this simultaneously changes row budget, fitting data and evaluation data. It cannot establish which change caused the gain.

A follow-up fixes the evaluation to the **same 64 response-input rows from questions 3–4**, and holds each fit to 64 rows and alpha 0.5. Only the fitting data changes:

| Batch | Current | Original first-question prompt S | Two-question prompt S | Two-question response S |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.01307047 | 0.01354602 | 0.01269838 | 0.01343787 |
| 7 | 0.01446928 | 0.01296534 | 0.01432346 | 0.01436107 |
| 9 | 0.01409730 | 0.01412572 | 0.01470650 | 0.01436529 |

All entries are whole-model logits relative L2; lower is better. The same original window-7 S that failed the original comparison improves this response evaluation by **10.39%**. Response-only fitting is not uniformly better, and none of the three fits improves window 9 on this evaluation. This confirms sensitivity to fitting/evaluation coverage; it does not prove one replacement sampler is superior. The two-question prompt fit includes three shared initial contexts, so its 64 rows contain 61 distinct contexts. Response-input rows start after the prompt; the first response token's prediction position is not included. [Control 5](sampling-controls/step-000005/sampling-controls.json), [control 7](sampling-controls/step-000007/sampling-controls.json), [control 9](sampling-controls/step-000009/sampling-controls.json).

## What should change next?

1. Specify representative, independent fitting/selection/acceptance question groups, with explicit prompt/response budgets and reported coverage. Preserve a locked acceptance set before tuning candidates.
2. Evaluate candidate generation against native MXFP8 and joint logits. Include the current state, selective layer updates and bounded alpha/factor variants; do not assume every discovered outlier must be changed.
3. Measure transform rounding explicitly. Power-of-two or fused/higher-precision transforms are research candidates with their own backward, performance and quality checks.
4. Keep the unchanged rejection gate and separately resolve BF16 cross-engine agreement before claiming an accepted RL benchmark.

This investigation changes **diagnostic tooling and documentation only**. It does not change production sampling, fitting, approval or execution.

## Reproduce and locate evidence

Use the pinned B200 image and original volume from the [manifest](manifest.json); the 24 GB checkpoints and raw tensor captures are retained on the network volume, not committed to Git. The three raw captures were also downloaded and verified with [SHA-256 hashes](raw-sha256.txt).

```bash
cd /opt/QoreRL
export PYTHONPATH=/opt/QoreRL HF_HOME=/opt/qorerl/model-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
ROOT=/workspace/results/b200-calibration-diagnostic-20261129
/opt/qorerl/envs/learner/bin/python scripts/b200/diagnose_smoothquant.py \
  --run "$ROOT/04-smoothquant-resume/run" \
  --related-run "$ROOT/03-smoothquant-r2/run" \
  --checkpoint "$ROOT/03-smoothquant-r2/run/checkpoints/step-000005" \
  --out /workspace/results/new-factor-diagnosis
# Repeat with --sampling-controls and a new --out directory for the matched-data controls.
```

The script is deliberately specific to saved windows 5/7/9 and the final batch-10 checkpoint. It replays recorded updates; it is not a replacement for production calibration or a fresh acceptance run. [Predeclared controls](protocol.json). Both passes retain intermediate JSON. The GPU was stopped after backup; the Pod and network volume remain available, with storage charges continuing.
