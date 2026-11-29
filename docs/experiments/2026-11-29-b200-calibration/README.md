# B200: native calibration and BF16 engine disagreement

**English** · [简体中文](README.zh-CN.md)

This experiment separates two questions: can the native SmoothQuant calibration workflow run, and do the learner and rollout compute sufficiently consistent token probabilities? Passing one does not establish the other. The cross-engine maximum absolute log-probability bound remains **0.1**.

Follow-up: [why the three candidates regressed](factor-diagnosis/README.md), with exact replay, transform-rounding controls, native MXFP8 measurements and matched-data fitting comparisons. Thresholds remain unchanged.

## Setup and evidence boundaries

- One B200, colocated Megatron learner and vLLM rollout; Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Existing pinned CUDA 13 / PyTorch 2.13 / TE 2.18 / vLLM 0.32 environments. Rollout explicitly enables `VLLM_BATCH_INVARIANT=1`.
- Hash-pinned GSM8K training subset: 128 questions, SHA256 `4651d8eedb2bb73162eb0b29144f42141e410d237e1c6ffeec8a4450eaf3c7a2`. Three batches per baseline and ten SmoothQuant batches across a checkpoint resume, four questions per batch, four responses per question, up to 256 new tokens. The longer SmoothQuant run allows actual optimizer updates to trigger calibration; zero-advantage batches do not advance that counter.
- The low-precision scope is layers 7, 15, 20 and 25, with native MXFP8 down projections. SmoothQuant starts on 7, 15 and 20; expansion is allowed only within that MXFP8 scope.
- These are **independent integration diagnostics**, not an accepted three-stage training benchmark. The gated experiment runner was not weakened. Each run retains its own failed acceptance report where applicable.

Full checkpoints, trajectories and logs are retained on the existing network volume under `/workspace/results/b200-calibration-diagnostic-20261129`. The original arithmetic failures are preserved separately. The small evidence bundle accompanying this document is sufficient for the calibration viewer, not for resuming training.

## What is causing the BF16 discrepancy?

The [H200 investigation](../2026-11-29-h200-bf16-diagnosis/README.md) established identical canonical weights and fixed-input differences at RoPE rounding, residual addition/normalization and attention. Changing the dataset does not remove these differences. Small differences in early operator outputs can propagate through the remaining layers.

On B200, replaying the original 162 arithmetic response tokens with batch invariance reduces vLLM's prefill/decode maximum gap to **2.3841858e-7**. The learner/decode maximum is still **1.1105541**. This addresses rollout self-consistency in the measured replay; it does not align the two engines.

For the worst original case, `6-24-2`, position 0, token 16, the saved tensors make the final discrepancy explicit:

| Quantity | Megatron learner | vLLM decode |
| --- | ---: | ---: |
| Selected-token logit | 41.0 | 41.75 |
| Log-sum-exp over vocabulary | 43.811970 | 43.451416 |
| Selected-token log-probability | -2.811970 | -1.701416 |

`log p(token) = logit(token) − logsumexp(logits)`. The selected-logit difference is `-0.75`; the normalization difference adds another `-0.360554`, producing approximately `-1.110554`. Both engines have the same top-five token ordering here, yet the probabilities differ substantially. This is visible in model outputs before reward parsing; it is not explained by an incorrectly parsed arithmetic answer.

The fresh three-batch GSM8K BF16 run performs **two actual optimizer updates**. Checkpoint inspection finds **173 changed model tensors** and saved optimizer state. Its audit passes native execution, finite metrics, colocation, publication acknowledgments, subsequent sampling and checkpoint checks. **It fails the unchanged log-probability gate: maximum 0.6161676.** A mean ratio near one cannot override that failure.

## Native integration fixes exposed by this run

1. TE 2.18 uses an **empty tensor** for `bias=False`. The adapter previously accepted only `None`, incorrectly rejecting Qwen3's bias-free down projections. It now accepts either no-bias representation while rejecting enabled or nonempty bias. CPU regression tests also exercise the original BF16 reference path and canonical parameter preservation. Commit: `ee4c3d5`.
2. `torch.__version__` is a `TorchVersion` subclass. vLLM's strict RPC encoder rejected it in the native MXFP8 execution report. The adapter now sends a plain string; insecure pickle fallback remains disabled. Commit: `8d9e8a1`.
3. The weight snapshot already protected canonical tensors from Megatron's process-specific pickle storage loader, but nested recipe tensors were still raw. SmoothQuant publication therefore tried to import Megatron in the isolated rollout environment. Recipe factors and Hadamard signs now travel as tensor archives at both the Ray snapshot and vLLM utility RPC boundaries, decoded on CPU with `weights_only=True`. Identity checks remain in place. Commit: `f4a46e4`.

None of these fixes changes the BF16 acceptance threshold or claims to solve the numerical disagreement. Native MXFP8 finite forward/backward checks also ran with 1, 33 and 128 rows before the integration runs.

## Real SmoothQuant decisions

The native run starts with identity smoothing factors and checks every **two actual optimizer updates**, using `alpha=0.5`, outlier threshold `4.0`, and a minimum relative improvement of **1%**. These settings remain unchanged across all three windows. Each window uses 64 fitting and 64 held-out token rows. The rows are distinct but can share a prompt and response history; this is not independent-prompt generalization evidence.

| Batch | Actual updates | Current logits relative L2 | Candidate logits relative L2 | Error change | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| 5 | 2 | 0.01893916 | 0.01909747 | +0.84% | Keep current |
| 7, after resume | 4 | 0.02174311 | 0.02286606 | +5.16% | Keep current |
| 9, after resume | 6 | 0.02302696 | 0.02984718 | +29.62% | Keep current |

Both columns compare complete model logits against the same full-model BF16 replay at that window's current weights. These are **within-learner candidate comparisons**, not learner-versus-rollout agreement measurements. Do not compare absolute errors across rows as if the weights and samples were unchanged.

All four observed projections contain outliers in each window. The proposed group refreshes S on layers 7/15/20 and activates S on layer 25. Nevertheless, its combined logits error worsens in every window, so it is rejected as a group. Outliers alone do not establish that SmoothQuant helps MXFP8. No nonidentity candidate is applied, and layer 25 remains MXFP8-only. The initial identity-S state does reach rollout successfully after the transport fixes; that does not validate later nontrivial factor replacement.

![Native B200 calibration at batch 5: candidate error rises and the current recipe is retained](assets/step-005.png)

The remaining windows and the standalone report are linked below. The viewer reads recorded evidence only; viewing and exporting require no GPU. The full ten-batch SmoothQuant sequence performs **seven optimizer updates**. The actual native calibration evaluations take approximately **0.354, 0.183 and 0.164 seconds**, excluding ordinary training, checkpoint I/O and publication. This is not an end-to-end speedup measurement.

## What passed, and what remains open

- Native BF16, native MXFP8, native SmoothQuant execution, finite training updates, coordinated ordinary weight publication, checkpoint restoration and repeated full-model candidate evaluation were observed.
- The three production integration defects above have regression tests. Neither failed startup attempts nor rejected calibration windows are removed from the experiment history.
- The BF16 numerical acceptance gate still fails. The independent low-precision integration runs also fail that gate and are not accepted RL benchmarks.
- The audit requiring **candidate application followed by sampling** remains incomplete: there was no qualifying candidate to apply. This is expected rejection behavior, not a successful application test.
- Resumed-versus-uninterrupted equivalence, independent rollout cache read-back after changing nontrivial S, fault injection, held-out task quality and a beneficial recipe configuration remain unvalidated.

The next numerical task is to align corresponding BF16 operator paths on the preserved frozen failures and repeat the unchanged gate. The next SmoothQuant task is to investigate why the fitted factors worsen the joint output, with a predeclared fitting/validation protocol. Do not lower the gate or relabel local improvements as whole-model gains.

## Open the measured comparison

[Standalone HTML](report.html) · [Batch 5 PNG](assets/step-005.png) · [Batch 7 PNG](assets/step-007.png) · [Batch 9 PNG](assets/step-009.png). Download the HTML and open it in a browser; GitHub's source view does not execute it.

Or start `inspect` directly from the committed evidence:

```bash
# From the repository root; no GPU needed.
uv run python -m qorerl.cli inspect \
  --run docs/experiments/2026-11-29-b200-calibration/evidence/04-smoothquant-resume \
  --related-run docs/experiments/2026-11-29-b200-calibration/evidence/03-smoothquant-r2 \
  --view calibration --port 8765
```

Open `http://127.0.0.1:8765` and select each of the three calibration windows. `--related-run` explicitly joins the pre-resume segment. No average gain is manufactured across different windows. The buttons export SVG, PNG and HTML.

The [evidence manifest and SHA256 hashes](evidence/manifest.json) cover configurations, metrics, publication acknowledgments, executing environments and audits. Trajectories and multi-gigabyte checkpoints are excluded from this compact repository copy. Repeating checkpoint-content acceptance requires the complete run directories on the network volume. Original absolute paths inside JSON are provenance, not usable local paths.

## Reproduce execution and acceptance

See the [BF16 diagnostic guide](../../bf16-diagnosis.md) and [B200 runbook](../../b200-experiments.md) for environment and data preparation. The image digest is `sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`; source revisions are in the manifest. Interpreter and dataset paths in the configs refer to that image. Run `gpu-preflight` and environment verification before training.

These commands reproduce the **independent integration diagnostics**, not the gated three-stage acceptance experiment. A failed audit is expected to return nonzero. Use fresh output directories.

```bash
# In the pinned B200 image, after installing the source revision and preparing GSM8K.
export PATH=/opt/qorerl/envs/learner/bin:$PATH
export PYTHONPATH=/opt/QoreRL HF_HOME=/opt/qorerl/model-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
QORERL_EVIDENCE=docs/experiments/2026-11-29-b200-calibration/evidence
QORERL_RESULT=/workspace/results/new-calibration-diagnostic

python -m qorerl.cli train --config "$QORERL_EVIDENCE/01-bf16/config.json" --out "$QORERL_RESULT/bf16"
python -m qorerl.cli train --config "$QORERL_EVIDENCE/02-mxfp8-r3/config.json" --out "$QORERL_RESULT/mxfp8"
python -m qorerl.cli train --config "$QORERL_EVIDENCE/03-smoothquant-r2/config.json" --out "$QORERL_RESULT/smoothquant"
python -m qorerl.cli train --config "$QORERL_EVIDENCE/04-smoothquant-resume/config.json" \
  --resume "$QORERL_RESULT/smoothquant/checkpoints/step-000005" --out "$QORERL_RESULT/resume"
python -m qorerl.cli validate-run --run "$QORERL_RESULT/resume" \
  --related-run "$QORERL_RESULT/smoothquant" --out "$QORERL_RESULT/audit" \
  --max-logprob-gap 0.1 --check-checkpoints --require-calibration
```

The three BF16 batches take about 221 seconds, direct MXFP8 three batches 208 seconds, initial five SmoothQuant batches 277 seconds, and five resumed batches 406 seconds. Segment times include initialization, publication and checkpoints; restoring optimizer state adds substantial time. Different update counts prevent a precision-speed comparison from these totals.

The 2-second `nvidia-smi` sample maximum is **80,938 MiB (about 79.0 GiB)**. Sampling starts at 09:23:58 UTC and excludes the earlier BF16 stage; brief peaks may be missed. [Sampling scope](evidence/device-memory.json). Per-process allocator peaks are separately recorded in each audit and must not be summed into a simultaneous device peak.

## Local verification

At final code revision `f4a46e4`, `uv run pytest -q` reports **427 passed, 8 skipped** in 397 seconds; Ruff passes on the changed code and tests. Live `inspect` and the standalone HTML both expose three windows without read warnings or page errors. SVG/PNG exports for all three windows were checked, including visual layout. Native GPU audits retain their failed and missing checks; passing local tests does not override them.
