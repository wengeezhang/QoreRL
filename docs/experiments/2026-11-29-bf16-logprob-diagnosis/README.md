# Frozen-checkpoint BF16 log-probability diagnosis

**English** · [简体中文](README.zh-CN.md)

**The original 1.3100 discrepancy was reproduced. BF16 still fails the unchanged 0.1 gate.** Exact weight readback, forced-token replay, layer traces and precision controls point to numerical differences between execution paths. They do not yet isolate a single kernel or establish a production fix. The full FP32 control reduces the maximum gap to **0.04967** on these 162 tokens; this is not BF16 acceptance.

See [machine-readable measurements](evidence.json) and the [original ten-batch pilot](../2026-11-29-b200-bf16-pilot/README.md). No training updates, MXFP8 experiments or SmoothQuant experiments were performed in this diagnostic run.

## Data and controls

- Model: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Restore the pilot's **initial** checkpoint, `step-000000`. Replay batches **2 and 6**, 32 saved trajectories and 162 response tokens. Both rollouts preceded the first optimizer update; batch 6's update happened afterward.
- The dataset is QoreRL's synthetic [`ArithmeticTask`](../../../qorerl/training/tasks.py), not GSM8K. It draws two integers below 100 with seed `42 + step` and asks for only their sum. The pilot used four prompts × four responses per batch and Qwen's non-thinking chat template.
- Reuse exact saved prompt and response token IDs. The learner teacher-forces each sequence; vLLM separately scores the complete sequence through prefill and replays the saved response through incremental decode, using its native trace-replay facility.
- Read back **226 executing vLLM parameter tensors**, including packed QKV and gate/up projections, against canonical learner exports. Every value matches, with maximum absolute difference **0**. The full FP32 control also passes readback.
- Capture raw decode logits before sampling and compare their selected-token log-probabilities with vLLM's reported values: maximum difference **3.50e-7**. This checks the measurement hook itself.

All comparisons below use natural-log probabilities of the **same response tokens under the same token contexts**. They are not differences between freely generated answers, nor relative-L2 differences between full logits vectors.

## What reproduced the failure?

The largest original discrepancy is the **first response token**, not EOS:

| Field | Value |
| --- | --- |
| Saved identity | Step 6, group 24, samples 2 and 3 |
| Prompt calculation | `70 + 40` |
| Saved response | `110` |
| First response token | ID 16, `1` |
| Learner BF16 log-probability | -2.8119690418 |
| Saved rollout and replayed decode log-probability | -1.5019309521 |
| Absolute difference | **1.3100380898** |

The corresponding learner/rollout probability ratio is about **0.27**, despite unchanged weights. New decode versus the saved rollout has a maximum gap of only **0.01450** across the 162 tokens. The replay executes one request at a time, whereas the original rollout generated response groups, so complete bitwise replay is not assumed.

## Ablations

| Execution configuration | Learner vs vLLM decode: maximum absolute log-prob gap | Tokens above 0.1 | vLLM prefill vs decode: maximum gap |
| --- | ---: | ---: | ---: |
| Original BF16 paths | **1.31004** | 9 / 162 | 0.48732 |
| FP32 output projection on both sides; other layers BF16 | **1.26940** | 9 / 162 | 0.32234 |
| BF16, but materialize residual addition before vLLM RMSNorm | **0.90174** | 7 / 162 | 0.80877 |
| Whole-model FP32 diagnostic control | **0.04967** | 0 / 162 | 0.00220 |

The output projection alone does not explain the discrepancy. Separating residual addition and normalization changes the result, but still fails the gate and worsens vLLM's prefill/decode agreement. It is not a proposed production fix.

**The FP32 control changes more than tensor dtype.** vLLM selects `TRITON_ATTN` for this FP32 run instead of the BF16 run's `FLASHINFER`. Thus the experiment demonstrates that a different precision/kernel configuration can bring these samples within the bound; it does not attribute the entire improvement to FP32 storage alone. TF32 behavior was not independently audited, so “FP32” denotes the execution configuration, not a proof of strict IEEE FP32 arithmetic in every operation.

An independent Hugging Face eager reference uses the same canonical weights. Its own BF16 versus FP32 maximum gap is **1.47086**. For the offending token, HF FP32 gives **-1.45587**, while HF BF16 gives **-0.47408**. The full FP32 learner differs from HF FP32 by at most **0.03575** over all 162 tokens. These controls support numerical sensitivity of this workload; they do not make large BF16 discrepancies acceptable.

## Where do the activations diverge?

For step 6 / group 24 / sample 2, compare the last prompt position before predicting the first response token:

| Location | Relative L2 between backends |
| --- | ---: |
| Decoder block 0 output | 0.518% |
| Decoder block 10 output | 1.390% |
| Decoder block 20 output | 2.553% |
| Decoder block 27 output | 3.446% |
| Actual input to the final output projection | **2.729%** |

Differences exist from the first block and accumulate across the network, though not monotonically. All 28 measurements are in `evidence.json`. vLLM returns a branch and a deferred residual separately; its traced block output is their BF16 sum. This reconstructed output introduces a rounding point and is not identical to the unrounded input used by its fused normalization. The final projection input is captured directly and does not require that reconstruction.

## What is established, and what remains?

For this checkpoint and these samples, the evidence strongly argues against token misalignment, corrupted weight publication, or a sampler/log-prob capture error as the cause. Numerical differences in BF16 backend execution remain the leading explanation. We have **not** established which combination of attention, GEMM, residual addition and normalization accounts for the entire gap.

The next engineering step is to feed **identical saved inputs** into corresponding operations, first at the earliest diverging block, and compare against a higher-precision reference. Align the differing semantics or use the smallest justified higher-precision region, then rerun this frozen regression, all ten original batches, and a broader prompt/sequence-length suite. Keep the 0.1 gate. A diagnostic FP32 pass must not silently replace the promised BF16 baseline. Resume consistency and actual training behavior also need validation before proceeding to MXFP8 and dynamic SmoothQuant.

## Reproduce without another training run

Use the [pinned B200 image and source-overlay instructions](../2026-11-29-b200-bf16-pilot/README.md#reproduce-the-tested-source-and-commands), plus the diagnostic scripts in this commit. The experiment used the unchanged pinned dependency environments: Torch 2.13.0 / CUDA 13, Ray 2.49.2, Megatron Core 0.19.2, Bridge 0.6.2, Transformer Engine 2.18 and vLLM 0.32.0. Learner/rollout Transformers versions are 5.12.1/5.19.0, and FlashInfer versions are 0.6.8.post1/0.7.0.post1. GPU: one B200, driver 595.112.07.

Run backends sequentially; these commands perform **no optimization**. Use fresh output directories for each configuration. Activating the appropriate environment in `PATH` matters for native compilation tools such as `ninja`.

```bash
cd /opt/QoreRL
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/opt/qorerl/model-cache
export HF_HUB_OFFLINE=1
export PYTHONPATH=/opt/QoreRL
export RUN=/workspace/results/b200-1p7b-20261129-005/01-bf16/run
export OUT=/workspace/results/bf16-diagnosis-new
export LEARNER=/opt/qorerl/envs/learner/bin
export ROLLOUT=/opt/qorerl/envs/rollout/bin

PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py learner --run "$RUN" --output "$OUT"
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout --run "$RUN" --output "$OUT"
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout --run "$RUN" --output "$OUT" --fp32-head
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout --run "$RUN" --output "$OUT" --separate-residual-norm
PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py hf --run "$RUN" --output "$OUT"

# Separate directory: both full models use the FP32 diagnostic configuration.
PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py learner --run "$RUN" --output "$OUT/full-fp32" --full-fp32
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout --run "$RUN" --output "$OUT/full-fp32" --full-fp32

# These summaries require no GPU or model loading.
"$LEARNER/python" scripts/b200/summarize_logprob_diagnostic.py "$OUT"
"$LEARNER/python" scripts/b200/summarize_logprob_diagnostic.py "$OUT/full-fp32"
```

For the layer trace, run both roles with `--steps 6 --sample-key 6-24-2 --trace-layers` in another output directory, learner first. This script is specific to the pinned Qwen/Megatron/vLLM setup and single-request decode. It always restores the initial checkpoint and rejects selected batches following an optimizer update. It is not a general checkpoint comparison CLI.

`learner-head-*.json` and `rollout-head-*.json` preserve exact contexts and token scores; `rollout-weight-readback-*.json` records tensor equality. `.pt` files preserve full response logits and hidden states. In the `full-fp32` directory, filenames still say `head-default`: the directory and `diagnostic_full_fp32_override` flag distinguish whole-model precision from the output-head ablation. The summary reports matched sequences from any partial rollout file; check its token count before interpreting it as a complete run.

## Evidence retention and cost

Full tensors, logs and the exact executed scripts remain at `/workspace/results/bf16-diagnosis-20261129` on the retained network volume. JSON/log/source artifacts were also downloaded locally. `evidence.json` records hashes of the executed scripts; the committed versions additionally reject post-update input batches and omit duplicate summary entries. Those post-run changes do not alter measured values.

The B200 Pod was **deleted**, and an empty Pod list was verified. Creation to verified deletion was at most 20 min 33 s, including startup. At $8.99/hour, the elapsed-time estimate is **about $3.08**, not a billing statement. The retained network volume continues to incur storage charges.
