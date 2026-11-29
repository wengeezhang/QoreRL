# BF16 diagnosis on H200: rounding boundaries and batching

**English** · [简体中文](README.zh-CN.md)

This continues the [B200 investigation](../2026-11-29-bf16-logprob-diagnosis/README.md), using the original initial checkpoint and arithmetic failures, plus an independently selected GSM8K control. **The 0.1 maximum sampled-token log-probability bound is unchanged. These are diagnostic measurements, not training acceptance or a SmoothQuant result.**

## Controls

The model remains Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The transferred initial checkpoint SHA256 is `b374fd8dde63cfa4d06f4b8fa56fa13e294511f268b5f5a75804cfa0c29240d8`. No optimizer is run during replay. Arithmetic uses the original 32 trajectories / 162 response tokens. GSM8K uses eight training questions × four responses, with 5,140 response tokens; see the [pinned data preparation](../../bf16-diagnosis.md).

The GPU is H200 SXM, driver 595.112.07. vLLM selects FlashAttention here, whereas the earlier B200 baseline selected FlashInfer. **Compare both engines on the same GPU**; a new learner compared only with old B200 rollout probabilities confounds backend and hardware changes. All 226 executing rollout parameter tensors match the canonical learner export exactly.

## What is isolated?

1. **RoPE has different rounding boundaries.** On the original `6-24-2` failure, QKV, Q/K normalization and V agree before RoPE. Megatron's unfused path materializes BF16 products before adding them. vLLM's fused path multiplies and adds in FP32 before casting the result. Replaying these expressions reproduces the respective captured Q tensors. Selecting vLLM's native RoPE makes post-RoPE Q/K agree for this capture.
2. **Residual addition and normalization are another boundary.** Materializing the residual sum before vLLM RMSNorm brings it closer to the learner path. Combining this with native RoPE reduces the arithmetic failures from six to two tokens, but still fails the bound.
3. **Attention can introduce very small differences on identical inputs.** For the first block's 34-token capture, FlashAttention 2/3/4 differ from the captured learner output at only two of 69,632 BF16 entries (maximum absolute difference `3.0517578125e-5`). For a second-block 31-token capture, these replays are bitwise equal. Isolated QKV, Q/K norm, output projection, gate/up and down projection are bitwise equal in both tested blocks. This does not prove that every shape or every layer agrees.
4. **Changing sequence length is not the cause of one tested failure.** Teacher-forcing the complete sequence versus running only its original prompt gives exactly the same learner log-probability, `-1.9102253914`, for the first response token in `6-24-2`.

Tiny local discrepancies can propagate through subsequent blocks. Passing isolated operations does not establish whole-model consistency. Replacing attention with FlashAttention 4 on both sides also fails the arithmetic bound; a backend name alone is not an equality guarantee.

## Frozen arithmetic results

| Configuration | Maximum learner/decode gap | Tokens above 0.1 |
| --- | ---: | ---: |
| Original H200 BF16 paths | 0.216704 | 6 / 162 |
| vLLM native RoPE | 1.586617 | 5 / 162 |
| Native RoPE + separate residual/norm | 0.216704 | 2 / 162 |
| FlashAttention 4 on both sides + those rounding changes | 0.668660 | 3 / 162 |

The FA4 learner experiment adds `flash-attn-4==4.0.0b5`, `quack-kernels==0.3.3`, and `torch-c-dlpack-ext==0.1.5` through an isolated `PYTHONPATH` directory. The pinned environments are unchanged. Forward and backward of that optional attention package passed a small finite-value check; this is **not** a training validation. The vLLM FA4 implementation comes from its pinned distribution, so the two FA4 sources are not assumed identical.

## GSM8K distinguishes data problems from execution problems

With unchanged weights and exact saved tokens, the baseline learner/decode maximum gap is **0.691721**, with **131 / 5,140** tokens above 0.1. vLLM prefill/decode itself differs by up to **0.425438**, with **100 / 5,140** tokens above the bound. Switching away from arithmetic therefore does not remove the discrepancy.

GSM8K answer formatting is a separate issue: the first prompt elicited literal `<number>` placeholders; a revised prompt produced some valid and correct final answers. Preserve both collections. Neither reward parsing nor reward values enter these frozen log-probability comparisons.

**Batch invariance isolates one source of inconsistency.** With `VLLM_BATCH_INVARIANT=1`, vLLM prefill/decode maximum difference falls to **0.000007242** on all 5,140 tokens, with none above 0.1. Learner/decode still differs by up to **0.953878**. Adding native RoPE and separate residual/norm gives **0.598275**, still with 112 tokens above the bound. Thus batch invariance repairs the tested rollout self-consistency, not cross-engine consistency. It changes numerical execution; old non-invariant behavior probabilities must not be presented as if generated by the new path. See [vLLM's batch invariance documentation](https://docs.vllm.ai/en/v0.32.0/features/batch_invariance/).

An additional arithmetic control retains FP32 residual sums while keeping model parameters and projection activations BF16 (learner uses BF16 autocast). With native RoPE and explicitly separated residual/norm on rollout, the maximum gap is **0.7733486**, five tokens above 0.1. It also fails, and is not adopted as a production fix. `--fp32-residuals` records this mixed-precision diagnostic explicitly.

## Reproduction and evidence

The [diagnostic guide](../../bf16-diagnosis.md) covers checkpoint identity, frozen samples, and input capture. `--operator-layer 1` selects the second block. `--native-rope` and `--separate-residual-norm` are diagnostic ablations only. `--learner-attention-backend flash` requires a compatible attention dependency; `--flash-attention-version 4` selects vLLM's implementation. Do not silently add these flags to a production acceptance claim.

Replay captured attention without loading a model:

```bash
PYTHONPATH=/opt/QoreRL /opt/qorerl/envs/rollout/bin/python \
  scripts/b200/replay_attention.py CAPTURE.pt --versions 2 3 4 --out attention.json
```

[Machine-readable evidence](evidence.json) contains summary measurements. Full tensors and logs remain on the network volume under `/workspace/results/h200-bf16-diagnosis`; JSON/log snapshots are also backed up locally. The same H200 Pod is retained across iterations.
