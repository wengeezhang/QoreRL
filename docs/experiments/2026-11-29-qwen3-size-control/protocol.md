# Frozen-weight model-size control: protocol

## Compare the actual QoreRL and verl rollout entry points

The rollout comparison imports the original `vLLMHttpServer` from verl commit
`2ab35292039a51175a4b3d3b3b2d76e951a0d3e4`. It calls `launch_server()` and
`generate()` directly. The diagnostic subclass only chooses an instrumented
worker extension; the original server, request admission, sampling-parameter
handling, vocabulary masking and token-probability extraction remain in use.
This is not an execution of the full verl trainer or its distributed weight
transfer. The QoreRL side calls `VLLMRollout.install_weights()` and `generate()`.
Its readback does **not** reload weights, so it verifies the production refit.

Both roles use pinned snapshots, the canonical frozen weights, one saved sequence
at a time, the same forced response tokens, BF16, TP=1, eager execution, no prefix
cache, 2,048 context tokens, and matching scheduler limits. Forced decode is a
diagnostic replay, not a fresh GRPO rollout. QoreRL's usual group sampling is
overridden to one saved trajectory. Each request overrides the response length.

The native entry points retain their single-process versus multiprocess executor
choice and raw versus processed log-probability mode. Temperature is 1, top-p is
1, top-k is disabled and repetition penalty is 1. A second QoreRL pass installs
verl's original vocabulary-tail mask to isolate that difference. The capture
wraps the executing `compute_logits` after any mask, reads the selected logit
and FP32 full-vocabulary logsumexp, and returns the original logits unchanged.

Extract the pinned verl source into `/opt/verl-reference` and keep the numerical
dependencies of the pinned rollout environment fixed:

```bash
export PATH=/opt/qorerl/envs/rollout/bin:/opt/bootstrap/bin:$PATH
export PYTHONPATH=/opt/QoreRL:/opt/verl-reference
export HF_HOME=/workspace/model-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 VERL_USE_EXTERNAL_PLUGINS=none

# Remove local editable references from constraints, not version pins.
uv pip freeze --python /opt/qorerl/envs/rollout/bin/python > /tmp/base-freeze.txt
sed '/file:\/\/\//d' /tmp/base-freeze.txt > /tmp/base-constraints.txt
uv pip install --python /opt/qorerl/envs/rollout/bin/python \
  -c /tmp/base-constraints.txt -r environments/b200/verl-rollout-reference.txt
uv pip check --python /opt/qorerl/envs/rollout/bin/python

ROOT=/workspace/results/qwen3-size-control-20261129
run_pair() {
  for ROLE in qorerl verl summarize; do
    python -m scripts.b200.compare_rollout_paths "$ROLE" --root "$ROOT" --size "$1" --mode "$2"
  done
}
run_pair 1.7b batch-invariant
run_pair 8b batch-invariant
run_pair 1.7b ordinary
```

Run GPU roles sequentially. The 8B canonical file on container disk
must be reconstructed from the pinned safetensors snapshot after a container
restart; its existing network-volume symlink alone is insufficient.

Outputs are under `<model>/rollout-paths/<mode>/`: per-token captures, independent
log-probabilities, exact weight readbacks, engine configurations, manifests and
comparison JSON. The unchanged `> 0.1` count is reported alongside the actual
maximum, and incomplete records are rejected. No training setting or acceptance
threshold is changed by this diagnostic.

This diagnostic scores the same saved token contexts with Qwen3-1.7B and Qwen3-8B. It does not train either model, regenerate answers, or reinterpret 1.7B behavior probabilities as 8B probabilities.

- GPU: one H200 SXM, reused Pod, $5.29/hour advertised compute rate.
- Immutable environment: `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`.
- Qwen3-1.7B revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Qwen3-8B revision: `b968826d9c46dd6066d109eabc6255188de91218`.
- Preserve all 32 original arithmetic trajectories (162 response tokens). Select the first saved response for each of eight GSM8K question groups, capped at 128 tokens each (885 response tokens). The original untruncated files remain preserved.
- Exact tokenizer vocabulary equality is checked before reusing token IDs. Both models see the same prompt and response IDs.
- No optimizer updates. Check all exported canonical tensors against the official snapshot, then read back every executing vLLM parameter after refit, including packed QKV and gate/up projections.
- Learner scores teacher-forced contexts with its native BF16 path. vLLM scores the same contexts with prefill and forced autoregressive decode. Capture full-vocabulary logits before sampling transforms and recompute selected-token log-probabilities in FP32.
- Keep the acceptance bound at maximum absolute selected-token log-probability difference **0.1**. Record counts above the bound, not only the mean.
- Compare ordinary vLLM, batch-invariant vLLM, and batch invariance plus native RoPE / separate residual-add and RMSNorm as explicit diagnostic controls. These are separate processes on the same GPU.
- Preserve per-block output captures for the first response position. A divergence trace locates where outputs first differ; it does not by itself prove that the corresponding operator caused the final tail error.

Changing model size changes weights, dimensions and kernel shapes together. This comparison can test whether the failure also occurs on 8B; it cannot attribute a difference solely to parameter count. The fixed 1.7B-generated responses may be unlikely under 8B. That affects representativeness, but does not invalidate asking two engines to score the same conditional probability.

The wrapper is [`compare_model_size.py`](../../../scripts/b200/compare_model_size.py). Run from the repository root in the pinned image. Each stage exits on failure; run GPU stages sequentially.

```bash
export HF_HOME=/workspace/model-cache
export PYTHONPATH=/opt/QoreRL OMP_NUM_THREADS=1
ROOT=/workspace/results/qwen3-size-control-20261129
SOURCE=/workspace/results/h200-bf16-diagnosis

# Download complete pinned snapshots before enabling offline mode.
/opt/qorerl/envs/learner/bin/python - <<'PYMODEL'
from huggingface_hub import snapshot_download
for model, revision in (
    ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
):
    snapshot_download(model, revision=revision)
PYMODEL
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Prepare once into a new root; this refuses to overwrite existing inputs.
/opt/qorerl/envs/learner/bin/python scripts/b200/compare_model_size.py prepare \
  --root "$ROOT" --source "$SOURCE"

for SIZE in 8b 1.7b; do
  /opt/qorerl/envs/learner/bin/python scripts/b200/compare_model_size.py learner \
    --root "$ROOT" --size "$SIZE" || exit
  for MODE in batch-invariant ordinary aligned; do
    PATH=/opt/qorerl/envs/rollout/bin:$PATH \
      /opt/qorerl/envs/rollout/bin/python scripts/b200/compare_model_size.py rollout \
      --root "$ROOT" --size "$SIZE" --mode "$MODE" || exit
  done
  /opt/qorerl/envs/learner/bin/python scripts/b200/compare_model_size.py summarize \
    --root "$ROOT" --size "$SIZE" || exit
done
```

Optional third implementation: the `hf` role scores the same canonical weights with Hugging Face eager FP32, then BF16. This is a diagnostic reference, not a substitute for BF16 cross-engine acceptance. Re-run `summarize` after adding a control.

The optional `head` role reads each mode/dataset's worst saved token and feeds both captured final hidden states through the same FP32 output projection, with TF32 disabled. It changes neither hidden state and samples no new response. This isolates whether a discrepancy survives a common output head; it does not establish a BF16 fix or cover all tokens. Run it after `summarize`, sequentially with other GPU stages.

```bash
/opt/qorerl/envs/learner/bin/python scripts/b200/compare_model_size.py head \
  --root "$ROOT" --size 8b
```

## Align the learner's FlashAttention dependency with verl

The base image did not contain a FlashAttention distribution recognized by Transformer Engine. An explicit Megatron `AttnBackend.flash` failed with no available backend. The local verl checkout (`2ab35292039a51175a4b3d3b3b2d76e951a0d3e4`) pins `flash-attn==2.8.3` in its Megatron extra and a CPython 3.12 / Torch 2.13 / CUDA 13 wheel in `uv.lock`.

The experiment adds that exact wheel as a **separate learner overlay**, preserving the original Torch 2.13.0 and TE 2.18.0 versions. The base image digest above is unchanged; subsequent results must record both the image and this overlay. It does not change vLLM's FA3 backend.

```bash
bash scripts/b200/install_flash_attention.sh /opt/qorerl/envs/learner/bin/python
/opt/qorerl/envs/learner/bin/python scripts/b200/verify_flash_attention.py
```

The [overlay lock](../../../environments/b200/flash-attn-verl.txt) records the wheel URL and SHA256. The installer disables dependency resolution, verifies the hash and runs `uv pip check`. The smoke test disables fused/unfused fallbacks and runs BF16 GQA forward/backward. Check the TE log for `Selected backend = FlashAttention (2.8.3)` and finite outputs/gradients. This was validated on H200; it does not certify B200 execution.

To compare the original local verl forward/preprocessing helpers, copy these two files from the pinned checkout into a reference directory:

- `verl/models/mcore/util.py` → `util.py`
- `verl/models/mcore/model_forward.py` → `model_forward.py`

The harness executes those functions, replacing only imports for device detection and wrapper unwrapping. It records their source hashes. This is **not an execution of the full verl trainer**. QoreRL's model, weights and single-rank settings remain fixed. The controls vary the forward helper, BSHD/THD layout, full versus last-token-trimmed inputs, training mode and gradient recording.

```bash
for SIZE in 1.7b 8b; do
  /opt/qorerl/envs/learner/bin/python scripts/b200/compare_verl_forward.py \
    --root "$ROOT" --size "$SIZE" --reference /tmp/qorerl-verl-reference \
    --attention-backend flash || exit
done
```

The pre-install `auto` controls are preserved separately. Do not rerun them after installing a backend and treat them as an identical environment. `--vllm-site-packages` adds an optional forward-only core-attention substitution using vLLM FA3; it is a diagnostic hook, not a training implementation.

Full-vocabulary captures are large. The 100GB network-volume quota was reached during the first Flash replay, even though `df` showed free space on the shared storage pool. That partial attempt is not the completed control. The already-verified 8B canonical weight copy was copied to container storage, SHA256-checked, then replaced by a symlink; the pinned original HF snapshot remains on the network volume. `canonical-copy-location.json` records how to reconstruct that copy. The Flash controls were rerun to completion; their `*-complete.log` files distinguish them from the interrupted attempt.
