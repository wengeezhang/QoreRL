# BF16 engine consistency: arithmetic regression and GSM8K control

**English** · [简体中文](bf16-diagnosis.zh-CN.md)

Keep the original arithmetic failure as a regression. Add GSM8K to measure whether the mismatch also affects realistic reasoning inputs; a different dataset passing does not repair the original failure. The maximum sampled-token absolute log-probability bound remains **0.1**.

The [B200 diagnosis](experiments/2026-11-29-bf16-logprob-diagnosis/README.md) found equal weights but different outputs. Before changing implementations, replay both backends on identical inputs at the first decoder block. Changing GPUs can change kernel selection, so first reproduce arithmetic on the new GPU and record its driver/backends. H200 supports BF16 diagnosis; it does not replace the B200 native MXFP8 acceptance run.

## Prepare immutable GSM8K data without a GPU

```bash
uv run python scripts/b200/prepare_gsm8k.py --out results/gsm8k \
  --train-count 128 --test-count 64 --seed 42
```

The script pins `openai/grade-school-math` revision `3101c7d5072418e28b9008a6636bde82a006892c`, records source and subset SHA256 hashes, and preserves the original row indices. Training and test data come from separate upstream splits. Subsets are sampled before observing rewards; do not select only successful or failing questions. The original arithmetic records remain untouched.

Native training can select `task_id: "gsm8k"` with `task_options: {"data_path": "...", "sha256": "..."}`. A relative data path is resolved against the configuration file. The loader checks the hash, including on resume. Set `max_new_tokens: 512` and `max_model_len: 2048` as initial budgets and measure truncation; these are not guarantees that every solution fits. Do not silently truncate prompts. Use the existing role-specific pinned environments.

Only the question goes into the prompt, with an instruction to finish with `#### <number>`. Rewards compare the final numeric answer, allowing equivalent decimal/thousands formatting and different reasoning text. Missing, ambiguous or malformed final answers receive zero; `final_answer_valid_fraction` reports this separately. `nonzero_advantage_fraction`, `truncated_fraction` and actual optimizer-update counts remain in the normal metrics. More difficult data can still yield all-zero groups. Keep the test subset out of training/calibration.

## Frozen comparison before optimization

The commands below run in the already prepared GPU image, using the restored original network-volume data. Activate the learner environment for learner commands and the rollout environment for sampling/vLLM commands, including their `bin` directory in `PATH`. Keep the Pod across diagnosis iterations.

```bash
cd /opt/QoreRL
export HF_HOME=/opt/qorerl/model-cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/opt/QoreRL
export RUN=/workspace/results/b200-1p7b-20261129-005/01-bf16/run
export OUT=/workspace/results/h200-bf16-diagnosis
export LEARNER=/opt/qorerl/envs/learner/bin
export ROLLOUT=/opt/qorerl/envs/rollout/bin

# Reproduce arithmetic and export the initial canonical weights.
PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py learner \
  --run "$RUN" --output "$OUT/arithmetic" --default-head-only
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout \
  --run "$RUN" --output "$OUT/arithmetic"
"$LEARNER/python" scripts/b200/summarize_logprob_diagnostic.py "$OUT/arithmetic"

# Capture the earliest block, then isolate its projections and norms.
PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py learner \
  --run "$RUN" --output "$OUT/operators" --steps 6 --sample-key 6-24-2 \
  --default-head-only --trace-operators
export INPUTS="$OUT/operators/learner-operators-False-6-24-2.pt"
PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py learner \
  --run "$RUN" --output "$OUT/operators" --steps 6 --sample-key 6-24-2 \
  --default-head-only --operator-inputs "$INPUTS"
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout \
  --run "$RUN" --output "$OUT/operators" --steps 6 --sample-key 6-24-2 \
  --trace-operators --operator-inputs "$INPUTS"
"$LEARNER/python" scripts/b200/summarize_operator_replay.py "$OUT/operators"
```

The replay compares native QKV, Q/K normalization, attention output projection, gated MLP input projection and down projection on the **same saved learner inputs**. QKV group packing is converted explicitly before comparing. RMSNorm plus projection is one combined operation on the learner side. Attention Q/K/V boundaries are captured in the real model context; attention itself is not yet independently replayed by this helper. Native end-to-end captures can have different sequence lengths, while isolated replay uses identical shapes and values.

For GSM8K, copy the prepared data directory into `/workspace/data/gsm8k`. Read the training subset hash from its manifest and pass it explicitly:

```bash
export DATA=/workspace/data/gsm8k/train-128.jsonl
export DATA_SHA=4651d8eedb2bb73162eb0b29144f42141e410d237e1c6ffeec8a4450eaf3c7a2
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/sample_gsm8k.py \
  --run "$RUN" --weights "$OUT/arithmetic/canonical-weights.pt" \
  --data "$DATA" --sha256 "$DATA_SHA" --batches 2 --out "$OUT/gsm8k-samples.json"
PATH="$LEARNER:$PATH" "$LEARNER/python" scripts/b200/diagnose_logprobs.py learner \
  --run "$RUN" --output "$OUT/gsm8k" --frozen-records "$OUT/gsm8k-samples.json" --default-head-only
PATH="$ROLLOUT:$PATH" "$ROLLOUT/python" scripts/b200/diagnose_logprobs.py rollout \
  --run "$RUN" --output "$OUT/gsm8k" --frozen-records "$OUT/gsm8k-samples.json"
"$LEARNER/python" scripts/b200/summarize_logprob_diagnostic.py "$OUT/gsm8k"
```

Two batches initially cover eight questions × four responses. Expand the fixed sample coverage after checking runtime and truncation. Sampling and both replays use the same initial policy; no optimizer is run. Preserve exact prompt/response IDs, behavior probabilities and model revision. Never pair a later updated rollout with the initial checkpoint. Full logits/hidden tensors stay on the volume; summary generation needs no GPU.

Passing isolated operators is not sufficient: retain the arithmetic regression, then check GSM8K, original training batches, multiple sequence lengths and restore behavior. Record any changed backend or precision as an explicit ablation. A full FP32 result is not BF16 acceptance.
