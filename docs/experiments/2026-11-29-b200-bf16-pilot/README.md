# First B200 BF16 pilot — November 29, 2026

**English** · [简体中文](README.zh-CN.md)

**Ten batches completed, with two real optimizer updates. BF16 numerical acceptance failed.** Both preflights, collocation, publication acknowledgments and checkpoint-content checks passed. The maximum same-snapshot sampled-token log-probability gap was **1.3100**, above the predeclared **0.1** bound. MXFP8 and SmoothQuant were not run. See the [machine-readable evidence](evidence.json), including every batch and audit check.

## Workload and measurements

**Follow-up:** the [frozen-checkpoint diagnosis](../2026-11-29-bf16-logprob-diagnosis/README.md) reproduces the failure, verifies exact rollout weights and compares BF16 execution paths with FP32 controls. BF16 remains unaccepted.

Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; one B200 shared by a Megatron learner and a vLLM rollout actor. Seed 42, 4 prompts × 4 responses per batch, microbatch 1, one update epoch, learning rate `1e-6`, response limit 64, context limit 512, vLLM memory fraction 0.2. Eight batches had zero within-group advantages and correctly skipped optimization. Batches 6 and 10 performed updates.

| Measurement | Observed value |
| --- | --- |
| Pod creation to reachable SSH | 5 min 29 s, including image pull/startup |
| Driver runtime, initialization and checkpoints included | 316.01 s (5 min 16 s) |
| Full `train` command, including startup and cleanup outside that timer | 327.70 s |
| Ten batch loops | 202.68 s, or 20.27 s/batch |
| Mean rollout time | 0.211 s/batch |
| Training call on the two actual-update batches | 2.001 s and 1.275 s |
| Mean full weight publication time | 19.157 s/batch |
| Initialization, checkpointing and other driver overhead | 113.33 s |
| Separate checkpoint/numerical audit | 36.86 s |
| Device-wide sampled VRAM peak | **79.60 GiB** (81,508 MiB) |
| Initial / final checkpoint payload | 10.324 / 24.088 GB, decimal |

The measured run reused FlashInfer compilation/autotuning caches populated during failed startup attempts. It does not represent a cold kernel startup. Device memory was sampled every 2 seconds and can miss short peaks. The evidence also records each executing process's allocator peaks; these are not additive simultaneous device peaks. The measured configuration fits this B200; longer responses, more updates, calibration, or another model need fresh measurements.

The full CPU snapshot export, serialization, RPC transfer and rollout refit dominate this small workload: publication accounts for about **94.5% of the batch-loop time**. This measurement does not establish GEMM speed or low-precision speedup. Eight of ten training calls skipped backward/update, so the all-batch average is not a representative optimizer-step latency.

## What the audit establishes

- Both pinned environments and BF16 GPU preflights passed on B200 SM100, driver 595.112.07.
- Both actors used the same assigned GPU. The final checkpoint contains optimizer state, two updates, and 173 model tensors changed from the initial checkpoint.
- Initial publication plus all ten batch publications received matching acknowledgments. This checks protocol identity; it is not independent readback of every rollout tensor.
- The **same-snapshot log-probability gate failed**: maximum absolute difference 1.3100 versus bound 0.1. The bound was not changed after observing the result. This is a token log-probability difference, not a logits-relative-L2 measurement.
- Resume equivalence, end-to-end learning quality and low-precision behavior remain unvalidated.

Next, replay the offending saved token sequences with identical weights and inspect per-token tails across learner and rollout. Separate initial backend disagreement from any change caused by an optimizer update. Only after establishing a justified, reproducible BF16 baseline should the MXFP8 stage proceed. Also profile the CPU weight publication path and use a workload that supplies enough nonzero-advantage updates for calibration intervals, which count optimizer updates rather than batches.

## Startup failures and fixes

Four preceding attempts stopped before completing a batch. Their evidence was retained; none was counted as training success.

| Failure | Fix |
| --- | --- |
| Bridge's lazy weight reader dropped the configured revision and requested `main` in offline mode | Resolve the pinned local snapshot before passing it to Bridge (`92e4eac`) |
| Megatron's patched pickle storage loader leaked a Megatron dependency into the isolated rollout environment | Transport CPU weights in portable PyTorch tensor archives (`9e2d217`) |
| vLLM's untyped utility RPC left nested tensor values as encoded lists | Use per-tensor byte archives across the internal vLLM RPC too (`09cab63`); the native vLLM codec round trip preserved BF16 values exactly |
| Transformers returned a chat-template dictionary; iterating it produced string keys instead of token IDs | Explicit `return_dict=False`, regression coverage and an arithmetic-prompt check in CPU image validation (`682547a`) |

The final source passed **405 local tests; 8 skipped** (`uv run pytest -q`). These tests complement the GPU evidence; they do not override the failed numerical gate.

## Reproduce the tested source and commands

Base image:

```text
ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a
```

That image contains source `fafc6f0`, **before the fixes**. The measured run overlaid a complete tracked source archive at **`682547a708784a3e01dd811878e49eed95011206`** into `/opt/QoreRL`, updated `/opt/QoreRL/.source-revision` to that hash, and retained the image's unchanged dependency environments. Build a new image from that source or later, or apply that exact source archive before repeating these commands. The original image alone will reproduce the startup failures.

```bash
cd /opt/QoreRL
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/opt/qorerl/model-cache
export PY=/opt/qorerl/envs/learner/bin/python
export SUITE=/workspace/results/b200-1p7b-pilot-new

HF_HUB_OFFLINE=1 "$PY" scripts/b200/experiment.py download
"$PY" scripts/b200/experiment.py prepare --suite "$SUITE" \
  --steps 10 --calibration-every 5 --evaluation-scope model_logits \
  --approval auto --max-logprob-gap 0.1
"$PY" scripts/b200/experiment.py run --suite "$SUITE" --stage bf16
```

The runner performs both environment verifications and role-specific preflights, records device memory, runs training, and invokes `validate-run --min-updates 2 --check-checkpoints --max-logprob-gap 0.1`. The final audit exits nonzero on the recorded numerical failure; do not interpret the training command's exit code 0 as an accepted baseline.

The GPU Pod was deleted after evidence collection and the empty Pod list was verified. Initial/final checkpoints, failure logs and native kernel caches remain on the network volume. Storage continues billing while retained. The run used 200 GB of provisioned network storage; the broader three-stage runbook retains its larger storage recommendation.
