# B200 experiment: Qwen3-1.7B, from BF16 to dynamic SmoothQuant

**English** · [简体中文](b200-experiments.zh-CN.md)

This is the first **native integration and numerical smoke experiment**, not a speedup or convergence benchmark. Run BF16 → direct MXFP8 → dynamic SmoothQuant on one B200. Each stage starts independently from the same pinned base checkpoint; the previous stage's trained weights are not reused. The scripts stop at a failed or incomplete acceptance gate.

**GPU status (2026-11-29):** The first single-B200 BF16 pilot completed 10 batches and 2 optimizer updates, with a sampled peak of 79.60 GiB and 316.01 seconds of driver runtime. Both preflights and checkpoint checks passed, but same-snapshot token log-probability agreement failed (maximum 1.3100 versus the predeclared 0.1 bound). MXFP8 and SmoothQuant were not started. [Results, fixes and exact source](experiments/2026-11-29-b200-bf16-pilot/README.md).

## 1. Build the environment on CPU before renting the GPU

### Checked base image and required source fixes

[CPU build and checks passed](https://github.com/wengeezhang/QoreRL/actions/runs/46169688794) for source revision `fafc6f0650498d539c103de2412b5e3c9c9fac42`. The pilot used this immutable base image, then applied the source fixes below:

```text
ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a
```

Anonymous registry access was verified. The image is **14.7 GiB compressed / 28.2 GiB unpacked**, including the pinned Qwen3-1.7B snapshot. Pulling/unpacking and model initialization still take time at Pod startup; dependency installation and CUDA extension compilation have already been done. [Retained CPU evidence](experiments/b200-cpu-image.json) records the image, source and model identities, lock hashes, weight shard hashes and exact import-check results. The CPU report records TE/Megatron imports as pending because that runner had no `libcuda.so.1`; both backends subsequently executed in the B200 pilot. GPU preflight must still pass for each deployment.

**The original image alone lacks four startup fixes.** Rebuild from source `682547a708784a3e01dd811878e49eed95011206` or later, or overlay that complete source archive under `/opt/QoreRL` and update `.source-revision`, as the [recorded pilot](experiments/2026-11-29-b200-bf16-pilot/README.md#reproduce-the-tested-source-and-commands) did. Do not repeat the old image unchanged.

Start with the **10-batch BF16 pilot in sections 2–3**. Its measured initialization and batch times determine whether to continue with the full three-stage suite.

### Rebuild when the environment or application changes

The manually dispatched [CPU build workflow](../.github/workflows/b200-image.yml) runs on a standard GitHub-hosted Linux x86_64 runner for this public repository. It compiles both environments, preloads the complete pinned model snapshot, checks package versions and offline model/config/tokenizer access, tests real SSH login and restart, and only then publishes a revision-tagged GHCR image and digest. Compiled dependency layers are cached separately so application-only fixes can reuse them. Your Mac is only the control terminal. The workflow does not rent a GPU. Native imports that require the injected NVIDIA driver are recorded as pending; GPU execution is not certified by this build.

The [Dockerfile](../environments/b200/Dockerfile) uses the digest-pinned `nvidia/cuda:13.0.2-devel-ubuntu24.04` image, Python **3.12.13**, and uv **0.12.3**. Build on **Linux x86_64** with adequate RAM and disk; CUDA compilation does not need a GPU. An ARM Mac emulating this build is not the intended build host. The runtime host needs an NVIDIA driver compatible with CUDA 13, normally **R580 or newer**, plus the NVIDIA container runtime. Check the actual driver against [NVIDIA's CUDA compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

| Dependency | Learner / driver | Rollout |
| --- | --- | --- |
| PyTorch | 2.13.0, CUDA 13.0 | 2.13.0, CUDA 13.0 |
| Ray | 2.49.2 | 2.49.2 |
| Transformer Engine, CUDA library and PyTorch extension | 2.18.0 | 2.18.0 |
| Megatron Bridge / Core | 0.6.2 / 0.19.2 | — |
| vLLM | — | 0.32.0 |
| Transformers | 5.12.1 | 5.19.0 |
| FlashInfer | 0.6.8.post1 | 0.7.0.post1 |

Bridge and vLLM have incompatible Transformers and FlashInfer requirements. Keep them in **two virtual environments**; Ray's `runtime_env.py_executable` selects each actor's interpreter. Both environments use the same Python, PyTorch, Ray and cloudpickle versions. See the release metadata for [Bridge](https://pypi.org/pypi/megatron-bridge/0.6.2/json) and [vLLM](https://pypi.org/pypi/vllm/0.32.0/json).

[`learner.txt`](../environments/b200/learner.txt) and [`rollout.txt`](../environments/b200/rollout.txt) pin all resolved Python dependencies and distribution hashes. The `.in` files record direct choices. `uv.toml` supplies the pinned releases' published metadata for source-only CUDA extensions, so lock resolution can run without compiling CUDA on a Mac. Installation first installs pinned build tools and PyTorch dependencies, then builds the CUDA extensions with build isolation disabled. `uv pip check` must pass. Do not use the repository's CPU `uv.lock` to upgrade these environments.

```bash
# From the repository root on a Linux amd64 build host:
docker build --platform linux/amd64 \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" \
  -f environments/b200/Dockerfile -t qorerl-b200:pilot .
```

For Runpod, select the published **image digest**, expose **TCP 22**, select a host with a public IP, and supply your SSH public key in `PUBLIC_KEY`. Keep the image's default command (or explicitly use `bash /opt/QoreRL/scripts/b200/start.sh`). It starts an SSH daemon with password login disabled and leaves training to your explicit command. Copy the **SSH over exposed TCP** command from Runpod's Connect panel; use that connection for SCP and visualization tunnels. [Runpod SSH requirements](https://docs.runpod.io/pods/configuration/use-ssh). This image does not include Jupyter or an HTTP terminal. The CPU workflow checks real SSH login and same-container restart; Runpod networking is still untested until deployment. If GHCR marks the new package private, configure a registry read credential or make this public-source image public before renting the GPU.

Building an image is separate from starting paid GPU compute. If already inside the exact CUDA development image, `bash scripts/b200/install.sh /opt/qorerl/envs` installs the two environments; then install this repository into each with `uv pip install --python …/bin/python --no-deps --no-build-isolation -e .`. Fast Hadamard 1.1.0 is built from its hash-pinned upstream release commit because the PyPI source archive omits its C++ sources. Transformer Engine uses headers from the pinned NVIDIA wheels, including cuDNN.

Suggested first-run resources: **1 B200, at least 128 GB host RAM (192 GB or more preferred), 500 GB free writable storage**, and a sufficiently large `/dev/shm` for Ray. A local Docker launch is:

```bash
mkdir -p workspace
docker run --gpus 'device=0' --shm-size=32g --rm -it \
  -v "$PWD/workspace:/workspace" qorerl-b200:pilot bash
```

The learners retain BF16 parameters, FP32 master parameters and Adam state. The BF16 pilot measured **10.324 GB initially and 24.088 GB after two optimizer updates** for a 1.7B checkpoint (decimal units). The suite saves initial/final checkpoints, and SmoothQuant additionally saves before/after accepted changes. Retaining all evidence can consume hundreds of GB. Check `df -h /workspace /dev/shm`; do not delete the evidence needed by acceptance or resume. GPU memory sharing is logical placement, not VRAM partitioning or offload.

## 2. Pin the model and prepare the three stages

Inside the container:

```bash
cd /opt/QoreRL
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/opt/qorerl/model-cache
export PY=/opt/qorerl/envs/learner/bin/python
export SUITE=/workspace/results/b200-1p7b-001

# The CPU build already included these files. Verify the cache without a download.
HF_HUB_OFFLINE=1 $PY scripts/b200/experiment.py download

$PY scripts/b200/experiment.py prepare --suite "$SUITE" \
  --steps 10 --calibration-every 5 --evaluation-scope model_logits \
  --approval auto --max-logprob-gap 0.1
```

The initial pilot has **10 batches**; only run its BF16 stage to measure load time and batch time. The calibration interval of 5 only configures the unused SmoothQuant template. Prepare a fresh 60-batch suite before the full three-stage experiment.

Model: `Qwen/Qwen3-1.7B`, revision **`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`**. All stages use seed 42, 4 prompts × 4 responses, microbatch 1, one update epoch, learning rate `1e-6`, response limit 64, context limit 512, one learner and one rollout colocated on the GPU, and vLLM memory fraction 0.2. Training uses the shared cache offline, preventing a model update between stages.

| Stage | Low-precision scope | SmoothQuant behavior |
| --- | --- | --- |
| `bf16` | None | None |
| `mxfp8` | `mlp.down_proj` in layers `[7, 15, 20, 25]` | None |
| `smoothquant` | Exactly the same four layers | S initially enabled on `[7, 15, 20]`; may extend to 25 only |

Layer indices are zero-based. Other projections remain BF16. With no offline artifact, initial factors are ones; this run tests **learning S during training**, not a pre-calibrated baseline. The first two runs cannot be resumed into the third because their recipe identities differ.

`--approval auto` explicitly chooses automatic approval of qualifying candidates for this pilot. The default is manual. A candidate must reduce held-out full-model logits relative L2 against the complete BF16 replay by at least **1% relative**, using the same weights and token positions. `0.1` is a **provisional smoke stop threshold** for the maximum absolute sampled-token learner/rollout log-prob gap, not a universal numerical-quality criterion. Record changes to it in a new suite; do not loosen it after a failed run merely to obtain a pass. There is no absolute logits-error cap in this pilot.

Preparation creates the three resolved configs and `experiment.json`, recording model revision, source revision, config hashes, dependency-lock hashes and the selected log-prob bound. Changing a config requires a new suite. To compare local candidate selection later, prepare a separate suite with `--evaluation-scope local` and the same workload; that does not replace joint logits validation.

## 3. Run in order and inspect the acceptance gates

```bash
$PY scripts/b200/experiment.py run --suite "$SUITE" --stage bf16
```

After the BF16 pilot, inspect `01-bf16/run/summary.json` (`seconds`, including initialization and checkpoints) and `metrics.jsonl` (`rollout_seconds`, `train_seconds`, `sync_seconds`). Compare first-batch time with later batches. These measured durations determine the next GPU budget; do not extrapolate the first compilation-heavy batch as steady throughput. Checkpoint and initialization costs are not included in the sum of those three per-batch timing fields.

When ready for the full matched experiment, create a **new** suite:

```bash
export SUITE=/workspace/results/b200-1p7b-full-001
$PY scripts/b200/experiment.py prepare --suite "$SUITE" \
  --steps 60 --calibration-every 20 --evaluation-scope model_logits \
  --approval auto --max-logprob-gap 0.1
$PY scripts/b200/experiment.py run --suite "$SUITE" --stage all
```

Each stage checks installed versions and the visible B200, preflights learner and rollout separately, trains, then runs the existing auditor with `--min-updates 2 --check-checkpoints --max-logprob-gap 0.1`. SmoothQuant additionally requires `--require-calibration`. No stage overwrites an existing output directory. A failed stage stops the sequence; diagnose and prepare a new suite instead of reusing old acceptance results.

```text
$SUITE/
  experiment.json, bf16.json, mxfp8.json, smoothquant.json
  01-bf16/                  # 02-mxfp8/ and 03-smoothquant/ have the same structure
    environment-*.log       # exact installed versions, hardware checks
    preflight-*/            # report.json + report.md, one per role
    train.log               # native execution; inspect this while waiting
    *.command.json          # argv, duration, return code
    gpu.csv                 # device-wide memory, utilization and power every 2 seconds
    run/                    # config, metrics, trajectories, checkpoints, publications, summary
    audit/                  # report.json + report.md
  03-smoothquant/calibration.html
```

In another shell, follow progress with `tail -f "$SUITE/01-bf16/train.log"` and inspect `gpu.csv`. Device samples include other processes and may miss sub-second peaks. Keep the GPU dedicated to this experiment and also retain the per-process allocator peaks in the native reports.

| Gate | Required evidence |
| --- | --- |
| BF16 | Native run completed; at least two real optimizer updates; finite/changed checkpoint parameters and optimizer state; acknowledgments and sampled policy identities agree; log-prob gap is within the declared bound |
| Direct MXFP8 | The same checks, plus native TE format/API preflight and successful training through the selected low-precision projections |
| Dynamic SmoothQuant | The same checks, plus linked calibration evidence, a qualifying joint candidate, apply/publication with changed recipe identity, and subsequent sampling from that identity |

Exit `0` means smoke acceptance passed, `1` failed, `2` incomplete. A training command can itself exit `0` while **awaiting manual review**; the stage only passes after its audit. If arithmetic responses all get identical rewards, advantages are zero and Adam does not update. Calibration counts **actual optimizer updates**, so 60 batches need not reach three calibration windows. Investigate task difficulty/reward variation; do not treat skipped updates as progress. Likewise `no_gain` is a valid numerical result, but cannot satisfy the “applied candidate” gate. A candidate applied only at the final batch has no subsequent rollout evidence and is insufficient on its own.

The explicit audit command, including reruns after diagnosing a failure, is:

```bash
$PY -m qorerl.cli validate-run --run "$SUITE/03-smoothquant/run" \
  --out "$SUITE/sq-audit-002" --min-updates 2 --check-checkpoints \
  --max-logprob-gap 0.1 --require-calibration
```

For BF16/MXFP8, use the corresponding run path and omit `--require-calibration`. Every audit output directory must be new. See [the audit's limitations](gpu-validation.md#what-remains-outside-this-audit): passing does not establish reward improvement, recovery equivalence, independent refit correctness, or a speedup. The three independently trained policies also generate different samples; their losses or calibration errors are not a matched-input causal comparison. The **within-window** current/candidate/BF16 logits comparison is matched.

## 4. View calibration and optionally review manually

```bash
$PY -m qorerl.cli inspect --run "$SUITE/03-smoothquant/run" --view calibration --port 8765
$PY -m qorerl.cli report --run "$SUITE/03-smoothquant/run" --view calibration \
  --out "$SUITE/smoothquant.html"
```

Use an SSH tunnel to view port 8765. HTML/SVG/PNG exports reuse `calibration.jsonl`; they never rerun the GPU. Check each window's full-model `current_relative_l2`, `candidate_relative_l2`, targets, decision and published recipe identity. [Calibration implementation and reference semantics](smoothquant-calibration.md).

For manual approval, prepare with `--approval manual`. Read `summary.json`'s `checkpoint` and `candidate_id`, inspect `candidate.json`, then explicitly resume:

```bash
$PY -m qorerl.cli train --config "$SUITE/smoothquant.json" \
  --resume CHECKPOINT_PATH --accept-candidate CANDIDATE_ID \
  --out "$SUITE/sq-resumed"
$PY -m qorerl.cli validate-run --run "$SUITE/sq-resumed" \
  --related-run "$SUITE/03-smoothquant/run" --out "$SUITE/sq-resumed-audit" \
  --min-updates 2 --check-checkpoints --max-logprob-gap 0.1 --require-calibration
```

Use `--reject-candidate` to decline. Later proposals may pause again; supply all relevant earlier segments with repeated `--related-run` for auditing/viewing. The resumed segment itself needs at least two updates. The runner never accepts a pending manual candidate for you.

## 5. Budget from the BF16 pilot

Build and verify the image on CPU first. Standard GitHub-hosted runner compute is free for public repositories; the workflow does not use paid larger runners. [GitHub runner pricing rules](https://docs.github.com/en/actions/reference/runners/github-hosted-runners#standard-github-hosted-runners-for-public-repositories). The CPU build and model download must finish before booking the B200.

At the quoted **$8.99/GPU-hour**, reserve **2–3 GPU-hours ($17.98–26.97)** for the first session, starting with the 10-batch BF16 pilot. An initial **$30–50** balance is enough to begin, subject to storage and other charges. This is a spending allowance, not a promise that all stages or first-time integration issues will fit in it. Use observed load, batch, checkpoint and synchronization times to revise the budget before continuing.

The earlier 6–10 hour allowance combined image setup, possible debugging and retries; it was not a measured training-duration estimate and should not be interpreted as required GPU time. Image pulling, initial model loading and GPU-specific kernel initialization still take time after rental. If debugging requires a lengthy code change, preserve evidence and stop the instance instead of leaving the GPU idle. No recharge or GPU instance creation is performed by this preparation.
