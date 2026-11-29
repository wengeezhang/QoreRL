# QoreRL development roadmap

The checkboxes track implementation. Native GPU validation and evidence of a benefit are separate milestones. See the [design document](design.md) for the architecture.

## P0 · Validate the native BF16 baseline

- [x] Add GPU environment preflight and a separate JSON/Markdown smoke audit for real updates, checkpoint tensor changes, publication acknowledgments and sampled-token log-prob gaps. Record executing-process versions and allocator peaks. Local tests cover acceptance logic. Native BF16 execution was observed on 2026-11-29; numerical acceptance failed, while recovery and task quality remain unvalidated. [Runbook](docs/gpu-validation.md)

- [x] Add explicit separate/collocated Ray placement, serialized collocated startup, a configurable vLLM memory budget, and placement changes on checkpoint resume. CPU workflow and logical-GPU scheduling tests cover the control path. The 2026-11-29 B200 BF16 pilot also exercised CUDA coexistence; other workloads remain unvalidated.
- [x] Run the single-B200 BF16 pilot: 10 batches, 2 actual optimizer updates, both executing-process allocator peaks, sampled device peak, fixed environments and commands. [Evidence](docs/experiments/2026-11-29-b200-bf16-pilot/README.md). Native calibration and low-precision integration diagnostics are recorded in P1; numerical acceptance remains open.
- [x] Replay the BF16 discrepancy at frozen initial weights. The 32-trajectory B200 diagnosis reproduced the 1.3100 gap, verified 226 rollout tensors exactly, and traced divergence from the first decoder block. [Evidence and ablations](docs/experiments/2026-11-29-bf16-logprob-diagnosis/README.md).
- [ ] Resolve BF16 execution-path differences before accepting an MXFP8 training benchmark. Output-head FP32 and separate residual/RMSNorm ablations still fail the predeclared 0.1 bound. Whole-model FP32 reaches 0.04967 on 162 tokens but also changes the vLLM attention backend; it is a diagnostic control, not BF16 acceptance. Compare corresponding operations on identical inputs, isolate the necessary fix, then repeat the original pilot and a broader regression suite. Do not silently widen the gate.
- [x] Complete two real BF16 optimizer updates and refits with nonzero within-group advantages; checkpoint comparison found 173 changed model tensors and all publications were acknowledged.
- [ ] Independently read back rollout weight contents and verify resumed-versus-uninterrupted outputs on GPU; protocol acknowledgments alone do not prove these properties.
- [ ] Profile and reduce CPU weight publication overhead (19.157 seconds per batch in the pilot) while retaining portable isolated-environment transport and publication identity checks.
- [ ] Prepare a validation workload with enough nonzero within-group advantages: 8/10 pilot batches skipped optimization. SmoothQuant refresh intervals count actual optimizer updates, not batch versions.
- [ ] Check loss and gradient normalization with EOS, length truncation, variable-length samples and different microbatch sizes.
- [ ] Interrupt and resume training, then inject a publication failure. Verify optimizer, progress and version recovery, and that a partially updated replica stops serving. Measure reproducibility on GPU.
- [x] Publish the [B200 pilot report](docs/experiments/2026-11-29-b200-bf16-pilot/README.md) with `native_gpu_executed: true` and `native_gpu_acceptance: failed`. Numerical agreement and recovery remain separate, outstanding gates.

The [execution guide](docs/ray-grpo.md) gives the entry points and acceptance criteria. BF16 and independent native low-precision integration runs completed; numerical acceptance still fails. [B200 calibration evidence](docs/experiments/2026-11-29-b200-calibration/README.md) records three rejected joint candidates across ten batches and a checkpoint resume.

## P1 · Validate the first native low-precision recipe

The [MXFP8 and Hadamard guide](docs/recipes/mxfp8-hadamard.md) describes the implementation. Measuring its GPU benefit requires the reproducible BF16 baseline from P0.

- [x] Implement native MXFP8 training, export and rollout for selected MLP down projections, with a fixed Hadamard comparison. Specify the precision of the forward pass, input gradient (Dgrad) and weight gradient (Wgrad). Keep other layers in BF16.
- [x] Define recipe specifications, include options in their identifiers, save fixed signs and targets, and check compatibility on resume. Dynamic SmoothQuant also versions its smoothing factors by content.
- [x] Validate model, shape, hardware and backend support at startup. Report unsupported combinations explicitly.
- [ ] Validate NVFP4 forward, Dgrad, Wgrad, candidate calibration and publication on native GPUs with matched weights and inputs. Record numerical results on both sides of refit, recovery behavior, gains and overhead.
- [ ] Run operator probes and all three GRPO configurations on GPU. Verify nonzero updates, refit and resume, and compare the native quantizers.
- [ ] For each recipe, publish its source, reproducible configuration, workload, numerical results, training quality, memory and end-to-end cost. Include failures and neutral results.
- [x] Keep canonical weights, rebuild vLLM's rotated and quantized weights and kernel-layout caches after refit, and acknowledge a version only after successful installation. Initial publication and ordinary weight refits executed on B200. Nontrivial factor replacement and independent cache/output read-back remain unvalidated.
- [ ] Reuse SmoothQuant's transformed and quantized training weights across microbatches within one optimizer step. Implementation is deferred until native correctness and profiling are established.
  - Keep canonical model weights and FP32 optimizer master weights unchanged in meaning. Build `W_eff = W * S` and its quantized representations once while both `W` and `S` remain unchanged, then reuse them for subsequent microbatches. Inputs still require their own transform and quantization.
  - Preserve autograd connectivity to canonical weights and the mapping `dW = dW_eff * S`. Cache numerical representations without reusing a backward graph that has already been freed.
  - Invalidate on every actual optimizer update, smoothing-factor change, checkpoint restore or weight reload, and incompatible device, dtype or layout changes. Do not use only the published `weight_version`: one learner update can contain multiple optimizer steps.
  - Compare cached and uncached outputs, input/weight gradients and parameter updates across gradient accumulation, multiple update epochs, factor refresh and resume. Measure weight transform/quantization calls, GPU time, peak memory and end-to-end training cost; fewer repeated operations alone do not establish a speedup.
- [ ] Once measurements establish a benefit, optimize the FWHT CUDA kernel, repeated weight transforms, cache memory use and synchronization cost. Then expand to MoE and parallel execution.

Acceptance requires reproducible BF16 and MXFP8 comparisons on the same workload and a way for users to confirm the configuration that ran. Each additional method and combination needs its own evaluation.

## P1 · Observe recipes during training

[Recipe Insights](docs/recipe-insights.md) describes the current probes and what they measure. Native B200 calibration evidence is now available; independent operator-probe validation remains pending.

- [x] Add opt-in probes that rotate through two layers every 20 steps by default. Bound the input rows and bytes copied from canonical weights. Replay the three forward configurations with paired inputs and weights captured before the update, and record versions and failures.
- [x] Reuse SmoothQuant calibration logs for per-window current/candidate charts, outlier evidence, and review/publication history across explicitly linked run segments. Export HTML/SVG/PNG and label CPU simulation separately. No additional model replay. Three real B200 model-logits windows and their cross-resume association are recorded in the experiment report.
- [x] Provide a live layer view, standalone HTML reports and a clearly labeled synthetic demo. Allow diagnostics to change on resume independently of the training recipe.
- [ ] Validate sampling, CUDA event timing and error measurements on native GPUs. Check RNG, parameters, gradients and training outcomes with and without probes. Measure total wall time and peak memory directly in addition to `probe_seconds` and the copy budget.
- [ ] Add Dgrad, Wgrad and gradient-direction probes when a concrete question warrants them. Retain paired references and account for the cost of saving upstream gradients and activations. Measure training quality separately.
- [ ] Compare train and rollout log-probability tails on the same snapshot and tokens, alongside end-to-end quality and cost. Define how to compare observation windows and report their coverage when layers are sampled at different steps.

## P1 · Observe, pause, adjust and resume

[Dynamic SmoothQuant](docs/recipes/dynamic-smoothquant.md) exercises this workflow.

- [x] Support known targets or automatic discovery, periodic candidate preparation, comparisons on held-out rows, manual or rule-based approval, checkpointing and coordinated publication. Allow direct import of fitted smoothing factors.
- [ ] Check checkpoint recovery and both engines' actual outputs on native hardware. Report local error, train–rollout log-probability differences, task quality, memory and time separately.
- [ ] Use independent prompts across batches to evaluate refresh intervals, candidate filters and joint application to several layers before expanding automatic approval.
- [x] Add an opt-in `evaluation_scope: "model_logits"` alongside the local tool: capture full-model BF16 inputs at current weights, fit all selected factors, and compare current and complete candidate logits against the same BF16 reference. No per-layer error prefilter. Preserve live state during replay, bind joint evidence to review, and show it separately in the viewer. CPU tests cover combined regressions, failure cleanup, and review/resume. B200 executed three joint evaluations and correctly retained the current state when all worsened; application, isolation and benefit validation remain open.
- [ ] Validate the joint mode on native hardware, including full BF16 execution, RNG/cache isolation, extra replay time and peak memory. Measure task quality separately from logits similarity. Add independent prompt holdouts and distribution-shift evaluation; the current bounded split uses distinct token rows that can share response history.
- [x] Diagnose the three native SmoothQuant rejections with exact saved-window replay: original scores reproduce, 423 final model tensors match, and controls separate BF16 transform rounding, MXFP8 quantization, layer/alpha choices and sampling coverage. No candidate deployment or threshold change. [Evidence](docs/experiments/2026-11-29-b200-calibration/factor-diagnosis/README.md).
- [ ] Replace order-dependent calibration coverage with an explicit, tested sampling policy and independent fitting/selection/acceptance prompt groups. Report prompt/response and distinct-context counts. Lock acceptance data before tuning; response-only fitting is not yet proven superior.
- [ ] Evaluate format-aware candidate generation and transform rounding on native MXFP8, including selective layers, bounded alpha choices and power-of-two factors. Keep production behavior unchanged until independent validation; the diagnostic variants do not establish an RL quality gain.
- [ ] Consider log-probability/KL criteria and candidate subset search after measuring the joint mode. A rejected combination currently stays rejected; the framework does not search for a better subset automatically.
- [ ] Distinguish invalid numerical states, statistical anomalies and loss of training quality. Record evidence, possible causes and supported adjustments. Treat outliers and negative gradient cosines as observations that need investigation.
- [ ] Make warning and pause conditions configurable and define safe stopping points. Save incidents separately from the most recent complete recovery checkpoint.
- [ ] Check compatibility after configuration changes and implement explicit migrations. Specify which model, optimizer and recipe states to preserve, reset or rebuild.
- [ ] Extend checkpoints when adding a data cursor, scheduler or randomized recipe state. Record the schema, configuration and source checkpoint.
- [ ] Coordinate learner and rollout for changes to the forward policy. Clear stale in-flight data, republish and sample again. Keep compatibility checks for existing runs until each migration is defined.

Acceptance means a user can select a supported adjustment from the evidence, resume, verify what took effect, and compare quality and cost before and after. General automatic selection and hot switching are later work.

## P2 · Extend execution and interfaces as workloads require

| Work item | When to start | Acceptance criteria |
| --- | --- | --- |
| Multi-rank native learner | A model needs model or data parallelism after single-rank GPU validation | Use Megatron's native optimizer, schedule, gradient synchronization and sharded checkpointing. Allow a multi-rank update loop. |
| Pluggable policy objective | A second algorithm or correction recipe needs it | Separate objective selection from backend execution. Preserve gradient, mask and loss aggregation semantics. |
| Token log-probability or fused-loss interface | Vocabulary parallelism or logit memory becomes a bottleneck | Avoid gathering full `[B,S,V]` logits and verify parallel loss and gradient equivalence. |
| Sharded, bucketed or GPU weight transfer | Full CPU export becomes a memory or synchronization bottleneck | Separate version metadata from the transfer payload or handle. Acknowledge only a complete installation and stop serving after a failed install. |
| Independent task and reward selection | A second task or dataset arrives | Decouple the task from the backend. Support independent scorers and recovery of dataset state. |
| Dynamic batching and sequence packing | Padding or variable-length workloads measurably raise cost | Preserve per-response and valid-token reductions. Check masks at boundaries, reordering and gradient accumulation. |
| Cache, CUDA graph and performance work | Native correctness is established and a profile identifies the cost | Verify cache and graph references after refit. Measure actual execution, numerical behavior and cost. |
| Asynchronous rollout and training | Measurements identify synchronous waiting as a major bottleneck | Decouple published versions from batch steps. Define staleness, correction and discard policies. Retain the behavior log probabilities and version used to collect each sample. |
| Extend Ray resource and lifecycle management | Worker groups, offload or another scheduling scheme needs it | Build on the separate/collocated placement boundary; keep scheduling, memory lifecycle and training orchestration responsibilities explicit. |

Execution can evolve while sample identity, behavior log probabilities, recipe identity, publication acknowledgments and recovery boundaries stay explicit. Use versioned schemas and migrations for protocol changes.

## Long-term research · From candidate comparisons to adaptation

- [ ] Revisit BF16 activations for Wgrad, selective higher precision, scaling, rotations and their combinations on native kernels. Include the costs of retaining activations, calibration, transforms and synchronization.
- [ ] Compare interventions on the same snapshot and samples to isolate them from distribution changes. Use separate data to select and evaluate candidates.
- [ ] Test whether gradient diagnostics predict learning gains. Establish evidence for the scope of any proposed error threshold.
- [ ] Use reproducible evidence to recommend supported adjustments for user approval, then study automatic actions with explicit budgets, acceptance conditions, follow-up measurements and recovery.

In the [archived tiny-MoE experiment](docs/experiments/2026-11-08/README.md), a negative gradient cosine triggered an intervention that failed to improve the local direction. The archive records the evidence behind that finding. Further validation is needed before adopting the intervention as a recipe or default calibration rule.
