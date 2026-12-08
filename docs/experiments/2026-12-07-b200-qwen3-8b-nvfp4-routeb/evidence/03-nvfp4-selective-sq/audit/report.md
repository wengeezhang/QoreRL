# QoreRL native_smoke_acceptance

Result: **failed**

- **pass · native_execution**: Requires native backends and an execution summary; CPU fixtures cannot pass.
- **pass · completed**: Run status: completed.
- **pass · incident**: An incident.json means this segment stopped on an error.
- **pass · placement**: Worker node and assigned GPU IDs must match the requested placement.
- **pass · environment_and_allocator_peaks**: Need CUDA/device/package and allocator-peak evidence from both executing engines. Separate process peaks must not be summed into a simultaneous device peak.
- **pass · finite_training_metrics**: Need loss, gradients, actual update counts and same-snapshot mean/max log-prob gaps.
- **pass · optimizer_updates**: 50 updates in this segment; require 2 with consistent counters.
- **fail · same_snapshot_logprob_gap**: Maximum absolute token log-prob gap: 30.483867645263672; user-selected bound: 0.1. No universal default tolerance.
- **pass · publication_acknowledgments**: Every recorded publication requires matching acknowledgments from all replicas.
- **pass · sampling_after_publication**: Each batch must use the last acknowledged preceding policy and finite per-token log-probs; batch steps must be complete. This does not independently verify loaded tensor contents.
- **missing · checkpoint_contents**: Use --check-checkpoints to compare local model tensors and optimizer state (CPU RAM roughly two checkpoints plus deserialization overhead).
- **pass · complete_readable_artifacts**: All available artifacts parsed within the validation read budget.

## Not assessed

- Resumed-vs-uninterrupted optimizer and output equivalence
- Injected publication failure and fail-closed serving
- Simultaneous device-wide peak memory and non-PyTorch allocations
- Gradient normalization across workloads; independent post-refit weight/output checks
- Held-out task quality, multiple seeds and end-to-end cost benefit
