# Qwen3-8B NVFP4 GSM8K Comparison Summary

| Arm | Test-200 Step 0 | Test-200 Final | Test-200 Best | Train Reward (First 20 → Last 20) | Mean `|Δlog p|` | Mean Clip % | Calib Applied / Windows (Mean s) | Mean Step Sync s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `direct_nvfp4` | 52.5% | **92.0%** | 92.0% | 76.6% → 89.5% | 0.01859 | 0.245% | 0/0 | 15.98s | 175490 |
| `nvfp4_selective_sq` | 51.5% | **89.0%** | 91.5% | 72.5% → 89.4% | 0.01936 | 0.290% | 2/5 (22.02s) | 14.29s | 175492 |

## Frozen-Input KL Probe Trajectory (`nvfp4_selective_sq` · digest `d3ea736bd9df5023` · 64 rows)

| Step (`opt`) | Decision (`Selected`) | Frozen Uncalibrated (`S=1`) KL | Frozen Current KL | Frozen Candidate KL |
| --- | --- | --- | --- | --- |
| Step 1 (`1`) | `proposed` (`only_L3:power_of_two@a0.5`) | `0.005083` | `0.005083` | `0.004040` |
| Step 11 (`10`) | `no_gain` (`only_L34:continuous@a0.5`) | `0.004597` | `0.004878` | `—` |
| Step 23 (`20`) | `proposed` (`only_L9:power_of_two@a0.25`) | `0.007204` | `0.008587` | `0.009110` |
| Step 41 (`30`) | `no_gain` (`all_fitted:power_of_two@a0.25`) | `0.012809` | `0.028651` | `—` |
| Step 58 (`40`) | `no_gain` (`only_L6:continuous@a0.5`) | `0.007153` | `0.012293` | `—` |
