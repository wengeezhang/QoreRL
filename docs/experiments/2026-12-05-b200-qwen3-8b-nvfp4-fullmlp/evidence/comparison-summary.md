# Qwen3-8B NVFP4 GSM8K Comparison Summary

| Arm | Test-200 Step 0 | Test-200 Final | Test-200 Best | Train Reward (First 20 → Last 20) | Mean `|Δlog p|` | Mean Clip % | Calib Applied / Windows (Mean s) | Mean Step Sync s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `direct_nvfp4` | 65.0% | **86.0%** | 86.0% | 67.0% → 74.4% | 0.06386 | 1.123% | 0/0 | 16.00s | 182592 |
| `nvfp4_selective_sq` | 67.5% | **88.5%** | 88.5% | 66.4% → 85.3% | 0.07044 | 0.927% | 1/6 (110.01s) | 15.88s | 180828 |

## Frozen-Input KL Probe Trajectory (`nvfp4_selective_sq` · digest `9ca674bb050ffd27` · 64 rows)

| Step (`opt`) | Decision (`Selected`) | Frozen Uncalibrated (`S=1`) KL | Frozen Current KL | Frozen Candidate KL |
| --- | --- | --- | --- | --- |
| Step 1 (`1`) | `proposed` (`only_L2_down:power_of_two@a0.5`) | `0.082988` | `0.082988` | `0.080546` |
| Step 10 (`10`) | `no_gain` (`only_L1_down:continuous@a0.25`) | `0.120231` | `0.110617` | `—` |
| Step 20 (`20`) | `no_gain` (`positive_subset:continuous@a0.25`) | `0.045394` | `0.059300` | `—` |
| Step 31 (`30`) | `no_gain` (`—`) | `0.025925` | `0.030561` | `—` |
| Step 47 (`40`) | `no_gain` (`—`) | `0.037863` | `0.027761` | `—` |
| Step 59 (`50`) | `no_gain` (`only_L3_fc1:continuous@a0.25`) | `0.065567` | `0.050799` | `—` |
