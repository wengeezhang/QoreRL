# Qwen3-8B NVFP4 GSM8K Comparison Summary

| Arm | Test-200 Step 0 | Test-200 Final | Test-200 Best | Train Reward (First 20 → Last 20) | Mean `|Δlog p|` | Mean Clip % | Calib Applied / Windows (Mean s) | Mean Step Sync s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nvfp4_hadamard` | 63.0% | **86.5%** | 86.5% | 73.0% → 83.1% | 0.08499 | 1.464% | 0/0 | 19.16s | 179818 |
| `nvfp4_selective_sq` | 64.0% | **89.5%** | 89.5% | 68.4% → 86.7% | 0.06447 | 0.987% | 3/6 (33.17s) | 21.39s | 180518 |

## Frozen-Input KL Probe Trajectory (`nvfp4_selective_sq` · digest `9ca674bb050ffd27` · 64 rows)

| Step (`opt`) | Decision (`Selected`) | Frozen Uncalibrated (`S=1`) KL | Frozen Current KL | Frozen Candidate KL |
| --- | --- | --- | --- | --- |
| Step 1 (`1`) | `proposed` (`only_L2_down:power_of_two@a0.5`) | `0.082988` | `0.082988` | `0.080546` |
| Step 11 (`10`) | `no_gain` (`—`) | `0.076592` | `0.035148` | `—` |
| Step 21 (`20`) | `no_gain` (`—`) | `0.048542` | `0.026441` | `—` |
| Step 35 (`30`) | `no_gain` (`—`) | `0.022021` | `0.017746` | `—` |
| Step 47 (`40`) | `proposed` (`only_L35_down:continuous@a0.5`) | `0.066213` | `0.025977` | `0.024157` |
| Step 60 (`50`) | `proposed` (`only_L2_down:power_of_two@a0.5`) | `0.030965` | `0.056095` | `0.050391` |
