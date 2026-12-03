# Qwen3-8B 4-Arm GSM8K Comparison Summary

| Arm | Test-200 Step 0 | Test-200 Final | Test-200 Best | Train Reward (First 20 → Last 20) | Mean `|Δlog p|` | Mean Clip % | Calib Applied / Windows (Mean s) | Mean Step Sync s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16` | 42.5% | **91.5%** | 91.5% | 70.9% → 90.9% | 0.00578 | 0.052% | 0/0 | 13.37s | 175610 |
| `direct_mxfp8` | 46.0% | **91.0%** | 92.0% | 71.1% → 92.3% | 0.00975 | 0.099% | 0/0 | 14.86s | 178968 |
| `local_sq` | 46.0% | **90.0%** | 91.0% | 70.8% → 91.9% | 0.00926 | 0.103% | 3/3 (0.25s) | 14.58s | 178146 |
| `selective_sq` | 46.0% | **90.5%** | 91.0% | 71.1% → 91.9% | 0.00932 | 0.104% | 2/4 (6.19s) | 14.72s | 175688 |
