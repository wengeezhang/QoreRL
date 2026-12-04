# Qwen3-8B 4-Arm GSM8K Comparison Summary

| Arm | Test-200 Step 0 | Test-200 Final | Test-200 Best | Train Reward (First 20 → Last 20) | Mean `|Δlog p|` | Mean Clip % | Calib Applied / Windows (Mean s) | Mean Step Sync s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `direct_mxfp8` | 46.0% | **91.0%** | 92.0% | 71.1% → 92.3% | 0.00975 | 0.099% | 0/0 | 19.48s | 178970 |
| `selective_sq` | 46.0% | **92.5%** | 92.5% | 71.1% → 91.6% | 0.00989 | 0.105% | 2/4 (15.98s) | 19.33s | 175686 |
