# 2026-12-03 B200 四组对照实验：`Qwen3-8B` 60 步 GSM8K 训练与校准对比

[English](README.md) · **简体中文** · [顶层完整深度分析报告](../../b200-qwen3-8b-4arms-report.zh-CN.md) · [`04-selective-sq` 可视化报告](report-selective-sq.html) · [`03-local-sq` 可视化报告](report-local-sq.html)

本目录归档了在单张 NVIDIA B200（`183,359 MiB` HBM3e，Runpod `US-NE-1` 临时实例 `2qgvscp0up1rix`，取回证据后已立即销毁并确认零残留计费）上完成的 **`Qwen/Qwen3-8B`（`b968826d9c46dd6066d109eabc6255188de91218`，36 层）× GSM8K × 60 步** 四组同起点（`seed=42`，提交 `c10285e`）对照原始证据。

完整实验方法论、逐窗数据拆解、`Relative L2` vs `KL` 关键科学发现及底层显存/权重同步工程优化详见顶层报告：**[docs/b200-qwen3-8b-4arms-report.zh-CN.md](../../b200-qwen3-8b-4arms-report.zh-CN.md)**。

## 四组核心指标速览

| 实验组 | `Test-200` 曲线（`Step 0 → 20 → 40 → 60`） | `Test-200` 终局 / 最高 | 训练集合计正确率（前 20 → 后 20 步） | Mean `\|Δlog p\|` | Mean Clip % | 校准采纳 / 总窗口（均耗） | 墙钟耗时 | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-bf16` | `42.5% → 85.5% → 91.0% → 91.5%` | **`91.5%`** / `91.5%` | `84.4%` (`70.9% → 90.9%`) | **`0.00578`** | **`0.052%`** | `0 / 0` | `31.8 min` | `175,610 MiB` |
| `02-direct-mxfp8` | `46.0% → 88.5% → 92.0% → 91.0%` | `91.0%` / **`92.0%`** | **`84.9%`** (`71.1% → 92.3%`) | `0.00975` | `0.099%` | `0 / 0` | `36.0 min` | `178,968 MiB` |
| `03-local-sq` | `46.0% → 86.0% → 91.0% → 90.0%` | `90.0%` / `91.0%` | `84.9%` (`70.8% → 91.9%`) | `0.00926` | `0.103%` | `3 / 3` (`0.25s`) | `72.0 min` | `178,146 MiB` |
| `04-selective-sq` | `46.0% → 84.5% → 91.0% → 90.5%` | **`90.5%`** / `91.0%` | `84.0%` (`71.1% → 91.9%`) | `0.00932` | `0.104%` | **`2 / 4` (`6.19s`)** | **`60.7 min`** | **`175,688 MiB`** |

## 目录结构

- `report-selective-sq.html`：`04-selective-sq` 离线独立校准分析面板（含 4 个校准窗口的候选计分板、单层门控表与 `compare_local` 同台对照）。
- `report-local-sq.html`：`03-local-sq` 离线校准分析面板。
- `evidence/suite_manifest.json`：实验套件清单、数据集 SHA256 与配置哈希。
- `evidence/comparison-summary.json` / `comparison-summary.md`：四组汇总指标。
- `evidence/preflight/`：`learner` 与 `rollout` 双环境原生 B200 预检通过报告。
- `evidence/01-bf16/`、`02-direct-mxfp8/`、`03-local-sq/`、`04-selective-sq/`：各组完整的 `eval.jsonl`、`metrics.jsonl`、`calibration.jsonl`、`publications.jsonl`、`summary.json`、`audit/` 与 `device-memory.json`（为控制 Git 仓库体积未纳入每组约 `7 MB` 的逐 token `trajectories.jsonl`，原始全量归档包 SHA256 为 `b323b0652fdebd36659ef67d9b173d95d385a48d6f0a7265c86ab6226c2a4b03`）。
