# BF16 两端一致性：加法回归与 GSM8K 对照

[English](bf16-diagnosis.md) · **简体中文**

保留原加法失败样本作为回归，用 GSM8K 检查真实推理输入是否也有差异。换数据集后通过，不代表原问题已经修复。采样 token 的最大 log-prob 绝对差阈值保持 **0.1**。

[此前 B200 证据](experiments/2026-11-29-bf16-logprob-diagnosis/README.zh-CN.md)显示权重一致但输出不一致。本轮先复现，再把同一份保存的输入送入第一层两端对应算子，区分当前算子误差与上游累积误差。H200 可以定位 BF16，但更换 GPU 可能更换 kernel，需要重新记录驱动与后端；它不能替代 B200 原生 MXFP8 验收。多轮诊断之间保留同一个 Pod。

## GSM8K 数据与奖励

无需 GPU 即可执行：

```bash
uv run python scripts/b200/prepare_gsm8k.py --out results/gsm8k \
  --train-count 128 --test-count 64 --seed 42
```

固定上游提交 `3101c7d5072418e28b9008a6636bde82a006892c`，记录源文件、子集的 SHA256 及原始行号。从各自的 train/test split 抽取 128/64 题，不根据模型答题结果筛选。原加法记录不修改。

训练配置增加 `task_id: "gsm8k"` 和 `task_options`，后者包含 `data_path`、`sha256`。相对路径按配置文件目录解析，启动与恢复均检查数据哈希。初始预算使用 `max_new_tokens: 512`、`max_model_len: 2048`，仍需观察截断率；prompt 超限会报错，不静默截断。

Prompt 只包含题目，要求推理后以 `#### <number>` 结束，不包含标准解题过程。奖励比较最终数值，支持等值的小数和千位分隔符，不要求推理文本与标准答案相同。没有标记、多个标记或非法数值均得零分，并单独输出 `final_answer_valid_fraction`。原有组内有效优势比例、截断率和真实更新次数照常记录。复杂题目仍可能全部答错，不能保证产生有效梯度。测试子集不参与训练和校准。

## 固定权重的诊断顺序

完整可执行命令见[英文版](bf16-diagnosis.md#frozen-comparison-before-optimization)，两端使用已固定依赖环境，并分别把 learner/rollout 的 `bin` 放入 `PATH`。

1. 恢复原 `step-000000`，重放加法第 2、6 批并导出 canonical weights。
2. 捕获问题样本 `6-24-2` 的第一层算子边界。
3. 两端分别重放同一份 learner 输入，比较 QKV、Q/K norm、attention 输出投影、MLP 输入投影和 down projection。明确转换 QKV 的分组打包顺序；learner 的 RMSNorm+投影是一个组合算子。
4. 使用相同初始权重采集固定 GSM8K 问题，先运行 2 批，即 8 题 × 4 个回答，保存 token 与行为概率；根据实际耗时和截断情况扩大覆盖。
5. Learner 和 rollout 都重放这些固定轨迹，分别记录完整序列 prefill 和增量 decode 的差异，不执行优化器更新。

`--trace-operators` 捕获边界，`--operator-inputs` 指定两端共享输入；`summarize_operator_replay.py` 无需 GPU 就能汇总。Attention 的 Q/K/V 边界保存在真实模型执行上下文中，该工具目前不独立重放 attention 内核。原生整模型捕获可能有不同的序列长度，但独立算子重放使用相同形状、相同数值。

`sample_gsm8k.py` 负责采集冻结权重轨迹，`diagnose_logprobs.py --frozen-records` 负责评分，`summarize_logprob_diagnostic.py` 负责汇总。样本记录绑定初始 checkpoint、模型版本和 policy。完整 logits/hidden tensors 保存在卷中，避免每次分析重新跑 GPU。

最终验收要同时覆盖原加法、GSM8K、真实训练批次、多个长度和恢复行为。任何后端或精度变更都单独标为消融。单个算子对齐、或者整模型 FP32 对照通过，都不能直接宣称 BF16 已通过。
