# SmoothQuant 三个候选为什么都变差？

[English](README.md) · **简体中文**

三个拒绝结果均已复现。本次对照没有发现乘除方向、通道轴、误改原始权重或随机前向导致结果错误的证据；确认的问题是：**校准采样覆盖过窄，BF16 平滑变换会增加舍入误差，候选收益又依赖层组合和评估上下文。** 目前既不能宣布 SmoothQuant 不适合 MXFP8，也不能宣布换一个 alpha 或采样方法就修好了。

诊断没有批准或发布任何候选。候选至少改善 1% 的要求、跨引擎最大 log-prob 差异不超过 0.1 的要求均未改动。

## BF16 的根因定位还没有闭环

[固定权重实验](../../2026-11-29-bf16-logprob-diagnosis/README.zh-CN.md)确认 learner 和 rollout 的原始权重一致。[H200 算子对照](../../2026-11-29-h200-bf16-diagnosis/README.zh-CN.md)复现了 RoPE 的不同舍入路径，发现 residual/norm 的计算与中间结果保存方式会影响输出，相同输入上的 attention 也可能不完全相同。这些是具体的差异来源，尚未得到能通过全部失败样本的最小组合修复。

B200 上，batch invariance 将 162 个加法回答 token 的 rollout prefill/decode 自身差异降到 2.3841858e-7，但 learner/rollout 最大差异仍为 **1.1105541**。另一轮真实 GSM8K BF16 训练的最大差异为 **0.6161676**。这是不同实验，不能当作同一输入上的优化前后对比。[详细证据](../README.zh-CN.md)。

还需要：对剩余失败上下文逐项替换对应算子、找到能消除最终误差的最小组合、回归加法/GSM8K 与不同批处理和 prefill/decode 形态，再在初始权重及更新后的权重上重跑 BF16 验收。整模型 FP32 仅是诊断对照，不算 BF16 验收通过。

下面的 SmoothQuant 对照全部发生在 **learner 内部**，比较当前方案、候选方案与同一个 BF16 reference。因此它可以独立研究候选变差的原因，但不能解决或证明跨引擎一致性。

## 先确认复现的是同一场实验

恢复原始第 5 批之后的 checkpoint，直接重放保存的第 6–10 批轨迹，不重新采样。两轮诊断的 loss、gradient norm、更新前最大 log-ratio 都与原记录一致，差值为零。第二轮还与原始第 10 批 checkpoint 对比：**423 个模型张量逐位一致**，优化器更新次数均为 7。[训练重放](update-replay.json)、[最终权重比较](sampling-controls/final-replay-check.json)、[环境](sampling-controls/environment.json)、[来源清单](manifest.json)。

| 批次 | 当前方案 logits relative L2 | 原始候选 relative L2 | 误差增加 |
| --- | ---: | ---: | ---: |
| 5 | 0.0189391582 | 0.0190974694 | 0.84% |
| 7 | 0.0217431146 | 0.0228660588 | 5.16% |
| 9 | 0.0230269556 | 0.0298471826 | 29.62% |

六个原始数值全部精确复现。重复执行当前方案，logits 逐位一致；诊断前后的原始投影权重和生效 recipe 身份保持不变。此次补存了原始输入、权重及拟合 S，原先拒绝日志没有保存这些张量。[窗口 5](step-000005/result.json)、[窗口 7](step-000007/result.json)、[窗口 9](step-000009/result.json)。

第一轮诊断完成全部窗口后，最终检查器错误地假定 TE 的 state dict 全是张量，其中实际有一个 `None`。修正检查器后，第二轮完成全部 checkpoint 比较。这是诊断脚本的问题，不是校准计算失败。

## 1. 公式没有写反，但 BF16 平滑变换并非数值恒等

代码按对应输入通道计算 `X / S` 和 `W * S`，随后分别转换回 BF16，再进入 MXFP8 量化。保存的相同操作数在 FP64 下计算，变换前后线性输出的相对 L2 误差约为 4e-17。这排除了这些操作数上的方向或轴错误，但不代表 BF16 中也精确等价。

对照实验只把四个 recipe 投影的计算核换成 `torch.nn.functional.linear`。全 1 系数时，其完整模型输出与原来的 BF16 reference 完全一致，说明本次对照中换 GEMM 本身没有引入可见差异。

| 批次 | 全 1 的 S，仅 BF16 | 拟合 S，仅 BF16 | 2 的整数次幂 S，仅 BF16 |
| --- | ---: | ---: | ---: |
| 5 | 0 | 0.0136417135 | 0 |
| 7 | 0 | 0.0136202666 | 0 |
| 9 | 0 | 0.0163509803 | 0 |

表中是相对 BF16 reference 的完整 logits relative L2。固定局部输入时，拟合 S 的 BF16 线性输出误差约为 0.27%–0.31%，后续层继续传播这类变化。测试范围内，2 的整数次幂缩放保留 BF16 尾数，BF16-only 对照误差为零。

但把 S 取整为 2 的整数次幂也改变了候选本身，不能称为对原始 S 的单因素修复。开启 MXFP8 后，这种候选在第 9 个窗口仍使误差增加 **12.44%**。所以舍入是已确认的一个机制，不是完整解释；这些误差范数不能直接相减来计算各因素占比。

## 2. 激活峰值下降，不代表 MXFP8 误差下降

第 5 个窗口、第 25 层中，held-out 激活最大值从 **322 降到 38**，但激活量化/反量化的相对 L2 误差从 **0.026324 增到 0.026708**；固定输入的原生线性输出误差从 **0.030966 增到 0.031297**。权重 block 的 peak/mean 中位数也从 2.94 增到 4.13。

平滑确实迁移了动态范围，但没有保证量化乘积更准确。原始 SmoothQuant 面向 W8A8；MXFP8 已对每 32 个 E4M3 元素使用独立的 E8M0、2 的整数次幂 scale。全通道 outlier 指标、MXFP8 block 量化误差和最终 logits 误差是不同目标。需要用真实格式评价候选，不能从“峰值变小”推导收益，也不能从此次失败推导平滑永远无效。[SmoothQuant 论文](https://arxiv.org/abs/2211.10438)、[NVIDIA MXFP8 说明](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/mxfp8/mxfp8.html)。

## 3. 哪些层一起改、用哪个 alpha，都影响结果

第 7 个窗口只修改 **第 25 层**，完整模型 logits 误差从 0.0217431 降到 0.0203642，改善 **6.34%**；四层一起修改却升到 0.0228661。但在相同 BF16 局部输入上，第 25 层自身的线性误差反而从 0.0309832 增到 0.0312819。局部指标有诊断价值，不能预测最终模型变化的方向。

探索性的 alpha 对照也没有找到统一赢家：alpha=0.25 在第 5 个窗口改善 2.85%；第 9 个窗口测试的 `{0, 0.25, 0.5, 0.75, 1}` 全部比当前方案差。这是在同一评估窗口上做事后分析，**不算独立验收，也不意味着可以直接在验收集上挑一个最优 alpha 发布**。

## 4. 采样覆盖有缺陷，但换采样方法尚未证明能解决问题

| 批次 | 第一条 prompt 长度 | 拟合行：prompt / response | 评估行：prompt / response | 覆盖题目 |
| --- | ---: | ---: | ---: | ---: |
| 5 | 100 | 64 / 0 | 36 / 28 | 1 / 4 |
| 7 | 119 | 64 / 0 | 55 / 9 | 1 / 4 |
| 9 | 126 | 64 / 0 | 62 / 2 | 1 / 4 |

`_calibration_prefixes` 把 prompt 行算入 128 行预算，依次消费轨迹。三个窗口都被第一条序列耗尽预算。`activation_windows` 用前半部分拟合，后半部分评估。去重可以区分相同上下文，却不会自动平衡题目，也不为回答预留预算。第 9 个窗口的评估几乎全是 prompt 位置。[覆盖数据](sampling-coverage.json)。

先做的探索性 response-only 对照：四道题各取 64 个回答输入位置，两题拟合、另外两题评估。alpha=0.5 在三个新评估窗口分别改善 **4.28%、5.09%、5.35%**。但这同时改变了总行数、拟合数据和评估数据，不能据此定位哪个因素造成改善。

因此补了一组严格对照：评估始终固定为 **第 3、4 道题相同的 64 个回答输入位置**，拟合行数固定为 64，alpha 固定为 0.5，只替换拟合数据：

| 批次 | 当前方案 | 原始单题 prompt 拟合 S | 两题 prompt 拟合 S | 两题 response 拟合 S |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.01307047 | 0.01354602 | 0.01269838 | 0.01343787 |
| 7 | 0.01446928 | 0.01296534 | 0.01432346 | 0.01436107 |
| 9 | 0.01409730 | 0.01412572 | 0.01470650 | 0.01436529 |

均为完整模型 logits relative L2，越低越好。同一组第 7 窗口原始 S，在原评估上失败，在这里却改善 **10.39%**。仅使用回答数据拟合并不稳定优于其他方法，第 9 窗口的三种拟合在这份评估上也都没有收益。

这证明结果对拟合与评估覆盖敏感，没有证明某种新采样方法一定更好。两题 prompt 拟合的 64 行含 3 个共享初始上下文，实际有 61 个不同上下文。response 输入行从 prompt 之后开始，不包括预测第一个回答 token 的位置。[对照 5](sampling-controls/step-000005/sampling-controls.json)、[对照 7](sampling-controls/step-000007/sampling-controls.json)、[对照 9](sampling-controls/step-000009/sampling-controls.json)。

## 下一步应该做什么

1. 明确独立的拟合、候选选择、最终验收题目集，规定 prompt/response 预算并输出覆盖情况；调候选前锁定验收集。
2. 候选生成要面向原生 MXFP8 和联合 logits 目标。保留当前方案作为基线，研究选择性更新层及有限的 alpha/S 变体，而不是发现 outlier 就全部修改。
3. 单独量化平滑的舍入影响。2 的整数次幂 S、融合或更高精度的变换都可以作为研究候选，但要另验反向传播、性能和质量。
4. 保持现有拒绝标准，并继续解决 BF16 跨引擎差异，之后才能宣称通过 RL 基准验收。

本次只增加**诊断工具与文档**，没有修改生产流程的采样、拟合、审批或执行策略。

## 如何重现及找到原始证据

固定镜像、代码与卷信息见[清单](manifest.json)。24 GB checkpoint 和张量采集保存在原 network volume，不提交到 Git。三个原始张量文件已下载到本机，并核对 [SHA-256](raw-sha256.txt)。

```bash
cd /opt/QoreRL
export PYTHONPATH=/opt/QoreRL HF_HOME=/opt/qorerl/model-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
ROOT=/workspace/results/b200-calibration-diagnostic-20261129
/opt/qorerl/envs/learner/bin/python scripts/b200/diagnose_smoothquant.py \
  --run "$ROOT/04-smoothquant-resume/run" \
  --related-run "$ROOT/03-smoothquant-r2/run" \
  --checkpoint "$ROOT/03-smoothquant-r2/run/checkpoints/step-000005" \
  --out /workspace/results/new-factor-diagnosis
# 加 --sampling-controls，并换一个新的 --out 目录，重跑固定评估数据的拟合对照。
```

脚本专门对应已保存的第 5/7/9 窗口和第 10 批 checkpoint，重放已有训练更新，不是生产校准入口或新一轮验收。[事前诊断方案](protocol.json)。GPU 已在备份后停止，Pod 和卷保留，存储仍计费。
