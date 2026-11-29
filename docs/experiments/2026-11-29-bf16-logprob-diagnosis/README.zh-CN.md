# 冻结 checkpoint 的 BF16 log-prob 差异定位

[English](README.md) · **简体中文**

**原来的 1.3100 差异已复现，BF16 仍未通过原定的 0.1 验收线。** 权重回读、固定 token 重放、逐层记录及精度对照，都指向执行路径的数值差异。但目前还没有把全部差异定位到某一个 kernel，也没有完成生产代码修复。整模型 FP32 对照把这 162 个 token 的最大差异降到了 **0.04967**；这不能算作 BF16 验收通过。

[机器可读证据](evidence.json) · [原始 10 批实验](../2026-11-29-b200-bf16-pilot/README.zh-CN.md)。本轮没有优化器更新，也没有执行 MXFP8 或 SmoothQuant 实验。

## 用了哪些数据，如何保证比较公平？

- 模型为 `Qwen/Qwen3-1.7B`，固定版本 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。
- 恢复原实验的 **step-000000 初始 checkpoint**，重放第 **2、6 批**：32 条轨迹、162 个 response token。这两批的 rollout 都发生在第一次优化器更新之前；第 6 批的更新发生在该批采样之后。
- 数据是 QoreRL 自带的合成 [`ArithmeticTask`](../../../qorerl/training/tasks.py)，不是 GSM8K。以 `42 + step` 为种子生成两个小于 100 的整数，要求只回答加法结果。原实验每批 4 个 prompt × 4 个 response，使用 Qwen 的非思考模式 chat template。
- 两端复用保存的完整 prompt/response token ID。Learner 对固定序列做 teacher forcing；vLLM 分别通过完整序列 prefill 评分，以及原生 trace replay 强制逐 token decode，确保每个位置的上下文一致。
- 从 vLLM **实际执行参数中回读 226 个 tensor**，包括打包后的 QKV 和 gate/up，与 learner 导出的 canonical weights 比较：全部逐值相等，最大绝对差 **0**。整模型 FP32 对照也通过权重回读。
- 在采样之前捕获原始 decode logits，用其计算选中 token 的 log-prob，再与 vLLM 原生返回值核对：最大差 **3.50e-7**，验证测量链路没有改变概率含义。

下面比较的是**相同 token、相同 token 上下文的自然对数概率**，不是两个模型自由生成的不同答案，也不是完整 logits 向量的 relative L2。

## 具体是哪一个 token 出问题？

最大差异发生在**第一个回答 token**，不是 EOS：

| 项目 | 值 |
| --- | --- |
| 样本标识 | 第 6 批，group 24，sample 2 和 3 |
| 题目 | `70 + 40` |
| 保存的回答 | `110` |
| 第一个回答 token | ID 16，`1` |
| Learner BF16 log-prob | -2.8119690418 |
| 原 rollout 与本轮 decode 重放 log-prob | -1.5019309521 |
| 绝对差 | **1.3100380898** |

权重没有变化，但 learner/rollout 的概率比已约为 **0.27**。本轮 decode 与原来保存的 rollout 在全部 162 个 token 上最大差仅 **0.01450**。重放时逐条执行，原采样则成组生成，因此没有假定两次 decode 必须逐位完全相同。

## 消融对照结果

| 执行配置 | Learner 与 vLLM decode 的最大 log-prob 绝对差 | 超过 0.1 的 token | vLLM 自身 prefill/decode 最大差 |
| --- | ---: | ---: | ---: |
| 原始 BF16 路径 | **1.31004** | 9 / 162 | 0.48732 |
| 两端仅输出投影改 FP32，其余 BF16 | **1.26940** | 9 / 162 | 0.32234 |
| BF16，但 vLLM 先执行残差相加，再执行 RMSNorm | **0.90174** | 7 / 162 | 0.80877 |
| 整模型 FP32 诊断对照 | **0.04967** | 0 / 162 | 0.00220 |

只改输出投影不够。拆开残差相加和 RMSNorm 会明显改变结果，但仍超线，而且让 vLLM 自身 prefill/decode 的一致性更差，不能直接作为生产修复。

**整模型 FP32 同时改变了 kernel 路径。** BF16 的 vLLM 使用 `FLASHINFER`，FP32 自动选用了 `TRITON_ATTN`。所以能确认的是“另一套精度/kernel 配置让这批样本进入验收范围”，不能把改善全部归因于参数 dtype。也没有单独审计 TF32 行为；这里的 FP32 指执行配置，不意味着每一个内部运算都已证明是严格 IEEE FP32。

独立的 Hugging Face eager 对照也加载同一份 canonical weights。它自身 BF16 与 FP32 的最大差为 **1.47086**。上述问题 token 在 HF FP32 下为 **-1.45587**，HF BF16 下为 **-0.47408**。整模型 FP32 learner 与 HF FP32 在全部 162 个 token 上最大差为 **0.03575**。这说明这组任务对数值路径很敏感，并不意味着 BF16 的大差异可以被忽略。

## 差异从哪里开始累积？

对第 6 批 / group 24 / sample 2，取预测第一个回答 token 时的最后一个 prompt 位置：

| 位置 | 两端激活 relative L2 |
| --- | ---: |
| 第 0 个 decoder block 输出 | 0.518% |
| 第 10 个 block 输出 | 1.390% |
| 第 20 个 block 输出 | 2.553% |
| 第 27 个 block 输出 | 3.446% |
| 最终输出投影实际收到的输入 | **2.729%** |

差异从第一个 block 就存在，随后在网络中累积，但不是单调增加。完整 28 层记录见 `evidence.json`。vLLM 的 block 分开返回分支输出和待相加的残差，这里的 block 输出是把两者用 BF16 相加后重建的，因此额外引入了一个舍入点，不能等同于 fused norm 内部未舍入的输入。最终输出投影的输入则是直接捕获的，不需要重建。

## 已确认什么，如何继续解决？

对这份 checkpoint 和这些样本，证据已强烈排除了 token 对齐、权重发布损坏、采样概率采集错误作为主要原因。**BF16 后端执行的数值差异是当前最有依据的解释**，但还没有确定 attention、GEMM、残差相加、归一化各自贡献多少。

下一步应从最早出现差异的 block 开始，把**同一份保存的输入**分别喂给两端对应算子，并与高精度参考比较；对齐不同的计算语义，或者只对确有必要的最小区域提高精度。然后重跑本次冻结回归、原始 10 批，以及更广的 prompt/序列长度测试，保留 **0.1** 验收线。不能把 FP32 诊断对照悄悄替代成 BF16 基线。恢复一致性和真实训练行为也需要验证，之后再推进 MXFP8 和动态 SmoothQuant。

## 复现、文件和成本

完整命令见[英文版复现步骤](README.md#reproduce-without-another-training-run)，包括原 BF16、仅输出投影 FP32、拆开 residual/norm、HF 对照和整模型 FP32；均不执行优化器更新。两端顺序运行，使用原固定依赖环境，并把对应环境的 `bin` 放入 `PATH`，以便正确找到 `ninja` 等编译工具。

运行环境为 B200 / driver 595.112.07，Torch 2.13.0 / CUDA 13、Ray 2.49.2、Megatron Core 0.19.2、Bridge 0.6.2、TE 2.18、vLLM 0.32.0。Learner/rollout 的 Transformers 分别为 5.12.1/5.19.0，FlashInfer 分别为 0.6.8.post1/0.7.0.post1。

`diagnose_logprobs.py` 针对固定的 Qwen/Megatron/vLLM 和单请求 decode 场景，始终加载初始 checkpoint，并拒绝重放已经发生优化器更新之后的批次。逐层跟踪可给两个角色都加上 `--steps 6 --sample-key 6-24-2 --trace-layers`，在独立输出目录中先运行 learner，再运行 rollout。

- `learner-head-*.json`、`rollout-head-*.json`：完整 token 上下文与逐 token log-prob。
- `rollout-weight-readback-*.json`：实际参数回读检查。
- `.pt`：完整 response logits 和隐藏状态。
- `comparison.json`：无需 GPU 就能生成的比较结果。若输入是尚未完成的 rollout 文件，只统计已配对样本，必须检查 token 数量。

整模型 FP32 目录里仍使用 `head-default` 文件名；通过 `full-fp32` 目录和 `diagnostic_full_fp32_override` 区分整模型精度与输出投影消融。

完整张量、日志和实际执行脚本保存在网络卷 `/workspace/results/bf16-diagnosis-20261129`，JSON、日志、源码已取回本地。`evidence.json` 保留实际执行脚本的 SHA256；提交版本额外增加了“拒绝更新后批次”的检查，并清理重复汇总条目，不改变实测数值。

**B200 Pod 已删除，并确认 Pod 列表为空。** 从创建到确认删除最多 20 分 33 秒，包含启动；按 $8.99/小时估算约 **$3.08**，这不是实际账单金额。网络卷保留，仍有存储费用。
