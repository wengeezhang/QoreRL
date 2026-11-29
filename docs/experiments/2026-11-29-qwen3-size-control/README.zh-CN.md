# 冻结 BF16 对照：Qwen3-1.7B 与 Qwen3-8B

[English](README.md) · **简体中文**

**Qwen3-8B 同样没有通过原定 0.1 的跨引擎 log-prob 阈值。** 两个模型各自的 learner/rollout 权重完全一致，在同一张 H200 SXM 上，对相同保存上下文评分。换大模型没有消除已观察到的差异。这是冻结权重诊断，不是 RL 效果排名，也不是修复成功。

## 控制条件与保留证据

[协议与复现命令](protocol.md) · [机器可读协议](protocol.json) · [固定输入](inputs.json)

使用固定 QoreRL 镜像：训练端为 Megatron Bridge/Core/Transformer Engine，采样端为 vLLM 0.32。保留全部 32 条原始加法轨迹；GSM8K 使用八个已保存题目组，每组第一条回答，最多取前 128 个 response token。共 40 条序列、1,047 个回答位置。完整原始 GSM8K 文件继续保留；本次子集没有覆盖此前所有 GSM8K 失败点。

全过程不更新权重。先验证词表相同，再固定复用完全相同的 token IDs。回答最初由 1.7B 生成，部分内容在 8B 下概率很低。因此这能比较相同条件概率，但不代表 8B 自己采样时的分布。模型规模改变时，权重和算子形状一起改变，不能单独归因于参数量。

8B 的 **399 个 canonical 张量**全部与官方快照一致；合并 QKV 等投影后，rollout 的 **291 个实际参数张量**也全部与导出权重一致。1.7B 对应检查同样全部通过。完整审计与逐 token 评分分别保存在 [8B](8b/comparison.json) 和 [1.7B](1.7b/comparison.json) 目录。每个评分阶段都验证固定输入的哈希。

## 跨引擎结果

指标为所选回答 token 的绝对 log-prob 差，阈值保持 **0.1**。`aligned` 表示开启 batch invariance，并采用原生 RoPE、分离的 residual 加法与 RMSNorm；它是诊断对照的名称，不意味着已经完全对齐。

| 模型 | Rollout 路径 | 加法最大差 | 超过 0.1 | GSM8K 最大差 | 超过 0.1 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1.7B | ordinary | 0.216704 | 6/162 | 0.564544 | 24/885 |
| 1.7B | batch-invariant | 0.425514 | 6/162 | 0.953878 | 22/885 |
| 1.7B | aligned | 0.875455 | 5/162 | 0.401725 | 19/885 |
| 8B | ordinary | 0.500000 | 3/162 | 0.625000 | 34/885 |
| 8B | batch-invariant | 0.250000 | 6/162 | 0.753159 | 42/885 |
| 8B | aligned | 0.124841 | 1/162 | 0.499947 | 46/885 |

8B 的普通 rollout 路径，prefill/decode 自身最大差在加法和 GSM8K 上分别为 **0.374992 / 0.499453**；开启 batch invariance 后降至 **9.54e-7 / 1.19e-6**。这没有解决它与 learner 的差异。Rollout 上报的概率与从捕获的采样前 logits 独立重算出的概率，差异约为 1e-6。

## 差异发生在哪里？

8B 开启 batch invariance 后，GSM8K 最差位置为 `1001-4-0` 的回答位置 0、token 16：

| 数量 | Learner | Rollout |
| --- | ---: | ---: |
| 目标 token 的 logit | 33.0 | 32.5 |
| 整个词表的 logsumexp | 46.262569 | 46.515728 |
| 目标 token 的 log-prob | -13.262569 | -14.015728 |

目标 logit 贡献 0.5 的差异，归一化项又贡献 0.253159，合起来为 0.753159。差异已经存在于前向输出中，本次捕获不能用“从 sampler 里读错了概率”解释。第 0 个 block 输出已出现最大 0.001953125 的差异，到第 35 个 block 最大为 4.0。这是第一个回答位置的输出轨迹，还不是逐算子固定输入的因果证明。

进一步的[公共输出头对照](8b/common-fp32-head.json)，把两端保存的最终 hidden 向量交给**同一个 FP32 输出投影，关闭 TF32**。同一个最差 GSM8K token 的概率差仍有 **0.483918**。这说明去掉输出头实现差异和 BF16 输出头舍入后，差异依然存在，上游 hidden 已有影响。这里只检查了原始最差 token，且改变了输出头精度，不代表 BF16 已修复或全样本回归通过。

另用相同 8B 权重运行 Hugging Face eager：learner 对比 HF FP32，在加法/GSM8K 上最大差为 0.168049 / 0.531997；对比 HF BF16 为 0.375000 / 0.999937。第三种实现提供诊断参照，不是数学真值，也不是通过验收的替代方案。

## 已确认与仍需完成的工作

- 本轮的权重、token 上下文和概率读取已核对。
- 1.7B 和 8B 都复现了问题，证据支持继续检查执行路径，不能认定是 1.7B 模型损坏。
- RoPE/residual 替换会改变结果，但没有一个已测组合同时通过两个数据集。公共输出头对照进一步表明，剩余差异可以在输出头之前就已形成。
- 上述 verl 辅助函数与 FlashAttention 对照尚未建立完整修复；继续对剩余失败位置做固定输入算子重放，验证因果关系。发现第一个不一致的 block，只是定位起点。
- 保持 0.1 阈值、原始失败样本与权重。本轮没有证明端到端 RL 验收通过。

[实验价值与设计收获](../../experiment-lessons.zh-CN.md)说明这些结果，以及单层优于四层的 SmoothQuant 对照，如何改变框架下一步的优先级。

## 对照 verl，以及补齐 FlashAttention 后的结果

这里的“verl 辅助函数”具体是 `verl/models/mcore/model_forward.py` 中的
`gptmodel_forward_model_engine`，以及 `util.py` 中的输入／布局处理函数。
`flash` 对照确实执行了 **Megatron → Transformer Engine → FlashAttention 2.8.3**
的真实前向，不是只拿 verl 的概率计算函数来算一次。两条调用路径使用的是同一个
由 QoreRL 构建的 Megatron 模型。因此，匹配 BSHD 条件下的 1,047 个位置完全一致，
验证的是前向调用和输入处理；它没有验证 verl 独立构建模型、完整 learner 或 THD
路径也完全等价。之前只说“与 verl 一致”容易把这个范围说大。

参考本机 `verl-project/verl` 的提交 `2ab35292039a51175a4b3d3b3b2d76e951a0d3e4`。这里运行的是原始 forward／预处理辅助函数，**不是整个 verl trainer**：保留 QoreRL 的 Bridge 模型构建、权重和单 rank 设置，解析基础设施导入后执行参考函数。[复现协议](protocol.md#align-the-learners-flashattention-dependency-with-verl) 记录命令，比较文件记录参考源码哈希。

需要把三个问题分开：

1. **环境是否缺少后端？是。** 原始镜像没有 TE 能识别的 FlashAttention 包，显式设置 `AttnBackend.flash` 会报无可用后端。已安装本机 verl 锁定的 `flash-attn==2.8.3` wheel，匹配 Python 3.12／Torch 2.13／CUDA 13。安装前后唯一的包变化就是这项新增；TE 仍为 2.18.0。[安装日志](flash-install.log)、环境快照和 [GPU 检查日志](flash-backward-smoke.log) 确认依赖兼容、实际选择 `FlashAttention (2.8.3)`、BF16 前向输出和反向梯度有限。本轮硬件是 H200，尚不代表 B200 验证。
2. **QoreRL 的 forward 封装是否与 verl 辅助函数存在差异？在本轮匹配的 BSHD 条件下没有。** 两种模型、原始 `auto` 和显式 `flash`、完整输入和去掉末 token 的输入，各自全部 1,047 个位置的 log-prob 都完全相等。[直接比较](qorerl-vs-verl-helper.json)。train/eval 和是否记录梯度也不改变这些分数。这不等于验证了所有 padding、分布式配置或完整训练器的等价性。
3. **换成 FlashAttention 或 verl 的 THD 路径后，是否消除了跨引擎差异？没有。** 下表统一对比同一份 batch-invariant vLLM decode 结果，单元格为“最大 log-prob 绝对差／超过 0.1 的位置数”。vLLM 仍用 FA3，补齐 verl learner 的依赖不意味着两个引擎使用完全相同的实现。

| 模型 | Learner 对照 | 加法：162 个位置 | GSM8K：885 个位置 |
| --- | --- | ---: | ---: |
| 1.7b | Original QoreRL / auto | 0.425514 / 6 | 0.953878 / 22 |
| 1.7b | QoreRL or verl / Flash / BSHD | 0.114909 / 1 | 0.719555 / 24 |
| 1.7b | verl / Flash / full THD | 0.813655 / 1 | 0.721427 / 22 |
| 8b | Original QoreRL / auto | 0.250000 / 6 | 0.753159 / 42 |
| 8b | QoreRL or verl / Flash / BSHD | 0.125000 / 6 | 0.510104 / 51 |
| 8b | verl / Flash / full THD | 0.125000 / 4 | 0.749933 / 44 |

有些对照的最大差值减小，但失败位置反而增加。没有一种对照同时通过两个数据集。切换后端和打包布局确实会改变数值，但不能据此宣布修复；所有阈值保持不变。本实验也没有悄悄改动生产 attention 默认值或 RL 目标函数。

另外发现一个独立的**训练目标设计差异**：所查看的 verl trainer 默认在 learner 上重新计算 `old_log_probs`，作为近端策略锚点；bypass 模式才直接使用 rollout 概率。QoreRL 当前的 clipped ratio 使用记录的 rollout behavior probability 作分母，更接近 verl 的 bypass 选择。重算分母可以让初始 learner／anchor ratio 为 1，却不会让 learner logits 与 rollout logits 自动一致。是否引入这套机制，需要明确 rollout correction／目标函数设计并回归，不能把它当作数值验收问题的修复。

这些实验缩小了范围：权重传递、采样概率读取、已测试的 forward 封装调用都有直接证据支持其正确性。差异仍在前向数值结果中；尚未找到能覆盖保留失败样本、批处理形态和更新后权重的**完整最小修复组合**。

前一次补齐 FlashAttention 的 H200 会话约 55 分钟，按标价估算算力约 4.85 美元，不含存储和更早的会话费用。当时已停止 GPU，保留原 Pod 与网络卷。完整捕获留在网络卷；JSON 证据及经过 SHA256 校验的最差位置张量包已备份本机。8B canonical 权重副本校验后移到容器盘，可用保留的固定版本 HF 快照重建。[资源与备份记录](resource-session.json)。

## 直接运行 QoreRL 与 verl 的真实 rollout 入口

后续对照直接导入同一参考提交中的原版 `vLLMHttpServer`，调用真实的
`launch_server()` 和 `generate()`；QoreRL 侧调用生产实现
`VLLMRollout.install_weights()` 和 `generate()`。Worker extension 只增加诊断用的
捕获／权重回读方法。两边使用同一张 H200、vLLM 0.32.0、冻结权重，以及相同的
40 条序列／1,047 个回答位置。这里运行的是实际 server 方法，尚未包含完整 trainer
和 verl 的分布式权重传输。

| 模型 | Batch invariance | QoreRL 与 verl 的最大 log-prob 差 | 超过 0.1 的位置 | 每条路径精确通过回读的执行参数 |
| --- | --- | ---: | ---: | ---: |
| Qwen3-1.7B | 开启 | **0** | 0 / 1,047 | 226 / 226 |
| Qwen3-8B | 开启 | **0** | 0 / 1,047 | 291 / 291 |
| Qwen3-1.7B | 关闭 | **0** | 0 / 1,047 | 226 / 226 |

[1.7B 对照](1.7b/rollout-paths/batch-invariant/comparison.json) ·
[8B 对照](8b/rollout-paths/batch-invariant/comparison.json) ·
[1.7B 关闭 batch invariance](1.7b/rollout-paths/ordinary/comparison.json) ·
[参考源码哈希](rollout-reference.json) ·
[执行命令与控制条件](protocol.md#compare-the-actual-qorerl-and-verl-rollout-entry-points)

捕获的所选 token logit 和全词表 FP32 logsumexp，在两条路径之间也完全相同。
接口返回的 log-prob 与独立计算的 `selected_logit - logsumexp` 最大相差约
**2.09e-6**。给 QoreRL 加上 verl 原版的词表尾部屏蔽，所有位置的分数仍不变。
两种模型也都逐位复现了之前保存的 batch-invariant vLLM 分数。

实验控制了温度、top-p/top-k、精度、eager 模式、prefix cache、调度上限和 token，
保留两套封装原生的同步／异步入口以及 raw／processed log-prob 模式。每次固定重放
一条保存的轨迹，不是重新采样一个 GRPO group。依赖补充通过 `uv pip check`，
PyTorch、vLLM、Transformers 版本均未改变。QoreRL 发布后的权重校验只读回参数，
不会先重新加载正确权重来掩盖发布问题。

**换成 verl 的 rollout 入口，没有修复 learner／rollout 差异。** 将之前保存的
verl FlashAttention 辅助函数输出，与这次新跑的 verl server 输出重新配对，BSHD
加法／GSM8K 最大差仍为：1.7B 的 0.114910／0.719555，以及 8B 的
0.125000／0.510104；THD 的失败也仍然存在。
[带来源哈希的重新配对结果](rollout-entrypoint-crosscheck.json)。其中 learner 输出
仍来自 QoreRL 构建的 Megatron 模型，不能把这个对照说成完整 verl 训练实验。

这组证据排除了**已测试条件下** QoreRL rollout 封装或概率提取额外引入误差的解释。
两个调用方得到同样的 vLLM 结果，不能证明 vLLM 数值绝对正确；与 Megatron 不一致，
也不能直接判定 vLLM 有 bug。目前未解决的差异位于跨引擎前向计算中，仍需算子级
因果实验找到修复范围，并通过原来的验收阈值。

关闭 batch invariance 的补充对照只跑了 1.7B，这次没有重跑 8B 的 ordinary
配对。完全一致的结论限于上面三组，不代表任意 batch、CUDA graph、硬件、更新后的
权重或完整训练也都已经验证。

这次后续对照使用 H200 约 30 分钟，按 5.29 美元／小时估算算力约 2.67 美元，
不含存储。已停止 GPU，保留原 Pod 和网络卷；完整 JSON／日志压缩包已下载本机并
核验 SHA256。相关本地测试 **33 个通过**，Ruff 和 rollout 依赖检查通过。
[本次资源记录](rollout-resource-session.json)。
