# H200 BF16 定位：舍入边界与批次变化

[English](README.md) · **简体中文**

本轮保留原始 B200 加法失败样本和初始 checkpoint，增加 GSM8K 对照。**最大 sampled-token log-prob 差的阈值仍为 0.1。下面是冻结权重诊断，不是训练验收，也不是 SmoothQuant 效果。**

模型仍为固定版本的 Qwen3-1.7B。原始 checkpoint 传输后校验 SHA256，226 个实际执行的 rollout 参数张量与 learner 导出逐值一致。H200 上 vLLM 使用 FlashAttention，原 B200 使用 FlashInfer，所以应在同一张卡上比较两个引擎，不能只把新的 learner 与旧的 rollout 分数相比。

## 已定位的差异

- **RoPE 舍入不同。** 在原始失败样本 `6-24-2` 中，QKV、Q/K norm 和 V 一致。Megatron 的未融合实现先保存 BF16 乘积再相加；vLLM 的融合实现以 FP32 乘加后转回 BF16。固定输入重放可分别复现两端结果。切换 vLLM 的 native RoPE 后，这次捕获的 Q/K 一致。
- **残差相加与 RMSNorm 的融合方式也不同。** 将残差先相加再归一化，与 native RoPE 合用，加法超阈值 token 从 6 个减少到 2 个，但尚未通过。
- **attention 的微小差异仍会传播。** 第一层 34-token 固定输入中，FA2/3/4 与 learner 的 69,632 个 BF16 输出元素只有 2 个不同，最大差 `3.0517578125e-5`。第二层 31-token 固定输入则逐值一致。两个被测 block 的投影和归一化在相同输入上也逐值一致，但这不能推广为所有形状、所有层都一致。
- **一个失败案例排除了序列长度解释。** learner 只跑原 prompt，与重跑完整序列时，第一个响应 token 的 log-prob 都是 `-1.9102253914`。

## 原始加法回归

| 配置 | learner／decode 最大差 | 超过 0.1 |
| --- | ---: | ---: |
| H200 原始 BF16 路径 | 0.216704 | 6 / 162 |
| vLLM native RoPE | 1.586617 | 5 / 162 |
| native RoPE + 残差先相加再归一化 | 0.216704 | 2 / 162 |
| 两端 FA4 + 上述舍入调整 | 0.668660 | 3 / 162 |

因此不能把某一次局部一致，或“两端使用同名 attention”，直接当作修复完成。FA4 实验依赖放在独立目录，没有覆盖锁定环境；其小规模前反向有限值检查通过，也不代表训练验收通过。

## 换 GSM8K 能解决吗？

不能。8 道训练集题目 × 4 个回答，共 5,140 个响应 token：learner／decode 最大差 **0.691721**，131 个 token 超阈值；vLLM 自身 prefill／decode 最大差 **0.425438**，100 个 token 超阈值。执行路径问题不只发生在加法数据上。

另外发现了提示格式问题：模型会原样输出 `<number>` 占位符。修改提示后出现了格式正确且答案正确的样本，两版数据均保留。奖励解析与这里的冻结权重 log-prob 对比相互独立，不能混为一个原因。

开启 `VLLM_BATCH_INVARIANT=1` 后，全部 5,140 个 token 的 vLLM prefill／decode 最大差降到 **0.000007242**，没有超阈值 token。这明确改善了 rollout 自身的一致性，但 learner／decode 最大差仍为 **0.953878**；再加 native RoPE 和拆开残差／归一化，最大差为 **0.598275**，112 个 token 超阈值。因此不能宣称跨引擎问题已经修复，也不能把旧执行路径生成的 behavior log-prob 当作新路径的结果。[vLLM 官方说明](https://docs.vllm.ai/en/v0.32.0/features/batch_invariance/)。

另一个加法对照保留 FP32 残差累加，参数和投影激活仍使用 BF16，learner 明确启用 BF16 autocast。结合 rollout 的 native RoPE 与拆开的残差／归一化后，最大差 **0.7733486**，5 个 token 超阈值。这同样没有通过，没有作为生产修复合入；诊断开关 `--fp32-residuals` 明确记录了精度变化。

复现命令见[诊断工具说明](../../bf16-diagnosis.zh-CN.md)。`--operator-layer 1` 选择第二个 block；`--native-rope`、`--separate-residual-norm` 是诊断开关。新增 `scripts/b200/replay_attention.py` 可以直接重放已捕获的 Q/K/V，不重新加载模型。

[机器可读证据](evidence.json)保存汇总；完整张量和日志位于网络卷 `/workspace/results/h200-bf16-diagnosis`，JSON／日志也已备份到本机。同一 H200 Pod 在多轮定位之间继续保留。
