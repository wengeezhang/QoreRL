# 首次 B200 BF16 试跑 — 2026 年 11 月 29 日

[English](README.md) · **简体中文**

**10 批执行完成，产生 2 次真实优化器更新，但 BF16 数值验收未通过。** 两端 preflight、单卡共置、发布确认和 checkpoint 内容检查通过。同一快照下，采样 token 的 log-prob 最大绝对差为 **1.3100**，超过预先设置的 **0.1**。没有继续运行 MXFP8 或 SmoothQuant。[完整数据与验收项](evidence.json)

## 配置和实测结果

**后续进展：**[冻结 checkpoint 的诊断](../2026-11-29-bf16-logprob-diagnosis/README.zh-CN.md)已复现差异、确认 rollout 权重逐值一致，并完成 BF16 路径消融和 FP32 对照。BF16 仍未通过验收。

Qwen3-1.7B，固定版本 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，Megatron learner 与 vLLM rollout 共用一张 B200。seed 42，每批 4 个 prompt × 4 个 response，microbatch 1，一个 update epoch，学习率 `1e-6`，输出上限 64 token，上下文上限 512，vLLM 显存比例 0.2。8 批组内优势为零，正确跳过更新；第 6、10 批执行了优化器更新。

| 项目 | 实测 |
| --- | --- |
| 创建 Pod 至 SSH 可用 | 5 分 29 秒，包含拉取和启动 |
| Driver 运行，包含初始化和 checkpoint | **316.01 秒（5 分 16 秒）** |
| 完整 `train` 命令，另含计时范围外的启动和清理 | 327.70 秒 |
| 10 批循环 | 202.68 秒，平均 20.27 秒/批 |
| 平均采样耗时 | 0.211 秒/批 |
| 两个真实更新批次的训练调用 | 2.001 秒、1.275 秒 |
| 平均全量权重发布耗时 | **19.157 秒/批** |
| 初始化、checkpoint 和其他 driver 开销 | 113.33 秒 |
| 单独执行的验收检查 | 36.86 秒 |
| 设备显存采样峰值 | **79.60 GiB**（81,508 MiB） |
| 初始 / 最终 checkpoint 文件 | 10.324 / 24.088 GB，十进制 |

本轮复用了前面失败尝试产生的 FlashInfer 编译和自动调优缓存，不代表冷启动内核耗时。设备显存每 2 秒采样一次，可能漏掉短峰值；JSON 也保留了两个执行进程各自的 PyTorch 分配器峰值，不能把它们相加当作同时发生的设备峰值。这套短输出配置在 B200 上放得下；长序列、校准和其他模型仍需分别测量。

当前小任务约 **94.5% 的批次循环时间耗在权重发布**，包括 CPU 导出、序列化、RPC 和 rollout refit。这个结果不能解释为 GEMM 性能，更不能作为低精度加速结论。8 批跳过了反向更新，所以所有批次的平均训练耗时不代表一次真实优化器更新的速度。

## 验收结论及下一步

- B200 SM100、驱动 595.112.07；两套固定依赖环境和 BF16 preflight 通过。
- 两个 actor 共用同一 GPU；最终 checkpoint 包含优化器状态和 2 次更新，173 个模型张量相较初始值发生变化。
- 初始发布及 10 次批次发布都收到一致确认。这验证了发布协议身份，不等于独立读回并核验了 rollout 的每个张量。
- **同快照 log-prob 一致性不通过**：最大绝对差 1.3100，阈值 0.1。没有事后调宽阈值。这是 token log-prob 差，不是 logits 相对 L2 误差。
- GPU 恢复等价性、训练质量、MXFP8、NVFP4 和 SmoothQuant 尚未验证。

下一步先用已保存的 token 序列，在完全相同权重下复查 learner/rollout 的逐 token 差异尾部，区分初始后端差异和优化器更新造成的变化。建立可解释、可复现的 BF16 基线后，再进入 MXFP8。同时分析权重发布耗时，并准备能持续产生非零优势的实验任务：校准周期按真实 optimizer updates 计数，不能把 20 批当成 20 次更新。

## 本轮修复及复现

前四次尝试都在完成首批之前停止，日志保留，没有算作训练成功：

| 问题 | 修复 |
| --- | --- |
| Bridge 延迟读取权重时丢失 revision，离线寻找 `main` | 提前解析固定版本本地快照，再传给 Bridge；`92e4eac` |
| Megatron 改写 pickle storage loader，导致隔离的 rollout 也需要 Megatron | 用可独立解码的 PyTorch 张量归档传输；`9e2d217` |
| vLLM 内部无类型 RPC 把嵌套张量保留为编码列表 | 内部 RPC 同样采用逐张量字节归档；`09cab63`；实际 vLLM 编解码往返验证 BF16 值完全一致 |
| 新版 chat template 默认返回字典，原代码拿到字符串键 | 显式 `return_dict=False`，加入回归测试和 CPU 镜像检查；`682547a` |

最终代码本地全量测试：**405 passed，8 skipped**，命令 `uv run pytest -q`。本地测试通过不覆盖数值验收失败。

实际运行使用原固定镜像 `ghcr.io/wengeezhang/qorerl-b200@sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`，在 `/opt/QoreRL` 覆盖完整源码归档 **`682547a708784a3e01dd811878e49eed95011206`**，并同步 `.source-revision`。两套依赖环境没有改动。原镜像自带源码是 `fafc6f0`，**不能原样用于重试**；应从修复后的源码重建，或覆盖这个精确版本。固定配置与逐项命令见 [英文复现步骤](README.md#reproduce-the-tested-source-and-commands)。

Runner 自动执行两端版本检查和 preflight、显存采样、训练，以及 `validate-run --min-updates 2 --check-checkpoints --max-logprob-gap 0.1`。此次 `train` 正常退出，验收命令因数值差异退出非零；两者含义不同。

证据收集后已删除 GPU Pod，并确认 Pod 列表为空。初始/最终 checkpoint、失败日志和内核缓存保留在网络盘，保留期间存储继续计费。本轮试跑分配了 200 GB 网络盘；完整三组实验仍按运行手册预留更大空间。
