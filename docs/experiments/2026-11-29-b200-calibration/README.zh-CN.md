# B200：原生校准与 BF16 跨引擎差异

[English](README.md) · **简体中文**

本次分别验证两个问题：原生 SmoothQuant 校准链路能否执行，以及 learner 与 rollout 的 token 概率是否足够一致。前者通过不能代替后者。跨引擎最大绝对 log-prob 差的门槛仍为 **0.1**。

后续：[三个候选为什么变差](factor-diagnosis/README.zh-CN.md)，包括精确重放、平滑舍入对照、原生 MXFP8 测量和固定评估数据的拟合比较。阈值保持不变。

## 配置与证据范围

- 单张 B200，共置 Megatron learner 和 vLLM rollout；Qwen3-1.7B 固定版本 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。
- 沿用锁定的 CUDA 13 / PyTorch 2.13 / TE 2.18 / vLLM 0.32 环境；rollout 显式设置 `VLLM_BATCH_INVARIANT=1`。
- GSM8K 训练子集 128 题，SHA256 为 `4651d8eedb2bb73162eb0b29144f42141e410d237e1c6ffeec8a4450eaf3c7a2`。每个基线跑三批，SmoothQuant 跨 checkpoint 恢复共跑十批；每批四题，每题四个回答，最多生成 256 token。SmoothQuant 继续运行是为了让实际 optimizer 更新触发多个校准周期，零 advantage 的批次不推进这个计数。
- 原生 MXFP8 只作用于第 7、15、20、25 层的 down projection。SmoothQuant 初始作用于 7、15、20，允许在这四个 MXFP8 层内扩大范围。
- 这是**独立的集成诊断**，不是通过验收的三阶段训练基准。没有削弱原先带门槛的实验脚本；每段运行保留自己的验收失败结果。

完整 checkpoint、轨迹和日志保存在原网络卷的 `/workspace/results/b200-calibration-diagnostic-20261129` 下。原始加法失败样本另行保留。本文附带的小型证据包可以驱动校准展示，不能用于恢复训练。

## BF16 差异来自哪里？

[H200 定位](../2026-11-29-h200-bf16-diagnosis/README.zh-CN.md)已经验证原始权重一致，并在固定输入下发现 RoPE 舍入、残差相加与归一化、attention 执行的差异。换数据集无法消除这些执行差异。较早算子的微小偏差会通过后续层传播。

在 B200 上，对原始加法的 162 个响应 token 开启批次不变性重放后，vLLM 自身 prefill/decode 最大差降到 **2.3841858e-7**，但 learner/decode 最大差仍为 **1.1105541**。这个结果改善了被测重放中的 rollout 自身一致性，没有让两个引擎对齐。

原始最差案例 `6-24-2` 的第 0 个响应位置、token 16，可以直接用保存的 logits 拆解：

| 数量 | Megatron learner | vLLM decode |
| --- | ---: | ---: |
| 所选 token 的 logit | 41.0 | 41.75 |
| 整个词表的 log-sum-exp | 43.811970 | 43.451416 |
| 所选 token 的 log-prob | -2.811970 | -1.701416 |

`log p(token) = logit(token) − logsumexp(logits)`。所选 logit 相差 `-0.75`，归一化项又贡献 `-0.360554`，最终约为 `-1.110554`。这里两端 top-5 token 的排序相同，但概率已经不同。差异在奖励解析之前的模型输出中就存在，不能归因于加法答案解析错误。

新跑的三批 GSM8K BF16 完成了**两次真实 optimizer 更新**；checkpoint 检查确认 **173 个模型张量发生变化**，并保存了 optimizer 状态。原生执行、有限值、共置、发布确认、后续采样和 checkpoint 检查均通过。**未通过的是原有 log-prob 门槛：最大差 0.6161676。** 平均 ratio 接近 1 不能替代这项失败。

## 本轮原生执行发现并修复的问题

1. TE 2.18 用**空张量**表示 `bias=False`，原适配器只接受 `None`，误拒绝了 Qwen3 的无 bias down projection。现在接受这两种无 bias 表示，同时仍拒绝启用或非空的 bias。回归测试覆盖原 BF16 对照路径和原始参数保持。提交：`ee4c3d5`。
2. `torch.__version__` 实际是 `TorchVersion` 子类，vLLM 的严格 RPC 编码器拒绝了原生 MXFP8 执行报告中的该对象。现在发送普通字符串，没有启用不安全的 pickle 回退。提交：`8d9e8a1`。
3. 权重快照已经隔离了 Megatron 修改的 pickle storage loader，但嵌套 recipe 张量仍直接传输，导致 SmoothQuant 发布时 rollout 试图导入 Megatron。现在平滑系数和 Hadamard 符号都在 Ray 快照与 vLLM utility RPC 两个边界使用张量归档传输，以 `weights_only=True` 在 CPU 解码，并继续校验方案身份。提交：`f4a46e4`。

这些修复都没有改变 BF16 验收阈值，也没有宣称数值差异已解决。在集成运行之前，还对 1、33、128 行输入执行了原生 MXFP8 前反向有限值检查。

## 真实的 SmoothQuant 决策

原生运行以全 1 平滑系数启动，每 **两次实际 optimizer 更新**校准一次；`alpha=0.5`，outlier 阈值 `4.0`，要求相对误差至少降低 **1%**。三个窗口始终使用同一组条件。每次用 64 行拟合、64 行留出验证；token 行互不重复，但可能共享问题和回答历史，因此不能当成独立问题上的泛化验证。

| 批次 | 实际更新次数 | 当前方案 logits relative L2 | 候选方案 logits relative L2 | 误差变化 | 决策 |
| --- | ---: | ---: | ---: | ---: | --- |
| 5 | 2 | 0.01893916 | 0.01909747 | +0.84% | 保持当前方案 |
| 7，恢复后 | 4 | 0.02174311 | 0.02286606 | +5.16% | 保持当前方案 |
| 9，恢复后 | 6 | 0.02302696 | 0.02984718 | +29.62% | 保持当前方案 |

两列误差都以同一窗口、同一权重下的完整 BF16 模型 logits 为对照。这是 **learner 内部的候选比较**，不等于 learner 与 rollout 的一致性。不同窗口的权重和样本不同，不能把三行绝对误差当成固定条件下的变化曲线。

每个窗口的四个投影都发现了 outlier。整组方案会刷新 7/15/20 层的 S，并给 25 层启用 S；但组合后的 logits 误差均变大，因此整组被拒绝。发现 outlier 不代表 SmoothQuant 一定能改善 MXFP8。本轮没有应用任何非全 1 的候选，25 层仍为直接 MXFP8。修复传输问题后，初始全 1 的 S 已成功传到 rollout；这不能替代后续非平凡系数替换的验证。

![B200 第 5 批真实校准：候选误差上升，保留当前方案](assets/step-005.png)

下方提供另外两个窗口和独立报告。展示和导出只读已有证据，无需 GPU。十批 SmoothQuant 共完成 **七次 optimizer 更新**。三次原生校准评估分别约 **0.354、0.183、0.164 秒**，不包含常规训练、checkpoint I/O 和发布成本；这不是端到端加速的证据。

## 已确认什么，还有什么没完成

- 已观察到原生 BF16、MXFP8、SmoothQuant 执行、有限值训练更新、常规权重协同发布、checkpoint 恢复和反复整模型候选评估。
- 上述三个原生集成问题都有回归测试。失败的启动和被拒绝的校准窗口均保留在实验记录中。
- BF16 数值验收仍未通过。独立低精度集成实验也没有通过这个门槛，不能作为已验收的 RL 基准。
- 要求“**应用新候选后继续采样**”的验收仍缺证据，因为没有合格候选。这是正确拒绝，并非成功应用的测试。
- 恢复与不中断运行的等价性、非平凡 S 更新后的 rollout 缓存独立回读、故障注入、留出任务质量，以及有收益的 recipe 配置仍未验证。

数值问题下一步是继续对齐保留失败样本上的 BF16 对应算子路径，再重跑原门槛。SmoothQuant 下一步则是查明拟合系数为什么使整组输出变差，预先确定拟合与验证规则；不能降低门槛，也不能把局部收益写成整模型收益。

## 打开真实对比

[独立 HTML 报告](report.html) · [第 5 批 PNG](assets/step-005.png) · [第 7 批 PNG](assets/step-007.png) · [第 9 批 PNG](assets/step-009.png)。HTML 下载后在浏览器打开；GitHub 源码页不会执行它。

也可以直接使用仓库内的真实记录启动 `inspect`：

```bash
# From the repository root; no GPU needed.
uv run python -m qorerl.cli inspect \
  --run docs/experiments/2026-11-29-b200-calibration/evidence/04-smoothquant-resume \
  --related-run docs/experiments/2026-11-29-b200-calibration/evidence/03-smoothquant-r2 \
  --view calibration --port 8765
```

打开 `http://127.0.0.1:8765`，在下拉框切换三次校准。恢复前后的目录通过 `--related-run` 显式关联；没有把不同窗口合成一个“平均收益”。按钮可以导出 SVG / PNG / HTML。

[证据清单与 SHA256](evidence/manifest.json)保留配置、指标、发布确认、执行环境和验收结果。为保持仓库轻量，附带记录不含轨迹和数十 GB 的 checkpoint；重新做 checkpoint 验收需要网络卷中的完整运行目录。JSON 中原始运行路径属于证据，不是本地可用路径。

## 复现运行与验收

环境和数据准备见 [BF16 定位指南](../../bf16-diagnosis.md)及 [B200 运行指南](../../b200-experiments.md)。本轮使用镜像 digest `sha256:1efb6181ccd2e7e697d11fd78362d3ceb41523be3d2ddf5034da0245e8cf3a2a`，源码版本见 manifest。配置中的解释器和数据路径对应此镜像；运行前用 `gpu-preflight` 和环境验证脚本核对。

下面是本轮**独立集成诊断**的命令，不能替代带 BF16 门槛的正式三阶段实验；验收失败预期返回非零。每个 `--out` 使用新目录。

```bash
# In the pinned B200 image, after installing the source revision and preparing GSM8K.
export PATH=/opt/qorerl/envs/learner/bin:$PATH
export PYTHONPATH=/opt/QoreRL HF_HOME=/opt/qorerl/model-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
QORERL_EVIDENCE=docs/experiments/2026-11-29-b200-calibration/evidence
QORERL_RESULT=/workspace/results/new-calibration-diagnostic

python -m qorerl.cli train --config "$QORERL_EVIDENCE/01-bf16/config.json" --out "$QORERL_RESULT/bf16"
python -m qorerl.cli train --config "$QORERL_EVIDENCE/02-mxfp8-r3/config.json" --out "$QORERL_RESULT/mxfp8"
python -m qorerl.cli train --config "$QORERL_EVIDENCE/03-smoothquant-r2/config.json" --out "$QORERL_RESULT/smoothquant"
python -m qorerl.cli train --config "$QORERL_EVIDENCE/04-smoothquant-resume/config.json" \
  --resume "$QORERL_RESULT/smoothquant/checkpoints/step-000005" --out "$QORERL_RESULT/resume"
python -m qorerl.cli validate-run --run "$QORERL_RESULT/resume" \
  --related-run "$QORERL_RESULT/smoothquant" --out "$QORERL_RESULT/audit" \
  --max-logprob-gap 0.1 --check-checkpoints --require-calibration
```

BF16 三批耗时约 221 秒，直接 MXFP8 三批约 208 秒，SmoothQuant 前五批约 277 秒，恢复后五批约 406 秒。各段包含初始化、发布和 checkpoint；恢复读取 optimizer 状态会明显影响耗时。不同段更新次数不同，不能据此声称某种精度更快。

2 秒间隔的 `nvidia-smi` 采样峰值为 **80,938 MiB（约 79.0 GiB）**，采样从 09:23:58 UTC 开始，未覆盖此前 BF16 阶段，也可能漏掉短暂峰值。[采样范围](evidence/device-memory.json)。两端的进程 allocator 峰值另外记录在各段 audit 中，不能简单相加当成整卡峰值。

## 本地验证

最终源码 `f4a46e4`：`uv run pytest -q` 为 **427 passed, 8 skipped**（397 秒），修改涉及的文件通过 Ruff 检查。真实数据的 live `inspect` 与独立 HTML 均显示三个窗口、无读取警告或页面异常；三个窗口的 SVG / PNG 导出已验证并检查布局。原生 GPU audit 如实保留失败和缺失项，没有用本地测试覆盖这些结论。
