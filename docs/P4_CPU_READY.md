# P4 无卡验收

**P4_CPU_READY**。2026-12-14 已完成无卡验收。研究结果来自后续真实 GPU 运行。

## 环境和证据

| 项目 | 实测 |
|---|---|
| AutoDL | 已用原 SSH 身份登录。持久盘挂载于 **/root/autodl-tmp**，检查时约 22 GiB 可用。Python 3.12.3、PyTorch 2.8.0+cu128，CUDA 不可用，PyTorch 线程数为 1 |
| 本地 | Windows 原生 Codex，开发和 Pytest 在 WSL2 Linux 环境运行。复用 CPU PyTorch 2.6.0 和原有依赖 |
| 无卡测试 | 本地新增 25 项通过，旧 P0–P3 的 21 项回归通过 |
| 固定入口 | LLaDA-8B-Instruct 模型 revision **08b83a6feb34df1a6011b80c3c00c7563e963b07** |
| P4 代码提交 | **068506fd99da34de2102959c6411696afaa73a48** |
| AutoDL 复跑 | 25 项通过，另外用 8 个样本验证三个 Gaussian 尺度上的一阶协方差。15/15 个已有模型文件可见，smoke/core/extended/pilot/confirmation 的 CPU 计划入口可执行 |
| GitHub 同步 | 上表 P4 代码提交已快进推送到 `main` 并部署至 AutoDL。 [经测试的 P4 代码](https://github.com/Lifescience-Lyyyyyy/ProbLLaDa/commit/068506fd99da34de2102959c6411696afaa73a48) |

本轮无卡入口使用固定数据集和微型模型。完整 LLaDA-8B 没有加载，权重没有重新下载。源码之外的模型、数据、旧实验、候选缓存和原始结果都在本地或 AutoDL 持久盘。

AutoDL 验收日志位于 `/root/autodl-tmp/logs/p4-cpu-validation-20261214T052902Z.log`。

## 已实现并通过 CPU 测试

- 旧 P2-Fix 在 eligible 范围可能写入整序列 argmax。P4 的独立提议 API 保留历史分布作为对照，并区分 corrected re-mask、可见上下文删减、未来补全和显式词汇替换。真实保护约束、退化、相同种子和独立随机流均有断言。
- 前瞻读出共用目标候选 logits。CPU 小样本验证了 adaptation／information value、固定方向 margin、目标分组与无可用上下文回退。
- 矩验证使用精确枚举验证词汇和补全分量、均匀固定数的跨位置负协方差。小型 attention 验证 exact Jacobian、JVP、VJP 和投影一致，测试显式均值漂移、残差交叉项、零方差和 matched Gaussian。
- 真实生成框架复用上游 prompt 和默认分块策略。CPU 微型模型对固定上游生成器做了最终 token ID 比较。测试 λ=0、等预算 commit-now/defer、到期释放、重掩码后重新 forward 和样本计费。
- 样本级调度和预算、候选与算子缓存、恢复、失败日志、原子写入和统计入口已实现。配对分析保留实际共同样本数、McNemar、原始单位的配对 bootstrap、准确性和成本。缺少真实输出时绘图报告 **no available results**。

## GPU 待验证项和边界

GPU smoke、core、pilot、confirmation 和 extended 均为 **Pending / GPU-untested**。首个 smoke 将检查真实 LLaDA 官方等价、BF16 后端、首个真实单层 JVP/VJP 和保护约束。通过后再进入核心诊断。本轮没有正式 P4 分数或图表。

依赖感知补全可通过逐位置 attention／decision-gradient guide 接口驱动。默认 profile 未接原生 attention 权重提取，GPU 自动依赖采集和联合邻域干预仍未实现。自适应 K 结果受停止规则影响，不能把其样本方差当作固定 K 无偏估计。加权固定数不套用均匀固定数的解析协方差。WikiText validation 的历史文章已经用尽，新确认使用此前未用的 GSM8K train 题。

## 启动顺序

在 AutoDL 持久盘的项目目录中可复跑无卡验收。

~~~bash
bash scripts/prepare_p4_cpu.sh
bash scripts/run_p4_cpu_tests.sh
bash scripts/run_p4.sh --profile smoke --plan
~~~

用户以后手动启用 GPU 后，在该实例上运行以下命令。

~~~bash
export PROBLLADA_P4_GPU=1
export PROBLLADA_EXPECT_GPU='RTX PRO 6000 Blackwell'
bash scripts/preflight_p4_gpu.sh
bash scripts/run_p4.sh --profile smoke --max-hours 0.5
bash scripts/run_p4.sh --profile core --max-hours 4 --resume
bash scripts/run_p4_generation.sh --profile pilot --max-hours 4 --resume
~~~

将 `PILOT_RUN` 设为 pilot 命令打印的持久盘 run 目录，再执行配对分析并冻结候选和确认集。只有冻结文件有合格策略时才启动确认。

~~~bash
source scripts/env.sh
python scripts/summarize_p4.py "$PILOT_RUN/results/p4" --bootstrap 2000 --freeze "$PROBLLADA_DATA/protocol/p4_selection.json"
bash scripts/run_p4_generation.sh --profile confirmation --selection "$PROBLLADA_DATA/protocol/p4_selection.json" --max-hours 8 --resume
bash scripts/run_p4.sh --profile extended --max-hours 8 --resume
~~~

预算在同一 AutoDL 数据盘的 P4 各 run 之间累计。统计图和归档从实际结果读取。不能抢占正在执行的 GPU kernel，程序会在后续调度边界停止并保存状态。

## 文件

- 实验实现位于 **src/probllada/p4/**，独立于历史 **src/probllada/p2fix/**。
- 四套配置位于 **configs/p4_\*.yaml**，CPU 和 GPU 入口、汇总、绘图及归档位于 **scripts/**。
- CPU 验证位于 **tests/test_p4_\*.py**。协议、数学、相关工作及阶段顺序分别保存在 [协议审计](P4_PROTOCOL_AUDIT.md)、[数学规格](P4_MATHEMATICAL_SPEC.md)、[相关工作](P4_RELATED_WORK.md) 和 [实验计划](P4_EXPERIMENT_PLAN.md)。
