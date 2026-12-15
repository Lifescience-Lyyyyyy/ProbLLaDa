# ProbLLaDA P5.1 无卡验收、实现审计、历史重评分与 GPU 计划

报告状态为 `P5_PATCH_CPU_READY`。该状态覆盖无卡测试和执行计划。真实 LLaDA-8B 尚待执行各方法的首轮验收。

| 验收项 | 实测或版本 |
| --- | --- |
| 起点 | `6cffeede1d155cabea08a9b6569256c0287d909a`，由 GitHub main 与 AutoDL 共同核对 |
| P5.1 无卡复验代码 | `e780516780802ea493dc8cd619442aa8ff07a594` |
| 本地 | WSL2，Python 3.12.3，PyTorch 2.6.0+cpu，单线程，CUDA 屏蔽 |
| AutoDL | Python 3.12.3，PyTorch 2.8.0+cu128，可见 CUDA 为 false。持久盘约余 22 GiB，固定文件 15/15。66 项 P5 测试通过，三组分区哈希与本地相同 |
| 本地测试 | 原 P5 44 项、新增 P5.1 22 项、P0–P4 回归 46 项，共 112 项通过 |
| 版本核对 | GitHub main 与 AutoDL 以交付时核验的最终提交为准。无卡复验对应上表代码树，AutoDL 日志为 `/root/autodl-tmp/logs/p51-cpu-validation-e780516.log` |
| 固定模型 | LLaDA-8B-Instruct `08b83a6feb34df1a6011b80c3c00c7563e963b07` |

## 实现审计与门槛

| 问题 | 修复与核验 |
| --- | --- |
| 一条 FP32 一致记录放行整组 | 各记录按实际结果计数。局部通过要求至少两个题目状态和两个尺度，分别保留每个传播边界。输入 VJP 按提议法单独核验，离散匹配另看非线性分布。CPU 注入了混合通过、局部通过及收缩一致却拟合差三种情形。 |
| Empirical MC 依赖全局数学 gate | 配置按方法声明能力依赖。基础生成通过后，实际 probe 证据单独放行 MC mean、mean–variance、adaptation 与自适应采样。 |
| 四种提议重复反传 | 同一 anchor、固定目标和竞争 token 共享一次输入 Jacobian。2 个目标与 8 个竞争候选需要 14 次 VJP。概率法变化后只重算方向矩。匹配 reference 独立申请计算预算。 |
| core 多段失败一起丢数据 | Belief、解析 VJP、离散 MC、传播边界、精度和残差各有持久键。成功条目原子保存。CPU 注入了后续 OOM、预算不足、SIGTERM 和恢复，验证成功记录及其统计行不重复。 |
| 第一批 masked token 导致位置偏差 | 独立 belief profile 预先固定 64 题，每题三个状态，每态最多均匀抽 24 个目标并分组保护。数字、算符、终点、置信度和阈值近邻补样单独统计。真实 baseline 轨迹记录提交前预测变化、可观察时长、提交步、最终 token 和整题正确性。 |
| Mean–variance、步数和长度混淆 | 两对主消融使用相同 alpha、提议法和资料预算，beta 为 0 或 0.25。加入方差单独项及常数、打乱方差。生成固定 256 槽、128 槽分块，比较 16、32、64 步。128 步保留为原生基线。已共享的同态候选计入各方法的部署等效费用。 |
| 反事实跨题轮换及潜空间重复 | 新干预入口在 32 道相同诊断题及同一状态上固定双目标交换和请求延迟。潜空间候选记录实际 cast 后的扰动签名、半径、去重、候选覆盖和部署成本。加入梯度、对角、随机和打乱协方差对照，以及同分支时点和独立生成的温度对照。 |
| 同一个生成门槛约束所有确认路线 | 保留 P5 原始 256 道确认题及父哈希。按既有顺序切成 4 个互斥的 64 题子集，冻结各自的方法、配置、主指标、评分器、代码、数据和预算。生成筛选检查所有三个预定步数的共同题集。 |

修补前已存在只读计划、冻结分区、严格 GPU 启动条件、原始历史归档、P4 提示和掩码不变量，以及可复用的固定计数矩。P5.1 保留这些实现。改动集中在 P5 的 `runner.py`、`protocol.py`、`validation.py`、`diagnostics.py`、`precision_reference.py`、`screening.py`、`decision_moments.py`、`controller.py`、`future_belief.py`、`experiments.py`、`interventions.py`、`output.py`、`confirmation.py` 及两个版本新增评分入口。同时更新 P5 配置和测试。

| 方法 | 部署前证据 |
| --- | --- |
| Confidence、margin | 真实生成工程门槛。官方等价、零系数等价、提示不变、无残留 mask、有限数值 |
| Deterministic、Empirical MC 和自适应 | 工程门槛与受保护候选实测，保存候选个数和保护位置 |
| 输入 VJP、固定计数输入 VJP | 工程门槛与对应 law 的输入 margin 核对。固定计数另验抽样数及保护目标 |
| 潜空间采样、方向分支 | 工程门槛与各自真实扰动证据，区分 cast 退化后的有效候选 |
| 局部与总体数学支持 | FP32 绝对和相对收缩容差为 `1e-4` 和 `1e-3`。局部带匹配输入与中心误差，近零方差用绝对误差。离散 gate 要求至少 K=32 的 MC 和成对、联合 flip 验证 |

数据按题目聚类。组内目标及同一题的状态不计作独立样本。空错误子集的 AUROC 保留为缺失。均值与方差的核心比较直接报告 `mean+variance − mean-only`。常数方差的跨状态 pooled 效应与逐状态排序分别可查。生成确认对预定主要对比用 Holm 校正，相关潜空间候选的 Pass@k 表示给定候选池的覆盖。耗时区分共享诊断、单方法部署等效和本地累计运行墙钟账本。

## 历史重评分与盲审

通过同一冻结来源重跑 `p5-numeric-v1` 和 `p5-numeric-v2`，共 2,163 条生成。保留 960 条完整 P4 pilot 和 16 对真实反事实。新提取器接纳有限自然语言终末式、核验终末等式并保留匹配片段和先前冲突。标准答案只读取固定 GSM8K 的正式数值终末字段。

| P4 pilot 960 条 | E0 | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 正确数 | 27 | 258 | 306 | 306 | 481 |
| v2 正确数 | 27 | 258 | 306 | 308 | 481 |
| v1 未解析 | 907 | 356 | 285 | 285 | 0 |
| v2 未解析 | 907 | 356 | 285 | 283 | 0 |

v2 的 E3 相对 v1 新增两条正确且无逆向转换。同批按题聚类区间为 0 至 +0.625 个百分点。128/32 的 margin 从 16/32 变为 17/32，Future MI + margin 仍为 14/32。64/16 的两者仍是 9/32 与 14/32。16 对反事实的 E3 为 commit 7/16、defer 5/16，两版一致。E4 为 8/16 对 8/16。这些结果仍是历史探索样本。

初次 v2 回放发现省略了既有 `Therefore: <number>` 写法，导致 133 条原来正确的 E3 被漏抽。恢复规则后全量重跑，档案中的最终结果只使用修正版本。140 张优先盲审卡已生成，状态为 `manual_review_pending`。盲审只展示问题、模型文本和待核对的候选答案。采样分层及概率在私有映射中。原 P5 历史报告保留。

私有历史工件目录为 `results/p5/patch/verified/`。其中 `evaluator_comparison.csv` 是分来源版本比较，`counterfactual_evaluator_comparison.csv` 是两版反事实，`blind_review_priority.csv` 是待填写盲审卡。

## GPU 只读计划与运行命令

| Profile | 题数 | 计划任务 |
| --- | ---: | ---: |
| smoke | 2 | 12 |
| belief_screen | 64 | 192 |
| trajectory_belief | 32 | 96 |
| math_local | 4 | 32 |
| math_embedding | 8 | 72 |
| math_precision | 4 | 48 |
| generation_lowstep | 32 | 128 |
| generation | 64 | 192 |
| intervention_paired | 32 | 32 |
| diversification | 32 | 32 |
| confirmation_belief | 64 | 192 |
| confirmation_math | 64 | 128 |
| confirmation_generation | 64 | 192 |
| confirmation_diversification | 64 | 64 |
| 兼容入口 core、pilot、intervention、confirmation | 24、64、16、64 | 88、128、16、192 |

只读计划包含模型前向、候选行、JVP/VJP 估计、每任务超时和缓存复用机会。数学先用短后缀和少量相同扰动查明确切误差，再使用 K=32、两个独立种子的非线性参考估计总体分布。精度矩阵覆盖 0.001 至 0.3 的六个尺度、BF16、FP32 和 TF32，并另比较 BF16 输入舍入后的 FP32 后缀。输出舍入诊断按 margin 量化计算。

GPU 初始共享上限 4 小时，烟测累计上限 0.5 小时。可用 `--profile-hours` 给单条路线设累计软分配。所有 `--max-hours` 指同一账本的总上限。扩展 8–12 小时需用户明确授权和 `--expanded-budget`。

```bash
cd /root/autodl-tmp/ProbLLaDa
export PROBLLADA_P5_GPU=1
export PROBLLADA_EXPECT_GPU='RTX PRO 6000 Blackwell'
bash scripts/preflight_p5_gpu.sh
bash scripts/run_p5.sh --budget-status
bash scripts/run_p5.sh --profile smoke --max-hours 0.5 --resume
```

烟测后，根据各自通过的门槛逐项选择入口，先查看剩余预算。

```bash
bash scripts/run_p5.sh --profile belief_screen --max-hours 4 --profile-hours 0.5 --resume
bash scripts/run_p5.sh --profile generation_lowstep --max-hours 4 --profile-hours 0.75 --resume
bash scripts/run_p5.sh --profile math_embedding --max-hours 4 --profile-hours 0.75 --resume
bash scripts/run_p5.sh --profile intervention_paired --max-hours 4 --profile-hours 0.25 --resume
bash scripts/run_p5.sh --profile diversification --max-hours 4 --profile-hours 0.5 --resume
```

确认前先汇总该路线的真实探索 run。设 `RUN` 为探索 run 的 `results/p5` 目录，`TRACK` 取 `belief`、`math`、`generation` 或 `diversification`。

```bash
source scripts/env.sh
bash scripts/run_p5.sh --profile "confirmation_$TRACK" --confirmation-schema
python scripts/summarize_p5.py "$RUN" --track "$TRACK" --freeze "$PROBLLADA_DATA/protocol/p51-selection"
bash scripts/run_p5.sh --profile "confirmation_$TRACK" --max-hours 4 --resume \
  --selection "$PROBLLADA_DATA/protocol/p51-selection/selection_$TRACK.json"
```

| 证据状态 | 范围 |
| --- | --- |
| `implemented` | 调度、分层门槛、解析 v2、诊断、生成、干预、扰动和四条冻结入口 |
| `cpu_tested` | 历史重评分、输入小张量/小模型、故障注入、评分、抽样、预算和只读计划 |
| `gpu_untested` | 真实模型等价、数学保真、干预、潜空间和成本测量 |
| `scientific_validation_pending` | 盲审、独立确认、方差增量和部署收益 |
| `failed` | 最终 CPU 测试无失败。初次解析兼容问题已重跑复核 |
| `not_implemented` | 固定上游未提供 attention 权重，高 attention 位置对照仍未实现 |

近期显存和延时数据待真实设备记录。重复的自然轨迹状态当前各自运行基线并计入实际离线成本。空或预算跳过的工件不计作通过。无卡阶段不需要任何新模型下载。
