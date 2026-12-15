# P5 无卡验收

| 状态 | 当前结果 |
| --- | --- |
| `implemented` | 历史重评分、冻结分区、前瞻信念分解、解析方向矩、配对精度诊断、控制器、等预算交换、remask、潜空间分支、GPU 预算与恢复入口。 |
| `cpu_tested` | WSL 与 AutoDL 无卡配置、两端各 44 项 P5 测试、本地 46 项 P0–P4 回归测试、真实历史重评分和作图、六个 GPU profile 的只读计划。 |
| `gpu_untested` | 固定 8B 真实烟测、前瞻筛选、精度矩阵、生成 pilot、干预、remask、潜空间分支与冻结后的独立确认。 |
| `pending` | 844 张 E5 盲审卡，真实模型科学门槛，最终确认与跨语料验证。 |
| `failed` | 本地 P5 与旧测试终次执行均为 0 失败。 |
| `not_implemented` | 高 attention 上下文对照。固定的上游适配器在启用 `output_attentions` 时抛错。已接入随机、邻近、方向敏感度和独立方差贡献四种位置对照。 |

## 环境与固定版本

- WSL2 的 Python 3.12.3、PyTorch 2.6.0+cpu，单线程且屏蔽 CUDA。该环境核验了 15 个固定 checkpoint 项目中的 9 个配置、代码和 tokenizer 文件。
- AutoDL 在 `/root/autodl-tmp` 的持久盘上运行 Python 3.12.3、PyTorch 2.8.0+cu128。可见 CUDA 为 false，单线程，已有 15/15 个固定 checkpoint 文件，验收时约有 22 GiB 可用。两端均未实例化 8B。
- 历史 P4 代码提交为 `9ec16f9bf0656caddc2dccf1e2a25e4dac9da170`，模型为 `08b83a6feb34df1a6011b80c3c00c7563e963b07`。检查了 P2/P3 生成与查档、P4 探测和 readout、同扰动投影、生成与调度器、固定 LLaDA 注意力实现。
- 历史来源为本地 `.cache/probllada-p4-gpu-20261215-results.tar.gz` 和 `.cache/probllada-p2fix-p3-results.tar.gz`。文件 SHA-256、样本 ID、旧评分、原始输出和中断记录保存在本地产物。
- CPU 测试和 AutoDL 部署对应 P5 代码提交 `a87471cc092e8fc27669d589e4f40df6ab0f1779`，已核对该提交进入 GitHub `main`。重评分明细、分歧、盲审材料和权重均排除于版本控制。

## 无卡实测

```bash
bash scripts/prepare_p5_cpu.sh
bash scripts/run_p5_rescore.sh
bash scripts/run_p5_cpu_tests.sh
bash scripts/run_p5.sh --profile smoke --plan
```

历史重评分读取 2,163 条生成，含完整 P4 pilot 的 960 条。验收复核了 110 项历史输入 SHA-256 和 7 张图像。重新统计的历史准确率、配对区间、反事实和提取分歧详见仅本机保存的 `reports/P5_HISTORICAL_RESCORING.md`。源清单、图、盲审卡和完整 CSV 位于 `results/p5/rescoring/`。

44 项 P5 用例包含 27 项数字提取、11 项数学与分布验证、6 项小模型或流程测试。覆核内容包括精确枚举、标量 MC、跨位置固定数量协方差、零信号控制器、共享边界、分支预算、resume 和参考答案隔离。另运行 46 项 P0–P4 回归测试。固定 GSM8K train 分区为探索 128、诊断 32、确认 256，本地与 AutoDL 的三组哈希完全一致，官方 test 保持封存。AutoDL 复验日志为 `/root/autodl-tmp/logs/p5-cpu-validation-a87471c.log`。

本地有一项归档限制。历史 P4 未保存独立的 anchor 概率方差。P5 的均值与方差控制器需要 GPU 上补采该信号。旧 WikiText validation 没有剩余完整独立文章，当前诊断使用未用过的 GSM8K train 题目。Every-eighth remask 在同一未修改基线的多个时点独立比较，每题最多保留配置指定的时点数。

## GPU 启动

用户手动打开已批准显卡后，依次评估前置门槛与各阶段结果。预算值为同一账本上的累计 GPU 小时。

```bash
source scripts/env.sh
export PROBLLADA_P5_GPU=1
export PROBLLADA_EXPECT_GPU='RTX PRO 6000 Blackwell'
bash scripts/preflight_p5_gpu.sh
bash scripts/run_p5.sh --profile smoke --max-hours 0.5
bash scripts/run_p5.sh --profile core --max-hours 4 --resume
bash scripts/run_p5_generation.sh --max-hours 4 --resume
```

补充干预的默认累计上限各为 2 小时。超过当前累计上限的调用会返回预算守卫。

```bash
bash scripts/run_p5.sh --profile intervention --max-hours 2 --resume
bash scripts/run_p5.sh --profile diversification --max-hours 2 --resume
```

将 `PILOT_RUN` 指向通过探索门槛的实际 pilot run 目录。只有配对筛选通过才会写出确认所需的冻结配置。

```bash
python scripts/summarize_p5.py "$PILOT_RUN/results/p5" --freeze "$PROBLLADA_DATA/protocol/p5-selection"
bash scripts/run_p5.sh --profile confirmation --max-hours 4 --resume \
  --selection "$PROBLLADA_DATA/protocol/p5-selection/selection.json"
```

4 小时以上需要明确授权和 `--expanded-budget`，配置最大为 12 小时。相关流程见 [实验计划](P5_EXPERIMENT_PLAN.md)。
