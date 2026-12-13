# ProbLLaDA

无卡阶段负责准备 AutoDL 环境、固定 LLaDA-8B-Instruct 权重和开发集，并验证小张量的方差算子。A100 阶段使用冻结的 BF16 模型、官方聊天模板和官方 mask-predict 生成。

## AutoDL

在已经挂载持久盘的 AutoDL 实例上运行。

```bash
cd /root/autodl-tmp/ProbLLaDa
export PROBLLADA_PYTHON=/root/miniconda3/bin/python
bash scripts/prepare_cpu.sh
bash scripts/status.sh
```

通过 `source scripts/env.sh` 使用同一个 Python 环境和数据盘路径。下载支持从中断位置继续。命令参数、匿名镜像模式和离线恢复见 [AutoDL 配置](docs/AUTODL_SETUP.md)。

通过无卡验收后，手动切换 AutoDL 至 A100 模式，再运行 GPU smoke。

```bash
bash scripts/preflight_gpu.sh
bash scripts/run_first_gpu.sh --max-hours 8
bash scripts/run_first_gpu.sh --resume --max-hours 8
bash scripts/collect_results.sh
```

在用户明确选用其他显卡做功能验证时，通过 `PROBLLADA_EXPECT_GPU` 指定预检要匹配的型号，例如 `PROBLLADA_EXPECT_GPU="RTX PRO 6000 Blackwell" bash scripts/run_first_gpu.sh`。每次运行记录实际显卡型号。

上游固定版本和方法说明见 [源码核对](docs/UPSTREAM_AUDIT.md)、[数学说明](docs/MATHEMATICAL_SPEC.md) 和 [实验协议](docs/EXPERIMENT_PROTOCOL.md)。

P2-Fix 的 Full MC、协方差诊断和 P3 的生成试验入口见 [P2-Fix/P3 实验协议](docs/P2FIX_PROTOCOL.md)。
