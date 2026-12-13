# Phase 0–2 状态

| 阶段 | 当前证据 |
| --- | --- |
| 无卡环境 | AutoDL 资源上限 0.5 核和 2 GiB，持久数据盘约 50 GiB。用独立 venv 复用镜像 PyTorch 2.8.0+cu128。 |
| 上游核对 | LLaDA、ProbFormer 及模型与数据 revision 已固定。 |
| 开发集 | GSM8K train 和 WikiText-103 validation 已就位，离线校验通过。 |
| CPU 方差验证 | WSL 上小张量 Jacobian、Monte Carlo、候选统计和官方 LLaDA 缩小版集成测试通过。AutoDL 可运行同一测试入口。 |
| 官方 LLaDA 8B 权重 | 公共模型匿名下载。仅在全部分片、索引和官方 SHA-256 通过后标记就绪。 |
| P0 生成及 profiling | GPU 入口已编写，等待 A100 模式的实测。 |
| ProbLLaDA-V0 | 方差侧路、候选统计和诊断已编写，真实 8B 等价性、Monte Carlo 及恢复实验待执行。 |
| GPU 小时 | 本轮无卡阶段为 0。A100/H200 估算等待真实 profiling。 |

当前验收状态以 AutoDL 的 `bash scripts/status.sh` 为准。权重就绪后由用户手动切换 A100 模式，再运行 GPU smoke。精简结果归档使用 `bash scripts/collect_results.sh`。
