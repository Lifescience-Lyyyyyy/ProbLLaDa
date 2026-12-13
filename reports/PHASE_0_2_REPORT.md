# Phase 0–2 状态

| 阶段 | 当前证据 |
| --- | --- |
| 无卡环境 | AutoDL 资源上限 0.5 核和 2 GiB，持久数据盘约 50 GiB。用独立 venv 复用镜像 PyTorch 2.8.0+cu128。 |
| 上游核对 | LLaDA、ProbFormer 及模型与数据 revision 已固定。 |
| 开发集 | GSM8K train 和 WikiText-103 validation 已就位，离线校验通过。 |
| CPU 方差验证 | WSL 和 AutoDL 均运行了 7 项 CPU 测试。AutoDL 保存了 24 条 Jacobian 和 24 条 Monte Carlo 对照。本地的扩展 CPU 运行保存了 72 条 Monte Carlo 对照。 |
| 官方 LLaDA 8B 权重 | AutoDL 上 6 个分片共 16.03 GB。文件长度、safetensors 索引以及 Hugging Face 官方 SHA-256 验证均通过。公共分片经 AutoDL 文档列出的镜像匿名下载。 |
| P0 生成及 profiling | GPU 入口已编写，等待 A100 模式的实测。 |
| ProbLLaDA-V0 | 方差侧路、候选统计和诊断已编写，真实 8B 等价性、Monte Carlo 及恢复实验待执行。 |
| GPU 小时 | 本轮无卡阶段为 0。A100/H200 估算等待真实 profiling。 |

当前验收状态以 AutoDL 的 `bash scripts/status.sh` 为准。权重就绪后由用户手动切换 A100 模式，再运行 GPU smoke。精简结果归档使用 `bash scripts/collect_results.sh`。
