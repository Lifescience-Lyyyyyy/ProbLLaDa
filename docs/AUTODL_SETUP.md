# AutoDL 配置

默认把项目放在 `/root/autodl-tmp/ProbLLaDa`，把虚拟环境、权重、缓存、数据集和结果放在同一个持久盘的独立目录。用 `findmnt -T /root/autodl-tmp`、`df -h /root/autodl-tmp` 和 cgroup 限额核对实际环境。设置路径的变量见 `.env.example`。

无卡模式从 `/root/miniconda3/bin/python` 建立 venv。若镜像带有兼容的 CUDA PyTorch，venv 复用该版本。否则选用 CPU wheel。切换 GPU 模式后可通过 `PROBLLADA_TORCH_INDEX` 和 `PROBLLADA_TORCH_VERSION` 显式安装合适的 CUDA wheel，或通过 `PROBLLADA_ENV` 选择另一个环境。

## 网络和重试

项目默认向官方 Hugging Face 匿名请求。有认证需求时，使用 `hf auth login` 在终端登录，随后用 `--use-hf-login` 重试。第三方镜像禁用带凭据的模式。

当 AutoDL 只能访问公开镜像时，先在可直接访问 Hugging Face 的机器执行 `python scripts/download_model.py --metadata-only`。把生成的模型目录和官方清单传到 AutoDL，再仅对权重分片执行以下命令。完整性校验使用官方清单的 SHA-256、文件长度和 safetensors 索引。

```bash
cd /root/autodl-tmp/ProbLLaDa
source scripts/env.sh
HF_ENDPOINT=https://hf-mirror.com python -u scripts/download_model.py
python scripts/download_datasets.py --offline
bash scripts/preflight_cpu.sh --require-ready
```

镜像由 AutoDL 帮助文档列出。官方开发集也可以先下载再复制到其 revision 目录。AutoDL 依赖安装源异常时，可用 `PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheels` 重跑 `setup_cpu.sh`，保留原环境和已下载的文件。 [AutoDL 学术资源加速](https://www.autodl.com/docs/network_turbo/)

无卡下载可使用 `nohup setsid` 和数据盘日志脱离 SSH。GPU 运行可放在 tmux 中，已完成样本会逐个落盘。实例关机后使用 `--resume` 恢复到同一 Git 版本，预算包含已记录的运行时间。
