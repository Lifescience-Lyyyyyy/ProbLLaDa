# 固定上游版本

| 内容 | 版本 | 复用与核对 |
| --- | --- | --- |
| [LLaDA 官方仓库](https://github.com/ML-GSAI/LLaDA/tree/9182493720ed723ef8031210d85959364e51cbe0) | `9182493720ed723ef8031210d85959364e51cbe0` | 原样调用 `generate.py::generate`。核对 `EVAL.md`、`eval_instruct/lm_eval/models/diffllm.py` 和 OpenCompass 的 Instruct GSM8K 配置。 |
| [LLaDA-8B-Instruct 权重仓库](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/tree/08b83a6feb34df1a6011b80c3c00c7563e963b07) | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | 核对 `config.json`、`configuration_llada.py`、`modeling_llada.py`、tokenizer 和 6 个 safetensors 分片的索引。 |
| [ProbFormer 官方仓库](https://github.com/Hleephilip/ProbFormer_public/tree/c7ae328c1da2655a23564cbbf0e4e80c3591294d) | `c7ae328c1da2655a23564cbbf0e4e80c3591294d` | 核对 `src/probformer/moments/diagonal.py` 的线性、softmax、注意力和残差方差，以及 `applications/img_refine.py` 的 4 个独立候选、前缀统计和原始确定性中心。 |

权重使用 BF16，32 层、32 个 Q/KV heads、SiLU gated MLP、RMSNorm、half-split RoPE、双向 SDPA。固定配置关闭 Q/K 归一化、FlashAttention、ALiBi 和 KV cache。Tokenizer 的 EOS 为 126081，扩散 mask 为 126336。模型配置记录 Transformers 4.46.3，项目所用 4.49.0 已在官方配置缩小版上验证 CPU 前向、padding、适配器和原始生成入口。

官方生成按块迭代，按候选概率选择转移位置。这里使用单块、零温度、零 CFG、低置信度排序，保留官方的转移规则和 chat template。官方评测使用不同的生成长度、块大小和评估协议，本项目的 16 题训练集诊断单独记录。

ProbFormer 的视觉初始化使用连续高斯候选和配对 CFG 方差。ProbLLaDA 迁移相同的前缀统计和确定性中心，候选改成 Bernoulli 重遮蔽。LLaDA 的 RMSNorm、RoPE 和 gated MLP 公式按原生算子推导。上游源码以独立的 pinned checkout 保存，保留仓库许可证。模型卡声明 MIT。 [ProbFormer 论文](https://arxiv.org/html/2612.05810v1) · [LLaDA 论文](https://arxiv.org/abs/2502.09992)
