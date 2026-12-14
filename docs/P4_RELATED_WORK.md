# P4 相关工作核查

| 来源 | 主要定义或用法 | 与 P4 的关系 |
|---|---|---|
| [Probabilistic Transformers for Generative Models](https://arxiv.org/abs/2612.05810) | Lee 等提出附着在预训练 Transformer 上的 Gaussian 对角状态和解析传播。 | 概率侧路与冻结 anchor 的直接先例。P4 诊断离散补全提议的匹配分布、固定数量负相关和决策方向。 |
| [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) | Nie 等以掩码过程建模并迭代预测被掩码 token。 | 固定 LLaDA 与原始 confidence 策略是锚点。 |
| [Lookahead Unmasking Elicits Accurate Decoding](https://proceedings.mlr.press/v306/lee26ab.html) · [预印本](https://arxiv.org/abs/2511.05563) | Lee 等用候选 unmask 路径及不确定性 verifier 选择路径。 | 前瞻 unmasking 和不确定性验证已有直接先例。P4 固定受保护目标，对同一状态的等预算位置交换评估实际生成效用。 |
| [LoPA](https://arxiv.org/abs/2512.16229) | 并行探索 token-filling orders，用分支置信度衡量未来并行潜力。 | 候选未来分支是共同设定。P4 估计受保护目标的风险及延迟选择收益。 |
| [Fast-dLLM](https://arxiv.org/abs/2505.22618) · [团队出版页面](https://research.nvidia.com/labs/eai/publication/fast-dllm/) | 高置信位置可并行确认，另有近似 KV cache。 | 置信优先和自适应确认是必要对照。 |
| [Reliable Parallel Decoding](https://arxiv.org/abs/2609.36452) | 用末层稳定性与先行未知位置熵预算控制确认。 | 不确定上下文导致延迟确认已有明确先例。P4 直接采样该上下文并测量配对结果。 |
| [Guiding Diffusion Language Models with Denoising Entropy](https://arxiv.org/abs/2512.21336) | Chen 等累计路径预测不确定性并用于事后选择或实时控制。 | 从不确定性控制解码路径有明确先例。该 arXiv 条目早期版本使用不同标题。 |
| [Uncertainty Quantification for Large Language Diffusion Models](https://arxiv.org/abs/2605.14570) · [项目页面](https://mbzuai-nlp.github.io/uq-for-lldms/) | Vazhentsev 等结合真实中间轨迹差异、掩码似然和 remasking 动态评估生成不确定性。 | P4 区分自然轨迹和约束反事实，并用实际干预价值为评估终点。 |
| [Measuring Temporal Linguistic Emergence](https://arxiv.org/abs/2604.23235) | 在去噪时间上分析轨迹误差，对上下文扰动做直接和旁路敏感性分析。 | 启动前对直接替换和上下文补全的统计单位分别记录。 |
| [ReMDM](https://arxiv.org/abs/2503.00307) · [项目页面](https://remdm.github.io/) | 改变离散扩散的反向过程，使已提交 token 可再次掩码。 | Remask 已有先例。P4 的贡献候选是同状态的候选风险与收益比较。 |
| [Targeted Remasking](https://arxiv.org/abs/2605.26436) | 用概率、触发镜像和时间差选择再掩码位置，讨论延迟确认。 | 与已提交 token 的重新掩码检查直接相关。P4 增加保护目标的未来补全。 |
| [Where-to-Unmask](https://arxiv.org/abs/2602.09501) | 通过 ground-truth oracle 比较不同 unmasking order。 | 说明顺序比较已有参考，P4 的候选构造只输入当前模型状态。 |
| [Howard, Information Value Theory](https://doi.org/10.1109/TSSC.1966.300074) · [DBLP](https://dblp.org/rec/journals/tssc/Howard66.html) | 有信息时的最优期望效用，与无该信息时的最优期望效用之差。 | P4 information value 用模型预测支持度作为效用，是同类决策泛函。 |
| [Hutchinson trace estimator](https://doi.org/10.1080/03610919008812866) · [Bekas 等的对角估计](https://doi.org/10.1016/j.apnum.2007.01.003) | 用随机符号和矩阵向量积估计 trace 或 diagonal。 | P4 将相同向量带入 residual Jacobian 和决策投影。 |

截至 2026-12-14 已核查上述可访问的原始论文、会议页面或 DOI。对“固定目标的匹配补全分布、固定数量 covariance、等计算预算的 commit-now/defer 终点”这一组合的直接首发性尚未验证。任何原创性主张须在完整查阅最近稿件、复核任务和对照后再确定。
