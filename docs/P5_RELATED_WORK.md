# P5 相关工作与原创性审计

| 已核验原文 | 方法与模型 | 与 P5 重叠及区分 |
|---|---|---|
| [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) | LLaDA 在掩码离散反向扩散中并行预测并确认 token。 | 被复用的生成器、固定分块与 confidence 基线。 |
| [Lookahead Unmasking Elicits Accurate Decoding](https://proceedings.mlr.press/v306/lee26ab.html) · [arXiv](https://arxiv.org/abs/2511.05563) | LookUM 提议备选 unmasking 路径，用模型不确定性作 verifier，包含 LLaDA。 | 未来轨迹与不确定性控制已有直接先例。P5 保护固定目标并分解其支持度均值和固定竞争方向。 |
| [LoPA](https://arxiv.org/abs/2512.16229) | 候选填充顺序在并行分支中比较，使用分支置信度估计未来并行潜力。 | 前瞻与并行分支已有先例。P5 测量等预算位置交换后的配对数值正确性。 |
| [Reliable Parallel Decoding](https://arxiv.org/abs/2609.36452) | LLaDA/Dream 上用预测稳定性、置信度和上游熵预算决定确认顺序。 | 自适应确认和条件不确定性与 P5 相邻。P5 另比较同一候选的均值、方差及敏感性方向。 |
| [Uncertainty Quantification for Large Language Diffusion Models](https://arxiv.org/abs/2605.14570) · [项目](https://mbzuai-nlp.github.io/uq-for-lldms/) | D-CoCoA 使用生成轨迹差异和扩散似然，跨多个 diffusion LLM。 | 轨迹不确定性已有分支。P5 明确保护反事实目标、使用固定计数提议与实际决策间隔。 |
| [Where-to-Unmask](https://arxiv.org/abs/2602.09501) | 使用真值 oracle 指导掩码顺序的学习与比较。 | 对照说明 unmasking 顺序有可干预含义。P5 部署分支选择看不到真值。 |
| [Remasking Discrete Diffusion Models](https://arxiv.org/abs/2503.00307) · [项目](https://remdm.github.io/) | 离散扩散反向过程纳入可重新掩码的已提交词。 | ReMDM 提供 remasking 先例。P5 固定旧 token 作 anchor，并显式配对高低风险和随机分支。 |
| [Targeted Remasking](https://arxiv.org/abs/2605.26436) | 预印本提出置信度与时间差触发的重掩码，当前 arXiv 页面标为撤回。 | 仅作为概念检索线索，缺乏可依赖的实验结论。 |
| [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) | 多条随机推理轨迹作数值答案边际多数选择，原文以自回归模型评估。 | 普通温度采样和多数票是必须比对的部署控制。 |
| [Information Value Theory](https://dblp.org/rec/journals/tssc/Howard66.html) | 比较观察信息前后的最优期望效用。出版方 DOI 见 DBLP。 | 模型支持度和真实数值正确性分别作为不同效用；这类泛函已有基础。 |
| [Delta method](https://pascal-francis.inist.fr/vibad/index.php?action=getRecordDetail&idt=5138228) · [Linearised Laplace](https://proceedings.mlr.press/v162/antoran22a.html) | 前者给出泰勒矩近似，后者在神经网络权重分布上使用 Jacobian 线性化。 | 方向矩属于一阶 delta method。P5 传播指定输入补全分布而非权重后验。出版社 DOI 页面本次无法读取，前者书目信息由 bibliographic record 核对。 |
| [Simple Random Sampling](https://online.stat.psu.edu/stat506/Lesson01) · [有限总体含入概率](https://libra.unine.ch/server/api/core/bitstreams/c7f8d9bf-8648-4e25-9e58-2b3d621bdd05/content) | 无放回的含入变量具有共同固定总和，引入有限总体修正。 | 均匀固定计数协方差已有统计基础。P5 使用它计算同一组共享抽样下的 logit 方向矩。 |
| [Probabilistic Transformers for Generative Models](https://arxiv.org/abs/2612.05810) · [PyTorch JVP](https://docs.pytorch.org/docs/2.8/generated/torch.func.jvp.html) | ProbFormer 侧挂逐坐标方差并用于视觉生成，JVP 是标准自动微分操作。 | 概率扰动和协方差传播已经有先例。P5 增加固定 margin 梯度方向、匹配 RMS 及离散与线性化分布的分离检验。 |

现有来源足以把前瞻、重掩码、方向矩恒等式和采样分别归为已有技术。尚未核实“保护目标的有限计数提议 + 输入 VJP 标量联合分布 + 等 compute 干预终点”有无完全相同先例。现阶段不作首创或生成收益主张。
