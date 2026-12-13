# 对角方差传播

确定性中心来自原生 LLaDA。方差侧路使用一阶 delta method。每一步保留 `diag(J diag(u) J^T)`，连接到下一步时使用逐算子对角闭合。

| 算子 | 传播 |
| --- | --- |
| Linear | `(W ** 2) @ u`。偏置没有额外方差。按输出通道分块计算。 |
| SiLU | 在原生输入处计算导数平方乘以方差。 |
| RMSNorm | 使用 RMS 倒数和归一化耦合项。实现将对角自身贡献与其他通道贡献分别写成非负项。 |
| RoPE | 使用模型返回的位置正余弦，交换 head 内前后半部的方差再加权。 |
| Gated MLP | 默认按两支独立闭合。可选联合 Jacobian，保留同一输入引起的两支协方差。 |
| Attention | 使用 score Jacobian、softmax Jacobian 和 value 路径。使用原生双向 mask 及 Q/K 及位置变换，逐 query 块保留 FP32 统计。 |
| Residual | 加和 skip 和 branch 的方差。 |

Q/K 共享输入、注意力分数之间、注意力与 V 之间、各残差分支之间的协方差在默认近似下省略。原始注意力使用 SDPA，方差侧路显式计算概率。侧路的浮点误差不会替换确定性结果。非有限或负方差被视为错误。

候选在可编辑位置对原始 token 或 mask 位置的 clean argmax 进行 Bernoulli 重遮蔽。可指定 `tau=t`。默认 `tau` 为可编辑区当前 mask 比例裁剪到 `[0.1,0.9]`。固定 prompt 和 padding，通过显式 editable mask 保持控制 token。边界默认在 `floor(0.25 × num_layers)`，在线统计样本方差与原生中心的偏差。每层 token 评分为通道标准差均值。
