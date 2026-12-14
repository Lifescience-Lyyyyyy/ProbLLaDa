# P4 数学规格

## 前瞻状态与决策读出

对给定当前序列、受保护目标和探测设置，P4 定义提议分布 \(Q_\phi\)。未来补全只在未知、可编辑、未保护的位置取样。原有可见位置保留输入 token，目标保持 mask。原始反向扩散分布由固定 LLaDA 采样器定义。P4 的目标约束 rollout 探测的是另一个分布。

固定当前 top-1 \(a\) 和竞争方向 \(a-b\)。每批候选共享目标 logits，记录经验 flip、anchor risk、有符号支持变化、predictive entropy、MI、固定 margin 方差、margin shift 和 consensus。

\[
V_{\mathrm{adapt}}=E_Q[\max_w p(w\mid X)-p(a\mid X)],\qquad
V_{\mathrm{info}}=E_Q[\max_w p(w\mid X)]-\max_w E_Q[p(w\mid X)].
\]

前者比较固定的当前选择，后者比较最优的单一未来选择。两者在精确定义下非负。它们使用模型概率。最终答案正确性由同状态配对干预估计。

## 匹配协方差与线性化

对每个局部位置，\(X=(1-B)e_m+B e_W\)。设 \(q=E[B]\)、\(d=E[e_W]-e_m\)。

\[
E[X]=e_m+qd,\qquad
\operatorname{Cov}(X)=q\Sigma_{\mathrm{lex}}+q(1-q)dd^\top .
\]

在已知位置和保护目标上，输入协方差为零。词汇低秩因子是 \(\sqrt{q p(w)}(e_w-\mu_{\mathrm{lex}})\)，补全因子是 \(\sqrt{q(1-q)}d\)。

若从 \(n\) 个位置均匀无放回取 \(k\) 个，\(q=k/n\)，不同指示变量的协方差是 \(-q(1-q)/(n-1)\)。给定固定方向 \(g\) 和 \(s_j=g_j^\top d_j\)，补全分量的投影可用 \(q(1-q)n/(n-1)\sum_j(s_j-\bar s)^2\) 计算，无需构造整序列协方差。边界 \(n=1\) 且固定数量时，该项为零。加权无放回使用其实际采样规则和中心化样本因子，解析均匀公式对该模式显式禁用。

中心协方差和 anchor-relative 二阶矩分别保留。后者包含 \((\mu-x_0)^2\)。均值的显式一阶传播为 \(f(x_0)+J_{x_0}(\mu-x_0)\)。协方差可以在 anchor 或候选均值处线性化。Gaussian 和离散比较分别使用其实际采样点和中心化向量。真实 GPU 低精度 Gaussian 诊断用实际 cast 后样本构造 JVP 方向。

## 决策导数与残差

Direct VJP 对同一固定 margin 求输入梯度。参数冻结，梯度只保留在输入方向，JVP 用数学 SDPA 后端。对独立 block 协方差，按位置记录 \(g_j^\top\Sigma_j g_j\)。固定数和样本因子路径使用跨位置项。

残差 \(y=x+f(x)\) 的整体方向为 \(v+J_fv\)。共同样本上的交叉项是 \(2\operatorname{Cov}(v,J_fv)\)。联合平方估计自然非负。Hutchinson 的有限 probe 对照保留噪声，使用 \(E[\epsilon\odot J_f\epsilon]\) 估计对角。方向局部贡献是线性敏感性。

比较相同固定 margin 的经验方差、diagonal、JVP 和 VJP。用 \(-m/(\sigma+\epsilon)^\beta\) 和常量、打乱、同尺度各向同性对照隔离 margin 的影响。真实测量保留端点、退化和缺失原因。Hutchinson 的原始工作用于 trace estimator，逐坐标对角估计可见 Bekas、Kokiopoulou 与 Saad。 [PyTorch JVP](https://docs.pytorch.org/docs/2.8/generated/torch.func.jvp.html) · [PyTorch autograd.grad](https://docs.pytorch.org/docs/2.8/generated/torch.autograd.grad.html) · [Bekas 等](https://doi.org/10.1016/j.apnum.2007.01.003)
