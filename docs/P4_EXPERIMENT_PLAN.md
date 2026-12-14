# P4 实验计划

| Profile | 主要运行 | 累计上限 |
|---|---|---:|
| smoke | 两道短生成、一个协议审计、一个单层匹配 JVP/VJP。正式模型 token ID 及 λ=0 门槛 | 0.5 小时 |
| core | 协议审计、共享未来读出、commit-now/defer 和少量匹配数学探测 | 4 小时 |
| pilot | 32 道新探索题。主 128/32，历史 64/16。与 margin、confidence、额外去噪步数和行数配平对照比较 | 4 小时 |
| confirmation | 冻结探索阶段最多三种方法，在互斥的预留 128 题上验证 | 8 小时 |
| extended / diversification | 更高 K、较长生成、多步候选、remasking 和概率采样 | 8 小时 |

预算范围是同一数据盘的 P4 累计运行壁钟。调度器在每个样本和 forward 前检查期限。完成中的 GPU kernel 无法抢占。意外退出时保守计入未落盘工作预留。每次运行固定仓库提交、数据 revision、候选分布和设备设置。样本写入原子化。候选缓存包括完整输入、目标、配置、驱动种子和后端，计算对照关闭跨策略缓存，计入每个方法部署成本。每题 baseline 轨迹在当前评估中共享。实际运行只由手动 GPU 授权启动。

最优策略冻结用探索集真实生成收益，追踪 paired difference、correct-to-incorrect、incorrect-to-correct 和延迟。确认集至少 2,000 次按原始题目 bootstrap。运行条目和失败状态都须归档。行数配平的 confidence replay 是成本安慰剂，额外实际去噪步数和普通 margin 是独立强基线。可匹配项单独标示，行数或候选数相等不能推断延迟相等。

科学结论的预设分支依次检查实际 commitment 价值、MC 与解析传播差距、数学增益能否传到生成、是否存在置信度互补、是否只对有害确认有用、是否应停止扩样，以及 Pass@k 的 oracle 覆盖率是否有实际选择价值。
