# P4 协议审计

上一轮 P2-Fix 的 `Probe.draw` 在原始分支把 `clean` 写入整个 eligible 区域。`recovery` 传入整个序列的 argmax。可见位置的输入 token 可能因此更新。P3 的原始候选先按当前 mask 填预测，未被重新掩码的可见 token 继续使用原输入。P4 的命名显式区分这两个分布。历史 `p2fix` 实现和结果归档保留。

`legacy_p2fix_replacement` 可按原来的全序列 RNG 形状和写入规则复现。同一人工状态上的随机候选已纳入等价测试。`original_corrected` 只用预测填当前 mask，其后的 re-mask 可以遮掉已有上下文，但不会将可见 token 换成其他可见 token。`context_deletion` 从可见位置删减上下文。`future_completion` 从未保护的 mask 补全。`categorical_replacement` 显式允许替换。审计分开统计运行时的 argmax 分歧、新 mask、新可见、可见替换、Hamming 和保护约束。

同名义概率与固定影响位置数是两个对照。未来场景保护组过大时缩组。没有剩余上下文时记录缺失并用基线决策。确定性 confidence top-k 只有一个候选。按概率自适应扩展 K 时，实际 K 与停止条件随样本保存。

旧 P2-Fix 扩展确认上 K=64 flip pooled AUROC 0.8760，confidence 0.9407。现有 P3 独立确认中 20/32 对 18/32，配对区间跨零。旧报告和逐样本归档用于产生 P4 假设。新 GSM8K exploration 32 题，预留 confirmation 256 题，按原始样本 ID 与此前全部划分及保存的历史 manifest 去重。确认 launcher 默认取预留集的前 128 题。已冻结的 WikiText validation 没有可用的新文章，core 仅对照标记为 legacy 的旧文章。GSM8K test 封存。

生成主评分使用显式最终答案，数值用有理数正规化。另保存上游 GSM8K `####` 格式的精确字符串评分和历史最后数字评分。无法解析的答案计为错，分别报告分歧、EOS、槽上限和截断。 [GSM8K 上游提取器](https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py)
