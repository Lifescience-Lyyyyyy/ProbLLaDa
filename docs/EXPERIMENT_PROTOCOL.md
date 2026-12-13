# 实验协议

GSM8K 使用 `openai/gsm8k` 的 `main/train`，固定 revision `740312add88f781978c0658806c59bc2815b9866`。WikiText-103 使用 `Salesforce/wikitext` 的 `wikitext-103-v1/validation`，固定 revision `b08601e04326c79dfdd32d625aee71d232d685c3`。两份数据各固定 100 个 parquet 行号，smoke 使用前 16 个。GSM8K 的 test split 保留。

Smoke 对 8 个固定 prompt 执行 64 token / 16 steps 的官方生成，记录 3 组长度/步数组合的延迟与峰值显存。P2 在 2 个 prompt 的 early、middle、late 三个状态比较边界、解析传播和相同候选的最终样本方差。每个 prompt 的 middle 状态另用 K=32 做独立候选对照及小尺度高斯诊断。Masked recovery 使用 0.25、0.5、0.75 三种比例，测量 reference-token reconstruction error。

每个样本写入单独 JSON。重启时用相同提交和配置跳过已完成样本。Extended 需显式运行，且要求 smoke 完成。真实指标和生成内容保存在数据盘，精简归档由 `scripts/collect_results.sh` 生成。
