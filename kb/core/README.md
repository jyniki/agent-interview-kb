# 通用层

所有 Agent 算法岗都会问的内容，共 16 章。按下表顺序读。

目录编号是章节的固定 ID，发布后不改，所以和阅读顺序不一致（例如 15 GPU 与性能基础排在第 2 位）。阅读顺序以本表和 [core.json](core.json) 为准，学习教练也按这个顺序排计划。

| 顺序 | 章节 | 预计分钟 | 建议先读 |
|---|---|---|---|
| 1 | [01 LLM 与 Transformer 基础](01-llm-foundations/README.md) | 275 | 无 |
| 2 | [15 GPU 与性能基础](15-gpu-performance/README.md) | 170 | 01 |
| 3 | [02 Agent 架构与设计模式](02-agent-architecture/README.md) | 160 | 01 |
| 4 | [03 Prompt 与 Context Engineering](03-prompt-context/README.md) | 150 | 02 |
| 5 | [04 工具调用、MCP 与 Skills](04-tool-use-mcp/README.md) | 165 | 02 |
| 6 | [05 规划与推理](05-planning-reasoning/README.md) | 170 | 02 |
| 7 | [06 记忆系统](06-memory/README.md) | 160 | 02 |
| 8 | [07 RAG、搜索与 Deep Research](07-rag-search/README.md) | 225 | 02 |
| 9 | [14 Embedding 与向量检索基础](14-embedding-retrieval/README.md) | 150 | 07 |
| 10 | [08 多 Agent 系统](08-multi-agent/README.md) | 150 | 02 |
| 11 | [09 评测与 Benchmark](09-evaluation/README.md) | 150 | 02 |
| 12 | [10 安全与可靠性](10-safety-reliability/README.md) | 150 | 02 |
| 13 | [16 数据工程：清洗、去重、去污染与标注质量](16-data-engineering/README.md) | 180 | 01 |
| 14 | [11 后训练入门：SFT 与偏好优化](11-post-training-basics/README.md) | 195 | 01 |
| 15 | [12 强化学习入门：从策略梯度到 PPO](12-rl-basics/README.md) | 200 | 11 |
| 16 | [13 Agent 系统设计方法](13-system-design/README.md) | 190 | 09、10 |

合计 2840 分钟，约 47.3 小时，按一般水平估计，不含复习。“建议先读”取自[知识地图](../00-roadmap.md)里的依赖图，不是硬性要求。

每章目录里有 `README.md`（知识正文）和 `questions.md`（面试题）。学完一章，先只看题目标题自己口述答案，再对照一句话答案和要点。

读完通用层，按目标岗位选垂类：[training](../tracks/training/README.md)、[harness](../tracks/harness/README.md)、[evaluation](../tracks/evaluation/README.md)、[inference](../tracks/inference/README.md)。怎么选见[知识地图](../00-roadmap.md#四个垂类方向)。
