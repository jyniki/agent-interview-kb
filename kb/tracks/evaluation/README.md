# evaluation：Agent 评测

面向 Agent 评测算法和评测平台岗位。评测对所有 Agent 岗都是高频题，其他方向也建议加选。选这个方向的依据见[方向调研](../README.md)。

**前置章节**（来自 [track.json](track.json)）：[core/02 Agent 架构与设计模式](../../core/02-agent-architecture/README.md)、[core/09 评测与 Benchmark](../../core/09-evaluation/README.md)。

| 顺序 | 章节 | 预计分钟 | 面试频率 |
|---|---|---|---|
| 1 | [评测设计：任务分层、数据集构造与指标](01-eval-design/README.md) | 180 | 高 |
| 2 | [LLM-as-Judge：偏差、校准与一致性](02-llm-as-judge/README.md) | 150 | 高 |
| 3 | [轨迹与长程任务评测](03-trajectory-eval/README.md) | 150 | 高 |
| 4 | [主流 Agent Benchmark 与它们的局限](04-benchmarks/README.md) | 150 | 中 |
| 5 | [线上评测、A/B 与回归门禁](05-online-regression/README.md) | 180 | 中 |
| 6 | [评测与训练闭环：bad case 回流与防过拟合](06-eval-training-loop/README.md) | 150 | 中 |

合计 960 分钟，约 16 小时，不含复习。“面试频率”对应 track.json 的 `weight`：3 为高，2 为中，1 为低。只把评测当辅助方向时，先读前三章。

**相关设计题**：[04 Agent 评测平台](../../design/04-agent-eval-platform/README.md)，另有 01、02、03、08 也带 evaluation 标签，见[设计题清单](../../design/README.md)。

**相关论文精读**：[SWE-bench](../../papers/09-swe-bench.md)、[τ-bench](../../papers/10-tau-bench.md)。
