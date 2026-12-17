# evaluation：Agent 评测

设计评测平台时，先明确任务怎么算通过，再考虑评分器、实验规模和上线判据。

**前置章节**（来自 [track.json](track.json)）：[core/02 Agent 架构与设计模式](../../domains/runtime/agent-architecture/README.md)、[core/09 评测与 Benchmark](../../domains/evaluation/evaluation/README.md)。

| 顺序 | 章节 | 预计分钟 | 学习优先级 | 配套题目 |
|---|---|---|---|---|
| 1 | [评测设计：任务分层、数据集构造与指标](../../domains/evaluation/eval-design/README.md) | 180 | 高 | [11 题](../../domains/evaluation/eval-design/questions.md) |
| 2 | [LLM-as-Judge：偏差、校准与一致性](../../domains/evaluation/llm-as-judge/README.md) | 150 | 高 | [11 题](../../domains/evaluation/llm-as-judge/questions.md) |
| 3 | [轨迹与长程任务评测](../../domains/evaluation/trajectory-eval/README.md) | 150 | 高 | [10 题](../../domains/evaluation/trajectory-eval/questions.md) |
| 4 | [主流 Agent Benchmark 与它们的局限](../../domains/evaluation/benchmarks/README.md) | 150 | 中 | [11 题](../../domains/evaluation/benchmarks/questions.md) |
| 5 | [线上评测、A/B 与回归门禁](../../domains/evaluation/online-regression/README.md) | 180 | 中 | [11 题](../../domains/evaluation/online-regression/questions.md) |
| 6 | [评测与训练闭环：bad case 回流与防过拟合](../../domains/evaluation/eval-training-loop/README.md) | 150 | 中 | [10 题](../../domains/evaluation/eval-training-loop/questions.md) |

优先级用于学习教练安排章节。时间有限时，优先读与当前任务相关的部分。

**相关设计题**：[04 Agent 评测平台](../../design/04-agent-eval-platform/README.md)，另有 01、02、03、08 也带 evaluation 标签，见[设计题清单](../../design/README.md)。

**相关论文精读**：[SWE-bench](../../papers/09-swe-bench.md)、[τ-bench](../../papers/10-tau-bench.md)。
