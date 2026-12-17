# harness：Agent Runtime 与 Harness 工程

面向偏系统的 Agent 应用算法、Agent Harness / Runtime / Agent Infra、Coding Agent、Computer-Use / GUI Agent 岗位。

**前置章节**（来自 [track.json](track.json)）：[core/02 Agent 架构与设计模式](../../domains/runtime/agent-architecture/README.md)、[core/03 Prompt 与 Context Engineering](../../domains/context/prompt-context/README.md)、[core/04 工具调用、MCP 与 Skills](../../domains/tools/tool-use-mcp/README.md)、[core/09 评测与 Benchmark](../../domains/evaluation/evaluation/README.md)。

| 顺序 | 章节 | 预计分钟 | 学习优先级 | 配套题目 |
|---|---|---|---|---|
| 1 | [Agent Loop 与 Harness 的边界](../../domains/runtime/loop-and-harness/README.md) | 185 | 高 | [11 题](../../domains/runtime/loop-and-harness/questions.md) |
| 2 | [上下文装配、压缩与断点续跑](../../domains/context/context-compaction/README.md) | 180 | 高 | [11 题](../../domains/context/context-compaction/questions.md) |
| 3 | [权限、审批与沙箱隔离](../../domains/tools/sandbox-permissions/README.md) | 150 | 高 | [11 题](../../domains/tools/sandbox-permissions/questions.md) |
| 4 | [工具注册、路由、并发与错误恢复](../../domains/tools/tool-orchestration/README.md) | 150 | 中 | [11 题](../../domains/tools/tool-orchestration/questions.md) |
| 5 | [模型网关、流式、缓存与熔断降级](../../domains/services/gateway-reliability/README.md) | 170 | 中 | [15 题](../../domains/services/gateway-reliability/questions.md) |
| 6 | [Trace、回放与成本统计](../../domains/services/tracing-replay/README.md) | 150 | 中 | [12 题](../../domains/services/tracing-replay/questions.md) |
| 7 | [Coding Agent 与 Computer-Use Agent](../../domains/applications/coding-agent/README.md) | 210 | 中 | [14 题](../../domains/applications/coding-agent/questions.md) |
| 8 | [多 Agent 运行时：调度、交接与故障恢复](../../domains/orchestration/multi-agent-runtime/README.md) | 180 | 中 | [12 题](../../domains/orchestration/multi-agent-runtime/questions.md) |
| 9 | [从模型输出到用户界面](../../domains/services/event-protocol/README.md) | 105 | 中 | [2 题](../../domains/services/event-protocol/questions.md) |
| 10 | [长任务的执行权、超时与写回](../../domains/services/durable-jobs/README.md) | 130 | 中 | [3 题](../../domains/services/durable-jobs/questions.md) |

优先级用于学习教练安排章节。时间有限时，优先读与当前任务相关的部分。

**相关设计题**：[01 企业知识库问答 Agent](../../design/01-enterprise-kb-qa/README.md)、[02 仓库级 Coding Agent](../../design/02-coding-agent/README.md)、[03 Deep Research 研究助手](../../design/03-deep-research/README.md)，另有 04、05、06、09 也带 harness 标签，见[设计题清单](../../design/README.md)。
