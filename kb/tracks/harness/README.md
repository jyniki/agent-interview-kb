# harness：Agent Runtime 与 Harness 工程

面向偏系统的 Agent 应用算法、Agent Harness / Runtime / Agent Infra、Coding Agent、Computer-Use / GUI Agent 岗位。选这个方向的依据见[方向调研](../README.md)。

**前置章节**（来自 [track.json](track.json)）：[core/02 Agent 架构与设计模式](../../core/02-agent-architecture/README.md)、[core/03 Prompt 与 Context Engineering](../../core/03-prompt-context/README.md)、[core/04 工具调用、MCP 与 Skills](../../core/04-tool-use-mcp/README.md)、[core/09 评测与 Benchmark](../../core/09-evaluation/README.md)。

| 顺序 | 章节 | 预计分钟 | 面试频率 |
|---|---|---|---|
| 1 | [Agent Loop 与 Harness 的边界](01-loop-and-harness/README.md) | 180 | 高 |
| 2 | [上下文装配、压缩与断点续跑](02-context-compaction/README.md) | 180 | 高 |
| 3 | [权限、审批与沙箱隔离](03-sandbox-permissions/README.md) | 150 | 高 |
| 4 | [工具注册、路由、并发与错误恢复](04-tool-orchestration/README.md) | 150 | 中 |
| 5 | [模型网关、流式、缓存与熔断降级](05-gateway-reliability/README.md) | 150 | 中 |
| 6 | [Trace、回放与成本统计](06-tracing-replay/README.md) | 150 | 中 |
| 7 | [Coding Agent 与 Computer-Use Agent](07-coding-agent/README.md) | 210 | 中 |
| 8 | [多 Agent 运行时：调度、交接与故障恢复](08-multi-agent-runtime/README.md) | 180 | 中 |

合计 1350 分钟，约 22.5 小时，不含复习。“面试频率”对应 track.json 的 `weight`：3 为高，2 为中，1 为低。时间紧时先读“高”的章节。

**相关设计题**：[01 企业知识库问答 Agent](../../design/01-enterprise-kb-qa/README.md)、[02 仓库级 Coding Agent](../../design/02-coding-agent/README.md)、[03 Deep Research 研究助手](../../design/03-deep-research/README.md)，另有 04、05、06 也带 harness 标签，见[设计题清单](../../design/README.md)。
