# 编程 Agent：Codex 与 Claude Code

两者都可以接收代码任务，在仓库中检索、修改、运行命令并根据反馈继续工作。选择接入方式时，先明确宿主程序要参与哪些环节：只收一份分析结果、在工具执行前作决定，还是长期维护一个能随时接续的交互界面。

- [Codex：从命令行任务到交互式编程助手](codex.md)——沿一次命令审批，理解脚本事件、线程协议和重连。
- [Claude Code：项目上下文、工具控制与会话恢复](claude-code.md)——从项目指令到工具约束，分析 SDK 的运行预算和文件回退。

## 同一项任务，两条接入路径

| 开发需求 | Codex | Claude Code |
|---|---|---|
| 在仓库里使用 | `codex`，项目约定可写入 `AGENTS.md` | `claude`，项目约定可写入 `CLAUDE.md` |
| 一次性自动化 | `codex exec --json` 输出逐行事件 | `claude -p` 可选择 JSON 或流式输出 |
| 交互集成 | App Server 暴露线程、轮次、条目和双向请求 | Agent SDK 让宿主消费消息、控制工具和执行预算 |
| 需要人作决定 | 审批请求关联到具体调用，客户端响应服务端请求 | 权限模式、工具规则与 Hooks 共同决定是否询问、放行或拦截 |
| 接续工作 | `thread/resume` 继续线程，`thread/fork` 分叉历史 | `--resume` 继续会话，附加 `--fork-session` 创建分支会话 |
| 确认执行结果 | 检查轮次终态、命令结果和对应文件差异 | 检查 `subtype`、`is_error` 和实际产物；单次查询返回错误结果后还可能抛异常，见[执行与恢复](claude-code.md) |

这些是两条有代表性的集成路径，并非产品能力全集。项目约定参见 [Codex 的 AGENTS.md 指南](https://developers.openai.com/codex/guides/agents-md/)和 [Claude Code 的指令加载规则](https://code.claude.com/docs/en/memory)。

## 两边的 turn 能不能放在同一张报表里？

一次修复先读源码，再修改文件、运行测试，最后给出回复。在 Codex App Server 中，这些动作可以全属于用户发起的同一轮。在 Claude Agent SDK 中，若三组工具调用分别由三次模型输出发起，再加最后一次纯文本输出，就消耗四轮。直接比较轮数，会把接口定义的差异误当成执行效率的差异。

做横向评估时，在相同仓库基线、任务说明、权限和验收条件下记录每项任务的完成情况、耗时、成本与人工干预次数。若模型、网络或测试环境不同，应单列差异。进一步排查时，再回到各自的事件记录，区分搜索范围过大、反复改错和等待审批造成的耗时。

**选型时看哪一层需要定制。** 编辑器要把多个线程、差异和待批命令长期呈现在不同面板里，可以先评估 App Server 的对象和事件是否满足交互要求。已有 Python 或 TypeScript 服务想接管工具决策、限制运行轮数并收集结果，可以先评估 Agent SDK。若主要需求是同时管理多个仓库、设备和执行后端，另看 [Orca 与 T3 Code](../workbenches/README.md)。

[项目总览](../README.md) · [执行循环](../../domains/runtime/loop-and-harness/README.md) · [仓库级编程助手设计题](../../design/02-coding-agent/questions.md)

> 资料核对：2026-12-19。本文结论限于官方公开文档描述的行为。
