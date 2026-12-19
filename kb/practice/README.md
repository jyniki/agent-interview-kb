# Agent 项目解析与技术选型

要在研发平台里加入编程助手，可以接入现成的编程 Agent，也可以自己控制模型调用、工具和会话。如果团队已经有多种助手，真正缺的是管理并行任务、查看差异和审查代码的界面，就该先看编程工作台。三种选择会把不同的维护责任留给团队。

## 项目索引

点击项目名查看架构、任务流程和一手资料。最后一列按同一种任务比较可替换的方案。

| 要建设的能力 | 项目解析 | 选型时优先核对 |
|---|---|---|
| 构建多步应用 | [LangGraph](frameworks/langgraph.md) · [OpenAI Agents SDK](frameworks/openai-agents-sdk.md) · [Google ADK](frameworks/google-adk.md) | [谁决定下一步，怎样交接、审批和恢复](frameworks/README.md) |
| 组织模型与工具调用 | [pi](harness/pi.md) · [DeepSeek Harness](harness/deepseek-harness.md) · [Deep Agents](harness/deep-agents.md) | [会话、扩展接口和插件装配由谁管理](harness/README.md) |
| 跨渠道个人助手 | [OpenClaw](personal-agents/openclaw.md) · [Hermes Agent](personal-agents/hermes-agent.md) | [会话如何隔离，历史经验如何复用](personal-agents/README.md) |
| 编程 Agent | [Codex](coding-agents/codex.md) · [Claude Code](coding-agents/claude-code.md) · [OpenCode](coding-agents/opencode.md) | [如何提交任务、控制工具权限和恢复执行](coding-agents/README.md) |
| 编程工作台 | [Orca](workbenches/orca.md) · [T3 Code](workbenches/t3-code.md) | [工作区、并行任务和审查结果归谁管理](workbenches/README.md) |
| 长期记忆服务 | [Hindsight](memory/hindsight.md) · [Mem0](memory/mem0.md) | [如何写入、检索和修正跨会话信息](memory/README.md) |
| 团队协作应用 | [DeepSeek Super Agent 研究原型](team-agents/super-agent.md) | 如何把群聊请求交给独立工单处理，再把结果送回原会话 |

## 哪些项目可以替换，哪些需要配合

![编程工作台委派任务给编程助手，个人助手读写记忆服务，团队应用借助执行框架组织任务。](assets/project-map.svg)

**开发框架与执行循环。** 如果业务要求两条审查分支全部通过才能发布，需要先确定谁记录分支进度、谁判定汇合条件。即便每个节点都使用同一套模型和工具循环，单次循环结束也不代表整个流程完成。选[开发框架](frameworks/README.md)时核对跨节点状态，选[执行框架](harness/README.md)时再看一次任务怎样调用模型、接收工具结果和中断。

**工作台与编程 Agent。** 更换工作台后，即使磁盘上的 Git 分支还在，新界面也未必知道哪个任务正在等待批准。更换编程 Agent 后，即使界面保留了聊天历史，新执行器也未必能从原来的工具调用继续。评估迁移成本时，分别核对工作区、会话和未完成操作的标识。

**个人助手与记忆服务。** 助手负责根据账号和会话决定能查谁的记录，记忆服务负责在给定范围内查找相关内容。排查一条过时偏好时，可以依次核对写入记录、召回结果和发给模型的上下文。若记录已经更新而召回结果仍旧，优先检查索引和版本过滤。

**消息调度与执行循环。** [OpenClaw](personal-agents/openclaw.md) 的会话队列决定哪个请求获得执行机会，[pi](harness/pi.md) 的循环决定何时读取新指令。排查“发出停止指令后仍有写入”时，按时间核对消息接收、循环读取和工具提交。写入已经提交时，再缩短排队时间也无法撤销它。

**团队应用与执行框架。** [Super Agent](team-agents/super-agent.md) 使用 [DeepSeek Harness](harness/deepseek-harness.md)。前者处理谁提出请求、由哪个工单承接、结果交给谁；后者组织会话里的模型和工具调用。执行结束后通知发送失败，应用仍需要记录交付状态，以便单独补发。

## 面试中怎样讲选型

以接入编程助手为例。先给出约束：同一仓库要并行改两个分支，写入前需要批准，断线后能继续审查。用[工作台对比](workbenches/README.md)说明如何隔离改动，再用[编程 Agent 对比](coding-agents/README.md)说明审批和恢复走哪条接口。最后说明如何验收：两份差异能独立审查，已经批准的操作不会因重连重复执行，测试结果对应实际准备合入的版本。

[技术原理与题库](../overview.md#技术领域) · [编程助手设计题](../design/02-coding-agent/questions.md) · [岗位学习路径](../paths/README.md#按岗位备考)
