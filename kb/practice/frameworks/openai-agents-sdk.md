# OpenAI Agents SDK：谁接手对话，谁决定工具能否执行

OpenAI Agents SDK 把模型调用、工具执行、Agent 交接和运行结果组织为一次可由应用发起的运行。适合把多个专长不同的 Agent 接入同一条对话：应用确定可选工具和交接对象，模型在给定范围内提出下一步，运行器执行相应协议。

![Runner 根据模型响应选择继续执行工具、转交其他 Agent、暂停等待批准或返回结果；Session 和 RunState 分别保存对话和运行快照](assets/openai-agents-sdk.svg)

## 一次请求里可以有多轮模型调用

Python 项目安装 `openai-agents==0.28.0` 后，从 `agents` 导入 `Agent`、`Runner` 和 `function_tool`。先把只读查询函数注册成工具，在 Agent 上声明职责与可用工具，再调用 `await Runner.run(agent, input)`。需要增量展示时使用 `Runner.run_streamed(...)` 并消费事件。数据库连接、当前登录人等宿主依赖可以通过运行上下文传给工具，不必把它们写进提示词。

[Runner 入口](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/src/agents/run.py#L282)接受起始 Agent 和输入；[默认循环](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/docs/running_agents.md#L27-L46)反复处理当前 Agent 的模型响应。普通函数工具返回后，结果默认追加到输入，再调用模型。交接请求会切换当前 Agent。得到符合预期的最终输出后，运行结束；下一轮将超出 `max_turns` 时，默认抛出 `MaxTurnsExceeded`。

例如，第一轮路由给提单助手，第二轮查询现有工单，第三轮生成答复。用户只提交了一条消息，运行器却已进行了三轮模型调用。若第二轮模型同时提出两次函数调用，这两次工具执行仍来自同一轮模型响应。

[函数工具的结束策略](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/src/agents/agent.py#L419-L439)可以改变这个计数。把 `tool_use_behavior` 设为 `stop_on_first_tool` 时，第一个工具结果直接成为最终输出。只读服务返回结构化结果时可以省去一次模型改写；如果工具返回的是中间检索材料，直接结束就少了综合判断。这项配置不适用于托管搜索工具。

## 交接与委派的区别在于返回路径

假设用户要求“诊断失败原因，必要时创建工单”。监控助手最熟悉日志，提单助手知道归属团队和字段要求。两者都能执行子任务，但由谁向用户说明完整结论，是架构选择的关键。

| 情形 | 组织方式 | 谁继续与用户交互 |
|---|---|---|
| 统一解释诊断和处理结果 | 将监控助手封装成 `Agent.as_tool()`，由主助手调用 | 子运行返回工具结果，主助手继续组织答复 |
| 需要专员持续向用户追问工单字段 | 将提单助手注册为 `handoffs` 目的地 | 交接后由提单助手接手本次运行，除非再发生交接 |

[注册反向交接](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/docs/multi_agent.md#L20-L33)只提供返回路径，模型是否使用它仍由当前运行决定。若必须先经统一审核才能交付，应由应用约束输出流程，而不能只要求专员“完成后请转回”。

在 [handoff 输入约定](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/docs/handoffs.md#L91-L97)中，`input_type` 描述交接工具的参数，例如转交原因和优先级。它既不替代下一位 Agent 的主要输入，也不会自动裁掉历史。若专员只能看摘要和必要字段，应另行配置 `input_filter`，并在数据服务校验访问权限。

## 暂停审批后，应用保存什么

```mermaid
sequenceDiagram
    participant H as 宿主应用
    participant R as Runner
    participant A as 审批人
    participant T as 工单服务
    H->>R: 启动运行，提供当前会话
    R-->>H: 返回待审批的工具调用
    H->>H: 保存 RunState 与业务操作键
    H->>A: 展示工具、目标和参数
    A-->>H: 对该调用作出决定
    H->>R: 使用原起始 Agent 和已决状态继续
    alt 已批准且仍有权限
        R->>T: 按业务键创建工单
        T-->>R: 返回工单标识
    else 已拒绝
        R->>R: 将拒绝结果交回运行流程
    end
    R-->>H: 返回结果或新的待决请求
```

将函数工具声明为需要审批后，先检查 `result.interruptions`。如果有待决项，调用 `result.to_state()`，由服务端保存这次运行的状态。收到人工决定后，加载原始待决项，对它调用 `state.approve(item)` 或 `state.reject(item)`，再以最初的顶层 Agent 执行 `Runner.run(agent, state, session=session)`。一次可能有多项待决，处理其中一项后仍可能再次暂停。参见[审批协议](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/docs/human_in_the_loop.md#L49-L75)。

- [Session](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/docs/sessions/index.md#L36-L64) 组织多次运行间的对话历史。恢复时应使用原会话或同一存储后端上的同一会话标识。审批期间如果往同一会话插入独立对话，原工具请求与返回之间就可能夹入其他消息。
- [RunState](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/src/agents/run_state.py#L881-L899) 保存继续这次运行所需的模型响应、生成条目和审批状态。只读到历史对话，未必知道哪个工具调用仍在等待决定。跨版本部署时，还要确认接管任务的进程能读取旧快照；同理，回滚后的程序也需要识别升级期间生成的待决快照。

**面试追问：批准一次是否就只会创建一张工单？** 审批的对象是某个工具调用。若工单已经创建，服务进程却在记录结果前退出，恢复旧快照可能再次发出创建请求。宿主需要为同一次提单意图分配稳定的业务键，由工单服务原子去重，或在重试前核对既有结果。[官方恢复说明](https://github.com/openai/openai-agents-python/blob/bc66eb31a815c818e1b5c22a712114dfd0e725a2/docs/human_in_the_loop.md#L207-L232)也要求由服务端妥善保管快照，不能信任客户端直接提交的整份运行状态。

[开发框架对比](README.md) · [多 Agent 协作](../../domains/orchestration/multi-agent/README.md) · [SDK 循环练习](../../domains/runtime/loop-and-harness/questions.md#harness-loop-001-agent-loop-和-harness-的边界在哪)

> 资料核对：2026-12-19。Python 包 `openai-agents` [v0.28.0](https://github.com/openai/openai-agents-python/releases/tag/v0.28.0)，对应提交 `bc66eb31a815`。
