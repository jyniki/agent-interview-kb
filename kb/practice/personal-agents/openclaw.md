# OpenClaw：多渠道个人助理的网关、会话与执行调度

OpenClaw 把聊天渠道、控制端和执行设备接到一个常驻的 Gateway。手机发来一条消息，桌面端可能正在观察同一次运行，工具还可能在另一台设备上执行。这三个端点各有自己的连接，决定它们是否共享对话历史、谁能继续写入的，是网关管理的会话和运行状态。

![渠道消息经过绑定和会话路由，进入队列，再由运行时读写会话并执行工具](assets/openclaw.svg)

## 网关连接了哪些组件

渠道适配器维护消息平台的连接，把平台账号、发送者、群组等信息带入路由。控制端通过 WebSocket 提交请求、订阅事件；手机或其他设备可以用 `node` 角色连接，声明自己支持的命令和能力。发起请求的客户端与提供设备能力的节点可以分别配对、分别授权。实际调用还要满足工具策略和设备端权限。

Agent 的工作区提供指令、技能和文件。运行时负责准备模型输入、执行工具、处理流式输出。把模型供应商从 A 换到 B，可以保留原来的渠道和会话路由；把同一条消息改派给另一个 Agent，则可能同时换掉指令、工作区、工具集合和历史。

## 先选处理者，再决定共用哪段历史

[`resolveAgentRoute`](https://github.com/openclaw/openclaw/blob/65b513ad40242d1357f02104f3d2a30d1681f6d6/src/routing/resolve-route.ts#L462) 先按渠道和账号取得可用的绑定规则，再按优先级匹配。具体对话对象的绑定优先于账号或渠道的通用绑定；没有命中时再选默认 Agent。返回值里的 `matchedBy` 说明命中了哪一层规则。

选定 `agentId` 后，还要构造 `sessionKey`。对同一个 Agent 的私聊，[会话键实现](https://github.com/openclaw/openclaw/blob/65b513ad40242d1357f02104f3d2a30d1681f6d6/src/routing/session-key.ts#L177)提供了四种范围。下表假设发送者标识完整，且没有额外的身份合并规则。

| `dmScope` | 区分对话所用的维度 | 适用条件 |
| --- | --- | --- |
| `main`（默认） | 同一个 Agent 的主会话 | 一个人通过多个入口延续同一段对话 |
| `per-peer` | 对话对象 | 不同入口的对象标识能可靠区分身份 |
| `per-channel-peer` | 渠道、对话对象 | 同名标识在不同平台可能指向不同的人 |
| `per-account-channel-peer` | 渠道、接入账号、对话对象 | 同一平台接入多个账号，历史需要分别保留 |

因此，两个用户都被允许访问同一个机器人，并不意味着他们应当读到同一段历史。还要检查渠道是否传入了有效的 `peerId`：在上述函数的私聊分支里，缺少该值会退回主会话。多人使用时应在接入端拒绝身份不完整的消息，并检查绑定规则是否覆盖了全局设置。分开历史以后，共享工作区和外部工具仍要单独控制访问范围。

## 一次运行的确认、执行和交付

`sessionKey` 标识路由所指的逻辑对话，`sessionId` 标识当前实际使用的会话，`runId` 标识一次运行。重置对话可以让同一个键对应新的会话；在原会话内继续提问则会产生新的运行。排查超时或重发时，三个标识不能互换。

以下是控制端调用 `agent` RPC 的路径。聊天适配器也会参与会话调度，但不要求每个渠道都先发出这个 RPC。

```mermaid
sequenceDiagram
    participant C as 控制端
    participant G as Gateway
    participant Q as 会话控制器
    participant R as 运行时
    C->>G: agent 请求和会话标识
    G->>G: 校验请求，解析会话，保存元数据
    G-->>C: runId 和 acceptedAt
    G->>Q: 为实际会话申请执行权
    Q->>R: 获得全局容量后启动
    loop 模型与工具交互
        R-->>G: 文本增量或工具事件
        G-->>C: 转发运行事件
    end
    R-->>G: 运行结束或失败
    C->>G: agent.wait 查询该 runId
    G-->>C: 终态或等待超时
```

收到 `runId` 说明请求已被接受。模型输出一段文字后，运行仍可能继续调用工具。即使 `agent.wait` 已返回成功，若还需证明回复送达原聊天窗口，也要查看渠道交付记录，例如可用的 `terminalReceipt.sourceReplyDelivered`。控制端等待超时不能证明工具没有执行。

在使用 OpenAI Responses 的内嵌运行中，[`response.completed` 只结束一次模型响应](https://github.com/openclaw/openclaw/blob/65b513ad40242d1357f02104f3d2a30d1681f6d6/docs/concepts/agent-loop.md#L25-L39)。即使只收到文本，提供方明确返回 `end_turn: false` 时，循环也会继续请求模型，除非宿主已停止或取消。助手消息中的 `openai_responses_terminal` 记录的是提供方的信号；要确认宿主是否真的发起下一次请求，还要查后续事件。

## Gateway 重启后应该恢复哪一步

恢复时先核对[中断前保存的状态](https://github.com/openclaw/openclaw/blob/65b513ad40242d1357f02104f3d2a30d1681f6d6/docs/gateway/restart-recovery.md#L23-L65)。同样是客户端没有收到回复，可能需要继续推理，也可能只剩投递。

| 重启时的状态 | 运行时的处理 |
| --- | --- |
| 主会话运行中断，原请求人仍有权限 | 接受一次恢复输入；已排队的用户输入随后按先进先出处理 |
| 暂时无法查询访问权限 | 保留中断记录，标记 `waiting-for-access`，后台重试检查 |
| 原请求人的授权已撤销 | 拒绝续跑，在会话中留下原因；不能借其他参与者的身份继续 |
| `sessions_yield` 正在等待且唤醒来源仍有效 | 保持等待，启动时不额外调用模型 |
| `openclaw agent --deliver` 的最终答复已交给投递队列 | 记录 `reply-completed`，剩余发送由队列处理，无需重新生成答复 |

在[等待鉴权恢复](https://github.com/openclaw/openclaw/blob/65b513ad40242d1357f02104f3d2a30d1681f6d6/src/gateway/session-restart-resume.ts#L1159-L1249)期间，应用发来的新消息会收到暂不可用的错误，已接入的聊天渠道则会等待。客户端不能把这两种输入都当作已经排队。即使恢复成功，重启前已发出、结果尚未写入历史的外部操作仍应按业务标识查证，不能只凭对话中缺少结果就重新执行。

## 会话串行能解决哪些并发问题

调度器先按实际会话取得执行权，再竞争全局容量。这样，同一段历史上排队的后续请求不会先占满所有运行名额。执行者在写入对话记录前还有一道检查：提交时核对预期的写入者是否仍是当前 `activeWriterRunId`，避免已被换下的运行迟到后改写新历史。

新消息如何处理则由队列模式决定。`collect` 适合把连续补充合成下一轮，`followup` 适合保留独立的后续轮次，`steer` 允许在后端支持时向运行中的任务补充指令。已发出的模型请求并不会因入口收到新消息就自动改变。

诊断延迟时，可记录接收、会话放行、获准使用全局容量、首个模型输出四个时间点。若只有同一会话的第二条消息等待很久，增加全局并发通常无效；若多个独立会话都卡在容量申请，则要检查并发上限和下游吞吐。最后一段还包含上下文准备和推理，不能一概算作排队。

## 接入与面试推演

单人部署可先让 Gateway 监听本机回环地址，连接一个控制端、一个聊天渠道，再按任务增加设备节点。多账号接入时，用互不相关的测试身份检查处理者、会话键和回复目的地。一个状态目录由一个 Gateway 持有；水平扩容前要先划分状态归属，不能假定多个副本可以同时写同一份本地状态。

**两个会话同时修改同一条工单，网关已经串行，为什么还会丢更新？** 串行范围是各自的会话。两个运行仍可能读到同一版工单，随后先后覆盖。工单服务应按对象版本做条件更新，发生冲突后重新读取；对结果未知的重试，另用业务请求标识去重。前者防止覆盖其他修改，后者防止同一动作重复执行。

原始资料：[网关架构](https://docs.openclaw.ai/concepts/architecture) · [会话管理](https://docs.openclaw.ai/concepts/session) · [队列模式](https://docs.openclaw.ai/concepts/queue) · [运行与写入协议（源码同版）](https://github.com/openclaw/openclaw/blob/65b513ad40242d1357f02104f3d2a30d1681f6d6/docs/concepts/agent-loop.md)

[个人助理对比](README.md) · [多智能体运行时](../../domains/orchestration/multi-agent-runtime/README.md) · [服务可靠性题库](../../domains/services/gateway-reliability/questions.md)

[对应练习：共享状态的并发写入与隔离](../../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-005-多个子-agent-把结果写回共享状态怎么保证重复送达乱序和越权写都不出错)

> 资料核对：2026-12-26。源码依据：`65b513ad4024`，文中链接指向该提交。
