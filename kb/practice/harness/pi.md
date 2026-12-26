# pi：把编程 Agent 嵌进自己的应用

[Harness 对比](README.md) · [项目索引](../README.md)

pi 是一款终端编程助手，也把终端背后的会话、工具和模型调用做成了可嵌入组件。做一个 IDE 助手，编辑器可以自己管理选区和补丁预览，把一轮修改、运行检查、根据报错继续修正交给 pi。接入方首先要决定两件事：谁持有会话，谁有权实际修改文件。

![pi 由 AgentSession 管理输入和生命周期，SessionManager 持有分支历史，Agent Loop 调用模型与工具](assets/pi.svg)

## 从终端到嵌入式会话

已有终端能力够用时，扩展可以注册命令、增加工具、订阅事件。在 Node.js 或 Bun 中自建界面，可通过 [TypeScript SDK](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sdk.md) 取得 `AgentSession` 对象。如果宿主使用另一种语言，或要把运行时放在独立进程，可选 [RPC 模式](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/rpc.md)，通过标准输入输出逐行传递 JSON。进程间通信需要额外处理消息关联、异常退出和资源回收。

这三种入口复用的核心分工是：

| 组件 | 持有的状态 | 接入方可以决定什么 |
| --- | --- | --- |
| [`createAgentSession`](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/sdk.ts) | 装配模型、配置、资源加载器、会话管理器和工具 | 沿用工作目录下的资源发现，或显式指定可加载的资源和工具 |
| [`AgentSession`](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/agent-session.ts) | 当前会话的运行状态、排队的输入、重试、压缩与扩展 | 什么时候追加指令、取消、订阅事件和释放会话 |
| [`SessionManager`](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/session-manager.ts) | 条目树、当前叶节点和用于重建上下文的记录 | 持久化或仅存内存；从哪条分支继续 |
| [`agent-loop`](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts) | 本次运行的上下文、模型输出和工具结果 | 工具执行策略、调用前后检查、轮次结束后的决策 |

最小接入可以先把执行能力关掉，验证一条普通消息能否走完整个会话。下面假设已按该版本配置模型，在可信环境中运行：

```ts
import { createAgentSession, SessionManager } from "@earendil-works/pi-coding-agent";

const { session } = await createAgentSession({
  sessionManager: SessionManager.inMemory(),
  noTools: "all",
});
try {
  await session.prompt("解释 TypeScript 中 unknown 与 any 的区别。");
  console.log(session.getLastAssistantText());
} finally {
  session.dispose();
}
```

`inMemory()` 控制的是对话历史，`noTools` 控制的是工具配置。两者都不会让已加载的扩展失去进程权限。若产品只允许读用户选中的文件，宿主应明确控制加载哪些扩展、暴露哪个读取接口，并在文件访问处限制范围。把 shell 工具直接交给模型，再用提示词要求「只读」，无法实现同样的约束。

## 一次提交可以触发多轮模型调用

拿一次普通的工具调用看，pi 的一轮 `turn` 包含一条助手消息和由它触发的工具结果。用户只提交一次，模型可能先读取文件，再检查引用，最后答复。此时客户端能看到多次 `turn_end`。

```mermaid
sequenceDiagram
    participant H as 宿主
    participant S as AgentSession
    participant L as Agent Loop
    participant M as 模型
    participant T as 工具
    H->>S: prompt
    S->>L: 启动运行
    L->>M: 当前上下文和工具声明
    M-->>L: 助手消息含工具调用
    L->>T: 校验参数并执行获准调用
    H->>S: steer 补充约束
    T-->>L: 返回工具结果
    L-->>S: turn_end
    L->>S: 读取已排队的 steering
    S-->>L: 返回补充约束
    L->>M: 工具结果和补充约束
    M-->>L: 最终答复
    L-->>S: turn_end 后发出 agent_end
    S-->>H: 无自动后续工作时发出 agent_settled
```

上图画的是正常续跑路径。看 `runLoop` 的停止条件，几个顺序会直接影响编辑器行为：

- **纠正当前方向**用 `steer`。常规情况下，当前助手消息及其工具批次处理完后，循环读取补充指令。已执行的写入不会因此撤销。若用户要求立即停止，应走取消路径，再检查实际变更。
- **追加下一项工作**用 `followUp`。内层循环先处理工具续跑和 steering，自然停下时外层才取 follow-up。如果 `finishTurn` 要求再走一轮而刚好有 follow-up，循环先使用这条真实输入，避免额外空转一轮。
- **显式结束**是单独的分支。工具结果已加入上下文后，循环调用 `finishTurn`，再发出 `turn_end`。若决策为 `end`，直接发出 `agent_end` 并返回，不再走本次循环的常规队列检查。

### 并行执行与有序回填

[`executeToolCalls`](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts#L517-L532) 按整批选择执行策略。配置要求串行，或任一工具声明 `executionMode: "sequential"`，整批就按顺序执行。否则进入[并行路径](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts#L592-L660)：先依次准备调用，再并发执行通过检查的任务。工具完成事件可以先后交错，回填给模型的结果按原调用顺序组织。

`tool_execution_start` 在 `prepareToolCall` 之前发出。一次参数校验失败的调用也可能有开始和结束事件，实际工具却从未运行。若最后一个调用仍在等待准入，前面已经准备好的调用也要等到整批准备完成才能执行。忽略事件开销、资源竞争和取消时，设第 i 项的准备耗时为 pᵢ，获准后的执行与收尾耗时为 eᵢ，则这段并行路径的耗时约为 `Σpᵢ + max(eᵢ)`。把开始事件到结束事件的时差全算成外部服务耗时，会误判瓶颈。

这解释了两个容易混淆的现象。第一，耗时较短的读取可以先出现在进度面板里，但模型历史仍与原调用相对应。第二，按顺序回填不能消除并发写冲突：两个工具若都依赖文件的旧内容，仍需串行、版本校验或事务。另有一条保护针对截断输出：当助手消息因长度限制结束时，参数也可能被截断，循环把该消息中的工具调用全部标为失败，避免执行不完整的操作。

## RPC 客户端怎样判断任务结束

SDK 在空闲会话中发起普通 `prompt()` 可以等待运行结束。RPC 则先返回这条命令如何被处理，后续事件再描述执行过程。根据 [RPC 命令协议](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/rpc-commands.md)，`success: true` 下还要区分三种 `data.disposition`：

| 返回值 | 宿主应该怎么做 |
| --- | --- |
| `handled` | 输入已被扩展命令或处理器消费。这条提交没有启动运行，不要为它单独等待 `agent_settled`。 |
| `queued` | 展示排队状态；消息可能被移出队列，不能提前标记完成。 |
| `started` | 继续消费消息、工具与生命周期事件。接受后的错误也从事件流读取。 |

`message_end` 给出一条完整消息，`agent_end` 结束一次底层运行。重试、上下文过长后的恢复或排队输入都可能让会话继续。宿主要等会话不再自动推进，才看 `agent_settled`。如果进程提前退出，客户端应终止等待，核对工作区中已经发生的变更。这个信号不证明补丁通过了测试；UI 应把「运行已停止」和「变更已验收」分开显示。

## 分支、压缩和上下文编辑改变什么

默认会话文件保存一棵条目树。设公共前缀是 `A → B`，之后分别接 `C → D` 和 `E`。当前叶节点为 `E` 时，模型上下文从 `A → B → E` 构造，另一条分支的原始消息不会自动混入；若切换时生成了分支摘要，摘要可以携带离开路径的信息。

[分支命令](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sessions.md)决定历史保存在哪里。`/tree` 在同一文件内切换路径，`/fork` 从早先的用户消息分出新会话，`/clone` 把当前活动分支复制到新会话。三个操作都不会替你切换 Git 工作树。若两条方案需要不同的文件状态，应额外隔离工作目录。

[会话格式](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/session-format.md)还区分原始条目与投影。压缩决定使用哪份摘要和保留哪些后续条目；`buildSessionProjection()` 再按目标应用所选路径上最新的 `context_edit`。替换只改可见内容，保留原角色和元数据；`replacement: null` 让目标不出现在投影中。原条目仍在，因而「下一次模型请求看不到」不能用来证明数据已从存储中清除。

**面试追问：怎样实现一次可中断、可分支的代码修改？** 先说明 RPC 回执和运行结束事件的区别，再分别说明队列怎么处理新指令、分支如何重建模型输入、文件系统如何独立恢复。可对照[最小执行循环还缺哪些上线条件](../../domains/runtime/loop-and-harness/questions.md#harness-loop-011-最小的-agent-loop-只有调模型执行工具写回结果三步上线前至少要补哪几样)、[上下文压缩](../../domains/context/context-compaction/README.md)和[编程助手系统设计](../../design/02-coding-agent/questions.md)。

> 资料核对：2026-12-26。源码依据：`145f6b3a1f92`，文中链接指向该提交。
