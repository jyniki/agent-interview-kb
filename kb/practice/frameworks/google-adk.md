# Google ADK：用事件连接 Agent、工作流和会话服务

Google Agent Development Kit（ADK）是构建 Agent 应用的开发框架。以 Python 版为例，开发者可以用 `LlmAgent` 描述由模型决定下一步的交互，也能用 `Workflow` 显式编排节点。两种入口都需要解决同一个集成问题：应用怎样知道这次调用做了什么，下次进入时还能读到哪些结果？

![Google ADK 由 Runner 关联会话和调用，通过节点执行器运行 LlmAgent 或 Workflow，事件流分别支持前端显示和会话更新](assets/google-adk.svg)

## 应用、会话和调用各管什么

一个用户可以在同一应用中开启多段会话。一段会话可以跨多次请求。一次调用（invocation）可以产生多条事件，甚至涉及多个 Agent。把用户标识直接当成任务号，会把同一用户的不同工作混在一起。

接入 Python 版时，在 Python 3.11 及以上环境中安装 `google-adk==2.17.1`，配置要使用的模型。先定义根 Agent 和工具，将根 Agent 放入 `App`，再向 `Runner` 提供应用和会话服务。显式创建会话后，使用 `runner.run_async(user_id=..., session_id=..., new_message=...)` 迭代事件。[Runner 初始化参数](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/runners.py#L286-L311)中的 `auto_create_session` 默认关闭，不能假设传入任意会话号都会创建新会话。

以收集故障信息为例，交互式助手先询问受影响的服务。用户补充范围后，工作流可以并行查询告警和变更记录，最后汇总时间线。对话阶段需要保留谁说了什么；排查阶段还需要记录每一路查询是否完成、结果属于哪次调用。只保存聊天文本无法区分“没有告警”和“查询还没有结束”。

## 选择由谁安排下一步

[根节点分派](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/runners.py#L1223-L1240)区分 `LlmAgent` 的两种模式。作为根节点时，未指定模式默认使用 `chat`。任务模式 `task` 则通过 `finish_task` 提交结果，调用方可以从终态事件的 `output` 取值。接入层应按实际模式消费结果，避免把最后一段可见文本直接当成结构化任务输出。

[Workflow](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/workflow/_workflow.py#L168-L199) 根据 `edges` 构建图，调度就绪节点，再收集终端输出。`max_concurrency` 限制沿图边触发的并行节点，不约束父节点内部通过 `ctx.run_node()` 直接等待的动态调用。若模型和工具共享同一服务配额，仍需在服务调用处统一限流。

旧教程中常见的 [SequentialAgent](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/agents/sequential_agent.py#L91-L99) 在该版本已标为弃用，源码建议改用 Workflow，同时指出后者还不能直接作为 `LlmAgent` 的子 Agent。迁移前要确认原有编排器位于应用根部，还是嵌在对话 Agent 下面；后者不能只替换类名。

## 一条事件怎样变成可恢复的记录

```mermaid
sequenceDiagram
    participant U as 客户端
    participant R as Runner
    participant S as 会话服务
    participant N as 节点执行器
    U->>R: 会话标识与新消息
    R->>S: 读取会话
    R->>N: 准备调用上下文并启动节点
    N-->>R: partial 增量
    R-->>U: 先展示片段
    N-->>R: 非增量事件与状态变化
    R->>S: 追加事件并处理状态变化
    R-->>U: 返回处理后的事件
    Note over U,S: 同次调用仍可能有其他节点继续返回
```

在普通异步执行路径上，[NodeRunner](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/workflow/_node_runner.py#L500-L505) 给事件补齐来源信息，非增量事件可以携带本轮状态变化。[Runner](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/runners.py#L1602-L1632) 经过插件处理后，将非 `partial` 事件交给会话服务。因此，前端已经展示部分答案，不代表这部分文字在断线后一定可以从会话中恢复。

[Event.is_final_response()](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/events/event.py#L318-L341) 也不能当成整个业务任务的成功标记。一次调用可能有多个参与者各自产生最终响应，带错误码的某些事件也会返回真。展示回答时要区分作者和调用标识，验收时间线时要另查所需信息源是否全部返回、是否有错误。

## 状态键的作用范围

[State](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/sessions/state.py#L96-L98) 用键前缀标记作用范围。以下按内置会话服务的处理方式说明。自定义后端需要验证能否保持相同的读写语义。

| 键 | 供谁读取 | 适合保存什么 |
|---|---|---|
| `incident_id` | 当前会话 | 正在排查的故障编号 |
| `user:timezone` | 同一应用内该用户的多个会话 | 展示时间线的默认时区 |
| `app:catalog_version` | 同一应用下的会话 | 共享服务目录版本 |
| `temp:raw_alerts` | 本次调用中后续处理步骤 | 仅供本次汇总的中间告警 |

[会话服务基类](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/sessions/base_session_service.py#L165-L179) 先把临时值应用到当前内存会话，再从准备保存的状态增量中移除它。因此，后续 Agent 现在读得到的东西，恢复后不一定存在。若原始告警对审计必不可少，要把它作为独立产物保存并记录版本。即使不使用 `temp:`，[内存会话服务](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/sessions/in_memory_session_service.py#L346-L378)也不能跨进程保留数据。

**面试追问：长时间查询结束后，只带原会话号重发消息可以恢复吗？** 会话号只能定位历史。需要把迟到的结果与待完成的调用关联，保留函数调用标识及相应的 `invocation_id`。[节点执行入口](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/workflow/_node_runner_utils.py#L76-L106)会核对函数响应和已有调用之间的关系。对于依赖应用级恢复配置的路径，[ResumabilityConfig](https://github.com/google/adk-python/blob/a30fa28f47da2c77b2a8b4719f1978ed77ddd565/src/google/adk/apps/_configs.py#L25-L39) 默认关闭，打开后也只提供尽力恢复。重启测试要分别覆盖状态是否还在、结果能否接回原任务、重复执行有没有影响。

[开发框架对比](README.md) · [事件协议](../../domains/services/event-protocol/README.md) · [重连与重复事件练习](../../domains/services/event-protocol/questions.md#harness-events-001-重连后多了一个按钮能断定上游执行了两次吗)

> 资料核对：2026-12-19。Python 包 `google-adk` [v2.17.1](https://github.com/google/adk-python/releases/tag/v2.17.1)，对应提交 `a30fa28f47da`。
