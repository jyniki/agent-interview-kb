# DeepSeek Harness：把编程助手装配成可替换的运行时

[Harness 对比](README.md) · [项目索引](../README.md)

DeepSeek Harness（`dsh`）提供编程助手，也提供构建这类助手的运行时。它把模型适配、系统提示、工具、执行循环、会话日志和界面分成 Cordis 插件。接入团队的测试系统时，可以单独实现一个测试工具；若要把助手改造成常驻的仓库协作者，还可以在同一个宿主中增加事件来源、调度和管理界面。[Super Agent 原型](../team-agents/super-agent.md)展示了后一种做法。

![DeepSeek Harness 的配置层装配 Cordis 插件，执行循环连接模型和工具，会话日志支持多种投影](assets/deepseek-harness.svg)

## 从一条启动命令看插件如何组合

[官方架构文档](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/docs/architecture.md)把装配分成三层。`profile` 是命名的启动组合，决定加载哪些 `bundle`；`bundle` 把一组配置条目和对应代码一起分发；后续补丁按顺序调整配置。最终启动的是合成结果描述的插件树。插件通过共享上下文 `ctx` 暴露服务、监听事件、注册可随插件卸载而清理的资源。

安装与目标版本匹配的 CLI 后，可以先检查 Web 组合，再启动应用：

```sh
dsh --profile web --dump-config
dsh web
```

排查两次运行结果不同的原因时，应比对实际加载的模型适配器、工具、策略和存储后端。同一个 profile 名称可能对应不同补丁；同一批插件按不同顺序装配，也可能得到不同结果。为了复现问题，可以记录运行时版本、合成配置的摘要、模型路由、输入和工作区版本，配置中的敏感值留在部署环境内。

[Python SDK](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/docs/user/guide/python-sdk.md)默认也通过启动器运行 `sdk` 组合。接入方可以选择 profile 和补丁，复用同一套插件装配逻辑。若只为自己的产品增加测试命令，优先注册工具；要改变每一步允许装入哪些消息，再考虑循环拦截点。改动所在层次决定了哪些调用方会受到影响。

## Agent 如何获得一份会话

[注册表和循环工厂](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/packages/core/agent-loop/src/index.ts)将创建、恢复和释放放在同一条生命周期上。调用 `ctx.agents.create()` 时，工厂为 Agent 建立作用域和 Session，完成会话注册与初始化，在公开 Agent 之前执行 `setup`。这使得第一轮构造提示时就能看到该 Agent 专用的工具和配置。创建者得到带释放能力的句柄；临时取得 Agent 引用的其他插件不应决定其寿命。

`ctx.agents.resume()` 则先从已挂载的持久化后端恢复会话。能在内存里创建 Agent，不代表当前配置支持跨进程恢复。部署前需要核对运行组合是否提供存储，以及用哪个会话标识重新打开记录。

## Turn、Step 和模型请求尝试

[`ReactLoopAgent.turn()` 与 `step()`](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/packages/core/agent-loop/src/agent.ts) 的嵌套关系决定了监控指标该怎么读。一次 turn 可以包含零个或多个 step；一个 step 围绕一次逻辑模型请求展开，遇到可重试的失败，可以在同一步内发出多次实际请求。下面省略请求头和实时流片段，只保留主要日志事件。

```mermaid
flowchart TD
    T[turn/start] --> P{agent/pre-step}
    P -->|拒绝或首批输入被清空| E[turn/end]
    P -->|进入| S[step/start]
    S --> M[模型请求]
    M -->|失败结束帧| A[assistant/attempt]
    A -->|允许重试| M
    A -->|不再重试| X[step/end 后按错误结束 turn]
    M -->|采用回复| B[assistant/message]
    B -->|含可执行调用| C[tool/call 与 tool/result]
    B -->|普通答复| D[step/end]
    C --> D
    D -->|需要继续| P
    D -->|本轮完成| E
```

`turn/start` 先于首个 `agent/pre-step`。拦截器拒绝进入时，该轮以 `blocked` 结束；若首批输入被改写为空，也可能直接以 `completed` 结束。两条路径都没有发起模型请求。反过来，第一次请求以错误帧结束，`agent/request-error` 选择重试，第二次得到普通答复，统计结果就是 **1 个 turn、1 个 step、2 次请求尝试、1 条采用的助手消息**。若用 step 数估算模型调用成本，这两次请求只会算一次。

### 模型看到的工具与实际执行的工具

[工具注册表](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/packages/core/tools/src/index.ts)中的 `ToolDefinition` 包含执行函数、输出约定和调度信息。发送给模型时，只按允许列表生成 `ToolSchema`。真正的工具实现留在宿主侧。每步开始前，运行时还会捕获这一步可用的绑定 `ToolStep`。

这项设计处理了插件热更新引入的竞态：模型发出请求时看到的是旧版工具，生成参数期间，插件刚好卸载并以同名注册了新版。按照[工具执行协议](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/docs/subsystems/tools.md)，本步不能直接调用新实现。失效或被替换的绑定返回 `UNKNOWN_TOOL`，下一步才有机会看到新的工具声明。单靠字符串名称查找会把按旧协议生成的参数交给新实现。

对于仍有效的调用，`tools/pre-execute` 可以允许、拒绝、取消或要求确认。若要求确认却没有审批能力，调用会被拒绝；即使审批通过，最终的 guard 仍可否决。工具返回的规范 JSON 值要按输出约定校验，再渲染成模型可读的内容。若工具操作的是外部资源，资源端仍需按实际身份检查权限。

## 同一份日志，三种读取方式

[Session 日志](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/docs/subsystems/session.md)为事件分配连续序号。界面、成本分析和下一次模型调用对这份记录的需求不同。

| 消费者 | 读取什么 | 容易出现的错误 |
| --- | --- | --- |
| 实时界面 | `agent/assistant-stream` 展示进行中的文本，再按落入会话的记录确认结果 | 把失败尝试显示过的半句也拼进最终回答 |
| 用量分析 | 读取 `assistant/attempt` 和 `assistant/message` 中可用的用量记录 | 只统计被采用的回复，或把同一次请求的汇总与明细重复相加 |
| 下一次模型请求 | `deriveMessages()` 从日志提取可见消息，跳过结构事件和未采用的尝试 | 把整份日志当聊天记录，使失败片段也变成历史事实 |

还要区分模型请求失败与用户中断。取消时如果已有可保留的内容，循环可以写入带 `interrupted` 标记的 `assistant/message`。因此，统计成功答复还要检查消息和轮次的结束原因。

### 崩溃恢复能保证到哪里

设最后一条完整记录是 `tool/call`，工具已经把构建任务交给外部系统，进程却没来得及追加 `tool/result`。按[持久化协议](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/docs/subsystems/persistence.md)，存储层保留物理上有效的连续记录；恢复逻辑为未配对的调用补错误结果，补齐未关闭的 `step/end`，并用 `interrupted` 结束未闭合的 turn。这样下一次读取可以得到结构完整的历史。

这份错误结果只说明本地缺少确认。若直接重放工具，可能再次创建构建任务。可行的接入方式是让外部系统接受稳定的操作标识，恢复后先查原任务，确认没有受理才重新提交。会话序号用于定位本地记录，外部幂等键用于识别同一项业务操作，两者用途不同。

**面试追问：重试一次后，为什么历史里只有一条答复，账单却可能包含两次用量？** 沿着请求尝试、日志提交、消息投影三步回答，再说明无法从日志推断的外部副作用。延伸阅读：[运行循环题库](../../domains/runtime/loop-and-harness/questions.md) · [工具编排](../../domains/tools/tool-orchestration/README.md) · [持久任务](../../domains/services/durable-jobs/README.md)。

[对应练习：事件日志、检查点与恢复](../../domains/context/context-compaction/questions.md#harness-ctx-003-event-logcheckpointresume-是什么关系)

> 资料核对：2026-12-19。源码依据：`9e7a0955611d`，文中链接指向该提交。
