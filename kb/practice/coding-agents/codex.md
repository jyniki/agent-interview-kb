# Codex：从命令行任务到交互式编程助手

Codex 能在代码库里找出相关文件、修改实现、调用终端并检查结果。把它嵌入开发工具时，有两个不同的需求：持续集成系统通常只需要启动一次任务并收集报告；编辑器还要展示逐步产生的差异、接收中途指令、请用户批准操作，并在重连后继续同一段会话。前者可直接调用 `codex exec`，后者适合接入 App Server。

## 一次修改如何产生

![Codex 本地集成架构：脚本与交互客户端调用执行循环，模型提出动作，工具在权限约束下执行](assets/codex.svg)

以本地代码库为例，模型收到任务、项目指令、可用工具和已有上下文，可能直接回答，也可能提出一次或多次工具调用。运行时负责检查调用、执行允许的操作，把输出放回后续模型输入。读到一个函数的定义后，模型才能据此决定继续查调用方还是直接修改。一次用户请求可以引发多次模型推理。[Agent 循环说明](https://openai.com/index/unrolling-the-codex-agent-loop/)介绍了这个过程。

[App Server](https://openai.com/index/unlocking-the-codex-harness/)将这种执行过程暴露给客户端。**Thread** 代表可继续的对话；**Turn** 表示在该线程中处理一次输入的过程；**Item** 是其中可单独跟踪的工作，如一条消息、一条命令或一次文件变更。模型请求次数不能从轮次数直接推算，工具成功率也不能从消息条数推算。

## 接入时先确定谁拥有任务生命周期

按 [CLI 安装说明](https://developers.openai.com/codex/cli/)安装并完成认证，在目标仓库里运行 `codex` 即可交互。接入脚本时可以先做一次只读分析：

```sh
codex exec --json "找出本仓库执行单元测试的入口，只列出命令和依据，不修改文件。"
```

[非交互模式](https://developers.openai.com/codex/noninteractive/)将事件逐行写入标准输出。脚本应分开收集标准错误、事件流和进程退出状态。`-o` 可以另存最终答复，便于下游消费；它不会替你核对答复声称生成的文件。

| 观察对象 | `codex exec --json` | [App Server](https://developers.openai.com/codex/app-server/) |
|---|---|---|
| 入口 | 启动命令，消费 JSON Lines | 启动 `codex app-server`，默认经标准输入输出双向通信 |
| 会话标识 | `thread.started` | `thread/start` 的响应；已有会话可用 `thread/resume` |
| 一项工作结束 | `item.completed` | `item/completed`，再看具体条目的状态和输出 |
| 一轮结束 | `turn.completed` 或 `turn.failed` | `turn/completed`，再读 `turn.status` |
| 通信异常 | 保留已读事件，检查退出状态和实际产物 | 重新连接，查询线程及其历史，核对在途工作 |

两种接口连事件名都不同。若同一系统同时使用它们，宜各自解析，再映射为业务状态。开发交互客户端时，可以用实际部署的二进制运行 `codex app-server generate-ts --out ./schemas`，按该版本生成类型定义。

## 一次命令审批的往返

```mermaid
sequenceDiagram
    participant C as 编辑器
    participant S as App Server
    participant T as 执行环境
    C->>S: initialize
    S-->>C: 初始化响应
    C->>S: initialized
    C->>S: thread/start
    S-->>C: 返回线程标识
    C->>S: turn/start
    S-->>C: 返回轮次标识
    S-->>C: item/started
    opt 策略要求确认
        S->>C: item/commandExecution/requestApproval
        C-->>S: 按请求标识回复决定
    end
    opt 允许执行
        S->>T: 运行命令
        T-->>S: 输出与退出状态
    end
    S-->>C: item/completed
    Note over S,T: 本轮可能继续调用工具
    S-->>C: turn/completed
```

图中省略了其他通知。审批是服务端向客户端发起的请求，客户端要按该 RPC 的请求标识回复。线程、轮次和条目标识负责定位界面里对应的命令，不能拿当前选中的标签页代替。用户切换线程后，原来的审批仍属于原调用。

[沙箱与审批策略](https://developers.openai.com/codex/agent-approvals-security/)解决不同的问题：前者限制进程实际能访问的文件和网络，后者规定何时需要征求许可。接入只读审查服务时，应在执行环境约束写权限；一句“不要修改文件”的提示只表达任务意图。连接外部工具时，还要由工具服务校验实际操作权限。

同一条测试命令在沙箱内获准运行，因写入受限而失败，能沿用原批准在沙箱外重试吗？[Codex 0.179.0 发布说明](https://github.com/openai/codex/releases/tag/rust-v0.179.0)（2026-12-17 UTC）明确要求单独审批。[命令重试逻辑](https://github.com/openai/codex/blob/def35dcf1e9d26e96d542cbe87d9db15d088cb6b/codex-rs/core/src/tools/orchestrator.rs#L400-L509)先检查工具和策略是否允许升级；不允许时可以直接返回拒绝。允许申请时，客户端不能只按命令文本复用旧决定，应向审批人说明这次要解除哪些限制。

若组织要求某类命令每次都由人确认，交互式 CLI 可用受管的 `requirements.toml` 前缀规则 `decision = "prompt-user"`。在同版本的 [App Server 实验接口](https://github.com/openai/codex/blob/def35dcf1e9d26e96d542cbe87d9db15d088cb6b/codex-rs/app-server/README.md#app-server-integration-experimental)中，客户端初始化须同时启用 `experimentalApi` 和 `requiredHumanApproval`。发起这类审批时若没有支持它的连接，命令会被拒绝，不能指望稍后重连补批。

## 关闭界面后如何核对进度

查看记录时，先用 `thread/read` 读取线程信息，再用 `thread/turns/list` 和 `thread/items/list` 分页加载历史，无须恢复执行。继续对话用 `thread/resume`，要沿已有历史尝试另一种方案可用 `thread/fork`。分叉保留了对话关系，却不会自动为这两种方案建立两个互不干扰的工作目录。

[重连协议说明](https://github.com/openai/codex/blob/8aedba0c4f5e0f52abb8e49388d9cc8b1f84ec1e/codex-rs/app-server/README.md#rejoining-a-running-thread)指出，恢复运行中线程时，服务端会尝试补发部分未完成条目的开始事件。如果命令在所属轮次结束后仍在运行，客户端可能直接收到输出或完成通知。界面应能按 `(threadId, turnId, itemId)` 补建条目，标明历史缺失；同一条目的终态重复到达时，更新已有记录即可。不能因为缺少开始事件就重发命令。

用户发出 `turn/interrupt` 后，还要核对该轮最终是 `interrupted`、`failed` 还是 `completed`。假如刚才的命令已经改了文件，发出中断请求不会自动撤销这些改动。恢复前先查工作目录和差异，尤其要排除同一线程后来又改过相关文件的情况。

## 面试追问：轮次成功，为什么仍不能自动合并？

一条筛选条件写错的测试命令可能正常退出，却没有执行目标用例。集成方应将测试报告与受测内容版本、命令、命中的用例及结果关联。若测试后模型又修改了文件，原报告只能说明上一个版本。协议负责描述执行过程，合并条件由项目的验收规则决定。

[编程 Agent 的执行与验证](../../domains/applications/coding-agent/README.md) · [事件协议](../../domains/services/event-protocol/README.md) · [对比 Claude Code](README.md)

[对应练习：重连后的事件去重](../../domains/services/event-protocol/questions.md#harness-events-001-重连后多了一个按钮能断定上游执行了两次吗)

> 2026-12-22 核对 Codex 0.179.0 的命令重试与受管人工审批（`def35dcf1e9d`）。原有重连说明依据 `8aedba0c4f5e`，核对于 2026-12-19。
