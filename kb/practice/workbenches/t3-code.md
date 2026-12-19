# T3 Code：多个客户端怎样共同控制一项编程任务

[T3 Code](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/README.md) 把多种编程 Agent 接入同一个工作台。开发者可以在桌面启动任务，用手机批准下一步操作，再从浏览器查看差异。三台设备都能显示同一条线程，因为它们连接到了持有这项工作的执行环境。切换界面时，仓库和 Agent 进程仍留在原来的机器上。

## 客户端、执行环境与 Provider

![T3 Code 客户端通过认证 RPC 连接执行环境，服务端持有状态、执行进程和 Git 工作目录](assets/t3-code.svg)

[架构说明](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/internals/01_architecture.md)把责任分成三部分：

- 桌面、Web 和移动端共享连接管理与状态更新逻辑。客户端按环境维护连接，展示自己订阅的数据。桌面应用即使随包带了服务端，界面仍通过同一类接口访问它。
- 服务端持有项目文件、Git、终端、持久化状态和 Agent 进程。线程可以在独立的 worktree 中工作。文件差异属于服务端对应的目录，不取决于打开网页的机器。
- Provider 适配器把不同编程 Agent 的会话、工具事件和控制操作接入编排层。同一类 Agent 可以配置多个实例；账户、凭据和会话要按实例区分。

[适配器约定](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/internals/03_providers.md)要求如实声明分叉、回退、中途补充指令等能力。应用自己的线程标识和底层 Agent 的会话标识分别维护。若只凭后端返回的轮次号关联消息，不同实例上相同的编号可能发生碰撞，子任务的完成消息也可能被误归到父任务。

## 从提交消息到真正执行

```mermaid
sequenceDiagram
    participant U as 客户端
    participant O as 编排器
    participant D as 持久化层
    participant W as 后台执行器
    participant P as Provider
    U->>O: 在指定线程提交命令
    O->>D: 写入事件、投影、命令回执和待执行项
    D-->>O: 事务已提交
    O-->>U: 命令已接受
    W->>D: 领取待执行项
    W->>P: 发起一次实际运行
    P-->>W: 返回运行结果
    W->>O: 将结果作为新命令送回
    O->>D: 更新运行状态并安排检查点
    D-->>U: 服务端通过订阅推送可见状态
```

图中把一次运行中的多条通知合并展示。读源码时，按三个模块追踪同一条命令：

1. [Orchestrator](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/apps/server/src/orchestration-v2/Orchestrator.ts) 串行处理命令，在决策时根据现有状态确定要记录的变化，避免把外部调用塞进状态决策。
2. [EventSink](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/apps/server/src/orchestration-v2/EventSink.ts) 在同一数据库事务内提交事件、投影、命令回执和待执行项。投影是为查询保存的当前状态，例如线程下有哪些运行、各处于什么阶段。待执行项构成事务发件箱（outbox），避免出现已经应答客户端、却没有记下后续工作的情况。
3. [EffectWorker](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/apps/server/src/orchestration-v2/EffectWorker.ts) 在提交后执行外部动作，再把结果交回编排器。不同类别的工作使用独立执行队列，避免慢调用占满所有执行资源；同一线程的相关动作仍有顺序要求。

因此，**收到命令回执只能确认服务端记录了意图**。此后 Provider 可能尚未启动，也可能启动后失败。事务不能把外部程序的文件写入一起回滚。恢复时，绑定到已丢失 Provider 进程的待执行项会被作废，不能把所有未完成项无条件再跑一遍。

## 两类恢复问题

**手机离线后回来。** [连接管理](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/internals/09_connection-runtime.md)由每个环境的统一组件负责。断线期间缓存可以继续显示，客户端要先应用更新，再一起保存状态和重放游标。若只写入游标就崩溃，重连时会从尚未真正应用的位置之后开始。持久订阅可以随连接恢复，写请求不会由连接层自动重发。服务端只保留有限的事件重放窗口，不能假设随时可从第一条事件重建所有状态。

**任务结束后想撤销修改。** Provider 一轮结束时，运行可已显示 `completed`，而捕获本轮工作区的后台动作还没完成。此时回退等依赖检查点的操作仍要等待。T3 Code 用隐藏的 Git 引用保存快照，避免往用户分支上增加普通提交。如果 Provider 无法同步回退对话，系统应在改动文件前拒绝回退，否则模型可能依据已不存在的代码继续修改。

## 部署和授权要对准执行主机

按[安装指南](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/user/install.md)，在持有仓库的机器安装桌面端或运行服务端，并在这台机器上配置至少一个可用的 Agent。先本地创建线程验证工作目录，再按[远程访问说明](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/user/remote-access.md)连接其他设备。

[环境授权](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/internals/04_environment-auth.md)决定客户端会话可以调用哪些服务端方法；[线程权限模式](https://github.com/pingdotgg/t3code/blob/16abd434201734a02311740b461ddfc8060757ae/docs/user/permission-modes.md)决定 Agent 执行具体命令或编辑时是否需要批准。能查看线程并不自动意味着能操作终端。反过来，允许终端操作的设备已经能在执行账户下运行命令，不能仅靠聊天里的审批设置限制它。

**面试追问：用户在手机上提交指令后断网，应否自动补发？** 先查原环境、线程与命令回执。已接受但尚未执行时继续订阅进度；找不到回执时，还要看该操作是否支持安全重试以及外部状态是否已变化。把所有写请求都交给网络层重试，会把一次连接故障变成重复执行。

[事件协议](../../domains/services/event-protocol/README.md) · [工具编排](../../domains/tools/tool-orchestration/README.md) · [对比 Orca](README.md)

[对应练习：变更审查和回滚](../../domains/applications/coding-agent/questions.md#harness-code-004-ai-生成的代码怎么验证审查和回滚)

> 资料核对：2026-12-19。仓库版本：`16abd4342017`，文中链接指向该提交。
