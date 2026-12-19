# Super Agent：让编程助手跟进一个仓库里的协作任务

[项目索引](../README.md) · [团队助手系统设计](../../design/09-team-assistant/README.md)

DeepSeek 公开的 [dsh-superagent-prototype](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/README.md) 是面向单个 GitHub 仓库的研究原型，可选接入飞书。它接收 Issue、评审评论、CI 结果等事件，判断哪些值得启动工作，给获准任务分配执行会话和目录，再把结果交回原讨论。公开代码与团队内部版本和设计文章并不完全相同，下面只讨论这份原型已经实现的行为。

把一个会写代码的 Agent 放进多人协作环境，最先要解决的是任务归属。一个 PR 上可能有十几条评论，有人补充背景，有人提出新需求，也可能只是自动化检查更新状态。每条评论都创建会话会造成重复工作；把所有评论都当作追加指令，又会让任何参与讨论的人都能扩大任务范围。

![Super Agent 分开处理新请求准入、原工单订阅、独立执行和人工交付](assets/super-agent.svg)

## 应用和执行框架之间的分工

它以 bundle 形式接入 [DeepSeek Harness](../harness/deepseek-harness.md)。[插件入口](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/src/index.ts)声明对会话、工具、模型、工作区等服务的依赖，创建 `Runtime`，并注册退出清理。沿着 [Runtime 的装配代码](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/src/app/runtime.ts)可以看到三类状态：

| 状态 | 主要组件 | 回答的问题 |
| --- | --- | --- |
| 事件与路由 | `SourceRegistry`、`MasterAssessor`、`Engine` | 哪个来源送来什么消息，应该接单、忽略、停止还是交回原工单？ |
| 工单与待办 | SQLite `Store`、`Effects`、`Outbox` | 接单依据是什么，哪些输入、派工或回复还没有送达？ |
| 实际执行 | `DshExecutor`、DSH 会话、工单目录 | 执行器已经读过哪些消息，改过哪些文件，创建过哪些外部产物？ |

主会话负责分流，执行会话负责推进某项工作。工单 `Ticket` 保存业务身份，派工 `Assignment` 只表示本次由哪个执行器处理。出错重试可以更换派工，继续使用原有会话、目录、分支和 PR。只按会话是否空闲来判断任务是否完成，会把等待评审和无人处理混为一谈。

## 事件如何变成一张工单

[领域模型](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/docs/001-domain.md)把来源的一次不可变事件称为 `Trigger`，把按时间归集事件的讨论称为 `Thread`。同一条事件可以关联多个线程；关联补充背景，实际投递由订阅关系决定。一个线程可以有多张工单，同一时刻最多运行一次评估；重复接受同一个触发事件只生成一张工单。

```mermaid
sequenceDiagram
    participant G as GitHub 来源
    participant E as 工单引擎
    participant M as 主会话
    participant W as 执行会话
    G->>E: 新 Issue 的请求
    E->>E: 识别线程、检查策略和发送者
    E->>M: 投递符合准入条件的候选
    M-->>E: 接受并确定范围
    E->>E: 保存授权、工单、订阅和待派工记录
    E->>W: 准备目录并启动执行
    W-->>E: 报告已创建的 PR
    G->>E: PR 上出现评审意见
    E->>W: 按订阅投递后续消息
    alt 在授权范围内
        W-->>E: 更新原 PR 并报告进度
    else 超出范围
        W-->>E: 交回请求
        E->>M: 无其他工单认领后重新评估
    end
```

这里的 `Eval` 是对一批事件做接单决策，和离线模型评测含义不同。[引擎源码](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/src/core/engine.ts)将接收、评估、派工、工单和回复分别交给不同组件处理。`receive()` 在存储事务内接收触发事件；执行器的 `report()` 也通过事务更新工单。这让「应当做什么」可以先保存下来，再异步执行真正的派工和投递。

### 主动接单与人工请求的权限不同

[授权规则](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/docs/002-authorization.md)先用确定性的准入规则检查来源、接收范围、身份和是否明确点名。只有满足条件的请求才具有明确授权强度。推断出的候选即使非常像一项待办，也不能跳过规则研判直接接单。

| 模式 | 对推断出的需求如何处理 | 已通过准入的明确请求 |
| --- | --- | --- |
| `off` | 不进入主动候选队列 | 仍可处理 |
| `observe`（默认） | 研判并记录本来会接的工作，实际不接单 | 仍可处理 |
| `auto` | 研判符合已启用规则时可以主动接单 | 仍可处理 |

因此，`observe` 适合评估主动规则的误报率，却不能保证所有请求都只记录、不执行。若要进行完全只读的接入验证，还需要收紧明确请求的来源和执行账号权限。

接单产生的 `Mandate` 固定授权范围、强度、策略版本及依据。某条评论可以作为排错线索送入执行器，却不因此赋予新的写操作权限。比如原任务仅要求修正文档，评论建议顺手修改发布配置；执行器应交回超出范围的部分，重新判断是否另行接单。仅为补充背景而订阅的线程，也不会因此拥有唤醒已结束工单的资格。

策略更新时，使用旧版本、仍在评估中的候选会重新排队。受影响的运行中工单收到变更通知，已有授权不会立刻全部撤销。已结束的工单若被后续人工消息唤醒，需要按当前策略重新检查授权。人工停止会撤回授权，之后若再做同一件事，必须重新接单。

## 为什么模型停了，工单仍在工作

[执行协议](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/docs/003-execution.md)将并发名额分给实际占用执行能力的任务。准备目录时就开始占用名额；一轮模型调用结束后，如果还有后台命令或子 Agent，工单仍可保留名额，等结果回来唤醒执行器。普通名额满时，人工消息或状态请求可以使用一个额外名额，CI 等自动输入仍需等待普通名额。

任务交给人处理时，执行器可以释放名额。此时面板展示什么，取决于[阶段判定逻辑](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/src/core/stage.ts)：

- 输入投递失败时，先显示消息未送达。使用者此时应处理投递问题，不能假定执行器已经看到回复。
- 执行器提出结构化问题时，生成 `Attention`，等待人答复。仅凭自然语言里出现问号，无法可靠判断任务是否被阻塞。
- 报告 `ready` 且仍有相关 PR 待处理时，工单可以等待评审；没有 PR 时，`ready` 可以直接完成工单。若工单自己开了多个 PR，要等相关 PR 都不再开放，并核对是否还有未处理的后续工作。
- 本轮结束、没有待答问题且报告为 `waiting`，表示工单在等新触发事件。继续订阅讨论即可，无需持续请求模型。

这里实际维护了三个不同的时钟：模型的一轮推理、执行器占用名额的时间、工单从接单到交付的时间。优化模型时延未必能缩短评审等待；增加并发名额也不能修复输入投递失败。

## 重启之后，如何避免重复创建 PR

[运行架构](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/docs/007-architecture.md)把需要后续执行的动作存储下来，失败时可以再次投递。但本地事务无法同时提交远端 GitHub 的变更。若 PR 已经创建，执行器在报告前退出，本地可能只有「准备创建 PR」的痕迹。

恢复时，中断的派工会被替换，新派工收到恢复说明，先检查目录、Git 历史和 GitHub 上已有的工作，再决定下一步。未被原会话接收的输入可重新投递；已经存在于会话等待队列的副本需要先处理，避免同一条评论再次进入历史。**触发事件去重、输入投递去重、外部操作核对是三道不同的问题。** 仅靠一张带唯一键的工单表只能解决第一道。

## 接入团队仓库前的取舍

按照[部署文档](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/8c32a9dc5d72c033816c6a8110b37f40cf94fba4/docs/006-deployment.md)，先确定监听的单个仓库、机器人身份和允许请求工作的人员，再配置目录准备方式和工作名额。独立目录可以通过准备命令创建 Git worktree，降低并行改动互相覆盖的概率。建议先让主动规则保持 `observe`，查看哪些候选本来会被接受、哪些重复触发了已有工作，再决定是否开放自动接单。

这个原型的执行会话以操作者的系统身份运行命令，目录和命令包装器只提供工作默认值。接单规则约束谁可以发起任务，工作目录区分文件状态，系统账号和仓库权限限制执行器可以实际修改什么。自动合并条件写在交付提示中，宿主没有专门的合并决策逻辑；若团队要求强制评审，仍应由仓库端执行合并门禁。

**面试追问：同一条评审意见在重启后被再次收到，还可能多开一个 PR 吗？** 先区分事件身份、工单授权和派工实例，再指出外部写入成功而本地尚未记录的时间窗。可结合[任务中断后如何恢复](../../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-007-多-agent-任务跑到一半进程崩溃怎么只重跑失败的子树)、[持久任务](../../domains/services/durable-jobs/README.md)与[工具权限](../../domains/tools/sandbox-permissions/README.md)继续分析。

> 资料核对：2026-12-19。仓库版本：`8c32a9dc5d72`，文中链接指向该提交。
