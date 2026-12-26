# OpenCode：会话中的消息何时交给模型

OpenCode 是开源编程助手。开发者可以在终端里探索代码、修改实现，也可以把它接到编辑器里，保留一个能接收新指令的工作会话。后者有个容易被忽略的需求：助手还在改代码时，用户既可能要纠正当前操作，也可能只是顺手安排下一件事。界面上的两次「发送」需要不同的投递规则。

## 终端命令和会话服务

按 [v2 的安装说明](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/README.md#installation)安装 CLI，配置模型后，在项目目录里启动 `opencode`。只需要一份分析报告时，可以用 `opencode run "列出解析器的调用方与对应测试"`。[非交互入口](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/cli/src/commands/handlers/run.ts#L6-L28)会尝试复用已运行的后台服务，一次性任务本身不会留下新启动的常驻服务。

编辑器可以用 [opencode serve](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/cli/src/commands/handlers/serve.ts) 启动服务，通过 [POST /api/session](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/skill/opencode/api/session/index.md#L20-L34) 创建会话。未指定位置时，新建的根会话使用服务端工作目录。编辑器支持多个仓库时，应显式传入 `location.directory`，核对返回的位置，再把会话 ID 关联到工作区。否则即使界面选中了正确的文件，命令仍可能在另一份检出目录里运行。

![OpenCode 的用户输入先进入收件箱。执行循环按投递方式选择输入，已投递的消息和运行结果可从历史查询。](assets/opencode.svg)

## 后发的指令为什么先执行

客户端通过 [POST /api/session/{sessionID}/prompt](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/skill/opencode/api/session/prompt.md) 提交文本。响应里是收件箱条目。`delivery` 决定消息在什么时候可以被取走，`resume` 决定本次提交是否主动启动执行。设置 `resume: false` 仍会入箱，已经运行的会话也没有因此暂停。

假设助手正在把日期解析器换成新实现，工具还在查找依赖。用户先发 Q1「补充迁移文档」，再发 Q2「生成变更摘要」，都选 `queue`。随后发现旧调用方依赖空字符串的返回值，又发 S「保留空字符串的既有行为」，使用默认的 `steer`。

| 执行来到哪一步 | 此时可投递的消息 | 仍在等待的消息 |
| --- | --- | --- |
| 当前工具返回，准备继续调用模型 | S，模型可以据此调整实现 | Q1、Q2 |
| 当前修改结束，允许开始下一项输入 | Q1 | Q2 |
| 文档任务结束，再次接受下一项输入 | Q2 | 无 |

这条路径假设没有新输入、取消或其他控制操作。[收件箱的 `plan` 函数](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/session/inbox.ts#L545-L564)先选 `steer` 项。普通纠正消息可以成批投递；没有这类输入时，只有允许接收新任务的 `input` 边界能取出队首的一条普通排队消息。把 Q1、Q2 也用默认方式发送，就可能让模型在修改代码的途中同时考虑文档和摘要。

还有一处会改变顺序。若 S 之后紧接着一次 `steer` 模式的上下文压缩，且中间没有切换工作位置，运行时会先压缩旧历史，再投递 S，保留新指令的原文。若两者之间还有一次同模式的位置切换，压缩不能提前跨过这次切换。[调度测试](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/test/session-inbox-plan.test.ts#L30-L88)覆盖了这些顺序。要解释一次模型请求究竟读到了什么，应看实际投递顺序，不能按客户端发送时间拼接上下文。

v2.6.7（2026-12-22）还修复了 `opencode run` 对已排队但未唤醒的 prompt 可能一直等待的问题，并把待发送状态按连接隔离。[官方发布说明](https://github.com/anomalyco/opencode/releases/tag/v2.6.7)因此改变的是非交互入口的等待与恢复体验，不是 `steer` 优先于 `queue` 的投递规则；宿主仍应以收件箱、消息历史和 `idle` 记录确认实际状态。

## Persistent 模式能恢复中断的任务吗

在支持 `Persistent` 的 Responses API 模型上，切换这个选项会改变后续请求里的会话指令。[插件](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/persistent.ts#L57-L85)根据当前会话选用的模型和变体，写入或移除 `openai.persistent-mode`。如果会话没有单独选择模型，它会查看 Agent 的配置。执行中切换时，新指令从下一步生效，已经发出的模型请求不受影响。

根会话还会用[合成消息](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/persistent.ts#L87-L148)记录时间预算和提醒。压缩后的上下文里找不到提醒时，插件可以回查历史。这解释了为什么后续推理能够沿用先前的工作要求，却不能证明中断时的工具已经成功，也不能证明后台进程仍在运行。恢复客户端时依然要按输入 ID 和工具记录核对进度。

## 断线后怎样找回同一条消息

提交前由客户端为这条输入生成并保存 `id`。如果连接在返回回执前断开，用原 ID 在原会话重试同一条输入。[`reconcile`](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/session/inbox.ts#L177-L206)先查收件箱，再查已经投递的消息。会话和类型相同就复用原条目，即使重试时把「保留」改成了「删除」，也不会借此替换原文。真正的新指令需要新 ID。跨会话或换类型复用该 ID 会产生冲突。

客户端随后可以用三类记录恢复显示：

- [收件箱](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/skill/opencode/api/session/inbox.md)列出尚未投递的条目。用户可以改投递方式或撤回待处理项。删除一个已经不在箱里的 ID 也可能正常返回，不能据此宣布撤回成功。
- [消息历史](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/skill/opencode/api/session/message.md)包含已投递的用户消息、助手回复和 `idle` 记录。先定位目标输入，再核对后续记录。若同一会话连续处理了多项工作，最新的一条 `idle` 可能属于后来的任务。
- [待审批请求](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/skill/opencode/api/session/permission.md)说明哪些操作仍在等用户决定。按会话和请求 ID 恢复原有控件，避免把事件重放显示成第二次审批。

两次读取之间消息可能刚好从收件箱移入历史。先查收件箱再读历史时，同一条消息可能出现两次，按 ID 合并即可。反过来先查历史再查收件箱，消息可能在两份结果里都缺失；此时应重新核对历史，尤其不要换个新 ID 直接重发。

## 面试追问：如何证明这次修改只执行了一遍？

输入去重只能证明同一条请求没有重复入箱。一次请求仍可发起多次工具调用。即便[实验性的等待接口](https://github.com/anomalyco/opencode/blob/e78283a2217c8c7501c5b45a4687ab1781f8e8c2/packages/core/src/plugin/skill/opencode/api/session/wait.md)已经返回，也只说明当前服务进程里该会话已停止运行。要判断是否改了两遍，先区分重复显示、重复投递和重复调用，再核对工具记录、实际差异以及对应版本的测试结果。对发布包等外部操作，还应按发布系统的业务标识查询结果。

[事件协议](../../domains/services/event-protocol/README.md) · [上下文压缩](../../domains/context/context-compaction/README.md) · [编程 Agent 对比](README.md)

[对应练习：重连后多出一个按钮，能否证明重复执行？](../../domains/services/event-protocol/questions.md#harness-events-001-重连后多了一个按钮能断定上游执行了两次吗)

> 资料核对：2026-12-26。本文讨论 OpenCode v2.6.7 的会话 API，源码与接口说明均固定到 `e78283a2217c`；发布变化以 2026-12-22 的官方发布说明为边界。
