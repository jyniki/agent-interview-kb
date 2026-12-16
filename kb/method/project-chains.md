# 项目追问链

> 面试方法 · 阅读材料 · 约 40 分钟，另加对着自己项目答一遍的时间 · 返回 [索引](README.md)

## 1 按事实表练习项目追问

以“为什么引入检索”为例，先说明任务需要哪些外部证据，再给出未引入检索时的失败样本和可比较的基线。若追问“更长的上下文是否也能解决”，要区分实际做过的实验和仍需验证的假设。

以下六组追问分别考查项目机制与取舍。常规链从方案出发，反方链要求解释放弃其他方案的依据。

用法：

1. 先按 [05 第 3.1 节](05-resume-and-projects.md#31-字段) 的字段填好自己项目的事实表（[02 第 2 节](02-project-pitch.md#2-示例项目) 是一份填好的虚构示例，字段名以 05 为准）。
2. 挑和项目相关的组。每条链的 `needs` 写了它依赖事实表的哪些字段，这些字段空着，这条链就先不练，先回去补事实。
3. 从第 1 层开始，把每一层的问题套到自己项目上，出声答。答完对照“过关”和“卡点”。卡在哪一层，就记下这一层，去“对应”链接的题或小节补。
4. 一条链答到最后一层还能接住，再换下一条。

学习教练的 `project drill` 命令会从这里按组抽链，`project record` 记下答到第几层和四个维度的分数。

## 2 格式

每条链一个二级标题，链号格式是 `chain-<组>-<两位序号>`。常规链从 01 起编号，反方链固定用 90。

| 行 | 含义 |
|---|---|
| `group` | 组：exec（执行链路）、route（路由与拆分）、context（上下文与记忆）、fault（容错与终止）、rag（RAG 细节）、serve（服务化与成本） |
| `kind` | `normal` 是常规链，`counter` 是反方链 |
| `needs` | 事实表里必须有内容的字段 |
| `dims` | 这条链主要考的打分维度：口径（数字说得出分子分母和来源）、取舍（说得出比过什么方案、为什么选这个）、贡献（分得清自己和别人的部分）、复盘（说得出出过什么问题、怎么查、怎么改），每项 0 到 2 分 |

每层四个子项：

- 看什么：面试官问这一层想确认的东西；
- 过关：接住这一层至少要说出的内容；
- 卡点：这一层最常见的接不住的样子；
- 对应：知识库里讲这个机制的题或小节。确实没有可链的写“无”，链末尾用“缺口”说明。

每条链从一项实际决策展开，逐步追问依据、替代方案和个人职责。若项目没有实施过某个方案，说明当时没有比较的原因，再给出能检验判断的对照设计。假设结果与实测数据分开记录。

## 3 一条链怎么走：虚构示例

以下为虚构示例，沿用 02 里的 IT 工单助手，走 [chain-route-01](#chain-route-01-请求进来之后怎么决定走哪条处理路径) 的前 4 层。

| 层 | 面试官 | 弱回答 | 强回答 |
|---|---|---|---|
| 1 | 请求进来之后，怎么决定走哪条路？ | “用大模型做意图识别，然后分发。” | “先一次小模型分类：密码重置这类能枚举步骤的走固定流程，描述不清的进 Agent。分不清的默认进 Agent。” |
| 2 | 分错了会怎样，你们怎么知道分错了？ | “分得挺准的，基本不会错。” | “分错分两种。复杂请求被塞进固定流程，员工会重开工单，这个从七天重开率里能看到；简单请求进了 Agent 只是多花钱。我们每周抽一批路由结果人工看。” |
| 3 | 为什么分不清时默认进 Agent，不默认走固定流程？ | “因为 Agent 更智能。” | “同一批历史请求上，我们能回放并比较两条路径的工具调用和处理耗时。重开率要等用户真实使用后才能观察，单靠离线回放判断不了。” |
| 4 | 分类器阈值怎么定，调松了会怎样？ | “阈值是组长定的，我不太清楚。” | “组长决定阈值，我负责评测。降低进入固定流程的最低置信度后，更多请求会留在这一路。我会单独统计新增放行的请求里有多少分错，尤其检查写操作。” |

弱回答在第 2 层就没有证据，第 3 层没有比较过的方案，第 4 层把“不是我定的”说成了“不知道”。强回答第 4 层同样不是自己定的，但先划了贡献边界，再讲自己确定知道的机制。

## 4 总表

| 链号 | 组 | 类型 | 起点 | 层数 |
|---|---|---|---|---|
| [chain-exec-01](#chain-exec-01-一个请求从进来到返回经过哪几步) | exec（执行链路） | 常规 | 一个请求从进来到返回经过哪几步 | 4 |
| [chain-exec-02](#chain-exec-02-agent-循环是自己写的还是用框架) | exec（执行链路） | 常规 | Agent 循环是自己写的还是用框架 | 4 |
| [chain-exec-90](#chain-exec-90-这件事为什么不直接调一次大模型) | exec（执行链路） | 反方 | 这件事为什么不直接调一次大模型 | 4 |
| [chain-route-01](#chain-route-01-请求进来之后怎么决定走哪条处理路径) | route（路由与拆分） | 常规 | 请求进来之后怎么决定走哪条处理路径 | 4 |
| [chain-route-02](#chain-route-02-为什么拆成这几个模块或这几个-agent) | route（路由与拆分） | 常规 | 为什么拆成这几个模块或这几个 Agent | 4 |
| [chain-route-90](#chain-route-90-拆这么多是过度设计一个-agent-就够了) | route（路由与拆分） | 反方 | 拆这么多是过度设计，一个 Agent 就够了 | 3 |
| [chain-context-01](#chain-context-01-每次调模型时送进去的是什么) | context（上下文与记忆） | 常规 | 每次调模型时送进去的是什么 | 4 |
| [chain-context-02](#chain-context-02-跨会话记住了什么记错了怎么办) | context（上下文与记忆） | 常规 | 跨会话记住了什么，记错了怎么办 | 4 |
| [chain-context-90](#chain-context-90-窗口都一百万了还做什么压缩和记忆) | context（上下文与记忆） | 反方 | 窗口都一百万了，还做什么压缩和记忆 | 3 |
| [chain-fault-01](#chain-fault-01-agent-什么时候停) | fault（容错与终止） | 常规 | Agent 什么时候停 | 4 |
| [chain-fault-02](#chain-fault-02-线上出过最严重的一次问题) | fault（容错与终止） | 常规 | 线上出过最严重的一次问题 | 4 |
| [chain-fault-90](#chain-fault-90-加个重试就行了搞这么复杂干什么) | fault（容错与终止） | 反方 | 加个重试就行了，搞这么复杂干什么 | 3 |
| [chain-rag-01](#chain-rag-01-检索效果不好时先查哪一环) | rag（RAG 细节） | 常规 | 检索效果不好时先查哪一环 | 4 |
| [chain-rag-02](#chain-rag-02-文档里有表格附件和多级标题怎么办) | rag（RAG 细节） | 常规 | 文档里有表格、附件和多级标题怎么办 | 4 |
| [chain-rag-90](#chain-rag-90-这个场景根本不需要-rag) | rag（RAG 细节） | 反方 | 这个场景根本不需要 RAG | 4 |
| [chain-serve-01](#chain-serve-01-同一会话的两个请求同时到达会怎样) | serve（服务化与成本） | 常规 | 同一会话的两个请求同时到达会怎样 | 4 |
| [chain-serve-02](#chain-serve-02-一次任务花多少钱) | serve（服务化与成本） | 常规 | 一次任务花多少钱 | 4 |
| [chain-serve-90](#chain-serve-90-你们这点量做网关和限流是过度设计) | serve（服务化与成本） | 反方 | 你们这点量，做网关和限流是过度设计 | 3 |

## 5 exec：执行链路

## chain-exec-01 一个请求从进来到返回经过哪几步
- group: exec
- kind: normal
- needs: [架构, 工具与数据]
- dims: [口径, 取舍, 贡献]

1. 用户发一句话进来，到他看到回复，中间经过哪几步？
   - 看什么：能不能画出自己系统的请求路径，而不是复述框架文档
   - 过关：按顺序说出入口、上下文装配、模型调用、工具执行、结果写回、输出这几步，说出一轮里模型大概调几次
   - 卡点：只报技术栈，“用的 FastAPI 加 LangChain”，说不出步骤
   - 对应：[harness-loop-011](../domains/runtime/loop-and-harness/questions.md#harness-loop-011-最小的-agent-loop-只有调模型执行工具写回结果三步上线前至少要补哪几样)、[core-tool-001](../domains/tools/tool-use-mcp/questions.md#core-tool-001-一次-function-calling-是怎么走完的)
2. 哪一步最慢，慢多少，这个数怎么来的？
   - 看什么：有没有真的量过，延迟数字有没有口径
   - 过关：选一条请求记录，标出关键路径和主要等待。报告一批请求的分位数时说明起止点和样本范围，各步骤的 P95 不能直接相加。
   - 卡点：“主要是模型慢”，没有分位数，也说不出从哪看的
   - 对应：[harness-trace-007](../domains/services/tracing-replay/questions.md#harness-trace-007-怎样从一棵-span-树算出模型工具和-harness-各占多少时间)、[core-design-009](../domains/applications/system-design/questions.md#core-design-009-关键路径四步各约-1-秒各步-p99-约-2-秒整体-p99-是-8-秒吗)
3. 工具调用是串行还是并行，为什么这样定？
   - 看什么：有没有比较过执行方式，知不知道并行的代价
   - 过关：说出哪些工具能并行、哪些有依赖必须串行，并行后结果按什么顺序写回，改并行前后延迟差多少
   - 卡点：“模型一次只调一个”，不知道一轮能发多个调用
   - 对应：[harness-tool-003](../domains/tools/tool-orchestration/questions.md#harness-tool-003-模型一轮发了五个工具调用执行器怎么跑)、[core-tool-008](../domains/tools/tool-use-mcp/questions.md#core-tool-008-function-calling-一轮并行调用时tool_result-应该怎么回传)
4. 一次工具调用从模型发出到结果写回，执行器中间做了哪些事？
   - 看什么：执行层的机制，是不是自己写过
   - 过关：说出参数校验、权限检查、超时、结果归一化和截断、错误也作为工具结果写回，说清哪部分是自己做的
   - 卡点：以为模型直接调到了接口，说不出中间层
   - 对应：[harness-tool-011](../domains/tools/tool-orchestration/questions.md#harness-tool-011-一次工具调用从模型发出到结果写回中间要过哪几关)、[harness-tool-005](../domains/tools/tool-orchestration/questions.md#harness-tool-005-工具返回的结果五花八门怎么做归一化和校验)

## chain-exec-02 Agent 循环是自己写的还是用框架
- group: exec
- kind: normal
- needs: [架构, 为什么这样选, 我的部分]
- dims: [取舍, 贡献]

1. 你们的 Agent 循环是自己写的，还是用了现成框架？
   - 看什么：知不知道自己系统的循环在哪一层
   - 过关：说出用的是什么，循环的主体是“调模型、执行工具、写回”哪几行在谁手里
   - 卡点：分不清框架做了什么、自己写了什么
   - 对应：[harness-loop-001](../domains/runtime/loop-and-harness/questions.md#harness-loop-001-agent-loop-和-harness-的边界在哪)
2. 当时为什么这样选，比过另一种吗？
   - 看什么：选型有没有理由，是不是跟风
   - 过关：说出比较时看的几条，比如状态持久化、人工审批暂停、调试和 Trace、团队维护成本，以及最后哪条起了决定作用
   - 卡点：“大家都在用”或“自己写更灵活”，没有具体约束
   - 对应：[core-agent-010](../domains/runtime/agent-architecture/questions.md#core-agent-010-自研-agent-循环还是用-langgraph-这类框架怎么取舍)
3. 这个选择后来有没有让你们吃过亏？
   - 看什么：选型的代价有没有在项目里真的遇到过
   - 过关：说出一次具体的麻烦，比如框架升级改了行为、自研循环缺了某个能力后来补，以及怎么处理的
   - 卡点：“没遇到问题”，或者只说优点
   - 对应：[harness-loop-006](../domains/runtime/loop-and-harness/questions.md#harness-loop-006-openai-agents-sdk-和-claude-agent-sdk-的-agent-循环各替你做了什么没做什么)
4. 循环里的哪些控制逻辑是你写的，如果审批要等几个小时，进程中途重启怎么办？
   - 看什么：贡献边界，以及暂停恢复的机制
   - 过关：交代框架和自己各自保存的状态。恢复时跳过已完成步骤，只有意图却没有结果的写入先核对，确认去重仍有效后才能按原键重试。
   - 卡点：说不出状态存在哪，认为“重新跑一遍就行”
   - 对应：[harness-loop-005](../domains/runtime/loop-and-harness/questions.md#harness-loop-005-人工审批时-agent-要暂停几小时harness-怎么设计)、[harness-loop-010](../domains/runtime/loop-and-harness/questions.md#harness-loop-010-审批暂停后进程重启怎么保证恢复时不重复执行已完成的步骤)

## chain-exec-90 这件事为什么不直接调一次大模型
- group: exec
- kind: counter
- needs: [架构, 对照, 为什么这样选]
- dims: [取舍, 口径]

1. 我觉得这个场景一次大模型调用加个好 prompt 就够了，为什么要做成 Agent？
   - 看什么：能不能不被带着走，先讲清场景里哪部分是固定流程做不了的
   - 过关：说出需要模型自己决定下一步的那部分请求，以及能枚举步骤的那部分有没有走固定流程
   - 卡点：顺着面试官认错，或者反过来说“Agent 更智能”
   - 对应：[core-agent-002](../domains/runtime/agent-architecture/questions.md#core-agent-002-agent-和-workflow-怎么选)、[core-agent-001](../domains/runtime/agent-architecture/questions.md#core-agent-001-什么是-agent和直接调用大模型有什么区别)
2. 你们有没有拿最简单的版本做过对照？
   - 看什么：方案演进有没有证据，还是一步到位
   - 过关：说出最简单版本是什么，在同一批题或同一段灰度上比过什么指标，差在哪类请求上
   - 卡点：“没比过，但肯定 Agent 好”
   - 对应：[core/13 第 3.3 节](../domains/applications/system-design/README.md#33-架构演进从最简单的方案开始)
3. 把控制流交给模型，代价是什么，你们怎么压住？
   - 看什么：知不知道 Agent 的成本、延迟和不确定性，有没有对应的控制
   - 过关：说出步数和 token 上限、写操作确认、超限后的去向，以及这些代价在你们项目里大概多大
   - 卡点：只说好处，或者只会说“加了 max_steps”
   - 对应：[core-agent-005](../domains/runtime/agent-architecture/questions.md#core-agent-005-把控制流交给模型有哪些代价怎么控制)
4. 如果线上数据显示 Agent 那条路的成功率和固定流程差不多，你会怎么办？
   - 看什么：能不能接受“不需要 Agent”的结论，决策看什么数
   - 过关：固定输入、工具和可用预算，比较直接调用与循环执行的任务完成率、延迟和成本。若两条路径原先处理不同难度的请求，应先做同题对照。
   - 卡点：坚持保留 Agent，理由是“以后会有用”
   - 对应：[core-agent-006](../domains/runtime/agent-architecture/questions.md#core-agent-006-设计题热身给一个企业知识库问答你选什么架构)

## 6 route：路由与拆分

## chain-route-01 请求进来之后怎么决定走哪条处理路径
- group: route
- kind: normal
- needs: [架构, 主指标, 为什么这样选]
- dims: [口径, 取舍]

1. 请求进来之后，怎么决定走哪条路？
   - 看什么：系统里有没有分流，分流的依据是什么
   - 过关：说出有几条路径、按什么分、分类用的是规则、小模型还是大模型，分不清的默认去哪
   - 卡点：“都交给大模型处理”，说不出有没有分流
   - 对应：[core-agent-003](../domains/runtime/agent-architecture/questions.md#core-agent-003-anthropic-归纳的五种-workflow-模式各适合什么场景)
2. 分错了会怎样，你们怎么知道分错了？
   - 看什么：路由的错误有没有被度量
   - 过关：说出两种分错各自的后果，以及从哪个信号能看到，比如重开、转人工、抽样人工检查，数字带分母
   - 卡点：“分得挺准”，没有错误率，也没有发现分错的办法
   - 对应：[eval-online-001](../domains/evaluation/online-regression/questions.md#eval-online-001-agent-上线后用哪些信号判断它好不好)
3. 分不清时为什么默认走这条路，而不是另一条？
   - 看什么：有没有想过两种错的代价不对称
   - 过关：说出两种错各花多少，比如多一次调用和白等一轮再转人工，最好有一次回放或灰度对比
   - 卡点：说不出另一种默认会怎样
   - 对应：[core-design-004](../domains/applications/system-design/questions.md#core-design-004-agent-系统的失败处理要考虑哪些情况)
4. 分类的阈值怎么定，调松调紧各会怎样？
   - 看什么：级联路由的机制，以及阈值是谁定的
   - 过关：说明阈值作用在哪个分支、由谁决定。比较阈值变化前后的覆盖率与误分率，把写操作单独列出。
   - 卡点：不知道阈值是什么，或把别人定的说成自己定的
   - 对应：[core-design-011](../domains/applications/system-design/questions.md#core-design-011-客服-agent-的意图识别和路由怎么设计)

## chain-route-02 为什么拆成这几个模块或这几个 Agent
- group: route
- kind: normal
- needs: [架构, 我的部分, 别人的部分, 为什么这样选]
- dims: [取舍, 贡献]

1. 系统拆成了哪几块，每块谁负责？
   - 看什么：系统结构和个人归属能不能一起讲清
   - 过关：说出几个模块或几个 Agent，各自的输入输出，哪块是自己做的、哪块是别人做的
   - 卡点：“我们一起做的”，分不出归属
   - 对应：[02 第 6 节](02-project-pitch.md#6-个人贡献的边界)
2. 模块之间传什么，一块的错误怎么不传到下一块？
   - 看什么：交接的设计，知不知道交接处最容易丢信息
   - 过关：说出交接包里有哪些字段、格式怎么校验、下游收到不合格的结果怎么办
   - 卡点：“直接把上一个的输出给下一个”，没有校验
   - 对应：[harness-multi-002](../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-002-子-agent-的交接包里除了目标和输出格式还要给运行时放哪些字段)、[core-multi-003](../domains/orchestration/multi-agent/questions.md#core-multi-003-多-agent-之间怎么交接任务和共享状态)
3. 为什么拆成多个，而不是一个 Agent 带全部工具？
   - 看什么：拆分有没有理由，比过单 Agent 吗
   - 过关：说出拆分换来了什么，比如上下文隔离、并行、权限分开，付出了什么，比如交接损失、更多调用；有没有在同一批题上比过
   - 卡点：“分工更清晰”，说不出代价，也没比过
   - 对应：[core-multi-001](../domains/orchestration/multi-agent/questions.md#core-multi-001-什么时候该用多-agent什么时候不该用)、[core-multi-006](../domains/orchestration/multi-agent/questions.md#core-multi-006-怎么证明你的多-agent-系统比单-agent-好)
4. 几个子 Agent 同时写共享状态，重复送达和乱序怎么处理？
   - 看什么：多 Agent 运行时的机制
   - 过关：说明字段归属和合并规则。重复送达用操作标识去重，过期结果用版本条件拒绝。若顺序有业务含义，还要按序号核验。
   - 卡点：没想过并发写，或认为“子 Agent 是串行的所以没事”却说不出为什么串行
   - 对应：[harness-multi-005](../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-005-多个子-agent-把结果写回共享状态怎么保证重复送达乱序和越权写都不出错)

## chain-route-90 拆这么多是过度设计，一个 Agent 就够了
- group: route
- kind: counter
- needs: [架构, 对照, 成本]
- dims: [取舍, 口径]

1. 我看你们这个流程每步都依赖上一步，拆成多 Agent 只是多了交接，为什么不合成一个？
   - 看什么：能不能按依赖关系和上下文需求回应，而不是重复“分工清晰”
   - 过关：说出哪些部分真的独立、能并行或需要隔离上下文；承认哪些部分其实可以合并
   - 卡点：只会说“更模块化”
   - 对应：[core-design-005](../domains/applications/system-design/questions.md#core-design-005-在设计题里怎么论证这个场景不拆多-agent)
2. 拆开之后成本和延迟多了多少，有数吗？
   - 看什么：拆分的代价有没有算过
   - 过关：说出每个任务的调用次数和 token 在拆分前后的变化，口径是每任务还是每轮
   - 卡点：没算过，或者只说“差不多”
   - 对应：[core-multi-007](../domains/orchestration/multi-agent/questions.md#core-multi-007-主从结构的子-agent-并行只读调研为什么同样工具调用次数下输入-token-反而比单-agent-少)、[harness-multi-009](../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-009-一个多-agent-任务的成本突然翻倍结果失败怎么用-trace-定位到具体子-agent)
3. 你怎么证明拆开比不拆好，而不是只是更复杂？
   - 看什么：有没有做过对照，对照方法对不对
   - 过关：同一批题上比较相同工具与预算的单 Agent 基线，分别报题数、成本和效果差异。未做过对照时说明证据缺口和补测方案。
   - 卡点：只报多 Agent 的分数，没有单 Agent 基线
   - 对应：[core-multi-006](../domains/orchestration/multi-agent/questions.md#core-multi-006-怎么证明你的多-agent-系统比单-agent-好)

## 7 context：上下文与记忆

## chain-context-01 每次调模型时送进去的是什么
- group: context
- kind: normal
- needs: [架构, 并发与状态]
- dims: [取舍, 复盘]

1. 每次调模型，送进去的上下文由哪几部分组成？
   - 看什么：知不知道自己系统实际发给模型的是什么
   - 过关：按顺序说出系统提示、工具定义、历史消息、工具结果、检索内容，各大概占多少 token
   - 卡点：只说“把历史拼进去”，没看过实际请求
   - 对应：[harness-ctx-011](../domains/context/context-compaction/questions.md#harness-ctx-011-agent-每次调用模型时送进去的上下文由哪几部分组成哪部分涨得最快)、[core-prompt-005](../domains/context/prompt-context/questions.md#core-prompt-005-上下文装配按什么顺序为什么)
2. 多轮之后上下文变长，你们怎么处理？
   - 看什么：有没有压缩或截断策略，什么时候触发
   - 过关：说出触发条件、先删什么后删什么、哪些内容不能删，比如用户给过的约束和未完成的写操作
   - 卡点：“窗口够大，没处理”，或者“超了就截前面的”
   - 对应：[harness-ctx-002](../domains/context/context-compaction/questions.md#harness-ctx-002-上下文压缩有哪几级哪些内容不能压掉)、[core-prompt-011](../domains/context/prompt-context/questions.md#core-prompt-011-上下文超限时预算分配器应该按什么顺序截断有哪些不能破坏的约束)
3. 压缩之后丢过关键信息吗，怎么发现的？
   - 看什么：有没有一次具体的失败，以及验证压缩的方法
   - 过关：说出一次丢信息的现象和定位过程，以及之后用什么评测确认压缩没丢关键信息
   - 卡点：“没丢过”，或者说不出怎么知道没丢
   - 对应：[harness-ctx-006](../domains/context/context-compaction/questions.md#harness-ctx-006-怎么证明你的压缩策略没有丢关键信息)
4. 压缩或改动上下文顺序之后，缓存命中率和成本怎么变？
   - 看什么：知不知道上下文结构和前缀缓存的关系
   - 过关：定位第一个变化的位置，检查之前的稳定前缀还能否命中。比较清理前后每轮读写费用，说明怎样判断改写成本已经收回。
   - 卡点：不知道前缀缓存按前缀匹配
   - 对应：[harness-ctx-005](../domains/context/context-compaction/questions.md#harness-ctx-005-kv-cache-命中率突然下降怎么排查压缩对缓存有什么影响)、[infer-serve-004](../domains/inference/agent-serving/questions.md#infer-serve-004-多副本部署时怎么让多轮会话命中缓存)

## chain-context-02 跨会话记住了什么，记错了怎么办
- group: context
- kind: normal
- needs: [工具与数据, 出过的问题]
- dims: [取舍, 复盘]

1. 你们的系统跨会话记住了用户的哪些东西？
   - 看什么：分不分得清上下文和长期记忆
   - 过关：说出存什么、不存什么、什么时候写入、存在哪里，没有长期记忆的话说清为什么不做
   - 卡点：把对话历史当成记忆，说不出写入时机
   - 对应：[core-memory-001](../domains/context/memory/questions.md#core-memory-001-agent-的上下文和记忆有什么区别)、[core-memory-002](../domains/context/memory/questions.md#core-memory-002-什么信息值得写进长期记忆什么时候写)
2. 用户前后说法矛盾，记忆里新旧两条冲突，系统听谁的？
   - 看什么：冲突处理是设计过的还是碰运气
   - 过关：说出按时间、来源可信度或用户确认来定，旧记忆是覆盖还是保留历史
   - 卡点：“取最新的”，说不出推断出来的记忆和用户亲口说的有什么区别
   - 对应：[core-memory-004](../domains/context/memory/questions.md#core-memory-004-新旧记忆冲突怎么处理)、[core-memory-010](../domains/context/memory/questions.md#core-memory-010-用户先说住北京模型推断在上海又说这周去广州出差最后说搬到上海记忆该怎么变)
3. 记忆检索出过错吗，比如把不相关或过期的东西用上了？
   - 看什么：有没有真实的失败和评测
   - 过关：说出一次具体的错，原因是只靠相似度还是没有时效，改了什么，用什么指标确认
   - 卡点：没评测过记忆，只能说“感觉还行”
   - 对应：[core-memory-003](../domains/context/memory/questions.md#core-memory-003-记忆检索只用向量相似度够吗)、[core-memory-007](../domains/context/memory/questions.md#core-memory-007-怎么评测一个记忆系统)
4. 用户要求删掉某条信息，摘要和缓存里的副本怎么办？
   - 看什么：删除传播和权限过滤的机制
   - 过关：列出原文、摘要和索引的删除范围，说明删除如何传播，以及怎样用原用户身份验证旧事实不再被召回。
   - 卡点：只删了原始记录，不知道摘要里还有
   - 对应：[core-memory-011](../domains/context/memory/questions.md#core-memory-011-个人记忆系统里双时态删除传播权限过滤快照冻结和压缩前写入各解决什么问题)、[core-memory-006](../domains/context/memory/questions.md#core-memory-006-记忆系统有哪些安全和隐私风险怎么防)

## chain-context-90 窗口都一百万了，还做什么压缩和记忆
- group: context
- kind: counter
- needs: [架构, 成本, 出过的问题]
- dims: [口径, 复盘]

1. 现在模型窗口都很大了，全塞进去不就行了，为什么还要压缩、摘要、记忆？
   - 看什么：能不能用项目里的现象回应，而不是背“上下文腐烂”这个词
   - 过关：说出全塞进去在你们项目里遇到的具体问题，比如关键信息被埋、延迟上升、成本上升，各有什么证据
   - 卡点：只说“窗口大也会忘”，没有自己项目的现象
   - 对应：[harness-ctx-001](../domains/context/context-compaction/questions.md#harness-ctx-001-窗口已经很大了为什么还要做上下文压缩)、[core-prompt-008](../domains/context/prompt-context/questions.md#core-prompt-008-为什么上下文窗口没满关键信息却越来越难被用上)
2. 全塞进去和压缩后，成本差多少，怎么算的？
   - 看什么：成本口径
   - 过关：说出每任务或每轮的输入 token、缓存命中和未命中的价格，两种做法差多少；没算过就说按什么方法算
   - 卡点：说不出输入 token 量级
   - 对应：[harness-ctx-008](../domains/context/context-compaction/questions.md#harness-ctx-008-现场估算固定前缀-8500-token每步新增-2800-token工具结果占-2500窗口-200k第几步超窗80-步累计输入多少)、[core-prompt-010](../domains/context/prompt-context/questions.md#core-prompt-010-写价-125-倍读价-01-倍时前缀缓存命中率多少才划算)
3. 如果真全塞，效果会掉在哪，你们测过吗？
   - 看什么：有没有对位置敏感性做过实验
   - 过关：在控制总长度、问题和干扰材料的条件下移动关键证据，比较开头、中间、结尾的准确率。未实测时不要断言中间位置一定最差。
   - 卡点：没测过，也说不出怎么测
   - 对应：[infer-long-009](../domains/inference/long-context-serving/questions.md#infer-long-009-lost-in-the-middle-是什么现象怎么测怎样和-kv-压缩引起的错误区分)

## 8 fault：容错与终止

## chain-fault-01 Agent 什么时候停
- group: fault
- kind: normal
- needs: [架构, 出过的问题]
- dims: [取舍, 复盘]

1. 你们的 Agent 什么时候停下来？
   - 看什么：停止条件是不是只靠模型
   - 过关：说出正常结束的判断、步数或 token 或金额上限、超限后的去向，比如整理已有信息转人工
   - 卡点：“模型说完成就停”
   - 对应：[harness-loop-003](../domains/runtime/loop-and-harness/questions.md#harness-loop-003-agent-什么时候该停为什么不能只靠模型说完成)
2. 出过停不下来或者过早宣布完成的情况吗？
   - 看什么：有没有真实的失败故事
   - 过关：说出现象、在轨迹里看到了什么，比如反复调同一个工具、没验证就说完成，以及改了什么
   - 卡点：“没出过”，或说不出怎么发现的
   - 对应：[harness-loop-009](../domains/runtime/loop-and-harness/questions.md#harness-loop-009-工具死循环过早宣布完成无限重规划harness-各用什么信号检测)、[harness-tool-006](../domains/tools/tool-orchestration/questions.md#harness-tool-006-模型反复调同一个工具或者编造参数harness-怎么处理)
3. 上限是怎么定的，定高了和定低了各会怎样？
   - 看什么：上限有没有依据
   - 过关：对照不同步数上限下的通过率、截断率与费用。检查被截断的长任务，说明只统计成功轨迹会遗漏哪些样本。
   - 卡点：“设了 20 步”，说不出为什么是 20
   - 对应：[core-agent-008](../domains/runtime/agent-architecture/questions.md#core-agent-008-react-循环的步数上限怎么定定高了和定低了各有什么后果)
4. 设了金额预算，实际花费为什么还可能超？
   - 看什么：预算检查的机制
   - 过关：说出检查在调用前还是调用后、单次调用的最坏花费、并行调用同时放行，以及预留或预扣怎么做
   - 卡点：认为设了预算就一定不超
   - 对应：[harness-loop-004](../domains/runtime/loop-and-harness/questions.md#harness-loop-004-设了金额预算为什么实际花费还会超)、[harness-loop-008](../domains/runtime/loop-and-harness/questions.md#harness-loop-008-agent-loop-只设了-max_steps-和重试上限怎么证明它一定会停)

## chain-fault-02 线上出过最严重的一次问题
- group: fault
- kind: normal
- needs: [出过的问题, 我的部分, 遗留问题]
- dims: [复盘, 贡献]

1. 项目上线后，出过最严重的一次问题是什么？
   - 看什么：有没有真实的线上经历
   - 过关：说出现象、影响范围和持续时间，影响范围带口径
   - 卡点：讲一个开发时的小 bug，或者“没出过大问题”
   - 对应：[02 第 7 节](02-project-pitch.md#7-被问到没做好的地方)
2. 你是怎么定位到原因的？
   - 看什么：排查方法，以及排查是不是你做的
   - 过关：说出先看了哪条 Trace、实际发给模型的上下文是什么、怎么排除了其他原因；说清自己在排查里做了哪步
   - 卡点：“重跑了几遍发现是模型不稳定”
   - 对应：[harness-trace-003](../domains/services/tracing-replay/questions.md#harness-trace-003-线上-bad-case-重跑复现不了怎么办)、[eval-traj-004](../domains/evaluation/trajectory-eval/questions.md#eval-traj-004-agent-评测通过率掉了-5-个点怎么做失败归因)
3. 修完之后，怎么确认修好了，也没把别的弄坏？
   - 看什么：修复有没有验证，有没有回归
   - 过关：说出把这次的样本加进回归集、改动前后在同一批题上比、上线时看哪个护栏指标
   - 卡点：“上线后没再出现”
   - 对应：[eval-online-005](../domains/evaluation/online-regression/questions.md#eval-online-005-修了一个-bad-case怎么确认没引入退化)
4. 当时重跑复现不了，你们靠什么把问题固定下来？
   - 看什么：确定性回放的机制
   - 过关：保存可回放的模型输出、工具响应、版本和时间等必要信息。回放时通过桩注入，禁止再次触发真实写操作，逐步定位首次分歧。
   - 卡点：只存了最终输出，不知道还要录什么
   - 对应：[harness-trace-009](../domains/services/tracing-replay/questions.md#harness-trace-009-确定性回放要录制哪些东西回放时怎样发现分叉)、[harness-trace-001](../domains/services/tracing-replay/questions.md#harness-trace-001-agent-的一条轨迹记录要包含哪些字段)

## chain-fault-90 加个重试就行了，搞这么复杂干什么
- group: fault
- kind: counter
- needs: [工具与数据, 出过的问题]
- dims: [取舍, 复盘]

1. 工具失败就重试，模型失败就换个模型，为什么要搞那么多失败处理？
   - 看什么：能不能分清哪些失败可以重试、哪些不行
   - 过关：说出按失败类型分：只读超时可以退避重试，写操作超时不能直接重试，参数错重试没用要回给模型
   - 卡点：“我们都是重试三次”
   - 对应：[harness-tool-004](../domains/tools/tool-orchestration/questions.md#harness-tool-004-工具调用超时了能不能直接重试)、[core-safety-005](../domains/governance/safety-reliability/questions.md#core-safety-005-工具调用失败时怎么重试和降级)
2. 写操作超时了，你怎么知道它到底执行了没有？
   - 看什么：幂等和状态查询的机制
   - 过关：说出每个写请求带幂等键、超时后先查状态再决定，查不清转人工，以及项目里是谁定的这个规则
   - 卡点：认为超时就是没执行
   - 对应：[harness-ctx-004](../domains/context/context-compaction/questions.md#harness-ctx-004-进程在第-7-步崩溃第-7-步是一次写操作怎么恢复才不重复副作用)
3. 每层都加重试，下游会被放大多少？
   - 看什么：重试放大和熔断的机制
   - 过关：明确首次尝试是否计入。三层各重试两次，最坏为 (1+2)³ = 27 次下游调用。说明由哪一层负责重试，以及如何限制总次数和等待时间。
   - 卡点：不知道客户端库自己也会重试
   - 对应：[harness-tool-010](../domains/tools/tool-orchestration/questions.md#harness-tool-010-调用栈-n-层各自尝试-r-次下游会被放大多少倍重试预算怎么限住它)、[core-safety-010](../domains/governance/safety-reliability/questions.md#core-safety-010-指数退避为什么要加抖动熔断器的三个状态怎么转换)

## 9 rag：RAG 细节

## chain-rag-01 检索效果不好时先查哪一环
- group: rag
- kind: normal
- needs: [工具与数据, 离线评测, 我的部分]
- dims: [口径, 复盘]

1. 你们的检索链路是怎样的，从问题到给模型的内容经过哪几步？
   - 看什么：能不能画出完整链路，知道每步在哪会坏
   - 过关：说出切块、召回、融合、重排、拼进上下文这几步，各用的什么方法，哪步是自己做的
   - 卡点：“向量库 top-k 拼进去”
   - 对应：[core-rag-001](../domains/data/rag-search/questions.md#core-rag-001-讲一下-rag-的完整流程每一步可能出什么问题)
2. 检索的效果怎么评，数字是多少？
   - 看什么：检索侧和生成侧有没有分开评，数字有没有口径
   - 过关：说出检索侧用 Recall@k 或 MRR，生成侧看忠实度或引用准确率，题怎么来的、多少道
   - 卡点：只有一个“回答准确率”，说不出分母
   - 对应：[core-rag-007](../domains/data/rag-search/questions.md#core-rag-007-怎么评测一个-rag-系统)、[eval-design-009](../domains/evaluation/eval-design/questions.md#eval-design-009-每份文档生成-8-道问答共-400-题为什么普通标准误会低估怎么修正)
3. 答错的题里，有多少是没召回，有多少是召回了没用上？
   - 看什么：失败归因有没有拆到环节
   - 过关：说出按环节拆过一批失败样本，各占多少，主要问题在哪一环，因此改了什么
   - 卡点：没拆过，只调了模型或 prompt
   - 对应：[eval-traj-004](../domains/evaluation/trajectory-eval/questions.md#eval-traj-004-agent-评测通过率掉了-5-个点怎么做失败归因)
4. 为什么用两路召回，两路结果怎么合并？
   - 看什么：融合的机制
   - 过关：用编号查询和同义改写分别说明关键词与向量召回的优势。原始分数尺度不同时，可按名次融合、校准后加权或统一重排。
   - 卡点：把两路分数直接相加
   - 对应：[core-rag-002](../domains/data/rag-search/questions.md#core-rag-002-为什么要做混合检索两路结果怎么合并)、[core-rag-010](../domains/data/rag-search/questions.md#core-rag-010-rrf-里的-k--60-起什么作用为什么不能把-bm25-分数和余弦直接相加)

## chain-rag-02 文档里有表格、附件和多级标题怎么办
- group: rag
- kind: normal
- needs: [工具与数据, 出过的问题, 为什么这样选]
- dims: [取舍, 复盘]

1. 你们的文档是什么样的，怎么切块？
   - 看什么：切块方法是不是按文档特点定的
   - 过关：说出文档类型、切块方法和块大小，以及为什么这样定
   - 卡点：“按 512 token 切”，说不出为什么
   - 对应：[core-rag-003](../domains/data/rag-search/questions.md#core-rag-003-切块怎么做块的大小怎么定)
2. 表格、附件、多级标题这些结构，切完之后还在吗？
   - 看什么：有没有遇到过结构丢失
   - 过关：说出一个结构丢失导致答错的例子，比如表格被切断、块里没有所属标题，以及怎么改的
   - 卡点：没注意过，或说“解析工具会处理”
   - 对应：[core-rag-011](../domains/data/rag-search/questions.md#core-rag-011-文档里有表格附件和多级标题时rag-怎么保住结构答案怎么指回原文位置)
3. 答案怎么指回原文的具体位置，引用和答案对不上怎么办？
   - 看什么：引用和可溯源的设计
   - 过关：保留页码、标题层级、表头和单位。用一处跨页表格说明怎样确认某个数字确实来自所引用的行列。
   - 卡点：只给文档链接，不知道答案和引用会对不上
   - 对应：[design-kbqa-002](../design/01-enterprise-kb-qa/questions.md#design-kbqa-002-怎么防止答案和引用对不上)、[core/07 第 9 节](../domains/data/rag-search/README.md#9-引用与可溯源)
4. 问题要跨多份文档串起来才能答时，你们怎么做，考虑过图结构吗？
   - 看什么：多跳和全局问题的处理，以及对 GraphRAG 的判断
   - 过关：说出多跳用查询分解或 Agentic RAG；图结构适合要汇总全局关系的问题，建图成本高，说清自己的场景值不值
   - 卡点：把 GraphRAG 当成更高级的 RAG，说不出什么时候值得
   - 对应：[core-rag-012](../domains/data/rag-search/questions.md#core-rag-012-graphrag-做了什么什么时候比普通向量-rag-值得)、[core-rag-005](../domains/data/rag-search/questions.md#core-rag-005-固定流程-rag-和-agentic-rag-怎么选)

## chain-rag-90 这个场景根本不需要 RAG
- group: rag
- kind: counter
- needs: [工具与数据, 用户与规模, 对照, 为什么这样选]
- dims: [取舍, 口径]

1. 你们的知识库也不大，全放进 prompt 不就行了，为什么要做检索？
   - 看什么：知不知道不做检索也是一个选项，能不能用规模说话
   - 过关：说出知识库的 token 量级和更新频率，和直接放进 prompt 加缓存比过成本和效果，或说清为什么当时没比
   - 卡点：不知道自己知识库多大
   - 对应：[core/07 第 14.2 节](../domains/data/rag-search/README.md#142-什么时候用什么)
2. 用户的问题有多少真的需要查文档？
   - 看什么：有没有按请求类型统计过
   - 过关：说出不需要检索的请求占多少、这部分是否跳过检索，统计的样本从哪来
   - 卡点：所有请求都走检索，没统计过
   - 对应：[core-rag-005](../domains/data/rag-search/questions.md#core-rag-005-固定流程-rag-和-agentic-rag-怎么选)
3. 要是改成把知识训进模型里，你觉得会怎样？
   - 看什么：能不能讲清检索和训练进参数各自适合什么
   - 过关：给出变动频率、证据引用和权限要求。说明新增一份资料后，检索索引、长上下文和训练方案各要更新什么，如何撤回失效内容。
   - 卡点：“微调效果更好”或“微调太贵”，没有具体理由
   - 对应：[core-rag-013](../domains/data/rag-search/questions.md#core-rag-013-什么时候用检索什么时候把知识训进模型)、[core-rag-014](../domains/data/rag-search/questions.md#core-rag-014-为什么在新事实上微调效果差还会增加幻觉非要把知识训进模型该怎么做)、[core/07 第 11 节](../domains/data/rag-search/README.md#11-检索还是把知识训进模型)
4. 用户能看的文档不一样，检索怎么保证不把别人的文档拿出来？
   - 看什么：权限过滤放在哪，是不是检索之后才删
   - 过关：说出过滤在检索时做，先检索再删会让可见结果不够，还可能泄露；以及自己项目怎么做的
   - 卡点：检索完再按权限删，没想过泄露和召回不足
   - 对应：[design-kbqa-001](../design/01-enterprise-kb-qa/questions.md#design-kbqa-001-知识库问答里权限过滤为什么不能放在检索之后做)、[design-kbqa-005](../design/01-enterprise-kb-qa/questions.md#design-kbqa-005-用户可见文档只占全库-5-时先检索再删和检索时过滤各损失什么)


## 10 serve：服务化与成本

## chain-serve-01 同一会话的两个请求同时到达会怎样
- group: serve
- kind: normal
- needs: [架构, 并发与状态]
- dims: [取舍, 复盘]

1. 你们的接口是同步还是异步，流式输出怎么做的？
   - 看什么：服务端的基本形态
   - 过关：说出请求怎么进来、长任务是同步等还是异步回调、流式用 SSE 还是 WebSocket、断线怎么处理
   - 卡点：只说“用的 FastAPI”，说不出流式和断线
   - 对应：[harness-gw-004](../domains/services/gateway-reliability/questions.md#harness-gw-004-agent-的流式输出用-sse-还是-websocket断线和取消怎么处理)、[harness-gw-010](../domains/services/gateway-reliability/questions.md#harness-gw-010-模型的流式输出中途断了网关怎么处理已经生成的部分)
2. 同一个会话的两个请求同时到达，会发生什么？
   - 看什么：会话状态的并发写有没有想过
   - 过关：复现两个请求同时读取旧版本、后写覆盖先写的过程。说明会话队列或条件写入如何防止丢失更新，冲突重试时如何处理已发生的副作用。
   - 卡点：没想过，或说“用户不会同时发”
   - 对应：[harness-gw-014](../domains/services/gateway-reliability/questions.md#harness-gw-014-同一个会话的两个请求同时到达网关怎么避免对话历史被写坏多个网关实例时怎么办)
3. 服务出过“所有请求一起变卡”的情况吗？
   - 看什么：有没有排查过事件循环被阻塞这类问题
   - 过关：说出现象、怎么定位到是哪个同步调用卡住了整个循环、怎么改，以及之后怎么防
   - 卡点：只会说“加机器”
   - 对应：[harness-gw-013](../domains/services/gateway-reliability/questions.md#harness-gw-013-asyncio-写的网关里一个请求调了同步-sdk为什么所有流都变卡怎么发现怎么修)
4. 主模型接口变慢或报错时，你们的服务怎么办？
   - 看什么：网关层的降级和熔断机制
   - 过关：说出按错误码区分重试、退避和降级，熔断的窗口和阈值怎么定，降级到哪个模型、效果损失多少
   - 卡点：所有错误都重试
   - 对应：[harness-gw-003](../domains/services/gateway-reliability/questions.md#harness-gw-003-主模型不稳定降级链和熔断怎么设计)、[harness-gw-012](../domains/services/gateway-reliability/questions.md#harness-gw-012-调模型-api-返回-400429500529-时网关分别该不该重试)

## chain-serve-02 一次任务花多少钱
- group: serve
- kind: normal
- needs: [成本, 用户与规模, 架构]
- dims: [口径, 取舍]

1. 你们一次任务大概花多少钱，按什么算的？
   - 看什么：成本有没有口径
   - 过关：定义任务边界，按唯一调用标识核对输入、输出、缓存和重试。主任务已含子任务汇总时，避免再次计入明细。
   - 卡点：只有月账单总数，说不出单位成本
   - 对应：[harness-trace-004](../domains/services/tracing-replay/questions.md#harness-trace-004-多家模型混用token-和成本怎么统计才不算错)
2. 钱主要花在哪，输入还是输出，哪一步？
   - 看什么：有没有拆过成本结构
   - 过关：说出输入和输出各占多少、哪一步调用最多、缓存命中后剩下的大头在哪
   - 卡点：“主要是模型贵”
   - 对应：[harness-trace-010](../domains/services/tracing-replay/questions.md#harness-trace-010-一次调用未缓存输入-1500缓存读-14000缓存写-500输出-400输入-3-美元输出-15-美元每百万-token缓存写-125-倍读-01-倍成本多少前缀被改后变多少)、[core-design-008](../domains/applications/system-design/questions.md#core-design-008-每次调用输入-3000-token其中-2000-是可缓存前缀缓存写-125-倍读-01-倍命中率从-90-掉到-50账单和-itpm-配额各变成原来的多少倍)
3. 你们做过什么降本，效果怎么证明没掉？
   - 看什么：降本的取舍和验证
   - 过关：说出一个降本动作，比如路由分流、前缀缓存、换小模型，省了多少，在同一批题上效果差多少
   - 卡点：只报省了多少，不报效果
   - 对应：[design-kbqa-007](../design/01-enterprise-kb-qa/questions.md#design-kbqa-007-估算快档-00017慢档-011每天-6-万次查询时路由能省多少钱)、[infer-serve-002](../domains/inference/agent-serving/questions.md#infer-serve-002-现场估算首轮输入-6000-token此后每轮追加-1500-个待计算-token共-10-轮完美前缀缓存能省多少-prefill)
4. 上过语义缓存吗，为什么上或者为什么不上？
   - 看什么：知不知道语义缓存在 Agent 里的风险
   - 过关：说出相似问题不等于相同答案，带用户状态或工具结果的回答不能复用，阈值要按误命中的代价定
   - 卡点：认为语义缓存只有好处
   - 对应：[harness-gw-005](../domains/services/gateway-reliability/questions.md#harness-gw-005-语义缓存能不能用在-agent-里有什么风险)、[harness-gw-011](../domains/services/gateway-reliability/questions.md#harness-gw-011-语义缓存的相似度阈值怎么定为什么不能按命中率定)

## chain-serve-90 你们这点量，做网关和限流是过度设计
- group: serve
- kind: counter
- needs: [用户与规模, 并发与状态, 成本]
- dims: [口径, 取舍]

1. 你们日活才这么点，为什么要单独做一层模型网关？
   - 看什么：能不能用实际规模和约束回应
   - 过关：说出网关在你们项目里实际解决了什么，比如多个模型的统一计费、按租户限流、降级；量小时哪些部分其实没做
   - 卡点：照着网关的职责清单念，说不出自己用到了哪几条
   - 对应：[harness-gw-001](../domains/services/gateway-reliability/questions.md#harness-gw-001-为什么-agent-系统需要一层模型网关它负责什么)
2. 高峰时有多少并发，按 token 算每分钟多少，这个数怎么来的？
   - 看什么：容量估算有没有口径
   - 过关：计算稳定时段的模型调用到达率与平均占用时长，乘积为平均在途数。突发余量另估，再核对请求数和 token 配额。
   - 卡点：只知道日均请求数，不知道高峰和 token 量
   - 对应：[harness-gw-006](../domains/services/gateway-reliability/questions.md#harness-gw-006-现场估算高峰每秒-5-个任务每任务-12-次模型调用每次-8-秒输入-20k-token缓存命中-80输出-500-token需要多少在途并发和每分钟-token-配额)、[core-design-002](../domains/applications/system-design/questions.md#core-design-002-面试官不给数字怎么做容量和成本估算)
3. 如果让你砍掉一半服务层的东西，你先砍哪些？
   - 看什么：能不能区分必要和锦上添花
   - 过关：说出按出过的问题和量级排序，保留和正确性、安全、计费相关的，先砍还没被用到的优化
   - 卡点：什么都不愿意砍
   - 对应：[core-design-001](../domains/applications/system-design/questions.md#core-design-001-agent-系统设计题怎么开场按什么顺序讲)
