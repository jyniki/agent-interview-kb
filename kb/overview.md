# Agent 系统总览

解释一个 Agent 系统时，先说明模型可以决定什么，再说明运行时如何执行和验收。讨论版本改进时，还要说明依据哪些样本和指标作出判断。

[系统组成与职责](#系统组成与职责) · [一次在线请求](#一次在线请求) · [离线评测与训练改进](#离线评测与训练改进) · [技术领域与配套题](#技术领域)

## 系统组成与职责

![运行时组织上下文、请求模型推理、调用检索与外部工具。权限、人工监督、可观测性和验收标准约束多个模块。](../assets/overview.svg)

架构图中的连线表示依赖。一个模块可能在同一次请求中被调用多次，也可能完全不参与。例如，读取用户已提供的短文并生成摘要，通常无需检索外部资料。

| 模块 | 主要职责 | 设计时要解释的边界 |
|---|---|---|
| 应用与交互 | 接收目标、展示进度、收集确认 | 用户授权了哪些操作？改变目标后原确认是否仍然有效？ |
| 运行时与编排 | 保存任务状态、调度动作、管理预算和终止条件 | 哪些分支由程序固定，哪些步骤交给模型选择？ |
| 上下文与记忆 | 选择本轮证据和约束，管理可跨轮复用的状态 | 事实来自哪里，更新和撤销怎样生效？ |
| 模型服务 | 根据输入生成回答或调用建议，管理推理资源 | 结构合法的参数是否指向允许访问的对象？谁来校验？ |
| 工具与检索 | 获取证据、读取外部状态或执行变更 | 查询结果是否足够新？写操作是否已经生效？ |

工作流和 Agent 都可以调用工具。区分两者时，检查工具返回后的决策逻辑。如果程序预先指定了所有后继步骤，模型只负责填写字段，控制流仍由程序决定。模型也可以在给定权限和预算内，根据新证据决定继续查找、请求澄清或提交答案。一个系统可以同时采用这两种方式。

[练习架构选型](domains/runtime/agent-architecture/questions.md#core-agent-002-agent-和-workflow-怎么选) · [设计一个完整系统](design/README.md)

## 一次在线请求

![运行时根据目标装配输入，检查调用权限，执行工具并把结果带回模型。得到候选答案后，运行时检查交付条件。](assets/request.svg)

图中只画了一次工具调用。实际执行时，运行时可能多次请求模型，也可能直接返回已有结果。复盘一条轨迹时，按时间顺序核对下面三处记录。

1. **模型实际收到了什么？** 对照原始请求与模型输入，检查指令、证据片段和可用工具。检索器找到了原文，重排或截断仍可能让模型看不到它。
2. **工具实际执行了什么？** 检查调用标识、目标对象、参数和授权结果，再核对工具响应。遇到写入超时，需要区分调用方没有收到回执和服务端没有执行。可用[恢复实验](paths/self-test.md#写请求超时后能直接重试吗)比较不同重试策略。
3. **哪些证据足以交付？** 例如，编程助手提交补丁后，需要确认测试针对当前提交运行，且覆盖了要求修复的行为。若只拿到一段成功执行的日志，还要核对实际运行的用例。失败时，依据权限和剩余预算决定补查或停止，并说明未完成项。

[上下文练习](domains/context/prompt-context/questions.md) · [工具调用练习](domains/tools/tool-use-mcp/questions.md) · [执行循环与验收](domains/runtime/loop-and-harness/questions.md)

## 离线评测与训练改进

![按任务来源划分样本，开发侧重放失败并选择工程修改或模型训练，使用独立验收集比较候选版本与基线。](assets/improvement.svg)

离线评测比较一批任务上的系统表现。先冻结基线、环境快照和判分规则，再按来源划分开发样本与独立验收样本。同一任务的改写应放在同一侧。参与过提示优化或训练的失败样本可以作为回归用例，独立验收则需要另外留出未参与优化的任务。

假设知识库问答系统经常引用旧规范。重放失败请求时，先查新文档是否已入库，再看召回、排序和最终输入。如果新版本从未进入候选集，优先检查索引和过滤条件。如果模型面对正确证据仍反复选择失效条款，可以固定输入，对照提示调整与补充训练示范的效果。

发布前按题配对比较新旧版本。净增 3 道正确答案，可能是修复 3 道且没有退步，也可能是修复 20 道同时引入 17 道新错误。逐项复核高风险失败，再检查成本和延迟是否满足要求。

[练习配对比较](paths/self-test.md#通过率涨了还要看什么) · [从评测到训练](domains/evaluation/eval-training-loop/README.md) · [按岗位深入学习](paths/README.md#按岗位备考)

## 技术领域

想看具体实现，可以从[项目索引](practice/README.md)进入，也可以直接比较 [LangGraph、OpenAI Agents SDK 与 Google ADK](practice/frameworks/README.md)、[pi、DeepSeek Harness 与 Deep Agents](practice/harness/README.md)、[OpenClaw 与 Hermes Agent](practice/personal-agents/README.md)、[Codex、Claude Code 与 OpenCode](practice/coding-agents/README.md)、[Orca 与 T3 Code](practice/workbenches/README.md)、[Hindsight 与 Mem0](practice/memory/README.md)。

| 领域 | 需要解释的机制 | 从这里继续 | 例题入口 |
|---|---|---|---|
| 执行 | 谁决定下一步，谁能终止任务 | [工作流与 Agent](domains/runtime/agent-architecture/README.md) · [执行循环](domains/runtime/loop-and-harness/README.md) | [架构选型](domains/runtime/agent-architecture/questions.md) |
| 上下文 | 一轮输入如何构造，哪些状态需要跨轮或跨会话保存 | [输入装配](domains/context/prompt-context/README.md) · [长会话与压缩](domains/context/context-compaction/README.md) · [Skills 渐进加载](domains/tools/tool-use-mcp/README.md#8-agent-skills-与渐进式加载) · [长期记忆](domains/context/memory/README.md) | [输入装配](domains/context/prompt-context/questions.md) |
| 工具 | 模型的建议如何变成一次可验证的操作 | [函数调用](domains/tools/tool-use-mcp/README.md) · [MCP 服务](domains/tools/tool-use-mcp/README.md#6-mcp) · [代码执行与沙箱](domains/tools/sandbox-permissions/README.md) · [并发调度](domains/tools/tool-orchestration/README.md) | [工具调用](domains/tools/tool-use-mcp/questions.md) |
| 数据 | 检索、解析和查询分别会丢失哪些信息 | [RAG 架构](domains/data/rag-search/README.md#21-检索架构与控制权) · [金融检索与历史快照](domains/data/rag-search/README.md#47-金融检索与历史快照) · [向量检索](domains/data/embedding-retrieval/README.md) · [版面与表格](domains/data/data-engineering/README.md#21-文档解析与版面理解) · [NL2SQL](domains/data/data-engineering/README.md#22-nl2sql-与数据分析) | [RAG](domains/data/rag-search/questions.md) |
| 编排 | 任务如何分流、并行与交接 | [意图路由](domains/orchestration/planning-reasoning/README.md#11-意图路由与问题分流) · [任务依赖](domains/orchestration/planning-reasoning/README.md#31-编排与任务依赖) · [多 Agent 协作](domains/orchestration/multi-agent/README.md) · [A2A](domains/orchestration/multi-agent-runtime/README.md#91-a2a-跨服务任务) | [多 Agent](domains/orchestration/multi-agent/questions.md) |
| 服务 | 哪些结果已经交付，失联后如何核实 | [网关与多供应商](domains/services/gateway-reliability/README.md#45-多供应商的共同故障) · [流式与结构化输出](domains/services/event-protocol/README.md#2-结构化输出何时生效) · [交互协议](domains/services/event-protocol/README.md#3-让界面可以重建) · [持久化任务](domains/services/durable-jobs/README.md) · [Trace](domains/services/tracing-replay/README.md) · [定时任务超时与写回](domains/services/durable-jobs/README.md#2-时间预算从哪里消耗) | [任务恢复](domains/services/durable-jobs/questions.md) |
| 治理 | 谁能授权、谁能接管、什么时间还来得及暂停 | [指令与数据隔离](domains/governance/safety-reliability/README.md#3-prompt-注入与间接注入) · [身份与委托](domains/governance/safety-reliability/README.md#委托的主体对象与期限) · [人工监督](domains/governance/safety-reliability/README.md#44-人工监督的时间窗口) | [权限与安全](domains/governance/safety-reliability/questions.md) |
| 评测 | 怎样区分真实改善与抽样波动 | [任务与指标](domains/evaluation/evaluation/README.md) · [评测设计](domains/evaluation/eval-design/README.md#从验收条件到发布判断) · [提示优化与版本选择](domains/evaluation/eval-training-loop/README.md#提示优化与候选版本选择) · [更多评测方法](paths/evaluation.md) | [评测设计](domains/evaluation/eval-design/questions.md) |
| 模型基础 | token 在哪里产生，计算和访存如何限制速度 | [Transformer](domains/foundations/llm-foundations/README.md) · [GPU 性能](domains/foundations/gpu-performance/README.md) | [Transformer](domains/foundations/llm-foundations/questions.md) |
| 训练 | 怎样让行为反馈成为可学习的信号 | [监督与偏好](domains/training/post-training-basics/README.md) · [强化学习](domains/training/rl-basics/README.md) · [搜索策略的训练](domains/training/agentic-rl/README.md#搜索策略的训练与验证) · [环境重置](domains/training/environments/README.md#可重置的训练与评测环境) · [训练系统](paths/training.md) | [Agentic RL](domains/training/agentic-rl/questions.md) |
| 推理 | 模型吞吐怎样影响端到端成本 | [部署与成功成本](domains/inference/agent-serving/README.md#部署成本与每次成功的代价) · [显存与调度](paths/inference.md) | [显存估算](domains/inference/kv-cache-memory/questions.md) |
| 应用 | 不同工作负载如何选择状态模型和验收证据 | [设计方法](domains/applications/system-design/README.md) · [编程与界面操作](domains/applications/coding-agent/README.md) · [研究助手](design/03-deep-research/README.md) · [个人助理](design/06-on-device-assistant/README.md) · [团队主动型助手](design/09-team-assistant/README.md) | [编程助手](domains/applications/coding-agent/questions.md) |

查论文方法和实验条件可读[论文精读](papers/README.md)。练习实现可以从[编程题](coding/README.md)开始。需要把自己的工程选择讲清楚时，按[项目追问](method/project-chains.md)逐项补齐可观察的证据。
