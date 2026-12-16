# Agent 系统总览

读者在图书馆助手里输入“周五去东馆，帮我留一本《海底两万里》”。系统回复“正在核实预约”。工程师想知道请求走到了哪一步，产品负责人想知道书是否留好了，训练团队想知道是否应该补充示范数据。三个人查看的记录不同，判断标准也不同。

本文用这个虚构的预约服务解释系统结构、一次在线请求和版本改进。第一次阅读可以跟着例子往下走。要查某个技术问题，请看[技术领域](#技术领域)。[学习路径](00-roadmap.md)另列入门顺序、进阶练习和岗位要求。

## 系统组成与职责

![应用调用运行时，由运行时组织上下文、调用模型和业务工具。权限、人工监督、可观测性与验收标准贯穿各模块。](../assets/overview.svg)

一次预约涉及三个不同的标识。书名用来检索候选书目，副本号指定某本实体书，预约单号由业务系统在创建记录后分配。模型能从自然语言中提取书名和地点，只有图书馆服务能决定某个副本此时能否预约。即使上一秒查到有库存，另一位读者仍可能先一步借走它。

| 模块 | 本例中的输入和输出 | 哪种变化需要重新判断 |
|---|---|---|
| 交互界面 | 展示版本、取书日期、确认选项和当前状态 | 用户把东馆改成西馆，应作废针对旧副本的确认 |
| 运行时 | 将用户目标、工具结果和剩余预算组织成下一步操作 | 操作可能已提交时，恢复任务先查结果 |
| 上下文与记忆 | 从偏好和本轮对话中提取有关事实，保留来源和更新时间 | 历史偏好与本轮明确要求冲突，采用本轮要求 |
| 检索与工具 | 前者找到书目和馆规，后者查询副本或提交预约 | 馆规的生效日期、库存记录的版本会改变可行选项 |
| 模型服务 | 根据输入提出澄清、查询或提交建议，报告用量 | 切换模型后，工具参数格式和延迟预算需要重新验证 |

如果书目、副本和取书时间已经填在表单里，普通事务流程就能完成预约。引入模型的理由是处理“上次那个译本”“离家近的分馆”等尚需解释的信息。解释完毕后，库存竞争仍由预约服务处理。这个边界决定了应当在哪一层写测试。

## 一次在线请求

![先查可借副本，再核对授权、提交。没有回执时向用户显示待核实，并按原操作键查单。](assets/request.svg)

假设用户已经明确了译本和预约条件，工具能按业务操作键查单。运行时先持久化操作键及对应参数，再尝试提交。图中未收到回执的虚线表示调用方缺少结果。下游可能完成了写入，也可能根本没收到请求。查询服务若从延迟同步的副本读取，暂时查不到也不能排除已经成功。

下面是一个可以在本地运行的对照实验。两次运行都留下同样的发送记录，只有一份在下游生成了订单。用字典模拟权威存储，省略并发和真实网络。运行时收到未知结果后只核对状态，不再次创建预约。

```python
def observe(committed):
    local = [('requested', 'op7', 'copy3'), ('sent', 'op7')]
    catalog = {'op7': 'order9'} if committed else {}
    return local, catalog


def reconcile(events, order):
    if order is None:
        return 'pending'
    receipt = ('confirmed', 'op7', order)
    if receipt not in events:
        events.append(receipt)
    return 'confirmed'


a, live = observe(True)
b, other = observe(False)
assert a == b
assert reconcile(a, live.get('op7')) == 'confirmed'
assert reconcile(b, other.get('op7')) == 'pending'
assert reconcile(a, live.get('op7')) == 'confirmed' and len(a) == 3
```

再改一个条件。若图书馆只接受创建、不支持查单，也不按操作键去重，程序不能从这两条相同的记录推出不同的结论。此时需要人工核对或业务补偿。即使任务已经交还用户，未决操作仍须有负责人、核对期限与最终通知渠道。可以用[四关自测](first-practice.md)第一关检查自己是否说清了重试条件。

## 离线评测与训练改进

![按任务来源划分数据，开发侧通过回放决定修改工程实现或训练策略，独立验收集比较候选版本和基线。](assets/improvement.svg)

假设用户投诉“重复预约”。先在同一份馆藏快照上重放用户请求，用可控的测试服务模拟回执丢失。若模型只提议过一次提交，运行时却在超时后发了第二次，训练模型解释不了这次重复。修复点在恢复逻辑。若提交次数正确，却经常在两种译本之间猜一个，先检查候选书目是否都进入模型输入，再考虑补充澄清示范。

同一条故障记录可以帮助开发者定位问题，也可以据此编写回归用例。它一旦参与提示优化、样本选择或模型训练，就不能再充当未见过的验收题。同一用户目标的改写也应分到同一侧。对外报告分别给出回归通过情况和独立任务上的表现。

假设两版在同一批 100 项独立验收任务上分别通过 80 项和 83 项。若旧版通过而新版失败的有 17 项，新版就必须同时补回 20 项。净增的 3 项无法说明是否出现新的重复预约。这也是为什么[版本对照实验](first-practice.md#第三关通过率涨了还要看什么)要保存逐题配对结果。决定发布时再看严重错误、成本和延迟。改进可能只涉及索引、工具契约或运行时配置，训练只在需要改变模型行为时进入候选方案。

## 技术领域

| 领域 | 需要解释的机制 | 从这里继续 |
|---|---|---|
| 执行 | 谁决定下一步，谁能终止任务 | [工作流与 Agent](domains/runtime/agent-architecture/README.md) · [执行循环](domains/runtime/loop-and-harness/README.md) · [pi](domains/runtime/loop-and-harness/README.md#pi) · [DeepSeek Harness](domains/runtime/loop-and-harness/README.md#deepseek-harness) · [Codex](domains/runtime/loop-and-harness/README.md#codex) · [Claude Code 与 SDK](domains/runtime/loop-and-harness/README.md#claude-code) |
| 上下文 | 一轮输入如何构造，哪些状态需要跨轮或跨会话保存 | [输入装配](domains/context/prompt-context/README.md) · [长会话与压缩](domains/context/context-compaction/README.md) · [Skills 渐进加载](domains/tools/tool-use-mcp/README.md#8-agent-skills-与渐进式加载) · [长期记忆](domains/context/memory/README.md) |
| 工具 | 模型的建议如何变成一次可验证的操作 | [函数调用](domains/tools/tool-use-mcp/README.md) · [MCP 服务](domains/tools/tool-use-mcp/README.md#6-mcp) · [代码执行与沙箱](domains/tools/sandbox-permissions/README.md) · [并发调度](domains/tools/tool-orchestration/README.md) |
| 数据 | 检索、解析和查询分别会丢失哪些信息 | [RAG 架构](domains/data/rag-search/README.md#21-检索架构与控制权) · [金融检索与历史快照](domains/data/rag-search/README.md#47-金融检索与历史快照) · [向量检索](domains/data/embedding-retrieval/README.md) · [版面与表格](domains/data/data-engineering/README.md#21-文档解析与版面理解) · [NL2SQL](domains/data/data-engineering/README.md#22-nl2sql-与数据分析) |
| 编排 | 任务如何分流、并行与交接 | [意图路由](domains/orchestration/planning-reasoning/README.md#11-意图路由与问题分流) · [任务依赖](domains/orchestration/planning-reasoning/README.md#31-编排与任务依赖) · [多 Agent 协作](domains/orchestration/multi-agent/README.md) · [A2A](domains/orchestration/multi-agent-runtime/README.md#91-a2a-跨服务任务) |
| 服务 | 哪些结果已经交付，失联后如何核实 | [网关与多供应商](domains/services/gateway-reliability/README.md#45-多供应商的共同故障) · [流式与结构化输出](domains/services/event-protocol/README.md#2-结构化输出何时生效) · [交互协议](domains/services/event-protocol/README.md#3-让界面可以重建) · [持久化任务](domains/services/durable-jobs/README.md) · [Trace](domains/services/tracing-replay/README.md) · [定时任务超时与写回](domains/services/durable-jobs/README.md#2-时间预算从哪里消耗) |
| 治理 | 谁能授权、谁能接管、什么时间还来得及暂停 | [指令与数据隔离](domains/governance/safety-reliability/README.md#3-prompt-注入与间接注入) · [身份与委托](domains/governance/safety-reliability/README.md#委托的主体对象与期限) · [人工监督](domains/governance/safety-reliability/README.md#44-人工监督的时间窗口) |
| 评测 | 怎样区分真实改善与抽样波动 | [任务与指标](domains/evaluation/evaluation/README.md) · [评测设计](domains/evaluation/eval-design/README.md#从验收条件到发布判断) · [提示优化与版本选择](domains/evaluation/eval-training-loop/README.md#提示优化与候选版本选择) · [更多评测方法](tracks/evaluation/README.md) |
| 模型基础 | token 在哪里产生，计算和访存如何限制速度 | [Transformer](domains/foundations/llm-foundations/README.md) · [GPU 性能](domains/foundations/gpu-performance/README.md) |
| 训练 | 怎样让行为反馈成为可学习的信号 | [监督与偏好](domains/training/post-training-basics/README.md) · [强化学习](domains/training/rl-basics/README.md) · [搜索策略的训练](domains/training/agentic-rl/README.md#搜索策略的训练与验证) · [环境重置](domains/training/environments/README.md#可重置的训练与评测环境) · [训练系统](tracks/training/README.md) |
| 推理 | 模型吞吐怎样影响端到端成本 | [部署与成功成本](domains/inference/agent-serving/README.md#部署成本与每次成功的代价) · [显存与调度](tracks/inference/README.md) |
| 应用 | 不同工作负载如何选择状态模型和验收证据 | [设计方法](domains/applications/system-design/README.md) · [编程与界面操作](domains/applications/coding-agent/README.md) · [研究助手](design/03-deep-research/README.md) · [个人助理](design/06-on-device-assistant/README.md) · [团队主动型助手](design/09-team-assistant/README.md) |

查论文方法和实验条件可读[论文精读](papers/README.md)。练习实现可以从[编程题](coding/README.md)开始。需要把自己的工程选择讲清楚时，按[项目追问](method/project-chains.md)逐项补齐可观察的证据。
