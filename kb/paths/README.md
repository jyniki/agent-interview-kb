# 学习路径

[系统总览](../overview.md)按模块解释技术。这里按学习目标选章节。图中的箭头表示先修关系，运行中各模块实际调用的顺序见[一次在线请求](../overview.md#一次在线请求)。

## 入门

如果已经做过 Agent 项目，先做[五道面试自测题](self-test.md)，再按遗漏的知识点选章节。初次接触时，按以下顺序学习。

| 先理解什么 | 技术讲解 | 练习 |
|---|---|---|
| 谁决定下一步 | [架构与工作流](../domains/runtime/agent-architecture/README.md) | [比较固定分支与模型决策](../domains/runtime/agent-architecture/questions.md) |
| 怎样调用外部能力 | [工具、MCP 与 Skills](../domains/tools/tool-use-mcp/README.md) | [解释一次工具调用](../domains/tools/tool-use-mcp/questions.md) |
| 模型这一轮能看到什么 | [上下文装配](../domains/context/prompt-context/README.md) | [分配输入预算](../domains/context/prompt-context/questions.md) |
| 如何核实结果 | [执行循环](../domains/runtime/loop-and-harness/README.md)与[任务评测](../domains/evaluation/evaluation/README.md) | [说明验收与停止条件](../domains/runtime/loop-and-harness/questions.md) |

合上正文，试做[企业知识库问答设计题](../design/01-enterprise-kb-qa/README.md)，解释检索权限、引用核验和失败处理。再回答[配套追问](../design/01-enterprise-kb-qa/questions.md)。

## 进阶

| 练习目标 | 阅读与实验 | 什么时候可以继续 |
|---|---|---|
| 排查跨轮错误 | [记忆](../domains/context/memory/README.md)与[事件协议](../domains/services/event-protocol/README.md) | 能区分错误偏好、重复事件和重复写入 |
| 建立实验对照 | [环境重置](../domains/training/environments/README.md)与[评测设计](../domains/evaluation/eval-design/README.md) | 能固定快照，解释失败从哪一步开始 |
| 改进搜索策略 | [轨迹](../domains/training/trajectory-data/README.md)与[多轮强化学习](../domains/training/agentic-rl/README.md) | 能指出哪些位置参与损失、如何排除工具变化 |
| 验证容量上限 | [KV Cache](../domains/inference/kv-cache-memory/README.md)与[连续批处理](../domains/inference/batching-pd/README.md) | 能从长度分布估显存，再测延迟约束下的吞吐 |

还可以选做[恢复、归因、回归和延迟专项题](self-test.md#专项练习)，或从[编程题库](../coding/questions.md)选择实现题。

## 按岗位备考

先试答本方向的一道题，再根据回答暴露的问题选择章节。每个方向都列有前置知识、专项题目和相关设计题。跨方向准备时，可以从[基础路径](core.md)查漏补缺。

| 岗位与专项路径 | 先试一道题 | 系统设计追问 |
|---|---|---|
| [Agent 工程与运行时](harness.md) | [执行循环与 Harness 怎么分工？](../domains/runtime/loop-and-harness/questions.md) | [仓库级 Coding Agent](../design/02-coding-agent/questions.md) |
| [后训练与训练系统](training.md) | [Agent 轨迹与普通 SFT 数据有何区别？](../domains/training/trajectory-data/questions.md) | [工具调用后训练](../design/08-tool-agent-post-training/questions.md) |
| [Agent 评测](evaluation.md) | [怎样定义任务成功？](../domains/evaluation/eval-design/questions.md) | [评测平台](../design/04-agent-eval-platform/questions.md) |
| [推理与部署](inference.md) | [Prefill 和 Decode 的瓶颈为何不同？](../domains/inference/kv-cache-memory/questions.md) | [多租户推理服务](../design/05-agent-serving/questions.md) |

准备跨岗位追问时，可以选同一项工程决策，分别解释实现和验证方法。例如，遇到长任务超时，工程方向需要说明如何恢复执行，评测方向需要设计能发现重复写入的测试。更多练习见[系统设计](../design/README.md)和[项目连续追问](../method/project-chains.md)。

## 从原理到实现

从[项目索引](../practice/README.md)选一个熟悉的项目，画出任务从入口到交付的路径。再选一个同类方案，说明更换实现时哪些状态可以保留，哪些接口需要重做。

- **应用开发**：对照[三种开发框架](../practice/frameworks/README.md)说明流程由谁调度、审批时保存哪些状态，再做[执行循环与恢复练习](../domains/runtime/loop-and-harness/questions.md)。
- **编程助手**：从[工作台](../practice/workbenches/README.md)追到[执行端](../practice/coding-agents/README.md)，再做[仓库级编程助手设计题](../design/02-coding-agent/questions.md)。
- **个人助手**：用[会话与身份](../practice/personal-agents/README.md)界定检索范围，对照[记忆服务](../practice/memory/README.md)判断旧信息如何更新，再做[长期记忆练习](../domains/context/memory/questions.md)。
- **团队协作**：从[Super Agent](../practice/team-agents/super-agent.md)的工单追到[执行框架](../practice/harness/README.md)，再做[多 Agent 调度与恢复练习](../domains/orchestration/multi-agent-runtime/questions.md)。

## 阅读顺序

![基础课程依赖和四个可选的岗位方向，图中序号对应基础路径。](../assets/roadmap.svg)

[基础章节及预计时间](core.md) · [按岗位选方向](#按岗位备考) · [按领域查技术机制](../overview.md#技术领域)

## 课程与题量

| 部分 | 数量 | 题数 | 说明 |
|---|---|---|---|
| 通用层 | 16 章 | 192 | 基础学习路径 |
| training | 10 章 | 103 | 数据、目标函数、训练环境与系统 |
| harness | 10 章 | 108 | 执行循环、工具、上下文与服务 |
| evaluation | 6 章 | 64 | 评测设计、轨迹分析、上线与回归 |
| inference | 8 章 | 75 | 显存、调度与部署 |
| [系统设计整题](../design/README.md) | 9 道 | 68 道追问题 | 每道带评分要点，学习教练按方向排进计划 |
| [手撕题](../coding/README.md) | 34 道 | 34 | 模型侧 24 道，工程侧 10 道 |
| [论文精读](../papers/README.md) | 13 篇 | 不出题 | 从相关章节的资料列表链接过来 |
| [面试方法](../method/README.md) | 6 篇，另有项目追问链库 | 不出题 | 示例都是虚构的；追问链供学习教练的 project 模式使用 |

系统设计整题和配套追问分开计数。需要个人日程时，学习教练会根据可用时间、目标方向和已学内容安排。
