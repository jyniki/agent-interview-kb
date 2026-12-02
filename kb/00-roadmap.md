# 知识地图

知识库分两层。**通用层**是所有 Agent 算法岗都会问的内容；**垂类层**按岗位方向加深。先打通用层，再按目标岗位选一两个垂类。

下面的依赖图在 GitHub 上不能点击，章节链接见图后的[阅读顺序](#阅读顺序)表和各层索引页。

```mermaid
flowchart TB
    subgraph core[通用层 kb/core]
        A[LLM 基础] --> B[Agent 架构]
        A --> O[GPU 与性能基础]
        B --> C[Prompt 与 Context]
        B --> D[工具调用与 MCP]
        B --> E[规划与推理]
        B --> F[记忆]
        B --> G[RAG 与搜索]
        G --> N[Embedding 与向量检索]
        B --> H[多 Agent]
        B --> I[评测]
        B --> J[安全与可靠性]
        A --> P[数据工程]
        A --> K[后训练入门]
        K --> L[RL 入门]
        I --> M[系统设计方法]
        J --> M
    end
    core --> T1[training<br/>后训练与 Agentic RL]
    core --> T2[harness<br/>Runtime 与 Harness]
    core --> T3[evaluation<br/>Agent 评测]
    core --> T4[inference<br/>推理与部署]
```

## 阅读顺序

目录编号是章节的固定 ID，发布后不改，所以和阅读顺序不一致。阅读顺序以下表为准，和 [core.json](core/core.json) 一致；学习教练也按这个顺序排计划。时间按一般水平估计，不含复习。

**通用层**（[索引](core/README.md)，16 章，合计 2840 分钟）

| 顺序 | 章节 | 分钟 |
|---|---|---|
| 1 | [01 LLM 与 Transformer 基础](core/01-llm-foundations/README.md) | 275 |
| 2 | [15 GPU 与性能基础](core/15-gpu-performance/README.md) | 170 |
| 3 | [02 Agent 架构与设计模式](core/02-agent-architecture/README.md) | 160 |
| 4 | [03 Prompt 与 Context Engineering](core/03-prompt-context/README.md) | 150 |
| 5 | [04 工具调用、MCP 与 Skills](core/04-tool-use-mcp/README.md) | 165 |
| 6 | [05 规划与推理](core/05-planning-reasoning/README.md) | 170 |
| 7 | [06 记忆系统](core/06-memory/README.md) | 160 |
| 8 | [07 RAG、搜索与 Deep Research](core/07-rag-search/README.md) | 200 |
| 9 | [14 Embedding 与向量检索基础](core/14-embedding-retrieval/README.md) | 150 |
| 10 | [08 多 Agent 系统](core/08-multi-agent/README.md) | 150 |
| 11 | [09 评测与 Benchmark](core/09-evaluation/README.md) | 150 |
| 12 | [10 安全与可靠性](core/10-safety-reliability/README.md) | 150 |
| 13 | [16 数据工程：清洗、去重、去污染与标注质量](core/16-data-engineering/README.md) | 180 |
| 14 | [11 后训练入门：SFT 与偏好优化](core/11-post-training-basics/README.md) | 190 |
| 15 | [12 强化学习入门：从策略梯度到 PPO](core/12-rl-basics/README.md) | 200 |
| 16 | [13 Agent 系统设计方法](core/13-system-design/README.md) | 190 |

**垂类层**：每个方向内部按目录编号顺序读。章节、分钟数、面试频率和前置章节见各方向索引页。

| 方向 | 索引 | 前置章节 | 章数 | 小时 |
|---|---|---|---|---|
| training | [training/README.md](tracks/training/README.md) | core/01、11、12、09 | 10 | 31.2 |
| harness | [harness/README.md](tracks/harness/README.md) | core/02、03、04、09 | 8 | 22.9 |
| evaluation | [evaluation/README.md](tracks/evaluation/README.md) | core/02、09 | 6 | 16 |
| inference | [inference/README.md](tracks/inference/README.md) | core/01 | 8 | 22 |

## 四个垂类方向

按招聘需求的证据强弱排列。证据来源和统计口径见 [方向调研](tracks/README.md)。

| 方向 | 典型岗位 | 面试重点 | 证据 |
|---|---|---|---|
| [training](tracks/training/README.md) | Agent 后训练、Agentic RL、中训练数据 | 轨迹数据、GRPO 系、多轮 RL、reward / verifier、环境与用户模拟器、MoE 训练、长上下文训练 | 最强 |
| [harness](tracks/harness/README.md) | Agent Harness / Runtime / Infra、Coding / Computer-Use Agent | Loop 与 Harness 边界、上下文压缩、沙箱权限、网关与可靠性、Coding 与 Computer-Use、多 Agent 运行时 | 强 |
| [evaluation](tracks/evaluation/README.md) | Agent 评测；所有 Agent 岗的高频题 | 评测设计、LLM-as-Judge、轨迹评测、回归门禁 | 强 |
| [inference](tracks/inference/README.md) | 模型公司的 Agent 岗、端侧 Agent 岗的加考 | KV Cache、显存估算、PD 分离、量化、前缀缓存、MoE 与专家并行、长上下文推理、端侧部署 | 中（作为配套） |

各方向的章节列表和前置要求在对应的索引页和 `track.json` 里。学习教练 skill 会按你选的方向自动排顺序。

**怎么选**：

- 目标是“Agent 应用算法”这类综合岗：training 或 harness 选一个做主方向，再加 evaluation。
- 目标是模型公司：training 为主，加 inference。
- 目标是终端厂商或端侧 Agent：harness 为主，加 inference。

## 其他目录

- [design/](design/README.md)：系统设计整题，8 道，每道带评分要点和追问题。
- [coding/](coding/README.md)：手撕题，模型侧和工程侧。
- [papers/](papers/README.md)：论文精读，只作阅读材料，不出题。
- [method/](method/README.md)：面试方法，包括答题框架、项目讲法、行为题、模拟与复盘、简历与选项目、AI 辅助编程轮，以及项目追问链库。

## 内容状态

| 部分 | 数量 | 题数 | 说明 |
|---|---|---|---|
| 通用层 | 16 章 | 174 | 所有方向都要学 |
| training | 10 章 | 103 | |
| harness | 8 章 | 93 | |
| evaluation | 6 章 | 64 | |
| inference | 8 章 | 75 | |
| [系统设计整题](design/README.md) | 8 道 | 63 道追问题 | 每道带评分要点，学习教练按方向排进计划 |
| [手撕题](coding/README.md) | 34 道 | 34 | 模型侧 24 道，工程侧 10 道 |
| [论文精读](papers/README.md) | 13 篇 | 不出题 | 从相关章节的资料列表链接过来 |
| [面试方法](method/README.md) | 6 篇，另有项目追问链库 | 不出题 | 示例都是虚构的；追问链供学习教练的 project 模式使用 |

知识章按技术文档标准写：原理从定义推导，配可运行的最小实现（只用标准库和 numpy，结尾用 assert 验证正文的结论或数字）、数值例子、常见坑（现象、原因、排查、处理）和对比取舍。每章约 600–1400 行，按一般水平估计学完全部知识章约 139 小时（不含复习）。

可信度方面能保证的是：每条结论都给出出处，引用论文时写到章节或图表编号；变化快的官方文档（SDK、协议、价格）标注了查阅日期；跨章共用的数字（如 H100 带宽、KV Cache 大小）由 `tools/check_facts.py` 机器检查是否一致，正文代码由 `tools/run_snippets.py` 逐段运行。脚本不检查内容是否与原文一致，仍可能有错。发现错误或过时内容，欢迎按 [CONTRIBUTING](../CONTRIBUTING.md) 提交修正。
