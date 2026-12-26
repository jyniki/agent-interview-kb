# Agent 系统原理与面试实践

面向学习 Agent 技术、准备工程与算法面试的开发者。全库有 50 个知识章节和 9 道系统设计整题。题库共 644 道题，包括 542 道知识题、68 道设计追问和 34 道编程题。

**[15 分钟面试自测](kb/paths/self-test.md) · [技术总览](kb/overview.md) · [学习路径](kb/paths/README.md) · [项目解析与技术选型](kb/practice/README.md) · [学习教练](skills/interview-coach/README.md)**

## 选一个专题开始练习

按[技术领域](kb/overview.md#技术领域)查找原理和同目录下的配套题，或在[项目索引](kb/practice/README.md#项目索引)按需求选择实现。先口述答案，再展开题目下方的要点和追问。遇到没讲清的条件，点答案里的正文链接，回到对应的推导或工程案例。

| 面试问题 | 技术讲解 | 配套题目 |
|---|---|---|
| 一条执行轨迹能说明控制权在模型手里吗？ | [Agent 与工作流](kb/domains/runtime/agent-architecture/README.md) | [架构选型](kb/domains/runtime/agent-architecture/questions.md#core-agent-002-agent-和-workflow-怎么选) |
| 模型提出工具调用后，谁检查参数，谁执行？ | [工具、MCP 与 Skills](kb/domains/tools/tool-use-mcp/README.md) | [工具调用](kb/domains/tools/tool-use-mcp/questions.md) |
| 对话里出现过的要求，为什么这一轮没生效？ | [上下文装配](kb/domains/context/prompt-context/README.md) | [上下文预算与冲突](kb/domains/context/prompt-context/questions.md) |
| RAG 引用了错误的段落，怎么定位原因？ | [检索、重排与生成](kb/domains/data/rag-search/README.md) | [RAG 评测](kb/domains/data/rag-search/questions.md#core-rag-007-怎么评测一个-rag-系统) |
| 模型说任务完成了，系统还要检查什么？ | [执行循环与 Harness](kb/domains/runtime/loop-and-harness/README.md) | [终止条件](kb/domains/runtime/loop-and-harness/questions.md#harness-loop-003-agent-什么时候该停为什么不能只靠模型说完成) |

[按技术领域找章节和题目](kb/overview.md#技术领域) · [按岗位备考](kb/paths/README.md#按岗位备考) · [基础课程与习题](kb/paths/core.md) · [论文精读](kb/papers/README.md) · [基础模型配置与显存估算](https://github.com/jyniki/awesome-base-llm)

## 按面试环节训练

| 环节 | 练习方式 |
|---|---|
| 岗位专业题 | 选[运行时工程](kb/paths/harness.md)、[后训练](kb/paths/training.md)、[评测](kb/paths/evaluation.md)或[推理部署](kb/paths/inference.md)，按章节做题 |
| 技术选型 | 从[项目索引](kb/practice/README.md)选一组方案，例如 [OpenClaw 与 Hermes Agent](kb/practice/personal-agents/README.md)。给出同一项需求，比较接入成本、状态归属和切换代价 |
| 系统设计 | 从[九道设计题](kb/design/README.md)中选一道，先画架构再看评分表。也可以直接练 [Coding Agent 设计追问](kb/design/02-coding-agent/questions.md) |
| 编程 | 从[题目清单](kb/coding/README.md)选择算法或工程题，独立实现后对照[解法和边界条件](kb/coding/questions.md) |
| 项目深挖 | 用[项目介绍](kb/method/02-project-pitch.md)说明目标和个人决策，再按[连续追问](kb/method/project-chains.md)练习方案比较、指标和失败分析 |
| 模拟面试 | 按[组卷与复盘方法](kb/method/04-mock-and-debrief.md)完成一轮口试，集中复习遗漏的条件 |

![Agent 技术全景。十二个领域按执行、数据、服务、模型和验证职责组织。](assets/atlas.svg)

## 使用学习教练

直接阅读网页就能试答。教练将进度和作答记录保存在仓库外的[个人数据目录](skills/interview-coach/README.md#你的数据在哪)。需要持续练习时，可以让教练按可用时间排课，记录哪道题漏了什么条件，到期后再抽出来练习。

| 想试什么 | 可以这样问 | 查看示例 |
|---|---|---|
| 制定计划 | 每天有一小时，主攻运行时，今天读到哪里？ | [首章怎样分到五天](skills/interview-coach/README.md#安排每天的学习) |
| 复习错题 | 昨天那道超时题，再考我一次。 | [得分如何改变复习日期](skills/interview-coach/README.md#复习昨天的错题) |
| 模拟面试 | 组四道工程题，一次一问，最后再评分。 | [查看四题复盘](skills/interview-coach/README.md#完成一场模拟面试) |
| 技术选型 | 用 Hindsight 和 Mem0 考我，重点问偏好变更后怎样避免召回旧记录。 | [公开项目架构与选型](skills/interview-coach/README.md#公开项目架构与选型) |
| 项目追问 | 我的检索系统命中了 32 道题，接着追问我。 | [从指标追问到方案取舍](skills/interview-coach/README.md#项目深挖) |

![虚构演示。复习时根据当天的实际得分重新计算下一次到期日。](assets/coach-review.svg)

下载仓库后，用 Python 3.10 或更高版本在根目录运行以下命令。首次使用可直接做五题诊断或按章节组卷。查阅单题时，先看题面，再加 `--answer` 对照答案与追问。

```bash
python3 skills/interview-coach/scripts/coach.py practice memory
python3 skills/interview-coach/scripts/coach.py diagnose -n 5
python3 skills/interview-coach/scripts/coach.py mock --chapters core/04,harness/01 -n 4
python3 skills/interview-coach/scripts/coach.py show core-agent-002
python3 skills/interview-coach/scripts/coach.py show core-agent-002 --answer
```

[安装与使用](skills/interview-coach/README.md) · [个人记录的位置](skills/interview-coach/README.md#你的数据在哪) · [贡献指南](CONTRIBUTING.md)

## 许可

- 正文和配图（`kb/` 下的知识章、题目、设计题、论文精读、面试方法、手撕题清单，以及 `kb/` 和根目录 `assets/` 下的 SVG 图）：[CC BY-SA 4.0](LICENSE-content)。
- 代码：[MIT](LICENSE)。包括 `skills/`、`tools/`、`tests/` 下的脚本，`kb/` 正文里的代码块，以及 `kb/coding/solutions/*.py`。
