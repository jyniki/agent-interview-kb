# 模拟面试与复盘

> 面试方法 · 阅读材料 · 约 35 分钟 · 返回 [索引](README.md)

## 1 怎样复盘一场没有提示的连续追问

一次模拟面试中，候选人能写出缓存命中率，却无法解释为什么命中率上升后总费用仍然增加。复盘时要记录原问题、第一次遗漏的条件和当时的回答。下一次换一组读写价格，检查候选人能否独立推导费用。

模拟过程中先完成作答，再统一查看评分依据。复盘时将知识空缺、题意误读和表达不清分开记录，分别安排补读、重算或限时口述。

## 2 三种练习的区别

| | 日常练题 | 模拟面试 | 系统设计练习 |
|---|---|---|---|
| skill 流程 | [drill.md](../../skills/interview-coach/references/drill.md) | [mock.md](../../skills/interview-coach/references/mock.md) | [design.md](../../skills/interview-coach/references/design.md) |
| 组卷命令 | `coach.py next` | `coach.py mock` | `coach.py mock --design` |
| 题量 | 每次若干题 | 默认 6 题，30-45 分钟 | 1 道整题，一般 45 分钟 |
| 反馈时机 | 每题答完立刻打分 | 全部问完统一复盘 | 讲完后按评分要点打分 |
| 中途提示 | 答不上时指出缺的点 | 不提示，追问后继续 | 澄清阶段按题目假设回答，其余不提示 |
| 记分方式 | `record <题号> <得分>` | `record <题号> <得分> --mock <场次>` | 设计题本身不单独记分 |
| 适合阶段 | 学完一章后 | 需要检验连续作答时 | 学完 [core/13](../domains/applications/system-design/README.md) 后 |

## 3 怎样组织一次模拟面试

告诉教练你想练的方向和可用时间。回答第一题后，先听下一问。到整场结束时，再对照每题的评分依据。这样可以看出，第一次回答漏掉的条件，自己能否在没有提示的情况下补全。

在命令行中可以独立组卷、自己计时并记录成绩。下面从工程与运行时方向抽取六题。组卷后保存返回的 `session`，打分和复盘都使用同一个场次标识。

```bash
python3 skills/interview-coach/scripts/coach.py mock --track harness -n 6 --json
```

具体操作见[组卷与复盘](../../skills/interview-coach/references/mock.md)。准备白板设计时，任选一道[系统设计整题](../design/README.md)，先独立讲完整个方案，再按题末的维度逐项检查。

## 4 一次完整模拟面试的复盘记录

以下为虚构示例。用户主方向是 harness，组卷 6 题，用时约 40 分钟。以下记录把题号、得分和卡住的追问放在一起，便于回到对应的技术小节。

### 4.1 逐题复盘

**第 1 题** [harness-tool-004](../domains/tools/tool-orchestration/questions.md#harness-tool-004-工具调用超时了能不能直接重试) 工具调用超时了，能不能直接重试

| 项 | 内容 |
|---|---|
| 得分 | 2 |
| 答得好的一点 | 第一句就说“不一定，超时不等于没执行”，并分开讲了只读和写操作 |
| 最该改的一点 | 首次发起写入前把操作意图、参数和幂等键一起持久化。重规划可能改变步骤号，不能只凭步骤号认定是同一次业务操作。 |
| 卡住的追问 | 无；追问“重试放在哪一层”接住了 |
| 原文位置 | [harness/04 第 6 节](../domains/tools/tool-orchestration/README.md#6-超时重试与幂等) |

**第 2 题** [harness-loop-003](../domains/runtime/loop-and-harness/questions.md#harness-loop-003-agent-什么时候该停为什么不能只靠模型说完成) Agent 什么时候该停，为什么不能只靠模型说“完成”

| 项 | 内容 |
|---|---|
| 得分 | 1 |
| 答得好的一点 | 列出了步数、token、墙钟时间、用户取消四个条件 |
| 最该改的一点 | 没讲“彼此独立”：计数和计时要在服务端，不能让模型自己报告用了几步 |
| 卡住的追问 | “循环检测怎么做？”只说了“看是不是重复”，没说同一工具加规范化参数的哈希 |
| 原文位置 | [harness/01 第 5 节](../domains/runtime/loop-and-harness/README.md#5-终止条件)、[第 7.1 节](../domains/runtime/loop-and-harness/README.md#71-检测规则怎么写) |

**第 3 题** [harness-trace-003](../domains/services/tracing-replay/questions.md#harness-trace-003-线上-bad-case-重跑复现不了怎么办) 线上 bad case 重跑复现不了，怎么办

| 项 | 内容 |
|---|---|
| 得分 | 0 |
| 答得好的一点 | 说出了“temperature 为 0 也不完全确定” |
| 最该改的一点 | 主答案是“多跑几次看看”，方向错。应该先用记录做确定性重放：模型输出和工具结果都从日志注入，只重跑 Harness 代码 |
| 卡住的追问 | “重放时工具调用怎么处理？”没答上；要点是全部走桩，有副作用的工具绝不能真执行 |
| 原文位置 | [harness/06 第 6 节](../domains/services/tracing-replay/README.md#6-回放与复现线上问题) |

**第 4 题** [core-safety-003](../domains/governance/safety-reliability/questions.md#core-safety-003-怎么为-agent-设计工具权限) 怎么为 Agent 设计工具权限

| 项 | 内容 |
|---|---|
| 得分 | 2 |
| 答得好的一点 | 讲了“授权由下游执行，不由模型判断”，并给出原因：模型可能被注入 |
| 最该改的一点 | 功能、权限、自主三个方面讲得有点散，可以用这三个词开头，结构更清楚 |
| 卡住的追问 | 无 |
| 原文位置 | [core/10 第 4 节](../domains/governance/safety-reliability/README.md#4-工具权限与最小授权) |

**第 5 题** [core-eval-004](../domains/evaluation/evaluation/questions.md#core-eval-004-passk-和-passk-有什么区别各自什么时候用) pass@k 和 pass^k 有什么区别，各自什么时候用

| 项 | 内容 |
|---|---|
| 得分 | 1 |
| 答得好的一点 | 定义和单调性说对了，主动提到 k 等于 1 时两者相同 |
| 最该改的一点 | 追问估计方法时，说“用平均成功率求 k 次方”，这是易错点 |
| 卡住的追问 | “为什么不直接用 c/n 的 k 次方？”单题 n=5、c=3、k=3 时，直接立方得 0.216，不放回抽取的组合估计为 0.1。跨题时还要逐题估计再平均。 |
| 原文位置 | [core/09 第 5.2 节](../domains/evaluation/evaluation/README.md#52-无偏估计为什么是组合数) |

**第 6 题** [core-agent-002](../domains/runtime/agent-architecture/questions.md#core-agent-002-agent-和-workflow-怎么选) Agent 和 Workflow 怎么选

| 项 | 内容 |
|---|---|
| 得分 | 2 |
| 答得好的一点 | 区分了可以提前确定步骤的任务和依赖中间证据的任务，并举出项目里的路由实例 |
| 最该改的一点 | 讲了 40 秒背景才到结论，第一句可以直接说标准 |
| 卡住的追问 | 无 |
| 原文位置 | [core/02 第 2.3 节](../domains/runtime/agent-architecture/README.md#23-workflow-与-agent-的边界) |

### 4.2 记录命令

复盘时 skill 对每题运行一次 `record`，`--mock` 写这场的场次标识（`mock` 组卷时给出），`--note` 写卡住的点：

```bash
python3 <skill目录>/scripts/coach.py record harness-tool-004 2 --mock 2026-12-06
python3 <skill目录>/scripts/coach.py record harness-loop-003 1 --mock 2026-12-06 --note "卡在：循环检测规则"
python3 <skill目录>/scripts/coach.py record harness-trace-003 0 --mock 2026-12-06 --note "卡在：确定性重放，工具走桩"
python3 <skill目录>/scripts/coach.py record core-safety-003 2 --mock 2026-12-06
python3 <skill目录>/scripts/coach.py record core-eval-004 1 --mock 2026-12-06 --note "卡在：按题无偏估计"
python3 <skill目录>/scripts/coach.py record core-agent-002 2 --mock 2026-12-06
```

按 [scoring.md](../../skills/interview-coach/references/scoring.md) 的排期，0 分的题第二天复习，1 分的 3 天后，2 分的间隔翻倍（最少 2 天）。

### 4.3 整体评价

| 项 | 内容 |
|---|---|
| 稳的 | 工具权限和重试这类“规则清楚”的题，能结论先行、接住一层追问 |
| 弱的 | 可观测和复现（第 3 题），以及评测里的统计估计（第 5 题） |
| 共同问题 | 追问到“具体怎么做”时容易停在原则，说不出规则或公式 |
| 下一周重点 | 读 harness/06 第 6 节后重答第 3 题；把 core/09 第 5 节的估计式子自己推一遍 |

整体评价不给“通过概率”，只说哪类稳、哪类弱和下周的复习重点。

### 4.4 读复盘的方法

- **先看 0 分题**。它说明方向错或核心概念错，优先级最高，第二天就会排进复习。
- **再看“卡住的追问”**。1 分题多半卡在追问，把这些追问抄进自己的错题本，下次练题时主动往这一层讲。
- **“最该改的一点”只改一处**。下次答同一题时，只盯这一处有没有改掉。一次想改五处，结果一处都没改。
- **满分题也可以改进表达。** 第 6 题已经讲清技术判断，下次把“步骤能否事先确定”放到开头，再用一个路由实例解释理由。

## 5 面后 30 分钟内做什么

按优先级排。前两项最重要，最好在离开面试现场后马上做。

| 顺序 | 做什么 | 用时 |
|---|---|---|
| 1 | 按顺序写下被问到的每道题和追问，先不管自己答得怎样 | 10 分钟 |
| 2 | 每道题后面补一句“我当时怎么答的”，标出卡住的位置 | 10 分钟 |
| 3 | 给每道题自评 0/1/2，标准同 [scoring.md](../../skills/interview-coach/references/scoring.md) | 3 分钟 |
| 4 | 记下项目和行为题环节被追问的点，更新 [02](02-project-pitch.md) 的追问答案和 [03](03-behavioral.md) 的故事库 | 5 分钟 |
| 5 | 记下面试官对哪部分特别感兴趣，下一轮可能继续问 | 2 分钟 |

这一步不查资料、不纠结答对没有，只记录。查资料和练习放到当天晚些时候，用 skill 的复盘流程做。

### 5.1 逐项示例

以下为虚构示例：一场 45 分钟的技术一面，面完在路上用手机记。

**第 1 项：题目和追问，按顺序**

```text
1. 介绍项目（2 分钟版）
   追问：独立关单率怎么算的；为什么不用多 Agent
2. GRPO 和 PPO 的核心区别
   追问：组内均值为什么能当基线；G 取多少
3. 工具调用超时能不能重试
   追问：幂等键怎么生成
4. 设计：给 IT 工单助手做评测方案（口头 10 分钟）
5. 行为题：方案被否决的经历
   追问：后来组长怎么评价
```

记法：只写题目和追问的原意，不用逐字；顺序比措辞重要。想不起的追问空着，不要补。

**第 2 项：我当时怎么答，卡在哪**

```text
1. 口径答上了；多 Agent 答得含糊，只说“没必要”，没说依赖强、要共享上下文  ← 卡
2. 区别答上；基线那层只说“减方差”，没说留一均值乘常数                    ← 卡
3. 答上，幂等键说了 Task ID 加步骤号
4. 讲了离线评测集和评委，没讲灰度指标和回滚                              ← 卡
5. 故事讲完；组长怎么评价没准备，说了记不清原话，只说结论被采纳了
```

记法：每题一行，卡住的地方标出来。记不清就写记不清。

**第 3 项：自评**

```text
1: 1   2: 1   3: 2   4: 1   5: 2
```

记法：拿不准在 1 和 2 之间时给 1，和 scoring.md 一致。

**第 4 项：项目和行为题被追问的点**

```text
- 项目：“为什么不用多 Agent”要写进 02 的追问答案，理由是步骤强依赖、拆开只多交接
- 行为：故事 A 的卡片补一行“组长的反应：记不清原话，确定的是同意了只读重试”
```

**第 5 项：面试官的关注点**

```text
- 对评测问得最多（项目口径、设计题都绕回评测），下一轮可能继续问灰度和上线
```

### 5.2 当天晚些时候：用学习教练记录

对 skill 说“面试复盘”。它按 [debrief.md](../../skills/interview-coach/references/debrief.md) 的流程，一次问一个问题，把题目对到知识库里。接上面的例子：

```bash
python3 <skill目录>/scripts/coach.py debrief --qid train-grpo-001 --score 1 --company "某公司一面" --note "被追问组内均值为什么是合法基线"
python3 <skill目录>/scripts/coach.py debrief --qid harness-tool-004 --score 2 --company "某公司一面"
python3 <skill目录>/scripts/coach.py debrief --text "给 IT 工单助手设计评测方案，包括离线、灰度和上线" --score 1 --company "某公司一面" --note "没讲灰度指标和回滚"
```

- `--qid` 和 `--text` 二选一。`--score` 默认 1，`--company` 只存在本地。
- 知识库里有对应题：用 `--qid` 记下，这题标为优先，第二天复习，排在当天最前，直到答到 2 分。
- 知识库里没有：用 `--text` 记下题目原文，脚本生成 `custom-` 开头的题号，复习时和 skill 一起整理要点。上面第三条的题和 [eval-design-006](../domains/evaluation/eval-design/questions.md) 接近，但范围更宽，所以记成自定义题。
- 项目和行为题不进 `debrief`，更新到你本地的项目稿和故事库。
- 记完后，挑一两道答得最差的，立刻按 [drill.md](../../skills/interview-coach/references/drill.md) 练一遍。

公司名和轮次信息只存在本地的 `$AIKB_HOME`，不进仓库。如果某道题有通用价值，可以去掉公司和个人信息后按 [CONTRIBUTING.md](../../CONTRIBUTING.md) 贡献回来。

不要根据一次面试推断“这家公司一定会问什么”。一次面试只是一个样本。

## 6 复盘记录模板

存在本地，每场面试一份。以下为虚构示例的填法。

```markdown
# 复盘：<日期> <轮次，如“一面”>

## 技术题
| # | 题目和追问 | 我当时怎么答 | 卡在哪 | 自评 | 对应题号 |
|---|---|---|---|---|---|
| 1 | GRPO 和 PPO 区别；追问组内均值为什么能当基线 | 区别说对了，基线只说了减方差 | 追问 1 | 1 | train-grpo-001 |
| 2 | 工具超时能不能重试；追问幂等键 | 答上了 | — | 2 | harness-tool-004 |
| 3 | 设计 IT 工单助手的评测 | 讲了离线评测，没讲灰度和回滚 | 评测上线 | 1 | custom-001 |

## 项目追问
- 被问：关单率口径。答上了。
- 被问：为什么不用多 Agent。答得含糊，要补。

## 行为题
- 问：技术方案被否决。用了故事 A，追问“后来组长怎么评价”，如实说了记不清原话。

## 面试官关注点
- 对评测问得最多。

## 下一步
- [ ] 今天：train-grpo-001 重练一遍
- [ ] 本周：补项目里“为什么不用多 Agent”的回答
```

## 7 怎样判断下一次练习有没有进步

组卷会优先抽取尚未练过或得分偏低的题。两次模拟抽到的问题不同，直接比较总分容易把难度变化当成能力变化。保留第一次没答出的条件，再换一个业务场景复测。例如，上次漏掉了“调用超时后结果未知”，下次可以追问“报表发送超时，能立即重发吗？”，检查自己能否主动提出核对交付记录和去重条件。

复盘时区分首次独立作答和获得提示后的回答。具体记分与复习间隔见[评分规则](../../skills/interview-coach/references/scoring.md)。
