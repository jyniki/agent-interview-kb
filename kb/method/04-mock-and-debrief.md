# 模拟面试与复盘

> 面试方法 · 阅读材料 · 约 35 分钟 · 返回 [索引](README.md)

## 1 这一篇解决什么问题

刷题练的是单个知识点。真实面试是连续追问、不给提示、有时间压力。两者之间差一步：模拟面试。

面完之后，被问到的题是最有价值的复习材料。不及时记下来，一两天就忘了一半。

读完你应该能：用学习教练 skill 组织一次模拟面试和一次真实面试复盘；看懂复盘输出的每一栏并据此安排复习；面后 30 分钟内按清单逐项记录。

## 2 三种练习的区别

| | 日常练题 | 模拟面试 | 系统设计练习 |
|---|---|---|---|
| skill 流程 | [drill.md](../../skills/interview-coach/references/drill.md) | [mock.md](../../skills/interview-coach/references/mock.md) | [design.md](../../skills/interview-coach/references/design.md) |
| 组卷命令 | `coach.py next` | `coach.py mock` | `coach.py mock --design` |
| 题量 | 每次若干题 | 默认 6 题，30-45 分钟 | 1 道整题，一般 45 分钟 |
| 反馈时机 | 每题答完立刻打分 | 全部问完统一复盘 | 讲完后按评分要点打分 |
| 中途提示 | 答不上时指出缺的点 | 没有，只说“好，下一题” | 澄清阶段按题目假设回答，其余不提示 |
| 记分来源 | `record` 默认 `--source drill` | `record --source mock` | 设计题本身不单独记分 |
| 适合阶段 | 学完一章后 | 通用层学完大半后，面试前每周一两次 | 学完 [core/13](../core/13-system-design/README.md) 后 |

日常练题时能拿到 2 分的题，模拟面试里常常掉到 1 分。原因是没有提示、要连续接追问。这个落差就是模拟面试要暴露的东西。

## 3 怎么用学习教练做模拟面试

对 skill 说“模拟面试”即可。它会按 [mock.md](../../skills/interview-coach/references/mock.md) 的流程走：

1. **组卷**：skill 运行下面的命令。不指定 `--track` 时用画像里的主方向，可选 `training`、`harness`、`evaluation`、`inference`；`-n` 是题数，默认 6。

   ```bash
   python3 <skill目录>/scripts/coach.py mock --track harness -n 6 --json
   ```

   脚本优先选没练过和上次得分低的题，难度高的在前；大约一半来自该方向章节，其余来自通用层。
2. **开场**：告诉你题数和时长。请你用语音作答、自己计时。
3. **提问**：一次一题，答完从追问链里选 1-2 个继续追问，追到你答不上或答完为止。中途不评价。
4. **复盘**：逐题打 0/1/2 分，指出答得好的一点、最该改的一点、卡住的追问和原文位置，并对每题运行 `coach.py record <题号> <得分> --source mock`。

几个使用建议：

- **用语音答**。打字会不自觉地组织得更整齐，和面试现场不一样。依据见第 8 节的“形式匹配”。
- **不要中途要答案**。要了这题记 0 分，规则见 [scoring.md](../../skills/interview-coach/references/scoring.md)。
- **评分和出题分开**。环境支持子 agent 时，skill 会把题目、评分参考和你的完整回答交给一个新的子 agent 评分，不给它面试官的判断。不支持时，它在复盘时逐题重新对照评分参考。
- **不看“通过概率”**。skill 不会给这种预测，模拟分数预测不了真实结果。
- **看完示范要重讲**。skill 给示范回答后，合上自己重讲一遍。背示范没有用。

系统设计整题，对 skill 说“系统设计题”，它会运行 `coach.py mock --design --track <方向> --json` 抽一道设计题，按 [design.md](../../skills/interview-coach/references/design.md) 走。框架见 [core/13 第 2 节](../core/13-system-design/README.md#2-六步框架)，这里不重复。

## 4 一次完整模拟面试的复盘记录

以下为虚构示例。用户主方向是 harness，组卷 6 题，用时约 40 分钟。逐题复盘按 [mock.md](../../skills/interview-coach/references/mock.md) 第 4 节的五项输出：题号、得分、答得好的一点、最该改的一点、卡住的追问与原文位置。

### 4.1 逐题复盘

**第 1 题** [harness-tool-004](../tracks/harness/04-tool-orchestration/questions.md#harness-tool-004-工具调用超时了能不能直接重试) 工具调用超时了，能不能直接重试

| 项 | 内容 |
|---|---|
| 得分 | 2 |
| 答得好的一点 | 第一句就说“不一定，超时不等于没执行”，并分开讲了只读和写操作 |
| 最该改的一点 | 幂等键怎么生成没说具体，可以补一句“用 Task ID 加步骤编号，崩溃恢复后同一步还是同一个键” |
| 卡住的追问 | 无；追问“重试放在哪一层”接住了 |
| 原文位置 | [harness/04 第 6 节](../tracks/harness/04-tool-orchestration/README.md#6-超时重试与幂等) |

**第 2 题** [harness-loop-003](../tracks/harness/01-loop-and-harness/questions.md#harness-loop-003-agent-什么时候该停为什么不能只靠模型说完成) Agent 什么时候该停，为什么不能只靠模型说“完成”

| 项 | 内容 |
|---|---|
| 得分 | 1 |
| 答得好的一点 | 列出了步数、token、墙钟时间、用户取消四个条件 |
| 最该改的一点 | 没讲“彼此独立”：计数和计时要在服务端，不能让模型自己报告用了几步 |
| 卡住的追问 | “循环检测怎么做？”只说了“看是不是重复”，没说同一工具加规范化参数的哈希 |
| 原文位置 | [harness/01 第 5 节](../tracks/harness/01-loop-and-harness/README.md#5-终止条件)、[第 7.1 节](../tracks/harness/01-loop-and-harness/README.md#71-检测规则怎么写) |

**第 3 题** [harness-trace-003](../tracks/harness/06-tracing-replay/questions.md#harness-trace-003-线上-bad-case-重跑复现不了怎么办) 线上 bad case 重跑复现不了，怎么办

| 项 | 内容 |
|---|---|
| 得分 | 0 |
| 答得好的一点 | 说出了“temperature 为 0 也不完全确定” |
| 最该改的一点 | 主答案是“多跑几次看看”，方向错。应该先用记录做确定性重放：模型输出和工具结果都从日志注入，只重跑 Harness 代码 |
| 卡住的追问 | “重放时工具调用怎么处理？”没答上；要点是全部走桩，有副作用的工具绝不能真执行 |
| 原文位置 | [harness/06 第 6 节](../tracks/harness/06-tracing-replay/README.md#6-回放与复现线上问题) |

**第 4 题** [core-safety-003](../core/10-safety-reliability/questions.md#core-safety-003-怎么为-agent-设计工具权限) 怎么为 Agent 设计工具权限

| 项 | 内容 |
|---|---|
| 得分 | 2 |
| 答得好的一点 | 讲了“授权由下游执行，不由模型判断”，并给出原因：模型可能被注入 |
| 最该改的一点 | 功能、权限、自主三个方面讲得有点散，可以用这三个词开头，结构更清楚 |
| 卡住的追问 | 无 |
| 原文位置 | [core/10 第 4 节](../core/10-safety-reliability/README.md#4-工具权限与最小授权) |

**第 5 题** [core-eval-004](../core/09-evaluation/questions.md#core-eval-004-passk-和-passk-有什么区别各自什么时候用) pass@k 和 pass^k 有什么区别，各自什么时候用

| 项 | 内容 |
|---|---|
| 得分 | 1 |
| 答得好的一点 | 定义和单调性说对了，主动提到 k 等于 1 时两者相同 |
| 最该改的一点 | 追问估计方法时，说“用平均成功率求 k 次方”，这是易错点 |
| 卡住的追问 | “为什么不直接用 c/n 的 k 次方？”要点是每题成功率不同，要按题用组合数做无偏估计再平均 |
| 原文位置 | [core/09 第 5.2 节](../core/09-evaluation/README.md#52-无偏估计为什么是组合数) |

**第 6 题** [core-agent-002](../core/02-agent-architecture/questions.md#core-agent-002-agent-和-workflow-怎么选) Agent 和 Workflow 怎么选

| 项 | 内容 |
|---|---|
| 得分 | 2 |
| 答得好的一点 | 第一句给出判断标准，并用自己项目里的路由结构举例 |
| 最该改的一点 | 讲了 40 秒背景才到结论，第一句可以直接说标准 |
| 卡住的追问 | 无 |
| 原文位置 | [core/02 第 2.3 节](../core/02-agent-architecture/README.md#23-workflow-与-agent-的边界) |

### 4.2 记录命令

复盘时 skill 对每题运行一次 `record`，`--note` 写卡住的点：

```bash
python3 <skill目录>/scripts/coach.py record harness-tool-004 2 --source mock
python3 <skill目录>/scripts/coach.py record harness-loop-003 1 --source mock --note "卡在：循环检测规则"
python3 <skill目录>/scripts/coach.py record harness-trace-003 0 --source mock --note "卡在：确定性重放，工具走桩"
python3 <skill目录>/scripts/coach.py record core-safety-003 2 --source mock
python3 <skill目录>/scripts/coach.py record core-eval-004 1 --source mock --note "卡在：按题无偏估计"
python3 <skill目录>/scripts/coach.py record core-agent-002 2 --source mock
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
- **2 分题也要看“最该改的一点”**。像第 6 题，分数满了，结论晚出现的习惯仍在，会在别的题上扣分。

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
- 知识库里没有：用 `--text` 记下题目原文，脚本生成 `custom-` 开头的题号，复习时和 skill 一起整理要点。上面第三条的题和 [eval-design-006](../tracks/evaluation/01-eval-design/questions.md) 接近，但范围更宽，所以记成自定义题。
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

## 7 怎么安排模拟的频率

| 阶段 | 模拟频率 | 每次之后 |
|---|---|---|
| 通用层学完大半 | 每周一次，`-n 6` | 只练 0 分题 |
| 面试前两周 | 每周两次，加一次系统设计 | 0 分和 1 分题都练；更新项目稿 |
| 两场真实面试之间 | 按需，重点模拟上一场的弱项方向 | 先做真实面试的复盘，再模拟 |

同一周里模拟分数忽高忽低很正常：组卷按“没练过和上次得分低”优先，每次抽到的题不同。看趋势时按章节看 `coach.py stats`，不要比较两次模拟的总分。

## 8 背后的研究

这套做法的依据如下。出处都打开核对过摘要。

| 做法 | 依据 |
|---|---|
| 闭卷回忆，不重读 | 用练习测试（检索练习）学过的内容，在急性压力下记忆没有受损；只重读的组出现了典型的压力性受损。Smith、Floerke、Thomas，*Retrieval practice protects memory against acute stress*，*Science*，2016，[doi:10.1126/science.aah5067](https://doi.org/10.1126/science.aah5067) |
| 用语音练口头面试 | 在真实中小学课堂中，检索练习的效应 g = 0.37，效应受练习和测试形式是否匹配等因素调节。Ruitenburg 等，*Educational Psychology Review*，2026，[doi:10.1007/s10648-026-10225-5](https://doi.org/10.1007/s10648-026-10225-5) |
| 刚入门多给提示，熟练后少给 | 专家逆转效应元分析（60 项实验，5924 人）：先验知识低的学习者在高辅助教学下学得更好（d = 0.505），先验知识高的在低辅助下学得更好（d = −0.428）。Tetzlaff、Simonsmeier、Peters、Brod，*Learning and Instruction*，2025，[doi:10.1016/j.learninstruc.2025.102142](https://doi.org/10.1016/j.learninstruc.2025.102142) |
| 不直接要答案 | 约一千名高中生的现场实验：练习时能直接用 GPT-4 的学生，撤掉 AI 后成绩比从没用过的学生低 17%；带“保护学习”提示的 AI tutor 基本消除了这个损失。Bastani 等，*PNAS*，2025，[doi:10.1073/pnas.2422633122](https://doi.org/10.1073/pnas.2422633122) |
| 多做模拟、降低现场紧张 | 面试焦虑和面试表现负相关。Schneider、Powell、Bonaccio，*International Journal of Selection and Assessment*，2019，[doi:10.1111/ijsa.12263](https://doi.org/10.1111/ijsa.12263) |

几点说明：

- Smith 等的研究对象是一般学习材料，不是面试。把它用到面试准备上是本库的推断。
- Ruitenburg 等研究的是中小学课堂。“形式匹配”是调节因素之一，原文没有单独给出口头和书面的对比数字。
- Bastani 等研究的是高中数学。它支持的结论是“练习时不要让 AI 直接给答案”，这也是 skill 作答前不给提示的原因。
- Schneider 等的摘要把“焦虑和面试表现负相关”作为已有结论引用，这篇研究本身检验的是焦虑和入职后工作表现的关系。它没有检验模拟面试能否降低焦虑。“多做模拟有助于降低紧张”是常见做法，不是这篇论文的结论。
- 复习间隔的具体阈值（几次达标、隔几天）是本项目的工程取舍，见 [scoring.md](../../skills/interview-coach/references/scoring.md)。

## 9 自测清单

- [ ] 说出日常练题和模拟面试在反馈时机和记分来源上的区别
- [ ] 完成一次 skill 组织的模拟面试，并用语音作答
- [ ] 拿到复盘后，按第 4.4 节的顺序读，把卡住的追问抄进错题本
- [ ] 下次面完，30 分钟内按第 5 节五项记完
- [ ] 用 `coach.py debrief` 记下至少一道真实面试题，知道 `--qid` 和 `--text` 什么时候用
- [ ] 说出“不直接要答案”的研究依据和它的适用范围
