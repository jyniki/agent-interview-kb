# 学习教练使用指南

[返回知识库](../../README.md) · [个性化计划](#安排每天的学习) · [错题复习](#复习昨天的错题) · [模拟面试](#完成一场模拟面试) · [架构与选型](#公开项目架构与选型) · [项目追问](#项目深挖)

以下演示用虚构数据运行教练脚本。配图节选了实际排期、题目、复习日期和成绩汇总。若只想试答，直接打开[五道面试自测题](../../kb/paths/self-test.md)即可。

## 安装

阅读和练题不需要安装。若想在本地保存练习记录，准备 Python 3.10 或更高版本即可。教练脚本只用标准库，运行知识章节和编程题里的数值示例还需 NumPy。

```bash
git clone https://github.com/jyniki/agent-interview-kb.git
cd agent-interview-kb
```

下载源码压缩包的读者可以直接进入解压后的目录。确认当前目录能看到 `kb/` 和 `skills/`，再按需选择[直接运行脚本](#不用-agent直接用脚本)或给常用的 Agent 安装教练。

下例在 macOS 或 Linux 中为 Claude Code 安装教练。使用其他工具时，按下表更换最后一个参数。

```bash
sh install.sh claude
```

| 参数 | 装到 | 适用 |
|---|---|---|
| `claude` | `~/.claude/skills/` | Claude Code |
| `codex` | `~/.agents/skills/` 和 `~/.codex/skills/` | Codex CLI，安装脚本同时建立这两个链接 |
| `dsh` | `~/.dsh/skills/` | dsh |

不传参数时，脚本会安装到表中的全部目录。链接指向当前仓库，移动或重新解压后需要重新运行安装命令。若只复制 `skills/interview-coach`，需将 `AIKB_KB` 指向含 `kb/` 的完整仓库根目录。

安装后可以说“我做检索，想补评测，每天能学 40 分钟”，也可以直接说“用我的项目练连续追问”或“来一场训练方向的模拟面试”。[学习教练](SKILL.md)提供完整的练习入口。

### 不用 agent，直接用脚本

查看服务领域的章节，或用 `--json` 取得对应题号。查目录无需建立学习画像。

```bash
python3 skills/interview-coach/scripts/coach.py topics --domain services --json
```

在仓库根目录运行下面的命令。即使还没有学习计划，也可以先试一道题。

```bash
python3 skills/interview-coach/scripts/coach.py show harness-ctx-004
```

口述完恢复方案，再查看要点、追问和正文位置。

```bash
python3 skills/interview-coach/scripts/coach.py show harness-ctx-004 --answer
```

## 安排每天的学习

如果每天只有 60 分钟，今天能读多少？下面选运行时工程 `harness` 为主方向，周日只复习。首次使用时运行 `init`，已有计划可直接运行 `today`。

```bash
python3 skills/interview-coach/scripts/coach.py init --tracks harness --daily-minutes 60
python3 skills/interview-coach/scripts/coach.py plan
python3 skills/interview-coach/scripts/coach.py today
```

以 2026 年 12 月 16 日开始的计划为例。首章[《Agent 架构与设计模式》](../../kb/domains/runtime/agent-architecture/README.md)预计 160 分钟。12 月 16–19 日每天分配 36 分钟，20 日只复习，21 日读完剩下的 16 分钟，再用 20 分钟开始下一章。首章共占 5 个学习日。

![计划示例。四天各读 36 分钟，周日复习，下一个学习日用 16 分钟完成首章并开始下一章。](../../assets/coach-plan.svg)

面试日期确定后，在 `init` 末尾加 `--interview YYYY-MM-DD`。已有画像可用 `profile set` 调整，再运行 `plan`。学完整章后用 `learned core/02` 把该章题目加入复习队列，再用 `next --chapter core/02` 抽题。

## 复习昨天的错题

在 12 月 16 日的阅读任务之外，另选一道[长任务超时题](../../kb/domains/services/durable-jobs/questions.md#harness-jobs-002-总限时-180-秒已花-110-秒还要留-35-秒验收能再跑一次-90-秒生成吗)。任务总限时 180 秒，已经用了 110 秒，必须给验收留下 35 秒。第二次生成还能用 90 秒吗？

先口述，再展开评分依据。只使用脚本时由你自己录分。下例假设第一次没有给验收留出时间，记 0 分。

```bash
python3 skills/interview-coach/scripts/coach.py show harness-jobs-002 --answer
python3 skills/interview-coach/scripts/coach.py record harness-jobs-002 0
```

![同一道超时题在 12 月 16 日记 0 分，17 日回到复习队列。第二次独立答对后，排到 19 日。](../../assets/coach-review.svg)

12 月 17 日，`today` 列出这道题，并注明“上次 0 分”。这次独立算出 `180 − 110 − 35 = 35` 秒，又说明了本地超时后远端可能仍在执行，记 2 分。脚本把下次复习排到 12 月 19 日。若只答出一部分，按[评分规则](references/scoring.md)记 1 分。得到提示时加 `--assisted`，记错可用 `undo harness-jobs-002` 撤销。

## 完成一场模拟面试

对教练说“给我四道运行时方向的题，一次问一道，全部答完再复盘”。没有学习画像也能组卷。按岗位选题时会优先从已学章节抽取，多个章节都有题时会尽量分散。只练工具和执行循环时，选用下面第二条命令。每次组卷都会生成独立的场次。

```bash
python3 skills/interview-coach/scripts/coach.py mock --track harness -n 4 --json
python3 skills/interview-coach/scripts/coach.py mock --chapters core/04,harness/01 -n 4 --json
```

这次演示使用另一份画像，已学 `harness/09`、`harness/10` 和 `core/02`。按岗位组卷时，前两题分别考查事件协议与长任务，接着是两道架构题。第三题选用企业知识库问答。若答“安排三个 Agent 分工”，可以继续追问“查一条年假制度时，每个角色分别解决了什么问题？”

![模拟面试四题依次得 1、2、0、1 分，总分 4/8。优先重答得 0 分的企业知识库架构题。](../../assets/coach-mock.svg)

演示者按顺序录入 1、2、0、1 分，`mock-report` 汇总得到 4/8。下面以第一题为例。请替换成此次组卷返回的场次和题号，按实际回答填写得分。逐题记录完，再查汇总。

```bash
session=2026-12-16
python3 skills/interview-coach/scripts/coach.py record harness-events-001 1 --mock "$session"
python3 skills/interview-coach/scripts/coach.py mock-report --session "$session"
```

报告中的“优先重答”按得分从低到高列出未得满分的题、记录的遗漏条件和正文位置。示例中先重答第三题。给出一次检索即可回答的场景，再说明遇到制度互相引用时怎样判断是否需要继续查询。[完整复盘示例](../../kb/method/04-mock-and-debrief.md)展示了如何定位遗漏的条件。

## 公开项目架构与选型

可以直接对教练说“用 pi 考我会话恢复，回答后继续追问”，或“让我比较 Hindsight 和 Mem0，重点看偏好更正”。练习范围来自[项目索引](../../kb/practice/README.md)，无需初始化。用命令练习时，先列出可选项目，再挑一种方式出题：

```bash
coach=skills/interview-coach/scripts/coach.py
python3 "$coach" practice
python3 "$coach" practice pi
python3 "$coach" practice memory
python3 "$coach" practice pi --compare deepseek-harness
```

项目名进入架构口试。分类名选取同类方案，只有一篇解析的分类直接练该项目。`--compare` 可指定同类中的两个项目。先独立作答，再用相同参数加 `--score` 选择下一步。例如讲清了 pi 的接入方式，但没说清会话如何恢复：

```bash
python3 "$coach" practice pi --score 1
```

- `0`：尚未理清机制。回到主讲小节，再做配套题。
- `1`：能说出主流程，尚未交代关键条件。回答项目追问，再对照实现。
- `2`：能解释机制和边界。改变约束或引入故障，说明怎样验证原判断。

`--score` 是本轮自评，只用于选择下一步，不会读写个人资料或计入成绩。题号来自项目引用的现有题库。要记录配套题的成绩，实际答完那道题再用 `record`。

## 项目深挖

先选一条[项目追问链](../../kb/method/project-chains.md)。例如，练检索时先说清楚检索链路、怎样评测和自己负责哪一段。教练根据回答逐层追问，复盘时指出第一个缺少证据的判断。

只靠口述就能开始。下面用一个虚构的手册问答项目示范如何保存练习材料。每个字段只记录你确认过的内容。若要在本机试跑示例，请给 `AIKB_HOME` 指定独立的练习目录。

```bash
coach=skills/interview-coach/scripts/coach.py
python3 "$coach" project add handbook
python3 "$coach" project set handbook --field 工具与数据 --value '产品手册，关键词与向量检索' --source interview --confirmed
python3 "$coach" project set handbook --field 离线评测 --value '40 题中 32 题命中必要证据' --basis '虚构题集，每题一条必要证据，取融合前十' --source interview --confirmed
python3 "$coach" project set handbook --field 我的部分 --value '按文本块编号定位重排损失' --source interview --confirmed
python3 "$coach" project drill handbook --group rag
```

这份记录选中 `chain-rag-01`。40 道题中有 32 道在融合前十命中必要证据，命中率为 80%。它不能直接回答模型最终答对多少题。可以用下面 4 层问题练习怎样解释这个差别。

![手册问答的四层追问，从混合检索链路、命中口径、失败归因一直问到双路检索的收益。](../../assets/coach-project.svg)

[项目材料的使用与记录](references/project.md)说明如何选择性地使用简历或本地代码、更新字段和记录复盘。练习评分与复习间隔见[评分规则](references/scoring.md)。

## 你的数据在哪

脚本默认将个人数据写到 `~/.agent-interview-kb/`。可用 `AIKB_HOME` 指定其他目录。若目录解析后指向知识库内部，脚本会在写入前退出。已有数据留在原处，先将其移到仓库外，再把 `AIKB_HOME` 指向新位置。

| 文件 | 内容 |
|---|---|
| `profile.json` | 目标方向、每天时长、面试日期、强弱项 |
| `plan.json` | 新学计划 |
| `events.jsonl` | 事件日志：学完章节、作答、面试题、模拟场次和项目追问记录 |
| `projects/` | 确认的项目事实、来源、简历和代码目录的路径及版本信息 |

脚本中显示的文件路径、导出的备份和周报可能包含个人信息。公开提问时，请只附题号、复现步骤和脱敏后的报错。

每道题的复习状态不单独保存，每次运行都从 `events.jsonl` 按日期重放算出。记错了用 `coach.py undo` 撤销，补记前几天的作答加 `--date`，排期都会自动重算。

![interview-coach 的数据流：写入命令追加事件，replay 按日期重放算出复习状态，只读命令从重放结果出发](../../assets/coach-dataflow.svg)

不同版本可以用 `AIKB_HOME` 指定独立目录。本版根据当前章节和题号读取记录，不自动改写旧数据。
