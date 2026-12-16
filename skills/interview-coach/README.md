# 学习教练使用指南

[返回知识库](../../README.md) · [模拟面试示例](../../kb/method/04-mock-and-debrief.md) · [项目追问](../../kb/method/project-chains.md)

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

如果想持续复习，首次使用时设置方向和每天可用的分钟数。下例以训练为主、评测为辅，也可选 `harness` 或 `inference`。已有计划的读者可以直接运行 `today`。

```bash
python3 skills/interview-coach/scripts/coach.py init --tracks training,evaluation --daily-minutes 90
python3 skills/interview-coach/scripts/coach.py plan
python3 skills/interview-coach/scripts/coach.py today
```

使用脚本时由你自己打分。若刚才答出了重复预约的风险，却没说清何时能安全重试，可以记 1 分。完整独立回答记 2 分，看过答案后才会记 0 分。用到提示时加 `--assisted`。

```bash
python3 skills/interview-coach/scripts/coach.py record harness-ctx-004 1
python3 skills/interview-coach/scripts/coach.py stats
```

记分后会显示下次复习日期。记错可用 `undo harness-ctx-004` 撤销这道题最近一次作答。学完通用层第 2 章后，可用 `learned core/02` 将本章题目加入复习队列，用 `next --chapter core/02` 抽题。简写和完整章节 ID 共用同一份学习记录。面试日期已确定时，可在 `init` 末尾加 `--interview YYYY-MM-DD`，将日期替换为实际面试日。全部参数见 `python3 skills/interview-coach/scripts/coach.py --help`。

### 项目深挖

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
