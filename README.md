# agent-interview-kb

Agent 算法工程师面试知识库，附带一个学习教练 Agent Skill。

> 许可：正文以 [CC BY-SA 4.0](LICENSE-content) 发布；代码以 [MIT](LICENSE) 发布，包括 `kb/` 里的代码块和 `kb/coding/solutions/*.py`。详见文末[许可](#许可)。

- **知识库**：通用层 + 四个垂类方向，加系统设计整题、手撕题、论文精读和面试方法。四个方向是后训练与 Agentic RL、Runtime 与 Harness、Agent 评测、推理与部署，按招聘需求调研确定，依据见 [kb/tracks/README.md](kb/tracks/README.md)。每章有知识正文和固定格式的面试题。
- **学习教练 skill `interview-coach`**：装进你自己的 agent（Claude Code、Codex 等支持 Agent Skills 的工具），它会按你的方向和时间定制学习计划，每天给出当天任务，闭卷提问、按评分参考打分，并按掌握程度安排复习。

> **内容状态**：47 个知识章节（通用层 16 章，四个方向 31 章），另有系统设计整题、手撕题、论文精读和面试方法，共 573 道题。每个知识章都写成技术文档：从定义推导、可运行的最小实现、数值例子和常见坑。正文里的 Python 代码块和手撕题参考实现由脚本逐段运行验证。各部分数量见[知识地图](kb/00-roadmap.md#内容状态)。欢迎[贡献](CONTRIBUTING.md)。

从这里开始：先看下图了解仓库组成，再按[从哪开始](#从哪开始)选一条路径。

![agent-interview-kb 的组成：通用层、四个垂类方向、设计题、手撕题、论文、方法，以及学习教练 skill 和仓库外的个人数据](assets/overview.svg)

## 适合谁

准备以下岗位面试的人：

| 方向 | 岗位 |
|---|---|
| `training` | Agent 后训练、Agentic RL、中训练数据 |
| `harness` | Agent Harness / Runtime / Infra、Coding / Computer-Use Agent |
| `evaluation` | Agent 评测；所有 Agent 岗的高频题 |
| `inference` | 模型公司和端侧 Agent 岗加考的推理与部署知识 |

“Agent 应用算法”这类综合岗，一般选 training 或 harness 做主方向，再加 evaluation。不熟悉的词见下面的[术语速查](#术语速查)。

## 术语速查

本库常用词的一句话解释。题目里的统一叫法（评委、评分器、试次等）见 [CONTRIBUTING 的术语表](CONTRIBUTING.md#术语)。

| 词 | 意思 | 详见 |
|---|---|---|
| Agent Loop | 模型调用工具、读结果、再决定下一步的循环 | [core/02](kb/core/02-agent-architecture/README.md) |
| Harness | 包在 Agent Loop 外面的工程层：上下文装配、预算与终止、权限审批、错误恢复、Trace | [harness/01](kb/tracks/harness/01-loop-and-harness/README.md) |
| Runtime | 让 Agent 长时间、多实例可靠运行的系统：调度、状态持久化、断点续跑、多 Agent 交接 | [harness/08](kb/tracks/harness/08-multi-agent-runtime/README.md) |
| Agentic RL | 让模型在多轮、带工具调用的环境里做强化学习，奖励看整条轨迹的结果 | [training/04](kb/tracks/training/04-agentic-rl/README.md) |
| 中训练（Midtrain） | 预训练和后训练之间，用领域或 Agent 轨迹数据继续训练的阶段 | [training/01](kb/tracks/training/01-trajectory-data/README.md) |
| Verifier | 自动判断回答或结果对不对、给出奖励的程序或模型，例如跑单元测试、比对答案 | [training/05](kb/tracks/training/05-reward-verifier/README.md) |
| Agent Skills | 一种“怎么做一类事”的知识包：一个目录里放 `SKILL.md` 说明和脚本，agent 按需加载。本库的学习教练就是一个 skill | [core/04](kb/core/04-tool-use-mcp/README.md) |
| MCP | Model Context Protocol，把外部工具和数据接给模型的协议 | [core/04](kb/core/04-tool-use-mcp/README.md) |
| PD 分离 | 把推理的 Prefill（读入提示）和 Decode（逐 token 生成）放到不同机器上跑，各自按瓶颈扩容 | [inference/02](kb/tracks/inference/02-batching-pd/README.md) |
| KV Cache | 推理时缓存已算过的注意力 Key / Value，避免重复计算；也是显存的主要占用 | [inference/01](kb/tracks/inference/01-kv-cache-memory/README.md) |

## 从哪开始

学完全部知识章按一般水平约 133.5 小时（各章 json 里的 `minutes` 加总，不含复习）。没有人需要全部读完。下面三条路径任选一条。

### 路径一：用 agent 学

1. 按下面的[安装](#安装)装好 skill。
2. 打开你的 agent，说第一句：“帮我定制一个 Agent 面试学习计划”。它会问你的目标方向、每天有多少时间、面试日期和背景，然后排出计划。
3. 以后每天说“今天学什么”，学完说“考考我”。

### 路径二：只在 GitHub 上读

1. 从[知识地图](kb/00-roadmap.md)开始，按[通用层索引](kb/core/README.md)的顺序读。目录编号是固定 ID，不是阅读顺序。
2. 读完通用层，进入一个方向的索引页：[training](kb/tracks/training/README.md)、[harness](kb/tracks/harness/README.md)、[evaluation](kb/tracks/evaluation/README.md)、[inference](kb/tracks/inference/README.md)。
3. 自测：每章学完打开同目录的 `questions.md`，只看题目标题，合上正文口述答案，再展开对照“一句话答案”和“要点”。说不出要点的题，隔一两天再答一次。
4. 最后做一两道[系统设计整题](kb/design/README.md)，限时 45 分钟白板作答，用题目里的“评分要点”给自己打分。

### 路径三：按方向和时间排一个 6 周计划

假设每周 12 小时左右（工作日每天 1.5 小时，周末多一些），6 周约 70 小时，下面几条路径都要 64–76 小时，时间紧就把略读换成跳过。下表的小时数由 json 里的 `minutes` 算出，“略读”按一半时间计。没列的章节可以不读。

| 主方向 | 必读 | 略读 | 合计 |
|---|---|---|---|
| training | 通用层 01、15、02、03、04、09、16、11、12；training 全部 9 章；evaluation 01–03 | 通用层 05、06、07、14、08、10、13；evaluation 04–06 | 约 76 小时 |
| harness | 通用层 01、02、03、04、05、06、08、09、10、13；harness 全部 8 章；evaluation 01–03 | 通用层 15、07、14、16、11、12；evaluation 04–06 | 约 71 小时 |
| evaluation | 通用层 01、02、03、04、09、10、16、13；evaluation 全部 6 章；harness 01、06 | 通用层 15、05、06、07、14、08、11、12；harness 其余 6 章 | 约 64 小时 |
| inference | 通用层 01、15、02、03、04、09、13；inference 全部 8 章；harness 01、05 | 通用层其余 9 章；harness 其余 6 章 | 约 69 小时 |

周次安排：第 1–3 周读通用层（约 33–37 小时），第 4–5 周读主方向，第 6 周读辅助方向、做设计题和模拟面试。复习时间另算，每天留 20 分钟左右。

按背景调整：

- 做过搜索、推荐或检索：core/07 RAG 与搜索、core/14 Embedding 与向量检索略读即可，省下的时间给主方向。
- 做过 LLM 训练：core/11、core/12 略读，直接进 training。
- 做过后端或分布式系统：core/15 和 harness/04、05 里的工程部分会比较熟，重点放在 Agent 特有的部分。
- 时间只有 2–3 周：只读必读里带“高”频率的章节，见各方向索引页的“面试频率”列。

用学习教练时，把熟悉的章节传给 `--strong`（学习时间减半）或 `--skip`（不排），计划会自动按你的时间重排。

## 安装

**前提**

- 学习教练脚本 `coach.py` 需要 Python 3.9 及以上，只用标准库。
- 运行知识库里的代码块需要 numpy（`pip install numpy`）。不跑代码只读正文，什么都不用装。
- 已测试的 agent：Claude Code、Codex CLI、dsh（DeepSeek Harness CLI，一个命令行 Agent 工具）。其他支持 Agent Skills 的工具也可以用，见下文。

```bash
git clone https://github.com/jyniki/agent-interview-kb.git
```

```bash
cd agent-interview-kb && ./install.sh
```

`install.sh` 把 skill 软链接到各 agent 的用户级 skill 目录：

| 参数 | 装到 | 适用 |
|---|---|---|
| `claude` | `~/.claude/skills/` | Claude Code |
| `codex` | `~/.agents/skills/` 和 `~/.codex/skills/` | Codex CLI。0.95.0 起读 `~/.agents/skills/`；0.95.0 以前读 `~/.codex/skills/`（新版本仍兼容，已标为弃用）。两个都装 |
| `dsh` | `~/.dsh/skills/` | dsh |

不带参数（`./install.sh`）三个都装。软链接指向本仓库，`git pull` 更新知识库后 skill 自动生效。其他支持 Agent Skills 的工具，把 `skills/interview-coach` 链接或复制到它的 skill 目录即可。

然后在 agent 里说：

- “帮我定制一个 Agent 面试学习计划”：建立画像、排计划；
- “今天学什么”：生成当天任务；
- “考考我” / “开始复习”：闭卷练习；
- “来一场 training 方向的模拟面试”；
- “来一道系统设计题”；
- “看周报”：本周练习情况和下周重点；
- “我刚面完，帮我复盘”。

### 不用 agent，直接用脚本

脚本负责画像、计划、排期和记录，不负责提问和打分。三步就能拿到每日清单：

```bash
python3 skills/interview-coach/scripts/coach.py init --tracks training,evaluation --daily-minutes 90 --interview 2027-01-15
```

```bash
python3 skills/interview-coach/scripts/coach.py plan
```

```bash
python3 skills/interview-coach/scripts/coach.py today
```

`--tracks` 可选 training、harness、evaluation、inference，第一个是主方向；`--interview` 是预计面试日期（YYYY-MM-DD）。学完一章用 `learned` 标记，作答后用 `record` 记分。全部子命令和参数见 `coach.py --help`。

## 每日提醒

仓库本身不运行任何服务。提醒由你的 agent 或系统的定时任务调用 skill：

- **Claude Code 桌面应用**：新建一个 Desktop scheduled task，每天早上运行提示词“用 interview-coach 生成今天的学习任务”。它跑在本机，能读到知识库和你的学习数据。
- **Claude Code 命令行**：在会话里说“每天早上 8 点用 interview-coach 生成今天的学习任务”，Claude 会用 `/loop` 或定时工具设置；这类定时只在会话开着时有效，30 天后过期。
- **不经过 agent，只要清单**：用系统 cron 直接跑脚本，把输出发到你习惯的地方。下面的 `/path/to/agent-interview-kb` 换成你克隆仓库的实际路径。例如每天 8 点写到一个文件：

  ```bash
  0 8 * * * python3 /path/to/agent-interview-kb/skills/interview-coach/scripts/coach.py today > ~/Desktop/今日学习.md
  ```

- **无人值守调用 Claude Code**：`claude -p "用 interview-coach 生成今天的学习任务"`，配合系统定时任务使用。

- **每周周报**：`coach.py export --week` 输出本周（周一到周日）的 Markdown 周报：练习天数、得分分布、新学章节、薄弱章节和下周到期题数；`--out` 写到你指定的文件（不能写进仓库）。例如每周日晚 9 点导出（同样替换 `/path/to/`）：

  ```bash
  0 21 * * 0 python3 /path/to/agent-interview-kb/skills/interview-coach/scripts/coach.py export --week --out ~/Desktop/学习周报.md
  ```

定时触发时，skill 只输出当天清单，不会开始提问；你回来后说“开始复习”即可。

## 学习方法

skill 的做法基于这些研究（出处见 [scoring.md](skills/interview-coach/references/scoring.md)）：

- **闭卷回忆比重读有效**，而且在压力下仍然有效，所以每道题都先闭卷口述，再看答案。
- **帮助程度按水平调整**：弱项先看完整示例再作答，强项直接闭卷。
- **答不上时不直接给答案**：指出缺的点和原文位置，读完后合上再答。
- **按掌握程度排复习**：0 分第二天、1 分 3 天后、2 分间隔翻倍；连续达标后改为每周一次，再达标就停止。真实面试被问到的题优先。

排期、选题都由脚本计算，不交给模型推算，保证每次结果一致。

## 你的数据在哪

画像、计划、作答记录都在 `~/.agent-interview-kb/`（可以用环境变量 `AIKB_HOME` 改到别处），不在仓库里。`git pull` 更新知识库不会冲突，也不会把个人信息提交进仓库。

| 文件 | 内容 |
|---|---|
| `profile.json` | 目标方向、每天时长、面试日期、强弱项 |
| `plan.json` | 新学计划 |
| `events.jsonl` | 事件日志：学完章节、每次作答、自己记下的面试题 |

每道题的复习状态不单独保存，每次运行都从 `events.jsonl` 按日期重放算出。记错了用 `coach.py undo` 撤销，补记前几天的作答加 `--date`，排期都会自动重算。

![interview-coach 的数据流：写入命令追加事件，replay 按日期重放算出复习状态，只读命令从重放结果出发](assets/coach-dataflow.svg)

题目靠题号关联，知识库更新后已有记录照常可用。

## 目录

```
kb/
  00-roadmap.md         知识地图
  core/                 通用层，阅读顺序见 core/README.md
  tracks/<方向>/        垂类，章节和前置要求见各方向 README.md
  design/               系统设计整题
  coding/               手撕题
  papers/               论文精读
  method/               面试方法：答题框架、项目讲法、行为题、模拟与复盘
skills/interview-coach/
  SKILL.md              skill 入口
  references/           各流程的详细说明
  scripts/coach.py      计划、排期、记录
tools/
  validate.py           校验题目格式、锚点、模型分数、skill 元数据、配图
  check_facts.py        校验跨章共用的数字
  check_docs.py         校验 json、题数、时长与正文一致
  check_terms.py        按术语表检查叫法
  run_snippets.py       逐段运行知识库里的代码
  check_links.py        检查外部链接（每周 CI 跑一次）
  diagrams/             配图工具：生成、校验、渲染检查
  hooks/pre-commit      本地隐私检查钩子
tests/                  单元测试
install.sh              把 skill 软链接到各 agent
CHANGELOG.md            更新记录
```

## 版本

版本号和每版的改动见 [CHANGELOG.md](CHANGELOG.md)。题号和章节 ID 跨版本保持不变，升级后学习记录照常可用。

## 贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)：题目格式、资料要求和隐私要求。提交前运行：

```bash
python3 tools/validate.py && python3 -m unittest discover -s tests
```

## 许可

- 正文和配图（`kb/` 下的知识章、题目、设计题、论文精读、面试方法、手撕题清单，以及 `kb/` 和根目录 `assets/` 下的 SVG 图）：[CC BY-SA 4.0](LICENSE-content)。
- 代码：[MIT](LICENSE)。包括 `skills/`、`tools/`、`tests/` 下的脚本，`kb/` 正文里的代码块，以及 `kb/coding/solutions/*.py`。
