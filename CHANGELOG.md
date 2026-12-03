# 更新记录

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。题号和章节 ID 的变动会单独列出，因为它们影响用户的学习记录。

## [Unreleased]

### 知识库内容

- **新增 27 张架构图和流程图**，全部由 `tools/diagrams/build.py` 生成（仓库配图共 48 张）：知识地图、6 道系统设计题的架构、8 篇论文精读的方法图，以及 core/01、07、12 和 harness、inference、training、evaluation 方向 12 章的结构或数据流图。原来正文里的 11 段 mermaid 图换成了 SVG，图里的数字都在正文里出现过。
- 知识地图里的分钟数、章数和前置章节从 `core.json`、`track.json` 读出；同时修正阅读顺序表里两行过期的分钟数：07 RAG 由 200 改为 225，11 后训练入门由 190 改为 195（合计 2840 分钟不变）。
- **全库内容审读后的修正**，覆盖 core、四个方向、8 道设计题、13 篇论文精读、method 和 coding 共 121 个文件。论文数字、API 行为和库行为都对照原文、官方文档或源码核过；算术和模拟问题用脚本复算后再改。主要几类：
  - **结论变了的**：design/08 的重训周期模拟里，暴露成本原来与重训周期无关（公式错误），修正后 r = 0.85 时每季重训最省、一年一次最贵；design/07 按 AReaL 原文改为 η = 0 退化为同步，约束改为 η·B ≥ N\*，64 卡要 η = 1；design/01 的缓存分键模拟原来把公共问题的键并进了分键组，修正后结论改为共用键能救回 13 个点；design/03 规则层拦截量、子 Agent 缓存写入、成本占比等一串数字重算。
  - **与原文不符的**：SimPO 推导的符号、IPO 第二个例子（D3）的结论、τ-bench 奖励漏了输出检查、CogAgent 加速比、DigiRL 配置、Code Llama 与 RoPE ABF 的归属、SWE-bench Lite 仓库数（论文称 11 个，发布的数据集含 12 个）与补丁顺序（论文附录与现行 harness 不同）、Search-R1 提升数字（按 v5 摘要，注明 v1 不同）、DeepSeek-V3 动态冗余专家与 Decode 微批重叠（原文是“正在探索”）、Qwen3 模板在工具循环里保留思考、vLLM 温度阈值、`budget_tokens` 是目标值、effort 作用于全部输出、MCP 授权可选、Claude Code `/path` 规则、`text_editor_20250429` 去掉 `undo_edit`、KIVI 和 AWQ 的个别数字。
  - **章内或跨章矛盾**：ZeRO-1 通信、序列并行通信、FSDP 峰值显存、跨机 all-reduce 时间、Σself 与关键路径在并行时的求法、尾部采样的等待条件、网关的三个令牌桶、BFCL relevance 的判法、HNSW 访问量与 N 的关系等，按同章的推导统一。
  - **手撕题**：code-model-011 的 BPE 例子按参考实现重跑后改正计数和合并顺序，solutions 补 assert；code-model-024 裁剪方向、code-model-019 nan 出在反向、code-model-023 全 mask 行的处理一并改正。
  - **不写无法确认的内容**：删掉正文里没有出处的推测（如 UI-TARS-2 转向在线 RL 的动机、按假设 9/52 算的 Wilson 区间、GPTQ 3 位口径的自行推导、AWQ 的“约 1 TFLOPS”），以及“未能核对”“本章的读法”一类过程性标注。
- core/README 和 training/README 阅读顺序表里的分钟数与 json 对齐：core 07 由 200 改为 225、11 由 190 改为 195，training 01 由 195 改为 200（training 合计 1875 分钟）。
- design/02 架构图的预热池标注由“按 p99 留 66 个”改为“90 秒就绪留 10 个”，与正文第 5.3 节一致。
- design-tooltrain-006 的标题改为“教师示范的全对率是多少、对 SFT 意味着什么”，题号不变，复习记录不受影响。

## [0.6.0] - 2026-12-02

项目深挖：学习教练能按用户自己的项目追问；补上简历与选项目、AI 辅助编程面试轮；新增知识注入与 GUI Agent 训练两块前沿内容；资料列表只留前沿和必读。

### 升级前要知道

- **最低 Python 版本改为 3.10**（原来是 3.9）。CI 的单元测试改在 3.10、3.12、3.13 上跑，不再需要固定 `ubuntu-24.04`。
- 学习记录和画像不受影响。`export --all` 的备份格式 `version` 从 1 升到 2，多了 `projects` 字段。
- 章节编号顺延：core/07 原第 11–14 节 → 第 12–15 节；method/02 原第 9、10 节 → 第 10、11 节。题号和章节 ID 没有变化。

### 学习教练（skill 0.5.0）

- **新增 `project` 模式**。事实表存在 `$AIKB_HOME/projects/<名字>.json`，14 个字段，每个字段记来源（repo、resume、interview）、是否确认和口径。
  - 三种来源：`project add/set --resume <文件>`、`--repo <目录>` 由用户给路径；简历读 .md、.txt、.docx（.pdf 交给宿主 agent 读），只存路径、sha256 和段落名，不存原文；代码仓库只读扫描，不运行仓库代码，跳过 `.env`、密钥和凭据文件，统计本人和他人的提交数。访谈不能省。
  - `project scan` 给出线索，`project set` 逐项写入，`project check` 列出空着、未确认、数字缺口径、来源冲突、简历或仓库已变化。冲突可以改简历，或用 `--explain` 记下解释。
  - `project drill` 按事实表挑一条追问链（上次卡住的组优先，其次是事实表问题最多的组），返回整条链；`project record` 记答到第几层和口径、取舍、贡献、复盘四个维度的分。项目追问不进题目的复习排期，进统计和周报。
  - `undo --project`、`doctor` 都支持新的 `project` 事件。
  - 扫描代码仓库时，README 首行里像密钥的片段会被隐去；跳过的密钥文件还包括 SSH 私钥、`.netrc`、`*credentials*`、`service-account*.json`、`*.keystore` 等；目录本身不是仓库根时会提示 git 信息来自上层仓库。读 .docx 时拒绝带 DOCTYPE 或实体声明的文件。项目名不区分大小写。
- SKILL.md 规则：项目模式下追问来自追问链，可以结合用户确认过的事实表追问细节，不编造事实表里没有的内容，回答和事实表冲突时当场指出；不改用户的简历文件和代码仓库，改法给用户、由用户自己改。

### 面试方法

- 新增 `kb/method/project-chains.md`：18 条项目追问链，执行链路、路由与拆分、上下文与记忆、容错与终止、RAG 细节、服务化与成本 6 组，每组 2 条常规链加 1 条反方链，共 68 层。每层写看什么、过关标准、常见卡点，并链到能回答这一层的题。
- 新增 `05-resume-and-projects.md`：选什么项目、事实表怎么填、简历每一行过“口径、比过什么、哪部分是你做的”三个问题、用 `project check` 找出简历和实际的冲突、四个打分维度的 0/1/2 标准。
- 新增 `06-ai-coding-round.md`：AI 辅助编程面试轮考什么、45 分钟怎么分配、三道限时练习（复用现有手撕题）的强弱对比、审查生成代码的清单。
- `02-project-pitch.md` 新增第 9 节“按项目类型的追问链”，原第 9、10 节顺延为第 10、11 节。
- 题库新增 harness-code-013（限时用 Coding Agent 完成一个功能）。

### 知识库内容

- **检索还是把知识训进模型**：core/07 新增第 11 节（原第 11–14 节顺延为第 12–15 节），讲检索、微调、合成数据继续预训练、知识编辑、长上下文各改了什么，为什么在新事实上微调学得慢还会增加幻觉，RAFT 式混合，以及按“缺的是知识还是行为、更新频率、引用与权限、数据量、成本”选的决策表；附 numpy 演示。core/11 在决定要不要微调的几处补上“SFT/LoRA 改的是行为和格式，不是可靠的加知识手段”并链过去；training/01 中训练一节补合成数据继续预训练。新题 core-rag-013、core-rag-014；项目追问链 chain-rag-90 第 3 层不再是“对应：无”。
- **GUI Agent 训练**：training 方向新增第 10 章，讲 GUI Agent 难训在哪（步级成功率连乘）、grounding 模型怎么训和评（ScreenSpot 与 ScreenSpot-Pro、坐标与元素编号、数据合成、规则奖励 RL）、原生 GUI 模型的训练阶段与动作空间、在线 RL 的环境、奖励来源、VLM 评委被钻空子的条件和长程信用分配；附 4 段 numpy 演示和 10 道题（train-gui-001 至 010）。harness/07、training/04、training/06、evaluation/04 在相应位置链过来。
- 知识章节从 47 章增加到 48 章，题目从 594 道增加到 606 道。
- **资料列表只留前沿和必读**：删掉 12 条教科书级经典文献的条目（BM25、Little 定律、The Tail at Scale、随机超平面 LSH、Cohen's kappa、Krippendorff's alpha、Wilson 区间、Rogan–Gladen），正文里仍写出人名和年份；method/04 删掉一条泛泛的面试焦虑研究。CONTRIBUTING 写明这条规则。之后全库按这条规则又过了一遍，再删 23 条：标注一致性的 Fleiss、Landis–Koch、Dawid–Skene，MinHash（Broder 1997），三法则与二项区间综述，二选一负载均衡，RRF，PQ、HNSW、FAISS，roofline，Macaroons，熔断与指数退避加抖动、事件溯源、分布式锁的博客，CUPED、always-valid 推断、可复用留出集。正文里仍写出人名和年份。学习教练做法背后的研究引用（method/04 第 8 节、scoring.md 的“依据”）也去掉了，改为直接说明每条做法的原因。现在资料列表约 85% 是 2022 年以后的材料；2017–2021 年的保留条目都是正文据以推导或核对数字的原始论文（Transformer、PPO、GAE、ZeRO、GQA 来源的 MQA、Chinchilla 前的 Kaplan scaling law 等）。

### 其他修正

- `export --all` 的备份现在包含项目事实表（备份格式 `version` 升到 2）。
- 字段已有确认过的值时，用另一个来源写入不同说法（比如记下简历上的写法）只用来比对、报冲突，不再顶掉确认值；要换掉确认值加 `--confirmed`。
- `project drill` 返回的“对应”链接改成绝对路径，在终端和 agent 转述里都能打开。
- `--strong`、`--weak`、`--skip` 接受 `core/07` 这样唯一的章节前缀，存为完整章节 ID。
- core/07 GraphRAG 的成本改正为“比直接对原文做 map-reduce 少约 38 到 43 倍”（原写的 9 到 43 倍，下限其实是 C0 和 C1 之比）；core/11 对 Retaining by Doing 的转述补上例外（Llama 在 IFEval 上去掉 KL 遗忘变多，REINFORCE 的遗忘高于 GRPO）。
- README 新增“项目深挖”一节和触发说法，写清 `--daily-minutes` 太少时 6 周排不完、学习教练会先排高频章节，安装改为先给 `./install.sh claude`，并说明 project 模式目前只在 dsh 上完整走查过；05 篇写清改简历后要两步才能让冲突消失；方法篇索引补上追问链库和 06；06 篇统一标题为“AI 辅助编程面试轮”。
- harness/04、harness/05 两段计时示例放宽上界，机器忙时不再偶发失败。
- `project scan` 的文本输出把“顶层”改为“目录结构（前 2 层，最多 200 项）”，原来的说法和实际列出的内容不符。

## [0.5.0] - 2026-12-01

只改知识库内容，学习教练 skill 和用户数据格式没有变化（skill 仍是 0.4.0）。

补面试高频但知识库里缺题的内容，以及 6 道手撕题。每条都回到原始出处核对（论文节号，或官方文档加查阅日期）。

### 内容

- **training/01** 新增 §3.7“On-policy 蒸馏为什么用反向 KL”（原 §3.7 顺延为 §3.8）：mode-seeking 与 mass-covering、学生采样上的单样本反向 KL、Qwen3 强到弱蒸馏、Thinking Machines 的 on-policy distillation。写明前向 KL 不要求从教师采样，真正的约束是要拿到教师 logits。
- **training/07** 新增 §2.7“为什么默认是 AdamW 而不是 SGD”（解耦权重衰减、块异质性），§7 新增“预训练 loss 什么时候算降够了”（验证集、下游探针、loss spike 回滚、学习率衰减的边际收益）。
- **core/11** §9 新增灾难性遗忘的四种对策和各自的证据（replay、LoRA、on-policy 数据、选哪个 SFT checkpoint 起 RL），不写无法核实的遗忘百分比。
- **core/01** §3.8 补 DeepSeek-V4 的 CSA 与 HCA。
- **core/02** §7.4 自研循环还是用框架；**core/04** §6.7 MCP 工具定义的上下文开销（全部加载是客户端的选择，不是协议要求），§8.5 Function Calling、MCP、Skill 的分层和 Agent Skills 开放标准；**core/06** §2.9.1 个人记忆的五个工程细节；**core/07** §3.3 复杂文档 RAG，§7.1 GraphRAG 重写；**core/13** §5.7 意图识别与路由。
- **harness/01** 第 4 节补“引导与感知”的分法；**harness/05** 新增第 9 节，讲异步网关里的阻塞调用和同一会话的并发写（原第 9–12 节顺延）。
- 题库从 573 道增加到 593 道：新增 train-data-011、012，train-sys-013、014，core-post-012，core-agent-010，core-tool-012、013，core-memory-011，core-rag-011、012，core-design-011，harness-gw-013、014。

### 手撕题

- 新增 code-model-019 到 024：LayerNorm、BatchNorm 与 RMSNorm，FFN 与 SwiGLU，MLA 的 KV 压缩与吸收，完整 GQA 前向，安全 softmax 与 KL，按全局范数裁剪梯度。参考实现共 34 份。
- `kb/coding/README.md` 新增“另刷 Hot100”：ACM 模式的输入输出模板和题号清单，题目本身不收进知识库。

### 章节编号变动

- training/01 原 §3.7 改为 §3.8；harness/05 原第 9–12 节改为第 10–13 节。仓库内的链接已同步。题号和章节 ID 没有变化。

## [0.4.0] - 2026-12-01

整体审查后的一次治理：学习教练修 bug、补功能，校验工具不再漏报，补 2025–26 年面试常问的内容，题目答案改为折叠，配图全部由脚本生成。用户数据格式兼容 0.3.x，旧数据直接可用。

### 学习教练（skill 0.4.0）

边界情况审查后的修正和新功能：


- **修复**：`--skip` 写方向名或 `core`、`design` 时不生效；`undo` 后新建的自记题会重用题号、串改历史；一周 7 天都设为复习日时 `plan` 死循环；`events.jsonl` 有坏行时直接抛出 Python 报错；同一天排两章时 `today` 分钟数算错；`mock` 会抽到没学过的章节；`show` 查不了自记题；刚组完的卷在 `mock-report --list` 里看不到；改方向后已学章节从 `stats` 里消失；可以记未来日期；面试日期能早于开始日期；`stats` 的连续天数在当天练之前显示 0。
- **排期**：面试前 7 天，已“退休”的题重新进入复习（受每日复习上限约束）。学完一章当天的作答不计入连续达标。`plan.json` 按天记录每章分到的分钟数，落后时从今天重新分配。
- **新命令**：`profile set`（只改指定字段，中途改面试日期不用全部重填）、`pause --from D --to D`（暂停期间不提示落后）、`doctor`（列出数据文件的所有问题，带行号）、`export --all --out FILE`（画像、计划、日志备份成一个 JSON）。
- **其他**：`debrief --score` 改为必填；`mock -n` 至少为 1；写日志和撤销时加文件锁；环境变量 `AIKB_TODAY` 可固定“今天”，只供测试用。
- **新字段**：`profile.json` 的 `pauses`；`plan.json` 的 `chapters[].days`；`today` 的 `paused`、`reviews[].resurfaced`；`stats` 的 `practiced_today`；`show` 的 `custom`、`note`。

### 内容

- **新增**：
  - 线性、混合、稀疏注意力（core/01 §3.7–3.9，inference/08 §4.4 的 KV 账）。
  - Blackwell（core/15 §2.8）。
  - FP4：NVFP4 与 MXFP4（inference/04 §4.4）。
  - 训推概率不一致及 TIS、MIS 修正（training/07 §5.7）。
  - RLVR 的熵动态（training/03 §4.5）。
  - Muon 与 MuonClip（training/07 §2.6）。
  - 推理长度控制和按 effort 路由（core/05 §2.4，harness/05）。
- **更新**：
  - MCP 2026-07-28：Streamable HTTP 去掉 `Last-Event-ID` 续传，新增 `ttlMs`、`cacheScope`，资源不存在的错误码改为 -32602，Tasks 移入扩展。
  - Claude 价格和缓存读取倍率按 2026-12 官方价格页更新，并注明新 tokenizer 同样文本约多 30% token。
  - 核实 SWE-bench Verified 审计和 Terminal-Bench 2.0 的数字。
- **修正**：
  - GRPO 题目和正文的矛盾：β > 0 时组内奖励全相同只剩 KL 梯度。
  - 训推不一致原来只写了“重算 π_old”，补全。
  - PCIe 和 NVLink 带宽标明双向合计。
- **题库**：
  - 从 542 道增加到 573 道。
  - GRPO 章从 5 道补到 12 道。
  - harness 和评测方向每章补 1 道 L1 热身题。
  - 手撕题新增 2 道 L3（分块注意力加 online softmax、paged KV 块表），参考实现 28 份。
- **题号变动**：没有删除或重编题号。`eval-design-004` 和 `core-design-008` 改了题目角度，避免和别章重复，题号保留，旧的作答记录仍对应这两题。

### 阅读

- 题目答案折叠在 `<details>` 里，在 GitHub 上可以先闭卷作答。
- 新增通用层和四个方向的索引页，知识地图加了带链接的阅读顺序表；README 新增“从哪开始”（用 agent、只读、按背景和 6 周时间）、术语速查。
- 许可证写清楚：正文和图用 CC BY-SA 4.0，代码块、手撕题参考实现和脚本用 MIT。
- README 改正“不需要第三方包”（知识库代码需要 numpy）；“都核对过”的说法改为如实描述校验范围。
- 21 张配图全部由 `tools/diagrams/build.py` 生成，最小字号 12；总览图里的数字从仓库现状算出。

### 工具与 CI

- `tools/check_all.sh` 一条命令跑完全部检查（`--fast` 跳过代码示例），CI 调用同一个脚本。
- 链接检查覆盖同文件锚点、带标题的链接、引用式链接和 HTML 的 `href`、`src`；题目格式检查空要点、空追问链、重复标签、重复章节 ID、未登记的章节目录；`check_docs` 覆盖设计题。
- SVG 改为解析 XML 后按白名单检查。
- `run_snippets.py` 支持 Python 3.9，可并行，支持按文件、行号或 `--changed` 运行。
- 隐私钩子不区分大小写，新增 `commit-msg` 钩子，`--all` 扫描历史提交的作者和提交信息。
- CI 在 Python 3.9、3.11、3.12 上跑单元测试并试装 `install.sh`，设置 `permissions: contents: read`；每周链接检查失败时开 issue。
- 新增 `tests/test_tools.py`；单元测试共 91 个。

## [0.3.1] - 2026-12-01

在 Claude Code、Codex、dsh 三个 agent 里按“定制计划 → 今天学什么 → 闭卷练习 → 记错撤销 → 模拟面试 → 面后复盘 → 周报”走查学习教练后的修正。用户数据格式不变，0.3.0 的数据直接可用；0.3.0 里组卷没有记下的场次，补记分时会报错，用 `mock` 重新组一场。

### 变化
- **面试前排不完时先学最常考的**：`plan` 发现按默认顺序排到面试日之后，就改用“方向前置的通用章节 → 各方向高频章节（主方向在前）→ 其余”的顺序。输出新增 `order`、`after_interview`，提示里写明面试前能学几章。
- **`plan --dry-run --daily-minutes N`、`--skip 章节`**：临时换每天时长或跳过的章节试算，不保存也不改画像，方便和用户比较几种方案。
- **`today` 给出当天份额**：新学章节带 `today_minutes`（今天分到的分钟数）和 `day_of`（第几天 / 共几天），文本改成“今天约 54 分钟，本章共 240 分钟，第 1/5 天”。
- **模拟面试的场次由组卷记下**：`mock` 写一条场次事件；`record --mock` 只接受已组卷的场次，写错直接报错；同一天连着组卷不会拿到同一个场次号。`mock-report` 列出出了题但还没记分的题。
- **路径改成绝对路径**：`where`、`readme` 不再相对仓库根目录，agent 在任何目录下都能直接打开。
- **周报“下周”一节改了措辞**，“新到期”和“之前到期还没复习”分两行写，不容易读成逾期。

### skill 说明
- SKILL.md：只通过命令行调用脚本，不 import、不自己写数据文件；数据目录由脚本决定；考题只用脚本给的题；知识库以外的来源标“补充”。
- planning.md：排不完时转告用户、用试算比较方案，不自己删章节或另排冲刺计划。
- drill.md：一般章节用户坚持要提示时先说明计分；提示一次只给一个点。
- mock.md：复盘原样贴 `mock-report` 汇总表，每题只说缺的要点和原文位置；场次报错时查 `--list`，不要重新组卷。
- debrief.md：分数先问用户自评再记。daily.md：清单写 `today_minutes`；周报“下周”两行照原句转述。scoring.md：`--assisted` 时日志保留原始分，统计按 1 分。

## [0.3.0] - 2026-11-30

学习教练 skill `interview-coach` 的数据层重做，不兼容 0.2.x 的用户数据。

### 变化
- **用户数据改为事件日志**：`$AIKB_HOME` 下只有 `profile.json`、`plan.json`、`events.jsonl`。每道题的复习状态不再单独保存，每次运行都从 `events.jsonl` 按日期重放算出。排期规则改了，历史记录按新规则重算；补记更早日期的作答会插到正确的位置。0.2.x 的 `state.json`、`log.jsonl` 不再读取。
- **新命令 `undo [题号]`**：撤销最后一次作答记录，排期随之还原；只为这次作答建的自记面试题一起删掉。
- **`record --mock <场次>`** 取代 `--source mock --session <场次>`；真实面试题只能用 `debrief` 记。
- **同一天再练同一题**：得分不低于当天已记的结果时，不加连续达标、不推迟复习；得分更低照常生效。修复了同一天连记 4 次 2 分就退出复习的问题。
- **`record --assisted`**：给过提示或示范后才答出，最高按 1 分记，不加连续达标；下次复习时标明“上次靠提示答出”。
- **面试真题**：答到 2 分前每天复习；只有练习里答到 2 分才回到普通排期，再次在面试中答好不算。
- `today` 的复习清单和 `next` 附一句排序理由（`reason`）。
- 模拟面试组卷在得分相同时优先选面试出现频率高（`weight` 大）的章节。
- 薄弱度的趋势项只算计入排期的作答，同一天的重复不算。
- 事件日志有坏行时报出行号并停止，不再静默跳过。
- 周报 JSON 去掉与 `by_source.interview` 重复的 `interview_records`。
- 评分规则：在 1 和 2 之间拿不准时先追问一句再定分。

## [0.2.0] - 2026-11-30

首个打 tag 的版本。

### 知识库
- 知识章 47 章：通用层 16 章，training、harness、evaluation、inference 四个方向 31 章。每章写成技术文档：从定义推导、可运行的最小实现、数值例子、常见坑（现象、原因、排查、处理）和对比取舍，共 306 段代码。
- 系统设计整题 8 道（`kb/design/`），每道带估算、深挖、评分要点和追问题。
- 手撕题 26 道（`kb/coding/`）：模型侧 16 道、工程侧 10 道，每道附可运行的参考实现。
- 论文精读 13 篇（`kb/papers/`），从相关章节的资料列表链接过来。
- 面试方法 4 篇（`kb/method/`）：答题框架、项目讲法、行为题、模拟与复盘。
- 共 542 道题。论文、文档和数字都对照原文核对过，变化快的官方文档标注了查阅日期；正文不写模型的 Benchmark 分数。

### 学习教练 skill `interview-coach`
- 建立画像、按方向和时间排计划、每日任务、闭卷练习、模拟面试（含设计题）、真实面试复盘、按掌握程度排复习。
- `mock-report`：按场汇总模拟面试的逐题得分、按章节和难度的分布，并和上一场对比。
- `stats` 给出 0-100 的章节薄弱度和每章先练的题；`export --week` 导出 Markdown 周报。
- 用户数据存在仓库外（默认 `~/.agent-interview-kb/`），`state.json` 带格式版本号 `schema`。

### 维护设施
- `tools/validate.py`：检查题目格式、字段顺序、一句话答案 100 字上限、链接与锚点、模型分数。
- `tools/check_facts.py`、`tools/check_docs.py`、`tools/check_terms.py`：跨章共用数字、json 与正文的计数和时长、术语叫法。
- `tools/run_snippets.py`：逐段运行知识库里的 Python 代码块和手撕题参考实现（各自独立的子进程，只允许标准库和 numpy）。
- `tools/check_links.py`：检查外部链接，CI 每周运行一次。
- 单元测试、CI、隐私检查钩子、安装脚本、issue 与 PR 模板。

[Unreleased]: https://github.com/jyniki/agent-interview-kb/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/jyniki/agent-interview-kb/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jyniki/agent-interview-kb/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/jyniki/agent-interview-kb/compare/v0.2.0...v0.4.0
[0.2.0]: https://github.com/jyniki/agent-interview-kb/releases/tag/v0.2.0
