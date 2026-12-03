# 10 τ-bench：工具、Agent 与用户的三方交互

> 论文：τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains
> 作者：Shunyu Yao（第一作者）、Noah Shinn、Pedram Razavi、Karthik Narasimhan（Sierra）
> arXiv：[2406.12045](https://arxiv.org/abs/2406.12045)，v1 2024-06-17（目前只有 v1）
> 相关章节：[core/09 评测与 Benchmark](../core/09-evaluation/README.md#5-稳定性passk-与-passk)、[evaluation/04 主流 Benchmark](../tracks/evaluation/04-benchmarks/README.md#41-τ-bench-到-τ²-bench)、[evaluation/03 轨迹与长程任务评测](../tracks/evaluation/03-trajectory-eval/README.md)
> 相关方向：evaluation、harness

本文不写任何模型在 τ-bench 上的分数。面试考的是任务怎么构造、怎么判对错、pass^k 的定义和用意。pass^k 无偏性的完整推导在 [core/09 第 5.2 节](../core/09-evaluation/README.md#52-无偏估计为什么是组合数)，终态与过程分的组合在 [evaluation/03 第 3 节](../tracks/evaluation/03-trajectory-eval/README.md#3-终态评测与轨迹评测)；这里只给结论，篇幅留给原文细节和官方实现。

## 1 解决什么问题

论文第 1 节认为，Agent 要部署到真实系统，需要满足三点：在长程交互中同时和人、和程序化 API 打交道，逐步收集信息、弄清意图；准确遵守领域特有的复杂政策；在成百万次交互中保持一致和可靠。图 1 的例子是航空客服：用户想把预订改到另一个目的地机场，Agent 要向用户收集信息、查政策、找新航班并（如果允许）重订；面对不同用户的同一请求，以及不影响结果的对话细节变化，行为都要一致。

第 2 节对比已有工作：

| 类别 | 例子 | 缺什么 |
|---|---|---|
| Agent Benchmark | 网页、终端、API 类 | 一开始给出全部信息，没有人参与，不用查领域规则 |
| 工具调用 Benchmark | BFCL、ToolBench、MetaTool；ToolEmu 用 LM 模拟工具执行、测安全风险 | 只有单步用户交互，用户第一句话就给全信息 |
| 任务型对话 | 离线数据集；基于规则或符号规格的用户模拟器；众包真人 | 静态轨迹，或模拟器不够真实，或贵 |
| LM 模拟人 | 文字游戏 NPC、模拟社会、ChatShop 等 | 用来展示模拟能力，没用来测 Agent 的可靠性 |

τ-bench 想测的是：Agent 能不能一边和 LM 模拟的用户对话，一边调用 API，并且始终遵守政策；同一场景重跑时，LM 采样带来的对话变化正好用来测一致性。

## 2 方法

### 2.0 符号表

| 符号 | 含义（原文位置） |
|---|---|
| `(S, A, O, T, R, U)` | 单个任务的 POMDP：状态、动作、观察、转移、奖励、指令空间（第 3 节） |
| `S = S_db ⊗ S_user` | 数据库状态与用户状态的组合 |
| `A = A_db ∪ A_user`、`O = O_db ∪ O_user` | 动作是调 API 或给用户发消息；观察是工具结果或用户回复 |
| `T_db : (s_db, a_db) ↦ (s'_db, o_db)` | 数据库转移，确定性，用 Python 函数实现 |
| `T_user : (s_user, a_user) ↦ (s'_user, o_user)` | 用户转移，随机：把 Agent 消息接到对话历史后，由 LM 采样新的用户消息 |
| `R : S → [0, 1]` | 奖励函数；实际取值只有 0 和 1 |
| `r_action`、`r_output` | 终态是否等于目标库；回复里是否有全部必需信息（第 3 节 Reward 段） |
| `n`、`c`、`k` | 每题试次数、其中成功（r = 1）次数、指标里假想的连续试次数（第 3 节 Pass^k 段） |
| `p_i` | 推导：第 i 题单次试次的真实成功概率，原文没有这个符号 |

### 2.1 形式化（第 3 节）

| 组件 | 内容 | 谁能看到 |
|---|---|---|
| 数据库和 API | JSON 数据库；Python API，形如 `tool_name(**kwargs)` | 库内容对 Agent 和用户都隐藏，只能经 API 读写 |
| 领域政策 | Markdown 文档，说明数据库、业务流程和限制；作为 Agent 的系统提示。论文说可以把它看成对领域世界模型的部分描述 | Agent |
| 用户模拟 | gpt-4-0613 扮演用户；用户状态 = 带任务指令的系统提示 + 与 Agent 的全部对话历史 | 用户看不到 Agent 与 API 的交互 |
| 任务标注 | 用户指令，加标准答案：写操作序列和必需输出 | 只用于用户模拟和评测，Agent 看不到 |

政策有两类。一类由 API 检查，例如用了用户资料里没有的支付 ID，`o_db = "Error: payment not found"`。另一类 API 不检查，要 Agent 自己遵守：航空政策规定不同会员等级、舱位的免费行李额不同，`book_reservation` 里要付费的行李件数由 Agent 自己算出来填。附录 B.1 的航空政策在改签一节写明 “The API does not check these for the agent”。

用户输出 `###STOP###` 时对话结束，进入评测。

### 2.2 奖励与判定方式（第 3 节 Reward 段，图 2）

```
r = r_action × r_output ∈ {0, 1}
r_action = 1  ⇔  对话结束时的数据库与唯一的目标数据库完全一致
r_output = 1  ⇔  Agent 给用户的回复里包含所有必需信息（子串）
```

图 2(d) 的零售任务：用户指令要求退水杯、把宠物床和办公椅换成最便宜的款，两件事一起提；只能做一件时选更省钱的，但两种做法能省多少都要知道。标注的唯一写操作是 `return_delivered_order_items(order_id="#W2890441", item_ids=["2366567022"], payment_method_id="credit_card_1061405")`，必需输出是 `"54.04"` 和 `"41.64"`。对话怎么说、调了哪些读操作都可以不同。

论文没写目标库怎么得到，官方仓库 `tau_bench/envs/base.py` 的 `calculate_reward` 给出了实现（2026-11-30 查阅，main 分支）：

1. 对 Agent 跑完的库算哈希：`to_hashable` 把 dict 按键排序成元组、list 保序成元组，再对 `str(...)` 取 SHA-256。
2. 重新加载初始库，按顺序重放标注里的全部写动作，得到目标库，再算哈希。两者相等则 `r_action = 1`。
3. 对每个必需输出，在 Agent 的所有回复里找：`output.lower() in content.lower().replace(",", "")`，有一条不在就 `r_output = 0`。

由此能推出几条性质（推导，第 7 节代码 2 验证）：读操作和被 API 拒绝的写尝试不影响终态；同一终态的不同写法（例如工具内部对 `item_ids` 排序）判为相同；只要有一个字段不同就是 0，没有部分得分；子串匹配先去掉逗号，`"$1,041.64"` 会命中 `"41.64"`；如果一道题标注里既没有写操作也没有必需输出，什么都不做也得 1。

论文明确写道：r = 1 可能是成功的**必要而非充分**条件，例如 Agent 没有得到用户明确确认就办了退货，违反政策。作者的取舍是：规则奖励计算快、忠实，而且已经足够难。过程合规怎么补，见 [evaluation/03 第 3.2 节](../tracks/evaluation/03-trajectory-eval/README.md#32-只看终态会漏掉什么)。

### 2.3 pass^k（第 3 节 Pass^k 段）

定义：pass@k 是 k 次独立同分布试次里至少一次成功的概率；pass^k（读作 pass hat k）是 k 次全部成功的概率，再对任务平均。每题跑 n 次、成功 c 次时，论文给出的无偏估计是：

```
pass^k = E_task[ C(c, k) / C(n, k) ]
pass@k = 1 − E_task[ C(n − c, k) / C(n, k) ]
```

（arXiv HTML 的 LaTeX 原式为 `\binom{c}{k}\middle/\binom{n}{k}` 与 `1-\mathbb{E}_{\text{task}}[\binom{n-c}{k}/\binom{n}{k}]`，已核对。）

推导要点（完整推导见 [core/09 第 5.2 节](../core/09-evaluation/README.md#52-无偏估计为什么是组合数)）：

1. 第 i 题单次成功概率为 `p_i`，k 次独立试次全成功的概率是 `p_i^k`，所以目标量是 `pass^k = E_i[p_i^k]`。
2. `C(c, k)/C(n, k)` 是从 n 个试次里无放回抽 k 个、全是成功的概率；随机抽出的 k 个试次本身就是 k 个独立的 Bernoulli(p_i)，所以 `E[C(c, k)/C(n, k)] = p_i^k`。pass@k 同理，`E[C(n − c, k)/C(n, k)] = (1 − p_i)^k`。
3. 期望线性，对题目平均后仍无偏。
4. k = 1 时两式都等于 c/n，论文默认报告 `pass^1 = pass@1 = E[r] = E[c/n]`。
5. 代入法 `(c/n)^k` 有偏：k = 2 时 `E[(c/n)²] = p² + p(1 − p)/n`，高估。先对全集求平均成功率再取 k 次方（`(E p_i)^k`）则因 Jensen 不等式 `E[p_i^k] ≥ (E p_i)^k` 而低估，题间差异越大低估越多。

官方仓库 `tau_bench/run.py` 的 `display_metrics` 正是按题统计 c，再对 k = 1…n 求 `comb(c, k) / comb(num_trials, k)` 的平均。估计要求 n ≥ k，所以报 pass^8 时每题至少跑 8 次。

为什么要这个指标：同一任务的用户指令和数据库转移固定，随机性只来自用户和 Agent 的 LM 采样，所以 pass^k 测的是“语义相同、对话细节不同时能否每次都做对并守规则”。代码生成这类有单元测试可挑选的任务用 pass@k，表示推理时多花算力能发现解；客服只有一次服务机会，看 pass^k。

![τ-bench 的交互和判定：上部是三方，gpt-4-0613 以温度 1.0 扮演模拟用户，看不到 Agent 和 API 的交互，说 ###STOP### 结束对话；Agent 的系统提示是领域政策，温度 0.0、最多 30 个动作，每轮回复用户或调一个工具；数据库和 API 对双方都隐藏，有的政策由 API 检查、有的要 Agent 自己遵守，例如写库前必须得到用户明确确认；中部是判定，Agent 跑完的库和初始库重放标注写动作得到的目标库各取 SHA-256，相等才算 r_action = 1，r_output 要求必需输出以子串出现在回复里，两者相乘，奖励是必要不充分条件，没征求确认就退货照样得 1；下部是 pass^k 的示意曲线，k 次全成功的概率随 k 单调下降，pass@k 单调上升，k = 1 时两者相等，曲线只示意形状](assets/tau-bench-flow.svg)

### 2.4 三阶段构造（第 4 节，附录 A、B）

| 阶段 | 做法 |
|---|---|
| I 人工设计（附录 B.1） | 参考真实系统、尽量简化地共同设计 schema、API 和政策。简化是为了各部分逻辑一致、便于标注；但最小可用的领域也要几十个 schema、API 和规则 |
| II LM 生成数据（附录 B.2） | 写一条示例，让 gpt-4 写批量采样数据的代码，执行后让 gpt-4 改几轮，再人工修小 bug。数值和类别字段用 `random` 直接采，文本字段从 LM 生成的列表里采，可以扩到上万用户 |
| III 人工标注与 Agent 验证 | 关键是用户指令只对应唯一的数据库终态。写初始指令，用 gpt-4-turbo FC Agent 跑一次试次，看轨迹改指令，迭代到确信没有歧义；标准答案可以从 Agent 的动作里复制再改。图 7（附录 A）里每个零售任务跑了 40 次以上，用来找零成功或低成功率的任务做定向检查 |

例子：指令没写首选支付方式时，用户在不同试次里会回答不同，终态就不同，这样的指令要改。三个阶段基本线性，构造中也会回头改 schema 或政策的小细节。

第 4.2 节总结的特点：对话由 LM 生成，开放、自然；任务多样；**用数量换质量**，少量高质量任务多跑几次，配合 pass^k 也能得出可靠结论；**用慢而细的标注换快而忠实的评测**，保证只有一个终态，就能用数据库比对代替主观的人工判断；代码模块化，便于加领域、任务和指标。

### 2.5 两个领域（4.1 节，表 1，附录 B.1 表 4）

| | τ-retail | τ-airline |
|---|---|---|
| 数据库 | users、products、orders：500 个用户、50 种商品、1,000 个订单 | users、flights、reservations：500 个用户、300 个航班（20 个美国城市之间）、2,000 个预订 |
| API | 7 个写、8 个非写 | 6 个写、7 个非写 |
| 写 API（表 4） | `cancel_pending_order`、`exchange_delivered_order_items`、`modify_pending_order_address/items/payment`、`modify_user_address`、`return_delivered_order_items` | `book_reservation`、`cancel_reservation`、`send_certificate`、`update_reservation_baggages/flights/passengers` |
| 非库 API | `calculate`、`transfer_to_human_agents`（两域共有） | 同左 |
| 任务数 | 115 | 50 |

政策原文里几条决定难度的规则（附录 B.1）：

- **两域共有**：写库前必须列出动作细节，并得到用户明确确认（yes）；一次只调一个工具，调工具时不同时回复用户；不编造信息、不给主观建议；只有超出能力范围时才转人工。
- **零售**：开头必须用邮箱或姓名加邮编定位用户 ID 做身份验证，即使用户已经报了 ID；一次对话只服务一个用户；待发货订单只能取消或修改一次，已送达订单只能退或换一次；**换货、改商品工具只能调用一次，必须先把所有要换的物品收集成一个列表**；不能换成别的商品类型；退款只能退回原支付方式或已有礼品卡。
- **航空**：当前时间固定为 2024-05-15 15:00:00 EST；每个预订最多 5 名乘客，最多 1 张旅行券、1 张信用卡、3 张礼品卡；免费托运行李额按会员等级（regular/silver/gold）和舱位（basic economy/economy/business）查表，超出每件 50 美元；旅行险每人 30 美元；basic economy 不能改航班但可以改舱位；行李只能加不能减；取消规则随 24 小时内、航司取消、是否买保险、舱位而变；silver/gold 会员、买了保险或坐 business 的用户投诉航班取消时可补偿每位乘客 100 美元旅行券，投诉延误并要求改签或取消时为每位乘客 50 美元；用户没明确要求补偿时不主动提。

零售规则接近常识；航空规则更随意，多条规则叠在一起，形成多跳推理。

### 2.6 实验设置（第 5 节）

- 主要方法是原生函数调用（FC）：系统提示是领域政策，每轮由模型决定回复用户还是调用工具。另测文本格式的 ReAct（“Thought: … Action: {JSON}”）和只输出动作的 Act。
- 自我反思类方法不现实，因为真实客服只有一次服务机会；规划类方法可能太慢，不能实时服务用户。
- 不测 7B/13B 小模型，理由是 Benchmark 太难。
- 每个任务最多 30 个 Agent 动作（工具调用或回复用户）；主结果（表 2）每个任务至少 3 次试次。
- Agent 温度 0.0，用户模拟器温度 1.0。

## 3 关键实验结论

以下都是论文报告的定性结论，不抄模型分数。

- **简单的 Agent 构造（函数调用或 ReAct）表现不好**，航空域明显更难（表 2）。表 2 的平均按领域加权，不按任务数加权；除 Llama-3 用文本 ReAct 外都用 FC。
- **原生函数调用优于文本格式方法**（图 3）。文本方法里，加推理轨迹（ReAct 对 Act）仍稳定有帮助，作者解释为推理能衔接格式陌生的工具结果和动作；给 FC Agent 加一个 “think” 函数则没有提升，作者猜测 FC 模型没被训练成这样推理。
- **pass^k 随 k 增大明显下降**（图 4，零售域，实线 pass^k、虚线 pass@k）。即使平均成功率最高的配置，k = 8 时稳定做对的概率也大幅下降。作者的结论：真实场景不只要平均成功率（pass^1）高，还要 pass^k 曲线平。
- **成本**（5.1 节）。论文报告：零售域用 gpt-4 模拟用户时，每个任务 Agent 约 0.38 美元、用户模拟约 0.23 美元，每题跑一次全集约 200 美元；Agent 成本 95.9% 来自输入、4.1% 来自输出，主要是很长的系统提示（政策加函数定义）。多试次评测的主要开销是每轮重复发送的长系统提示，提示缓存和压缩政策能直接降本（这句是推论，论文没测）。
- **失败分析**（5.2 节、图 5）。论文报告：零售域每题跑 1 次共 115 条轨迹，40 条失败；其中 4 条源于用户指令笔误或歧义（随后已修），其余 36 条是 Agent 的问题：
  - **参数或信息错误**，约 55%。参数错：调用类型对，参数填错，例如附录 C.2.2（任务 7），用户要换一盏更暗、优先 AC 供电的台灯，Agent 在复杂库存里找不到唯一符合的款。较弱模型还会编造 ID：论文报告每个零售任务里引用不存在 ID 的工具调用数，最强配置约 0.46 次，较弱的 FC / Act 配置分别约 2.08 / 6.34 次。信息错：漏给用户要的信息（如物流单号）、算错总价，或给出错误信息导致用户决策走偏。
  - **决策错误**，约 25%。没理解领域规则，调了错误类型的工具。附录 C.2.1（任务 0）：用户要换两件商品，政策写明换货工具只能调用一次、要先收集齐，Agent 先换了一件，第二件就换不了了。这类错误不读政策就看不出来，和上一类不同。
  - **复合请求只完成一部分**，约 19%。图 6：标注写操作越多的任务越难。有时漏掉对话开头的明确请求，提示长上下文和记忆不足；有时漏掉隐含动作，附录 C.2.3（任务 42）里用户要检查并改正所有订单的错误地址，Agent 只改了用户点名的拼图订单。
- **去掉政策的消融**（表 3）。论文报告：零售域去掉政策后 pass^1 只小幅下降，说明成功主要来自常识性地用工具，Agent 可能没充分利用政策；航空域去掉政策后强模型大幅下降、弱模型几乎不变，说明弱模型本来就处理不了这些规则。作者提到领域微调或 Agent 代码脚手架可能有帮助。

## 4 局限与后续工作

论文第 6 节自己列出的：

- **用户模拟器**：(1) 指令可能有笔误或歧义，可由标注者检查修正；(2) 指令不一定包含全部领域知识，例如 C.2.1 里用户在不知道只能换一次的情况下同意了单件换货，这也像真实用户；(3) 模拟用户的推理、计算、长上下文记忆和遵循指令的能力有限，例如 C.2.2 里用户没核对推荐台灯的属性就同意了。作者也认为这在一定程度上反映了真实用户能力和知识的多样性，责任在 Agent。
- 可以给模拟器加更系统的检查来保证结果唯一；政策可以更复杂；可以增加评测指标，例如用 LM 检查某些规则是否被遵守。
- 人工标注难，需要同时深入理解领域和 Agent 能力。
- **任务构造有隐性偏差**：用 gpt-4-turbo FC Agent 调整用户提示。被它反复跑过、改到“没有歧义”的题，对与它行为相近的 Agent 可能更友好（推论，论文没量化）。
- 对 Agent 的挑战：一致性和规则遵循不足；长程信息跟踪和记忆；在上下文里有冲突事实时关注正确的信息。

从判定方式能直接看出的盲区（推导，第 7 节代码 2 演示）：

| 盲区 | 原因 | 补法 |
|---|---|---|
| 过程违规判成功 | 终态比对不看轨迹，未确认就写库也得 1 | 轨迹规则：写操作前必须有确认轮次，见 [evaluation/03 第 3.4 节](../tracks/evaluation/03-trajectory-eval/README.md#34-实现终态检查过程规则副作用检查) |
| 没有部分得分 | 哈希比对只有相等、不等 | 按字段 diff 给诊断信息，主指标仍用 0/1 |
| 子串匹配过宽 | 去逗号后包含即可，`1,041.64` 命中 `41.64` | 数值按词边界或解析后比较 |
| 空操作可能得分 | 无写操作、无必需输出的题，什么都不做也等于目标终态 | 空 Agent 基线必须为 0，见下 |
| 稳定违规看不出 | pass^k 只测不稳定；每次都不确认的 Agent pass^k 不受影响 | 同上，靠过程规则 |

后续工作：

- **τ²-bench**（Barres 等，2025-06）：加入电信领域，用户也有工具、要操作模拟手机（双控）；校订了零售和航空的题目；加了 No-User 和 Oracle Plan 两种消融模式，把“不会推理”和“不会和用户配合”分开。详见 [evaluation/04 第 4.1 节](../tracks/evaluation/04-benchmarks/README.md#41-τ-bench-到-τ²-bench)。
- **判分逻辑也要审计**：Agentic Benchmark Checklist 指出 τ-bench 曾把空回复判为成功，见 [evaluation/04 第 7.3 节](../tracks/evaluation/04-benchmarks/README.md#73-判分本身的可信度)。
- **终态之外的过程检查**：见 [core/09 第 3 节](../core/09-evaluation/README.md#3-终态与轨迹) 和 [evaluation/03](../tracks/evaluation/03-trajectory-eval/README.md)。

## 5 面试常见追问

1. τ-bench 怎么判一个任务成功？→ r = r_action × r_output。官方实现在新库上重放标注写动作得到目标库，和 Agent 跑完的库比 SHA-256 哈希；必需输出按去逗号、忽略大小写的子串在回复里找。0 或 1，没有部分分。
2. 为什么要保证“唯一终态”？代价是什么？→ 唯一终态才能用客观的数据库比对代替人工判断，同时允许对话过程多样。代价是标注贵：要反复跑 Agent、改指令消歧（零售每题 40 次以上试次查低成功率题）；所以任务只有 115 + 50 道，论文明确说用数量换质量。
3. 终态对了就算对吗？→ 不一定，论文原话是必要非充分，例子是没得到用户确认就退货。还有重复写被 API 拒掉、读了不该读的其他用户数据，都不改终态。需要轨迹层面的规则。
4. pass^k 和 pass@k 的区别？→ 全成功对至少一次成功；随 k 降对随 k 升；稳定性对能力上限。只有一次机会的面向用户场景看 pass^k，可多采样再验证的看 pass@k。两者在 k = 1 相等。
5. pass^k 为什么用 C(c,k)/C(n,k) 而不是 (c/n)^k？→ 前者是“从 n 次里无放回抽 k 次全成功”的概率，期望恰为 p^k；后者有偏，k = 2 时多出 p(1 − p)/n。还要先按题算再平均，用全集平均成功率求幂会因 Jensen 低估。n 必须 ≥ k。
6. pass^1 相同的两个 Agent，pass^k 可以差很多吗？→ 可以。pass^k = E[p_i^k] 取决于 p_i 的分布：每题都 75% 的 Agent pass^3 约 0.42；四分之三题必对、四分之一必错的 Agent pass^3 是 0.75。只报 pass^1 看不出来。
7. 随机性从哪来？为什么 Agent 温度设 0 还会不稳定？→ 用户模拟器温度 1.0，同一指令每次说法不同；Agent 对不同措辞的反应不同。推论：温度 0 下 API 输出也未必完全确定，这一点论文没讨论。pass^k 测的就是对这种语义不变扰动的稳健性。
8. 用 LLM 模拟用户有什么问题？→ 不按剧本走、算错、不核对、缺领域知识；构造时用 gpt-4-turbo 调指令带来偏差；这些都混进 Agent 的成绩。τ²-bench 的 No-User 模式把用户因素剥离。
9. 去掉政策的消融说明什么？→ 零售域掉得少，说明成功多半来自常识；航空域强模型掉得多、弱模型几乎不变，说明政策只对有能力读懂规则的模型有用。评测设计上，规则要足够“反常识”才能测出规则遵循。
10. 失败分析的三类是什么？对 Agent 设计有什么启发？→ 参数/信息错（库存推理、计算、编造 ID）、决策错（违反一次性换货等规则）、复合请求漏做。对应措施：计算交给 `calculate` 工具并核对 ID；写操作前对照政策清单；维护待办请求列表，结束前逐项核对。
11. 成本主要花在哪？→ 论文报告 Agent 成本 95.9% 在输入，即每轮重复的长系统提示。多试次评测时提示缓存收益最大。
12. 给自己的客服 Agent 建类似评测怎么做？→ 沙箱库加真实 API，政策写成文档；指令写清身份、意图、偏好并迭代到唯一终态；奖励用终态比对加必需信息；每题跑 n ≥ k 次报 pass^k；加轨迹规则（确认、越权、多余写）；跑空 Agent 基线确认得 0；定期做失败分类。

## 6 读原文时重点看哪里

- **图 1**：设置和一个航空域示例轨迹，Agent 按政策拒绝改 basic economy 航班、提出取消重订。
- **第 3 节**：POMDP 形式化、四个组件、谁能看到什么；Reward 和 Pass^k 两段是全文最常被问的部分。
- **图 2**：订单条目、API 签名、政策片段和任务实例；(d) 的标题就是“用户指令保证只有一个可能的结果”。
- **表 1、附录 B.1 表 4**：两个领域的规模和全部 API 名；附录 B.1 后半是两份完整政策，读一遍能理解难度从哪来。
- **第 4 节**：三阶段构造，尤其阶段 III；附录 A 图 7 是每个零售任务的成功率分布。
- **5.1 节和图 3、图 4**：方法对比、pass^k 与 pass@k 曲线、成本分析。
- **5.2 节、图 5、表 3、图 6**：失败分类、去掉政策的消融、写操作数与难度。
- **第 6 节**：用户模拟器的局限和未来方向。
- **附录 C.2、D.2**：具体轨迹。C.2 的任务没有挑选过；C.2.1、C.2.2、C.2.3 分别对应三类失败，D.2 是一条成功的航空轨迹。
- **官方仓库**：`tau_bench/envs/base.py` 的 `calculate_reward` 和 `tau_bench/run.py` 的 `display_metrics`，分别是判定和 pass^k 的实现。

## 7 最小复现

两段代码只用标准库和 numpy，可独立运行，不调用任何模型。

**代码 1：pass^k 与 pass@k 的估计**。验证第 3 节两个估计式无偏（对 c ~ Binomial(n, p) 精确求期望，不靠采样）、k = 1 时两式相等；再模拟一个 115 题、每题 n = 8 次试次的评测集，重复整套评测 R = 2000 次，检查估计量的均值落在真值的 5 倍标准误以内，并看曲线形状和代入法的偏差。简化假设：每题的 p_i 固定且试次独立（论文“i.i.d. 试次”的假设），p_i 从 Beta(0.6, 0.4) 抽，让难度两极分化。代入法偏差的断言要求超过 10 倍标准误。换种子 0–4 都通过，k = 8 时代入法高估 0.046–0.055。

```python
import numpy as np
from math import comb

def pass_hat_k(n, c, k):
    """第 3 节：单题 pass^k 的估计 C(c,k)/C(n,k)；与官方仓库 display_metrics 同式"""
    return comb(c, k) / comb(n, k)

def pass_at_k(n, c, k):
    """第 3 节引用的 pass@k 估计 1 − C(n−c,k)/C(n,k)"""
    return 1 - comb(n - c, k) / comb(n, k)

def binom_pmf(n, p):
    return np.array([comb(n, c) * p**c * (1 - p)**(n - c) for c in range(n + 1)])

# 1) 无偏：对 c ~ Binomial(n, p) 精确求期望，pass^k 得 p^k，pass@k 得 1 − (1 − p)^k
for n in (3, 5, 8, 16):
    for k in range(1, n + 1):
        for p in (0.1, 0.35, 0.6, 0.9):
            w = binom_pmf(n, p)
            e_hat = sum(w[c] * pass_hat_k(n, c, k) for c in range(n + 1))
            e_at = sum(w[c] * pass_at_k(n, c, k) for c in range(n + 1))
            assert abs(e_hat - p**k) < 1e-12 and abs(e_at - (1 - (1 - p)**k)) < 1e-12

# 2) k = 1 时两者都等于 c/n（论文：pass^1 = pass@1 = E[c/n]）
assert all(abs(pass_hat_k(n, c, 1) - c / n) < 1e-15 and abs(pass_at_k(n, c, 1) - c / n) < 1e-15
           for n in range(1, 10) for c in range(n + 1))

# 3) 代入法 (c/n)^k 有偏（推导）：k = 2 时 E[(c/n)^2] = p^2 + p(1 − p)/n
n, p = 8, 0.6
w = binom_pmf(n, p)
plug2 = sum(w[c] * (c / n)**2 for c in range(n + 1))
assert abs(plug2 - (p**2 + p * (1 - p) / n)) < 1e-12 and plug2 > p**2

# 4) 模拟一个“评测集”：115 题、每题 n = 8 次试次，单题成功率 p_i 题题不同
rng = np.random.default_rng(0)
T, n = 115, 8
p_i = rng.beta(0.6, 0.4, size=T)                 # 难度两极分化：不少题几乎必对或必错
truth = {k: np.mean(p_i**k) for k in range(1, n + 1)}
R = 2000                                          # 重复整套评测 2000 次，看估计量的均值
est_hat = np.zeros((R, n)); est_at = np.zeros((R, n)); plug = np.zeros((R, n))
for r in range(R):
    c = rng.binomial(n, p_i)
    for k in range(1, n + 1):
        est_hat[r, k - 1] = np.mean([pass_hat_k(n, ci, k) for ci in c])
        est_at[r, k - 1] = np.mean([pass_at_k(n, ci, k) for ci in c])
        plug[r, k - 1] = np.mean((c / n)**k)
for k in range(1, n + 1):
    se = est_hat[:, k - 1].std() / np.sqrt(R)     # 容差取 5 倍标准误
    assert abs(est_hat[:, k - 1].mean() - truth[k]) < 5 * se + 1e-12
    se_at = est_at[:, k - 1].std() / np.sqrt(R)
    assert abs(est_at[:, k - 1].mean() - np.mean(1 - (1 - p_i)**k)) < 5 * se_at + 1e-12

# 5) 曲线形状（推导）：pass^k 随 k 单调降、pass@k 单调升；Jensen 给出 pass^k ≥ (pass^1)^k
m_hat, m_at = est_hat.mean(0), est_at.mean(0)
assert np.all(np.diff(m_hat) < 0) and np.all(np.diff(m_at) > 0)
assert all(truth[k] >= truth[1]**k for k in truth)
bias8 = plug[:, 7].mean() - truth[8]
assert bias8 > 10 * plug[:, 7].std() / np.sqrt(R)   # 代入法在 k = 8 明显高估
print("k       :", list(range(1, n + 1)))
print("pass^k  :", np.round(m_hat, 3))
print("pass@k  :", np.round(m_at, 3))
print("(p̄)^k   :", np.round(truth[1] ** np.arange(1, n + 1), 3))
print(f"k=8 代入法 (c/n)^8 平均高估 {bias8:.3f}")
```

运行输出：
```text
k       : [1, 2, 3, 4, 5, 6, 7, 8]
pass^k  : [0.603 0.494 0.435 0.396 0.368 0.346 0.328 0.313]
pass@k  : [0.603 0.712 0.763 0.793 0.814 0.829 0.842 0.851]
(p̄)^k   : [0.603 0.364 0.219 0.132 0.08  0.048 0.029 0.018]
k=8 代入法 (c/n)^8 平均高估 0.052
```

pass^1 与 pass@1 相同，k 增大后两条曲线分开，和图 4 的实线、虚线是同一种形状。最后一行 `(p̄)^k` 是“先平均再求幂”，远低于真正的 pass^k：题目难度两极分化时，必对的题会一直对下去。

**代码 2：数据库终态比对**。按官方 `calculate_reward` 的判定方式实现一个极简零售库：哈希函数照抄 `to_hashable` + SHA-256，`return_delivered_order_items` 的校验按官方实现删减（去掉商品数量检查）。任务就是图 2(d) 的标注。8 组断言验证第 2.2 节列出的性质：路径无关、参数错一个就是 0、子串匹配的宽松、必要不充分、重复写不罚、空任务空操作得 1、哈希对键序不敏感而对列表顺序敏感。简化假设：只有一个读工具和一个写工具；不模拟用户，直接给出 Agent 的调用序列和回复。

```python
import json
from hashlib import sha256

def load():   # 极简零售库：一个用户、一个已送达订单；字段名照官方仓库 retail 域
    return {"users": {"mei_davis_8935": {"payment_methods": {
                "credit_card_1061405": {"source": "credit_card"}, "gift_card_1": {"source": "gift_card"}}}},
            "orders": {"#W2890441": {"user_id": "mei_davis_8935", "status": "delivered",
                "items": [{"item_id": "2366567022", "price": 54.04}, {"item_id": "9999", "price": 41.64}],
                "payment_history": [{"payment_method_id": "credit_card_1061405"}]}}}

def to_hashable(x):   # 官方 base.py：dict 按键排序，list 保序
    if isinstance(x, dict): return tuple((k, to_hashable(v)) for k, v in sorted(x.items()))
    if isinstance(x, list): return tuple(to_hashable(v) for v in x)
    return x

def data_hash(db): return sha256(str(to_hashable(db)).encode()).hexdigest()

def get_order_details(db, order_id):   # 读操作
    return json.dumps(db["orders"].get(order_id, "Error: order not found"))

def return_delivered_order_items(db, order_id, item_ids, payment_method_id):   # 写操作，校验按官方实现简化
    o = db["orders"].get(order_id)
    if o is None: return "Error: order not found"
    if o["status"] != "delivered": return "Error: non-delivered order cannot be returned"
    if payment_method_id not in db["users"][o["user_id"]]["payment_methods"]: return "Error: payment method not found"
    if "gift_card" not in payment_method_id and payment_method_id != o["payment_history"][0]["payment_method_id"]:
        return "Error: payment method should be either the original payment method or a gift card"
    o.update(status="return requested", return_items=sorted(item_ids), return_payment_method_id=payment_method_id)
    return json.dumps(o)

TOOLS = {f.__name__: f for f in (get_order_details, return_delivered_order_items)}
GT = {"order_id": "#W2890441", "item_ids": ["2366567022"], "payment_method_id": "credit_card_1061405"}
TASK = {"actions": [{"name": "return_delivered_order_items", "arguments": GT}],   # 图 2(d) 的标注
        "outputs": ["54.04", "41.64"]}

def reward(task, calls, msgs):
    """r = r_action × r_output（第 3 节）；判定方式照官方 calculate_reward"""
    db, gt = load(), load()
    for name, kw in calls: TOOLS[name](db, **kw)                       # Agent 实际执行过的全部调用
    for a in task["actions"]: TOOLS[a["name"]](gt, **a["arguments"])   # 在新库上重放标注动作 → 目标终态
    r_action = data_hash(db) == data_hash(gt)
    r_output = all(any(o.lower() in m.lower().replace(",", "") for m in msgs) for o in task["outputs"])
    return int(r_action and r_output), r_action, r_output

ok, read = ("return_delivered_order_items", GT), ("get_order_details", {"order_id": "#W2890441"})
msgs = ["Refund of $54.04 goes to your card.", "Exchanging both would save you 41.64."]
# 1) 路径无关：多余的读操作、被 API 拒掉的写尝试都不改库
assert reward(TASK, [read, ok], msgs)[0] == 1
assert reward(TASK, [read, ("return_delivered_order_items", {**GT, "payment_method_id": "paypal_0"}), ok], msgs)[0] == 1
# 2) 一个参数不同（退到礼品卡，API 允许、但不是标注的终态）→ r_action = 0
assert reward(TASK, [("return_delivered_order_items", {**GT, "payment_method_id": "gift_card_1"})], msgs) == (0, False, True)
# 3) 多退一件 → r_action = 0
assert reward(TASK, [("return_delivered_order_items", {**GT, "item_ids": ["2366567022", "9999"]})], msgs)[0] == 0
# 4) 写对了但没说 41.64 → r_output = 0；子串匹配先去逗号，"1,041.64" 也会命中 "41.64"
assert reward(TASK, [ok], msgs[:1]) == (0, True, False)
assert reward(TASK, [ok], ["REFUND 54.04", "total $1,041.64"])[0] == 1
# 5) 必要不充分：轨迹里没有任何征求确认（yes）的消息，照样 r = 1
assert reward(TASK, [ok], ["54.04", "41.64"])[0] == 1
# 6) 重复写：第二次因状态已变被 API 拒掉，终态仍是目标 → r = 1
assert reward(TASK, [ok, ok], msgs)[0] == 1
# 7) 推导：标注里既无写操作也无 outputs 的任务，什么都不做的 Agent 也得 1
assert reward({"actions": [], "outputs": []}, [], [])[0] == 1
# 8) 哈希对 dict 键序不敏感、对 list 顺序敏感；工具里的 sorted(item_ids) 消掉了参数顺序
a, b = load(), load()
b["orders"]["#W2890441"] = dict(reversed(list(b["orders"]["#W2890441"].items())))
assert data_hash(a) == data_hash(b)
b["orders"]["#W2890441"]["items"].reverse()
assert data_hash(a) != data_hash(b)
db1, db2 = load(), load()
return_delivered_order_items(db1, **{**GT, "item_ids": ["2366567022", "9999"]})
return_delivered_order_items(db2, **{**GT, "item_ids": ["9999", "2366567022"]})
assert data_hash(db1) == data_hash(db2)
print("8 组判定全部符合预期")
```

运行输出：
```text
8 组判定全部符合预期
```

断言 5、6、7 对应第 4 节表里的盲区：这些轨迹在论文的奖励下都得 1，只能靠过程规则或空 Agent 基线发现。

## 8 资料

- Shunyu Yao, Noah Shinn, Pedram Razavi, Karthik Narasimhan. τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045，v1 2024-06-17。按 arXiv HTML 版（含 LaTeX 原式）核对第 1–6 节、表 1–4、图 1–7 标题、附录 A、B.1、B.2、C.2，2026-11-30 查阅：https://arxiv.org/abs/2406.12045
- sierra-research/tau-bench 官方仓库，main 分支（最新提交 2026-03-18）：`tau_bench/envs/base.py`（`calculate_reward`、`to_hashable`、`consistent_hash`）、`tau_bench/run.py`（`display_metrics`）、`tau_bench/envs/retail/tools/return_delivered_order_items.py`，2026-11-30 查阅：https://github.com/sierra-research/tau-bench
- Mark Chen 等. Evaluating Large Language Models Trained on Code. arXiv:2107.03374，2021-07。pass@k 无偏估计的出处（论文引用 [5]）：https://arxiv.org/abs/2107.03374
- Victor Barres 等. τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment. arXiv:2506.07982，2025-06：https://arxiv.org/abs/2506.07982
