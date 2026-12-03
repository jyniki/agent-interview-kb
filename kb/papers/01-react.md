# 01 ReAct：推理与行动交替

> 论文：ReAct: Synergizing Reasoning and Acting in Language Models
> 作者：Shunyu Yao（第一作者）、Jeffrey Zhao、Dian Yu、Nan Du、Izhak Shafran、Karthik Narasimhan、Yuan Cao（Princeton、Google Research Brain team）
> arXiv：[2210.03629](https://arxiv.org/abs/2210.03629)，v1 2022-10-06（本文核对 v3，2023-03-10，ICLR 2023 版）
> 相关章节：[core/02 Agent 架构与设计模式](../core/02-agent-architecture/README.md)、[harness/01 Agent Loop 与 Harness 的边界](../tracks/harness/01-loop-and-harness/README.md)、[training/01 轨迹数据](../tracks/training/01-trajectory-data/README.md)
> 相关方向：core、harness、training

## 1 解决什么问题

论文发表前，“让模型推理”和“让模型行动”是两条分开的研究线（第 1 节）：

| 做法 | 代表 | 缺陷 |
|---|---|---|
| 只推理 | Chain-of-Thought（CoT） | 推理是“静态黑箱”，只用模型内部表示，不接触外部世界，没法随反馈更新知识，容易事实幻觉，错误沿推理链传播（图 1 (1b)） |
| 只行动 | WebGPT、SayCan 等用语言模型生成动作或计划 | 把多模态观察转成文本，让模型生成领域动作，再交给控制器执行；不对高层目标做抽象推理，也不维护支撑行动的工作记忆 |
| 半推理 | Inner Monologue（IM，Huang 等 2022b） | “内心独白”只复述当前状态的空间事实和还差什么，属于对环境反馈的反应 |

论文的判断（第 2 节）：当映射 `c_t ↦ a_t` 高度隐式、需要大量计算时，直接学这个映射很难。两个例子都在图 1：HotpotQA 上只行动的 Agent 综合不出最终动作（Act 4），因为它要对整段轨迹（问题、Act 1-3、Obs 1-3）做复杂推理；ALFWorld 上只行动的 Agent 看不出 sinkbasin 1 里没有 peppershaker 1，于是一直产生幻觉动作。

论文自述的四点贡献（第 1 节末）：提出基于提示的 ReAct 范式；在多个 Benchmark 的 few-shot 设置下展示它优于只推理或只行动；做系统消融，分别看行动对推理任务、推理对交互任务的作用；分析提示设置下的局限（推理和行动行为的支持有限），并做初步微调实验。

## 2 方法

### 2.0 符号表

| 符号 | 含义（原文位置） |
|---|---|
| `o_t ∈ O` | 第 t 步环境返回的观察，即本库说的工具结果（第 2 节） |
| `a_t ∈ A` | 作用于环境的动作，`A` 是任务原有的动作空间 |
| `c_t` | 第 t 步的上下文 `(o_1, a_1, …, o_{t−1}, a_{t−1}, o_t)` |
| `π(a_t | c_t)` | 策略；本文是冻结的 PaLM-540B 加 few-shot 示例 |
| `L` | 语言空间；从中选出的动作叫思考（thought）或推理轨迹 |
| `Â = A ∪ L` | ReAct 的扩展动作空间 |
| `n` | CoT-SC 的样本数（3.2 节；基线取 21） |

### 2.1 扩展动作空间（第 2 节）

```text
c_t     = (o_1, a_1, …, o_{t−1}, a_{t−1}, o_t)
a_t     ~ π(a_t | c_t),            a_t ∈ A
Â       = A ∪ L
â_t ∈ L ⇒ 不作用于环境、没有工具结果，c_{t+1} = (c_t, â_t)
â_t ∈ A ⇒ 环境执行，返回 o_{t+1}，c_{t+1} = (c_t, â_t, o_{t+1})
```

第二种转移原文没有写成式子，是按 `c_t` 的定义补出来的。这个形式化和本库 Agent 循环的写法一致，推导和最小循环实现见 [core/02 第 2.1 节](../core/02-agent-architecture/README.md#21-策略环境工具结果)，这里不重复。

两个从原文读出的要点：

- **思考不改变环境，只改变策略的输入**。所以 ReAct 不需要改环境或训练，只改提示词；代价是每多一次思考，就多一次模型调用和一段上下文。
- **`L` 无限大，在扩展空间里学策略需要很强的语言先验**。所以论文主要用冻结的 PaLM-540B 加 few-shot 示例，每个示例是人写的一条“动作、思考、工具结果”轨迹（附录 C）。脚注 1：附录 A.1 的 GPT-3 结果好于 PaLM-540B。

图 1 标出了思考的几类用途：分解目标、制定计划（2b Act 1；1d Thought 1）、注入常识（2b Act 1）、从工具结果中提取要点（1d Thought 2、4）、跟踪进度并切换计划（2b Act 8）、处理异常并调整计划（1d Thought 3）。

### 2.2 两种思考密度（第 2 节）

| 任务类型 | 思考怎么出现 | 原因 |
|---|---|---|
| 推理为主（HotpotQA、FEVER） | 稠密：每步都是 Thought → Action → Observation | 推理是主体 |
| 决策（ALFWorld、WebShop） | 稀疏：由模型自己决定思考和动作谁先谁后、什么时候出现 | 动作步数多，思考只需出现在最相关的位置 |

在提示格式上，两类任务的实现不同（附录 C）。HotpotQA、FEVER 的示例按编号写成 `Thought 1 / Action 1 / Observation 1 / …`。ALFWorld 把思考写成一个特殊动作 `> think: …`，环境对它固定回复 `OK.`（表 8）；WebShop 写成 `Action: think[…]`，同样回 `Observation: OK.`（表 6）。也就是说，在决策任务里“思考是不改变环境的动作”是字面实现的。

第 2 节列出的四个特点：A）直观、易设计，标注者在动作之上写下自己的想法即可，论文没有做专门的格式选择、思考设计或示例挑选；B）通用灵活；C）性能好且稳健，只从 1 到 6 个示例学习；D）与人对齐、可控，人可以检查推理，还能通过编辑思考在线纠正行为（图 5）。

![ReAct 把思考当成不改变环境的动作：左边是扩展动作空间的循环，冻结的 PaLM-540B 加 few-shot 示例从上下文 c_t 选出 â_t，选到思考只把它追加到上下文，选到 search、lookup、finish 这类动作才交给维基百科 API 执行并返回工具结果；右边是 HotpotQA 稠密写法的一条示意轨迹，Thought、Action、Observation 交替出现；左下是 ALFWorld 134 个未见游戏的总成功率，最好的 ReAct 提示 71%、ReAct-IM 53%、最差的 ReAct 提示 48%、最好的 Act 45%、BUTLER 37%；右下是知识任务上 ReAct 与 CoT 互有胜负，HotpotQA 27.4 对 29.4、FEVER 60.9 对 56.3；底部是两条回退规则](assets/react-trace.svg)

### 2.3 知识任务的设置（3.1 节）

两个数据集都用 question-only 设置：模型只拿到问题或待验证的陈述，看不到支撑段落，只能靠内部知识或和环境交互取知识。FEVER 的标签是 SUPPORTS、REFUTES、NOT ENOUGH INFO。

维基百科 API 只有三个动作：

```text
search[entity]   返回实体页面的前 5 句；页面不存在时返回维基搜索引擎给出的 top-5 相似实体
lookup[string]   返回当前页面中包含该字符串的下一句（模拟浏览器 Ctrl+F）
finish[answer]   结束任务并给出答案
```

论文明确说这个动作空间大多只能按准确的页面名取到段落的一小部分，比当时的词法或神经检索器弱得多；目的是模拟人怎样用维基百科，并逼模型用语言显式推理“下一步查什么”。

### 2.4 提示、基线与回退规则（3.2 节）

**ReAct 提示**：从训练集随机选 HotpotQA 6 条、FEVER 3 条，人工写成 ReAct 格式的轨迹作为示例；脚注 2：更多示例不再提升。思考的类型包括：分解问题（“I need to search x, find y, then find z”）、从工具结果提取信息、常识或算术推理（“1844 < 1989”）、引导改写搜索（“maybe I can search/look up x instead”）、综合最终答案。

**基线全部从 ReAct 轨迹消融得到**，格式见图 1 (1a-1c)：

| 基线 | 从 ReAct 轨迹里删掉什么 |
|---|---|
| Standard | 全部思考、动作、工具结果 |
| CoT | 动作和工具结果，只剩推理 |
| CoT-SC | 在 CoT 上解码温度 0.7 采 21 条，取多数答案 |
| Act | 思考，只剩动作和工具结果（形式上像 WebGPT，但 WebGPT 用模仿学习和 RL，任务和动作空间也不同） |

同一组示例消融出所有基线，比较的就只是“有没有思考 / 有没有行动”这一个变量。

**两条回退规则**：作者观察到 ReAct 更有据，CoT 推理结构更准确但容易幻觉，于是按启发式让模型在两者间切换：

```text
规则 A（ReAct → CoT-SC）：  ReAct 在 T_max 步内没给出答案  ⇒  改用 CoT-SC 的多数答案
                            T_max = 7（HotpotQA），5（FEVER）
规则 B（CoT-SC → ReAct）：  n 个 CoT-SC 样本里多数答案出现次数 < n/2  ⇒  改用 ReAct
```

`T_max` 的理由是更多步数不再提升 ReAct；脚注 3：答对的轨迹里，用到 7 步（HotpotQA）和 5 步（FEVER）的只占 0.84% 和 1.33%。用同样思路定步数上限的分析见 [core/02 第 6.1 节](../core/02-agent-architecture/README.md#61-步数上限怎么取)。

两条规则的两个性质（推导，第 7 节代码 2 验证）：

- 规则 A 的准确率是 `P(ReAct finish 且答对) + P(ReAct 没 finish) · Acc(CoT-SC | ReAct 没 finish)`。规则 A 只在 ReAct 没给答案时才看 CoT-SC，所以 CoT-SC 样本数 n 只影响少数题。
- 规则 B 的触发条件 `max_k count_k < n/2` 是多数答案的票数没过半。`n ≤ 2` 时最多票数至少 1 ≥ n/2，规则 B 永远不触发；n 越大，这个条件越能区分“内部知识够”和“不够”的题。规则 B 相对纯 CoT-SC 的增益可以精确拆成 `P(回退) × (回退题上 ReAct 的准确率 − 回退题上 CoT-SC 的准确率)`，只有在回退题上 ReAct 确实更准时才有正增益。

**微调**：手工大规模标注思考和动作很难，所以采用类似 STaR（Zelikman 等 2022）的自举：用 ReAct（以及其他基线各自的格式）生成的 3,000 条答对的轨迹微调 PaLM-8B 和 62B，给定问题解码整条轨迹（全部思考、动作、工具结果）。附录 B.1 的超参数：batch size 64；PaLM-8B 上 ReAct 和 Act 训 4,000 步，Standard 和 CoT 训 2,000 步；PaLM-62B 上 ReAct 和 Act 训 4,000 步，Standard 和 CoT 训 1,000 步。作者发现 ReAct 和 Act 一般能从更多步数、更多数据中获益，Standard 和 CoT 微调后很快退化。学习率等其余超参数原文没有给出。

“只保留答对的轨迹再做 SFT”在第一步等于 0/1 奖励的策略梯度，这个推导和 STaR 的 rationalization 见 [training/01 第 3.1 节](../tracks/training/01-trajectory-data/README.md#31-拒绝采样微调在优化什么) 和 [第 3.2 节](../tracks/training/01-trajectory-data/README.md#32-star用答案提示补上-0n-的题)。论文没有说明微调时工具结果的 token 是否计入 loss（未能核对）；本库的做法是 mask 掉，理由见 [training/01 第 7.1 节](../tracks/training/01-trajectory-data/README.md#71-规则)。

### 2.5 决策任务的设置（第 4 节）

**ALFWorld**：合成的文本游戏，与具身 Benchmark ALFRED 对齐，6 类任务（Pick、Clean、Heat、Cool、Look、Pick 2）。一个任务实例可能有 50 多个位置，专家策略也要 50 多步，所以要规划、跟踪子目标、系统地探索（例如逐个检查桌子找台灯）。环境内置的难点是判断常见物品可能放在哪（台灯多半在桌子、架子、梳妆台上），适合利用模型的预训练常识。

- 每类任务从训练集随机标注 3 条轨迹，稀疏思考负责：分解目标、跟踪子目标完成情况、决定下一个子目标、用常识推断去哪找东西和拿它做什么。
- 在 134 个未见过的评测游戏上测，按任务类型分别设置提示。为了稳健性，从 3 条标注轨迹里取 2 条的所有排列，每类任务构造 6 组提示。
- Act 提示用同样的轨迹去掉思考。示例是从训练集随机抽的，不偏向任何一方，所以是对“稀疏思考是否重要”的受控比较。
- 基线 BUTLER：每类任务在 10^5 条专家轨迹上做模仿学习。

**WebShop**：在线购物网站环境，118 万真实商品、1.2 万条人类指令，按 500 条测试指令评测。两个指标：平均得分（所选商品覆盖的目标属性比例，在所有回合上平均）和成功率（所选商品满足全部要求的回合比例）。Act 提示的动作是搜索、选商品、选选项、购买；ReAct 额外推理探索什么、何时购买、哪些选项和指令相关。基线：在 1,012 条人工标注轨迹上的模仿学习（IL），以及额外用 10,587 条训练指令做 RL 的 IL+RL。

**ReAct-IM 消融**（附录 B.2）：同一批专家轨迹重新标注成 IM 式的稠密外部反馈思考，只允许思考两件事：分解当前目标、当前要完成的子目标。它缺少三类思考：判断子目标何时完成、决定下一个子目标、让模型调用预训练知识判断物品可能在哪。示例提示见表 9。

## 3 关键实验结论

以下数字都是论文报告，基座模型除特别说明外是 PaLM-540B。

- **ReAct 稳定优于 Act**（表 1）。知识任务和决策任务都是如此。在知识任务里，推理的作用集中在综合最终答案（图 1 (1c-d)）；微调结果（图 3）也支持这一点。
- **ReAct 与 CoT 互有胜负**（3.3 节）。FEVER 上 ReAct 更好（论文报告 60.9 对 56.3），因为 SUPPORTS 和 REFUTES 的陈述可能只差一点（附录 D.1），检索准确、最新的知识更关键；HotpotQA 上 ReAct 略差（27.4 对 29.4）。
- **错误分析**（表 2）。从 ReAct 和 CoT 各抽 50 条答对、50 条答错的 HotpotQA 轨迹（按 EM 判），共 200 条人工标注。论文报告的比例：

| 类型 | 定义 | ReAct | CoT |
|---|---|---|---|
| 成功：真阳性 | 推理和事实都正确 | 94% | 86% |
| 成功：假阳性 | 推理或事实是幻觉 | 6% | 14% |
| 失败：推理错误 | 推理错误，包括跳不出重复步骤 | 47% | 16% |
| 失败：搜索结果错误 | 搜索返回空或没有有用信息 | 23% | - |
| 失败：幻觉 | 推理或事实是幻觉 | 0% | 56% |
| 失败：标签歧义 | 预测对但没精确匹配标签 | 29% | 28% |

  读法：幻觉是 CoT 的主要失败模式；ReAct 的交替结构提高了有据性，但限制了推理的灵活性，推理错误更多。ReAct 特有的一种模式是反复生成之前的思考和动作，被归入推理错误；脚注 4 猜测与贪心解码有关，更好的解码（例如束搜索）可能有帮助。搜索没返回有用信息会把推理带偏、很难恢复。论文把这概括为事实性和灵活性的取舍，并以此作为组合两种方法的动机。附录 E.1 给了每类的示例。

- **组合最好**（表 1、图 2）。HotpotQA 上最好的是 ReAct → CoT-SC，FEVER 上是 CoT-SC → ReAct；两种组合在各个样本数下都稳定好于 CoT-SC，只用 3 到 5 个样本就达到 21 个样本的 CoT-SC 水平。
- **微调后 ReAct 反超**（图 3）。PaLM-8B、62B 直接提示时 ReAct 在四种方法里最差，因为从上下文示例里很难同时学会推理和行动；只用 3,000 条轨迹微调后，ReAct 成为四种里最好的：微调后的 8B ReAct 超过所有 62B 提示方法，微调后的 62B ReAct 超过所有 540B 提示方法。微调 Standard、CoT 明显不如微调 ReAct、Act：前者等于教模型背（可能是幻觉的）知识，后者教的是怎样（推理并）行动去取信息，更能泛化。
- **稀疏思考的价值**（表 3）。ALFWorld 上论文报告最好的 ReAct 提示总成功率 71%，最好的 Act 45%，BUTLER 37%；最差的 ReAct 提示（48%）也超过两者的最好结果。6 组受控提示上 ReAct 相对 Act 都更好，相对提升 33% 到 90%，平均 62%。Act 的典型失败是不会把目标拆成子目标，或丢失环境当前状态。表 3 注明除 BUTLER 用束搜索外都用贪心解码。
- **WebShop**（表 4）。论文报告 one-shot Act 已与 IL、IL+RL 相当；加上稀疏推理后，ReAct 的成功率比之前最好的方法绝对高 10 个百分点。ReAct 更会通过推理在嘈杂的工具结果和动作之间搭桥，找出和指令相关的商品与选项。但离人类专家还远，专家会做多得多的商品探索和查询改写。
- **ReAct 优于 IM 式思考**（表 3）。总成功率论文报告 71 对 53，六类任务里五类占优。ReAct-IM 常判断不出子目标是否完成、下一个子目标是什么，也找不准物品可能在哪。
- **换模型也成立**（附录 A.1、表 5）。GPT-3（text-davinci-002，贪心解码）在 HotpotQA 的 500 道随机验证题和 ALFWorld 全部 134 个任务上都好于 PaLM-540B，作者猜测是因为它经过了指令跟随微调。
- **能拿到最新知识**（附录 A.2、图 4）。一道问酒店房间数的 HotpotQA 题，标签已过时；Standard、CoT 幻觉，Act 有网络访问但缺少推理引导而失败，只有 ReAct 查到了最新答案。这也说明部分“失败”其实是标签问题。
- **人可以改思考来纠正行为**（附录 A.3、图 5）。ALFWorld 里删掉 Act 17 的一句幻觉思考、在 Act 23 补一句提示，Agent 就改变行为并完成任务。作者指出这种“在线改策略”对 Act 和之前的 RL 方法很难：人改不了参数，改几个动作也带不动后续行为。

## 4 局限与后续工作

论文自己承认的局限：

- 动作空间大的复杂任务需要更多示例才能学好，很容易超出上下文学习的输入长度（第 6 节）。
- 提示方式下能支持的推理和行动行为有限；所有提示方法都离领域专用的 SOTA 差距很大（表 1），作者认为用更多高质量人工标注微调、多任务训练、与 RL 结合是方向（3.3 节、第 6 节）。
- 重复循环被归为推理错误，作者猜测和贪心解码有关（脚注 4）。
- 主实验用的 PaLM 不开放；为了可复现，附录 C 给了全部提示，附录 A.1 补了 GPT-3 实验（可复现性声明）。
- 接入外部环境有风险（查到不当或隐私信息、做出有害动作）。实验只用了维基百科和 WebShop 这类没有隐私信息、动作空间里没有危险动作的环境：不能真的买东西，也不能编辑维基（伦理声明）。
- WebShop 上离人类专家还远，专家的商品探索和查询改写对提示方法仍然困难（第 4 节）。

后续工作：

- 原生函数调用把 Action 变成结构化输出，但“推理 → 行动 → 工具结果”的循环没变，见 [core/02 第 4.7 节](../core/02-agent-architecture/README.md#47-react)。每个工具步一次模型调用、输入 token 随步数二次增长的代价模型见 [core/02 第 4.11 节](../core/02-agent-architecture/README.md#411-实现延迟与-token-的代价模型)。
- 论文的 `T_max` 是回退触发器，不是安全保证。循环为什么加步数上限就一定会停、循环检测怎么写，见 [harness/01 第 3.4 节](../tracks/harness/01-loop-and-harness/README.md#34-为什么加了步数上限就一定会停) 和 [第 7 节](../tracks/harness/01-loop-and-harness/README.md#7-三种失败模式与检测)。
- 论文结尾提到的“与强化学习结合”，在 Search-R1 这类工作里成了现实：模型通过 RL 学会何时检索，见 [08 Search-R1](08-search-r1.md) 和 [training/04 Agentic RL](../tracks/training/04-agentic-rl/README.md)。
- 同一作者后来提出 τ-bench，评测这类 Agent 在多轮对话里能否遵守政策，见 [10 τ-bench](10-tau-bench.md)。

## 5 面试常见追问

1. ReAct 和 CoT 的本质区别是什么？→ CoT 只在语言空间里推理，依赖模型内部知识；ReAct 把思考当成不影响环境的动作（`Â = A ∪ L`），和真实动作交替，推理决定查什么，查到的结果再修正推理。前者容易幻觉，后者推理灵活性下降、受检索质量影响（表 2）。
2. 思考“不影响环境”在形式化里体现在哪？→ `â_t ∈ L` 时没有工具结果，`c_{t+1} = (c_t, â_t)`；它只改变策略下一步的输入。ALFWorld 的实现里 think 是一个动作，环境固定回 `OK.`。
3. 为什么 ReAct 在 HotpotQA 上不如 CoT，在 FEVER 上更好？→ 表 2：交替结构限制推理灵活性，推理错误 47%（含重复循环），搜索无用信息 23%；维基 API 很弱。FEVER 的支持和反驳陈述可能只差一点，检索精确事实的价值更大。
4. 基线是怎么构造的？为什么这样设计？→ 都从同一组 ReAct 轨迹消融：删全部得 Standard，删动作和工具结果得 CoT，删思考得 Act。比较的只是“有没有思考 / 有没有行动”，排除了示例内容不同的干扰。ALFWorld 上 6 组提示排列也是为了排除示例选择的影响。
5. 两条回退规则是什么？各适合什么情况？→ 规则 A：ReAct 在 7 步（HotpotQA）或 5 步（FEVER）内没给答案就用 CoT-SC；规则 B：多数答案票数少于 n/2 就用 ReAct。规则 B 的增益是 `P(回退) × (回退题上 ReAct 准确率 − CoT-SC 准确率)`，所以要求“投票不过半”能真正识别出内部知识不够的题。n ≤ 2 时规则 B 永远不触发。
6. 步数上限 7 和 5 怎么定的？→ 更多步数不再提升 ReAct；答对的轨迹里用到上限的只占 0.84% 和 1.33%（脚注 3）。工程上同样按成功轨迹的步数分布加余量定，再单独统计因超限失败的比例。
7. 决策任务里为什么用稀疏思考？→ ALFWorld 一条轨迹几十步，大部分是机械动作；思考只在分解目标、判断子目标完成、决定下一个子目标、推断物品位置时插入。表 3 的 6 组受控提示里 ReAct 都好于 Act。
8. ReAct 和 Inner Monologue 有什么区别？→ IM 的独白只复述环境状态和还差什么；ReAct-IM 消融只允许思考“分解当前目标”和“当前子目标”，缺少判断子目标完成、决定下一个子目标、调用常识找物品的思考。表 3 里总成功率 71 对 53。
9. 小模型直接用 ReAct 提示效果差，怎么办？→ 图 3：8B、62B 提示时 ReAct 最差，用 3,000 条答对轨迹微调后反超。超参数：batch 64，ReAct 训 4,000 步。微调 CoT 是背知识，微调 ReAct 是学怎么查，后者泛化更好。今天的做法是轨迹 SFT 再加 RL。
10. 用 ReAct 自己生成的正确轨迹微调，会有什么问题？→ 这是拒绝采样自举：只有答对的题有样本，模型完全做不对的题永远没有梯度；答对但过程错的轨迹（表 2 的假阳性 6%）也会被学进去。见 [training/01 第 3.1 节](../tracks/training/01-trajectory-data/README.md#31-拒绝采样微调在优化什么)。
11. ReAct 的重复循环怎么处理？→ 论文只猜测与贪心解码有关、建议更好的解码；工程上靠 Harness：相同（调用, 结果）连续出现就停，再加步数上限作为硬保证。
12. 今天还有必要写 Thought: / Action: 这种文本格式吗？→ 大多数系统改用原生函数调用，动作是结构化 JSON，解析更可靠；思考部分由模型自带的推理能力承担。但循环结构、工具结果写回上下文、需要终止条件，这些和 ReAct 一样。

## 6 读原文时重点看哪里

- **图 1**：四种提示方式（Standard、CoT、Act、ReAct）在同一道 HotpotQA 题上的对比，以及 ALFWorld 上 Act 和 ReAct 的对比，一张图讲清动机。
- **第 2 节**：扩展动作空间的形式化、思考的几类用途、A 到 D 四个特点、脚注 1。
- **3.1、3.2 节和脚注 2、3**：维基 API 的三个动作、基线怎么从 ReAct 轨迹消融出来、两条回退规则和步数上限的依据。
- **表 2 和脚注 4**：成功和失败模式的人工分类，“事实性与灵活性取舍”的依据，以及重复循环的成因猜测。
- **表 1、图 2、图 3**：组合方法随 CoT-SC 样本数的变化；提示与微调在 8B、62B、540B 上的对比。
- **第 4 节、表 3、表 4**：ALFWorld 的 6 组提示排列、WebShop 的两个指标、ReAct-IM 消融。
- **附录 A**：A.1 的 GPT-3 实验（表 5）、A.2 的过时标签（图 4）、A.3 的人在回路编辑思考（图 5）。
- **附录 B**：微调超参数（B.1）、IM 式思考的定义（B.2）。
- **附录 C**：所有任务的完整提示，ALFWorld 的 `> think:` 和 WebShop 的 `think[…]` 格式（表 6 到表 9）。

## 7 最小复现

两段代码只用 numpy 和标准库，固定随机种子，可独立运行，换种子 0 到 5 都通过。所有环境和概率都是虚构的，只用来检验结构性结论，不复现论文的数字。

**代码 1：只推理、只行动、IM 式、交替四种策略**。确定性环境：8 个位置，物品位置按常识先验 p 抽一次，之后环境完全确定；最多去 B = 3 个位置，然后必须 finish。简化假设：四种策略都知道先验 p（相当于模型的预训练常识），区别只在用不用环境、思考里写了什么：

- 只推理：不碰环境，直接回答先验最大的位置（对应 CoT 只用内部知识）；
- 只行动：每步按 p 采样一个位置，上下文里没有思考记录“去过哪”，会重复去同一处（对应 Act 丢失环境状态）；
- IM 式：思考只复述“去过的位置都没有”，所以不再重复，但不按常识排出搜索顺序，仍按 p 随机挑（对应 ReAct-IM 缺少常识推理）；
- 交替：第一步思考按常识排出搜索顺序，之后跟踪进度、逐个检查（对应 ReAct 的分解目标和跟踪进度）。

四种策略都有闭式成功率（推导）：只推理是 `max p`；只行动是 `Σ p_i [1 − (1 − p_i)^B + (1 − p_i)^B p_i]`；IM 式是按 p 不放回挑 B+1 个位置覆盖到物品的概率；交替是前 B+1 大的 p 之和。S = 40,000 回合，容差取 5 倍标准误 `5√(P(1−P)/S)`。

```python
import numpy as np

# 环境：一个确定性的“找东西”小游戏。8 个位置，物品放在哪个位置由常识先验 p 决定（例如胡椒瓶多半在橱柜、台面）
p = np.array([0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02])   # 已按先验从大到小排好
L, B, S = len(p), 3, 40_000         # 位置数、动作预算（最多去 B 个位置）、模拟回合数

def env_step(obj_loc, action):
    """确定性环境：go to i 返回“看到/没看到”，finish[i] 结束。思考不进环境。"""
    kind, i = action
    return ("你看到了物品" if i == obj_loc else "这里没有") if kind == "go" else None

def run(policy, obj_loc, rng):
    """通用循环：思考只追加到上下文，c_{t+1} = (c_t, 思考)；动作追加 (动作, 工具结果)。"""
    ctx = [("task", "找到物品并 finish 它所在的位置")]
    for _ in range(2 * B + 2):
        kind, x = policy(ctx, rng)
        if kind == "think":
            ctx.append(("thought", x))                      # 没有工具结果
        elif kind == "go":
            ctx.append(("action", x)); ctx.append(("obs", env_step(obj_loc, ("go", x))))
        else:
            return x == obj_loc                              # finish[x]
    return False

def n_go(ctx):  return sum(1 for r, _ in ctx if r == "action")
def found(ctx): return next((ctx[k - 1][1] for k, (r, o) in enumerate(ctx) if r == "obs" and o == "你看到了物品"), None)

def reason_only(ctx, rng):          # 只推理：不碰环境，按常识直接回答最可能的位置
    return ("finish", int(np.argmax(p)))

def act_only(ctx, rng):             # 只行动：有语言先验（按 p 选位置），但没有思考记下“去过哪”，会重复去同一处
    f = found(ctx)
    if f is not None: return ("finish", f)
    if n_go(ctx) == B: return ("finish", int(rng.choice(L, p=p)))   # 预算用完：猜一个
    return ("go", int(rng.choice(L, p=p)))

def im_style(ctx, rng):             # IM 式思考：只复述环境反馈（“去过哪、都没看到”），不按常识排出搜索顺序
    f = found(ctx)                  # 动作仍按语言先验 p 采样，但复述让它不再重复去过的位置
    if f is not None: return ("finish", f)
    if ctx[-1][0] == "obs": return ("think", "复述：去过的位置都没有")
    visited = [x for r, x in ctx if r == "action"]
    w = p.copy(); w[visited] = 0
    return ("finish" if n_go(ctx) == B else "go", int(rng.choice(L, p=w / w.sum())))

def react(ctx, rng):                # 交替：先用思考按常识排序，再跟踪进度，只去没去过的位置
    f = found(ctx)
    if f is not None: return ("finish", f)
    if not any(r == "thought" for r, _ in ctx):
        return ("think", list(np.argsort(-p)))          # “物品更可能在 0、1、2……，逐个查”
    plan = next(x for r, x in ctx if r == "thought")
    visited = {x for r, x in ctx if r == "action"}
    todo = [i for i in plan if i not in visited]
    if n_go(ctx) == B: return ("finish", todo[0])
    return ("go", todo[0])

def im_exact():
    """推导：按 p 不放回地依次挑 B+1 个位置（前 B 个去看，第 B+1 个直接 finish），物品落在其中任一个就成功。
    枚举所有长度 B+1 的有序选择，成功概率 = Σ P(这个顺序) · Σ_{i∈顺序} p_i。"""
    from itertools import permutations
    tot = 0.0
    for seq in permutations(range(L), B + 1):
        pr, left = 1.0, 1.0
        for i in seq:
            pr *= p[i] / left; left -= p[i]
        tot += pr * p[list(seq)].sum()
    return tot

rng = np.random.default_rng(0)
locs = rng.choice(L, size=S, p=p)
emp = {name: np.mean([run(pol, int(o), rng) for o in locs]) for name, pol in
       [("只推理", reason_only), ("只行动", act_only), ("IM 式", im_style), ("交替", react)]}

# 闭式解（推导）：只推理 = max p；只行动 = Σ p_i [1 − (1 − p_i)^B + (1 − p_i)^B · p_i]（B 次没碰到再按 p 猜一次）
# 交替 = 前 B 大的 p 之和 + 第 B+1 大的 p（预算用完时 finish 下一个没去过的位置）
q = 1 - p
theory = {"只推理": p.max(),
          "只行动": float(np.sum(p * (1 - q ** B + q ** B * p))),
          "IM 式": im_exact(),
          "交替": float(np.sort(p)[::-1][:B + 1].sum())}
for k in emp:
    se = np.sqrt(theory[k] * (1 - theory[k]) / S)
    assert abs(emp[k] - theory[k]) < 5 * se, (k, emp[k], theory[k])
    print(f"{k}: 模拟 {emp[k]:.4f}，闭式 {theory[k]:.4f}（±{5 * se:.4f}）")
assert theory["交替"] > theory["IM 式"] > theory["只行动"] > theory["只推理"]
```

运行输出：
```text
只推理: 模拟 0.2953，闭式 0.3000（±0.0115）
只行动: 模拟 0.5359，闭式 0.5383（±0.0125）
IM 式: 模拟 0.6766，闭式 0.6756（±0.0117）
交替: 模拟 0.8010，闭式 0.8000（±0.0100）
```

读法：交替 > IM 式 > 只行动 > 只推理，和表 3 的定性顺序（ReAct > ReAct-IM，ReAct > Act）一致。只行动和 IM 式的差距来自“思考记下去过哪”，IM 式和交替的差距来自“思考里有常识排序”。这个玩具里四种策略的先验相同，所以差距全部来自策略结构；论文里的差距还混有模型能力和提示的影响。

**代码 2：ReAct 与 CoT-SC 的两条回退规则**（3.2 节）。简化假设：一半题内部知识够用（单条 CoT 答对 0.70），一半不够（0.10），答错时在 10 个幻觉答案里均匀选；ReAct 在步数上限内 finish 的概率 0.80，finish 时答对 0.60，与题是否“记得”无关，与 CoT 独立。多数投票并列时随机选。Q = 40,000 题，容差取 5 倍标准误。检查五件事：n ≤ 2 时规则 B 永不触发；规则 A 的闭式；规则 B 的触发概率等于多项分布的精确值；触发条件把“不记得”的题筛了出来；规则 B 的增益恒等式和正增益。

```python
import numpy as np
from math import factorial

rng = np.random.default_rng(0)
Q, K = 40_000, 10                                # 题数；每题 1 个正确答案 + K 个可能的幻觉答案
known = rng.random(Q) < 0.5                      # 一半题内部知识够用（假设）
p_cot = np.where(known, 0.70, 0.10)              # 单条 CoT 答对的概率；答错时在 K 个幻觉答案里均匀选
p_done, p_hit = 0.80, 0.60                       # ReAct 在步数上限内 finish 的概率；finish 时答对的概率

def cot_answers(n):
    """每题 n 条温度采样的 CoT：0 是正确答案，1..K 是幻觉答案。"""
    right = rng.random((Q, n)) < p_cot[:, None]
    return np.where(right, 0, rng.integers(1, K + 1, size=(Q, n)))

def majority(ans):
    counts = np.stack([(ans == k).sum(1) for k in range(K + 1)], 1)
    noisy = counts + 0.1 * rng.random(counts.shape)   # 并列时随机选一个，不偏向正确答案
    return noisy.argmax(1), counts.max(1)

react_done = rng.random(Q) < p_done              # 规则 A 的触发条件取反：在 7 步（HotpotQA）内 finish
react_ok = react_done & (rng.random(Q) < p_hit)  # ReAct 靠检索，答对与否和“记不记得”无关（假设）

def run(n):
    maj, cnt = majority(cot_answers(n))
    sc_ok = maj == 0
    backoff = cnt < n / 2                                  # 规则 B 的触发条件：多数答案出现次数 < n/2
    acc_a = np.where(react_done, react_ok, sc_ok)          # 规则 A：ReAct → CoT-SC
    acc_b = np.where(backoff, react_ok, sc_ok)             # 规则 B：CoT-SC → ReAct
    return sc_ok, acc_a, acc_b, backoff

def p_backoff_exact(pc, n):
    """推导：n 条样本在 1 + K 个答案上服从多项分布，枚举计数向量求 P(最大计数 < n/2)。"""
    probs = [pc] + [(1 - pc) / K] * K
    def rec(i, left, w, mx):
        if i == K:                                         # 最后一格拿走剩下的 left 条
            return w * probs[i] ** left / factorial(left) if max(mx, left) < n / 2 else 0.0
        return sum(rec(i + 1, left - c, w * probs[i] ** c / factorial(c), max(mx, c)) for c in range(left + 1))
    return factorial(n) * rec(0, n, 1.0, 0)

se = lambda x, m: 5 * np.sqrt(max(x * (1 - x), 1e-12) / m)   # 5 倍标准误

for n in (1, 2, 3, 5, 21):
    sc, a, b, bo = run(n)
    print(f"n={n:2d}  CoT-SC {sc.mean():.3f}  ReAct→CoT-SC {a.mean():.3f}  CoT-SC→ReAct {b.mean():.3f}  "
          f"回退率 记得 {bo[known].mean():.3f} / 不记得 {bo[~known].mean():.3f}")
    if n <= 2:
        assert not bo.any()                     # n ≤ 2 时最大计数 ≥ 1 ≥ n/2，规则 B 永不触发

sc, a, b, bo = run(5)
# 1) 规则 A 的闭式（推导）：ReAct 是否 finish 与 CoT 独立，Acc_A = p_done·p_hit + (1 − p_done)·Acc(CoT-SC)
assert abs(a.mean() - (p_done * p_hit + (1 - p_done) * sc.mean())) < se(0.5, Q)
# 2) 规则 B 的触发概率等于多项分布的精确值（n = 5：最大计数 ≤ 2）
for mask, pc in ((known, 0.70), (~known, 0.10)):
    ex = p_backoff_exact(pc, 5)
    assert abs(bo[mask].mean() - ex) < se(ex, mask.sum()), (bo[mask].mean(), ex)
# 3) 触发条件是“内部知识不够”的代理：不记得的题回退率远高于记得的题；被回退的题上 CoT-SC 也明显更差
assert bo[~known].mean() > 3 * bo[known].mean()
assert sc[bo].mean() + 0.2 < sc[~bo].mean()
# 4) 规则 B 的增益恒等式（推导）：Acc_B − Acc_SC = P(回退) · (ReAct 在回退题上的准确率 − CoT-SC 在回退题上的准确率)
gain = bo.mean() * (react_ok[bo].mean() - sc[bo].mean())
assert abs((b.mean() - sc.mean()) - gain) < 1e-12
# 5) 不记得的题单条 CoT 只有 0.10 答对，正确答案在投票里不占优，回退题上 CoT-SC 很差，规则 B 净增益为正；增益的标准误不超过 √(1/Q)
assert gain > 5 / np.sqrt(Q)
print(f"n=5：精确回退率 记得 {p_backoff_exact(0.7, 5):.3f} / 不记得 {p_backoff_exact(0.1, 5):.3f}；"
      f"回退题上 CoT-SC {sc[bo].mean():.3f}、ReAct {react_ok[bo].mean():.3f}；规则 B 增益 {gain:+.3f}")
```

运行输出：
```text
n= 1  CoT-SC 0.399  ReAct→CoT-SC 0.560  CoT-SC→ReAct 0.399  回退率 记得 0.000 / 不记得 0.000
n= 2  CoT-SC 0.396  ReAct→CoT-SC 0.558  CoT-SC→ReAct 0.396  回退率 记得 0.000 / 不记得 0.000
n= 3  CoT-SC 0.469  ReAct→CoT-SC 0.574  CoT-SC→ReAct 0.629  回退率 记得 0.191 / 不记得 0.741
n= 5  CoT-SC 0.526  ReAct→CoT-SC 0.585  CoT-SC→ReAct 0.683  回退率 记得 0.163 / 不记得 0.927
n=21  CoT-SC 0.556  ReAct→CoT-SC 0.592  CoT-SC→ReAct 0.733  回退率 记得 0.026 / 不记得 1.000
n=5：精确回退率 记得 0.161 / 不记得 0.928；回退题上 CoT-SC 0.196、ReAct 0.480；规则 B 增益 +0.156
```

读法：n = 5 时，不记得的题有 93% 触发规则 B，记得的题只有 16%；回退题上 CoT-SC 只有约 0.20，ReAct 有约 0.48，所以规则 B 净增益为正。规则 A 对 n 不敏感，因为只有 ReAct 没 finish 的 20% 题会用到 CoT-SC。这组参数下规则 B 在 n = 3、5 时已经超过 n = 21 的 CoT-SC，与图 2 的定性结论一致；但这依赖“ReAct 在内部知识不够的题上更准”这个假设。把幻觉答案集中到少数几个时，错误答案也能凑出过半票数，规则 B 就识别不出这些题：把 K 改成 2 再跑，n = 5 时两类题的回退率只有约 0.11 和 0.18，增益降到约 +0.03。论文里两种组合各在一个任务上最好，说明哪条规则更好取决于任务的这类性质。

## 8 资料

- Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao. ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629，v1 2022-10-06，v3 2023-03-10（ICLR 2023）。本文按 v3 PDF 核对第 1 到 6 节、表 1 到表 9、图 1 到图 5、脚注 1 到 6、附录 A、B、C，2026-11-30 查阅：https://arxiv.org/abs/2210.03629
