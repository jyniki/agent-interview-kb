# 03 DeepSeek-R1：用规则奖励做大规模 RL

> 论文：DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
> 作者：DeepSeek-AI（作者按贡献角色分组列出，arXiv 首位为 Daya Guo）
> arXiv：[2501.12948](https://arxiv.org/abs/2501.12948)，v1 2025-01-22，v2 2026-01-04（本文核对 v2 HTML。v2 与 Nature 正式发表版对齐，正文和附录结构与 v1 有较大调整）
> 正式发表：Nature 645, 633–638，2025-09-17 在线，doi:10.1038/s41586-025-09422-z（只核对了题录信息，正文按 arXiv v2 核对）
> 相关章节：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md)、[training/05 奖励与 Verifier](../tracks/training/05-reward-verifier/README.md)、[training/01 轨迹数据](../tracks/training/01-trajectory-data/README.md)、[core/05 规划与推理](../core/05-planning-reasoning/README.md)
> 相关方向：training

这篇论文的算法部分很薄：GRPO 原样沿用 [02 DeepSeekMath](02-deepseekmath-grpo.md)，组内基线、k3 估计量、梯度系数的推导都在 [training/03 第 2 节](../tracks/training/03-grpo-family/README.md#2-原始-grpo从策略梯度到组内基线)，这里不重复。拒绝采样为什么能自举、为什么在 0/N 的题上饱和，见 [training/01 第 3.1 节](../tracks/training/01-trajectory-data/README.md)；R1 数据流水线的概述在同章 3.4 节。二值奖励下优势的形状见 [training/05 第 2.2 节](../tracks/training/05-reward-verifier/README.md)。本文负责原文细节：每个式子的原样、每个阶段的超参数和数据量、奖励的实现边界、作者承认的局限，以及几笔可以自己核算的账。

## 1 解决什么问题

之前提升推理能力的两条路：

| 做法 | 缺陷 |
|---|---|
| CoT 提示（few-shot 示例或“Let's think step by step”） | 能力受限于模型已有水平，复杂问题仍不够 |
| 后训练阶段学习人工标注的多步推理轨迹 | 依赖人工标注，难以扩展，带入标注者的认知偏差；模型只能模仿人的思路，上限被示例卡住 |

论文的问题是：能不能几乎不用人工推理轨迹，只靠 RL 和“答案对不对”的信号，让模型自己发展出推理能力。第 6 节的结论把条件说得很具体：关键不在大规模人工标注，而在三样东西，难题、可靠的 verifier、足够的 RL 算力。附录 A.2 还给了跳过 SFT 的理由：人写的回答常常省掉显式的反思和验证步骤，拿它做 SFT 目标可能妨碍模型探索。

## 2 方法

论文有两个主角：R1-Zero 回答“纯 RL 行不行”，R1 回答“怎么做成一个好用的模型”。

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| `q`、`P(Q)`、`G`、`o_i` | 问题；RL 题库的分布；每题采样数（R1 取 16）；组内第 i 个完整回答 |
| `π_θ`、`π_θold`、`π_ref`、`ρ_i` | 当前策略；采样时的旧策略；参考模型（每 400 步换成最新策略）；比率 `π_θ(o_i|q) / π_θold(o_i|q)` |
| `r_i`、`A_i`、`ε`、`β` | 第 i 个回答的标量奖励；式 3 的组内标准化优势；clip 范围；KL 系数 |
| `Reward_acc`、`Reward_format`、`Reward_language` | 准确性奖励（0/1）；格式奖励；语言一致性奖励（式 7）。Dev-1 到 Dev-3 是 R1 流水线的中间检查点（图 2） |

### 2.1 GRPO 目标（2.1 节，式 1 到式 3）

以下按 v2 HTML 里的 LaTeX 原式转写，正负号已逐项核对：

```text
J_GRPO(θ) = E[q~P(Q), {o_i}_{i=1..G}~π_θold(O|q)]
    (1/G) Σ_i ( min( ρ_i A_i , clip(ρ_i, 1−ε, 1+ε) A_i ) − β · D_KL(π_θ ‖ π_ref) )      （式 1）
D_KL(π_θ ‖ π_ref) = π_ref(o_i|q)/π_θ(o_i|q) − log( π_ref(o_i|q)/π_θ(o_i|q) ) − 1          （式 2）
A_i = (r_i − mean({r_1 … r_G})) / std({r_1 … r_G})                                       （式 3）
```

附录 A.3 的式 11 到式 13 与式 1 到式 3 逐字相同。要注意的三点：

- **按整个回答书写**。式子里没有 token 下标和 `1/|o_i|`，是 DeepSeekMath 式 3 的简写。不要和 [06 GSPO](06-gspo.md) 的序列级比率混淆（GSPO 的比率还开 `1/|y_i|` 次方）。3.2.1 节说 clip 太小会“截断大量 token 的梯度”，说明实现里比率是 token 级的；这是从措辞推出来的，原文没有写出 token 级的式子。
- **KL 在 loss 里，不在奖励里**。式 2 是 Schulman 的 k3 估计量，为什么无偏非负见 [training/03 第 2.4 节](../tracks/training/03-grpo-family/README.md)。附录 A.3 给了放在 loss 里的理由，见第 3 节。
- **std 的口径**。原文没写用总体还是样本标准差，也没写分母加多大的 ε 防除零（代码里自选）。全对或全错的组 std 为 0，优势应取 0。

**ε = 10 意味着什么**（推导，第 7 节第一段验证）。比率 ρ ≥ 0，下界 1 − ε = −9 永远不起作用；A < 0 时 min 总是取 ρA，负优势完全不 clip；A > 0 时只有 ρ > 11 才被截断。所以 R1 第一阶段的 clip 实际上只是一个很松的单侧上界，和 PPO 的 0.2 不是一个量级。

### 2.2 R1-Zero 的训练设置（2.1 节）

不做 SFT，直接在 DeepSeek-V3-Base 上跑 GRPO。第 2.1 节没有写 R1-Zero 的 clip 范围（只有 3.2.1 节给了 R1 第一阶段的 ε = 10）。图 1 的说明写明“一个训练步是一次策略更新”。

| 项 | 值 |
|---|---|
| 学习率 | 3e-6 |
| KL 系数 β | 0.001 |
| rollout 温度 | 1 |
| 每题采样数 G | 16 |
| 最大长度 | 8.2k 步前 32,768，之后 65,536 |
| 总步数 | 10,400 步，约 1.6 个 epoch |
| 每步 | 32 道题，batch 512 |
| 参考模型 | 每 400 步换成最新策略 |
| 每次 rollout | 生成 8,192 个回答，随机分成 16 个 mini-batch，只训 1 个内层 epoch |

最大长度在 8.2k 步放到 64K 后，性能和回答长度都出现明显跳升。从这张表能算出几件原文没直接说的事（推导，第 7 节第三段核算）：

- 8,192 / 512 = 16：一次 rollout 喂 16 次策略更新。只有第一次满足 θ = θ_old，后 15 次比率偏离 1，clip 才开始起作用。
- 400 / 16 = 25：参考模型每 25 次 rollout 重置一次。β = 0.001 本来就很小，加上周期性重置，KL 项只约束最近一段的漂移。
- 10,400 × 32 / 1.6 = 20.8 万：按“1.6 个 epoch”反推，R1-Zero 的题库约 20.8 万道。表 4 描述的 RL 数据推理类合计 8 万（加 8K 修 bug 题也不到 9 万）。原文没有单列 R1-Zero 的题库规模，两者可能不是同一份数据，也可能“epoch”口径不同；引用题库规模时按表 4 说，并说明这个出入。

### 2.3 规则奖励（2.2 节、式 4，附录 B.3.1、表 4）

```text
Reward_rule = Reward_acc + Reward_format       （式 4，两项等权）
```

**准确性奖励**按数据类型分别实现（表 4、B.3.1）：

| 类型 | 题数 | 判分方式 |
|---|---|---|
| 数学 | 26K | 最终答案（数值、表达式或方程）与参考答案匹配记 1，否则 0；证明题排除，因为难判对错 |
| 代码 | 17K 竞赛题，另有 8K 修 bug 题 | 竞赛题跑隐藏测试，同时考正确性和性能；修 bug 题来自真实 GitHub issue，要通过单元测试 |
| STEM | 22K | 4 到 8 个选项的选择题，选对记 1 |
| 逻辑 | 15K | 真实题做成选择题；合成题（code-IO、密码、斑马谜题、24 点等）可自动判 |
| 通用 | 66K | 不用规则，交给奖励模型（第二阶段才用） |

所有题都是中文或英文。数学题要求把答案写在指定格式里（例如方框），这样才能用规则可靠地比对。附录 B.1 说规则奖励模块不占显存但耗时长（代码执行、答案匹配、格式检查共用一个接口），用异步调度和 rollout、推理模块重叠。

**格式奖励**：要求推理写在 `<think>` 和 `</think>` 之间。原文没有给出格式奖励的取值和判定细节（例如标签重复、思考为空算不算）。**不用神经奖励模型**（结果或过程奖励模型都不用）的理由：大规模 RL 中神经奖励模型容易被 reward hacking；重训它要额外算力，并让训练流程更复杂。

**实现边界**（推导，第 7 节第一段验证）。规则奖励的大部分坑在“抽答案”而不在“比对”：

- 只认思考结束后的最后一个方框。思考里试过的答案不算；答案区先写错再改的，以最后一个为准。
- 方框里常有 `\frac{1}{2}`，要按括号配对抽，不能用非贪婪正则。没闭合的方框记 0。
- `0.5` 和 `\frac{1}{2}` 要先规范化再比，冷启动数据构造时论文用 sympy 解析和比较表达式（B.3.2）。
- 格式项进入式 3 后只有组内差异起作用：一组回答全守格式时，格式项是常数，优势和只用准确性奖励完全一样；仿射变换 a·r + b（a > 0）也不改变优势。格式奖励的作用集中在训练早期，组内有人没写标签的时候。

**模板与 aha moment**（2.3 节，表 1、表 2）：表 1 的模板只规定结构：先在 `<think>` 里推理，再在 `<answer>` 里作答，不加任何内容上的偏好，以便观察模型自然的演化。表 2 是中间检查点里出现的“Wait, wait. Wait. That's an aha moment I can flag here.”，模型用拟人的口吻回头重算。论文把这一现象和附录 C.2 图 9(b) 里“wait”一词使用频率的突增对应起来。

### 2.4 R1 的多阶段流水线（第 3 节、图 2）

R1-Zero 的问题：可读性差，中英文混杂（论文归因于 V3-Base 是多语种训练的，尤其是中英文）；规则奖励只覆盖推理任务，写作、开放问答等能力有限。

| 阶段 | 做法 | 产物 |
|---|---|---|
| 冷启动 SFT | 几千条对话式、第一人称的长 CoT 数据微调 V3-Base | Dev-1 |
| 第一阶段 RL | 推理题，规则奖励加语言一致性奖励 | Dev-2 |
| 拒绝采样 + SFT | 约 60 万条推理样本和约 20 万条非推理样本，从 V3-Base 重新微调 | Dev-3 |
| 第二阶段 RL | 推理数据用规则奖励，通用数据用奖励模型 | R1 |

![DeepSeek-R1 的训练流程：上部是 R1-Zero，在 DeepSeek-V3-Base 上不做 SFT、直接用准确性加格式的规则奖励跑 GRPO，每步 32 题、每题 16 个回答、共 10,400 步，反思词频率涨到 5 到 7 倍但中英混杂、可读性差；R1-Zero 生成的轨迹经过滤和 V3 改写成为冷启动数据；中部是 R1 的四个阶段，冷启动 SFT 得到 Dev-1，第一阶段 RL（规则奖励加语言一致性，ε = 10）得到 Dev-2，用约 60 万条推理和 20 万条通用样本从 V3-Base 重新 SFT 得到 Dev-3，第二阶段 RL 共 1,700 步、奖励模型只在最后 400 步加入，得到 R1；下部是 804,745 条 SFT 数据按样本和按 token 的配比，General 占 22.1% 的样本、只占 5.9% 的 token，同一份数据只做 SFT 蒸馏给 Qwen2.5 和 Llama 小模型；底部是 147K 卡时、约 29.4 万美元的后训练成本](assets/r1-stages.svg)

### 2.5 冷启动数据（附录 B.3.2）

动机主要是产品体验：R1-Zero 倾向用“we”或不用第一人称，R1 更多用“I”，用户觉得更直观。论文同时提醒，这种第一人称风格可能引起用户不应有的信任，生动的推理模式主要是 DeepSeek 设计的启发式结果，不代表模型获得了类人的智能。构造步骤如下。

1. 收集几千个高质量、多样的推理 prompt，用 R1-Zero 以温度 1.0 每题生成多条轨迹。
2. 过滤：只留最终答案正确、格式可读的。数学答案用 sympy 解析和比较；格式用重复检测、语言混杂过滤等规则。
3. 让 DeepSeek-V3 改写推理和总结。语言混杂用“把思考过程翻译成和问题相同的语言”这条指令处理。R1-Zero 的总结只有最终答案，用清单 1 的 prompt 生成一个忠于原思路、用 `\boxed{}` 给答案的简洁解答。
4. 先由人工标注员把一部分推理改成自然的对话风格，作为示例让 LLM 改写更多数据，LLM 的输出再过第二轮人工核验。简单题（如“1 + 1 = ?”）用 few-shot 让 DeepSeek-V3 生成简短的思考（清单 3），避免简单问题也写长 CoT。
5. 代码题：从 Codeforces 收集 5,151 题、AtCoder 收集 2,504 题。平台不公开测试用例，用 DeepSeek-V2.5 写测试数据生成器（清单 2），再两步过滤：用正确提交剔除输出不对的用例，再挑出能让错误提交失败的用例子集。

### 2.6 第一阶段 RL（3.2.1 节、式 7）

超参数和 R1-Zero 基本相同（学习率 3e-6，KL 系数 0.001，温度 1，每题 16 个，batch 512，参考模型每 400 步更新，rollout 切分方式相同），区别是给出 ε = 10，最大长度固定 32,768。新增语言一致性奖励：

```text
Reward_language = Num(Words_target) / Num(Words)      （式 7）
```

它直接加到最终奖励上，推理和非推理数据都加。原文没写“词”怎么切分（中文按字还是按分词）。clip 范围的说法：太小会截断大量 token 的梯度、伤害效果，太大会让训练不稳。

### 2.7 奖励模型（3.1 节、式 5 和式 6，附录 B.2）

```text
Reward_helpful = RM_helpful(Response_A, Response_B)      （式 5）
Reward_safety  = RM_safety(Response)                     （式 6）
```

- **有用性 RM**：用 arena-hard 格式的 prompt（B.2，五档判决 A≫B 到 B≫A）让 DeepSeek-V3 判 4 次，每次随机交换 A、B 位置；4 次取平均，只保留分差 Δ 大于 1 的对；整体上让 chosen 和 rejected 长度相当，减少长度偏好。共 66,000 对，prompt 都是非推理问题。架构同 R1 加一个标量头。只评最终总结，不评推理过程。训练 batch 256、学习率 6e-6、1 个 epoch、最大长度 8,192，推理时不限长度。
- **安全 RM**：106,000 条标为安全或不安全的模型回答，逐点训练，超参数同有用性 RM，评整个回答（推理和总结）。
- 每个通用 query 属于安全或有用性数据集之一，`Reward_general` 取对应 RM 的分。表 4 的通用 RL 数据另含 12,000 道无害性问题。

### 2.8 80 万条 SFT 数据（附录 B.3.3、表 5）

**推理数据，约 60 万条**。从第一阶段 RL 的检查点做拒绝采样，过滤逻辑按顺序是：

1. 扩题：不再限于规则能判的题。一部分题用生成式奖励，把标准答案和模型预测交给 DeepSeek-V3 判断（清单 4：输出 analysis 和 correct/incorrect 两个字段的 JSON）。
2. 可读性：丢掉语言混杂、段落过长、带代码块的思维链。
3. 正确性：每题采多个回答，只留正确的。

拒绝采样为什么在优化“答对条件下的分布”、为什么 0/N 的题没有样本，见 [training/01 第 3.1 节](../tracks/training/01-trajectory-data/README.md)。第 7 节第二段补的是这套过滤在数据分布上的两个副作用（推导）：保留样本按每题的答对率加权，简单题的占比会高于它在题库里的占比；可读性过滤独立于正确性时，会按 1 − Π(1 − q_k) 的比例丢掉本来答对的回答。

**非推理数据，约 20 万条**：写作、事实问答、自我认知、翻译等，沿用 DeepSeek-V3 的流程并复用其部分 SFT 数据；加入程序修复、前端开发等软件工程数据。部分任务先让 DeepSeek-V3 生成思维链再回答，“hello”这类简单问题不加思维链。通用思维链的风格要求：段落短，口语化、不用 markdown，最重要的是先理解用户的完整情境和没说出口的需求；输出由人工核验。

| 领域（表 5） | 样本数 | 平均轮数 | 平均 token |
|---|---|---|---|
| Math | 395,285 | 1.0 | 6,094.2 |
| Code | 211,129 | 1.1 | 7,435.7 |
| STEM | 10,124 | 1.0 | 4,928.8 |
| Logic | 10,395 | 1.0 | 2,739.0 |
| General | 177,812 | 1.1 | 1,419.8 |
| Total | 804,745 | 1.0 | 5,355.3 |

按 token 算配比（推导，第 7 节第三段核算）：总量约 43.1 亿 token。General 占 22.1% 的样本，只占 5.9% 的 token；数学和代码合计占 92% 的 token。所以“60 万推理 + 20 万通用”按样本数说约 3.5:1，按 token 说约 16:1。“约 60 万”对应 Math + Code + STEM + Logic 的 626,933 条，“约 20 万”对应 General 的 177,812 条。论文也承认绝大多数是单轮数据，可能限制多轮对话能力。

### 2.9 第二阶段 RL（3.2.2 节、式 8 到式 10）

```text
Reward           = Reward_reasoning + Reward_general + Reward_language      （式 8）
Reward_reasoning = Reward_rule                                              （式 9）
Reward_general   = Reward_reward_model + Reward_format                      （式 10）
```

大部分参数沿用第一阶段，区别是温度降到 0.7（更高温度会让生成不连贯）。共 1,700 步，通用指令数据和偏好奖励只在最后 400 步加入，因为用模型偏好奖励训练更久会出现 reward hacking（附录 B.5、图 6）。

### 2.10 SFT 与蒸馏的超参数（附录 B.4.2、B.4.3、表 6）

- **冷启动 SFT 和第二次 SFT**：在 V3-Base 上训 2 到 3 个 epoch，cosine 学习率从 5e-5 衰减到 5e-6，最大上下文 32,768，batch 128。
- **蒸馏**：用同一份 80 万条数据，2 到 3 个 epoch，cosine 衰减到初始值的十分之一，最大上下文 32,768，batch 64。只做 SFT，不做 RL；论文说加 RL 可能明显更好，但这里只想证明蒸馏有效，RL 留给社区。附录 F.1 的对照组 R1-Zero-Qwen-32B（B.4.1）学习率 2e-6，其余同 R1-Zero，最大长度 32,768。
- 表 6 的基座和初始学习率：Qwen2.5-Math-1.5B 1e-4，Qwen2.5-Math-7B 8e-5，Qwen2.5-14B 7e-5，Qwen2.5-32B 6e-5，Llama-3.1-8B 5e-5，Llama-3.3-70B-Instruct 2e-5。模型越大初始学习率越小；1.5B 和 7B 用的是数学专用基座，70B 用的是 Instruct 版本。

### 2.11 基础设施与成本（附录 B.1、B.4.4、表 7）

- **RL 框架**分四个模块：rollout（vLLM，MoE 跨节点专家并行、热点专家冗余，用 MTP 做自投机解码缩短最长样本的完成时间）、inference（奖励模型和参考模型前向）、规则奖励（异步）、training（按长度排序分发，Best-Fit 打包减少 padding，DualPipe 流水线并行）。除规则奖励外，每个模块结束后把模型卸到内存或磁盘，给下一阶段腾显存。
- **成本**（论文报告，表 7，按 H800 每卡时 2 美元）：R1-Zero 用 64×8 张 H800 约 198 小时，合 101K 卡时；SFT 数据构造 5K 卡时；R1 约 80 小时，合 41K 卡时；总计 147K 卡时，约 29.4 万美元。512 × 198 = 101,376 和 512 × 80 = 40,960，和表 7 对得上。这只是 R1 这一步的后训练成本，不含 V3-Base 的预训练，也不含前期在 30B 小模型上用 A100 做的探索。

## 3 关键实验结论

- **纯 RL 能涌现推理行为**（2.3 节、图 1，附录 C.2、图 9）。R1-Zero 训练中回答长度稳定增长，出现反思、验证、尝试其他解法等行为。10 个反思词（wait、mistake、however、but、retry、error、verify、wrong、evaluate、check）由 3 位人类专家各自提出后合并而成，训练后出现频率是开始时的 5 到 7 倍；“wait”在早期几乎不出现，4000 到 7000 步偶尔出现，8000 步后明显激增。论文的解读是：特定形式的反思在训练的特定阶段才学会。
- **难题提升最大**（附录 C.1、图 8）。MATH 按难度分级，1 到 3 级很早就饱和，4、5 级在整个训练过程中持续上升。论文提醒难度等级是按人的感受标注的，且 1 级只有 43 题，所以个别级别的准确率高低互换不说明问题。
- **流水线各阶段的作用**（第 4 节、表 3）。Dev-1 指令遵循明显变好，但冷启动数据量少，推理比 R1-Zero 有所下降；Dev-2 的推理类评测明显提升，偏好类评测几乎不动；Dev-3 加入大量非推理数据后，写作和代码工程类评测上升；最后的 RL 主要提升通用指令遵循和用户偏好。
- **GRPO 与 PPO 的对比**（附录 A.3、图 4）。在 DeepSeek-Coder-V2-Lite（16B MoE，激活 2.4B）的 MATH 任务上，PPO 对 GAE 的 λ 很敏感：用开源实现常见的默认值 0.95 时明显不如 GRPO，调到 1.0 后接近 GRPO。论文的结论是 PPO 调好也能接近，但调参要额外算力，加上价值模型的显存和计算，GRPO 在资源受限的大规模训练里更实用。critic 在长 CoT 里还更难训：它要从部分回答预测最终奖励，而长推理里前面写的内容可能被后面的反思推翻。
- **为什么 KL 不放进奖励**（附录 A.3）。PPO 把逐 token KL 当稠密奖励，RL 最大化累计奖励，等于惩罚累计 KL，会隐式惩罚回答长度、阻止长度增长。训练几千步后策略会离初始参考模型很远，所以周期性把参考模型换成最新策略，在探索范围和稳定性之间折中。
- **语言一致性奖励的代价**（附录 B.6、图 7）。消融在 DeepSeek-R1-Distill-Qwen-7B 上做（同样的冷启动数据，RL 中也出现语言混杂）。不加时语言一致性随训练逐步变差；加上后保持稳定，数学持平，代码略降。论文为了可读性接受了这个代价。
- **奖励模型会被 hack**（附录 B.5、图 6）。用有用性奖励模型训练时，奖励上升而 CodeForces 表现下降。
- **按难度分配思考长度**（附录 E.4、图 18）。论文报告 R1 简单题用的思考 token 少、难题多，但简单题上仍有过度思考；独立多采几次再投票还能进一步提升，说明长 CoT 和并行采样可以互补。测试时计算的系统含义见 [core/05 第 2.3 节](../core/05-planning-reasoning/README.md)。
- **蒸馏优于小模型直接 RL**（附录 F.1、表 16）。在 Qwen2.5-32B-Base 上用数学、代码、STEM 数据做超过 1 万步的 RL，效果只和 QwQ-32B-Preview 相当；从 R1 蒸馏的 32B 模型全面更好。论文另在 Qwen2-Math-7B（2024 年 8 月发布，早于 o1，保证没见过推理模型的轨迹）上做了约 1 万步 RL，明显强于非推理模型（表 17），用来说明纯 RL 的效果不是来自基座里混入的推理数据。
- **基座规模决定纯 RL 是否有效**（附录 G.1）。早期在内部的 7B dense 和 16B MoE 模型上做 RL，AIME 上一直没有实质提升（这和表 17 的 Qwen2-Math-7B 结果不冲突，范围限于这些内部模型和 AIME），回答变长后出现重复，用不好长 CoT；换到 32B dense、230B MoE、671B MoE 后才看到纯 RL 的明显收益。
- **去污染**（附录 D.1）。预训练和后训练数据都按 10-gram 匹配过滤评测题和参考解，仅数学领域就删掉约 600 万条预训练文本；数学 SFT 和 RL 的题只取 2023 年以前的竞赛。论文承认 n-gram 方法挡不住改写，2024 年以前发布的评测集可能有污染。

## 4 局限与后续工作

论文第 6 节列出的局限：结构化输出不如已有模型，也不能使用搜索引擎、计算器等工具；简单问题上仍有过度思考；主要优化中英文，其他语言的问题可能用英文推理和回答（论文推测和 V3-Base 主要用中英文有关）；对提示敏感，few-shot 会降低效果，建议 zero-shot 直接描述问题和输出格式；软件工程任务评测耗时长，没有大规模做 RL。附录 B.3.3 还提到 SFT 数据几乎都是单轮。

更根本的是，纯 RL 方法依赖可靠的奖励。写作等任务难以构造可靠的奖励，奖励由模型给出时训练越久越容易被策略钻空子。对这类任务，R1 的做法是用人工标注构造 SFT 数据，RL 只跑几百步。附录 G.1 补充：拿 LLM 对照标准答案判对错，在答案短而明确的任务上和规则奖励一样稳，在开放生成、长文写作上推广有限。

附录 G.2 的失败尝试（论文强调这不代表这些方法做不出好的推理模型）：

- **过程奖励模型**：通用推理里“一步”难定义；中间步骤对错难判断，模型自动标注效果不好，人工标注难以扩展；引入模型 PRM 必然带来 reward hacking 和额外训练成本。PRM 用于 top-N 重排或引导搜索仍然有效，但在大规模 RL 里收益抵不过开销。
- **MCTS**：让模型生成对应推理步骤的标签来切分答案，用预训练价值模型引导搜索，再用搜到的问答对迭代训练 actor 和价值模型。问题是 token 生成的搜索空间比棋类大得多，限制节点扩展又会陷入局部最优；细粒度价值模型难训，难以像 AlphaGo 那样迭代提升。

后续工作：R1-Zero 式训练的偏差分析和修正见 [05 Dr. GRPO](05-dr-grpo.md)；大规模复现中暴露的熵塌缩、长度和截断问题见 [04 DAPO](04-dapo.md)；“不会用工具”在 Agentic RL 里被直接处理，见 [08 Search-R1](08-search-r1.md)、[training/04](../tracks/training/04-agentic-rl/README.md)；规则奖励与 Verifier 的设计见 [training/05](../tracks/training/05-reward-verifier/README.md)。

## 5 面试常见追问

1. R1-Zero 和 R1 有什么区别？→ R1-Zero 不做 SFT，基座直接 GRPO，奖励只有准确性和格式两条规则，用来验证纯 RL 能否涌现推理；R1 加了冷启动 SFT、语言一致性奖励、拒绝采样后的大规模 SFT 和带奖励模型的第二阶段 RL，解决可读性、语言混杂和通用能力问题。
2. 为什么推理任务不用神经奖励模型？→ 大规模 RL 里神经奖励模型容易被 hack，重训它要额外资源、让流程更复杂。附录 B.5 有有用性 RM 被 hack 的实例，所以偏好奖励只在第二阶段最后 400 步使用。
3. 规则奖励实现时要注意什么？→ 抽答案比比对更容易出错：只认思考之后的最后一个方框，按括号配对抽，答案先规范化（sympy）再比；证明题判不了就排除出题库；代码题的测试用例要能区分对错提交（B.3.2 的两步过滤）。格式奖励只在组内有人违规时才产生梯度。
4. “aha moment”说明了什么？要注意什么？→ 说明没有显式教，RL 也能让模型学会反思，并且某些反思模式在特定阶段才出现。但论文自己提醒，R1 生动的第一人称风格主要是工程设计的结果，不代表类人智能；反思词频率是统计量，不等于每次反思都有效。
5. 为什么要冷启动数据？→ R1-Zero 可读性差、中英混杂。冷启动主要出于用户体验，同时给 RL 一个更好的起点。代价是 Dev-1 的推理比 R1-Zero 低，要靠第一阶段 RL 补回来。
6. ε = 10 是什么意思，为什么这么大？→ 比率非负，下界不起作用，负优势不 clip，正优势只有 ρ > 11 才截断，几乎就是不 clip。论文的说法是太小会截断大量 token 的梯度。可以联系 DAPO 的 Clip-Higher：两者都是在放松上界，让低概率 token 的概率能涨上去。
7. 拒绝采样的过滤会带来什么偏差？→ 保留样本按答对率加权，简单题被过度代表；0/N 的难题没有样本；可读性过滤会丢掉一部分答对的回答。所以要按难度分配采样预算，难题靠更强的教师或换题补。
8. 80 万条数据的配比怎么看？→ 按样本约 3.5:1，按 token 约 16:1，通用数据只占不到 6% 的 token。讨论配比要按 token 算，见 [training/01 第 5.2 节](../tracks/training/01-trajectory-data/README.md)。
9. 小模型怎么获得推理能力？→ 论文的结论是蒸馏：用 R1 的 80 万条数据做 SFT，比在同规模基座上做大规模 RL 更好、更省（表 16 的 32B 对比）。小模型纯 RL 并非无效：表 17 里 Qwen2-Math-7B 做约 1 万步 RL 后明显强于非推理模型；附录 G.1 说的“没有实质提升”只针对早期内部的 7B dense、16B MoE 模型和 AIME，不能推广成“7B 纯 RL 没用”。
10. PPO 在这里真的不如 GRPO 吗？→ 附录 A.3：PPO 对 GAE λ 敏感，默认 0.95 时差很多，调到 1.0 后接近 GRPO。差距主要在调参成本和价值模型的开销，不是 PPO 原理上做不到。Search-R1 也是用 λ = 1 的 PPO。
11. KL 放 loss 还是放奖励，有什么区别？→ 放奖励时回报里扣的是逐 token KL 的累计和，越长扣得越多，压制长度增长；放 loss 并按 token 平均时没有这个长度项。R1 还每 400 步重置参考模型，β 也只有 0.001，KL 实际约束很弱。
12. 训练成本 29.4 万美元说明什么？→ 只是 R1 后训练的 H800 租用估算，不含 V3-Base 预训练和前期探索，不能当成“训练一个推理模型的总成本”。

## 6 读原文时重点看哪里

以下章节编号按 v2。v1 的结构不同（v1 主体是 2.2 R1-Zero、2.3 R1、2.4 蒸馏，失败尝试在 4.2），读 v1 时按标题找。

- **正文**：2.1 节式 1 到式 3 和 R1-Zero 超参数（含 8.2k 步的长度调整）；2.2 节式 4 和不用神经奖励模型的理由；表 1、表 2、图 1、图 2；3.1、3.2 节式 5 到式 10 和 clip 范围的说明；第 4 节表 3 的各阶段对比；第 6 节局限。
- **附录 A.3、图 4**：GRPO 与 PPO 的对比，以及 KL 放在 loss 还是奖励里的区别。
- **附录 B**：B.1 基础设施；B.3 与表 4、表 5、清单 1 到 4 的数据构成和过滤规则；B.4 与表 6、表 7 的超参数和成本；B.5、B.6 的 reward hacking 和语言一致性消融。
- **附录 C 到 G**：C.1、C.2 与图 8、图 9 的训练中行为变化；D.1 评测设置和去污染；F.1 蒸馏与 RL 对比；G.1 基座规模和 verifier；G.2 PRM 和 MCTS 的失败经验。

## 7 最小复现

**第一段：规则奖励的实现与边界**（2.2 节式 4、3.2.1 节式 7 和 ε，式 3）。简化假设：数学题只处理整数、小数、分数，规范化用 `Fraction` 代替 sympy；格式奖励取 0/1，标签各出现一次、思考和答案都非空才记 1（原文没给判定细节）；语言一致性里汉字按字、拉丁字母按词计数（原文没写怎么切词）。

```python
import re
from fractions import Fraction
import numpy as np

def last_boxed(s):                                # 取最后一个 \boxed{...}，按括号配对处理嵌套
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0: return s[j:k]
    return None                                   # 括号没闭合

def to_num(x):
    m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(-?\d+)\}", x.replace(" ", ""))
    try: return Fraction(int(m[1]), int(m[2])) if m else Fraction(x.replace(" ", ""))
    except (ValueError, ZeroDivisionError): return None

def acc_reward(resp, ref):                        # 2.2 节、B.3.1：答对 1，否则 0
    pred = last_boxed(resp.split("</think>")[-1]) # 只看思考之后的部分
    if pred is None: return 0.0
    a, b = to_num(pred), to_num(ref)
    return float(a == b) if a is not None and b is not None else float(pred.strip() == ref.strip())

def fmt_reward(resp):                             # 2.2 节：推理写在 <think> 和 </think> 之间
    if resp.count("<think>") != 1 or resp.count("</think>") != 1: return 0.0   # 标签各出现一次
    m = re.fullmatch(r"\s*<think>(.+?)</think>(.+)", resp, re.S)
    return float(m is not None and m[1].strip() != "" and m[2].strip() != "")

def lang_reward(cot, target="zh"):                # 式 7；“词”怎么切原文没写，这里汉字按字、拉丁按词
    zh, en = len(re.findall(r"[\u4e00-\u9fff]", cot)), len(re.findall(r"[A-Za-z]+", cot))
    return (zh if target == "zh" else en) / max(zh + en, 1)

ok = "<think>先通分 ... 得 1/2</think> 答案 \\boxed{\\frac{1}{2}}"
assert acc_reward(ok, "0.5") == 1 and fmt_reward(ok) == 1          # 等价形式靠规范化
assert acc_reward("<think>x</think> \\boxed{0.5} 再算一遍得 \\boxed{1/3}", "1/2") == 0  # 只认最后一个
assert acc_reward("<think>试 \\boxed{1/2}</think> 我不确定", "1/2") == 0                # 框在思考里不算
assert last_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"                            # 嵌套括号
assert acc_reward("<think>x</think> \\boxed{1/2", "1/2") == 0                           # 没闭合
assert fmt_reward("<think>a</think><think>b</think> 答") == 0                           # 标签重复
assert fmt_reward("答案在前 <think>a</think>") == 0 and fmt_reward("<think></think> 答") == 0
assert abs(lang_reward("先算 the sum 再除以二") - 6 / 8) < 1e-12                          # 6 个汉字 + 2 个英文词

# 式 4 等权相加后进入式 3 的组内标准化
adv = lambda r: (np.asarray(r, float) - np.mean(r)) / (np.std(r) + 1e-8)
acc = np.array([1, 0, 1, 0, 0, 1, 0, 0], float)
assert np.allclose(adv(acc + np.ones(8)), adv(acc))                # 组内全守格式：格式项是常数，不影响优势
assert np.allclose(adv(3 * acc + 7), adv(acc))                     # 推导：仿射变换 a·r + b（a > 0）不改变优势
fmt2 = np.array([1, 1, 1, 1, 0, 1, 1, 0], float)                   # 下标 4、7 的错答没写标签
A = adv(acc + fmt2)
assert A[4] < A[1] < 0 < A[0] and np.isclose(A[0], A[5])           # 格式也错的错答被压得更低
assert adv(np.zeros(8)).tolist() == [0.0] * 8                      # 全错：优势全 0

# 3.2.1 节 ε = 10：1 − ε = −9，比率非负，下界永远不起作用；只有 A > 0 且 ρ > 11 时被截断
eps = 10
sur = lambda rho, a: min(rho * a, np.clip(rho, 1 - eps, 1 + eps) * a)
assert all(sur(rho, a) == rho * a for rho in [0.01, 0.5, 1, 5, 10.99] for a in [-1.3, 0.7])
assert sur(20, 0.7) == 11 * 0.7 and sur(20, -1.3) == 20 * -1.3
print("rule reward / advantage / clip OK")
```

```text
rule reward / advantage / clip OK
```

**第二段：拒绝采样的过滤逻辑**（附录 B.3.3，推导）。简化假设：4000 道题、每题采 8 个，答对率服从 Beta(0.6, 0.6)；三类可读性过滤（语言混杂、段落过长、代码块）的命中率 15%、10%、5% 是自选的，且与正确性独立。验证四件事：保留总数、0 样本题数、简单题在保留样本里的占比、因可读性丢掉的正确回答比例，都等于按二项分布推出的期望。容差都取 4 倍标准差：保留数按每题 Binomial(8, s) 求方差，0 样本题数按每题伯努利，占比用比值估计的 delta 法，丢弃比例按正确回答数的二项分布；种子 0 到 4、11 到 15、23 到 27、99 到 103 都通过。

```python
import numpy as np

K, N_PROMPT = 8, 4000
Q_MIX, Q_LONG, Q_CODE = 0.15, 0.10, 0.05             # 三类过滤的命中率，自选

def build(seed):
    """每题采 K 个回答，只留答对且通过可读性过滤的（B.3.3 节）。"""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 0.6, size=N_PROMPT)            # 每题的答对率，难易两头多
    correct = rng.random((N_PROMPT, K)) < p[:, None]
    readable = np.all([rng.random((N_PROMPT, K)) > x for x in (Q_MIX, Q_LONG, Q_CODE)], axis=0)
    return p, correct, correct & readable

q = (1 - Q_MIX) * (1 - Q_LONG) * (1 - Q_CODE)        # 一个回答通过全部过滤的概率
for seed in range(5):
    p, correct, keep = build(seed)
    s = p * q                                        # 一个回答被保留的概率
    # 1) 保留总数：每题 Binomial(K, s)，按题求和，4σ
    mu, var = (K * s).sum(), (K * s * (1 - s)).sum()
    assert abs(keep.sum() - mu) < 4 * np.sqrt(var)
    # 2) 0 样本的题：每题独立，概率 (1 − s)^K，4σ
    z = (1 - s) ** K
    assert abs((keep.sum(1) == 0).sum() - z.sum()) < 4 * np.sqrt((z * (1 - z)).sum())
    # 3) 推导：保留样本里简单题（p > 0.8）的期望占比 = Σ_easy p / Σ p，高于它在题库里的占比
    easy = p > 0.8
    share, ratio = keep[easy].sum() / keep.sum(), p[easy].sum() / p.sum()
    sd = np.sqrt((K * s * (1 - s) * (easy - ratio) ** 2).sum()) / mu   # 比值估计的 delta 法标准差
    assert abs(share - ratio) < 4 * sd and share > easy.mean() + 0.1
    # 4) 被可读性过滤丢掉的正确回答占比 ≈ 1 − q；每个正确回答独立，二项 4σ
    lost = 1 - keep.sum() / correct.sum()
    assert abs(lost - (1 - q)) < 4 * np.sqrt(q * (1 - q) / correct.sum())
print(f"保留 {keep.sum()} / {N_PROMPT * K} 个回答；0 样本的题 {(keep.sum(1) == 0).mean():.3f}；"
      f"简单题占题库 {easy.mean():.3f}、占保留样本 {share:.3f}；可读性过滤丢掉正确回答 {lost:.3f}")
```

```text
保留 11497 / 32000 个回答；0 样本的题 0.213；简单题占题库 0.264、占保留样本 0.495；可读性过滤丢掉正确回答 0.274
```

答对率接近 0 的题约有五分之一一条样本都没有，简单题只占题库的四分之一多，却占了保留样本的一半。这就是 2.8 节说的分布偏移：拒绝采样得到的 SFT 数据比题库更“简单”，难题的信号要靠加大采样数或更强的教师补。

**第三段：数据量、配比与训练规模的核算**（表 4 到表 7、2.1 节、B.4.2、B.4.3）。全部是对原文数字的算术，没有随机性。

```python
import numpy as np

# 表 5：样本数与平均 token 数
n = {"Math": 395285, "Code": 211129, "STEM": 10124, "Logic": 10395, "General": 177812}
t = {"Math": 6094.2, "Code": 7435.7, "STEM": 4928.8, "Logic": 2739.0, "General": 1419.8}
N, T = sum(n.values()), sum(n[d] * t[d] for d in n)
assert N == 804745 and abs(T / N - 5355.3) < 0.05      # Total 行：平均 token 是按样本加权的平均
assert N - n["General"] == 626933                      # “约 60 万”推理样本；General 是“约 20 万”
sn, st = {d: n[d] / N for d in n}, {d: n[d] * t[d] / T for d in n}
assert st["General"] < 0.06 < 0.22 < sn["General"]     # 通用数据：22% 的样本，不到 6% 的 token
assert st["Math"] + st["Code"] > 0.92
ratio_n, ratio_t = (1 - sn["General"]) / sn["General"], (1 - st["General"]) / st["General"]
assert 3.4 < ratio_n < 3.6 and 15.5 < ratio_t < 16.5   # 推理 : 通用，按样本约 3.5:1，按 token 约 16:1
assert int(np.ceil(N / 64)) == 12575                   # B.4.3：batch 64，每个 epoch 约 1.26 万步

# 2.1 节：每步 32 题 × 16 个回答；每次 rollout 8192 个回答分 16 个 mini-batch
assert 32 * 16 == 512 and 8192 // 512 == 16            # 一次 rollout 对应 16 次更新，后 15 次 θ ≠ θ_old
assert 400 // 16 == 25                                 # 参考模型每 25 次 rollout 换一次
assert 10400 * 32 / 1.6 == 208000                      # 按 1.6 epoch 反推题库约 20.8 万题
assert 26e3 + 17e3 + 22e3 + 15e3 == 80e3               # 表 4 的推理 RL 题 8 万，与反推值对不上

# 表 7、B.4.4：64×8 张 H800，R1-Zero 约 198 小时，R1 约 80 小时，每卡时 2 美元
g = 64 * 8
assert abs(g * 198 - 101e3) / 101e3 < 0.01 and abs(g * 80 - 41e3) / 41e3 < 0.01
assert 101 + 5 + 41 == 147 and 147 * 2 == 294
print(f"{T / 1e9:.2f}B token；样本/token 占比 " + "，".join(f"{d} {sn[d]:.3f}/{st[d]:.3f}" for d in n)
      + f"\n推理:通用 按样本 {ratio_n:.2f}，按 token {ratio_t:.2f}；H800 卡时 {g * 198} + {g * 80}")
```

```text
4.31B token；样本/token 占比 Math 0.491/0.559，Code 0.262/0.364，STEM 0.013/0.012，Logic 0.013/0.007，General 0.221/0.059
推理:通用 按样本 3.53，按 token 16.07；H800 卡时 101376 + 40960
```

## 8 资料

- DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)，arXiv 2501.12948，v1 2025-01-22，v2 2026-01-04。本文核对 v2 HTML（[arxiv.org/html/2501.12948](https://arxiv.org/html/2501.12948)）：2.1 到 2.3 节与式 1 到式 4、表 1、表 2，3.1、3.2 节与式 5 到式 10，第 4、6 节，附录 A.2、A.3 与式 11 到式 13，B.1 到 B.6 与表 4 到表 7、清单 1 到 4，C.1、C.2，D.1，E.4，F、F.1，G.1、G.2
- DeepSeek-AI，[DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://www.nature.com/articles/s41586-025-09422-z)，Nature 645, 633–638，2025-09-17。只核对了题录信息
- Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)，arXiv 2402.03300，2024-02。GRPO 的出处，精读见 [02](02-deepseekmath-grpo.md)
- Schulman，[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)，2020-03-07。式 2 的 k3 估计量
- 知识章：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md)（GRPO 推导、Dr. GRPO、DAPO）、[training/01 轨迹数据](../tracks/training/01-trajectory-data/README.md)（拒绝采样与蒸馏的推导、R1 数据流水线概述、配比）、[training/05 奖励与 Verifier](../tracks/training/05-reward-verifier/README.md)（二值奖励的优势、reward hacking）、[core/05 规划与推理](../core/05-planning-reasoning/README.md)（推理模型与测试时计算）
