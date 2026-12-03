# 02 DeepSeekMath：GRPO 的出处

> 论文：DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
> 作者：Zhihong Shao（第一作者）、Peiyi Wang、Qihao Zhu 等（DeepSeek-AI、清华大学、北京大学）
> arXiv：[2402.03300](https://arxiv.org/abs/2402.03300)，v1 2024-02-05，v3 2024-04-27（本文核对 v3）
> 相关章节：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md)、[core/12 强化学习入门](../core/12-rl-basics/README.md)
> 相关方向：training

这篇论文主体是数学预训练语料和模型，GRPO 只占第 4 节和第 5.2 节。面试问的几乎都是这两节，本文精读这两节和附录 A.1，预训练和 SFT 只在 2.8 节交代 RL 的起点从哪来。

GRPO 的推导（组内基线为什么合理、k3 估计量为什么无偏非负、clip 的四种情况）在知识章里已经写透，这里只给结论和链接。精读负责原文里的细节：每个式子的原样写法、超参数、奖励模型怎么来、消融用的是哪个模型、作者自己承认的局限。

## 1 解决什么问题

PPO 是 LLM 的 RL 微调阶段最常用的算法，论文指出它有两个问题（4.1.1 节）：

- **价值模型太贵**。PPO 的价值函数（critic）通常是和策略同规模的另一个模型，带来大量显存和计算开销。
- **价值模型难训准**。LLM 场景里奖励模型通常只给最后一个 token 打分，要训一个在每个 token 上都准确的价值函数并不容易。

另外，PPO 的常规做法是把逐 token 的 KL 惩罚加进奖励（论文式 2），这让优势的计算变复杂。论文没有给出 GRPO 和 PPO 的显存或吞吐对比数字，也没有在同一设置下做 PPO 对 GRPO 的消融。“省显存”是按少加载一个 critic 的结构推出来的，结论里的原话是“with less memory consumption”（第 6 节）。

## 2 方法

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| `q`、`P(Q)` | 问题；问题分布（RL 用的题库） |
| `o`、`o_t`、`o_<t` | 一个回答；第 t 个 token；它之前的前缀 |
| `G`、`o_i`、`o_{i,t}` | 每题采样数；组内第 i 个回答；它的第 t 个 token |
| `π_θ`、`π_θold`、`π_ref` | 当前策略；采样时的旧策略；参考模型（论文：通常是初始 SFT 模型） |
| `ρ_{i,t}` | `π_θ(o_{i,t}|q,o_{i,<t}) / π_θold(o_{i,t}|q,o_{i,<t})`，token 级重要性比率 |
| `A_t`、`Â_{i,t}` | PPO 里用 GAE 算的优势；GRPO 里由组内相对奖励算的优势 |
| `r_φ`、`V_ψ` | 奖励模型；PPO 的价值模型 |
| `ε`、`β`、`μ` | clip 范围；KL 系数；每批采样上的更新次数（算法 1） |
| `index(j)`、`K_i` | 过程监督里第 j 步最后一个 token 的位置；第 i 个回答的步数 |
| `GC_A` | 统一范式里算法 A 给每个 token 的梯度系数（5.2.1 节） |

### 2.1 从 PPO 到 GRPO（4.1.1 节，式 1 到式 3）

![PPO 用奖励模型、价值模型和 GAE 算逐 token 优势；GRPO 对同一问题采 G 个回答，用组内均值和标准差归一化，KL 直接加在 loss 里](assets/ppo-vs-grpo.svg)

PPO 的代理目标和逐 token 的 KL 奖励：

```text
J_PPO(θ) = E[q~P(Q), o~π_θold(O|q)] (1/|o|) Σ_{t=1..|o|} min( ρ_t A_t , clip(ρ_t, 1−ε, 1+ε) A_t )   （式 1）

r_t = r_φ(q, o_≤t) − β · log( π_θ(o_t|q,o_<t) / π_ref(o_t|q,o_<t) )                              （式 2）
```

`A_t` 用 GAE 基于 `{r_≥t}` 和学到的 `V_ψ` 计算。GAE 的定义和两个极限见 [core/12 第 4 节](../core/12-rl-basics/README.md#4-actor-critic-与-gae)，式 2 这种“KL 加进奖励”的写法见 [core/12 6.1 节](../core/12-rl-basics/README.md#61-对参考模型的-kl-加进奖励)。

GRPO 对每个问题从旧策略采一组 G 个回答，最大化：

```text
J_GRPO(θ) = E[q~P(Q), {o_i}_{i=1..G}~π_θold(O|q)]
    (1/G) Σ_{i=1..G} (1/|o_i|) Σ_{t=1..|o_i|} {
        min( ρ_{i,t} Â_{i,t} , clip(ρ_{i,t}, 1−ε, 1+ε) Â_{i,t} ) − β · D_KL[π_θ ‖ π_ref]
    }                                                                                      （式 3）
```

和 PPO 比有两处改动，论文各给了理由：

1. **基线换成组内平均奖励**，`Â_{i,t}` 只由同组回答的相对奖励算出，不需要价值模型。理由：奖励模型本来就是用同一问题下不同回答的比较数据训的，组内相对的算法和它的性质一致。
2. **KL 直接加进 loss**，不加进奖励，理由是“避免把 `Â_{i,t}` 的计算弄复杂”。

读式 3 时注意三处原文细节：KL 项写在 token 求和的花括号里面，所以它也被 `1/|o_i|` 和 `1/G` 平均；期望是对“问题 × 一整组回答”取的；`1/|o_i|` 是后来 Dr. GRPO 指出的长度偏差来源（见 [training/03 3.1 节](../tracks/training/03-grpo-family/README.md#31-长度偏差1o_i-让-token-的权重依赖回答长度)）。逐项解释见 [training/03 2.3 节](../tracks/training/03-grpo-family/README.md#23-完整目标deepseekmath-式-3)。论文正文和 4.2 节都没有给出 ε 的取值。

### 2.2 KL 估计量（式 4）

```text
D_KL[π_θ ‖ π_ref] = π_ref(o_{i,t}|q,o_{i,<t}) / π_θ(o_{i,t}|q,o_{i,<t})
                    − log( π_ref(o_{i,t}|q,o_{i,<t}) / π_θ(o_{i,t}|q,o_{i,<t}) ) − 1      （式 4）
```

论文称它是 Schulman（2020）的无偏估计，“guaranteed to be positive”（严格说是非负，x = 1 时取 0）。记 x = π_ref/π_θ，就是常说的 k3 = x − log x − 1。结论：k3 在 token 从 π_θ 采样时是 KL(π_θ ‖ π_ref) 的无偏估计，逐样本非负；但把它当 loss 求导，期望梯度对应的是反向 KL(π_ref ‖ π_θ)。推导见 [training/03 2.4 节](../tracks/training/03-grpo-family/README.md#24-k3-kl-估计量为什么无偏且非负)，k1、k2、k3 三者对比见 [core/12 6.2 节](../core/12-rl-basics/README.md#62-kl-怎么估计)。

### 2.3 结果监督（4.1.2 节）

奖励模型给 G 个回答打分得到 `r = {r_1 … r_G}`，减组均值、除组标准差，回答里所有 token 共享这个值：

```text
Â_{i,t} = r̃_i = (r_i − mean(r)) / std(r)
```

**推导**：0/1 奖励、组内通过率为 p 时（用总体标准差 std = sqrt(p(1−p))），

```text
正确回答：(1 − p) / sqrt(p(1−p)) = sqrt((1−p)/p)
错误回答：(0 − p) / sqrt(p(1−p)) = −sqrt(p/(1−p))
```

p 越小，唯一那条正确回答的优势越大；p = 1/8 时正确回答的优势是 sqrt(7) ≈ 2.65。这就是 Dr. GRPO 说的“难度偏差”，见 [training/03 3.2 节](../tracks/training/03-grpo-family/README.md#32-难度偏差std-归一化放大难度极端的题)。原文没有说 std 用总体还是样本标准差，也没有写防除零的常数；第 7 节的代码用总体标准差加 1e-8。

### 2.4 过程监督（4.1.3 节）

过程奖励模型（PRM）给每个推理步骤打分：

```text
R = { {r_1^{index(1)}, …, r_1^{index(K_1)}}, …, {r_G^{index(1)}, …, r_G^{index(K_G)}} }
r̃_i^{index(j)} = ( r_i^{index(j)} − mean(R) ) / std(R)
Â_{i,t} = Σ_{index(j) ≥ t} r̃_i^{index(j)}
```

三个容易读漏的细节：
- `mean(R)` 和 `std(R)` 是对**整组所有回答的所有步骤**一起算的，不是每个回答内部算。
- token 的优势是它所在步及之后所有步的标准化奖励之和，相当于 γ = 1 的 reward-to-go，只是每步奖励先减了整组步骤的均值（reward-to-go 为什么不改变期望见 [core/12 3.2 节](../core/12-rl-basics/README.md#32-因果性动作只为它之后的奖励负责)）。同一步内的 token 优势相同，跨过步边界时跳变。
- **推导**：每个回答只有 1 步且落在最后一个 token 时，`R` 就是 `r`，过程监督退化成结果监督。第 7 节代码第一段验证了这三点。

论文跟随 Wang 等（2023b，Math-Shepherd）做过程监督，PRM 训练集也按它的方法构造（4.2 节）。

### 2.5 迭代 GRPO（4.1.4 节，算法 1）

算法 1 原文的结构（压缩了第 5 到 9 行）：

```text
输入：π_θinit；奖励模型 r_φ；任务提示 D；超参数 ε, β, μ
π_θ ← π_θinit
for iteration = 1..I:
    π_ref ← π_θ                                           # 第 3 行：每轮开头重置参考模型
    for step = 1..M:
        抽 batch D_b；π_θold ← π_θ；每题采 G 个回答；r_φ 打分；算组内相对优势 Â_{i,t}
        for GRPO iteration = 1..μ: 最大化 GRPO 目标更新 π_θ     # 第 11 行原文引用式 21
    用回放机制继续训练 r_φ                                  # 第 12 行
输出 π_θ
```

4.1.4 节的文字补充：旧奖励模型可能不足以监督已经变强的策略，所以每轮用策略的采样结果为奖励模型生成新训练集，回放机制混入 10% 历史数据继续训练；然后把参考模型设为当前策略，用新奖励模型继续训策略。两个细节：第 11 行原文写的是“Equation 21”，而式 21 是附录里 π_θold = π_θ 简化后的梯度系数，不是目标本身，可以理解为指代 GRPO 目标；第 3 行的重置意味着 KL 约束是“别离上一轮的自己太远”，不是“别离 SFT 模型太远”。

### 2.6 训练设置与超参数（4.2 节）

| 项 | 值 |
|---|---|
| 起点 | DeepSeekMath-Instruct 7B |
| RL 数据 | SFT 数据里和 GSM8K、MATH 相关的 CoT 格式题，约 144K 道；其他 SFT 题故意不用，用来观察 RL 对没有 RL 数据的评测有什么影响 |
| 奖励模型训练集 | 按 Wang 等（2023b）构造 |
| 初始奖励模型 | 基于 DeepSeekMath-Base 7B，学习率 2e-5 |
| 策略学习率 | 1e-6 |
| KL 系数 β | 0.04 |
| 每题采样数 G | 64 |
| 最大长度 | 1024 |
| batch 大小 | 1024（原文没写单位是问题数还是回答数） |
| 每次探索后的更新次数 | 1 |
| ε、迭代轮数 I、每轮步数 M | 未给出（5.2.1 节说迭代实验做了两轮） |

最后一项意味着 μ = 1：更新前 π_θold = π_θ，比率为 1，clip 不触发。附录 A.1.5、A.1.6 的梯度推导就是在这个假设下做的。

奖励来源要分清：表 10 把 PPO、GRPO 的奖励函数标为 “Model”，即训练出来的奖励模型；5.2.1 节说明这个奖励模型的训练数据基于规则判定（答案对不对）。后来 DeepSeek-R1-Zero 改用规则奖励直接训，见 [03 DeepSeek-R1](03-deepseek-r1.md)。

### 2.7 统一范式与梯度系数（5.2.1 节，附录 A.1，式 5 到式 21）

所有方法的梯度写成同一形式：

```text
∇_θ J_A(θ) = E[(q,o)~D] ( (1/|o|) Σ_{t=1..|o|} GC_A(q, o, t, π_rf) · ∇_θ log π_θ(o_t|q,o_<t) )     （式 5）
```

三个组件：数据来源 `D`、奖励函数 `π_rf`、算法 A 产出的梯度系数 `GC_A`。表 10 汇总如下：

| 方法 | 数据来源 | 奖励函数 | 梯度系数 |
|---|---|---|---|
| SFT | q, o ~ P_sft(Q, O) | 无（视为人工挑选） | 1（式 7） |
| RFT | q ~ P_sft(Q)，o ~ π_sft(O|q) | 规则 | I(o)：答案对为 1，错为 0（式 10） |
| DPO | q ~ P_sft(Q)，o+, o− ~ π_sft(O|q) | 规则 | σ(β log 比率差)（式 14） |
| Online RFT | q ~ P_sft(Q)，o ~ π_θ(O|q) | 规则 | I(o)（式 10） |
| PPO | q ~ P_sft(Q)，o ~ π_θ(O|q) | 模型 | A_t（式 18） |
| GRPO | q ~ P_sft(Q)，{o_i} ~ π_θ(O|q) | 模型 | Â_{i,t} + β(π_ref/π_θ − 1)（式 21） |

DPO 的系数（式 14）是 σ(β log(π_θ/π_ref)|_{o−} − β log(π_θ/π_ref)|_{o+})。它乘在 o+ 的 ∇log π 前取正号、乘在 o− 前取负号（式 13）；o− 的隐式奖励相对 o+ 越高（模型排错了），系数越大。DPO 本身见 [07 DPO](07-dpo.md)。

**GRPO 梯度系数的推导**（附录 A.1.6，假设 π_θold = π_θ）。式 19 把 min 和 clip 去掉、把 KL 估计代入：

```text
J_GRPO(θ) = E (1/G) Σ_i (1/|o_i|) Σ_t [ (π_θ/π_θold) Â_{i,t} − β ( π_ref/π_θ − log(π_ref/π_θ) − 1 ) ]   （式 19）
```

逐项对 θ 求导（以下“推导”，第 7 节第二段用数值微分验证）：

```text
第 1 步  ∇(π_θ/π_θold) = (π_θ/π_θold) ∇log π_θ  →  在 π_θ = π_θold 处等于 ∇log π_θ
第 2 步  记 x = π_ref/π_θ，则 ∇x = −x ∇log π_θ，∇(−log x) = ∇log π_θ
第 3 步  ∇(x − log x − 1) = (1 − x) ∇log π_θ
第 4 步  −β · 第 3 步 = β(x − 1) ∇log π_θ = β(π_ref/π_θ − 1) ∇log π_θ
合并    ∇J_GRPO = E (1/G) Σ_i (1/|o_i|) Σ_t ( Â_{i,t} + β(π_ref/π_θ − 1) ) ∇log π_θ(o_{i,t}|q,o_{i,<t})   （式 20）
```

两个假设：第 1 步要求 π_θ = π_θold，所以只在每批第一次更新时成立；第 2 步把采到的 token 当固定数据，不对采样分布求导。原文式 20、21 里的条件概率写成 `π(o_{i,t}|o_{i,<t})`，漏了 `q`，应是排版省略。KL 修正项的含义：π_θ 比 π_ref 更偏好这个 token 时 π_ref/π_θ < 1，系数为负，往回拉。PPO 的推导（A.1.5）同理得到 `GC_PPO = A_t`（式 18），去掉 min/clip 也是靠同一个 π_θold = π_θ 假设。

### 2.8 RL 的起点：预训练语料与 SFT（第 2、3 节）

- **语料管线**（2.1 节，图 2）：以 OpenWebMath 为种子，正负样本各 50 万训 fastText（向量维度 256、学习率 0.1、词 n-gram 最大 3、最小词频 3、3 个 epoch），在 URL 去重和近似去重后的 400 亿个 Common Crawl 网页里召回；按分数保留头部。之后把已收录网页超过 10% 的域名标为数学相关，人工标注其中的数学 URL 路径，补进种子再训 fastText。迭代 4 轮，得到 3550 万网页、1200 亿 token；第 4 轮时约 98% 的数据在第 3 轮已收录，于是停止。
- **去污染**：和 GSM8K、MATH、CMATH、AGIEval 等评测有 10-gram 精确匹配的文本段删除；短于 10-gram、至少 3-gram 的评测文本用精确匹配过滤。
- **Base 7B**（2.3 节）：从 DeepSeek-Coder-Base-v1.5 7B 继续训 5000 亿 token，配比 56% DeepSeekMath Corpus、4% AlgebraicStack、10% arXiv、20% GitHub 代码、10% 中英文 Common Crawl 自然语言。
- **Instruct 7B**（3 节）：77.6 万条中英文数学指令数据，含 CoT、PoT 和工具集成推理三种格式；拼接到 4K 上下文，batch 256，常数学习率 5e-5，训 500 步。
- **预训练消融**（5.1 节，表 6 到表 9）：先训代码再训数学对数学推理有帮助；arXiv 论文语料对数学推理“看起来无效”，作者自己列了三条这个结论没覆盖的情况（定理非形式化等任务、和其他数据混合、更大模型）。

## 3 关键实验结论

- **RL 只用部分数据也有效**（4.2 节，表 5）。RL 只用了 GSM8K、MATH 相关的 CoT 题，论文报告 RL 后的模型在表 5 的所有评测上都超过 RL 前的 Instruct 模型，包括工具集成推理和中文评测这些没有 RL 数据的任务。论文把 GSM8K、MATH 的 CoT 视为领域内，其余视为领域外。
- **消融用的是 1.3B**。图 5 的 RFT、Online RFT、GRPO+OS、GRPO+PS 对比是在 DeepSeekMath-Instruct 1.3B 上做的；图 6 的迭代 RL 和图 7 的 Maj@K/Pass@K 才是 7B。
- **在线优于离线**（图 5）。Online RFT 早期和 RFT 差不多，后期明显更好。论文的解释：训练初期策略和 SFT 模型很像，采到的数据差别小；后期差别变大，实时采样的价值才显出来。
- **梯度系数要分正负和大小**（图 5）。GRPO 优于 Online RFT。对照式 10 和式 21：Online RFT 不惩罚错误回答，对所有正确回答一视同仁；GRPO 按奖励值有区别地强化和惩罚。
- **过程监督优于结果监督**（图 5）：GRPO+PS 好于 GRPO+OS，论文归因于细粒度、按步骤的梯度系数。
- **迭代 RL 有效**（图 6），做了两轮，提升主要来自第一轮。
- **RL 提升 Maj@K，不提升 Pass@K**（5.2.2 节，图 7，温度 0.7，K 从 1 到 64）。论文的解读：RL 让输出分布更稳，把 Top-K 里本来就有的正确回答推到前面，“而不是增强基础能力”。论文还引用 Wang 等（2023a）的观点：SFT 模型在推理任务上存在对齐不足，偏好对齐类方法能改善。

## 4 局限与后续工作

论文自己承认的（5.2.3 节、第 6 节）：

- **数据来源**：只用指令微调阶段的题目和朴素的核采样，作者认为这可能是 RL 只提升 Maj@K 的原因；未来要试分布外题目、树搜索类采样，并指出高效推理技术决定了策略的探索效率。
- **算法**：所有方法都完全相信奖励信号，但奖励不总可靠，论文举例 PRM800K 约 20% 的标注有误；要研究对噪声奖励鲁棒的算法，作者把这类方向和 weak-to-strong 对齐联系起来。
- **奖励函数**：三个方向，奖励模型对分布外题目和高级解码输出的泛化（否则 RL 可能只是让分布更稳而不提升能力）、奖励模型的不确定性、高效构建高质量 PRM。
- **模型本身**：几何和定理证明较弱，作者试跑时模型处理不了三角形和椭圆相关的题，可能是预训练和微调的数据选择偏差；受模型规模限制，少样本提示几乎没有带来提升。

后续工作针对 GRPO 本身的改进：

| 问题 | 改进 | 精读 |
|---|---|---|
| `1/|o_i|` 带来长度偏差，`std(r)` 带来难度偏差 | 去掉两处归一化 | [05 Dr. GRPO](05-dr-grpo.md) |
| 熵塌缩、零优势组、长回答 token 权重小、截断噪声 | Clip-Higher、动态采样、token 级 loss、超长惩罚 | [04 DAPO](04-dapo.md) |
| token 级比率噪声大，MoE 上不稳 | 序列级比率和 clip | [06 GSPO](06-gspo.md) |
| 用规则奖励在大规模上训练推理 | R1-Zero 直接从基座做 GRPO | [03 DeepSeek-R1](03-deepseek-r1.md) |

## 5 面试常见追问

1. GRPO 为什么能省显存？→ 不需要价值模型。价值模型通常和策略同规模，省掉的是一个模型的权重、梯度和优化器状态。代价是每题要采 G 个回答，rollout 开销变大。补一句：论文没有报告具体的显存数字。
2. 组内一致（全对或全错）时会怎样？→ `r_i − mean(r)` 全为 0，优势为 0，这组不产生策略梯度，只剩 KL 项；std 为 0，实现里要加一个小常数防止除零。DAPO 的动态采样就是过滤这类组。
3. GRPO 的 KL 和 PPO 的 KL 有什么区别？→ PPO 把 `−β log(π_θ/π_ref)` 加进每个 token 的奖励，再进 GAE；GRPO 把 KL 作为 loss 里的单独一项，用 `x − log x − 1` 这个非负无偏估计，优势只由奖励决定。追问梯度时说明：k3 当 loss 求导，期望梯度对应反向 KL。
4. 论文里每批只更新一次，clip 还有用吗？→ 更新前 π_θ = π_θold，比率恒为 1，clip 不触发；目标退化为带优势权重的策略梯度加 KL，梯度系数就是式 21。clip 只有在同一批数据上更新多次（μ > 1）时才起作用。
5. 怎么理解“RL 提升 Maj@K 不提升 Pass@K”？→ 采 K 个回答时至少一个对的概率没变，说明能力上限没变；多数投票变好，说明正确回答在分布里的概率被推高了。机制上：策略从没采到过正确答案的题，RL 只能在错误回答之间调整概率，推不高一个从没被采到的正确回答。用 0/1 规则奖励时组内全错、优势全 0，梯度为 0；论文用的是奖励模型的连续分数，全错的组里分数仍有高低，优势不全为 0，但被推高的仍是错误回答里分数较高的那些。论文把原因部分归于只用训练集内的题和朴素采样。
6. 为什么说 SFT、DPO 也是“RL”？→ 统一范式下它们的梯度都是 `GC · ∇log π`。SFT 的系数恒为 1，RFT 只对正确回答为 1，DPO 的系数由隐式奖励差决定，PPO/GRPO 由优势决定。区别在数据是在线还是离线、奖励来自规则还是模型、系数怎么算。
7. 过程监督的优势怎么算？和结果监督什么关系？→ 整组所有步骤奖励一起标准化，token 优势是它所在步及之后各步之和。每个回答只有一步时退化为结果监督。
8. 迭代 GRPO 为什么要重置参考模型？→ 策略已经离初始 SFT 很远，继续用旧 π_ref 会让 KL 项把策略往回拉。重置后 KL 约束的是“每轮内别走太远”。同时奖励模型用新策略的采样继续训，避免被新策略钻空子；回放 10% 历史数据防止遗忘。
9. GRPO 的 GC 和 Online RFT 的 GC 差在哪，为什么重要？→ Online RFT 是 I(o)，错误回答系数为 0、正确回答都是 1；GRPO 是组内标准化后的奖励，有正有负、有大小。图 5 里 GRPO 优于 Online RFT，论文据此说明“负梯度和大小”有用。
10. 论文缺了哪些实验？→ 没有同设置的 PPO 对比、没有 G、β、ε 的消融、没有显存和吞吐数字。被问“GRPO 比 PPO 好多少”时，应说原文没有这个对比。

## 6 读原文时重点看哪里

- **图 4**：PPO 和 GRPO 的结构对比，哪些模型训练、哪些冻结，一眼看出 GRPO 去掉了价值模型。
- **4.1.1 节，式 1 到式 4**：PPO 目标、PPO 的 KL 奖励、GRPO 目标、KL 估计。
- **4.1.2、4.1.3 节**：结果监督和过程监督的优势计算，注意过程监督的 mean/std 是整组所有步骤一起算的。
- **算法 1、4.1.4 节**：迭代 GRPO，参考模型在每轮开头被重置为当前策略，奖励模型带 10% 回放继续训练。
- **4.2 节**：超参数，尤其是 G = 64、β = 0.04、每次探索只更新一次；以及 RL 数据为什么只用 GSM8K、MATH 相关的题。
- **5.2.1 节、表 10、图 5、图 6**：统一范式和在线、离线、过程监督的对比，注意图 5 是 1.3B。
- **5.2.2 节、图 7**：Maj@K 与 Pass@K。
- **5.2.3 节、第 6 节**：作者对数据、算法、奖励三个方向的局限和展望。
- **附录 A.1**：每种方法的梯度系数推导，A.1.6 是 GRPO（式 19 到式 21）。

## 7 最小复现

**第一段：结果监督和过程监督的优势**（4.1.2、4.1.3 节）。简化假设：标准差用总体标准差，加 1e-8 防除零（原文未写）；token 位置从 0 计。

```python
import numpy as np

def outcome_adv(r, eps=1e-8):
    r = np.asarray(r, float)                       # 4.1.2 节：Â_{i,t} = (r_i − mean) / std
    return (r - r.mean()) / (r.std() + eps)

def process_adv(steps, ends, lens, eps=1e-8):
    flat = np.concatenate([np.asarray(s, float) for s in steps])
    mu, sd = flat.mean(), flat.std() + eps         # 4.1.3 节：整组所有步骤一起标准化
    out = []
    for rs, es, L in zip(steps, ends, lens):
        n = (np.asarray(rs, float) - mu) / sd
        out.append(np.array([sum(x for x, e in zip(n, es) if e >= t) for t in range(L)]))
    return out                                     # Â_{i,t} = Σ_{index(j) ≥ t} r̃_i^{index(j)}

A = outcome_adv([1, 0, 0, 1])
assert abs(A.sum()) < 1e-9 and np.allclose(A, [1, -1, -1, 1])   # 组内优势和为 0
assert np.allclose(outcome_adv([1, 1, 1, 1]), 0)                # 全对：优势全 0
p = 1 / 8                                                        # 2.3 节的推导
A = outcome_adv([1, 0, 0, 0, 0, 0, 0, 0])
assert np.isclose(A[0], np.sqrt((1 - p) / p)) and np.isclose(A[1], -np.sqrt(p / (1 - p)))

steps, ends, lens = [[0.9, 0.8, 0.7], [0.9, 0.2, 0.1]], [[2, 5, 7], [1, 4, 6]], [8, 7]
PA = process_adv(steps, ends, lens)
flat = np.ravel(steps); norm = (flat - flat.mean()) / flat.std()
assert np.isclose(PA[0][0], norm[:3].sum())     # 第 0 个 token：三步都在它之后
assert np.isclose(PA[0][6], norm[2])            # 第 6 个 token：只剩第 3 步
assert np.isclose(PA[1][2], PA[1][4]) and not np.isclose(PA[1][4], PA[1][5])  # 步内相同、跨步跳变
# 每个回答只有一步、落在最后一个 token：退化为结果监督
one = process_adv([[1.0], [0.0], [0.0], [1.0]], [[3], [2], [5], [4]], [4, 3, 6, 5])
assert all(np.allclose(a, o) for a, o in zip(one, outcome_adv([1, 0, 0, 1])))
print("outcome / process advantage OK")
```

```text
outcome / process advantage OK
```

**第二段：GRPO 的梯度系数**（附录 A.1.6，式 19 到式 21）。简化假设：每个位置的 logits 是独立参数（表格式策略，不依赖前缀），这样能对整个目标做精确的数值微分；结果监督优势；ε = 0.2 是代码自选的值（论文未给出）。验证三件事：θ = θ_old 时式 3 + 式 4 的数值梯度等于式 20；此时有没有 clip 梯度都一样；θ 离开 θ_old 后正优势、ρ > 1+ε 的 token 梯度为 0。

```python
import numpy as np

rng = np.random.default_rng(0)
V, T, G, beta, eps = 5, 4, 6, 0.04, 0.2
logp = lambda z: z - np.log(np.exp(z).sum(-1, keepdims=True))
z_ref = rng.normal(size=(T, V))
z_old = z_ref + 0.3 * rng.normal(size=(T, V))       # 已训练若干步，和参考模型不同
outs = [rng.integers(0, V, size=L) for L in rng.integers(2, T + 1, size=G)]
r = rng.integers(0, 2, size=G).astype(float)
A = (r - r.mean()) / (r.std() + 1e-8)

def J(z, clip=True):                                # 式 3 + 式 4
    lp, lo, lr = logp(z), logp(z_old), logp(z_ref)
    tot = 0.0
    for o, a in zip(outs, A):
        s = 0.0
        for t, k in enumerate(o):
            rho = np.exp(lp[t, k] - lo[t, k])
            sur = min(rho * a, np.clip(rho, 1 - eps, 1 + eps) * a) if clip else rho * a
            x = np.exp(lr[t, k] - lp[t, k])          # x = π_ref / π_θ
            s += sur - beta * (x - np.log(x) - 1)
        tot += s / len(o)
    return tot / G

def num_grad(f, z, h=1e-6):
    g = np.zeros_like(z)
    for idx in np.ndindex(z.shape):
        e = np.zeros_like(z); e[idx] = h
        g[idx] = (f(z + e) - f(z - e)) / (2 * h)
    return g

z = z_old.copy()                                    # 4.2 节：每次探索只更新一次，θ = θ_old
P, lp, lr = np.exp(logp(z)), logp(z), logp(z_ref)
g_ana = np.zeros_like(z)
for o, a in zip(outs, A):
    for t, k in enumerate(o):
        gc = a + beta * (np.exp(lr[t, k] - lp[t, k]) - 1)       # 式 21
        g_ana[t] += gc * (np.eye(V)[k] - P[t]) / (G * len(o))   # ∇_z log softmax = onehot − π
g_num = num_grad(J, z)
assert np.allclose(g_num, g_ana, atol=1e-7)                     # 式 20 成立
assert np.allclose(g_num, num_grad(lambda w: J(w, clip=False), z), atol=1e-7)  # ρ = 1 时 clip 无影响

# μ > 1：θ 离开 θ_old，正优势且 ρ > 1+ε 的 token 被 clip，梯度为 0
i = int(np.argmax(A)); k0 = outs[i][0]
z2 = z.copy(); z2[0, k0] += 2.0
sur = lambda w: (lambda rho: min(rho * A[i], np.clip(rho, 1 - eps, 1 + eps) * A[i]))(
    np.exp(logp(w)[0, k0] - logp(z_old)[0, k0]))
assert np.exp(logp(z2)[0, k0] - logp(z_old)[0, k0]) > 1 + eps
assert np.allclose(num_grad(sur, z2), 0) and not np.allclose(num_grad(sur, z), 0)
print("GRPO gradient coefficient (eq. 20/21) OK")
```

```text
GRPO gradient coefficient (eq. 20/21) OK
```

**第三段：为什么 RL 提升 Maj@K 不提升 Pass@K**（5.2.2 节，图 7 的机制解释，推导）。简化假设：每道题只看最终答案，4 个候选、答案 0 正确；200 道题里 40 道的正确答案不在策略支撑里（概率为 0）；用 0/1 规则奖励下期望奖励的精确梯度做上升，代替采样。这只演示一种能产生图 7 现象的机制，不是论文的实验。

```python
import numpy as np

rng = np.random.default_rng(1)
n_q, V = 200, 4                                     # 答案 0 是正确答案
Z = rng.normal(scale=1.5, size=(n_q, V))
Z[:40, 0] = -np.inf                                 # 40 道题：正确答案不在策略支撑里
Z[40:, 0] = Z[40:, 1:].max(1) + rng.uniform(-1.5, 0.5, size=n_q - 40)  # 其余：常常不是众数

def probs(Z):
    E = np.exp(Z - Z.max(1, keepdims=True)); return E / E.sum(1, keepdims=True)
pass_at = lambda P, k: np.mean(1 - (1 - P[:, 0]) ** k)

def maj_at(P, k, n=4000):
    g, acc = np.random.default_rng(0), 0.0
    for p in P:
        d = g.choice(V, size=(n, k), p=p)
        c = np.stack([(d == a).sum(1) for a in range(V)], 1)
        tie = c == c.max(1, keepdims=True)
        acc += np.mean(tie[:, 0] / tie.sum(1))       # 平票随机打破
    return acc / len(P)

P0, Zt, R = probs(Z), Z.copy(), np.eye(V)[0]
for _ in range(300):                                # 0/1 奖励下期望奖励的精确梯度：π ⊙ (r − E[r])
    P = probs(Zt)
    grad = P * (R - (P @ R)[:, None]); grad[~np.isfinite(Zt)] = 0
    Zt += 0.5 * grad
P1 = probs(Zt)

assert np.allclose(P1[:40], P0[:40])                # 全错的题：优势全 0，策略不动
assert abs(pass_at(P1, 64) - pass_at(P0, 64)) < 0.005 and pass_at(P1, 64) <= 160 / n_q + 1e-12
m0, m1 = maj_at(P0, 16), maj_at(P1, 16)
assert m1 - m0 > 0.1 and pass_at(P1, 1) > pass_at(P0, 1) + 0.1
print(f"Pass@64 {pass_at(P0,64):.3f} -> {pass_at(P1,64):.3f}; "
      f"Maj@16 {m0:.3f} -> {m1:.3f}; Pass@1 {pass_at(P0,1):.3f} -> {pass_at(P1,1):.3f}")
```

```text
Pass@64 0.800 -> 0.800; Maj@16 0.212 -> 0.800; Pass@1 0.246 -> 0.796
```

正确答案不在支撑里的题，组内全错，优势恒为 0，策略不动，所以 Pass@64 的上限 0.8 不变；其余题正确答案原本常常不是众数，被推成众数后 Maj@16 和 Pass@1 都上升。真实模型里概率很少严格为 0，但采样温度和长度限制下“几乎采不到”的效果类似。

## 8 资料

- Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)，arXiv 2402.03300，v1 2024-02-05，v3 2024-04-27。本文核对 v3 PDF：4.1.1 节式 1 到式 4、4.1.2 到 4.1.4 节、算法 1、4.2 节超参数、5.2 节与表 10、图 4 到图 7、第 6 节、附录 A.1 式 6 到式 21、2.1 节语料管线、2.3 节和 3 节训练设置
- Schulman，[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)，2020-03-07。式 4 的出处
- Wang 等，[Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations](https://arxiv.org/abs/2312.08935)，arXiv 2312.08935，2023-12-14。论文的过程监督和奖励模型训练集按它构造（论文引用为 Wang 等 2023b）
- 知识章：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md)（组内基线、k3、梯度、Dr. GRPO、DAPO、GSPO 的推导和代码）、[core/12 强化学习入门](../core/12-rl-basics/README.md)（策略梯度、GAE、PPO clip、KL 约束）
