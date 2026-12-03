# 05 Dr. GRPO：R1-Zero 式训练的批判性分析

> 论文：Understanding R1-Zero-Like Training: A Critical Perspective
> 作者：Zichen Liu（第一作者、项目负责人）、Changyu Chen、Wenjun Li、Penghui Qi、Tianyu Pang、Chao Du、Wee Sun Lee、Min Lin（Sea AI Lab、新加坡国立大学、新加坡管理大学）
> arXiv：[2503.20783](https://arxiv.org/abs/2503.20783)，v1 2025-03-26，v2 2025-10-06（本文核对 v2，COLM 2025 版）
> 相关章节：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md#3-dr-grpo去掉两处归一化)、[training/04 Agentic RL](../tracks/training/04-agentic-rl/README.md#3-工具返回的-loss-mask)
> 相关方向：training

论文分两部分：第 2 节分析基座模型，第 3 节分析 RL 算法。面试问得最多的是第 3 节提出的 Dr. GRPO（GRPO Done Right），但第 2 节关于“基座本来就会”的结论同样重要，常被用来追问“RL 到底学到了什么”。

两个偏差的逐 token 系数、0/1 奖励下的闭式、三种聚合方式的对比，在知识章 [training/03 第 3 节](../tracks/training/03-grpo-family/README.md#3-dr-grpo去掉两处归一化) 和 [4.3 节](../tracks/training/03-grpo-family/README.md#43-token-级聚合和-dr-grpo-的常数分母差在哪) 已经推导过，这里只给结论和链接。精读负责原文细节：式 1 到式 6 的原样写法、附录 A 的推导步骤、表 2 和清单 1 列了哪些实现、表 6 的超参数、附录 C 到 F 的消融和统计方法。

## 1 解决什么问题

DeepSeek-R1-Zero 之后，大量开源复现在 Qwen2.5 基座上直接做 RL，并把“训练中回答越来越长”和“aha moment”解读为 RL 让模型学会了长推理和反思。论文质疑两点：

- **基座的作用被低估**。Qwen2.5 等基座在 RL 之前可能已经具备解题和自我反思能力，RL 的“巨大提升”有一部分是在修复模板带来的损害。
- **长度增长有一部分来自 GRPO 目标的偏差**，而不全是能力的涌现。尤其是错误回答越来越长。

第 1 节最后给出一份“极简配方”：用 Dr. GRPO 在 MATH 3 到 5 级的题上、配 Qwen-Math 模板 RL 微调 Qwen2.5-Math-7B，论文报告在 8 张 A100 上只用 27 小时。

## 2 方法

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| `q`、`p_Q` | 问题；问题分布 |
| `o`、`o_t`、`o_<t` | 一个回答；第 t 个 token；它之前的前缀 |
| `G`、`o_i`、`|o_i|` | 每题采样数；组内第 i 个回答；它的 token 数 |
| `r(q, o_≤t)`、`R(q, o)` | 逐 token 奖励；回报 `Σ_t r`，结果奖励时就是最后的 0/1 |
| `ρ_{i,t}` | `π_θ(o_{i,t}|q,o_{i,<t}) / π_θold(o_{i,t}|q,o_{i,<t})` |
| `Â_{i,t}` | GRPO 的优势：减组均值再除以组标准差 |
| `Ã_{i,t}` | 无偏优势：`R(q,o_i) − mean(R)`，同一回答的所有 token 相同 |
| `a_{i,t}` | 图 4 的“实际起作用的优势”：`Ã_{i,t} / (std(R)·|o_i|)` |
| `MAX_TOKENS` | 清单 1 里的全局常数，即最大生成长度 |

### 2.1 基座分析（第 2 节）

实验设置：Qwen2.5-Math-1.5B、Qwen2.5-Math-7B、Qwen2.5-7B、Llama-3.1-8B、DeepSeek-Math-7B、DeepSeek-V3-Base-685B，每个模型回答 MATH 训练集里抽的 500 道题。

- **模板决定基座是在“答题”还是在“续写”**（2.1 节、图 3 左）。对比三种模板：R1 模板（模板 1，`<think>`/`<answer>` 标签）、Qwen-Math 模板（模板 2，`\boxed{}` 加 chat 标记）、不用模板（模板 3，只放题目）。先用 GPT-4o-mini 判断回答是在答题还是在续写，记答题率；再为每个模型选答题率最高的模板。Llama 和 DeepSeek 系列用 R1 模板后更会答题；Qwen2.5 系列不用模板时答题率最高（论文报告 100%）。DeepSeek-V3-Base 不用模板时答题率最低，作者据此认为它接近“纯”基座。
- **探索能力**（图 3 中）。在各自合适的模板下测不同温度的 pass@8。所有测试的基座 pass@8 都不低，说明都有探索能力，可以做 RL；如果一条正确轨迹都采不到，RL 没有奖励信号，也就无从改进。Qwen2.5 系列最好，作者认为这部分解释了为什么多数 R1-Zero 复现都选 Qwen2.5。
- **Qwen2.5-Math 不用模板反而最好**（2.2 节、表 1）。贪心解码、生成上限 3000 token，论文报告不用模板比传统 4-shot 提示平均提升约 60%。作者推测 Qwen2.5-Math 预训练时就用过拼接起来的问答文本，直接最大化 `log p_θ(q; o)`，基座已经“像 SFT 过的模型”，用它复现 R1-Zero 要更小心。
- **aha moment 在基座里已经存在**（2.3 节、图 3 右）。作者自己部署 DeepSeek-V3-Base，用 R1 模板回答同样 500 道题，发现它也会产生相当多的自我反思（附录 E 图 13 有“Aha”“wait”的例子）。R1-Zero 的反思行为更多，但反思和更高的准确率并不正相关（附录 F）。

**反思怎么统计**（附录 D）。关键词池刻意选得很窄，只有 15 个词组：recheck、rethink、reassess、reevaluate、re-evaluate、reevaluation、re-examine、reexamine、reconsider、reanalyze、double-check、check again、think again、verify again、go over the steps。“wait”“try again”因为误报太多被排除。关键词检测漏掉隐式反思、也有误报（图 11 情形 a），于是再用 GPT-4o-mini 判断显式或隐式反思；LLM 判断在长回答上也会误报（图 11 情形 b），最后两者交叉验证。图 10 的统计量是 40,000 个回答（500 题 × 每题 8 个 × 10 个温度）；图 12 按题统计，一道题的 8 个回答里至少一个有反思就算这道题有反思。

**反思与准确率**（附录 F）。对 R1-Zero 至少出现过一次反思的题，每题采 100 个回答，按有无反思分两组，算每题两组的准确率差（图 15）。论文报告在近一半的题上，有反思的回答并不比无反思的回答准确率高。作者明确限定：这只针对推理阶段，反思在训练中帮助探索的可能作用不在讨论范围内。表 5 还发现 R1-Zero 错误回答的平均长度明显长于正确回答，作者的解释是难题需要更长的推理，而错误回答多来自难题。

### 2.2 RL 的设定：MDP 和去掉 KL（第 3 节开头，式 1、式 2）

论文把生成写成 token 级 MDP `M = (S, A, r, p_Q)`：状态是问题加已生成前缀，动作是下一个 token，转移确定，遇到 `[eos]` 或预算用完时停止。目标是带熵正则（KL）的期望回报：

```text
J(π_θ) = E_{q~p_Q} [ E_{o~π_θ(·|q)}[ R(q,o) ] − β·D_KL[ π_θ(·|q) ‖ π_ref(·|q) ] ]      （式 1）
R(q, o) = Σ_{t=1..|o|} r(s_t, o_t)
```

作者的理由：KL 常用于 RLHF，因为奖励模型是在 π_ref 采的数据上学的，KL 让策略别离开奖励模型准确的区域；推理任务用规则 Verifier 做奖励，不存在这种分布偏移，所以去掉 KL，还省掉参考模型的显存和计算。**全文假设 β = 0。**式 1 原文的 `π_θ(·|q))` 多了一个右括号，是排版错误。

PPO 的代理目标对 token **直接求和**，没有 `1/|o|`：

```text
J_PPO(π_θ) = E_{q~p_Q, o~π_θold(·|q)} Σ_{t=1..|o|} min[ ρ_t Â_t , clip(ρ_t, 1−ε, 1+ε) Â_t ]     （式 2）
```

Dr. GRPO 要“恢复”的就是式 2 的形式。

### 2.3 GRPO 的两个偏差（3.1 节，式 3，图 4）

```text
J_GRPO(π_θ) = E_{q~p_Q, {o_i}~π_θold(·|q)}
    (1/G) Σ_{i=1..G} (1/|o_i|) Σ_{t=1..|o_i|} min[ ρ_{i,t} Â_{i,t} , clip(ρ_{i,t}, 1−ε, 1+ε) Â_{i,t} ]
Â_{i,t} = ( R(q,o_i) − mean({R(q,o_1) … R(q,o_G)}) ) / std({R(q,o_1) … R(q,o_G)})           （式 3）
```

原文把 `1/|o_i|` 和 `std(·)` 标成红色。式 3 没有 KL 项，这和 DeepSeekMath 的式 3 不同（那里 KL 在花括号里，见 [02 DeepSeekMath 2.1 节](02-deepseekmath-grpo.md#21-从-ppo-到-grpo411-节式-1-到式-3)），原因是本文 β = 0。正文还注明：回报通常只含结果奖励，但分析同样适用于过程奖励。

图 4 把它写成“无偏优势被重新加权”：`a_{i,t} = Ã_{i,t} / (std(R) · |o_i|)`。两个分母各带来一种偏差：

| 偏差 | 来源 | 效果 |
|---|---|---|
| 回答级长度偏差 | 除以 `|o_i|` | 优势为正（答对）时，越短的回答每个 token 更新越大，策略偏好简短的正确回答；优势为负（答错）时，越长的回答每个 token 受罚越小，策略偏好冗长的错误回答 |
| 问题级难度偏差 | 除以 `std(R)` | std 小的题（太容易或太难，奖励几乎全是 1 或全是 0）在更新中权重被放大 |

图 4 里蓝圆大小表示 std 给每道题的权重，橙色箭头长度表示 `|o_i|` 给每条回答的权重。结论（推导见知识章）：μ = 1 时 GRPO 每个 token 的系数是 `Â_i / (G·|o_i|)`，每条回答的总权重与长度无关，等价于在最大化 `E[(R − b)/|o|]`，见 [training/03 3.1 节](../tracks/training/03-grpo-family/README.md#31-长度偏差1o_i-让-token-的权重依赖回答长度)；0/1 奖励、通过率 p 时除以 std 让每道题的分量乘上 `1/√(p(1−p))`，见 [training/03 3.2 节](../tracks/training/03-grpo-family/README.md#32-难度偏差std-归一化放大难度极端的题)。第 7 节第一、二段在玩具问题上精确算出了这两个偏差对期望梯度的影响。

关于 std，论文的补充是：优势归一化是 RL 常用技巧（引 Andrychowicz 等 2021），但通常在整个 batch 上做；按问题归一化会让不同问题在目标里权重不同，这才是偏差。

### 2.4 开源 PPO 实现的长度偏差（3.1 节，表 2，清单 1）

表 2 列了五个仓库的 PPO loss 实现，全部标为有长度偏差：trl、OpenRLHF、verl、SimpleRL-Zero、Open-Reasoner-Zero。脚注 3 特别说明：SimpleRL-Zero（Zeng 等）和 Open-Reasoner-Zero（Hu 等）用的是 PPO，公式本身无偏，但 loss 的实现仍引入了长度偏差。作者推测这个写法来自预训练（引 Megatron-LM）：预训练把 token 打包进固定长度上下文，`loss.mean(-1)` 按上下文长度求平均有助于数值稳定；RL 阶段回答长度不是常数，同样的写法就引入了偏差。这个不一致在 GRPO 发表前就存在。

清单 1（摘自论文，不可单独运行；原文用红绿两色标出有偏和修正的行）：

```python no-run
def masked_mean(tensor, mask, dim):
    return (tensor * mask).sum(axis=dim) / mask.sum(axis=dim)      # 有偏（红）
    # return (tensor * mask).sum(axis=-1) / MAX_TOKENS             # Dr. GRPO（绿）

loss_variant1 = masked_mean(ppo_loss, response_mask, dim=-1).mean()   # 按每条回答长度归一化（如 OpenRLHF）
loss_variant2 = masked_mean(ppo_loss, response_mask, dim=None).mean() # 按整批 token 数归一化（如 trl、verl）
```

清单 1 的图注：`MAX_TOKENS` 是整个训练中不变的全局常数，即最大生成 token 数，“除非启用了预算课程（budget curriculum）”；其他常数也可以，只是梯度范数不同。loss_variant2 同一 batch 内 token 权重相同，但分母随 batch 变，跨 batch 不是常数，所以论文也把它列为有偏；它和 DAPO token 级聚合的关系见 [training/03 4.3 节](../tracks/training/03-grpo-family/README.md#43-token-级聚合和-dr-grpo-的常数分母差在哪)。第 7 节第三段对三种写法逐 token 做数值微分。

### 2.5 Dr. GRPO 与附录 A 的推导（3.2 节，附录 A 式 4 到式 6）

做法只有两步：去掉 `1/|o_i|` 和 `std(R)`；实现上把 `masked_mean` 的分母换成常数。论文的说法是：这样就恢复了式 2 的 PPO 目标，优势用蒙特卡洛回报加一个无偏基线来估计。附录 A 的推导按原文顺序如下。

**第 1 步：目标**。β = 0 时式 1 变成
```text
J(π_θ) = E_{q~p_Q}[ E_{o~π_θ(·|q)}[ R(q,o) ] ],   R(q,o) = Σ_{t=1..|o|} r(q, o_≤t)       （式 4）
```

**第 2 步：蒙特卡洛策略梯度**。得分函数恒等式，再把 `log π_θ(o|q)` 拆成逐 token 求和：
```text
∇_θ J = E[ ∇_θ log π_θ(o|q) · R(q,o) ]
      = E[ ∇_θ Σ_t log π_θ(o_t|q,o_<t) · R(q,o) ]
      = E[ Σ_t ∇_θ log π_θ(o_t|q,o_<t) · Σ_{t'≥t} r(q, o_≤t') ]                            （因果性）
      = E[ Σ_t ∇_θ log π_θ(o_t|q,o_<t) · ( Σ_{t'≥t} r(q, o_≤t') − B(q, o_<t) ) ]             （式 5）
```
`B(q, o_<t)` 是不依赖 `o_t` 的方差缩减项。第三行是“动作只为它之后的奖励负责”（reward-to-go），见 [core/12 3.2 节](../core/12-rl-basics/README.md#32-因果性动作只为它之后的奖励负责)。

**第 3 步：基线不改期望**。`B` 不依赖 `o_t`，所以 `E_{o_t~π_θ}[∇log π_θ(o_t|·)·B] = [Σ_{o_t} ∇π_θ]·B = [∇ Σ_{o_t} π_θ]·B = [∇1]·B = 0`。原文最后一行把 `B(q, o_<t)` 误排成 `B(q, o_{z<t})`。

**第 4 步：结果奖励下的优势**。常规取 `B` 为状态价值，优势 `A = Σ_{t'≥t} r − B`。只有结果奖励时 reward-to-go 对每个 t 都等于 `R(q,o)`，再取 `B = mean({R(q,o_1) … R(q,o_G)})`：
```text
∇_θ J = E_{q, {o_i}~π_θ} [ (1/G) Σ_i Σ_{t=1..|o_i|} ∇_θ log π_θ(o_{i,t}|q,o_{i,<t}) · Ã_{i,t} ]
Ã_{i,t} = R(q,o_i) − mean({R(q,o_1) … R(q,o_G)})          （原文把 std 打叉）              （式 6）
```

原文式 6 内层求和上限写成 `|o|`，应是 `|o_i|`。随后原文用 PPO 目标计算式 6，给出的目标（不编号）就是式 3 把 `1/|o_i|` 打叉、优势换成 `Ã_i`，并得出“std 和 |o| 都不应出现在 RL 目标里”。

**第 5 步：无偏性**。组均值包含 `R(q,o_i)` 自己，严格说它依赖 `o_i`，第 3 步的条件不直接成立。论文用 RLOO（Ahmadian 等 2024、Kool 等 2019）补上：
```text
(G/(G−1)) · Ã_{i,t} = (G/(G−1)) R_i − (1/(G−1)) Σ_{j≠i} R_j − (1/(G−1)) R_i = R_i − mean_{j≠i}(R_j) = Â^RLOO_{i,t}
```

留一基线和 `o_i` 独立，所以 RLOO 精确无偏；`Ã` 只差常数 `(G−1)/G`，可以并进学习率。**推导**：这意味着组均值基线的期望梯度是真梯度的 `(G−1)/G` 倍，方向不变，第 7 节第一、二段用穷举分组精确验证了这个倍数。组内均值作为基线的更多讨论见 [training/03 2.2 节](../tracks/training/03-grpo-family/README.md#22-组内均值为什么是合理的基线)。

### 2.6 实验设置与超参数（3.2 节，附录 G 表 6）

3.2 节的对比实验：Oat 框架，Qwen2.5-1.5B 基座加 R1 模板，MATH 训练集，奖励用 Math-Verify，规则是“回答含正确最终答案为 1，否则为 0”。在线评测五个数学评测集。附录 G：所有实验在 8 张 A100 上约一天跑完，开启 Oat 的 actor-learner 同置（collocation）。

| 部分 | 参数 | 值 |
|---|---|---|
| Actor | 最大回答长度 | 3000 token |
| | 采样温度；(top-p, top-k) | 1.0；(1.0, −1) |
| | 每题回答数 G | 8 |
| Learner | 优化器；(β1, β2)；权重衰减 | AdamW；(0.9, 0.95)；0.0 |
| | 梯度范数裁剪 | 1.0 |
| | 学习率；调度 | 1e-6；恒定 |
| | 内层近端更新 epoch | 1 |
| | KL loss 系数；KL 惩罚系数 | 0.0；0.0 |
| | 策略 clip 参数 ε | 0.2 |

两处读法：内层 1 个 epoch 指每批 rollout 数据只用一遍，不等于只做一次参数更新。如果一批 rollout 只做一次更新，更新前 π_θ = π_θold，比率为 1，clip 不触发，梯度就是式 6；如果一批 rollout 切成多个 mini-batch 依次更新（[03 R1](03-deepseek-r1.md) 就是 1 个 epoch 切 16 次），从第二次更新起比率就偏离 1，clip 可能起作用。表 6 没有给出 rollout batch 和 mini-batch 的大小，所以判断不了属于哪种情况；KL 列了两个系数（加进 loss 的和加进奖励的），都为 0。batch 大小和训练步数表 6 也没有给出。

## 3 关键实验结论

- **Dr. GRPO 抑制了长度的无序增长**（3.2 节、图 5）。图 5 上排是训练动态，子图依次为奖励、输出长度；下排是评测结果，依次为正确回答长度、错误回答长度、平均评测分。两种算法训练中回答长度都随奖励上升（子图 1、2）；但奖励增长放缓后，GRPO 的回答还在继续变长，Dr. GRPO 没有（子图 2）。评测时 Dr. GRPO 错误回答的长度明显更短（子图 4），论文认为无偏优化器也缓解了过度思考。
- **两个偏差的消融**（附录 C、图 8）。设置换成 Qwen2.5-1.5B 基座，在约 3K 道混合题（ASDiv、MATH、2023 年前的 AIME）上训练，比较 Dr. GRPO、去掉长度归一化的 GRPO、去掉 std 归一化的 GRPO、原始 GRPO。去掉长度归一化的变体和 Dr. GRPO 一样产生更短的回答，说明长度偏差对回答长度影响更大；只去掉任意一项的变体，训练奖励和评测准确率都比原始 GRPO 好。
- **稳定性**（附录 C、图 9）。GRPO 和 Dr. GRPO 各跑 3 次独立运行，画均值和标准差带。论文报告 Dr. GRPO 在 token 效率和最终准确率上都稳定优于 GRPO。只有 3 个种子，“统计显著”的说法要打折扣。
- **模板和题目覆盖的相互作用**（3.3 节、图 6、表 3）。Qwen2.5-Math-1.5B 分别配三种模板、用 Dr. GRPO 在四个题集上训练。表 3 的题集：ORZ（57k，合并 AIME、Numina-Math、Tulu3 MATH，覆盖广）、MATH（12k，高中竞赛题）、GSM（8k，小学应用题）、ASDiv（2k，四则运算）。模板决定初始策略的水平，但在合适的题集上，RL 能把各种模板下的策略提升到相近水平。用 R1 模板（和 Qwen2.5-Math 不匹配）时，题集覆盖太窄会让平台期更低；用 Qwen-Math 模板时，在更简单、分布外的 GSM-8K 上训练，反而让更难题目上的准确率接近翻倍。作者的解读：模板不匹配时会先破坏能力、再由 RL 重建，所以对纯 RL 带来的提升要更保守地下结论；不匹配不大时，小而完全分布外的题集也能诱导出推理能力，RL 是在强化有用的推理行为，而不是注入新知识。
- **领域预训练抬高 RL 上限**（3.4 节、图 7 左）。原始 Llama-3.2-3B 做 RL 有提升但很小。换成在 FineMath 上继续预训练过的 Llama-3.2-3B-FineMath，再用 NuminaMath-1.5 拼接成问答文本继续预训练 2 个 epoch（学习率 1e-5，得到 Llama-3.2-3B-NuminaQA）后，RL 效果明显更好。后一步是在模仿作者对 Qwen2.5 预训练方式的推测。
- **“长度和准确率一起涨”可能是假象**（3.4 节、图 7 右）。在 Llama 上 GRPO 同样出现长度和准确率双升，容易被误读为长 CoT 涌现；Dr. GRPO 下长度不再那样增长。

## 4 局限与后续工作

论文第 4 节是简短的结语，没有单独的局限一节。阅读时需要注意的边界：

- 实验主要在 1.5B 到 7B 的模型和数学任务上，最大回答长度 3000，比 R1-Zero 和 DAPO 的长 CoT 设置短得多；消融只有图 8 一组设置，稳定性只有 3 个种子（图 9）。
- 去掉 std 后，优势的尺度随奖励的尺度变化，奖励设计变了学习率可能也要跟着调；论文没有展开讨论。
- 常数分母让梯度尺度随“实际长度 / MAX_TOKENS”变化：回答普遍远短于上限时梯度偏小。清单 1 的图注只说“梯度范数不同”，没有给出调参建议。
- “Qwen2.5 预训练时用过拼接的问答文本”是作者的推测，论文用表 1 的现象支持，没有直接证据。
- 反思统计依赖 15 个关键词和 GPT-4o-mini 的判断，作者自己在附录 D 列了两种误报（图 11）。

和其他工作的关系：

- [04 DAPO](04-dapo.md) 同样处理长度问题，但做法不同：DAPO 用整组总 token 数做分母，并保留 std 归一化；Dr. GRPO 用固定常数做分母，并去掉 std。注意 Dr. GRPO 把“按整批 token 数归一化”（loss_variant2）也列为有偏写法，因为每批的 token 总数不是常数。
- [06 GSPO](06-gspo.md) 从另一个角度改 GRPO：比率的单位，而不是归一化方式。
- Agent 多轮训练里，按每条轨迹求 masked mean 再平均同样会带上长度偏差，而且分母里混进了工具结果的 token，见 [training/04 第 3 节](../tracks/training/04-agentic-rl/README.md#3-工具返回的-loss-mask)。

## 5 面试常见追问

1. 为什么 `1/|o_i|` 会让错误回答变长？→ 错误回答的优势为负，每个 token 的惩罚是优势除以长度。同样是错，越长的回答每个 token 罚得越轻，策略就倾向于在答错时写长。答对时反过来，越短的回答每个 token 奖励越大。可补一句：每条回答的总权重与长度无关，GRPO 实际优化的是 `E[(R − b)/|o|]`。
2. 为什么除以 std 是偏差？→ std 是按每个问题算的。几乎全对或几乎全错的题 std 很小，除以它后这些题的权重被放大。batch 级归一化对所有样本乘同一个数，不改变相对权重；问题级归一化让不同问题权重不同，期望梯度的方向就变了。
3. Dr. GRPO 的分母为什么用常数而不是总 token 数？→ 常数分母让每个 token 的权重完全固定，不依赖它所在回答和所在 batch 的长度，梯度恢复为标准的策略梯度。按 batch 总 token 数归一化时，分母随 batch 变化，期望是 E[分子/分母]，论文把这也列为有偏写法。常数取多少只影响梯度尺度，相当于调学习率。
4. 组均值包含自己，基线还无偏吗？→ 严格说不是独立基线。附录 A 用 RLOO 补上：`G/(G−1)·Ã_i` 恰好等于留一基线的优势，所以期望梯度是真梯度的 `(G−1)/G` 倍，方向不变，常数并进学习率。
5. PPO 也有长度偏差吗？→ 式 2 的 PPO 目标对 token 直接求和，公式无偏；但表 2 列的 trl、OpenRLHF、verl 等实现都按长度归一化 loss，实现有偏。作者推测这个写法是从预训练的 `loss.mean(-1)` 沿用过来的。
6. 训练中回答变长就说明模型学会了长推理吗？→ 不一定。论文显示 GRPO 在奖励不再上升后仍让回答变长，尤其是错误回答，这部分来自长度偏差；Llama 上的长度和准确率双升，换成 Dr. GRPO 后长度不再那样涨。判断时要分开看正确和错误回答的长度，并对照验证集准确率。
7. aha moment 是 RL 带来的吗？→ 论文发现包括 DeepSeek-V3-Base 在内的基座已经会产生反思类表达；R1-Zero 的反思更多，但附录 F 里近一半题上有反思的回答并不更准。追问统计方法时说明：窄关键词池加 GPT-4o-mini 交叉验证，按题计数。
8. 为什么不用 KL？→ KL 原本是防止策略跑出奖励模型准确的区域；规则 Verifier 不存在这种分布偏移，就不需要 KL，去掉还省掉参考模型的显存和计算。DAPO 也去掉了 KL，理由是长 CoT 训练中模型本来就要大幅偏离初始模型。
9. 表 6 里 clip 参数是 0.2，clip 起作用了吗？→ 取决于每批 rollout 做几次参数更新，1 个 epoch 只说明每条数据用一遍。只做一次更新时，更新前 π_θ = π_θold，比率为 1，clip 不触发，梯度就是式 6 的 REINFORCE 加组均值基线；一批切成多个 mini-batch 时，第二次更新起比率偏离 1，clip 会起作用（R1 就是这样）。表 6 没给 batch 划分，不能断定。
10. 模板为什么会影响 RL 结论？→ Qwen2.5-Math 不用模板时已经很强，套上不匹配的 R1 模板会先破坏能力，RL 的“提升”有一部分是在恢复。所以比较 RL 方法时要报告起点在哪个模板下测的，否则会高估纯 RL 的贡献。
11. Agent 多轮 RL 里这两个偏差怎么体现？→ 长度偏差：每条轨迹做 masked mean 时，长轨迹（工具调用多、检索文本长）的每个策略 token 权重被稀释，答错的长轨迹罚得轻；分母还要确认只数策略 token。难度偏差：任务成功率接近 0 或 1 时 std 放大噪声。做法是 loss mask 掉工具结果，分母用常数或固定的 token 预算。

## 6 读原文时重点看哪里

- **图 1 左**：Dr. GRPO 相对 GRPO 改了哪两处。**2.1 节、图 3 和表 1**：三种模板下基座的答题率、pass@8 和自我反思统计；Qwen2.5-Math 不用模板反而最好。
- **第 3 节开头，式 1、式 2**：β = 0 的理由；PPO 目标对 token 直接求和，没有 `1/|o|`。
- **3.1 节、式 3 和图 4**：两个偏差的来源，图 4 用圆的大小和箭头长度表示权重差异。
- **代码清单 1、表 2 和脚注 3**：开源 PPO 实现的长度偏差，以及改成常数分母的那一行。
- **3.2 节和图 5**：训练和评测上的长度对比，重点看正确和错误回答分开的子图 3、4。
- **3.3 节、图 6、表 3 和 3.4 节、图 7**：模板与题集的组合实验；Llama 上的领域预训练，以及 GRPO 的“双升”现象。
- **附录 A，式 4 到式 6 和 RLOO 等式**：从策略梯度推出 Dr. GRPO 的梯度，以及组均值基线差一个常数的证明。
- **附录 C 图 8、图 9，附录 G 表 6**：两个偏差项分别去掉的消融、3 个种子的稳定性和完整超参数。
- **附录 D、F**：反思的统计方法，以及反思与准确率的关系。

## 7 最小复现

**第一段：长度偏差**（3.1 节式 3、附录 A 式 6）。简化假设：一道题只有 4 种完整回答（短对、长对、短错、长错），策略是对这 4 个回答的 softmax（表格式策略），同一回答的 token 梯度相加等于整条回答的 `∇log π`；μ = 1，比率为 1；穷举 4^G 种分组精确计算期望梯度，没有采样噪声。验证：Dr. GRPO 的期望梯度恰好是真梯度乘 `(G−1)/G`（附录 A 的 RLOO 等式）；GRPO 下答对时短的被推得更多、答错时长的被压得更少；沿精确期望梯度训练后，GRPO 的错误回答变长、正确回答变短，Dr. GRPO 不按长度区分。

```python
import itertools
import numpy as np

# 一道题只有 4 种完整回答：(奖励, token 数)。策略 π = softmax(z)，z 是 4 个 logit
R = np.array([1.0, 1.0, 0.0, 0.0])            # 短对、长对、短错、长错
L = np.array([100, 400, 100, 400])
G, MAX_TOKENS = 4, 400

def expected_grad(z, mode):
    """穷举 4^G 种分组，精确计算一组样本的梯度估计量对 z 的期望。"""
    p = np.exp(z - z.max()); p /= p.sum()
    g = np.zeros(4)
    for grp in itertools.product(range(4), repeat=G):
        k = np.array(grp)
        prob = np.prod(p[k])
        A = R[k] - R[k].mean()                 # 无偏优势 Ã_i
        if mode == "grpo":                     # 式 3：除以 std，再除以 |o_i|
            A = A / (R[k].std() + 1e-8) / L[k]
        else:                                  # Dr. GRPO：常数分母
            A = A / MAX_TOKENS
        # 同一回答的 token 梯度相加 = ∇_z log π(o_i) = onehot − π（表格式策略）
        g += prob * sum(a * (np.eye(4)[ki] - p) for a, ki in zip(A, k)) / G
    return g

z0 = np.zeros(4)
p0 = np.full(4, 0.25)
true_grad = p0 * (R - p0 @ R)                 # ∇_z E[R]
# 附录 A：去掉两处归一化后，期望梯度 = (G−1)/G × 真梯度（再乘常数 1/MAX_TOKENS）
assert np.allclose(expected_grad(z0, "dr") * MAX_TOKENS, (G - 1) / G * true_grad)
g = expected_grad(z0, "grpo")
assert g[0] > g[1] > 0 > g[3] > g[2]          # 短对推得最多；长错压得最少

def train(mode, lr, steps=60):
    z = z0.copy()
    for _ in range(steps): z += lr * expected_grad(z, mode)
    p = np.exp(z - z.max()); return p / p.sum()
pg, pd = train("grpo", 40.0), train("dr", 4000.0)
wrong_len = lambda p: (p[2:] @ L[2:]) / p[2:].sum()   # 错误回答的平均长度
right_len = lambda p: (p[:2] @ L[:2]) / p[:2].sum()
print(f"GRPO: P(对)={pg[:2].sum():.3f} 对的平均长度={right_len(pg):.0f} 错的平均长度={wrong_len(pg):.0f}")
print(f"Dr. : P(对)={pd[:2].sum():.3f} 对的平均长度={right_len(pd):.0f} 错的平均长度={wrong_len(pd):.0f}")
assert wrong_len(pg) > 300 and right_len(pg) < 200    # GRPO：答对变短，答错变长
assert np.isclose(pd[0], pd[1]) and np.isclose(pd[2], pd[3])  # Dr.：同奖励的回答不按长度区分
assert np.isclose(wrong_len(pd), 250) and np.isclose(right_len(pd), 250)
print("length bias OK")
```

```text
GRPO: P(对)=0.956 对的平均长度=125 错的平均长度=314
Dr. : P(对)=0.998 对的平均长度=250 错的平均长度=250
length bias OK
```

两种算法的学习率是分别选的（GRPO 的系数里多除了长度和 std，量级不同），所以只比较长度，不比较 P(对) 的收敛速度。GRPO 下错误回答的平均长度从 250 涨到 314：长错误回答被压得慢，在错误回答里的占比上升。

**第二段：难度偏差**（3.1 节）。简化假设：每道题二选一（对或错），π(对) = p 由一个 logit 控制，得分函数是 `R_i − p`；G = 8；按二项分布精确求和，全对、全错的组优势为 0。验证：不除 std 时每道题的期望梯度都是真梯度 `p(1−p)` 乘同一个常数 `(G−1)/G`；除以 std 后倍数随 p 变化、关于 0.5 对称、越极端越大，题与题的相对权重被改变。最后用蒙特卡洛核对闭式：每个种子 20 万组，标准误约 `sd/√N`，容差取 5 倍标准误，换 5 个种子都成立。

```python
from math import comb
import numpy as np

G = 8

def exact(p, use_std):
    """二选一的题：答对的 logit 为 z，π(对) = p。返回一组梯度估计量对 z 的期望。
    回答 i 对 z 的得分函数是 R_i − p；估计量 = (1/G) Σ_i a_i (R_i − p)。"""
    tot = 0.0
    for k in range(G + 1):                        # k 个答对，二项分布
        if k in (0, G): continue                  # 全对或全错：优势全 0
        Rv = np.array([1.0] * k + [0.0] * (G - k))
        a = (Rv - Rv.mean()) / (Rv.std() if use_std else 1.0)
        tot += comb(G, k) * p**k * (1 - p)**(G - k) * np.mean(a * (Rv - p))
    return tot

ps = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
true = ps * (1 - ps)                              # ∇_z E[R] = p(1−p)
dr = np.array([exact(p, False) for p in ps])
gr = np.array([exact(p, True) for p in ps])
assert np.allclose(dr, (G - 1) / G * true)        # 去掉 std：每道题都是真梯度乘同一个常数
ratio = gr / true
print("p =", ps, " GRPO/真梯度 =", np.round(ratio, 3))
assert np.allclose(ratio, ratio[::-1])            # 关于 p = 0.5 对称
assert ratio[2] < ratio[1] < ratio[0]           # 越接近全对或全错，倍数越大
# 两道题 p=0.5 和 p=0.2：真梯度权重比 0.25:0.16，GRPO 把 p=0.2 那道相对放大
print(f"p=0.2 相对 p=0.5 的权重：真梯度 {true[1]/true[2]:.3f}，GRPO {gr[1]/gr[2]:.3f}")
assert gr[1] / gr[2] > true[1] / true[2] * 1.05

# 蒙特卡洛核对闭式：N 组样本，均值的标准误约 sd/√N，取 5 倍标准误作容差
N = 200_000
for seed in range(5):
    rng = np.random.default_rng(seed)
    for p, ex, use_std in [(0.2, gr[1], True), (0.2, dr[1], False)]:
        Rv = (rng.random((N, G)) < p).astype(float)
        a = Rv - Rv.mean(1, keepdims=True)
        if use_std:
            sd = Rv.std(1, keepdims=True)
            a = np.divide(a, sd, out=np.zeros_like(a), where=sd > 0)
        est = np.mean(a * (Rv - p), axis=1)
        se = est.std() / np.sqrt(N)
        assert abs(est.mean() - ex) < 5 * se, (seed, p, est.mean(), ex, se)
print("difficulty bias OK")
```

```text
p = [0.05 0.2  0.5  0.8  0.95]  GRPO/真梯度 = [2.473 2.107 1.856 2.107 2.473]
p=0.2 相对 p=0.5 的权重：真梯度 0.640，GRPO 0.727
difficulty bias OK
```

单组的放大系数是 `1/√(p(1−p))`（p = 0.05 时约 4.6），但期望倍数只有 2.47：极端难度的题有很大概率整组全对或全错，这些组贡献 0。这也说明难度偏差和零优势组是同一类题上的两个效应。

**第三段：三种 loss 写法的逐 token 系数**（清单 1）。简化假设：直接把每个 token 的 log 概率当参数，在 logp = logp_old 处做数值微分（μ = 1，比率为 1，clip 不触发）；6 条回答长度不同，补齐到 10；`MAX_TOKENS = 10`。验证：loss_variant1 配 std 优势时系数是 `Â_i/(G|o_i|)`，每条回答总权重与长度无关；Dr. GRPO 的系数是 `Ã_i/(G·MAX_TOKENS)`，同为错误的回答每个 token 惩罚相同；loss_variant2 同一 batch 内一致，但换一个回答更长的 batch 后同一个 token 的系数变小。换种子 1 到 3 结论不变。

```python
import numpy as np

rng = np.random.default_rng(0)
G, T, MAX_TOKENS = 6, 10, 10
lens = np.array([3, 10, 5, 8, 2, 6])
mask = (np.arange(T)[None, :] < lens[:, None]).astype(float)
R = np.array([1, 1, 0, 0, 0, 1], float)

def masked_mean(x, m, dim):                      # 代码清单 1 的有偏写法
    return (x * m).sum(axis=dim) / m.sum(axis=dim)

def loss(logp, A, variant):
    # μ = 1、β = 0：π_θ = π_θold，比率 exp(logp − logp_old) 在 logp = logp_old 处为 1，clip 不触发
    ppo = -np.exp(logp - logp_old) * A[:, None]  # 逐 token 的 PPO loss（取负号做最小化）
    if variant == 1:
        return masked_mean(ppo, mask, -1).mean()            # 按每条回答长度（OpenRLHF 式）
    if variant == 2:
        return masked_mean(ppo, mask, None).mean()          # 按整批 token 数（trl、verl 式）
    return ((ppo * mask).sum(-1) / MAX_TOKENS).mean()      # Dr. GRPO：常数分母

def coef(A, variant, h=1e-6):
    """数值微分：每个 token 的 −∂loss/∂logp，即它的 ∇log π 系数。"""
    c = np.zeros((G, T))
    for i in range(G):
        for t in range(T):
            e = np.zeros((G, T)); e[i, t] = h
            c[i, t] = -(loss(logp_old + e, A, variant) - loss(logp_old - e, A, variant)) / (2 * h)
    return c

logp_old = np.log(rng.uniform(0.05, 0.9, size=(G, T)))
A_dr = R - R.mean(); A_grpo = A_dr / (R.std() + 1e-8)
c1 = coef(A_grpo, 1)                              # GRPO 原版：std 优势 + 变体 1
c3 = coef(A_dr, 3)                                # Dr. GRPO
assert np.allclose(c1, mask * (A_grpo / (G * lens))[:, None], atol=1e-8)   # 系数 Â_i / (G|o_i|)
assert np.allclose(c3, mask * (A_dr / (G * MAX_TOKENS))[:, None], atol=1e-8)  # 系数 Ã_i / (G·MAX_TOKENS)
assert np.allclose(c1.sum(1), A_grpo / G)         # GRPO：每条回答总权重与长度无关
assert np.allclose(c3.sum(1), A_dr * lens / (G * MAX_TOKENS))  # Dr.：每条回答总权重正比于长度

# 错误回答（下标 2、3、4，长度 5、8、2）：GRPO 下最长那条每个 token 罚得最轻
pen = -c1[[2, 3, 4], 0]
print("GRPO 错误回答每 token 惩罚（长度 5, 8, 2）:", np.round(pen, 4))
assert pen[1] < pen[0] < pen[2]
assert np.allclose(-c3[[2, 3, 4], 0], -c3[2, 0])  # Dr.：同为错误，惩罚相同

# 变体 2：同一 batch 内 token 权重相同，但分母 Σ|o_i| 随 batch 变
c2 = coef(A_dr, 2)
assert np.allclose(c2, mask * (A_dr / lens.sum())[:, None], atol=1e-8)
lens = np.array([6, 10, 9, 8, 7, 10])   # 另一个回答整体更长的 batch
mask = (np.arange(T)[None, :] < lens[:, None]).astype(float)
c2b = coef(A_dr, 2)
print(f"变体 2 同一个正优势 token 的系数：短 batch {c2[0,0]:.4f}，长 batch {c2b[0,0]:.4f}")
assert c2b[0, 0] < c2[0, 0]                       # 跨 batch 不是常数，论文把它也列为有偏
assert np.isclose(coef(A_dr, 3)[0, 0], c3[0, 0])  # 常数分母：跨 batch 一样

print("per-token coefficients OK")
```

```text
GRPO 错误回答每 token 惩罚（长度 5, 8, 2）: [0.0333 0.0208 0.0833]
变体 2 同一个正优势 token 的系数：短 batch 0.0147，长 batch 0.0100
per-token coefficients OK
```

## 8 资料

- Liu 等，[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)，arXiv 2503.20783，v1 2025-03-26，v2 2025-10-06（COLM 2025）。本文核对 v2 的 PDF 和 [HTML](https://arxiv.org/html/2503.20783v2)：第 1 节极简配方、第 2 节与图 3、表 1，第 3 节开头式 1、式 2，3.1 节式 3、图 4、表 2、清单 1 与脚注 3，3.2 节与图 5，3.3 节与图 6、表 3，3.4 节与图 7，附录 A 式 4 到式 6 与 RLOO 等式，附录 C 图 8、图 9，附录 D 关键词池与图 10 到图 12，附录 F 图 15 与表 5，附录 G 表 6
- 代码：[sail-sg/understand-r1-zero](https://github.com/sail-sg/understand-r1-zero)（论文首页给出的仓库），基于 [Oat](https://github.com/sail-sg/oat) 框架
- Shao 等，[DeepSeekMath](https://arxiv.org/abs/2402.03300)，arXiv 2402.03300，2024-02-05。式 3 中 GRPO 目标的出处，精读见 [02](02-deepseekmath-grpo.md)
- Ahmadian 等，[Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)，arXiv 2402.14740，2024-02-22。附录 A 用来说明组均值基线和 RLOO 只差常数
- 知识章：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md)（两个偏差的系数、闭式和三种聚合的推导与代码）、[training/04 Agentic RL](../tracks/training/04-agentic-rl/README.md)（多轮轨迹的 mask 与长度归一化）
