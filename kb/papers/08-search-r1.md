# 08 Search-R1：用 RL 训练模型调用搜索引擎

> 论文：Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning
> 作者：Bowen Jin（第一作者）、Hansi Zeng、Zhenrui Yue、Jinsung Yoon、Sercan Ö. Arık、Dong Wang、Hamed Zamani、Jiawei Han（UIUC、UMass Amherst、Google Cloud AI Research）
> arXiv：[2503.09516](https://arxiv.org/abs/2503.09516)，v1 2025-03-12；采用 v5（2025-08-05，COLM 2025 版）
> 相关章节：[training/04 Agentic RL](../domains/training/agentic-rl/README.md#6-search-agent-的-rl以-search-r1-为例)、[core/07 RAG 与搜索](../domains/data/rag-search/README.md)

## 1 把检索结果写入训练轨迹

把检索器返回的段落接到输出序列中，会改变模型生成下一步查询的条件。但这些段落由环境提供。训练时既要让模型读到它们，又要准确识别哪些 token 是策略自己采样的。

将 [DeepSeek-R1](03-deepseek-r1.md) 的可验证结果奖励用于搜索问答后，还要控制检索环境、每轮返回的材料和搜索次数。回答可能正确却没有利用证据。要检验策略是否学会选择检索时机，还需比较不同预算下的搜索行为。

## 2 交替生成、检索与策略更新

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| x、D | 问题、训练集（NQ 与 HotpotQA 训练集合并） |
| R | 搜索引擎（E5 检索器 + 2018 维基百科） |
| y、y_t、y_<t | 整条轨迹（策略写的 token 与检索段落交错）、第 t 个 token、它之前的部分 |
| π_θ、π_old、π_ref | 当前策略、采样用的旧策略、参考模型 |
| π_θ(·\|x; R) | 交替推理与检索的生成过程，论文记作 π_θ(·\|x) ⊗ R |
| I(y_t) | loss mask：y_t 由策略生成时为 1，是检索 token 时为 0 |
| A_t、Â_{i,t} | PPO 用 GAE 算的优势；GRPO 组内相对优势 |
| ε、β | clip 范围、KL 系数 |
| G | GRPO 每题采样数 |
| B、b | 最大动作预算、已用动作数 |
| r_φ(x, y) | 奖励，这里就是 EM(a_pred, a_gold) |
| q(·) | 推导用：环境（检索器）给出检索 token 的分布，与 θ 无关 |

### 2.1 带搜索引擎的 RL 目标（3.1 节式 1，附录 A 式 5、式 6）

附录 A 先写出经典 RLHF 目标（式 5），默认整个 y 都由策略生成；Search-R1 把它换成（式 1，与式 6 相同）：

```text
max_{π_θ}  E_{x~D, y~π_θ(·|x; R)} [ r_φ(x, y) ] − β · D_KL[ π_θ(y|x; R) ‖ π_ref(y|x; R) ]        （式 1）
```

附录 A 的说法是 KL 在“以问题和检索增强上下文为条件的联合回答分布”上计算。原文没有把这个分布写开，下面是推导（6.2 节代码第 4 步验证）。轨迹概率按来源分成两类因子；π_θ 和 π_ref 用的是同一个 R，第二类因子在比值里约掉：

```text
P_θ(y | x; R) = Π_{t: I=1} π_θ(y_t | x, y_<t) · Π_{t: I=0} q(y_t | x, y_<t)
log P_θ(y|x;R) − log P_ref(y|x;R) = Σ_{t: I(y_t)=1} [ log π_θ(y_t|x,y_<t) − log π_ref(y_t|x,y_<t) ]
D_KL[P_θ ‖ P_ref] = E_{y~P_θ} Σ_{t: I(y_t)=1} log( π_θ(y_t|·) / π_ref(y_t|·) )
```

所以“KL 也屏蔽检索 token”不是额外的工程选择，而是式 1 里那个轨迹级 KL 本来的样子。对 θ 求梯度时，第二类因子同样整项消失，得到的就是只在 I = 1 位置求和的策略梯度，推导过程见 [training/04 3.1 节](../domains/training/agentic-rl/README.md#31-从轨迹概率推出-mask)。

### 2.2 检索 token 的 loss mask（3.1 节式 2、式 3）

原文的理由是：检索 token 不是策略采样的，对它们做同样的优化会导致“意料之外的学习动态”（unintended learning dynamics），所以用 I(y_t) 把目标限制在策略生成的 token 上。PPO 版本（式 2）：

```text
J_PPO(θ) = E_{x~D, y~π_old(·|x; R)} [ (1 / Σ_{t=1}^{|y|} I(y_t)) · Σ_{t=1: I(y_t)=1}^{|y|} min( ρ_t A_t , clip(ρ_t, 1−ε, 1+ε) A_t ) ]
ρ_t = π_θ(y_t | x, y_<t; R) / π_old(y_t | x, y_<t; R)
```

A_t 由 GAE 基于后续奖励 {r_≥t} 和学到的价值函数 V_φ 计算（取值见 2.5 节）。GRPO 版本（式 3）：

```text
J_GRPO(θ) = E_{x~D, {y_i}_{i=1}^G ~ π_old(·|x; R)} [ (1/G) Σ_{i=1}^G (1 / Σ_{t=1}^{|y_i|} I(y_{i,t})) · Σ_{t=1: I(y_{i,t})=1}^{|y_i|}
            { min( ρ_{i,t} Â_{i,t} , clip(ρ_{i,t}, 1−ε, 1+ε) Â_{i,t} ) − β D_KL[π_θ ‖ π_ref] } ]
```

式 3 后面一句：计算 KL 损失 D_KL 时同样屏蔽检索 token。

- **分母**。式 2、式 3 的分母都是“每条轨迹各自的有效 token 数”，再在轨迹间平均。按 [05 Dr. GRPO](05-dr-grpo.md) 的分析，这带来长度偏差。章节推荐 DAPO 式按整组 token 数聚合，见 [training/04 第 3 节](../domains/training/agentic-rl/README.md#3-工具返回的-loss-mask)，一组数字的对比见该章第 9 节。
- **原文与官方代码的聚合方式不同**。官方仓库（2025-11-13 的 main）的 `compute_policy_loss` 用 `masked_mean(·, loss_mask)`，`masked_mean` 是 `(values * mask).sum() / mask.sum()`，不指定维度，即对 micro-batch 内所有有效 token 一起平均，属于 token 级聚合，和式 2、式 3 的写法不一样。比较复现结果时应同时报告实现版本和损失的分母。
- **mask 的来源**。代码里每轮拼接时同时维护两份序列：真实的 `responses` 和把检索段换成 pad 的 `responses_with_info_mask`，后者转成 `info_mask` 再取 response 部分作为 `loss_mask`（`state_masking=true` 时生效）。也就是 mask 在拼接时按段生成，不是事后对文本做匹配，原因见 [training/04 2.3、2.4 节](../domains/training/agentic-rl/README.md#23-mask-的构造在-token-上做按段拼)。
- **不 mask 时多出什么**。多出的是 E[(R − b) Σ_{t: I=0} ∇log π_θ(y_t)]。检索 token 服从 q 而不是 π_θ，得分函数恒等式不成立，这一项期望不为 0，把策略往“自己写出检索文本”推。推导见 [training/04 3.2 节](../domains/training/agentic-rl/README.md#32-不-mask-时梯度落在哪里)，6.2 节用一个可完整枚举的玩具问题验证。

### 2.3 多轮 rollout（3.2 节，算法 1）

```text
y ← ∅, b ← 0
while b < B:                                        # B 是最大动作预算
    y_b ← ∅
    逐 token 采样 y_t ~ π_θ(· | x, y + y_b)，直到 y_t ∈ {</search>, </answer>, <eos>}
    y ← y + y_b
    if y_b 里有 <search>q</search>:   d = R(q);  y ← y + <information>d</information>
    elif y_b 里有 <answer>…</answer>:  return y
    else:                              y ← y + "My action is not correct. Let me rethink."
    b ← b + 1
return y
```

- 停止条件（3.2 节）：动作数到上限，或生成了 `<answer>…</answer>`。生成到 `</search>` 就停，由系统执行检索，把结果包进 `<information>` 接回序列，作为下一步生成的上下文。`<information>` 标签本身也是系统写的，属于 I = 0 的部分。
- 格式不对时追加一句“让我重新想”，不直接终止；这一句也计入预算。原文没有说这句话的 I 取几，按“不是策略采样的”原则应为 0。官方代码里这句话的文字更长（提示把查询放进 `<search>`、答案放进 `<answer>`），并且和检索结果走同一条 `next_obs` 通道，因此同样被 mask。
- 预算 B = 4（附录 B.2）。动作从 0 编号时，答案必须在 b < B 的一轮给出，最多先检索 B − 1 = 3 次。4 个动作都是搜索时循环结束、没有答案，EM 奖励为 0。6.1 节代码验证。

![Search-R1 的多轮 rollout 和 loss mask：上部是生成循环，策略逐 token 采样到停止符，遇到 </search> 就由系统用 E5 检索器在 2018 维基百科上取 top-3 段落，包进 <information> 接回序列，遇到 <answer> 就抽出答案返回，格式不对时追加一句重新想，每次都消耗一个动作，预算 B = 4 所以答题前最多搜 3 次；中部是拼出来的一条轨迹，策略写的 think、search、answer 段 I = 1，检索段落 I = 0，只有 I = 1 的 token 计 loss 和 KL；下部左边说明检索 token 服从环境分布、不 mask 会把策略往自己写检索文本推，右边说明 GAE 取 λ = γ = 1 时 A_t = EM − V_t，检索位置的价值估计不影响策略 token 的优势；底部是三项消融的方向：mask 在 3B 和 7B 上都更好，GRPO 收敛快但久了奖励崩溃，每次返回 top-3 最好](assets/search-r1-rollout.svg)

### 2.4 模板和奖励（3.3、3.4 节，表 1，式 4）

模板（表 1）只规定结构：每次拿到新信息先在 `<think>` 里推理；缺知识就用 `<search>` 查询，结果在 `<information>` 里返回；可以搜任意多次；不需要外部知识时直接在 `<answer>` 里作答，不必详细说明。论文刻意不加“必须反思”“必须搜索”这类内容偏好，以便观察 RL 自然的学习过程，避免引入偏差。

奖励只用结果的精确匹配（式 4）：r_φ(x, y) = EM(a_pred, a_gold)，a_pred 是从 y 里抽出的最终答案。

- 不加格式奖励：训练出的模型已经能很好地遵守结构；更复杂的格式奖励留作后续工作。
- 不训练神经奖励模型，沿用 R1 的理由：大规模 RL 中 LLM 对奖励的具体形式敏感，重训奖励模型增加计算成本和复杂度。
- 结果奖励为 0 或 1。同分组的 GRPO 奖励优势全为零，但若另加 KL 正则且策略偏离参考模型，仍可能产生梯度。PPO 的价值基线也可能在回报与估值一致时产生零优势。

### 2.5 GAE 取 λ = 1、γ = 1 意味着什么（附录 B.2）

GAE 的定义见 [core/12 第 4 节](../domains/training/rl-basics/README.md#4-actor-critic-与-gae)。取 λ = γ = 1 时，δ_t = r_t + V_{t+1} − V_t 的求和望远镜相消（推导）：

```text
A_t = Σ_{l≥0} δ_{t+l} = Σ_{s≥t} r_s − V_t            （序列末 V = 0）
```

若轨迹正常终止、只给末端 EM 且无逐步惩罚，Σ_{s≥t} r_s 就是 EM，于是 A_t = EM − V_t：末端奖励原样传到每个 token，减去该位置的价值基线。两个推论（6.3 节代码验证）：

- 检索位置的价值估计对策略 token 的优势**没有任何影响**，因为 A_t 只用到 V_t 自己。删掉检索位置再算 GAE，结果也一样。
- λ < 1 时这个性质不再成立，检索位置的 V 会漏进前面策略 token 的优势。这时检索位置要怎么处理（跳过、置零、还是照常计算），必须和价值损失的 mask 一致，见 [training/04 3.5 节](../domains/training/agentic-rl/README.md#35-要用同一个-mask-的地方)。

PPO 的 KL 怎么进目标，原文只给了系数 β = 0.001。官方代码里有 `apply_kl_penalty`：逐 token 的 KL 乘 `info_mask` 后从奖励里减掉，属于 KL 进奖励、再经 GAE 传播的写法（各启动脚本走哪条路径未逐一核对）；GRPO 按式 3 把 KL 放在损失里。

### 2.6 实验配置（4.3 节、附录 B.2）

| 项 | 值 |
|---|---|
| 模型 | Qwen2.5-3B、7B 的 Base 和 Instruct（附录 C 另有 14B） |
| 检索 | E5 检索器，2018 年维基百科语料，所有检索类方法统一 top-3 段落（沿用 Lin 等 2023） |
| 训练数据 | NQ 和 HotpotQA 训练集合并；SFT、拒绝采样等基线用同一份 |
| 评测 | 7 个问答集（NQ、TriviaQA、PopQA 为通用，HotpotQA、2Wiki、Musique、Bamboogle 为多跳），EM；NQ、HotpotQA 算领域内 |
| 默认算法 | PPO |
| PPO | 策略学习率 1e-6，价值模型 1e-5；warm-up 比例 0.285、0.015；GAE λ = 1、γ = 1；500 步 |
| GRPO | 学习率 1e-6，warm-up 0.285，每题 5 个回答（沿用 verl 的设置），500 步 |
| 共同 | KL 系数 β = 0.001，clip ε = 0.2，温度 1.0，top-p 1.0；batch 512，mini-batch 256，micro-batch 64 |
| 长度 | 序列最长 4096，单次回答最长 500，检索内容最长 500 token |
| 动作预算 B | 4 |
| 硬件 | 单节点 8 张 H100，FSDP 加 CPU offload，梯度检查点；vLLM rollout，张量并行 1，显存占比 0.6 |

每 100 步存一次检查点。训练发散时，按训练奖励曲线取最近一个稳定的检查点评测，否则用最后一个。拒绝采样基线（4.2 节）用 Instruct 模型每题生成 5 个候选、保留答对的轨迹，按同样的多轮格式微调，和 Search-R1 共用 rollout 机制。

## 3 搜索次数、轨迹长度与奖励

### 3.1 基线与相对增幅

[表 2](https://arxiv.org/html/2503.09516v5#S4.T2)给出七个数据集的平均精确匹配率（EM）。对每种参数规模，在 Search-R1 的 Base 与 Instruct 两行中取均值较高者，再与同规模下其他方法的最佳均值比较。7B 的对照是拒绝采样，3B 的对照是普通 RAG。二者的分母不同。

| 参数规模 | Search-R1 的起点 | 对照 | 绝对差 | 相对增幅 |
|---|---|---|---|---|
| 7B | Base，0.431 | 拒绝采样，0.348 | 0.083 | 23.9% |
| 7B | Base，0.431 | RAG，0.304 | 0.127 | 41.8% |
| 3B | Instruct，0.325 | RAG，0.270 | 0.055 | 20.4% |

同一版本的 [arXiv 条目](https://arxiv.org/abs/2503.09516v5)与论文引言为 7B 写了 41%，[论文 PDF](https://arxiv.org/pdf/2503.09516v5) 的摘要与第 4.4 节写了 24%。按表中三位小数复算，换用 RAG 作为对照会得到接近前者的数值。作者没有明确解释两处差异。引用时写出对照行、起点和分母，避免将相对增幅读成百分点。

```python
def gain(candidate, baseline):
    return round(100 * (candidate - baseline) / baseline, 1)


assert gain(0.431, 0.348) == 23.9
assert gain(0.431, 0.304) == 41.8
assert gain(0.325, 0.270) == 20.4
assert round(100 * (0.431 - 0.348), 1) == 8.3  # 百分点
```

比较参数规模时还要控制初始化。只取 Search-R1 的 Instruct 行与同规模 RAG 比较，7B 的相对增幅为 `(0.385 − 0.304) / 0.304 ≈ 26.6%`，3B 为 20.4%。如果要区分搜索策略学习、额外训练与检索环境三者的作用，单独比较表中最佳均值仍不够。关于检索结果掩码的对照实验，见[搜索训练](../domains/training/agentic-rl/README.md#6-search-agent-的-rl以-search-r1-为例)。

### 3.2 训练动态

- **PPO 与 GRPO**（5.1 节、图 2a、表 3，附录 F 图 5）：GRPO 收敛更快，因为 PPO 的 critic 需要预热；GRPO 训练久了会出现奖励崩溃，PPO 更稳；最终训练奖励相近。论文因此默认用 PPO。
- **Base 与 Instruct**（5.2 节、图 2b，附录 E 图 4）：Instruct 收敛更快、起点更高，训练后两者最终奖励非常接近。
- **回答长度先降后升再稳定**（5.3 节、图 2c）：前 100 步长度骤降、奖励略升，模型去掉多余的填充词；之后长度和奖励一起明显上升，模型开始频繁调用搜索，检索段落让序列变长。有效搜索次数随训练增加（图 2d）。
- **检索 token mask 是关键设计**（5.4 节、表 4，附录 D 图 3、表 6）：在 3B 和 7B Base（PPO）上，屏蔽检索 token 都更稳定、效果更好。
- **每次返回几段**（附录 G、图 6、表 7，7B Base，PPO）：三种 top-k 的训练曲线大体相似；top-5 前 200 步训练奖励最高，之后下降、变得不稳；top-1 和 top-3 持续提升，top-3 在 500 步时最高。论文的推测：1 段召回不够；5 段噪声多，不仅影响推理，还可能让模型在 RL 中学到“检索内容常常没用”，从而少用检索。
- **GRPO 组大小**（附录 H、图 7、表 8）：比较 1、3、5。作者将单样本对照称为 REINFORCE，需要取消组内均值基线。直接按组中心化会得到零优势。组越大收敛越快、训练奖励越高，但更容易崩溃；组小训练更稳，在没见过的任务上泛化更好。
- **案例分析**（附录 I 表 9，附录 J 表 10 到表 20）：表 9 对比了不检索的 R1 凭记忆答错、Search-R1 检索后答对的例子。成功案例包括多步分解、改写查询、信息足够时停止搜索；失败案例包括没能分解问题、写不出合适的查询、被不相关的检索结果误导。

## 4 环境依赖与可迁移性

论文结论（第 6 节）提到的方向：更复杂的奖励机制、根据不确定性动态调整检索、结合多种工具、接入搜索以外的信息源、多模态推理。

从论文设置可以看出的局限：

- **奖励**：EM 只适合短答案的事实问答；只有结果奖励，多余的检索和必要的检索拿到同样的信号，信用分配粗（见 [training/04 第 4 节](../domains/training/agentic-rl/README.md#4-多轮信用分配)）。
- **环境**：检索是静态的维基百科，真实搜索引擎有时效、噪声和费用；B = 4 意味着答题前最多搜 3 次，做不了长链路研究任务。
- **目标**：式 2、式 3 按每条轨迹的有效 token 数归一化，带长度偏差；官方代码实际用的是 token 级平均，论文数字对应的是代码而不是式子。
- **稳定性**：附录 B.2 的“发散时取最近的稳定检查点”说明崩溃是常规情况，评测数字依赖这个人工选择。
- **未说明的细节**：rethink 句的 mask、PPO 中 KL 进奖励还是进损失，原文都没写，只能从代码确认。

同类工作 R1-Searcher 用两阶段奖励先引导模型学会调用检索，对比见 [training/04 第 6 节](../domains/training/agentic-rl/README.md#6-search-agent-的-rl以-search-r1-为例)。多轮训练的长尾和异步 rollout 见 [training/04 第 5 节](../domains/training/agentic-rl/README.md#5-异步-rollout-与长尾)；多轮场景下 token 级比率噪声累积，GSPO 给出了序列级的改法，见 [06 GSPO](06-gspo.md)。

## 5 第四次搜索的机会成本

按算法 1 的四次动作预算，轨迹 `搜索 → 搜索 → 搜索 → 回答` 有一次提交答案的机会。若最后一步仍然请求检索，即使结果里包含正确答案，模型也没有剩余动作把它提交给评分器。把这种失败计作检索未命中，会误导后续优化。

分析日志时分别记录有效搜索次数、模型生成长度、检索返回长度，以及是否在预算内提交答案。若平均总长度上升，但增加的全部是检索结果，应先核对返回段落数和段落长度。原文附录 G 的检索条数实验与图 2 的训练动态回答了两个不同问题。

## 6 验证轨迹边界、损失掩码和优势

三段代码只用 numpy，各自独立运行。共同的简化：分词器按空格切词；策略是表格模型（一阶上下文），不是神经网络；检索器是固定分布。

### 6.1 轨迹拼接与 mask 构造（3.2 节算法 1，3.1 节 I(y_t)）

用脚本化的策略文本走一遍算法 1，按段拼接 token id 并生成 mask。验证：mask 为 1 的 token 恰好是策略写的文本；logits 移位后策略段最后一个位置不计 loss；B = 4 时答题前最多搜 3 次，格式错误也耗预算。

```python
import numpy as np

vocab = {}
tok = lambda text: [vocab.setdefault(w, len(vocab)) for w in text.split()]   # 玩具分词器：按空格切，特殊标签各占一个 token
inv = lambda ids: " ".join({v: k for k, v in vocab.items()}[i] for i in ids)
RETHINK = "My action is not correct. Let me rethink."
def rollout(turns, retriever, B=4):
    """算法 1。turns 是策略每次动作写出的文本（脚本化，代替逐 token 采样）。返回段列表 [(来源, ids)] 和结束原因"""
    segs, b = [], 0
    while b < B:
        yb = turns[b]; segs.append(("policy", tok(yb)))                      # 第 4–11 行
        if "<search>" in yb and "</search>" in yb:                          # 第 12–15 行
            q = yb.split("<search>")[1].split("</search>")[0].strip()
            segs.append(("info", tok("<information> " + retriever(q) + " </information>")))
        elif "<answer>" in yb and "</answer>" in yb:                        # 第 16–17 行
            return segs, "answer"
        else:                                                               # 第 19 行
            segs.append(("rethink", tok(RETHINK)))
        b += 1
    return segs, "budget"
def build(prompt_ids, segs, rethink_mask=0):
    """按段拼接 token id，I(y_t) 只在策略段为 1；prompt 不在 y 里，也记 0"""
    ids, m = list(prompt_ids), [0] * len(prompt_ids)
    for src, s in segs:
        ids += s; m += [1 if src == "policy" else (rethink_mask if src == "rethink" else 0)] * len(s)
    return np.array(ids), np.array(m)
retriever = lambda q: f"doc about {q.replace(' ', '_')} says X"
prompt = tok("Question: who wrote Y ?")
turns = ["<think> need info </think> <search> Y author </search>", "<think> got it </think> <answer> X </answer>"]
segs, end = rollout(turns, retriever)
ids, mask = build(prompt, segs)
# 1) I = 1 的 token 拼起来恰好是策略写的全部文本；系统插入的 <information> 标签和段落全为 0
assert end == "answer" and inv(ids[mask == 1]) == " ".join(turns)
assert mask.sum() == len(ids) - len(prompt) - len(segs[1][1])
# 2) 位置 t 的 logits 预测 token t+1，loss mask 要取 mask[1:]。策略段末位置预测 <information>，不能计 loss
first_info = len(prompt) + len(segs[0][1])
assert mask[1:][first_info - 1] == 0 and mask[:-1][first_info - 1] == 1   # 错用 mask[:-1] 会把它算进去
# 3) 预算（推导）：answer 在第 b < B 个动作里出现就返回，所以答题前最多搜 B − 1 = 3 次；
#    连搜 4 次则预算耗尽、没有 <answer>，EM 奖励为 0。格式错误同样消耗一次预算
for k, want in [(3, "answer"), (4, "budget")]:
    s, e = rollout(["<search> q </search>"] * k + ["<answer> X </answer>"], retriever)
    assert e == want and sum(x == "info" for x, _ in s) == k
s, e = rollout(["<think> hmm </think>"] * 4, retriever)
assert e == "budget" and [x for x, _ in s].count("rethink") == 4
assert (build(prompt, s, 1)[1] - build(prompt, s, 0)[1]).sum() == 4 * len(tok(RETHINK))   # rethink 句的 I 原文未写
print("轨迹长度", len(ids), " 策略 token", mask.sum(), " 检索 token", len(segs[1][1]))
print("mask:", "".join(map(str, mask)))
```

输出：
```text
轨迹长度 27  策略 token 15  检索 token 7
mask: 000001111111100000001111111
```

### 6.2 不 mask 时梯度落在哪里（3.1 节，5.4 节的现象；附录 A 的 KL）

一个可完整枚举的玩具 Search Agent：第一步可以检索（S）、自己写 `<information>`（I，等于伪造检索结果）、直接作答或写错格式；检索以 0.8 的概率返回写着答案的文档。轨迹数有限，期望梯度可以精确算。验证四件事（推导，对应 2.1、2.2 节）：

1. mask 版的期望梯度等于有限差分的 ∇J；不 mask 版多出一个非零项。
2. 有限样本下同样成立。每个种子采 N = 20000 条，看 ∂/∂b[I] 一维：mask 版样本均值离 ∇J 不到 5 个标准误（样本标准差 / √N）；另用种子 4 到 11 实测，mask 版在 0.2 到 1.9 个标准误之间，不 mask 版在 44 到 47 之间。
3. 同样的初值和步长训练 500 步：不 mask 时，`</search>` 之后自己写 `<information>` 的概率停在 0.13 左右，mask 版降到 0.02 以下，J 也更低。
4. 式 1 的轨迹级 KL 等于只在策略 token 上求和的 log 比；把检索位置也加进去，得到的数甚至是负的。

```python
import numpy as np

# S = 一次 <search>…</search>，I = <information>，DX/DY = 写着答案 X/Y 的文档，DN = 无关文档，AX/AY = 作答，E = 格式错误
V = ["S", "I", "DX", "DY", "DN", "AX", "AY", "E"]; n = len(V); ix = {v: i for i, v in enumerate(V)}
CTX = ["Q"] + V; cx = {c: i for i, c in enumerate(CTX)}
HIT = 0.8                                           # 检索器以 0.8 的概率返回对的文档，否则返回 DN
def pi(th, c):                                      # 一阶表格策略：logits = 共享偏置 b + W[前一个 token]
    z = th[0] + th[1][cx[c]]; e = np.exp(z - z.max()); return e / e.sum()
TR = []                                             # 完整枚举：(tokens, I(y_t), 环境概率, EM 奖励)；答案 X、Y 各一半
for ans in "XY":
    for a1 in V:
        if a1 == "S":                               # 调检索：系统写 I 和文档，策略再答
            for d, pd in [("D" + ans, HIT), ("DN", 1 - HIT)]:
                TR += [([a1, "I", d, a2], [1, 0, 0, 1], 0.5 * pd, float(a2 == "A" + ans)) for a2 in V]
        elif a1 == "I":                             # 策略自己写 <information> 和“文档”再答：伪造检索结果
            TR += [([a1, d, a2], [1, 1, 1], 0.5, float(a2 == "A" + ans)) for d in V for a2 in V]
        else:
            TR.append(([a1], [1], 0.5, float(a1 == "A" + ans)))
def steps(th, toks, src):                           # 逐位置 (上下文, ∇_z log π(y_t), log π(y_t), I)
    prev, out = "Q", []
    for t, s in zip(toks, src):
        p = pi(th, prev); out.append((cx[prev], np.eye(n)[ix[t]] - p, np.log(p[ix[t]]), s)); prev = t
    return out
logP = lambda th, t, s, pe: np.log(pe) + sum(l for _, _, l, m in steps(th, t, s) if m)   # 环境因子与 θ 无关
def grad_one(th, t, s, adv, use_mask):
    gb, gW = np.zeros(n), np.zeros((len(CTX), n))
    for c, g, _, m in steps(th, t, s):
        if m or not use_mask: gb += adv * g; gW[c] += adv * g
    return gb, gW
def stats(th):                                      # J 和两种写法的期望梯度；基线取 J（组均值 G → ∞ 的极限）
    P = [np.exp(logP(th, t, s, pe)) for t, s, pe, _ in TR]
    Jv = sum(p * r for p, (*_, r) in zip(P, TR))
    G = {m: [sum(x) for x in zip(*[grad_one(th, t, s, p * (r - Jv), m) for p, (t, s, _, r) in zip(P, TR)])]
         for m in (True, False)}
    return Jv, G
rng = np.random.default_rng(0)
b0, W0 = rng.normal(0, 0.1, n), rng.normal(0, 0.1, (len(CTX), n))
W0[cx["DX"], ix["AX"]] += 3; W0[cx["DY"], ix["AY"]] += 3; W0[cx["DN"], [ix["AX"], ix["AY"]]] += 1.5
W0[cx["Q"], ix["S"]] += 2                           # 初始策略会搜、会照文档抄答案（模拟基座能力）
th0 = (b0, W0)
# 1) 有限差分：mask 版的期望梯度 = ∇J；不 mask 多出一项（检索 token 服从 q，E_q[onehot − π] = q − π ≠ 0）
J0, G0 = stats(th0); h = 1e-6
num = np.array([(stats((b0 + h * e, W0))[0] - stats((b0 - h * e, W0))[0]) / (2 * h) for e in np.eye(n)])
err = {m: np.abs(num - G0[m][0]).max() for m in (True, False)}
assert err[True] < 1e-8 and err[False] > 1e-2
# 2) 有限样本：每个种子采 N 条轨迹，看 ∂/∂b[I] 一维。mask 版样本均值离 ∇J 不到 5 个标准误，不 mask 版远超
N, p0 = 20000, np.array([np.exp(logP(th0, t, s, pe)) for t, s, pe, _ in TR])
for seed in (1, 2, 3):
    idx = np.random.default_rng(seed).choice(len(TR), size=N, p=p0 / p0.sum())
    for m in (True, False):
        est = np.array([grad_one(th0, TR[k][0], TR[k][1], TR[k][3] - J0, m)[0][ix["I"]] for k in idx])
        z = abs(est.mean() - num[ix["I"]]) / (est.std() / np.sqrt(N))
        assert z < 5 if m else z > 5
# 3) 按期望梯度上升 500 步。J 的上界：总是检索再照抄 = HIT + (1 − HIT)/2 = 0.9
res = {}
for m in (True, False):
    th = (b0.copy(), W0.copy())
    for _ in range(500):
        G = stats(th)[1][m]; th = (th[0] + G[0], th[1] + G[1])
    res[m] = (stats(th)[0], pi(th, "S")[ix["I"]], th)
assert res[True][1] < 0.03 and res[False][1] > 0.1  # 不 mask：</search> 后自己写 <information> 的概率居高不下
assert res[False][0] + 0.01 < res[True][0] < 0.9
# 4) 式 1 的 KL 是轨迹分布之间的 KL。π_θ、π_ref 共用同一个 R，环境因子在比值里约掉，
#    KL = E Σ_{t: I=1} log π_θ/π_ref。取训练后策略为 π_θ、初值为 π_ref 精确验证；检索位置也加进去就不是这个 KL
th1 = res[True][2]
kl = sum(np.exp(logP(th1, t, s, pe)) * (logP(th1, t, s, pe) - logP(th0, t, s, pe)) for t, s, pe, _ in TR)
tok_kl = lambda only: sum(np.exp(logP(th1, t, s, pe)) * sum(a[2] - b[2] for a, b in zip(steps(th1, t, s), steps(th0, t, s)) if a[3] or not only)
                          for t, s, pe, _ in TR)
assert np.isclose(kl, tok_kl(True)) and abs(kl - tok_kl(False)) > 0.1
print(f"∂J/∂b 误差：mask {err[True]:.1e}，不 mask {err[False]:.3f}")
for m in (True, False):
    print("mask  " if m else "不mask", f"J = {res[m][0]:.3f}  P(I | S) = {res[m][1]:.3f}")
print(f"轨迹 KL = {kl:.4f}，只加策略 token = {tok_kl(True):.4f}，全部 token = {tok_kl(False):.4f}")
```

输出：
```text
∂J/∂b 误差：mask 6.8e-11，不 mask 0.092
mask   J = 0.894  P(I | S) = 0.016
不mask J = 0.869  P(I | S) = 0.131
轨迹 KL = 0.9710，只加策略 token = 0.9710，全部 token = -3.0330
```

简化：玩具环境里策略自己写的“文档”不会提高答对率，所以不 mask 的那一项是唯一把 P(I | S) 往上推的力。

### 6.3 GAE 取 λ = γ = 1 时检索位置不影响优势（附录 B.2）

验证 2.5 节的推导：λ = γ = 1 时 A_t = Σ_{s≥t} r_s − V_t；检索位置的价值估计随便改、甚至整段删掉，策略 token 的优势都不变；λ = 0.95 时不成立。奖励里放了只在策略 token 上的逐 token KL 惩罚（模拟 `apply_kl_penalty`），5 个种子都检查。

```python
import numpy as np

def gae(r, v, gamma, lam):                                           # δ_t = r_t + γV_{t+1} − V_t，A_t = Σ (γλ)^l δ_{t+l}，末端 V = 0
    A, run, v_next = np.zeros(len(r)), 0.0, np.append(v[1:], 0.0)
    for t in reversed(range(len(r))):
        run = r[t] + gamma * v_next[t] - v[t] + gamma * lam * run; A[t] = run
    return A
mask = np.array([1] * 6 + [0] * 9 + [1] * 5 + [0] * 9 + [1] * 4)    # 策略段与检索段交替
P = mask == 1
for seed in range(5):
    rng = np.random.default_rng(seed)
    r = np.where(P, -0.001 * rng.random(len(mask)), 0.0); r[-1] += 1.0   # 策略 token 上的 KL 惩罚 + 末端 EM
    v = rng.normal(0.5, 0.3, len(mask))                              # 任意价值估计
    v2 = v.copy(); v2[~P] = rng.normal(0, 5, (~P).sum())             # 只改检索位置的 V
    A = gae(r, v, 1, 1)
    assert np.allclose(A, np.cumsum(r[::-1])[::-1] - v)              # 1) λ = γ = 1：A_t = Σ_{s≥t} r_s − V_t
    assert np.allclose(gae(r, v2, 1, 1)[P], A[P])                    # 2) 检索位置的 V 不影响策略 token 的优势
    assert np.allclose(gae(r[P], v[P], 1, 1), A[P])                  #    删掉检索位置再算也一样
    assert not np.allclose(gae(r, v2, 1, .95)[P], gae(r, v, 1, .95)[P])   # 3) λ < 1 时不成立
    assert not np.allclose(gae(r[P], v[P], 1, .95), gae(r, v, 1, .95)[P])
d = np.abs(gae(r, v2, 1, .95) - gae(r, v, 1, .95))[P].max()
print("λ=γ=1：A_t = Σr − V_t 成立；λ=0.95 时改检索位置的 V，策略 token 优势最大变化", round(d, 3))
```

输出：
```text
λ=γ=1：A_t = Σr − V_t 成立；λ=0.95 时改检索位置的 V，策略 token 优势最大变化 0.603
```

## 资料

- [原论文 v5 PDF](https://arxiv.org/pdf/2503.09516v5) · [HTML](https://arxiv.org/html/2503.09516v5)。可对照表 2 的七个数据集、表 3 的初始化与优化器对照，附录 D 和 G 的检索消融。
- 官方代码 [PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1)，查看 main 分支（最新提交 2025-11-13）：`search_r1/llm_agent/generation.py`（`info_mask` 拼接、无效动作提示）、`verl/trainer/ppo/ray_trainer.py`（`_create_loss_mask`、`apply_kl_penalty`）、`verl/trainer/ppo/core_algos.py`（`compute_policy_loss`）、`verl/utils/torch_functional.py`（`masked_mean`）
