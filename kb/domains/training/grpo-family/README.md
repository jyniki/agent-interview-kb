# GRPO 及其变体：Dr. GRPO、DAPO、GSPO

> 预计 235 分钟 · [配套练习](questions.md)
> 前置：[强化学习入门](../rl-basics/README.md)（策略梯度与基线、PPO 的 clip 目标、KL 估计量）
> 相关：[Agentic RL](../agentic-rl/README.md)（多轮 rollout、工具返回的 loss mask）、[奖励与 Verifier](../reward-verifier/README.md)（奖励从哪来）、[RL 训练框架](../training-systems/README.md)（训练和推理引擎怎么协同）

## 1 损失为零时策略仍会更新

考虑同一个问题的两个单词元回答。一个正确，一个错误。把两者的奖励 1 和 0 减去组均值，再除以总体标准差，优势分别为 1 和 −1。假设本轮开始时新旧策略都给这两个动作各一半概率，参考策略相同，忽略 KL 项。按两条回答平均后的代理目标恰好为零。

令正确动作的概率为 $p=σ(z)$，错误动作为 $1-p$。在裁剪尚未生效的邻域内，固定旧策略与本批优势，代理目标为

$$J(z)=\tfrac{1}{2}\left[\tfrac{p}{0.5}-\tfrac{1-p}{0.5}\right]=2p-1.$$

在 $z=0$ 处，$J=0$，导数却是 $2p(1-p)=0.5$。如果实现最小化的是负目标，导数符号要反过来。训练监控应把批内损失、无奖励差异的组占比、实际生效的词元数和独立评测分数分开。全对和全错两种组都可能产生零优势，但前者需要更难的任务，后者可能需要检查环境或补充示范。

```mermaid
flowchart LR
  A[问题 q] --> B[旧策略采 G 个回答]
  B --> C[Verifier 给每个回答打分]
  C --> D[组内优势]
  D --> E[token 级比率与 clip]
  E --> F[聚合成一个 loss]
  F --> H[反向传播更新策略]
  C -.->|DAPO 动态采样，过滤全对和全错的组| D
  D -.->|Dr. GRPO 不除 std| E
  E -.->|DAPO 调大上界，GSPO 改成序列级比率| F
  F -.->|DAPO 除以总 token 数，Dr. GRPO 除以常数| H
```

## 2 原始 GRPO：从策略梯度到组内基线

出处：[Shao 等，DeepSeekMath，arXiv 2402.03300](https://arxiv.org/abs/2402.03300)，2024-02，第 4.1 节和附录 A.1.6。精读见 [DeepSeekMath](../../../papers/02-deepseekmath-grpo.md)。

### 2.1 起点：带基线的策略梯度

设问题为 q，回答为 o，整个回答的结果奖励为 R(q, o)。对每一个词元，策略梯度把该词元的对数概率梯度乘以回报与基线之差。固定前缀后，若基线不依赖这个位置采到的动作，减去它不会改变期望梯度。推导和反例见[策略梯度与基线](../rl-basics/README.md#3-策略梯度与基线)。

GRPO 沿用 [PPO 的裁剪目标](../rl-basics/README.md#5-ppo限制每次更新的幅度)。区别在于，结果监督下同一条回答内的所有词元共享一个优势。要判断这种估计改变了哪些权重，需要分别看同组回答的关系、回答长度和聚合分母。

### 2.2 组内均值为什么是合理的基线

对同一个 q，从 π_θold 独立采 G 个回答 o_1 … o_G，奖励记为 r_1 … r_G。GRPO 的结果监督优势（论文 4.1.2 节）是：

```text
Â_i = ( r_i − mean(r) ) / std(r)          回答 i 的所有 token 共享这个值
```

当 G = 1 时，样本奖励等于组均值，中心化优势为 0。若分母未加稳定项，标准差也为 0。以下讨论要求 G ≥ 2，组内奖励相同时显式将优势设为 0。

先只看分子 r_i − mean(r)。mean(r) 里含有 r_i 本身，而 r_i 依赖 o_i，所以它不是严格意义上“和动作无关”的基线。把它拆开：

```text
r_i − mean(r) = r_i − (1/G) r_i − (1/G) Σ_{j≠i} r_j
              = ((G−1)/G) · ( r_i − (1/(G−1)) Σ_{j≠i} r_j )
              = ((G−1)/G) · ( r_i − b_{−i} )
```

b_{−i} 是去掉自己之后其他 G−1 个回答的平均奖励（留一均值，leave-one-out）。其他回答和 o_i 独立采样，所以 b_{−i} 不依赖 o_i，是合法的基线。括号里正是 RLOO（REINFORCE Leave-One-Out）的优势。Dr. GRPO 论文附录 A 写出了同一个等式：G/(G−1) · Ã_i = Â_i^RLOO。

仅用组内均值时，可从留一基线推出梯度的精确缩放。第 6.1 节通过穷举验证这一点。

若再除以本组标准差，每组的权重就会随采样结果而改变，期望梯度的方向也可能变化。

上面的期望关系针对当前策略采样、未裁剪、无 KL 项的奖励梯度。保留比例因子 (G−1)/G 时，方向相同但数值有偏。乘以 G/(G−1) 可以消除这一偏差，还需满足以下条件。

1. 同组的 G 个回答独立采样。共享固定的题干或复用它的 KV 不影响这个条件。若先随机生成一段推理，再从同一随机前缀分叉，或把回答去重后重新组批，则需检查回答之间的依赖。
2. 基线只用奖励的均值，不除以依赖本组奖励的量。
3. 每个回答的权重和它自己的长度无关。原始 GRPO 的 1/|o_i| 违反这一条，见第 3.1 节。

### 2.3 完整目标：DeepSeekMath 式 3

```text
J_GRPO(θ) = E[ q ~ P(Q), {o_i}_{i=1..G} ~ π_θold(O|q) ]
    (1/G) Σ_{i=1..G} (1/|o_i|) Σ_{t=1..|o_i|} {
        min( ρ_{i,t} Â_{i,t} , clip(ρ_{i,t}, 1−ε, 1+ε) Â_{i,t} ) − β · D_KL[π_θ ‖ π_ref]
    }
ρ_{i,t} = π_θ(o_{i,t} | q, o_{i,<t}) / π_θold(o_{i,t} | q, o_{i,<t})
```

逐项看：

| 项 | 含义 | 说明 |
|---|---|---|
| E[q, {o_i}] | 先抽一个问题，再用旧策略采一组 G 个回答 | 期望是对“问题 × 一整组回答”取的，不是对单个回答 |
| 1/G · Σ_i | 组内 G 个回答取平均 | 每个回答的总权重相同 |
| 1/\|o_i\| · Σ_t | 回答内对 token 取平均 | 长度偏差的来源，见 3.1 |
| ρ_{i,t} | 新旧策略在这个 token 上的概率比 | 若采样与训练使用相同分布，首次更新前为 1 |
| Â_{i,t} | 优势 | 结果监督下 Â_{i,t} = Â_i，同一回答所有 token 相同 |
| min(…, clip(…)) | PPO 的截断目标 | 比率走出 [1−ε, 1+ε] 且继续朝有利方向走时，梯度为 0 |
| β · D_KL | 对参考模型 π_ref 的 KL 惩罚 | π_ref 通常是 RL 开始时的 SFT 模型；论文 β = 0.04 |

和 PPO 相比改了两处。第一，优势由组内相对奖励算出，不需要 critic。论文的理由之一是奖励模型本来就用同一问题下不同回答的比较数据训练，组内相对的算法和它一致。第二，KL 直接加在 loss 里，不加进每个 token 的奖励，这样 Â 的计算不受 KL 影响。

过程监督（4.1.3 节）的版本把每个推理步骤的奖励一起标准化，token 的优势是它之后所有步骤标准化奖励之和。本章只讨论结果监督。奖励怎么设计见 [奖励与 Verifier](../reward-verifier/README.md)。

### 2.4 k3 KL 估计量：为什么无偏且非负

GRPO 不算整个词表上的 KL，只在采到的 token 上算一个估计值（论文式 4，引用 [Schulman 2020](http://joschu.net/blog/kl-approx.html)）：

```text
D_KL ≈ π_ref(o_{i,t}|…) / π_θ(o_{i,t}|…) − log( π_ref(o_{i,t}|…) / π_θ(o_{i,t}|…) ) − 1
```

记 x = π_ref / π_θ，估计量就是 k3 = x − 1 − log x。设 token 从 π_θ 采样，且参考策略与当前策略具有相同支持集。若采样时用 top-k 去掉部分候选，须区分截断后的实际分布和完整词表分布。

**无偏**。E[x] = Σ_o π_θ(o) · π_ref(o)/π_θ(o) = Σ_o π_ref(o) = 1，所以 E[x − 1] = 0。剩下 E[−log x] = Σ π_θ log(π_θ/π_ref) = KL(π_θ ‖ π_ref)。两项相加：

```text
E_{o~π_θ}[ x − 1 − log x ] = 0 + KL(π_θ ‖ π_ref)
```

x − 1 是一个期望为 0 的控制变量。Schulman 的文章里写成 −log r + λ(r − 1)，k3 取 λ = 1。

**非负**。log 是凹函数，在 x = 1 处的切线是 x − 1，凹函数在切线下方，所以 log x ≤ x − 1，即 k3 ≥ 0，在 x = 1 时取等号。k3 就是 log x 和它切线之间的竖直距离。

k1 = −log x 同样无偏，但单个样本可以为负。k2 = (log x)²/2 恒非负，通常有偏。各估计量的方差取决于概率比的分布。[KL 约束：三种“别走太远”](../rl-basics/README.md#6-kl-约束三种别走太远)有三者的表。第 6.6 节用采样比较三者。下面的二元分布展示一种需要特别留意的情形。若当前策略很少生成某个词元，但参考策略仍给它一半概率，该词元的概率比很大，足以让 k3 的方差高于 k1。

```python
from math import log, isclose

p = [0.999, 0.001]
q = [0.5, 0.5]
x = [qi / pi for pi, qi in zip(p, q)]
k1 = [-log(v) for v in x]
k3 = [v - 1 - log(v) for v in x]


def moments(values):
    mean = sum(prob * val for prob, val in zip(p, values))
    var = sum(prob * (val - mean)**2 for prob, val in zip(p, values))
    return mean, var


m1, v1 = moments(k1)
m3, v3 = moments(k3)
assert isclose(m1, m3) and min(k3) >= 0
assert v3 > 100 * v1
```

**作为 loss 求导时要小心**。k3 的值是 KL(π_θ ‖ π_ref) 的无偏估计，但它的梯度不是这个 KL 的梯度。把采到的 token 当作固定数据，对单个样本求导：

```text
∇_θ k3 = ( 1 − π_ref/π_θ ) · ∇_θ log π_θ(o)
E_{o~π_θ}[ ∇_θ k3 ] = Σ_o ( π_θ − π_ref ) ∇_θ log π_θ = −Σ_o π_ref ∇_θ log π_θ = ∇_θ KL(π_ref ‖ π_θ)
```

这个等式针对固定前缀、当前策略采样、对单个位置直接求导的情况。若复用旧策略样本，或用依赖回答长度的权重聚合，就不能直接把整批梯度解释成某一方向的 KL 梯度。

### 2.5 梯度长什么样：一批数据只更新一次时

DeepSeekMath 的设置是每次采样后只更新一次（4.2 节）。更新前 π_θ = π_θold，ρ = 1，clip 不触发。附录 A.1.6 在这个假设下写出梯度（式 20、21）：

```text
∇_θ J_GRPO = E[ (1/G) Σ_i (1/|o_i|) Σ_t ( Â_{i,t} + β (π_ref/π_θ − 1) ) ∇_θ log π_θ(o_{i,t} | q, o_{i,<t}) ]
```

括号里是每个 token 的梯度系数。它由两部分组成：优势，加上一个 KL 修正。π_θ 比 π_ref 更偏好这个 token 时，π_ref/π_θ < 1，修正为负，往回拉；反之往前推。

当采样与训练使用相同策略和分布时，首次前向的比率为 1。后续更新才可能触发裁剪。DAPO 每个 rollout 步做 16 次梯度更新，GSPO 把一次采样分成 4 个小批次。是否实际发生裁剪取决于每个样本的比率和优势符号。若异步采样使用旧权重，首次训练前向也可能触发裁剪。

### 2.6 和 PPO 比，省了什么、代价是什么

| | PPO | GRPO |
|---|---|---|
| 基线 | critic 逐 token 估计 V(s_t)，用 GAE 算优势 | 同一问题 G 个回答的平均奖励 |
| KL 约束 | 通常作为惩罚加进每个 token 的奖励 | 直接加在 loss 里 |
| 要加载的模型 | 策略、参考、奖励、critic | 策略、参考、奖励（规则奖励时不需要奖励模型） |
| 每题采样数 | 通常 1 个 | G 个，DeepSeekMath 用 64 |

省掉的是一个和策略同规模的 critic：它的权重、梯度和优化器状态。显存按每参数多少字节估算见 [显存估算：参数、梯度、优化器状态、激活](../training-systems/README.md#2-显存估算参数梯度优化器状态激活)。

代价有三个。第一，每个问题要采 G 个回答，若平均长度相同，生成 token 数约为单次的 G 倍，耗时还受并发和前缀复用影响。第二，同组奖励全相同时（全对或全错），优势全为 0，这组只剩 KL 项的梯度。第三，结果监督下同一回答所有 token 的优势相同，没有 token 级的信用分配。多轮场景里的信用分配见 [多轮信用分配](../agentic-rl/README.md#4-多轮信用分配)。

## 3 Dr. GRPO：去掉两处归一化

出处：[Liu 等，Understanding R1-Zero-Like Training: A Critical Perspective，arXiv 2503.20783](https://arxiv.org/abs/2503.20783)，2025-03，第 3.1、3.2 节和附录 A。精读见 [Dr. GRPO](../../../papers/05-dr-grpo.md)。

论文图 4 把 GRPO 里实际起作用的优势写成“无偏优势被重新加权”：

```text
a_{i,t} = Ã_{i,t} / ( std(R) · |o_i| )        Ã_{i,t} = R(q, o_i) − mean(R)
```

两个分母各带来一种偏差。下面分别用式子说明。

### 3.1 长度偏差：1/|o_i| 让 token 的权重依赖回答长度

取 μ = 1、β = 0，π_θ = π_θold，式 3 对回答 i 第 t 个 token 的 log 概率求导，得到它的梯度系数：

```text
c_{i,t} = Â_i / ( G · |o_i| )
```

同一回答的 |o_i| 个 token 系数相同，加起来是 Â_i / G，和长度无关。也就是说，GRPO 给每个回答分配同样的“总量”，再平摊到它的 token 上。回答越长，每个 token 分到的越少。

分正确和错误两种情况看：

- **正优势**。两条回答同样正确、优势相同时，短回答中每个 token 的正系数更大。
- **负优势**。两条回答同样错误、优势相同时，长回答中每个 token 的负系数绝对值更小。实际更新还取决于各 token 的得分函数和其他样本的梯度。

换个角度看期望。把同一回答里的 token 梯度加起来，Σ_t ∇log π_θ(o_{i,t} | …) = ∇log π_θ(o_i | q)。于是 GRPO 的梯度估计变成：

```text
(1/G) Σ_i ( Â_i / |o_i| ) · ∇_θ log π_θ(o_i | q)
```

若 b 固定且不做组内标准化，这个估计量对应 `E[(R−b)/|o|]` 的梯度。原始 GRPO 的组均值与标准差来自当前样本，不能直接套用这个等式。第 6.3 节用四种候选回答隔离长度权重的影响。

训练里的表现：奖励上升放缓后，GRPO 的回答长度仍在涨；论文图 5 把正确和错误回答分开统计，GRPO 下错误回答明显更长。

论文还指出，这个偏差在 GRPO 之前就存在。trl、OpenRLHF、verl 等开源 PPO 实现都按回答长度归一化 loss（表 2、代码清单 1）：OpenRLHF 式的写法先按每条回答的 token 数求平均（`masked_mean(loss, mask, dim=-1).mean()`），trl、verl 式的写法按整批 token 数求平均。作者推测它沿用了预训练的习惯：预训练把 token 打包进固定长度的上下文，按长度求平均没有问题；RL 里回答长度不是常数，同样的写法就引入了偏差。

### 3.2 难度偏差：std 归一化放大难度极端的题

设奖励只取 0 和 1，一组 G 个回答里答对的比例是 p（组内通过率）。那么 mean(r) = p，总体标准差 std(r) = √(p(1−p))。

| | 正确回答的优势 | 错误回答的优势 | 一组优势绝对值之和 |
|---|---|---|---|
| 不除 std：r − mean | 1 − p | −p | 2G · p(1−p) |
| 除以 std | √((1−p)/p) | −√(p/(1−p)) | 2G · √(p(1−p)) |

表中根式要求 `0 < p < 1`。全对或全错时，减去均值后每项都为零，使用带 ε 的分母可得到零优势。KL 正则仍可能带来梯度。

用“一组优势绝对值之和”比较优势系数的规模。实际梯度还取决于各 token 的方向、长度权重和 clip。除以 std 后，每道题的分量被乘上 1/√(p(1−p))。p = 0.5 时这个系数是 2，p 越接近 0 或 1 系数越大。几乎全对和几乎全错的题，在更新里的相对权重被放大了。

具体数字：G = 16，15 对 1 错。不除 std 时那条错误回答的优势是 −15/16 ≈ −0.94；除以 std 后是 −√15 ≈ −3.87。标准化前后，两组的相对系数之比变化了约 2.07 倍（两组 std 之比 0.5 / 0.242）。第 6.4 节的代码验证了这些数。

若改用样本标准差，分母放大 √(16/15)，甲组单条错误优势变为 −3.75，乙组为 −√(15/16)。组大小相同且忽略稳定项时，两组之间的绝对值之比仍为 √15。

**三个容易混淆的比值**。记 15 对 1 错为甲组，8 对 8 错为乙组。标准化后，甲组单条错误优势的绝对值是乙组的 √15 倍，整组优势绝对值之和却只有乙组的 `2√15 / 16 ≈ 0.484`。在标准化前，整组之比是 `15/64 ≈ 0.234`。把这两次的整组之比相除才得到 `0.484 / 0.234 ≈ 2.07`。相对权重增加，甲组的总量仍小于乙组。

这为什么是偏差？2.2 节说过，除以一个随本组奖励变化的量，不再是乘常数。不同组被乘上不同的系数，期望梯度的方向就变了。第 6.1 节的代码在一个三选一的玩具问题上穷举所有分组，显示除以 std 后期望梯度各分量相对真梯度的倍数不再相同。

另一个副作用：除以 std 让优势对奖励的尺度不敏感。一组奖励 [1, 1, 1, 0.999] 和 [1, 1, 1, 0] 得到几乎一样的标准化优势。奖励里有微小噪声时（例如评分模型的打分抖动），噪声会被放大成和真实差异一样大的信号。

论文的说法是：优势归一化是 RL 的常用技巧，但通常在整个 batch 上做。batch 级归一化对所有样本乘同一个数，不改变相对权重；按问题归一化才会让不同问题的权重不同。

### 3.3 修法：去掉 std，分母换常数

两步：

1. 优势改为 Ã_i = r_i − mean(r)，不除 std。
2. 聚合时，每条回答对 token 求和后除以一个全局常数 MAX_TOKENS（例如生成长度上限），再对回答求平均。

代码清单 1 里的改动只有一行（摘自论文，不可单独运行）：

```python no-run
def masked_mean(tensor, mask, dim):
    return (tensor * mask).sum(axis=dim) / mask.sum(axis=dim)      # 有偏
    # 改为：return (tensor * mask).sum(axis=-1) / MAX_TOKENS       # Dr. GRPO

loss_variant1 = masked_mean(ppo_loss, response_mask, dim=-1).mean()   # 按每条回答长度归一化（如 OpenRLHF）
loss_variant2 = masked_mean(ppo_loss, response_mask, dim=None).mean() # 按整批 token 数归一化（如 trl、verl）
```

改完后每个 token 的梯度系数是 Ã_i / (G · MAX_TOKENS)，只差一个常数。附录 A 推出的梯度（式 6）是：

```text
∇_θ J = E[ (1/G) Σ_i Σ_t ∇_θ log π_θ(o_{i,t} | q, o_{i,<t}) · Ã_{i,t} ]
```

这就是 2.1 节的 REINFORCE 加基线，2.2 节已经说明它等于 RLOO 乘 (G−1)/G。常数取多少只影响梯度范数，相当于调学习率。论文用的设置里 β = 0，不带 KL：规则 Verifier 不存在奖励模型的分布偏移，去掉 KL 还省掉参考模型。

注意 loss_variant2。它按整个 batch 的 token 总数归一化，同一 batch 里每个 token 的权重相同，看起来已经没有长度偏差。论文仍把它列为有偏写法，原因见下一节 DAPO 的对比。

## 4 DAPO：四个工程改进

出处：[DAPO: An Open-Source LLM Reinforcement Learning System at Scale，arXiv 2503.14476](https://arxiv.org/abs/2503.14476)，2025-03，第 2.3 节和第 3 节。精读见 [DAPO](../../../papers/04-dapo.md)。

DAPO 是在长 CoT 推理训练里总结出的一组改动。目标（论文式 8）：

```text
J_DAPO(θ) = E[ (q,a) ~ D, {o_i} ~ π_θold(·|q) ]
    ( 1 / Σ_{i=1..G} |o_i| ) Σ_{i=1..G} Σ_{t=1..|o_i|}
        min( r_{i,t}(θ) Â_{i,t} , clip(r_{i,t}(θ), 1−ε_low, 1+ε_high) Â_{i,t} )
s.t.  0 < |{ o_i | is_equivalent(a, o_i) }| < G
```

a 是标准答案，r_{i,t}(θ) 就是前文的 ρ_{i,t}，Â 仍是除以 std 的组内优势。和式 3 相比改了四处：clip 上下界解耦、加了采样约束、分母改成整组 token 总数、去掉 KL。去掉 KL 的理由（2.3 节）是长 CoT 训练中模型本来就要大幅偏离初始模型，这个约束没有必要。奖励是规则奖励，答对 1、答错 −1。

### 4.1 Clip-Higher：为什么只调大上界

正优势样本的比率超过 1+ε 后，继续提高该动作概率不再增加这个样本的裁剪目标。换算到概率空间，转折点为 (1+ε)π_old。取论文第 3.1 节的 ε = 0.2。

| 旧概率 | 上界 (1+ε)·π_old | 实际意义 |
|---|---|---|
| 0.9 | 1.08 | 超过 1，等于不受限 |
| 0.01 | 0.012 | 上涨 0.002 后，此项不再提供增大的梯度 |

旧概率为 0.01 的动作只需增加 0.002 即可到达转折点。其他样本通过共享参数仍能改变它的概率。DAPO 图 3a 报告，被上界裁剪的 token 平均概率低于 0.2。

DAPO 保持 ε_low = 0.2，把 ε_high 调到 0.28。旧概率为 0.01 时，上侧转折点变为 0.0128。若增大 ε_low，则负优势项在更低的比率处才停止鼓励概率下降。

### 4.2 Dynamic Sampling：零优势组从哪来

对固定问题，设每次回答独立、通过概率为 p，奖励只有 0 和 1。G 个回答全对或全错的概率是 p^G + (1−p)^G。p = 0.9、G = 8 时约 0.43，G = 16 时约 0.19。随着 p 从 0 升到 1，这个概率先降后升。论文图 3b 观察到了训练后期零优势组增加的情况。

若分母统计整批采样的 token，零优势组虽然没有奖励梯度，却仍占据分母，因而缩小其余组的贡献。另加的 KL 项仍可能产生梯度。

做法：过采样，丢掉通过率恰为 0 或 1 的题，直到 batch 填满有效的题。论文认为同步 RL 系统里生成时间由长尾样本决定，多采一些题对总时间影响不大。

### 4.3 Token 级聚合：和 Dr. GRPO 的常数分母差在哪

三种聚合方式下，一个 token 的权重是：

| 聚合 | loss 写法 | 回答 i 中一个 token 的权重 |
|---|---|---|
| GRPO 原版（样本级） | (1/G) Σ_i (1/\|o_i\|) Σ_t ℓ_{i,t} | 1 / (G · \|o_i\|) |
| DAPO（token 级） | Σ_i Σ_t ℓ_{i,t} / Σ_j \|o_j\| | 1 / Σ_j \|o_j\| |
| Dr. GRPO（常数） | (1/G) Σ_i Σ_t ℓ_{i,t} / MAX_TOKENS | 1 / (G · MAX_TOKENS) |

ℓ_{i,t} 是每个 token 的 clip 目标。

按总 token 数平均时，同一归一化范围内每个位置的聚合权重相同。DAPO 式 8 在同一问题的 G 个回答内求和，这使每道题的总权重相同。若改成按整个 mini-batch 的有效 token 数求平均，较长的题会获得更大的权重。

DAPO 的分母取决于实际采样的长度，期望梯度涉及随机分子与分母的联合分布。Dr. GRPO 则以固定长度上限归一化，满足第 2.2 节条件时，期望奖励梯度只差一个常数因子。

对比这两种方法时，可固定采样结果，分别记录有效长度总和、分母和梯度范数。固定分母能隔离长度的影响，但不同生成上限仍会改变梯度尺度。

### 4.4 Overlong Reward Shaping：截断样本怎么处理

因长度限制而没有生成最终答案的样本，可能只是推理尚未完成。若任务允许继续作答，直接判错可能引入噪声。若限长本来就是任务约束，超长本身也可以是失败。

DAPO 第 3.4 节依次研究了过滤和软惩罚。复现时要分别说明截断样本是否参与损失、长度惩罚如何计入评分。



1. **Overlong Filtering**：截断样本的 loss 直接 mask 掉。论文发现这一步就明显稳定了训练。
2. **Soft Overlong Punishment**（式 13）：在上限前留一段缓冲区，缓冲区内惩罚从 0 线性降到 −1，加到正确性奖励上。

```text
R_length(y) = 0                                   若 |y| ≤ L_max − L_cache
            = ((L_max − L_cache) − |y|) / L_cache  若 L_max − L_cache < |y| ≤ L_max
            = −1                                  若 |y| > L_max
```

L_max 是允许的最大长度，L_cache 是缓冲区长度。论文取期望最大长度 16,384，缓冲区 4,096，生成上限 20,480。第 6.5 节有它的实现。

工具超时造成的截断是环境问题，不应该按长度惩罚，见 [多轮 rollout 与环境交互](../agentic-rl/README.md#2-多轮-rollout-与环境交互)。

### 4.5 熵的动态：熵为什么会塌缩，怎么控制

Cui 等研究策略更新对熵的影响。Wang 等按位置熵筛选梯度，比较不同筛选比例在推理任务上的表现。

出处：[Cui 等，The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models，arXiv 2505.22617](https://arxiv.org/abs/2505.22617)，2025-05，第 2、3、4 节；[Wang 等，Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning，arXiv 2506.01939](https://arxiv.org/abs/2506.01939)，2025-06，第 2 到 6 节。

**熵指什么**。位置 t 的 token 熵是模型在这个位置对整个词表的分布的熵：H_t = −Σ_j p_{t,j} log p_{t,j}，p_t 是 logits 除以采样温度后的 softmax（Wang 等 2.1 节）。它属于“这个位置的分布”，不属于采到的那个 token。监控里的“策略熵”通常是对所有有效 token 的 H_t 求平均。

Cui 等在部分训练设置中观察到熵在早期下降、下游性能随后进入平台。他们用 R = −a·e^H + b 拟合性能 R 和熵 H 的关系，a、b 来自实验。H = 0 时拟合值为 b−a，不能据此推断其他模型或任务的性能上限。

**熵变化由什么决定**。在一个状态 s 上，策略是 logits z 的 softmax。对 H = −Σ_b π_b log π_b 求导，用 ∂π_b/∂z_a = π_b(δ_ab − π_a)：

```text
∂H/∂z_a = −Σ_b (log π_b + 1) · π_b (δ_ab − π_a)
        = −π_a (log π_a + 1) + π_a Σ_b π_b (log π_b + 1)
        = −π_a ( log π_a − E_{b~π}[log π_b] )
```

logits 变化 Δz 很小时，一阶近似 ΔH ≈ Σ_a (∂H/∂z_a) Δz_a = −Σ_a π_a (log π_a − E[log π]) Δz_a，这正是一个协方差：

```text
ΔH ≈ −Cov_{a~π}( log π(a|s) , Δz_a )                         （Cui 等引理 1）
```

普通策略梯度在表格 softmax 上的 logits 变化是 Δz_a = η · π(a|s) · A(s, a)（命题 1），代入得：

```text
ΔH ≈ −η · Cov_{a~π}( log π(a|s) , π(a|s) · A(s, a) )          （定理 1）
```

读法：高概率的动作拿到正优势、低概率的动作拿到负优势时，协方差为正，熵下降。模型“自信且答对”的 token 被继续推高，这在 RLVR 里是常态。论文实验里这个协方差在训练中大多为正，和测得的熵变化吻合，所以熵几乎单调下降。自然策略梯度的版本（定理 2）把 π·A 换成 A。第 6.8 节的代码验证了引理 1 和定理 1。

**Clip-Cov 和 KL-Cov**。既然熵的下降集中由协方差大的 token 推动，就只管这些 token。对一个 batch 的 N 个 rollout token，先算每个 token 的中心化乘积（式 10）：

```text
Cov(y_i) = ( log π_θ(y_i) − mean_j log π_θ(y_j) ) · ( A(y_i) − mean_j A(y_j) )
```

- **Clip-Cov**（式 11、12）：从 Cov(y_i) 落在 [ω_low, ω_high] 的 token 里随机抽 ⌊r·N⌋ 个，这些 token 的梯度 detach 掉，不参与更新。论文取 r = 2×10⁻⁴，ω_low = 1，ω_high = 5，两个边界都远高于协方差的均值。
- **KL-Cov**（式 13、14）：按 Cov(y_i) 排序，取前 k·N 个 token，在它们上面加 KL 惩罚 β · D_KL(π_old ‖ π_θ)。论文 7B 模型取 k = 2×10⁻³，32B 取 2×10⁻⁴，β = 1。

两者都只动万分之几到千分之几的 token。论文 4.4 节报告：Clip-Cov 截断的 token 越多、KL-Cov 的 β 越大，熵保持得越高；KL-Cov 的熵曲线更平稳。

**高熵少数 token**。Wang 等在 Qwen3-8B 的推理 CoT 上统计了超过 10⁶ 个 token（3 节）：约 50.64% 的 token 熵低于 10⁻²，只有 20% 高于 0.672（80 分位）。熵最高的常见 token 是 “wait”“however”“thus”“since”“suppose” 这类逻辑连接词，它们决定推理往哪个方向走，论文称为分叉 token（forking tokens）；低熵 token 多是词尾、公式片段这类“接着写下去”的内容。另外两个观察：

- RLVR 训练后，熵最高的 20% 位置和基座模型的重合度仍在 86% 以上（4 节表 1）。RLVR 基本保留了基座的熵模式，变化主要发生在高熵 token 上。
- 只对每个 batch 里熵最高的 20% token 算策略梯度（式 6 在 DAPO loss 上乘指示函数 𝕀[H_t ≥ τ_ρ]），论文报告在 14B、32B 模型上优于全 token 更新，8B 上大致持平；只用熵最低的 80% token 训练则明显变差（5 节）。

**和 Clip-Higher、熵奖励的关系**。Wang 等 6 节的讨论：在 loss 里加熵奖励，会把占多数的低熵 token 的熵也一起抬高，这些位置本来就该确定；Clip-Higher 放宽的是比率上界，比率大的 token 往往熵也高，所以它更有针对性地抬高高熵 token 的熵。直接给所有有效位置加熵奖励、放宽正优势的裁剪范围与按熵筛选位置，作用范围不同。

**作为监控指标**。熵要在训练引擎里用完整的词表分布算，不能只用采到 token 的 log 概率（那是 −log π(o_t)，是熵的单样本估计，噪声大）。实现上 logits 是 (N, T, V)，要和交叉熵一样分块计算，避免物化整个张量。建议同时记录：平均熵、熵的高分位数、高熵 token 的比例，和零优势组比例放在一起看。熵在头几百步掉到接近 0，通常意味着探索没了；熵突然暴涨，通常伴随乱码和重复，见第 8 节第 2 条。

## 5 GSPO：把重要性比率放到序列级

出处：[Group Sequence Policy Optimization，arXiv 2507.18071](https://arxiv.org/abs/2507.18071)，2025-07，第 3、4、5 节。精读见 [GSPO](../../../papers/06-gspo.md)。

### 5.1 token 级比率的问题

重要性采样的恒等式为 `E_tar[f(z)] = E_beh[(π_tar(z)/π_beh(z)) · f(z)]`，其中目标分布的支持集必须包含在行为分布的支持集内。

固定一个前缀，即使只采一个动作，只要支持集覆盖，未裁剪的重要性加权在期望上仍可校正条件动作分布。实际困难是估计方差可能很大，逐位置比率又没有修正前缀出现的概率。GSPO 作者据此研究序列粒度的替代目标。

论文提炼出一条原则：优化目标的单位要和奖励的单位一致。奖励给的是整个序列，比率也应该按序列算。

### 5.2 序列级比率：定义和为什么开 1/|y| 次方

记号换成 GSPO 论文的：x 是问题，y_i 是回答，π_θ(y_i | x) = Π_t π_θ(y_{i,t} | x, y_{i,<t}) 是整个回答的似然。

```text
J_GSPO(θ) = E[ x ~ D, {y_i} ~ π_θold(·|x) ] (1/G) Σ_i min( s_i(θ) Â_i , clip(s_i(θ), 1−ε, 1+ε) Â_i )     （式 5）

s_i(θ) = ( π_θ(y_i|x) / π_θold(y_i|x) )^(1/|y_i|)
       = exp( (1/|y_i|) Σ_t log( π_θ(y_{i,t}|x, y_{i,<t}) / π_θold(y_{i,t}|x, y_{i,<t}) ) )               （式 7）
```

第二行说明 s_i 是各 token 比率的几何平均。Â_i 仍是除以 std 的组内优势（式 6）。

整句对数似然比是逐位置对数比之和。若每项存在同方向偏移，累积偏移随长度线性增加，整句比率便可能指数增大或减小。取平均可以去掉这部分长度依赖。即使有支持集覆盖，几何平均也不等于完整轨迹的重要性权重。

### 5.3 梯度上的差别

省略 clip，两者的梯度（式 10 和式 12）：

```text
∇J_GSPO = E[ (1/G) Σ_i  s_i(θ) · Â_i · (1/|y_i|) Σ_t ∇_θ log π_θ(y_{i,t} | x, y_{i,<t}) ]
∇J_GRPO = E[ (1/G) Σ_i  Â_i · (1/|y_i|) Σ_t  w_{i,t}(θ) · ∇_θ log π_θ(y_{i,t} | x, y_{i,<t}) ]
w_{i,t}(θ) = π_θ(y_{i,t}|…) / π_θold(y_{i,t}|…)
```

GSPO 的式子来自 ∇s_i = s_i · ∇log s_i = s_i · (1/|y_i|) Σ_t ∇log π_θ(y_{i,t}|…)，其中 π_θold 不含 θ。

区别在 token 梯度的加权：

- GRPO 里每个 token 乘自己的 w_{i,t}。论文指出这些权重在优势为正时落在 (0, 1+ε]，为负时落在 [1−ε, +∞)，彼此不相等，影响会随训练累积。
- GSPO 里同一回答所有 token 乘同一个 s_i。

GRPO 逐 token 裁剪。GSPO 在结果监督下让整条回答共用一个判定。正优势且 s_i > 1+ε_high，或负优势且 s_i < 1−ε_low 时，这条回答的策略项梯度为零。反方向越界仍有梯度。论文图 2 中，GSPO 被裁剪的 token 比例比 GRPO 高两个数量级，训练效率也更高。

注意 GSPO 的梯度里仍有 1/|y_i|，即回答内先对 token 求平均。它没有采用 DAPO 的 token 级聚合，也保留了 std 归一化。这几个改动方向互相正交。

### 5.4 clip 范围为什么小几个数量级

log s_i 是 |y_i| 个 token log 比率的平均。粗略估计：如果每个 token 的 log 比率在 0 附近有标准差 σ 的波动，且彼此近似独立，平均后的波动约为 σ/√|y_i|。回答有几千个 token 时，s_i 离 1 的距离比单个 token 比率小一到两个数量级。用 GRPO 的 ε = 0.2 去 clip 它，几乎永远不会触发。

论文实验里 GSPO 的左右 clip 范围是 3e-4 和 4e-4；作为对比，GRPO 调参后用 0.2 和 0.27。第 6.7 节的代码演示了这个量级差别。

### 5.5 为什么对 MoE 更稳

论文在 48 层的 MoE 模型上观察到：每次梯度更新后，同一个 rollout 样本在新策略下约有 10% 的激活专家和旧策略不同（5.3 节）。一个 token 换了专家，它的概率可能剧烈变化，token 级比率随之远离 1，被 clip 或者产生很大的梯度权重。

GRPO 的应对是 Routing Replay：缓存旧策略激活的专家，算比率时在新策略里重放同样的路由。论文说没有它 GRPO 在 MoE 上不能正常收敛，代价是额外的显存和通信，也限制了模型的实际容量。

假设其他位置的概率比都为 1，一处概率从 0.5 降到 0.05，400 个 token 的回答对应 `log s_i = log(0.1)/400 ≈ −0.00576`。虽然单个位置的影响缩小了，s_i ≈ 0.99426 仍低于论文的下界 0.9997。负优势时该样本会被裁剪，正优势时仍有梯度。

论文还提到一个工程上的好处（5.4 节）：训练引擎和推理引擎的数值精度不一致，通常要用训练引擎重算旧策略的似然。序列级似然对精度差异更宽容，GSPO 有可能直接用推理引擎返回的似然。

### 5.6 GSPO-token：需要 token 级优势时

多轮场景可能希望同一回答里不同 token 有不同优势。GSPO-token（式 13、14）把比率写成：

```text
s_{i,t}(θ) = sg[ s_i(θ) ] · π_θ(y_{i,t}|…) / sg[ π_θ(y_{i,t}|…) ]
```

sg 是 stop-gradient（PyTorch 的 detach）。第二个因子数值上恒为 1，所以 s_{i,t} 的值等于 s_i，梯度却流过每个 token 自己的 log 概率。所有 token 优势相同时，它和 GSPO 完全等价。多轮 Agent 训练里工具返回的 token 仍要 mask 掉，见 [工具返回的 loss mask](../agentic-rl/README.md#3-工具返回的-loss-mask)。

## 6 组内优势、裁剪与熵变化的数值实验

张量形状约定：N = B·G 是一个 batch 里的回答数（B 个问题，每题 G 个回答，同题的回答相邻存放），T 是补齐后的最大长度；logp 类张量是 (N, T)，每个 token 一个 log 概率；mask 是 (N, T)，模型生成的 token 为 1，prompt、padding、工具返回为 0。

这里用“对 log π 的解析梯度”代替自动求导：真实训练里 logp 由模型算出，梯度会继续反传到参数，但每个 token 的梯度系数就是 loss 对这个 token logp 的导数。验证系数就能验证 loss 写得对不对。

### 6.1 组内均值基线：期望有多偏

一个三选一的玩具问题，策略是 softmax(z)。穷举 G = 3 时所有 27 种分组，精确算出三种优势的期望梯度，和真梯度 ∇_z E[R] 比较。

```python
import itertools
import numpy as np

# 一个只有 3 个候选回答的“问题”：策略 π 是 softmax(z)，回答 a 的奖励是 R[a]
z = np.array([0.3, -0.2, 0.1])
R = np.array([1.0, 0.0, 0.4])
pi = np.exp(z) / np.exp(z).sum()

def score(a):
    """∇_z log π(a)，softmax 的对数导数：onehot(a) − π，形状 (3,)"""
    return np.eye(3)[a] - pi

true_grad = sum(pi[a] * R[a] * score(a) for a in range(3))   # ∇_z E[R]

G = 3
g_mean, g_loo, g_std = np.zeros(3), np.zeros(3), np.zeros(3)
for group in itertools.product(range(3), repeat=G):          # 穷举所有 3^G 种组，求精确期望
    p = np.prod(pi[list(group)])
    r = R[list(group)]
    for i, a in enumerate(group):
        loo = (r.sum() - r[i]) / (G - 1)                     # 留一均值：不含自己
        g_mean += p * (r[i] - r.mean()) * score(a) / G       # GRPO 的组内均值基线
        g_loo += p * (r[i] - loo) * score(a) / G             # RLOO 基线
        if r.max() != r.min():
            g_std += p * (r[i] - r.mean()) / r.std() * score(a) / G

# 留一基线：精确无偏
assert np.allclose(g_loo, true_grad)
# 组内均值基线：期望是真梯度乘常数 (G−1)/G，方向不变
assert np.allclose(g_mean, (G - 1) / G * true_grad)
# 再除以 std：各分量的缩放不再相同，不是常数倍，方向变了
scale = g_std / true_grad
assert np.allclose(scale, [1.792672, 1.795814, 1.784026], atol=1e-6)
assert not np.allclose(g_std, scale[0] * true_grad)
print("std 版本各分量相对真梯度的倍数：", scale.round(3))
```

结果：留一基线精确无偏；组内均值基线差一个常数 (G−1)/G；再除以 std 后，三个分量的倍数分别约 1.793、1.796、1.784，虽然很接近，梯度方向仍发生了变化。

这里用最大值和最小值判断奖励是否相同。三个相同的浮点数 `0.4` 求均值时可能产生舍入误差，算出的标准差约为 `5.55e−17`。若只检查 `std > 0` 就做除法，本应为零的优势可能变成 −1。还应为近似相同的奖励单独约定稳定项。

### 6.2 GRPO 的优势和 loss

完整的 GRPO loss：组内优势、token 比率、clip、k3 KL、response mask，以及三种聚合方式。手造一个 B = 2、G = 4 的 batch，其中一组全对。

```python
import numpy as np

def group_advantages(rewards, G, scale_std=True, eps=1e-6):
    """rewards: (N,)，N = B*G，同一问题的 G 个回答相邻存放。返回 (N,)。"""
    r = rewards.reshape(-1, G)                          # (B, G)
    adv = r - r.mean(axis=1, keepdims=True)
    if scale_std:
        adv = adv / (r.std(axis=1, keepdims=True) + eps)  # 总体标准差，除以 G
    return adv.reshape(-1)

def token_weights(mask, agg, max_tokens=None):
    """每个 token 在总 loss 里的权重，形状 (N, T)。"""
    if mask.ndim != 2 or not mask.shape[0] or np.any(mask.sum(axis=1) <= 0):
        raise ValueError("此示例要求每条回答至少有一个有效动作")
    if agg == "drgrpo" and (max_tokens is None or max_tokens <= 0):
        raise ValueError("固定分母 max_tokens 必须为正")
    N = mask.shape[0]
    if agg == "grpo":      # (1/N) Σ_i (1/|o_i|) Σ_t
        return mask / (N * mask.sum(axis=1, keepdims=True))
    if agg == "dapo":      # Σ_i Σ_t / Σ_i |o_i|
        return mask / mask.sum()
    if agg == "drgrpo":    # (1/N) Σ_i Σ_t / MAX_TOKENS
        return mask / (N * max_tokens)
    raise ValueError(agg)

def grpo_loss(logp, logp_old, logp_ref, adv, mask, eps_low=0.2, eps_high=0.2,
              beta=0.04, agg="grpo", max_tokens=None):
    """logp, logp_old, logp_ref, mask: (N, T)；adv: (N,)。
    返回 (要最小化的 loss, d loss / d logp，形状 (N, T))。"""
    # padding 位置的 log 概率可能是垃圾值甚至 −inf，先置 0，否则 inf × 0 = NaN
    logp, logp_old, logp_ref = (np.where(mask > 0, x, 0.0) for x in (logp, logp_old, logp_ref))
    A = adv[:, None]                                    # (N, 1)，广播到每个 token
    ratio = np.exp(logp - logp_old)                     # ρ_{i,t}，(N, T)
    clipped = np.clip(ratio, 1 - eps_low, 1 + eps_high)
    surr = np.minimum(ratio * A, clipped * A)           # PPO clip 目标，(N, T)
    d_surr = np.where(ratio * A <= clipped * A, ratio * A, 0.0)  # 取到截断项时梯度为 0
    log_x = logp_ref - logp                             # log(π_ref / π_θ)
    kl = np.exp(log_x) - log_x - 1                      # k3 估计，(N, T)
    d_kl = 1 - np.exp(log_x)
    per_tok = -(surr - beta * kl)                       # 目标取负号变成 loss
    d_per_tok = -(d_surr - beta * d_kl)
    w = token_weights(mask, agg, max_tokens)
    return (w * per_tok).sum(), w * d_per_tok

# 过滤后某条回答没有有效动作时，先退回采样环节处理，避免静默除零。
for invalid, mode, limit in [(np.zeros((1, 2)), "grpo", None),
                             (np.zeros((1, 2)), "dapo", None),
                             (np.ones((1, 2)), "drgrpo", 0)]:
    try:
        token_weights(invalid, mode, limit)
    except ValueError:
        continue
    raise AssertionError("未拒绝无效的聚合输入")

# 手造 batch：B=2 个问题，每题 G=4 个回答，补齐长度 T=6
rng = np.random.default_rng(0)
G, T = 4, 6
rewards = np.array([1., 0., 0., 1.,     # 问题 1：两对两错
                    1., 1., 1., 1.])    # 问题 2：全对，std = 0
lengths = np.array([3, 6, 4, 5, 2, 6, 3, 4])
mask = (np.arange(T)[None, :] < lengths[:, None]).astype(float)   # (8, 6)
logp_old = np.log(rng.uniform(0.05, 0.9, size=(8, T)))
logp_ref = logp_old + rng.normal(0, 0.1, size=(8, T))
logp = logp_old + rng.normal(0, 0.3, size=(8, T))   # 模拟更新过几步后的新策略

adv = group_advantages(rewards, G)
assert np.all(np.isfinite(adv))                     # std = 0 的组没有 NaN
assert np.allclose(adv[4:], 0)                      # 全对的组优势全为 0
assert np.allclose(adv[:4], [1, -1, -1, 1])         # 两对两错：mean 0.5，std 0.5

loss, grad = grpo_loss(logp, logp_old, logp_ref, adv, mask)

# 1) 解析梯度和数值梯度一致（只在有效 token 上检查）
h = 1e-6
for i, t in [(0, 0), (1, 5), (2, 3), (3, 4), (5, 1)]:
    lp_p, lp_m = logp.copy(), logp.copy()
    lp_p[i, t] += h
    lp_m[i, t] -= h
    num = (grpo_loss(lp_p, logp_old, logp_ref, adv, mask)[0]
           - grpo_loss(lp_m, logp_old, logp_ref, adv, mask)[0]) / (2 * h)
    assert abs(num - grad[i, t]) < 1e-6, (i, t, num, grad[i, t])

# 2) padding 位置的 logp 怎么变都不影响 loss，梯度为 0
lp_pad = logp.copy()
lp_pad[mask == 0] += 5.0
assert np.isclose(grpo_loss(lp_pad, logp_old, logp_ref, adv, mask)[0], loss)
assert np.all(grad[mask == 0] == 0)

lp_old_bad = logp_old.copy()
lp_old_bad[mask == 0] = -np.inf                     # 例如推理引擎对 padding 返回 log 0
assert np.isfinite(grpo_loss(logp, lp_old_bad, logp_ref, adv, mask)[0])

# 3) 第一次更新前 π_θ = π_θold = π_ref：比率为 1，KL 为 0，
#    每个 token 的梯度系数就是 −(token 权重 × 优势)
loss0, grad0 = grpo_loss(logp_old, logp_old, logp_old, adv, mask)
w = token_weights(mask, "grpo")
assert np.allclose(grad0, -w * adv[:, None])
assert np.isclose(loss0, -(w * adv[:, None]).sum())
# GRPO 聚合下每条回答总权重都是 1/N，组内优势之和为 0，所以第一步的 loss 恰好是 0。
# loss 曲线贴着 0 是正常的，它不反映训练进展
assert abs(loss0) < 1e-12

# 4) 正优势且比率超过 1+ε 的 token 被 clip，梯度为 0
lp_big = logp_old.copy()
lp_big[0, 0] += np.log(1.5)                         # 回答 0 优势为 +1，ρ = 1.5 > 1.2
_, g = grpo_loss(lp_big, logp_old, logp_old, adv, mask, beta=0.0)
assert g[0, 0] == 0 and g[0, 1] != 0
print("loss =", round(loss, 4))
```

几个检查点：解析梯度和数值梯度一致；padding 位置怎么变都不影响 loss；第一次更新前 loss 恰为 0，梯度系数是 −权重 × 优势；比率超出上界的正优势 token 梯度为 0。

### 6.3 三种聚合方式：token 权重是否依赖长度

第一段在玩具问题上精确算出 1/|o| 带来的期望梯度。四种完整回答：对-短、对-长、错-短、错-长。

```python
import numpy as np

# 一个问题只有 4 种完整回答：(是否正确, token 数)
R = np.array([1., 1., 0., 0.])
L = np.array([100., 400., 100., 400.])        # 对-短、对-长、错-短、错-长
z = np.zeros(4)                               # 策略 logits，初始均匀
pi = np.exp(z) / np.exp(z).sum()
b = pi @ R                                    # 基线取期望奖励 0.5，看作常数

# 估计量 (R−b)·f(o)·∇log π(o) 的精确期望。softmax 下 ∇_z log π(o) = onehot(o) − π
def expected_grad(weight):
    return sum(pi[o] * (R[o] - b) * weight[o] * (np.eye(4)[o] - pi) for o in range(4))

g_grpo = expected_grad(1 / L)                 # GRPO：每条回答除以自身长度
g_const = expected_grad(np.full(4, 1 / 400))  # Dr. GRPO：除以常数

# 它等于 ∇_z E[(R−b)/|o|]，此处固定 b 且不做组内标准化，只考察长度加权
f = (R - b) / L
assert np.allclose(g_grpo, pi * (f - pi @ f))

# 正确回答之间：短的被推得更高
assert g_grpo[0] > g_grpo[1]
# 错误回答之间：长的被压得更少，它在错误回答里所占的比例会上升
assert g_grpo[3] > g_grpo[2]
# 常数分母：同为正确或同为错误的回答，梯度相同，不看长度
assert np.isclose(g_const[0], g_const[1]) and np.isclose(g_const[2], g_const[3])
print("GRPO:", g_grpo.round(5), " 常数分母:", g_const.round(5))
```

第二段构造一长一短两条回答，比较三种聚合下每个 token 的权重，并演示 DAPO 分母跨 batch 变化、梯度累积时的写法。

```python
import numpy as np

def token_weights(mask, agg, max_tokens=None):
    """mask: (N, T)。返回每个 token 在总 loss 里的权重，(N, T)。"""
    if mask.ndim != 2 or not mask.shape[0] or np.any(mask.sum(axis=1) <= 0):
        raise ValueError("此示例要求每条回答至少有一个有效动作")
    if agg == "drgrpo" and (max_tokens is None or max_tokens <= 0):
        raise ValueError("固定分母 max_tokens 必须为正")
    N = mask.shape[0]
    if agg == "grpo":
        return mask / (N * mask.sum(axis=1, keepdims=True))
    if agg == "dapo":
        return mask / mask.sum()
    if agg == "drgrpo":
        return mask / (N * max_tokens)
    raise ValueError(agg)

T = 12
lengths = np.array([3, 12])                       # 一短一长两条回答
mask = (np.arange(T)[None, :] < lengths[:, None]).astype(float)

w = {a: token_weights(mask, a, max_tokens=16) for a in ("grpo", "dapo", "drgrpo")}
tok = lambda a, i: w[a][i, 0]                     # 第 i 条回答里任意一个有效 token 的权重

# GRPO 原版：token 权重 = 1/(N·|o_i|)，短回答的 token 是长回答的 12/3 = 4 倍
assert np.isclose(tok("grpo", 0) / tok("grpo", 1), 12 / 3)
# 但每条回答的总权重相同（都是 1/N），和长度无关
assert np.allclose(w["grpo"].sum(axis=1), 1 / 2)
# DAPO 和 Dr. GRPO：同一 batch 内每个 token 权重相同，不看它在哪条回答里
for a in ("dapo", "drgrpo"):
    assert np.isclose(tok(a, 0), tok(a, 1))
# 回答的总权重正比于长度
assert np.isclose(w["dapo"][1].sum() / w["dapo"][0].sum(), 12 / 3)

# 跨 batch：另一个 batch 里回答整体更长
mask2 = (np.arange(T)[None, :] < np.array([12, 12])[:, None]).astype(float)
w2_dapo = token_weights(mask2, "dapo")
w2_dr = token_weights(mask2, "drgrpo", max_tokens=16)
# DAPO 的分母 Σ|o_i| 随 batch 变：同样一个 token，在长 batch 里权重更小
assert w2_dapo[0, 0] < tok("dapo", 0)
# Dr. GRPO 的分母是常数：同样一个 token，在哪个 batch 里权重都一样
assert np.isclose(w2_dr[0, 0], tok("drgrpo", 0))

# 梯度累积的坑：把 batch 切成两个 micro-batch，各自做 token 平均再求平均，
# 结果等于“按 micro-batch 做 GRPO 式平均”，不是整批 token 平均
per_tok = np.random.default_rng(0).normal(size=(2, T)) * mask
global_mean = per_tok.sum() / mask.sum()
micro = np.mean([per_tok[k].sum() / mask[k].sum() for k in range(2)])
assert not np.isclose(global_mean, micro)
# 正确做法：每个 micro-batch 除以“全局” token 数，再相加
fixed = sum(per_tok[k].sum() / mask.sum() for k in range(2))
assert np.isclose(global_mean, fixed)
print({a: (round(tok(a, 0), 4), round(tok(a, 1), 4)) for a in w})
```

### 6.4 难度偏差：除以 std 放大了哪类题

```python
import numpy as np

def adv(r, scale_std, eps=1e-6):
    a = r - r.mean()
    return a / (r.std() + eps) if scale_std else a

G = 16
easy = np.array([1.] * 15 + [0.])        # 几乎全对：通过率 p = 15/16
half = np.array([1.] * 8 + [0.] * 8)     # 一半对：p = 1/2

# 用“组内优势绝对值之和”衡量一道题在更新里的总分量
mass = lambda r, s: np.abs(adv(r, s)).sum()

ratio_raw = mass(easy, False) / mass(half, False)   # 不除 std（Dr. GRPO）
ratio_std = mass(easy, True) / mass(half, True)     # 除以 std（GRPO）
assert ratio_std > ratio_raw                        # 除以 std 后，几乎全对的题相对权重变大
assert np.isclose(ratio_std / ratio_raw, half.std() / easy.std(), rtol=1e-4)  # 放大倍数 = std 之比

# 0/1 奖励、通过率 p 时的闭式：不除 std，总分量 = 2G·p(1−p)；除以 std，= 2G·sqrt(p(1−p))
for r in (easy, half):
    p = r.mean()
    assert np.isclose(mass(r, False), 2 * G * p * (1 - p))
    assert np.isclose(mass(r, True), 2 * G * np.sqrt(p * (1 - p)), rtol=1e-4)

# 那一条唯一的错误回答：除以 std 后优势从 −0.94 变成 −3.87
assert np.isclose(adv(easy, False)[-1], -15 / 16)
assert np.isclose(adv(easy, True)[-1], -np.sqrt(15), rtol=1e-4)

# 两组大小相同，改用样本标准差后单条优势变小，组间比值不变。
easy_sample = (easy[-1] - easy.mean()) / easy.std(ddof=1)
half_sample = -half.mean() / half.std(ddof=1)
assert np.isclose(easy_sample, -3.75)
assert np.isclose(easy_sample / half_sample, np.sqrt(15))
# 零优势组的比例：通过率 p 的题，G 个回答全对或全错的概率是 p^G + (1−p)^G
zero_frac = lambda p, G: p ** G + (1 - p) ** G
assert np.isclose(zero_frac(0.9, 8), 0.9 ** 8 + 0.1 ** 8)
assert zero_frac(0.9, 8) > 0.4 and zero_frac(0.9, 16) < 0.2   # G 越大，零优势组越少
# 除以 std 让优势对奖励尺度不敏感：0.001 的差异和 1 的差异得到同样的优势
tiny = np.array([1., 1., 1., 0.999])
assert np.allclose(adv(tiny, True), adv(np.array([1., 1., 1., 0.]), True), atol=1e-2)
assert np.abs(adv(tiny, False)).max() < 1e-3
print("easy/half 相对权重：不除 std %.3f，除 std %.3f" % (ratio_raw, ratio_std))
```

### 6.5 DAPO 的软超长惩罚

```python
import numpy as np

def soft_overlong(length, L_max, L_cache):
    """DAPO 式 13：长度惩罚，加到正确性奖励上。"""
    if length <= L_max - L_cache:
        return 0.0
    if length <= L_max:
        return ((L_max - L_cache) - length) / L_cache
    return -1.0

L_max, L_cache = 20480, 4096          # DAPO 4.1 节：生成上限 20,480，缓冲区 4,096
assert soft_overlong(16384, L_max, L_cache) == 0.0     # 期望最大长度以内不罚
assert soft_overlong(16384 + 2048, L_max, L_cache) == -0.5
assert soft_overlong(L_max, L_max, L_cache) == -1.0
assert soft_overlong(L_max + 1, L_max, L_cache) == -1.0
xs = np.arange(16000, 20600, 37)
ys = np.array([soft_overlong(x, L_max, L_cache) for x in xs])
assert np.all(np.diff(ys) <= 0)                        # 越长罚得越多，单调不增
```

### 6.6 k3 估计量：无偏、非负，梯度对应反向 KL

在一个 50 个 token 的词表上，用 20 万次采样估计 KL(π_θ ‖ π_ref)，并检查 k3 的期望梯度。

```python
import numpy as np

rng = np.random.default_rng(0)
V = 50                                                  # 词表大小
logits_theta = rng.normal(size=V)
logits_ref = logits_theta + rng.normal(0, 0.5, size=V)  # 参考模型和当前策略有一定差距
p_theta = np.exp(logits_theta) / np.exp(logits_theta).sum()
p_ref = np.exp(logits_ref) / np.exp(logits_ref).sum()

true_kl = np.sum(p_theta * np.log(p_theta / p_ref))     # KL(π_θ ‖ π_ref)，精确值

x = rng.choice(V, size=200_000, p=p_theta)              # 从 π_θ 采样 token
r = p_ref[x] / p_theta[x]                               # r = π_ref / π_θ
k1 = -np.log(r)
k2 = 0.5 * np.log(r) ** 2
k3 = r - 1 - np.log(r)

assert np.all(k3 >= 0)                                  # 每个样本都非负
assert np.any(k1 < 0)                                   # k1 单个样本可以为负
assert abs(k3.mean() - true_kl) < 0.01 * true_kl + 1e-3 # 期望 ≈ 真实 KL
assert abs(k1.mean() - true_kl) < 0.02 * true_kl + 1e-3
assert k3.std() < k1.std()                              # 这个例子里 k3 方差更小

# 无偏的关键一步：E_{π_θ}[r] = Σ π_θ · π_ref/π_θ = Σ π_ref = 1，所以 E[r − 1] = 0
assert np.isclose(np.sum(p_theta * (p_ref / p_theta)), 1.0)

# k3 对 log π_θ 的导数是 1 − π_ref/π_θ。目标里是 −β·k3，
# 所以梯度系数是 β(π_ref/π_θ − 1)，和 DeepSeekMath 附录式 21 的 KL 部分一致
lp, lr, h = np.log(0.3), np.log(0.2), 1e-6
k3_of = lambda lp: np.exp(lr - lp) - (lr - lp) - 1
num = (k3_of(lp + h) - k3_of(lp - h)) / (2 * h)
assert np.isclose(num, 1 - np.exp(lr - lp))
# 作为 loss 求导时：把采样到的 token 当成固定数据，对 π_θ 的 logits z 求 ∇k3，
# 期望等于“反向” KL(π_ref ‖ π_θ) 的梯度 p_θ − p_ref，而不是 KL(π_θ ‖ π_ref) 的梯度
onehot_minus_p = np.eye(V) - p_theta                    # 第 x 行是 ∇_z log π_θ(x)，(V, V)
exp_grad_k3 = (p_theta * (1 - p_ref / p_theta)) @ onehot_minus_p
assert np.allclose(exp_grad_k3, p_theta - p_ref)
def fwd_kl(z):
    p = np.exp(z) / np.exp(z).sum()
    return np.sum(p * np.log(p / p_ref))
num_fwd = np.array([(fwd_kl(logits_theta + h * e) - fwd_kl(logits_theta - h * e)) / (2 * h)
                    for e in np.eye(V)])
assert not np.allclose(num_fwd, exp_grad_k3, atol=1e-3)
def rev_kl(z):
    p = np.exp(z) / np.exp(z).sum()
    return np.sum(p_ref * np.log(p_ref / p))
num_rev = np.array([(rev_kl(logits_theta + h * e) - rev_kl(logits_theta - h * e)) / (2 * h)
                    for e in np.eye(V)])
assert np.allclose(num_rev, exp_grad_k3, atol=1e-6)
print("真实 KL %.4f，k1 %.4f±%.3f，k2 %.4f，k3 %.4f±%.3f"
      % (true_kl, k1.mean(), k1.std(), k2.mean(), k3.mean(), k3.std()))
```

这个例子里真实 KL 约 0.146。k1 和 k3 的样本均值都约 0.145；k1 的样本标准差约 0.54，k3 约 0.14；k2 的均值约 0.156，有偏。

### 6.7 GSPO 的序列级比率

一条 400 个 token 的回答，每个 token 的 log 比率有标准差 0.02 的噪声；然后让其中一个 token 的概率从 0.5 掉到 0.05，模拟 MoE 换了专家。

```python
import numpy as np

rng = np.random.default_rng(1)
L = 400                                                  # 回答长度
logp_old = np.log(rng.uniform(0.2, 0.95, size=L))        # 旧策略下每个 token 的 log 概率
logp_new = logp_old + rng.normal(0, 0.02, size=L)        # 更新一步后，每个 token 小幅变化

def seq_ratio(logp_new, logp_old):
    """GSPO 的 s_i = exp(mean_t(log π_θ − log π_θold))，标量。"""
    return np.exp(np.mean(logp_new - logp_old))

tok_ratio = np.exp(logp_new - logp_old)                  # GRPO 的 ρ_{i,t}，(L,)
s = seq_ratio(logp_new, logp_old)

# 1) 序列级比率 = token 比率的几何平均 = 整句似然比开 1/|y| 次方
assert np.isclose(s, np.prod(tok_ratio) ** (1 / L))
assert np.isclose(s, np.exp(np.log(tok_ratio).mean()))

# 2) 不开方的整句似然比随长度指数放大：同样的 token 噪声，整句比率可以远离 1
full = np.exp(np.sum(logp_new - logp_old))
assert abs(np.log(full)) > 10 * abs(np.log(s))

# 3) 一个 token 的概率剧变（例如 MoE 换了专家）：旧概率 0.5，新概率 0.05
spike_new = logp_new.copy()
spike_old = logp_old.copy()
spike_old[100], spike_new[100] = np.log(0.5), np.log(0.05)
tok_spike = np.exp(spike_new - spike_old)
s_spike = seq_ratio(spike_new, spike_old)
assert tok_spike[100] < 0.11                             # token 级比率掉到 0.1，远超 clip 范围 [0.8, 1.2]
assert abs(s_spike - s) < 0.01                           # 序列级比率只变化约 log(10)/400 ≈ 0.006

# 4) 序列比率离 1 的典型距离：远小于 token 比率，所以 clip 范围要小几个数量级
dev_tok = np.median(np.abs(tok_ratio - 1))
dev_seq = abs(s - 1)
assert dev_seq < dev_tok / 10
# 用 GRPO 的 ε=0.2 去 clip 序列比率，几乎永远不会触发
assert 0.8 < s_spike < 1.2

# 5) 梯度权重：GSPO 里同一回答每个 token 的权重都是 s_i；GRPO 里是各自的 ρ_{i,t}
w_gspo = np.full(L, s_spike)
w_grpo = tok_spike
assert np.ptp(w_gspo) == 0 and np.ptp(w_grpo) > 0.8
print("token 比率中位偏离 %.4f，序列比率偏离 %.5f，突变后 token %.3f / 序列 %.5f"
      % (dev_tok, dev_seq, tok_spike[100], s_spike))
```

这个例子里 token 比率离 1 的中位距离约 0.015，序列比率离 1 约 0.001，差一个数量级多。若各位置偏移同向且高度相关，增加长度未必缩小差距。调参时应按目标模型的实际比率分布统计越界和裁剪情况。

### 6.8 熵的变化：协方差公式和 Clip-Cov 的选择

第一段在一个 6 选 1 的 softmax 上验证 4.5 节的引理 1 和定理 1：一步小的策略梯度更新后，熵的实际变化和 −η·Cov(log π, π·A) 一致；高概率动作拿正优势时熵下降。第二段在一批模拟 token 上做 Clip-Cov 的选择。

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def entropy(p):
    return -np.sum(p * np.log(p))

def cov_pi(x, y, p):
    """Cov_{a~p}(x_a, y_a)"""
    return np.sum(p * x * y) - np.sum(p * x) * np.sum(p * y)

z = np.array([2.0, 1.0, 0.5, 0.0, -0.5, -1.0])     # 一个状态上的 logits，6 个动作
pi = softmax(z)
eta = 1e-3

# 1) 引理 1：任意小的 logits 变化 dz，ΔH ≈ −Cov(log π, dz)
dz = np.random.default_rng(0).normal(size=6) * eta
dH = entropy(softmax(z + dz)) - entropy(pi)
assert np.isclose(dH, -cov_pi(np.log(pi), dz, pi), rtol=1e-2)
# 导数的闭式：∂H/∂z_a = −π_a (log π_a − E[log π])
grad_H = -pi * (np.log(pi) - pi @ np.log(pi))
h = 1e-6
num = np.array([(entropy(softmax(z + h * e)) - entropy(softmax(z - h * e))) / (2 * h) for e in np.eye(6)])
assert np.allclose(num, grad_H, atol=1e-8)

# 2) 定理 1：普通策略梯度 Δz_a = η π_a A_a（期望梯度 ∂E[r]/∂z_a = π_a (r_a − E[r])）
def pg_entropy_change(r):
    A = r - pi @ r
    dz = eta * pi * A
    actual = entropy(softmax(z + dz)) - entropy(pi)
    predicted = -eta * cov_pi(np.log(pi), pi * A, pi)
    return actual, predicted

# 最可能的动作是对的（“自信且答对”，RLVR 的常态）：协方差为正，熵下降
act, pred = pg_entropy_change(np.array([1., 0., 0., 0., 0., 0.]))
assert act < 0 and np.isclose(act, pred, rtol=2e-2)
# 最不可能的动作是对的：协方差为负，熵上升
act2, pred2 = pg_entropy_change(np.array([0., 0., 0., 0., 0., 1.]))
assert act2 > 0 and np.isclose(act2, pred2, rtol=2e-2)

# 3) 连续训练 300 步：奖励给最可能的动作，熵单调下降
zz = z.copy()
r = np.array([1., 0., 0., 0., 0., 0.])
hs = []
for _ in range(300):
    p = softmax(zz)
    zz = zz + 0.5 * p * (r - p @ r)
    hs.append(entropy(softmax(zz)))
assert np.all(np.diff(hs) < 0) and hs[-1] < 0.5 * entropy(pi)
print("ΔH 实际 %.3e，预测 %.3e；300 步后熵 %.3f → %.3f" % (act, pred, entropy(pi), hs[-1]))
```

```python
import numpy as np

rng = np.random.default_rng(0)
N = 20000                                        # 一个 batch 的有效 token 数
logp = np.log(rng.uniform(0.01, 1.0, size=N))     # 每个 token 的 log π_θ
A = rng.choice([-1.0, 1.0], size=N) * rng.uniform(0.5, 1.5, size=N)   # 每个 token 的优势

# Cui 等式 10：中心化乘积
cov = (logp - logp.mean()) * (A - A.mean())

# Clip-Cov（式 11、12）：从 cov 落在 [ω_low, ω_high] 的 token 里随机抽 ⌊r·N⌋ 个，梯度 detach
r_frac, w_low, w_high = 2e-4 * 10, 1.0, 5.0      # 这里 r 放大 10 倍，让小 batch 也能选出几个
cand = np.where((cov >= w_low) & (cov <= w_high))[0]
n_clip = int(r_frac * N)
picked = rng.choice(cand, size=min(n_clip, len(cand)), replace=False)
grad_mask = np.ones(N)
grad_mask[picked] = 0.0                          # 这些 token 的 loss 项不回传梯度
assert grad_mask.sum() == N - len(picked) and len(picked) == n_clip

# 选中的 token：cov > 0，log 概率和优势同在均值的同一侧，
# 即“相对高概率且正优势”或“相对低概率且负优势”，正是推动熵下降的那类
same_side = np.sign(logp[picked] - logp.mean()) == np.sign(A[picked] - A.mean())
assert np.all(same_side)

# KL-Cov（式 13、14）：按 cov 取前 k·N 个 token 加 KL 惩罚，k ≪ 1
k = 2e-3
top = np.argsort(-cov)[: int(k * N)]
assert len(top) == 40 and cov[top].min() >= np.quantile(cov, 1 - k)
# 被处理的 token 只占千分之几：其他 token 的更新完全不受影响
assert len(picked) / N < 1e-2 and len(top) / N < 1e-2
print("候选 %d 个，Clip-Cov 选 %d 个，KL-Cov 选 %d 个" % (len(cand), len(picked), len(top)))
```

## 7 四个回答的组内优势与长度权重

设 G = 4，奖励 r = [1, 1, 1, 0]（三对一错），四个回答长度 |o| = [100, 200, 300, 400]，错误回答最长。Dr. GRPO 的常数取 MAX_TOKENS = 2000。取 μ = 1、β = 0，所以 ρ = 1，clip 不起作用。

**第一步：优势**。

- mean(r) = 0.75。
- 总体标准差 std(r) = √((3 × 0.25² + 0.75²) / 4) = √0.1875 ≈ 0.4330。
- 除以 std 的优势（GRPO、DAPO）：正确回答 0.25 / 0.4330 = 1/√3 ≈ 0.5774；错误回答 −0.75 / 0.4330 = −√3 ≈ −1.7321。
- 不除 std 的优势（Dr. GRPO）：正确 0.25，错误 −0.75。

**第二步：每个 token 的梯度系数**（目标对这个 token 的 log π 求导，单位 10⁻³）。

| 回答 | 长度 | GRPO：Â/(G·\|o\|) | DAPO：Â/Σ\|o\| | Dr. GRPO：Ã/(G·MAX_TOKENS) |
|---|---|---|---|---|
| 1 对 | 100 | 0.5774/400 = 1.4434 | 0.5774/1000 = 0.5774 | 0.25/8000 = 0.0313 |
| 2 对 | 200 | 0.5774/800 = 0.7217 | 0.5774 | 0.0313 |
| 3 对 | 300 | 0.5774/1200 = 0.4811 | 0.5774 | 0.0313 |
| 4 错 | 400 | −1.7321/1600 = −1.0825 | −1.7321/1000 = −1.7321 | −0.75/8000 = −0.0938 |

**第三步：读表**。

- GRPO 里三条正确回答的 token 系数差了 3 倍，只因为长度不同。
- 错误回答每个 token 的惩罚和最短正确回答每个 token 的奖励之比：GRPO 是 1.0825 / 1.4434 = 0.75；DAPO 和 Dr. GRPO 都是 3，只由优势之比决定。长度把错误回答的惩罚压低了 4 倍。
- 如果错误回答再写长一倍（400 → 800）：GRPO 里它每个 token 的惩罚减半，变成 −0.5413；DAPO 的分母变成 1400，连正确回答的 token 系数也降到 0.4124；Dr. GRPO 里所有系数都不变。

下面的代码把这张表算了一遍。

```python
import numpy as np

r = np.array([1., 1., 1., 0.])              # G = 4：三对一错
L = np.array([100, 200, 300, 400])          # 各回答 token 数，错误回答最长
G, L_MAX = 4, 2000

mean, std = r.mean(), r.std()               # 0.75，sqrt(0.1875) ≈ 0.4330（总体标准差）
A_std = (r - mean) / std                    # GRPO / DAPO 的优势
A_raw = r - mean                            # Dr. GRPO 的优势
assert np.allclose(A_std, [1/np.sqrt(3)] * 3 + [-np.sqrt(3)])
assert np.allclose(A_raw, [0.25] * 3 + [-0.75])

# μ = 1、β = 0 时每个 token 的 ∇log π 系数（目标对 log π 的导数）
w_grpo = A_std / (G * L)
w_dapo = A_std / L.sum()
w_dr = A_raw / (G * L_MAX)
assert np.allclose(w_grpo, [1.4434e-3, 7.217e-4, 4.811e-4, -1.0825e-3], rtol=1e-3)
assert np.allclose(w_dapo, [5.774e-4] * 3 + [-1.7321e-3], rtol=1e-3)
assert np.allclose(w_dr, [3.125e-5] * 3 + [-9.375e-5])

# 错误回答每个 token 的惩罚 / 最短正确回答每个 token 的奖励
assert np.isclose(w_grpo[3] / w_grpo[0], -0.75)      # GRPO：长度把惩罚压到 0.75 倍
assert np.isclose(w_dapo[3] / w_dapo[0], -3.0)       # 只剩优势之比
assert np.isclose(w_dr[3] / w_dr[0], -3.0)

# 错误回答再写长一倍（400 → 800），其他不变
L2 = np.array([100, 200, 300, 800])
assert np.isclose((A_std / (G * L2))[3], w_grpo[3] / 2)     # GRPO：它的每个 token 罚得更轻
assert np.isclose((A_std / L2.sum())[0], A_std[0] / 1400)   # DAPO：连正确回答的权重也变小
assert np.isclose((A_raw / (G * L_MAX))[3], w_dr[3])        # Dr. GRPO：不变
print(np.round(w_grpo * 1e3, 4), np.round(w_dapo * 1e3, 4), np.round(w_dr * 1e3, 4))
```

## 8 从训练指标识别长度偏差和更新失效

按版本和任务种类记录训练奖励、验证集准确率、正确和错误回答分开的平均长度、截断率、策略熵、零优势组比例、clip 比例（上界和下界分开）、log 比率的分位数、KL。

**1. 回答长度持续上涨，奖励却不涨了**

- 现象：训练奖励进入平台期后，平均长度仍在稳定上涨；分开看，主要是错误回答在变长。
- 原因：3.1 节的长度偏差。答错时写长，每个 token 罚得更轻。
- 排查：把长度曲线按正确和错误拆开；找到 loss 聚合代码，看是不是 `masked_mean(..., dim=-1).mean()` 这种按每条回答求平均的写法；同时看截断率，长度涨到上限附近时截断样本会干扰判断（见第 4 条）。
- 处理：换成 DAPO 的 token 级聚合或 Dr. GRPO 的常数分母。长度增长本身不一定是坏事，要对照验证集准确率判断（DAPO 4.3 节也提醒长度和准确率要一起看）。

**2. 熵快速下降，同组回答几乎一样**

- 现象：策略熵在训练早期就快速下降；同一题的 G 个回答越来越像；零优势组比例随之上升。
- 原因可能是低概率动作拿到正优势时较快达到裁剪转折点。若所有动作均集中在少数路径，还应检查采样温度和提示重复率。
- 排查：分别统计被上界和被下界截断的 token 比例，以及被上界截断的 token 的平均概率。DAPO 观察到后者低于 0.2。
- 处理：Clip-Higher，只调大 ε_high（DAPO 用 0.28）；或者用 4.5 节的 Clip-Cov、KL-Cov，只限制少数协方差大的 token。不建议直接加熵奖励，它会把本该确定的低熵 token 的熵也抬高（4.5 节）。反方向也要防：熵暴涨通常伴随乱码和重复，这时检查 ε_high 是否过大、学习率是否过高，以及训推概率是否对得上（第 6 条）。

**3. 零优势组比例越来越高，有效 batch 变小**

- 现象：一个 batch 里组内 std 为 0 的题占比持续上升，训练奖励上升变慢，梯度范数变小。
- 原因：模型做对的题越来越多，通过率接近 1 的题全对概率 p^G 很大（4.2 节）。token 级聚合下，这些组的 token 还占着分母，稀释了其他组的梯度。
- 排查：直接记录零优势组比例和“有梯度的 token 数”。
- 处理：Dynamic Sampling 过滤全对和全错的题；或者按通过率筛题、做课程；增大 G 也能降低零优势组比例，代价是 rollout 成本。过滤后也要把这些组从 token 计数的分母里去掉。

**4. 截断样本带来奖励噪声**

- 现象：截断率上升后训练变得不稳，奖励曲线抖动；或者模型开始故意写短，牺牲正确率。
- 原因：截断回答没有最终答案，被判错，但推理可能是对的。
- 排查：统计截断率，以及截断样本里推理过程看起来正确的比例（抽样人工看即可）。
- 处理：先做 Overlong Filtering，把截断样本的 loss mask 掉；再加 4.4 节的软超长惩罚。在 Agent 场景里，工具超时导致的截断应该丢弃或重跑，不按长度惩罚，见 [多轮 rollout 与环境交互](../agentic-rl/README.md#2-多轮-rollout-与环境交互)。

**5. loss 突然变成 NaN**

- 现象：某一步之后 loss 和梯度全是 NaN，参数被污染。
- 原因有三类。一是 std 为 0 的组没加 eps，0/0。二是 padding 位置的 log 概率是 −inf（例如推理引擎对 padding 返回 log 0），先算 exp 或差值再乘 mask，inf × 0 = NaN。三是 eps 太小、奖励是连续值时，std 极小的组被除出极大的优势，梯度爆炸。
- 排查：在 loss 前对优势、log 比率做 `isfinite` 检查，定位到具体样本。
- 处理：std 加 eps，或者直接把 std 为 0 的组的优势置 0；先用 mask 把无效位置的 log 概率置 0 再计算（6.2 节的 `np.where` 就是这么做的）；连续奖励时考虑 Dr. GRPO 的不除 std，或在 batch 级归一化。

**6. 训练引擎和推理引擎的 log 概率对不上**

- 现象：每个 rollout 步的第一个 mini-batch 理论上是 on-policy 的，比率应该是 1，实际却明显偏离 1，clip 比例在第一步就不为 0。
- 原因：rollout 用推理引擎（如 vLLM、SGLang），训练用训练引擎（如 Megatron、FSDP），两边的 kernel、精度、并行切分不同，同一个 token 算出的 log 概率不同。GSPO 论文 5.4 节说，实践中通常用训练引擎重算旧策略的似然。
- 排查：取一批 rollout，在训练引擎里用同一份参数重算 log 概率，和推理引擎返回的值逐 token 比较，看 log 比率的分布和最大值。
- 处理：分两层。第一层，PPO 比率的分母 π_θold 用训练引擎重算，这样比率在第一个 mini-batch 上恰为 1，clip 的含义正确。第二层，重算并没有改变样本的来源：token 仍是推理引擎的分布 π_infer 采出来的，而梯度求的是训练引擎的 π_train。名义上 on-policy，实际是 off-policy，要再乘一个 π_train/π_infer 的重要性权重做修正，常见的是截断重要性采样（TIS）和按序列丢弃的掩码重要性采样（MIS）；另一个方向是从精度上缩小差距，例如 RL 阶段改用 FP16。推导、代码和取舍见 [训推概率不一致：π_train 和 π_infer](../training-systems/README.md#57-训推概率不一致π_train-和-π_infer)。监控上要单独记录 log(π_train/π_infer) 的均值和尾部分位数，它往往先于奖励崩溃上涨。

**7. MoE 模型上 token 比率剧烈波动，训练崩溃**

- 现象：log 比率的尾部分位数（如 99.9 分位）很大，clip 比例高，训练一段时间后奖励断崖式下降，回退检查点也救不回来。
- 原因：5.5 节。每次更新后约 10% 的激活专家会变，单个 token 的概率随之剧变。
- 排查：按层统计新旧策略的专家选择差异；看 log 比率的极值是否集中在少数 token。
- 处理：Routing Replay，或改用 GSPO 的序列级比率。

**8. KL 项算在了不该算的 token 上**

- 现象：KL 数值随 padding 长度或工具返回长度变化；或者只修改工具位置记录的概率就会改变 KL。
- 原因：KL 项漏乘 response mask，prompt、padding 或工具返回的 token 也被算了进去。另一类错误是策略项和 KL 项用了不同的聚合方式，两者的相对权重随长度变化。
- 排查：先固定策略 token 的 log 概率，再单独扰动无效位置的值或追加 padding，检查 loss、KL 和分母是否保持不变。两策略相同时 KL 为零，无法单独检出漏标。
- 处理：KL 和策略项用同一个 mask、同一种聚合。另外记得 2.4 节的结论：k3 作为 loss 时期望梯度对应 KL(π_ref ‖ π_θ)，作为监控指标时它的值估计的是 KL(π_θ ‖ π_ref)。

**9. 梯度累积改变了聚合方式**

- 现象：换一个 micro-batch 大小，训练曲线就不一样。
- 原因：每个 micro-batch 各自除以自己的 token 数再求平均，结果是“按 micro-batch 做样本级平均”，不是整个 batch 的 token 级平均。micro-batch 越小，越接近 GRPO 原版的长度偏差。
- 排查：固定数据，比较一次性算整个 batch 的 loss 和梯度累积后的结果。
- 处理：先算出整个 batch 的有效 token 数，每个 micro-batch 的 loss 都除以这个全局数再累加（6.3 节第二段代码验证了这两种写法的差别）。Dr. GRPO 的常数分母天然没有这个问题。

**10. 拿 loss 曲线判断训练进展**

- 现象：loss 一直在 0 附近抖动，看不出趋势。
- 采用原始 GRPO 的回答内平均，且每条回答至少有一个有效 token 时，若 ρ=1、β=0，同组优势之和为零就足以使策略损失为零。按有效 token 数聚合后，长短回答不再等权，即使比率为 1，损失也可能显著偏离零。
- 处理：看训练奖励、验证集准确率、熵、长度和 KL，不看 loss。

**11. 把 GSPO 的 clip 范围和 GRPO 的混用**

- 若 GSPO 采用 ε=0.2，序列比率可能极少越界。将 3e-4 用于逐 token 比率则可能造成大量越界。应结合优势符号统计真正被裁剪的比例。
- 原因：两种比率的尺度差几个数量级（5.4 节）。
- 处理：换算法时重新调 clip 范围，并以 clip 比例作为调参依据。

## 9 组内优化方法的归一化、裁剪与适用条件

### 9.1 五种方法的差别

| | PPO | GRPO | Dr. GRPO | DAPO | GSPO |
|---|---|---|---|---|---|
| 基线 | critic 估计 V(s_t)，GAE | 组内均值 | 组内均值 | 组内均值 | 组内均值 |
| 优势是否除以组内 std | 不涉及（实现里常做 batch 级归一化） | 是 | 否 | 是 | 是 |
| 比率粒度 | token | token | token | token | 序列（几何平均） |
| 聚合 | 论文式子按 token；很多开源实现按回答长度平均 | 回答内平均，再组内平均 | 回答内求和，除以常数 | 组内所有 token 求和，除以总 token 数 | 回答内平均（式 10 里的 1/\|y\|） |
| clip | 对称，常用 0.2 | 对称 ε | 对称，论文用 0.2 | 解耦：0.2 / 0.28 | 序列级：3e-4 / 4e-4 |
| KL | 加进每个 token 的奖励 | 加进 loss，k3，β = 0.04 | 去掉（β = 0） | 去掉 | 论文公式省略 KL |
| 采样 | 每题通常 1 个 | 每题 G 个 | 每题 G 个 | G 个，过采样并过滤零优势组 | 每题 G 个 |
| 要加载的模型 | 策略、参考、奖励、critic | 策略、参考、奖励 | 策略、奖励（规则奖励时只有策略） | 同 Dr. GRPO | 视是否加 KL |
| 解决的问题 | 稳定的策略更新 | 去掉 critic | 长度偏差、难度偏差 | 熵塌缩、零优势组、长回答 token 权重小、截断噪声 | token 比率噪声、MoE 不稳 |

### 9.2 什么场景选哪个

若奖励只在回答末尾给出，可以先统计每组有多少不同的奖励值，再估算组内比较的采样成本。若中间步骤也有可靠的反馈，可以比较 PPO 的 critic 对不同前缀的预测误差与组内基线的方差。

分析回答长度时，可先固定奖励和样本，分别用按回答平均、按 token 平均和固定分母重算梯度。Dr. GRPO 在独立同分布采样、旧策略处、未加入 KL 等额外项时，期望梯度与原策略梯度相差常数倍。实际训练还要考虑裁剪、截断和多次更新。

若采样中全对或全错的组很多，比较 DAPO 动态采样前后的有效组数和生成总量。若少数 token 的比率波动很大，比较 GSPO 与 token 级目标的裁剪比例，另查新旧模型的专家路由是否一致。一次改变一个因素，才便于区分采样、归一化和更新规则的影响。

### 9.3 多轮轨迹的分母该数哪些 token

同一问题采样两条轨迹，分别有 100 和 400 个策略 token，优势分别为 +1 和 −1。先忽略裁剪和 KL，在比率为 1 的位置比较每个 token 的梯度系数。

- 按回答平均再取组均值时，两条轨迹分别为 +1/200 和 −1/800。
- 按有效 token 平均时，系数分别为 +1/500 和 −1/500。长轨迹包含更多项，实际梯度还取决于各项方向。

如果工具又返回 500 个 token，策略项总数仍为 500。只在分子屏蔽工具返回、分母却计入全部 1,000 个 token，会把后一个目标的梯度缩小一半。实现见 [Agentic RL](../agentic-rl/README.md#3-工具返回的-loss-mask)。

## 资料

- 论文精读：[DeepSeekMath / GRPO](../../../papers/02-deepseekmath-grpo.md)、[DeepSeek-R1](../../../papers/03-deepseek-r1.md)、[DAPO](../../../papers/04-dapo.md)、[Dr. GRPO](../../../papers/05-dr-grpo.md)、[GSPO](../../../papers/06-gspo.md)
- Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)，arXiv 2402.03300，2024-02。GRPO 目标见 4.1 节式 3、式 4，梯度系数见附录 A.1.6 式 20、21，超参数见 4.2 节
- Liu 等，[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)，arXiv 2503.20783，2025-03。两个偏差见 3.1 节和图 4，代码清单 1，基线无偏性和与 RLOO 的等价见附录 A
- Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)，arXiv 2503.14476，2025-03。式 8、式 12、式 13，超参数见 4.1 节
- Zheng 等，[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)，arXiv 2507.18071，2025-07。式 5 到式 14，clip 范围见 5.1 节，MoE 专家变化见 5.3 节，训推精度见 5.4 节
- Cui 等，[The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617)，arXiv 2505.22617，2025-05。熵和性能的经验关系见 2 节，引理 1、定理 1、定理 2 见 3 节，Clip-Cov、KL-Cov 见 4.2 节式 10 到式 14，超参数见 4.3 节
- Wang 等，[Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning](https://arxiv.org/abs/2506.01939)，arXiv 2506.01939，2025-06。熵分布见 3 节，RLVR 前后的熵模式见 4 节，只训高熵 20% token 见 5 节式 6，和 Clip-Higher、熵奖励的讨论见 6 节
- Ahmadian 等，[Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)，arXiv 2402.14740，2024-02。RLOO
- Schulman，[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)，2020-03。k1、k2、k3 估计量
- Schulman 等，[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)，arXiv 1707.06347，2017-07
