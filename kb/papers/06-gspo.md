# 06 GSPO：序列级重要性比率

> 论文：Group Sequence Policy Optimization
> 作者：Chujie Zheng（第一作者、通讯作者）、Shixuan Liu、Mingze Li 等，通讯作者还有 Bowen Yu（阿里巴巴 Qwen 团队）
> arXiv：[2507.18071](https://arxiv.org/abs/2507.18071)，v1 2025-07-24（本文核对 v2，2025-07-28）
> 相关章节：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md#5-gspo把重要性比率放到序列级)、[training/08 MoE 训练](../tracks/training/08-moe-training/README.md#7-moe-后训练与-rl-的稳定性)、[training/07 训练系统](../tracks/training/07-training-systems/README.md#5-rl-框架里训练与推理引擎的协同)、[training/04 Agentic RL](../tracks/training/04-agentic-rl/README.md)
> 相关方向：training

论文正文 6 页，只有 6 节：引言、预备知识、动机、算法、实验与讨论、结论，没有附录。方法部分是 4.1 到 4.3 节的三个目标和两组梯度，实验部分只有 3 张图，没有表。

序列级比率为什么要开 `1/|y|` 次方、clip 范围为什么小几个数量级、为什么对 MoE 更稳，这些推导在知识章 [training/03 第 5 节](../tracks/training/03-grpo-family/README.md#5-gspo把重要性比率放到序列级) 已经写透，MoE 的路由抖动和 Routing Replay 在 [training/08 第 7 节](../tracks/training/08-moe-training/README.md#7-moe-后训练与-rl-的稳定性)。这里只给结论和链接，精读负责原文细节：每个式子的原样写法和推导步骤、5.1 节的实验设置、图 2 的读法、论文没说的东西。

## 1 解决什么问题

论文的出发点是 GRPO 在训练超大模型时不稳定，经常出现灾难性、不可逆的崩溃（第 1 节引用 Qwen3 技术报告和 MiniMax-M1）。作者观察到，一旦崩溃，回退到之前的检查点、仔细调 clip 范围、加长生成长度或换 RL 题目都救不回来（第 3 节）。

**为什么需要重要性比率**。模型越大、越稀疏（MoE）、回答越长，越需要大的 rollout batch 来用满硬件。为了提高样本效率，通常把一大批 rollout 分成多个 mini-batch 依次更新，这就产生了 off-policy：后面几个 mini-batch 的样本来自旧策略 π_θold，不是正在优化的 π_θ。clip 的作用就是把过于 off-policy 的样本排除在梯度估计之外。

**论文认为 GRPO 的目标是“不适定”的**（第 3 节，原文 ill-posed）。重要性采样的原理是：

```text
E_{z~π_tar}[ f(z) ] = E_{z~π_beh}[ (π_tar(z) / π_beh(z)) · f(z) ]      （式 4）
```

它依赖从行为分布里取大量样本（原文 N ≫ 1）求平均，权重才能起到校正分布的作用。GRPO 在每个 token 位置算一个比率 `π_θ(y_{i,t}|x, y_{i,<t}) / π_θold(y_{i,t}|x, y_{i,<t})`，但每个位置的下一个 token 分布只有一个样本 `y_{i,t}`，起不到校正作用，反而给梯度引入高方差噪声。噪声随序列长度累积，再被 clip 放大，最终导致崩溃。

论文提炼出一条原则：**优化目标的单位要和奖励的单位一致**。奖励是给整个序列的，校正却在 token 级做，这就不对。

## 2 方法

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| `x`、`D` | 问题；问题集 |
| `y`、`y_t`、`y_<t`、`|y|` | 回答；第 t 个 token；它之前的前缀；回答的 token 数 |
| `G`、`y_i`、`y_{i,t}` | 每题采样数（组大小）；组内第 i 个回答；它的第 t 个 token |
| `π_θ(y|x)` | `Π_{t=1..|y|} π_θ(y_t | x, y_<t)`，整个回答的似然 |
| `r(x, y)` | Verifier 给的奖励，取值 [0, 1] |
| `w_{i,t}(θ)` | `π_θ(y_{i,t}|x,y_{i,<t}) / π_θold(y_{i,t}|x,y_{i,<t})`，token 级比率（PPO、GRPO 用） |
| `s_i(θ)` | 序列级比率，式 7 |
| `s_{i,t}(θ)` | GSPO-token 的比率，式 14，数值上等于 `s_i` |
| `Â_i`、`Â_{i,t}` | 回答 i 的组内标准化优势；token 级优势（GRPO 里 `Â_{i,t} = Â_i`） |
| `ε` | clip 范围；5.1 节左右两侧分别设值 |
| `sg[·]` | stop-gradient，取数值但不传梯度，对应 PyTorch 的 detach |

论文在 PPO 公式后说明全文省略 KL 正则项，“as it is not the focus of this paper”（第 2 节）。式 1 到式 17 都不含 KL。实验是否用了 KL 项，论文没写，未能核对。

### 2.1 预备知识：PPO 和 GRPO（第 2 节，式 1 到式 3）

```text
J_PPO(θ) = E[x~D, y~π_θold(·|x)] (1/|y|) Σ_{t=1..|y|} min( w_t(θ) Â_t , clip(w_t(θ), 1−ε, 1+ε) Â_t )            （式 1）

J_GRPO(θ) = E[x~D, {y_i}~π_θold(·|x)] (1/G) Σ_i (1/|y_i|) Σ_t min( w_{i,t}(θ) Â_{i,t} , clip(w_{i,t}(θ), 1−ε, 1+ε) Â_{i,t} )   （式 2）

w_{i,t}(θ) = π_θ(y_{i,t}|x,y_{i,<t}) / π_θold(y_{i,t}|x,y_{i,<t})，
Â_{i,t} = Â_i = ( r(x,y_i) − mean({r(x,y_i)}_{i=1..G}) ) / std({r(x,y_i)}_{i=1..G})                              （式 3）
```

两处和 DeepSeekMath 原式的差别：式 2 不含 KL 项；PPO 的式 1 也写了 `1/|y|`。PPO 的问题论文只重复了常见说法（价值模型同规模、难训准），没有新论据。GRPO 原式和 KL 估计见 [02 DeepSeekMath](02-deepseekmath-grpo.md)。

### 2.2 GSPO 目标（4.1 节，式 5 到式 7）

```text
J_GSPO(θ) = E[x~D, {y_i}~π_θold(·|x)] (1/G) Σ_{i=1..G} min( s_i(θ) Â_i , clip(s_i(θ), 1−ε, 1+ε) Â_i )             （式 5）

Â_i = ( r(x, y_i) − mean({r(x, y_i)}_{i=1..G}) ) / std({r(x, y_i)}_{i=1..G})                                       （式 6）

s_i(θ) = ( π_θ(y_i|x) / π_θold(y_i|x) )^(1/|y_i|)
       = exp( (1/|y_i|) Σ_{t=1..|y_i|} log( π_θ(y_{i,t}|x, y_{i,<t}) / π_θold(y_{i,t}|x, y_{i,<t}) ) )                 （式 7）
```

式 7 第二个等号的推导：取对数，`log s_i = (1/|y_i|)(log π_θ(y_i|x) − log π_θold(y_i|x))`，再把整句似然按 2.0 节展开成 token 条件概率的乘积，log 变成求和。所以 `s_i = (Π_t w_{i,t})^(1/|y_i|)`，是各 token 比率的几何平均。

读原文时注意几处：

- **式 5 外面没有 `1/|y_i|`**。回答内的 token 不再求平均，因为 `s_i` 本身已经是长度归一化的。梯度里的 `1/|y_i|` 是从 `∇log s_i` 里出来的（2.3 节）。
- **比率的出处**。论文说序列似然比的定义来自 Zheng 等（2023），即同一作者的 CLICK（可控文本生成的序列似然对比学习）。
- **为什么开 `1/|y_i|` 次方**：原文给两个理由，降低方差、把 `s_i` 控制在统一的数值范围内；否则少数几个 token 的似然变化就会让序列比率剧烈波动，不同长度的回答需要不同的 clip 范围。推导见 [training/03 5.2 节](../tracks/training/03-grpo-family/README.md#52-序列级比率定义和为什么开-1y-次方)，第 7 节第一段给出方差的数值对比。
- **clip 范围差几个数量级**：原文只说“typically differ in order of magnitude due to the distinct definitions”，具体数值在 5.1 节。粗略估计见 [training/03 5.4 节](../tracks/training/03-grpo-family/README.md#54-clip-范围为什么小几个数量级)。

**`s_i` 不是严格的重要性权重**（推导，论文没有讨论）。式 4 成立要求权重是完整的似然比，`E_old[π_θ(y|x)/π_θold(y|x)] = 1`。开 `1/|y_i|` 次方后，由几何平均不超过算术平均（Jensen 不等式），`E_old[s_i] ≤ 1`，一般严格小于 1。所以 GSPO 用的是一个有偏、但方差小得多的“比率”。“符合重要性采样原则”指的是比率的单位和奖励一致，不是数学上无偏。第 7 节第一段穷举一个小例子验证了这一点。

### 2.3 梯度分析（4.2 节，式 8 到式 12）

省略 clip。GSPO 的推导三步：

```text
∇J_GSPO = ∇ E[ (1/G) Σ_i s_i(θ) Â_i ]                                                           （式 8）
        = E[ (1/G) Σ_i s_i(θ) Â_i · ∇log s_i(θ) ]                                                （式 9）
        = E[ (1/G) Σ_i (π_θ(y_i|x)/π_θold(y_i|x))^(1/|y_i|) Â_i · (1/|y_i|) Σ_t ∇log π_θ(y_{i,t}|x,y_{i,<t}) ]   （式 10）
```

每一步的依据：

1. 式 8 到式 9：期望是对 π_θold 的采样取的，不含 θ，梯度可以移进期望；再用 `∇s = s · ∇log s`。
2. 式 9 到式 10：`log s_i = (1/|y_i|) Σ_t (log π_θ(y_{i,t}|…) − log π_θold(y_{i,t}|…))`，第二项不含 θ，求导消失。

GRPO 的对应推导用 `∇w_{i,t} = w_{i,t} ∇log π_θ(y_{i,t}|…)`：

```text
∇J_GRPO = ∇ E[ (1/G) Σ_i (1/|y_i|) Σ_t w_{i,t}(θ) Â_{i,t} ]                                       （式 11）
        = E[ (1/G) Σ_i Â_i · (1/|y_i|) Σ_t ( π_θ(y_{i,t}|…) / π_θold(y_{i,t}|…) ) ∇log π_θ(y_{i,t}|…) ]   （式 12）
```

对比式 10 和式 12，区别只在 token 对数似然梯度的权重：GRPO 每个 token 乘自己的 `w_{i,t}`，GSPO 同一回答的 token 共享一个 `s_i`。两个细节：

- **权重范围的说法带了 clip**。原文说 GRPO 的权重“can vary among (0, 1+ε] (for Â_i > 0) or [1−ε, +∞) (for Â_i < 0)”。式 12 本身省略了 clip，这个范围是把 clip 加回去后才成立的：优势为正时比率超过 1+ε 的 token 被截断，梯度为 0，所以剩下的权重不超过 1+ε。
- **θ = θ_old 时两者相同**（推导）。每批 rollout 的第一个 mini-batch 上 `w_{i,t} = s_i = 1`，式 10 和式 12 完全一样。差别只出现在后面几个 mini-batch。5.1 节每批分 4 个 mini-batch，所以 4 次更新里有 3 次处在 off-policy。第 7 节第三段验证了这一点。

### 2.4 GSPO-token（4.3 节，式 13 到式 17）

多轮 RL 等场景可能需要比序列级更细的优势调整：

```text
J_GSPO-token = E[ (1/G) Σ_i (1/|y_i|) Σ_t min( s_{i,t}(θ) Â_{i,t} , clip(s_{i,t}(θ), 1−ε, 1+ε) Â_{i,t} ) ]   （式 13）
s_{i,t}(θ) = sg[s_i(θ)] · π_θ(y_{i,t}|x, y_{i,<t}) / sg[π_θ(y_{i,t}|x, y_{i,<t})]                         （式 14）
```

梯度推导（省略 clip）：

```text
∇J_GSPO-token = ∇ E[ (1/G) Σ_i (1/|y_i|) Σ_t s_{i,t}(θ) Â_{i,t} ]                                         （式 15）
              = E[ (1/G) Σ_i s_i(θ) · (1/|y_i|) Σ_t Â_{i,t} ∇π_θ(y_{i,t}|…) / π_θ(y_{i,t}|…) ]             （式 16）
              = E[ (1/G) Σ_i (π_θ(y_i|x)/π_θold(y_i|x))^(1/|y_i|) · (1/|y_i|) Σ_t Â_{i,t} ∇log π_θ(y_{i,t}|…) ]   （式 17）
```

式 15 到式 16：`sg[s_i]` 和分母 `sg[π_θ]` 都当常数，只有分子 `π_θ(y_{i,t}|…)` 传梯度，再把 sg 里的数值代回（分母的数值就是 π_θ 本身）。式 16 到式 17：`∇π/π = ∇log π`。

论文的结论：`π_θ/sg[π_θ]` 数值恒为 1，所以 `s_{i,t}` 数值上等于 `s_i`；当回答内所有 token 的优势相同（`Â_{i,t} = Â_i`）时，GSPO-token 和 GSPO 的目标、clip 条件、梯度“numerically identical”（比较式 5 与式 13、式 10 与式 17）。两个推导出的补充：

- **目标值相等的前提也是优势相同**。式 13 外面有 `1/|y_i|`、式 5 外面没有，但 `s_{i,t}` 对 t 不变，优势相同时 `(1/|y_i|) Σ_t` 对常数求平均，两式相等。
- **逐 token 优势不同时，权重仍是序列级的**。式 17 里乘在每个 token 上的仍是同一个 `s_i`，只有优势逐 token 变。clip 也一样：`s_{i,t}` 对同一回答所有 token 相同，所以某个 token 是否被截断只取决于它的优势符号和 `s_i` 越界的方向。

多轮 Agent 里工具返回的 token 不是策略生成的，仍要用 mask 排除，见 [training/04 第 3 节](../tracks/training/04-agentic-rl/README.md#3-工具返回的-loss-mask)。论文没有给 GSPO-token 的实验。

## 3 关键实验结论

### 3.1 设置（5.1 节）

| 项 | 值 |
|---|---|
| 起点 | 从 Qwen3-30B-A3B-Base 微调出的冷启动模型（冷启动数据未说明） |
| mini-batch | 每批 rollout 分成 4 个 mini-batch 更新 |
| GSPO clip 范围 | 左 3e-4、右 4e-4，即 s_i 限制在 [1 − 3e-4, 1 + 4e-4] |
| GRPO clip 范围 | 左 0.2、右 0.27，论文称“carefully tuned to ensure a fair comparison” |
| GRPO 额外策略 | 必须配 Routing Replay 才能在 MoE 上正常收敛 |
| 评测曲线 | AIME'24（32 次采样平均 Pass@1）、LiveCodeBench（202410-202502，8 次采样平均 Pass@1）、CodeForces（Elo） |
| 未给出 | 学习率、组大小 G、rollout batch、最大生成长度、KL 系数、训练步数、题目来源 |

两种算法的右侧范围都比左侧大，和 DAPO 的 Clip-Higher 一个方向（右侧放宽，给低概率 token 上升空间）。论文没有解释这个选择。

### 3.2 结论

- **训练全程稳定**（图 1）。图 1 是四条曲线：训练奖励、AIME'24、LiveCodeBench、CodeForces，横轴都是训练算力，没有刻度数值。论文说增加训练算力、定期更新题目集、加长生成长度，GSPO 都能持续提升。
- **同样算力和题目消耗下效率更高**（图 1）。训练奖励和评测曲线都高于 GRPO（带 Routing Replay）。论文称 GSPO 已用于最新 Qwen3 模型的 RL 训练。
- **clip 掉的 token 比例反而高两个数量级**（5.2 节、图 2）。图 2 是整个训练过程的平均 clip token 比例，两根横条；pdftotext 读出的柱标约为 0.15（GSPO）和 0.0013（GRPO），这两个数字按图形位置判断，未能从正文核对。调整 clip 范围也不改变这个数量级差距。GSPO 用来估计梯度的 token 少得多，效率却更高，论文据此认为 GRPO 的 token 级梯度估计本身噪声大、利用样本的效率低。
- **MoE 上的专家激活波动**（5.3 节）。48 层的 Qwen3-30B-A3B-Base，每次梯度更新后，同一个 rollout 样本在新策略下约有 10% 的激活专家和旧策略不同，层数越深越明显。这让 token 级比率剧烈波动。
- **Routing Replay 对 GRPO 是必需的**（5.3 节、图 3）。做法是缓存旧策略激活的专家，算比率时在新策略里“重放”同样的路由，让分子分母用同一个激活网络。图 3 只有训练奖励一条指标：不带 Routing Replay 的 GRPO 奖励上不去。代价是额外的显存和通信开销，也限制了 MoE 的实际容量。小标题是“Our Previous Approach”，说明这是 Qwen 团队之前用的做法。
- **GSPO 去掉了对 Routing Replay 的依赖**。论文的解释：GSPO 只关心序列似然，对单个 token 的似然不敏感；MoE 模型的语言建模能力一直在，序列似然不会剧烈波动。机制的数值演示见 [training/08 7.4 节](../tracks/training/08-moe-training/README.md#74-实现路由抖动和重放)。

读 5.2 节要注意：图 2 的比例是“被 clip 的 token 占比”。GSPO 按整条回答 clip，一条回答被截断，它的所有 token 都计入。第 7 节第二段在一个合成分布上复现了这个数量级差距，并说明它主要由 clip 范围和比率的定义决定，不能单独当作“GRPO 噪声大”的证据。

## 4 局限与后续工作

论文没有单独的局限一节，实验只报告了训练曲线，对比对象只有 GRPO：

- **实验范围窄**。只在一个 MoE 模型和一种冷启动设置下对比；dense 模型、其他算法（如 DAPO、Dr. GRPO）没有直接比较；没有消融长度归一化、clip 范围或 mini-batch 数；没有多个随机种子或误差带。
- **崩溃的证据是定性的**。第 3 节是论证加经验观察（“We have empirically observed”），没有方差的定量分析，也没有给崩溃曲线；图 3 对比的是 GRPO 带不带 Routing Replay，不是 GRPO 与 GSPO 在都不带 Routing Replay 时的稳定性。
- **序列级 clip 整条丢弃**。论文没有讨论这对长回答或稀有正确回答的影响。
- **比率有偏**。2.2 节推导的 `E_old[s_i] < 1`，论文没有讨论；“theoretically grounded”指的是单位一致，不是无偏。
- **GSPO-token 没有实验**。它是为多轮 RL 提出的，论文没给任何结果。
- **与其他改动正交**。优势仍除以 std，GSPO 不处理 [05 Dr. GRPO](05-dr-grpo.md) 说的难度偏差；梯度里有 `1/|y_i|`，回答内先求平均，也没有采用 [04 DAPO](04-dapo.md) 的 token 级聚合。

**对 RL 基础设施的意义**（5.4 节）：训练引擎（如 Megatron）和推理引擎（如 SGLang、vLLM）的数值精度不一致，实践中通常用训练引擎重算旧策略的似然。序列级似然对精度差异更宽容（原文用的是“intuitively”，没有实验），GSPO 有可能直接用推理引擎返回的似然，省掉重算。这对部分 rollout、多轮 RL 和训推分离框架尤其有用。训推两侧的精度问题见 [training/07 6.6 节](../tracks/training/07-training-systems/README.md#66-rl-里的精度问题)，训推分离的框架设计见 [training/07 第 5 节](../tracks/training/07-training-systems/README.md#5-rl-框架里训练与推理引擎的协同)。

**后续工作**。训练和推理引擎之间的路由不一致，R3（Rollout Routing Replay，arXiv 2510.11370）从另一侧处理：记录推理时的路由，训练前向时重放。它和 GSPO 论文 5.3 节的 Routing Replay 重放的对象不同，对比见 [training/08 7.2 节](../tracks/training/08-moe-training/README.md#72-routing-replay-和-r3)。多轮 Agent 场景里轨迹更长、token 级比率噪声累积更多，这是 training/04 把 GSPO 列为改进方向的原因，见 [training/04 第 4 节](../tracks/training/04-agentic-rl/README.md#4-多轮信用分配)。

## 5 面试常见追问

1. 为什么说 GRPO 的 token 级比率“起不到校正作用”？→ 重要性采样要靠大量样本平均才能校正分布；token 级比率在每个位置只有一个样本，只是一个随机的乘性噪声。噪声随长度累积，被 clip 放大后导致崩溃。补一句：这是论文的定性论证，没有给方差分析。
2. 序列比率为什么要开 `1/|y|` 次方？→ 不开的话，log 比率是所有 token log 比率之和，方差随长度线性增长；开方后是平均，方差约为单 token 的 `1/|y|`，长短回答能用同一个 clip 范围。
3. GSPO 的 `s_i` 是无偏的重要性权重吗？→ 不是。完整似然比的期望是 1；几何平均由 Jensen 不等式期望小于 1。GSPO 用偏差换方差，“符合重要性采样”指单位和奖励一致。
4. GSPO 的 clip 范围为什么这么小？→ `log s_i` 是 token log 比率的平均，长回答里各 token 的偏差被平均掉，`s_i` 非常接近 1。论文用 3e-4 和 4e-4，GRPO 是 0.2 和 0.27，左右不对称。
5. clip 掉更多 token 为什么效率反而更高？→ 论文的解读：GRPO 保留下来的 token 级梯度本身噪声大，用得多不代表学得好；GSPO 按整个回答决定用或不用，信号更可靠。追问时可以补：clip 比例主要由 clip 范围决定，两种算法的比例不直接可比，这个结论要配合图 1 的效率曲线一起看。
6. 每批第一个 mini-batch 上 GSPO 和 GRPO 有区别吗？→ 没有。`θ = θ_old` 时所有比率为 1，式 10 和式 12 相同，clip 也不触发。区别只在后续 mini-batch 上，论文每批分 4 个。
7. 为什么 GSPO 对 MoE 更稳？→ MoE 每次更新后约 10% 的激活专家会变，单个 token 的概率可能剧烈变化，token 级比率随之波动；整个序列的似然由模型的语言建模能力决定，变化平缓。GRPO 要靠 Routing Replay 固定路由，代价是显存、通信和模型容量。
8. Routing Replay 和 R3 有什么区别？→ Routing Replay 重放旧策略的路由，对齐新旧策略；R3 重放推理引擎的路由，对齐训练和推理。GSPO 论文只讲前者。
9. 多轮 Agent 训练想要 token 级优势怎么办？→ 用 GSPO-token：比率数值上仍是序列级的 `s_i`，通过 stop-gradient 让每个 token 可以有自己的优势；权重仍是整条回答共享的 `s_i`。工具结果 token 仍要用 mask 排除。
10. GSPO-token 和 GSPO 什么时候完全等价？→ 回答内所有 token 的优势相同时，目标值、clip 条件和梯度都相同（式 5 对式 13、式 10 对式 17）。
11. GSPO 和 DAPO、Dr. GRPO 的改动能叠加吗？→ 方向正交：GSPO 改比率和 clip 的粒度，Dr. GRPO 改 std 和长度归一化，DAPO 改 clip 上界、采样和聚合。注意 GSPO 的 `1/|y_i|` 来自 `s_i` 的定义，直接换成 token 级聚合会改变 `s_i` 的含义。
12. 为什么 GSPO 可能省掉训练引擎重算 old log prob？→ 序列级似然是 token log 概率的平均，训推两侧逐 token 的小误差被平均掉。论文说的是“有可能”，没有实验。

## 6 读原文时重点看哪里

- **第 3 节**：GRPO 目标为什么不适定，式 4 的重要性采样原理和“单位一致”原则；注意这里是定性论证。
- **4.1 节、式 5 到式 7**：GSPO 目标和序列级比率；式 5 外面没有 `1/|y_i|`；长度归一化的两个理由。
- **4.2 节、式 8 到式 12**：两种算法的梯度对比；权重范围那句话隐含了 clip。
- **4.3 节、式 13 到式 17**：GSPO-token 的 stop-gradient 写法和梯度推导，以及“numerically identical”的条件。
- **5.1 节和图 1**：实验设置，GSPO 与 GRPO（带 Routing Replay）的左右 clip 范围、4 个 mini-batch。
- **5.2 节和图 2**：clip 比例差两个数量级的反直觉现象。
- **5.3 节和图 3**：MoE 专家激活波动、Routing Replay 的做法和代价。
- **5.4 节**：对训推分离、部分 rollout、多轮 RL 的工程意义。

## 7 最小复现

**第一段：序列级比率与 token 级比率的方差**（4.1 节，式 7；推导）。简化假设：每个 token 的 log 比率独立同分布于 N(0, σ²)，σ = 0.05，回答长度 500；这时 `w = exp(N(0, σ²))`、`s_i = exp(N(0, σ²/|y|))` 都是对数正态，方差有闭式解。容差取样本方差相对标准误 `sqrt(2/(n−1))` 的 5 倍。第二部分在词表 3、长度 4 的表格式策略上穷举所有序列，验证 2.2 节推导的 `E_old[s_i] < 1`。

```python
import numpy as np

def run(seed, sigma=0.05, L=500, n=20000):
    rng = np.random.default_rng(seed)
    d = rng.normal(0.0, sigma, size=(n, L))          # 每个 token 的 log 比率 log w_{i,t}，独立同分布
    w = np.exp(d)                                     # GRPO 的 token 级比率 w_{i,t}
    s = np.exp(d.mean(1))                             # GSPO 的 s_i：几何平均（式 7）
    full = np.exp(d.sum(1))                           # 不开 1/|y| 次方的整句似然比
    assert np.allclose(s, np.prod(w, 1) ** (1 / L))   # 式 7 两种写法相等

    lognorm_var = lambda v: (np.exp(v) - 1) * np.exp(v)   # 对数正态 exp(N(0, v)) 的方差
    var_w, var_s = lognorm_var(sigma**2), lognorm_var(sigma**2 / L)
    # 样本方差的相对标准误约 sqrt(2/(n−1))（比率接近 1，近似正态）；取 5 倍做容差
    tol_tok, tol_seq = 5 * np.sqrt(2 / (w.size - 1)), 5 * np.sqrt(2 / (n - 1))
    assert abs(w.var() / var_w - 1) < tol_tok
    assert abs(s.var() / var_s - 1) < tol_seq
    assert abs(var_s / var_w * L - 1) < 0.01          # 推导：Var(s) ≈ Var(w) / |y|
    # 不归一化：log 方差随长度线性增长，Var(log full) = |y|σ²；归一化后是 σ²/|y|
    assert abs(np.log(full).var() / (L * sigma**2) - 1) < tol_seq
    assert abs(np.log(s).var() / (sigma**2 / L) - 1) < tol_seq
    return w.var(), s.var(), np.log(full).std()

for seed in (0, 1, 2):
    vw, vs, sf = run(seed)
print(f"Var(w)={vw:.3e}  Var(s)={vs:.3e}  比值={vw/vs:.0f}（|y|=500）  std(log 整句比)={sf:.2f}")

# 第二部分：s_i 不是严格的重要性权重（推导）。表格式策略、词表 3、长度 4，穷举所有序列
import itertools
rng = np.random.default_rng(0)
V, L = 3, 4
lsm = lambda z: z - np.log(np.exp(z).sum(-1, keepdims=True))
z_old = rng.normal(size=(L, V)); z_new = z_old + 0.5 * rng.normal(size=(L, V))
lo, ln = lsm(z_old), lsm(z_new)
E_full = E_s = 0.0
for y in itertools.product(range(V), repeat=L):
    t = np.arange(L)
    p_old = np.exp(lo[t, y].sum())
    E_full += p_old * np.exp((ln - lo)[t, y].sum())       # 整句似然比
    E_s += p_old * np.exp((ln - lo)[t, y].mean())         # GSPO 的 s_i
assert np.isclose(E_full, 1.0)                            # 整句比率：E_old[π_θ/π_θold] = 1，式 4 成立
assert E_s < 1 - 1e-3                                     # 几何平均 ≤ 算术平均，E_old[s_i] < 1：有偏
print(f"E_old[整句比率]={E_full:.6f}  E_old[s_i]={E_s:.4f}")
```

```text
Var(w)=2.510e-03  Var(s)=5.019e-06  比值=500（|y|=500）  std(log 整句比)=1.12
E_old[整句比率]=1.000000  E_old[s_i]=0.9730
```

`Var(s)` 约为 `Var(w)` 的 1/500，和长度成反比。不开方的整句比率，log 的标准差是 `sqrt(500) × 0.05 ≈ 1.12`，整句比率经常是 e 倍量级的偏离。

**第二段：clip 比例的数量级差别**（5.1 节的 clip 范围，5.2 节图 2 的现象）。简化假设：回答等长 1000 token；每个 token 的 log 比率以 1% 的概率是一次剧烈跳变 N(0, 0.5²)（模拟 MoE 换专家），否则是 N(μ, 0.05²) 并沿优势方向有微小漂移 μ = 2e-4；优势只取 ±1；被 clip 的判据是 min 选中截断项（优势为正看上界、为负看下界）。解析期望用正态尾概率计算，`log s_i` 用中心极限定理近似成正态。容差是二项比例标准误的 5 倍，GSPO 的样本单位是回答数，另给 CLT 近似留 0.01。参数是自选的，只用来展示机制，不对应论文的真实分布。

```python
import math
import numpy as np

Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))     # 标准正态 CDF
mu, sig, p_spk, sig_spk = 2e-4, 0.05, 0.01, 0.5            # 漂移、常规噪声、跳变 token 比例与幅度
lo_grpo, hi_grpo = 0.2, 0.27                               # 5.1 节 GRPO 的左右 clip 范围
lo_gspo, hi_gspo = 3e-4, 4e-4                              # 5.1 节 GSPO 的左右 clip 范围

def simulate(seed, n_resp=4000, L=1000):
    rng = np.random.default_rng(seed)
    A = np.where(rng.random(n_resp) < 0.5, 1.0, -1.0)       # 只看优势符号
    d = rng.normal(mu, sig, size=(n_resp, L))               # log w_{i,t}：沿优势方向小幅漂移
    spk = rng.random((n_resp, L)) < p_spk                   # 少数 token 剧烈跳变（如 MoE 换专家）
    d[spk] = rng.normal(0.0, sig_spk, size=spk.sum())
    d *= A[:, None]
    # 被 clip 的含义：min 选中了截断项，梯度为 0。A>0 看上界，A<0 看下界
    def clipped(logr, a, lo, hi):
        return np.where(a > 0, logr > math.log1p(hi), logr < math.log1p(-lo))
    f_grpo = clipped(d, A[:, None], lo_grpo, hi_grpo).mean()     # token 级逐个判断
    f_gspo = clipped(d.mean(1), A, lo_gspo, hi_gspo).mean()      # 整条回答一起判断；等长，回答比例 = token 比例
    return f_grpo, f_gspo, n_resp * L, n_resp

# 解析期望（推导）：A>0 的一半看上界，A<0 的一半看下界（由对称性，两半按各自的界计算）
def tail(m, s, t): return 1 - Phi((t - m) / s)
e_grpo = 0.5 * ((1 - p_spk) * tail(mu, sig, math.log1p(hi_grpo)) + p_spk * tail(0, sig_spk, math.log1p(hi_grpo))
                + (1 - p_spk) * tail(mu, sig, -math.log1p(-lo_grpo)) + p_spk * tail(0, sig_spk, -math.log1p(-lo_grpo)))
L = 1000
m_s = (1 - p_spk) * mu                                       # log s_i 的均值
sd_s = math.sqrt(((1 - p_spk) * (sig**2 + mu**2) + p_spk * sig_spk**2 - m_s**2) / L)  # 近似正态（CLT）
e_gspo = 0.5 * (tail(m_s, sd_s, math.log1p(hi_gspo)) + tail(m_s, sd_s, -math.log1p(-lo_gspo)))

for seed in (0, 1, 2, 3):
    f_grpo, f_gspo, n_tok, n_resp = simulate(seed)
    # 容差：二项比例标准误的 5 倍。GSPO 的样本单位是回答，所以用 n_resp；CLT 近似另留 0.01
    assert abs(f_grpo - e_grpo) < 5 * math.sqrt(e_grpo * (1 - e_grpo) / n_tok)
    assert abs(f_gspo - e_gspo) < 5 * math.sqrt(e_gspo * (1 - e_gspo) / n_resp) + 0.01
    assert f_gspo > 50 * f_grpo                               # 数量级差距（论文图 2 是两个数量级）

print(f"clip 比例 GRPO≈{e_grpo:.4f}  GSPO≈{e_gspo:.3f}  模拟 seed=3: {f_grpo:.4f} / {f_gspo:.3f}")
```

```text
clip 比例 GRPO≈0.0032  GSPO≈0.473  模拟 seed=3: 0.0033 / 0.471
```

GRPO 的 0.2 和 0.27 离 1 很远，只有跳变 token 会越界，比例约 0.3%；GSPO 的 3e-4 和 4e-4 与 `log s_i` 的标准差（约 0.0016）同量级甚至更小，近一半回答整条越界。比例差两个多数量级，和图 2 的方向一致，但这里的绝对数字由自选参数决定。这个例子也说明：clip 比例主要由 clip 范围相对比率波动的大小决定，单看它不能判断哪种梯度更有用。

**第三段：GSPO-token 与 GSPO 的等价条件**（4.3 节，式 5、10、13、14、17；4.2 节式 12）。简化假设：表格式策略，每个位置一组独立 logits，用数值微分代替自动求导；sg[·] 用“在当前点取值后当常数”实现，即把 `z_sg` 固定为求导点；clip 范围取 5.1 节 GSPO 的值。验证四件事：θ = θ_old 时 GSPO 的式 10 等于 GRPO 的式 12；回答内优势相同时两种目标的值和梯度相同并等于式 17，离开 θ_old 后与式 12 分开；逐 token 优势不同时 GSPO-token 的梯度仍是式 17；一条回答越过上界后，两种目标都让它整条没有梯度。

```python
import numpy as np

rng = np.random.default_rng(0)
V, T, G, lo, hi = 6, 5, 4, 3e-4, 4e-4                # clip 范围取 5.1 节 GSPO 的值
logp = lambda z: z - np.log(np.exp(z).sum(-1, keepdims=True))
z_old = rng.normal(size=(T, V))                       # 表格式策略：每个位置一组独立 logits
outs = [rng.integers(0, V, size=L) for L in (2, 3, 5, 4)]
r = np.array([1.0, 0.0, 1.0, 0.0])
A = (r - r.mean()) / r.std()                          # 式 6

def s_seq(z, o):                                      # 式 7
    t = np.arange(len(o))
    return np.exp(np.mean(logp(z)[t, o] - logp(z_old)[t, o]))

def surr(ratio, a):                                   # min(r·A, clip(r)·A)
    return min(ratio * a, np.clip(ratio, 1 - lo, 1 + hi) * a)

def J_gspo(z, adv):                                   # 式 5（adv 只用每条回答的一个值）
    return np.mean([surr(s_seq(z, o), adv[i][0]) for i, o in enumerate(outs)])

def J_gspo_token(z, adv, z_sg):                       # 式 13、14；z_sg 处的值当常数，模拟 sg[·]
    tot = 0.0
    for i, o in enumerate(outs):
        t = np.arange(len(o))
        s_i_sg = s_seq(z_sg, o)                        # sg[s_i(θ)]
        s_it = s_i_sg * np.exp(logp(z)[t, o] - logp(z_sg)[t, o])   # π_θ / sg[π_θ]
        tot += np.mean([surr(x, a) for x, a in zip(s_it, adv[i])])
    return tot / G

def num_grad(f, z, h=1e-6):
    g = np.zeros_like(z)
    for idx in np.ndindex(z.shape):
        e = np.zeros_like(z); e[idx] = h
        g[idx] = (f(z + e) - f(z - e)) / (2 * h)
    return g

def grad_eq17(z, adv):                                # 式 17：s_i · (1/|y_i|) Σ_t Â_{i,t} ∇log π
    P, g = np.exp(logp(z)), np.zeros_like(z)
    for i, o in enumerate(outs):
        s = s_seq(z, o)
        for t, k in enumerate(o):
            g[t] += s * adv[i][t] * (np.eye(V)[k] - P[t]) / (len(o) * G)
    return g

same = [np.full(len(o), A[i]) for i, o in enumerate(outs)]           # 回答内优势相同
diff = [A[i] + rng.normal(0, 0.5, size=len(o)) for i, o in enumerate(outs)]  # 逐 token 优势

# 0) θ = θ_old（每批第一个 mini-batch）：s_i = w_{i,t} = 1，GSPO 的式 10 和 GRPO 的式 12 相同
def grad_eq12(z, adv):                                # GRPO：每个 token 乘自己的 w_{i,t}
    P, lo_, g = np.exp(logp(z)), logp(z_old), np.zeros_like(z)
    for i, o in enumerate(outs):
        for t, k in enumerate(o):
            w = np.exp(logp(z)[t, k] - lo_[t, k])
            g[t] += w * adv[i][t] * (np.eye(V)[k] - P[t]) / (len(o) * G)
    return g
assert np.allclose(grad_eq17(z_old, same), grad_eq12(z_old, same))

# 1) θ 离开 θ_old 一点（还在 clip 范围内）：两种目标的值、梯度都一致，并等于式 10/17
z = z_old + 1e-5 * rng.normal(size=z_old.shape)
assert all(1 - lo < s_seq(z, o) < 1 + hi for o in outs)
assert np.isclose(J_gspo(z, same), J_gspo_token(z, same, z))         # s_{i,t} 数值上等于 s_i
g1 = num_grad(lambda w: J_gspo(w, same), z)
g2 = num_grad(lambda w: J_gspo_token(w, same, z), z)
assert np.allclose(g1, g2, atol=1e-8) and np.allclose(g1, grad_eq17(z, same), atol=1e-8)
assert not np.allclose(grad_eq17(z, same), grad_eq12(z, same), rtol=0, atol=1e-12)  # 离开 θ_old 后两者分开

# 2) 逐 token 优势不同：GSPO-token 的梯度仍是式 17，权重仍是整条回答共享的 s_i
g3 = num_grad(lambda w: J_gspo_token(w, diff, z), z)
assert np.allclose(g3, grad_eq17(z, diff), atol=1e-8) and not np.allclose(g3, g1, atol=1e-6)

# 3) clip 条件也一致：把某条回答推出 clip 范围，两种目标都让这条回答整条没有梯度
i0 = int(np.argmax(A)); o0 = outs[i0]
z_far = z.copy(); z_far[np.arange(len(o0)), o0] += 0.01             # 提高这条正优势回答的似然
assert s_seq(z_far, o0) > 1 + hi
only = lambda adv: [a if j == i0 else np.zeros_like(a) for j, a in enumerate(adv)]
assert np.allclose(num_grad(lambda w: J_gspo(w, only(same)), z_far), 0)
assert np.allclose(num_grad(lambda w: J_gspo_token(w, only(same), z_far), z_far), 0)
print("GSPO 与 GSPO-token：目标、梯度（式 10/17）、clip 条件一致；逐 token 优势时按式 17 生效")
```

```text
GSPO 与 GSPO-token：目标、梯度（式 10/17）、clip 条件一致；逐 token 优势时按式 17 生效
```

## 8 资料

- Zheng 等，[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)，arXiv 2507.18071，v1 2025-07-24，v2 2025-07-28。本文核对 v2 的 PDF 和 [HTML](https://arxiv.org/html/2507.18071v2)：第 2 节式 1 到式 3、第 3 节式 4、4.1 到 4.3 节式 5 到式 17（正负号和上下标按 HTML 里的 LaTeX 核对）、5.1 节实验设置与 clip 范围、5.2 节与图 2、5.3 节与图 3、5.4 节、第 6 节
- Zheng 等，[Click: Controllable Text Generation with Sequence Likelihood Contrastive Learning](https://aclanthology.org/2023.findings-acl.65/)，Findings of ACL 2023。式 7 序列似然比定义的出处（论文引用为 Zheng 等 2023）
- Shao 等，[DeepSeekMath](https://arxiv.org/abs/2402.03300)，arXiv 2402.03300，2024-02。GRPO 的出处，精读见 [02](02-deepseekmath-grpo.md)
- Ma 等，[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)，arXiv 2510.11370，2025-10。R3，训推两侧的路由重放
- 知识章：[training/03 第 5 节](../tracks/training/03-grpo-family/README.md#5-gspo把重要性比率放到序列级)（序列级比率、clip 范围、MoE 稳定性、GSPO-token 的推导和 6.7 节代码）、[training/08 第 7 节](../tracks/training/08-moe-training/README.md#7-moe-后训练与-rl-的稳定性)（路由抖动、Routing Replay 与 R3）、[training/07 第 5 节和 6.6 节](../tracks/training/07-training-systems/README.md#5-rl-框架里训练与推理引擎的协同)（训推协同与精度）
