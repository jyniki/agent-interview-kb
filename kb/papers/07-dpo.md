# 07 DPO：不用 RL 的偏好优化

> 论文：Direct Preference Optimization: Your Language Model is Secretly a Reward Model
> 作者：Rafael Rafailov、Archit Sharma、Eric Mitchell（三人为共同一作）、Stefano Ermon、Christopher D. Manning、Chelsea Finn（Stanford、CZ Biohub）
> arXiv：[2305.18290](https://arxiv.org/abs/2305.18290)，v1 2023-05-29；本文核对 v3（2024-07-29，NeurIPS 2023 版）
> 相关章节：[core/11 后训练入门](../core/11-post-training-basics/README.md#6-dpo从-rlhf-目标推出分类-loss)、[training/02 DPO 及其变体](../tracks/training/02-preference-optimization/README.md)
> 相关方向：training、core

## 1 解决什么问题

论文发表时，用人类偏好训练语言模型的标准做法是 RLHF，分三步（第 3 节）：SFT 得到 π^SFT；用 π^SFT 对每个 prompt 生成两个回答、人工标注偏好、训练奖励模型 r_φ；用 PPO 最大化奖励，同时用 KL 约束不偏离参考模型。

这条路的问题：要训练和维护奖励模型、策略、价值模型、参考模型多个模型；RL 训练循环里要在线采样，计算开销大；PPO 对超参数敏感，训练不稳定。

DPO 的目标：直接从偏好数据学策略，不显式训练奖励模型，也不跑 RL。核心是一个变量替换：KL 约束奖励最大化的最优策略有闭式解，于是“关于奖励的 loss”可以改写成“关于策略的 loss”（第 4 节开头）。

## 2 方法

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| x | prompt |
| y_w、y_l | 被偏好、不被偏好的回答（w = win，l = lose） |
| D | 离线偏好数据集 {(x⁽ⁱ⁾, y_w⁽ⁱ⁾, y_l⁽ⁱ⁾)} |
| r*、r_φ、r | 真实奖励（拿不到）、学到的奖励模型、任意奖励函数 |
| π_θ、π_ref、π^SFT | 被训练的策略、参考策略（通常就是 π^SFT）、SFT 模型 |
| π_r、π* | 奖励 r 诱导的 KL 约束最优策略；r* 对应的最优策略 |
| Z(x) | 配分函数 Σ_y π_ref(y\|x)·exp(r(x,y)/β) |
| r̂_θ(x,y) | 隐式奖励 β·log(π_θ(y\|x)/π_ref(y\|x)) |
| β | KL 系数，也是隐式奖励的温度 |
| σ | logistic 函数 1/(1+e^(−z)) |

### 2.1 第 3 节：RLHF 的三个式子

```text
p*(y_1 ≻ y_2 | x) = exp(r*(x,y_1)) / ( exp(r*(x,y_1)) + exp(r*(x,y_2)) )                      （式 1，Bradley-Terry）
L_R(r_φ, D) = − E_{(x,y_w,y_l)~D} [ log σ( r_φ(x,y_w) − r_φ(x,y_l) ) ]                       （式 2）
max_{π_θ}  E_{x~D, y~π_θ(y|x)} [ r_φ(x,y) ] − β · D_KL[ π_θ(y|x) ‖ π_ref(y|x) ]                （式 3）
```

原文的几个细节：奖励模型通常从 π^SFT 初始化、在最后一层上加线性头输出标量；之前的工作会把奖励归一化到 E_{x,y~D}[r_φ(x,y)] = 0。KL 约束的作用是防止模型偏离奖励模型准确的分布，保持生成多样性，避免塌缩到单一高奖励回答。因为语言生成是离散的，式 3 不可微，标准做法是构造 r(x,y) = r_φ(x,y) − β(log π_θ(y|x) − log π_ref(y|x)) 再用 PPO 最大化。

### 2.2 第 4 节与附录 A.1、A.2：从式 3 到 DPO loss

逐步的文字解释和数值检查在 [core/11 第 6.1 节](../core/11-post-training-basics/README.md#61-推导每一步写出来)，这里按原文的式号把每一步列出来，方便对照原文。

**假设**：π 取遍所有分布（原文 “general non-parametric policy class”），对每个 x 单独优化；β > 0；π_ref(y|x) > 0（定理 1 需要）。

```text
max_π E_{x~D, y~π} [ r(x,y) ] − β·D_KL[ π(y|x) ‖ π_ref(y|x) ]                                  （式 11）
= max_π E_x E_{y~π} [ r(x,y) − β·log( π(y|x)/π_ref(y|x) ) ]                                     （KL 展开）
= min_π E_x E_{y~π} [ log( π(y|x)/π_ref(y|x) ) − r(x,y)/β ]                                     （除以 −β）
= min_π E_x E_{y~π} [ log( π(y|x) / ( π_ref(y|x)·exp(r(x,y)/β) / Z(x) ) ) − log Z(x) ]          （式 12，分子分母同乘 Z(x)）
= min_π E_x [ D_KL( π(y|x) ‖ π*(y|x) ) − log Z(x) ]                                             （式 13、14）
⇒ π*(y|x) = π_ref(y|x)·exp( r(x,y)/β ) / Z(x)                                                  （式 15 = 式 4）
```

Z(x) 只依赖 x 和 π_ref，不依赖 π，所以最小值由 KL 项决定；Gibbs 不等式给出 KL ≥ 0、等号当且仅当两分布相同。推论（推导）：最优值是 β·E_x[log Z(x)]，下面第 7.1 段代码验证。

```text
r(x,y) = β·log( π_r(y|x)/π_ref(y|x) ) + β·log Z(x)                                             （式 5，式 4 取对数）
p*(y_1 ≻ y_2|x) = exp(β log(π*(y_1)/π_ref(y_1)) + β log Z) / [ 同上 + exp(β log(π*(y_2)/π_ref(y_2)) + β log Z) ]   （式 17 代入式 16）
                = σ( β log(π*(y_1|x)/π_ref(y_1|x)) − β log(π*(y_2|x)/π_ref(y_2|x)) )            （式 6，exp(β log Z) 上下约掉）
L_DPO(π_θ; π_ref) = − E_D [ log σ( β log(π_θ(y_w|x)/π_ref(y_w|x)) − β log(π_θ(y_l|x)/π_ref(y_l|x)) ) ]   （式 7）
```

式 7 与式 2 形式相同，只是奖励换成了 r̂_θ。原文的说法是“用另一种参数化拟合一个隐式奖励，它的最优策略就是 π_θ 本身”；因为等价于一个重参数化的 BT 模型，它继承了 BT 最大似然在适当数据分布假设下的一致性（第 4 节，引文献 [4]）。

**为什么不直接用式 4**：即使有了 r_φ，估计 Z(x) 仍然很贵（第 4 节）；而且式 4 要奖励，手里只有偏好对。见 [core/11 第 6.2 节](../core/11-post-training-basics/README.md#62-为什么不直接用闭式解)。

![DPO 和 RLHF 的对比：上部是 RLHF 的三步，SFT 之后在偏好对上按 Bradley-Terry 训练奖励模型，再用 PPO 在线采样最大化奖励减 KL；中部是 DPO 的推导，KL 约束奖励最大化的最优策略有闭式解 π_ref · exp(r/β) / Z(x)，取对数把奖励写成 β·log(π/π_ref) + β·log Z，代入 Bradley-Terry 后 Z(x) 约掉，得到式 7 的 DPO loss；下部是 DPO 的一步流程，在离线偏好数据上只用策略和冻结的参考模型最小化 L_DPO，β 默认 0.1、学习率 1e-6，梯度权重 σ(r̂(y_l) − r̂(y_w)) 按排错的程度推，去掉它会退化成重复输出；底部是论文报告的三个任务结果，IMDb 上所有 KL 水平奖励最高，TL;DR 摘要胜率约 61% 对 PPO 57%，Anthropic HH 上与 Best of 128 相当或更好](assets/dpo-vs-rlhf.svg)

### 2.3 附录 A.3：Plackett-Luce 版本

有 K 个回答的完整排序 τ 时，用 Plackett-Luce 模型（式 18）：

```text
p*(τ | y_1..y_K, x) = Π_{k=1..K} exp(r*(x, y_τ(k))) / Σ_{j=k..K} exp(r*(x, y_τ(j)))            （式 18）
L_DPO = − E [ log Π_k exp(r̂_θ(x, y_τ(k))) / Σ_{j≥k} exp(r̂_θ(x, y_τ(j))) ]                      （式 20）
```

K = 2 时退化为 BT。每个因子分子分母都带同一个 exp(β log Z(x))，所以 Z(x) 照样抵消（式 19）。这说明 DPO 不只能吃成对数据，排序数据可以直接用。

### 2.4 第 4 节与附录 A.4：梯度

记 m = r̂_θ(x,y_w) − r̂_θ(x,y_l)，L = −log σ(m)。dL/dm = −σ(−m)，∇_θ m = β(∇log π_θ(y_w|x) − ∇log π_θ(y_l|x))，于是（第 4 节）：

```text
∇_θ L_DPO = − β · E [ σ( r̂_θ(x,y_l) − r̂_θ(x,y_w) ) · ( ∇_θ log π(y_w|x) − ∇_θ log π(y_l|x) ) ]
```

括号里是提高 y_w、降低 y_l 的似然；权重 σ(r̂(y_l) − r̂(y_w)) 是“隐式奖励把这对排错了多少”，并且已经乘了 β，体现 KL 约束的强度。权重的进一步解读（起点为 1/2、排对后趋于 0、chosen 概率为什么会一起下降）见 [core/11 第 6.3、6.4 节](../core/11-post-training-basics/README.md#63-梯度与权重项)。

**附录 A.4 的符号不一致**（推导，第 7.2 段代码验证）。v3 的式 21 把 loss 写成 −log σ(r̂(y_l) − r̂(y_w))，σ 里的符号与式 7 相反；A.4 最后一行的权重写成 σ(r̂(y_w) − r̂(y_l))，与第 4 节正文的 σ(r̂(y_l) − r̂(y_w)) 也相反（HTML 版与 PDF 一致）。以式 7 为准，正确的是第 4 节正文的写法：数值梯度与它一致，与 A.4 末式不一致。

**权重的消融**：第 4 节说去掉权重的朴素版本会让模型退化（附录表 3）。这个朴素版本就是第 6 节的 Unlikelihood 基线：最大化 log p(y_w|x)、最小化 log p(y_l|x)，unlikelihood 项带可选系数 α ∈ [0,1]。附录 C.3 说它在摘要和对话上只产生无意义回答，表 3 的样本是重复的 “when when when ...”，作者认为原因是不受约束的似然最小化。

### 2.5 第 5.1 节与附录 A.5、A.6：参数化不丢东西

- **定义 1**：r 和 r′ 等价，当且仅当 r(x,y) − r′(x,y) = f(x)。
- **引理 1**（A.5 证明）：同一等价类的奖励在 Plackett-Luce（含 BT）下诱导相同的偏好分布。证明是把 exp(f(x)) 从式 18 每个因子的分子分母约掉。原文指出这是 Plackett-Luce 族众所周知的欠定问题，所以式 2 的 MLE 通常要加可辨识性约束。
- **引理 2**（A.5 证明）：同一等价类的奖励在 KL 约束 RL 下诱导相同的最优策略。证明是 exp(f(x)/β) 在式 4 的分子和 Z(x) 中约掉。
- **定理 1**（A.6 证明）：设 π_ref(y|x) > 0、β > 0，则每个等价类都能写成 r(x,y) = β log(π(y|x)/π_ref(y|x))。构造是式 8 的投影：

```text
f(r; π_ref, β)(x,y) = r(x,y) − β·log Σ_y π_ref(y|x)·exp( r(x,y)/β )                            （式 8）
                    = β·log( π_r(y|x)/π_ref(y|x) )                                              （代入式 5）
```

- **A.6 的补充**：同一等价类的 r、r′ 经过 f 得到同一个函数（由引理 2）；**命题 1**：每个等价类里能写成这种形式的奖励唯一。反证：若 β log(π/π_ref) + f(x) = β log(π′/π_ref)，则 π·exp(f(x)/β) = π′，对 y 求和得 exp(f(x)/β) = 1，所以 f ≡ 0。
- **式 9**：DPO 在每个等价类里选的代表满足 Σ_y π_ref(y|x)·exp(r(x,y)/β) = 1，即配分函数恒为 1。作者把这概括为：对欠定的 Plackett-Luce 族加一个约束，既不缩小可表示的奖励类，又让式 4 对所有 x 都解析可算。

### 2.6 第 5.2 节：对 actor-critic 不稳定的解释

最小化 D_KL[π_θ ‖ π*]（原文写“π* is the optimal policy from Eq. 7”，按上下文应指式 4 的最优策略，这是本文的判断）经整理得到：

```text
max_{π_θ} E_{π_θ(y|x)} [ r_φ(x,y) − β·log Σ_y π_ref(y|x)·exp(r_φ(x,y)/β) − β·log( π_θ(y|x)/π_ref(y|x) ) ]   （式 10）
```

前两项合起来就是 f(r_φ, π_ref, β)。归一化项可以看作参考策略的软价值函数，它不改变最优解，但不处理它，策略梯度方差会很大。PPO 的处理办法要么学价值函数（也难优化），要么用人写回答做基线（相当于对归一化项的单样本蒙特卡洛估计）。DPO 的重参数化让奖励自带归一化，不需要基线。

### 2.7 流程、参考模型与超参数（第 4 节、附录 B）

流程两步：对每个 x 从 π_ref 采 y_1、y_2 并标注，得到离线数据集 D；在给定 π_ref、D、β 下最小化 L_DPO。实践中常复用公开偏好数据：数据由 π^SFT 采样时取 π_ref = π^SFT；没有 π^SFT 时取 π_ref = argmax_π E_{x,y_w~D}[log π(y_w|x)]，即先在 chosen 上做最大似然，减小真实参考分布与所用 π_ref 的分布偏移。

附录 B 的 PyTorch 实现输入是策略和参考模型对每条回答的整句 log 概率，核心两行：`losses = -F.logsigmoid(beta * (pi_logratios - ref_logratios))`，以及 `rewards = beta * (pi_logps - ref_logps).detach()`（隐式奖励只用于监控，不回传梯度）。

| 超参数 | 取值（附录 B） |
|---|---|
| β | 默认 0.1；TL;DR 摘要用 0.5（6.2 节说没有认真调 β，结果可能低估了 DPO） |
| batch size | 64 |
| 优化器 | RMSprop |
| 学习率 | 1e-6，前 150 步从 0 线性 warm-up |

## 3 关键实验结论

**任务与设置**（第 6 节、附录 C.1）：

- **IMDb 受控情感生成**：x 是 IMDb 影评 2–8 个 token 的前缀；真实奖励是情感分类器 `siebert/sentiment-roberta-large-english`，基座 GPT-2-large，在 IMDb 子集上 SFT 1 个 epoch；对 25000 个前缀各采 4 个回答，用真实奖励构造每个前缀 6 个偏好对。PPO 用的奖励模型从 gpt2-large 初始化、训 3 个 epoch，取验证准确率最高的检查点；作者的 PPO 实现每步用 1024 个样本。
- **Reddit TL;DR 摘要**：用 Stiennon 等收集的人类偏好；DPO、PPO、Preferred-FT 都从同一个 GPT-J SFT 模型出发。偏好数据由另一个相似训练的 SFT 模型采样。
- **Anthropic HH 单轮对话**：17 万条对话，没有现成 SFT 模型，从 Pythia-2.8B 出发，用 Preferred-FT 在 chosen 上训出参考模型再跑 DPO。
- **评测**：情感任务直接画“真实奖励 - KL”前沿，KL 是序列级的（逐 token KL 之和，脚注 3）；摘要和对话用 GPT-4（`gpt-4-0314`，附录 C.2）判对参考回答的胜率，摘要对测试集参考摘要，对话对测试集 chosen 回答，A/B 顺序随机。
- **基线**：GPT-J 零样本（摘要）、Pythia-2.8B 两样本（对话）、SFT、Preferred-FT、Unlikelihood、PPO、PPO-GT（直接用真实奖励，有 TRL 现成版和作者调过的版本）、Best of N（从 SFT 或 Preferred-FT 采 N 个、用奖励模型挑最高分）。

**结论**：

- **奖励 - KL 前沿**（6.1 节、图 2 左）。扫超参数：PPO 的 target KL ∈ {3, 6, 9, 12}，DPO 的 β ∈ {0.05, 0.1, 1, 5}，Unlikelihood 的 α ∈ {0.05, 0.1, 0.5, 1}，Preferred-FT 换随机种子，共 22 次运行，每 100 步评一次直到收敛。论文报告 DPO 在所有 KL 水平上奖励最高，严格优于 PPO，也优于 PPO-GT。DPO 和 PPO 优化同一个目标，所以这是“优化得更有效”的证据。
- **摘要**（6.2 节、图 2 右）。论文报告温度 0 时 DPO 胜率约 61%，PPO 在其最佳温度 0 时为 57%；DPO 的最高胜率也高于 Best of N。DPO 对采样温度更稳健，PPO 在高温下会退化到基座 GPT-J 的水平；Preferred-FT 相对 SFT 没有明显提升。人工评测中，DPO（温度 0.25）的样本在 58% 的比较中胜过 PPO（温度 0）。
- **对话**（6.2 节、图 3）。DPO 是唯一超过测试集 chosen 回答的计算高效方法，与 Best of 128 相当或更好；Best of N 在 N = 128 处饱和（附录 D.1、图 4）。作者试过一个公开的 PPO-HH 模型，找不到比基座 Pythia-2.8B 更好的 prompt 或温度，所以把 Best of 128 当作 PPO 水平的粗略代理。DPO 较快收敛到最佳性能，训练过程中提升比较稳定（图 3 右）。
- **分布外泛化**（6.3 节、表 1）。TL;DR 上训练的策略在 CNN/DailyMail 上测，对参考摘要的 GPT-4 胜率：论文报告 DPO 0.36（温度 0）、0.31（温度 0.25），PPO 0.26、0.23；PPO 还额外用了无标注的 TL;DR prompt。
- **GPT-4 评委与人类的一致性**（6.4 节、表 2）。GPT-4 (S) 只问哪个摘要更好，GPT-4 (C) 还要求简洁；作者发现 (S) 下 GPT-4 比人更偏好更长、更重复的摘要。三组比较（DPO 温度 0.25、SFT 温度 0.25、PPO 温度 1.0，都对 PPO 温度 0）中，GPT-4 与人的一致率和人与人之间相当（例如 DPO 组：GPT-4 (C) 与人 67%，人与人 65%），主实验采用 (C)。这是评委冗长偏差的早期实证，见 [evaluation/02 LLM-as-Judge](../tracks/evaluation/02-llm-as-judge/README.md)。

## 4 局限与后续工作

论文第 7 节自己提出的问题：

- 与显式奖励相比，DPO 策略的分布外泛化如何；能否用 DPO 策略自标注来利用无标签 prompt（PPO 能用，DPO 目前没用）。
- 直接偏好优化下 reward over-optimization 怎么表现，图 3 右后期的轻微下降是不是一个例子。
- 只做到 6B 参数；GPT-4 算出的胜率受 prompt 影响，如何从自动评委得到高质量判断有待研究。

从推导本身还能读出的限制（推导，配合第 7 节代码）：式 4 到式 7 只在“π 可以是任意分布、数据来自 π_ref、偏好服从 BT”下精确成立；数据只覆盖少数回答时，loss 对数据外回答的概率没有约束。偏好接近确定时，BT 要求奖励差趋于无穷，β 的约束失效。

后续工作针对的问题（详见 [training/02 第 2 节](../tracks/training/02-preference-optimization/README.md#2-先回顾dpo-的几个固有问题)）：

| 问题 | 代表工作 |
|---|---|
| 偏好确定时 margin 会被推到无穷，β 的约束失效 | IPO |
| 要成对数据 | KTO |
| 序列对数概率随长度累积，带来长度偏差；还要参考模型 | SimPO |
| SFT 和偏好要分两步 | ORPO |
| chosen 的对数概率也一起下降 | DPO-Positive（Smaug） |
| 离线数据受采样分布限制 | 在线 DPO、迭代 DPO |

DeepSeekMath 的统一范式把 DPO 看作离线、规则或人类偏好奖励、梯度系数由隐式奖励差决定的一种方法，见 [02 DeepSeekMath](02-deepseekmath-grpo.md)。什么时候该从 DPO 换到 RL，见 [training/02 第 6 节](../tracks/training/02-preference-optimization/README.md#6-什么时候从-dpo-换到-rl)。

## 5 面试常见追问

1. 从式 3 推出式 4 的关键一步是什么？→ 把 KL 展开、除以 −β，再在分母上乘除 Z(x)，目标变成 D_KL(π‖π*) − log Z(x)；Z 与 π 无关，Gibbs 不等式给出最优解 π*。前提是 π 在所有分布里取（非参数），对每个 x 分开优化。
2. Z(x) 在哪一步消掉？→ 式 5 把奖励写成 β log(π/π_ref) + β log Z(x)，代入 BT（或 Plackett-Luce）后，同一 x 下所有回答共用 β log Z(x)，分子分母约掉。
3. 为什么说“语言模型其实是一个奖励模型”？→ r̂ = β log(π_θ/π_ref) 完全由策略决定，式 7 就是对它做 BT 最大似然。定理 1 和命题 1 说明每个奖励等价类恰好有一个这种形式的代表，即配分函数为 1 的那个（式 9）。
4. 少了 β log Z(x) 的隐式奖励为什么不影响结果？→ 引理 1：差一个 f(x) 的奖励给出相同偏好分布；引理 2：给出相同最优策略。所以只需恢复等价类里任意一个奖励。
5. β 的作用？→ 来自 KL 系数，也是隐式奖励的尺度。β 大，最优策略贴近 π_ref；β 小，可偏离更远，β → 0 时集中到最高奖励回答。论文默认 0.1，摘要 0.5，情感实验扫了 {0.05, 0.1, 1, 5}。
6. DPO 梯度与 Unlikelihood 的区别？→ 多了权重 σ(r̂(y_l) − r̂(y_w))，已排对的对几乎不再更新。Unlikelihood 没有这个权重，压低 y_l 的梯度不衰减，论文附录表 3 中生成退化成重复词。
7. 附录 A.4 的梯度和正文一样吗？→ 不一样，A.4 的式 21 和末式符号与式 7 不一致；以第 4 节正文为准，数值梯度可以验证。
8. 参考模型为什么一般用 SFT 模型？→ 推导假设数据来自 π_ref；偏好数据通常从 SFT 采样。没有 SFT 模型时论文先在 chosen 上做最大似然（HH 实验就是这么做的）。
9. 5.2 节怎么解释 PPO 不稳定？→ 改写后奖励里多了归一化项 β log Σ π_ref exp(r_φ/β)，即参考策略的软价值函数；不处理它方差大，学价值函数又难；DPO 的奖励自带归一化。
10. DPO 离线有什么后果？→ 只在已有偏好对上学，不探索；策略离数据分布越远越受限，loss 也不约束数据外回答。在线或迭代 DPO 用当前策略重新采样标注来缓解。
11. 论文用什么评，评委有什么问题？→ 情感任务用真实奖励画前沿；摘要和对话用 GPT-4 胜率，并做了人工一致性验证；简单 prompt 下 GPT-4 偏好长摘要，所以加了“简洁”要求。

## 6 读原文时重点看哪里

- **图 1**：RLHF 和 DPO 的流程对比。
- **第 3 节，式 1 到式 3**：BT 模型、奖励 loss、KL 约束目标，以及 PPO 实际用的奖励构造。
- **第 4 节，式 4 到式 7 和梯度**：推导主线；梯度以这里的符号为准。
- **5.1 节，式 8、式 9**：等价类、引理、定理 1 和投影算子。
- **5.2 节、式 10**：用同一框架解释 actor-critic 的不稳定。
- **6.1 节、图 2**：超参数扫描范围和奖励 - KL 前沿。
- **6.4 节、表 2**：GPT-4 评委与人类一致性。
- **第 7 节**：局限与未来工作。
- **附录 A.1 到 A.6**：式 11 到式 20 的完整推导；A.3 的 Plackett-Luce 版本；A.4 注意符号；A.6 的命题 1。
- **附录 B**：PyTorch 实现和默认超参数。
- **附录 C.1、C.3、D.1**：情感实验细节、Unlikelihood 退化样本（表 3）、Best of N 随 N 的变化（图 4）。

## 7 最小复现

三段代码都在单个 prompt、回答空间离散（5 或 6 个回答）的表格策略上做，π 直接用 softmax(θ) 参数化，所以“任意分布”这个假设成立；不涉及 token 级分解和神经网络。

### 7.1 闭式最优解、等价类与 Plackett-Luce

验证附录 A.1 的结论（梯度上升直接优化式 11，收敛到式 4 的 π*，最优值为 β log Z），式 5，引理 2、式 8 和式 9，命题 1 的唯一性，以及 A.3 中 Z(x) 在 Plackett-Luce 下抵消。

```python
import numpy as np

rng = np.random.default_rng(1)
Y, beta = 6, 0.3                                    # 单个 prompt，6 种回答；π 是任意分布（附录 A.1 的非参数策略类）
pi_ref = rng.dirichlet(np.ones(Y))
r = rng.normal(size=Y)
logsumexp = lambda z: z.max() + np.log(np.exp(z - z.max()).sum())

def J(theta):
    """式 11：E_π[r] − β·KL(π‖π_ref)，π = softmax(θ)"""
    pi = np.exp(theta - logsumexp(theta))
    return pi @ r - beta * pi @ np.log(pi / pi_ref)

# 1) 不用闭式解，直接对 θ 做梯度上升。∂J/∂θ = π ⊙ (A − E_π[A])，A = r − β·log(π/π_ref) − β
theta = np.zeros(Y)
for _ in range(20000):
    pi = np.exp(theta - logsumexp(theta))
    A = r - beta * np.log(pi / pi_ref) - beta
    theta += 0.5 * pi * (A - pi @ A)
pi_num = np.exp(theta - logsumexp(theta))

# 式 4 / 式 15 的闭式解
logZ = logsumexp(np.log(pi_ref) + r / beta)
pi_star = pi_ref * np.exp(r / beta - logZ)
assert np.allclose(pi_num, pi_star, atol=1e-8)
assert np.isclose(J(np.log(pi_star)), beta * logZ)          # 式 14：最优值 = β·log Z(x)

# 2) 式 5：r = β·log(π*/π_ref) + β·log Z
assert np.allclose(r, beta * np.log(pi_star / pi_ref) + beta * logZ)

# 3) 引理 2：r' = r + f(x) 的最优策略相同；式 8 的投影 f(r) = r − β·log Z 对整个等价类给出同一个代表
proj = lambda rr: rr - beta * logsumexp(np.log(pi_ref) + rr / beta)
r2 = r + 4.2
pi_star2 = pi_ref * np.exp(r2 / beta - logsumexp(np.log(pi_ref) + r2 / beta))
assert np.allclose(pi_star, pi_star2) and np.allclose(proj(r), proj(r2))
# 式 9：投影后的奖励满足 Σ_y π_ref·exp(r/β) = 1，且就是 β·log(π*/π_ref)
assert np.isclose(np.sum(pi_ref * np.exp(proj(r) / beta)), 1)
assert np.allclose(proj(r), beta * np.log(pi_star / pi_ref))

# 4) 命题 1：等价类里能写成 β·log(π/π_ref) 的奖励唯一。r + c 要写成这种形式，需要 Σ π_ref·exp((r+c)/β) = 1，只有 c = 0
for c in [-1.0, -0.1, 0.1, 1.0]:
    assert not np.isclose(np.sum(pi_ref * np.exp((proj(r) + c) / beta)), 1)

# 5) Plackett-Luce（式 18、19）：K 个回答的排序概率里 Z(x) 抵消；K = 2 时退化成 Bradley-Terry
def pl(rew, tau):
    s = rew[tau]
    return np.prod([np.exp(s[k] - logsumexp(s[k:])) for k in range(len(s))])
tau = rng.permutation(Y)
r_hat = beta * np.log(pi_star / pi_ref)                      # 少了 β·log Z 的隐式奖励
assert np.isclose(pl(r, tau), pl(r_hat, tau))
assert np.isclose(pl(r, np.array([0, 1])), 1 / (1 + np.exp(r[1] - r[0])))
print("π* =", np.round(pi_star, 4))
print("max J =", round(J(np.log(pi_star)), 6), " β·log Z =", round(beta * logZ, 6))
```

输出：
```text
π* = [0.3091 0.0432 0.5949 0.0167 0.0296 0.0064]
max J = 0.294027  β·log Z = 0.294027
```

### 7.2 梯度：解析式对数值梯度，以及权重的作用

验证第 4 节的梯度公式与有限差分一致、A.4 末式的权重符号对不上数值梯度；再在一个偏好对上对比 DPO 与 Unlikelihood：后者把 log π(y_l) 一直往下压，步长不衰减。

```python
import numpy as np

rng = np.random.default_rng(0)
Y, beta = 5, 0.1
sig = lambda z: 1 / (1 + np.exp(-z))
logsoftmax = lambda t: t - (t.max() + np.log(np.exp(t - t.max()).sum()))
log_ref = logsoftmax(rng.normal(size=Y))           # 单个 prompt 的表格策略：θ 就是 5 个回答的 logits
pairs = [(0, 1), (2, 3), (4, 0), (1, 3)]           # (y_w, y_l) 下标，一个 batch

def loss(theta):
    """式 7，一个 batch 的平均"""
    lp = logsoftmax(theta)
    m = np.array([beta * ((lp[w] - log_ref[w]) - (lp[l] - log_ref[l])) for w, l in pairs])
    return np.mean(np.logaddexp(0, -m))

def grad(theta):
    """附录 A.4 的最终式：−β·σ(r̂(y_l) − r̂(y_w))·(∇log π(y_w) − ∇log π(y_l))"""
    lp = logsoftmax(theta); pi = np.exp(lp)
    r_hat = beta * (lp - log_ref)
    g = np.zeros(Y)
    for w, l in pairs:
        dlogp = lambda y: np.eye(Y)[y] - pi        # ∇_θ log softmax(θ)_y
        g += -beta * sig(r_hat[l] - r_hat[w]) * (dlogp(w) - dlogp(l))
    return g / len(pairs)

theta = log_ref + rng.normal(0, 2, Y)
h = 1e-6
num = np.array([(loss(theta + h * e) - loss(theta - h * e)) / (2 * h) for e in np.eye(Y)])
assert np.allclose(num, grad(theta), atol=1e-9)
assert np.isclose(loss(log_ref), np.log(2))        # π_θ = π_ref 时 loss = log 2

# 附录 A.4 最终式把权重写成 σ(r̂(y_w) − r̂(y_l))；换成它，数值梯度对不上
def grad_a4(theta):
    lp = logsoftmax(theta); pi = np.exp(lp); r_hat = beta * (lp - log_ref)
    dlogp = lambda y: np.eye(Y)[y] - pi
    return sum(-beta * sig(r_hat[w] - r_hat[l]) * (dlogp(w) - dlogp(l)) for w, l in pairs) / len(pairs)
assert not np.allclose(num, grad_a4(theta), atol=1e-4)

# 权重的作用：单个偏好对 (y_w, y_l) = (0, 1)，硬标签，对比 DPO 与 C.3 的 Unlikelihood（−log π(y_w) + α·log π(y_l)）
def train(kind, steps=3000, lr=1.0, alpha=1.0):
    th = log_ref.copy()
    for _ in range(steps):
        lp = logsoftmax(th); pi = np.exp(lp)
        d = (np.eye(Y)[0] - pi) - (np.eye(Y)[1] - pi) * (alpha if kind == "ul" else 1)
        if kind == "dpo":
            rh = beta * (lp - log_ref)
            d = beta * sig(rh[1] - rh[0]) * d
        th += lr * d                               # 梯度下降 = 沿 −∇L 走
    lp = logsoftmax(th)
    return lp, np.linalg.norm(d)

lp_dpo, g_dpo = train("dpo")
lp_ul, g_ul = train("ul")
# Unlikelihood：log π(y_l) 一直被往下压，梯度不衰减（这个目标没有下界）
assert lp_ul[1] < -1000 and g_ul > 1.0
# DPO：排对之后权重 σ(−m) 变小，更新自动减速；y_l 的概率仍有限
assert g_dpo < 1e-2 and lp_dpo[1] > -200
print("grad check max err =", f"{np.abs(num - grad(theta)).max():.2e}")
print("DPO: log π(y_l) =", round(lp_dpo[1], 2), " |step| =", f"{g_dpo:.2e}")
print("UL : log π(y_l) =", round(lp_ul[1], 2), " |step| =", round(g_ul, 3))
```

输出：
```text
grad check max err = 5.52e-11
DPO: log π(y_l) = -40.69  |step| = 2.44e-03
UL : log π(y_l) = -6000.26  |step| = 1.414
```

### 7.3 总体上的 DPO 恰好恢复 π*

假设无穷多数据：偏好对 (y_1, y_2) 从 π_ref × π_ref 采，标签按真实奖励的 BT 概率给出（式 1）。在这个总体期望上最小化式 7，得到的策略应与式 4 的 π* 一致（推导：BT 交叉熵在 r̂ 差等于 r* 差时最小，再由式 9 的归一化确定唯一代表）。不同 β 下也检查 β 越大、离 π_ref 越近。

```python
import numpy as np

rng = np.random.default_rng(2)
Y = 5
sig = lambda z: 1 / (1 + np.exp(-z))
logsoftmax = lambda t: t - (t.max() + np.log(np.exp(t - t.max()).sum()))
log_ref = logsoftmax(rng.normal(size=Y))
r_true = rng.normal(size=Y)                         # 真实奖励 r*，训练时拿不到

def dpo_on_population(beta, steps=20000, lr=2.0):
    """偏好对 (y1, y2) ~ π_ref × π_ref，标签按式 1 的 BT 概率给出。
    直接最小化总体期望下的式 7（等价于无穷多条数据）。"""
    pref = np.exp(log_ref)
    P = sig(r_true[:, None] - r_true[None, :])     # P[i, j] = p*(y_i ≻ y_j)
    Wt = pref[:, None] * pref[None, :]             # 这一对被采到的概率
    th = log_ref.copy()
    for _ in range(steps):
        lp = logsoftmax(th); pi = np.exp(lp)
        rh = beta * (lp - log_ref)
        D = rh[:, None] - rh[None, :]              # r̂(y_i) − r̂(y_j)
        # 对 r̂ 的梯度：BT 交叉熵 −P·log σ(D) − (1−P)·log σ(−D) 对 D 求导 = σ(D) − P
        G = Wt * (sig(D) - P)
        g_rh = G.sum(1) - G.sum(0)                 # 对每个 r̂(y_i) 的梯度
        g_lp = beta * g_rh
        th -= lr * (g_lp - pi * g_lp.sum())        # 链式法则穿过 log_softmax
    return np.exp(logsoftmax(th))

for beta in [0.5, 1.0, 2.0]:
    pi_dpo = dpo_on_population(beta)
    pi_star = np.exp(log_ref + r_true / beta); pi_star /= pi_star.sum()   # 式 4
    assert np.allclose(pi_dpo, pi_star, atol=1e-4), (beta, pi_dpo, pi_star)
    kl = np.sum(pi_dpo * np.log(pi_dpo / np.exp(log_ref)))
    print(f"β={beta}: max|π_DPO − π*| = {np.abs(pi_dpo - pi_star).max():.1e}, KL(π‖π_ref) = {kl:.4f}")
```

输出：
```text
β=0.5: max|π_DPO − π*| = 1.7e-15, KL(π‖π_ref) = 0.9918
β=1.0: max|π_DPO − π*| = 6.4e-16, KL(π‖π_ref) = 0.2968
β=2.0: max|π_DPO − π*| = 1.5e-16, KL(π‖π_ref) = 0.0665
```

β 越小，KL(π‖π_ref) 越大，与追问 5 一致。这里每对回答都被采到的概率都大于 0；数据只覆盖部分回答时，loss 不再唯一确定 π，这对应上面第 4 节局限里的“数据外回答没有约束”。

## 8 资料

- Rafailov 等，[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)，arXiv 2305.18290，v1 2023-05-29，v3 2024-07-29（NeurIPS 2023）。核对用 [v3 PDF](https://arxiv.org/pdf/2305.18290v3) 与 [v3 HTML](https://arxiv.org/html/2305.18290v3)，2026-11-30 打开。
- 知识章：[core/11 第 6 节](../core/11-post-training-basics/README.md#6-dpo从-rlhf-目标推出分类-loss)（推导、梯度、chosen 概率下降）；[training/02](../tracks/training/02-preference-optimization/README.md)（变体、长度偏差、在线与离线）。
