# 12 投机解码：用小模型猜、大模型验

> 论文：Fast Inference from Transformers via Speculative Decoding
> 作者：Yaniv Leviathan、Matan Kalman（两人为共同一作）、Yossi Matias（Google Research）
> arXiv：[2211.17192](https://arxiv.org/abs/2211.17192)，v1 2022-11-30（采用 v2，2023-05-18，ICML 2023 版）
> 相关章节：[inference/03 投机解码](../domains/inference/speculative-decoding/README.md)、[inference/05 Agent 服务](../domains/inference/agent-serving/README.md)

## 1 怎样减少目标模型的串行前向次数

设一个小模型能以很低的代价提出若干候选 token，目标模型一次并行计算各位置的条件分布。能否保留原有采样分布，取决于接受和拒绝时的概率规则。能否缩短等待，则取决于一次验证能交付多少 token 以及草稿的代价。

Chen 等的独立工作采用了相反的符号约定。这里沿用 Leviathan 等的记号，`p` 表示目标模型，`q` 表示草稿模型。两篇论文的算法和实验设置见第 2.11 节与第 3 节。

## 2 接受规则、修正分布与成本模型

### 2.0 符号表

| 符号 | 含义（论文原文的定义位置） |
|---|---|
| `M_p`、`p(x)` | 目标模型，及它在前缀 `x_<t` 下的下一个 token 分布 `p(x_t \| x_<t)`（2.1 节；脚注 1 约定前缀清楚时省略） |
| `M_q`、`q(x)` | 草稿模型（论文叫 approximation model）及其分布 |
| `γ ∈ Z+` | 每轮草稿猜的 token 数（2.1 节，取值见 3.5 节） |
| `β` | 给定前缀时，`x ~ q` 被投机采样接受的概率（定义 3.1） |
| `α = E(β)` | 接受率的期望，假设各位置的 β 独立同分布（3.1 节） |
| `D_LK` | 论文定义的散度（定义 3.2） |
| `c` | 草稿跑一次的时间 / 目标跑一次的时间（定义 3.7） |
| `ĉ` | 草稿每 token 运算量 / 目标每 token 运算量（定义 3.10） |
| `l` | 宽容度，`l ∈ [0, 1]`（附录 A.5） |

### 2.1 总览（2.1 节）

草稿模型 `M_q` 逐个生成 γ 个候选，并保留对应的草稿分布。目标模型 `M_p` 并行计算这些位置及下一个位置的目标分布。沿候选前缀顺序检验，第一次拒绝时从修正分布采一个 token，全部接受时从额外的目标分布采一个 token。忽略提前结束，一轮至少产出 1 个、最多 γ+1 个 token。目标模型的调用次数下降，实际耗时还需计入草稿和验证成本。

图 1 是在 lm1b 上训练的 97M GPT 式目标模型配 6M 草稿：一个 38 token 的句子只串行调用了 9 次目标模型，生成它的概率不变。

### 2.2 统一采样方式（2.2 节）

argmax、top-k、nucleus、温度在实现里通常在 logits 层分别处理，但都能写成“从调整后的分布标准采样”。例如 argmax 等于把非最大值置零再归一化。所以后文的 `p`、`q` 都指调整后的分布。论文实验里，草稿和目标始终用同一种调整（3.6 节、第 6 节）。

### 2.3 投机采样（2.3 节）与一轮流程（算法 1）

![投机解码一轮：草稿猜 4 个，目标模型一次前向验证，前两个接受、第三个拒绝后从修正分布补一个](assets/spec-decoding-round.svg)

单个 token 的规则：从 q 采 x；若 `q(x) ≤ p(x)` 接受，否则以概率 `1 − p(x)/q(x)` 拒绝；拒绝后从 `p'(x) = norm(max(0, p(x) − q(x)))` 重新采。2.3 节先讲 γ = 1 的情形：采 `x_1 ~ q`，同时并行跑 `M_p(prefix)` 和投机的 `M_p(prefix + [x_1])`；`x_1` 被拒就丢掉第二个计算并重采 `x_1`，被接受就两个 token 都留下。算法 1 把它推广到一次 1 到 γ+1 个 token：

```
for i = 1..γ:                                   # 草稿模型自回归猜 γ 个
    q_i(x) ← M_q(prefix + [x_1, …, x_{i−1}]);  x_i ~ q_i(x)

p_1(x), …, p_{γ+1}(x) ← M_p(prefix), …, M_p(prefix + [x_1, …, x_γ])    # 目标模型并行算 γ+1 个位置

r_1, …, r_γ ~ U(0, 1)
n ← min( {i − 1 | 1 ≤ i ≤ γ, r_i > p_i(x_i)/q_i(x_i)} ∪ {γ} )         # 接受的个数

p'(x) ← p_{n+1}(x)
if n < γ:  p'(x) ← norm(max(0, p_{n+1}(x) − q_{n+1}(x)))                # 有拒绝时用修正分布
t ~ p'(x)
return prefix + [x_1, …, x_n, t]
```

按第一个拒绝位置决定保留多少候选。全部接受时 n = γ，额外的 `p_{γ+1}` 已在目标前向中计算，可以据此采样下一项。

### 2.4 正确性（附录 A.1）

附录 A.1 的证明只针对单个 token。先说明修正分布的归一化常数：

```
p'(x) = (p(x) − min(q(x), p(x))) / Σ_x' (p(x') − min(q(x'), p(x')))  =  (p(x) − min(q(x), p(x))) / (1 − β)
```

分母等于 1 − β，论文说这由引理 3.3 和定理 3.5 直接得到（Σ p = 1，Σ min = β）。然后把输出 x' 拆成两条路径：

```
P(x = x') = P(接受, x = x') + P(拒绝, x = x')
P(接受, x = x') = q(x') · min(1, p(x')/q(x')) = min(q(x'), p(x'))
P(拒绝, x = x') = (1 − β) · p'(x')            = p(x') − min(q(x'), p(x'))
P(x = x')       = min(p(x'), q(x')) + p(x') − min(p(x'), q(x')) = p(x')
```

第三行用到的关键事实是：拒绝的总概率是 1 − β，修正分布不依赖被拒的是哪个草稿 token。论文没有单独写整段序列的归纳证明；按位置归纳、为什么第一次拒绝后要丢掉后面的猜测，见知识章 [第 3.3 节](../domains/inference/speculative-decoding/README.md#33-推广到整段序列)。本文第 6 节代码 1 用 100 万轮模拟检验这个结论。

**和普通拒绝采样的比较（附录 A.2）**：普通拒绝采样取 `M = max_x p(x)/q(x)`，以 `r < p(x)/(M q(x))` 接受，否则回到第一步重来。论文比较的是它的“只做一次”版本：失败就直接从未修正的 p 采。它的接受概率是

```
E_{x~q} [p(x)/(M q(x))] = Σ_x p(x) · min_x' q(x')/p(x')  ≤  Σ_x p(x) · min(1, q(x)/p(x)) = Σ_x min(p(x), q(x)) = α
```

可能比投机采样低得多。

### 2.5 一轮产出多少 token（3.1 节，式 1）

定义 3.1 的 β 依赖前缀，`E(β)` 衡量 `M_q` 近似 `M_p` 的程度。做简化假设“各位置的 β 独立同分布”，记 `α = E(β)`，一轮产出的 token 数 N 是成功概率 1 − α、上限 γ+1 的截断几何变量（论文原话：capped geometric variable）：

```
P(N ≥ k+1) = α^k   (k = 0..γ)   ⇒   E(N) = Σ_{k=0..γ} α^k = (1 − α^(γ+1)) / (1 − α)      （式 1）
```

E(N) 包含修正 token 或 bonus token，被接受的草稿数是 E(N) − 1。逐步推导和“接受长度”两种口径见知识章 [第 4.1 节](../domains/inference/speculative-decoding/README.md#41-期望接受长度的推导)。图 2 画的是 γ = 1、3、5、7、∞ 时 E(N) 随 α 的曲线。i.i.d. 是近似：β 在相邻位置相关时式 1 会偏，本文第 6 节代码 3 给出一个反例。

### 2.6 计算 α（3.2 节）

```
定义 3.2：D_LK(p, q) = Σ_x |p(x) − M(x)| = Σ_x |q(x) − M(x)|,   M(x) = (p(x) + q(x)) / 2
引理 3.3：D_LK(p, q) = 1 − Σ_x min(p(x), q(x))
证明：    Σ |p − M| = Σ |p − q| / 2 = 1 − Σ (p + q − |p − q|) / 2 = 1 − Σ min(p, q)
推论 3.4：D_LK 是 [0, 1] 内的对称散度；D_LK = 0 ⇔ p = q；D_LK = 1 ⇔ p、q 支撑集不相交
定理 3.5：β = 1 − D_LK(p, q)
证明：    β = E_{x~q} [q ≤ p 时取 1，否则 p/q] = E_{x~q} min(1, p/q) = Σ_x min(p(x), q(x))
推论 3.6：α = 1 − E(D_LK(p, q)) = E(min(p, q))
```

证明第二个等号用了 `min(a, b) = (a + b − |a − b|)/2`。`D_LK` 就是总变差距离 `½ Σ |p − q|`，知识章 [第 3.2 节](../domains/inference/speculative-decoding/README.md#32-证明单个位置的输出分布等于-p) 末尾也指出了这一点。

### 2.7 墙钟加速（3.3 节）

定理 3.8 假设验证 γ+1 个位置的时间等于常规单步时间。若 α = 1，应直接取 E(N) = γ + 1。若实际验证耗时为普通单步的 v 倍，对应的吞吐比为 E(N)/(γc + v)。

```
定义 3.7：c = M_q 跑一次的时间 / M_p 跑一次的时间
定理 3.8：期望墙钟加速 = (1 − α^(γ+1)) / ((1 − α)(γc + 1))
证明：    一轮耗时 Tcγ + T，产出式 1 那么多 token
          每 token 期望耗时 = (cγ + 1)(1 − α) / (1 − α^(γ+1)) · T，普通解码每 token 耗时 T，相除即得
推论 3.9：若 α > c，存在能加速的 γ，且加速至少为 (1 + α)/(1 + c)
```

c 和 α 不同：α 是模型和任务的固有性质，c 取决于硬件和软件实现。论文 3.3 节说实验里草稿比目标小约两个数量级，c 一直小于 0.05，常常接近 0。这句和原文自己的附录表 4 矛盾：T5-large 草稿的 c 是 0.11（见第 3 节的表），小于 0.05 只对 T5-small、T5-base 成立，属于原文自相矛盾。脚注说定理 3.8 假设生成足够长：目标模型至少跑一次，加速不会超过生成的 token 数。

推论 3.9 的证明在原文只有一句：“若 γ 能加速，任何 0 < γ* < γ 也能加速”，所以只需检查 γ = 1，代入得 `(1 − α²)/((1 − α)(c + 1)) = (1 + α)/(1 + c)`。补上中间一步（推导，代码 2 验证）：

```
S(γ) > 1  ⇔  1 + α + … + α^γ > 1 + γc  ⇔  (α + α² + … + α^γ) / γ > c
```

左边是递减数列 α, α², … 的前 γ 项平均，随 γ 不增。所以对 γ 成立就对更小的 γ 成立，γ = 1 时条件就是 α > c。

### 2.8 运算量与访存（3.4 节）

```
定义 3.10：ĉ = M_q 每 token 运算量 / M_p 每 token 运算量
定理 3.11：总运算量的期望增长倍数 = (1 − α)(γĉ + γ + 1) / (1 − α^(γ+1))
证明：     一轮运算量 T̂ĉγ + T̂(γ + 1)（γ 次草稿，γ+1 个并行的目标位置），除以式 1 和 T̂
```

接受时并发是“免费”的（脚注 3：忽略 `M_q` 的成本），拒绝时计算浪费。论文还指出，对 Transformer 解码器，算法 1 的总运算量（不算草稿）不超过同尺寸编码器跑一次。访存方向相反：目标模型的权重和 KV Cache 每轮读一次，读取次数按式 1 的倍数缩小。表 1、图 4 在 c = ĉ = 0 下画出速度和运算量的取舍，知识章 [第 4.4 节](../domains/inference/speculative-decoding/README.md#44-实现公式论文表格与最优-γ) 的代码逐行复核过表 1。

### 2.9 选 γ（3.5 节）

给定 c、α，并假设算力足够，最优 γ 就是让定理 3.8 最大的整数，数值求解，见图 3（c = 0.01、0.02、0.05、0.1 四条曲线，纵轴到 24）。论文没给闭式条件。知识章 [第 4.3 节](../domains/inference/speculative-decoding/README.md#43-最优-γ-的边际条件) 推了边际条件 `α^(γ+1)/E(γ) > c/(1 + γc)` 并证明 S(γ) 单峰，这里只用结论。

### 2.10 草稿模型（3.6 节）

- 任何 `M_q` 都保证输出分布不变（附录 A.1）。论文只测了与目标同架构、同一种分布调整的现成小模型；草稿比目标小约两个数量级时 α 和 c 平衡最好。
- **可忽略成本的草稿**（c ≈ 0）：加速为 `(1 − α^(γ+1))/(1 − α)`，上界 `1/(1 − α)`，γ 大时逼近。n-gram 查表也有非零的 α；英译德上 bigram 的 α ≈ 0.2，γ = 3 时 1.25 倍。
- 在可能重复长序列的场景（摘要、和用户反复改写的对话，脚注 5 举例“把这个故事重写但改结局”“让这个函数再做 X”），从上下文复制匹配前缀的草稿可能 α 很高，而且没有参数，部署更简单。
- 非自回归模型（Stern 等 2018）也能当草稿，只调用一次而不是自回归循环。
- 理论上的极端例子：随机挑 token 的草稿，对任何 `M_p` 都保证有一点（很小的）加速。
- **动态 γ**：β 不是常数，按预测的 β 调 γ 还能更快。假设有 oracle 告诉 γ，`E(# generated tokens) = 1/(1 − α)`；论文说在典型 c、α 和无限算力下，加速最多比固定 γ 高约 60%。脚注 4：这个界假设仍用 `M_p` 验证 oracle 的预测，不验证会更快。论文没写 oracle 版本的墙钟式子；按定理 3.8 的记账，oracle 每轮期望调草稿 α/(1 − α) 次，加速为 `1/(1 − α + cα)`（推导）。代码 3 用它扫 α ∈ [0.5, 0.99]、c ∈ {0.01, 0.02, 0.05, 0.1}，最大提升 57%，和“约 60%”一致。

### 2.11 Chen 等的对照

Chen 等的算法 2 与算法 1 等价，但**记号相反**：`q` 是目标模型，`p` 是草稿模型，接受条件写成 `r < min(1, q(x̃)/p(x̃))`，拒绝后从 `(q − p)+` 归一化后采，lookahead 记作 K。读两篇时先换记号。它的定理 1（Modified Rejection Sampling recovers the target distribution）证的是同一件事。它把“K 小时打分和采 1 个 token 一样快”拆成线性层、注意力读 KV、张量并行 all-reduce 三部分来论证，知识章 [第 2 节](../domains/inference/speculative-decoding/README.md#2-基本流程) 已转述。

## 3 草稿规模和端到端延迟

**墙钟加速（4.1 节、表 2）**：标准 encoder-decoder T5 v1.1，两个 T5 论文里的任务：WMT 英译德（EnDe）和 CNN/DM 摘要（原文笔误为 CCN/DM），都是微调后的现成 checkpoint。目标 T5-XXL（11B），草稿 T5-large（800M）、T5-base（250M）、T5-small（77M）。单张 TPU-v4，batch 为 1，温度 0（argmax）和温度 1（标准采样），对比 T5X 代码库里的实现。

| 任务 | 温度 | 草稿 | γ | α | 加速 | 附录表 4 的 c | 表 4 理论值 |
|---|---|---|---|---|---|---|---|
| EnDe | 0 | small / base / large | 7 / 7 / 7 | 0.75 / 0.80 / 0.82 | 3.4 / 2.8 / 1.7 | 0.02 / 0.04 / 0.11 | 3.2 / 3.3 / 2.5 |
| EnDe | 1 | small / base / large | 7 / 5 / 3 | 0.62 / 0.68 / 0.71 | 2.6 / 2.4 / 1.4 | 0.02 / 0.04 / 0.11 | 2.3 / 2.4 / 2.0 |
| CNNDM | 0 | small / base / large | 5 / 5 / 3 | 0.65 / 0.73 / 0.74 | 3.1 / 3.0 / 2.2 | 0.02 / 0.04 / 0.11 | 2.4 / 2.6 / 2.0 |
| CNNDM | 1 | small / base / large | 5 / 3 / 3 | 0.53 / 0.55 / 0.56 | 2.3 / 2.2 / 1.7 | 0.02 / 0.04 / 0.11 | 1.9 / 1.8 / 1.6 |

读法：草稿越大 α 越高，但 c 从 0.02 涨到 0.11，T5-large 反而最慢；T5-small 每组都最快。温度 0 时 α 和加速都更高。附录 A.3 说 c 是从 profiler trace 估的，理论与实测的较大差异来自两点：实现和基线之间的优化差别，β 独立同分布只是近似。表 4 的理论列由定理 3.8 算出，知识章 [第 4.4 节](../domains/inference/speculative-decoding/README.md#44-实现公式论文表格与最优-γ) 的代码复核过。实测高于理论的是 CNNDM 全部 6 行和 EnDe 的 T5-small 2 行，低于理论最多的是 EnDe、T5-large、温度 0（1.7 对 2.5）。

**α 的经验值（4.2 节、表 3）**：只在 T5 上实现了算法，但在更多组合上测 α：对 `M_p` 生成的 10K 个 token 求推论 3.6 的期望。

- GPT 式 97M（dim 768、FFN 3072、12 层、12 头，GeLU）在 lm1b 上做无条件生成；草稿是 6M（dim 256、FFN 1024、2 层、4 头）以及 unigram、bigram；都用 8k 词表的 BERT tokenization。α：unigram 0.03、bigram 0.05、6M 模型 0.88（温度 0）/ 0.89（温度 1）。
- T5-XXL：EnDe 上 unigram、bigram、small、base、large 的 α 在温度 0 为 0.08、0.20、0.75、0.80、0.82，温度 1 为 0.07、0.19、0.62、0.68、0.71；CNNDM 上温度 0 为 0.13、0.23、0.65、0.73、0.74，温度 1 为 0.08、0.16、0.53、0.55、0.56。
- LaMDA 137B 在对话任务上，草稿 100M、2B、8B：温度 0 为 0.61、0.71、0.75，温度 1 为 0.57、0.71、0.74。脚注 6：LaMDA 的输出总经过 Top40 过滤，对 argmax 无影响，对标准采样有影响。

论文的结论：比目标小两个数量级左右的草稿 α 通常在 0.5 到 0.9；所有模型都是调整后的分布越尖锐 α 越高；极简的 unigram、bigram 也有不可忽略的 α。

**Chen 等（2302.01318）**：目标 Chinchilla 70B（d_model 8192、64 头、80 层），专门训练了 4B 草稿（d_model 6144、48 头、8 层，同 tokenizer、同数据），层数少是为了减少分布式通信。16 张 TPU v4 上草稿 1.8 ms/token、目标 14.1 ms/token（c ≈ 0.13）。表 1：batch 1、K = 4，XSum nucleus（p = 0.8）1.92 倍、XSum greedy 2.01 倍、HumanEval nucleus（p = 0.95、温度 0.8）2.46 倍，任务指标与不加速时持平。图 1：K 增大时加速趋平甚至变差，XSum 在 K = 3 时延迟最低，而且方差随 K 增大。

## 4 批量、计算余量和采样假设

原文第 6 节讨论了一项限制。用增加的并发换延迟，代价是算术运算量增加，所以在没有额外算力的配置下没有帮助。适用的是显存带宽成为瓶颈、有空闲算力的常见情况。

正文其他地方承认的限制：

- 分析依赖 β 独立同分布的近似（3.1 节、附录 A.3）。
- 整个推理过程中草稿模型和 γ 固定；动态调整留作未来工作（3.5、3.6 节）。
- 只测了同架构、同一种分布调整的草稿；只测了文本模态，图像等其他领域未实验（第 6 节）。
- 只在 T5 上实现并测墙钟，GPT 式模型和 LaMDA 只测了 α（4.2 节）。

论文列出的后续方向：和束搜索兼容；定制草稿模型（定制架构、用目标模型软标签蒸馏、直接优化 α）；草稿本身再用更快模型加速的分层版本；推理中动态调整草稿和 γ。第 5 节末尾还提到投机采样可以用在解码之外：f 产生分布、g 的输入从中采样时，可以让 f 和 g 并行，例如强化学习里策略模型和环境模拟。

**束搜索（附录 A.4）**：原束宽 w，草稿用束宽 u ≥ w 做 γ 步束搜索，再用 `M_p` 并行检查所有候选，计算预算为 `w + uγ` 次 `M_p`；每一步只要 `top_w(M_p) ⊆ top_u(M_q)` 就接受，结果和只用 `M_p` 的束搜索相同。有性能损失，分析留作未来工作。

**宽容度（附录 A.5）**：比较前把 q 乘以 `l ∈ [0, 1]`，保证没有 token 的采样概率超过 `p(x)/l`，但没有最小概率保证，可能伤害多样性。此时 `α = Σ_x min(p(x)/l, q(x))`。表 5（T5-XXL、EnDe、标准采样）：

| 草稿 | l = 1 | l = 0.5 | l = 0.3 | l = 0.1 |
|---|---|---|---|---|
| unigram | 0.07 | 0.10 | 0.11 | 0.16 |
| bigram | 0.19 | 0.23 | 0.25 | 0.32 |
| T5-small (77M) | 0.62 | 0.71 | 0.76 | 0.84 |
| T5-base (250M) | 0.68 | 0.80 | 0.83 | 0.90 |

论文报告 c = 0.015 时 l = 1、0.5、0.3、0.1 的加速为 2.5、3.1、3.6、5 倍，但没写用的是哪一行、γ 取多少。用 T5-small 行按定理 3.8 取最优 γ 只得到 2.3、2.9、3.5、4.8 倍，和论文的数对不上。温度 0 时不能这样用，论文改为在分布调整前放宽，原文写作“`p(x) ≤ l · max(p)` 时接受”。按字面 l = 1 时会接受一切，但论文给的 l = 1 的 α（0.75）等于严格版本，只有不等号取 ≥ 时两者才一致。T5-small、EnDe 下 α 为 0.75、0.75、0.8、0.87，c = 0.015、γ = 8 时加速 3.3、3.3、3.9、4.9 倍，代码 2 复现了这组；脚注 7 指出这里 l = 0.5 不带来加速。除 A.5 外，论文全部结果都用严格版本。宽容度和 Medusa 的 typical acceptance 怎样改变分布，见知识章 [第 5.6 节](../domains/inference/speculative-decoding/README.md#56-实现放松验证规则后分布怎么变)。

**相关工作里的两个前身（第 5 节）**：Blockwise Parallel Decoding（Stern 等 2018）只支持贪心、要训练定制模型、只追求下游质量不保证输出相同；Shallow Aggressive Decoding（Sun 等 2021）只支持把输入复制到输出，适合语法纠错这类输入输出很像的任务，也不支持随机采样。

后续工作沿着“草稿从哪来”展开：Medusa 在目标模型上加解码头并树形验证，EAGLE、EAGLE-3 在特征层上预测，DeepSeek-V3 的 MTP 训练时就带多 token 预测模块，n-gram / prompt 查找就是 3.6 节的上下文复制，对比见 [inference/03 第 5 节](../domains/inference/speculative-decoding/README.md#5-草稿从哪来)。

大批量服务时 Decode 不再纯粹受带宽限制，“验证 γ+1 个位置和算 1 个一样快”的前提可能不成立，见 [inference/03 第 6 节](../domains/inference/speculative-decoding/README.md#6-和大批量服务的冲突)。Agent 场景里输出常复述工具结果或代码，prompt 查找类草稿的 α 可能很高，见 [inference/03 第 7 节](../domains/inference/speculative-decoding/README.md#7-agent-场景怎么看)。

## 5 较高的接受率何时反而更慢

在表 2 的英译德贪心解码实验里，固定草稿长度 γ 为 7。把草稿从 small 换成 large，接受率由 0.75 增至 0.82，实测加速比却由 3.4 降至 1.7。对照附录表 4，单步草稿相对成本由 0.02 升至 0.11。前者决定一轮平均交付多少 token，后者直接增加串行等待时间。

复算时先核对分母。若目标模型一次验证的代价近似等于一次常规解码，一轮时间约为 `1 + γc` 个目标步。这个近似对大批量未必成立。部署前可单独测草稿生成和目标验证耗时，并用最终交付的 token 计数。

## 6 从采样分布到相关性反例

三段代码只用 numpy，固定随机种子，可独立运行。**代码 1：算法 1 的输出分布和式 1**。简化假设：p、q 与前缀无关（每个位置都是同一对分布），所以 β 在每个位置都相同，i.i.d. 假设精确成立。只看每轮第一个输出 token 的分布（整段序列的检验见知识章 [第 3.5 节](../domains/inference/speculative-decoding/README.md#35-实现精确验证与采样验证)）。样本量 S = 10⁶，频率的标准差是 `√(p(1 − p)/S) ≤ 0.0005`，容差取 5 倍标准差；E(N) 的容差取 5 倍标准误，N 的方差按截断几何分布精确算出。

```python
import numpy as np

rng = np.random.default_rng(0)
p = np.array([0.10, 0.30, 0.05, 0.40, 0.15])   # 目标分布（与前缀无关，所以 β 每个位置都一样，i.i.d. 假设精确成立）
q = np.array([0.30, 0.20, 0.25, 0.20, 0.05])   # 草稿分布
V, gamma, S = len(p), 4, 1_000_000             # 词表 5、每轮猜 4 个、模拟 100 万轮

alpha = np.minimum(p, q).sum()                 # 推论 3.6：α = Σ min(p, q)，这里是 0.6
p_adj = np.maximum(p - q, 0); p_adj /= p_adj.sum()

def one_round():
    """向量化地跑 S 轮算法 1，返回 (每轮产出 token 数 N, 每轮第一个输出 token)。"""
    drafts = rng.choice(V, size=(S, gamma), p=q)                         # x_1..x_γ ~ q
    accept = rng.random((S, gamma)) < (p / q)[drafts]                    # r_i < p(x_i)/q(x_i)
    n = np.where(accept.all(1), gamma, np.argmin(accept, axis=1))       # 第一个拒绝之前接受的个数
    t = np.where(n < gamma, rng.choice(V, size=S, p=p_adj), rng.choice(V, size=S, p=p))   # 修正 token 或 bonus token
    first = np.where(n > 0, drafts[:, 0], t)                             # n = 0 时第一个输出就是修正 token
    return n + 1, first

N, first = one_round()

# 1) 输出分布 = p。每格频率的标准差 √(p(1−p)/S) ≤ 0.0005，容差取 5 倍标准差
freq = np.bincount(first, minlength=V) / S
tol = 5 * np.sqrt(p * (1 - p) / S)
assert np.all(np.abs(freq - p) < tol), (freq, p)

# 2) 式 1：E(N) = (1 − α^(γ+1)) / (1 − α)。N 的方差按截断几何分布精确算出，容差 5 倍标准误
k = np.arange(1, gamma + 2)
pmf = np.where(k <= gamma, alpha ** (k - 1) * (1 - alpha), alpha ** gamma)   # P(N = k)
EN = (1 - alpha ** (gamma + 1)) / (1 - alpha)
assert abs((k * pmf).sum() - EN) < 1e-12
sd_mean = np.sqrt((k ** 2 * pmf).sum() - EN ** 2) / np.sqrt(S)
assert abs(N.mean() - EN) < 5 * sd_mean
# N 的整个分布也是截断几何分布：成功概率 1 − α，上限 γ+1
emp_pmf = np.bincount(N, minlength=gamma + 2)[1:] / S
assert np.all(np.abs(emp_pmf - pmf) < 5 * np.sqrt(pmf * (1 - pmf) / S))

print(f"α = {alpha:.2f}，式 1 给出 E(N) = {EN:.4f}，模拟 {N.mean():.4f}（±{5 * sd_mean:.4f}）")
print("正确规则的频率:", np.round(freq, 4), " 目标 p:", p)
print("N 的分布（模拟/理论）:", np.round(emp_pmf, 4), np.round(pmf, 4))
```

运行输出：
```text
α = 0.60，式 1 给出 E(N) = 2.3056，模拟 2.3068（±0.0070）
正确规则的频率: [0.1001 0.3005 0.0501 0.3996 0.1497]  目标 p: [0.1  0.3  0.05 0.4  0.15]
N 的分布（模拟/理论）: [0.3994 0.2403 0.144  0.0867 0.1296] [0.4    0.24   0.144  0.0864 0.1296]
```

**代码 2：3.2、3.3 节的引理和推论，附录 A.2、A.5**。在随机分布上逐条检查引理 3.3、定理 3.5、推论 3.4 和附录 A.2 的不等式；在 α、c 网格上检查推论 3.9（第 2.7 节补的那一步）；复核 3.6 节 bigram 和附录 A.5 温度 0 的加速数字。表 1、表 4 理论列的复核在知识章第 4.4 节，这里不重复。

```python
import numpy as np

rng = np.random.default_rng(0)

def D_LK(p, q):
    """定义 3.2：D_LK(p, q) = Σ |p − M|，M = (p + q)/2。"""
    return np.abs(p - (p + q) / 2).sum()

# 1) 引理 3.3、定理 3.5、推论 3.4：在 2000 组随机分布上逐条检查
for _ in range(2000):
    k = int(rng.integers(2, 10))
    p, q = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
    beta_def = (q * np.minimum(1, p / q)).sum()                     # 定义 3.1：E_{x~q} min(1, p/q)
    assert abs(D_LK(p, q) - (1 - np.minimum(p, q).sum())) < 1e-12   # 引理 3.3
    assert abs(beta_def - (1 - D_LK(p, q))) < 1e-12                 # 定理 3.5
    assert abs(D_LK(p, q) - D_LK(q, p)) < 1e-12 and 0 <= D_LK(p, q) <= 1   # 推论 3.4：对称、在 [0, 1]
    # 附录 A.2：一次性拒绝采样的接受概率 Σ p·min_x' q/p ≤ Σ min(p, q) = β
    assert (p * (q / p).min()).sum() <= np.minimum(p, q).sum() + 1e-12
p = np.array([0.5, 0.5, 0.0, 0.0])
assert D_LK(p, p) == 0 and D_LK(p, np.array([0.0, 0.0, 0.3, 0.7])) == 1   # p = q 取 0；支撑集不相交取 1

S = lambda a, g, c: sum(a ** k for k in range(g + 1)) / (g * c + 1)
assert S(1, 4, 0.05) == 5 / 1.2 and S(0, 4, 0.05) < 1

# 2) 推论 3.9 的证明思路（推导）：S(γ) > 1 ⇔ α + α² + … + α^γ > γc，左边每项不超过 α。
#    所以 γ 能加速 ⇒ 任何更小的 γ* 也能加速 ⇒ γ = 1 能加速 ⇔ α > c
for a in np.linspace(0.05, 0.95, 19):
    for c in np.linspace(0.0, 0.5, 26):
        gains = [S(a, g, c) > 1 for g in range(1, 40)]
        for i, ok in enumerate(gains):
            assert not ok or all(gains[:i + 1])                      # 能加速的 γ 构成一个前缀
        assert gains[0] == (a > c) or abs(a - c) < 1e-12               # γ = 1 能加速 ⇔ α > c
        assert abs(S(a, 1, c) - (1 + a) / (1 + c)) < 1e-12

# 3) 附录 A.5 温度 0 的宽容度：α = 0.75, 0.75, 0.8, 0.87，c = 0.015，γ = 8 → 论文报告 3.3, 3.3, 3.9, 4.9 倍
assert [round(S(a, 8, 0.015), 1) for a in (0.75, 0.75, 0.80, 0.87)] == [3.3, 3.3, 3.9, 4.9]
# 4.2 节、3.6 节：bigram 草稿 α ≈ 0.2、c = 0、γ = 3 → 1.25 倍
assert round(S(0.2, 3, 0), 2) == 1.25
print("引理 3.3、定理 3.5、推论 3.4/3.9、附录 A.2 的不等式、附录 A.5 的温度 0 数字均通过")
```

运行输出：
```text
引理 3.3、定理 3.5、推论 3.4/3.9、附录 A.2 的不等式、附录 A.5 的温度 0 数字均通过
```

**代码 3：i.i.d. 假设的偏差和 oracle γ 的上界**（都是推导）。第一部分让 β 每轮从 Beta(2, 1) 抽一次、轮内各位置共用，均值仍是 α = 2/3；对照组每个位置独立重抽。R = 4×10⁵，容差 5 倍标准误。第二部分用第 2.10 节推出的 `1/(1 − α + cα)` 和最优固定 γ 比较。

```python
import numpy as np

rng = np.random.default_rng(1)

E_tokens = lambda a, g: g + 1 if a == 1 else (1 - a ** (g + 1)) / (1 - a)
S = lambda a, g, c: E_tokens(a, g) / (1 + g * c)            # 定理 3.8

# 1) i.i.d. 假设什么时候偏（推导）：如果 β 在一轮之内不变、轮与轮之间随机（“容易的段落连着容易”），
#    P(前 k 个都接受) = E[β^k] ≥ (Eβ)^k（Jensen），式 1 用 α = E(β) 会低估每轮产出
gamma, R = 4, 400_000
beta = rng.beta(2, 1, size=R)                     # 每轮一个 β，均值 α = 2/3
alpha = 2 / 3
acc = rng.random((R, gamma)) < beta[:, None]      # 同一轮内各位置以同一个 β 接受
N = np.where(acc.all(1), gamma, np.argmin(acc, axis=1)) + 1
exact = sum(np.mean(beta ** k) for k in range(gamma + 1))   # E[Σ β^k]，样本内精确
assert abs(N.mean() - exact) < 5 * N.std() / np.sqrt(R)      # 模拟值对上 E[Σ β^k]，容差 5 倍标准误
assert N.mean() > E_tokens(alpha, gamma) + 10 * N.std() / np.sqrt(R)   # 明显高于式 1
# 反过来，β 每个位置独立重抽（同样均值）时，P(前 k 个都接受) = Π E β = α^k，式 1 精确成立
acc_iid = rng.random((R, gamma)) < rng.beta(2, 1, size=(R, gamma))
N_iid = np.where(acc_iid.all(1), gamma, np.argmin(acc_iid, axis=1)) + 1
assert abs(N_iid.mean() - E_tokens(alpha, gamma)) < 5 * N_iid.std() / np.sqrt(R)
print(f"β 轮内相关：模拟 {N.mean():.3f}，式 1 {E_tokens(alpha, gamma):.3f}；β 逐位置独立：模拟 {N_iid.mean():.3f}")

# 2) 3.5 节的 oracle γ 上界（推导）：oracle 事先知道第一次拒绝在哪，正好草稿到那里为止。
#    每轮产出 ~ 几何分布，期望 1/(1−α)（论文给出的式子）；草稿调用期望 α/(1−α) 次，目标 1 次
#    → 加速 = [1/(1−α)] / [1 + c·α/(1−α)] = 1 / (1 − α + cα)
S_oracle = lambda a, c: 1 / (1 - a + c * a)
best = {(a, c): max(S(a, g, c) for g in range(1, 400)) for a in np.arange(0.5, 0.991, 0.01) for c in (0.01, 0.02, 0.05, 0.1)}
ratio = {k: S_oracle(*k) / v - 1 for k, v in best.items()}
assert all(r >= 0 for r in ratio.values())
assert 0.5 < max(ratio.values()) < 0.6              # 论文：“典型的 c、α 下最多高约 60%”
assert abs(ratio[min(ratio, key=lambda k: abs(k[0] - 0.8) + abs(k[1] - 0.05))] - 0.35) < 0.01
print(f"oracle γ 相对最优固定 γ 的最大提升：{max(ratio.values()):.0%}；α=0.8、c=0.05 时 35%")
```

运行输出：
```text
β 轮内相关：模拟 2.900，式 1 2.605；β 逐位置独立：模拟 2.603
oracle γ 相对最优固定 γ 的最大提升：57%；α=0.8、c=0.05 时 35%
```

## 资料

- [原论文 v2 PDF](https://arxiv.org/pdf/2211.17192v2)。可对照表 2 的单请求延迟与附录 A.3 表 4 的估计成本。
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318，v1 2023-02-02。按 v1 PDF 核对算法 2、定理 1、表 1、表 2、图 1，2026-11-30 查阅：https://arxiv.org/abs/2302.01318
