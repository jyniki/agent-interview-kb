# 长上下文训练

> 层级：垂类 · training · 预计 180 分钟 · 题目：[questions.md](questions.md)
> 前置：[core/01 LLM 与 Transformer 基础](../../../core/01-llm-foundations/README.md)（RoPE 推导、PI/NTK/YaRN 的基本形式）、[07 RL 训练框架、并行与显存估算](../07-training-systems/README.md)（激活公式 `sbh(34 + 5as/h)`、TP/SP、ZeRO）、[core/15 GPU 与性能基础](../../../core/15-gpu-performance/README.md)（FlashAttention、通信原语、α-β 模型）
> 相关：packing 的交叉污染和平均方式见 [core/11 第 3.4 节](../../../core/11-post-training-basics/README.md#34-packing吞吐交叉污染和平均方式)；多轮轨迹的 mask 见 [04 Agentic RL](../04-agentic-rl/README.md)；长上下文推理（稀疏和滑窗注意力、长 Prefill、TTFT、KV 压缩）见 [inference/08 长上下文推理](../../inference/08-long-context-serving/README.md)

## 1 这一章解决什么问题

大多数模型先在 4K 或 8K 上预训练，再“续训”到 32K、128K。这一步看起来只是把 `max_position_embeddings` 改大，实际会遇到四类问题，面试也主要问这些：

- **位置编码**。RoPE 的内积只依赖相对位置，但超过训练长度后低频维度会出现没见过的角度，困惑度陡增。PI、NTK-aware、YaRN 都在改“位置 → 角度”的映射，区别在于对每个频率分量缩放多少。
- **数据**。要多少 token、长文档从哪来、配比怎么定。只上采样书籍这类天然长的数据，会改掉域配比，短任务退化。
- **显存和并行**。FlashAttention 去掉了 s² 的注意力矩阵，激活仍和 s 成正比：7B 模型 128K 的激活约 584 GB，必须把序列切到多张卡上。Ring Attention 和 Ulysses 是两种切法，通信模式和约束完全不同。
- **掩码和评测**。长序列都是 packing 出来的，文档之间要隔开；“大海捞针”全绿不代表能用好长上下文。

学完你应该能：

- 把 PI、NTK-aware、YaRN 统一写成 θ'_i = κ_i·θ_i，写出每种方法的 κ_i，说出哪些维度会被外推；
- 说出长上下文续训的数据配方（按来源上采样）、token 量的量级，以及短任务退化的原因和防法；
- 用 07 章的激活公式算出长序列下的激活，说出上下文并行比 Megatron 序列并行多切了什么；
- 推出 Ring Attention 通信和计算能重叠的条件 c ≥ F/B，说出因果掩码下为什么要 zigzag 切分；
- 推出 Ulysses 每层的 all-to-all 通信量，和 Ring 比较随并行度 P 的变化、头数约束和 GQA 的影响；
- 写出文档内因果掩码和 `cu_seqlens`，说明 RoPE 下要不要重置位置，以及 loss 怎么平均、怎么分桶；
- 说出大海捞针测不到什么、RULER 的四类任务各测什么；
- 给 Agent 长轨迹设计截断策略，算出它对显存和计算的影响。

RoPE 的推导、PI/NTK/YaRN 的基本形式在 [core/01 第 4.2 至 4.4 节](../../../core/01-llm-foundations/README.md#44-长度扩展pintkyarn)，激活公式的逐项推导在 [07 章第 2.2 节](../07-training-systems/README.md#22-激活从每个算子存什么推出-sbh34--5ash)，这里只讲长上下文多出来的部分。

**本章符号**（后文沿用）：

| 符号 | 含义 |
|---|---|
| L, L' | 原训练长度、目标长度 |
| s | 扩展倍数 L'/L（和 07 章激活公式里的序列长度 s 同字母；那里的 s 在本章写作“序列长度 s”） |
| d_h | 每个头的维度；RoPE 把它分成 d_h/2 对 |
| θ_i, λ_i | 第 i 对的频率 base^(−2i/d_h)（弧度/位置）和波长 2π/θ_i |
| r_i | L/λ_i，第 i 对在训练长度内转了几圈 |
| κ_i | 长度扩展对第 i 对频率的缩放因子，θ'_i = κ_i·θ_i |
| P | 上下文并行度（序列切到几张卡上） |
| c | Ring Attention 每张卡一块的 token 数 |
| F, B | 每卡算力（FLOP/s）、卡间单方向带宽（字节/s） |
| N, h | Ulysses 论文的序列长度和隐藏维 |

## 2 位置编码外推：PI、NTK-aware、YaRN

### 2.1 失败只发生在低频的那几对

[core/01 第 4.3 节](../../../core/01-llm-foundations/README.md#43-rope-为什么不能直接外推)用波长解释过：波长 λ_i < L 的维度对在训练中转过完整的圈，所有角度都见过；λ_i > L 的维度对只见过 [0, L·θ_i) 这一段角度。推到 L' 后，后者的最大角度变成 L'·θ_i，是见过的 s 倍。

以 Llama 2 的配置为例（d_h = 128、base = 10000、L = 4096），64 对里有 18 对 λ > L（第 2.3 节代码）。这 18 对是外推失败的来源，其余 46 对在新长度下的角度都在训练分布里。YaRN 论文由此推断：这些转不满一圈的维度，实际上在编码绝对位置。

所以问题变成：**怎样处理那 18 对，同时尽量不动其余的维度。**

### 2.2 统一写法：每种方法对每个频率乘一个 κ_i

YaRN 论文把各种方法写成 f'(x, m, θ) = f(x, g(m), h(θ))。只改位置的 g(m) = m/s 等价于所有频率乘 1/s，所以三种方法都能写成 θ'_i = κ_i·θ_i：

**PI**（Chen 等，2306.15595 式 4）：位置 m → m·L/L'。

```text
κ_i = 1/s                                  对所有 i
```

所有对都压小 s 倍。低频对的最大角度 L'·θ_i/s = L·θ_i，正好回到训练范围，没有外推。代价在高频：最高频一对相邻 token 的角度差从 1 弧度变成 1/s 弧度，s = 8 时只剩 0.125 弧度。论文报告，扩展后的模型在原 2048 窗口内困惑度略升（Proof-pile 上 0.01 到 0.05），并把原因归于原窗口的位置被压进了更窄的区间。

**NTK-aware**（社区方法，出处见资料；形式按 YaRN 附录 A.2）：不动位置，把底数从 b 换成 b'。

```text
条件：最高频（i = 0）不变，最低频（i = d_h/2 − 1）恰好压小 s 倍
b'^(−(d_h−2)/d_h) = b^(−(d_h−2)/d_h) / s     ⇒   b' = b · s^(d_h/(d_h−2))           YaRN 式 21–22

κ_i = θ'_i / θ_i = (b'/b)^(−2i/d_h) = s^(−2i/(d_h−2))                          推导
```

κ_i 从 1 按几何级数降到 1/s：高频几乎不动，中间那对（i = 32）压小约 2.88 倍，接近 √s。问题出在 18 对低频里只有最后一对恰好压到 1/s，其余 17 对压得不够：它们的最大角度 L'·κ_i·θ_i 仍超过训练时见过的 L·θ_i，最多超出 1.75 倍（代码第 5 步）。这就是 YaRN 附录 A.2 说的“有些维度被轻微外推”，也是实践中 s 要设得比目标倍数大的原因。论文还指出：不微调时 NTK-aware 比 PI 好，微调后反而不如 PI。Code Llama 把底数从 10,000 直接调到 1,000,000，Xiong 等（2309.16039）把 Llama 2 的底数从 10000 调到 500000，RoPE ABF（adjusted base frequency）这个名称来自 Xiong 等，Code Llama 原文只说改了底数。两者是同一个思路，只是倍数靠经验定。

**NTK-by-parts / YaRN**（Peng 等，2309.00071 式 10–13）：按 r_i = L/λ_i 分三段，γ 是斜坡函数。

```text
γ(r) = 0                 r < α           转不满一圈：全按 PI 插值
     = 1                 r > β           转很多圈：不动
     = (r − α)/(β − α)   其余            线性过渡

κ_i = (1 − γ(r_i))/s + γ(r_i)                                                  式 13
```

论文给 Llama 系列的取值是 α = 1、β = 32。L = 4096 时：21 对不动，18 对全插值，25 对在斜坡上。和 NTK-aware 比，它对 λ > L 的维度**只插值、不外推**，对高频维度一点不动，这是论文称它在微调和不微调两种情况下都好于 PI、NTK-aware 的原因。

YaRN 在 NTK-by-parts 上再加注意力温度（式 14–15）：softmax 前打分除以 t，

```text
√(1/t) = 0.1·ln(s) + 1                    s = 8 时 ≈ 1.208
```

实现时把 cos、sin 表都乘 √(1/t)。q 和 k 各乘一次，打分整体乘 1/t = 1.208² ≈ 1.459，不改注意力代码、零开销。这个式子是论文在 LLaMA 上对不微调的 NTK-by-parts 拟合出来的经验式，换模型族时要重新验证。

**Dynamic NTK**（YaRN 第 3.4 节，最早见于社区帖子）是推理时的变体：每次前向按当前长度 l' 取 s = max(1, l'/L)。它和 KV Cache 一起用时要缓存 RoPE 之前的 K，属于推理侧的问题，见 [inference/08 长上下文推理](../../inference/08-long-context-serving/README.md)。训练时一般固定 s。

### 2.3 实现：逐频率验证三种缩放

下面的代码按 Llama 2 的配置（d_h = 128、base = 10000、L = 4096，扩到 8 倍），真的旋转向量、用 `arctan2` 读回角度，验证缩放后的角度和波长；再数每种方法有几对低频被外推；最后对照 YaRN 参考实现的斜坡（按维度下标线性）和论文式 11（按 r 线性）。

```python
import math
import numpy as np

d_h, base, L, s = 128, 10000.0, 4096, 8        # Llama 2 的头维、底数、训练长度；扩到 8 倍
L_new = s * L
i = np.arange(d_h // 2)
theta = base ** (-2 * i / d_h)                  # 第 i 对的频率（弧度/位置）
lam = 2 * np.pi / theta                         # 波长（token）
r = L / lam                                     # 训练长度内转了几圈

def rotate_pair(x, pos, th):
    """把一对 (x0, x1) 转 pos·th 弧度。"""
    c, sn = np.cos(pos * th), np.sin(pos * th)
    return np.array([x[0] * c - x[1] * sn, x[0] * sn + x[1] * c])

def measured_angle(pos, th):
    """真的旋转一个单位向量 (1, 0)，用 arctan2 读回角度（取值在 [0, 2π)）。"""
    y = rotate_pair(np.array([1.0, 0.0]), pos, th)
    return math.atan2(y[1], y[0]) % (2 * np.pi)

# 三种方法都写成 θ'_i = κ_i · θ_i，只是 κ_i 不同
kappa_pi = np.full_like(theta, 1 / s)
base_ntk = base * s ** (d_h / (d_h - 2))
kappa_ntk = base_ntk ** (-2 * i / d_h) / theta
alpha, beta = 1, 32
gamma = np.clip((r - alpha) / (beta - alpha), 0, 1)
kappa_yarn = (1 - gamma) / s + gamma

# 1) 旋转角度：实测角度 = pos·θ' mod 2π。位置 3 的最高频一对：不缩放转 3 弧度，PI 只转 3/8 弧度
assert math.isclose(measured_angle(3, theta[0]), 3.0)
assert math.isclose(measured_angle(3, kappa_pi[0] * theta[0]), 3 / 8)
assert math.isclose(measured_angle(3, kappa_ntk[0] * theta[0]), 3.0)   # NTK、YaRN 的高频都不动
assert math.isclose(measured_angle(3, kappa_yarn[0] * theta[0]), 3.0)

# 2) 波长：转过一个波长的位置后回到原处。缩放后的波长 = λ/κ
for kap in (kappa_pi, kappa_ntk, kappa_yarn):
    j = 50
    lam_new = lam[j] / kap[j]
    v = rotate_pair(np.array([0.6, 0.8]), lam_new, kap[j] * theta[j])
    assert np.allclose(v, [0.6, 0.8])

# 3) NTK 的缩放因子是 κ_i = s^(−2i/(d_h−2))：i = 0 不动，i = d_h/2−1 正好 1/s，中间按几何级数过渡
assert np.allclose(kappa_ntk, s ** (-2 * i / (d_h - 2)))
assert math.isclose(kappa_ntk[0], 1) and math.isclose(kappa_ntk[-1], 1 / s)
assert round(base_ntk) == 82685 and round(1 / kappa_ntk[32], 2) == 2.88   # 中间那对约缩 √s 倍

# 4) YaRN 的三段：r > 32 的 21 对不动；r < 1 的 18 对按 PI；中间 25 对线性过渡
assert ((gamma == 1).sum(), (gamma == 0).sum(), ((gamma > 0) & (gamma < 1)).sum()) == (21, 18, 25)
assert (lam > L).sum() == 18                     # r < 1 等价于 λ > L：训练里转不满一圈的那些

# 5) “没见过的角度”：训练里转不满一圈的对只见过 [0, L·θ)。扩展后最大角度 L'·θ' 超出它就是外推
seen = L * theta
low = seen < 2 * np.pi
for name, kap, n_ood in [("不缩放", np.ones_like(theta), 18), ("PI", kappa_pi, 0),
                         ("NTK", kappa_ntk, 17), ("YaRN", kappa_yarn, 0)]:
    ratio = (L_new * kap * theta / seen)[low]
    print(f"{name:4s} 外推的低频对 {int((ratio > 1 + 1e-9).sum()):2d}，最大角度/见过的最大角度 = {ratio.max():.2f}")
    assert int((ratio > 1 + 1e-9).sum()) == n_ood
# NTK 有 17 对被轻微外推（最大 1.75 倍），这就是“s 要设得比目标倍数大”的原因（YaRN 附录 A.2）

# 6) 相邻 token 在最高频一对上的角度差：PI 从 1 弧度压到 1/8，NTK 和 YaRN 保持 1
print("相邻 token 角度差（最高频）:", kappa_pi[0], round(kappa_ntk[0], 3), kappa_yarn[0])

# 7) YaRN 温度：√(1/t) = 0.1·ln s + 1，q、k 各乘一次，打分整体乘 1/t
mscale = 0.1 * math.log(s) + 1
assert round(mscale, 3) == 1.208 and round(mscale ** 2, 3) == 1.459

# 8) 参考实现（jquesnelle/yarn）的斜坡按维度下标线性，论文式 11 按 r 线性。两端的分段点一样，中间的值不同
def corr_dim(n_rot):                              # 训练长度内转 n_rot 圈的那一对的下标（连续值）
    return d_h * math.log(L / (n_rot * 2 * math.pi)) / (2 * math.log(base))
lo, hi = math.floor(corr_dim(beta)), math.ceil(corr_dim(alpha))
assert (lo, hi) == (20, 46)
ramp = np.clip((i - lo) / (hi - lo), 0, 1)        # 下标 ≤ 20 不插值，≥ 46 全插值
kappa_ref = ramp / s + (1 - ramp)
assert np.allclose(kappa_ref[:lo + 1], 1) and np.allclose(kappa_ref[hi:], 1 / s)
assert np.max(np.abs(kappa_ref - kappa_yarn)) > 0.1
```

运行输出：

```text
不缩放  外推的低频对 18，最大角度/见过的最大角度 = 8.00
PI   外推的低频对  0，最大角度/见过的最大角度 = 1.00
NTK  外推的低频对 17，最大角度/见过的最大角度 = 1.75
YaRN 外推的低频对  0，最大角度/见过的最大角度 = 1.00
相邻 token 角度差（最高频）: 0.125 1.0 1.0
```

读数：

- 不缩放时 18 对低频的最大角度是见过的 8 倍；PI 和 YaRN 都是 1.00，没有外推；NTK-aware 有 17 对超出，最多 1.75 倍。
- 最高频一对的相邻角度差，PI 是 0.125，NTK-aware 和 YaRN 都是 1：PI 牺牲了近邻分辨率。
- 第 8 步：作者的参考实现（jquesnelle/yarn 的 `LlamaYaRNScaledRotaryEmbedding`）用 `find_correction_range` 把 β = 32 圈和 α = 1 圈换算成维度下标（这里是 20 和 46，向外取整），再在下标上做线性斜坡。r 随下标指数衰减，所以按下标线性和按 r 线性在中间段差得不小。Hugging Face 的 `rope_type="yarn"` 沿用了下标斜坡的写法（参数名 `beta_fast`、`beta_slow`）。复现论文或对齐不同框架时，要先确认用的是哪一种。

## 3 长上下文续训：数据与配比

### 3.1 要多少 token：两种量级

续训的 token 量在公开工作里差了两个数量级：

| 工作 | 做法 | token 量 | 出处 |
|---|---|---|---|
| PI | 位置插值，扩到 32768，1000 步，全局 batch 128 | 约 4.2B（推导：1000 × 128 × 32768） | 2306.15595 第 3.1 节 |
| YaRN | s = 16，400 步，全局 batch 64，64K 一段 | 约 1.7B（推导） | 2309.00071 第 4.1 节 |
| Fu 等 | 按来源上采样，80K 长度，5B token | 5B | 2402.10171 第 4 节 |
| Xiong 等 | 底数 10000 → 500000，400B token，10 万步 | 400B | 2309.16039 第 2.1 节 |
| Llama 3 | 8K 到 128K 分六个阶段逐步加长 | 约 800B | 2407.21783 第 3.4.2 节 |

Fu 等的假设是：在任意位置检索信息的能力大部分在预训练里已经学到，续训只是把它“解锁”到更长的长度。论文报告，500M token 已经能解锁大部分检索能力，约 5B 时饱和，加到 10B 不再提升长度泛化。Xiong 等和 Llama 3 用几百 B token，除了扩长度，也在继续积累知识。面试时要说清两种目标不同，不能直接比 token 数。

几个工作有共同点：**每步的 token 数不变**。Fu 等和 Xiong 等都是每步约 4M token，序列变长，每步的条数相应减少（4K 时约 977 条，80K 时约 50 条）。学习率在 2e-5 量级（PI、YaRN、Fu 等的 7B，Xiong 等的 7B/13B），比预训练峰值低一个数量级以上。

Fu 等的 5B token、每步 4M token 按相除是 1250 步，论文同一句话写的是 2000 步，两者对不上（第 3.4 节代码）。

### 3.2 长文档从哪来：按来源上采样

天然长的文档集中在书籍、arXiv、代码仓库。直觉做法是上采样这些域，YaRN 用的就是只含书的 PG19。Fu 等比较了四种配方（论文第 3 节）：

- **原始配比**，按 128K 切：SlimPajama 里约 30% 的数据长于 4K，长文档占比不够，精确检索做不好。
- **全局上采样**：不分域地上采样长文档，域配比轻微改变。
- **只上采样 Books / ArXiv / GitHub**：域配比和长度分布同时改变。
- **按来源上采样（per-source upsampling）**：保持各域的配比（CC 67%、C4 15%、GitHub、Wiki、Books 各 4.5%、ArXiv 2.5%、StackExchange 2.0%），只在每个域内部把长于 4K 的数据从约 30% 提到约 70%。

论文表 5 报告：上采样某一个域能改善这个域的 loss，但不迁移到其他域，甚至有害（上采样代码伤书籍）；按来源上采样在各域上的 loss 变化最平衡。代码第 1 步算了两种做法改动配比的幅度：按来源上采样时长文档权重约乘 5.4，域配比不变；如果只靠上采样书籍把整体长文档占比也推到 70%，在“书里 90% 的 token 来自长文档”的假设下，书的占比要从 4.5% 涨到 68%。

### 3.3 短任务为什么退化、怎么防

续训后短上下文任务变差，有几个可以分开排查的原因：

1. **位置编码被改了**。PI 把原窗口内的位置也压缩了，高频分辨率下降（第 2.2 节）。YaRN 不动高频，影响小得多；温度 t 也作用在短序列上。
2. **数据分布偏了**。长文档集中在少数域，上采样后网页、对话这类短数据的占比下降（第 3.2 节）。Fu 等表 5 里，除按来源上采样外，其他配方在 0–4K 的网页域（C4、CC、StackExchange）上 loss 都变差。
3. **跨文档注意力**。packing 时不隔开文档，模型在一条 80K 序列里学“上一篇文档的内容影响下一篇”。短样本拼进长序列后，大部分上下文都是无关文档。Llama 3 报告：文档掩码在标准预训练里影响有限，在很长序列的续训里很重要（第 3.2 节）。
4. **学习率和步数**。续训本身就是在新分布上继续训练，学习率太大或步数太多都会遗忘。

防法对应着来：用 YaRN 或调底数而不是 PI；按来源上采样，保留一部分短数据；加文档掩码；每个阶段都同时测短任务和长任务。Llama 3 判断一个长度阶段是否完成的标准就是两条：短上下文评测完全恢复，以及大海捞针在该长度全部通过。SFT 阶段也一样：Llama 3 报告只用短数据 SFT 会让长上下文能力明显退化，混入 0.1% 的合成长数据能同时兼顾两者（第 4.3.4 节）。

### 3.4 代码：配比、步数和每 token 计算量

```python
import numpy as np

# 1) 按来源上采样（Fu 等 2402.10171 第 3、5.3 节）：域配比不变，只在每个域内把 >4K 文档的 token 占比从约 30% 提到约 70%
mix = {"CC": .67, "C4": .15, "GitHub": .045, "Wiki": .045, "Books": .045, "ArXiv": .025, "SE": .02}
assert np.isclose(sum(mix.values()), 1.0)
p_long, target = .30, .70
# 长文档 token 乘权重 w、短文档不动，解 w·p / (w·p + 1 − p) = target
w = target * (1 - p_long) / (p_long * (1 - target))
assert np.isclose(w * p_long / (w * p_long + 1 - p_long), target)
assert round(w, 2) == 5.44                     # 长文档平均每个 token 被看约 5.4 次
upsampled = {d: {"long": p * target, "short": p * (1 - target)} for d, p in mix.items()}
assert all(np.isclose(v["long"] + v["short"], mix[d]) for d, v in upsampled.items())   # 域配比没变

# 对照：只上采样 Books，让整体长文档占比也到 70%。假设 Books 内 90% 的 token 来自 >4K 文档（假设值）
p_book_long = .90
# 设 Books 的权重放大 u 倍，其他域不动：长 token 占比 = (0.3·(1−0.045) + 0.9·0.045·u) / (1 − 0.045 + 0.045·u)
u = (target - p_long * (1 - mix["Books"])) / (mix["Books"] * (p_book_long - target))
books_share = mix["Books"] * u / (1 - mix["Books"] + mix["Books"] * u)
print(f"按来源上采样 w = {w:.2f}；只上采样 Books 要放大 {u:.0f} 倍，Books 占比从 4.5% 变成 {books_share:.0%}")
assert books_share > 0.6                       # 域配比被彻底改掉：这是短任务退化的来源之一

# 2) token 量和步数的量级（论文报告的配置）
fu_tokens, fu_batch = 5e9, 4e6                # Fu 等第 4 节：5B token，每步 4M token
assert fu_tokens / fu_batch == 1250            # 论文写“= 2000 步”；按这两个数相除是 1250
xiong_tokens, xiong_steps = 400e9, 100_000     # Xiong 等 2.1 节：400B token、10 万步
assert xiong_tokens / xiong_steps == fu_batch  # 每步也是 4M token
assert round(xiong_tokens / fu_tokens) == 80   # 两种做法的 token 量差 80 倍
# 每步 token 数不变、序列变长，每步的序列条数就变少：4K 时约 977 条，80K 时约 50 条
assert round(fu_batch / 4096) == 977 and round(fu_batch / 80_000) == 50

# 3) 每个 token 的注意力计算随长度线性涨：前向每 token 约 2N + 2·L·s·h（因果平均，推导）
N, L_, h = 7e9, 32, 4096
def flops_per_token(s):
    return 2 * N + 2 * L_ * s * h
r4k, r80k = flops_per_token(4096), flops_per_token(80_000)
print(f"每 token 前向 FLOPs：4K {r4k:.2e}，80K {r80k:.2e}，比值 {r80k / r4k:.2f}")
assert 2 < r80k / r4k < 3                      # 和 Fu 等“80K 只比 4K 慢约 3 倍”的量级一致

# 4) 位置外推论文里的微调量（论文报告的设置，推导出 token 数）
yarn_tokens = 400 * 64 * 65536          # YaRN 4.1 节：s = 16，400 步，全局 batch 64，64K 一段
pi_tokens = 1000 * 128 * 32768          # PI 3.1 节：扩到 32768，1000 步，全局 batch 128
assert round(yarn_tokens / 1e9, 2) == 1.68 and round(pi_tokens / 1e9, 2) == 4.19
```

运行输出：

```text
按来源上采样 w = 5.44；只上采样 Books 要放大 46 倍，Books 占比从 4.5% 变成 68%
每 token 前向 FLOPs：4K 1.51e+10，80K 3.50e+10，比值 2.32
```

第 3 步是一个推导：每个 token 的前向计算约为 2N + 2·L_layer·s·h（注意力的 QKᵀ 和乘 V 各 2sh，因果平均再除以 2）。7B 模型从 4K 到 80K，每 token 计算量只涨约 2.3 倍，不是 20 倍。Fu 等报告 80K 的训练只比 4K 慢约 3 倍，论文的解释是时间主要花在 CPU offload、ZeRO-3 的卡间通信这些和长度线性相关的 IO 上。

## 4 序列并行与上下文并行

### 4.1 激活随序列长度怎么涨

07 章的每层激活是 `sbh(34 + 5as/h)` 字节，FlashAttention 去掉 5as/h 那一项后是 34·sbh，和序列长度成正比（[07 章第 2.3 节](../07-training-systems/README.md#23-并行和重计算怎么改变激活)）。下面直接代入长序列，配置和 07 章第 2.5 节的 7B 相同。

```python
import math

GB = 1e9
# 7B 配置，和 training/07 第 2.5 节相同：L = 32、h = 4096、a = 32、b = 1，BF16
L, h, a, b, V = 32, 4096, 32, 1, 32000

def act_layer(s, flash=True):
    """training/07 式：每层 sbh(34 + 5as/h) 字节；FlashAttention 去掉 5as/h 那一项"""
    return s * b * h * (34 + (0 if flash else 5 * a * s / h))

rows = {}
for s in (4096, 32768, 131072):
    rows[s] = (act_layer(s, False) * L / GB, act_layer(s) * L / GB, 2 * s * b * h * L / GB + act_layer(s) / GB)
    print(f"s={s:>6}: 不开 FA {rows[s][0]:9.1f} GB | FA {rows[s][1]:6.1f} GB | 全量重计算(含一层峰值) {rows[s][2]:5.1f} GB")

# 1) 4K 的数字和 training/07 对上：不开 FA 104 GB，FA 18.3 GB
assert round(rows[4096][0]) == 104 and round(rows[4096][1], 1) == 18.3
# 2) 128K：FA 口径 584 GB，是 4K 的 32 倍（线性）；不开 FA 的注意力矩阵项按 s² 涨，到了 TB 级
assert round(rows[131072][1]) == 584 and math.isclose(rows[131072][1] / rows[4096][1], 32)
assert rows[131072][0] > 80_000
# 3) 全量重计算也只是把 L 层压成 2sbh·L，再加一层完整激活：128K 时约 52.6 GB，单卡 80 GB 还要放模型状态
assert round(rows[131072][2], 1) == 52.6
# 4) 上下文并行度 CP：每卡只存 s/CP 个 token 的激活。CP = 8 时 FA 口径 73 GB，再叠加 TP=8+SP 是 9.1 GB
cp, tp = 8, 8
assert round(rows[131072][1] / cp) == 73 and round(rows[131072][1] / cp / tp, 1) == 9.1
# 5) logits 也随 s 线性涨：128K × 32000 × 4 字节（FP32）≈ 16.8 GB，不切的话一张卡吃掉五分之一
logits = 131072 * V * 4 / GB
assert round(logits, 1) == 16.8

# 6) Ring Attention 的重叠条件（论文 3 节）：一块 c 个 token，计算 4dc² FLOPs，收发 K、V 共 4cd 字节
#    4dc²/F ≥ 4cd/B  ⇒  c ≥ F/B，和隐藏维 d 无关
def min_block(F, B):
    return F / B
# 论文表 2 的 A100 NVLink 行：312 TFLOPS、300 GB/s → c ≈ 1.0e3，每卡最短序列 s = 6c ≈ 6.2e3
c_a100 = min_block(312e12, 300e9)
assert round(c_a100 / 1e3, 1) == 1.0 and round(6 * c_a100 / 1e3, 1) == 6.2
# 换成 H100 稠密 BF16 990 TFLOPS：NVLink 单方向 450 GB/s → 2200 token；IB 50 GB/s → 19800 token（推导）
c_nv, c_ib = min_block(990e12, 450e9), min_block(990e12, 50e9)
assert round(c_nv) == 2200 and round(c_ib) == 19800
print(f"H100 最小块：NVLink {c_nv:.0f}，IB {c_ib:.0f} token")
# 128K 切到 CP=8 张卡，每卡 16384 token：机内满足，跨机（IB）不满足，通信会露出来
assert 131072 / 8 > c_nv and 131072 / 8 < c_ib
# 因果 mask 让一半块对只算一半，实际需要的块再大一倍；MFU 不到 100% 时 F 取实际吞吐，条件反而更宽
```

运行输出：

```text
s=  4096: 不开 FA     104.2 GB | FA   18.3 GB | 全量重计算(含一层峰值)   1.6 GB
s= 32768: 不开 FA    5643.6 GB | FA  146.0 GB | 全量重计算(含一层峰值)  13.2 GB
s=131072: 不开 FA   88545.0 GB | FA  584.1 GB | 全量重计算(含一层峰值)  52.6 GB
H100 最小块：NVLink 2200，IB 19800 token
```

读数：

- 不开 FlashAttention，128K 的激活约 88 TB，注意力矩阵项按序列长度平方涨，完全不可行。
- 开 FlashAttention，128K 的激活约 584 GB，是 4K 的 32 倍。单卡 80 GB 远远放不下。
- 全量重计算能压到约 52.6 GB，但要多跑一次前向，而且单卡还要放模型状态和 logits。
- 张量并行加 Megatron 序列并行（TP = 8）把激活除以 8，还剩 73 GB；它切的是 LayerNorm、dropout 的序列维，注意力内部仍要整条序列。再要压，就得把注意力本身也按序列切开，这就是上下文并行。

**上下文并行（Context Parallelism，CP）比 Megatron 序列并行多切了什么**。Megatron-Core 文档的说法：序列并行只切 Dropout 和 LayerNorm 的激活，CP 把网络输入和所有激活都按序列维切开。线性层、FFN 对每个 token 独立，切开后不需要通信；唯一需要跨卡的是注意力：每个 query 要看到它之前的所有 K、V。CP 多出来的就是这部分 K、V 的通信。文档说明每卡的激活显存按 CP 度缩小，前向每卡只存本段的 KV，反向再收集一次。代码第 4 步：CP = 8 叠加 TP = 8 和序列并行，128K 的激活降到每卡约 9.1 GB。

### 4.2 Ring Attention：KV 沿环传，和计算重叠

![Ring Attention 的 KV 环形传递和 Ulysses 的两次 all-to-all](assets/context-parallel.svg)

**切分**。Liu 等（2310.01889）把序列切成 P 块，第 r 张卡持有第 r 块的 Q、K、V。注意力的外层循环是 query 块，内层循环是 KV 块。内层循环可以按任意顺序算，只要按在线 softmax 的方式合并统计量（[core/15 第 5.2 节](../../../core/15-gpu-performance/README.md#52-分块与在线-softmax)）。于是每张卡留着自己的 Q，KV 块沿环传：第 t 步，卡 r 用手里的 KV 块（来自卡 r − t）算注意力，同时把它发给卡 r + 1、从卡 r − 1 收下一块。P − 1 步后，每个 Q 块都见过了所有 KV 块。

**重叠条件**（论文第 3 节）。一块 c 个 token、隐藏维 d：

```text
计算：QKᵀ 2dc² + 乘 V 2dc² = 4dc² FLOPs
通信：K、V 各 c·d 个 BF16 元素 = 4cd 字节

能被计算完全盖住：4dc²/F ≥ 4cd/B   ⇒   c ≥ F/B
```

d 消掉了：条件只取决于算力和带宽之比。论文表 2 的 A100 NVLink 一行（312 TFLOPS、300 GB/s）给出最小块约 1.0K token；每卡存 6 块（Q、当前 K/V、正在收的 K/V、输出），最短序列 s = 6c ≈ 6.2K。代入 H100（稠密 BF16 990 TFLOPS，NVLink 单方向 450 GB/s，IB 每端口 50 GB/s，见 [core/15 第 4.3 节](../../../core/15-gpu-performance/README.md#43-链路带宽的量级)），机内最小块约 2200 token，跨机约 19800 token（推导）。这个条件偏严：论文只算了注意力的 FLOPs，没算 QKV 投影和 FFN；实际吞吐低于峰值时 F 更小，条件也更容易满足。反过来，因果掩码下有些块对只需算一半甚至不用算，能盖住通信的计算变少，条件变严。

**通信量**。每张卡每层前向收 P − 1 块 KV，共 2·(P−1)/P·N·h_kv 个元素（h_kv 是 KV 的总宽度）。它随序列长度线性增长，**不随 P 下降**：卡越多，每张卡的计算越少，通信量却几乎不变，所以 P 有上限。GQA 让 h_kv 变小，KV 通信成比例减少。

**因果掩码下的负载均衡**。按顺序连续切分时，第 0 张卡的 query 只看自己那一块，最后一张卡要看所有块。代码第 2 步：P = 4、S = 64 时四张卡的计算量是 136、392、648、904 个打分对，最忙的是平均的 1.74 倍。常见做法是把序列切成 2P 块，第 r 张卡拿第 r 块和第 2P − 1 − r 块，一头一尾配对。Llama 3 用的就是这种切法（第 3.3.2 节），代码里四张卡的计算量变成完全相同的 520。

**变体**。Megatron-Core 的 CP 在反向用 reduce-scatter、前向用 all-gather 收集 KV，二者都实现为环形拓扑上的点对点通信，并做了因果掩码下的负载均衡。Llama 3 没有用环形重叠，而是先 all-gather 全部 K、V 再算本地 Q，理由是：更容易支持文档掩码这类不规则掩码；GQA 下 K、V 比 Q 小得多，暴露在关键路径上的 all-gather 延迟可以接受，注意力计算是 O(S²)、all-gather 是 O(S)。

### 4.3 Ulysses：all-to-all 把序列切换成头切

DeepSpeed-Ulysses（Jacobs 等，2309.14509）换了一个维度。进注意力前，每张卡持有 N/P 个 token 的全部头；做一次 all-to-all，变成每张卡持有全部 N 个 token 的 H/P 个头；每张卡对自己的头算完整注意力；再做一次 all-to-all 换回按序列切。注意力内部完全是单卡计算，任何注意力实现（因果、稀疏、FlashAttention）都可以直接用。

**通信量**（论文第 3.2 节）。all-to-all 的总消息量为 M 时，每条链路传 M/P。QKV 的 all-to-all 消息量是 3Nh，输出的 all-to-all 是 Nh，所以每层每条链路是 4Nh/P。序列长度和卡数同比例增长时，通信量不变。论文拿它和 Megatron 序列并行对比：后者每层两次 all-gather、两次 reduce-scatter，消息量各 Nh，P 大时每次的代价接近 M，合计 4Nh，是 Ulysses 的 P 倍。

**约束**。按头切决定了并行度受头数限制：P 不能超过注意力头数，而且要能整除（推导）。GQA 下 K、V 只有 n_kv 个头，P 超过 n_kv 后 K、V 要复制，通信的节省会打折扣（推导）。

### 4.4 实现：Ring Attention 和 Ulysses

下面在 numpy 里模拟 P = 4 张卡：Ring Attention 用全局位置判断因果关系、在线 softmax 合并，结果和单卡完全一致；对比连续切分和 zigzag 切分的负载；统计每卡收到的 KV 量。再模拟 Ulysses 的两次 all-to-all，核对结果和论文的 4Nh/P。最后比较两者每卡通信量随 P 的变化。

```python
import numpy as np

rng = np.random.default_rng(0)
S, d, P = 64, 16, 4                      # 序列长度、头维、上下文并行度
q, k, v = (rng.standard_normal((S, d)) for _ in range(3))

def full_causal(q, k, v):
    s = q @ k.T / np.sqrt(d)
    s = np.where(np.tril(np.ones((S, S), bool)), s, -np.inf)
    a = np.exp(s - s.max(1, keepdims=True))
    return (a / a.sum(1, keepdims=True)) @ v

def split(order):
    """order: 每个 rank 拿哪些 chunk。返回每个 rank 的全局位置下标。"""
    chunk = S // (P * len(order[0]))
    return [np.concatenate([np.arange(c * chunk, (c + 1) * chunk) for c in cs]) for cs in order]

contig = split([[r] for r in range(P)])
zigzag = split([[r, 2 * P - 1 - r] for r in range(P)])   # Llama 3 的切法：第 r 和第 2P-1-r 块

def ring_attention(pos):
    """每个 rank 留着自己的 Q，KV 块沿环传 P-1 次。在线 softmax 合并，返回 (输出, 每 rank 计算的 (q,k) 对数, 每 rank 收到的 KV 元素数)。"""
    out = np.zeros_like(q)
    work = np.zeros(P, int)
    recv = np.zeros(P, int)
    for r in range(P):
        qi = pos[r]
        m = np.full(len(qi), -np.inf); l = np.zeros(len(qi)); acc = np.zeros((len(qi), d))
        for t in range(P):
            src = (r - t) % P                    # 第 t 步手里的 KV 来自 rank r-t
            kj = pos[src]
            if t > 0:
                recv[r] += 2 * len(kj) * d       # 收到一块 K 和一块 V
            allowed = qi[:, None] >= kj[None, :] # 用全局位置做因果判断
            if not allowed.any():
                continue                         # 整块被因果 mask 掉，不算
            work[r] += allowed.sum()
            s = np.where(allowed, q[qi] @ k[kj].T / np.sqrt(d), -np.inf)
            m_new = np.maximum(m, s.max(1))
            scale = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            l = l * scale + p.sum(1)
            acc = acc * scale[:, None] + p @ v[kj]
            m = m_new
        out[qi] = acc / l[:, None]
    return out, work, recv

ref = full_causal(q, k, v)
for pos in (contig, zigzag):
    out, work, recv = ring_attention(pos)
    assert np.allclose(out, ref)                 # 1) 精确注意力，结果和单卡一致

_, w_c, recv = ring_attention(contig)
_, w_z, _ = ring_attention(zigzag)
print("连续切分每 rank 计算量:", w_c, " 最大/平均 =", round(w_c.max() / w_c.mean(), 2))
print("zigzag 每 rank 计算量:", w_z, " 最大/平均 =", round(w_z.max() / w_z.mean(), 2))
assert w_c.sum() == w_z.sum() == S * (S + 1) // 2
assert w_c.max() / w_c.mean() > 1.7 and np.all(w_z == w_z[0])   # 2) 连续切分最后一个 rank 最忙，zigzag 完全均衡
# 3) 每 rank 收到 (P-1) 块 KV，总量 2·(P-1)/P·S·d，和 P 几乎无关
assert np.all(recv == 2 * (P - 1) * (S // P) * d)

# 4) Ulysses：按序列切 -> all-to-all 变成按头切 -> 每 rank 对完整序列算 H/P 个头 -> all-to-all 切回
H = 8
Q, K, V = (rng.standard_normal((S, H, d)) for _ in range(3))
def attn_heads(Q, K, V):
    s = np.einsum("shd,thd->hst", Q, K) / np.sqrt(d)
    s = np.where(np.tril(np.ones((S, S), bool)), s, -np.inf)
    a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    return np.einsum("hst,thd->shd", a, V)
seq_shards = [x.reshape(P, S // P, H, d) for x in (Q, K, V)]        # rank r 持有第 r 段序列、全部头
sent = 0
def a2a_seq_to_head(x):                       # (P段, S/P, H, d) -> 每 rank: (S, H/P, d)
    global sent
    sent += x.size * (P - 1) // P // P        # 每个 rank 发出自己数据的 (P-1)/P
    return [x[:, :, r * H // P:(r + 1) * H // P].reshape(S, H // P, d) for r in range(P)]
qh, kh, vh = (a2a_seq_to_head(x) for x in seq_shards)
outs = [attn_heads(qh[r], kh[r], vh[r]) for r in range(P)]          # 每 rank 算 H/P 个头的完整注意力
o = np.concatenate(outs, axis=1)                                    # 再一次 all-to-all 切回序列
sent += o.size * (P - 1) // P // P
assert np.allclose(o, attn_heads(Q, K, V))
# 每 rank 发送量 = 4·S·H·d·(P-1)/P²，约 4Nh/P（Ulysses 论文 3.2 节）
assert sent == 4 * S * H * d * (P - 1) // P ** 2
print("Ulysses 每 rank 发送元素:", sent, " Ring 每 rank 接收元素(同 H):", 2 * (P - 1) * (S // P) * H * d)

# 5) 两者每 rank 通信量随 P 的变化（每层前向，单位 N·h 个元素；h_kv 是 KV 的总宽度）
def ring_vol(P, kv_ratio):    return 2 * kv_ratio * (P - 1) / P
def ulysses_vol(P, kv_ratio): return (2 + 2 * kv_ratio) * (P - 1) / P ** 2
for P_ in (8, 32):
    print(f"P={P_}: MHA ring {ring_vol(P_, 1):.3f} ulysses {ulysses_vol(P_, 1):.3f} | "
          f"GQA 1/4 ring {ring_vol(P_, .25):.3f} ulysses {ulysses_vol(P_, .25):.3f}")
assert ring_vol(32, 1) > ring_vol(8, 1) and ulysses_vol(32, 1) < ulysses_vol(8, 1)
```

运行输出：

```text
连续切分每 rank 计算量: [136 392 648 904]  最大/平均 = 1.74
zigzag 每 rank 计算量: [520 520 520 520]  最大/平均 = 1.0
Ulysses 每 rank 发送元素: 6144  Ring 每 rank 接收元素(同 H): 12288
P=8: MHA ring 1.750 ulysses 0.438 | GQA 1/4 ring 0.438 ulysses 0.273
P=32: MHA ring 1.938 ulysses 0.121 | GQA 1/4 ring 0.484 ulysses 0.076
```

最后两行的单位是 N·h 个元素，每层前向。MHA 下 P 从 8 到 32，Ring 每卡的 KV 通信从 1.75 涨到 1.94（趋向 2），Ulysses 从 0.44 降到 0.12。GQA（KV 宽度是 Q 的 1/4）下两者的差距缩小。Ring 的优势是通信可以和计算重叠、不受头数限制；Ulysses 的优势是通信量随 P 下降、注意力内核不用改。

## 5 变长 packing 与注意力掩码

### 5.1 文档内因果掩码与 cu_seqlens

为什么要把多篇文档拼进一条序列、交叉污染是什么、loss 平均方式怎么变，[core/11 第 3.4 节](../../../core/11-post-training-basics/README.md#34-packing吞吐交叉污染和平均方式)已经推导过。长序列下有三点不同：

**掩码的代价**。稠密地生成一个 T×T 的布尔掩码，128K 时是 131072² ≈ 172 亿个元素，按 1 字节存约 17 GB，每个注意力调用都要读一遍，代价太高；而且 FlashAttention 不读任意掩码。变长（varlen）接口不传掩码，传每篇文档的累计边界 `cu_seqlens`（形状 [文档数 + 1]，第一个是 0，最后一个是总长度），内核在每篇文档内部做因果注意力。FlashAttention 的 `flash_attn_varlen_func` 接受 `cu_seqlens_q`、`cu_seqlens_k` 和对应的 `max_seqlen`。

**省下的计算**。块对角掩码下，跨文档的打分本来就不需要算。varlen 只算 Σ nᵢ(nᵢ+1)/2，稠密因果是 T(T+1)/2。128K 的序列装 32 篇 4K 文档时，varlen 的打分数约为稠密的 1/32。这也意味着按 6N 估 FLOPs 时，packed 长序列的注意力部分要按真实文档长度算。

**RoPE 要不要重置位置**。core/11 的例子用的是绝对位置嵌入，位置必须在每篇文档开头重置。RoPE 下，有了文档掩码后，打分只依赖同一文档内的位置差，位置接着数和每篇从 0 数结果精确相等（代码第 2b 步）。重置 `position_ids` 在 RoPE 下的实际作用是：Hugging Face 的 `DataCollatorWithFlattening` 这类实现靠它推出 `cu_seqlens`。反过来，Fu 等的做法是“不管文档边界、直接切成 80K 块”，没有文档掩码（论文第 4 节）；Llama 3 则加了文档掩码。两种都有人用，后者在长序列续训中更稳妥（第 3.3 节）。

**和上下文并行的交互**。文档掩码让 Ring 的每个块对不再是“全算、算一半、不算”三种情况，负载均衡更难。Llama 3 选 all-gather 式 CP 的理由之一就是更容易支持文档掩码（第 4.2 节）。

### 5.2 loss 的平均和长度分桶

**平均方式**。一条 packed 序列里一篇 1000 token 的长文档和三篇 10 token 的短文档：按 token 平均时长文档占 97% 的权重。长上下文续训的目标就是学长距离依赖，按 token 平均通常正合适；SFT 阶段混入长样本时，要意识到几条长样本可能主导梯度，短指令样本的权重被稀释（代码第 5 步）。

**长度分桶**。不 packing、按 batch 补齐时，长度分布是长尾的，随机组 batch 会补出大量 padding。按长度排序后分桶，每桶补齐到桶内最长，padding 大幅下降。代码第 4 步用对数正态的长度分布、batch 8：随机组 batch 的 padding 占 71%，排序分桶只有 2.7%。代价是一个 batch 内的长度高度相关，要在桶之间打乱顺序，否则 loss 曲线会随“当前是长桶还是短桶”周期性波动。packing 和分桶也可以组合：先按长度分桶，再在桶内 packing 到固定长度，CP 切分时每张卡的负载更均匀。

```python
import numpy as np

rng = np.random.default_rng(0)
d = 8
lens = [5, 3, 7, 1]                                   # 一个 packed 序列里的 4 篇文档
T = sum(lens)
cu_seqlens = np.concatenate([[0], np.cumsum(lens)])   # varlen 接口的边界数组：[0, 5, 8, 15, 16]
assert cu_seqlens.tolist() == [0, 5, 8, 15, 16]
q, k, v = (rng.standard_normal((T, d)) for _ in range(3))

def attn(q, k, v, allowed):
    s = np.where(allowed, q @ k.T / np.sqrt(d), -np.inf)
    a = np.exp(s - s.max(1, keepdims=True))
    return (a / a.sum(1, keepdims=True)) @ v

# 1) 文档内因果掩码（块对角 + 下三角）= 对每篇文档单独做因果注意力，也就是 varlen 内核做的事
seg = np.repeat(np.arange(len(lens)), lens)
doc_mask = np.tril(np.ones((T, T), bool)) & (seg[:, None] == seg[None, :])
out_mask = attn(q, k, v, doc_mask)
out_varlen = np.concatenate([
    attn(q[a:b], k[a:b], v[a:b], np.tril(np.ones((b - a, b - a), bool)))
    for a, b in zip(cu_seqlens[:-1], cu_seqlens[1:])])
assert np.allclose(out_mask, out_varlen)

# 2) position_ids 每篇从 0 数；由 position_ids 反推 cu_seqlens（HF 的 flattening 就是这样）
pos = np.concatenate([np.arange(n) for n in lens])
starts = np.flatnonzero(pos == 0)
assert np.concatenate([starts, [T]]).tolist() == cu_seqlens.tolist()

# 2b) RoPE 的打分只依赖位置差：有了文档掩码，位置接着数还是每篇从 0 数，输出精确相等
#     （绝对位置嵌入必须重置，见 core/11 第 3.4 节）。RoPE 下重置 position_ids 的作用是让 varlen 能推出边界
theta = 10000.0 ** (-np.arange(0, d, 2) / d)
def rope(x, p):
    c, sn = np.cos(p[:, None] * theta), np.sin(p[:, None] * theta)
    out = np.empty_like(x)
    out[:, 0::2] = x[:, 0::2] * c - x[:, 1::2] * sn
    out[:, 1::2] = x[:, 0::2] * sn + x[:, 1::2] * c
    return out
pos_cont = np.arange(T, dtype=float)
o_reset = attn(rope(q, pos.astype(float)), rope(k, pos.astype(float)), v, doc_mask)
o_cont = attn(rope(q, pos_cont), rope(k, pos_cont), v, doc_mask)
assert np.allclose(o_reset, o_cont)
# 没有文档掩码时，两种位置写法都会被前面的文档污染，而且彼此也不相等
causal = np.tril(np.ones((T, T), bool))
assert not np.allclose(attn(rope(q, pos_cont), rope(k, pos_cont), v, causal), o_cont)

# 3) 计算量：稠密因果掩码算 T(T+1)/2 个打分，varlen 只算 Σ n(n+1)/2
dense, varlen = T * (T + 1) // 2, sum(n * (n + 1) // 2 for n in lens)
print("打分对数：稠密因果", dense, " varlen", varlen)
assert (dense, varlen) == (136, 50)
# 长上下文下更明显：128K 的 packed 序列里装 32 篇 4K 文档，varlen 只算稠密的约 1/32
T2, n2 = 131072, 4096
ratio = (T2 // n2) * n2 * (n2 + 1) / (T2 * (T2 + 1))
assert round(1 / ratio) == 32

# 4) 长度分桶：按长度排序后切桶，每桶补齐到桶内最长，padding 比随机组 batch 少
lengths = np.minimum(rng.lognormal(mean=7.0, sigma=1.2, size=4096).astype(int) + 16, 131072)
def pad_ratio(groups):
    tot = sum(len(g) * g.max() for g in groups)
    return 1 - lengths.sum() / tot
bs = 8
random_groups = np.array_split(rng.permutation(lengths), len(lengths) // bs)
sorted_groups = np.array_split(np.sort(lengths), len(lengths) // bs)
r_rand, r_sort = pad_ratio(random_groups), pad_ratio(sorted_groups)
print(f"padding 占比：随机组 batch {r_rand:.1%}，排序分桶 {r_sort:.1%}")
assert r_rand > 0.6 and r_sort < 0.05

# 5) loss 的平均方式：同一个 packed 序列里一篇长文档、三篇短文档
nll = [np.full(n, x) for n, x in zip([1000, 10, 10, 10], [1.0, 3.0, 3.0, 3.0])]
per_token = np.concatenate(nll).mean()
per_doc = np.mean([x.mean() for x in nll])
print(f"按 token 平均 {per_token:.3f}，按文档平均 {per_doc:.3f}")
assert round(per_token, 3) == 1.058 and per_doc == 2.5
# 长文档在按 token 平均下的权重：1000/1030 ≈ 97%
assert round(1000 / 1030, 2) == 0.97
```

运行输出：

```text
打分对数：稠密因果 136  varlen 50
padding 占比：随机组 batch 71.0%，排序分桶 2.7%
按 token 平均 1.058，按文档平均 2.500
```

## 6 长上下文的评测

### 6.1 大海捞针为什么不够

大海捞针（Needle-in-a-Haystack，Kamradt 2023）把一句话插在长文的某个深度，问模型这句话说了什么，按长度 × 深度画热力图。它测的是单点、字面匹配的检索。问题在于：

- 针和草堆的分布差别很大，靠表层匹配就能找到；
- 只有一根针，测不到“要找全”的召回；
- 不涉及多步推理和信息聚合，而真实的长上下文任务（读代码仓库、多文档问答、总结）大多需要这些。

所以它只适合当“长度扩展有没有坏掉”的冒烟测试。Llama 3 也把它当作每个长度阶段的通过条件之一，同时要求短任务恢复。

### 6.2 RULER 在测什么

RULER（Hsieh 等，2404.06654）是合成任务，长度和难度都可以配置，用 13 个任务覆盖四类能力：

| 类别 | 任务 | 测的是什么 |
|---|---|---|
| 检索 | 单针 S-NIAH；多键 MK-NIAH（其他针是干扰项）；多值 MV-NIAH（同一键的所有值都要找出）；多查询 MQ-NIAH（多个不同键都要找出） | 针和草堆的类型无关性、抗干扰、召回完整 |
| 多跳追踪 | 变量追踪 VT：X1 = V，X2 = X1，…，返回所有指向 V 的变量 | 指代链，最小化的共指消解 |
| 聚合 | 常见词提取 CWE（均匀分布）、高频词提取 FWE（Zeta 分布） | 相关信息占上下文大部分时的统计聚合，是摘要的代理任务 |
| 问答 | 在现有 QA 数据集里插入大量干扰段落 | 带干扰的真实问答 |

方法上的几点：每个长度（4K 到 128K）每个任务 500 条样本；为了防止拒答，输入末尾加答案前缀，按召回判分。论文定义了“有效长度”：以一个固定参考模型在 4K 上的成绩为阈值，取模型成绩仍高于阈值的最大长度。论文报告，几乎所有模型在普通大海捞针上接近满分，RULER 上却随长度明显下降，多数模型的有效长度短于宣称长度。另外两个观察：长度增加时模型更依赖参数知识，在非检索任务里更倾向于从上下文里照抄。

用在训练里：续训的每个阶段都按长度画曲线，而不是只看一个总分；检索类任务先恢复、聚合和多跳类任务恢复得慢是常见现象，后者更能反映长上下文能力是否真的学到。

## 7 Agent 场景：长轨迹训练

多轮 Agent 的轨迹天然很长，长度主要来自工具结果：编译错误、测试日志、网页正文。它们 mask 为 0，不产生梯度，但占上下文和激活（[04 章第 2.5 节](../04-agentic-rl/README.md#25-和单轮比多出的问题)）。超过训练长度时有三类处理：

1. **训练时直接截尾**。最省事，但错得最隐蔽：最终答案和它的奖励在被截掉的那段里，留下的前几轮拿到的是整条轨迹的奖励，信用分配错位。截断如果发生在 rollout 阶段（达到长度上限），按截断样本处理，参考 [03 章 DAPO 的超长处理](../03-grpo-family/README.md#44-overlong-reward-shaping截断样本怎么处理)。
2. **rollout 时截断工具结果**。每次工具结果设长度上限（保留头尾、中间省略），训练看到的上下文和 rollout 时模型看到的完全一致，不引入训练和推理的不一致。代价是模型拿不到被截掉的信息，要在工具设计上配合（分页、摘要）。
3. **rollout 时做上下文管理**（滑动窗口、摘要、丢弃旧工具结果）。每一轮模型看到的上下文不同，不能再把整条轨迹当成一条序列训练：第 t 轮的策略 token 要在“第 t 轮实际看到的上下文”上算概率。做法是按轮拆成多条样本，每条只在本轮策略 token 上算 loss。显存由最长的那条决定，代价是共享前缀被重复计算。

```python
import numpy as np

# 一条 Agent 轨迹：系统提示 2000 token，12 轮，每轮策略 300 token，工具结果长短不一
rng = np.random.default_rng(0)
turns, sys_prompt = 12, 2000
policy = np.full(turns, 300)
tool = rng.choice([200, 800, 6000], size=turns, p=[.5, .3, .2])
full_len = sys_prompt + policy.sum() + tool.sum()
print("工具结果:", tool.tolist())
print("完整轨迹", full_len, "token，其中工具结果", tool.sum(), f"（{tool.sum() / full_len:.0%}）")
assert full_len == 33600 and tool.sum() == 28000

# (a) 训练长度上限 16K，直接截尾：只剩前 5 轮，最终答案和它的奖励对不上了
max_len = 16384
cum = sys_prompt + np.cumsum(policy + tool)
kept = int((cum <= max_len).sum())
assert kept == 5

# (b) rollout 时就把每次工具结果截到 1500 token：训练和 rollout 看到同一段上下文，整条放得进 16K
tool_capped = np.minimum(tool, 1500)
capped_len = sys_prompt + policy.sum() + tool_capped.sum()
assert capped_len == 15600 and capped_len <= max_len

# (c) rollout 时只保留最近 W token 的历史（滑窗或摘要）：每轮的上下文都不同，
#     训练要按轮拆成多条样本，每条只在本轮策略 token 上算 loss
W = 8192
samples = [sys_prompt + min(W, int((policy + tool)[:t].sum())) + policy[t] for t in range(turns)]
print("按轮拆样本：最长", max(samples), "token，前向合计", sum(samples),
      "token，是整条轨迹的", round(sum(samples) / full_len, 2), "倍")
assert max(samples) <= sys_prompt + W + policy.max()   # 显存只由最长的一条决定
assert round(sum(samples) / full_len, 2) == 2.75       # 代价：共享前缀被重复计算
# 每条样本算 loss 的 token 合计仍是 12 × 300，和整条训练时一样
assert sum(policy) == 3600

# 显存：7B（L = 32、h = 4096），FlashAttention 口径每层 34·sbh 字节（training/07 第 2.3 节）
act = lambda s: 34 * s * 4096 * 32 / 1e9
print(f"激活：整条 {act(full_len):.1f} GB，按轮拆后最长一条 {act(max(samples)):.1f} GB")
assert round(act(full_len), 1) == 149.7 and round(act(max(samples)), 1) == 46.8
```

运行输出：

```text
工具结果: [800, 200, 200, 200, 6000, 6000, 800, 800, 800, 6000, 6000, 200]
完整轨迹 33600 token，其中工具结果 28000 （83%）
按轮拆样本：最长 10492 token，前向合计 92344 token，是整条轨迹的 2.75 倍
激活：整条 149.7 GB，按轮拆后最长一条 46.8 GB
```

读数：这条轨迹 33600 token，83% 是工具结果。16K 直接截尾只剩 5 轮，答案丢了。rollout 时把工具结果截到 1500 token，整条 15600 token，放得进 16K。用 8K 窗口做上下文管理时，按轮拆成 12 条样本，最长 10492 token，激活从约 150 GB 降到约 47 GB；前向的 token 总量是整条的 2.75 倍。

还有两点要注意：拆样本时每条的 loss 归一化要统一（按策略 token 总数，而不是每条样本各自平均），否则轮数多的轨迹权重被放大；重要性比率和 KL 要在“同一个上下文”上算，旧策略的 logp 必须在 rollout 时就按这条样本的上下文记录下来。整条放得进训练长度时，长轨迹也可以直接用第 4 节的上下文并行，不需要拆。

## 8 数值例子：7B 从 4K 续训到 32K

条件：7B 稠密模型（L = 32、h = 4096、d_h = 128、base = 10000），原训练长度 4096，目标 32768；单机 8 张 H100 80 GB；每步 4M token。

```python
import math
import numpy as np

# 方案：7B（L = 32、h = 4096、a = 32、d_h = 128、底数 10000），4K → 32K，单机 8 张 H100 80 GB
L, h, d_h, base, V = 32, 4096, 128, 10000.0, 32000
L_old, L_new = 4096, 32768
s = L_new / L_old
GB = 1e9

# 1) 位置：YaRN，s = 8，α = 1、β = 32
i = np.arange(d_h // 2)
r = L_old / (2 * np.pi / base ** (-2 * i / d_h))
gamma = np.clip((r - 1) / (32 - 1), 0, 1)
assert ((gamma == 1).sum(), (gamma == 0).sum()) == (21, 18)
mscale = 0.1 * math.log(s) + 1                     # cos、sin 表都乘 1.208

# 2) 显存：模型状态 ZeRO-3 切 8 份；激活按 FlashAttention 口径 34·sbh·L，CP = 4 时每卡存 s/4 个 token
states = 16 * 7e9 / 8 / GB
act_full = 34 * L_new * h * L / GB
cp = 4
act_cp = act_full / cp
logits_cp = L_new / cp * V * 4 / GB                # FP32 logits 也只算本卡的 token
total = states + act_cp + logits_cp
print(f"模型状态 {states:.1f} GB + 激活 {act_cp:.1f} GB + logits {logits_cp:.2f} GB = {total:.1f} GB")
assert round(act_full, 1) == 146.0 and round(act_cp, 1) == 36.5 and round(total, 1) == 51.6
assert total < 80

# 3) Ring 重叠：每卡 8192 token（zigzag 的两块各 4096）。H100 稠密 BF16 990 TFLOPS，机内 NVLink 单方向 450 GB/s，
#    最小块 990e12 / 450e9 = 2200 token，满足；同样的切法跨机走 IB（50 GB/s）要 19800，不满足
local = L_new // cp
assert local == 8192 and local > 990e12 / 450e9 and local < 990e12 / 50e9

# 4) 数据与步数：每步 4M token（和预训练相同），32K 一条 → 每步约 128 条；8 卡 ÷ CP 4 = 2 个数据并行组
seqs_per_step = 4 * 2 ** 20 // L_new
dp = 8 // cp
assert seqs_per_step == 128 and seqs_per_step // dp == 64     # 每个 DP 组每步累积 64 条
for tokens in (0.5e9, 1e9, 5e9):
    print(f"{tokens / 1e9:.1f}B token → {tokens / (4 * 2 ** 20):.0f} 步")
assert round(1e9 / (4 * 2 ** 20)) == 238
```

运行输出：

```text
模型状态 14.0 GB + 激活 36.5 GB + logits 1.05 GB = 51.6 GB
0.5B token → 119 步
1.0B token → 238 步
5.0B token → 1192 步
```

逐项读数：

- **位置**：YaRN，s = 8，α = 1、β = 32。64 对里 21 对不动、18 对按 PI 插值，cos、sin 表乘 1.208。
- **显存**：ZeRO-3 切 8 份后模型状态 14 GB；32K 的激活（FlashAttention 口径）146 GB，CP = 4 时每卡 36.5 GB；加 FP32 logits 约 1 GB，合计约 51.6 GB，没算缓冲和碎片，80 GB 卡放得下。如果不开 CP，单卡要放 146 GB 激活，只能靠全量重计算。
- **重叠**：每卡 8192 token，机内 NVLink 下最小块约 2200 token，Ring 的通信能被盖住。把同样的 CP = 4 放到跨机的 IB 上，最小块要约 19800 token，通信会暴露，所以 CP 组通常放在机内。
- **步数**：每步 128 条 32K 序列，8 卡分成 2 个数据并行组，每组每步 64 条（靠梯度累积）。1B token 约 238 步，和 YaRN、PI 报告的几百到一千步同一量级。
- **数据**：按来源上采样，长于 4K 的数据占约 70%；加文档掩码；每个检查点同时测短任务、大海捞针和 RULER 类多任务探针。

## 9 工程细节与常见坑

**1. 扩展后困惑度在某个长度陡增**

- 现象：训练到 32K，32K 以内正常，略超一点就崩；或者 NTK-aware 在标称倍数内就开始变差。
- 原因：没插值的低频维度在外推（NTK-aware 第 2.2 节的 17 对）；或者推理框架读到的 `rope_scaling` 和训练时不同，被静默忽略。
- 排查：按维度打印训练时和目标长度下的最大角度，看哪些对超出；在多个长度上测困惑度找拐点；核对 config 的 `rope_theta`、`rope_scaling.factor`、`original_max_position_embeddings`。
- 处理：NTK-aware 把 s 设得比目标倍数大；换 YaRN；训练和推理用同一份 RoPE 配置。

**2. YaRN 复现出来和论文、别的框架对不上**

- 现象：同样 s、α、β，自己按论文式 13 写的频率和 Hugging Face 的不一样；或者注意力打分整体偏大偏小。
- 原因：参考实现的斜坡按维度下标线性，论文按 r 线性（第 2.3 节第 8 步）；温度乘在 cos、sin 上时作用了两次，打分乘的是 1.208² 而不是 1.208。
- 排查：逐对打印 κ_i，和目标框架的 `inv_freq` 比；检查 cos、sin 表的幅度。
- 处理：以要部署的框架为准写训练端的 RoPE，或者训练和推理共用同一份实现。

**3. 续训后短任务变差**

- 现象：长任务上去了，短的通用评测下降；网页类数据的验证 loss 上升。
- 原因：域配比被改（只上采样长文档多的域）、PI 压缩了高频、跨文档注意力、学习率太大（第 3.3 节）。
- 排查：按域、按长度桶分开看验证 loss（Fu 等表 5 的做法）；对比 PI 和 YaRN 的短任务表现；检查 packing 有没有文档掩码。
- 处理：按来源上采样；保留短数据；加文档掩码；降低学习率或减少步数；SFT 阶段混入少量长数据。

**4. 打开 packing 后长上下文能力反而变差**

- 现象：大海捞针在长度中段失败；加了 packing 吞吐上去了，长任务指标下降。
- 原因：没有文档掩码，模型在训练中学到“远处的内容和当前无关”，因为 packed 序列里远处大多是别的文档；或者注意力后端不认 `position_ids` 的边界，静默退化成普通因果掩码。
- 排查：把 packed 序列中的某篇文档单独前向一次，logits 应和 packed 时一致；数一下训练样本里真实文档长度的分布，看长于目标长度一半的有多少。
- 处理：用 varlen 接口加文档掩码；确认后端支持；长文档不足时先上采样，而不是靠拼接凑长度。

**5. 开了上下文并行，吞吐没有线性提升**

- 现象：CP 从 2 加到 8，每卡计算量降了，但单步时间几乎不变；profile 里注意力 kernel 之间有空隙。
- 原因：每卡块太小，c < F/B，通信盖不住；CP 组跨了机器；因果掩码下连续切分，最后一张卡最忙。
- 排查：算 c 和 F/B；看 CP 组的通信走 NVLink 还是 IB；按 rank 统计注意力时间。
- 处理：CP 组放在机内；用 zigzag 或框架自带的负载均衡切分；P 大时考虑 Ulysses 或两者组合。

**6. Ulysses 的并行度加不上去**

- 现象：头数 32 的模型设 P = 64 报错；GQA 模型 P 超过 KV 头数后显存和通信反而上升。
- 原因：Ulysses 按头切，P 受头数限制；K、V 头不够分时要复制。
- 排查：检查 n_heads、n_kv_heads 能否被 P 整除。
- 处理：P 取头数的约数；更大的并行度用 Ring 或 Ring 与 Ulysses 的组合。

**7. 长轨迹训练 loss 正常，策略却学偏**

- 现象：多轮 Agent 训练奖励涨得慢，后几轮的行为不改善。
- 原因：训练时截尾导致后几轮从未参与训练，或者奖励被分给了不相关的前几轮；rollout 用了上下文管理，训练却按整条拼接算概率，训练和 rollout 的上下文不一致。
- 排查：统计每条样本里参与 loss 的轮次；对比训练端重算的 logp 和 rollout 时记录的 logp。
- 处理：rollout 时就截断工具结果；有上下文管理时按轮拆样本（第 7 节）。

## 10 对比与取舍

### 10.1 位置扩展方法

| 方法 | κ_i（第 i 对的频率缩放） | 低频外推 | 高频分辨率 | 适用 |
|---|---|---|---|---|
| 直接外推 | 1 | 有，最多 s 倍 | 不变 | 不推荐 |
| PI | 1/s | 无 | 降到 1/s | 简单，必须微调 |
| NTK-aware | s^(−2i/(d_h−2)) | 轻微（多数低频对压得不够） | 基本不变 | 不微调时可用；最优底数难定 |
| 调大底数（ABF） | (b'/b)^(−2i/d_h)，b' 靠经验 | 取决于 b' | 基本不变 | 配合大量续训 token |
| YaRN | (1 − γ)/s + γ，外加温度 | 无 | 不变 | 少量微调；当前常见默认 |

### 10.2 序列切分方式

| | Megatron 序列并行 | Ring Attention / CP | Ulysses |
|---|---|---|---|
| 切什么 | LayerNorm、dropout 的序列维（配合 TP） | 所有激活的序列维 | 注意力外按序列、注意力内按头 |
| 注意力内部 | 每卡完整序列 | 每卡一段 Q，KV 沿环传 | 每卡完整序列、H/P 个头 |
| 每卡通信 / 层前向 | 4Nh 量级（论文第 3.2 节的对比口径） | 2·(P−1)/P·N·h_kv，不随 P 降 | 约 4Nh/P，随 P 降 |
| 能否和计算重叠 | 部分 | 能，条件 c ≥ F/B | all-to-all 在关键路径上 |
| 约束 | P = TP 度 | 块不能太小；因果掩码要负载均衡 | P ≤ 头数且整除；GQA 下受 KV 头数限制 |
| 掩码灵活性 | 好 | 文档掩码会打乱负载均衡 | 好，注意力内核不用改 |

### 10.3 Agent 长轨迹的截断

| 做法 | 训练和 rollout 一致 | 显存 | 计算 | 风险 |
|---|---|---|---|---|
| 训练时截尾 | 否 | 有上限 | 最少 | 奖励和动作错位 |
| rollout 时截断工具结果 | 是 | 有上限 | 少 | 信息丢失，要工具配合 |
| 上下文管理 + 按轮拆样本 | 是 | 由最长一条决定 | 前缀重复计算 | 归一化和 logp 记录要做对 |
| 整条 + 上下文并行 | 是 | 按 CP 度切 | 不重复 | 要多卡、通信要能盖住 |

**怎么选**：位置上默认 YaRN 或调底数加足够的续训 token；数据按来源上采样、加文档掩码；机内 8 卡以内的长度用 Ring/CP，头数充足、要更大并行度时考虑 Ulysses；Agent 轨迹优先在 rollout 端控制长度。

## 11 自测清单

- [ ] 用波长解释哪些维度对在超过训练长度后会出现没见过的角度，算出 Llama 2 配置下是 18 对
- [ ] 把 PI、NTK-aware、YaRN 写成 θ'_i = κ_i·θ_i，推出 NTK-aware 的 κ_i = s^(−2i/(d_h−2))
- [ ] 说出 NTK-aware 为什么会轻微外推，YaRN 为什么不会
- [ ] 写出 YaRN 的温度公式，说出它怎么零开销实现、打分实际乘了多少
- [ ] 说出 YaRN 参考实现的斜坡和论文式 11 的区别
- [ ] 说出长上下文续训 token 量的两种量级和各自的目标，以及每步 token 数怎么定
- [ ] 解释按来源上采样和只上采样长文档域的区别，说出短任务退化的四个原因和防法
- [ ] 用 07 章的公式算出 7B 在 128K 下的激活，说出 CP 比 Megatron 序列并行多切了什么
- [ ] 推出 Ring Attention 的重叠条件 c ≥ F/B，算出 H100 机内和跨机的最小块
- [ ] 说出因果掩码下 Ring 为什么负载不均，zigzag 怎么切
- [ ] 推出 Ulysses 每层的通信量 4Nh/P，说出它和 Ring 随 P 的变化、头数约束
- [ ] 写出 `cu_seqlens`，说出 RoPE 下要不要重置 position_ids、为什么
- [ ] 说出大海捞针测不到什么、RULER 的四类任务和有效长度的定义
- [ ] 给一条超过训练长度的 Agent 轨迹设计截断方案，说出按轮拆样本的代价

## 资料

- Su 等，[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)，arXiv 2104.09864，2021-04（3.2 节旋转形式，θ_i = 10000^(−2(i−1)/d)），2026-11-30 查阅
- Chen 等，[Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)，arXiv 2306.15595，2023-06（式 4 位置插值，约 600 倍的插值上界，3.1 节训练设置：1000 步、Pile、全局 batch 64/128、学习率 2e-5，3.2 节原窗口困惑度略升，3.3 节直接微调 1 万步后有效窗口只到 2560），2026-11-30 查阅
- Peng 等，[YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)，arXiv 2309.00071，2023-08（2.1 节统一形式式 7，3.1 节 NTK-aware，3.2 节 NTK-by-parts 式 10–13 与 α = 1、β = 32，3.3 节温度式 14–15，3.4 节 Dynamic NTK，4.1 节训练设置，附录 A.2 NTK-aware 底数推导式 17–22），2026-11-30 查阅
- NTK-aware 的原始出处：bloc97，Reddit r/LocalLLaMA 帖子 “NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation”，2023-06（社区帖子；本章查阅时站点拒绝访问，未能打开原帖。公式按 YaRN 附录 A.2 和作者仓库 [jquesnelle/yarn](https://github.com/jquesnelle/yarn) 的 `scaled_rope/LlamaNTKScaledRotaryEmbedding.py` 中 `base * alpha ** (dim / (dim-2))` 核对）；NTK-by-parts 的原始出处是同一仓库的 [PR #1](https://github.com/jquesnelle/yarn/pull/1)（bloc97，2023-07-07 创建）；斜坡实现见 `scaled_rope/LlamaYaRNScaledRotaryEmbedding.py` 的 `find_correction_range`，2026-11-30 查阅
- Hugging Face Transformers，`src/transformers/modeling_rope_utils.py` 的 `_compute_yarn_parameters`（`beta_fast` 默认 32、`beta_slow` 默认 1、`attention_factor`），main 分支，2026-11-30 查阅
- Xiong 等，[Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039)，arXiv 2309.16039，2023-09（2.1 节底数 10000 → 500000、400B token、10 万步、每批 token 数与 Llama 2 相同、学习率），2026-11-30 查阅
- Fu 等，[Data Engineering for Scaling Language Models to 128K Context](https://arxiv.org/abs/2402.10171)，arXiv 2402.10171，2024-02（3 节四种配方与按来源上采样，4 节 80K 训练设置、4M token batch、5B token，表 2 资源，图 3 token 量，表 5 分域 loss），2026-11-30 查阅
- Meta，[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)，arXiv 2407.21783，2024-07（3.2 节文档掩码，3.3.2 节上下文并行的 2×CP 切分与 all-gather 式实现，3.4.2 节六阶段、约 800B token、阶段通过标准，4.3.4 节 SFT 混入 0.1% 合成长数据），2026-11-30 查阅
- Liu、Zaharia、Abbeel，[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)，arXiv 2310.01889，2023-10（3 节环形传递、重叠条件 4dc²/F ≥ 4cd/B、每卡 6 块的显存、表 1 激活对比、表 2 最小块长），2026-11-30 查阅
- Jacobs 等，[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)，arXiv 2309.14509，2023-09（3.1 节两次 all-to-all，3.2 节通信量 4Nh/P 及与 Megatron 序列并行的对比，3.3 节与 ZeRO-3 结合，3.4 节注意力无关性），2026-11-30 查阅
- NVIDIA Megatron-Core，[Context parallelism](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html)（与序列并行的区别、KV 的 all-gather / reduce-scatter 以环形点对点实现、因果掩码负载均衡、`context_parallel_size`、激活按 CP 度缩小），2026-11-30 查阅
- Hsieh 等，[RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)，arXiv 2404.06654，2024-04（COLM 2024；3 节四类任务，4 节 13 个任务、每长度 500 条、有效长度的阈值定义），2026-11-30 查阅
- Dao-AILab，[flash-attention](https://github.com/Dao-AILab/flash-attention) 的 `flash_attn/flash_attn_interface.py` 中 `flash_attn_varlen_func`（`cu_seqlens_q`、`cu_seqlens_k`、`max_seqlen_q`、`max_seqlen_k`），main 分支，2026-11-30 查阅
