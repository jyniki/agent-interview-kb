# MoE 训练

> 层级：垂类 · training · 预计 180 分钟 · 题目：[questions.md](questions.md)
> 前置：[07 RL 训练框架、并行与显存估算](../07-training-systems/README.md)（DP/TP/PP/ZeRO、ring all-reduce、每参数 16 字节）、[03 GRPO 及其变体](../03-grpo-family/README.md)（token 级与序列级重要性比率）
> 相关：MoE 推理部署（EP 部署、专家负载、显存与带宽）见 [inference/07 MoE 推理与专家并行](../../inference/07-moe-inference/README.md)；all-to-all 等通信原语的通用推导见 [core/15 GPU 与性能基础](../../../core/15-gpu-performance/README.md)

## 1 这一章解决什么问题

稠密模型的参数量和每个 token 的计算量绑在一起：参数翻倍，训练和推理的 FLOPs 也翻倍。混合专家（Mixture-of-Experts，MoE）把 FFN 换成很多个并列的“专家”，每个 token 只让路由器挑出的几个专家计算。总参数可以涨几十倍，每 token 的计算量只按激活的专家算。

代价是训练变难了，面试也主要问这些难处：

- 路由器容易塌缩到少数几个专家，被选中的专家训练得更快、更容易再被选中。要有负载均衡，而负载均衡的损失又会干扰主任务。
- 专家放在不同的卡上，token 要发过去再收回来，每层前向多两次 all-to-all，反向再两次，通信量和 top-k 成正比。
- 专家负载不均时，最慢的那张卡决定整步时间；静态形状的实现还要设容量上限，超出的 token 被丢弃。
- 路由是离散的 top-k。参数或数值的微小变化就能让 token 换专家，后训练和 RL 里重要性比率因此剧烈波动。

学完你应该能：

- 写出 MoE 层的输出式，说清 top-k、容量因子、token 丢弃的定义，算出给定 CF 的容量；
- 推出 Switch 辅助损失 `α·N·Σ f_i P_i` 的梯度，说明它为什么是负载变异系数平方的可导替身；
- 说出 router z-loss 的定义、梯度和它解决的数值问题；
- 讲清 DeepSeek-V3 的偏置法怎么更新、为什么只影响选择不影响门控值，以及批级平衡和序列级平衡的区别；
- 说出细粒度专家和共享专家各解决什么问题；
- 推出专家并行每层前向、反向各两次 all-to-all 的数据量，说清 EP 和 DP、TP、PP 怎么组合；
- 从 config 数出总参数和激活参数，估训练 FLOPs、模型状态显存和通信时间；
- 解释 MoE 在 RL 里为什么更不稳，Routing Replay 和 R3 分别重放什么。

DP、TP、PP、ZeRO 的基本推导在 [07 章第 3、4 节](../07-training-systems/README.md#3-数据并行张量并行流水线并行)，GSPO 序列级比率的推导在 [03 章第 5 节](../03-grpo-family/README.md#55-为什么对-moe-更稳)，这里只讲 MoE 多出来的部分。

**本章符号**（后文沿用）：

| 符号 | 含义 |
|---|---|
| T | 一批（或一组）里的 token 数 |
| E | 一层的路由专家数（Switch 论文记作 N，DeepSeek-V3 记作 N_r） |
| k | 每个 token 选的路由专家数（top-k） |
| h | 隐藏维 |
| d_e | 一个专家 FFN 的中间维 |
| p_{t,i} | token t 分给专家 i 的路由概率（softmax 或 sigmoid 之后） |
| g_{t,i} | 门控值，乘在专家输出上；未选中的专家为 0 |
| CF | 容量因子（capacity factor） |
| C | 专家容量：一个专家一步最多处理的 (token, 专家) 分配数 |
| f_i, P_i | 一批里分给专家 i 的 token 比例、路由概率的批内平均 |
| b_i, γ | 偏置法里专家 i 的偏置、偏置更新步长 |
| n_ep | 专家并行度（一个 EP 组的卡数） |

## 2 MoE 层：门控、top-k、容量与丢弃

### 2.1 定义

![MoE 层的一次前向：路由器选 top-k，专家有容量上限，被丢弃的分配只走残差](assets/moe-routing.svg)

Shazeer 等 2017 把 MoE 层写成 `y = Σ_i G(x)_i E_i(x)`（式 1）：G 是门控网络的输出，E_i 是第 i 个专家。G(x)_i = 0 的专家不用算，省计算靠的就是 G 的稀疏性。

门控的做法（式 2–5）：

```text
H(x)_i = (x·W_g)_i + StandardNormal() · Softplus((x·W_noise)_i)      噪声项帮助负载均衡
G(x)   = Softmax(KeepTopK(H(x), k))                                  KeepTopK 把前 k 名以外置为 −∞
```

放进 Transformer 后，MoE 层替换 FFN，前后有残差。Switch Transformer（式 1、2）去掉了噪声，路由器是一个线性层：

```text
p_i(x) = softmax(W_r · x)_i                        对 E 个专家的路由概率
y      = Σ_{i ∈ TopK(p(x), k)} p_i(x) · E_i(x)     只算选中的 k 个
```

几个变体的差别在门控值怎么取：

| 写法 | 门控值 | 出处 |
|---|---|---|
| Switch，k = 1 | 直接用 p_i，不重新归一化 | Switch 式 2 |
| GShard，k = 2 | 两个概率在选中的专家里归一化：g1/(g1+g2) | GShard 算法 1 第 6、16 行 |
| DeepSeek-V3 | 亲和度用 sigmoid；选中的 k 个再归一化 | DeepSeek-V3 式 13–15 |

top-1 时不能在选中的专家里归一化：归一化后门控恒为 1，乘在专家输出上的系数和路由器参数无关，路由器拿不到梯度（2.3 节代码第 1b 步验证）。这也是 Shazeer 2017 认为 k 至少要 2 的原因；Switch 用未归一化的 p_i 绕开了它。

路由器怎么学：top-k 选择本身不可导，梯度只经由门控值 g 流回路由器。被选中的专家，g 越大输出越重，主任务的梯度会告诉路由器“这个专家有用，g 应该更大”。没被选中的专家拿不到这个信号。

### 2.2 为什么每个专家要有容量上限

加速器上的张量形状通常要在编译时定下来（Switch 2.2 节）。一个专家这一步要处理多少 token 却取决于路由结果。做法是给每个专家开一个固定大小的缓冲区：

```text
C = ⌈ CF · k · T / E ⌉
```

Switch 是 k = 1 的情形（式 3：`tokens per batch / number of experts × capacity factor`）。GShard 是 k = 2、CF = 1：每组 S 个 token，每个专家的容量 2N/(G·E) = 2S/E（2 节）。

CF > 1 留出余量，容纳路由不均。超出容量的分配被丢弃（dropped tokens）：这个专家不算它，token 的表示只沿残差直接进入下一层。CF 越大，丢弃越少，但缓冲区按 C 分配，空着的部分照样占显存、照样参与计算。Switch 论文报告丢弃率通常低于 1%（2.2 节）。ST-MoE 推荐训练用 top-2、CF = 1.25，评估时 CF 可以调大（5 节）。

token 丢弃带来一个容易忽略的性质：**一个 token 的输出依赖同一批里的其他 token**。分配按顺序排位（GShard 算法 1 先排所有 token 的第一选择，再排第二选择），排在后面的 token 可能因为前面的 token 占满了专家而被丢弃。同一条样本放进不同的 batch，输出可能不一样。下一节代码第 4 步构造了这样的例子。DeepSeek-V3 在训练和推理中都不丢 token（2.1.2 节），靠的是负载均衡做得足够好，以及不设固定容量的实现。

### 2.3 实现：带容量上限的 MoE 层

下面的代码实现 top-k 路由、按 GShard 的顺序排位和丢弃，验证：不设容量时 MoE 层等于逐 token 的加权和；丢弃数等于各专家超出容量的部分之和；被丢弃的 token 输出就是残差；改别的 token 会改变一个 token 的输出；以及均匀随机路由下 CF 和丢弃率的关系。

```python
import math
import numpy as np


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def route(x, Wr, k):
    """x: [T, h]，Wr: [h, E]。返回 top-k 专家下标 [T, k] 和重新归一化后的门控 [T, k]。"""
    p = softmax(x @ Wr)                                   # [T, E] 路由概率
    idx = np.argsort(-p, axis=1)[:, :k]                   # [T, k] 按概率从大到小
    g = np.take_along_axis(p, idx, axis=1)
    return idx, g / g.sum(axis=1, keepdims=True), p


def moe_layer(x, Wr, experts, k, capacity=None):
    """带容量上限的 MoE 层，返回 (输出 [T, h], 被丢弃的 (token, 专家) 分配数)。
    分配顺序按 GShard 算法 1：先给所有 token 的第 1 选择排位，再排第 2 选择……
    超过容量的分配被丢弃，该项贡献为 0；残差 x 总会保留。"""
    T, _ = x.shape
    idx, g, _ = route(x, Wr, k)
    count = np.zeros(len(experts), dtype=int)
    keep = np.zeros((T, k), dtype=bool)
    for j in range(k):                                    # 第 j 选择
        for t in range(T):                                # token 顺序决定谁先占位
            e = idx[t, j]
            if capacity is None or count[e] < capacity:
                keep[t, j] = True
                count[e] += 1
    y = x.copy()                                          # 残差
    for t in range(T):
        for j in range(k):
            if keep[t, j]:
                W1, W2 = experts[idx[t, j]]
                y[t] += g[t, j] * (np.maximum(x[t] @ W1, 0) @ W2)
    return y, int((~keep).sum())


rng = np.random.default_rng(0)
T, h, f, E, k = 32, 16, 32, 8, 2
x = rng.normal(size=(T, h))
Wr = rng.normal(size=(h, E))
experts = [(rng.normal(size=(h, f)) / 4, rng.normal(size=(f, h)) / 4) for _ in range(E)]

# 1) 不设容量时，MoE 层就是 y = x + Σ_{i∈TopK} g_i E_i(x)，和逐 token 直接算一致
y, dropped = moe_layer(x, Wr, experts, k)
idx, g, p = route(x, Wr, k)
t = 5
ref = x[t] + sum(g[t, j] * (np.maximum(x[t] @ experts[idx[t, j]][0], 0) @ experts[idx[t, j]][1])
                 for j in range(k))
assert dropped == 0 and np.allclose(y[t], ref)

# 1b) top-1 时如果把门控在选中的专家里重新归一化，g 恒为 1，路由器拿不到任何梯度；
#     所以 Switch 用未归一化的 p_i 乘专家输出
_, g1, p1 = route(x, Wr, 1)
assert np.allclose(g1, 1) and (p1.max(1) < 1).all()

# 2) 容量 C = ceil(CF · T · k / E)。CF = 1 时每个专家最多 8 个分配
cap = math.ceil(1.0 * T * k / E)
assert cap == 8
y_cap, dropped = moe_layer(x, Wr, experts, k, capacity=cap)
load = np.bincount(idx.ravel(), minlength=E)
assert dropped == np.maximum(load - cap, 0).sum()        # 丢弃数 = 各专家超出容量的部分之和
print("load", load.tolist(), "dropped", dropped)

# 3) 两个选择都被丢掉的 token，MoE 层输出就是残差 x 本身
y1, _ = moe_layer(x, Wr, experts, 1, capacity=1)
idx1, _, _ = route(x, Wr, 1)
first_seen = {}
for tt in range(T):
    first_seen.setdefault(idx1[tt, 0], tt)
victims = [tt for tt in range(T) if first_seen[idx1[tt, 0]] != tt]   # 不是该专家的第一个 token
assert victims and all(np.allclose(y1[v], x[v]) for v in victims)

# 4) 有容量上限时，一个 token 的输出取决于同一批里别的 token：
#    把排在它前面的、同一专家的 token 换走，它就不再被丢弃
v = victims[0]
e = idx1[v, 0]
owner = first_seen[e]
x2 = x.copy()
x2[owner] = -x2[owner]                                    # 只改另一个 token
while route(x2, Wr, 1)[0][owner, 0] == e:
    x2[owner] = rng.normal(size=h)
y2, _ = moe_layer(x2, Wr, experts, 1, capacity=1)
assert not np.allclose(y2[v], y1[v])                     # token v 本身没变，输出却变了
assert np.allclose(moe_layer(x2, Wr, experts, 1)[0][v], moe_layer(x, Wr, experts, 1)[0][v])  # 不设容量则不受影响


# 5) 路由完全均匀随机时，CF 和丢弃比例的关系：T=4096、E=64、k=2，平均每专家 128 个分配
def drop_rate(cf, T=4096, E=64, k=2, trials=200, seed=1):
    r = np.random.default_rng(seed)
    cap = math.ceil(cf * T * k / E)
    tot = 0
    for _ in range(trials):
        choice = np.argsort(r.random((T, E)), axis=1)[:, :k]   # 每个 token 选 k 个不同专家
        load = np.bincount(choice.ravel(), minlength=E)
        tot += np.maximum(load - cap, 0).sum()
    return tot / (trials * T * k)


rates = {cf: round(float(drop_rate(cf)), 4) for cf in (1.0, 1.25, 1.5, 2.0)}
print(rates)
assert 0.03 < rates[1.0] < 0.05 and rates[1.25] < 0.001 and rates[2.0] == 0
```

输出：

```text
load [14, 9, 5, 10, 8, 6, 6, 6] dropped 9
{1.0: 0.0345, 1.25: 0.0001, 1.5: 0.0, 2.0: 0.0}
```

最后一组数字是**均匀随机**路由的下界（推导，用模拟验证）：T = 4096、E = 64、k = 2，平均每个专家 128 个分配，CF = 1 时仍有 3.45% 的分配被丢弃，因为负载服从近似二项分布，总有专家超过平均值；CF = 1.25 时降到 0.01%。真实路由比均匀随机更不均，所以负载均衡和 CF 要一起调。

## 3 负载均衡

### 3.1 为什么会塌缩

Shazeer 2017 第 4 节观察到：门控网络倾向于收敛到总给同几个专家大权重的状态。这是自我强化的：被选中的专家训练得更多、变得更好，于是更容易被选中。没被选中的专家拿不到梯度，一直停在初始化附近。

负载不均有两个后果。一是容量浪费：大部分参数没被训练。二是系统效率：专家分在不同卡上，最忙的卡决定这一层的耗时。若各卡计算正比于分到的 token 数，这一层的效率是 `平均负载 / 最大负载 = 1/(1 + MaxVio)`（推导），MaxVio 的定义见 3.4 节。

### 3.2 辅助损失：从 CV² 到 N·Σ f_i P_i

**Shazeer 2017 的两项损失**。定义专家 i 的重要性为一批里门控值之和 `Importance(X)_i = Σ_x G(x)_i`（式 6），损失是重要性的变异系数平方乘一个系数：`L_importance = w_importance · CV(Importance(X))²`（式 7）。重要性相等不代表 token 数相等：一个专家可能收到少量大权重的 token，另一个收到大量小权重的 token。于是附录 A 又加了一项 `L_load`，用噪声门控下“token 被选中的概率”之和作为负载的光滑估计（式 8–11）。

**Switch 合成一项**（式 4–6）：

```text
loss = α · N · Σ_{i=1}^{N} f_i · P_i
f_i  = (1/T) Σ_{x∈B} 1{argmax p(x) = i}        分给专家 i 的 token 比例，不可导
P_i  = (1/T) Σ_{x∈B} p_i(x)                    专家 i 的路由概率在批内的平均，可导
```

论文用 α = 10⁻²，在 10⁻¹ 到 10⁻⁵ 之间按 10 倍扫过（2.2 节）。乘 N 是为了让损失不随专家数变化：均匀路由时 f_i = P_i = 1/N，`Σ f_i P_i = 1/N`，乘 N 后恰好是 α。

**为什么是 f·P 而不是 f²**。我们真正想压低的是 token 比例的不均。可以写出一个等式（推导，3.5 节第一段代码第 4 步验证）：

```text
Σ f_i = 1，均值 1/N，总体方差 Var(f) = (1/N)Σ f_i² − 1/N²
CV(f)² = Var(f) / (1/N)² = N Σ f_i² − 1
所以  N Σ f_i² = 1 + CV(f)²
```

N·Σ f_i² 和 Shazeer 的 CV² 是同一个目标。问题是 f 由 argmax 算出，不可导。GShard 的说法是：想最小化 (c_e/S)² 的均值，但 c_e 来自 top-2 不可导，于是用平均门控 m_e 替换其中一个因子，写成 m_e·(c_e/S)（2 节）。Switch 的 f_i·P_i 是同一个替换：把 f_i² 里的一个 f_i 换成可导的 P_i。

**梯度怎么作用**（推导，3.5 节第一段代码第 1 步用数值梯度核对）。f 当常数，对 token t 的路由 logit z_{t,j} 求导：

```text
∂loss/∂z_{t,j} = (αN/T) Σ_i f_i · ∂p_{t,i}/∂z_{t,j}
               = (αN/T) Σ_i f_i · p_{t,i}(δ_ij − p_{t,j})
               = (αN/T) · p_{t,j} · ( f_j − Σ_i f_i p_{t,i} )
```

括号里是“专家 j 的负载”减去“按这个 token 的路由概率加权的平均负载”。负载高于平均的专家梯度为正，梯度下降把它的 logit 往下压；负载为 0 的专家梯度非正，logit 被往上抬。每个 token 的调整量还乘了 p_{t,j}：概率本来就小的专家，调整也小。

**DeepSeekMoE 的写法**。f 的分母变成 K′T，并乘 N′（式 12–14）：`f_i = N′/(K′T) Σ_t 1(token t 选中专家 i)`，N′、K′ 是路由专家数和激活的路由专家数。这样 top-k 时均匀负载下 f_i = 1，和 Switch 的 N·f_i 同一个尺度。DeepSeekMoE 还加了设备级平衡损失（式 15–17）：把专家按设备分组，对组内的 f 取平均、P 求和，只要求设备之间均衡，专家级的系数设小、设备级的设大（3.3 节）。理由是系统效率只看设备负载，专家级约束太强会伤效果。

### 3.3 router z-loss

ST-MoE 发现，最大规模下只把路由器放到 FP32 计算（Switch 的 selective precision）还不够稳（3.3 节）。它加了 router z-loss（式 5）：

```text
L_z(x) = (1/B) Σ_{i=1}^{B} ( log Σ_{j=1}^{N} exp(x_j^{(i)}) )²       x ∈ R^{B×N} 是路由器 logits
L_tot  = L_CE + c_B · L_B + c_z · L_z                                 （式 6）
```

论文扫参后取 c_z = 0.001。它在 Table 4 里对比了两种做法：收紧 Adafactor 的更新裁剪能稳住训练，但效果大幅下降；z-loss 稳住训练且效果不降。

**它在惩罚什么**。softmax 对 logits 整体平移不变，交叉熵和辅助损失都管不到 logits 的绝对大小，logits 可以一路漂大。z-loss 的梯度（推导，3.5 节第一段代码第 6 步核对）：

```text
∂L_z/∂x_j^{(i)} = (2/B) · lse_i · p_j^{(i)}        lse_i = log Σ_j exp(x_j^{(i)})
```

lse 为正时，每个 logit 都被往下拉，拉的幅度和它的概率成正比，相当于把整组 logits 往小推。

**为什么 logits 大会出问题**。ST-MoE 图 2 的解释：数越大舍入误差越大，BF16 的舍入误差最多是 FP32 的 65536 倍（有效位 8 位对 24 位，差 2¹⁶）。logits 的舍入误差经过 exp 变成概率的相对误差：`exp(z + δ)/exp(z) = e^δ`，δ 随 |z| 变大。3.5 节第一段代码第 7 步把 logits 平移 100 再舍入到 BF16，概率的最大相对误差从 1.5% 升到 51%。论文还说明 z-loss 不能用 clip logits 替代：clip 发生在舍入之后，本身就是更大的不连续（3.4 节）。

### 3.4 无辅助损失：偏置法

辅助损失有一个两难：系数小，负载不均；系数大，干扰主任务的梯度，效果下降（Wang 等 2024 图 2）。DeepSeek-V3 采用的偏置法（2.1.2 节，方法出自 Wang 等 2024）不往 loss 里加东西：

```text
g′_{i,t} = s_{i,t}   若 s_{i,t} + b_i ∈ TopK({s_{j,t} + b_j}, K_r)，否则 0      （V3 式 16）
```

- b_i 只用来**选**专家；乘在专家输出上的门控值仍由原始亲和度 s_{i,t} 归一化得到。
- 每步结束后看整批的专家负载：过载的专家 b_i −= γ，欠载的 b_i += γ。Wang 等的算法 1 写成 `b_i = b_i + u·sign(e_i)`，e_i 是平均负载减实际负载。
- V3 前 14.3T token 用 γ = 0.001，最后 500B token 用 γ = 0（4.2 节）。
- 偏置按**上一批**的负载更新。Wang 等指出，如果用当前序列的负载来决定当前 token 的路由，位置 t 的路由会依赖 t 之后的 token，破坏因果性，造成未来信息泄露（3 节）。

b 不在计算图里，loss 对 b 没有梯度，所以不会往主任务的梯度里加干扰项。Wang 等用 MaxVio 衡量不均衡（式 4）：

```text
MaxVio = ( max_i Load_i − 平均负载 ) / 平均负载
```

**互补的序列级损失**。V3 主要靠偏置法，但为了防止单条序列内极端不均，还加了一个系数极小的序列级平衡损失（式 17–20，α = 0.0001）。它和 DeepSeekMoE 的专家级损失同形，只是 f、P 在一条序列内统计。

**批级平衡和序列级平衡不一样**。V3 的 4.5.3 节指出，偏置法是批级约束，比序列级辅助损失更宽松：它不要求每条序列内部都平衡，专家可以按领域分工。论文在 1B 和 3B MoE 上的对比：批级辅助损失和偏置法达到相近的批级平衡时，验证 loss 也相近，都比序列级辅助损失好（论文报告 1B：2.258 对 2.253、2.253；3B：2.085 对 2.080、2.080）。3.5 节第二段代码第 4 步构造了两个领域各偏好一半专家的例子：合在一起的批级 MaxVio 约 0.12，单条序列的 MaxVio 约 1.12，一半专家闲着。序列级损失会惩罚这种专精，批级平衡不会。

### 3.5 实现：辅助损失、z-loss 和偏置法

第一段代码核对辅助损失和 z-loss 的梯度、`NΣf_i² = 1 + CV²`，并演示 BF16 下 logits 大小对概率误差的影响。

```python
import numpy as np


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def switch_aux(logits, alpha=1e-2):
    """Switch 式 4–6。logits: [T, N]。f 来自 argmax，不可导；P 是路由概率的批内平均。"""
    T, N = logits.shape
    p = softmax(logits)
    f = np.bincount(p.argmax(1), minlength=N) / T
    P = p.mean(0)
    return alpha * N * (f * P).sum(), f, P, p


def switch_aux_grad(logits, alpha=1e-2):
    """解析梯度：f 当常数，∂L/∂z_{t,j} = (αN/T) · p_{t,j} · (f_j − Σ_i f_i p_{t,i})。"""
    T, N = logits.shape
    _, f, _, p = switch_aux(logits, alpha)
    return alpha * N / T * p * (f - (p * f).sum(1, keepdims=True))


rng = np.random.default_rng(0)
T, N = 64, 8
z = rng.normal(size=(T, N)) + np.array([2.0, 1.0, 0, 0, 0, 0, 0, 0])   # 专家 0、1 偏热

# 1) 解析梯度和数值梯度一致（f 在微小扰动下不变）
g = switch_aux_grad(z)
eps, num = 1e-6, np.zeros_like(z)
_, f0, _, _ = switch_aux(z)
for t in range(T):
    for j in range(N):
        zp, zm = z.copy(), z.copy()
        zp[t, j] += eps
        zm[t, j] -= eps
        p_p, p_m = softmax(zp).mean(0), softmax(zm).mean(0)
        num[t, j] = 1e-2 * N * (f0 * (p_p - p_m)).sum() / (2 * eps)
assert np.allclose(g, num, atol=1e-9)

# 2) 梯度方向：f_j 高于加权平均的专家，logit 被往下压；f_j = 0 的专家被往上抬
assert (g[:, 0] > 0).all()                  # 最热的专家 0：梯度为正，梯度下降让它变小
cold = f0 == 0                              # 一次都没被选中的专家
assert cold.any() and (g[:, cold] <= 0).all()

# 3) 均匀路由时 Σ f_i P_i = 1/N，乘 N 后损失恰好等于 α，和专家数无关
for n in (4, 16, 64):
    f = P = np.full(n, 1 / n)
    assert np.isclose(1e-2 * n * (f * P).sum(), 1e-2)

# 4) 如果把 P 换成 f 本身：N Σ f_i² = 1 + CV(f)²（总体方差口径）
#    所以 Switch 损失是 “1 + 负载变异系数平方” 的可导替身，和 Shazeer 2017 的 CV² 是同一个目标
f = np.bincount(rng.integers(0, N, 1000), minlength=N) / 1000
cv2 = f.var() / f.mean() ** 2
assert np.isclose(N * (f ** 2).sum(), 1 + cv2)

# 5) 只用辅助损失做梯度下降，负载会被拉平（这里只训练每个专家的 logit 偏置 b）
b = np.array([2.0, 1.0, 0, 0, 0, 0, 0, 0])
noise = rng.normal(size=(4096, N))
cv_hist = []
for step in range(300):
    logits = noise + b
    _, f, _, _ = switch_aux(logits)
    cv_hist.append(f.std() / f.mean())
    b -= 50 * switch_aux_grad(logits).sum(0)  # 学习率只影响速度
print("CV", round(cv_hist[0], 3), "->", round(cv_hist[-1], 3))
assert cv_hist[0] > 1.0 and cv_hist[-1] < 0.1


# 6) router z-loss：L_z = mean_t (logsumexp_j z_{t,j})²，∂L_z/∂z_{t,j} = (2/T) · lse_t · p_{t,j}
def z_loss(z):
    m = z.max(1, keepdims=True)
    lse = (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]
    return (lse ** 2).mean(), lse


zz = rng.normal(size=(16, N)) * 3 + 20      # logits 整体偏大
Lz, lse = z_loss(zz)
gz = 2 / len(zz) * lse[:, None] * softmax(zz)
num = np.zeros_like(zz)
for t in range(16):
    for j in range(N):
        a, c = zz.copy(), zz.copy()
        a[t, j] += 1e-5
        c[t, j] -= 1e-5
        num[t, j] = (z_loss(a)[0] - z_loss(c)[0]) / 2e-5
assert np.allclose(gz, num, rtol=1e-5)
# softmax 对整体平移不变，交叉熵管不到 logits 的绝对大小；z-loss 管得到：
# 给每个 token 的 logits 都加常数 c，路由概率不变，z-loss 随 (lse + c)² 变化
assert np.allclose(softmax(zz), softmax(zz - 20)) and z_loss(zz - 20)[0] < z_loss(zz)[0] / 10
print("z-loss", round(z_loss(zz)[0], 1), "->", round(z_loss(zz - 20)[0], 1))


# 7) 为什么要小 logits：BF16 只有 8 位有效位（7 位显式尾数）。logit 越大，舍入的绝对误差越大，
#    经过 exp 后变成概率的相对误差
def to_bf16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000          # 就近舍入到偶数
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


def max_prob_rel_err(scale, shift):
    zt = rng.normal(size=(2000, N)) * scale + shift
    p, q = softmax(zt), softmax(to_bf16(zt))
    return np.abs(q / p - 1).max()


small, large = max_prob_rel_err(1, 0), max_prob_rel_err(1, 100)
print("BF16 logits 的概率最大相对误差:", round(small, 4), round(large, 3))
assert small < 0.02 and large > 0.2
# 位数对比：FP32 有 24 位有效位，BF16 有 8 位，舍入误差相差 2^16 = 65536 倍（ST-MoE 图 2 的说法）
assert 2 ** (24 - 8) == 65536
```

输出：

```text
CV 1.544 -> 0.0
z-loss 613.6 -> 24.2
BF16 logits 的概率最大相对误差: 0.0148 0.507
```

第 5 步只训练每个专家的 logit 偏置，辅助损失把负载的变异系数从 1.54 降到接近 0。第 6 步里，给 logits 整体减 20，路由概率不变，z-loss 从 613.6 降到 24.2。

第二段代码实现偏置法，验证：负载被拉平；门控值不受偏置影响；γ 决定收敛速度和稳态抖动；批级平衡和序列级平衡的差别。

```python
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def route_with_bias(s, b, k):
    """DeepSeek-V3 式 16：用 s + b 选 top-k，门控值仍取原始 s 再在选中的里归一化（式 13）。"""
    idx = np.argsort(-(s + b), axis=1)[:, :k]
    g = np.take_along_axis(s, idx, axis=1)
    return idx, g / g.sum(1, keepdims=True)


rng = np.random.default_rng(0)
T, N, k, gamma = 4096, 16, 4, 1e-3
skew = np.linspace(0.3, -0.3, N)                 # 专家天然冷热不均：前面的专家亲和度系统性偏高

# 1) 偏置法：每步统计整批负载，过载的专家 b −= γ，欠载的 b += γ（Wang 等 2024 算法 1，用 sign）
b = np.zeros(N)
maxvio = []
for step in range(1500):
    s = sigmoid(rng.normal(size=(T, N)) * 0.5 + skew)   # [T, N] 亲和度，每步一批新 token
    idx, g = route_with_bias(s, b, k)
    load = np.bincount(idx.ravel(), minlength=N)
    mean = T * k / N
    maxvio.append((load.max() - mean) / mean)          # MaxVio（Wang 等式 4）
    b += gamma * np.sign(mean - load)                  # 按上一批的负载更新，不看当前 token
print("MaxVio", round(maxvio[0], 3), "->", round(np.mean(maxvio[-100:]), 3))
assert maxvio[0] > 0.7 and np.mean(maxvio[-100:]) < 0.1

# 2) 偏置只改“选谁”，不改门控值：选中专家的门控仍由原始 s 决定
s = sigmoid(rng.normal(size=(8, N)) * 0.5 + skew)
idx, g = route_with_bias(s, b, k)
for t in range(8):
    raw = s[t, idx[t]]
    assert np.allclose(g[t], raw / raw.sum())
# 偏置大致抵消了天然冷热：热的专家 b 更低
assert np.corrcoef(b, skew)[0, 1] < -0.9

# 3) 每步 b 只变 ±γ，所以 γ 决定收敛速度和稳态抖动：γ 小收敛慢，γ 大稳态在平衡点附近来回跳
def run(gamma, steps=1500, seed=1):
    r = np.random.default_rng(seed)
    b, hist = np.zeros(N), []
    for _ in range(steps):
        s = sigmoid(r.normal(size=(T, N)) * 0.5 + skew)
        load = np.bincount(route_with_bias(s, b, k)[0].ravel(), minlength=N)
        mean = T * k / N
        hist.append((load.max() - mean) / mean)
        b += gamma * np.sign(mean - load)
    first = next((i for i, v in enumerate(hist) if v < 0.1), steps)
    return first, float(np.mean(hist[-200:]))


slow, mid, fast = run(1e-4), run(1e-3), run(1e-2)
print("γ=1e-4/1e-3/1e-2：首次低于 0.1 的步数", slow[0], mid[0], fast[0],
      "稳态 MaxVio", round(slow[1], 3), round(mid[1], 3), round(fast[1], 3))
assert slow[0] > mid[0] > fast[0]                 # γ 越大收敛越快
assert fast[1] > mid[1]                           # 但稳态抖动更大

# 4) 批级平衡 ≠ 序列级平衡：两个“领域”的序列各偏好一半专家，合起来整批是平衡的
dom_a = np.r_[np.ones(N // 2), np.zeros(N // 2)]          # 领域 A 偏好前 8 个专家
seq_a = sigmoid(rng.normal(size=(512, N)) * 0.3 + 2 * dom_a - 1)
seq_b = sigmoid(rng.normal(size=(512, N)) * 0.3 + 1 - 2 * dom_a)
batch = np.vstack([seq_a, seq_b])
zero = np.zeros(N)
load_batch = np.bincount(route_with_bias(batch, zero, k)[0].ravel(), minlength=N)
load_a = np.bincount(route_with_bias(seq_a, zero, k)[0].ravel(), minlength=N)
mean_b, mean_a = len(batch) * k / N, len(seq_a) * k / N
vio_batch = (load_batch.max() - mean_b) / mean_b
vio_seq = (load_a.max() - mean_a) / mean_a
print("批级 MaxVio", round(vio_batch, 3), "序列级 MaxVio", round(vio_seq, 3))
assert vio_batch < 0.3 and vio_seq > 0.9        # 整批平衡，单条序列里一半专家闲着
# 序列级辅助损失会惩罚这种“领域专精”，批级平衡（偏置法、批级辅助损失）不会

# 5) 为什么不能用当前序列的负载来定当前 token 的路由：位置 t 的路由会依赖 t 之后的 token，
#    推理时还没生成这些 token，训练和推理不一致（Wang 等 2024 称为 future token leakage）
```

输出：

```text
MaxVio 0.79 -> 0.055
γ=1e-4/1e-3/1e-2：首次低于 0.1 的步数 592 61 8 稳态 MaxVio 0.051 0.058 0.124
批级 MaxVio 0.117 序列级 MaxVio 1.117
```

这个例子里专家的亲和度有 ±0.3 的系统偏差，MaxVio 从 0.79 降到约 0.06。γ = 10⁻⁴ 要约 600 步才把 MaxVio 压到 0.1 以下，γ = 10⁻² 只要 8 步，但稳态 MaxVio 从约 0.06 升到 0.12：每步 ±γ 的固定步长让偏置在平衡点附近来回跳。具体步数取决于这个玩具设定，只看相对关系。

## 4 细粒度专家与共享专家

DeepSeekMoE 认为传统 top-k MoE 有两个问题（1 节）：专家数少时，一个专家要学很多种知识，难以专精（knowledge hybridity）；不同专家可能都要学一些公共知识，参数冗余（knowledge redundancy）。对应两个改动：

**细粒度专家切分**（3.1 节）。专家总参数和计算量不变，把每个专家的 FFN 中间维缩小到 1/m，专家数变成 mN，激活数变成 mK（式 6–8）。每 token 的计算量不变，可选的组合多了很多。论文的例子：N = 16、top-2 有 C(16,2) = 120 种组合；每个专家切成 4 份，变成 64 选 8，有 C(64,8) = 4,426,165,368 种。

**共享专家隔离**（3.2 节）。再拿出 K_s 个专家作为共享专家，每个 token 都过它们，不经路由器；为了保持计算量不变，路由专家的激活数减到 mK − K_s（式 9–11）。共享专家学公共知识，路由专家专注于各自的部分。论文注明共享专家的原型来自 DeepSpeed-MoE（Rajbhandari 等 2022），区别是 DeepSeekMoE 从算法角度出发。

DeepSeek-V3 的配置（4.2 节和 config.json）：61 层，前 3 层是稠密 FFN，其余每层 1 个共享专家 + 256 个路由专家，每个专家中间维 2048，每 token 激活 8 个路由专家。可以核对：`(1 + 8) × 2048 = 18432`，正好等于前 3 层稠密 FFN 的中间维，即每 token 激活的 FFN 计算量和一个稠密 FFN 相同（第 6 节代码核对）。

细粒度不是免费的，代价主要在系统上（推导）：

- 专家小了，每个专家的 GEMM 也小，算力利用率下降；要靠 grouped GEMM 把多个专家的矩阵乘合在一个 kernel 里。
- k 变大，每个 token 要发往的专家数变多。第 5 节会推出 all-to-all 的数据量和 k 成正比、和 E 无关，所以细粒度会直接放大 EP 通信。DeepSeek-V3 用节点限制路由来压它。
- 路由器参数是 h × E，E 变大后路由器略大，但相对专家参数可以忽略。

## 5 专家并行：两次 all-to-all 与并行组合

### 5.1 为什么要专家并行

Shazeer 2017 第 3.1 节提出了“batch 缩小”问题：一批 b 个样本，每个专家只收到约 kb/n 个（n 是专家数），远小于 b，算力利用率很低。它的解法是混合数据并行和模型并行：非专家层和门控按数据并行复制；每个专家只放一份，分在不同设备上。d 个设备各处理 b 个样本，每个专家收到约 kbd/n 个，扩大了 d 倍。这就是专家并行（EP）。

EP 和其他并行方式的区别：

| | 切什么 | 每层通信 |
|---|---|---|
| DP | 不切参数，切数据 | 每步一次梯度 all-reduce |
| TP | 切每个矩阵 | 每层前向、反向各 2 次 all-reduce（07 章 3.2 节） |
| EP | 不切单个专家，把不同专家放不同卡；非专家部分像 DP 一样复制 | 每个 MoE 层前向 2 次、反向 2 次 all-to-all |

### 5.2 两次 all-to-all

一个 EP 组有 n_ep 张卡，每张卡放 E/n_ep 个专家，同时各自处理一份不同的数据。一个 MoE 层的前向：

1. 每张卡对自己的 token 算路由，得到每个 token 去哪 k 个专家。
2. **dispatch（第一次 all-to-all）**：按目标专家所在的卡，把 token 的隐藏向量（h 维）分桶发出去。每张卡同时也从所有卡收到发给本卡专家的 token。
3. 每张卡上的专家处理收到的 token。
4. **combine（第二次 all-to-all）**：把专家输出（h 维）按原路发回 token 所在的卡。
5. 原卡上按门控值加权求和，加残差。

Switch 5.4 节给出了张量形状：dispatch 前每张卡持有 [n, E, C, d_model]（按 n 维切分），all-to-all 之后改成按 E 维切分。反向对称：combine 的反向是把输出梯度发给专家所在的卡，dispatch 的反向是把输入梯度发回来，又是两次。所以每个 MoE 层每步**前向 2 次、反向 2 次** all-to-all。

**数据量**（推导）。设路由均匀、每个 (token, 专家) 对单独发一份。一个 token 在前向发出的字节数：

```text
dispatch：k 份 × h × (n_ep − 1)/n_ep × 每元素字节（落在本卡的不用发）
combine ：同样 k 份 × h × (n_ep − 1)/n_ep × 每元素字节
```

两个性质：数据量**和 k 成正比**，**和专家总数 E 无关**。E 从 256 加到 1024，每 token 的通信不变；k 从 8 降到 4，通信减半。如果同一张卡上的多个专家只发一份，期望份数从 k 降到 `n_ep · (1 − C(E − E/n_ep, k) / C(E, k))`。

和 TP 比：TP = 8 切同一个 FFN，前向一次 all-reduce，每 token 每卡发 `2(t − 1)/t · h` 个元素（07 章 3.1 节）。EP（n_ep = 64、k = 8）一个 MoE 层前向的数据量约是它的 9 倍（第 6 节代码核对），主要差在乘了 k。all-to-all 在不同拓扑下的耗时模型见 [core/15 GPU 与性能基础](../../../core/15-gpu-performance/README.md)。

GShard 在 TPU 上测得 AllToAll 的耗时随分区数次线性增长（5.2 节、图 9）；在 GPU 集群上，跨节点的 all-to-all 受 IB 带宽限制，所以要把流量尽量留在节点内。

### 5.3 DeepSeek-V3 的做法

- 2048 张 H800。PP = 16，EP = 64 跨 8 个节点，ZeRO-1 数据并行，不用 TP（3.2 节）。每层的路由专家均匀放在 64 张卡上（4.2 节）。
- 跨节点 all-to-all 和 PP 通信让计算通信比约为 1:1，靠 DualPipe 把一对前向、反向 chunk 的 attention、dispatch、MLP、combine 交错重叠（3.2.1 节）。
- **节点限制路由**：每个 token 最多发往 M = 4 个节点，按每个节点上专家的最高若干个亲和度之和选节点（2.1.2 节）。token 先经 IB 发到目标节点上同一槽位的卡，再经 NVLink 转发到具体专家所在的卡。论文给出 NVLink 160 GB/s、IB 50 GB/s，约 3.2 倍；每个 token 在每个节点平均可选 3.2 个专家而不增加 NVLink 开销，只用 20 个 SM 就能跑满两种带宽（3.2.2 节）。
- **低精度通信**：dispatch 前的激活量化成 FP8，combine 保留 BF16（3.3.3 节）。

### 5.4 和 DP、TP、PP 怎么组合

EP 组里每张卡处理不同的数据，所以对非专家参数来说，EP 组就是数据并行组的一部分。两类参数的梯度归约组不同：

- 非专家参数（attention、embedding、共享专家、路由器）：在所有处理不同数据、持有同一份参数的卡上 all-reduce。V3 里是 2048 / 16 = 128 张卡。
- 专家参数：一个专家只在 EP 组的一张卡上。专家的数据并行度（expert data parallel）是总卡数 ÷ (PP × TP × EP)，V3 里是 2048 / (16 × 64) = 2。专家梯度只在这 2 张卡之间归约。
- ZeRO 或分布式优化器同样要按这两组分别切分优化器状态。

Megatron-Core 的 MoE 文档给出的经验（2026-11 查阅）：模型并行尽量小、数据并行尽量大；EP × TP 尽量放在一个 NVLink 域（通常 8 卡）内，跨节点扩展优先加 PP；DeepSeek-V3 这样的大模型 EP 通信会超出 NVLink 带宽，要靠 A2A 与计算重叠。它还提出 MoE Parallel Folding：attention 层用 TP × CP × DP × PP，MoE 层用 ETP × EP × EDP × PP，两套切分解耦。传统做法要求 EP 是 DP 的子组（EP ≤ DP）；解耦后，例如 attention 用 TP = 4、CP = 2、DP = 8，MoE 层可以用 ETP = 1、EP = 64。专家 FFN 本身较小，再用 TP 切会让 GEMM 更碎、通信更多，所以 MoE 层通常 ETP = 1。

显存上，Megatron-Core 文档的表格写 EP 把 MoE 层的权重和优化器状态切成 1/n_ep，峰值激活约不变，但会随负载均衡情况变化：负载不均时，某张卡收到的 token 远多于平均，激活峰值跟着涨。

## 6 数值例子：参数量、FLOPs、显存与通信

### 6.1 估算口径

- **总参数**：所有专家都要存、都要有优化器状态。显存按总参数算，混合精度 Adam 每参数 16 字节（07 章 2.1 节）。
- **激活参数**：每 token 实际参与计算的参数，等于非专家参数 + (k + 共享专家数) × 一个专家 + 路由器。
- **训练 FLOPs**：Kaplan 等的口径是每 token 约 6N（前向 2N、反向 4N，N 为非嵌入参数，忽略注意力里和序列长度相关的项）。MoE 把 N 换成激活参数（推导：没被选中的专家不做乘加）。下面为简单起见，把嵌入也算进激活参数，偏保守。

一个专家是 SwiGLU，参数 3·h·d_e。DeepSeek-V3：`3 × 7168 × 2048 ≈ 44.0M`。

### 6.2 实现：从 config 数参数、估 FLOPs 和通信

注意力参数沿用 [inference/01 第 3.2 节](../../inference/01-kv-cache-memory/README.md) 的 MLA 和 GQA 数法。

```python
from math import comb

# 摘自 Hugging Face config.json（2026-11 查阅），只留估算要用的字段
DEEPSEEK_V3 = dict(h=7168, L=61, V=129280, dense_layers=3, d_ff=18432, d_e=2048,
                   n_routed=256, n_shared=1, k=8, attn="mla", n_h=128, q_r=1536, kv_r=512,
                   d_nope=128, d_rope=64, d_v=128)
QWEN3_30B_A3B = dict(h=2048, L=48, V=151936, dense_layers=0, d_ff=6144, d_e=768,
                     n_routed=128, n_shared=0, k=8, attn="gqa", n_h=32, n_kv=4, d_head=128)


def attn_params(c):
    h = c["h"]
    if c["attn"] == "mla":
        nh, qr, kr = c["n_h"], c["q_r"], c["kv_r"]
        dn, dr, dv = c["d_nope"], c["d_rope"], c["d_v"]
        return (h * qr + qr + qr * nh * (dn + dr) + h * (kr + dr) + kr
                + kr * nh * (dn + dv) + nh * dv * h)
    nh, nk, hd = c["n_h"], c["n_kv"], c["d_head"]
    return h * nh * hd + 2 * h * nk * hd + nh * hd * h + 2 * hd


def moe_params(c):
    """返回 (总参数, 每 token 激活参数, 一个路由专家的参数)。专家是 SwiGLU：3·h·d_e。"""
    h, L, V = c["h"], c["L"], c["V"]
    e = 3 * h * c["d_e"]
    router = h * c["n_routed"]
    n_moe = L - c["dense_layers"]
    base = L * (attn_params(c) + 2 * h) + h + 2 * V * h + c["dense_layers"] * 3 * h * c["d_ff"]
    total = base + n_moe * ((c["n_routed"] + c["n_shared"]) * e + router)
    active = base + n_moe * ((c["k"] + c["n_shared"]) * e + router)
    return total, active, e


# 1) 总参数和激活参数：和模型卡、论文对上
tot, act, e = moe_params(DEEPSEEK_V3)
assert round(tot / 1e9) == 671 and 37 < act / 1e9 < 38          # 论文：671B 总参数、37B 激活（不含 MTP 模块）
assert round(e / 1e6, 1) == 44.0                                # 一个路由专家约 44M 参数
q_tot, q_act, _ = moe_params(QWEN3_30B_A3B)
assert round(q_tot / 1e9, 1) == 30.5 and 3.3 <= q_act / 1e9 < 3.4      # 模型卡：30.5B / 3.3B（3.35 截断写法）
routed_share = (DEEPSEEK_V3["L"] - 3) * 256 * e / tot
print(f"V3 {tot/1e9:.1f}B / {act/1e9:.2f}B，路由专家占总参数 {routed_share:.1%}")
assert round(routed_share, 3) == 0.974

# 2) 训练 FLOPs ≈ 6 × 激活参数 × token 数（Kaplan 等的 6N 口径，忽略注意力的 s 相关项）
#    显存按总参数算：混合精度 Adam 每参数 16 字节（07 章 2.1 节）
flops_per_token = 6 * act
assert round(flops_per_token / 1e9) == 225
assert round(6 * tot / flops_per_token, 1) == 17.9             # 同样总参数的稠密模型要 17.9 倍计算
assert round(16 * tot / 1e12, 1) == 10.7                       # 全部模型状态约 10.7 TB

# 共享专家 + 8 个路由专家的中间维合起来，正好等于前 3 层稠密 FFN 的中间维
assert (DEEPSEEK_V3["n_shared"] + DEEPSEEK_V3["k"]) * DEEPSEEK_V3["d_e"] == DEEPSEEK_V3["d_ff"] == 18432

# 3) 细粒度专家：同样的激活计算量，组合数暴增（DeepSeekMoE 3.1 节的例子）
assert comb(16, 2) == 120 and comb(64, 8) == 4_426_165_368


# 4) EP 的 all-to-all：每个 MoE 层前向 dispatch、combine 各一次，反向再各一次
def a2a_bytes_per_token(h, k, n_ep, E, bytes_dispatch, bytes_combine, dedup=False):
    """一个 token 在一个 MoE 层前向发出的字节数（dispatch + combine）。
    路由均匀随机、E 个专家平均放在 n_ep 张卡上。dedup=False：每个 (token, 专家) 对发一份；
    dedup=True：同一张卡上的多个专家只发一份，期望目标卡数 = n_ep·(1 − C(E−E/n_ep, k)/C(E, k))"""
    per_gpu = E // n_ep
    if dedup:
        copies = n_ep * (1 - comb(E - per_gpu, k) / comb(E, k))
    else:
        copies = k
    remote = copies * (n_ep - 1) / n_ep                             # 落在本卡的不用发
    return remote * h * (bytes_dispatch + bytes_combine), copies


h, k, E = 7168, 8, 256
b_naive, c_naive = a2a_bytes_per_token(h, k, 64, E, 1, 2)          # V3：dispatch 用 FP8，combine 用 BF16
b_dedup, c_dedup = a2a_bytes_per_token(h, k, 64, E, 1, 2, dedup=True)
print(f"每 token 每层前向：不去重 {b_naive/1e3:.1f} KB，按卡去重 {b_dedup/1e3:.1f} KB（{c_dedup:.2f} 份）")
assert round(b_naive / 1e3, 1) == 169.3 and round(c_dedup, 2) == 7.68
# 和专家数 E 无关、和 k 成正比：k 从 8 降到 4，通信减半
assert a2a_bytes_per_token(h, 4, 64, E, 1, 2)[0] * 2 == b_naive
assert a2a_bytes_per_token(h, k, 64, 1024, 1, 2)[0] == b_naive
# 对比 TP=8 切同一个 FFN：前向一次 all-reduce，每 token 发 2(t−1)/t·h 个元素（07 章 3.1 节）。
# 都按 BF16 算，EP 一层前向的数据量约是它的 9 倍，主要因为乘了 k
ep_bf16 = a2a_bytes_per_token(h, k, 64, E, 2, 2)[0]
tp_bf16 = 2 * (8 - 1) / 8 * h * 2
assert round(ep_bf16 / tp_bf16, 1) == 9.0

# 节点限制路由：每个 token 最多去 M = 4 个节点，跨节点（IB）每个节点只发一份，
# 到了节点内再用 NVLink 转发给具体的卡。8 个专家分在 4 个节点，平均每节点 2 个专家
ib_copies_limit = 4
ib_copies_free = 8 * (1 - comb(E - 32, k) / comb(E, k))           # 不限节点时期望跨到几个节点（8 节点，每节点 32 个专家）
print(f"不限节点时期望去 {ib_copies_free:.2f} 个节点；限制后最多 {ib_copies_limit} 个")
assert round(ib_copies_free, 2) == 5.29

# 5) 计算和通信之比：专家 FFN 前向每 token 2·k·3·h·d_e FLOPs
expert_flops = 2 * k * 3 * h * 2048
assert round(expert_flops / 1e6) == 705
assert round(expert_flops / b_naive) == 4161                       # 约 4000 FLOP/字节

# 6) V3 的切分：PP=16、EP=64，层平均分（推导，忽略首尾层的差别）
expert_per_gpu = (61 - 3) * 256 * e / (16 * 64)                    # 每卡只放 1/16 的层、每层 1/64 的专家
non_expert = tot - (61 - 3) * 256 * e
non_expert_per_gpu = non_expert / 16                                # 非专家参数在 EP 组内不切，按 PP 切
print(f"每卡路由专家 {expert_per_gpu/1e9:.2f}B，非专家 {non_expert_per_gpu/1e9:.2f}B")
assert round(expert_per_gpu / 1e9, 2) == 0.64 and round(non_expert_per_gpu / 1e9, 2) == 1.07

# 7) 预训练总计算量和隐含的每卡吞吐（推导；未计注意力的 s 相关项和 MTP 模块）
total_flops = flops_per_token * 14.8e12                             # 论文：14.8T token
gpu_seconds = 2.664e6 * 3600                                        # 论文：预训练 2.664M H800 GPU 小时
print(f"预训练 ≈ {total_flops:.2e} FLOPs，隐含每卡 {total_flops / gpu_seconds / 1e12:.0f} TFLOPS")
assert round(total_flops / 1e24, 2) == 3.33 and round(total_flops / gpu_seconds / 1e12) == 348
non_routed = tot - (61 - 3) * 256 * e
assert round(non_routed / 1e9, 1) == 17.1 and round((61 - 3) * 8 * e / 1e9, 1) == 20.4

# 8) 每卡模型状态（推导，按 07 章每参数 16 字节、未计 ZeRO-1 切分和 V3 的低精度优化器状态）
per_gpu_params = expert_per_gpu + non_expert_per_gpu
assert round(16 * per_gpu_params / 1e9, 1) == 27.3
# 2048 张卡（论文）÷ PP 16 = 128 份非专家参数副本；÷ (PP 16 × EP 64) = 每个专家只有 2 份副本。
# 所以非专家参数的梯度在 128 张卡上归约，专家参数的梯度只在 2 张卡上归约
assert 2048 // 16 == 128 and 2048 // (16 * 64) == 2
# 专家在 EP 组内切开，每卡只有 256/64 = 4 个路由专家/层；非专家部分在 EP 组的 64 张卡上各有一份
assert 256 // 64 == 4

# 9) 计算和通信谁快：每 token 每层专家计算 705 MFLOPs，发出 169 KB。
#    假设全部走 IB（50 GB/s，论文给的数），每卡有效算力取第 7 步推出的 348 TFLOPS
t_comm = b_naive / 50e9
t_comp = expert_flops / (total_flops / gpu_seconds)
print(f"每 token 每层：通信 {t_comm*1e6:.2f} µs，专家计算 {t_comp*1e6:.2f} µs")
assert round(t_comm * 1e6, 2) == 3.39 and round(t_comp * 1e6, 2) == 2.03
# 节点限制 + 节点内转发：跨 IB 的每个节点只发一份、combine 在节点内先累加再回传，
# 每 token 每层跨 IB 最多 4 份（偏保守：不扣掉落在本节点的那份）
t_ib = ib_copies_limit * h * (1 + 2) / 50e9
print(f"节点限制后 IB 时间 ≤ {t_ib*1e6:.2f} µs，和专家计算之比 {t_ib / t_comp:.2f}")
assert round(t_ib * 1e6, 2) == 1.72 and 0.8 < t_ib / t_comp < 0.9   # 和论文说的约 1:1 是同一量级
```

输出：

```text
V3 671.0B / 37.55B，路由专家占总参数 97.4%
每 token 每层前向：不去重 169.3 KB，按卡去重 162.5 KB（7.68 份）
不限节点时期望去 5.29 个节点；限制后最多 4 个
每卡路由专家 0.64B，非专家 1.07B
预训练 ≈ 3.33e+24 FLOPs，隐含每卡 348 TFLOPS
每 token 每层：通信 3.39 µs，专家计算 2.03 µs
节点限制后 IB 时间 ≤ 1.72 µs，和专家计算之比 0.85
```

### 6.3 逐项读数

以 DeepSeek-V3 为例（config 和论文 4.2 节、3.2 节的配置；以下是推导）：

```text
参数
  总参数 671.0B，激活参数 37.55B（论文写 671B / 37B，不含 MTP 模块）
  路由专家：58 层 × 256 × 44.0M ≈ 653.9B，占总参数 97.4%
  非路由部分 17.1B；每 token 激活的路由专家 58 × 8 × 44.0M ≈ 20.4B
  Qwen3-30B-A3B（48 层、128 选 8、无共享专家）：30.5B / 3.35B，和模型卡的 30.5B / 3.3B 对上

FLOPs
  每 token 6 × 37.55B ≈ 225 GFLOPs；同样 671B 的稠密模型要 17.9 倍
  预训练 14.8T token：225e9 × 14.8e12 ≈ 3.33e24 FLOPs
  论文预训练 2.664M H800 GPU 小时 → 隐含每卡约 348 TFLOPS（未计注意力的 s 相关项，是粗估）

显存（每参数 16 字节，未计 ZeRO-1 切分，也未计 V3 实际用的 FP8 计算和 BF16 优化器状态）
  全部模型状态 16 × 671B ≈ 10.7 TB
  PP = 16、EP = 64：每卡路由专家 0.64B 参数 + 非专家 1.07B 参数 ≈ 27.3 GB 模型状态

通信（每 token、每个 MoE 层、前向）
  dispatch FP8 + combine BF16：8 × 7168 × 3 字节 × 63/64 ≈ 169.3 KB
  按卡去重后期望 7.68 份，162.5 KB：64 张卡分 256 个专家，8 个专家落到同一张卡的概率不大，去重几乎不省
  不限节点时期望跨 5.29 个节点；节点限制后最多 4 个
  专家计算 2 × 8 × 3 × 7168 × 2048 ≈ 705 MFLOPs，计算/通信约 4161 FLOP/字节
```

最后估计算和通信谁快。全部按 IB 的 50 GB/s 走，每 token 每层通信 3.39 µs；按隐含的 348 TFLOPS 算，专家计算 2.03 µs，通信比计算还慢。节点限制后跨 IB 最多 4 份、节点内再用 NVLink 转发，IB 时间降到 ≤ 1.72 µs，和计算之比 0.85。这和论文说的“计算通信比约 1:1”同一个量级，也说明了为什么 V3 要靠 DualPipe 把通信完全藏在计算后面。这个估算很粗：没算反向的两次、注意力的计算、拥塞和启动开销。

## 7 MoE 后训练与 RL 的稳定性

### 7.1 路由抖动：小变化，大跳变

top-k 是不连续的。一个 token 的第 k 名和第 k+1 名专家的分数如果几乎并列，参数或数值的一点点变化就能让它换专家，这一层的输出随之跳变。稠密模型里参数的小变化只带来输出的小变化，MoE 没有这个连续性。

在 RL 里有两个地方会碰到：

1. **新旧策略之间**。GSPO 论文在 48 层的 Qwen3-30B-A3B-Base 上观察到：每次梯度更新后，同一个 rollout 样本在新策略下约有 10% 的激活专家和旧策略不同，层数越深越明显（5.3 节）。token 级重要性比率因此剧烈波动。
2. **训练引擎和推理引擎之间**。R3 论文（Ma 等 2025）用 SGLang 生成、用 Megatron 重算同一批序列：约 10% 的路由器选了不同的专家，94% 的 token 至少在一层换了专家（3 节）。论文图 3 的解释：两边的路由分数只差浮点噪声，但如果第 k 名和第 k+1 名几乎并列，这点噪声就足以翻转选择。

还有一个本章推导出的来源：偏置法每步改 b_i，同样的输入在下一步可能选到不同的专家。如果 RL 阶段继续更新偏置，它会叠加到新旧策略的路由差异上。

### 7.2 Routing Replay 和 R3

两种做法都是“重放路由”，重放的对象不同：

| | 记录什么 | 在哪重放 | 解决哪一种不一致 |
|---|---|---|---|
| Routing Replay（GSPO 论文 5.3 节所述） | 旧策略 π_θold 激活的专家 | 算新策略 π_θ 的 token 概率时 | 新旧策略之间 |
| R3（Rollout Routing Replay） | 推理引擎生成时的 top-k mask | 训练引擎的前向 | 训练和推理之间 |

R3 的写法（4.1 节，式 9）：训练前向时把 top-k mask 换成推理时记录的 I_infer，门控仍在训练端的 logits 上做 softmax：

```text
g_replay,i = I_infer,i · exp(s_train,i) / Σ_j I_infer,j · exp(s_train,j)
```

mask 来自推理，梯度仍经过训练端的 s_train 流回路由器。论文说这样做有两个目的：训练和推理用同一组专家；只优化这条序列实际用过的专家，避免给没用过的专家引入噪声梯度。

代价：

- 要存每个 token、每个 MoE 层的 k 个专家下标。Qwen3-30B-A3B 每 token 48 × 8 = 384 个下标，1 字节一个，32K token 的轨迹约 12.6 MB（推导）。推理端用前缀缓存时，被复用的前缀也要缓存对应的路由，R3 的 4.2 节讨论了这一点。
- GSPO 论文指出 Routing Replay 有额外的显存和通信开销，还可能限制 MoE 的实际容量（路由被锁在旧策略上）。
- 重放只是让比率的分子分母用同一个网络；如果新策略本该换专家，梯度看不到这个变化。

### 7.3 为什么序列级比率更稳

GSPO 的结论是：序列级比率是 token log 比率的平均，一个 token 因换专家产生的剧变被 1/|y| 平均掉，所以不需要 Routing Replay。推导和数字见 [03 章 5.5 节](../03-grpo-family/README.md#55-为什么对-moe-更稳)。下面的代码从 MoE 这一侧补上机制：谁在换专家、换了之后比率怎么变、重放能修到什么程度。

### 7.4 实现：路由抖动和重放

一层 MoE（64 个专家选 8 个）加输出头。所有参数加 2% 的扰动当作“一次更新”，比较不重放、重放旧路由两种情况下的 token log 比率。

```python
import numpy as np


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def topk_mask(s, k):
    idx = np.argsort(-s, axis=-1)[..., :k]
    m = np.zeros_like(s, dtype=bool)
    np.put_along_axis(m, idx, True, axis=-1)
    return m


def forward(params, x, k, mask=None):
    """一层 MoE + 输出头。x: [T, h]。返回 (log π [T, V], 本次用的 top-k mask [T, E])。
    mask=None 时按当前路由选专家；传入 mask 就是 Routing Replay：沿用给定的专家集合，
    门控仍用当前 logits 在这几个专家上做 softmax（R3 论文式 9 的写法）。"""
    Wr, We, Wo = params
    s = x @ Wr                                         # [T, E] 路由 logits
    m = topk_mask(s, k) if mask is None else mask
    g = np.where(m, s, -np.inf)
    g = softmax(g)                                     # [T, E]，未选中的为 0
    hid = x + np.einsum("te,teh->th", g, np.einsum("th,ehd->ted", x, We))
    return np.log(softmax(hid @ Wo)), m


rng = np.random.default_rng(0)
T, h, E, k, V = 2000, 32, 64, 8, 100
x = rng.normal(size=(T, h))
params = (rng.normal(size=(h, E)) / np.sqrt(h), rng.normal(size=(E, h, h)) * 0.6 / np.sqrt(h),
          rng.normal(size=(h, V)) * 2 / np.sqrt(h))
y = rng.integers(0, V, T)                              # 已采样的 token
delta = 0.02                                           # 一次更新的相对幅度
new = tuple(p + delta * rng.normal(size=p.shape) * p.std() for p in params)

lp_old, m_old = forward(params, x, k)
lp_new, m_new = forward(new, x, k)
lp_rep, _ = forward(new, x, k, mask=m_old)
r_free = lp_new[np.arange(T), y] - lp_old[np.arange(T), y]     # log 比率，不重放
r_rep = lp_rep[np.arange(T), y] - lp_old[np.arange(T), y]      # log 比率，重放旧路由
changed = (m_old != m_new).any(1)
frac_expert = (m_old & ~m_new).sum() / m_old.sum()
print("换了专家的 token 比例", changed.mean().round(3), "激活专家变化比例", frac_expert.round(3))
print("|log 比率| 均值：路由变了", np.abs(r_free[changed]).mean().round(4),
      "路由没变", np.abs(r_free[~changed]).mean().round(4),
      "重放后", np.abs(r_rep[changed]).mean().round(4))
# 1) 参数只动了 2%，激活专家只变了约 1.6%，但已经有 13% 的 token 至少换了一个专家
assert 0.01 < frac_expert < 0.03 and 0.1 < changed.mean() < 0.2
# 2) 换了专家的 token，log 比率的幅度约是没换的 3 倍；重放旧路由后回到没换的水平
assert np.abs(r_free[changed]).mean() > 3 * np.abs(r_free[~changed]).mean()
assert np.abs(r_rep[changed]).mean() < 1.2 * np.abs(r_free[~changed]).mean()
# 重放不改变路由没变的 token
assert np.allclose(r_rep[~changed], r_free[~changed])

# 近似并列：第 k 和第 k+1 个 logit 的差距小的 token，最容易换专家
s_old = x @ params[0]
srt = np.sort(s_old, axis=1)[:, ::-1]
gap = srt[:, k - 1] - srt[:, k]
small = gap < np.quantile(gap, 0.2)
print("gap 最小 20% 的换专家率", changed[small].mean().round(3), "其余", changed[~small].mean().round(3))
# 3) 换专家集中在“第 k 名和第 k+1 名几乎并列”的 token 上
assert changed[small].mean() > 5 * changed[~small].mean()

L = 200
seq_free = r_free.reshape(-1, L).mean(1)
print("token |log r| 最大", np.abs(r_free).max().round(3), "序列 |log s| 最大", np.abs(seq_free).max().round(4))
out = np.abs(np.exp(r_free) - 1) > 0.2
print("token 比率超出 [0.8,1.2] 比例", out.mean().round(4), "其中换了专家的占", out[changed].sum() / out.sum())
# 4) 被 ε = 0.2 clip 的 token 绝大多数是换了专家的
assert out[changed].sum() / out.sum() > 0.8
# 5) 序列级：200 个 token 的 log 比率取平均，最大也不到 0.01；单个 token 的最大约 0.4
assert np.abs(r_free).max() > 0.3 and np.abs(seq_free).max() < 0.01

# 6) 冻结路由器也挡不住换专家：Wr 不变，但路由器的输入（前面层的输出）变了。
#    这里用“输入加一点扰动”模拟前面层参数更新带来的变化
x_shift = x + 0.02 * rng.normal(size=x.shape)
_, m_frozen = forward((params[0], new[1], new[2]), x_shift, k)
frozen_changed = (m_frozen != m_old).any(1).mean()
print("冻结路由器、输入变化 2% 时换专家的 token 比例", frozen_changed.round(3))
assert frozen_changed > 0.05

# 7) Routing Replay 要存什么：每个 token、每个 MoE 层的 k 个专家下标。
#    Qwen3-30B-A3B 的配置：48 层、128 个专家（一个下标 1 字节够用）、每 token 选 8 个
per_token = 48 * 8 * 1
assert per_token == 384
assert round(per_token * 32768 / 1e6, 1) == 12.6     # 一条 32K token 的轨迹约 12.6 MB
```

输出：

```text
换了专家的 token 比例 0.13 激活专家变化比例 0.016
|log 比率| 均值：路由变了 0.1137 路由没变 0.0354 重放后 0.037
gap 最小 20% 的换专家率 0.422 其余 0.058
token |log r| 最大 0.415 序列 |log s| 最大 0.009
token 比率超出 [0.8,1.2] 比例 0.0205 其中换了专家的占 1.0
冻结路由器、输入变化 2% 时换专家的 token 比例 0.145
```

读数：

- 参数动 2%，激活专家只变了 1.6%，但 13% 的 token 至少换了一个专家。GSPO 在真实模型上测到每次更新约 10% 的激活专家变化，比这个玩具例子严重得多。
- 换了专家的 token，|log 比率| 均值 0.114，是没换的（0.035）的 3 倍多；重放旧路由后降到 0.037，回到没换的水平。
- 第 k 名和第 k+1 名差距最小的 20% token，换专家率 42%，其余只有 6%。
- 比率超出 [0.8, 1.2]（ε = 0.2 会被 clip）的 token，全部是换了专家的。
- 每 200 个 token 取平均后，序列 |log s| 最大 0.009，单个 token 最大 0.415。
- 冻结路由器参数也挡不住：路由器的输入来自前面的层，前面的层一变，路由照样变（14.5% 的 token 换专家）。

### 7.5 SFT 和微调时的做法

ST-MoE 第 4 节的几条观察（T5 式的编码器-解码器 MoE，微调到下游任务）：

- 稀疏模型更容易过拟合（4.1 节）。
- 只更新非 MoE 参数，效果和全部更新差不多；只更新 MoE 参数，效果大幅下降，尽管约 80% 的参数在 MoE 里（4.2 节）。论文的解释：专家层每 4 层才有一个，每个 token 每层最多见到两个专家，更新专家影响的层数和 FLOPs 都少。
- 微调时丢弃多达 10%–15% 的 token，效果没有实质下降；保留辅助损失对微调有帮助（4.4 节、表 5）。

这些结论来自 2022 年的编码器-解码器模型和 SuperGLUE 类任务，搬到今天的解码器模型和 RL 之前要自己验证。可以直接用的是思路：后训练数据的领域分布和预训练不同，负载会重新变得不均（V3 4.5.3 节也提到推理时的领域偏移会造成负载不均）；路由要保持 FP32；偏置、辅助损失的系数要显式决定开还是关，不要沿用预训练的设置而不检查。

## 8 工程细节与常见坑

每条写现象、原因、排查和处理。

**1. 训练早期 OOM，之后又正常**

- 现象：前几百步某张卡 OOM，报错的总是同一两张卡；或者峰值显存随步数剧烈波动。
- 原因：初始化时路由器偏向少数专家，持有这些专家的卡收到远超平均的 token。不设容量（dropless）时激活和 dispatch 缓冲跟着涨；设了容量则表现为大量丢弃。Shazeer 2017 附录 A 为此把 W_g、W_noise 初始化为 0，让初始负载近似均匀。
- 排查：每步记录每张卡收到的 token 数和每层的 MaxVio；看 OOM 的卡和最热专家所在的卡是否一致。
- 处理：路由器零初始化或小初始化（Switch 把初始化尺度缩小 10 倍，2.4 节）；训练早期用更大的辅助损失系数或更大的 γ；dropless 实现要按最坏负载预留显存，或者设一个兜底的容量上限。

**2. 负载均衡损失很小，负载却不均**

- 现象：日志里的 aux loss 接近 α，看起来平衡了，但吞吐比预期低，某些卡总在等。
- 原因：辅助损失在 micro-batch 内统计，EP 组的负载要看所有卡汇总后的分布；或者专家级平衡了，设备级不平衡（同一张卡上放了几个都偏热的专家）。还有一种是只看了平均，没看最坏的那一层。
- 排查：统计全局（跨 DP、EP 汇总）的每专家 token 数和每卡 token 数，按层分别算 MaxVio。
- 处理：用全局或批级的负载统计（Megatron-Core 有 `global_aux_loss` 选项）；加设备级平衡损失；专家放置时把冷热专家交错。

**3. 路由塌缩：一部分专家始终没有 token**

- 现象：若干专家的被选比例长期为 0，它们的权重几乎不动，梯度范数为 0。
- 原因：自我强化的塌缩（3.1 节）；辅助损失系数太小；或者偏置法的 γ 太小、被关掉太早。
- 排查：画每个专家被选比例的热力图（层 × 专家）；看死专家的权重范数是否还在初始化附近。
- 处理：增大平衡力度；检查偏置是否真的在更新（是否因为 dtype 或优化器设置被冻住）；严重时重新初始化死专家。

**4. loss 尖峰或 NaN，出现在大规模、BF16 下**

- 现象：训练中途 loss 突然尖峰，随后发散；路由器 logits 的最大值随训练持续变大。
- 原因：logits 的绝对大小不受交叉熵约束，越漂越大；BF16 下舍入误差随数值增大，经过 exp 放大成概率误差（3.3 节）。
- 排查：记录每层路由器 logits 的最大值和 lse 的均值；对比路由计算用 FP32 和 BF16 的结果。
- 处理：路由器的 softmax 在 FP32 里算（Switch 的 selective precision，Megatron-Core 的 `--moe-router-dtype fp32`）；加 router z-loss，ST-MoE 用 c_z = 0.001；所有做 exp 的张量都转 FP32（ST-MoE 3.4 节）。

**5. 同一条样本在不同 batch 里输出不一样**

- 现象：评估时 batch size 不同，结果不同；debug 时单独跑一条样本复现不了线上结果。
- 原因：设了容量上限，token 是否被丢弃取决于同批的其他 token（2.2 节，2.3 节代码第 4 步）。
- 排查：统计每步的丢弃率；把 CF 调大到不丢弃，看差异是否消失。
- 处理：评估和推理用更大的 CF 或 dropless 实现；训练报告里写明丢弃率。

**6. MoE 做 GRPO：clip 比例高、训练奖励不涨或崩**

- 现象：clip 掉的 token 比例明显高于同等规模的稠密模型；KL 和熵不稳；奖励曲线先涨后崩。
- 原因：路由抖动让 token 级比率剧烈波动（7.1 节）；训练引擎和推理引擎的路由不一致，“旧策略概率”本身就不准。
- 排查：统计新旧策略、训练和推理之间换了专家的 token 比例；把比率超出 clip 范围的 token 和“是否换专家”交叉统计（7.4 节代码第 4 步的做法）。
- 处理：用 GSPO 这类序列级比率；或用 Routing Replay、R3；RL 阶段冻结负载均衡的偏置，或者把偏置也纳入重放。注意只冻结路由器参数不够（7.4 节代码第 6 步）。

**7. EP 扩大后吞吐不升反降**

- 现象：EP 从 8 加到 64，单卡吞吐下降；profile 里 all-to-all 占了很大一块。
- 原因：EP 超出单个 NVLink 域后，all-to-all 走 IB，带宽小约 3 倍；每张卡上的专家变少，GEMM 变小；k 大的细粒度模型通信量更大（5.2 节）。
- 排查：分别测节点内和跨节点的 all-to-all 耗时；看每个专家每步的 token 数是否太少。
- 处理：EP × TP 尽量留在节点内，跨节点优先用 PP；用节点限制路由减少跨节点份数；dispatch 用 FP8；用 DualPipe 或 1F1B A2A 重叠把通信藏到计算后面。

**8. 估显存按激活参数算，结果放不下**

- 现象：按“激活 37B”估显存，以为几张卡就够，实际差了一个数量级。
- 原因：所有专家都要存权重、梯度和优化器状态，显存按总参数算；激活参数只决定计算量。
- 排查：按第 6 节的函数分别算总参数和激活参数，模型状态乘 16 字节。
- 处理：EP 切专家，ZeRO 或分布式优化器切优化器状态；注意专家参数和非专家参数的数据并行组不同，切分要分别算（5.4 节）。

## 9 对比与取舍

### 9.1 几种负载均衡方法

| 方法 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| Shazeer 2017 的两项 CV² 损失 | 重要性 CV² + 光滑负载估计的 CV²，靠噪声门控求导 | 直接针对方差 | 两项、要噪声、实现复杂 |
| Switch / GShard 辅助损失 | α·N·Σ f_i P_i | 一项、简单，α = 10⁻² 常用 | 系数大伤主任务，小了不均 |
| DeepSeekMoE 设备级损失 | 按设备分组后再算 f·P | 只约束系统真正关心的设备负载 | 仍是辅助损失，要调两个系数 |
| 偏置法（DeepSeek-V3） | 按上一批负载 ±γ 调偏置，只影响选择 | 不往梯度里加干扰；批级约束允许专精 | 单条序列或小 batch 内可能极端不均；γ 要调 |
| 序列级辅助损失 | f、P 在一条序列内统计 | 防止单条序列内极端不均 | 约束过严，伤专精；V3 只用 α = 10⁻⁴ |
| router z-loss | 惩罚 lse² | 稳定数值、不伤效果 | 不管负载，只管 logits 大小，要和上面搭配 |

### 9.2 容量：丢弃还是不丢弃

| | 固定容量（CF） | 不丢弃（dropless） |
|---|---|---|
| 张量形状 | 静态，好编译、好做 CUDA Graph | 动态，Megatron-Core 文档说 MoE 层因此不能被 CUDA Graph 捕获，只能捕获 attention |
| 计算和显存 | 按 C 预留，CF 大时浪费 | 按实际负载，负载不均时峰值高 |
| 输出确定性 | 依赖同批其他 token | 每个 token 独立 |
| 适合 | TPU、负载均衡做得一般、需要静态形状 | 负载均衡做得好（V3 不丢 token） |

### 9.3 并行方式的选择

- **专家不多、单机放得下**：EP 放在节点内，非专家部分 DP，加 ZeRO-1。
- **专家多、模型大**：EP 跨节点，配节点限制路由、FP8 dispatch 和通信计算重叠；层间用 PP。
- **attention 想用大 TP 或 CP**：考虑 MoE Parallel Folding，让 MoE 层用 ETP = 1、更大的 EP。
- **细粒度还是粗粒度**：细粒度组合多，但 k 大，EP 通信和小 GEMM 都更贵；集群带宽紧时要控制 k，或者限制每个 token 跨的节点数。

### 9.4 MoE 的 RL：几种稳定手段

| 手段 | 做法 | 代价 |
|---|---|---|
| 序列级比率（GSPO） | 比率按序列算，单 token 跳变被平均 | 改了目标，clip 范围要重新调（03 章） |
| Routing Replay | 旧策略的路由用于新策略的比率 | 存路由、额外通信；锁住路由 |
| R3 | 推理端的路由 mask 用于训练前向 | 推理端要导出 mask，前缀缓存要配套 |
| 冻结偏置、路由用 FP32 | 去掉一部分路由变化来源 | 挡不住前面层变化带来的抖动 |

### 9.5 面试时怎么串起来讲

1. 先说定义：MoE 用 top-k 路由把 FFN 换成多个专家，总参数和每 token 计算解耦；显存按总参数、FLOPs 按激活参数。
2. 再说负载均衡：塌缩是自我强化的；辅助损失 N·Σ f_i P_i 是 CV² 的可导替身；z-loss 管数值；V3 的偏置法只改选择不进梯度。
3. 系统：容量和丢弃为了静态形状；EP 每层前向、反向各两次 all-to-all，数据量和 k 成正比；EP 和 DP 组的关系，专家参数和非专家参数的梯度归约组不同。
4. 细粒度和共享专家：组合更灵活、公共知识集中，代价是 k 大、GEMM 小。
5. RL：top-k 不连续，小变化让 token 换专家，token 级比率波动；Routing Replay 和 R3 分别对齐新旧策略、训练和推理；GSPO 的序列级比率从目标上绕开。

## 10 自测清单

- [ ] 写出 MoE 层的输出式和 Switch 的路由式，说出 top-1 为什么不能在选中的专家里归一化
- [ ] 写出专家容量公式，说出 Switch 和 GShard 各是哪种特例，解释 token 丢弃后的输出
- [ ] 说出为什么有容量上限时一个 token 的输出依赖同批的其他 token
- [ ] 推出 N Σ f_i² = 1 + CV²，说出 Switch 辅助损失为什么用 f·P
- [ ] 推出辅助损失对路由 logit 的梯度，说出它推动哪些专家
- [ ] 写出 router z-loss 和它的梯度，说出它为什么不能用 clip logits 代替
- [ ] 说出偏置法的更新规则、偏置为什么不进门控值、为什么用上一批的负载
- [ ] 说出批级平衡和序列级平衡的区别，以及 V3 为什么还保留一个极小的序列级损失
- [ ] 说出细粒度专家和共享专家各解决什么问题、各有什么代价
- [ ] 推出 EP 一层前向的 all-to-all 数据量，说出它和 k、E 的关系
- [ ] 说出 EP 下专家参数和非专家参数的梯度归约组，算出 V3 的两个数据并行度
- [ ] 从 config 数出 DeepSeek-V3 的总参数和激活参数，估训练 FLOPs 和模型状态显存
- [ ] 说出 MoE 在 RL 里路由不一致的两个来源，以及 Routing Replay 和 R3 分别重放什么

## 资料

- Shazeer 等，[Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)，arXiv 1701.06538，2017-01（2.1 节噪声 top-k 门控，3.1 节 batch 缩小与混合并行，4 节和附录 A 的两项平衡损失），2026-11 查阅
- Lepikhin 等，[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)，arXiv 2006.16668，2020-06（2 节专家容量、组内分派、辅助损失、随机路由，算法 1；3.3 节 AllToAll），2026-11 查阅
- Fedus、Zoph、Shazeer，[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)，arXiv 2101.03961，2021-01（JMLR 2022；式 1–6 路由、容量因子、辅助损失与 α = 10⁻²，2.4 节 selective precision 与初始化，5.4 节专家并行的张量形状），2026-11 查阅
- Zoph 等，[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)，arXiv 2202.08906，2022-02（3.3 节 router z-loss 式 5–6 与 c_z = 0.001、表 4，3.4 节精度与舍入，4 节微调，5 节容量因子建议），2026-11 查阅
- Dai 等，[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)，arXiv 2401.06066，2024-01（3.1 节细粒度切分与组合数，3.2 节共享专家，3.3 节专家级与设备级平衡损失），2026-11 查阅
- DeepSeek-AI，[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)，arXiv 2412.19437，2024-12（2.1.2 节无辅助损失负载均衡、序列级损失、节点限制路由、不丢 token，3.2 节并行与 all-to-all，3.3.3 节 FP8 通信，4.2 节超参数，4.5.3 节批级与序列级平衡），2026-11 查阅
- Wang 等，[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)，arXiv 2408.15664，2024-08（算法 1 偏置更新、因果性与未来信息泄露、MaxVio 式 4），2026-11 查阅
- Zheng 等，[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)，arXiv 2507.18071，2025-07（5.3 节 MoE 专家激活波动与 Routing Replay），2026-11 查阅
- Ma 等，[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)，arXiv 2510.11370，2025-10（3 节训练与推理的路由差异，4.1 节 R3 式 9，4.2 节路由缓存），2026-11 查阅
- Kaplan 等，[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)，arXiv 2001.08361，2020-01（2.1 节每 token 训练计算 C ≈ 6N），2026-11 查阅
- DeepSeek-V3 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) 和 [modeling_deepseek.py](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/modeling_deepseek.py)（`e_score_correction_bias` 即偏置 b_i），Qwen3-30B-A3B [config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) 和模型卡，2026-11 查阅
- Megatron-Core，[MoE README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md)（负载均衡选项、token dispatcher、并行选择建议、MoE Parallel Folding、`--moe-router-dtype`），main 分支，2026-11 查阅
