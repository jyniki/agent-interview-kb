# MoE 推理与专家并行

> 层级：垂类 · inference · 预计 150 分钟 · 题目：[questions.md](questions.md)
> 前置：[01 KV Cache 与显存估算](../01-kv-cache-memory/README.md)（从 config 数参数、Decode 的带宽账）、[02 批处理与 PD 分离](../02-batching-pd/README.md)（算术强度、PD 分离）

## 1 这一章解决什么问题

混合专家（Mixture-of-Experts，MoE）模型把 Transformer 里的 FFN 换成 E 个并列的小 FFN（专家），每个 token 由路由器挑出 k 个来算。这样做的目的是让参数量随 E 增长，而每个 token 的计算量只随 k 增长。Mixtral 8x7B 有 47B 参数，每 token 只用 13B；DeepSeek-V3 有 671B 参数，每 token 只用 37B（两篇论文的数字）。

稠密模型的推理账在 [01](../01-kv-cache-memory/README.md) 和 [02](../02-batching-pd/README.md) 里已经算过：显存按参数量算，Decode 每步把权重读一遍，batch 摊薄读权重的开销。这套账放到 MoE 上有三处不再成立：

- 显存和带宽不再对应同一个数。所有专家都要放在显存里，但每个 token 只读 k 个专家。
- batch 摊薄的方式变了。batch 里不同 token 选的专家不同，batch 越大，一步读到的专家越多，“只读 k 个”的优势会消失。
- 671B 的模型放不进一台机器，要把专家分到几十上百张卡上（专家并行），每层多出两次跨卡通信，还要处理有的专家比别的忙。

面试常问的是：“MoE 推理到底省了什么”“为什么 MoE 在大 batch 下不比稠密模型快多少”“专家并行怎么通信、热点专家怎么处理”“DeepSeek-V3 的 Prefill 和 Decode 为什么用不同的并行配置”“显存不够时专家能不能卸载”。

学完你应该能：

- 从官方 config 数出 MoE 模型的总参数和激活参数，说清显存按哪个算、带宽按哪个算；
- 推导 batch 为 b 时一层期望读到多少个不同专家，算出带宽优势在多大 batch 时消失；
- 说出专家 GEMM 的算术强度为什么是 b·k/E，以及 MoE 为什么要比稠密模型大得多的 batch 才能吃满算力；
- 讲清专家并行一层里的两次 all-to-all，估算它的字节数和时间，说出分层 all-to-all 和限制节点数的作用；
- 用模拟说明热点专家怎样拖慢一层、冗余专家怎样把负载拉平，以及它对尾延迟的影响；
- 对比 EP 和 TP、DP 的组合方式，说清 DeepSeek-V3 在 Prefill 和 Decode 上为什么配置不同；
- 估算专家卸载到 CPU 后的速度上限，说出量化时为什么常把专家压得比注意力更狠。

路由函数、负载均衡损失、训练侧的专家并行见 [training/08 MoE 训练](../../training/08-moe-training/README.md)；roofline 和通信原语的通用推导见 [core/15 GPU 与性能基础](../../../core/15-gpu-performance/README.md)。本章只用到它们的结论。

**本章符号**（[01 章](../01-kv-cache-memory/README.md)的 L、d、b、s 沿用）：

| 符号 | 含义 |
|---|---|
| E | 每个 MoE 层的路由专家数（Mixtral 的 `num_local_experts`，DeepSeek-V3 的 `n_routed_experts`） |
| k | 每个 token 选几个路由专家（`num_experts_per_tok`） |
| P_e | 单个专家的参数数；SwiGLU 专家为 3·d·d_ff |
| d_ff | 专家的中间维度（Mixtral 的 `intermediate_size`，DeepSeek-V3 的 `moe_intermediate_size`） |
| N_total / N_act | 总参数 / 每 token 激活的参数 |
| D(b) | batch 为 b 时，一层里至少被一个 token 选中的专家数 |
| G | EP 的卡数（EP size） |

## 2 显存与带宽的不对称

### 2.1 MoE 层怎么算

一个 MoE 层对输入 x（形状 (d,)）做三步：

```text
路由    g = TopK(router(x), k)                  router 是 d × E 的线性层；只留 k 个专家的权重
专家    y_i = Expert_i(x)，只对被选中的 i 计算     每个专家是一个 SwiGLU FFN：gate、up 是 d × d_ff，down 是 d_ff × d
合并    y = Σ_{i 被选中} g_i · y_i  (+ 共享专家的输出)
```

Mixtral 用 Softmax(TopK(x·W_g))，k = 2。DeepSeek-V3 每层有 1 个共享专家（每个 token 都过）和 256 个路由专家，k = 8，打分函数是 sigmoid（config 里 `scoring_func: sigmoid`），每个 token 最多发到 4 个节点。路由的细节和负载均衡见 [training/08 MoE 训练](../../training/08-moe-training/README.md)。

推理只关心一件事：**路由的结果事先不知道，每个 token、每一层都可能不同**。所以所有专家都必须随时可用，而每一步实际用到哪些专家，要等路由算完才知道。

### 2.2 实现：从 config 数总参数和激活参数

做法和 [01 章第 3 节](../01-kv-cache-memory/README.md#3-显存估算权重kv激活)相同，多一步：总参数算全部专家，激活参数只算 k 个路由专家（加上共享专家）。DeepSeek-V3 的前 3 层是稠密 FFN（`first_k_dense_replace: 3`），后 58 层是 MoE；注意力是 MLA，投影的形状按 config 里的 LoRA 秩算。

```python
# 原样摘自 Hugging Face config.json（2026-11 查阅），只保留要用的字段
MIXTRAL = {"hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
           "num_attention_heads": 32, "num_key_value_heads": 8, "num_local_experts": 8,
           "num_experts_per_tok": 2, "vocab_size": 32000, "tie_word_embeddings": False}
DSV3 = {"hidden_size": 7168, "intermediate_size": 18432, "moe_intermediate_size": 2048,
        "num_hidden_layers": 61, "first_k_dense_replace": 3, "n_routed_experts": 256,
        "n_shared_experts": 1, "num_experts_per_tok": 8, "num_attention_heads": 128,
        "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "vocab_size": 129280}


def mixtral_params(c):
    h, L, E, k = c["hidden_size"], c["num_hidden_layers"], c["num_local_experts"], c["num_experts_per_tok"]
    d_h = h // c["num_attention_heads"]
    attn = 2 * h * h + 2 * h * c["num_key_value_heads"] * d_h       # Q、O 各 h×h；K、V 各 h×(n_kv·d_h)
    expert = 3 * h * c["intermediate_size"]                          # SwiGLU：gate、up、down
    per_layer = attn + E * expert + h * E + 2 * h                    # + 路由器 + 两个 RMSNorm
    total = L * per_layer + 2 * c["vocab_size"] * h + h              # 嵌入、输出层不共享 + 最后的 norm
    routed = L * E * expert                                          # 全部路由专家
    active = total - L * (E - k) * expert                            # 每 token 只用 k 个
    return dict(total=total, active=active, expert=expert, routed=routed, moe_layers=L, E=E, k=k)


def dsv3_params(c):
    h, nh = c["hidden_size"], c["num_attention_heads"]
    q = h * c["q_lora_rank"] + c["q_lora_rank"] + c["q_lora_rank"] * nh * (c["qk_nope_head_dim"] + c["qk_rope_head_dim"])
    kv = (h * (c["kv_lora_rank"] + c["qk_rope_head_dim"]) + c["kv_lora_rank"]
          + c["kv_lora_rank"] * nh * (c["qk_nope_head_dim"] + c["v_head_dim"]))
    attn = q + kv + nh * c["v_head_dim"] * h + 2 * h                  # MLA 投影 + O + 两个 norm
    expert = 3 * h * c["moe_intermediate_size"]
    E, S, k = c["n_routed_experts"], c["n_shared_experts"], c["num_experts_per_tok"]
    n_dense = c["first_k_dense_replace"]
    n_moe = c["num_hidden_layers"] - n_dense
    moe = (E + S) * expert + E * h + E                               # 专家 + 路由器 + 路由偏置
    total = (c["num_hidden_layers"] * attn + n_dense * 3 * h * c["intermediate_size"]
             + n_moe * moe + 2 * c["vocab_size"] * h + h)
    routed = n_moe * E * expert
    active = total - n_moe * (E - k) * expert
    return dict(total=total, active=active, expert=expert, routed=routed, moe_layers=n_moe, E=E, k=k)


mx, ds = mixtral_params(MIXTRAL), dsv3_params(DSV3)
# 1) 和论文对上：Mixtral 47B / 13B；DeepSeek-V3 671B / 37B（主模型，不含 MTP 模块）
assert abs(mx["total"] / 1e9 - 46.70) < 0.01 and abs(mx["active"] / 1e9 - 12.88) < 0.01
assert abs(ds["total"] / 1e9 - 671.03) < 0.01 and abs(ds["active"] / 1e9 - 37.55) < 0.01

# 2) 路由专家占总参数的比例：量化、卸载、EP 主要处理的就是这一块
assert 0.96 < mx["routed"] / mx["total"] < 0.97
assert 0.97 < ds["routed"] / ds["total"] < 0.98

# 3) 显存按总参数、带宽按激活参数：两者之比 = 每 token 读到的权重比例
for m, s in ((mx, 2), (ds, 1)):                                      # Mixtral BF16；DeepSeek-V3 FP8 发布
    m["mem_GB"], m["read_GB"] = m["total"] * s / 1e9, m["active"] * s / 1e9
assert abs(mx["mem_GB"] - 93.4) < 0.1 and abs(mx["read_GB"] - 25.8) < 0.1
assert abs(ds["mem_GB"] - 671.0) < 0.1 and abs(ds["read_GB"] - 37.6) < 0.1
assert abs(mx["total"] / mx["active"] - 3.63) < 0.01 and abs(ds["total"] / ds["active"] - 17.9) < 0.1

# 4) 和 vLLM 文档对账：“每个 rank 一个冗余专家，DeepSeek-V3 约多占 2.4 GB”
#    冗余 1 个专家 = 每个 MoE 层多放 1 份专家权重，FP8 每参数 1 字节
redundant = ds["moe_layers"] * ds["expert"] * 1
assert abs(redundant / 2**30 - 2.38) < 0.01                          # 2.55e9 B = 2.38 GiB，文档写的 2.4 GB 是 GiB 口径
print(f"Mixtral 总 {mx['total']/1e9:.2f}B 激活 {mx['active']/1e9:.2f}B，单专家 {mx['expert']/1e6:.1f}M；"
      f"DeepSeek-V3 总 {ds['total']/1e9:.2f}B 激活 {ds['active']/1e9:.2f}B，单专家 {ds['expert']/1e6:.1f}M；"
      f"路由专家占比 {mx['routed']/mx['total']:.1%} / {ds['routed']/ds['total']:.1%}；"
      f"冗余专家每 rank {redundant/1e9:.2f} GB = {redundant/2**30:.2f} GiB")
```

运行结果：

```text
Mixtral 总 46.70B 激活 12.88B，单专家 176.2M；DeepSeek-V3 总 671.03B 激活 37.55B，单专家 44.0M；路由专家占比 96.6% / 97.4%；冗余专家每 rank 2.55 GB = 2.38 GiB
```

数字和论文对上：Mixtral 是 46.70B 和 12.88B（论文写 47B、13B），DeepSeek-V3 是 671.03B 和 37.55B（论文写 671B、37B，不含 MTP 模块）。论文写的 37B 比 37.55B 略小，可能是取整或不计输入嵌入的口径；不计输入嵌入时是 36.6B。

### 2.3 不对称：显存按总参数，带宽按激活参数

上面的数字说明了 MoE 推理的基本事实：

- **显存按 N_total**。路由结果事先不知道，所有专家都要放在能快速读到的地方。Mixtral BF16 要 93.4 GB，一张 80 GB 卡放不下；DeepSeek-V3 按发布的 FP8 权重也要 671 GB，超过一台 8 × 80 GB 的机器。
- **batch = 1 时，每步读的字节按 N_act**。Mixtral 一步读 25.8 GB（BF16），只是总权重的 1/3.63；DeepSeek-V3 一步读 37.6 GB（FP8），是总权重的 1/17.9。
- **路由专家占了绝大多数参数**：Mixtral 96.6%，DeepSeek-V3 97.4%。量化、卸载、专家并行处理的都是这一块。注意力、嵌入、路由器这些非专家部分，每个 token 都要读，但只占 3% 左右。

DeepSpeed-MoE 论文把这一点叫作 MoE 推理的“悖论”：最好的情况下，每个 token 的关键路径只有基础稠密模型那么大；最坏的情况下，一个 batch 的 token 选了不同的专家，要读的参数就是整个模型。下一节把这两种情况之间的过渡算出来。

## 3 Decode 的 batch：读到多少个不同专家

### 3.1 推导：被激活专家数的期望

假设一层里 b 个 token 各自独立地从 E 个专家里均匀、不放回地选 k 个。对专家 i 定义指示变量 X_i = 1（至少被一个 token 选中）或 0。

```text
单个 token 选中专家 i 的概率         = k / E           （E 个里选 k 个，对称）
单个 token 没选中 i 的概率           = 1 − k/E
b 个 token 都没选中 i 的概率         = (1 − k/E)^b    （token 之间独立）
P(X_i = 1)                          = 1 − (1 − k/E)^b

D(b) = E[Σ_i X_i] = Σ_i P(X_i = 1) = E · (1 − (1 − k/E)^b)      （期望的线性性，不要求 X_i 之间独立）
```

几个检查点：

- b = 1 时 D = E · (k/E) = k，就是只读 k 个专家；
- b → ∞ 时 D → E，全部专家都要读；
- 读到 90% 专家所需的 batch：(1 − k/E)^b = 0.1，b = ln 0.1 / ln(1 − k/E)。Mixtral（8 选 2）是 8.0，DeepSeek-V3（256 选 8）是 72.5。

这个式子在 [03 投机解码](../03-speculative-decoding/README.md#64-其他代价)里出现过：验证 5 个草稿 token 等于 b = 5，Mixtral 读到约 6.1 个专家。

均匀独立是理想化的假设。真实路由有偏好（热点专家）和时间局部性：Mixtral 论文 Table 5 统计了相邻 token 选同一个专家的比例，第 15 层和第 31 层明显高于随机的 12.5%，第 0 层接近随机。路由越偏，同一个 batch 读到的不同专家越少，带宽省一些，但负载更不均（第 4.4 节）。

### 3.2 batch 变大后带宽优势怎么消失

一步 Decode 读的专家字节是 D(b)·P_e·s（每层），摊到每个 token 上是 D(b)·P_e·s / b。和“同样总参数的稠密模型”（每步读全部 E·P_e·s）比：

```text
MoE / 稠密 的读取比 = D(b) / E = 1 − (1 − k/E)^b
```

b = 1 时是 k/E（DeepSeek-V3 为 1/32），b 大时趋向 1。所以 MoE 的带宽优势只在小 batch 时成立。batch 足够大以后，一步要读的专家权重和同样大小的稠密模型一样多，只剩计算量还是稠密的 k/E。

这时问题变成算力能不能吃满。看单个专家的矩阵乘：它分到 n 个 token，做 2·P_e·n FLOPs，读 P_e·s 字节，强度约为 n（BF16 时 2·P_e·n / 2·P_e）。均匀路由时每个专家平均分到

```text
n = b · k / E
```

个 token。稠密模型的 FFN 强度约为 b（[02 章第 4.1 节](../02-batching-pd/README.md#41-算术强度从一步的账推出瓶颈)），MoE 的专家只有 b·k/E。H100 SXM 的算力带宽比约 295 FLOP/B（990 TFLOPS / 3.35 TB/s），稠密模型 b ≈ 295 就到拐点；DeepSeek-V3 要 b·8/256 ≈ 295，即 b ≈ 9,440，是稠密的 E/k = 32 倍。Mixtral 是 4 倍，约 1,180。

这就是 MoE 部署要做大规模专家并行的原因：单个副本的 batch 不可能到上万，要靠很多注意力副本把 token 汇到同一组专家上（第 5 节）。

### 3.3 实现：公式、模拟和拐点

```python
import math
import numpy as np

rng = np.random.default_rng(0)


def expected_distinct(E, k, b):
    """b 个 token，每个从 E 个专家里不放回均匀选 k 个，互相独立。被至少选中一次的专家数的期望。"""
    return E * (1 - (1 - k / E) ** b)


def simulate(E, k, b, trials=2000, p=None):
    """p 为 None 时均匀路由；否则按概率 p 不放回抽 k 个（模拟有热点的路由）。"""
    hit = []
    for _ in range(trials):
        used = set()
        for _ in range(b):
            used.update(rng.choice(E, size=k, replace=False, p=p).tolist())
        hit.append(len(used))
    return float(np.mean(hit))


# 1) 公式和蒙特卡洛对上（Mixtral 8 选 2，DeepSeek-V3 256 选 8）
for E, k, b in ((8, 2, 1), (8, 2, 4), (256, 8, 16), (256, 8, 64)):
    assert abs(simulate(E, k, b, trials=1000) - expected_distinct(E, k, b)) < 0.02 * E

# 2) b=1 时恰好读 k 个专家；b 变大，读到的专家数趋向 E，带宽优势消失
assert expected_distinct(8, 2, 1) == 2 and expected_distinct(256, 8, 1) == 8
b90 = {E: math.log(0.1) / math.log(1 - k / E) for E, k in ((8, 2), (256, 8))}
assert 8.0 < b90[8] < 8.1 and 72 < b90[256] < 73                  # 读到 90% 专家所需的 batch
assert expected_distinct(8, 2, 8) / 8 > 0.89                      # Mixtral：batch 8 已读到约 90%
assert expected_distinct(256, 8, 128) / 256 > 0.98                # DeepSeek-V3：batch 128 读到 98%


# 3) 每 token 摊到的专家权重读取：distinct·P_e / b。b=1 是 k·P_e；b 大时 → E·P_e / b
def read_per_token(E, k, b):
    return expected_distinct(E, k, b) / b                         # 单位：专家个数（乘单专家字节即得字节）


# 和“同样总参数的稠密模型”比：稠密模型每步读全部 E 个专家大小的 FFN，每 token 摊 E / b
for b in (1, 8, 64, 512):
    ratio = read_per_token(256, 8, b) / (256 / b)
    assert abs(ratio - expected_distinct(256, 8, b) / 256) < 1e-12   # 比值就是“读到的专家比例”
assert read_per_token(256, 8, 1) / (256 / 1) == 8 / 256           # b=1：只读 1/32
assert read_per_token(256, 8, 512) / (256 / 512) > 0.999          # b=512：和稠密几乎一样

# 4) 专家 GEMM 的算术强度：每个被读到的专家平均分到 b·k/E 个 token，强度 ≈ 这个数（BF16）
#    要追上 H100 SXM 的约 295 FLOP/B，需要 b·k/E ≈ 295
b_dense, b_moe = 295, 295 * 256 / 8
assert b_moe == 9440 and 295 * 8 / 2 == 1180                       # DeepSeek-V3 是稠密的 E/k = 32 倍；Mixtral 是 4 倍

# 5) 路由有热点时，读到的专家更少（带宽省一点），但负载更偏（见下一段代码）
zipf = 1 / np.arange(1, 257) ** 1.0
zipf /= zipf.sum()
skew = simulate(256, 8, 64, trials=300, p=zipf)
assert skew < expected_distinct(256, 8, 64) - 20
print(f"b90: Mixtral {b90[8]:.1f}，DeepSeek-V3 {b90[256]:.1f}；"
      f"256 选 8 在 b=1/8/64/128/512 时读到 "
      + "/".join(f"{expected_distinct(256, 8, b):.1f}" for b in (1, 8, 64, 128, 512))
      + f" 个专家；Zipf 路由 b=64 读到 {skew:.1f} 个")
```

运行结果：

```text
b90: Mixtral 8.0，DeepSeek-V3 72.5；256 选 8 在 b=1/8/64/128/512 时读到 8.0/57.4/222.4/251.6/256.0 个专家；Zipf 路由 b=64 读到 153.5 个
```

256 选 8 时，b = 8 已经读到 57.4 个专家，是 b = 1 的 7 倍多；b = 128 读到 251.6 个，几乎全部。热点路由（这里假设热度按 Zipf 分布）下 b = 64 只读到 153.5 个，比均匀路由的 222.4 个少，但这些 token 集中在少数专家上。

## 4 专家并行

### 4.1 两次 all-to-all

![专家并行里一个 MoE 层：dispatch 和 combine 两次 all-to-all](assets/moe-ep.svg)

专家并行（Expert Parallelism，EP）把一层的 E 个专家分到 G 张卡上，每张卡放 E/G 个。一层 MoE 的执行顺序：

```text
1. 每张卡对自己的 token 算注意力和路由，知道每个 token 要去哪 k 个专家
2. dispatch（第一次 all-to-all）：把每个 token 的隐藏向量发到它选中的专家所在的卡
3. 每张卡对收到的 token 跑本地专家
4. combine（第二次 all-to-all）：把专家输出发回 token 原来的卡，按路由权重加权求和
```

每个 MoE 层都有这两次通信，DeepSeek-V3 有 58 个 MoE 层，一步 Decode 就是 116 次 all-to-all。每个 token 每层发出 k 份隐藏向量（每份 d 个元素），收回 k 份。

all-to-all 的代价有两部分。带宽项和发出的字节成正比；延迟项和参与的卡数有关。DeepSpeed-MoE 论文指出，朴素 all-to-all 的延迟随卡数线性增长。它的分层 all-to-all 先在节点内交换、再跨节点交换，把通信跳数从 O(p) 降到 O(G + p/G)（p 是总卡数，G 是每节点卡数），代价是通信量变成 2 倍。论文说这在小 batch 时更划算，因为这时消息小，受延迟限制而不是带宽限制。Decode 正是这种情况。

DeepSeek-V3 用另一种办法控制跨节点流量：限制每个 token 最多发到 4 个节点（论文 2.1.2 节和 3.2.2 节）。论文给出的带宽是 NVLink 160 GB/s、IB 50 GB/s，约 3.2 倍。token 先经 IB 发到目标节点上同编号的卡，再经 NVLink 转给持有专家的卡。

### 4.2 一层的时间账

用 DeepSeek-V3 的 Decode 配置算一遍（论文 3.4.2 节）：320 张卡，注意力 TP4 + SP、DP80；专家 EP320，每卡 1 个专家；共享专家当作必选的路由专家，每 token 选 9 个；论文说每个专家每步的 batch 通常不超过 256 token。

```python
# DeepSeek-V3 的形状（config.json）；硬件取 H100 SXM 标称值：BF16 稠密约 990 TFLOPS，显存 3.35 TB/s
h, moe_inter, n_moe, E, k = 7168, 2048, 58, 256, 8
P_e = 3 * h * moe_inter                                # 单个专家参数数
FLOPS, BW = 990e12, 3.35e12
ridge = FLOPS / BW                                     # ≈ 295 FLOP/B

# 1) 专家 GEMM 的强度只看“这个专家分到多少 token”：n 个 token 做 2·P_e·n FLOPs，读 P_e·s 字节
def expert_time(n, s=2):
    t_read, t_comp = P_e * s / BW, 2 * P_e * n / FLOPS
    return max(t_read, t_comp), t_read, t_comp

_, t_read, t_comp = expert_time(256)
assert t_comp < t_read                                 # 每专家 256 token（BF16）仍受带宽限制：强度 256 < 295
assert abs(t_read * 1e6 - 26.3) < 0.1                  # 读一个专家约 26 µs
assert abs(ridge - 295.5) < 0.1
# 热点专家分到 2 倍 token（512）就越过拐点，变成受算力限制，耗时从 26.3 µs 涨到约 45.6 µs
t_hot, r_hot, c_hot = expert_time(512)
assert c_hot > r_hot and abs(t_hot * 1e6 - 45.6) < 0.1
# 低于拐点时多分一些 token 几乎不加时间：128 和 256 token 的耗时相同
assert expert_time(128)[0] == expert_time(256)[0] == t_read

# 2) DeepSeek-V3 Decode：320 卡，注意力 TP4 + SP、DP80；专家 EP320，每卡 1 个专家。
#    共享专家当作必选的路由专家，每 token 选 9 个。论文说每个专家每步通常不超过 256 token
ranks, per_tok, cap = 320, 9, 256
total_tokens = cap * ranks / per_tok                   # 整个部署一步最多处理的 token 数
per_dp = total_tokens / 80                             # 每个注意力 DP 组
per_gpu = per_dp / 4                                   # SP 把一个组的 token 再分给 4 张卡
assert 9100 < total_tokens < 9110 and 113 < per_dp < 114
assert abs(per_gpu - cap / per_tok) < 1e-9             # 每卡发出 256/9 ≈ 28.4 个 token

# 3) all-to-all 字节数（负载均衡时）：每卡发出 per_gpu·9 = 256 份隐藏向量，也恰好收到 256 份
#    dispatch 用 FP8（1 B/元素），combine 用 BF16（2 B/元素）是假设；IB 带宽 50 GB/s 取自论文
IB = 50e9
send_vectors = per_gpu * per_tok
assert abs(send_vectors - cap) < 1e-9                  # 发和收对称：每卡发 256 份 = 自己的专家收 256 份
dispatch, combine = cap * h * 1, cap * h * 2
t_a2a = (dispatch + combine) / IB
assert abs(dispatch / 1e6 - 1.835) < 0.001 and abs(t_a2a * 1e6 - 110.1) < 0.1
assert abs(t_a2a * n_moe * 1e3 - 6.39) < 0.01         # 58 层累计约 6.4 ms，只算带宽项，不重叠就加到每步延迟上
assert t_a2a > 4 * t_read                              # 每层通信是读一个专家权重的 4 倍多：Decode 的 MoE 层被通信主导

# 4) 显存：671B 参数 FP8 约 671 GB，放不进 8 × 80 GB；EP320 时每卡专家权重很小
total_fp8 = 671.03e9
assert total_fp8 > 8 * 80e9
per_gpu_experts = n_moe * P_e * 1                      # 每卡 1 个专家、58 层
assert abs(per_gpu_experts / 1e9 - 2.55) < 0.01

print(f"读一个专家 {t_read*1e6:.1f} µs，512 token 的热点专家 {t_hot*1e6:.1f} µs；Decode 部署一步约 {total_tokens:.0f} token，"
      f"每个 DP 组 {per_dp:.0f}，每卡 {per_gpu:.1f}；每层 all-to-all {t_a2a*1e6:.1f} µs，58 层 {t_a2a*n_moe*1e3:.2f} ms；"
      f"每卡专家权重 {per_gpu_experts/1e9:.2f} GB")
```

运行结果：

```text
读一个专家 26.3 µs，512 token 的热点专家 45.6 µs；Decode 部署一步约 9102 token，每个 DP 组 114，每卡 28.4；每层 all-to-all 110.1 µs，58 层 6.39 ms；每卡专家权重 2.55 GB
```

几个结论（推导，只算带宽项，不算延迟项和重叠）：

- 每个专家分到 256 token 时，BF16 专家的强度约 256，仍在拐点 295 以下，读一个专家约 26.3 µs。论文也说 Decode 时“瓶颈是访存而不是计算”。
- 在拐点以下，多分一些 token 不增加专家的计算时间（128 和 256 token 耗时相同）；超过拐点后才按 token 数增长，512 token 的热点专家要 45.6 µs。
- 整个部署一步约 9,102 个 token，每个 DP 组约 114 个，每卡约 28.4 个。这和第 3.2 节的结论一致：要靠 80 个注意力副本把 token 汇起来，每个专家才分得到几百个 token。
- 负载均衡时，每卡发出 256 份、收到 256 份隐藏向量。按 FP8 dispatch、BF16 combine、IB 50 GB/s 估，每层通信约 110 µs，是读一个专家的 4 倍多；58 层累计约 6.4 ms。所以 Decode 的 MoE 部分主要在等通信。DeepSeek-V3 论文说正在探索（exploring）在 Decode 用两个微批重叠：一个微批算注意力时，另一个做 dispatch、MoE、combine；Prefill 的两微批重叠才是已经采用的做法。

### 4.3 专家放置、热点专家与冗余专家

EP 下一层的耗时由最忙的那张卡决定：其他卡做完了，也要等它做完才能开始 combine。专家的负载不均有两个来源：

- **系统性偏好**：有些专家被选得多（热点专家），而且随输入分布变化。DeepSeek-V3 训练时用无辅助损失的负载均衡（见 [training/08 MoE 训练](../../training/08-moe-training/README.md)），但推理时的负载分布和训练数据不同，热点仍会出现。
- **随机波动**：即使路由完全均匀，一步里 token 数有限，各专家分到的 token 数也会有波动。token 越少波动越大。

处理办法是**冗余专家**：把热点专家复制几份，放到不同的卡上，它的 token 分给几个副本。DeepSeek-V3 的做法（论文 3.4.1 节）：

- 按线上服务统计的负载找出高负载专家，定期调整（例如每 10 分钟）；
- Prefill 设 32 个冗余专家，每张卡除了原来的 8 个专家，再放 1 个冗余专家；
- 定好冗余专家后，在节点内按观测负载重排专家，在不增加跨节点 all-to-all 的前提下尽量拉平各卡负载；
- Decode 每卡只放 1 个专家，320 张卡里 64 张放冗余专家和共享专家，因此只需选冗余集合，不用重排；
- 论文在 Prefill 部分（3.4.1 节末尾）还提到正在探索（we are exploring）动态冗余：每卡放更多专家（例如 16 个），每步只激活 9 个，每层 all-to-all 之前现算全局最优的路由方案。这是探索中的方向，不是已经上线的做法。

引擎里的对应功能：vLLM 叫 EPLB（`--enable-eplb`），参数在 `--eplb-config` 里，`window_size` 默认统计 1000 步，`step_interval` 默认每 3000 步重排一次，`num_redundant_experts` 是冗余专家数，要满足“路由专家数 + 冗余专家数能被 EP 卡数整除”。vLLM 文档建议大规模部署设 32 个冗余专家，并写明 DeepSeek-V3 每卡多 1 个冗余专家约多占 2.4 GB 显存；第 2.2 节的代码算出是 2.55e9 字节，即 2.38 GiB，对得上。SGLang 也用 `--enable-eplb` 开启，文档建议定期重排（例如每 1000 个请求）。

### 4.4 实现：热点、冗余专家和随机波动

下面用 DeepSeek-V3 Prefill 的形状模拟：256 个路由专家、top-8、32 张卡。专家热度假设为 Zipf 分布（指数 0.5），打乱编号。对比两种放置：静态放置（每卡 8 个相邻编号的专家）；冗余加重排（复制最热的 32 个专家，用“最大负载优先放到最轻的卡”的贪心法重排，每卡 9 个）。指标是一层里各卡 token 数的 max / mean，Prefill 受算力限制时，这个比值就是这一层相对理想情况慢多少。

```python
import numpy as np

rng = np.random.default_rng(1)
E, k, G = 256, 8, 32                       # 256 个路由专家、top-8、EP32（DeepSeek-V3 Prefill 的最小单元）


def gpu_loads(counts, placement, replicas):
    """counts: (E,) 每个专家这一步收到的 token 数；placement: 每张卡上的专家列表。
    一个专家有 r 份副本时，它的 token 平均分给 r 份。返回 (G,) 每张卡的 token 数。"""
    return np.array([sum(counts[e] / replicas[e] for e in slots) for slots in placement])


def route(p, n_tokens):
    """每个 token 按概率 p 不放回选 k 个专家，返回每个专家收到的 token 数。"""
    g = np.log(p)[None, :] + rng.gumbel(size=(n_tokens, E))     # Gumbel-top-k = 按 p 不放回抽 k 个
    top = np.argpartition(-g, k, axis=1)[:, :k]
    return np.bincount(top.ravel(), minlength=E).astype(float)


# 专家热度：Zipf 形状的假设分布，热点打乱顺序（热专家不会恰好编号相邻）
pop = 1 / np.arange(1, E + 1) ** 0.5
pop = rng.permutation(pop / pop.sum())

# 1) 静态放置：专家 i 放在卡 i // 8，每卡 8 个
static = [list(range(g * 8, g * 8 + 8)) for g in range(G)]
ones = np.ones(E)

# 2) 冗余专家：按观测负载复制最热的 32 个专家，每卡多放 1 个（DeepSeek-V3 Prefill 的设置），
#    再按“最大负载优先放到当前最轻的卡”（LPT 贪心）重排，每卡正好 9 个槽
obs = route(pop, 4096)                                       # 统计窗口里的负载
hot = np.argsort(-obs)[:G]
rep = ones.copy()
rep[hot] = 2
items = sorted([(obs[e] / rep[e], e) for e in range(E) for _ in range(int(rep[e]))], reverse=True)
placed, load = [[] for _ in range(G)], np.zeros(G)
for w, e in items:
    g = min((g for g in range(G) if len(placed[g]) < 9 and e not in placed[g]), key=lambda g: load[g])
    placed[g].append(e)
    load[g] += w
assert all(len(s) == 9 for s in placed)


def imbalance(placement, replicas, n_tokens, trials=20):
    """一步里 max / mean 的期望：MoE 层要等最慢的卡，Prefill 受算力限制时这一层耗时 ∝ 最大负载。"""
    r = []
    for _ in range(trials):
        l = gpu_loads(route(pop, n_tokens), placement, replicas)
        r.append(l.max() / l.mean())
    return float(np.mean(r))


st, rd = imbalance(static, ones, 4096), imbalance(placed, rep, 4096)

assert st > 1.7 and rd < 1.2                                 # 静态放置最慢的卡是平均的 1.8 倍；冗余 + 重排压到 1.2 以内
fit = (lambda l: l.max() / l.mean())(gpu_loads(obs, placed, rep))
assert fit < rd                                              # 在统计窗口上更平（约 1.11），换到新的一步就变差：
                                                             # 放置方案是按有限样本定的，加上每步自身的随机波动
top_share = obs[hot[0]] / 4096                               # 最热专家被多少比例的 token 选中

# 3) 即使路由完全均匀，有限的 token 数也会造成随机不均：token 越少越严重
uni = np.full(E, 1 / E)
small, large = (np.mean([(lambda l: l.max() / l.mean())(gpu_loads(route(uni, n), static, ones))
                         for _ in range(20)]) for n in (64, 4096))
assert small > 1.4 and large < 1.1

# 4) 层与层之间有同步：一步的 MoE 时间 = Σ_层 max_卡 负载。58 个 MoE 层的不均不会互相抵消
layers = [gpu_loads(route(pop, 4096), static, ones) for _ in range(8)]   # 抽 8 层代表
step = sum(l.max() for l in layers) / sum(l.mean() for l in layers)
assert step > 1.5
print(f"最热专家被 {top_share:.0%} 的 token 选中；热点路由，4096 token：静态放置 max/mean = {st:.2f}，冗余专家 + 重排后 = {rd:.2f}（统计窗口上 {fit:.2f}）；"
      f"均匀路由：64 token {small:.2f}，4096 token {large:.2f}；多层累计 {step:.2f}")
```

运行结果：

```text
最热专家被 24% 的 token 选中；热点路由，4096 token：静态放置 max/mean = 1.83，冗余专家 + 重排后 = 1.16（统计窗口上 1.11）；均匀路由：64 token 1.61，4096 token 1.06；多层累计 1.81
```

读法：

- 这组假设下最热的专家被 24% 的 token 选中（均匀时是 8/256 ≈ 3%）。静态放置时最忙的卡是平均的 1.83 倍，这一层就要慢 83%。
- 冗余加重排后降到 1.16。在用来定放置方案的统计窗口上是 1.11，换到新的一步变差，因为方案按有限样本定，每一步本身也有随机波动。这也是论文要定期重新统计的原因。
- 即使路由完全均匀，64 个 token 时 max / mean 也有 1.61，4,096 个 token 时降到 1.06。小 batch 的随机不均靠冗余专家消不掉，因为它不是由某个固定的专家造成的。
- 各层之间有同步，不均不会互相抵消：8 层累计仍是 1.81。

这里在全部 32 张卡之间重排，是简化；DeepSeek-V3 只在节点内重排，以免增加跨节点流量，效果会比这里差一些。

### 4.5 负载不均对尾延迟的影响

一步的 MoE 时间是 Σ_层 max_卡（这一层这张卡的时间）。热点让每层的 max 变大，各层累加；而热点随请求内容变化，不同时刻的步长不同。所以负载不均首先表现为 TPOT 的抖动和 P99 变差，而不只是平均吞吐下降。

Prefill 和 Decode 受影响的方式不同（推导，见第 4.2 节代码）：

- **Prefill** 每个专家分到大量 token，受算力限制，耗时和最大负载成正比，max / mean 直接变成减速比。
- **Decode** 每个专家分到的 token 在拐点以下时，多分一些 token 几乎不加计算时间（读权重的时间不变）。这时不均主要通过两条路影响延迟：热点卡要收发更多的隐藏向量，通信变长；热点专家分到的 token 超过拐点，开始受算力限制。

还有一类做法是给每个专家设容量上限，超出的 token 丢弃（不经过这个专家）。这会改变模型输出，而且哪些 token 被丢取决于同一个 batch 里的其他请求，同一条请求的结果会随负载变化。DeepSeek-V3 论文说训练和推理都不丢 token，推理侧靠上面的部署策略保证负载均衡。

## 5 EP 和 TP、DP 的组合

### 5.1 注意力和专家分开切

一个 MoE 层里有两类参数，适合不同的切法：

| 部分 | 参数量 | 每个 token 都要用吗 | 常见切法 |
|---|---|---|---|
| 注意力、嵌入、稠密层 | 小（约 3%） | 是 | DP（每个副本放一份，处理不同请求），或小规模 TP |
| 路由专家 | 大（约 97%） | 否，只用 k 个 | EP（不同卡放不同专家），专家很大时再对单个专家做 TP |

DeepSpeed-MoE 论文是这样组合的：专家用 EP，专家数不够分时再对单个专家做切分（论文叫 expert-slicing）；非专家参数在节点内用 TP，跨节点用 DP，因为跨节点 TP 的通信开销太大。它还指出 TP 和 EP 的通信可以协调：TP 组内各卡的数据经 all-reduce 后是相同的，all-to-all 只需在 TP rank 相同的卡之间做，延迟从 O(p) 降到 O(p/L)（L 是 TP 度）；论文的例子是 128 卡、8 路 TP，all-to-all 的延迟项从 128·C1 + C2 降到 16·C1 + C2。

现在的引擎常用“注意力 DP + 专家 EP”：

- vLLM：`--enable-expert-parallel` 配合 `--data-parallel-size` 和 `--tensor-parallel-size`，EP 大小自动取 TP × DP。TP = 1 时注意力权重在各 DP rank 复制；TP > 1 时在每个 DP 组内按 TP 切。文档的单节点例子是 DeepSeek-V3 用 `--tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel`。不开 EP 时，MoE 层按大小为 TP × DP 的 TP 组切。
- SGLang：`--tp 8 --ep 8` 配合 `--moe-a2a-backend deepep`；DeepEP 等 all-to-all 后端目前只支持 ep_size = tp_size，ep_size < tp_size 的混合 EP + TP 只能用默认的 `none` 后端（all-reduce 或 all-gather 分发）。

注意力用 DP 而不是 TP，还和 MLA 有关：MLA 只有一份潜向量，纯 TP 时每张卡都要存全量 KV，见 [01 章第 6 节](../01-kv-cache-memory/README.md#6-工程细节与常见坑)第 3 条。DP 时每张卡只存自己那批请求的 KV。

### 5.2 PD 分离下的不同配置

Prefill 和 Decode 的瓶颈不同（[02 章第 7 节](../02-batching-pd/README.md#7-pd-分离)），MoE 下差别更大，DeepSeek-V3 把两者分开部署，用了不同的配置（论文 3.4 节，部署在 H800 集群上）：

| | Prefill | Decode |
|---|---|---|
| 最小部署单元 | 4 节点 32 卡 | 40 节点 320 卡 |
| 注意力 | TP4 + SP，DP8 | TP4 + SP，DP80 |
| 专家 | EP32，每卡 8 个路由专家 + 1 个冗余专家 | EP320，每卡 1 个专家；64 张卡放冗余专家和共享专家 |
| 浅层稠密 MLP | TP1，省 TP 通信 | 未单独说明 |
| all-to-all | 先 IB 跨节点，再 NVLink 节点内转发（和训练相同） | IB 点对点直传，用 IBGDA 降低延迟 |
| 冗余专家 | 定期统计，节点内重排 | 定期统计，不用重排（每卡只有一个专家） |
| 重叠 | 两个计算量相近的微批：一个算注意力和 MoE，另一个做 dispatch 和 combine | 探索中：一个微批算注意力，另一个做 dispatch + MoE + combine |

为什么这样配：

- **Prefill** 的 token 多，受算力限制。EP32 已经能让每个专家分到足够大的 batch；卡数少，all-to-all 的延迟项小；每卡多放几个专家不影响效率。
- **Decode** 的 token 少，受访存和通信延迟限制。EP320 让每卡只读一个专家的权重，单卡访存最少；DP80 把 80 个副本的 token 汇到同一组专家上，弥补第 3.2 节说的 batch 不够。论文说 Decode 时 MoE 部分只需加载一个专家的参数，访存很少，可以只给 dispatch + MoE + combine 分配一小部分 SM，把其余 SM 留给注意力。

引擎里的对应：vLLM 文档建议 PD 分离时 Prefill 实例用 `deepep_high_throughput`，Decode 实例用 `deepep_low_latency`（支持 CUDA Graph），并说明 DeepEP 的 kernel 针对分离部署优化，混合负载下可能表现很差。SGLang 的 DeepEP 有 `normal`（Prefill，高吞吐）和 `low_latency`（Decode，低延迟，兼容 CUDA Graph）两种模式，推荐 `--deepep-mode auto`；两微批重叠用 `--enable-two-batch-overlap` 打开。

### 5.3 几种组合怎么选

| 组合 | 专家权重每卡读多少 | 通信 | 适合 |
|---|---|---|---|
| 纯 TP（专家也按 TP 切） | 每个专家的 1/TP，但所有被选中的专家都读 | 每层 all-reduce | 单机能放下、并发低；最简单 |
| 注意力 DP + 专家 EP（单机） | 本卡上的 E/G 个专家里被选中的 | 每层两次 all-to-all（NVLink） | 单机能放下、并发中高；MLA 模型 |
| 注意力 DP + 大规模 EP（多机） | 每卡 1 个或几个专家 | 跨节点 all-to-all，要分层或点对点优化 | 模型放不进单机，或要极大吞吐；通常配合 PD 分离 |
| EP + 单专家切分 | 一个专家的一部分 | all-to-all + 专家内的 TP 通信 | 卡数多于专家数，延迟要求严 |

## 6 MoE 的量化与专家卸载

### 6.1 量化：专家是大头

量化的方法见 [04 量化](../04-quantization/README.md)，这里只说 MoE 多出来的考虑：

- **量化收益集中在专家上**。专家占 96% 以上的参数，显存主要省在这里。非专家部分只占约 3.4%（Mixtral 1.61B / 46.70B），每个 token 都要过，保留较高精度花不了多少显存。卸载论文在 Mixtral 上比较了注意力和专家分别量化的组合，结论是专家压到 3 bit 或 2 bit、注意力保持较高位宽（16 bit 或 4 bit）更划算，最后选了注意力 4 bit、专家 2 或 3 bit。
- **按什么省带宽要看 batch**。量化在 Decode 上的加速来自少读字节（[04 章第 4 节](../04-quantization/README.md#4-量化什么在哪个阶段加速)）。小 batch 时每步只读 k 个专家，专家量化省下的带宽按激活参数算；大 batch 时读到全部专家，按总参数算。
- **模型方直接发布低精度权重**：DeepSeek-V3 在 Hugging Face 上的 config 里 `quantization_config` 是 FP8（e4m3，128 × 128 的块缩放）；gpt-oss 的 MoE 权重用 MXFP4，见 04 章第 6.3 节。
- **校准数据要覆盖冷门专家**（推导）。PTQ 用 N 个校准 token 时，被选中概率为 p_i 的专家只收到约 N·p_i 个 token。路由越偏，冷门专家的校准样本越少，量化尺度估得越不准。
- **通信也可以量化**。DeepSeek-V3 训练时把 MoE up-projection 之前的激活量化成 FP8 再 dispatch，combine 保留 BF16（论文 3.3.3 节）。第 4.2 节的代码按同样的口径算推理通信，是假设。

### 6.2 专家卸载：显存放不下时

如果 GPU 显存放不下全部专家，可以把专家放在 CPU 内存里，用到时经 PCIe 拷到 GPU。非专家部分（Mixtral 约 1.6B 参数）常驻 GPU。

Eliseev 和 Mazur 的卸载论文（arXiv 2312.17238）针对 batch = 1 的交互式生成，利用了 MoE 的两个规律：相邻 token 常复用同一批专家（第 3.1 节说的时间局部性）；浅层的隐藏状态已经能大致预测后面几层会用哪些专家。对应两个做法：

- **LRU 缓存**：每层在 GPU 上保留最近用过的 k 个专家（论文在 RTX 3060 上取 k = 2，其他 GPU 取 k = 4）；
- **投机加载**：在当前层算完之前，用当前隐藏状态猜下一层的专家，提前开始拷贝；猜错不影响结果，只是浪费了带宽。

论文报告：在 T4、RTX 3060、RTX 3080 Mobile 和 A100 上，完整方案每秒生成 2 到 4 个 token，都明显快于每次加载整个 MoE 层的朴素卸载；论文认为这些 GPU 的瓶颈都在主机到设备的带宽上。

下面估算上限（只算 PCIe 传输时间，不算计算，不算重叠）：

```python
# Mixtral 8x7B 的专家放在 CPU 内存，经 PCIe 搬到 GPU，batch=1
# 单专家 176,160,768 参数（第 2.2 节代码）；2 bit 方案平均 2.6 bit/参数、PCIe Gen3 8–16 GB/s 都取自卸载论文
P_mx, L_mx, k_mx = 176_160_768, 32, 2
e_bytes = P_mx * 2.6 / 8
pcie = 16e9                                            # 取区间上限
BW = 3.35e12                                           # H100 SXM 显存带宽，对照用


def offload_tok_s(miss):
    """每 token 每层要用 k 个专家，未命中的从 CPU 搬。只算传输时间，不算计算，不算和计算的重叠。"""
    return 1 / (L_mx * k_mx * miss * e_bytes / pcie)


assert abs(e_bytes / 1e6 - 57.3) < 0.1                 # 一个 2.6 bit 专家约 57 MB
assert 4.3 < offload_tok_s(1.0) < 4.4                  # 全部未命中：上限约 4.4 token/s
assert 8.5 < offload_tok_s(0.5) < 8.8                  # 缓存命中一半：上限翻倍
# 命中率 h 时每 token 搬 64·(1−h) 个专家；上限和 1/(1−h) 成正比，所以命中率从 50% 到 75% 比从 0 到 50% 更值钱
assert abs(offload_tok_s(0.25) / offload_tok_s(0.5) - 2) < 1e-9

# 每个 token 的 PCIe 搬运量对照显存读取：同样的字节，PCIe 比 HBM 慢约 200 倍
assert 200 < BW / pcie < 215
gpu_resident = 1 / (12.88e9 * 2 / BW)                  # 对照：BF16 全放在 H100 上，batch=1 只读激活参数
assert 129 < gpu_resident < 131

# 非专家部分（注意力、嵌入、输出层、norm、路由器）常驻 GPU：Mixtral 只有约 1.6B 参数
non_expert = 46_702_792_704 - 32 * 8 * P_mx
assert abs(non_expert / 1e9 - 1.60) < 0.01
print(f"单专家 {e_bytes/1e6:.1f} MB；卸载上限：全未命中 {offload_tok_s(1.0):.2f} token/s，"
      f"命中一半 {offload_tok_s(0.5):.2f}，命中 75% {offload_tok_s(0.25):.2f}；常驻 H100 {gpu_resident:.0f}；"
      f"非专家参数 {non_expert/1e9:.2f}B")
```

运行结果：

```text
单专家 57.3 MB；卸载上限：全未命中 4.37 token/s，命中一半 8.73，命中 75% 17.47；常驻 H100 130；非专家参数 1.61B
```

读法：

- 2.6 bit 的 Mixtral 专家约 57.3 MB。每个 token 要用 32 层 × 2 = 64 个专家，全部未命中时 PCIe 16 GB/s 的上限约 4.37 token/s。论文报告的 2 到 4 token/s 在这个量级，说明瓶颈确实在 PCIe。
- 上限和 1/(未命中率) 成正比：命中一半是 8.73，命中 75% 是 17.47。所以缓存命中率从 50% 提到 75%，比从 0 提到 50% 更值钱。
- 同样的模型 BF16 常驻 H100（3.35 TB/s），batch = 1 的上限约 130 token/s。PCIe 比 HBM 慢约 200 倍，卸载只适合显存实在放不下、又只需要单用户低速生成的场景。
- batch 变大对卸载不利：第 3.1 节的 D(b) 增长很快，Mixtral 在 b = 8 时每层就要用约 7.2 个专家，缓存很快失效。

## 7 数值例子：一张卡上的 Mixtral，batch 从 1 到 64

条件：Mixtral 8x7B，权重 FP8（1 字节/参数，假设），放在一张 H100 SXM（80 GB，3.35 TB/s）上，46.7 GB 放得下。只算 Decode 每步读权重的下界，不算 KV、kernel 效率和路由的偏好。

```python
# Mixtral 8x7B 用 FP8 权重（1 B/参数）放在一张 H100 SXM（80 GB，3.35 TB/s）上做 Decode
# 只算权重读取的下界，不算 KV、不算 kernel 效率；参数数来自第 2.2 节代码
P_total, P_e, L, E, k = 46_702_792_704, 176_160_768, 32, 8, 2
P_non_expert = P_total - L * E * P_e
BW = 3.35e12


def distinct(b):
    return E * (1 - (1 - k / E) ** b)


def step_bytes(b):
    """一步要读的权重字节：非专家部分全读；每层读到的不同专家各读一次。"""
    return P_non_expert + L * distinct(b) * P_e


rows = []
for b in (1, 2, 4, 8, 16, 64):
    t = step_bytes(b) / BW
    rows.append((b, distinct(b), step_bytes(b) / 1e9, t * 1e3, b / t))

# b=1 读 12.88 GB（就是激活参数），b=64 读满 46.7 GB（就是总参数）
assert abs(rows[0][2] - 12.88) < 0.01 and abs(rows[-1][2] - 46.70) < 0.01
# 单步时间：3.8 ms → 13.9 ms；batch 从 1 到 8，时间变成约 3.3 倍，吞吐只涨约 2.4 倍
assert abs(rows[0][3] - 3.84) < 0.01 and abs(rows[-1][3] - 13.94) < 0.01
assert 3.2 < rows[3][3] / rows[0][3] < 3.4 and 2.3 < rows[3][4] / rows[0][4] < 2.5
# 对照：同样 46.7B 的稠密模型每步都读 46.7 GB；MoE 的优势在 b=1 时是 3.63 倍，b=8 时只剩约 1.1 倍
dense = P_total / BW
assert abs(dense / (rows[0][3] / 1e3) - 3.63) < 0.01
assert 1.05 < dense / (rows[3][3] / 1e3) < 1.15
for r in rows:
    print("b=%-3d 读到专家 %.2f/层  读权重 %.2f GB  单步 %.2f ms  吞吐上限 %.0f token/s" % r)
```

运行结果：

```text
b=1   读到专家 2.00/层  读权重 12.88 GB  单步 3.84 ms  吞吐上限 260 token/s
b=2   读到专家 3.50/层  读权重 21.34 GB  单步 6.37 ms  吞吐上限 314 token/s
b=4   读到专家 5.47/层  读权重 32.43 GB  单步 9.68 ms  吞吐上限 413 token/s
b=8   读到专家 7.20/层  读权重 42.19 GB  单步 12.59 ms  吞吐上限 635 token/s
b=16  读到专家 7.92/层  读权重 46.25 GB  单步 13.81 ms  吞吐上限 1159 token/s
b=64  读到专家 8.00/层  读权重 46.70 GB  单步 13.94 ms  吞吐上限 4591 token/s
```

逐行看：

- b = 1：每层读 2 个专家，一步读 12.88 GB，就是激活参数；单步 3.84 ms，上限 260 token/s。
- b = 8：每层平均读到 7.20 个专家，一步读 42.19 GB；单步 12.59 ms，是 b = 1 的 3.3 倍，吞吐只涨到约 2.4 倍（635 token/s）。
- b = 16 以后：几乎读满 8 个专家，一步读约 46.7 GB，单步时间不再变（13.8 到 13.9 ms），吞吐又开始随 batch 线性增长，和稠密模型一样。
- 对照：同样 46.7B 的稠密模型每步都读 46.7 GB。MoE 的优势在 b = 1 时是 3.63 倍，b = 8 时只剩约 1.1 倍。

所以“MoE 推理快”要加条件：单卡小 batch 时，延迟按激活参数算；大 batch 时，带宽账和同样大小的稠密模型差不多，省下的只有计算量，而这时还没到算力瓶颈，计算量省了也看不出来。

## 8 工程细节与常见坑

**1. 按激活参数估显存**

- 现象：按“13B 激活”估算 Mixtral 能放进一张 40 GB 卡，结果加载就 OOM。
- 原因：所有专家都要放在显存里，显存按总参数算。Mixtral BF16 是 93.4 GB，不是 25.8 GB。
- 排查：用第 2.2 节的方法从 config 数出总参数，再按 [01 章](../01-kv-cache-memory/README.md)的方法加上 KV 和预留。

**2. 按 batch = 1 的速度推大 batch 的吞吐**

- 现象：单请求压测时 MoE 很快，上线后加大并发，吞吐远低于“batch × 单请求速度”，单步延迟随并发明显变长。
- 原因：batch 变大后每层读到的专家数按 D(b) 增长，单步读的字节从 N_act 涨向 N_total。Mixtral 从 b = 1 到 b = 8，单步时间变成 3.3 倍（第 7 节）。
- 排查：按 D(b) 估单步读取，画出单步时间和 batch 的关系；压测时测多个并发点，不要只测 b = 1。

**3. 热点专家导致 TPOT 抖动和 P99 变差**

- 现象：平均吞吐正常，但 TPOT 的 P99 明显高于平均，而且和请求内容有关（例如代码类请求多的时段变差）。
- 原因：EP 下每层等最忙的卡（第 4.4 节）；热点专家随输入分布变化，冗余专家集合是按过去的统计定的。
- 排查：打开引擎的负载统计（vLLM 的 `log_balancedness`，或按专家统计每步 token 数），看各卡 max / mean 和请求类型的关系；开 EPLB，缩短重排间隔，增加冗余专家数，代价是显存（DeepSeek-V3 每个冗余专家每卡约 2.4 GB）。

**4. 冗余专家数和 EP 卡数不匹配**

- 现象：开 EPLB 后引擎启动失败，或者某些卡比别的卡多放一个专家，负载反而更不均。
- 原因：vLLM 要求路由专家数加冗余专家数能被 EP 卡数整除；每卡的专家槽位数要一致。
- 排查：按 (E + 冗余数) / G 算每卡槽位；`num_redundant_experts` 用 `auto` 或手动凑整除。

**5. all-to-all 后端和负载类型不匹配**

- 现象：同一套 EP 配置，PD 分离时表现好，混合部署时吞吐或延迟明显变差；或者 Decode 开不了 CUDA Graph，单步开销大。
- 原因：DeepEP 有高吞吐和低延迟两套 kernel，分别针对 Prefill 和 Decode；vLLM 文档说 DeepEP 的 kernel 针对分离部署优化，混合负载下可能表现很差。只有低延迟模式兼容 CUDA Graph。
- 排查：PD 分离时 Prefill 用高吞吐模式、Decode 用低延迟模式；混合部署用 vLLM 的通用后端 `allgather_reducescatter`，或 SGLang 的 `--deepep-mode auto`。另外，SGLang 的 DeepEP 后端要求 ep_size = tp_size。

**6. 小 batch 下 EP 卡数开得过大**

- 现象：EP 从 8 卡扩到 32 卡，单步延迟没降，甚至变长。
- 原因：Decode 的 all-to-all 消息小，受延迟限制，延迟项随参与的卡数增长（DeepSpeed-MoE 论文）；跨节点后走 IB，带宽只有 NVLink 的约 1/3.2（DeepSeek-V3 论文的数字）。每个专家分到的 token 少，读专家权重的时间本来就短，省下的抵不过多出的通信。
- 排查：分别测注意力、dispatch、专家计算、combine 的时间；用第 4.2 节的方法估算每层通信；考虑分层 all-to-all、限制每个 token 发往的节点数、或者单机 EP。

**7. 投机解码在 MoE 上加速比偏低**

- 现象：同样的草稿接受率，MoE 模型的加速比明显低于稠密模型。
- 原因：验证 γ + 1 个 token 相当于 b = γ + 1，读到的专家数按 D(b) 增长，验证不再“几乎免费”。见 [03 章第 6.4 节](../03-speculative-decoding/README.md#64-其他代价)。
- 排查：按 D(γ + 1) 估算验证一步的读取，和 batch = 1 比；大 batch 服务时投机解码的收益更小。

**8. 卸载方案在多并发下崩掉**

- 现象：单用户时卸载方案每秒几个 token，两三个并发后速度下降很多。
- 原因：LRU 缓存依赖相邻 token 复用专家；多个请求同时跑，每层要用的专家数按 D(b) 增长，缓存命中率下降，PCIe 流量成倍增长。
- 排查：统计每层每步的专家命中率；卸载只用于单用户场景，多并发时换成量化后整模型常驻，或多卡 EP。

**9. 只用均匀路由的公式估算**

- 现象：按 D(b) 估出的读取量和实测对不上，有时实测读得更少，但延迟更差。
- 原因：真实路由有热点和时间局部性（Mixtral 论文 Table 5）。读到的专家少，带宽省一点，但 token 集中在少数专家上，EP 下负载更不均。
- 排查：用线上 trace 统计每层专家的选中频率，按真实分布做第 3.3 节、第 4.4 节那样的模拟。

## 9 对比与取舍

### 9.1 MoE 与同样总参数的稠密模型

| 维度 | MoE（E 选 k） | 稠密 |
|---|---|---|
| 显存 | 按 N_total | 按 N |
| batch = 1 每步读的权重 | 按 N_act，约 k/E 的专家 | 全部 |
| 大 batch 每步读的权重 | 趋向 N_total，和稠密一样 | 全部 |
| 每 token 计算 | 按 N_act | 按 N |
| 吃满算力需要的 batch | 稠密的 E/k 倍 | 约为算力带宽比 |
| 多卡部署 | EP，每层两次 all-to-all，要处理负载不均 | TP / PP，通信模式固定 |
| 什么时候 MoE 占优 | 单卡小 batch 的延迟；或大规模 EP 把 batch 汇起来后的计算量 | 中等 batch、单机部署、对尾延迟稳定性要求高 |

### 9.2 显存放不下时的几种办法

| 办法 | 省什么 | 代价 | 适合 |
|---|---|---|---|
| 量化专家 | 专家的字节数，显存和带宽都省 | 精度风险；冷门专家校准样本少 | 几乎都先做这一步，见 [04 量化](../04-quantization/README.md) |
| 多卡 EP | 每卡只放部分专家 | all-to-all 通信、负载不均 | 服务端，有高速互联 |
| 专家卸载到 CPU | GPU 显存 | PCIe 比 HBM 慢约 200 倍；多并发时崩 | 单用户、消费级显卡 |
| 换更小的模型 | 一切 | 能力下降 | 以上都不行时 |

### 9.3 相关章节

| 想了解 | 在哪讲 |
|---|---|
| 从 config 数参数、KV 估算、MLA 在 TP 下的 KV 复制 | [01 KV Cache 与显存估算](../01-kv-cache-memory/README.md) |
| 算术强度、PD 分离的基本原理 | [02 批处理与 PD 分离](../02-batching-pd/README.md) |
| 投机解码在 MoE 上的验证代价 | [03 投机解码](../03-speculative-decoding/README.md) |
| 量化方法本身 | [04 量化](../04-quantization/README.md) |
| 路由、负载均衡损失、训练侧 EP | [training/08 MoE 训练](../../training/08-moe-training/README.md) |
| roofline、all-to-all 等通信原语 | [core/15 GPU 与性能基础](../../../core/15-gpu-performance/README.md) |

## 10 自测清单

- [ ] 从 Mixtral 或 DeepSeek-V3 的 config 数出总参数和激活参数，说出显存按哪个算、batch = 1 的带宽按哪个算
- [ ] 推导 D(b) = E·(1 − (1 − k/E)^b)，说出它用了哪些假设，算出 Mixtral 和 DeepSeek-V3 读到 90% 专家所需的 batch
- [ ] 说出专家 GEMM 的强度为什么是 b·k/E，以及 DeepSeek-V3 要多大 batch 才吃满 H100 的算力
- [ ] 画出 EP 一层的执行顺序，指出两次 all-to-all，估算每层通信的字节数
- [ ] 说出分层 all-to-all 和限制节点数分别降低了什么
- [ ] 说出热点专家怎样拖慢一层，冗余专家怎么选、怎么放，为什么要定期重新统计
- [ ] 说出负载不均在 Prefill 和 Decode 上的影响有什么不同
- [ ] 对比 DeepSeek-V3 Prefill 和 Decode 的并行配置，说清每一处差别的原因
- [ ] 说出注意力用 DP、专家用 EP 比纯 TP 好在哪里
- [ ] 估算专家卸载到 CPU 后的速度上限，说出它为什么只适合单用户

## 资料

- DeepSeek-AI，[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)，arXiv 2412.19437，2024-12（2.1.2 节 MoE 结构与节点限制路由，3.2.2 节 all-to-all 实现与 NVLink、IB 带宽，3.3.3 节 FP8 通信，3.4 节推理部署与冗余专家，4.2 节模型超参数），2026-11 查阅
- Jiang 等，[Mixtral of Experts](https://arxiv.org/abs/2401.04088)，arXiv 2401.04088，2024-01（2.1 节稀疏参数量与激活参数量，第 5 节与 Table 5 路由的时间局部性），2026-11 查阅
- Rajbhandari 等，[DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale](https://arxiv.org/abs/2201.05596)，arXiv 2201.05596，v2 2022-07（第 5 节推理系统：并行组合、分层 all-to-all、并行协调的通信），2026-11 查阅
- Eliseev、Mazur，[Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238)，arXiv 2312.17238，2023-12（LRU 专家缓存、投机加载、混合量化，Table 2 速度），2026-11 查阅
- Mistral AI，[Mixtral-8x7B-v0.1 config.json](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1)，Hugging Face，2026-11 查阅
- DeepSeek-AI，[DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3)，Hugging Face，2026-11 查阅
- vLLM 文档，[Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html)（EP 大小、all-to-all 后端、EPLB、PD 分离），2026-11 查阅
- SGLang 文档，[Expert Parallelism](https://docs.sglang.io/advanced_features/expert_parallelism.html)（`--moe-a2a-backend`、DeepEP 模式、两微批重叠、EPLB），2026-11 查阅
- NVIDIA，[H100 Tensor Core GPU 产品页](https://www.nvidia.com/en-us/data-center/h100/)，2026-11 查阅
