# KV Cache 与显存估算

> 预计 180 分钟 · [配套练习](questions.md)
> 前置：[LLM 与 Transformer 基础](../../foundations/llm-foundations/README.md)（自注意力、Q/K/V、自回归生成）

## 1 一条会话需要多少显存

设一个解码请求已经处理了 31 个词元，随后要从同一个前缀生成两种候选结尾，各自追加 2 个词元。引擎按每块 16 个词元分配缓存。在分支刚建立时，可以让两条序列引用相同的两个物理块。第二块只写了 15 个位置，各分支继续追加时需要分别维护不同的内容。

```text
共同前缀   [01 … 16] [17 … 31 ·]
候选甲     [共用块]   [17 … 31 甲] [甲 · … ·]
候选乙     [共用块]   [17 … 31 乙] [乙 · … ·]
```

假设只有两条候选仍持有引用，旧的末块可以留给其中一条。候选分叉后共用一个完整块，另有两个写满的私有块和两个刚写入首个位置的块，总共 5 块。若另有节点继续持有未修改的 31 词元前缀，原来那个半满块也不能释放。按两条序列各自的逻辑长度相加，无法区分这些情况。

要把块数换成字节，先算各层每个词元的键和值。假设 36 层、每层 8 个 KV 头、每头 128 维，BF16 每个元素占 2 字节。每个词元对应 $2×36×8×128×2=147456$ 字节。5 个块占 11.25 MiB，尚未包含块表、工作区和其他运行时开销。

容量估算分三步。先从[模型配置](#31-三个公式)算出每个位置的字节数，再根据[分页和共享方式](#52-块表引用计数写时复制)确定物理块数，最后从[单卡预算](#33-单卡-kv-缓存容量与并发会话数)中扣掉其他常驻和临时开销。核算结果与引擎日志不一致时，回查[单位和并行切分方式](#6-缓存分配与并行切分的误差来源)。

| 符号 | 含义 |
|---|---|
| L | 层数（config 里的 `num_hidden_layers`） |
| d | 隐藏维度（`hidden_size`） |
| n_h | 查询头数（`num_attention_heads`） |
| n_kv | KV 头数（`num_key_value_heads`）；MHA 时 n_kv = n_h |
| d_h | 每个头的维度（`head_dim`） |
| N | 参数量（稠密模型；MoE 另说） |
| T | 当前这一步注意力要覆盖的 token 数（上下文长度） |
| b | batch 里同时解码的序列数 |
| s | 每个元素的字节数，BF16 为 2，FP8 为 1 |

## 2 KV Cache 为什么能加速

### 2.1 从注意力出发：为什么缓存 K、V，不缓存 Q

注意力的定义见 [Self-Attention 与 KV 头的演进](../../foundations/llm-foundations/README.md#3-self-attention-与-kv-头的演进)。这里只看解码器某一层、某一个头在位置 t 的输出：

```text
q_t = W_Q h_t      k_j = W_K h_j      v_j = W_V h_j        （h_j 是第 j 个位置进这一层的隐藏状态）

o_t = Σ_{j≤t} softmax_j( q_t · k_j / √d_h ) · v_j
```

因果掩码把求和的范围限制在 j ≤ t。假设模型权重、位置编码规则和掩码保持不变，并关闭训练时的随机操作。

1. **历史位置的 K、V 不会变。** 第一层的 h_j 只取决于第 j 个 token。o_j 只用到位置 ≤ j 的 K、V，所以第二层的 h_j 也只取决于 token 0..j。逐层归纳，任意一层的 k_j、v_j 只取决于位置 0 到 j 的 token。后面追加 token 不会改变它们，算一次就能一直用。
2. **历史位置的 Q 不会再用。** 生成第 t+1 个 token 只需要每层的 o_t，而 o_t 只用 q_t。q_j（j < t）只参与计算 o_j。o_j 早已算完，并且已经通过下一层的 k_j、v_j 进了缓存。所以 Q 没有缓存的理由。
3. **复用要求前缀的计算结果保持不变。** 双向编码器允许旧位置关注新 token，追加输入后，原有各层的 KV 可能失效。

采用固定频率的 RoPE 时，旋转角度只由位置决定，因而可以缓存旋转后的键。若频率随序列长度动态调整，需要核对旧键对应的位置变换是否仍然有效。在无填充、无截断的连续序列中，下一个逻辑位置等于已缓存长度。滑动窗口丢弃旧项后，两者就会不同。

代价也从这里来：缓存和前缀一一绑定。前缀里任何一个 token 变了，从那里往后的 K、V 全部失效。这是第 [Agent 推理服务](../agent-serving/README.md) 前缀缓存要处理的问题。

### 2.2 每步的计算量：有缓存和没缓存

设 N 是本步参与矩阵乘的参数量，线性层每个 token 约需 2N FLOPs，每次乘加按两次浮点运算计。下文容量算例用模型总参数量近似 N，忽略嵌入查表和小算子的差异。注意力打分与加权求和还需单独计算。一个查询头对 T 个位置打分、加权各做 T·d_h 次乘加，因此每层每个查询位置约需 4·n_h·d_h·T FLOPs。

在第 T 步（注意力覆盖 T 个 token）：

```text
有缓存：只算 1 个新 token
  F_cache(T)   = 2N + 4·L·n_h·d_h·T

没缓存：T 个 token 全部重算
  F_nocache(T) = 2N·T + 4·L·n_h·d_h·T²

比值 F_nocache / F_cache ≈ T
```

若已完成长度为 P 的 Prefill，随后再做 n 次增量前向，第 i 步的上下文长为 P+i。无缓存时，线性层计算量约为 `2N·[nP+n(n+1)/2]`，有缓存时约为 `2N·n`。Prefill 已给出首个输出 token，因此生成 n 个 token 通常只需再做 n−1 次前向。

无缓存的公式按完整 T×T 得分矩阵计数。跳过因果掩码上三角时，T² 换为 T(T+1)/2。有缓存时只需计算最后一行，代价随 T 线性增长。两种做法对**最后一个查询**都需要读满 T 个位置，差别在于是否重算早期查询及其投影和 MLP。

第 2.5 节按矩阵乘法统计 FLOPs，输出投影只作用于最后一个位置，因此单列计数。

### 2.3 每步读写多少字节：为什么 Decode 受带宽限制

用算术强度 I 衡量单位显存流量所完成的浮点运算量。若 I 低于硬件的峰值算力与显存带宽之比，带宽给出的性能上界更低。H100 SXM 的稠密 BF16 拐点约为 295 FLOP/B，推导见 [H100 的拐点：约 295 FLOP/B](../../foundations/gpu-performance/README.md#23-h100-的拐点约-295-flopb)。

有缓存时，一步 Decode 同时处理 b 条序列，每条的上下文长度为 T：

```text
计算   F = b · (2N + 4·L·n_h·d_h·T)
读权重 s·N                              每步读一遍，b 条序列共用
读 KV  b · T · 2·L·n_kv·d_h·s           每条序列读自己的全部历史 K、V
写 KV  b · 2·L·n_kv·d_h·s               每条序列写 1 个 token，相对读可以忽略

I = F / (s·N + b·T·2·L·n_kv·d_h·s)
```

看两个极限（BF16，s = 2）：

| 情况 | 近似 | 结论 |
|---|---|---|
| 上下文很短（T 小） | I ≈ 2b·N / (2N) = b | batch 多大，强度就多大。b=1 时 I≈1，算力几乎全闲。加大 batch 有效 |
| batch 很大（b 大） | I → (2N + 4·L·n_h·d_h·T) / (T·2·L·n_kv·d_h·2) | 权重读取被摊薄，剩下 KV 读取。注意力部分的强度固定为 n_h / n_kv，和 batch 无关 |

在没有共享前缀的批次中，权重由所有序列共用。每增加一条序列，权重读取的平均成本下降，但这条序列的 KV 仍需单独读取。长上下文下，KV 读取量决定了算术强度的上限。

Shazeer 在 MQA 论文中把增量解码的访存与计算之比写成 Θ(n/d + 1/b)，其中 n 是序列长度。增加 batch 能摊薄 1/b 项。把每个查询头独立的 KV 改为全部查询头共享，历史 KV 的读取量则降为原来的 1/h，这里的 h 是查询头数。

代入 Qwen3-8B（n_h=32，n_kv=8）：注意力部分强度为 32/8 = 4。上下文 32K、batch 10 时整体强度约 5.5 FLOP/B（第 3.3 节代码算出），离 295 差了 50 多倍。

若每步都重算前缀，线性层约需 2NT FLOPs，单次读权重约 sN 字节。只计权重读取时，BF16 下的线性层强度约为 T。长前缀有利于利用矩阵乘算力，但要为历史位置重新计算投影和前馈网络。

### 2.4 Prefill 和 Decode

下表按稠密 BF16 模型、无前缀命中、每步完整读取一次权重估算。实际瓶颈还取决于输入长度、批量和内核效率。

| 阶段 | 输入 | 做什么 | 一步的强度 | 瓶颈 |
|---|---|---|---|---|
| Prefill | 整段 prompt，T_p 个 token | 并行算出所有位置的 K、V，写入缓存，输出第一个 token | ≈ T_p | 长提示通常受算力限制 |
| Decode | 每条序列 1 个新 token | 读全部权重和全部 KV，算一个 token | ≈ b（短上下文），长上下文时趋近 n_h / n_kv | 小批量通常受显存带宽限制 |

将长提示与正在解码的请求放在同一步，可以复用一次权重读取。若提示太长，已有会话的下一个 token 就要等更久。怎样限制每步的 Prefill 预算，见 [连续批处理与 Prefill / Decode 分离](../batching-pd/README.md)。

### 2.5 实现：带 KV Cache 的解码循环

用一个两层、四头的小型 Transformer 检验上面的推导。模型使用 RoPE、因果掩码和贪心解码，计算由 NumPy 完成。

1. 用 KV Cache 贪心解码 20 个 token；
2. 拿整段带因果 mask 的前向做对照，逐步比较 logits 和最终缓存，允许浮点运算的舍入误差；
3. 将逐步统计的矩阵乘 FLOPs 与第 2.2 节的公式核对。

```python
import numpy as np

rng = np.random.default_rng(0)
VOCAB, d, n_h, d_h, L, d_ff = 50, 32, 4, 8, 2, 64   # 词表、隐藏维、头数、头维、层数、MLP 宽
FLOPS = [0]                                         # 全局 FLOPs 计数器


def mm(a, b):
    """矩阵乘并记 FLOPs：(..., m, k) @ (..., k, n) 记 2·(...·m)·k·n。"""
    FLOPS[0] += 2 * int(np.prod(a.shape[:-1])) * a.shape[-1] * b.shape[-1]
    return a @ b


def w(*shape):
    return rng.normal(0, 0.3, shape)


E, W_out = w(VOCAB, d), w(d, VOCAB)
layers = [dict(q=w(d, n_h * d_h), k=w(d, n_h * d_h), v=w(d, n_h * d_h),
               o=w(n_h * d_h, d), up=w(d, d_ff), down=w(d_ff, d)) for _ in range(L)]


def rms(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def rope(x, pos):
    """x: (n_h, t, d_h)，pos: (t,) 绝对位置。缓存里存的是旋转之后的 K。"""
    half = d_h // 2
    ang = pos[:, None] * (10000.0 ** (-np.arange(half) / half))[None, :]   # (t, half)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * np.cos(ang) - x2 * np.sin(ang),
                           x1 * np.sin(ang) + x2 * np.cos(ang)], -1)


def attention(x, p, pos, cache):
    t = x.shape[0]
    heads = lambda m: m.reshape(t, n_h, d_h).transpose(1, 0, 2)    # (t, n_h·d_h) → (n_h, t, d_h)
    q = rope(heads(mm(x, p["q"])), pos)
    k = rope(heads(mm(x, p["k"])), pos)
    v = heads(mm(x, p["v"]))
    if cache is not None:                                          # 追加到这一层自己的缓存
        cache["k"] = np.concatenate([cache["k"], k], 1)
        cache["v"] = np.concatenate([cache["v"], v], 1)
        k, v = cache["k"], cache["v"]                              # (n_h, T, d_h)，T = 历史 + 新
    s = mm(q, k.transpose(0, 2, 1)) / np.sqrt(d_h)                 # (n_h, t, T)
    s = np.where(np.arange(k.shape[1])[None, :] > pos[:, None], -np.inf, s)   # 因果 mask
    a = np.exp(s - s.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    o = mm(a, v).transpose(1, 0, 2).reshape(t, n_h * d_h)
    return mm(o, p["o"])


def forward(tokens, pos, caches=None, last_only=True):
    x = E[np.asarray(tokens)]                                      # (t, d)
    for l, p in enumerate(layers):
        x = x + attention(rms(x), p, pos, None if caches is None else caches[l])
        x = x + mm(np.maximum(mm(rms(x), p["up"]), 0), p["down"])
    if last_only:                                                  # 生成时只要最后一个位置
        x = x[-1:]
    return mm(rms(x), W_out)                                       # (1 或 t, VOCAB)


def new_caches():
    return [dict(k=np.zeros((n_h, 0, d_h)), v=np.zeros((n_h, 0, d_h))) for _ in range(L)]


prompt, n_new = [3, 14, 15, 9, 26], 20

# 1) 带 KV Cache 的贪心解码：Prefill 一次，之后每步只喂 1 个新 token
caches, toks, step_logits = new_caches(), list(prompt), []
logits = forward(prompt, np.arange(len(prompt)), caches)
for _ in range(n_new):
    step_logits.append(logits[-1])
    toks.append(int(logits[-1].argmax()))
    logits = forward([toks[-1]], np.array([len(toks) - 1]), caches)  # 位置 = 已缓存长度

# 2) 对照：整段带因果 mask 的前向，第 i 行是“看到 token 0..i 之后”的预测
full = forward(toks, np.arange(len(toks)), last_only=False)
for i, lg in enumerate(step_logits):
    assert np.allclose(lg, full[len(prompt) - 1 + i], atol=1e-9)
# 增量写出的缓存，和一次性 Prefill 整段得到的缓存逐元素相同：历史 K、V 不随新 token 改变
ref = new_caches()
forward(toks, np.arange(len(toks)), ref)
for c, r in zip(caches, ref):
    assert c["k"].shape == (n_h, len(toks), d_h)                   # 每层各存一份
    assert np.allclose(c["k"], r["k"]) and np.allclose(c["v"], r["v"])

# 3) 数第 T 步的 FLOPs，和正文式子对上
P = 2 * (4 * d * n_h * d_h + 2 * d * d_ff)     # 每层每 token 的线性层 FLOPs（≈ 2 × 每层参数量）
head = 2 * d * VOCAB                          # 输出层，只算最后一个位置
with_cache = without_cache = 0
for T in range(len(prompt) + 1, len(toks) + 1):  # T = 这一步注意力覆盖的 token 数
    c2 = new_caches()
    forward(toks[:T - 1], np.arange(T - 1), c2)  # 先把前 T-1 个 token 写进缓存（不计）
    FLOPS[0] = 0
    forward([toks[T - 1]], np.array([T - 1]), c2)
    assert FLOPS[0] == L * (P + 4 * n_h * d_h * T) + head
    with_cache += FLOPS[0]
    FLOPS[0] = 0
    forward(toks[:T], np.arange(T))              # 不用缓存：整段重算
    assert FLOPS[0] == L * (T * P + 4 * n_h * d_h * T * T) + head
    without_cache += FLOPS[0]
ratio = without_cache / with_cache
print(f"prompt {len(prompt)}，生成 {n_new}：无缓存 / 有缓存 FLOPs = {ratio:.1f} 倍")
assert ratio > len(prompt) + n_new / 2 - 1       # 约等于“平均上下文长度”
```

这段代码生成 20 个 token，首个 token 由 Prefill 的 logits 得到。只求输出时，再做 19 次增量前向就可以停止。循环额外执行第 20 次前向，把最后生成的 token 也写入缓存，以便和整段计算的缓存对照。下方 FLOPs 比较覆盖这 20 次增量前向，不计起始 Prefill。

- `forward` 里新 token 的位置是 `len(toks) - 1`，也就是已缓存的长度。RoPE 和因果 mask 都靠它。
- 缓存按层存：`caches[l]` 是第 l 层自己的 K、V，形状 (n_h, T, d_h)。每层的 K、V 都不同，不能共用。
- 带缓存的一步里，打分矩阵的形状是 (n_h, 1, T)，不再是 (n_h, T, T)。这就是计算从 T² 降到 T 的地方。
- 最后一个 assert 说明，这个例子里没缓存比有缓存多做约 15 倍计算，差不多是平均上下文长度。

## 3 显存估算：权重、KV、激活

推理时一张卡上的显存大致分四块：

```text
总显存 ≈ 权重 + KV Cache + 激活（临时张量） + 运行时开销（CUDA context、通信缓冲、CUDA Graph 等）
```

### 3.1 三个公式

**权重**：

```text
权重字节 = 参数量 × 每参数字节数
BF16/FP16 = 2，FP8/INT8 = 1，INT4 ≈ 0.5（另加分组缩放因子，见《量化》）
```

参数量最好从 config 自己数一遍，能顺便发现 config 读错了。稠密模型每层的参数是 Q、K、V、O 四个投影加 MLP：

```text
每层 ≈ d·n_h·d_h（Q） + 2·d·n_kv·d_h（K、V） + n_h·d_h·d（O） + 3·d·d_ff（SwiGLU 的 gate、up、down）
总参数 ≈ L × 每层 + 词表 × d × (1 或 2，看输入输出嵌入是否共享)
```

MoE 部署若让全部专家常驻显存，权重容量按所有专家计，单个 token 的计算量按实际激活的专家计。若使用专家卸载，还要区分常驻权重和每步需要传输的权重，见 [MoE 推理](../moe-inference/README.md)。

**KV Cache**（MHA、MQA、GQA 通用）：

```text
每 token KV 字节 = 2 × L × n_kv × d_h × s
                   ↑K 和 V
等长、无共享时的逻辑 KV 字节 = 每 token KV 字节 × 序列长度 × 并发序列数
```

对于长度不同的序列，可以把上式的“序列长度 × 并发序列数”换成各序列已缓存长度之和。若引擎按块分配显存，计算物理占用时先按序列分别向上取整，再把共享的物理块按块号去重。MLA 存储潜向量，需要改用第 4.3 节的布局。

**同样的平均长度也可能需要不同数量的物理块。** 每块容纳 16 个位置时，两条长度分别为 15 和 17 的序列需要 3 块，两条长度都是 16 的序列只需 2 块。若两条序列接下来还要各写入一个 token，前者仍需 3 块，后者却要 4 块。准入判断取决于要保证多少后续输出空间。

```python
def private_blocks(lengths, extra=0, block_size=16):
    # 各序列无共享，长度为已经写入 KV 的位置数
    return sum((n + extra + block_size - 1) // block_size for n in lengths)


assert private_blocks([15, 17]) == 3
assert private_blocks([16, 16]) == 2
assert private_blocks([15, 17], extra=1) == 3
assert private_blocks([16, 16], extra=1) == 4
```

这段计算给出容纳指定位置所需的块数。若引擎已提前分配完整的缓存池，活跃块数增加时，进程向设备申请的总字节数可以保持不变。容量分析应同时记录缓存池大小与可回收块数。

**激活**：推理不存反向传播要用的激活，只有前向的临时张量，用完即释放。它的峰值由一步最多处理多少 token 决定：

```text
激活峰值 ≈ 一步的 token 数 × (几个 d 宽的张量 + 两个 d_ff 宽的张量) × s
```

在使用分块 Prefill 的配置中，`max_num_batched_tokens` 等参数限制一步处理的 token 数，见 [批处理与 PD 分离](../batching-pd/README.md)。下例按 Qwen3-8B 每步 8K token 估算的临时激活约为 0.67 GB。部署时还需测量 logits、通信缓冲和 CUDA Graph 的峰值占用。

混合精度 Adam 训练时，每个参数要存 FP16 权重、FP16 梯度和 FP32 的权重副本、动量、方差，ZeRO 论文给出的是每参数 16 字节（2+2+12），还不含激活。推理只要 2 字节，这是两种模型状态的比值。比较总显存时还要分别计入训练激活和推理 KV。

### 3.2 实现：从 config 估算显存

下面的函数输入 config 字典（字段名和 Hugging Face 的 config.json 一致），输出参数量、每 token KV 和三项显存。用 Qwen3-8B 和 DeepSeek-V2 的真实 config 跑一遍，assert 和本章正文、模型卡、论文的数字一致。

```python
import math

# 原样摘自 Hugging Face config.json（2026-11 查阅），只保留估算要用的字段
QWEN3_8B = {"hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 151936, "tie_word_embeddings": False, "torch_dtype": "bfloat16"}
DEEPSEEK_V2 = {"hidden_size": 5120, "intermediate_size": 12288, "num_hidden_layers": 60,
               "num_attention_heads": 128, "num_key_value_heads": 128,
               "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
               "qk_rope_head_dim": 64, "v_head_dim": 128, "moe_intermediate_size": 1536,
               "n_routed_experts": 160, "n_shared_experts": 2, "num_experts_per_tok": 6,
               "first_k_dense_replace": 1, "vocab_size": 102400,
               "tie_word_embeddings": False, "torch_dtype": "bfloat16"}
BYTES = {"float32": 4, "bfloat16": 2, "float16": 2, "fp8": 1, "int8": 1}


def params(c):
    """返回 (总参数, 每 token 激活参数, 非嵌入参数)。忽略各层 norm 之外的小项。"""
    h, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    if "kv_lora_rank" in c:                                   # MLA（DeepSeek-V2 式）
        nh, qr, kr = c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
        dn, dr, dv = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        attn = (h * qr + qr + qr * nh * (dn + dr)             # Q 的下投影、norm、上投影
                + h * (kr + dr) + kr                          # KV 下投影（含解耦 RoPE 键）、norm
                + kr * nh * (dn + dv) + nh * dv * h)          # K、V 上投影，输出投影
    else:                                                     # MHA / GQA
        nh, nk, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        attn = h * nh * hd + 2 * h * nk * hd + nh * hd * h + 2 * hd   # Q、K、V、O、q/k norm
    dense_ffn = 3 * h * c["intermediate_size"]                # SwiGLU：gate、up、down
    if "n_routed_experts" in c:
        e = 3 * h * c["moe_intermediate_size"]
        k = c["first_k_dense_replace"]
        router = h * c["n_routed_experts"]
        ffn_total = k * dense_ffn + (L - k) * ((c["n_routed_experts"] + c["n_shared_experts"]) * e + router)
        ffn_active = k * dense_ffn + (L - k) * ((c["num_experts_per_tok"] + c["n_shared_experts"]) * e + router)
    else:
        ffn_total = ffn_active = L * dense_ffn
    body = L * (attn + 2 * h) + h                             # 每层两个 RMSNorm，加最后一个
    emb = V * h * (1 if c["tie_word_embeddings"] else 2)
    return body + ffn_total + emb, body + ffn_active + emb, body + ffn_total


def kv_bytes_per_token(c, kv_dtype=None):
    b = BYTES[kv_dtype or c["torch_dtype"]]
    L = c["num_hidden_layers"]
    if "kv_lora_rank" in c:                                   # MLA：潜向量 + 解耦 RoPE 键
        return L * (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * b
    return 2 * L * c["num_key_value_heads"] * c["head_dim"] * b   # 2 = K 和 V


def estimate(c, seq_len, batch, chunk_tokens=8192, kv_dtype=None):
    """权重、KV、激活三项，单位字节。激活按一步最多处理 chunk_tokens 个 token 的量级估算。"""
    b = BYTES[c["torch_dtype"]]
    total, _, _ = params(c)
    h = c["hidden_size"]
    ffn = max(c["intermediate_size"], c.get("moe_intermediate_size", 0) * c.get("num_experts_per_tok", 0))
    # 用 4h 近似残差和注意力的临时空间，用 2·ffn 表示 gate 和 up。实际峰值取决于内核融合与复用。
    act = chunk_tokens * (4 * h + 2 * ffn) * b
    return {"weights": total * b,
            "kv": kv_bytes_per_token(c, kv_dtype) * seq_len * batch,
            "activation": act}


GB, KiB = 1e9, 1024

# Qwen3-8B：和模型卡的 8.2B（非嵌入 6.95B）对上
tot, act_p, non_emb = params(QWEN3_8B)
assert round(tot / 1e9, 1) == 8.2 and round(non_emb / 1e9, 2) == 6.95
assert tot == act_p                                            # 稠密模型
assert kv_bytes_per_token(QWEN3_8B) == 147_456 == 144 * KiB
m = estimate(QWEN3_8B, seq_len=32_768, batch=1)
assert round(m["weights"] / GB, 1) == 16.4
assert round(m["kv"] / GB, 2) == 4.83
assert round(147_456 * 131_072 / GB, 1) == 19.3
assert round(m["activation"] / GB, 2) == 0.67                  # 8K token 一步，量级不到 1 GB

# 单卡并发：80 GB 卡，可用 90%，激活和运行时预留 4 GB（假设值）
kv_budget = 80 * GB * 0.9 - m["weights"] - 4 * GB
tokens = kv_budget / kv_bytes_per_token(QWEN3_8B)
assert round(kv_budget / GB, 1) == 51.6 and 349_000 < tokens < 351_000
assert math.floor(tokens / 16_384) == 21  # 同一预算，长度减半后多出的零头还能再容纳一条
assert math.floor(tokens / 32_768) == 10 and math.floor(tokens / 131_072) == 2

# DeepSeek-V2：和论文的 236B 总参数、21B 激活参数对上
tot, act_p, _ = params(DEEPSEEK_V2)
assert round(tot / 1e9) == 236 and round(act_p / 1e9) == 21
assert round(estimate(DEEPSEEK_V2, 1, 1)["weights"] / GB) == 471   # BF16 权重放不进单张 80 GB 卡
mla = kv_bytes_per_token(DEEPSEEK_V2)
mha = 2 * 128 * 128 * 60 * 2                                    # 论文 Table 1 的 MHA 口径，d_h = 128
assert mla == 69_120 and mha == 3_932_160
assert round(mla / mha * 100, 1) == 1.8
assert (512 + 64) / 128 == 4.5 and 4.5 / 2 == 2.25              # 每层 4.5 d_h 个元素 = 2.25 组 GQA

# 坑：MLA 模型的 config 里 num_key_value_heads = 128。假设每头都存 K（128+64 维）和 V（128 维），
# 展开存储约为压缩布局的 71 倍。按前述 MHA 的等维口径则约为 57 倍。
naive = 60 * 128 * (128 + 64 + 128) * 2
assert naive == 4_915_200 and round(naive / mla) == 71
assert round(mha / mla) == 57

# 对照 DeepSeek 67B（deepseek-llm-67b-base 的 config：95 层，64 头，8 个 KV 头，hidden 8192）
DS_67B = {"num_hidden_layers": 95, "num_key_value_heads": 8, "head_dim": 8192 // 64,
          "torch_dtype": "bfloat16"}
base = kv_bytes_per_token(DS_67B)
assert base == 389_120
assert round(1 - mla / base, 3) == 0.822                        # 两者都按 BF16：少 82.2%
assert round(1 - mla * 6 / 16 / base, 3) == 0.933               # MLA 再按平均 6 bit 存：少 93.3%
print("Qwen3-8B 每 token KV", kv_bytes_per_token(QWEN3_8B), "B；DeepSeek-V2", mla, "B")
```

计算结果与参数配置的对照如下。

- 从 config 数出来的 Qwen3-8B 参数是 8.19B，非嵌入 6.95B，和模型卡一致。DeepSeek-V2 数出来总参数 236B、每 token 激活 21B，和论文一致。与公开的近似参数总量吻合，不能据此排除小项误差。
- DeepSeek-V2 的 config 里 `num_key_value_heads` 是 128。若把 K 和 V 都按 128 维展开，缓存占用约为压缩存储的 57 倍。若 K 还包含每头 64 维旋转位置分量，则约为 71 倍。
DeepSeek 67B 的 BF16 缓存为 389,120 B/token，DeepSeek-V2 为 69,120 B/token，按相同精度比较减少 82.2%。若仅将后者的 KV 改为平均 6 bit，按有效载荷计算减少 93.3%，与论文报告的降幅相符。该换算没有计入量化元数据，论文未公开这一比较的全部计算细节。

### 3.3 单卡 KV 缓存容量与并发会话数

Hugging Face 上 `Qwen/Qwen3-8B` 的 config.json 和模型卡：

| 字段 | 值 |
|---|---|
| 参数量 | 8.2B（非嵌入 6.95B） |
| `num_hidden_layers` | 36 |
| `num_attention_heads` / `num_key_value_heads` | 32 / 8（GQA） |
| `head_dim` | 128 |
| `hidden_size` / `intermediate_size` | 4096 / 12288 |
| `torch_dtype` | bfloat16 |
| 模型卡的原生上下文 | 32,768，使用 YaRN 可扩展至 131,072 |
| `max_position_embeddings` | 配置值为 40,960。模型卡以 8,192 个提示位置和 32,768 个输出位置为典型预算，二者共享长度上限 |

按十进制 GB 计算显存，32K 表示 32,768 个 token。

```text
① 权重：8.2e9 × 2 B ≈ 16.4 GB

② 每 token KV：2 × 36 × 8 × 128 × 2 B = 147,456 B = 144 KiB
   一条 32K 请求：147,456 × 32,768 ≈ 4.83 GB
   一条 128K 请求：147,456 × 131,072 ≈ 19.3 GB

③ 一张 80 GB 卡，假设引擎可用 90%（72 GB），激活和运行时预留 4 GB（假设值）：
   留给 KV：72 − 16.4 − 4 ≈ 51.6 GB
   可放 token 数：51.6e9 / 147,456 ≈ 35 万
   → 约 10 条满 32K 的会话，或 2 条满 128K 的会话

④ 满载时 Decode 一步要读：16.4 GB 权重 + 10 × 4.83 GB KV ≈ 64.7 GB
   H100 SXM 标称带宽 3.35 TB/s → 一步至少 19.3 ms
   10 条会话合计 ≤ 518 token/s，每条 ≤ 52 token/s
```

按同一套带宽模型，短上下文、batch = 1 时，读取一次权重至少需要 4.9 ms。把上下文拉长到 32K，单条会话的时间下界升至 6.3 ms。再增加到 10 条 32K 会话，每步约 19.3 ms。每条会话在这一步各产生一个 token，单条速率上界约为 52 token/s，整批约为 518 token/s。

**会话长度不同时怎样分配？** 假设引擎每 16 个 token 分配一块，两条会话分别占用 15 和 17 个位置。按平均长度估算需要两块，逐条向上取整则需要三块。若计划再为每条会话生成 2 个 token，实际要预留四块。

```python
from math import ceil

def reserved_slots(lengths, extra, block=16):
    return sum(ceil((length + extra) / block) * block for length in lengths)

assert reserved_slots([15, 17], 0) == 48
assert reserved_slots([15, 17], 2) == 64
assert reserved_slots([16, 16], 0) == 32
```

平均长度适合估算长期资源需求。单次是否接纳新请求还需考虑各条会话的尾块、后续输出预算和可共享的物理块。第 5 节介绍块表如何管理这些空间。

固定参数量和推理预算，只改变 KV 的存储方式。下面代码把每一种的每 token KV、单卡会话数、单步时间下界和算术强度都算出来。“MLA 式”一行是假设：给 Qwen3-8B 的形状套上 DeepSeek-V2 的比例（d_c = 4d_h，d_R = d_h/2），不是真实模型。

```python
GB = 1e9
# Qwen3-8B 的形状（config.json）；硬件取 H100 SXM 标称值，见《连续批处理与 Prefill / Decode 分离》第 4 节
N, L, n_h, d_h = 8.2e9, 36, 32, 128
BW, PEAK = 3.35e12, 990e12            # 显存带宽 B/s，BF16 稠密算力 FLOP/s
W = 2 * N                             # BF16 权重字节
T = 32_768                            # 每条会话的上下文
budget = 80 * GB * 0.9 - W - 4 * GB   # 留给 KV 的字节（和第 3 节同样的假设）

variants = {                          # 名称: 每 token KV 字节
    "MHA (n_kv=32)":         2 * L * 32 * d_h * 2,
    "GQA (n_kv=8, 实际)":    2 * L * 8 * d_h * 2,
    "GQA + FP8 KV":          2 * L * 8 * d_h * 1,
    "MQA (n_kv=1)":          2 * L * 1 * d_h * 2,
    "MLA 式 (d_c=4d_h, d_R=d_h/2)": L * (4 * d_h + d_h // 2) * 2,
}
rows = {}
for name, s in variants.items():
    b = int(budget // (s * T))                         # 单卡能放几条满 32K 的会话
    step = (W + b * T * s) / BW                        # 满载时 Decode 一步的带宽下界（秒）
    flops = b * (2 * N + 4 * L * n_h * d_h * T)        # 这一步的计算量
    rows[name] = (s, b, step * 1e3, b / step, flops / (W + b * T * s))
    print(f"{name:32s} {s:>8,} B/token  {b:>3} 条  {step * 1e3:5.1f} ms/步  "
          f"≤{b / step:5.0f} token/s  强度 {rows[name][4]:4.1f} FLOP/B")

assert [r[1] for r in rows.values()] == [2, 10, 21, 85, 37]
s, b, ms, tps, I = rows["GQA (n_kv=8, 实际)"]
assert s == 147_456 and round(ms, 1) == 19.3 and 510 < tps < 520 and 5 < I < 6

# 算术强度的两个极限
# (1) 只看注意力：每读 1 个 KV 元素（2 字节）做 n_h/n_kv 次乘加 → 强度 = n_h/n_kv，与 batch 无关
for n_kv in (32, 8, 1):
    attn_flops = 4 * L * n_h * d_h * T                 # 一条序列一步的 QKᵀ 和 AV
    kv_read = 2 * L * n_kv * d_h * 2 * T
    assert attn_flops / kv_read == n_h / n_kv
# (2) 硬件的算力/带宽比约 295，Decode 离它差两个数量级
assert 290 < PEAK / BW < 300 and I < PEAK / BW / 50

# 不用缓存时，第 32K 步要把整段重算一遍
no_cache = 2 * N * T + 4 * L * n_h * d_h * T * T
with_cache = 2 * N + 4 * L * n_h * d_h * T
assert 1.1 < no_cache / PEAK < 1.2                     # 按满算力也要 1 秒多出一个 token
assert 30_000 < no_cache / with_cache < 33_000         # 每步计算量差约 T 倍
assert round((W + T * 147_456) / BW * 1e3, 1) == 6.3   # 有缓存、batch=1：约 6.3 ms

# KV 什么时候超过权重
assert int(W / 147_456) == 111_219                     # 单条请求约 11 万 token 时 KV = 权重
assert 10 * T * 147_456 > 2.9 * W                      # 10 条 32K 会话的 KV 是权重的近 3 倍

# DeepSeek-V2 在 8 张 80 GB 卡上做 8 路张量并行（每卡可用 72 GB，预留 4 GB）
P_V2, mla = 235.7e9, 69_120
def kv_tokens_per_card(weight_bytes_per_param):
    per_card = 72 * GB - P_V2 * weight_bytes_per_param / 8 - 4 * GB
    return per_card / mla
bf16, fp8 = kv_tokens_per_card(2), kv_tokens_per_card(1)
assert 125_000 < bf16 < 135_000 and 550_000 < fp8 < 560_000
# MLA 只有一份潜向量，没法按头切到 8 张卡上：纯 TP 时每张卡存全部序列的同一份 KV，
# 整机能放的不同 token 数就等于单卡的数。注意力改成数据并行后，每张卡只存自己那批序列
assert int(8 * fp8 / 32_768) == 136 and int(fp8 / 32_768) == 17
```

运行输出（节选）：

| 结构 | 每 token KV | 32K 会话数 | 满载每步下界 | 整卡 token/s 上界 | 算术强度 |
|---|---|---|---|---|---|
| MHA（n_kv=32） | 576 KiB | 2 | 16.4 ms | 122 | 1.3 |
| GQA（n_kv=8，实际结构） | 144 KiB | 10 | 19.3 ms | 518 | 5.5 |
| GQA + FP8 KV | 72 KiB | 21 | 20.0 ms | 1,048 | 11.2 |
| MQA（n_kv=1） | 18 KiB | 85 | 20.2 ms | 4,204 | 44.8 |
| MLA 式（假设） | 40.5 KiB | 37 | 19.9 ms | 1,859 | 19.8 |

比较不同缓存布局时，需要同时看单个请求的延迟和整批的吞吐。

- 按各行可容纳的最大批量比较，GQA 与 FP8 KV 两行的单步耗时分别为 19.3 ms 和 20.0 ms。FP8 允许每步处理 21 条会话，整卡吞吐上界因此提高，但这组比较不能说明单个用户的等待时间缩短。
- 算术强度全部远低于硬件的 295。即使 MQA 塞了 85 条会话，Decode 仍受带宽限制。
- 这些都是下界和上界，不是实测。它们没算注意力 kernel 的效率、调度开销和 Prefill 的插队。

DeepSeek-V2 的 BF16 权重约为 471 GB。假设 8 卡均分权重，每卡预算为 68 GB，KV 始终按 BF16 存储。每卡约剩 9 GB，可放约 13 万个 token。若只把权重改为 FP8，每卡可放约 55 万个 token。这一对照固定了 KV 精度，与论文中平均 6 bit 的部署条件不同。

常规张量并行按头切分，但 MLA 的潜向量由各头共享。若每卡保留相同的潜向量，8 张卡都存有这 55 万个位置，整机可容纳的位置数仍为 55 万。改用注意力数据并行后，各副本只需缓存本地请求，实际容量还取决于请求分配是否均衡。

## 4 MQA / GQA / MLA 对 KV 的影响

固定层数、上下文长度和数据精度后，每步 Decode 读取历史 K、V 的字节数与 `n_kv × d_h` 成正比。MHA 为每个查询头各存一份 K、V。若四个查询头共享一份，缓存和理想读取量都降到原来的四分之一。实际带宽收益还取决于注意力算子能否复用读进来的数据。

### 4.1 四种结构

| 结构 | 每 token 每层缓存的元素数 | 怎么做 | 代价 |
|---|---|---|---|
| MHA | 2 × n_h × d_h | 每个 Q 头独立 K、V | KV 最大 |
| MQA（Shazeer 2019） | 2 × d_h | 所有 Q 头共享一组 K、V | 论文报告质量有轻微下降 |
| GQA（Ainslie 等 2023） | 2 × n_kv × d_h | Q 头分成 n_kv 组，组内共享 K、V | 介于两者之间；n_kv=1 即 MQA，n_kv=n_h 即 MHA |
| MLA（DeepSeek-V2） | d_c + d_h^R | 缓存一个低秩潜向量 c^KV，用时再上投影成多头 K、V；另缓存一个解耦的 RoPE 键 | 结构更复杂，kernel 和量化都要专门适配 |

表里 d_c 是 KV 压缩维度，d_h^R 是解耦 RoPE 键的维度（第 4.3 节）。

### 4.2 GQA 和 MQA：KV 头怎么复制

GQA 的 Q 头数比 KV 头数多。计算时第 j 个 KV 头服务第 j·r 到 (j+1)·r − 1 个 Q 头，r = n_h / n_kv。缓存里只存 n_kv 份，复制发生在计算时。Hugging Face transformers 的 `repeat_kv` 就是这样写的：把 (batch, n_kv, T, d_h) 扩成 (batch, n_h, T, d_h)。

复制只是参考实现的写法。高效的 kernel 不真的复制，而是把同组的 r 个 Q 头一起和同一份 K、V 算，读一遍 KV 服务 r 个头。这就是第 2.3 节里注意力强度等于 n_h / n_kv 的来源。

下面的代码写出两种实现，assert 它们形状正确、结果等价，并且 MQA 是 n_kv = 1 的特例。最后一段是 GQA 论文从 MHA 检查点改成 GQA 的起点：把同组的 K、V 投影矩阵做均值池化。论文给的完整配方是池化之后再用原预训练约 5% 的计算量继续训练（uptraining）。

```python
import numpy as np


def repeat_kv(x, n_rep):
    """(batch, n_kv, T, d_h) → (batch, n_kv·n_rep, T, d_h)。第 j 个 KV 头复制给 Q 头 j·n_rep … (j+1)·n_rep−1。"""
    b, n_kv, T, d_h = x.shape
    if n_rep == 1:
        return x
    return np.broadcast_to(x[:, :, None], (b, n_kv, n_rep, T, d_h)).reshape(b, n_kv * n_rep, T, d_h)


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attn_repeat(q, k, v):
    """先把 KV 复制成 n_h 份再做普通多头注意力。q: (b, n_h, 1, d_h)。"""
    n_rep = q.shape[1] // k.shape[1]
    k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    assert k.shape[1] == q.shape[1]
    return softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1])) @ v


def attn_grouped(q, k, v):
    """不复制：把 Q 头按组重排成 (b, n_kv, n_rep, 1, d_h)，组内共用同一份 K、V。"""
    b, n_h, t, d_h = q.shape
    n_kv = k.shape[1]
    qg = q.reshape(b, n_kv, n_h // n_kv, t, d_h)
    s = np.einsum("bgrtd,bgsd->bgrts", qg, k) / np.sqrt(d_h)
    return np.einsum("bgrts,bgsd->bgrtd", softmax(s), v).reshape(b, n_h, t, d_h)


rng = np.random.default_rng(0)
b, n_h, T, d_h = 2, 8, 12, 16
q = rng.normal(size=(b, n_h, 1, d_h))                 # Decode：每条序列 1 个新 token
for n_kv, name in [(8, "MHA"), (2, "GQA"), (1, "MQA")]:
    k = rng.normal(size=(b, n_kv, T, d_h))
    v = rng.normal(size=(b, n_kv, T, d_h))
    rep = repeat_kv(k, n_h // n_kv)
    assert rep.shape == (b, n_h, T, d_h)
    for h in range(n_h):                               # Q 头 h 用的是第 h // n_rep 个 KV 头
        assert np.array_equal(rep[:, h], k[:, h // (n_h // n_kv)])
    out1, out2 = attn_repeat(q, k, v), attn_grouped(q, k, v)
    assert out1.shape == out2.shape == (b, n_h, 1, d_h)
    assert np.allclose(out1, out2)                     # 两种写法等价
    print(f"{name}: 缓存 {k.size + v.size} 个元素，是 MHA 的 {n_kv / n_h:.3f}")

# MQA 是 n_kv=1 的 GQA；GQA 每个组内等价于一个 MQA
k1 = rng.normal(size=(b, 1, T, d_h))
v1 = rng.normal(size=(b, 1, T, d_h))
assert np.allclose(attn_grouped(q, k1, v1), attn_repeat(q, k1, v1))

# GQA 论文的继续训练起点：把同组 K 投影矩阵做均值池化
d, n_kv = 64, 2
Wk = rng.normal(size=(d, n_h, d_h))                    # MHA 检查点的 K 投影，按头切开
Wk_gqa = Wk.reshape(d, n_kv, n_h // n_kv, d_h).mean(2)
assert Wk_gqa.shape == (d, n_kv, d_h)
assert np.allclose(Wk_gqa[:, 0], Wk[:, :n_h // n_kv].mean(1))

# 每 token 每层缓存元素数：复制发生在计算时，缓存里只存 n_kv 份
per_tok = {n: 2 * n * d_h for n in (8, 2, 1)}
assert per_tok[8] == 4 * per_tok[2] == 8 * per_tok[1]
```

### 4.3 MLA：缓存潜向量，用吸收避免展开

MLA 的做法（DeepSeek-V2 论文 2.1 节）：

```text
c_t   = W_DKV h_t              c_t 是 d_c 维的潜向量，只缓存它
k_t,i = W_UK,i c_t              第 i 个头的 K，用时再算
v_t,i = W_UV,i c_t              第 i 个头的 V
```

设历史长度为 T。若每次解码都先把 T 个 c_j 展开成多头 K、V，上投影就要对整段历史重做。可以利用矩阵乘法的结合律，把 K 的投影移到当前查询上，把 V 的投影移到加权求和之后。这样两次投影处理的向量数都不再随 T 增长。

```text
打分：q_i · (W_UK,i c_j) = (W_UK,iᵀ q_i) · c_j       先把 q 投到 d_c 维，再和缓存的 c_j 点积
输出：Σ_j a_j (W_UV,i c_j) = W_UV,i (Σ_j a_j c_j)     先在 d_c 维加权求和，W_UV 再并进输出投影
```

**RoPE 为什么破坏吸收**：如果对 k 加 RoPE，k_j = R(j) W_UK c_j。R(j) 是随键位置 j 变化的旋转矩阵，夹在 q 和 W_UK 之间。矩阵乘不满足交换律，没法把 R(j) 挪走，就不存在一个对所有 j 都适用的吸收矩阵。论文说，这样一来推理时就要为所有前缀 token 重算 K。

**解耦 RoPE**：另用 d_h^R 维的多头查询 q^R 和一个所有头共享的键 k^R 承载 RoPE，拼在不带位置的部分后面：q = [q^C; q^R]，k = [k^C; k^R]。k^R 也要缓存，所以每 token 每层缓存 d_c + d_h^R 个元素。

下面的代码在浮点容差内比较吸收前后的打分与输出，并演示将同一吸收矩阵用于不同位置的旋转键时产生的误差。

```python
import numpy as np

rng = np.random.default_rng(0)
d, n_h, d_h, d_c, T = 64, 4, 16, 24, 10      # 隐藏维、头数、头维、潜向量维 d_c、历史长度
W_DKV = rng.normal(size=(d_c, d))            # 下投影：c_t = W_DKV h_t，缓存的就是 c_t
W_UK = rng.normal(size=(n_h, d_h, d_c))      # 每个头的 K 上投影
W_UV = rng.normal(size=(n_h, d_h, d_c))      # 每个头的 V 上投影
H = rng.normal(size=(T, d))                  # 历史 token 的隐藏状态
q = rng.normal(size=(n_h, d_h))              # 当前 token 每个头的 query
C = H @ W_DKV.T                              # (T, d_c)：每 token 只存 d_c 个数

# 朴素做法：把潜向量展开成多头 K、V 再做注意力
K = np.einsum("hkc,tc->htk", W_UK, C)        # (n_h, T, d_h)
V = np.einsum("hkc,tc->htk", W_UV, C)
s_naive = np.einsum("hk,htk->ht", q, K)
a = np.exp(s_naive - s_naive.max(1, keepdims=True))
a /= a.sum(1, keepdims=True)
o_naive = np.einsum("ht,htk->hk", a, V)

# 吸收：q·(W_UK c) = (W_UKᵀ q)·c，先把 q 投到潜空间，直接和缓存的 c 点积
q_lat = np.einsum("hkc,hk->hc", W_UK, q)     # (n_h, d_c)
s_abs = q_lat @ C.T                          # (n_h, T)，不用展开 K
assert np.allclose(s_naive, s_abs)
# 输出同理：Σ a_j W_UV c_j = W_UV (Σ a_j c_j)，W_UV 可以再并进输出投影 W_O
o_abs = np.einsum("hkc,hc->hk", W_UV, a @ C)
assert np.allclose(o_naive, o_abs)

# RoPE 放在 K 上会破坏吸收：k_j = R(j) W_UK c_j，R(j) 随键的位置 j 变化，
# q·R(j) W_UK c_j 不能写成“同一个矩阵作用在 q 上”再和所有 c_j 点积
def rot(j):
    ang = j * 0.3 * (np.arange(d_h // 2) + 1)
    R = np.zeros((d_h, d_h))
    for i, t in enumerate(ang):
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
    return R

K_rope = np.stack([np.einsum("kl,hlc,c->hk", rot(j), W_UK, C[j]) for j in range(T)], 1)
s_rope = np.einsum("hk,htk->ht", q, K_rope)
assert not np.allclose(s_rope, s_abs)        # 用位置无关的吸收矩阵算不出带 RoPE 的分数
# DeepSeek-V2 的解耦：RoPE 只放在额外的 d_R 维共享键 k_R 上，这一小段单独缓存
d_R = 8
W_KR = rng.normal(size=(d_R, d))
k_R = H @ W_KR.T                             # (T, d_R)，所有头共享
assert C.shape[1] + k_R.shape[1] == d_c + d_R    # 每 token 每层缓存 d_c + d_R 个元素
assert d_c + d_R < 2 * n_h * d_h                 # 远少于 MHA 的 2·n_h·d_h
```

### 4.4 用 DeepSeek-V2 的 config 算一遍

`deepseek-ai/DeepSeek-V2-Chat` 的 config：60 层，128 个头，`kv_lora_rank`（即 d_c）= 512，`qk_rope_head_dim`（即 d_h^R）= 64，`qk_nope_head_dim` = 128，`v_head_dim` = 128。

```text
MLA 每 token：60 × (512 + 64) × 2 B = 69,120 B ≈ 67.5 KiB
按论文 Table 1 的 MHA 口径（2 × n_h × d_h × l，d_h = 128）：
            2 × 128 × 128 × 60 × 2 B = 3,932,160 B ≈ 3.75 MiB
比值：576 / 32,768 ≈ 1.8%
```

论文的说法是 d_c = 4d_h、d_h^R = d_h/2，每层缓存 4.5 d_h 个元素，相当于只有 2.25 组的 GQA。论文还报告，DeepSeek-V2 相对 DeepSeek 67B 把 KV Cache 减少了 93.3%，生成吞吐最大提高到 5.76 倍。这里的部署用了 FP8 权重，KV 平均量化到 6 bit（论文 3.2.3 节），第 3.2 节按这个条件估算的 KV 降幅与论文报告相符。

上述 1.8% 比较同层数、同头数下的元素数，93.3% 比较两个不同模型及其存储精度。二者的分母不同。

## 5 PagedAttention

论文细节和实验见论文精读 [PagedAttention / vLLM](../../../papers/11-pagedattention-vllm.md)。这里讲机制本身，并写一个可运行的块表模拟。

### 5.1 解决哪种浪费

早期系统给每个请求按最大长度预分配一段连续 KV 空间。vLLM 论文把浪费分成三类：

- 预留：为将来的 token 预留、暂时没用的空间；
- 内部碎片：按最大长度分配，最终没生成那么长；
- 外部碎片：分配器在不同大小的连续块之间留下的空隙。

PagedAttention 论文图 2 在 Orca 三种分配策略中发现，分给 KV 缓存的空间中只有 20.4% 到 38.2% 实际存放了 token 状态。这个比例的分母不含模型权重。并行采样和束搜索若为每条序列单独分配连续空间，共用的提示还会重复占用容量。

### 5.2 块表、引用计数、写时复制

借鉴操作系统的虚拟内存分页：

1. 把 KV 空间切成固定大小的物理块，每块可存 B 个 token 的 K、V。本例取 B = 16，具体值由引擎配置和后端决定。
2. 每个请求有一张块表，记录“第 i 个逻辑块在哪个物理块”。物理块不需要连续。
3. 写满一块后再申请下一块。每条独立序列只在尾块浪费 0 到 B−1 个槽位。若长度对 B 取余均匀，平均浪费 (B−1)/2 个槽位。
4. attention kernel 按块表间接寻址去读 KV。数学上和连续存储完全等价，只是读的方式变了。
5. 多个序列可以让块表指向同一个物理块。每个物理块有引用计数。要往引用计数大于 1 的块里写时，先分配新块、拷贝内容、更新自己的块表、把原块引用计数减 1，再写（写时复制）。引用计数为 1 时直接写。
6. 序列结束时，它的每个块引用计数减 1，归零的块回到空闲池。

![一张 80 GB 卡的显存怎么分、KV 怎么按块存：上部是第 3.3 节 Qwen3-8B 的显存条，引擎可用 90% 即 72 GB，权重 16.4 GB、预留 4 GB，其余 51.6 GB 约 35 万 token 给 KV，正好放 10 条满 32K 的会话、每条 4.83 GB，满载时 Decode 一步读约 64.7 GB、至少 19.3 ms；中部比较五种注意力结构的每 token KV，从 MHA 的 576 KiB 到 MQA 的 18 KiB，同一张卡能放的会话数从 2 条到 85 条；下部是 PagedAttention 的块表，请求 A、B 的逻辑块 0 都指向存共享前缀的物理块 5（引用计数 2，写时复制），逻辑块 1 分别指向不连续的块 8 和块 9，每块 16 个 token](assets/kv-memory-layout.svg)

### 5.3 实现：块表的最小模拟

下面的 `BlockManager` 实现了按块分配、释放、前缀共享（`fork`）和写时复制。测试流程：

1. 序列 a 写 10 个 token，块大小 4，占 3 块，尾块只用了 2 格；
2. fork 出序列 b，assert 物理块数仍是 3（不共享要 6 块），引用计数都是 2；
3. a、b 各写一个不同的 token。a 先写，尾块被共享，触发写时复制；b 后写，尾块此时只剩 b 引用，直接写。assert 两条序列前两块仍共享、尾块分开、各自读回的内容互不影响；
4. 按块表读回 K 做注意力，assert 和连续存储的结果相同；
5. 释放序列，assert 只回收独占的块，最后全部归还；
6. 10 个随机长度的请求，assert 浪费恰好等于各自尾块的空槽，且每条不到一块。

```python
import numpy as np


class BlockManager:
    """PagedAttention 的块表最小模拟。一个物理块存 B 个 token 的 K（V 同理，这里省略）。"""

    def __init__(self, num_blocks, B, d):
        self.B = B
        self.pool = np.zeros((num_blocks, B, d))   # 物理块池：(块数, B, 每 token 的向量)
        self.ref = np.zeros(num_blocks, int)       # 引用计数
        self.free = list(range(num_blocks))[::-1]  # 空闲块栈
        self.table = {}                            # 序列 → 物理块号列表（块表）
        self.length = {}                           # 序列 → 已写 token 数

    def _alloc(self):
        if not self.free:
            raise MemoryError("没有空闲块：真实引擎这时会抢占某个请求")
        blk = self.free.pop()
        self.ref[blk] = 1
        return blk

    def _release(self, blk):
        self.ref[blk] -= 1
        if self.ref[blk] == 0:
            self.free.append(blk)

    def append(self, seq, kv):
        """写入一个 token。尾块写满才申请新块；尾块被共享时先复制（写时复制）。"""
        tab = self.table.setdefault(seq, [])
        n = self.length.get(seq, 0)
        slot = n % self.B
        if slot == 0:                              # 尾块已满（或还没有块）
            tab.append(self._alloc())
        elif self.ref[tab[-1]] > 1:                # 尾块和别的序列共享，不能原地写
            new = self._alloc()
            self.pool[new] = self.pool[tab[-1]]
            self._release(tab[-1])
            tab[-1] = new
        self.pool[tab[-1], slot] = kv
        self.length[seq] = n + 1

    def fork(self, src, dst):
        """dst 共享 src 的全部块（并行采样、共享前缀）。只加引用计数，不拷数据。"""
        self.table[dst] = list(self.table[src])
        self.length[dst] = self.length[src]
        for blk in self.table[dst]:
            self.ref[blk] += 1

    def free_seq(self, seq):
        for blk in self.table.pop(seq):
            self._release(blk)
        del self.length[seq]

    def gather(self, seq):
        """按块表把一条序列的 K 拼回逻辑顺序。真实 kernel 不拼，而是按块表逐块读。"""
        return self.pool[self.table[seq]].reshape(-1, self.pool.shape[-1])[: self.length[seq]]

    def used(self):
        return len(self.pool) - len(self.free)

    def check(self):
        """不变量：每个块的引用计数 = 块表里引用它的次数；空闲块引用计数为 0。"""
        cnt = np.zeros_like(self.ref)
        for tab in self.table.values():
            for blk in tab:
                cnt[blk] += 1
        assert (cnt == self.ref).all() and all(self.ref[b] == 0 for b in self.free)


rng = np.random.default_rng(0)
B, d = 4, 8
m = BlockManager(num_blocks=16, B=B, d=d)
prompt = rng.normal(size=(10, d))                  # 10 个 token 的 prompt → 3 块，尾块用了 2 格
for x in prompt:
    m.append("a", x)
assert m.table["a"] == [0, 1, 2] and m.used() == 3

# 1) 前缀共享：并行采样出第二条序列，不拷贝任何块
m.fork("a", "b")
assert m.used() == 3                               # 不共享要 6 块，共享后仍是 3 块
assert list(m.ref[:3]) == [2, 2, 2]
m.check()

# 2) 写时复制：两条序列各写一个不同的新 token
ta, tb = rng.normal(size=d), rng.normal(size=d)
m.append("a", ta)                                  # 尾块共享 → a 复制出新块再写
m.append("b", tb)                                  # 此时尾块只剩 b 引用 → 原地写
assert m.table["a"][:2] == m.table["b"][:2]        # 前两个满块仍共享
assert m.table["a"][2] != m.table["b"][2]          # 尾块分开了
assert m.used() == 4 and list(m.ref[:2]) == [2, 2]
m.check()
ka, kb = m.gather("a"), m.gather("b")
assert np.allclose(ka[:10], prompt) and np.allclose(kb[:10], prompt)   # 共享部分没被改坏
assert np.allclose(ka[10], ta) and np.allclose(kb[10], tb)             # 两条序列互不影响

# 3) 按块表做注意力，和连续存储的结果相同（分页只改存放方式，不改数学）
q = rng.normal(size=d)
contig = np.vstack([prompt, ta])
s = contig @ q
want = np.exp(s - s.max()) / np.exp(s - s.max()).sum() @ contig          # 用 K 兼当 V
s2 = ka @ q
got = np.exp(s2 - s2.max()) / np.exp(s2 - s2.max()).sum() @ ka
assert np.allclose(want, got)

# 4) 释放：a 结束后只回收它独占的块，共享块引用计数减 1
m.free_seq("a")
assert m.used() == 3 and list(m.ref[:2]) == [1, 1]
m.free_seq("b")
assert m.used() == 0
m.check()

# 5) 浪费只在尾块：10 个请求各写 1..40 个 token
m = BlockManager(num_blocks=200, B=16, d=1)
lens = rng.integers(1, 41, size=10)
for i, n in enumerate(lens):
    for _ in range(n):
        m.append(i, np.zeros(1))
waste = m.used() * 16 - lens.sum()
assert waste == sum((-n) % 16 for n in lens) and waste < 16 * len(lens)
print("尾块浪费的槽位：", waste, "/", m.used() * 16)
```

真实引擎和这个模拟的区别：kernel 不会像 `gather` 那样把块拼成连续张量，而是在 kernel 里按块表逐块读。vLLM 还把写时复制产生的块拷贝批量合并成一次 kernel 调用（论文第 5 节）。

### 5.4 收益与代价

**收益。** 在论文比较的负载和相近延迟水平下，vLLM 吞吐约为 FasterTransformer、Orca 等系统的 2 到 4 倍。以不共享时所需的 KV 块数为分母，束搜索在 Alpaca 上节省 37.6% 到 55.2%，在 ShareGPT 上节省 44.3% 到 66.3%。相同测试中的并行采样节省较少，详见[论文的关键实验](../../../papers/11-pagedattention-vllm.md#3-关键实验结论)。

**代价**：

- kernel 要支持按块表读，访存不再完全连续，新的 attention 实现都要适配分页布局。论文测得注意力 kernel 延迟比 FasterTransformer 高 20% 到 26%，但端到端仍大幅领先。
- 块大小是取舍：块小，尾部浪费少，但块表长、kernel 不能充分并行读写；块大，读得更高效，但尾部浪费多、前缀共享粒度粗。论文实验里，ShareGPT 上 16 到 128 表现都好，Alpaca 这类短序列上只有 16 和 32 好，块再大就明显变差；本章算例取 16。

**常见误解**：PagedAttention 不减少每个 token 的 KV 大小。它省的是预留和碎片造成的浪费。要让每个 token 的 KV 变小，得靠 GQA/MLA（结构）或 KV 量化（第 [量化](../quantization/README.md)）。

**显存不够时**：引擎会抢占请求，释放它的块。论文给了换出到 CPU 和重算两种恢复方式。[vLLM V1 的优化指南](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md)将重算列为默认抢占模式。这里的抢占针对运行中的请求，工具等待期间的前缀缓存淘汰另见 [等工具时缓存会不会丢](../agent-serving/README.md#53-等工具时缓存会不会丢)。

## 6 缓存分配与并行切分的误差来源

建议先从引擎日志取得 KV 容量和请求长度，再用第 3.2 节的函数复算。

**1. GB 和 GiB 混用**

- 现象：估算说能放 10 条会话，引擎只给出 9 条多；或者几个人算出的数差 7% 左右。
- 原因：1 GiB = 1.074 GB，差 7.4%；到 TiB 和 TB 差 10%。本章的“144 KiB/token”是 147,456 B，写成 144 KB 就少算了 2.4%。显卡厂商的标称容量、`nvidia-smi` 的 MiB、引擎日志的 GiB 口径都可能不同。
- 排查：全程用字节算，最后再换单位。更好的办法是用 token 数对账：vLLM 启动时会打一行 `KV cache size: N tokens, Maximum concurrency for X tokens per request: Y x`，直接和你算出的“可放 token 数”比，不涉及单位。

**2. KV 公式漏项：忘了按层乘、忘了乘 2、用错 head_dim**

- 现象：估算结果差一个整数倍，例如差 L 倍（36 倍）、2 倍或 n_h/n_kv 倍（4 倍）。
- 原因：KV 是每层各存一份的（第 2.5 节代码里 `caches[l]`）；K 和 V 各一份；GQA 要用 `num_key_value_heads` 而不是 `num_attention_heads`。还有一个隐蔽的：head_dim 不一定等于 hidden_size / n_h。Qwen3-0.6B 的 config 里 hidden_size 是 1024、头数 16、`head_dim` 是 128，用 1024/16 = 64 推会少算一半。
- 排查：config 里有 `head_dim` 就直接用。用第 3.2 节的方法先从 config 数出参数量，和模型卡对上，再算 KV，能发现字段读错。

**3. MLA 模型和张量并行下的 KV 估算**

- 现象：DeepSeek-V2/V3 的 KV 估得比实际大几十倍；或者多卡部署后每卡的 KV 没有按卡数下降。
- 原因：DeepSeek-V2 的 config 里 `num_key_value_heads` 是 128，若按 128 个头分别存储 192 维 K 和 128 维 V，容量约为压缩布局的 71 倍（第 3.2 节代码）。张量并行按头切 KV：vLLM 的 `QKVParallelLinear` 在 TP 数大于等于 KV 头数时，每张卡只放 1 个 KV 头，多出来的卡复制这个头。例如 n_kv = 8，TP 从 8 增至 16 时，每个 KV 头由两张卡分别保存，每卡仍保存 1 个头。MLA 只有一份潜向量，纯 TP 时每张卡都存全量（SGLang 文档）。
- 排查：按头切分且 KV 头数与 TP 可以整除时，每卡 GQA 缓存约为 `每 token KV × max(1, n_kv / TP) / n_kv × token 数`。MLA 在各卡复制潜向量时按全量估算。看引擎日志里的每卡 token 数。MLA 模型考虑注意力部分用数据并行。

**4. `gpu_memory_utilization` 和留给激活、通信的余量**

- 现象：引擎启动正常，跑一段时间后 OOM；同一张卡上跑了两个进程，后启动的那个起不来；RL 训练里推理引擎和训练进程同卡，同步权重时 OOM。
- 原因：引擎根据启动时可用显存和预热结果规划 KV 空间。随后启动的进程、权重同步或 KV 传输缓冲仍可能占用此前的余量。`gpu_memory_utilization` 的语义与默认值取决于引擎版本和后端，不能从前面的 90% 假设推断实际值。
- 排查：启动日志里的 KV token 数和你的估算对账；`nvidia-smi` 看其他进程占用；同卡有其他用户时显式调低这个值。版本之间默认值和策略变过，以你用的版本的文档为准。

**5. 长上下文时 KV 超过权重**

- 现象：把 `max_model_len` 调大后引擎起不来；或者能起，但日志里的最大并发掉到个位数；长对话越往后，每个 token 越慢。
- 原因：Qwen3-8B 一条请求到约 11.1 万 token 时，KV 就等于全部权重（16.4 GB）。10 条 32K 会话的 KV 是权重的近 3 倍。第 3.3 节算过，满载时 Decode 每步读 KV 的字节是读权重的 3 倍。
- 排查：先算 b × T × 每 token KV，和权重比。按真实的上下文长度分布设 `max_model_len`，不要直接填模型支持的最大值。长上下文场景优先考虑 GQA/MLA 模型、KV 量化，Agent 场景还可以裁剪工具结果。

**6. 块大小选择**

- 现象：短请求为主的负载上吞吐明显变差；前缀缓存命中率比预期低。
- 原因：块大，尾块浪费多（若长度对 B 取余均匀，每条平均浪费 (B−1)/2 个槽），并发少；前缀共享和前缀缓存都按整块算，块越大共享粒度越粗。块太小则 kernel 读写不能充分并行，块表也更长。论文实验：ShareGPT 上 16 到 128 表现都好，Alpaca 上只有 16 和 32 好，因为很多序列比块还短。
- 排查：看请求长度分布，算尾块浪费占比。没有特别理由就用默认值。块大小还受 attention 后端支持的取值限制。

**7. 前缀共享时的写时复制**

- 现象：自己实现块管理或修改引擎时，并行采样的几条输出在 prompt 之后互相串内容，或者一条序列的结果随另一条变化。
- 原因：往引用计数大于 1 的块里原地写，改坏了别的序列的 KV。另一个边界是尾块：共享的 prompt 尾块没写满，第一个新 token 就落在共享块里，必须先复制。vLLM 的前缀缓存只缓存写满的块，避开了这个问题，见 [前缀缓存：按块哈希](../agent-serving/README.md#3-前缀缓存按块哈希)。
- 排查：加第 5.3 节那样的不变量检查（引用计数 = 块表里引用它的次数）；拿“共享”和“不共享”两次运行逐 token 对比输出。

**8. 显存不足时的抢占**

- 现象：P99 延迟突然变差，吞吐抖动，但没有 OOM。
- 原因：KV 块不够时引擎抢占请求，释放它的块，之后重算。重算要把 prompt 和已生成的部分重新 Prefill 一次。
- 排查：vLLM 文档建议用 Prometheus 指标看抢占次数，或打开 `disable_log_stats=False` 看日志。缓解办法按文档：不设或调高 `gpu_memory_utilization`，调低 `max_num_seqs` 或 `max_num_batched_tokens`，或者加大张量并行、流水线并行。

**9. 量化 KV 的精度影响**

- 现象：开 FP8 KV 后短任务正常，长上下文的检索类任务（如大海捞针）或长链推理变差。
- 先区分量化误差与模型本身的长上下文能力。缩放因子与校准分布不匹配时，部分通道可能饱和或舍入为零。各层敏感性需在目标模型上验证，详见 [KV Cache 量化](../quantization/README.md#7-kv-cache-量化)。
- 排查：用 `--kv-cache-dtype auto` 和 `fp8` 在长上下文评测上做 A/B；用校准数据估计缩放因子。

**10. 手写解码时位置和 mask 出错**

- 现象：前几个 token 正常，之后输出越来越乱；同一条 prompt 单独跑和放进 batch 跑结果不同。
- 原因：新 token 的位置没取“已缓存长度”，RoPE 转错了角度；batch 里左填充时每条序列的真实位置不同，却用了统一的位置；填充位置没被 mask 掉。
- 排查：照第 2.5 节的做法，拿整段带因果 mask 的前向做对照，逐步比较 logits。

## 7 注意力结构与显存优化

### 7.1 四种注意力结构

每 token KV 按 BF16 算，“代表模型”一列的结构都核对过对应的 config。

| 结构 | 每 token KV（全部层） | 质量影响（论文报告） | 代表模型 | 什么时候选 |
|---|---|---|---|---|
| MHA | 2·L·n_h·d_h·s；OPT-13B 为 800 KiB（819,200 B） | 基线 | OPT-13B（40 头，无单独的 KV 头数） | 可作为容量对照，迁移到 GQA 后需复测质量 |
| MQA | 2·L·d_h·s | MQA 论文称质量轻微下降；GQA 论文称 MQA 质量下降、训练也可能不稳 | Falcon-7B（config 里 `multi_query: true`） | 极端看重 Decode 速度和并发，能接受质量风险 |
| GQA | 2·L·n_kv·d_h·s；Qwen3-8B 为 144 KiB | GQA 论文称质量接近 MHA，速度接近 MQA | Qwen3-8B（8 个 KV 头） | 后端支持分组读取，且需要兼顾缓存容量与质量时 |
| MLA | L·(d_c + d_h^R)·s；DeepSeek-V2 为 67.5 KiB | DeepSeek-V2 论文称强于 MHA（论文自己的对比） | DeepSeek-V2、DeepSeek-V3（`kv_lora_rank` 都是 512） | 长上下文、大并发；要求引擎有 MLA kernel，TP 部署要处理 KV 复制 |

GQA 论文在转换已有检查点的实验中发现，均值池化后的 GQA 比 MQA 保留了更多原有能力。迁移时仍应在目标任务上分别比较转换前、转换后和继续训练后的质量。

### 7.2 几种显存优化手段

| 手段 | 省什么 | 不省什么 | 适用场景 | 代价 | 在哪讲 |
|---|---|---|---|---|---|
| 分页（PagedAttention） | 预留、内部碎片、外部碎片 | 每 token KV 大小 | 所有在线服务，输出长度事先未知 | kernel 要适配分页，注意力 kernel 慢 20% 到 26%（论文） | 本章第 5 节 |
| 结构改动（GQA、MLA） | 每 token KV 的元素数 | 碎片 | 选模型时；改造已有模型通常需要继续训练 | 质量风险、实现复杂度 | 本章第 4 节 |
| KV 量化（FP8、INT4、2 bit） | 每元素字节数 | 元素数、碎片 | 长上下文、高并发，且有对应 kernel | 精度风险，长上下文要单独回归 | [量化](../quantization/README.md) |
| 前缀共享与前缀缓存 | 相同前缀的重复存储和重复 Prefill | 不同前缀的 KV | 并行采样、束搜索、固定系统提示和工具定义、多轮 Agent | 只按整块命中，前缀一变就失效；和运行中的请求争块池 | 本章第 5 节、[面向 Agent 的推理](../agent-serving/README.md) |
| 卸载（换出到 CPU） | GPU 上暂时不用的 KV | 总的 KV 量 | 被抢占的请求；长时间空闲的会话（如 Agent 在等工具结果） | 经 PCIe 拷贝，远慢于显存；vLLM V1 默认用重算而不用换出 | 本章第 5.4 节、[会话粘滞与 KV 复用](../agent-serving/README.md#5-会话粘滞与-kv-复用) |

这几种手段可以叠加：GQA 模型 + FP8 KV + 分页 + 前缀缓存，是现在常见的组合。第 3.3 节的表里，GQA 加 FP8 KV 一行就是前两项叠加的效果。

### 7.3 把推理里的问题对到章节

| 想解决的问题 | 手段 | 在哪讲 |
|---|---|---|
| 每 token KV 太大 | GQA、MLA | 本章第 4 节 |
| 每个元素字节太多 | KV 量化（FP8、INT4、2bit） | [量化](../quantization/README.md) |
| 分配浪费、无法共享 | PagedAttention | 本章第 5 节 |
| 多轮重复 Prefill | 前缀缓存、会话粘滞 | [面向 Agent 的推理](../agent-serving/README.md) |
| 并发上不去、Prefill 干扰 Decode | 连续批处理、分块 Prefill、PD 分离 | [批处理与 PD 分离](../batching-pd/README.md) |
| Decode 每步只出一个 token | 投机解码 | [投机解码](../speculative-decoding/README.md) |

## 资料

- 论文精读：[PagedAttention / vLLM](../../../papers/11-pagedattention-vllm.md)
- Kwon 等，[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)，arXiv 2309.06180，2023-09
- Shazeer，[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)，arXiv 1911.02150，2019-11（2.4 节增量解码的访存分析）
- Ainslie 等，[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)，arXiv 2305.13245，2023-05
- DeepSeek-AI，[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)，arXiv 2405.04434，2024-05（2.1 节 MLA、Table 1、3.2.3 节推理部署）
- Rajbhandari 等，[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)，arXiv 1910.02054，2019-10
- Qwen 团队，[Qwen3-8B 模型卡](https://huggingface.co/Qwen/Qwen3-8B)与[配置文件](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)，2026-12-14 核对层数、头数和头维度。
- Qwen 团队，[Qwen3-0.6B config.json](https://huggingface.co/Qwen/Qwen3-0.6B)，Hugging Face，2026-11 查阅
- DeepSeek-AI，[DeepSeek-V2-Chat config.json](https://huggingface.co/deepseek-ai/DeepSeek-V2-Chat)，Hugging Face，2026-11 查阅
- DeepSeek-AI，[deepseek-llm-67b-base config.json](https://huggingface.co/deepseek-ai/deepseek-llm-67b-base)、[DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3)，Hugging Face，2026-11 查阅
- [Falcon-7B config.json](https://huggingface.co/tiiuae/falcon-7b)、[OPT-13B config.json](https://huggingface.co/facebook/opt-13b)，Hugging Face，2026-11 查阅
- vLLM 文档，[Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html)（KV 大小的确定方式、抢占）和 [Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)，2026-11 查阅
- vLLM 源码，[`vllm/v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py)（启动日志的 KV 容量）和 [`vllm/model_executor/layers/linear.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py)（`QKVParallelLinear` 的 KV 头复制），main 分支，2026-11 查阅
- Hugging Face transformers 源码，[`modeling_llama.py` 的 `repeat_kv`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)，main 分支，2026-11 查阅
- SGLang 文档，[DP、DPA 与 SMG 指南](https://docs.sglang.io/advanced_features/dp_dpa_smg_guide.html)（MLA 在张量并行下的 KV 复制），2026-11 查阅
- NVIDIA，[H100 Tensor Core GPU 产品页](https://www.nvidia.com/en-us/data-center/h100/)，2026-11 查阅
