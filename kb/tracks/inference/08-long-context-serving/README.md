# 长上下文推理

> 层级：垂类 · inference · 预计 170 分钟 · 题目：[questions.md](questions.md)
> 前置：[01 KV Cache 与显存估算](../01-kv-cache-memory/README.md)（每 token KV、Decode 的带宽账）、[02 批处理与 PD 分离](../02-batching-pd/README.md)（Chunked Prefill、算术强度）、[05 面向 Agent 的推理](../05-agent-serving/README.md)（前缀缓存、等工具时的 KV）

## 1 这一章解决什么问题

前面几章的账大多按 4K 到 32K 的上下文算。Agent 跑几十步、读几个大文件之后，上下文到 128K 甚至更长是常态。长度变长后，同一套推理系统会出现几个短上下文时看不到的问题：

- **Prefill 不再是“线性层的活”。** 注意力的计算量随长度平方增长，到某个长度会超过线性层。只按 2N·s 估 TTFT，128K 时会低估三倍多。
- **Decode 的单步时间被 KV 读取主导。** 每步都要把整段历史 K、V 读一遍，单条 128K 会话的 KV 已经超过 8B 模型的全部权重。并发每加一条，每步就多读十几 GB。
- **显存放不下，就要在“改结构”“丢信息”“搬地方”“多张卡”之间选。** 滑动窗口和交替局部层是改模型结构；H2O、SnapKV 这类淘汰和 KV 量化是在推理时丢信息；卸载到 CPU/SSD 是搬地方；上下文并行是多用几张卡。四类做法的代价完全不同。
- **放得下不等于用得好。** 模型对长上下文中间位置的信息利用差（Lost in the Middle），这是质量问题，不是引擎 bug，但两者的现象很像。

本章只讲长度变长后多出来的问题。每 token KV、GQA/MLA、PagedAttention 见 [01](../01-kv-cache-memory/README.md)；连续批处理、Chunked Prefill 的调度、PD 分离见 [02](../02-batching-pd/README.md)；KV 量化的通用方法见 [04](../04-quantization/README.md#7-kv-cache-量化)；前缀缓存和等工具时的 KV 见 [05](../05-agent-serving/README.md)；roofline、FlashAttention 的 IO 复杂度和 α-β 通信模型见 [core/15](../../../core/15-gpu-performance/README.md)。RoPE 外推、PI/YaRN、训练侧的上下文并行和变长 packing 属于训练，见 [training/09 长上下文训练](../../training/09-long-context-training/README.md)。

学完你应该能：

- 推导 Prefill 里注意力超过线性层的交叉长度，估算 TTFT 随长度怎么涨，说清 Chunked Prefill 在长输入下解决什么、不解决什么；
- 写出长上下文 Decode 一步的读字节，说出单步时间和并发会话数的关系；
- 推导滑动窗口、attention sink、交替全局/局部层各自的 KV 显存和计算量，说出 StreamingLLM 为什么要留开头的 token；
- 算出混合线性注意力模型的 KV 和固定状态，说出 DSA 稀疏注意力省什么、不省什么；
- 说出 H2O、SnapKV、KV 量化各丢的是什么信息，以及在 Agent 多轮里会坏在哪里；
- 推导 Prefill 上下文并行把通信藏在计算后面的条件，判断什么时候值得；
- 推导 KV 换入和重算的盈亏点；
- 说出 Lost in the Middle 的现象和测法，把它和引擎问题区分开。

**本章符号**（沿用 [01](../01-kv-cache-memory/README.md) 的 L、n_h、n_kv、d_h、N、b）：

| 符号 | 含义 |
|---|---|
| s | Prefill 的输入长度 |
| T | Decode 时的上下文长度 |
| E | 每 token KV 字节，E = 2·L·n_kv·d_h·字节数；Qwen3-8B 为 147,456 B（144 KiB） |
| A | 注意力系数 A = L·n_h·d_h；一个查询对一个键做打分和加权共 4A FLOPs（全部层） |
| W | 滑动窗口大小 |
| F、BW | 算力（FLOP/s）和显存带宽；H100 SXM 取 BF16 稠密约 990 TFLOPS、3.35 TB/s |
| c | 分块大小（Chunked Prefill 的块，或上下文并行里每张卡的块） |

本章的数字都用 Qwen3-8B（`num_hidden_layers` 36、`num_attention_heads` 32、`num_key_value_heads` 8、`head_dim` 128、8.2B 参数，见 [01 第 3.3 节](../01-kv-cache-memory/README.md#33-数值例子一张卡能放几条会话)）和一张 H100 SXM。所有时间都是按 100% 利用率算的下界，标“推导”。

## 2 长 Prefill：注意力的平方项什么时候占上风

### 2.1 推导交叉点长度

整段因果 Prefill，输入 s 个 token：

```text
线性层：每个 token 约 2N FLOPs                     F_lin(s)  = 2N·s
注意力：第 t 个查询看 t 个键，每对 4A FLOPs        F_attn(s) = 4A·Σ_{t=1..s} t = 2A·s(s+1) ≈ 2A·s²
```

令两者相等：2A·s² = 2N·s，得交叉点

```text
s* = N / A = N / (L·n_h·d_h)
```

代入 Qwen3-8B：A = 36 × 32 × 128 = 147,456，s* = 8.2e9 / 147,456 ≈ 5.56 万（推导）。

三处细节决定这个数偏向哪边：

- **N 该用哪个参数量。** Prefill 时嵌入层是查表，不做矩阵乘；输出投影只需要对最后一个位置算。严格说线性层应该用非嵌入参数，Qwen3-8B 的模型卡给出 6.95B，交叉点约 4.7 万。经典的稠密模型近似 N ≈ 12·L·d²、n_h·d_h = d 时，s* ≈ 12d；Qwen3-8B 是 11.5d。
- **kernel 有没有跳过被 mask 的块。** FlashAttention-2 论文第 3.1 节说，因果 mask 下全部列号大于行号的块（长序列时约一半）可以整块跳过，比不带 mask 快 1.7 到 1.8 倍。如果实现按完整的 s² 算，注意力是 4A·s²，交叉点减半到约 2.8 万。
- **注意力的利用率通常低于矩阵乘。** 同样的 FLOPs，注意力 kernel 跑得更慢，实测的交叉点会比 FLOPs 交叉点更早。

所以对 8B 量级的模型，可以记“几万 token 以后注意力开始占大头”。注意 A 和 N 都随模型变大而变大，大模型的 d 更大，交叉点更靠后。

### 2.2 TTFT 随长度怎么涨

TTFT 的下界 = (F_lin + F_attn) / F。短输入时它和 s 成正比，过了交叉点后接近平方增长。长度从 32K 翻到 128K（4 倍），TTFT 涨约 8.4 倍（下面代码算出）。只按 2N·s 估，128K 时会把 7.3 s 估成 2.2 s。

这个时间是整段做完的下界。连续批处理里一条 128K 的请求如果整段插进一步，这一步里所有正在 Decode 的会话都要等它，见第 10 节第 1 条。

### 2.3 Chunked Prefill 在长输入下的作用

Chunked Prefill 的做法和调度见 [02 第 6 节](../02-batching-pd/README.md#6-chunked-prefill)。长输入下它多了三件事：

1. **限制激活显存。** 一次做完 128K，单层 MLP 的中间张量就是 131,072 × 12,288 × 2 B ≈ 3.2 GB；切成 2,048 的块只有约 50 MB。Mistral 7B 论文第 2 节也提到，长 prompt 可以按窗口大小切块预填，以限制显存。
2. **后面的块更慢。** 第 k 块的每个查询都要看前面 k·c 个键。块大小固定为 2,048 时，第 1 块约 35 ms，第 64 块约 193 ms（推导）。按固定 token 预算调度，长 Prefill 越往后，同一步里 Decode 的停顿越长。预算如果要控制单步时间，就得按前缀长度缩小块，或者按 FLOPs 而不是 token 数定预算。
3. **重读前缀的 KV。** 第 k 块要从显存读前面 k·c 个 token 的 KV。128K 切 64 块，合计多读约 609 GB，按 3.35 TB/s 约 182 ms，不到整段时间的 3%。原因是一块的注意力强度是 4A·c / E = c·n_h/n_kv，块大于 74 个 token 就受算力限制，重读被计算盖住（推导）。

Chunked Prefill 不减少长请求自己的总计算量，TTFT 只会略长。它换来的是显存可控和不阻塞其他请求。要缩短单条长请求的 TTFT，靠的是前缀缓存（第 7 节）和上下文并行（第 6 节）。

```python
# 长 Prefill：注意力的 s² 项什么时候超过线性层；TTFT 随长度怎么涨；分块后多读多少 KV
# Qwen3-8B（config.json）：36 层、32 个查询头、8 个 KV 头、head_dim 128；H100 SXM 标称值
N, L, n_h, n_kv, d_h = 8.2e9, 36, 32, 8, 128
PEAK, BW = 990e12, 3.35e12
E_kv = 2 * L * n_kv * d_h * 2                    # 每 token KV 字节（BF16）
A = L * n_h * d_h                                # 注意力系数：每对 (查询, 键) 一次打分+一次加权 = 4A FLOPs
assert E_kv == 147_456 and A == 147_456          # 两个数恰好相等：n_h·2B = 2·n_kv·2B 在 n_h/n_kv = 4 时成立

def prefill_flops(s):
    """整段因果 Prefill：线性层 2N·s；注意力 4A·Σ_{t=1..s} t = 2A·s(s+1)。"""
    return 2 * N * s, 2 * A * s * (s + 1)

# 1) 交叉点：2A·s² = 2N·s → s* = N / A
s_star = N / A
lin, att = prefill_flops(int(s_star))
assert 55_000 < s_star < 56_000 and abs(att / lin - 1) < 1e-3
# kernel 不跳过被 mask 掉的块时，注意力按 4A·s² 算，交叉点减半
assert abs(N / (2 * A) - s_star / 2) < 1e-6
# 用非嵌入参数 6.95B（模型卡）算线性层时交叉点约 4.7 万：量级都是“约 12 倍隐藏维度”
assert 47_000 < 6.95e9 / A < 47_200 and 11 < 6.95e9 / A / 4096 < 14

# 2) TTFT 下界（100% 利用率）
ttft = {}
for s in (8_192, 32_768, 131_072):
    lin, att = prefill_flops(s)
    ttft[s] = (lin / PEAK, att / PEAK, att / (lin + att))
    print(f"s={s:>7,}: 线性 {lin/PEAK:6.3f} s + 注意力 {att/PEAK:6.3f} s，注意力占 {ttft[s][2]:.0%}")
assert round(sum(ttft[32_768][:2]), 2) == 0.86
assert round(sum(ttft[131_072][:2]), 1) == 7.3
# 长度 ×4，TTFT 涨得比 ×4 多：32K→128K 涨约 8.4 倍
r = sum(ttft[131_072][:2]) / sum(ttft[32_768][:2])
assert 8.4 < r < 8.5

# 3) 分块 Prefill：块大小 c，第 k 块要读前 (k-1)·c 个 token 的 KV
def reread_bytes(s, c):
    n = s // c
    return sum(k * c for k in range(n)) * E_kv
s, c = 131_072, 2_048
extra = reread_bytes(s, c)
print(f"128K 切 {s // c} 块：多读 KV {extra / 1e9:.0f} GB，按带宽 {extra / BW * 1e3:.0f} ms")
assert 600e9 < extra < 620e9
assert extra / BW < 0.03 * sum(ttft[s][:2])       # 不到总时间的 3%
# 一块的注意力强度 = 4A·c·(前缀长) / (前缀长·E_kv) = 4c·A/E_kv = c·n_h/n_kv，c > 74 就受算力限制
assert 4 * A / E_kv == n_h / n_kv == 4 and PEAK / BW / 4 < 74

# 4) 激活：MLP 中间张量 s × intermediate_size，整段 128K 一次做时单层就要几 GB
d_ff = 12_288
assert round(s * d_ff * 2 / 1e9, 1) == 3.2 and round(c * d_ff * 2 / 1e6) == 50
# 5) 固定 token 预算时，后面的块一步更慢：块里每个查询都要看整个前缀
def chunk_step(k, c):
    """第 k 块（从 0 数）：线性层 2N·c，对前缀的注意力 4A·c·(k·c)，块内因果 2A·c(c+1)。"""
    return (2 * N * c + 4 * A * c * k * c + 2 * A * c * (c + 1)) / PEAK
first, last = chunk_step(0, c), chunk_step(s // c - 1, c)
print(f"每块 {c} token：第 1 块 {first*1e3:.0f} ms，第 {s//c} 块 {last*1e3:.0f} ms")
assert 34 < first * 1e3 < 36 and 190 < last * 1e3 < 193
# 要让每步计算量不变，块要随前缀变短：c_k ≈ 预算 FLOPs / (2N + 4A·前缀)
print("ok")
```

运行输出：

```text
s=  8,192: 线性  0.136 s + 注意力  0.020 s，注意力占 13%
s= 32,768: 线性  0.543 s + 注意力  0.320 s，注意力占 37%
s=131,072: 线性  2.171 s + 注意力  5.118 s，注意力占 70%
128K 切 64 块：多读 KV 609 GB，按带宽 182 ms
每块 2048 token：第 1 块 35 ms，第 64 块 193 ms
ok
```

和正文对上：交叉点约 5.56 万（非嵌入参数约 4.7 万）；32K 的 TTFT 下界 0.86 s，注意力占 37%；128K 为 7.29 s，注意力占 70%；32K 到 128K 涨 8.4 倍；128K 切 64 块多读 609 GB、约 182 ms；第 1 块 35 ms，最后一块 193 ms。

## 3 长 Decode：KV 读取随上下文线性增长

### 3.1 一步读多少

Decode 一步的读字节和算术强度在 [01 第 2.3 节](../01-kv-cache-memory/README.md#23-每步读写多少字节为什么-decode-受带宽限制)推过。只看长上下文时的形态：

```text
一步的带宽下界  t_step(b, T) = (2N + b·T·E) / BW
```

两项分开看：

- **权重项 2N / BW** 不随 T 和 b 变。Qwen3-8B 约 4.9 ms。
- **KV 项 b·T·E / BW** 随上下文线性增长，也随并发线性增长。T = 128K 时每条会话每步多 5.77 ms。

单条请求到约 11.1 万 token 时 KV 就等于全部权重（[01 第 6 节第 5 条](../01-kv-cache-memory/README.md#6-工程细节与常见坑)）。128K、batch = 1 时一步至少 10.7 ms，比短上下文慢一倍多，其中 KV 占 54%。

长上下文下注意力的 FLOPs 也不小：128K 时一个 token 的注意力 FLOPs 是线性层的 4.7 倍。但每读 1 字节 KV 只做 n_h/n_kv = 4 次运算，远低于 H100 的约 295 FLOP/B，所以单步时间仍由读 KV 决定，不由算力决定。

### 3.2 单步时间和并发会话数

KV 显存把并发会话数钉死。单卡留给 KV 约 51.6 GB（01 第 3.3 节的假设）时：

| 每条上下文 | 一条的 KV | 单卡会话数 | batch=1 一步 | 满载一步 | 整卡 token/s 上界 |
|---|---|---|---|---|---|
| 8K | 1.21 GB | 42 | 5.3 ms | 20.0 ms | 2,096 |
| 32K | 4.83 GB | 10 | 6.3 ms | 19.3 ms | 518 |
| 128K | 19.33 GB | 2 | 10.7 ms | 16.4 ms | 122 |

满载时每步读的字节接近整卡容量，所以单步时间差不多。能放的会话数和 T 成反比，整卡吞吐也就和 T 成反比：8K 到 128K，长度 16 倍，吞吐少了 17 倍。单条会话的 TPOT 则随并发线性变慢，每多一条 128K 会话每步多 5.77 ms。

1M token 的单条请求，KV 约 147 GB，一张 80 GB 卡连一条都放不下。这时只有改结构（第 4 节）、丢信息（第 5 节）、多卡切 KV（第 6.3 节的 DCP）或卸载（第 7 节）。

```python
# 长 Decode：KV 读取随上下文线性涨；KV 显存的量级
GB = 1e9
PEAK, BW = 990e12, 3.35e12                       # H100 SXM BF16 稠密、显存带宽
# 1) Qwen3-8B 全注意力：KV 随上下文线性涨，单步时间被 KV 读取主导
N, L, n_h, n_kv, d_h = 8.2e9, 36, 32, 8, 128
W_bytes = 2 * N
E = 2 * L * n_kv * d_h * 2                       # 147,456 B/token
budget = 80 * GB * 0.9 - W_bytes - 4 * GB        # 和 inference/01 第 3.3 节同样的假设：约 51.6 GB
step = lambda b, T: (W_bytes + b * T * E) / BW   # Decode 一步的带宽下界
for T in (8_192, 32_768, 131_072):
    b = int(budget // (T * E))
    print(f"T={T:>7,}: 一条 KV {T*E/GB:5.2f} GB，单卡 {b:>2} 条，b=1 一步 {step(1,T)*1e3:5.1f} ms，"
          f"满载一步 {step(b,T)*1e3:5.1f} ms，整卡 ≤{b/step(b,T):5.0f} token/s")
assert round(131_072 * E / GB, 1) == 19.3 and int(budget // (131_072 * E)) == 2
assert round(step(1, 131_072) * 1e3, 1) == 10.7          # 比 batch=1 短上下文的 4.9 ms 慢一倍多
# 满载时每步读的字节接近整卡容量，单步时间几乎不随 T 变，整卡吞吐 ∝ 1/T
assert int(budget // (8_192 * E)) == 42 and 42 / step(42, 8_192) > 15 * (2 / step(2, 131_072))

# 单条请求的 KV 何时等于权重；128K 时 batch=1 的单步里 KV 占多少
assert int(W_bytes / E) == 111_219
assert 0.53 < 131_072 * E / (W_bytes + 131_072 * E) < 0.55
# 128K 时 Decode 一个 token 的注意力 FLOPs 已是线性层的 4.7 倍，但每读 1 字节 KV 只做 n_h/n_kv = 4 次运算，仍受带宽限制
A = L * n_h * d_h
assert 4.7 < 4 * A * 131_072 / (2 * N) < 4.8 and 4 * A / E == 4 < PEAK / BW
# 每多一条会话，每步多读 T·E 字节：128K 时每条约 5.8 ms，TPOT 随并发线性变慢
slope = 131_072 * E / BW
assert 5.7e-3 < slope < 5.8e-3
# 1M token 的单条请求，KV 约 147 GB，一张 80 GB 卡放不下
assert round(10**6 * E / GB) == 147
print(f"128K 每多一条会话每步多 {slope*1e3:.2f} ms；1M token 的 KV {10**6*E/GB:.0f} GB")
print("ok")
```

运行输出：

```text
T=  8,192: 一条 KV  1.21 GB，单卡 42 条，b=1 一步   5.3 ms，满载一步  20.0 ms，整卡 ≤ 2096 token/s
T= 32,768: 一条 KV  4.83 GB，单卡 10 条，b=1 一步   6.3 ms，满载一步  19.3 ms，整卡 ≤  518 token/s
T=131,072: 一条 KV 19.33 GB，单卡  2 条，b=1 一步  10.7 ms，满载一步  16.4 ms，整卡 ≤  122 token/s
128K 每多一条会话每步多 5.77 ms；1M token 的 KV 147 GB
ok
```

## 4 稀疏与局部注意力：改结构，让 KV 不随长度涨

这一节的方法都要求模型按这种结构训练过，或至少在这种结构下验证过。拿一个全注意力训练的模型直接套滑动窗口，效果没有保证；StreamingLLM 是例外，它就是为了让全注意力模型在窗口下不崩。

![全注意力、滑动窗口、attention sink + 窗口、H2O/SnapKV 各自保留哪些历史 token 的 KV](assets/kv-ranges.svg)

### 4.1 滑动窗口：KV 封顶，感受野随层数增长

**定义。** 第 k 层位置 i 的隐藏状态只看上一层位置 [i − W, i] 的隐藏状态（Mistral 7B 论文第 2 节）。窗口外的 token 不是没用了：第 1 层的 i 看到了 i − W，第 2 层的 i 看到了第 1 层的 i − W，后者又看过 i − 2W。逐层归纳，第 k 层最远能间接拿到距离 k × W 的信息。Mistral 7B 用 W = 4096、32 层，论文称最后一层的理论注意力跨度约 131K（32 × 4096 = 131,072）。

“理论跨度”要打折扣。信息每过一层只能前进 W，远处的信息要经过多层逐级转述，每一层都和窗口内的其他内容抢注意力。所以感受野是上限，不是有效距离。要精确回忆远处一句原话的任务（例如大海捞针），纯滑动窗口模型通常靠不住。

**KV 显存。** 每层只需要最近 W 个 token 的 K、V。Mistral 7B 用滚动缓冲（rolling buffer）：缓存固定 W 个槽，位置 i 写到槽 i mod W，超过 W 后覆盖旧值。论文报告 32K 时缓存省 8 倍（32,768 / 4,096 = 8）。按 config（32 层、8 个 KV 头、head_dim 128）算，每 token 128 KiB，每条序列封顶 512 MiB，与长度无关（推导）。

vLLM 没有用滚动缓冲。它的混合 KV 缓存管理器文档说，滚动缓冲和前缀缓存不兼容；实际做法是给每个 token 分配块，滑出窗口的块释放回 LRU 队列。

**计算量。** Decode 一步每层注意力 4·n_h·d_h·min(T, W)，封顶。Prefill 总量 4A·Σ min(t, W) ≈ 4A·W·s，s ≫ W 后随 s 线性增长。Mistral 的形状下，128K 输入的注意力比全注意力省约 16 倍（推导）。论文报告：16K 序列、W = 4096 时，改过的 FlashAttention 和 xFormers 比朴素注意力快 2 倍。

注意 config 会变。`mistralai/Mistral-7B-v0.1` 的 config 里 `sliding_window` 是 4096，`Mistral-7B-Instruct-v0.2` 的 config 里是 `null`（不用窗口，`max_position_embeddings` 32768）。引擎按 config 决定用哪种注意力，估算前先看 config。

### 4.2 attention sink：为什么要保留开头的 token

拿全注意力训练的模型做窗口注意力（只缓存最近的 KV），文本一旦超过缓存大小、开头的 token 被挤出去，困惑度立刻崩。StreamingLLM 论文表 1：Llama-2-13B 在 PG19 第一本书上，0 + 1024（纯窗口）困惑度 5158.07，4 + 1020（加回开头 4 个 token）是 5.40。

**原因。** 论文发现，自回归模型会给开头几个 token 分配大量注意力，不管它们和当前任务有没有关系，论文称之为 attention sink。解释是 softmax 要求注意力权重和为 1：当前查询和所有键都不怎么匹配时，多余的权重总得落在某处。开头的 token 对之后所有位置都可见，训练中最容易被学成“垃圾桶”。论文还做了对照：把开头 4 个 token 换成换行符，困惑度同样恢复（5.60），说明起作用的是位置，不是语义。

删掉 sink 后，原本落在 sink 上的权重被重新归一化到窗口内的 token 上，每个 token 的权重都被放大，注意力输出的分布偏离训练时见过的样子。下面代码构造了一个例子：4 个 sink 吃掉 61% 的注意力，删掉后每个保留 token 的权重被放大到 2.58 倍。

**StreamingLLM 的做法。** 缓存 = 开头 4 个 token（sink）+ 最近的窗口（论文默认 4 个 sink）。两个实现细节：

- **位置按缓存内编号。** 论文第 3.2 节的例子：缓存里是原文位置 [0, 1, 2, 3, 6, 7, 8]，解码下一个 token 时用位置 [0, 1, …, 7]，不用原文的 [0, 1, 2, 3, 6, 7, 8, 9]。这样相对距离永远不超过缓存大小，不会超出训练时见过的范围。
- **RoPE 下缓存旋转前的 K。** 缓存里位置会变，所以存未旋转的 K，每步按当前的缓存内位置重新旋转。这和普通 KV Cache 存旋转后的 K（[01 第 2.1 节](../01-kv-cache-memory/README.md#21-从注意力出发为什么缓存-kv不缓存-q)）不同，引擎要专门支持。

**它不是什么。** 论文的局限一节明确说，StreamingLLM 不扩展模型的上下文窗口，也不增强长期记忆，不适合需要长期记忆的任务。被挤出缓存的内容就是丢了。它解决的是“无限长的流式输入不崩”，例如长时间运行的对话，不是“记住 100 万 token”。论文报告：和带重算的滑动窗口相比最多快 22.2 倍；在 Llama-2、MPT、Falcon、Pythia 上稳定处理到 400 万 token。论文还建议预训练时在所有样本前加一个可学习的 sink token，这样推理时只需要留这一个。

**KV 显存。** 封顶在 sink + 窗口。4 + 1020 的配置，不论输入多长都只存 1,024 个 token。

### 4.3 交替的全局层和局部层

纯滑动窗口丢了精确的远距离检索，纯全注意力 KV 太大。折中是让一部分层用全注意力，其余层用滑动窗口。Gemma 3 技术报告：每 5 个局部层配 1 个全局层，第一层是局部层；局部层窗口 1024；全局层的 RoPE 基频从 10K 调到 1M，局部层保持 10K。报告的消融说，32K 上下文时“只有全局层”的配置 KV 占显存的额外开销约 60%，用 1:3 和 1024 的窗口可以降到 15% 以下。

**KV 显存（推导）。** 设 L_g 个全局层、L_l 个局部层：

```text
KV(T) = E_layer · (L_g·T + L_l·min(T, W))
KV(T) / KV_full(T) = L_g/L + (L_l/L)·min(T, W)/T  →  L_g/L   （T → ∞）
```

长度足够长时，KV 由全局层决定，比例趋向全局层占比。把 Qwen3-8B 的形状套上 5:1、W = 1024（假设，不是真实模型）：36 层里 6 个全局层，128K 时 KV 是全注意力的 17.3%，单卡能放的 128K 会话从 2 条变成 15 条。Decode 一步的注意力计算和 KV 读取省同样的倍数。

代价有两个。一是模型要按这种结构训练。二是全局层仍然是全长度的，128K 以上它们的 KV 照样线性涨，长度再翻几倍，问题又回来了，只是晚来几倍。

```python
# 稀疏与局部注意力的 KV 和计算量
GB, KiB = 1e9, 1024
L, n_h, n_kv, d_h = 36, 32, 8, 128               # Qwen3-8B 的形状
E = 2 * L * n_kv * d_h * 2
A = L * n_h * d_h

# 1) 滑动窗口：Mistral 7B（config：32 层、8 个 KV 头、head_dim 128、sliding_window 4096）
Lm, W = 32, 4_096
Em = 2 * Lm * 8 * 128 * 2
assert Em == 128 * KiB
assert Lm * W == 131_072                         # 理论感受野 k×W（论文：约 131K）
kv_swa = lambda T: min(T, W) * Em                # 滚动缓冲：位置 i 写到 i mod W
assert (32_768 * Em) / kv_swa(32_768) == 8       # 32K 时缓存省 8 倍（论文数字）
assert kv_swa(10**6) == W * Em == 512 * KiB**2   # 不论多长，每条序列封顶 512 MiB

# Prefill 的注意力：第 t 个查询看 min(t, W) 个键，总量 4A_m·Σ min(t, W)，s ≫ W 后随 s 线性增长
A_m = Lm * 32 * 128
def prefill_attn(s, W=None):
    return 4 * A_m * sum(min(t, W) if W else t for t in range(1, s + 1))
s_long = 131_072
assert prefill_attn(s_long, W) == 4 * A_m * (W * (W + 1) // 2 + (s_long - W) * W)
assert 16 < prefill_attn(s_long) / prefill_attn(s_long, W) < 17   # 128K 时窗口注意力约省 16 倍

# 2) attention sink：StreamingLLM 默认留 4 个开头 token + 最近窗口
sink = 4
kv_stream = lambda T, w: min(T, sink + w) * Em
assert kv_stream(4 * 10**6, 1_020) == 1_024 * Em  # 4+1020 的配置：缓存固定 1,024 个 token

# 3) 交替的全局/局部层：给 Qwen3-8B 的形状套 5:1、局部窗口 1024（Gemma 3 的配置，假设套用）
E_layer = E // L
n_glob, n_loc, w = 6, 30, 1_024
kv_mix = lambda T: E_layer * (n_glob * T + n_loc * min(T, w))
for T in (32_768, 131_072):
    print(f"5:1 交替 T={T:,}: KV {kv_mix(T)/GB:5.2f} GB，是全注意力的 {kv_mix(T)/(T*E):.1%}")
ratio = kv_mix(131_072) / (131_072 * E)
assert 0.17 < ratio < 0.175 and abs(ratio - (1 / 6 + (5 / 6) * w / 131_072)) < 1e-12
# 单卡（留给 KV 51.6 GB，inference/01 第 3.3 节的假设）能放的 128K 会话：全注意力 2 条，5:1 交替 15 条
budget = 51.6 * GB
assert int(budget // (131_072 * E)) == 2 and int(budget // kv_mix(131_072)) == 15
# T → ∞ 时比例趋向全局层占比 1/6：长上下文的 KV 由全局层决定
assert kv_mix(10**7) / (10**7 * E) - 1 / 6 < 1e-3

# 4) Decode 一步的注意力计算：全注意力 ∝ T，窗口 ∝ min(T, W)
attn_full = lambda T: 4 * A * T
attn_mix = lambda T: 4 * (A // L) * (n_glob * T + n_loc * min(T, w))
assert attn_full(131_072) / attn_mix(131_072) == 131_072 * E / kv_mix(131_072)  # 计算和 KV 省同样的倍数
print("ok")
```

运行输出：

```text
5:1 交替 T=32,768: KV  0.93 GB，是全注意力的 19.3%
5:1 交替 T=131,072: KV  3.35 GB，是全注意力的 17.3%
ok
```

下面用单层单头的最小实现验证两件事：滚动缓冲和带窗口 mask 的整段注意力逐元素一致；删掉 sink 后剩余权重被放大。

```python
# 单层单头的最小实现：滑动窗口的滚动缓冲和 attention sink
import numpy as np

rng = np.random.default_rng(0)
d, T, W = 32, 200, 16

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

K = rng.standard_normal((T, d))                  # 每个位置的键，形状 (T, d)
V = rng.standard_normal((T, d))                  # 值，形状 (T, d)
Q = rng.standard_normal((T, d))                  # 每个位置的查询

# 1) 参照：带滑动窗口 mask 的整段注意力，位置 t 只看 [t-W+1, t]
def window_ref(t):
    lo = max(0, t - W + 1)
    a = softmax(K[lo:t + 1] @ Q[t] / np.sqrt(d))
    return a @ V[lo:t + 1]

# 2) 滚动缓冲：大小固定为 W，位置 i 写到槽 i mod W（Mistral 7B 论文第 2 节）
buf_k, buf_v = np.zeros((W, d)), np.zeros((W, d))
for t in range(T):
    buf_k[t % W], buf_v[t % W] = K[t], V[t]
    n = min(t + 1, W)                            # 已写满的槽数
    a = softmax(buf_k[:n] @ Q[t] / np.sqrt(d))   # 槽的顺序被打乱不影响结果：注意力对键的排列不变
    out = a @ buf_v[:n]
    assert np.allclose(out, window_ref(t))
assert buf_k.shape == (W, d)                     # 缓存大小封顶在 W，与 T 无关

# 3) attention sink：开头 4 个 token 吸走大量注意力。删掉它们后，剩下的权重要重新归一化，
#    每个保留 token 的权重都被放大，输出分布偏离训练时见过的样子
logits = np.full(1_024, 0.0)
logits[:4] = 6.0                                 # 构造：前 4 个 token 的打分明显更高
full = softmax(logits)
assert full[:4].sum() > 0.6                      # 60% 以上的注意力落在 4 个 token 上
window_only = softmax(logits[4:])                # 纯窗口注意力：开头被挤出缓存
assert window_only[0] / full[4] > 2.5            # 每个保留 token 的权重被放大到 2.5 倍以上

# 4) StreamingLLM 按缓存里的位置编号（论文 3.2 节的例子）：缓存里是原文位置 [0,1,2,3,6,7,8]，
#    解码下一个 token 时用 0..7，而不是原文的 [0,1,2,3,6,7,8,9]。相对距离因此不超过缓存大小
cache_ids = [0, 1, 2, 3, 6, 7, 8]
cache_pos = list(range(len(cache_ids) + 1))       # 7 个缓存 token + 当前 token
text_pos = cache_ids + [9]
assert cache_pos == [0, 1, 2, 3, 4, 5, 6, 7]
assert max(cache_pos) - min(cache_pos) < max(text_pos) - min(text_pos)
# 原文位置会无限增长，超出训练长度后 RoPE 角度没见过；缓存内编号让距离封顶在 sink + 窗口
sink, w = 4, 1_020
assert max(range(sink + w + 1)) == 1_024

print("ok", round(full[:4].sum(), 3), round(window_only[0] / full[4], 2))
```

运行输出：

```text
ok 0.613 2.58
```

滚动缓冲能成立的原因是注意力对键的排列不变：槽的顺序被 i mod W 打乱，softmax 加权和不受影响。只要 RoPE 在写入前已经按真实位置旋转，就不需要恢复顺序。StreamingLLM 按缓存内位置编号，不满足这个前提，所以要存旋转前的 K。

### 4.4 混合线性注意力：只有全注意力层的 KV 随长度增长

Qwen3-Next、Kimi Linear、MiniMax-01 把大部分层换成线性注意力（Gated DeltaNet、KDA、lightning attention），每隔几层留一个全注意力层。结构和递推式见 [core/01 第 3.7、3.8 节](../../../core/01-llm-foundations/README.md#37-线性注意力把-kv-压成一个固定大小的状态)。推理侧的账要分两部分记：

```text
每条会话的显存 = E_full · T + S_state
E_full  = 2 · L_full · n_kv · d_h · 字节数           只有全注意力层，随 T 线性增长
S_state = L_lin · n_heads · d_k · d_v · 字节数       线性层的递推状态，每条会话固定，和 T 无关
          （另有短卷积状态，量级小一个数量级）
```

这和第 4.3 节的交替全局/局部层是同一个形状：长度足够长时，KV 比例趋向全注意力层占比 L_full / L。区别是线性层不是“只看最近 W 个”，而是把全部历史压进一个固定状态，所以线性层占的显存从第一个 token 起就是常数。

**三个模型的账（config.json，2026-12 查阅；推导）：**

| 模型 | 全注意力层 | 每 token KV（BF16） | 线性层 | 每条会话的固定状态（BF16） |
|---|---|---|---|---|
| Qwen3-Next-80B-A3B | 48 层里 12 层，2 个 KV 头、head_dim 256 | 2 × 12 × 2 × 256 × 2 = 24 KiB | 36 层 Gated DeltaNet，32 个头、128 × 128 | 36 × 32 × 128 × 128 × 2 = 36 MiB |
| Kimi-Linear-48B-A3B | 27 层里 7 层 MLA | 按 MLA 潜向量算，见 [01 第 4.3 节](../01-kv-cache-memory/README.md#43-mla缓存潜向量用吸收避免展开) | 20 层 KDA，32 个头、128 × 128 | 20 MiB |
| MiniMax-Text-01 | 80 层里 10 层，8 个 KV 头、head_dim 128 | 2 × 10 × 8 × 128 × 2 = 40 KiB | 70 层 lightning，64 个头、128 × 128 | 140 MiB |

由此推出几条结论：

- **长会话省约 3/4。** Qwen3-Next 和同形状、48 层全用 Gated Attention 的假想模型（每 token 96 KiB）比，128K 时会话显存是后者的 25.3%，趋向 12/48 = 25%。设 40 GiB 留给 KV，128K 会话从 3 条变成 13 条。Kimi Linear 是 7/27，长序列省约 74%，和论文摘要的“最多 75%”一致。
- **短请求省得少。** Qwen3-Next 的固定状态加卷积状态约 38 MiB，相当于 1,632 个 token 的 KV。1K token 的请求只省不到 40%；8K 时 40 GiB 能放 177 条，对照组 53 条。MiniMax-01 的状态更大，相当于 3,584 个 token。高并发短请求的场景，状态才是显存大头。
- **Decode 读取量也分两块。** 每步读 E_full · T 字节的 KV，外加读写一遍 S_state。前者随长度涨，后者固定。Kimi Linear 第 6.3 节把 1M 上下文 6.3 倍的 TPOT 加速归因于更小的缓存允许更大的 batch，并称之为理论加速；batch 为 1 时论文图 7(b) 只有约 2.2 倍。
- **状态的精度。** transformers 的 Qwen3-Next 参考实现在 FP32 下做递推（`modeling_qwen3_next.py`，main 分支，2026-12 查阅）。引擎如果按 FP32 存状态，上面的 36 MiB 要翻倍。估算前看引擎实际用的 dtype。

**引擎要专门支持什么。** 状态和 KV 的形状完全不同：KV 按 token 追加、可以按块分页；状态每条会话一个、每步原地覆盖。vLLM 的混合 KV 缓存管理器文档（2026-12 查阅）以 Mamba 类混合模型为例说明了几件事：

- 只支持单一页大小。它把注意力层的 `block_size` 放大到一页能装下一层的状态，再把状态补齐到页大小。文档承认这可能让注意力层的 `block_size` 超过 400，偏大。
- 前缀缓存要靠“全注意力 + 另一种层”的组合算法，状态在块边界上缓存。没有全注意力层的纯状态模型不支持前缀缓存。
- 淘汰时，被后续轮次取代的旧状态优先级降低：上一轮的状态留作回退，两轮以前的状态先被淘汰。

对 Agent 多轮的含义：前缀命中时，全注意力层的 KV 可以按块复用，线性层只能从“恰好缓存在某个块边界上的状态”接着算。命中位置不在边界上，就要从最近的边界重算一段。第 7 节换入和重算的盈亏点仍然适用，但只对 E_full 那部分成立。

**DSA 不在这张表里。** DeepSeek-V3.2 的稀疏注意力（[core/01 第 3.8 节](../../../core/01-llm-foundations/README.md#38-混合层与稀疏注意力线性层负责压缩全注意力层负责检索)）每个 token 的 MLA 潜向量照样全部缓存。它省的是每步主注意力只读 top-k（2,048）个位置的计算和读取，索引器自己仍要读全部历史的索引键。所以 DSA 改善的是长上下文的单步时间，不改善单卡能放几条会话。

```python
# 混合线性注意力的 KV 与状态账（config.json，2026-12 查阅；推导）
KiB, MiB, GiB = 1024, 1024 ** 2, 1024 ** 3
BF16 = 2


def kv_per_token(n_full, n_kv, d_h, nbytes=BF16):
    """只有全注意力层存 K、V：2 × 层数 × KV 头数 × 头维度 × 字节数。"""
    return 2 * n_full * n_kv * d_h * nbytes


def state_bytes(n_lin, n_heads, d_k, d_v, nbytes=BF16):
    """线性层每层每头一个 d_k × d_v 的状态，和长度无关。"""
    return n_lin * n_heads * d_k * d_v * nbytes


# 1) Qwen3-Next-80B-A3B：48 层，full_attention_interval 4 → 12 个全注意力层、36 个 Gated DeltaNet 层
L, interval = 48, 4
n_full = L // interval
n_lin = L - n_full
assert (n_full, n_lin) == (12, 36)
E_q = kv_per_token(n_full, n_kv=2, d_h=256)              # Gated Attention：2 个 KV 头，head_dim 256
S_q = state_bytes(n_lin, n_heads=32, d_k=128, d_v=128)   # Gated DeltaNet：32 个 V 头，k、v 头维度 128
assert E_q == 24 * KiB and S_q == 36 * MiB
# 短卷积状态：conv_dim = 2·key_dim + value_dim = 2·16·128 + 32·128 = 8192，核宽 4，按 4 列估（实现可能存 3 列）
conv_q = n_lin * (2 * 16 * 128 + 32 * 128) * 4 * BF16
assert conv_q == 2.25 * MiB                              # 比递推状态小一个数量级


def session_q(T):
    return E_q * T + S_q + conv_q


E_q_full = kv_per_token(L, 2, 256)                       # 对照：48 层全是 Gated Attention 的假想模型
assert E_q_full == 96 * KiB
T = 131_072
assert E_q * T == 3 * GiB and E_q_full * T == 12 * GiB
ratio = session_q(T) / (E_q_full * T)
assert 0.25 < ratio < 0.255                              # 128K 时约 25.3%，趋向 12/48 = 25%
assert (S_q + conv_q) / E_q == 1_632                     # 固定状态相当于 1,632 个 token 的 KV
assert session_q(1_000) / (E_q_full * 1_000) > 0.6       # 1K token 的请求只省不到 40%

# 2) Kimi-Linear-48B-A3B：27 层，full_attn_layers = 4, 8, ..., 24, 27 共 7 层，其余 20 层 KDA（32 头、128 维）
full_kimi = [4, 8, 12, 16, 20, 24, 27]
n_kda = 27 - len(full_kimi)
assert n_kda == 20 and state_bytes(n_kda, 32, 128, 128) == 20 * MiB
assert round(1 - len(full_kimi) / 27, 3) == 0.741        # 长序列省约 74%，论文摘要说“最多 75%”（3:1 的理想值）

# 3) MiniMax-Text-01：80 层，attn_type_list 是 7 个 0 接 1 个 1，重复 10 次
attn_type = ([0] * 7 + [1]) * 10
assert len(attn_type) == 80 and sum(attn_type) == 10
E_m = kv_per_token(10, 8, 128)                           # softmax 层：GQA 8 个 KV 头、head_dim 128
S_m = state_bytes(70, 64, 128, 128)                      # lightning 层：64 个头、head_dim 128
assert E_m == 40 * KiB and S_m == 140 * MiB
assert S_m / E_m == 3_584                                # 状态相当于 3,584 个 token 的 KV

# 4) 设 40 GiB 留给 KV 和状态（假设），能放几条会话
budget = 40 * GiB
for T_, want_hybrid, want_full in ((8_192, 177, 53), (131_072, 13, 3)):
    assert (budget // session_q(T_), budget // (E_q_full * T_)) == (want_hybrid, want_full)

# 5) 状态按 FP32 存时（参考实现在 FP32 下做递推），每条会话多 36 MiB
assert state_bytes(n_lin, 32, 128, 128, nbytes=4) - S_q == 36 * MiB

# 6) DSA：KV 不省，主注意力每步只读 top-k 个位置。128K 时读的 KV 是稠密的 1/64（不含索引器）
topk = 2_048
assert T / topk == 64

print(f"Qwen3-Next KV {E_q // KiB} KiB/token, state {S_q / MiB:.0f} MiB + conv {conv_q / MiB:.2f} MiB, "
      f"128K ratio {ratio:.3f}; MiniMax KV {E_m // KiB} KiB/token, state {S_m / MiB:.0f} MiB")
```

运行输出：

```text
Qwen3-Next KV 24 KiB/token, state 36 MiB + conv 2.25 MiB, 128K ratio 0.253; MiniMax KV 40 KiB/token, state 140 MiB
```

## 5 KV 压缩与淘汰：推理时丢信息

和第 4 节的区别：这里不改模型结构，推理时在已有的 KV 上决定丢哪些、压多少。好处是对现成模型直接可用，代价是丢的信息找不回来。

先分清和 Harness 侧上下文压缩的区别：[harness/02](../../harness/02-context-compaction/README.md#3-压缩策略清理摘要重置外置) 的清理、摘要、外置改的是送给模型的 token 序列，前缀变了，缓存失效，但每一步的输入对开发者可见、可以记日志；本章的 KV 压缩不改 token 序列，只改引擎内部存了哪些位置的 K、V，模型看到的上下文悄悄少了，日志里看不出来。

### 5.1 H2O：按累积注意力分数保留

H2O 论文（arXiv 2306.14048）观察到，算注意力时少部分 token 贡献了大部分分数，称为 Heavy Hitter（H2）。淘汰策略是动态保留两类 token：最近的 token，和累积注意力分数最高的 H2。每个解码步用当前的局部统计更新分数，论文把它形式化为动态子模最大化，贪心近似。论文的实验把缓存预算平分给 H2 和最近的 token。

论文报告：用 20% 的 H2，在 OPT-6.7B 和 OPT-30B 上吞吐比 DeepSpeed Zero-Inference、Hugging Face Accelerate、FlexGen 分别最多高 29 倍、29 倍、3 倍；同样 batch 下延迟最多降 1.9 倍。

**丢的是什么。** 到目前为止很少被看的 token。问题有两个：

- **分数偏向早的 token。** 论文附录 B.2 自己指出：越早的 token 被越多的查询看过，累积分数天然更高，更容易被保留。下面代码在均匀注意力下验证了这一点：累积分数随位置单调递减。
- **“现在不重要”不等于“以后不重要”。** 分数是用已经出现的查询算的。被淘汰的 token 永远拿不回来，后面才问到它时，模型只能凭剩下的猜。

### 5.2 SnapKV：用 prompt 末尾的观察窗口选

SnapKV 论文（arXiv 2404.14469）观察到，每个注意力头在生成过程中关注的 prompt 位置比较稳定，而这个模式在 prompt 末尾一小段（观察窗口）里就能看出来。做法：

1. 用观察窗口里每个查询对前面所有位置的注意力，按位置求和（投票）；
2. 对投票结果做一维池化（论文的“聚类”），让被选中的位置成片，保留完整的局部信息；
3. 每个头选 top-k 位置，加上观察窗口本身，作为生成阶段的 KV。

论文实验里 LWM-Text-Chat-1M 用 prompt KV 预算 1024、池化核 5、观察窗口 16。论文报告：16K 输入、batch 2 时，解码比基线快约 3.6 倍；同样 batch 下能处理的输入从 16K 提到 131K，内存效率约 8.2 倍；单张 A100-80GB 能处理 38 万 token。

**丢的是什么。** 和 prompt 末尾的问题无关的位置。论文第 4.2 节自己的实验就说明了风险：同一份文档换不同的指令，选出来的重要位置不同，重合率随之下降。Agent 多轮里，第一轮按第一个问题压缩，第二轮问的是另一件事，需要的位置可能已经没了。论文的讨论一节也写了两条局限：它只压生成阶段用的 KV，不减少 prompt 本身的 Prefill；模型本来就处理不好长上下文时，它也帮不上。

下面代码构造了这个场景：观察窗口的查询指向段落 A，按投票选 64 个位置；第二轮的查询指向段落 A 之外的一条信息（needle）。全量 KV 时 82% 的注意力落在 needle 上，压缩后 needle 不在缓存里，注意力摊在无关位置上，最大的一个只有 11.3%。

```python
# KV 淘汰丢的是什么：H2O 累积分数的偏向，SnapKV 式选择在多轮里的风险
import numpy as np

rng = np.random.default_rng(1)
d, T = 64, 200

# 1) H2O 的累积分数偏向早的 token：均匀注意力下，位置 j 被 t = j..T-1 的查询各看一次，每次 1/(t+1)
acc = np.array([sum(1 / (t + 1) for t in range(j, T)) for j in range(T)])
assert np.all(np.diff(acc) < 0)                  # 越早的 token 累积分数越高（论文附录 B.2 指出这个偏差）

# 2) 按“当前问题”选 KV，下一轮换了问题就找不回来
n_ctx, keep, w_obs = 400, 64, 16
Kc = rng.standard_normal((n_ctx, d))
Kc /= np.linalg.norm(Kc, axis=1, keepdims=True)  # 上下文的键，形状 (n_ctx, d)
topic_a = np.arange(0, 40)                       # 第 1 轮问题关心的段落 A
needle = 300                                     # 第 2 轮才问到的一条信息
# 观察窗口（prompt 末尾 w_obs 个 token）的查询指向段落 A
obs = 8 * Kc[rng.choice(topic_a, w_obs)] + 0.3 * rng.standard_normal((w_obs, d))
scores = obs @ Kc.T                              # (w_obs, n_ctx)
attn = np.exp(scores - scores.max(axis=1, keepdims=True))
attn /= attn.sum(axis=1, keepdims=True)
vote = attn.sum(axis=0)                          # SnapKV 式投票：观察窗口对每个位置的注意力求和
kept = np.sort(np.argsort(vote)[-keep:])
assert needle not in kept                        # 第 1 轮选出的 KV 里没有 needle
q2 = 8 * Kc[needle]                              # 第 2 轮的查询指向 needle
assert np.argmax(Kc @ q2) == needle              # 全量 KV：注意力最大处就是 needle
a_full = np.exp(Kc @ q2); a_full /= a_full.sum()
a_kept = np.exp(Kc[kept] @ q2); a_kept /= a_kept.sum()
assert a_full[needle] > 0.5 and a_kept.max() < 0.2  # 全量时注意力集中在 needle；压缩后摊在无关位置
print("ok", len(kept), round(float(a_full[needle]), 2), round(float(a_kept.max()), 3))
```

运行输出：

```text
ok 64 0.82 0.113
```

### 5.3 KV 量化：丢的是精度，不是位置

KV 量化的方法（KIVI、KVQuant、FP8 KV）见 [04 第 7 节](../04-quantization/README.md#7-kv-cache-量化)。和淘汰比，它保留所有位置，只降低每个元素的精度，所以不会出现“某条信息整个没了”。长上下文下多出来的问题是：

- 误差随长度累积。一个查询要和 T 个键点积，T 越大，量化误差进 softmax 的项越多，注意力分布越容易被噪声抹平。长上下文检索类任务要单独回归。
- 省的是常数倍。FP8 省一半、INT4 省四分之三，KV 仍然随 T 线性增长，到 1M token 照样放不下。所以它常和第 4 节的结构、第 7 节的卸载叠加。

### 5.4 在 Agent 多轮里的风险

| 方法 | 丢的信息 | 能不能找回 | Agent 多轮里的典型故障 |
|---|---|---|---|
| 滑动窗口 / StreamingLLM | 窗口外的原文（只剩逐层转述或完全没有） | 不能 | 早期的任务目标、约束、文件内容被挤出窗口，后面引用时编造 |
| H2O | 到目前为止少被看的 token | 不能 | 第 3 轮读进来但还没用到的工具结果，第 8 轮要用时已被淘汰 |
| SnapKV | 和当前 prompt 末尾无关的位置 | 不能（除非保留原 KV 重新压缩） | 换了问题后找不到上一轮没关注的细节 |
| KV 量化 | 每个元素的精度 | 不适用（位置都在） | 长工具结果里的精确字符串（路径、ID、数字）复述出错 |

还有一个结构性问题：淘汰类方法通常按请求做，和前缀缓存冲突。前缀缓存要求“同样的前缀得到同样的 KV”，按问题选位置之后，两个请求即使前缀相同，存下的 KV 也不同，不能共享（[05 第 3 节](../05-agent-serving/README.md#3-前缀缓存按块哈希)）。所以 Agent 场景下这类方法通常只用在单次长文档问答这类不复用前缀的请求上。

## 6 长输入的上下文并行推理

### 6.1 做法

单卡做 128K Prefill 要 7.3 s（第 2 节），而且一次做完的激活显存也大。上下文并行（context parallel，CP）把一条请求的序列切到 P 张卡上，每张卡负责 s/P 个查询。难点在注意力：每个查询要看前面所有的键，而键分布在别的卡上。Ring Attention（arXiv 2310.01889）的做法：P 张卡连成环，每张卡持有自己那块的 Q、K、V，每一跳算“本卡的 Q 对当前手里那块 K、V”的分块注意力，同时把手里的 K、V 发给下一张卡、从上一张卡收下一块。P 跳之后，每张卡都和全部 K、V 算过一遍。在线 softmax 让分块结果能精确合并，原理同 FlashAttention（[core/15 第 5.2 节](../../../core/15-gpu-performance/README.md#52-分块与在线-softmax)）。

线性层按序列切天然可并行，不需要通信；只有注意力要转 KV。

### 6.2 什么时候能把通信藏住

Ring Attention 论文第 3 节的条件：每一跳的计算时间不短于通信时间。论文按 MHA 写成块大小 c ≥ F/B。对 GQA 重新推一遍（推导），每层、每一跳：

```text
计算：本卡 c 个查询 × 收到的 c 个键，4·n_h·d_h·c² FLOPs
通信：收发一块 K、V，2·n_kv·d_h·c 个元素 × 2 B = 4·n_kv·d_h·c 字节
藏住：4·n_h·d_h·c² / F ≥ 4·n_kv·d_h·c / B
     c ≥ (n_kv / n_h) · F / B
```

GQA 让 KV 变少，门槛按 n_kv/n_h 降低。因果 mask 下一块平均只有一半的计算，门槛再乘 2。代入 H100（990 TFLOPS），n_kv/n_h = 1/4：

| 链路（单方向） | 门槛 c（无 mask） | 门槛 c（因果） |
|---|---|---|
| NVLink 4，450 GB/s | 550 | 1,100 |
| InfiniBand NDR，50 GB/s | 4,950 | 9,900 |

链路带宽取 [core/15 第 4.3 节](../../../core/15-gpu-performance/README.md#43-链路带宽的量级)的单方向值。论文 Table 2 的算例是 A100（312 TFLOPS）、NVLink 300 GB/s，c ≈ 1.0K。

结论：每张卡分到的 token 数要过门槛，CP 才不白搭通信。128K 切 8 卡每卡 16K，机内机间都过；8K 切 8 卡每卡 1,024，连机内 NVLink 都差一点，跨机就更藏不住。

### 6.3 什么时候值得

- **值得：** 单条输入很长（几十 K 以上），TTFT 是硬指标，或者单卡放不下这条请求的 KV 和激活。8 卡理想情况下 128K 的 TTFT 从 7.3 s 降到约 0.91 s。
- **不值得：** 短输入，或者吞吐优先。短输入达不到门槛，通信露在外面；吞吐优先时，8 张卡各跑各的请求，总吞吐不比 CP 差，还没有通信。
- **负载均衡。** 因果 mask 下靠后的块要看更多键。把序列连续切成 P 块，最后一张卡的活最多。常见的做法是切成 2P 段，第 r 张卡拿第 r 段和倒数第 r 段（之字形），每张卡的活相等。下面代码按段数近似：8 卡连续切时最忙和最闲差 10.3 倍，之字形切完全均衡。

**引擎支持**（vLLM 文档 Context Parallel Deployment 和 Engine Arguments，2026-11 查阅）：

- Prefill 上下文并行 `--prefill-context-parallel-size`（`-pcp`）：把请求切成 N 块，每张卡算一块的 Q、K、V。文档给了两种策略：中等长度时“部分 Q、完整 KV”，从所有卡收集 KV；更长时“部分 Q、部分 KV”，用 Ring Attention 一块块传。文档写明两种都在开发中，示例配置不支持前缀缓存、投机解码、KV 传输。PCP 和 TP 相乘：TP 2、PCP 2 要 4 张卡。
- Decode 上下文并行 `--decode-context-parallel-size`（`-dcp`）：解决的是另一个问题。TP 大于 KV 头数时，每张卡上的 KV 被复制 tp_size / n_kv 份（[01 第 6 节第 3 条](../01-kv-cache-memory/README.md#6-工程细节与常见坑)）。DCP 在 TP 的卡里再沿 token 维交错切 KV，减少复制，不增加卡数，取值范围 [1, tp_size / n_kv]。文档的例子：DeepSeek-R1（MLA，相当于 1 个 KV 头）`-tp 8` 时 KV 复制 8 份，建议 `-dcp 8`。代价是每步多了跨卡合并注意力结果的通信。

```python
# Prefill 上下文并行（Ring Attention 式）：通信什么时候能藏在计算后面
N, L, n_h, n_kv, d_h = 8.2e9, 36, 32, 8, 128     # Qwen3-8B
A = L * n_h * d_h
PEAK = 990e12                                    # H100 SXM BF16 稠密

def t_prefill(s):
    return (2 * N * s + 2 * A * s * (s + 1)) / PEAK

# P 张卡各持 c = s/P 个查询，KV 块沿环传递。
#    每一跳：一块注意力 4·n_h·d_h·c² FLOPs（每层），收发一块 KV 2·2·n_kv·d_h·c 字节（每层）。
#    藏住通信：4 n_h d_h c² / F ≥ 4 n_kv d_h c / B  →  c ≥ (n_kv / n_h)·F/B
def min_block(bw, mfu=1.0, causal=True):
    c = (n_kv / n_h) * PEAK * mfu / bw
    return 2 * c if causal else c                # 因果 mask 下一块平均只有一半要算（不做负载均衡时更差）
nvlink, ib = 450e9, 50e9                         # 单方向：NVLink 4 每 GPU 450 GB/s，IB NDR 50 GB/s
assert round(min_block(nvlink, causal=False)) == 550
assert round(min_block(ib, causal=False)) == 4_950
print(f"每卡最小块：NVLink {min_block(nvlink):,.0f} token，IB {min_block(ib):,.0f} token（因果）")
# 128K 输入、8 卡：每卡 16K，NVLink 和 IB 都满足；1 卡要约 7.3 s，8 卡理想约 0.91 s
s, P = 131_072, 8
assert s / P > min_block(ib)
assert round(t_prefill(s), 1) == 7.3 and round(t_prefill(s) / P, 2) == 0.91
# 8K 输入切 8 卡：每卡 1,024 个 token，跨机藏不住，连 NVLink 的 1,100 也差一点
assert 8_192 / 8 < min_block(nvlink) < min_block(ib)
# 因果 mask 下的负载：把序列切成 2P 段，第 i 段的查询要看前 i+1 段（按段数近似）
def work(segs):
    return sum(i + 1 for i in segs)
contig = [work([2 * r, 2 * r + 1]) for r in range(P)]            # 连续切：rank r 拿第 2r、2r+1 段
zigzag = [work([r, 2 * P - 1 - r]) for r in range(P)]            # 之字形：rank r 拿第 r 段和倒数第 r 段
assert max(contig) / min(contig) == 31 / 3 and len(set(zigzag)) == 1
print(f"连续切最忙/最闲 = {max(contig)/min(contig):.1f}，之字形 = {max(zigzag)/min(zigzag):.1f}")
# 原论文 Table 2 的算例：A100 312 TFLOPS、NVLink 300 GB/s → c ≈ F/B ≈ 1.0e3（MHA，不计因果）
assert round(312e12 / 300e9 / 1e3, 1) == 1.0
print("ok")
```

运行输出：

```text
每卡最小块：NVLink 1,100 token，IB 9,900 token（因果）
连续切最忙/最闲 = 10.3，之字形 = 1.0
ok
```

## 7 长上下文下的前缀缓存与卸载

### 7.1 前缀缓存在长上下文下更值钱

前缀缓存的机制见 [05 第 3、4 节](../05-agent-serving/README.md#3-前缀缓存按块哈希)。长上下文下它更重要，因为第 2 节的平方项：命中时只算新增部分，省掉的是“前缀那段的线性层 + 前缀那段的平方注意力”。

但命中后新增部分也不便宜。新增 D 个 token 要对前缀的 P 个 token 做注意力，计算量 4A·D·P，和前缀长度成正比。第 9 节的例子里，124K 前缀上新增 4K，这一项占了新增部分计算的 81%。长会话后期，每轮的 TTFT 会随前缀变长继续涨，即使缓存全部命中。

### 7.2 换入还是重算：推导盈亏点

KV 不在显存时（被淘汰、被抢占、Agent 等工具时被换出，见 [05 第 5.3 节](../05-agent-serving/README.md#53-等工具时缓存会不会丢)），有两个选择：从 CPU 内存或 SSD 换入，或者从 token 重新 Prefill。

按每 token 比较（推导）。前缀长 T，带宽 bw，算力 F：

```text
换入：每 token E / bw，和 T 无关
重算：总量 (2N·T + 2A·T²) / F，平均每 token (2N + 2A·T) / F，随 T 增长

换入更便宜  ⇔  E / bw < (2N + 2A·T) / F
```

由此得两个结论：

1. **门槛带宽。** 如果 E / bw < 2N / F，即 bw > E·F / (2N)，任何长度都是换入便宜。Qwen3-8B 在 H100 上 E·F / (2N) ≈ 8.9 GB/s（推导）。这个数只取决于“每 token 的 KV 字节”和“每 token 的线性层计算”之比，GQA 和 MLA 让 KV 变小，门槛跟着降低。
2. **低于门槛时存在盈亏点。** T* = (E/bw − 2N/F) · F / (2A)。前缀长于 T* 就换入，短于 T* 就重算。

代入几种链路（PCIe 单向 64 GB/s 和 NVMe 带宽都是假设值；官方标称 PCIe Gen5 128 GB/s 是双向合计）：

| 存储 | 带宽 | 盈亏点（MFU 100%） | 盈亏点（MFU 50%） |
|---|---|---|---|
| CPU 内存经 PCIe Gen5 | 64 GB/s | 任何长度都换入 | 任何长度都换入 |
| 远端经 400 Gb/s 网络 | 50 GB/s | 任何长度都换入 | 任何长度都换入 |
| 本地 NVMe | 7 GB/s | 约 1.5 万 | 任何长度都换入 |
| 慢 NVMe 或网络存储 | 2 GB/s | 约 19 万 | 约 6.8 万 |

有三点要注意：

- **重算的实际利用率常常远低于 100%。** MFU 越低，重算越贵，换入越划算。上表按 100% 算，对换入是保守的。
- **19.5K 的会话，PCIe 换入 45 ms，重算至少 436 ms**（和 05 第 5.3 节的结果一致）；128K 时换入 0.30 s，重算至少 7.29 s。长度越长，换入的优势越大，因为重算的每 token 成本随 T 线性涨。
- **换入不是免费的。** 它占 PCIe，和其他请求的换入换出、多卡通信争带宽；CPU 内存也有限，1 TB 主机内存只能放约 51 条 128K 的 Qwen3-8B 会话。SSD 能放更多，但带宽低一个数量级，长会话也才刚过盈亏点。

引擎侧的开关见 [05 第 5.3 节](../05-agent-serving/README.md#53-等工具时缓存会不会丢)（vLLM `--kv-offloading-size`，SGLang `--enable-hierarchical-cache`），本章不重复。

```python
# KV 换入 vs 重算的盈亏点；Prefill 上下文并行什么时候能把通信藏住
N, L, n_h, n_kv, d_h = 8.2e9, 36, 32, 8, 128     # Qwen3-8B
E = 2 * L * n_kv * d_h * 2                       # 147,456 B/token
A = L * n_h * d_h
PEAK = 990e12                                    # H100 SXM BF16 稠密

def t_recompute(T, mfu):
    """把 T 个 token 重新 Prefill：线性层 2N·T，因果注意力 2A·T(T+1)。"""
    return (2 * N * T + 2 * A * T * (T + 1)) / (PEAK * mfu)

def t_swap(T, bw):
    return T * E / bw

# 每 token 的比较：换入 E/bw，重算 (2N + 2A·T)/F。
#    E/bw < 2N/F 时任何长度都是换入便宜；否则存在盈亏点 T* = (E/bw − 2N/F)·F / (2A)
def breakeven(bw, mfu):
    F = PEAK * mfu
    gap = E / bw - 2 * N / F
    return 0 if gap <= 0 else gap * F / (2 * A)

links = {"PCIe Gen5 单向 64 GB/s（假设）": 64e9,
         "跨机 400 Gb/s（50 GB/s）": 50e9,
         "本地 NVMe 7 GB/s（假设）": 7e9,
         "NVMe 2 GB/s（假设）": 2e9}
for name, bw in links.items():
    print(f"{name:28s} 盈亏点：MFU 100% T*={breakeven(bw, 1.0):>6,.0f}，MFU 50% T*={breakeven(bw, 0.5):>6,.0f}")
assert breakeven(64e9, 1.0) == 0 and breakeven(50e9, 0.5) == 0
assert 15_000 < breakeven(7e9, 1.0) < 15_200 and breakeven(7e9, 0.5) == 0
assert 190_000 < breakeven(2e9, 1.0) < 193_000 and 68_000 < breakeven(2e9, 0.5) < 68_300
# 门槛带宽：bw ≥ E·F / (2N) 时任何长度都是换入便宜（只和“每 token KV / 每 token 线性层计算”有关）
bw_star = E * PEAK / (2 * N)
assert 8.8e9 < bw_star < 9.0e9
assert breakeven(bw_star * 1.01, 1.0) == 0 and breakeven(bw_star * 0.99, 1.0) > 0
# 一个具体会话：19,500 token（inference/05 第 5.3 节的例子），PCIe 换入比重算的下界快约 10 倍
T = 19_500
assert 9 < t_recompute(T, 1.0) / t_swap(T, 64e9) < 10
print(f"19.5K：重算 {t_recompute(T,1.0)*1e3:.0f} ms，换入 {t_swap(T,64e9)*1e3:.0f} ms；128K：重算 {t_recompute(131_072,1.0):.2f} s，换入 {t_swap(131_072,64e9):.2f} s")
# 长度越长，换入的优势越大：重算每 token 的成本随 T 线性涨，换入每 token 是常数
assert t_recompute(131_072, 1.0) / t_swap(131_072, 64e9) > 2.4 * t_recompute(T, 1.0) / t_swap(T, 64e9)

# 主机内存能托住多少条 128K 会话：假设 1 TB 主机内存全给 KV
assert int(1e12 // (131_072 * E)) == 51
print("ok")
```

运行输出：

```text
PCIe Gen5 单向 64 GB/s（假设）     盈亏点：MFU 100% T*=     0，MFU 50% T*=     0
跨机 400 Gb/s（50 GB/s）         盈亏点：MFU 100% T*=     0，MFU 50% T*=     0
本地 NVMe 7 GB/s（假设）           盈亏点：MFU 100% T*=15,104，MFU 50% T*=     0
NVMe 2 GB/s（假设）              盈亏点：MFU 100% T*=191,890，MFU 50% T*=68,140
19.5K：重算 436 ms，换入 45 ms；128K：重算 7.29 s，换入 0.30 s
ok
```

## 8 长上下文的质量风险：Lost in the Middle

前面几节都在讲“放不放得下、多快”。放下以后，模型能不能用好是另一回事。

**现象。** Liu 等（arXiv 2307.03172）在两个任务上改变相关信息在输入里的位置：

- 多文档问答：输入里有 k 篇文档（实验用 10、20、30 篇，约 2K、4K、6K token），其中 1 篇含答案，其余是不含答案的干扰文档；改变含答案文档的位置。
- 合成的键值检索：输入是一串 JSON 键值对，键和值都是随机 UUID，给一个键要求返回值（实验用 75、140、300 对）；改变目标键值对的位置。

结论：效果曲线呈 U 形，相关信息在开头（首因效应）或结尾（近因效应）时最好，在中间时明显变差；明确标榜长上下文的模型也是这样。论文还发现，把问题同时放在文档前后（query-aware contextualization）基本消除了键值检索上的位置效应，但对多文档问答的趋势改变很小。

**测法。** 自己的模型和自己的场景要自己测，不要拿论文的结论直接套：

1. 固定其他内容，只移动关键信息的位置（例如开头、25%、50%、75%、结尾），每个位置跑足够多的试次，画出“位置 × 正确率”的曲线；
2. 同时改变总长度（例如 8K、32K、128K），看曲线中段的凹陷是否随长度加深；
3. 加两条对照：只给关键信息的 oracle（上限），和完全不给的闭卷（下限）。中间位置的成绩如果接近闭卷，说明那段信息基本没被用上。

**和引擎问题怎么区分。** 长上下文的错答可能来自三个层面，现象相似：

| 来源 | 特征 | 排查 |
|---|---|---|
| 模型本身（Lost in the Middle） | 全精度、全量 KV 下也错；错误率随位置呈 U 形 | 用全量 BF16 KV 复现；做位置扫描 |
| 引擎压缩（第 4、5 节） | 关掉 KV 淘汰、窗口、量化后变好；错误集中在被丢的位置 | 对同一输入 A/B 开关压缩，比较逐 token 的 logits |
| 训练外推不足（见 [training/09 长上下文训练](../../training/09-long-context-training/README.md)） | 超过原生训练长度后整体变差，和位置关系不大 | 在原生长度内外各测一次 |

工程上的对策在 Harness 侧：关键信息放开头或结尾，任务目标在末尾重复，长工具结果先摘要再进上下文。这些做法见 [core/03 第 2.4 节](../../../core/03-prompt-context/README.md#24-位置效应)和 [harness/02](../../harness/02-context-compaction/README.md)。

## 9 数值例子：一个 128K 的 Agent 会话

场景：Qwen3-8B，一张 H100 SXM。一个 Agent 会话已有 124K token 的历史（P = 126,976），这一轮工具返回加新指令共 4K（D = 4,096），然后生成回复。比较前缀的三种状态：

| 情况 | TTFT 下界 | 说明 |
|---|---|---|
| A 前缀没命中，整段重算 | 7.29 s | 128K 整段 Prefill，注意力占 70% |
| B 前缀命中，KV 在显存 | 383 ms | 只算 4K，但对 124K 前缀的注意力占 81% |
| C 前缀在 CPU 内存 | 293 ms + 383 ms ≈ 0.68 s | 先经 PCIe 换入 18.7 GB，再算新增部分（不重叠） |

然后 Decode：batch = 1，每步读 16.4 GB 权重和 19.3 GB KV，至少 10.7 ms；如果是 5:1 交替、窗口 1024 的结构，KV 只有全注意力的 17% 左右，一步降到约 5.9 ms，并发能放的会话数也多 7 倍（第 4.3 节）。

从这个例子能读出：

- 命中前缀缓存把 TTFT 缩短 19 倍，是长会话里最有效的一步。保住它的条件是历史只追加不改写，见 [05 第 5.4 节](../05-agent-serving/README.md#54-harness-怎么配合)。
- 换入比重算快一个数量级，但比命中慢不到一倍。工具耗时长时，宁可换出到 CPU，也不要让它被淘汰后重算。
- 即使全部命中，长会话后期每轮仍要付对前缀的注意力，TTFT 会随轮数慢慢变长。要压下来只能缩短前缀（Harness 侧的压缩）或改结构。

```python
# 数值例子：一个 Agent 会话已有 124K token，这一轮新增 4K（工具结果 + 指令），Qwen3-8B，一张 H100 SXM
N, L, n_h, n_kv, d_h = 8.2e9, 36, 32, 8, 128
E = 2 * L * n_kv * d_h * 2                       # 147,456 B/token
A = L * n_h * d_h
PEAK, BW, PCIE = 990e12, 3.35e12, 64e9           # PCIe 单向 64 GB/s 是假设（官方 128 GB/s 为双向合计）
P, D = 124 * 1024, 4 * 1024                      # 已缓存前缀、本轮新增

def prefill(new, prefix):
    """在 prefix 之后 Prefill new 个 token：线性层 + 对前缀的注意力 + 块内因果注意力。"""
    return (2 * N * new + 4 * A * new * prefix + 2 * A * new * (new + 1)) / PEAK

t_miss = prefill(P + D, 0)                       # A 前缀没命中：整段重算
t_hit = prefill(D, P)                            # B 前缀命中（KV 还在显存）
t_swap = P * E / PCIE + t_hit                    # C 前缀在 CPU 内存：先换入再算新增部分（不重叠）
print(f"A 未命中 {t_miss:.2f} s；B 命中 {t_hit*1e3:.0f} ms；C 换入 {P*E/PCIE*1e3:.0f} ms + {t_hit*1e3:.0f} ms")
assert round(t_miss, 2) == 7.29 and 380 < t_hit * 1e3 < 386 and 0.67 < t_swap < 0.68
assert t_miss / t_hit > 18                       # 命中时 TTFT 下界缩短 18 倍以上
# 命中时新增 4K token 的计算里，对前缀的注意力占约 80%：长前缀下“只算新增”也不便宜
attn_prefix = 4 * A * D * P / PEAK
assert 0.80 < attn_prefix / t_hit < 0.82

# Decode：上下文 128K、batch=1，一步读 16.4 GB 权重 + 19.3 GB KV
T = P + D
step = (2 * N + T * E) / BW
assert round(step * 1e3, 1) == 10.7
# 生成 1,000 个 token 的下界约 10.7 s；同样的会话放在 5:1 交替、窗口 1024 的结构上
kv_mix = E // L * (6 * T + 30 * min(T, 1024))
step_mix = (2 * N + kv_mix) / BW
print(f"Decode 一步：全注意力 {step*1e3:.1f} ms，5:1 交替 {step_mix*1e3:.1f} ms")
assert round(step_mix * 1e3, 1) == 5.9
print("ok")
```

运行输出：

```text
A 未命中 7.29 s；B 命中 383 ms；C 换入 293 ms + 383 ms
Decode 一步：全注意力 10.7 ms，5:1 交替 5.9 ms
ok
```

## 10 工程细节与常见坑

**1. 一条长 Prefill 卡住所有 Decode**

- 现象：一条 100K 以上的请求进来后，其他会话的 TPOT 尖峰到几秒，P99 ITL 很差，但吞吐看起来正常。
- 原因：没开 Chunked Prefill，或者 token 预算设得和 `max_model_len` 一样大，整段 Prefill 在一步里做完（第 2.2 节：128K 至少 7.3 s）。开了分块但按 token 数定预算时，后面的块因为要看整个前缀，一步也会比前面的块慢好几倍（第 2.3 节：35 ms 到 193 ms）。
- 排查：看每步的 Prefill token 数和单步耗时随前缀长度的变化；对照 [02 第 6.2 节](../02-batching-pd/README.md#62-token-预算怎样同时影响-ttft-和-tpot)。
- 处理：开 Chunked Prefill、预算按 TPOT 目标定；长请求多时考虑 PD 分离，把长 Prefill 移到单独的实例。

**2. 按 2N·s 估 TTFT，长输入时严重低估**

- 现象：容量规划说 128K 请求 TTFT 2 s 左右，实测 8 s 以上。
- 原因：漏了注意力的平方项。128K 时它是线性层的 2.4 倍（第 2.1 节）；再加上注意力 kernel 的利用率通常比矩阵乘低。
- 排查：按 2N·s + 2A·s² 重算；分别测 8K、32K、128K 的 TTFT，看增长是否超线性。
- 处理：长输入的 SLO 单独定；用前缀缓存避免重复的长 Prefill；必要时上下文并行。

**3. 引擎把滑动窗口模型当全注意力跑，或反过来**

- 现象：同一个模型换个引擎或版本，显存占用差好几倍；或者长输入的输出质量突然变差。
- 原因：引擎按 config 里的 `sliding_window` 等字段决定注意力类型。同系列的不同版本这个字段可能不同（第 4.1 节：Mistral-7B-v0.1 是 4096，Instruct-v0.2 是 `null`）。不支持滑动窗口的 kernel 会退化成全注意力（显存多），按窗口跑一个全注意力训练的模型则会丢信息（质量差）。
- 排查：读 config；看引擎启动日志里每层的注意力类型和 KV 容量（token 数）。
- 处理：确认引擎版本支持该模型的混合注意力；按 config 估算，和日志对账。

**4. 窗口注意力不带 sink，超过窗口后输出崩坏**

- 现象：自己实现的流式对话，前几千 token 正常，超过缓存大小之后突然输出乱码或重复。
- 原因：开头的 token 被挤出缓存，attention sink 消失（第 4.2 节：困惑度从 5.40 到 5158）。
- 排查：看出问题的位置是否正好是缓存第一次写满的时候。
- 处理：留开头几个 token（StreamingLLM 默认 4 个），位置按缓存内编号；记住这只是不崩，被挤出去的内容依然丢了。

**5. KV 淘汰后，后面的轮次答非所问**

- 现象：开 H2O、SnapKV 一类的压缩后，单轮长文档问答正常，多轮对话里后面问到前面的细节时编造答案；没有任何报错。
- 原因：压缩按到目前为止的注意力选位置，后面需要的位置已经被丢弃（第 5.4 节）。
- 排查：同一个会话关掉压缩重跑；构造“第一轮问 A，第二轮问 B”的回归用例，B 的答案放在 A 不关注的位置。
- 处理：Agent 多轮场景慎用淘汰，优先用不丢位置的手段（结构、量化、卸载）；必须用时留足预算，并保留完整 KV 的副本或原文以便重新压缩。

**6. 上下文并行加了卡，TTFT 没降**

- 现象：开 CP 后长请求的 TTFT 只降了一点，短请求反而变慢。
- 原因：每卡的 token 数低于藏住通信的门槛（第 6.2 节：因果下 NVLink 约 1,100、IB 约 9,900）；或者连续切块，最后一张卡的活是第一张的十几倍。
- 排查：按每卡 token 数对照门槛；看各卡的注意力耗时是否不均。
- 处理：只对长于门槛 × 卡数的请求开 CP；用之字形切分；跨机时优先放到同一个 NVLink 域里。

**7. TP 卡数超过 KV 头数，长上下文的 KV 容量没按卡数涨**

- 现象：8 卡 TP 跑一个 4 个 KV 头的模型，整机 KV 容量只有预期的一半。
- 原因：每张卡至少放 1 个 KV 头，多出的卡在复制 KV（[01 第 6 节第 3 条](../01-kv-cache-memory/README.md#6-工程细节与常见坑)）。长上下文下这部分浪费最显眼。
- 排查：启动日志里的每卡 KV token 数 × 卡数，和单卡容量比较。
- 处理：vLLM 用 `-dcp` 沿 token 维切 KV，取值不超过 tp_size / n_kv；或者降低 TP、改用数据并行。

**8. 换出到 SSD 后，长会话恢复反而比重算慢**

- 现象：配了多级 KV 缓存，内存满后写到 SSD；会话恢复的时间比直接重算还长。
- 原因：链路带宽低于门槛 E·F / (2N)，前缀又短于盈亏点（第 7.2 节：2 GB/s 时约 6.8 万到 19 万 token）；换入还和其他会话抢带宽。
- 排查：测实际的读带宽和并发换入数；按第 7.2 节的式子算盈亏点。
- 处理：短会话直接重算；只把超过盈亏点的长会话放到慢存储；换入和计算按层流水重叠。

**9. 把位置效应当成引擎 bug 查**

- 现象：长上下文里放在中间的信息经常答不出来，怀疑 KV 量化或压缩出了问题。
- 原因：可能是模型本身的位置效应（第 8 节），和引擎无关。
- 排查：用全精度、全量 KV 复现；做位置扫描，曲线呈 U 形就是模型问题。
- 处理：Harness 侧调整信息排布；评测里加位置扫描，换模型时对比。

## 11 对比与取舍

### 11.1 按手段

| 手段 | 改什么 | 每条序列的 KV | Decode 每步注意力 | 丢什么 | 要求 |
|---|---|---|---|---|---|
| 全注意力（基线） | 不改 | E·T | ∝ T | 不丢 | 无 |
| 滑动窗口 | 模型结构 | E·min(T, W) | ∝ min(T, W) | 窗口外的原文，只剩逐层转述 | 按窗口训练 |
| StreamingLLM | 推理时缓存策略 | E·(sink + w) | ∝ sink + w | 窗口外的全部内容 | 引擎支持缓存内位置重编号 |
| 交替全局/局部层 | 模型结构 | E·(L_g·T + L_l·min(T, W)) / L | 同 KV 比例 | 不丢（全局层保留全长） | 按此结构训练 |
| 混合线性注意力 | 模型结构 | E_full·T + 固定状态 | 全注意力层 ∝ T，线性层固定 | 线性层把历史压成固定状态，细节有损 | 按此结构训练；引擎支持状态缓存 |
| 稀疏注意力（DSA） | 模型结构 | 与底座相同，不省 | 主注意力 ∝ top-k，索引器 ∝ T | 选不中的位置 | 训练索引器 |
| H2O | 推理时淘汰 | 预算封顶 | 封顶 | 至今少被看的 token | 有分数统计的 kernel |
| SnapKV | 推理时一次性选择 | prompt 部分封顶 | 封顶 | 和 prompt 末尾问题无关的位置 | 观察窗口；不省 Prefill |
| KV 量化 | 元素精度 | E·T × 1/2 到 1/8 | ∝ T，读字节减少 | 精度 | 对应 kernel |
| 卸载到 CPU/SSD | 存放位置 | 显存里只放活跃的 | 不变 | 不丢 | 链路带宽高于门槛或前缀长于盈亏点 |
| 上下文并行 | 卡数 | 按卡切 | 按卡切 | 不丢 | 每卡 token 数过通信门槛 |

### 11.2 按场景选

- **Agent 长会话（多轮、前缀复用）：** 不丢信息的手段优先。选 GQA/MLA 或交替局部层的模型；前缀缓存加 CPU 卸载接住等工具的会话；必要时 FP8 KV。慎用淘汰，它和前缀缓存冲突，多轮里会丢后面要用的信息。
- **单次长文档问答（不复用前缀）：** SnapKV 一类的压缩收益最大，问题就在 prompt 末尾，观察窗口准。
- **无限长的流式输入（长时间对话、日志流）：** StreamingLLM 式的 sink + 窗口，接受远处的信息丢失。
- **TTFT 敏感的超长输入：** 上下文并行，每卡 token 数要过门槛；先确认前缀缓存命不中。
- **单卡放不下一条请求：** DCP 或 CP 切 KV，或者结构上就选局部层多的模型。

### 11.3 和相邻章节的分工

| 问题 | 在哪讲 |
|---|---|
| 每 token KV 怎么算、GQA/MLA | [01](../01-kv-cache-memory/README.md) |
| Chunked Prefill 的调度、PD 分离 | [02](../02-batching-pd/README.md) |
| KV 量化方法 | [04](../04-quantization/README.md) |
| 前缀缓存、等工具时的 KV | [05](../05-agent-serving/README.md) |
| roofline、FlashAttention、通信模型 | [core/15](../../../core/15-gpu-performance/README.md) |
| 上下文压缩（改 token 序列） | [harness/02](../../harness/02-context-compaction/README.md) |
| RoPE 外推、训练侧上下文并行 | [training/09 长上下文训练](../../training/09-long-context-training/README.md) |

## 12 自测清单

- [ ] 推导 Prefill 里注意力超过线性层的交叉长度 s* = N/A，说出 Qwen3-8B 约多少，以及 mask 跳块和非嵌入参数怎样改变它
- [ ] 估算 128K 输入的 TTFT 下界，说出只按 2N·s 估会差多少
- [ ] 说出 Chunked Prefill 在长输入下解决的三件事，以及为什么后面的块更慢
- [ ] 写出长上下文 Decode 一步的带宽下界，说出单步时间、并发数和整卡吞吐的关系
- [ ] 说出滑动窗口的理论感受野为什么是 L × W，以及为什么它不等于有效距离
- [ ] 解释 attention sink 的成因，说出 StreamingLLM 留几个开头 token、位置怎么编号、它不能做什么
- [ ] 推导交替全局/局部层的 KV 比例和它在 T → ∞ 时的极限
- [ ] 算出混合线性注意力模型的每 token KV 和每条会话的固定状态，说出短请求为什么省得少，DSA 为什么不省 KV 显存
- [ ] 说出 H2O、SnapKV、KV 量化各丢什么信息，举一个 Agent 多轮里出错的例子
- [ ] 推导上下文并行藏住通信的门槛 c ≥ (n_kv/n_h)·F/B，判断 128K 和 8K 输入是否值得
- [ ] 推导 KV 换入和重算的门槛带宽和盈亏点，判断 PCIe 和 SSD 分别该怎么用
- [ ] 说出 Lost in the Middle 的现象和测法，以及怎样把它和引擎压缩引起的错误区分开

## 资料

- Jiang 等，[Mistral 7B](https://arxiv.org/abs/2310.06825)，arXiv 2310.06825，2023-10（第 2 节滑动窗口、k × W 感受野、滚动缓冲、按窗口分块预填，Table 1 架构），2026-11 查阅
- Mistral AI，[Mistral-7B-v0.1 config.json](https://huggingface.co/mistralai/Mistral-7B-v0.1) 和 [Mistral-7B-Instruct-v0.2 config.json](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)，Hugging Face，2026-11 查阅
- Beltagy 等，[Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)，arXiv 2004.05150，v2 2020-12（第 3 节滑动窗口、空洞窗口与全局注意力，ℓ 层的感受野），2026-11 查阅
- Xiao 等，[Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)，arXiv 2309.17453，2023-09，ICLR 2024（第 3.1 节 attention sink 的成因、表 1 与表 2、第 3.2 节缓存内位置编号、局限一节），2026-11 查阅
- Gemma Team，[Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)，arXiv 2503.19786，2025-03（第 1、2 节 5:1 局部/全局层、窗口 1024、RoPE 基频，5.2 节 KV 显存消融），2026-11 查阅
- Zhang 等，[H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://arxiv.org/abs/2306.14048)，arXiv 2306.14048，v3 2023-12（累积注意力分数、最近 token 与 H2 平分预算、附录 B.2 偏向早期 token），2026-11 查阅
- Li 等，[SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469)，arXiv 2404.14469，2024-04（第 4 节观察窗口投票与池化、4.2 节不同指令下重要位置的重合率、5.1 节速度与内存、第 6 节局限），2026-11 查阅
- Liu 等，[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)，arXiv 2310.01889，v4 2023-11（第 3 节主机间算术强度与最小块大小，Table 2），2026-11 查阅
- Dao，[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)，arXiv 2307.08691，2023-07（第 3.1 节因果 mask 跳块，1.7–1.8 倍），2026-11 查阅
- Liu 等，[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)，arXiv 2307.03172，2023-07（第 2 节多文档问答、第 3 节键值检索、4.2 节 query-aware contextualization），2026-11 查阅
- vLLM 文档，[Context Parallel Deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment.html)（Prefill/Decode 上下文并行、DCP 取值与 KV 复制），2026-11 查阅
- vLLM 文档，[Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)（`-pcp`、`-dcp`、`--cp-kv-cache-interleave-size`、`--kv-offloading-size`），2026-11 查阅
- vLLM 文档，[Hybrid KV Cache Manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html)（滑动窗口层释放窗口外的块、全注意力与滑动窗口层共用内存池；Mamba 类混合模型的页大小统一、块边界状态缓存与淘汰），2026-11、2026-12 查阅
- Qwen 团队，[Qwen3-Next-80B-A3B-Instruct 模型卡与 config.json](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)，Hugging Face，2026-12 查阅
- Moonshot AI，[Kimi-Linear-48B-A3B-Instruct config.json](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)，Hugging Face，2026-12 查阅
- Kimi Team，[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)，arXiv 2510.26692，2025-10（摘要的 75% 与 6 倍，第 6.3 节加速归因，图 7(b)），2026-12 查阅
- MiniMax，[MiniMax-Text-01 config.json](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) 与 [MiniMax-01 技术报告](https://arxiv.org/abs/2501.08313)，arXiv 2501.08313，2025-01（第 2 节架构），2026-12 查阅
- DeepSeek-AI，[DeepSeek-V3.2 技术报告](https://arxiv.org/abs/2512.02556)，arXiv 2512.02556，2025-12（第 2.1 节 DSA）与 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)，2026-12 查阅
- Hugging Face transformers 源码，[`modeling_qwen3_next.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modeling_qwen3_next.py)（`conv_dim`、`recurrent_state_shape`、FP32 递推），main 分支，2026-12 查阅
- Qwen 团队，[Qwen3-8B 模型卡与 config.json](https://huggingface.co/Qwen/Qwen3-8B)，Hugging Face，2026-11 查阅
- NVIDIA，[H100 Tensor Core GPU 产品页](https://www.nvidia.com/en-us/data-center/h100/)，2026-11 查阅
