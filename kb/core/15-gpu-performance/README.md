# GPU 与性能基础

> 层级：通用层 · 预计 170 分钟 · 题目：[questions.md](questions.md)
> 前置：[core/01 LLM 与 Transformer 基础](../01-llm-foundations/README.md)（每 token 前向约 2N FLOPs、注意力的形状）
> 后续：[inference/01 KV Cache 与显存估算](../../tracks/inference/01-kv-cache-memory/README.md)、[inference/02 批处理与 PD 分离](../../tracks/inference/02-batching-pd/README.md)、[training/07 训练框架、并行与显存](../../tracks/training/07-training-systems/README.md)

## 1 这一章解决什么问题

面试里问到推理和训练的性能，问题最后都落到三笔账上：一个算子的时间是被算力卡住还是被显存带宽卡住；一个数用几位存、能表示多大多小；多张卡之间要传多少字节、走哪条链路。答不出这三笔账，就只能背结论，比如“Decode 受带宽限制”“BF16 不用 loss scaling”“TP 不要跨机”，追问一层就接不住。

这一章是这三笔账的公共底座。推理和训练各章用到时会链接回来：

- [inference/01](../../tracks/inference/01-kv-cache-memory/README.md) 和 [inference/02](../../tracks/inference/02-batching-pd/README.md) 用算术强度推 Decode 和 Prefill 的瓶颈；
- [inference/04](../../tracks/inference/04-quantization/README.md) 用 FP8、INT4 改变每元素的字节数；
- [training/07](../../tracks/training/07-training-systems/README.md) 用 ring all-reduce 的通信量推 ZeRO 和张量并行的代价，用混合精度的规则讲 FP32 主权重和 loss scaling。

学完你应该能：

- 说出 GPU 从寄存器到 HBM 每一层的容量量级，解释为什么“少读写 HBM”是大多数优化的目标；
- 写出 roofline 的定义，算出 H100 的拐点，判断一个算子受算力还是受带宽限制；
- 推出矩阵乘的算术强度随形状怎么变，算出线性层要多少 token 才能越过拐点；
- 从位布局推出 FP32、FP16、BF16、FP8 E4M3、E5M2 的最大值、最小值和精度，说清 E4M3 的最大值为什么是 448；
- 写出 all-reduce、all-gather、reduce-scatter、all-to-all 每卡的发送量，用 α-β 模型比较 ring 和 tree，说出 NCCL 做了什么；
- 用 HBM 读写次数解释 FlashAttention 为什么更快，写出它的 IO 复杂度；
- 现场估算：一次通信要多久，一个模型要几张卡。

**本章符号**（后文沿用）：

| 符号 | 含义 |
|---|---|
| F | 峰值算力，FLOP/s |
| BW | 显存带宽（HBM ↔ 芯片），B/s |
| I | 算术强度：一次运算的 FLOPs / 它读写 HBM 的字节数，FLOP/B |
| R | 拐点（ridge point）= F / BW |
| s | 每个元素的字节数：FP32 为 4，BF16/FP16 为 2，FP8 为 1 |
| m, n, k | 矩阵乘 C[m,n] = A[m,k] · B[k,n] 的三个维度 |
| h | 隐藏维度 |
| N_g | 参与通信的 GPU（rank）数 |
| D | 每个 rank 上参与通信的数据量，字节 |
| α, β | 通信模型里每一步的固定延迟（秒）和链路带宽（B/s） |
| N, d, M | FlashAttention 一节专用：序列长度、头维度、片上 SRAM 能放的元素数 |

## 2 存储层级与 roofline

### 2.1 H100 的存储层级

![H100 的存储层级（寄存器、L1/共享内存、L2、HBM3）和 roofline：拐点约 295 FLOP/B](assets/gpu-roofline.svg)

GPU 的计算单元在 SM（streaming multiprocessor）里。数据从 HBM 进来，经过 L2，进到每个 SM 的 L1/共享内存，再进寄存器参与计算。越靠近计算单元越快、越小。

H100 SXM5 的各层容量（NVIDIA Hopper 架构博客和 H100 产品页，2026-11 查阅）：

| 层 | 位置 | 容量 | 带宽 |
|---|---|---|---|
| 寄存器 | 每个 SM | 256 KB / SM，全卡 33,792 KB | 博客未给 |
| L1 / 共享内存 | 每个 SM | 合计 256 KB / SM，其中共享内存最多配置 228 KB | 博客未给 |
| L2 | 全卡共享 | 50 MB | 博客未给 |
| HBM3 | 片外 | 80 GB | 3.35 TB/s（产品页） |

H100 SXM5 有 132 个 SM。寄存器、L1/共享内存、L2 加起来约 116 MiB，HBM 是它的约 660 倍（第 2.7 节代码核对）。

片上存储的带宽 NVIDIA 没有在这两份资料里给出，本章不写 H100 的数字。FlashAttention 论文第 2.1 节给过 A100 的量级：HBM 40–80 GB、1.5–2.0 TB/s；每个 SM 192 KB 片上 SRAM，共 108 个 SM，带宽“估计约 19 TB/s”。所以片上 SRAM 比 HBM 快一个数量级，容量小好几个数量级。延迟的量级同样查不到一手出处，本章不写具体纳秒数。

这张表推出的结论是：**一个 kernel 的输入、输出、中间结果，只要落到 HBM，就要按 3.35 TB/s 付时间；留在寄存器和共享内存里，几乎不花时间。** 后面的 roofline、kernel 融合、FlashAttention 都是这一条的推论。

### 2.2 roofline 的定义

Williams、Waterman、Patterson 的 roofline 模型（技术报告 UCB/EECS-2008-134，2008-10；正式版发在 CACM，2009）把一个 kernel 的性能上界写成：

```text
可达性能 = min( 峰值算力 F ,  峰值内存带宽 BW × 算术强度 I )
```

两个量的定义：

- **算术强度 I**：每读写 1 字节内存做多少次浮点运算，I = FLOPs / 字节。原文叫 operational intensity，并特意说明字节数是经过 cache 过滤后真正到达主存（DRAM）的流量，不是处理器到 cache 的流量。GPU 上对应的就是 HBM 读写的字节数。
- **拐点 R**：两条线的交点，横坐标 R = F / BW。原文的说法是“达到峰值性能所需的最小算术强度”。

画在双对数坐标上，横轴 I，纵轴可达性能：I < R 时是一条斜线，性能 = BW · I，叫**受带宽限制**（memory-bound）；I ≥ R 时是一条水平线，性能 = F，叫**受算力限制**（compute-bound）。

换成时间更直观。一个 kernel 有 W 次运算、Q 字节 HBM 读写，假设计算和访存完全重叠：

```text
t ≥ max( W / F ,  Q / BW )
```

W / F 大就是算力受限，Q / BW 大就是带宽受限。两者相等的条件是 W / Q = F / BW，也就是 I = R。

roofline 只是上界。实际性能还会被很多“天花板”压低：没用上 Tensor Core、访存不合并、并行度不够、kernel 启动开销。原文第 4 节把这些画成 roofline 下面的几条横线和斜线。面试里用 roofline 时要说清：它告诉你瓶颈在哪一侧，不告诉你能跑到多少。

### 2.3 H100 的拐点：约 295 FLOP/B

H100 SXM 产品页的 BF16 Tensor Core 是 1,979 TFLOPS，脚注写明 with sparsity（2:4 结构化稀疏）；稠密约一半，990 TFLOPS。显存带宽 3.35 TB/s。

```text
R = 990e12 / 3.35e12 ≈ 295.5 FLOP/B
```

这和 [inference/02 第 4.1 节](../../tracks/inference/02-batching-pd/README.md#41-算术强度从一步的账推出瓶颈)用的是同一组数。那一节用这个拐点推出：Prefill 2,000 token 的强度约 1,012（h = 4096，按第 2.4 节的公式算上激活读写；只算权重时约 2,000），在拐点右边，受算力限制，下界约 33 ms；Decode batch=1 的强度约 1，受带宽限制，下界约 4.9 ms。

两个口径要注意：

- **稠密还是稀疏**。拿 1,979 去算拐点会得到约 591，是稠密时的两倍。普通模型没有 2:4 稀疏，要用稠密的数。
- **FP8 的拐点翻倍**。产品页 FP8 Tensor Core 是 3,958（带稀疏），稠密约 1,979，拐点约 591。但 FP8 的权重每元素只有 1 字节，同一个线性层的强度也翻倍。两者一抵，按 token 数算的拐点不变（第 2.7 节代码核对）。

### 2.4 矩阵乘的算术强度随形状怎么变

C[m,n] = A[m,k] · B[k,n]：

```text
FLOPs = 2·m·n·k                        （每个输出元素 k 次乘加）
字节  = s·(m·k + k·n + m·n)            （A、B 各读一次，C 写一次；假设片上复用完美）
I     = 2mnk / ( s·(mk + kn + mn) )
```

两种极端形状：

1. **方阵 m = n = k**：I = 2n³ / (3s·n²) = 2n / (3s)。BF16 时 I = n/3。n = 256 时约 85，低于拐点；n = 1024 时约 341，越过拐点。方阵越大，强度越高。
2. **瘦矩阵，m 远小于 k = n = h**（m 个 token 乘一个 h×h 的权重）：

```text
I = 2·m·h² / ( s·(2mh + h²) ) = (2/s) · m·h / (2m + h)
m ≪ h 时：I ≈ 2m / s，BF16 下 I ≈ m
```

所以线性层的强度约等于这一步处理的 token 数。这就是 Decode batch=1 强度约 1、batch=64 强度约 62 的来历。

要越过拐点需要多少 token？解 I ≥ R（BF16）：

```text
m·h / (2m + h) ≥ R   ⇒   m ≥ R·h / (h − 2R)
```

h = 4096 时 m ≥ 345.4，取整 346；h = 8192 时 319。比只看权重时的约 295 多，因为激活的读写也算进了字节数。h 越大，激活占比越小，越接近 295（推导，第 2.7 节代码核对）。

这里的 I 是理想复用下的上界。真实 kernel 把矩阵切成 tile，每个 tile 从 HBM 读进共享内存，tile 太小时同一块数据要读好几遍，实际字节数比 s·(mk + kn + mn) 多，强度更低。

### 2.5 什么时候受算力限制，什么时候受带宽限制

| 算子 | 强度量级 | H100 上 | 说明 |
|---|---|---|---|
| 大矩阵乘（Prefill、训练里的线性层） | 数百到数千 | 算力受限 | token 数大于约 350 时越过拐点 |
| 小 batch 的线性层（Decode） | ≈ batch 大小 | 带宽受限 | 每步要读一遍全部权重 |
| Decode 注意力 | ≈ n_h / n_kv，个位数 | 带宽受限 | 每条序列读自己的 KV，加 batch 不摊薄，见 [inference/01 第 2.3 节](../../tracks/inference/01-kv-cache-memory/README.md#23-每步读写多少字节为什么-decode-受带宽限制) |
| 逐元素算子（激活函数、残差加、dropout） | < 1 | 带宽受限 | 每个元素一两次运算，读写 2s 字节 |
| 归约类（softmax、LayerNorm、RMSNorm） | 约 1 | 带宽受限 | 每个元素几次运算 |
| 不融合的标准注意力 | 几十 | 带宽受限 | S、P 两个 N×N 矩阵要写回 HBM 再读出来，见第 5 节 |

训练和 Prefill 的总时间大部分花在矩阵乘上，所以主要受算力限制；但逐元素和归约算子的数量多，每个都受带宽限制，不处理的话会占掉可观的时间。Decode 几乎全程受带宽限制。

### 2.6 kernel 融合：省掉的是 HBM 往返

一个 kernel 从 HBM 读输入，算完写回 HBM。连着三个逐元素算子（比如 bias 加、GeLU、dropout），分开跑就是三次“读一遍、写一遍”；融合成一个 kernel，中间结果留在寄存器里，只剩一次。

以 8K token × hidden 4096 的 BF16 激活为例（推导，第 2.7 节代码核对）：

```text
一次读写：2 × 8192 × 4096 × 2 B ≈ 134 MB
不融合，3 个 kernel：3 × 134 MB / 3.35 TB/s ≈ 120 µs
融合成 1 个 kernel：     134 MB / 3.35 TB/s ≈ 40 µs
三个算子的运算量约 3 × 8192 × 4096 ≈ 1e8 FLOP，按 990 TFLOPS 只要约 0.1 µs
```

融合后强度仍然小于 1，时间只取决于字节数；运算量本身可以忽略。所以逐元素算子的优化目标只有一个：少读写 HBM。

融合的边界也由这一条决定。矩阵乘后面接逐元素算子（epilogue 融合）几乎是白赚，因为输出 tile 本来就在寄存器里。两个矩阵乘之间夹一个需要整行信息的归约（比如 softmax），就没法简单融合：要等整行算完才知道最大值和归一化分母。FlashAttention 用在线 softmax 解决的正是这个问题（第 5 节）。

### 2.7 实现：roofline、矩阵乘强度和融合的账

下面的代码按 H100 SXM 的标称值核对上文的数字：存储层级的容量比、拐点、方阵和瘦矩阵的强度、越过拐点需要的 token 数、逐元素算子融合前后的时间，以及 FP8 下拐点和强度一起翻倍。

```python
# 硬件取 H100 SXM 官方标称值（产品页，2026-11 查阅）
PEAK = 990e12          # 稠密 BF16 Tensor Core，FLOP/s（标称 1,979 带稀疏，取一半）
BW = 3.35e12           # HBM3 带宽，B/s
RIDGE = PEAK / BW      # roofline 拐点的横坐标，FLOP/B


def attainable(I, peak=PEAK, bw=BW):
    """Williams 等的 roofline：可达性能 = min(峰值算力, 带宽 × 算术强度)。"""
    return min(peak, bw * I)


def gemm(m, n, k, s=2):
    """C[m,n] = A[m,k] @ B[k,n]，每个元素 s 字节。A、B 各读一次，C 写一次（理想复用）。"""
    flops = 2 * m * n * k
    nbytes = s * (m * k + k * n + m * n)
    return flops, nbytes, flops / nbytes


# 0) 片上和片外的容量差：132 个 SM，每 SM 寄存器 256 KB、L1/共享内存 256 KB（Hopper 架构博客）
SM, KB = 132, 1024
on_chip = SM * (256 + 256) * KB + 50 * 2 ** 20           # 寄存器 + L1/共享内存 + 50 MB L2
assert SM * 256 == 33_792                                 # 全卡寄存器 33,792 KB，和博客一致
assert round(on_chip / 2 ** 20) == 116 and round(80e9 / on_chip) == 658   # HBM 是片上总量的约 660 倍

# 1) 拐点：990 / 3.35 ≈ 295.5 FLOP/B；拐点两侧分别受带宽、受算力限制
assert round(RIDGE, 1) == 295.5
assert attainable(1) == BW and attainable(RIDGE * 2) == PEAK
assert abs(attainable(100) / PEAK - 100 / RIDGE) < 1e-12       # 强度 100 时只能用到 34% 的算力

# 2) 方阵乘法：I = n/3，随尺寸线性增长
for n in (256, 1024, 4096):
    assert abs(gemm(n, n, n)[2] - n / 3) < 1e-9
assert gemm(256, 256, 256)[2] < RIDGE < gemm(1024, 1024, 1024)[2]

# 3) 线性层：m 个 token 乘 [k, n] 的权重。m 远小于 k、n 时 I ≈ m
h = 4096
I_b1 = gemm(1, h, h)[2]
I_b64 = gemm(64, h, h)[2]
assert 0.99 < I_b1 < 1.0 and round(I_b64, 1) == 62.1
# 要越过拐点需要多少 token：算上激活读写，比 295 多
m_ridge = next(m for m in range(1, 5000) if gemm(m, h, h)[2] >= RIDGE)
assert m_ridge == 346                                       # 解析解 m ≥ R·h / (h − 2R) ≈ 345.4
m_ridge_8k = next(m for m in range(1, 5000) if gemm(m, 2 * h, 2 * h)[2] >= RIDGE)
assert m_ridge_8k == 319

# 4) 逐元素算子：每个元素几次运算，读写 4 字节，I 远小于 1
n_elem = 8192 * 4096                          # 8K token × hidden 4096 的激活
one_op = 2 * n_elem * 2                       # 读一遍、写一遍，BF16
unfused = 3 * one_op                          # 三个逐元素算子各跑一个 kernel
fused = one_op                                # 融合成一个 kernel：中间结果留在寄存器
assert round(unfused / BW * 1e6) == 120 and round(fused / BW * 1e6) == 40   # 微秒
flops_elem = 3 * n_elem                       # 三个算子各约 1 次运算
assert flops_elem / fused < 1                 # 融合后 I 仍 < 1：时间只取决于字节数
assert flops_elem / PEAK * 1e6 < 0.2          # 算力只要 0.1 微秒，差了两个数量级以上

# 5) FP8：峰值翻倍（产品页 3,958 带稀疏，稠密约 1,979），拐点也翻倍；
#    但权重每元素 1 字节，线性层的强度也翻倍，按 token 数算的拐点不变
PEAK_FP8 = 1979e12
assert round(PEAK_FP8 / BW) == 591
I_fp8 = gemm(1, h, h, s=1)[2]
assert abs(I_fp8 - 2 * I_b1) < 1e-9
m_ridge_fp8 = next(m for m in range(1, 5000) if gemm(m, h, h, s=1)[2] >= PEAK_FP8 / BW)
assert m_ridge_fp8 == m_ridge

print(f"on-chip {on_chip / 2 ** 20:.0f} MiB; ridge {RIDGE:.1f} FLOP/B; I(1x4096x4096)={I_b1:.3f}; I(64)={I_b64:.1f}; "
      f"m_ridge={m_ridge} (h=4096), {m_ridge_8k} (h=8192); "
      f"elementwise unfused {unfused / BW * 1e6:.0f} us, fused {fused / BW * 1e6:.0f} us")
```

运行输出：

```text
on-chip 116 MiB; ridge 295.5 FLOP/B; I(1x4096x4096)=1.000; I(64)=62.1; m_ridge=346 (h=4096), 319 (h=8192); elementwise unfused 120 us, fused 40 us
```

对应正文：片上合计约 116 MiB；拐点 295.5 FLOP/B；1 个 token 乘 4096×4096 的权重，强度约 1；64 个 token 时约 62.1；越过拐点要 346 个 token（h = 4096）或 319 个（h = 8192）；三个逐元素算子不融合 120 µs，融合后 40 µs。

### 2.8 Blackwell：B200 与 GB200 的数字

NVIDIA 的 Blackwell 页面只给整机（HGX B200、DGX B200，8 卡）或超级芯片（GB200 = 1 个 Grace CPU + 2 个 Blackwell GPU）的数字，没有单卡表。下表按 GPU 数除下来，并把稀疏换成稠密。三份页面的脚注（2026-12 查阅）：

- HGX B200 页：FP4 一行写“稀疏 | 稠密”两个数；FP8、FP16/BF16 只写稀疏，脚注说稠密是一半。
- GB200 NVL72 页：NVFP4 写“稀疏 | 稠密”；其余 Tensor Core 行写稀疏，稠密是一半。
- DGX B200 页：8 卡显存合计 1,440 GB、HBM3e 带宽合计 64 TB/s。

| 每 GPU，稠密 | H100 SXM | B200（HGX / DGX B200 ÷ 8） | GB200 里的 Blackwell（超级芯片 ÷ 2） |
|---|---|---|---|
| BF16 Tensor Core | 990 TFLOPS | 36 ÷ 2 ÷ 8 = 2.25 PFLOPS | 10 ÷ 2 ÷ 2 = 2.5 PFLOPS |
| FP8 Tensor Core | 1,979 TFLOPS | 72 ÷ 2 ÷ 8 = 4.5 PFLOPS | 20 ÷ 2 ÷ 2 = 5 PFLOPS |
| FP4 Tensor Core | 不支持（产品页最低到 FP8、INT8） | 72 ÷ 8 = 9 PFLOPS（稀疏 18） | 20 ÷ 2 = 10 PFLOPS（稀疏 20） |
| 显存 | 80 GB HBM3 | 1,440 ÷ 8 = 180 GB HBM3e | 372 ÷ 2 = 186 GB HBM3E |
| 显存带宽 | 3.35 TB/s | 64 ÷ 8 = 8 TB/s | 16 ÷ 2 = 8 TB/s |
| NVLink（双向合计） | 900 GB/s | 1.8 TB/s | 1.8 TB/s |
| BF16 拐点 | 295.5 FLOP/B | 281 FLOP/B | 312 FLOP/B |

读这张表的几点：

- **B200 和 GB200 的每 GPU 算力不一样**。两份页面给的是不同系统，GB200 的数略高。本章不推测原因（页面没写），算哪套系统就用哪份页面的数。HGX B200 页没有列显存带宽，带宽取 DGX B200 页。
- **BF16 拐点和 H100 同量级**。算力约 2.27 倍，带宽约 2.39 倍，拐点从 295.5 变成约 281。所以第 2.4、2.5 节的结论（线性层要几百个 token 才受算力限制）在 Blackwell 上照样成立。Decode 仍受带宽限制，只是带宽大了约 2.4 倍：70B BF16 一步读权重的下界从 41.8 ms 降到 17.5 ms。41.8 ms 是按单卡带宽读完 140 GB 权重的时间，而 H100 单卡只有 80 GB，放不下这些权重，实际要至少 2 卡张量并行；每卡只读自己那份，下界按卡数缩短，另加通信。B200 单卡 180 GB，放得下。
- **FP4 的拐点是 BF16 的 4 倍**。FP4 稠密 9 PFLOPS，拐点约 1,125 FLOP/B（BF16 约 281）；但权重每元素只有半字节，线性层的强度也乘 4。和第 2.3 节 FP8 的情况一样，按 token 数算的拐点几乎不变（h = 4096 时都是 327 个 token）。
- **稀疏和稠密别混**。FP4 那一行官方同时给了两个数，其余行只给稀疏。拿 18 PFLOPS 去算拐点和 MFU，会错一倍。
- **NVLink 5 的 1.8 TB/s 是双向合计**。2024-03-18 的 Blackwell 发布新闻稿原话是“每 GPU 1.8TB/s bidirectional throughput”，18 条链路，所以每方向 900 GB/s、每条每方向 50 GB/s。H100 的 900 GB/s 也是双向合计（第 4.3 节），每方向 450 GB/s。Blackwell 每方向的 900 GB/s 和 Hopper 双向合计的 900 GB/s 数字相同、口径不同，比较时要对齐。

FP4 的元素是 E2M1，块缩放的两种做法（NVFP4、MXFP4）见第 3.1 节表格和 [inference/04 第 4.4 节](../../tracks/inference/04-quantization/README.md#44-fp4nvfp4-与-mxfp4)。

```python
import numpy as np

# Blackwell 的每 GPU 数字：官方页面只给整机或超级芯片，这里按 GPU 数除下来（2026-12 查阅）
P, T, G = 1e15, 1e12, 1e9

# HGX B200 页（8 卡整机）：FP4 144 | 72 PFLOPS（稀疏 | 稠密），FP8 72、BF16 36 PFLOPS（稀疏，稠密为一半）
hgx = {"fp4": (144 * P, 72 * P), "fp8": 72 * P, "bf16": 36 * P}
b200 = {"fp4_dense": hgx["fp4"][1] / 8, "fp8_dense": hgx["fp8"] / 2 / 8, "bf16_dense": hgx["bf16"] / 2 / 8}
assert b200 == {"fp4_dense": 9 * P, "fp8_dense": 4.5 * P, "bf16_dense": 2.25 * P}
# DGX B200 页：8 卡共 1,440 GB、64 TB/s HBM3e
b200_mem, b200_bw = 1440 * G / 8, 64 * T / 8
assert b200_mem == 180 * G and b200_bw == 8 * T

# GB200 NVL72 页，一个超级芯片 = 1 Grace + 2 Blackwell：NVFP4 40 | 20 PFLOPS，FP8 20、BF16 10 PFLOPS（稀疏），372 GB，16 TB/s
gb200 = {"fp4_dense": 20 * P / 2, "fp8_dense": 20 * P / 2 / 2, "bf16_dense": 10 * P / 2 / 2}
assert gb200 == {"fp4_dense": 10 * P, "fp8_dense": 5 * P, "bf16_dense": 2.5 * P}
gb200_mem, gb200_bw = 372 * G / 2, 16 * T / 2
assert gb200_mem == 186 * G and gb200_bw == 8 * T
assert 576 * T / 72 == gb200_bw                      # 整柜 576 TB/s ÷ 72 卡，和超级芯片的数对得上

# 拐点：稠密算力 / 带宽
h100 = 990e12 / 3.35e12
ridge = {k: v / b200_bw for k, v in b200.items()}
assert round(h100, 1) == 295.5 and round(ridge["bf16_dense"]) == 281 and round(gb200["bf16_dense"] / gb200_bw) == 312
assert round(ridge["fp8_dense"]) == 562 and round(ridge["fp4_dense"]) == 1125
# BF16 下拐点和 H100 同量级：算力约 2.3 倍，带宽约 2.4 倍
assert round(b200["bf16_dense"] / 990e12, 2) == 2.27 and round(b200_bw / 3.35e12, 2) == 2.39

# 线性层越过拐点要多少 token（第 2.7 节的 gemm，h = 4096）：BF16 和 FP4 各自的拐点
def gemm_I(m, h, s):
    return 2 * m * h * h / (s * (m * h + h * h + m * h))

m_bf16 = next(m for m in range(1, 10_000) if gemm_I(m, 4096, 2) >= ridge["bf16_dense"])
m_fp4 = next(m for m in range(1, 10_000) if gemm_I(m, 4096, 0.5) >= ridge["fp4_dense"])
assert (m_bf16, m_fp4) == (327, 327)               # FP4 算力是 BF16 的 4 倍、字节是 1/4，按 token 数算的拐点几乎不变

# NVLink 5：新闻稿“每 GPU 1.8 TB/s 双向”，18 条链路 → 每方向 900 GB/s，每条每方向 50 GB/s
nvl5 = 1800 * G
assert nvl5 / 2 == 900 * G and nvl5 / 2 / 18 == 50 * G
assert round(72 * nvl5 / T) == 130                   # NVL72 的 130 TB/s 是 72 卡 × 1.8 TB/s 的合计
# PCIe Gen5：Hopper 博客“128 GB/s 合计，每方向 64 GB/s”
assert 128 * G / 2 == 64 * G

# 70B 模型 BF16 的 Decode 下界：一步读一遍权重
w = 70e9 * 2
assert round(w / 3.35e12 * 1e3, 1) == 41.8 and round(w / b200_bw * 1e3, 1) == 17.5
# E2M1（FP4 元素）：偏置 1，没有 inf、NaN；全部非负值 0, 0.5, 1, 1.5, 2, 3, 4, 6
e2m1 = sorted({(m / 2 * 2.0 ** 0 if e == 0 else (1 + m / 2) * 2.0 ** (e - 1)) for e in range(4) for m in range(2)})
assert e2m1 == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
assert max(e2m1) == 6 and min(v for v in e2m1 if v > 0) == 0.5
assert int(np.ceil(np.log2(6 / 0.5))) == 4                # 跨度只有 4 个 binade，所以每 16 或 32 个元素就要一个缩放
print(f"ridge H100 {h100:.0f}, B200 bf16 {ridge['bf16_dense']:.0f} fp8 {ridge['fp8_dense']:.0f} fp4 {ridge['fp4_dense']:.0f}, "
      f"GB200 bf16 {gb200['bf16_dense'] / gb200_bw:.0f}; m_ridge {m_bf16}")
```

运行输出：

```text
ridge H100 296, B200 bf16 281 fp8 562 fp4 1125, GB200 bf16 312; m_ridge 327
```

## 3 数值格式：位布局、范围与精度

### 3.1 从位布局推出范围和精度

一个二进制浮点数由符号位、E 位指数、M 位尾数组成。偏置 bias = 2^(E−1) − 1。

```text
正规数（指数字段 e 不全 0）：   (−1)^sign × 2^(e − bias) × (1 + 尾数 / 2^M)
次正规数（e = 0）：             (−1)^sign × 2^(1 − bias) × (尾数 / 2^M)   （没有隐含的 1）
```

由此直接推出：

- **最小正规数** = 2^(1 − bias)；
- **最小次正规数** = 2^(1 − bias − M)；
- **1 附近的间隔** = 2^(−M)，就近舍入的相对误差上限是一半，2^(−M−1)；
- **最大值** = 指数取最大可用值、尾数取最大可用值时的数。IEEE 规则下指数全 1 留给 inf 和 NaN，最大可用指数是 2^E − 2。

指数位数决定范围，尾数位数决定精度。五种格式（FP8 两行来自 Micikevicius 等论文 Table 1；FP16 与 numpy 的 `finfo` 一致；第 3.5 节代码逐项核对）：

| 格式 | 符号, 指数, 尾数 | 偏置 | 最大值 | 最小正规数 | 最小次正规数 | 1 附近间隔 | 跨度（binade） |
|---|---|---|---|---|---|---|---|
| FP32 | 1, 8, 23 | 127 | ≈ 3.40e38 | 2⁻¹²⁶ ≈ 1.18e−38 | 2⁻¹⁴⁹ | 2⁻²³ | — |
| BF16 | 1, 8, 7 | 127 | ≈ 3.39e38 | 2⁻¹²⁶ | 2⁻¹³³ | 2⁻⁷ | — |
| FP16 | 1, 5, 10 | 15 | 65504 | 2⁻¹⁴ | 2⁻²⁴ | 2⁻¹⁰ | 40 |
| FP8 E5M2 | 1, 5, 2 | 15 | 57344 = 1.75 × 2¹⁵ | 2⁻¹⁴ | 2⁻¹⁶ | 2⁻² | 32 |
| FP8 E4M3 | 1, 4, 3 | 7 | 448 = 1.75 × 2⁸ | 2⁻⁶ | 2⁻⁹ | 2⁻³ | 18 |
| FP4 E2M1 | 1, 2, 1 | 1 | 6 = 1.5 × 2² | 1 | 0.5 | 2⁻¹ | 4 |

跨度是从最小次正规数到最大值跨几个 2 的幂，FP8 论文用这个口径说 E5M2 有 32 个 binade、E4M3 有 18 个。

FP4 E2M1 一行来自 OCP MX 规范 v1.0（2023-09）第 5.3.3 节 Table 5：没有 inf，也没有 NaN，上溢饱和到 ±6；全部非负值只有 0、0.5、1、1.5、2、3、4、6 八个（第 2.8 节代码核对）。跨度只有 4 个 binade，一张量共用一个缩放根本不够，所以 FP4 总是每 16 或 32 个元素配一个缩放，见 [inference/04 第 4.4 节](../../tracks/inference/04-quantization/README.md#44-fp4nvfp4-与-mxfp4)。Hopper 没有 FP4 Tensor Core，Blackwell 才有（第 2.8 节）。

两组关系值得记住：

- **BF16 是截短的 FP32**：指数一样是 8 位，范围相同；尾数从 23 位截到 7 位。FP32 转 BF16 只要舍掉低 16 位，正规数范围内直接截断不会上溢或下溢；但常用的是就近舍入，BF16 最大值约 3.39×10³⁸，不小于约 3.396×10³⁸ 的有限 FP32 值会进位成 inf。
- **E5M2 是截短的 FP16**：指数一样是 5 位，最小正规数都是 2⁻¹⁴；尾数从 10 位截到 2 位。论文第 3.1 节说这让 E5M2 和 FP16 之间的转换很直接。

### 3.2 E4M3 的最大值为什么是 448

按 IEEE 规则，E4M3 的指数全 1（1111）要留给 inf 和 NaN，最大可用指数是 1110，减偏置 7 得 7，最大值是 1.875 × 2⁷ = 240。

FP8 论文对 E4M3 不按 IEEE 规则：不表示 inf，NaN 只保留尾数全 1 一种（S.1111.111）。指数 1111 的另外 7 个尾数编码拿来表示正规数：

```text
1.000 × 2⁸ = 256，1.001 × 2⁸ = 288，…，1.110 × 2⁸ = 448
```

论文原话是多出了 256、288、320、352、384、416、448 七个值，跨度从 17 个 binade 扩到 18 个。论文还说过，如果 ±0 和 ±NaN 各只保留一种，还能多出 480，但那会破坏 IEEE 格式“正负对称、可以用整数比较排序”的性质，所以没有这样做。

E5M2 保留了 IEEE 规则：±inf，以及指数全 1、尾数非 0 的 6 个 NaN 编码。

后果：E4M3 没有 inf，上溢只能**饱和**到 ±448（或者转成 NaN，取决于转换模式）。论文第 2 节的说法是，上溢的值饱和到最大可表示值；FP32 的 inf 和 NaN 转到 E4M3 都变成 NaN。

### 3.3 FP8 为什么必须带缩放

E4M3 的最小正规数是 2⁻⁶ ≈ 0.0156，最小次正规数 2⁻⁹ ≈ 0.002。量级在 1e−4 的梯度直接转 E4M3，会全部变成 0（第 3.5 节代码：10,000 个标准差 1e−4 的数，全部下溢）。

论文第 2 节的做法：转 FP8 之前先乘一个缩放因子，让张量的最大绝对值接近格式的最大值；用完再乘缩放因子的倒数还原。矩阵乘里还原只在每个点积结束时做一次，摊到许多次乘加上，代价可以忽略。缩放因子按张量取（per-tensor），有的网络还必须这样做，因为 FP8 的范围盖不住所有张量的重要值。

论文同时给出两条用法：

- **E4M3 用于权重和激活，E5M2 用于梯度**。前向需要精度，梯度需要范围。有的网络只用一种也能训，但有的网络两种都要。
- **上溢时不要像 FP16 那样跳步**。FP16 的动态 loss scaling 靠“上溢就跳过这一步、缩小 scale”工作；FP8 范围窄得多，上溢频繁，照搬会跳过太多步。所以 FP8 用饱和，而缩放因子按统计量选。

第 3.5 节代码在正规区间里核对：E4M3 的平均相对误差约 2.3%，E5M2 约 4.5%，多一位尾数误差约减半。

### 3.4 训练和推理里用到这些格式的地方

- **混合精度训练**：FP32 主权重、loss scaling、BF16 为什么通常不用 loss scaling，见 [training/07 第 6 节](../../tracks/training/07-training-systems/README.md#6-混合精度)。一句话：BF16 的范围和 FP32 一样，小梯度不下溢；尾数只有 7 位，所以仍要 FP32 主权重。
- **推理量化**：FP8 权重和激活、FP8 KV，以及它们和 INT8、INT4 的区别，见 [inference/04 第 4 节](../../tracks/inference/04-quantization/README.md#4-量化什么在哪个阶段加速)。
- **累加精度**：FP8 论文说，FP8 输入的运算预期输出更高精度；Hopper 博客说 H100 的 FP8 矩阵乘用 FP16 或 FP32 累加。所以 FP8 省的是存储和读写，以及更快的乘法，累加器本身不是 8 位。

### 3.5 实现：从位布局枚举出每种格式

下面的代码按第 3.1 节的公式把每个编码解成实数，枚举出 FP16、E4M3、E5M2 的全部取值，再和 numpy、FP8 论文 Table 1 逐项对上。它还核对了：E4M3 按 IEEE 规则时最大只有 240；BF16 截断 FP32 后范围不变；两种 FP8 的舍入误差；不缩放时小数值的下溢，以及缩放后的还原误差。

```python
import numpy as np


def decode(bits, E, M, ieee_special=True):
    """把一个 1+E+M 位的编码解成实数。ieee_special=False 是 E4M3 的规则：没有 inf，只有尾数全 1 是 NaN。"""
    bias = 2 ** (E - 1) - 1
    sign = -1.0 if bits >> (E + M) else 1.0
    e = (bits >> M) & (2 ** E - 1)
    m = bits & (2 ** M - 1)
    if e == 2 ** E - 1:                                   # 指数全 1
        if ieee_special:
            return sign * np.inf if m == 0 else np.nan
        if m == 2 ** M - 1:
            return np.nan
    if e == 0:                                            # 次正规：没有隐含的 1，指数固定为 1 − bias
        return sign * m / 2 ** M * 2.0 ** (1 - bias)
    return sign * (1 + m / 2 ** M) * 2.0 ** (e - bias)


def table(E, M, ieee_special=True):
    vals = np.array([decode(b, E, M, ieee_special) for b in range(2 ** (1 + E + M))])
    pos = np.unique(vals[np.isfinite(vals) & (vals > 0)])
    bias = 2 ** (E - 1) - 1
    return {"max": pos.max(), "min_normal": 2.0 ** (1 - bias), "min_sub": pos.min(),
            "eps": 2.0 ** -M, "n_finite": int(np.isfinite(vals).sum()), "values": pos}


fp16 = table(5, 10)
e4m3 = table(4, 3, ieee_special=False)
e5m2 = table(5, 2)

# 1) 和 numpy 的 float16 对上：最大 65504，最小正规 2^-14，最小次正规 2^-24，1 附近间隔 2^-10
f = np.finfo(np.float16)
assert fp16["max"] == f.max == 65504 and fp16["min_normal"] == f.tiny == 2.0 ** -14
assert fp16["min_sub"] == 2.0 ** -24 and fp16["eps"] == f.eps

# 2) 和 FP8 论文 Table 1 对上
assert e4m3["max"] == 1.75 * 2 ** 8 == 448 and e4m3["min_normal"] == 2.0 ** -6 and e4m3["min_sub"] == 2.0 ** -9
assert e5m2["max"] == 1.75 * 2 ** 15 == 57344 and e5m2["min_normal"] == 2.0 ** -14 and e5m2["min_sub"] == 2.0 ** -16
# E4M3 把指数全 1 的 7 个编码拿来表示数，比 IEEE 规则多出 256..448；按 IEEE 规则最大只有 240
assert table(4, 3, ieee_special=True)["max"] == 240
assert sorted(v for v in e4m3["values"] if v > 240) == [256, 288, 320, 352, 384, 416, 448]
# 非有限编码：E4M3 只有 ±NaN 两个；E5M2 有 ±inf 和 6 个 NaN
assert 256 - e4m3["n_finite"] == 2 and 256 - e5m2["n_finite"] == 8

# 3) 动态范围：从最小次正规到最大值跨几个 2 的幂（论文叫 binade），E4M3 18 个，E5M2 32 个
rng_ = lambda t: int(np.ceil(np.log2(t["max"] / t["min_sub"])))
assert rng_(e4m3) == 18 and rng_(e5m2) == 32 and rng_(fp16) == 40
assert int(np.ceil(np.log2(240 / 2.0 ** -9))) == 17        # 按 IEEE 规则保留 inf 时只有 17 个

# 4) BF16 = FP32 截掉低 16 位：范围和 FP32 一样，1 附近间隔 2^-7
def to_bf16(x):
    """就近舍入到偶数（不处理 NaN），再把低 16 位清零。"""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


assert to_bf16(1 + 2 ** -8) == 1.0 and to_bf16(1 + 2 ** -7) == 1 + 2 ** -7
with np.errstate(over="ignore"):
    assert np.isfinite(to_bf16(3e38)) and np.isinf(np.float16(7e4))   # 同一个大数：BF16 放得下，FP16 上溢
assert to_bf16(1e-30) > 0 and np.float16(1e-30) == 0                # 同一个小数：BF16 放得下，FP16 下溢


# 5) 就近舍入到某个格式：相对误差上限是半个间隔 2^-(M+1)
def quantize(x, t, saturate=True):
    v = np.concatenate([-t["values"][::-1], [0.0], t["values"]])
    y = v[np.abs(x[:, None] - v[None, :]).argmin(1)]
    if not saturate:
        y = np.where(np.abs(x) > t["max"], np.sign(x) * np.inf, y)
    return y


rng = np.random.default_rng(0)
x = rng.normal(size=20_000)
x = x[np.abs(x) > 2 ** -6]                                # 只看两种格式都在正规区间的数
r4 = np.abs(quantize(x, e4m3) - x) / np.abs(x)
r5 = np.abs(quantize(x, e5m2) - x) / np.abs(x)
assert r4.max() <= 2 ** -4 + 1e-12 and r5.max() <= 2 ** -3 + 1e-12
assert round(r4.mean() / r5.mean(), 1) == 0.5             # E4M3 多一位尾数，平均误差约减半

# 6) 为什么 FP8 必须带缩放：值整体很小时，E4M3 直接下溢；先乘缩放因子再量化就保住了
g = rng.normal(scale=1e-4, size=10_000)                   # 类似梯度的小数值
assert (quantize(g, e4m3) == 0).all()                    # 不缩放：全部变成 0（都小于 2^-10）
scale = 448 / np.abs(g).max()                             # 让最大值对齐 448（论文第 2 节的做法）
back = quantize(g * scale, e4m3) / scale
assert np.abs(back - g).max() / np.abs(g).max() < 2 ** -4
assert (quantize(g, e5m2) == 0).mean() < (quantize(g, e4m3) == 0).mean()   # E5M2 范围宽，下溢少

for name, t in (("FP16", fp16), ("E4M3", e4m3), ("E5M2", e5m2)):
    print(name, "max", t["max"], "min_normal", t["min_normal"], "min_sub", t["min_sub"],
          "eps", t["eps"], "binades", rng_(t))
print("mean rel err E4M3", round(r4.mean(), 4), "E5M2", round(r5.mean(), 4),
      "| underflow without scale E4M3", (quantize(g, e4m3) == 0).mean(), "E5M2", (quantize(g, e5m2) == 0).mean())
```

运行输出：

```text
FP16 max 65504.0 min_normal 6.103515625e-05 min_sub 5.960464477539063e-08 eps 0.0009765625 binades 40
E4M3 max 448.0 min_normal 0.015625 min_sub 0.001953125 eps 0.125 binades 18
E5M2 max 57344.0 min_normal 6.103515625e-05 min_sub 1.52587890625e-05 eps 0.25 binades 32
mean rel err E4M3 0.0227 E5M2 0.0447 | underflow without scale E4M3 1.0 E5M2 0.0581
```

对应正文：E4M3 最大 448、最小正规 2⁻⁶ = 0.015625、最小次正规 2⁻⁹ ≈ 0.00195、跨度 18；E5M2 最大 57344、跨度 32；平均相对误差 E4M3 约 2.3%、E5M2 约 4.5%；标准差 1e−4 的数不缩放时 E4M3 全部下溢，E5M2 下溢约 5.8%。

## 4 多卡通信：原语、算法与链路

### 4.1 五个原语和每卡的发送量

N_g 个 rank，每个 rank 上有 D 字节：

| 原语 | 做完之后 | ring 实现时每 rank 发送 | 典型用途 |
|---|---|---|---|
| broadcast | 一个 rank 的数据复制到所有 rank | D（流水化后） | 初始化、权重下发 |
| reduce-scatter | 数据切成 N_g 块，rank r 拿到第 r 块的全局和 | (N_g − 1)/N_g · D | ZeRO 的梯度、序列并行 |
| all-gather | 每个 rank 原有一块，做完人人都有全部 | (N_g − 1)/N_g · D | ZeRO-3 / FSDP 收集参数 |
| all-reduce | 每个 rank 都拿到全局和 = reduce-scatter + all-gather | 2(N_g − 1)/N_g · D | 数据并行的梯度、张量并行的激活 |
| all-to-all | rank i 的第 j 块发给 rank j，按块转置 | (N_g − 1)/N_g · D | MoE 专家并行、序列和头之间的重排 |

reduce-scatter 和 all-gather 的 ring 推导、ZeRO 各级的 2Ψ 和 3Ψ，已经在 [training/07 第 3.1 节](../../tracks/training/07-training-systems/README.md#31-集合通信的通信量ring-all-reduce-每卡发-2n1n-倍数据)写过，第 4.2 节还有逐步模拟。本章只补三件事：步数和延迟、all-to-all、NCCL。

**all-to-all 的数据量和 all-reduce 的性质不同。** 每卡发送 (N_g − 1)/N_g · D 看起来和 reduce-scatter 一样，但 D 的含义不同。专家并行里，每个 token 要发给 top-k 个专家，D = token 数 × k × h × s，**随 top-k 线性增长**；dispatch 发出去、combine 收回来，一层前向两次。而且 all-to-all 的每一份数据都有确定的目的地，不能像 ring 那样把它摊成“每卡只发给下游”，跨机时每块数据都要过机间网络（第 6 节估算）。

### 4.2 ring 与 tree：步数决定延迟

用 α-β 模型估一次通信的时间：每一步有固定开销 α（启动、同步、链路延迟），数据部分按 字节数 / β 算。

**ring all-reduce**：reduce-scatter 走 N_g − 1 步，all-gather 再走 N_g − 1 步，每步传 D/N_g。

```text
t_ring = 2(N_g − 1)·α + 2(N_g − 1)/N_g · D/β
```

带宽项趋于 2D/β，和 N_g 几乎无关，这是 ring 适合大规模的原因；但延迟项和 N_g 成正比。

**二叉树 all-reduce**：先逐层归约到根，再逐层广播回来，共 2·log₂N_g 轮。

```text
不分块：  t_tree = 2·log₂N_g · (α + D/β)                 每轮整份 D 走一跳
流水化：  把 D 切成 c 块依次推进，t ≈ (2·log₂N_g + c)·α + 2D/β
```

不分块的树延迟项小，但带宽项是 2·log₂N_g · D/β，大消息时比 ring 慢好几倍。流水化以后带宽项降到约 2D/β，和 ring 接近，延迟项仍是对数级。

单棵二叉树的叶子只发不收、内部节点又收又发，链路用不满。NCCL 2.4 的做法是**双二叉树**：建两棵互补的树，一棵树的叶子是另一棵的内部节点，没有一个 rank 在两棵树里都是内部节点，每棵树各跑一半数据。NVIDIA 的博客（2019-02）说：ring 的延迟随 GPU 数线性增长，到几百张卡以上就扩展不动；双二叉树“保持满带宽、延迟是对数级”，在 Summit 上 24k 张 GPU 时比 ring 快至多 180 倍（博客报告）；ring 在带宽更高时 NCCL 会自动切回 ring。

第 4.5 节代码按 256 卡、每卡 50 GB/s、α = 5 µs（假设值）算了一遍：

| 消息大小 | ring | 不分块的树 | 流水化的树 |
|---|---|---|---|
| 1 MB | 2.59 ms | 0.40 ms | 0.44 ms |
| 1 GB | 42.4 ms | 320.1 ms | 40.4 ms |

1 MB 时 ring 的 2 × 255 × 5 µs = 2.55 ms 延迟占了绝大部分；树只有 2 × 8 × 5 µs = 80 µs。1 GB 时带宽项主导，不分块的树慢约 7.5 倍。结论：**小消息看步数，大消息看带宽项**。α 的真实值和链路、协议、软件栈都有关，这里只看趋势。

### 4.3 链路带宽的量级

| 链路 | 带宽 | 出处 |
|---|---|---|
| HBM3（单卡显存） | 3.35 TB/s | H100 产品页 |
| NVLink 4（Hopper，每 GPU） | 900 GB/s，18 条链路，每条每方向 25 GB/s | Hopper 架构博客、NVLink 产品页 |
| NVLink 5（Blackwell，每 GPU） | 1,800 GB/s 双向合计，18 条链路，每方向 900 GB/s | NVLink 产品页、Blackwell 发布新闻稿 |
| PCIe Gen5（每 GPU） | 128 GB/s 双向合计，每方向 64 GB/s | H100 产品页、Hopper 架构博客 |
| InfiniBand NDR（ConnectX-7 单端口） | 400 Gb/s | ConnectX-7 datasheet |

读这张表的三个坑：

- **NVLink 的 900 GB/s 是双向合计**。18 条 × 25 GB/s × 2 个方向 = 900 GB/s，每方向 450 GB/s。算 ring all-reduce 的时间要用单方向的 450。PCIe Gen5 同理：Hopper 架构博客写的是“128 GB/s 合计，每方向 64 GB/s”，估算 KV 换入换出时用 64。
- **IB 的单位是 bit**。400 Gb/s = 50 GB/s，每方向。DGX H100 用户手册写的是 8 张单端口 ConnectX-7 InfiniBand 卡，每张最高 400 Gb/s，也就是每张 GPU 配一个 400 Gb/s 端口。
- **机内和机间差约 9 倍**。450 GB/s 对 50 GB/s。张量并行每层都有 all-reduce、且在关键路径上，所以一般限制在一台机器的 NVLink 域里；数据并行和流水线并行通信少、能和计算重叠，才放到机间。

NVLink Switch 把一台机器里的 8 张 GPU 连成全互联，8 卡一个域（NVLink 产品页）。900 GB/s 是每张 GPU 的 NVLink 总带宽（双向合计，每方向 450 GB/s），不是“每对 GPU 各有 900 GB/s”。经过交换机，任意两张卡之间都能用满这份带宽；一张卡同时和其余 7 张通信时，7 个对端分这同一份 900 GB/s。Blackwell 的 NVL72 把域扩到 72 卡，页面写的 130 TB/s 是 72 × 1.8 TB/s 的合计。

### 4.4 NCCL 的角色

NCCL（NVIDIA Collective Communications Library）是 NVIDIA GPU 之间做集合通信的库，PyTorch 分布式的 `nccl` 后端就是调用它。官方文档的描述（2026-11 查阅）：

- **它只管 GPU 之间的通信原语，按拓扑选路**。文档原话说它“topology-aware”，并且“不是一个完整的并行编程框架”。支持 AllReduce、Broadcast、Reduce、AllGather、ReduceScatter、AlltoAll、Gather、Scatter，以及点对点的 send/recv。
- **链路**：机内和跨机都支持，走 PCIe、NVLink、InfiniBand Verbs 或 IP socket。
- **实现方式**：每个集合通信是一个 CUDA kernel，同时处理通信和计算（比如归约时的加法）；API 仿照 MPI，多一个 CUDA stream 参数，所以通信可以和别的 stream 上的计算重叠。
- **算法和协议自动选择**。`NCCL_ALGO` 可选 Ring、Tree、CollnetDirect、CollnetChain、NVLS、NVLSTree、PAT 等，默认不设，由 NCCL 按拓扑和架构选；NVLS 用 NVLink Switch 上的 SHARP 做交换机内归约。`NCCL_PROTO` 可选 LL、LL128、Simple，文档建议一般不要设，只在怀疑某个协议有 bug 时关掉它，并警告在不支持的平台上打开 LL128 可能导致数据损坏。
- **排查入口**：`NCCL_DEBUG=INFO` 打印初始化时选出的拓扑、通道和算法。

**怎么读 nccl-tests 的带宽**：nccl-tests 输出两个数。algbw = 数据量 S / 时间 t；busbw = algbw × 修正系数，all-reduce 的系数是 2(N_g − 1)/N_g，reduce-scatter、all-gather、all-to-all 是 (N_g − 1)/N_g，broadcast、reduce 是 1（nccl-tests 的 PERFORMANCE.md）。busbw 对应每条链路实际承载的带宽，可以直接和硬件峰值比较，与卡数无关。8 卡 NVLink 上理想的 1 GB all-reduce：busbw 等于单方向 450 GB/s，algbw 只有约 257 GB/s（第 4.5 节代码）。拿 algbw 去和 900 GB/s 比，会误以为只用到了三成。

### 4.5 实现：ring、tree、all-to-all 和 α-β 模型

下面的代码模拟 ring 和二叉树两种 all-reduce，核对结果都等于逐元素求和，ring 走 2(N_g − 1) 步、树走 2·log₂N_g 轮；模拟 all-to-all，核对每 rank 发出 (N_g − 1)/N_g · D、结果是按块转置；再用 α-β 模型比较大小消息下的三种算法，以及 busbw 和 algbw 的换算。

```python
import math
import numpy as np

rng = np.random.default_rng(0)


def ring_all_reduce(data):
    """N 个 rank 连成环，每步每个 rank 只给下游发一块。返回 (结果, 步数, 每 rank 发送元素数)。"""
    n = len(data)
    ch = [np.array_split(x.astype(float), n) for x in data]
    steps, sent = 0, 0
    for k in range(n - 1):                                    # reduce-scatter
        msgs = [(r, (r - k) % n, ch[r][(r - k) % n].copy()) for r in range(n)]
        for r, c, m in msgs:
            ch[(r + 1) % n][c] += m
        steps += 1; sent += msgs[0][2].size
    for k in range(n - 1):                                    # all-gather：转发刚凑齐的那一块
        msgs = [(r, (r + 1 - k) % n, ch[r][(r + 1 - k) % n].copy()) for r in range(n)]
        for r, c, m in msgs:
            ch[(r + 1) % n][c] = m
        steps += 1; sent += msgs[0][2].size
    return [np.concatenate(c) for c in ch], steps, sent


def tree_all_reduce(data):
    """二叉归约树：先逐轮两两相加到 rank 0，再逐轮广播回去。返回 (结果, 轮数)。"""
    n, buf, rounds = len(data), [x.astype(float).copy() for x in data], 0
    dist = 1
    while dist < n:                                           # 归约：每轮距离翻倍
        for r in range(0, n, 2 * dist):
            if r + dist < n:
                buf[r] = buf[r] + buf[r + dist]
        dist *= 2; rounds += 1
    while dist > 1:                                           # 广播：按相反顺序发回
        dist //= 2
        for r in range(0, n, 2 * dist):
            if r + dist < n:
                buf[r + dist] = buf[r].copy()
        rounds += 1
    return buf, rounds


def all_to_all(data):
    """data[r] 切成 n 块，第 j 块发给 rank j。返回 (out, 每 rank 发出的元素数)。"""
    n = len(data)
    blocks = [np.array_split(x, n) for x in data]
    out = [np.concatenate([blocks[src][dst] for src in range(n)]) for dst in range(n)]
    sent = sum(blocks[0][j].size for j in range(n) if j != 0)
    return out, sent


# 1) 两种 all-reduce 结果都等于逐元素求和；ring 走 2(N−1) 步、每 rank 发 2(N−1)/N·D，树走 2·log2(N) 轮
for n in (4, 8, 16, 32):
    D = 64 * n
    data = [rng.normal(size=D) for _ in range(n)]
    out, steps, sent = ring_all_reduce(data)
    assert all(np.allclose(o, sum(data)) for o in out)
    assert steps == 2 * (n - 1) and sent == 2 * (n - 1) * D // n
    tout, rounds = tree_all_reduce(data)
    assert all(np.allclose(o, sum(data)) for o in tout) and rounds == 2 * int(math.log2(n))

# 2) all-to-all：每个 rank 发出 (N−1)/N·D，结果是“按块转置”
n, D = 8, 800
data = [np.full(D, r) for r in range(n)]
out, sent = all_to_all(data)
assert sent == (n - 1) * D // n == 700
assert all((o == np.repeat(np.arange(n), D // n)).all() for o in out)   # rank j 收到每个 rank 的第 j 块


# 3) α-β 模型：每一步固定延迟 α，加上数据量 / 带宽 β。α 是假设值，只用来看趋势
def t_ring(D, n, bw, alpha):
    return 2 * (n - 1) * alpha + 2 * (n - 1) / n * D / bw


def t_tree_naive(D, n, bw, alpha):
    """不分块的二叉树：2·log2(N) 轮，每轮整份 D 走一跳。"""
    return 2 * math.log2(n) * (alpha + D / bw)


def t_tree_pipelined(D, n, bw, alpha, chunks=64):
    """把 D 切成 chunks 块流水推进（NCCL 双二叉树的思路）：延迟项多了 chunks 次，带宽项约 2D/β。"""
    return (2 * math.log2(n) + chunks) * alpha + 2 * D / bw


IB = 400e9 / 8                     # NDR 400 Gb/s 单端口 = 50 GB/s 每方向
NVL = 900e9 / 2                    # H100 NVLink 900 GB/s 是双向合计，每方向 450 GB/s
assert NVL / IB == 9
alpha = 5e-6                       # 假设每一步 5 µs（跨节点），只用于比较
n = 256
small, big = 1e6, 1e9              # 1 MB 和 1 GB
r_s, r_b = t_ring(small, n, IB, alpha), t_ring(big, n, IB, alpha)
n_s, n_b = t_tree_naive(small, n, IB, alpha), t_tree_naive(big, n, IB, alpha)
p_s, p_b = t_tree_pipelined(small, n, IB, alpha), t_tree_pipelined(big, n, IB, alpha)
assert n_s < r_s and p_s < r_s                  # 小消息：延迟项主导，树快
assert n_b / r_b > 7                            # 大消息：不分块的树每轮搬整份 D，比 ring 慢约 7.5 倍
assert abs(p_b / r_b - 1) < 0.05                # 流水化后带宽项和 ring 几乎一样（2D/β 对 2(N−1)/N·D/β）
assert p_s < r_s / 5                            # 同时保住了树的低延迟
assert round(2 * (n - 1) * alpha * 1e3, 2) == 2.55 and round(2 * math.log2(n) * alpha * 1e6) == 80

# 4) nccl-tests 的 busbw = algbw × 2(n−1)/n：把 all-reduce 的“有效带宽”换成每条链路实际承载的带宽
S, t = 1e9, 2 * 7 / 8 * 1e9 / NVL  # 8 卡 NVLink 上 1 GB 的 all-reduce，理想时间
algbw = S / t
busbw = algbw * 2 * 7 / 8
assert round(busbw / 1e9) == 450 and round(algbw / 1e9) == 257
print(f"1 MB: ring {r_s * 1e3:.2f} ms, tree {n_s * 1e3:.2f} ms, pipelined tree {p_s * 1e3:.2f} ms")
print(f"1 GB: ring {r_b * 1e3:.1f} ms, tree {n_b * 1e3:.1f} ms, pipelined tree {p_b * 1e3:.1f} ms")
print(f"8x NVLink 1 GB all-reduce: algbw {algbw / 1e9:.0f} GB/s, busbw {busbw / 1e9:.0f} GB/s")
```

运行输出：

```text
1 MB: ring 2.59 ms, tree 0.40 ms, pipelined tree 0.44 ms
1 GB: ring 42.4 ms, tree 320.1 ms, pipelined tree 40.4 ms
8x NVLink 1 GB all-reduce: algbw 257 GB/s, busbw 450 GB/s
```

## 5 FlashAttention 为什么是访存问题

### 5.1 标准注意力的 HBM 读写

单头注意力，Q、K、V 都是 N×d：

```text
S = Q·Kᵀ          N×N
P = softmax(S)    N×N，按行
O = P·V           N×d
```

FlashAttention 论文（Dao 等，arXiv 2205.14135）的 Algorithm 0 是标准实现：每一步都是一个 kernel，结果写回 HBM，下一步再读出来。数元素读写：

```text
S = QKᵀ：读 Q、K 2Nd，写 S N²
softmax：读 S N²，写 P N²
O = PV： 读 P、V N² + Nd，写 O Nd
合计 4Nd + 4N²
```

FLOPs 是两次矩阵乘，约 4N²d。BF16 时强度 ≈ 4N²d / (2 × 4N²) = d/2，d = 64 时约 32，远低于 H100 的拐点 295。所以**标准注意力的时间由 N² 级的 HBM 读写决定，不由 FLOPs 决定**。第 5.4 节代码在 N = 1024、d = 64 时算出强度约 30.1。

论文图 2 的实测（GPT-2 medium，序列 1024，head_dim 64，16 头，batch 64，A100，前向加反向）：

| | 标准注意力 | FlashAttention |
|---|---|---|
| GFLOPs | 66.6 | 75.2 |
| HBM 读写 | 40.3 GB | 4.4 GB |
| 运行时间 | 41.7 ms | 7.3 ms |

FlashAttention 的 FLOPs 反而多了约 13%（反向要重算 S 和 P），但 HBM 读写少了约 9 倍，时间快了约 5.7 倍（论文报告）。这张表是“它是访存问题”最直接的证据。

### 5.2 分块与在线 softmax

要不把 S、P 写回 HBM，就要在片上一块一块算。难点在 softmax：一行的归一化要知道整行的最大值和指数和。论文的做法是把 softmax 拆成可以合并的统计量。对向量 x，定义：

```text
m(x) = max_i x_i
f(x) = [e^(x_1 − m(x)), …, e^(x_B − m(x))]
ℓ(x) = Σ_i f(x)_i
softmax(x) = f(x) / ℓ(x)
```

把 x 拼成 [x⁽¹⁾, x⁽²⁾] 两块时：

```text
m = max(m(x⁽¹⁾), m(x⁽²⁾))
ℓ = e^(m(x⁽¹⁾) − m) · ℓ(x⁽¹⁾) + e^(m(x⁽²⁾) − m) · ℓ(x⁽²⁾)
```

每块只要记 m 和 ℓ 两个数，新块进来时把旧结果乘修正因子 e^(m_旧 − m_新) 再相加。输出 O 也可以这样逐块累加：每个 Q 块和 K、V 块相乘得到局部结果，用同样的因子修正之前累加的 O。最后的结果和标准 softmax 完全相等，是精确注意力，不是近似。

Algorithm 1 的循环结构：外层按块遍历 K、V（块大小 B_c = ⌈M / 4d⌉），内层按块遍历 Q（块大小 B_r = min(B_c, d)）。每对 (i, j) 只在 SRAM 里算出 B_r × B_c 的 S 块，用完就丢，HBM 上只读写 Q、O 和每行的 m、ℓ。

反向需要 P。FlashAttention 不存 P，只存 O 和 m、ℓ，反向时从 Q、K 重算 S 和 P。这就是 FLOPs 变多的来源，用多一点计算换掉 N² 级的读写；在受带宽限制的算子上这笔交换是划算的。

### 5.3 IO 复杂度

论文定理 2：设序列长度 N、头维度 d、SRAM 大小 M，d ≤ M ≤ Nd。

```text
标准注意力：     Θ(Nd + N²)        次 HBM 访问
FlashAttention：Θ(N²d² / M)       次 HBM 访问
```

推导思路（论文的证明概要）：K、V 每次载入 Θ(M) 大小的块，外层共 Θ(Nd / M) 轮；每轮要把 Q 和 O 完整过一遍，每轮 Θ(Nd)，合计 Θ(N²d² / M)。

两者之比约 M / d²。d = 64 到 128、M 约 100 KB 量级时，d² 比 M 小很多倍，所以读写少很多倍。论文还证明了一个下界：在所有 SRAM 大小上，没有精确注意力算法能在渐近意义上做到 o(N²d² / M) 次 HBM 访问（命题 3）。

这个结论有两个推论：

- **FlashAttention 的 HBM 访问仍然随 N² 增长**，只是系数小了 d²/M 量级。它省掉的是 N×N 矩阵的读写和存储，没有把注意力的计算量变成线性。
- **SRAM 越大，块越大，读得越少**。论文图 2 中间那幅：块从 64 增大到 512，HBM 读写一直下降；运行时间在 256 之前跟着下降，论文原话是 beyond 256, the runtime is bottlenecked by other factors (e.g., arithmetic operations)。

### 5.4 实现：数一遍 HBM 读写

下面的代码实现标准注意力和 FlashAttention 前向（Algorithm 1 的循环结构，块大小按论文的取法），逐次累计 HBM 读写的元素数。它核对了：两者结果一致；标准注意力的读写是 4Nd + 4N²；FlashAttention 的读写和逐块推出的式子一致；N 增大时两者之比趋向 M / (3d²)。

```python
import math
import numpy as np

rng = np.random.default_rng(0)


def standard_attention(Q, K, V, io):
    """FlashAttention 论文的 Algorithm 0：S、P 都写回 HBM。io 记 HBM 读写的元素数。"""
    N, d = Q.shape
    S = Q @ K.T;                 io["r"] += 2 * N * d; io["w"] += N * N      # 读 Q、K，写 S
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    io["r"] += N * N; io["w"] += N * N                                       # 读 S，写 P
    O = P @ V;                   io["r"] += N * N + N * d; io["w"] += N * d  # 读 P、V，写 O
    return O


def flash_attention(Q, K, V, M, io):
    """Algorithm 1 的前向：外层按 K、V 分块，内层按 Q 分块；用在线 softmax 合并各块。
    M 是片上 SRAM 能放的元素数；块大小 Bc = ceil(M / 4d)，Br = min(Bc, d)（论文的取法）。"""
    N, d = Q.shape
    Bc = math.ceil(M / (4 * d)); Br = min(Bc, d)
    O = np.zeros((N, d)); l = np.zeros(N); m = np.full(N, -np.inf)
    io["w"] += N * d + 2 * N                                                 # 初始化 O、l、m 写到 HBM
    for j in range(0, N, Bc):
        Kj, Vj = K[j:j + Bc], V[j:j + Bc]; io["r"] += 2 * Kj.size            # K、V 的块只读一次
        for i in range(0, N, Br):
            Qi = Q[i:i + Br]; io["r"] += Qi.size + O[i:i + Br].size + 2 * len(Qi)   # 读 Q_i、O_i、l_i、m_i
            S = Qi @ Kj.T                                                    # 只在 SRAM 里，Br × Bc
            m_new = np.maximum(m[i:i + Br], S.max(1))
            P = np.exp(S - m_new[:, None])
            alpha = np.exp(m[i:i + Br] - m_new)                              # 旧块的修正因子
            l_new = alpha * l[i:i + Br] + P.sum(1)
            O[i:i + Br] = (alpha * l[i:i + Br])[:, None] * O[i:i + Br] / l_new[:, None] + P @ Vj / l_new[:, None]
            m[i:i + Br], l[i:i + Br] = m_new, l_new
            io["w"] += Qi.size + 2 * len(Qi)                                 # 写回 O_i、l_i、m_i
    return O


# 1) 分块的结果和标准注意力一致（精确注意力，不是近似）
N, d = 1024, 64
Q, K, V = (rng.normal(size=(N, d)) for _ in range(3))
io_std, io_fa = {"r": 0, "w": 0}, {"r": 0, "w": 0}
M = 192 * 1024 // 2                       # 一个 SM 192 KB SRAM（A100，论文第 2.1 节）按 2 字节一个元素
O_std = standard_attention(Q, K, V, io_std)
O_fa = flash_attention(Q, K, V, M, io_fa)
assert np.allclose(O_std, O_fa, atol=1e-10)

# 2) HBM 访问：标准是 4Nd + 4N²（Θ(Nd + N²)），FlashAttention 约 2Nd + 3Nd·Tc（Θ(N²d²/M)）
std = io_std["r"] + io_std["w"]
fa = io_fa["r"] + io_fa["w"]
Tc = math.ceil(N / math.ceil(M / (4 * d)))
assert std == 4 * N * d + 4 * N * N
assert Tc == 3 and fa == 2 * N * d + Tc * (3 * N * d + 4 * N) + (N * d + 2 * N)
assert round(std / fa, 1) == 5.6

# 3) 序列长度翻倍：标准方案的 N² 项翻 4 倍；FlashAttention 也按 N² 增长（Tc ∝ N），但系数小很多
def counts(N, d=64, M=M):
    Tc = math.ceil(N / math.ceil(M / (4 * d)))
    return 4 * N * d + 4 * N * N, 2 * N * d + Tc * (3 * N * d + 4 * N) + (N * d + 2 * N)

ratios = [counts(n)[0] / counts(n)[1] for n in (1024, 4096, 16384)]
assert ratios == sorted(ratios) and all(r < 8 for r in ratios)
# N 很大时两边都是 N² 项：4N² 对 3Nd·N/Bc = 12N²d²/M，比值趋向 M / (3d²) = 8
assert M / (3 * d * d) == 8 and ratios[-1] > 7.5
# SRAM 越大，块越大，K、V 的外层循环越少，FlashAttention 读得越少
assert counts(4096, M=2 * M)[1] < counts(4096, M=M)[1]

# 4) 这些字节决定了时间：在 H100 上，一头 N=1024、d=64 的标准注意力前向
PEAK, BW, s = 990e12, 3.35e12, 2
flops = 4 * N * N * d                     # QKᵀ 和 PV 各 2N²d
I_std, I_fa = flops / (std * s), flops / (fa * s)
assert I_std < 295 and round(I_std) == 30   # 远低于拐点：受带宽限制
assert round(I_fa) == 168 and I_fa < 295     # 单头 N=1024 仍略低于拐点
print(f"std {std} elems, flash {fa} elems, ratio {std / fa:.2f}; Tc={Tc}; "
      f"I_std={I_std:.1f}, I_flash={I_fa:.1f} FLOP/B; ratios by N {[round(r, 2) for r in ratios]}")
```

运行输出：

```text
std 4456448 elems, flash 800768 elems, ratio 5.57; Tc=3; I_std=30.1, I_flash=167.6 FLOP/B; ratios by N [5.57, 7.08, 7.63]
```

对应正文：N = 1024、d = 64、M = 98,304 个元素（A100 上一个 SM 的 192 KB 按 2 字节一个元素）时，K、V 只分 3 块，读写少约 5.6 倍；N = 16384 时约 7.6 倍，趋向 8。标准注意力的强度约 30 FLOP/B，FlashAttention 约 168。这里只统计了 HBM 读写，没有模拟 SM 之间的并行；论文图 2 的 9 倍是带反向和多头的实测，和本节的数不直接对应。

## 6 数值例子：现场估算

下面四个估算是面试里常见的形式：给定模型和硬件，算显存够不够、通信要多久。硬件取第 4.3 节的量级：NVLink 每方向 450 GB/s，IB NDR 每卡 50 GB/s，每卡 80 GB、按 90% 可用（假设值）。通信只算带宽项，不算延迟和重叠。

1. **70B 稠密模型 BF16 推理，32 条会话各 8K 上下文，要几张卡**。模型取 80 层、8 个 KV 头、head_dim 128。权重 70e9 × 2 = 140 GB；每 token KV = 2 × 80 × 8 × 128 × 2 = 327,680 B，32 × 8192 个 token 共 85.9 GB；合计 225.9 GB，按每卡 72 GB 可用要 4 张。只放权重 2 张就够，是 KV 把它推到 4 张。张量并行度一般取 2 的幂，并且要能整除头数。KV 公式见 [inference/01 第 3 节](../../tracks/inference/01-kv-cache-memory/README.md#3-显存估算权重kv激活)。
2. **7B 模型数据并行，BF16 梯度 14 GB 的 all-reduce**。单机 8 卡走 NVLink：2 × 7/8 × 14 GB / 450 GB/s ≈ 54.4 ms。4 机 32 卡时瓶颈在机间链路。如果只有一个环、每台机器只用一张 NIC 出机，2 × 31/32 × 14 GB / 50 GB/s ≈ 542.5 ms，慢约 10 倍。但 DGX H100 每张 GPU 配一张 NIC，NCCL 会建 8 个环并行，每个环只传 1/8 的数据、走不同的 NIC：2 × 31/32 × 14/8 GB / 50 GB/s ≈ 67.8 ms，只比单机慢约 1.25 倍。实际训练会把梯度分桶、和反向重叠，并用分层的算法（机内先归约，机间只传一份），所以露在外面的时间比这小。
3. **张量并行 8 卡，每层 2 次激活 all-reduce**。4096 个 token × hidden 8192 × 2 B = 64 MiB 一次，每层约 522 µs，80 层的一次前向约 41.8 ms。同样的量走 IB 要约 376 ms，这就是 TP 不跨机的原因。每层 2 次的来历见 [training/07 第 3.2 节](../../tracks/training/07-training-systems/README.md#32-张量并行megatron-的列切和行切)。
4. **MoE 专家并行 8 卡的 all-to-all**。每卡 4096 个 token、top-8、hidden 4096、BF16：每卡发出 4096 × 8 × 4096 × 2 B = 256 MiB，路由均匀时 1/8 留在本卡，224 MiB 要出去。dispatch 加 combine 两次，走 NVLink 约 1.04 ms，走 IB 约 9.4 ms，而且每个 MoE 层都要来一次。

```python
import math

GB = 1e9
HBM, USABLE = 80 * GB, 0.9          # 每卡 80 GB，按 90% 可用（假设值）
NVL = 450e9                         # NVLink 每方向 450 GB/s（900 GB/s 是双向合计）
IB = 50e9                           # NDR 400 Gb/s 每方向 50 GB/s


def ring_allreduce_time(nbytes, n, bw):
    """只算带宽项：每卡发 2(n−1)/n · D。延迟项另计。"""
    return 2 * (n - 1) / n * nbytes / bw


# 1) 显存够不够：70B 稠密模型（80 层、8 个 KV 头、head_dim 128），BF16 推理，32 条会话各 8K 上下文
weights = 70e9 * 2
kv_per_token = 2 * 80 * 8 * 128 * 2                  # K 和 V × 层 × KV 头 × head_dim × 2 字节
kv = kv_per_token * 32 * 8192
assert kv_per_token == 327_680 and round(kv / GB, 1) == 85.9
need = weights + kv
cards = math.ceil(need / (HBM * USABLE))
tp = 2 ** math.ceil(math.log2(cards))               # 张量并行度一般取 2 的幂，且要整除头数
assert round(need / GB, 1) == 225.9 and cards == 4 and tp == 4
assert math.ceil(weights / (HBM * USABLE)) == 2      # 只放权重要 2 张，KV 把它推到 4 张

# 2) 数据并行的梯度同步：7B 模型 BF16 梯度 14 GB
g = 7e9 * 2
t_node = ring_allreduce_time(g, 8, NVL)              # 单机 8 卡走 NVLink
t_flat = ring_allreduce_time(g, 32, IB)              # 4 机 32 卡只有一个环、每机一张 NIC 出机
assert round(t_node * 1e3, 1) == 54.4 and round(t_flat * 1e3, 1) == 542.5
assert 9 < t_flat / t_node < 11                      # 单 NIC 时慢约 10 倍：带宽差 9 倍，(N−1)/N 再差一点
t_multi = ring_allreduce_time(g / 8, 32, IB)         # DGX 每卡一张 NIC：8 个环并行，每个环传 1/8
assert round(t_multi * 1e3, 1) == 67.8 and 1.2 < t_multi / t_node < 1.3

# 3) 张量并行的激活 all-reduce：每层前向 2 次，每次 s·b·h 个元素（training/07 第 3.2 节）
tokens, h, layers = 4096, 8192, 80
msg = tokens * h * 2                                 # 64 MiB
per_layer = 2 * ring_allreduce_time(msg, 8, NVL)
assert round(msg / 2 ** 20) == 64 and round(per_layer * 1e6) == 522
assert round(per_layer * layers * 1e3, 1) == 41.8    # 一次前向光通信约 42 ms
assert round(2 * ring_allreduce_time(msg, 8, IB) * layers * 1e3) == 376   # 同样的量走 IB：约 9 倍

# 4) MoE 专家并行的 all-to-all：每 token 发给 top-k 个专家，发出去（dispatch）再收回来（combine）
tok_per_gpu, hid, topk, ep = 4096, 4096, 8, 8
dispatch = tok_per_gpu * topk * hid * 2              # 每卡要发出的字节（含发给自己的那份）
leave = dispatch * (ep - 1) / ep                     # 路由均匀时，1/ep 留在本卡
assert round(dispatch / 2 ** 20) == 256 and round(leave / 2 ** 20) == 224
t_nvl = 2 * leave / NVL                              # dispatch + combine
t_ib = 2 * leave / IB
assert round(t_nvl * 1e3, 2) == 1.04 and round(t_ib * 1e3, 1) == 9.4
# all-to-all 和 all-reduce 不同：每卡发送量随 top-k 线性增长，且不能靠 ring 把它降到常数
assert dispatch / (tok_per_gpu * hid * 2) == topk

print(f"70B: weights {weights / GB:.0f} GB + KV {kv / GB:.1f} GB = {need / GB:.1f} GB -> {cards} cards")
print(f"7B grad all-reduce: 8 GPU NVLink {t_node * 1e3:.1f} ms, 32 GPU over IB 1 NIC {t_flat * 1e3:.0f} ms, 8 NICs {t_multi * 1e3:.1f} ms")
print(f"TP=8 per layer {per_layer * 1e6:.0f} us, x{layers} layers {per_layer * layers * 1e3:.1f} ms")
print(f"MoE all-to-all per GPU {leave / 2 ** 20:.0f} MiB leaves; NVLink {t_nvl * 1e3:.2f} ms, IB {t_ib * 1e3:.1f} ms")
```

运行输出：

```text
70B: weights 140 GB + KV 85.9 GB = 225.9 GB -> 4 cards
7B grad all-reduce: 8 GPU NVLink 54.4 ms, 32 GPU over IB 1 NIC 542 ms, 8 NICs 67.8 ms
TP=8 per layer 522 us, x80 layers 41.8 ms
MoE all-to-all per GPU 224 MiB leaves; NVLink 1.04 ms, IB 9.4 ms
```

## 7 工程细节与常见坑

**nvidia-smi 的利用率 100%，不等于算力吃满**

- 现象：`nvidia-smi` 显示 GPU-Util 接近 100%，但按 FLOPs 算出的 MFU（实际 FLOP/s ÷ 峰值）只有 10%–30%；Decode 服务尤其明显。
- 原因：nvidia-smi 文档对 GPU 利用率的定义是“过去一个采样周期里，有一个或多个 kernel 在 GPU 上执行的时间百分比”，采样周期 1/6 秒到 1 秒。它只说明有 kernel 在跑，不说明 SM 和 Tensor Core 有多忙。一个受带宽限制的 kernel 一直在跑，利用率就是 100%。
- 排查：自己算 MFU，或者用 Nsight Compute 看单个 kernel 的 SM 吞吐和显存吞吐占峰值的比例，判断它在 roofline 的哪一侧。
- 处理：带宽受限就减少字节（融合、量化、加 batch 摊薄权重读取）；算力受限再去看 Tensor Core 有没有用上。

**拿带稀疏的峰值算 MFU 或拐点**

- 现象：MFU 算出来只有预期的一半；拐点算出约 591，和别的章节对不上。
- 原因：产品页的 Tensor Core 数字带“with sparsity”脚注，是 2:4 结构化稀疏的峰值，稠密模型用不上。
- 处理：BF16 稠密用 990 TFLOPS，拐点约 295。Hopper 架构博客写的是发布前的预估值（BF16 稠密 1000），和产品页的最终数字略有差别，以产品页为准。

**把 NVLink 的 900 GB/s 当单方向带宽**

- 现象：按 900 GB/s 估的 all-reduce 时间比 nccl-tests 实测快一倍；或者 busbw 只有 450 左右，以为链路有问题。
- 原因：900 GB/s 是 18 条链路两个方向的合计，每方向 450 GB/s。
- 处理：估算用单方向带宽；和 nccl-tests 的 busbw 比，不和 algbw 比。

**Gb/s 和 GB/s 混用**

- 现象：跨机通信时间估少了 8 倍。
- 原因：网卡和交换机按 bit 标（400 Gb/s），显存和 NVLink 按字节标（GB/s）。
- 处理：先统一成字节。400 Gb/s = 50 GB/s。

**同样的模型，张量并行跨机后吞吐断崖下降**

- 现象：TP 从 8 扩到 16（跨两台机器），单步时间不降反升。
- 原因：TP 每层 2 次 all-reduce 在关键路径上，机间带宽只有机内的约 1/9（第 6 节第 3 个估算）。
- 排查：Nsight Systems 看时间线，NCCL kernel 是否占了每层的大半；`NCCL_DEBUG=INFO` 看实际走的是 NVLink 还是网卡。
- 处理：TP 限制在单机 NVLink 域内，机间用流水线并行或数据并行。

**机内带宽低于预期，NCCL 没走 NVLink**

- 现象：单机 8 卡 all-reduce 的 busbw 只有几十 GB/s，接近 PCIe 而不是 NVLink。
- 原因：容器或虚拟化里拓扑探测不对、P2P 被关掉、只拿到了部分 GPU，NCCL 退回走 PCIe 或主机内存。
- 排查：`nvidia-smi topo -m` 看 GPU 之间的连接类型；`NCCL_DEBUG=INFO` 的初始化日志里看每个通道走的传输方式；跑 nccl-tests 的 all_reduce_perf 对比 busbw 和链路标称值。
- 处理：修正容器的设备和拓扑配置；不要随手设置 `NCCL_P2P_DISABLE` 一类的变量。

**FP8 训练 loss 突然变 NaN，或者一直不降**

- 现象：换成 FP8 后若干步出现 NaN；或者 loss 平台期比 BF16 高。
- 原因：缩放因子没跟上张量的范围，E4M3 上溢被转成 NaN，或者大量小值下溢成 0；梯度误用了 E4M3，范围不够。
- 排查：记录每个 FP8 张量的 amax 和缩放因子，看是否有张量的 amax 在几步内跳了几个数量级；统计量化后为 0 的比例。
- 处理：梯度用 E5M2；缩放因子按最近若干步的 amax 统计更新；对范围特别大的层（比如输出层、某些注意力投影）保留 BF16。

**FlashAttention 没生效，显存随序列长度平方增长**

- 现象：序列从 4K 加到 8K，注意力那部分显存涨了约 4 倍，速度明显变慢。
- 原因：传了不支持的 mask 或 dtype，或者 head_dim 不在 kernel 支持的范围内，框架回退到标准实现，S、P 两个 N×N 矩阵被物化。
- 排查：profiler 里看注意力对应的 kernel 名字；打印 PyTorch SDPA 实际选中的后端。
- 处理：改成 kernel 支持的 mask 形式（因果、变长序列用 cu_seqlens）和 dtype（BF16/FP16）。

**小消息很多的通信，带宽怎么调都上不去**

- 现象：nccl-tests 在 1 MB 以下的消息上 busbw 远低于峰值；训练里大量小张量各自 all-reduce，通信时间远超数据量 / 带宽。
- 原因：小消息时 α-β 模型里的延迟项主导（第 4.2 节），每次通信的固定开销摊不掉。
- 处理：把小张量合成桶再通信（PyTorch DDP 的 bucket 就是这个目的）；卡数很多时让 NCCL 选 tree 类算法。

## 8 对比与取舍

### 8.1 判断瓶颈后先做什么

| 瓶颈 | 判断方法 | 先做什么 | 不该先做什么 |
|---|---|---|---|
| 带宽受限，权重读取（Decode） | 强度 ≈ batch，远低于 295 | 加 batch、权重量化（W4A16、FP8） | 换算力更高但带宽相同的卡 |
| 带宽受限，KV 读取（长上下文 Decode） | 加 batch 强度不升 | GQA、MLA、KV 量化 | 只加 batch |
| 带宽受限，逐元素和归约 | 强度 < 1 | kernel 融合 | 换更低精度的矩阵乘 |
| 带宽受限，注意力物化 N×N | 显存随 N² 增长 | FlashAttention | 近似注意力（会改变结果） |
| 算力受限（Prefill、训练） | 强度高于 295，MFU 已经较高 | FP8 矩阵乘、减少重算 | 继续做融合（收益小） |
| 通信受限 | 时间线上 NCCL kernel 占比高 | 重叠、分桶、调整并行切分让大通信留在 NVLink 域内 | 只换更快的算力 |

### 8.2 数值格式

| 格式 | 范围 | 精度 | 主要用途 | 代价 |
|---|---|---|---|---|
| FP32 | 很宽 | 高（2⁻²³） | 主权重、优化器状态、累加器 | 4 字节，算力最低 |
| BF16 | 与 FP32 相同 | 低（2⁻⁷） | 训练和推理的默认计算格式 | 小更新加不上去，要 FP32 主权重 |
| FP16 | 窄（最大 65504） | 中（2⁻¹⁰） | 老硬件、部分推理 | 训练要 loss scaling；BF16 训的模型可能上溢 |
| FP8 E4M3 | 很窄（最大 448） | 2⁻³ | 前向的权重和激活、KV | 必须带缩放；没有 inf，上溢饱和 |
| FP8 E5M2 | 与 FP16 相近（最大 57344） | 2⁻² | 梯度 | 精度最低 |

### 8.3 all-reduce 算法

| 算法 | 延迟项 | 带宽项 | 适合 |
|---|---|---|---|
| ring | 2(N_g − 1)·α | 2(N_g − 1)/N_g · D/β，接近最优 | 大消息、卡数中等 |
| 不分块的二叉树 | 2·log₂N_g·α | 2·log₂N_g · D/β | 只适合很小的消息 |
| 双二叉树（NCCL） | 对数级 | 约 2D/β，接近 ring | 卡数很多、消息中小 |
| 交换机内归约（NVLS、SHARP） | 少 | 归约在交换机里做，GPU 少发数据 | 有 NVLink Switch 或支持 SHARP 的 IB 网络 |

## 9 自测清单

- [ ] 说出 H100 寄存器、共享内存、L2、HBM 的容量量级，解释为什么数据落到 HBM 就要付时间
- [ ] 写出 roofline 的公式和拐点的定义，用 990 TFLOPS 和 3.35 TB/s 算出约 295，说出用稀疏峰值会错在哪
- [ ] 推出矩阵乘的算术强度，说明方阵是 n/3、瘦矩阵约等于 token 数，算出 h = 4096 时越过拐点要约 346 个 token
- [ ] 算出三个逐元素算子融合前后的时间，说明融合为什么只减少字节不减少运算
- [ ] 从位布局推出 FP16、BF16、E4M3、E5M2 的最大值和最小正规数，说清 E4M3 为什么是 448 而不是 240
- [ ] 说出 FP8 为什么要缩放，E4M3 和 E5M2 各用在哪，为什么 FP8 上溢不跳步
- [ ] 写出五个通信原语每卡的发送量，说出 all-to-all 的数据量为什么随 top-k 增长
- [ ] 用 α-β 模型写出 ring 和 tree 的时间，说出 NCCL 双二叉树解决了什么
- [ ] 说出 NVLink、PCIe、IB NDR 的带宽量级，以及 900 GB/s 和 400 Gb/s 各自的单位口径
- [ ] 从 HGX B200 或 GB200 的官方整机数字推出每 GPU 的稠密算力、带宽和拐点，说出 NVLink 5 的 1.8 TB/s 是什么口径
- [ ] 写出标准注意力和 FlashAttention 的 HBM 访问复杂度，说明为什么 FLOPs 变多反而更快
- [ ] 估算 70B 模型 32 条 8K 会话要几张 80 GB 卡，以及 7B 梯度 all-reduce 在机内和跨机各要多久

## 资料

- Micikevicius 等，[FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)，arXiv 2209.05433，2022-09（第 2 节缩放与饱和，第 3 节 Table 1 与特殊值），2026-11 查阅
- Dao 等，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)，arXiv 2205.14135，2022-05（第 2.1 节 A100 存储层级，第 3.1 节 Algorithm 1，第 3.2 节定理 2、命题 3，图 2），2026-11 查阅
- NVIDIA，[H100 Tensor Core GPU 产品页](https://www.nvidia.com/en-us/data-center/h100/)（Tensor Core 算力、显存、带宽、NVLink、PCIe），2026-11 查阅
- NVIDIA 技术博客，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022-03（SM 数、寄存器、共享内存、L2、NVLink 4 链路数、FP8、PCIe Gen5 每方向 64 GB/s），2026-11、2026-12 查阅
- NVIDIA，[NVLink 与 NVLink Switch 产品页](https://www.nvidia.com/en-us/data-center/nvlink/)（各代每 GPU 带宽与 NVLink 域大小），2026-11、2026-12 查阅
- NVIDIA，[HGX 平台页](https://www.nvidia.com/en-us/data-center/hgx/)（HGX B200 的 FP4、FP8、BF16 Tensor Core 与稀疏/稠密脚注），2026-12 查阅
- NVIDIA，[DGX B200 产品页](https://www.nvidia.com/en-us/data-center/dgx-b200/)（8 卡 1,440 GB、64 TB/s HBM3e），2026-12 查阅
- NVIDIA，[GB200 NVL72 产品页](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)（整柜与单个 GB200 超级芯片的规格、稀疏/稠密脚注），2026-12 查阅
- NVIDIA 新闻稿，[NVIDIA Blackwell Platform Arrives to Power a New Era of Computing](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing)，2024-03-18（第五代 NVLink 每 GPU 1.8TB/s 双向），2026-12 查阅
- Open Compute Project，[OCP Microscaling Formats (MX) Specification Version 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，2023-09（第 5.3.3 节 Table 5 FP4 E2M1），2026-12 查阅
- NVIDIA，[ConnectX-7 400G Adapters Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/infiniband/connectx-7-datasheet.pdf)（InfiniBand NDR 400 Gb/s，PCIe Gen5 主机接口），2026-11 查阅
- NVIDIA，[DGX H100 User Guide：Introduction](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)（8 张单端口 ConnectX-7 InfiniBand 卡），2026-11 查阅
- NVIDIA，[NCCL User Guide：Overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) 和 [Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)（`NCCL_ALGO`、`NCCL_PROTO`、`NCCL_DEBUG`），2026-11 查阅
- NVIDIA 技术博客，[Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)，2019-02（双二叉树），2026-11 查阅
- NVIDIA，[nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)（algbw 与 busbw），2026-11 查阅
- NVIDIA，[nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)（GPU 利用率的定义），2026-11 查阅
