# GPU 与性能基础

> 预计 170 分钟 · [配套练习](questions.md)
> 前置：[core/01 LLM 与 Transformer 基础](../llm-foundations/README.md)（每 token 前向约 2N FLOPs、注意力的形状）
> 后续：[inference/01 KV Cache 与显存估算](../../inference/kv-cache-memory/README.md)、[inference/02 批处理与 PD 分离](../../inference/batching-pd/README.md)、[training/07 训练框架、并行与显存](../../training/training-systems/README.md)

## 1 一次加速能省下多少时间

假设一台设备每秒能做 100 万亿次浮点运算，显存带宽为 500 GB/s。一个算子有 1 万亿次运算，至少需要搬运 10 GB 数据。只按峰值算力计算，耗时下界是 10 ms。只按显存带宽计算，下界是 20 ms。即便两种工作能完全重叠，算子也至少要 20 ms。

这个估算有个容易忽略的前提。若把两段算子的运算量和访存量相加，平均算术强度可能恰好落在设备拐点附近。此时换更快的 GPU 能否同时解决两个问题？答案取决于两段工作的先后关系。第 9 节会用一组总量完全相同的计算说明误差从哪里来。

推理时，模型权重可以由[同一批请求](../../inference/batching-pd/README.md)共享读取，而不同请求的[历史 KV](../../inference/kv-cache-memory/README.md)可能各自独立。训练时，还要把[并行通信](../../training/training-systems/README.md)插入执行顺序。先判断每段工作受什么限制，再回到完整时间线。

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

GPU 的计算单元位于流式多处理器（SM）中。常见的分块矩阵乘会从 HBM 经 L2 载入数据，借助共享内存和寄存器在 SM 内复用。具体路径随指令和缓存策略变化。

H100 SXM5 的各层容量（NVIDIA Hopper 架构博客和 H100 产品页，2026-11 查阅）：

| 层 | 位置 | 容量 | 带宽 |
|---|---|---|---|
| 寄存器 | 每个 SM | 256 KB / SM，全卡 33,792 KB | 博客未给 |
| L1 / 共享内存 | 每个 SM | 合计 256 KB / SM，其中共享内存最多配置 228 KB | 博客未给 |
| L2 | 全卡共享 | 50 MB | 博客未给 |
| HBM3 | 片外 | 80 GB | 3.35 TB/s（产品页） |

H100 SXM5 有 132 个 SM。寄存器、L1/共享内存、L2 加起来约 116 MiB，HBM 是它的约 660 倍（第 2.7 节代码核对）。

片上存储的带宽 NVIDIA 没有在这两份资料里给出，本章不写 H100 的数字。FlashAttention 论文第 2.1 节给过 A100 的量级：HBM 40–80 GB、1.5–2.0 TB/s；每个 SM 192 KB 片上 SRAM，共 108 个 SM，带宽“估计约 19 TB/s”。所以片上 SRAM 比 HBM 快一个数量级，容量小好几个数量级。延迟的量级同样查不到一手出处，本章不写具体纳秒数。

估算 HBM 传输时间时，只计跨越 HBM 边界的字节。数据在片上复用能减少这部分流量，但片上存储也有带宽和容量限制。若融合后寄存器不足，部分中间值可能又要写回显存。

### 2.2 roofline 的定义

Williams、Waterman 和 Patterson 在 [Roofline 技术报告](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) 中用算术强度表示内核的性能上界。

```text
性能上界 = min( 峰值算力 F ,  峰值内存带宽 BW × 算术强度 I )
```

两个量的定义：

- **算术强度 I**：每读写 1 字节内存做多少次浮点运算，I = FLOPs / 字节。原文叫 operational intensity，并特意说明字节数是经过 cache 过滤后真正到达主存（DRAM）的流量，不是处理器到 cache 的流量。GPU 上对应的就是 HBM 读写的字节数。
- **拐点 R**：两条线的交点，横坐标 R = F / BW。原文的说法是“达到峰值性能所需的最小算术强度”。

在双对数坐标上，横轴为 I，纵轴为性能上界。I < R 时，斜线 BW · I 给出带宽上限。I > R 时，水平线 F 给出算力上限。两条线交于 I = R。

换成时间更直观。一个 kernel 有 W 次运算、Q 字节 HBM 读写，假设计算和访存完全重叠：

```text
t ≥ max( W / F ,  Q / BW )
```

W / F 大就是算力受限，Q / BW 大就是带宽受限。两者相等的条件是 W / Q = F / BW，也就是 I = R。

实际性能还受运算指令、访存合并、并行度和 kernel 启动开销影响。若观测值远低于两条线，应先用性能分析工具检查这些因素。原文第 4 节将这些额外限制画成上界下方的横线和斜线。

### 2.3 H100 的拐点：约 295 FLOP/B

H100 SXM 产品页的 BF16 Tensor Core 是 1,979 TFLOPS，脚注写明 with sparsity（2:4 结构化稀疏）；稠密约一半，990 TFLOPS。显存带宽 3.35 TB/s。

```text
R = 990e12 / 3.35e12 ≈ 295.5 FLOP/B
```

[inference/02 第 4.1 节](../../inference/batching-pd/README.md#41-算术强度从一步的账推出瓶颈)采用相同的硬件参数。以 h = 4096 的方形权重为例，处理 2,000 个 token 时，计入激活读写后强度约为 1,012 FLOP/B。每次只解码一个位置时，强度约为 1 FLOP/B。两次计算分别落在理论拐点的两侧。

两个口径要注意：

- **稠密还是稀疏**。拿 1,979 去算拐点会得到约 591，是稠密时的两倍。普通模型没有 2:4 稀疏，要用稠密的数。
- **FP8 稠密矩阵乘的拐点约为 591 FLOP/B。** 若输入、权重和输出都从 2 字节缩到 1 字节，且忽略缩放元数据，算术强度也会翻倍，按 token 数估算的拐点近似不变。若输出仍用 BF16，就要单独计算写回字节数。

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

按 `R = 990/3.35` 计算，h = 4096 时最少需要 346 个 token，h = 8192 时需要 319 个。这个解要求 h > 2R。若 h = 512，即使 m 无限增大，强度也只能趋近 h/2 = 256 FLOP/B，仍达不到拐点。

这里的 I 是理想复用下的上界。真实 kernel 把矩阵切成 tile，每个 tile 从 HBM 读进共享内存，tile 太小时同一块数据要读好几遍，实际字节数比 s·(mk + kn + mn) 多，强度更低。

### 2.5 什么时候受算力限制，什么时候受带宽限制

| 算子 | 强度量级 | H100 上 | 说明 |
|---|---|---|---|
| 大矩阵乘（Prefill、训练里的线性层） | 数百到数千 | 算力受限 | token 数大于约 350 时越过拐点 |
| 小 batch 的线性层（Decode） | ≈ batch 大小 | 带宽受限 | 每步要读一遍全部权重 |
| Decode 注意力 | ≈ n_h / n_kv，个位数 | 带宽受限 | 每条序列读自己的 KV，加 batch 不摊薄，见 [inference/01 第 2.3 节](../../inference/kv-cache-memory/README.md#23-每步读写多少字节为什么-decode-受带宽限制) |
| 逐元素算子（激活函数、残差加、dropout） | < 1 | 带宽受限 | 每个元素一两次运算，读写 2s 字节 |
| 归约类（softmax、LayerNorm、RMSNorm） | 约 1 | 带宽受限 | 每个元素几次运算 |
| 不融合的标准注意力 | 几十 | 带宽受限 | S、P 两个 N×N 矩阵要写回 HBM 再读出来，见第 5 节 |

表中假设使用 H100 SXM 和 BF16 稠密矩阵乘。小批量 Decode 的线性层通常受权重读取限制。加大 batch 后，权重读取可以由更多 token 分摊，长上下文的注意力却仍需为每条序列读取历史 KV。

### 2.6 kernel 融合：省掉的是 HBM 往返

考虑连续三个逐元素变换，每个只依赖同一位置的输入。假设每个变换包含一次标量运算，例如先加偏置、再乘系数、最后加常量，参数已在片上。分开执行且中间结果都要经过 HBM 时，激活共读写三次。融合后，中间结果可以留在寄存器里。

以 8K token × hidden 4096 的 BF16 激活为例（推导，第 2.7 节代码核对）：

```text
一次读写：2 × 8192 × 4096 × 2 B ≈ 134 MB
不融合，3 个 kernel：3 × 134 MB / 3.35 TB/s ≈ 120 µs
融合成 1 个 kernel：     134 MB / 3.35 TB/s ≈ 40 µs
融合后的算术强度约为 3 / (2 × 2) = 0.75 FLOP/B
```

120 µs 和 40 µs 都是按标称带宽计算的下界。逐元素操作使用的指令与 Tensor Core 矩阵乘不同，不能用 990 TFLOPS 估算这里的标量计算时间。若中间结果已命中缓存，实际减少的 HBM 流量也会更小。

把逐元素操作并入矩阵乘的收尾阶段（epilogue）可以直接复用寄存器里的输出块，代价是更多活跃寄存器。遇到 softmax 这类需要整行数据的归约，还要维护行最大值和归一化分母。第 5 节用在线 softmax 说明怎样跨块合并这些统计量。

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
assert 512 / 2 < RIDGE  # h=512 时，任意有限批量的强度都小于该上限

# 4) 逐元素算子：每个元素几次运算，读写 4 字节，I 远小于 1
n_elem = 8192 * 4096                          # 8K token × hidden 4096 的激活
one_op = 2 * n_elem * 2                       # 读一遍、写一遍，BF16
unfused = 3 * one_op                          # 三个逐元素算子各跑一个 kernel
fused = one_op                                # 融合成一个 kernel：中间结果留在寄存器
assert round(unfused / BW * 1e6) == 120 and round(fused / BW * 1e6) == 40   # 微秒
flops_elem = 3 * n_elem                       # 三个算子各约 1 次运算
assert flops_elem / fused == 0.75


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

也可以反过来用计数器检验假设。若融合前读写量已远小于 403 MB，就应按实际减少的 HBM 字节数重新估算节省的时间。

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

估算单卡执行时间时，先把整机规格换算到每张卡，再按算子实际使用的精度、稀疏度选择峰值。

- **B200 和 GB200 的每 GPU 算力不一样**。两份页面给的是不同系统，GB200 的数略高。本章不推测原因（页面没写），算哪套系统就用哪份页面的数。HGX B200 页没有列显存带宽，带宽取 DGX B200 页。
- **BF16 拐点和 H100 同量级**。算力约 2.27 倍，带宽约 2.39 倍，拐点从 295.5 变成约 281。所以第 2.4、2.5 节的结论（线性层要几百个 token 才受算力限制）在 Blackwell 上照样成立。Decode 仍受带宽限制，只是带宽大了约 2.4 倍：70B BF16 一步读权重的下界从 41.8 ms 降到 17.5 ms。41.8 ms 是按单卡带宽读完 140 GB 权重的时间，而 H100 单卡只有 80 GB，放不下这些权重，实际要至少 2 卡张量并行；每卡只读自己那份，下界按卡数缩短，另加通信。B200 单卡 180 GB，放得下。
- **FP4 的拐点约为 BF16 的 4 倍。** B200 的 FP4 稠密峰值为 9 PFLOPS，除以 8 TB/s 得 1,125 FLOP/B。若输入、输出、权重都按每元素半字节计算且忽略缩放元数据，线性层强度恰好也提高 4 倍。此时 h = 4096 的理论拐点仍为 327 个 token。
- **稀疏和稠密别混**。FP4 那一行官方同时给了两个数，其余行只给稀疏。拿 18 PFLOPS 去算拐点和 MFU，会错一倍。
- **NVLink 5 的 1.8 TB/s 是双向合计**。2024-03-18 的 Blackwell 发布新闻稿原话是“每 GPU 1.8TB/s bidirectional throughput”，18 条链路，所以每方向 900 GB/s、每条每方向 50 GB/s。H100 的 900 GB/s 也是双向合计（第 4.3 节），每方向 450 GB/s。Blackwell 每方向的 900 GB/s 和 Hopper 双向合计的 900 GB/s 数字相同、口径不同，比较时要对齐。

FP4 的元素是 E2M1，块缩放的两种做法（NVFP4、MXFP4）见第 3.1 节表格和 [inference/04 第 4.4 节](../../inference/quantization/README.md#44-fp4nvfp4-与-mxfp4)。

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

FP8 的范围取自 Micikevicius 等论文的表 1，FP4 的表示范围按下文给出的 E2M1 编码计算。第 3.5 节用枚举核对 FP16 和两种 FP8 的取值范围。

| 格式 | 符号, 指数, 尾数 | 偏置 | 最大值 | 最小正规数 | 最小次正规数 | 1 附近间隔 | 跨度（binade） |
|---|---|---|---|---|---|---|---|
| FP32 | 1, 8, 23 | 127 | ≈ 3.40e38 | 2⁻¹²⁶ ≈ 1.18e−38 | 2⁻¹⁴⁹ | 2⁻²³ | — |
| BF16 | 1, 8, 7 | 127 | ≈ 3.39e38 | 2⁻¹²⁶ | 2⁻¹³³ | 2⁻⁷ | — |
| FP16 | 1, 5, 10 | 15 | 65504 | 2⁻¹⁴ | 2⁻²⁴ | 2⁻¹⁰ | 40 |
| FP8 E5M2 | 1, 5, 2 | 15 | 57344 = 1.75 × 2¹⁵ | 2⁻¹⁴ | 2⁻¹⁶ | 2⁻² | 32 |
| FP8 E4M3 | 1, 4, 3 | 7 | 448 = 1.75 × 2⁸ | 2⁻⁶ | 2⁻⁹ | 2⁻³ | 18 |
| FP4 E2M1 | 1, 2, 1 | 1 | 6 = 1.5 × 2² | 1 | 0.5 | 2⁻¹ | 4 |

跨度是从最小次正规数到最大值跨几个 2 的幂，FP8 论文用这个口径说 E5M2 有 32 个 binade、E4M3 有 18 个。

FP4 E2M1 有 1 个符号位、2 个指数位和 1 个尾数位。[NVIDIA 对 FP4 的说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)列出了 8 个非负值，即 0、0.5、1、1.5、2、3、4 和 6。第 2.8 节的枚举可以逐项核对。NVFP4 和 MXFP4 分别给 16 和 32 个元素共用一个块缩放因子，详见 [inference/04 第 4.4 节](../../inference/quantization/README.md#44-fp4nvfp4-与-mxfp4)。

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

- **混合精度训练。** BF16 和 FP32 的最小正规数相同，比 FP16 更少遇到下溢。BF16 尾数只有 7 位，微小更新与大权重相加时可能被舍入掉。保留高精度主权重可以减少这种误差，见 [training/07 第 6 节](../../training/training-systems/README.md#6-混合精度)。
- **推理量化**：FP8 权重和激活、FP8 KV，以及它们和 INT8、INT4 的区别，见 [inference/04 第 4 节](../../inference/quantization/README.md#4-量化什么在哪个阶段加速)。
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

以 N_g 个 rank 等分数据。下表 D 表示完整逻辑张量的字节数。对 all-gather，每个 rank 只持有 D/N_g 字节的输入，聚合后的输出才是 D 字节。

| 原语 | 完成后的结果 | 每个 rank 的发送量（假设等分） | 典型用途 |
|---|---|---|---|
| broadcast | 一个 rank 的数据复制到所有 rank | 链式转发时源和中间节点各发 D，末节点发 0 | 初始化、权重下发 |
| reduce-scatter | 数据切成 N_g 块，rank r 拿到第 r 块的全局和 | (N_g − 1)/N_g · D | ZeRO 的梯度、序列并行 |
| all-gather | 每个 rank 原有一块，做完人人都有全部 | (N_g − 1)/N_g · D | ZeRO-3 / FSDP 收集参数 |
| all-reduce | 每个 rank 都拿到全局和 = reduce-scatter + all-gather | 2(N_g − 1)/N_g · D | 数据并行的梯度、张量并行的激活 |
| all-to-all | rank i 的第 j 块发给 rank j，按块转置 | (N_g − 1)/N_g · D | MoE 专家并行、序列和头之间的重排 |

reduce-scatter 和 all-gather 的 ring 推导、ZeRO 各级的 2Ψ 和 3Ψ，已经在 [training/07 第 3.1 节](../../training/training-systems/README.md#31-集合通信的通信量ring-all-reduce-每卡发-2n1n-倍数据)写过，第 4.2 节还有逐步模拟。本章只补三件事：步数和延迟、all-to-all、NCCL。

在 MoE 的直接 all-to-all 中，若同一张卡上的多个专家各收一份完整向量，单卡分发前的数据量为 `D = token 数 × k × h × s`。均匀路由时，其中 1/N_g 留在本卡。若 N_g 张卡均匀分在 H 台机器，留在本机的比例则是 1/H，只有其余部分需要经过机间链路。按目标节点合并相同向量还可以继续减少机间传输。

### 4.2 ring 与 tree：步数决定延迟

用 α-β 模型估一次通信的时间：每一步有固定开销 α（启动、同步、链路延迟），数据部分按 字节数 / β 算。

**ring all-reduce**：reduce-scatter 走 N_g − 1 步，all-gather 再走 N_g − 1 步，每步传 D/N_g。

```text
t_ring = 2(N_g − 1)·α + 2(N_g − 1)/N_g · D/β
```

带宽项趋于 2D/β，和 N_g 几乎无关，这是 ring 适合大规模的原因；但延迟项和 N_g 成正比。

**二叉树 all-reduce** 先逐层归约到根，再逐层广播。若 N_g 是 2 的幂，按平衡二叉归约的模型共需 2·log₂N_g 轮。

```text
不分块：  t_tree = 2·log₂N_g · (α + D/β)                 每轮整份 D 走一跳
流水化：  把 D 切成 c 块依次推进，t ≈ (2·log₂N_g + c)·α + 2D/β
```

上面的流水化表达式把每块的额外启动代价与近似饱和的带宽项相加，忽略管线填充、排空与链路竞争。它适合比较量级。实际分块数和实现不同，带宽项未必接近 2D/β。

单棵树在归约时由叶子向根发送，广播时方向相反。内部节点还承担转发，负载高于叶子。NCCL 2.4 用两棵互补的树各处理一半数据，每个 rank 最多在一棵树中充当内部节点。NVIDIA 在 Summit 约 2.4 万张 GPU 上报告的最高 180 倍改善是通信延迟的比较，不能直接换算为训练加速比。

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

计算同一批字节的传输时间，要统一方向、端口数和单位。

- **NVLink 的 900 GB/s 是双向合计**。18 条 × 25 GB/s × 2 个方向 = 900 GB/s，每方向 450 GB/s。算 ring all-reduce 的时间要用单方向的 450。PCIe Gen5 同理：Hopper 架构博客写的是“128 GB/s 合计，每方向 64 GB/s”，估算 KV 换入换出时用 64。
- **IB 的单位是 bit**。400 Gb/s = 50 GB/s，每方向。DGX H100 用户手册写的是 8 张单端口 ConnectX-7 InfiniBand 卡，每张最高 400 Gb/s，也就是每张 GPU 配一个 400 Gb/s 端口。
- **机内和机间差约 9 倍**。450 GB/s 对 50 GB/s。张量并行每层都有 all-reduce、且在关键路径上，所以一般限制在一台机器的 NVLink 域里；数据并行和流水线并行通信少、能和计算重叠，才放到机间。

在这个 8 卡 NVLink 域里，一张 H100 同时向其余 7 张卡发送数据，所有对端共享单向 450 GB/s 的发送带宽。假设平均分配，每个对端最多约 64.3 GB/s。单个对端实际能拿到多少还取决于通信模式和链路利用率。Blackwell NVL72 标出的 130 TB/s 则是整个域的双向合计，约等于 72 × 1.8 TB/s。

### 4.4 NCCL 的角色

NCCL（NVIDIA Collective Communications Library）是 NVIDIA GPU 之间做集合通信的库，PyTorch 分布式的 `nccl` 后端就是调用它。官方文档的描述（2026-11 查阅）：

- **它只管 GPU 之间的通信原语，按拓扑选路**。文档原话说它“topology-aware”，并且“不是一个完整的并行编程框架”。支持 AllReduce、Broadcast、Reduce、AllGather、ReduceScatter、AlltoAll、Gather、Scatter，以及点对点的 send/recv。
- **链路**：机内和跨机都支持，走 PCIe、NVLink、InfiniBand Verbs 或 IP socket。
- **实现方式**：每个集合通信是一个 CUDA kernel，同时处理通信和计算（比如归约时的加法）；API 仿照 MPI，多一个 CUDA stream 参数，所以通信可以和别的 stream 上的计算重叠。
- **算法和协议自动选择**。`NCCL_ALGO` 可选 Ring、Tree、CollnetDirect、CollnetChain、NVLS、NVLSTree、PAT 等，默认不设，由 NCCL 按拓扑和架构选；NVLS 用 NVLink Switch 上的 SHARP 做交换机内归约。`NCCL_PROTO` 可选 LL、LL128、Simple，文档建议一般不要设，只在怀疑某个协议有 bug 时关掉它，并警告在不支持的平台上打开 LL128 可能导致数据损坏。
- **排查入口**：`NCCL_DEBUG=INFO` 打印初始化时选出的拓扑、通道和算法。

**如何读 nccl-tests 的带宽。** `algbw = S / t` 按逻辑数据量和耗时计算，`busbw` 再按通信原语做归一化。all-reduce 的系数是 `2(N_g − 1)/N_g`，reduce-scatter、all-gather 和 all-to-all 是 `(N_g − 1)/N_g`，broadcast 和 reduce 是 1。以 8 卡环形 all-reduce 为例，algbw 约 257 GB/s 时，对应的 busbw 约 450 GB/s。它便于和单卡单方向带宽比较。若要知道某一条物理链路的实际利用率，还需查看链路计数器。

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

除了行最大值 m 和指数和 ℓ，还要保存这一行对应的输出向量。若保存的是已归一化输出 O，先用 `ℓ_旧 · O_旧` 恢复旧分子，再按新的行最大值调整尺度。记新块的得分为 s_j、值向量为 v_j，令 `a = exp(m_旧 − m_新)`。更新公式为

```text
ℓ_新 = a · ℓ_旧 + Σ_j exp(s_j − m_新)
O_新 = (a · ℓ_旧 · O_旧 + Σ_j exp(s_j − m_新) · v_j) / ℓ_新
```

若一直保存未归一化的分子，就只需乘 a 后加上新块贡献，等到最后一块结束再除以 ℓ。两种写法在实数运算中都与整行 softmax 等价。浮点执行时，归约次序不同可能产生舍入误差。

Algorithm 1 的循环结构：外层按块遍历 K、V（块大小 B_c = ⌈M / 4d⌉），内层按块遍历 Q（块大小 B_r = min(B_c, d)）。每个 K、V 块从 HBM 读入一次。内层逐块读取 Q，更新 O 和每行的 m、ℓ。中间的 B_r × B_c 分数块只在片上使用，用完即可释放。

反向需要 P。FlashAttention 不存 P，只存 O 和 m、ℓ，反向时从 Q、K 重算 S 和 P。这就是 FLOPs 变多的来源，用多一点计算换掉 N² 级的读写；在受带宽限制的算子上这笔交换是划算的。

### 5.3 IO 复杂度

论文定理 2：设序列长度 N、头维度 d、SRAM 大小 M，d ≤ M ≤ Nd。

```text
标准注意力：     Θ(Nd + N²)        次 HBM 访问
FlashAttention：Θ(N²d² / M)       次 HBM 访问
```

推导思路（论文的证明概要）：K、V 每次载入 Θ(M) 大小的块，外层共 Θ(Nd / M) 轮；每轮要把 Q 和 O 完整过一遍，每轮 Θ(Nd)，合计 Θ(N²d² / M)。

当 N 足够大、标准实现的 N² 项占主导时，两者的 HBM 访问次数之比为 Θ(M / d²)。这里 M 的单位是元素。假设一块 SRAM 有 100 KiB 可供存储 BF16 元素，M 就是 51,200。d 从 64 增至 128 时，M/d² 从 12.5 降到 3.125。实际读写比还取决于分块方式和常数项。命题 3 排除了在整个容量范围内都能把访问量降到 o(N²d² / M) 的精确算法。

预测运行时间时，还要看改变块大小后计算是否已经成为瓶颈。

- **FlashAttention 的 HBM 访问仍然随 N² 增长**，只是系数小了 d²/M 量级。它省掉的是 N×N 矩阵的读写和存储，没有把注意力的计算量变成线性。
- **SRAM 越大，块越大，读得越少**。论文图 2 中间那幅：块从 64 增大到 512，HBM 读写一直下降；运行时间在 256 之前跟着下降，论文原话是 beyond 256, the runtime is bottlenecked by other factors (e.g., arithmetic operations)。

### 5.4 实现：数一遍 HBM 读写

代码模拟标准注意力和论文 Algorithm 1 的前向，逐次累计 HBM 读写的元素数。固定块宽 Bc，N 增大时，标准实现的 `4N²` 项和分块实现的 `(3d + 4)N²/Bc` 项逐渐占主导。精确的计数比极限为 `4Bc/(3d + 4)`。只有忽略行统计量并用 `M/(4d)` 近似 Bc 时，才得到 `M/(3d²)`。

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
assert np.allclose(O_std, O_fa, atol=1e-10, rtol=1e-10)
# 两个满块加一个尾块，所有得分都相同，输出应等于整段 V 的均值。
# 若把已归一化的旧输出只乘 a 而漏乘 ℓ_旧，这个例子就会失败。
small = np.zeros((5, 2))
values = np.arange(10).reshape(5, 2)
mean_out = flash_attention(small, small, values, M=16, io={"r": 0, "w": 0})
assert np.allclose(mean_out, values.mean(axis=0))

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
# 把行最大值和指数和的读写计入主项，每个查询每轮还要读写 4 个元素。
bc = math.ceil(M / (4 * d))
limit = 4 * bc / (3 * d + 4)
assert round(limit, 2) == 7.84 and ratios[-1] < limit
assert abs(counts(10**7)[0] / counts(10**7)[1] - limit) < 0.001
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

N = 1024 时，标准前向的计数为分块实现的 5.57 倍。N 增至 16,384 时达到 7.63 倍，接近本例的极限 7.84 倍。这里用 NumPy 验证输出和算法的逻辑读写次数，按每元素 2 字节换算强度。论文图 2 测量的是多头注意力的前向和反向，不能用本例直接复现该图的设备计时。

## 6 数值例子：现场估算

下面四个估算是面试里常见的形式：给定模型和硬件，算显存够不够、通信要多久。硬件取第 4.3 节的量级：NVLink 每方向 450 GB/s，IB NDR 每卡 50 GB/s，每卡 80 GB、按 90% 可用（假设值）。通信只算带宽项，不算延迟和重叠。

1. **70B 稠密模型 BF16 推理，32 条会话各 8K 上下文，要几张卡**。模型取 80 层、8 个 KV 头、head_dim 128。权重 70e9 × 2 = 140 GB；每 token KV = 2 × 80 × 8 × 128 × 2 = 327,680 B，32 × 8192 个 token 共 85.9 GB；合计 225.9 GB，按每卡 72 GB 可用要 4 张。只放权重 2 张就够，是 KV 把它推到 4 张。张量并行度一般取 2 的幂，并且要能整除头数。KV 公式见 [inference/01 第 3 节](../../inference/kv-cache-memory/README.md#3-显存估算权重kv激活)。
2. **7B 模型的 BF16 梯度同步。** 单机 8 卡传输 14 GB 梯度，环形 all-reduce 的带宽项约为 `2 × 7/8 × 14 / 450 ≈ 0.0544 s`。扩到 4 机 32 卡，若每台机器只有一个 50 GB/s 的出口供单环使用，机间带宽项约为 542.5 ms。若 8 个环均分消息、各走独立的同速出口，且机内无额外瓶颈，该项降至 67.8 ms。实际并行环数和路径由拓扑与通信库决定，需结合通信日志确认。
3. **张量并行 8 卡，每层 2 次激活 all-reduce**。4096 个 token × hidden 8192 × 2 B = 64 MiB 一次，每层约 522 µs，80 层的一次前向约 41.8 ms。同样的量走 IB 要约 376 ms，这就是 TP 不跨机的原因。每层 2 次的来历见 [training/07 第 3.2 节](../../training/training-systems/README.md#32-张量并行megatron-的列切和行切)。
4. **MoE 的专家并行。** 8 卡各有 4096 个 token，top-8、hidden 4096、BF16。每个目标专家单独收一份向量，均匀路由时每卡每阶段发往其他卡的流量是 `256 × 7/8 = 224 MiB`。分发和合并共 448 MiB，若全走 450 GB/s 的链路，带宽项约 1.04 ms。若改成 2 机各 4 卡，只有一半数据跨机，每卡两阶段跨机 256 MiB，在每卡独享 50 GB/s 时约 5.37 ms，另计机内通信。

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
# 两机各 4 卡，每台机器只有一半目的地在远端。
remote = 2 * dispatch * (1 - 1 / 2)
assert remote == 256 * 2**20 and round(remote / IB * 1e3, 2) == 5.37
# 每个目标专家各收一份向量，未按目标卡去重。
assert dispatch / (tok_per_gpu * hid * 2) == topk

print(f"70B: weights {weights / GB:.0f} GB + KV {kv / GB:.1f} GB = {need / GB:.1f} GB -> {cards} cards")
print(f"7B grad all-reduce: 8 GPU NVLink {t_node * 1e3:.1f} ms, 32 GPU over IB 1 NIC {t_flat * 1e3:.0f} ms, 8 NICs {t_multi * 1e3:.1f} ms")
print(f"TP=8 per layer {per_layer * 1e6:.0f} us, x{layers} layers {per_layer * layers * 1e3:.1f} ms")
print(f"MoE each GPU both phases {2 * leave / 2 ** 20:.0f} MiB; at 450 GB/s {t_nvl * 1e3:.2f} ms, at 50 GB/s {t_ib * 1e3:.1f} ms")
```

运行输出：

```text
70B: weights 140 GB + KV 85.9 GB = 225.9 GB -> 4 cards
7B grad all-reduce: 8 GPU NVLink 54.4 ms, 32 GPU over IB 1 NIC 542 ms, 8 NICs 67.8 ms
TP=8 per layer 522 us, x80 layers 41.8 ms
MoE each GPU both phases 448 MiB; at 450 GB/s 1.04 ms, at 50 GB/s 9.4 ms
```

## 7 工程细节与常见坑

**nvidia-smi 的利用率 100%，不等于算力吃满**

- 即使 `nvidia-smi` 显示 GPU-Util 接近 100%，将模型的有效 FLOPs 除以耗时和对应精度的理论峰值后，得到的模型算力利用率（MFU）仍可能很低。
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
- 可能的原因包括缩放因子更新不及时、大量小值下溢为 0，以及上溢时按转换模式饱和或产生 NaN。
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
| FP8 E4M3 | 很窄（最大 448） | 2⁻³ | 前向的权重和激活、KV | 常配缩放，无 inf，上溢结果取决于转换模式 |
| FP8 E5M2 | 与 FP16 相近（最大 57344） | 2⁻² | 梯度 | 精度最低 |

### 8.3 all-reduce 算法

| 算法 | 延迟项 | 带宽项 | 适合 |
|---|---|---|---|
| ring | 2(N_g − 1)·α | 2(N_g − 1)/N_g · D/β，接近最优 | 大消息、卡数中等 |
| 不分块的二叉树 | 2·log₂N_g·α | 2·log₂N_g · D/β | 只适合很小的消息 |
| 双二叉树（NCCL） | 对数级 | 约 2D/β，接近 ring | 卡数很多、消息中小 |
| 交换机内归约（NVLS、SHARP） | 少 | 归约在交换机里做，GPU 少发数据 | 有 NVLink Switch 或支持 SHARP 的 IB 网络 |

## 9 用总体算术强度估计串行任务会漏掉什么

假设算子 A 对输入做变换，算子 B 必须等待 A 完成后才能消费整个输出。两者都在同一设备执行。下表按十进制单位计算，算力峰值为 100 TFLOP/s，带宽峰值为 500 GB/s。数据是教学设定，未计启动、同步和通信开销。

| 算子 | 运算量 | 显存流量 | 计算下界 | 访存下界 | 单段下界 |
|---|---:|---:|---:|---:|---:|
| A | 0.9 TFLOP | 0.5 GB | 9 ms | 1 ms | 9 ms |
| B | 0.1 TFLOP | 4.5 GB | 1 ms | 9 ms | 9 ms |
| 合计 | 1.0 TFLOP | 5.0 GB | 10 ms | 10 ms | 严格串行至少 18 ms |

把总量代入 roofline 得到 `max(9 + 1, 1 + 9) = 10 ms`。逐段计算再相加得到 `max(9, 1) + max(1, 9) = 18 ms`。前一种估算仍是合法的下界，却隐含允许 A 的计算与 B 的访存重叠。存在整段依赖时，后者是更紧的下界。

```python
from math import isclose

jobs = [(0.9, 0.5), (0.1, 4.5)]  # TFLOP、GB

def lower_bounds(jobs, compute, bandwidth):
    pairs = [(1000*f/compute, 1000*b/bandwidth) for f, b in jobs]
    pooled = max(sum(x) for x in zip(*pairs))
    serial = sum(max(c, m) for c, m in pairs)
    return pooled, serial

assert lower_bounds(jobs, 100, 500) == (10, 18)
assert lower_bounds(jobs, 200, 500) == (10, 13.5)
assert lower_bounds(jobs, 100, 1000) == (10, 13.5)
assert isclose(lower_bounds(jobs, 100, 500)[1] / 13.5, 4/3)
```

单独翻倍计算能力或带宽，总量估计仍给出 10 ms，逐段下界却从 18 ms 降到 13.5 ms。只有在两个版本都恰好达到各自下界时，才能据此预期 4/3 倍加速。下界之比本身不能约束实际加速比。

若把 B 改成可以分块消费，先确认数据依赖是否真的允许重叠，再检查两个算子是否竞争同一带宽。若做算子融合，中间张量可能留在片上，B 的显存流量也要重算。若再加一次跨卡归约，应只把可证明与主路径重叠的那段通信扣去。实际测试可固定形状和数据类型，分别报告单段设备耗时、完整请求耗时，以及有多少请求同时在处理。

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
- NVIDIA，[Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)，2026-12-14 核对 E2M1 的取值及 NVFP4、MXFP4 的块大小。
- NVIDIA，[ConnectX-7 400G Adapters Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/infiniband/connectx-7-datasheet.pdf)（InfiniBand NDR 400 Gb/s，PCIe Gen5 主机接口），2026-11 查阅
- NVIDIA，[DGX H100 User Guide：Introduction](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)（8 张单端口 ConnectX-7 InfiniBand 卡），2026-11 查阅
- NVIDIA，[NCCL User Guide：Overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) 和 [Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)（`NCCL_ALGO`、`NCCL_PROTO`、`NCCL_DEBUG`），2026-11 查阅
- NVIDIA 技术博客，[Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)，2019-02（双二叉树），2026-11 查阅
- NVIDIA，[nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)（algbw 与 busbw），2026-11 查阅
- NVIDIA，[nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)（GPU 利用率的定义），2026-11 查阅
