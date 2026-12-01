# 题目：GPU 与性能基础

> 对应知识章：[README.md](README.md)。先闭卷作答，再看答案。

## core-gpu-001 roofline 模型怎么定义，怎样用它判断一个算子受算力还是受带宽限制
- level: 1
- tags: [core, inference, training]

<details><summary>答案</summary>

**一句话答案**：可达性能 = min(峰值算力, 带宽 × 算术强度)，强度是 FLOPs 除以读写主存的字节；拐点 R = 峰值算力 / 带宽，强度低于 R 受带宽限制，高于 R 受算力限制。

**要点**：
- 出处：Williams、Waterman、Patterson，UCB/EECS-2008-134（2008-10），CACM 2009。原文叫 operational intensity，字节数是经过 cache 过滤后到达 DRAM 的流量；GPU 上对应 HBM 读写。
- 换成时间：t ≥ max(W / F, Q / BW)，两者相等时 W / Q = F / BW，就是拐点。
- 拐点的横坐标是“达到峰值性能所需的最小强度”，由硬件决定，与 kernel 无关。
- roofline 是上界；没用上 Tensor Core、访存不合并、并行度不够会把性能压在 roofline 下面（原文第 4 节的 ceiling）。

**追问链**：
1. 为什么字节数要按 HBM 而不是按寄存器的访问算？→ 片上存储快一个数量级以上，真正限速的是片外流量；同一份数据在片上复用多次只算一次 HBM 读。
2. 算出来受算力限制，实际 MFU 只有 40%，roofline 错了吗？→ 没错，roofline 只给上界；差距来自 ceiling，比如 kernel 启动、tile 量化、流水线没填满，要用 profiler 看具体原因。
3. 同一个 kernel 换到带宽更高的卡上一定变快吗？→ 只有它在拐点左边（带宽受限）时才会；在右边时只看算力。

**易错点**：
- 把算术强度的分母写成“访问寄存器或 cache 的字节”，算出很高的强度。
- 把 roofline 当成性能预测，而不是上界。

</details>

## core-gpu-002 现场估算：H100 SXM 稠密 BF16 约 990 TFLOPS、显存带宽 3.35 TB/s，拐点是多少，为什么不能用 1,979 TFLOPS 算
- level: 1
- tags: [core, inference]

<details><summary>答案</summary>

**一句话答案**：R = 990e12 / 3.35e12 ≈ 295 FLOP/B；1,979 是 2:4 结构化稀疏的峰值，稠密模型用不上，拿它算会得到约 591，把拐点和 MFU 都算错一倍。

**要点**：
- H100 产品页：BF16 Tensor Core 1,979 TFLOPS，脚注 with sparsity；带宽 3.35 TB/s（2026-11 查阅）。
- 本库推理各章统一用 990 和 295，例如 inference/02 第 4.1 节的 Prefill 与 Decode 下界。
- FP8 稠密约 1,979，拐点约 591；但 FP8 权重每元素 1 字节，线性层强度也翻倍，按 token 数算的拐点不变（本章第 2.7 节代码）。

**追问链**：
1. 295 这个数在 Decode 里意味着什么？→ 只看权重时线性层的强度约等于 batch，batch 到约 300 才接近吃满算力；batch=1 时算力几乎全闲。
2. 换成 FP8 权重和 FP8 矩阵乘，拐点对应的 batch 变不变？→ 不变；峰值和强度都翻倍，相互抵消。只量化权重、仍用 BF16 乘时，强度翻倍而峰值不变，需要的 batch 减半。
3. Hopper 架构博客写 BF16 稠密 1000，和 990 哪个对？→ 博客是发布前的预估值，以产品页最终标称为准；量级相同，不影响结论。

**易错点**：
- 直接拿产品页的带稀疏数字当峰值。
- 把 3.35 TB/s 记成 3.3 或按 TiB 换算。

</details>

## core-gpu-003 矩阵乘 C[m,n] = A[m,k]·B[k,n] 的算术强度怎样随形状变化，m 个 token 乘 4096×4096 的 BF16 权重要多少 token 才越过 H100 的拐点
- level: 2
- tags: [core, inference, training]

<details><summary>答案</summary>

**一句话答案**：I = 2mnk / (s(mk+kn+mn))；BF16 方阵 I = n/3，瘦矩阵 I ≈ m。解 mh/(2m+h) ≥ 295 得 m ≈ 346，比 295 多是因为激活读写也算字节。

**要点**：
- 推导：瘦矩阵 k = n = h 时 I = (2/s)·mh/(2m + h)，BF16 下 I = mh/(2m + h)；解出 m ≥ R·h/(h − 2R)。
- h = 4096 时 345.4，取整 346；h = 8192 时 319；h 越大越接近 295（本章第 2.7 节代码）。
- 方阵 n = 256 时强度约 85，带宽受限；n = 1024 时约 341，越过拐点。
- 这是理想复用的上界；tile 小时同一块数据要从 HBM 读多遍，实际强度更低。

**追问链**：
1. 为什么 Decode batch=64 仍受带宽限制？→ 强度约 62，远低于 295；每步都要把全部权重读一遍，只被 64 个 token 摊。
2. Prefill 2,000 token 为什么受算力限制？→ 强度约 2,000，在拐点右边；时间下界看 FLOPs，2N × 2000 / 990 TFLOPS。
3. 长上下文 Decode 加 batch 能越过拐点吗？→ 不能；注意力要读每条序列自己的 KV，batch 越大 KV 读得越多，强度有上限，见 inference/01 第 2.3 节。

**易错点**：
- 忘了 FLOPs 里的系数 2（一次乘加算两次运算）。
- 只算权重字节，得出“batch 295 就够”的结论，不说明这是忽略激活的近似。

</details>

## core-gpu-004 kernel 融合为什么能加速逐元素算子，它省掉的是什么
- level: 1
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：逐元素算子每个元素只算一两次、却要读写 2s 字节，强度远小于 1，时间完全由 HBM 读写决定；融合后中间结果留在寄存器，三次读写变一次，时间约降到三分之一，运算量不变。

**要点**：
- 本章算例：8K token × hidden 4096 的 BF16 激活，一次读写约 134 MB；三个逐元素算子不融合约 120 µs，融合后约 40 µs；运算本身按 990 TFLOPS 只要约 0.1 µs。
- 矩阵乘后接逐元素算子（epilogue 融合）几乎白赚，输出 tile 本来就在寄存器里。
- 需要整行信息的归约（softmax）夹在两个矩阵乘之间时没法直接融合，FlashAttention 用在线 softmax 解决。

**追问链**：
1. 融合后强度还是小于 1，还能怎么加速？→ 只能继续减字节：更低精度存激活、把它并进前后的矩阵乘，或者干脆不物化。
2. 对受算力限制的大矩阵乘做融合收益大吗？→ 小；它的时间由 FLOPs 决定，省下的读写本来就和计算重叠了。
3. 怎么确认融合生效？→ profiler 看 kernel 数量和名字，Nsight Compute 看该 kernel 的显存吞吐占峰值的比例。

**易错点**：
- 说融合“减少了计算量”。
- 以为融合对所有算子收益相同，不区分带宽受限和算力受限。

</details>

## core-gpu-005 从位布局推一遍 FP16、BF16、FP8 E4M3、E5M2 的范围与精度，E4M3 的最大值为什么是 448
- level: 2
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：指数位定范围，尾数位定精度，最小正规数 2^(1−bias)。E4M3 不要 inf、NaN 只留一种，指数全 1 的 7 个编码用来表示 256 到 448；按 IEEE 规则最大只有 240。

**要点**：
- FP8 论文 Table 1（Micikevicius 等，arXiv 2209.05433）：E4M3 偏置 7，最大 1.75 × 2⁸ = 448，最小正规 2⁻⁶，最小次正规 2⁻⁹；E5M2 偏置 15，最大 1.75 × 2¹⁵ = 57344，最小正规 2⁻¹⁴，最小次正规 2⁻¹⁶。
- 跨度：E4M3 18 个 binade（按 IEEE 规则 17 个），E5M2 32 个。
- BF16 = 截短的 FP32，范围相同、间隔 2⁻⁷；E5M2 = 截短的 FP16，最小正规数都是 2⁻¹⁴。
- 论文说再省掉 −0 和 −NaN 还能多出 480，但会破坏正负对称、整数比较排序的性质，没有这样做。

**追问链**：
1. E4M3 没有 inf，上溢怎么办？→ 饱和到 ±448，或按转换模式变 NaN；FP32 的 inf 和 NaN 转 E4M3 都变 NaN。
2. 为什么前向用 E4M3、梯度用 E5M2？→ 前向的权重和激活需要精度，梯度的动态范围大需要指数位；论文推荐的就是这个分工。
3. 在正规区间里，两种 FP8 的舍入误差差多少？→ 相对误差上限是半个间隔，E4M3 2⁻⁴、E5M2 2⁻³；本章模拟的平均误差约 2.3% 对 4.5%。

**易错点**：
- 把 E4M3 的最大值算成 240，或者说它有 inf。
- 说 BF16 比 FP16“精度更高”；BF16 范围更宽，精度更低。

</details>

## core-gpu-006 FP8 为什么必须配缩放因子，上溢时为什么不能像 FP16 动态 loss scaling 那样跳步
- level: 2
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：E4M3 最小正规数约 0.0156，1e−4 量级的值直接下溢；先乘缩放因子把最大值对齐 448 再转，用完乘倒数还原。范围窄、上溢频繁，跳步会跳掉太多步，所以改用饱和。

**要点**：
- FP8 论文第 2 节：缩放因子让张量最大绝对值接近格式最大值；有的网络需要 per-tensor 缩放，因为 FP8 范围盖不住所有张量的重要值；上溢的值饱和到最大可表示值。
- 矩阵乘里还原在每个点积结束时做一次，摊到许多乘加上，代价可忽略。
- 本章模拟：标准差 1e−4 的 10,000 个数直接转 E4M3 全部变 0，E5M2 约 5.8% 变 0；缩放后 E4M3 的还原误差低于 2⁻⁴ 倍最大值。
- 混合精度训练里的 loss scaling 规则见 training/07 第 6 节。

**追问链**：
1. 缩放因子为什么不做成可编程的指数偏置？→ 偏置只能等价于 2 的幂缩放，软件缩放因子可以是任意实数，更灵活；论文因此保留 IEEE 式偏置。
2. 缩放因子按什么更新？→ 按张量 amax 的统计（比如最近若干步的最大值）选，让最大值接近 448；amax 跳变时要能跟上。
3. 哪些层通常留在 BF16？→ 范围特别大或对误差敏感的层，比如输出层、部分注意力投影；判断依据是该层的 amax 波动和量化后为 0 的比例。

**易错点**：
- 以为 FP8 和 BF16 一样可以直接转换不缩放。
- 把 FP16 的跳步机制照搬到 FP8。

</details>

## core-gpu-007 ring all-reduce 和树形 all-reduce 的步数、延迟和带宽项各是多少，NCCL 的双二叉树解决了什么
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：ring 走 2(N−1) 步，带宽项接近最优，延迟随卡数线性增长；树 2·log₂N 轮延迟低，但不分块时每轮搬整份数据。双二叉树两棵树各跑一半数据，兼得满带宽和对数延迟。

**要点**：
- α-β 模型：t_ring = 2(N−1)α + 2(N−1)/N·D/β；不分块的树 2·log₂N·(α + D/β)；流水化的树约 (2·log₂N + c)α + 2D/β。
- 本章算例（256 卡、50 GB/s、α = 5 µs 假设）：1 MB 时 ring 2.59 ms、树 0.40 ms；1 GB 时 ring 42.4 ms、不分块的树 320.1 ms、流水化的树 40.4 ms。
- NVIDIA 博客（2019-02）：ring 延迟随 GPU 数线性增长，几百卡以上扩展不动；双二叉树在 Summit 24k GPU 上比 ring 快至多 180 倍（博客报告）；带宽更高时 NCCL 自动切回 ring。
- ring 每卡发送量的推导见 training/07 第 3.1 节。

**追问链**：
1. 单棵二叉树为什么用不满带宽？→ 叶子只发不收、根只收不发，一半左右的链路方向闲着；双二叉树让每个 rank 在一棵树里当叶子、在另一棵里当内部节点。
2. 小张量很多时怎么减轻延迟项？→ 合成桶再通信（DDP 的 bucket），减少通信次数。
3. NVLS 或 SHARP 改变了什么？→ 归约在交换机里做，GPU 只发一份数据、收一份结果，延迟和数据量都变少。

**易错点**：
- 说 ring 的通信量随卡数线性增长（增长的是步数和延迟，不是每卡数据量）。
- 认为树永远比 ring 好，忽略大消息时的带宽项。

</details>

## core-gpu-008 现场估算：7B 模型数据并行，BF16 梯度 14 GB，单机 8 卡 NVLink（每方向 450 GB/s）和 4 机 32 卡（机间每卡 IB NDR 400 Gb/s）各自 ring all-reduce 要多久
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：单机 2×7/8×14 GB / 450 GB/s ≈ 54 ms；32 卡大环受机间 50 GB/s 限制，2×31/32×14 GB / 50 GB/s ≈ 543 ms，慢约 10 倍。

**要点**：
- 单位：NVLink 900 GB/s 是 18 条链路双向合计，每方向 450 GB/s；IB 400 Gb/s = 50 GB/s。
- DGX H100 每张 GPU 配一个 400 Gb/s 的 ConnectX-7 InfiniBand 端口（DGX H100 用户手册）。
- 只算带宽项；实际训练会分桶、与反向重叠，并用分层算法（机内先归约，机间只传一份），露出来的时间更小。
- 本章第 6 节代码核对：54.4 ms 和 542.5 ms。

**追问链**：
1. 张量并行 8 卡，4096 token × hidden 8192 的激活每层 2 次 all-reduce，80 层前向要多久？→ 每次 64 MiB，每层约 522 µs，80 层约 42 ms；走 IB 约 376 ms，所以 TP 不跨机。
2. nccl-tests 显示 busbw 450 GB/s、algbw 257 GB/s，哪个该和硬件峰值比？→ busbw；它乘了 2(N−1)/N，对应每条链路承载的带宽，和卡数无关。
3. 跨机慢 10 倍，训练怎么还能扩展？→ 数据并行的通信可以和反向重叠，且每步只做一次；分层 all-reduce 让机间只传一份数据。

**易错点**：
- 把 900 GB/s 当单方向带宽，时间估少一半。
- 把 400 Gb/s 当成 400 GB/s，时间估少 8 倍。

</details>

## core-gpu-009 现场估算：MoE 专家并行 8 卡，每卡 4096 个 token、top-8、hidden 4096、BF16，一层的 all-to-all 要传多少数据、走 NVLink 和走 IB 各要多久
- level: 3
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：每卡发 4096×8×4096×2 B = 256 MiB，均匀路由时 224 MiB 出本卡；dispatch 加 combine 两次，NVLink 约 1 ms，IB 约 9.4 ms。

**要点**：
- all-to-all 每 rank 发送 (N−1)/N·D，D = token 数 × top-k × h × s，随 top-k 线性增长。
- 和 all-reduce 不同，每块数据目的地固定，不能用 ring 把发送量压成常数；跨机时每块都要过机间网络。
- 每个 MoE 层前向一次 dispatch、一次 combine，反向再来两次。
- 本章第 6 节代码核对：224 MiB，NVLink 1.04 ms，IB 9.4 ms。

**追问链**：
1. 路由不均匀会怎样？→ 热门专家所在的卡收得多，all-to-all 的时间由最慢的那张卡决定；要用负载均衡损失或容量上限控制。
2. 怎样减少机间的 all-to-all？→ 把专家并行限制在 NVLink 域内，或者限制每个 token 只路由到少数几台机器上的专家，再在机内转发。
3. 推理时专家并行的通信和训练有什么不同？→ Decode 每步 token 少，数据量小，延迟项占主导；Prefill 和训练更接近带宽受限。

**易错点**：
- 忘了乘 top-k，或者忘了 dispatch 和 combine 是两次。
- 把 all-to-all 当成 all-reduce 套 2(N−1)/N 的公式。

</details>

## core-gpu-010 FlashAttention 为什么快，它的 HBM 访问复杂度是多少，为什么 FLOPs 变多反而更快
- level: 2
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：标准注意力把 N×N 的 S、P 写回 HBM，读写 Θ(Nd+N²)；FlashAttention 分块加在线 softmax，读写降到 Θ(N²d²/M)。FLOPs 变多，省的是瓶颈所在的读写。

**要点**：
- Dao 等，arXiv 2205.14135，定理 2；命题 3 证明在所有 SRAM 大小上，精确注意力不能渐近地少于 N²d²/M 次 HBM 访问。
- 在线 softmax：每块记行最大值 m 和指数和 ℓ，新块进来时旧结果乘 e^(m_旧 − m_新) 修正，结果精确相等。
- 论文图 2（GPT-2 medium，序列 1024，A100，前向加反向）：GFLOPs 66.6 对 75.2，HBM 读写 40.3 GB 对 4.4 GB，时间 41.7 ms 对 7.3 ms（论文报告）。
- 本章模拟（N = 1024、d = 64、M = 98,304 个元素）：读写少约 5.6 倍，N 增大时趋向 M/(3d²) = 8。

**追问链**：
1. FlashAttention 把注意力的复杂度变成线性了吗？→ 没有；FLOPs 仍是 O(N²d)，HBM 访问也还是 N² 级，只是系数小了 d²/M；省下的是 N×N 矩阵的存储，激活显存从 O(N²) 变成 O(N)。
2. 为什么 SRAM 越大越快？→ 块越大，外层循环轮数 Nd/M 越少，Q 和 O 被重复读写的次数越少；论文图 2 中间那幅块从 64 到 512 时读写和时间都下降。
3. 什么情况下框架会悄悄回退到标准实现？→ 不支持的 mask、dtype 或 head_dim；现象是注意力显存随序列长度平方增长，要在 profiler 里看实际 kernel。

**易错点**：
- 说 FlashAttention 是近似注意力。
- 说它减少了计算量；它的 FLOPs 反而更多。

</details>

## core-gpu-011 现场估算：HGX B200 整机（8 卡）标称 BF16 36 PFLOPS（稀疏）、FP4 72 PFLOPS（稠密），DGX B200 带宽合计 64 TB/s，每 GPU 的稠密算力、带宽和 BF16 拐点各是多少，NVLink 5 的 1.8 TB/s 是什么口径
- level: 2
- tags: [core, inference, training]

<details><summary>答案</summary>

**一句话答案**：NVLink 5 的 1.8 TB/s 是每卡双向合计。每卡 BF16 稠密 2.25 PFLOPS、FP4 稠密 9 PFLOPS、带宽 8 TB/s，BF16 拐点约 281，与 H100 相近。

**要点**：
- 官方页只给整机或超级芯片：HGX B200 的 FP8、BF16 只写稀疏，稠密是一半；FP4 写“稀疏 | 稠密”两个数。
- GB200 超级芯片 = 1 Grace + 2 Blackwell，每 GPU BF16 稠密 2.5 PFLOPS、带宽 8 TB/s、186 GB，和 B200 的数不同，按实际系统取。
- 算力约 2.27 倍、带宽约 2.39 倍，所以 Decode 仍受带宽限制；70B BF16 每步读权重下界从 41.8 ms 降到约 17.5 ms。
- FP4 拐点约 1,125，但权重半字节，线性层强度也乘 4，按 token 数算的拐点几乎不变（h = 4096 时约 327）。
- Blackwell 发布新闻稿：第五代 NVLink 每 GPU 1.8TB/s bidirectional；NVL72 的 130 TB/s 是 72 × 1.8 TB/s 的合计。

**追问链**：
1. 拿 18 PFLOPS 的 FP4 算 MFU 会怎样？→ 那是稀疏峰值，稠密模型用不上，MFU 被算低一半。
2. Hopper 的 900 GB/s 和 Blackwell 每方向的 900 GB/s 能直接比吗？→ 不能，前者是双向合计（每方向 450），后者是单方向，Blackwell 是 Hopper 的 2 倍。
3. 换到 B200 后小 batch Decode 能快多少？→ 带宽受限时看带宽比，约 2.4 倍；算力的提升用不上。

**易错点**：
- 把整机或超级芯片的数当成单卡。
- 混用 B200 和 GB200 的每 GPU 数字，或者稀疏和稠密混算。

</details>
