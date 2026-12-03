# 题目：MoE 推理与专家并行

> 对应知识章：[README.md](README.md)。先闭卷作答，再看答案。

## infer-moe-001 MoE 推理省了什么、没省什么：显存和带宽分别按哪个参数量算
- level: 1
- tags: [inference, core]

<details><summary>答案</summary>

**一句话答案**：路由结果事先不知道，所有专家都要放在显存里，显存按总参数算；batch 为 1 时每步只读 k 个专家，带宽和计算按激活参数算。batch 变大后读到的专家变多，带宽优势消失，只剩计算量少。

**要点**：
- MoE 层：路由器为每个 token 选 k 个专家，输出按路由权重加权求和；每个 token、每一层选的专家都可能不同。
- Mixtral 8x7B：总参数约 46.7B，激活约 12.9B，比值约 3.6；DeepSeek-V3：671B 和 37B，比值约 18（论文数字，可从 config 数出）。
- 路由专家占 96% 以上的参数，量化、卸载、专家并行处理的都是这一块。
- DeepSpeed-MoE 论文的“悖论”：最好情况每个 token 只走基础模型大小的路径；最坏情况一个 batch 要读整个模型。

**追问链**：
1. 按激活参数估显存会怎样？→ 少估好几倍，加载就 OOM；Mixtral BF16 要约 93 GB，不是 26 GB。
2. 为什么不能只把要用的专家放在显存里？→ 要用哪些专家要等这一层的路由算完才知道，现搬只能走 PCIe 之类的慢通道，见卸载方案的速度上限。
3. 每 token 计算按激活参数算，那 Prefill 是不是比同样大小的稠密模型快？→ 是，Prefill 受算力限制，计算量按激活参数算；但要求专家负载均衡，否则一层要等最忙的专家。

**易错点**：
- 把“激活参数少”直接等同于“推理快、省显存”，不区分显存、带宽和计算。
- 忘了非专家部分（注意力、嵌入）每个 token 都要读。

</details>

## infer-moe-002 推导：b 个 token 各自从 E 个专家里均匀独立地选 k 个，一层期望读到多少个不同专家
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：单个专家不被任何 token 选中的概率是 (1 − k/E)^b，由期望的线性性 D(b) = E·(1 − (1 − k/E)^b)。b = 1 时等于 k，b 增大时趋向 E。

**要点**：
- 推导：单个 token 选中专家 i 的概率 k/E；b 个 token 都不选的概率 (1 − k/E)^b；对 E 个指示变量求和取期望。
- 期望的线性性不要求各专家的指示变量独立。
- 读到 90% 专家所需的 batch：b = ln 0.1 / ln(1 − k/E)。8 选 2 约 8，256 选 8 约 72.5。
- 256 选 8 在 b = 8 时已读到约 57 个专家，b = 128 时约 252 个。

**追问链**：
1. 真实路由不均匀时结果偏向哪边？→ 有热点和时间局部性时，读到的不同专家更少，带宽省一点，但 token 集中在少数专家，负载更不均。
2. 这个式子还在哪里用到？→ 投机解码验证 γ + 1 个 token 相当于 b = γ + 1，MoE 上验证要读更多专家，加速比偏低。
3. 怎样用它估一步 Decode 的读取量？→ 非专家参数全读，加上每层 D(b) 个专家各读一次；乘以每参数字节数再除以带宽得到单步下界。

**易错点**：
- 写成 b·k（忘了重复选中同一个专家只读一次），或者以为必须假设各专家之间独立才能求和。
- 把“有放回”和“不放回”混淆：每个 token 选的 k 个专家互不相同，单个专家被选中的概率是 k/E。

</details>

## infer-moe-003 估算：Mixtral 8x7B（32 层、8 选 2、单专家约 1.76 亿参数、总参数约 46.7B）FP8 放在 3.35 TB/s 的 H100 上，batch 从 1 到 8，单步 Decode 时间和吞吐上限怎么变
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：b = 1 读约 12.9 GB，单步约 3.8 ms；b = 8 每层读到约 7.2 个专家，一步读约 42 GB，单步约 12.6 ms。时间变成 3.3 倍，吞吐只涨约 2.4 倍。

**要点**：
- 非专家参数约 1.6B，每步都读。
- D(8) = 8·(1 − 0.75^8) ≈ 7.2；读取 = 1.6e9 + 32 × 7.2 × 1.76e8 ≈ 42.2e9 字节。
- 单步下界 = 读取字节 / 3.35 TB/s；吞吐上限 = b / 单步时间：260 → 635 token/s。
- b ≥ 16 后几乎读满 8 个专家，单步时间不再增长（约 13.9 ms），吞吐又随 batch 线性增长。
- 同样 46.7B 的稠密模型每步读 46.7 GB：MoE 的优势在 b = 1 时约 3.6 倍，b = 8 时只剩约 1.1 倍。

**追问链**：
1. 这个估算漏了什么？→ KV 读取、kernel 效率、路由偏好、注意力计算；结果是下界。
2. 换成 BF16 结论变吗？→ 所有时间翻倍，相对关系不变；总权重 93 GB 一张 80 GB 卡放不下。
3. 什么时候专家 GEMM 开始受算力限制？→ 每个专家分到的 token 数 b·k/E 接近算力带宽比约 295，即 b 约 1,180，是稠密模型的 E/k = 4 倍。

**易错点**：
- 按 batch = 1 的速度乘以 batch 估吞吐。
- 只算专家，漏掉非专家参数，或者把读取按总参数一次算死。

</details>

## infer-moe-004 为什么 MoE 要比稠密模型大得多的 batch 才能吃满算力，这和大规模专家并行有什么关系
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：单个专家的强度约等于它分到的 token 数 b·k/E，只有稠密 FFN 的 k/E，batch 要大 E/k 倍；大规模 EP 靠很多注意力副本把 token 汇到同一组专家上来凑 batch。

**要点**：
- 专家分到 n 个 token：2·P_e·n FLOPs，读 P_e·s 字节；BF16 时强度约 n。
- H100 SXM：990 TFLOPS / 3.35 TB/s ≈ 295 FLOP/B；DeepSeek-V3（256 选 8）需要 b ≈ 9,440。
- DeepSeek-V3 Decode：注意力 DP80，专家 EP320，整个部署一步约 9,100 个 token，每个专家约 256 个（论文说通常不超过 256）。
- 论文说 Decode 时每个专家的 batch 仍受访存限制，所以 MoE 部分只需很少的 SM。

**追问链**：
1. 在拐点以下多给专家一些 token 会怎样？→ 读权重的时间不变，计算时间增加但仍被读取掩盖，几乎不加时间。
2. 单机能不能做到？→ 单机一个副本的 batch 通常远小于上万，只能停在受带宽限制的区间；这时 MoE 的优势主要是小 batch 的延迟。
3. 汇 token 的代价是什么？→ 每层两次跨卡 all-to-all，以及负载不均带来的等待。

**易错点**：
- 以为 MoE 计算量少，所以更容易受带宽限制是“好事”：实际是算力闲置。
- 把强度写成 b，忘了除以 E/k。

</details>

## infer-moe-005 专家并行一层 MoE 要做哪两次 all-to-all，怎样估算它的字节数和时间
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：路由后 dispatch 把隐藏向量发到所选 k 个专家的卡，专家算完 combine 发回原卡加权求和。每 token 每层发收各 k 份 d 维向量；时间 ≈ 字节/带宽 + 随卡数增长的延迟项。

**要点**：
- 每个 MoE 层两次，DeepSeek-V3 58 个 MoE 层，一步 Decode 116 次。
- 负载均衡时，每卡发出的向量数等于自己专家收到的向量数。DeepSeek-V3 Decode 每卡约 256 份 × 7168 维；FP8 dispatch、BF16 combine、IB 50 GB/s 时每层约 110 µs，比读一个专家（约 26 µs）长 4 倍多。
- DeepSeek-V3 限制每个 token 最多发到 4 个节点，先 IB 跨节点再 NVLink 转发；Decode 用 IB 点对点直传加 IBGDA。
- DeepSpeed-MoE 的分层 all-to-all 把跳数从 O(p) 降到 O(G + p/G)，通信量翻倍，小 batch 时划算。

**追问链**：
1. 通信这么长怎么藏？→ 两个微批重叠：一个微批算注意力时，另一个做 dispatch、MoE、combine。DeepSeek-V3 在 Prefill 已采用，Decode 上论文写的是还在探索。
2. dispatch 和 combine 精度一样吗？→ DeepSeek-V3 训练时 dispatch 前量化成 FP8，combine 保留 BF16。
3. 和 TP 一起用时能省什么？→ TP 组内数据相同，all-to-all 只需在 TP rank 相同的卡之间做，延迟从 O(p) 降到 O(p/L)（DeepSpeed-MoE）。

**易错点**：
- 只记一次 all-to-all，漏掉 combine。
- 只算带宽项；Decode 消息小，延迟项常常更重要。

</details>

## infer-moe-006 热点专家为什么会拉长 MoE 推理的尾延迟，冗余专家怎么缓解
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：EP 下一层等最忙的卡，热点专家决定这一层耗时，各层累加且随内容变化，表现为 TPOT 抖动、P99 变差。冗余专家复制高负载专家分摊 token，按统计负载重排并定期更新。

**要点**：
- 不均的两个来源：系统性热点（随输入分布变）；有限 token 带来的随机波动（token 越少越大，冗余专家消不掉）。
- 模拟（Zipf 热度假设，256 专家、32 卡）：静态放置 max/mean 约 1.8；复制 32 个最热专家并重排后约 1.16。
- DeepSeek-V3 Prefill：32 个冗余专家，每卡 8 个原有专家加 1 个冗余；约每 10 分钟按线上统计调整；节点内重排，不增加跨节点流量。Decode：每卡 1 个专家，64 张卡放冗余和共享专家。
- 引擎：vLLM 的 EPLB（`window_size`、`step_interval`、`num_redundant_experts`），冗余专家数加路由专家数要能被 EP 卡数整除。

**追问链**：
1. 冗余专家的代价？→ 显存，DeepSeek-V3 每卡多 1 个冗余专家约多 2.4 GB；以及重排时搬权重。
2. Prefill 和 Decode 受影响一样吗？→ Prefill 受算力限制，max/mean 直接是减速比；Decode 专家在拐点以下时多分 token 几乎不加计算，主要影响通信，热点超过拐点后才受算力限制。
3. 为什么不直接给专家设容量上限、丢掉多余 token？→ 会改变模型输出，而且结果取决于同 batch 的其他请求；DeepSeek-V3 推理不丢 token，靠部署策略保持均衡。

**易错点**：
- 只看平均吞吐，不看各卡 max/mean 和 P99。
- 以为训练时负载均衡了推理就一定均衡：推理负载分布和训练数据不同。

</details>

## infer-moe-007 DeepSeek-V3 的 Prefill 和 Decode 为什么采用不同的并行配置
- level: 3
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：Prefill 受算力限制，EP32 已让每个专家分到足够 token，卡少通信延迟小；Decode 受访存和通信延迟限制，EP320 每卡只读一个专家，DP80 把 token 汇到专家上。

**要点**：
- Prefill：EP32，每卡 8 个专家 + 1 个冗余专家；all-to-all 先 IB 再 NVLink；两个微批重叠计算和通信；浅层稠密 MLP 用 TP1。
- Decode：EP320，64 张卡放冗余专家和共享专家；共享专家当作必选的路由专家，每 token 选 9 个；IB 点对点直传加 IBGDA。
- 注意力用小 TP（TP4）加 DP：TP 通信开销小；MLA 纯 TP 时每卡存全量 KV，DP 时每卡只存自己请求的 KV。
- 引擎里对应 PD 分离：Prefill 用 DeepEP 高吞吐模式，Decode 用低延迟模式（兼容 CUDA Graph）。

**追问链**：
1. Decode 为什么只给 MoE 部分很少的 SM？→ 每卡只加载一个专家，访存少，MoE 部分少用 SM 不影响整体，把算力留给注意力。
2. 动态冗余是什么？→ 每卡放更多专家（如 16 个），每步只激活 9 个，每层 all-to-all 前现算全局最优路由；论文在 Prefill 部分（3.4.1 节）提出，写明还在探索，不是已上线的做法。
3. 不做 PD 分离、同一套 EP 跑混合负载会怎样？→ 两种 kernel 只能选一种；vLLM 文档说 DeepEP kernel 在混合负载下可能表现很差。

**易错点**：
- 把两阶段的配置记混，或以为卡越多越好：Prefill 卡多了只增加通信。
- 只记数字，说不出每个选择对应的瓶颈。

</details>

## infer-moe-008 为什么 MoE 推理常用“注意力 DP、专家 EP”，而不是全部 TP
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：非专家参数小且每个 token 都用，按 DP 复制；专家参数大且只用 k 个，按 EP 分卡，每卡只读本卡专家。全 TP 每卡读所有被选专家的一片、每层 all-reduce，MLA 还复制 KV。

**要点**：
- 非专家参数约占 3%，路由专家约 97%。
- vLLM：`--enable-expert-parallel`，EP 大小 = TP × DP；TP = 1 时注意力在各 DP rank 复制，TP > 1 时在 DP 组内按 TP 切。不开 EP 时 MoE 按 TP × DP 的 TP 组切。
- SGLang：DeepEP 等后端要求 ep_size = tp_size；ep_size < tp_size 的混合配置只能用默认的 all-reduce / all-gather 分发。
- DeepSpeed-MoE：节点内 TP、跨节点 DP 管非专家参数；卡数多于专家数时对单个专家再切分。

**追问链**：
1. 全部 TP 有什么好处？→ 实现简单，通信模式固定，没有负载不均；单机能放下、并发低时可以用。
2. 注意力 DP 的代价？→ 各 DP 副本的 batch 大小和序列长度不同，注意力耗时不齐，MoE 层要等最慢的副本；每个副本都放一份注意力权重。
3. EP 卡数是不是越大越好？→ 不是，小 batch 时 all-to-all 受延迟限制，延迟项随卡数增长；跨节点后带宽也低。

**易错点**：
- 把 EP 说成“另一种 TP”：EP 不切单个专家的矩阵，通信是 all-to-all 而不是 all-reduce。
- 忘了 MLA 在纯 TP 下的 KV 复制问题。

</details>

## infer-moe-009 估算：Mixtral 8x7B 专家按 2.6 bit 卸载到 CPU 内存，经 16 GB/s 的 PCIe 按需拷到 GPU，batch=1 时速度上限是多少
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：单专家 2.6 bit 约 57 MB，每 token 用 32×2=64 个，全未命中约 3.7 GB，16 GB/s 下上限约 4.4 token/s；命中率 h 时上限乘 1/(1−h)。

**要点**：
- 卸载论文（arXiv 2312.17238）：每层 LRU 缓存最近用过的专家，加上用前面层的隐藏状态投机预取下一层的专家；注意力 4 bit、专家 2 或 3 bit。
- 论文报告完整方案在 T4、RTX 3060、RTX 3080 Mobile、A100 上每秒 2 到 4 个 token，瓶颈在主机到设备的带宽。
- 对照：BF16 常驻 H100 时 batch = 1 的上限约 130 token/s；PCIe 比 HBM 慢约 200 倍。
- 命中率从 50% 到 75%，上限翻倍，比从 0 到 50% 更值钱。

**追问链**：
1. LRU 为什么有效？→ 相邻 token 常复用同一批专家（Mixtral 论文在较深层观察到明显高于随机的重复率）。
2. 多并发时会怎样？→ 每层要用的专家按 D(b) 增长，缓存失效，PCIe 流量成倍增长；卸载只适合单用户。
3. 为什么专家压得比注意力更狠？→ 专家占绝大多数参数，压它省得多；注意力参数少、每个 token 都用，保留高精度代价小。

**易错点**：
- 用 GPU 显存带宽而不是 PCIe 带宽估卸载速度。
- 忘了每层都要用 k 个专家，只按 k 个算总量。

</details>
