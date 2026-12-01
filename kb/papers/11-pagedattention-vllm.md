# 11 PagedAttention 与 vLLM：分页管理 KV Cache

> 论文：Efficient Memory Management for Large Language Model Serving with PagedAttention
> 作者：Woosuk Kwon、Zhuohan Li（两人为共同一作）、Siyuan Zhuang、Ying Sheng、Lianmin Zheng、Cody Hao Yu、Joseph E. Gonzalez、Hao Zhang、Ion Stoica（UC Berkeley、Stanford、UC San Diego 等）
> arXiv：[2309.06180](https://arxiv.org/abs/2309.06180)，v1 2023-09-12（SOSP 2023）
> 相关章节：[inference/01 KV Cache 与显存估算](../tracks/inference/01-kv-cache-memory/README.md#5-pagedattention)、[inference/02 批处理与 PD 分离](../tracks/inference/02-batching-pd/README.md)、[inference/05 Agent 服务](../tracks/inference/05-agent-serving/README.md)
> 相关方向：inference

## 1 解决什么问题

**服务吞吐受显存限制**。Decode 阶段每步只处理一个 token，是访存受限的，要提高吞吐就要把更多请求放进一个 batch。论文图 1 的例子：A100 40GB 上服务 13B 模型，约 65% 显存是权重（26GB），近 30% 是 KV Cache，剩下少量给激活。能放多少请求，基本由 KV Cache 的显存决定。Decode 为什么受带宽限制，见 [inference/01 第 2.3 节](../tracks/inference/01-kv-cache-memory/README.md#23-每步读写多少字节为什么-decode-受带宽限制)。

KV Cache 很大，论文的算例（第 3 节）：OPT-13B 每个 token 的 KV 要

```
2（K 和 V） × 5120（隐藏维度） × 40（层数） × 2（FP16 字节） = 800 KB
```

一个 2048 token 的请求最多要 1.6 GB。这个式子的一般形式（按 KV 头数和头维度写）见 [inference/01 第 3.1 节](../tracks/inference/01-kv-cache-memory/README.md#31-三个公式)。论文还指出 GPU 算力增长快于显存容量（A100 到 H100 FLOPS 翻倍以上，显存仍最多 80GB），显存会越来越成为瓶颈。

**已有系统的做法和浪费**（3.1 节、图 3）。当时的系统（FasterTransformer、Orca）把一个请求的 KV Cache 存成连续张量，因为深度学习框架的大多数算子要求连续内存。输出长度事先未知，就按请求的最大可能长度预分配一整块。这带来三种浪费：

| 浪费 | 含义 | 什么时候知道是浪费 |
|---|---|---|
| 预留（reserved） | 为将来的 token 预留、暂时没用的空间。最终会用上，但整个请求期间都占着，别的请求用不了 | 不是纯浪费，但占位时间长 |
| 内部碎片（internal fragmentation） | 按最大长度分配，实际生成得短，多出来的永远用不上 | 请求采样结束后才知道 |
| 外部碎片（external fragmentation） | 每个请求预分配的大小不同，分配器（如 buddy allocator）在块之间留下的空隙 | 服务请求前就知道用不上 |

第三列是 3.1 节原文的区分：外部碎片和内部碎片都是纯浪费，预留最终会被用到。图 3 的例子：请求 A 最大长度 2048，prompt 7 个 token，已生成 1 个，“2 slots future used”是预留，“2038 slots never used”是内部碎片；请求 B 最大长度 512，“507 slots never used”。

论文的测量（图 2，6.2 节实验期间的平均值）：已有系统里真正存放 token 状态的 KV 显存只占 20.4% 到 38.2%，vLLM 为 96.3%。从图 2 柱上的标注读出的分项（单位 %，按图例的堆叠顺序推断，原文正文只给了 20.4% 到 38.2% 这个范围）：Orca (Max) 为 token 状态 20.4、预留 13.3、内部碎片 57.3、外部碎片及其他 8.9；Orca (Pow2) 为 26.8、17.9、13.6、41.6；Orca (Oracle) 为 38.2、25.2、无内部碎片、36.6；vLLM 的 token 状态为 96.3，剩余 3.7 未分项。压缩整理（compaction）在 KV Cache 这么大的情况下不现实，而且预分配的连续块也无法在请求之间共享。

**无法共享**。并行采样、束搜索这类解码算法，一个请求会有多条序列，它们可以共享一部分 KV Cache（例如 prompt 部分），但连续存储的设计做不到。第 3 节给的量级：并行采样时 prompt 部分占实验中全部 KV 显存的 12%；束搜索能共享得更多，最多省 55%。

## 2 方法

符号表（沿用论文记号）：

| 符号 | 含义 |
|---|---|
| `x_1..x_n` | prompt 的 n 个 token；输出为 `x_{n+1}..x_{n+T}`，prompt 和输出拼起来叫序列（sequence） |
| `q_i, k_i, v_i` | 第 i 个位置的 query、key、value 向量，`q_i = W_q x_i` 等（式 2） |
| `d` | 注意力的向量维度（式 3、式 4 里的 `√d`） |
| `B` | 块大小：一个 KV 块存多少个 token 的 K 和 V，vLLM 默认 16 |
| `K_j, V_j` | 第 j 个 key 块、value 块，`K_j = (k_{(j−1)B+1}, …, k_{jB})` |
| `A_ij` | 第 i 个 query 在第 j 块上的注意力分数行向量，`(a_{i,(j−1)B+1}, …, a_{i,jB})` |
| `#filled` | 块表里每个逻辑块记录的已填 token 数 |

### 2.1 思路：操作系统的虚拟内存分页（第 1 节、4.2 节）

| 操作系统 | vLLM |
|---|---|
| 页 | KV 块（block），固定存 B 个 token 的 K 和 V |
| 字节 | token |
| 进程 | 请求（序列） |
| 页表 | 块表（block table），记录逻辑块到物理块的映射和每块已填的 token 数 |
| fork 进程时的写时复制；进程间共享库 | 并行采样分叉时的块级写时复制；多个请求共享的系统提示前缀 |

逻辑上连续的 KV 块在物理显存里不需要连续。这样做的效果：块小并按需分配，内部碎片只剩最后一个块；所有块大小相同，没有外部碎片；可以按块共享。

脚注 1 的一个实现细节：一个 token 在每层、每个头都有一组 K、V。可以把所有层和头放进同一个 KV 块，也可以每层每个头各用一套块和块表。论文说两种设计性能没有差别，实现上选了后者。

### 2.2 PagedAttention 计算（4.1 节，式 3、式 4，图 5）

原文的普通注意力是式 3，把第 i 个 token 之前的 key 按块切开就得到式 4 的分块形式：

```
a_ij = exp(q_i^T k_j / √d) / Σ_{t=1..i} exp(q_i^T k_t / √d)，   o_i = Σ_{j=1..i} a_ij v_j            （式 3）
A_ij = exp(q_i^T K_j / √d) / Σ_{t=1..⌈i/B⌉} exp(q_i^T K_t 1 / √d)
o_i  = Σ_{j=1..⌈i/B⌉} V_j A_ij^T                                       （式 4）
```

推导（都只是把求和按块重排）：

1. 分母：`Σ_{t=1..i} exp(q_i^T k_t/√d)` 按块分组，等于 `Σ_{块 t} Σ_{块内位置} exp(·)`。原文写成 `exp(q_i^T K_t 1/√d)`，这里 `1` 是全 1 向量，表示对块内各位置的 exp 分数求和（按记号字面读是先求和再取 exp，含义应是先逐元素取 exp 再求和）。
2. 分子：`exp(q_i^T K_j/√d)` 是长度 B 的行向量，逐元素取 exp，正好是块 j 内各位置的 `a_ij` 未归一化的值。除以第 1 步的分母后，`A_ij` 的每个元素就是式 3 里对应位置的 `a_ij`。
3. 输出：`V_j A_ij^T = Σ_{块内位置 p} a_ip v_p`，再对 j 求和，就是式 3 的 `Σ_j a_ij v_j`。
4. 尾块：最后一块只填了 `i − (⌈i/B⌉−1)B` 个位置，没填的位置不参与计算（式 4 的记号没写这一点，kernel 按 `#filled` 处理）。

分块不改变数学结果，只改变数据的存放和读取方式。kernel 按块表分别找到并读取各个块：图 5 里 query 是 “forth”，key 和 value 分在三个物理上不连续的块里，kernel 每次拿 `q_i` 和一个块的 `K_j` 算 `A_ij`，再乘这一块的 `V_j`。第 7 节最小复现的第 3 段用 numpy 验证了这个等价。

### 2.3 KV Cache 管理：块表与地址翻译（4.2、4.3 节，图 4、图 6、图 7）

![PagedAttention 块表：7 个 token 的序列占逻辑块 0、1，分别映射到不相邻的物理块 7 和 1](assets/paged-block-table.svg)

系统结构（图 4）：中心调度器里有 KV Cache 管理器，管着 GPU 块分配器和 CPU 块分配器；每个 GPU worker 有一个 cache engine 和一份模型分片。块引擎在 GPU 显存上申请一段连续显存并切成物理 KV 块（CPU 内存上也这样做，用于换出）。块表的每一项记录逻辑块对应的物理块号和已填位置数。

地址翻译：序列里第 p 个 token（从 0 数）在逻辑块 `p // B` 的第 `p % B` 个槽位，物理位置是 `(块表[p // B], p % B)`。逻辑块从左往右填，最后一个逻辑块没填的位置留给后续生成。

图 6 的单序列例子（B = 4，prompt “Four score and seven years ago our”，7 个 token）：① Prefill 只分配放得下 prompt 的块：逻辑块 0、1 → 物理块 7、1，`#filled` 为 4 和 3；Prefill 用普通的自注意力算 prompt 的 KV 和第一个输出 token。② 第 1 步 Decode 生成 “fathers”，逻辑块 1 还剩 1 个槽位，直接写入，`#filled` 从 3 变成 4。③ 第 2 步 Decode 时逻辑块 1 已满，新建逻辑块 2，分配物理块 3，写入 “brought”。

每个迭代，vLLM 先选出要进 batch 的候选序列（4.5 节），为新需要的逻辑块分配物理块，再把本轮所有输入 token（Prefill 请求的全部 token、Decode 请求的最新 token）拼成一个序列送进模型；这一步的批处理方式见 [inference/02 第 3 节](../tracks/inference/02-batching-pd/README.md#3-静态批与连续批处理)。新物理块只在前面的块都写满后才分配，所以一个请求的浪费不超过一个块。请求结束后块立即释放给其他请求（图 7 是两个请求交错占用物理块的例子）。

块大小大于 1 的好处在 4.3 节有交代：一块里放多个 token，kernel 能并行处理更多位置，硬件利用率更高、延迟更低；代价是碎片变多（7.2 节的消融）。

**尾块浪费的期望**（推导）：序列长度为 L 时尾块空槽为 `(−L) mod B`，最多 `B − 1` 个。如果 `L mod B` 近似均匀分布，期望是 `(B − 1)/2`，B = 16 时约 7.5 个槽位。第 7 节第 1 段的模拟得到 7.5。

### 2.4 解码算法里的共享（4.4 节，图 8 到图 10）

**图 8 的写时复制过程**：两个采样 A1、A2 的逻辑块 0、1 都映射到物理块 7、1，两块引用计数都是 2。A1 要写逻辑块 1 时，发现物理块 1 引用计数大于 1，于是分配物理块 3、让块引擎把块 1 的内容拷过去、把块 1 的引用计数减到 1，再写入块 3。接着 A2 写物理块 1 时引用计数已经是 1，直接写。结果是 prompt 的块除了最后一个都被共享，最后一块由写时复制分开。

**图 9 的束搜索过程**（束宽 k = 4）：虚线之前每个候选已写满 4 个逻辑块，全部共享块 0（prompt）；候选 3 从第 2 块起分开，候选 0 到 2 共享前 3 块、在第 4 块分开。下一步的前 4 名全部来自候选 1 和 2，候选 0 和 3 被淘汰，它们的逻辑块释放，引用计数归零的物理块 2、4、5、8 被回收；新候选的 KV 写进新分配的块 9 到 12。之后全部候选共享块 0、1、3，候选 0、1 共享块 6，候选 2、3 共享块 7。已有系统在这一步要把候选 2 的大部分 KV 拷给候选 3；vLLM 只在新 token 落进旧的共享块时复制一个块。

**共享前缀（图 10）**：例如很多请求共用同一段指令和 few-shot 示例。服务方预先为这些前缀保留物理块（类似操作系统的共享库），用户请求把逻辑块映射过去，最后一块标记为写时复制，Prefill 只需要算用户自己的输入。

**混合解码**：模型和 kernel 只看到每个序列的物理块 ID 列表，不需要处理共享模式，所以不同解码方式的请求可以放在同一个 batch 里。

**实现接口**（5.2 节）：所有解码算法都由三个操作组合出来。`fork` 从已有序列分出一条新序列（共享块、引用计数加 1），`append` 往序列追加一个 token，`free` 删除序列。并行采样是一次 fork 出多条、每轮 append、满足停止条件就 free；束搜索和共享前缀用同一套方法。

### 2.5 调度与抢占（4.5 节）

- 调度策略为先到先服务（FCFS），保证公平、防止饿死；需要抢占时，最早到的请求优先服务，最晚到的请求最先被抢占。
- **全有或全无**的驱逐：一般的驱逐策略要猜哪个块最晚被访问；这里一个序列的所有块总是一起被访问，所以一个序列的块要么全部驱逐，要么都不动。同一请求的多条序列（如束搜索候选）作为序列组（sequence group）一起调度，因为它们之间可能共享块，要一起抢占、一起重新调度。
- 被驱逐的块怎么恢复，有两种方式：
  - **换出（swapping）**：拷到 CPU 内存，由 CPU 块分配器管理。抢占后暂停接收新请求，直到被抢占的序列完成。换出的块数不超过 GPU 上的总块数，所以 CPU 交换空间以分给 KV Cache 的 GPU 显存为上界。
  - **重算（recomputation）**：重新调度时重新计算 KV。因为已生成的 token 可以和原 prompt 拼成新 prompt，一次 Prefill 就能算完，比原始的逐步生成快。
- 两种方式谁快取决于 CPU 与 GPU 之间的带宽和 GPU 算力，7.3 节测了这一点。重算是操作系统做不到的恢复方式（第 8 节把它和全有或全无驱逐一起列为针对 LLM 对虚拟内存思路所做的改造）。

### 2.6 分布式执行（4.6 节）

支持 Megatron-LM 式张量并行，SPMD 方式执行：线性层按块切分做矩阵乘，注意力按头切分，各 GPU 通过 all-reduce 同步中间结果。每个分片处理的输入 token 相同，需要同样位置的 KV，所以只在中心调度器里放一个 KV Cache 管理器，各 GPU worker 共享同一套逻辑块到物理块的映射；物理块号相同，但每个 worker 只存自己那部分注意力头的 KV。每一步，调度器把输入 token ID 和每个请求的块表打包成控制消息广播给 worker；worker 按块表读 KV，用 all-reduce 同步，不需要调度器协调；最后把采样出的 token 发回调度器。worker 之间不需要在显存管理上同步。

### 2.7 实现（第 5 节）

前端用 FastAPI，扩展了 OpenAI API 接口。引擎 Python 约 8.5K 行、C++/CUDA 约 2K 行；调度器、块管理器用 Python，PagedAttention 等关键算子写 CUDA kernel；分布式通信用 NCCL。为分页访存写了三个融合 kernel（5.1 节）：

1. 融合 reshape 和块写入：每层新算出的 KV 切成块、改成适合块读取的布局、按块表写入，三步合进一个 kernel，减少 kernel 启动开销。
2. 融合块读取和注意力：在 FasterTransformer 的注意力 kernel 上改成按块表读 KV；每个块分给一个 warp 读，保证访存合并；支持 batch 内不同序列长度。
3. 融合块拷贝：写时复制产生的拷贝可能落在不连续的块上，逐个调 `cudaMemcpyAsync` 会变成大量小拷贝，所以合成一次 kernel 调用。

## 3 关键实验结论

以下数字都是论文报告。

**实验设置**（6.1 节、表 1、图 11）。模型用 OPT-13B、66B、175B 和 LLaMA-13B，跑在 Google Cloud A2 实例的 A100 上。负载用 ShareGPT 和 Alpaca 的输入输出长度合成，到达时间按泊松分布生成；ShareGPT 的平均输入比 Alpaca 长 8.4 倍、平均输出长 5.8 倍，方差也更大（图 11：ShareGPT 输入均值 161.31、输出均值 337.99；Alpaca 为 19.31 和 58.45）。指标是归一化延迟：每个请求的端到端延迟除以输出长度，再取平均（沿用 Orca）。高吞吐系统应在高请求率下保持低归一化延迟。多数实验用 1 小时的 trace，OPT-175B 因为成本用 15 分钟。

表 1 的配置：13B 用 1 张 A100（40 GB），参数 26 GB，KV Cache 12 GB，最大 15.7K 个 KV 槽位；66B 用 4×A100（160 GB），参数 132 GB，KV 21 GB，9.7K 槽位；175B 用 8×A100-80GB（640 GB），参数 346 GB，KV 264 GB，60.1K 槽位。

最大槽位数约等于 KV 显存除以每 token KV 字节数（推导，见第 7 节第 3 段）：13B 和 175B 按 GiB 算正好对上，66B 算出约 9.56K，和表里的 9.7K 差约 1.5%，原因未能核对。

**基线**。FasterTransformer 没有自己的调度器，论文给它配了类似 Triton 的动态批处理：按显存设尽量大的最大 batch，每次取最早到的若干请求。Orca 闭源，论文自己实现，假设用 buddy 分配器决定 KV 地址，按输出空间多留多少分三个版本：Oracle（假设预先知道真实输出长度，实际做不到，是 Orca 的上界）、Pow2（最多多留 2 倍，例如真实输出 25 留 32）、Max（总是留到模型最大长度 2048）。

- **整体吞吐**：在相同延迟水平下，吞吐是已有系统的 2 到 4 倍；序列越长、模型越大、解码算法越复杂，优势越明显（摘要、第 1 节）。
- **基本采样**（6.2 节、图 12、图 13）：曲线先缓慢上升，请求率超过系统容量后排队无限增长，延迟陡增。ShareGPT 上，vLLM 能承受的请求率是 Orca (Oracle) 的 1.7 到 2.7 倍、Orca (Max) 的 2.7 到 8 倍；相比 FasterTransformer 最多 22 倍。原因是同时能放进 batch 的请求更多：OPT-13B 上同时处理的请求数是 Orca (Oracle) 的 2.2 倍、Orca (Max) 的 4.3 倍（图 13a，ShareGPT 2 req/s）。Alpaca 数据集序列短，在 OPT-175B 这种 KV 空间充裕的配置下（图 12f）优势变小，系统变成计算受限而不是显存受限。
- **并行采样和束搜索**（6.3 节、图 14、图 15）：采样数越多、束越宽，优势越大。OPT-13B、Alpaca 上相对 Orca (Oracle) 的提升从基本采样的 1.3 倍升到束宽 6 时的 2.3 倍。共享节省的块比例按“共享省下的块数 / 不共享时的总块数”计算，Alpaca 上并行采样为 6.1% 到 9.8%，束搜索为 37.6% 到 55.2%；ShareGPT 上分别为 16.2% 到 30.5% 和 44.3% 到 66.3%。
- **共享前缀**（6.4 节、图 16）：LLaMA-13B 做 WMT16 英译德，共享 1 个示例的前缀（80 token）时吞吐是 Orca (Oracle) 的 1.67 倍，共享 5 个示例的前缀（341 token）时为 3.58 倍。
- **聊天场景**（6.5 节、图 17）：把对话历史和最新问题拼成 prompt（截到最后 1024 token，最多生成 1024 token），能承受的请求率是三个 Orca 版本的 2 倍。多数 prompt 都有 1024 token，buddy 分配让三个 Orca 版本都为输出留 1024 个位置，所以它们表现相近。论文没有在轮次之间保留 KV Cache，每轮都重新 Prefill，理由是保留会在轮次间隙占住别的请求的空间。

消融（第 7 节）：

- **kernel 开销**（7.1 节、图 18a）：访问块表、额外分支、处理变长序列带来的开销，让注意力 kernel 延迟比高度优化的 FasterTransformer 高 20% 到 26%。论文认为开销小，因为只影响注意力算子，不影响线性层等其他算子，端到端仍大幅领先。
- **块大小**（7.2 节、图 18b，基本采样、固定请求率）：块太小不能充分利用 GPU 并行读写 KV；块太大内部碎片多、共享概率低。ShareGPT 上 16 到 128 都表现最好；Alpaca 上 16 和 32 好，更大的块因为序列比块还短而明显变差。论文的结论是 16 足够大到能用好 GPU、又足够小到在多数负载上没有明显内部碎片，默认块大小为 16。
- **换出与重算**（7.3 节、图 19，图 19b 为 OPT-13B、ShareGPT、同一请求率）：块小时换出开销大，因为大量小数据传输用不满 PCIe 带宽；重算不用 KV 块，开销和块大小无关。块小时重算更好，块大时换出更好，但重算开销从不超过换出延迟的 20%；块大小 16 到 64 时两者端到端相当。

## 4 局限与后续工作

论文第 8 节自己说明的适用范围：

- 分页的好处来自两个前提：内存需求动态变化（输出长度事先未知），并且性能受显存容量限制。不是所有 GPU 负载都满足。训练时张量形状通常是静态的，可以提前优化分配；非 LLM 的 DNN 服务通常是计算受限，提高显存效率不一定带来性能提升。这些场景用 vLLM 的技术反而可能因为间接寻址和非连续内存变慢。
- 和 Orca 的关系：迭代级调度和 PagedAttention 是互补的。Orca 通过调度让更多请求交错执行，vLLM 通过提高显存利用率让更多请求的工作集放得下；细粒度调度反而让显存管理更难，所以 vLLM 的技术更重要。连续批处理本身见 [inference/02 第 3 节](../tracks/inference/02-batching-pd/README.md#32-迭代级调度)。

实验和论文内容能看到的边界：

- 优势依赖显存是瓶颈。图 12f（OPT-175B、Alpaca）KV 空间充裕、序列短，vLLM 相对 Orca (Oracle) 和 Orca (Pow2) 的优势就不明显。
- 聊天实验每轮都重新 Prefill，没有跨轮保留 KV；共享前缀实验里的前缀是服务方预先登记的，不是自动识别的。
- 换出路径在抢占后停止接收新请求，直到被抢占的序列完成；论文没有讨论这对尾延迟的影响。
- 不减少每个 token 的 KV 大小。要让 KV 变小，要靠 GQA、MLA 这类结构改动或 KV 量化，见 [inference/01 第 4 节](../tracks/inference/01-kv-cache-memory/README.md#4-mqa--gqa--mla-对-kv-的影响) 和 [inference/04 第 7 节](../tracks/inference/04-quantization/README.md#7-kv-cache-量化)。
- 调度只用 FCFS，没有讨论 SLO 或优先级。

后续发展：

- Prefill 和 Decode 互相干扰的问题，由分块 Prefill 和 PD 分离处理，见 [inference/02](../tracks/inference/02-batching-pd/README.md)。
- vLLM 文档（Optimization and Tuning，2026-11 查阅）说明，V1 架构默认的抢占方式是重算而不是换出，理由是 V1 里重算开销更低。
- 共享前缀在 Agent 场景尤其重要：系统提示、工具定义和历史轮次在每一轮都重复，见 [inference/05 Agent 服务](../tracks/inference/05-agent-serving/README.md)。
- RL 训练的 rollout 大多用 vLLM 这类推理引擎生成，见 [training/07 RL 训练框架](../tracks/training/07-training-systems/README.md)。

## 5 面试常见追问

1. PagedAttention 解决的是哪几种浪费？→ 按最大长度连续预分配带来的预留、内部碎片和外部碎片；另外解决了无法共享的问题。论文测得旧系统里有效 KV 只占 20.4% 到 38.2%，vLLM 为 96.3%。分页后浪费只剩每个序列最后一个块。
2. 三种浪费有什么区别？→ 外部碎片在服务请求前就知道用不上；内部碎片要等请求结束才知道；预留最终会被用上，但长时间占着空间。Orca (Oracle) 知道真实长度，没有内部碎片，仍有预留和外部碎片。
3. PagedAttention 会减少每个 token 的 KV 大小吗？→ 不会。它只省分配和碎片带来的浪费，并支持共享。KV 本身的大小由层数、KV 头数、头维度和精度决定，要靠 GQA、MLA、KV 量化来减小。
4. 分块计算为什么和普通注意力等价？→ 式 4 只是把式 3 的分子分母按块重排：分母是各块 exp 分数之和，`V_j A_ij^T` 是块内的加权和，再对块求和。尾块按 `#filled` 只取有效位置。
5. 块表里存什么，地址怎么翻译？→ 每个逻辑块对应的物理块号和已填 token 数。位置 p 在 `(块表[p // B], p % B)`。Prefill 只分配放得下 prompt 的块，尾块写满才分配新块。
6. 写时复制怎么工作？→ 每个物理块有引用计数。多个序列共享一个块时引用计数大于 1；某个序列要往这个块写新 token 时，先分配新块、拷贝内容、更新自己的块表并把原块引用计数减 1，再写入。引用计数为 1 时直接写。图 8 里 A1 复制，A2 直接写。
7. 束搜索比并行采样省得多，为什么？→ 并行采样只共享 prompt；束搜索的候选之间还共享各自的公共前缀，共享关系随解码变化，被淘汰候选的块引用计数归零后回收。论文报告束搜索省 37.6% 到 66.3%，并行采样省 6.1% 到 30.5%。
8. 块大小怎么选？→ 块小，尾部浪费少，但 kernel 读写不能充分并行、块表更长；块大，读取效率高，但内部碎片多、共享粒度粗。论文实验 16 到 128 在长序列数据上最好，短序列上大块明显变差，默认 16。块大小还影响换出：块小时换出受 PCIe 小传输拖累。
9. 显存不够时怎么办？→ 抢占最晚到的请求，整组驱逐它的块。恢复方式有换出到 CPU 和重算两种：块小时换出受 PCIe 小传输拖累，重算更好；块大时换出更好。重算之所以快，是因为已生成 token 可以和 prompt 拼起来一次 Prefill。
10. 为什么驱逐是全有或全无，序列组是什么？→ 一个序列的所有块总是一起被访问，只驱逐一部分没有意义；同一请求的多条序列可能共享块，所以作为序列组一起抢占、一起恢复。
11. 张量并行下块表怎么管？→ 中心调度器只有一个 KV 管理器，所有 worker 共享同一张块表、物理块号相同，但每个 worker 只存自己那部分注意力头的 KV。块表随每步的控制消息广播。
12. 和连续批处理（Orca）是什么关系？→ 互补。连续批处理解决“什么时候让请求进出 batch”，PagedAttention 解决“batch 里能放下多少请求”。前者让 batch 成员频繁变化，显存管理更难，更需要后者。

## 6 读原文时重点看哪里

- **图 1、图 2、第 3 节、图 3**：显存构成、浪费构成（20.4% 和 96.3% 的出处）、KV 大小算例，3.1 节区分“纯浪费”和预留。
- **4.1 节、式 4、图 5**：分块注意力。
- **4.2、4.3 节，图 6、图 7**：块表、①②③ 三步的地址翻译。
- **4.4 节，图 8 到图 10；5.2 节**：写时复制、束搜索的块回收、共享前缀，以及 fork、append、free 三个接口。
- **4.5、4.6 节**：FCFS、全有或全无驱逐、序列组、换出与重算；张量并行下共享块表。
- **5.1 节**：三个融合 kernel。
- **6.1 节和表 1，图 12 到图 17**：实验设置、KV 槽位数、Orca 三个版本，各类负载上的对比。
- **第 7、8 节，图 18、图 19**：kernel 开销、块大小、换出与重算的消融；适用范围和与 Orca 的关系。

## 7 最小复现

三段代码各自独立运行，只用标准库和 numpy，都只模拟块号和 token 计数，不跑真实模型。每段代码后的 text 块是实际运行输出。

**第 1 段：三种浪费与分页对比**。简化假设：400 个请求一开始全部到达，prompt 长 8 到 127，输出长度按几何分布（均值约 120，截到最大长度 512）；KV 空间共 16,384 个槽位；每步每条运行中的序列写 1 个 token；连续分配用 first-fit 加相邻空闲区间合并，不是论文假设的 buddy 分配器；只在有请求排队（显存是瓶颈）的步上统计占比。分页版本按 FCFS 放入请求，没块时抢占最晚到的请求、整条释放后排回队首，恢复方式为重算。验证的是图 2 的定性结论：有效占比 Max < Pow2 < Oracle < 分页；Oracle 没有内部碎片；块大小一样（Max）就没有外部碎片；分页的浪费每条序列不到一块。

```python
import numpy as np

MAX_LEN, ARENA, B, N = 512, 16384, 16, 400      # 最大序列长、KV 槽位总数、块大小、请求数
rng = np.random.default_rng(0)
prompt = rng.integers(8, 128, N)
output = np.minimum(rng.geometric(1 / 120, N), MAX_LEN - prompt)   # 输出长度事先未知、长尾
final = prompt + output
CHUNK = {"max": lambda i: MAX_LEN,                                  # 6.1 节 Orca 的三个版本
         "pow2": lambda i: prompt[i] + (1 << int(output[i] - 1).bit_length()),
         "oracle": lambda i: final[i]}

def contiguous(mode):
    free, queue, run, stats = [(0, ARENA)], list(range(N)), {}, []
    while queue or run:
        while queue:                            # FCFS + first-fit；队首放不下就等
            need = CHUNK[mode](queue[0])
            k = next((k for k, (s, l) in enumerate(free) if l >= need), None)
            if k is None: break
            s, l = free.pop(k)
            if l > need: free.insert(k, (s + need, l - need))
            i = queue.pop(0); run[i] = [s, need, prompt[i]]          # [起点, 块长, 已有 token]
        if queue:                               # 只在有人排队（显存是瓶颈）时统计
            tok, fin = sum(r[2] for r in run.values()), sum(final[i] for i in run)
            alloc = sum(r[1] for r in run.values())
            stats.append((tok, fin - tok, alloc - fin, ARENA - alloc))
        for i in list(run):
            run[i][2] += 1
            if run[i][2] == final[i]:           # 结束：归还并合并相邻空闲区间
                merged = []
                for a, b in sorted(free + [tuple(run.pop(i)[:2])]):
                    if merged and sum(merged[-1]) == a: merged[-1] = (merged[-1][0], merged[-1][1] + b)
                    else: merged.append((a, b))
                free = merged
    return dict(zip(["token", "reserved", "internal", "external"], np.mean(stats, 0) / ARENA))

def paged():
    free, queue, run, gen, stats, preempt = ARENA // B, list(range(N)), {}, {}, [], 0
    while queue or run:
        while queue:                            # 重算：已生成的 token 拼进 prompt，一次 Prefill
            i = queue[0]; need = -(-(prompt[i] + gen.get(i, 0)) // B)
            if need > free: break
            free -= need; run[queue.pop(0)] = need; gen.setdefault(i, 0)
        if queue:
            tok = sum(prompt[i] + gen[i] for i in run)
            stats.append((tok / ARENA, (sum(run.values()) * B - tok) / len(run)))
        for i in sorted(run):                   # 早到的先写
            if i not in run: continue
            if prompt[i] + gen[i] == run[i] * B:            # 尾块满了要新块
                while free == 0:                # 抢占最晚到的请求，整条释放，排回队首
                    j = max(run); free += run.pop(j); queue.insert(0, j); preempt += 1
                if i not in run: continue
                free -= 1; run[i] += 1
            gen[i] += 1
            if gen[i] == output[i]: free += run.pop(i)
    return np.mean(stats, 0), preempt

res = {m: contiguous(m) for m in CHUNK}
for m, r in res.items(): print(f"{m:6s}", {k: round(float(v), 3) for k, v in r.items()})
(eff, tail), n_pre = paged()
print(f"paged  token={eff:.3f}  每条序列平均尾块空槽={tail:.1f}  抢占次数={n_pre}")
t = [res["max"]["token"], res["pow2"]["token"], res["oracle"]["token"], eff]
assert t == sorted(t) and eff > 0.9                         # 有效占比 Max < Pow2 < Oracle < 分页
assert res["oracle"]["internal"] == 0                       # 知道真实长度就没有内部碎片
assert res["max"]["internal"] == max(r["internal"] for r in res.values())
assert res["max"]["external"] == 0                          # 块大小全一样：没有外部碎片
assert tail < B                                             # 分页的浪费每条序列不到一个块
```

```text
max    {'token': 0.332, 'reserved': 0.21, 'internal': 0.458, 'external': 0.0}
pow2   {'token': 0.406, 'reserved': 0.26, 'internal': 0.197, 'external': 0.137}
oracle {'token': 0.538, 'reserved': 0.349, 'internal': 0.0, 'external': 0.113}
paged  token=0.952  每条序列平均尾块空槽=7.5  抢占次数=301
```

这个设定下的比例和图 2 的数字不同（负载、分配器、统计口径都不一样），但排序和每类浪费的来源一致：Max 的浪费主要是内部碎片，Pow2 和 Oracle 每块大小不一，外部碎片明显；分页时剩下的只有尾块，平均每条约 7.5 个空槽，和第 2.3 节推导的 `(B − 1)/2` 一致。

**第 2 段：图 8 和图 9 的引用计数**。简化假设：只记块号、引用计数和尾块 `#filled`，不存 KV 数据；按 5.2 节的 fork、append、free 实现。验证图 8 中 A1 触发写时复制（块 1 → 块 3）、A2 直接写；图 9 中淘汰候选 0、3 后回收的恰好是块 2、4、5、8，新块是 9 到 12，之后全部候选共享块 0、1、3。最后按 6.3 节的口径（共享省下的块数 / 不共享时的总块数）算这个小例子的节省比例。

```python
from collections import Counter

class Blocks:
    """只管块号和引用计数：块表 {序列: [物理块号]}，另记尾块 #filled。接口按 5.2 节 fork/append/free。"""
    def __init__(self, B, free_ids):
        self.B, self.free, self.ref, self.table, self.filled, self.copies = B, list(free_ids), Counter(), {}, {}, []
    def alloc(self):
        blk = self.free.pop(0); self.ref[blk] = 1; return blk
    def prefill(self, seq, n):                     # 只分配放得下 prompt 的块
        self.table[seq] = [self.alloc() for _ in range(-(-n // self.B))]
        self.filled[seq] = n - (len(self.table[seq]) - 1) * self.B
    def fork(self, src, dst):                      # 共享全部块：只加引用计数，不拷数据
        self.table[dst], self.filled[dst] = list(self.table[src]), self.filled[src]
        for b in self.table[dst]: self.ref[b] += 1
    def append(self, seq):
        tab = self.table[seq]
        if self.filled[seq] == self.B:             # 尾块满：分配新块
            tab.append(self.alloc()); self.filled[seq] = 0
        elif self.ref[tab[-1]] > 1:                # 尾块共享：写时复制
            new = self.alloc(); self.copies.append((tab[-1], new))
            self.ref[tab[-1]] -= 1; tab[-1] = new
        self.filled[seq] += 1
    def free_seq(self, seq):                       # 引用计数归零才回收
        out = []
        for b in self.table.pop(seq):
            self.ref[b] -= 1
            if self.ref[b] == 0: del self.ref[b]; out.append(b); self.free.append(b)
        return out

# ---- 图 6、图 8：prompt 7 个 token，B = 4，两个并行采样 ----
m = Blocks(B=4, free_ids=[7, 1, 3, 2])
m.prefill("A1", 7)
m.fork("A1", "A2")
assert m.table["A1"] == [7, 1] and m.filled["A1"] == 3 and m.ref[7] == m.ref[1] == 2
m.append("A1")                                             # 块 1 引用计数 2 → 复制到块 3
assert m.copies == [(1, 3)] and m.table["A1"] == [7, 3] and m.ref[1] == 1
m.append("A2")                                             # 引用计数已是 1 → 直接写块 1
assert m.table["A2"] == [7, 1] and len(m.copies) == 1
print("图 8：A1", m.table["A1"], "A2", m.table["A2"], "复制", m.copies)

# ---- 图 9：束宽 k = 4，每个候选已写满 4 个逻辑块 ----
m = Blocks(B=4, free_ids=[9, 10, 11, 12])
m.table = {0: [0, 1, 3, 8], 1: [0, 1, 3, 6], 2: [0, 1, 3, 7], 3: [0, 2, 4, 5]}
m.filled = {c: 4 for c in m.table}
m.ref = Counter(b for tab in m.table.values() for b in tab)
for new, parent in [("n0", 1), ("n1", 1), ("n2", 2), ("n3", 2)]:
    m.fork(parent, new)                                    # 新的前 4 名全部来自旧候选 1 和 2
freed = sorted(b for c in [0, 1, 2, 3] for b in m.free_seq(c))
assert freed == [2, 4, 5, 8]                               # 论文：引用计数归零的块 2、4、5、8
for c in ["n0", "n1", "n2", "n3"]:
    m.append(c)                                            # 尾块已满 → 新块，不触发复制
assert sorted(m.table[c][-1] for c in m.table) == [9, 10, 11, 12] and m.copies == []
assert [t[:4] for t in m.table.values()] == [[0, 1, 3, 6]] * 2 + [[0, 1, 3, 7]] * 2   # 共享 0、1、3；6 和 7 各两个候选
used = len({b for t in m.table.values() for b in t}); total = sum(map(len, m.table.values()))
print(f"图 9 之后：{total} 个逻辑块用 {used} 个物理块，省 {1 - used / total:.0%}")   # 6.3 节的口径
assert (used, total) == (9, 20)
```

```text
图 8：A1 [7, 3] A2 [7, 1] 复制 [(1, 3)]
图 9 之后：20 个逻辑块用 9 个物理块，省 55%
```

图 9 这一步的 55% 只是图里的一个时刻，不对应 6.3 节的实测范围。

**第 3 段：式 4 等价、表 1 的槽位数**。简化假设：单头注意力，块大小 4，物理块号随意取且不连续；槽位数按 GiB 换算、FP16。验证式 4 的分块注意力和式 3 相同；第 3 节 800 KB 和 1.6 GB 的算例；表 1 中 13B 和 175B 的槽位数。

```python
import numpy as np

# ---- 1) 式 (4) 按块算注意力 = 式 (3) ----
rng = np.random.default_rng(0)
d, B, i = 16, 4, 11                         # query 是第 11 个 token：⌈11/4⌉ = 3 块，尾块 3 个 token
K, V, q = rng.normal(size=(i, d)), rng.normal(size=(i, d)), rng.normal(size=d)
pool_K, pool_V, table = np.zeros((8, B, d)), np.zeros((8, B, d)), [5, 2, 7]   # 物理块不连续
for p in range(i):                          # 地址翻译：位置 p → (table[p // B], p % B)
    pool_K[table[p // B], p % B], pool_V[table[p // B], p % B] = K[p], V[p]
s = K @ q / np.sqrt(d)
o_ref = (np.exp(s) / np.exp(s).sum()) @ V   # 式 (3)
valid = [min(B, i - j * B) for j in range(-(-i // B))]           # 尾块只取 #filled 个位置
S = [pool_K[table[j], :n] @ q / np.sqrt(d) for j, n in enumerate(valid)]
Z = sum(np.exp(Sj).sum() for Sj in S)       # 分母：各块 exp 分数之和
o = sum(pool_V[table[j], :n].T @ (np.exp(S[j]) / Z) for j, n in enumerate(valid))   # Σ_j V_j A_ij^T
assert np.allclose(o, o_ref)

# ---- 2) 第 3 节的算例和表 1 的 KV 槽位数 = KV 显存 / 每 token KV 字节 ----
GiB = 2**30
assert 2 * 5120 * 40 * 2 == 800 * 1024 and 800 * 1024 * 2048 / GiB == 1.5625   # 800 KB；2048 token ≈ 1.6 GB
opt = {"13B": (5120, 40, 12, 15.7), "66B": (9216, 64, 21, 9.7), "175B": (12288, 96, 264, 60.1)}
for name, (h, layers, kv_gib, paper_k) in opt.items():
    per_tok = 2 * h * layers * 2            # K 和 V × 隐藏维度 × 层数 × FP16 字节
    slots = kv_gib * GiB / per_tok / 1000
    print(f"OPT-{name}: 每 token {per_tok:,} B，{slots:.2f}K 槽位（论文 {paper_k}K）")
    assert name == "66B" or round(slots, 1) == paper_k     # 66B 对不上，不 assert
```

```text
OPT-13B: 每 token 819,200 B，15.73K 槽位（论文 15.7K）
OPT-66B: 每 token 2,359,296 B，9.56K 槽位（论文 9.7K）
OPT-175B: 每 token 4,718,592 B，60.07K 槽位（论文 60.1K）
```

OPT 的隐藏维度和层数取自 OPT 论文表 1（13B：40 层、5120；66B：64 层、9216；175B：96 层、12288）。66B 算出的 9.56K 和论文表 1 的 9.7K 对不上，代码里没有 assert 这一项。

块表本身的通用实现（带真实 KV 数据、按块表做注意力、释放后的不变量检查）在 [inference/01 第 5.3 节](../tracks/inference/01-kv-cache-memory/README.md#53-实现块表的最小模拟)，这里不重复。

## 8 资料

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, arXiv [2309.06180](https://arxiv.org/abs/2309.06180) v1，2023-09-12（SOSP 2023）。本文的节号、图号、表 1、式 3 和式 4、各项数字按 v1 PDF 核对，2026-11 查阅。
- Zhang et al., *OPT: Open Pre-trained Transformer Language Models*, arXiv [2205.01068](https://arxiv.org/abs/2205.01068)，2022-05。表 1 的层数和隐藏维度，2026-11 查阅。
- vLLM 文档，[Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html)，V1 默认抢占方式为重算，2026-11 查阅。
- vLLM 代码：[github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)。
