# 题目：RL 训练框架、并行与显存估算

> 对应知识章：[README.md](README.md)。先闭卷作答，再看答案。“训练为什么比推理多 8 倍显存”的入门题见 [inference/01 的 infer-kv-006](../../inference/kv-cache-memory/questions.md#infer-kv-006-推理显存和训练显存差在哪)，这里往下问。

## train-sys-001 现场估算：14B 模型（40 层、hidden 5120、40 头、词表 10 万）在 16 张 80 GB 卡上纯数据并行、混合精度 Adam 全参训练，序列 8192、micro-batch 1，每层激活按 sbh(34 + 5as/h) 字节算，显存够不够
- level: 3
- tags: [training, inference]

<details><summary>答案</summary>

**一句话答案**：放不下。纯数据并行每卡保留 224 GB 模型状态，按题设另需约 594 GB 激活。改用 ZeRO-3 和 FlashAttention 后还需核对实际峰值。

**要点**：
- 基线每张卡都有完整副本。16 张卡只分担样本，不能把模型状态或单条序列的激活直接除以 16。
- 假设配置：Ψ = 14e9，L = 40，h = 5120，a = 40，s = 8192，b = 1，16 卡纯数据并行，混合精度 Adam，词表 V = 100000。
- 模型状态（ZeRO 口径，每参数 16 字节）：

```
不切分： 16Ψ           = 224 GB
ZeRO-1：4Ψ + 12Ψ/16    = 56 + 10.5   = 66.5 GB
ZeRO-2：2Ψ + 14Ψ/16    = 28 + 12.25  = 40.25 GB
ZeRO-3：16Ψ/16         = 14 GB
```

- 激活（Korthikanti 等，每层 `sbh(34 + 5as/h)` 字节）：

```
sbh = 8192 × 1 × 5120 = 41,943,040
保留注意力矩阵时，40 层激活为 41,943,040 × 354 × 40 ≈ 593.9 GB。
FlashAttention：sbh × 34 ≈ 1.43 GB / 层，× 40 层 ≈ 57 GB
全量重计算：  2 × sbh × 40 ≈ 3.4 GB，再加反向时一层的完整激活 1.43 GB ≈ 4.8 GB
logits（FP32）：8192 × 100000 × 4 ≈ 3.3 GB
```

- 合计：ZeRO-3 + FlashAttention ≈ 14 + 57 + 3.3 ≈ 74 GB，再加通信缓冲和碎片，80 GB 很紧；开全量重计算后 ≈ 14 + 4.8 + 3.3 ≈ 22 GB，宽松。ZeRO-2 + 重计算 ≈ 40 + 4.8 + 3.3 ≈ 48 GB，也可行。
- [正文 · 实现：显存估算函数](README.md#24-实现显存估算函数)

**追问链**：
1. 选 ZeRO-2 加重计算，还是 ZeRO-3 不重计算？→ ZeRO-2 不增加通信；重计算多约一次前向。ZeRO-3 通信是基线的 1.5 倍。卡间带宽高时两者都行，要实测吞吐。
2. 激活公式里的 34 和 5as/h 分别是什么？→ 34 是线性层、LayerNorm、dropout 等的中间结果；5as/h 来自 a 个 s×s 注意力矩阵：softmax 输出（2）、dropout mask（1）、dropout 后乘 V 时存的矩阵（2），和 s² 成正比；QKᵀ 存的是 Q、K，算在 34 里。FlashAttention 不存注意力矩阵，所以这一项去掉。
3. 如果是 GRPO 的 RL 训练，还要加什么？→ reference 模型的推理权重 2Ψ（可分片或卸载）、rollout 引擎的权重和 KV Cache；PPO 还要再加一个 critic 的 16Ψ。

**易错点**：
- 只算 2Ψ 的参数就说“28 GB 一张卡够了”。
- 忘了激活和 logits，或把激活当成和参数量成正比。

</details>

## train-sys-002 ZeRO-1、ZeRO-2、ZeRO-3 各切了什么，通信量怎么变
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数；前两级通信量和普通数据并行一样是 2Ψ，ZeRO-3 多了收集参数的 all-gather，变成 3Ψ，是 1.5 倍。

**要点**：
- 每卡模型状态：`4Ψ + 12Ψ/N_d`、`2Ψ + 14Ψ/N_d`、`16Ψ/N_d`。
- 论文例子 7.5B、N_d = 64：120 GB、31.4 GB、16.6 GB、1.9 GB。
- 普通 DP 的 all-reduce 等于 reduce-scatter 加 all-gather，共 2Ψ。
- 优化器状态 12Ψ 是大头，所以 ZeRO-1 收益最大。
- [正文 · ZeRO 三级：每卡显存和通信量的推导](README.md#41-zero-三级每卡显存和通信量的推导)

**追问链**：
1. ZeRO-2 为什么不增加通信？→ 梯度本来就要 reduce-scatter，每卡只留自己负责那部分的梯度，更新后再 all-gather 参数，总量仍是 2Ψ。
2. ZeRO-3 多的 Ψ 从哪来？→ 前向和反向都要按层 all-gather 参数，加上梯度的 reduce-scatter，共 3Ψ。
3. ZeRO 能省激活吗？→ 模型状态的三级不能。ZeRO 论文另有 ZeRO-R 处理激活、临时缓冲和碎片，例如在模型并行时切分激活。
4. 一张 80 GB 卡上常驻状态占 52 GB，激活和生成缓存分别占 18 GB 和 21 GB，两者错峰。何时仍会超限？ → 错峰时峰值 73 GB。若权重同步又在缓存驻留期间临时分配 10 GB，峰值升至 83 GB，需要分桶或改变生命周期。
5. 80 GB 卡上常驻状态占 52 GB，缓存占 21 GB，两者都不能释放，还能容纳多大的同步缓冲？ → 在没有额外开销的理想条件下，只剩 7 GB。分桶后若双缓冲并行，两个桶都可能同时驻留，上限为每桶 3.5 GB，实际还要扣除运行时预留。

**易错点**：
- 说 ZeRO-1 切的是参数。

</details>

## train-sys-003 张量并行和流水线并行各自的代价是什么，怎么组合
- level: 2
- tags: [training, inference]

<details><summary>答案</summary>

**一句话答案**：TP 每层都通信，适合高速互联。PP 跨阶段传激活及反向梯度，均衡时空闲时间与理想时间之比为 (p−1)/m。

**要点**：
- Megatron 切 MLP：A 按列切，各卡独立做 GeLU；B 按行切，最后一次 all-reduce。注意力按头切。
- 每个 Transformer 层前向 2 次 all-reduce，反向 2 次。
- 按理想计算时间归一化，气泡开销为 `(p−1)/m`。若分母是总耗时，则占比为 `(p−1)/(m+p−1)`。交错调度每卡 v 段时，前者约缩小为原来的 1/v。
- 1F1B 限制在途 micro-batch 数，比 GPipe 式省激活显存。
- [正文 · 怎么组合：PTD-P](README.md#37-怎么组合ptd-p)

**追问链**：
1. 为什么 A 不按行切？→ 按行切要先把部分和加起来才能过 GeLU，GeLU 非线性，会多一个同步点。
2. 想减小气泡，为什么不无限加大 m？→ batch 大小固定时 m 越大 micro-batch 越小，算子效率下降；GPipe 式还要存 m 份激活。
3. 显存够、只是想更快，先加哪种？→ 常见做法是先加 DP：通信只在每步梯度同步，最容易扩展；模型放不下时才加 TP 和 PP。

**易错点**：
- 说 TP 跨机效果好。跨机带宽低，TP 的每层通信会成为瓶颈。

</details>

## train-sys-004 FSDP 和 ZeRO-3 是什么关系，FSDP 是怎么工作的
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：FSDP 是 PyTorch 原生的分片数据并行，全分片即 ZeRO-3；参数按 unit 展平均分，计算前 all-gather 拼回，反向后 reduce-scatter 梯度。

**要点**：
- 全分片时切参数、梯度、优化器状态，和 ZeRO-3 相同。
- FSDP 论文说受 ZeRO 启发，设计和 PyTorch 的 autograd、缓存分配器对齐。
- 分片因子 F：F = 1 等于 DDP；F 等于总卡数是全分片；中间是混合分片，组内分片、组间复制。
- FlatParameter 补齐到能被 F 整除，集合通信输入均匀，不用额外拷贝。
- 反向预取：先发下一个 unit 的 all-gather，再发当前的 reduce-scatter。
- [正文 · FSDP 和 ZeRO-3 的关系](README.md#43-fsdp-和-zero-3-的关系)

**追问链**：
1. unit 怎么切？→ 通常按 Transformer 层包一层。切得细峰值显存低，但集合通信次数多，可能降吞吐。
2. 什么时候用混合分片？→ 中等模型：全复制放不下，全分片又浪费跨机带宽；组内分片能减少跨机通信。
3. 峰值显存由什么决定？→ 分片后的模型状态，加上同时展开的一到两个 unit 的完整参数和梯度（预取会让下一个 unit 提前展开），再加激活。

**易错点**：
- 以为 FSDP 是一种张量并行。它是数据并行的分片版本。

</details>

## train-sys-005 RL 框架为什么要在训练引擎和推理引擎之间切换，共卡和分离部署怎么选
- level: 3
- tags: [training, inference]

<details><summary>答案</summary>

**一句话答案**：小批量解码常受带宽限制，训练通常需要更大的矩阵乘和并行规模。采用不同并行布局时，还需计入权重重分片与同步成本。共卡省卡但阶段串行；分离部署能并行，但同步训练会互相等，要靠异步。

**要点**：
- HybridFlow：同一批卡上训练用 p-t-d 切分，生成用更小的 TP 加 micro DP；3D-HybridEngine 让训练分片落在生成分片里，摘要称零显存冗余。
- verl 是 HybridFlow 的开源实现：训练 FSDP/FSDP2/Megatron，推理 vLLM/SGLang/HF，支持不同的设备映射。
- OpenRLHF：Ray 分组分配角色，DeepSpeed 训练，vLLM 生成。
- slime：Megatron 训练，SGLang 生成，Data Buffer 连接两者。
- HybridFlow 实验：小集群上全部共卡最好；更大集群上 actor 和 critic 分开放更好。
- [正文 · 共卡与分离部署](README.md#55-共卡与分离部署)

**追问链**：
1. 共卡时显存怎么分？→ 生成阶段给 KV Cache 留空间；训练阶段把生成用权重卸载到 CPU，优化器状态也可卸载。HybridFlow 把生成权重放在单独缓冲，训练时卸到 CPU。
2. 训练端和推理端算出的 log 概率不一致怎么办？→ 用训练引擎重算旧策略 log 概率只修好了 PPO 比率的分母，样本仍来自推理引擎，训练还是 off-policy；还要乘 π_train/π_infer 做截断重要性采样（TIS）或按比率丢样本（MIS），或换 FP16 从源头缩小差异，并监控两者差异（见 train-sys-011）。
3. 分离部署要怎样才不浪费卡？→ 异步：采样端持续生成，训练端凑够就更新，并控制策略滞后，见 [04 章](../agentic-rl/README.md#5-异步-rollout-与长尾)。

**易错点**：
- 说 verl 只能共卡。README 写明支持把模型放到不同的 GPU 组。

</details>

## train-sys-006 混合精度为什么要 FP32 主权重，FP16 和 BF16 有什么区别
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：小更新与大权重相加时可能被舍入，FP32 主权重可保留这些增量。FP16 还容易出现梯度下溢，可用损失缩放。BF16 指数范围更大，尾数精度更低。

**要点**：
- FP16 最小次正规数是 2⁻²⁴，论文说更小的数变成 0；精确地说，就近舍入时小于 2⁻²⁵ 的才舍成 0，2⁻²⁵ 到 2⁻²⁴ 之间的舍成 2⁻²⁴。更新量是学习率乘梯度。
- Micikevicius 等三项技术：FP32 主权重、loss scaling、FP16 乘 FP32 累加。
- 论文观察到约 5% 的权重梯度指数小于 −24。
- loss scaling：loss 乘系数，更新前除回去，要在梯度裁剪之前；系数乘最大梯度不能超过 65504。
- 位数：FP32 (1, 8, 23)，FP16 (1, 5, 10)，BF16 (1, 8, 7)。
- [正文 · FP32 主权重：两个原因](README.md#62-fp32-主权重两个原因)

**追问链**：
1. 为什么除回 scale 要在梯度裁剪之前？→ 否则裁剪阈值、权重衰减等超参都要跟着 scale 调。
2. 动态 loss scaling 怎么做？→ 常见做法：出现 inf 或 NaN 就跳过这一步并减小系数，连续若干步正常就增大系数。
3. 主权重占多少显存？→ 4Ψ，是每参数 16 字节里的一项。

**易错点**：
- 说 BF16 精度比 FP16 高。BF16 范围大、精度低。

</details>

## train-sys-007 Transformer 一层的激活为什么是 sbh(34 + 5as/h) 字节，序列并行和重计算各去掉了哪一项
- level: 3
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：逐个算子数反向要存的张量：线性层、LayerNorm、dropout 共 34sbh，注意力矩阵 5as²b。FlashAttention 去掉 5as/h；序列并行切开 TP 剩下的 10sbh。

**要点**：
- 假设激活 2 字节、dropout mask 1 字节、MLP 宽 4h（Korthikanti 等，arXiv 2205.05198，第 4.1 节）。
- 注意力块 11sbh + 5as²b：QKV 共享输入 2、Q 和 K 4、V 2、输出投影输入 2、dropout mask 1；softmax 输出 2as²b、dropout mask as²b、dropout 输出 2as²b。
- MLP 19sbh：两个线性层输入 2 + 8，GeLU 输入 8，dropout mask 1。两个 LayerNorm 4sbh。
- TP 下块的输入、LayerNorm、dropout 共 10sbh 每卡一份，其余 24 除以 t：`sbh(10 + 24/t + 5as/(ht))`。
- TP + SP：`(sbh/t)(34 + 5as/h)`；全量重计算：`2sbh`。
- [正文 · 激活：从每个算子存什么推出 sbh(34 + 5as/h)](README.md#22-激活从每个算子存什么推出-sbh34--5ash)

**追问链**：
1. 序列并行为什么能切 LayerNorm 和 dropout？→ 它们沿序列维逐 token 独立计算，按 s 切开结果不变。
2. 序列并行为什么基本不增加通信？→ 把 TP 的 all-reduce 拆成 reduce-scatter 和 all-gather，中间夹 LayerNorm、dropout；ring all-reduce 本来就是这两步，带宽相同。例外是第一个线性层的输入只存 s/t 份，反向要再 all-gather 一次，论文把它和梯度计算重叠来隐藏。
3. 1F1B 流水线下第一段存多少层激活？→ 在途 p 个 micro-batch，每个 L/p 层，合计 L 层，和 p 无关。

**易错点**：
- 以为激活和参数量成正比。它和 s·b 成正比，注意力项和 s² 成正比。
- 以为 ZeRO 能切激活。ZeRO-1/2/3 只切模型状态。

</details>

## train-sys-008 ring all-reduce 每张卡要发多少数据，为什么 ZeRO-2 通信是 2Ψ 而 ZeRO-3 是 3Ψ
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：每卡发 2(N−1)/N·D，与卡数几乎无关。ZeRO-2 拆成梯度归约散发加参数收集，共 2Ψ；ZeRO-3 前向、反向各收集一次参数，再归约散发梯度，共 3Ψ。

**要点**：
- ring：向量切 N 块，N−1 步 reduce-scatter 后每卡持有一块的全局和，再 N−1 步 all-gather 转发。
- ZeRO 论文把一次 reduce-scatter 或 all-gather 记作 Ψ，所以普通 DP 记 2Ψ（arXiv 1910.02054，第 7 节）。
- ZeRO-2 只是把 all-reduce 拆成两半，中间插进“只更新自己那份参数”，总量不变。
- ZeRO-3 前向用完参数就扔，反向要再 all-gather 一次，多出一个 Ψ，是基线的 1.5 倍。FSDP 论文也写全分片通信是 DDP 的 1.5 倍。
- [正文 · 实现：ring all-reduce 与 ZeRO 的通信量](README.md#42-实现ring-all-reduce-与-zero-的通信量)

**追问链**：
1. ring 的代价在哪？→ 每卡带宽开销基本不随 N 增长，但要走 2(N−1) 步，卡数多时延迟变大。
2. ZeRO-3 的通信怎样才便宜？→ 和计算重叠：按层预取下一层的 all-gather；FSDP 还限流，最多两个在途 all-gather。
3. 张量并行每层通信多少？→ 前向、反向各 2 次 all-reduce，每次 s·b·h 个元素，每个 micro-batch 都做，所以只放机内。

**易错点**：
- 说 all-reduce 每卡要发 N·D。ring 实现下约 2D。

</details>

## train-sys-009 流水线并行的气泡比例 (p − 1)/m 是怎么推出来的，1F1B 和交错调度各改变了什么
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：首尾各空 p−1 个前向和反向，气泡 (p−1)(t_f+t_b) 除以理想时间 m(t_f+t_b)。1F1B 气泡不变，在途数从 m 降到 p；交错调度气泡变 1/v，通信多约 v 倍。

**要点**：
- Narayanan 等，arXiv 2104.04473，第 2.2 节；比例是相对理想计算时间，不是相对总时间。
- 占总时间的口径是 (p−1)/(m+p−1)，p=8、m=32 时 17.9%，前者 21.9%。
- 推导假设每段 t_f、t_b 相同；首末段多嵌入层和输出层时更慢，实际气泡更大。
- 交错调度块的时间变成 t_f/v、t_b/v；论文要求 m 是 p 的整数倍。
- [正文 · 流水线并行：气泡 (p−1)/m 的推导](README.md#35-流水线并行气泡-p1m-的推导)

**追问链**：
1. 为什么不无限加大 m？→ batch 固定时 micro-batch 变小，算子效率下降；GPipe 式还要存 m 份激活。
2. 交错调度的通信为什么多？→ 相邻块放在不同设备，一个 micro-batch 跨设备 pv−1 次而不是 p−1 次。
3. d=1 时气泡和 TP 的关系？→ p = n/t，气泡 (n/t − 1)/m，t 越大气泡越小，但 TP 跨机后通信变贵。

**易错点**：
- 说 1F1B 减小了气泡。它省的是激活显存。

</details>

## train-sys-010 HybridFlow 的 3D-HybridEngine 怎样在共卡时做到训练到生成的重分片零冗余
- level: 3
- tags: [training, inference]

<details><summary>答案</summary>

**一句话答案**：生成 TP 组隔着取 rank、micro DP 组取相邻 rank，每卡训练分片落在自己的生成分片里；只在 micro DP 组内 all-gather，峰值等于生成分片，不另存训练权重。

**要点**：
- 记号：训练 p-t-d，生成 p_g-t_g-d_g-d，d_g = pt/(p_g t_g)（arXiv 2409.19256，第 5 节）。
- 论文图 8：8 卡，训练 1-4-2，生成 1-2-2-2。朴素分组下 G2、G3、G6、G7 的训练分片和生成分片不重叠，要另存。
- 表 2：朴素分组通信 (tp−1)/(tp)·M、峰值 M、冗余 M/(tp)；HybridFlow 通信 (tp − t_g p_g)/(t_g p_g tp)·M、峰值 M/(t_g p_g)、冗余 0。
- 实现：训练和生成权重分缓冲，训练时生成权重卸到 CPU，生成后 KV Cache 卸到 CPU。
- [正文 · 3D-HybridEngine：共卡时的重分片](README.md#52-3d-hybridengine共卡时的重分片)

**追问链**：
1. 为什么生成要比训练用更小的 TP？→ 生成受显存带宽限制，小 TP 多副本更能用满 GPU；训练受算力限制，大模型并行更好。
2. 不共卡时权重怎么同步？→ NCCL 广播或点对点发给推理端；跨集群经共享存储，slime 的 delta 模式只传变化的字节。
3. 大集群上共卡为什么变差？→ batch 固定时 DP 规模变大，计算通信比下降；HybridFlow 实验里更大集群把 actor、critic 分开放更好。

**易错点**：
- 以为零冗余是不通信。它仍要组内 all-gather，只是不多存一份权重。

</details>

## train-sys-011 RL 里推理引擎采样、训练引擎求梯度，已经用训练引擎重算了 π_θold，为什么还不是 on-policy，怎么修正
- level: 3
- tags: [training, inference]

<details><summary>答案</summary>

**一句话答案**：重算只修好 PPO 比率的分母，样本仍来自 π_infer、梯度求的是 π_train；要乘 π_train/π_infer 权重，截断（TIS）或超界整条丢弃（MIS），或用 FP16 缩小差距。

**要点**：
- 无偏写法：E_{y~π_infer}[ρ(y)·A·∇log π_train(y)]，ρ 是整条序列的似然比，方差可能随长度指数增长。要求采样分布覆盖目标分布，top-k 截断后采不到的候选无法靠重加权恢复。
- token 级 TIS（Yao 等）：每个 token 乘 min(ρ_t, C)，ρ_t = π_train/π_infer 在 θ_old 下算，不带梯度，套在 PPO clip 目标外面。
- token 级仍有偏（Liu、Li 等）：奖励是序列级的，前缀的概率比是前面 ρ_t 的乘积，token 级默认它为 1；C 取多大都消不掉。
- 序列级 TIS 权重 min(ρ, C)；序列级 MIS 权重 ρ·𝕀{ρ ≤ C}，超界整条丢掉；几何平均版本按 ρ^{1/|y|} 双边判定，和长度无关。
- 精度（Qi 等）：BF16 只有 7 位尾数，FP16 有 10 位，舍入差异小 8 倍；论文报告 FP16 下序列级不一致约小 24 倍。代价是 loss scaling 和范围窄。
- [正文 · 训推概率不一致：π_train 和 π_infer](README.md#57-训推概率不一致π_train-和-π_infer)

**追问链**：
1. MIS 为什么丢弃而不是截断？→ ρ 极大的序列多是推理引擎对某个 token 给了远低于训练引擎的概率，属于数值错误，截成 C 仍带进错误梯度；丢弃牺牲一点偏差换鲁棒，要监控丢弃比例。
2. 不一致集中在哪？→ Liu、Li 等观察到集中在低概率 token，多轮工具调用的非首轮更严重，换 GPU 型号差距可以差一个数量级以上。
3. 训练里怎么发现这个问题？→ 记录 log(π_train/π_infer) 的均值、尾部分位数；它往往先于奖励崩溃上涨，常和熵、梯度范数的尖峰同时出现。
4. 为什么 RL 微调能换 FP16，预训练常用 BF16？→ 预训练要 BF16 的大范围和免 loss scaling；RL 微调时权重和激活范围已定，精度比范围更重要。

**易错点**：
- 说“π_θold 用训练引擎重算就解决了训推不一致”。那只保证了比率分母一致，没有修正采样分布。

</details>

## train-sys-012 Muon 优化器怎么更新权重，和 AdamW 比显存、计算、分布式实现各有什么不同
- level: 3
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：Muon 用 Newton-Schulz 近似正交化矩阵动量。按本章混合精度假设，每参数约 12 字节，分片时需考虑完整矩阵的通信。

**要点**：
- 更新：M_t = μM_{t−1} + G_t，O_t ≈ UVᵀ（M_t 的 SVD），W ← W − η(0.2·√max(n,m)·O_t + λW)。
- Newton-Schulz：先除 Frobenius 范数，5 步 X ← aX + (bA + cA²)X，系数 (3.4445, −4.7750, 2.0315)，把奇异值推到约 [0.7, 1.3]。
- 0.2·√max(n,m)：满秩正交矩阵元素 RMS 是 1/√max(n,m)，乘回去消掉形状影响，再对齐 AdamW 约 0.2 的更新 RMS，可沿用 AdamW 的学习率和 weight decay。
- 嵌入层、输出层、一维参数仍用 AdamW。
- 计算：每步 NS ≤ 6nm² FLOPs，相对训练步的开销上界 T·m/B，博客算出 Llama 405B 约 0.5%。
- 分布式：Moonlight 的 Distributed Muon 在 reduce-scatter 和本地动量之后 gather 完整矩阵，算 NS 只留自己那段；通信约为 AdamW 的 1 到 1.25 倍。
- MuonClip（Kimi K2）：每个头最大注意力 logit 超过 τ 时，W_q、W_k 各乘 √(τ/S_max)，防止 logits 爆炸。
- [正文 · 换优化器：Muon 和 MuonClip](README.md#26-换优化器muon-和-muonclip)

**追问链**：
1. 为什么 ZeRO-1 不能直接用？→ AdamW 逐元素更新，按元素切分即可；正交化需要完整矩阵，切开的片段单独做 NS 结果不对。
2. QK-Clip 为什么两边各乘 √γ？→ logit 对 W_q、W_k 双线性，各乘 √γ 恰好让最大 logit 变成 τ；它在优化器步之后做，不改当前步的前向和反向。
3. 换成 Muon，7B 的模型状态大约是多少？→ 隐藏层按 12 字节、嵌入和输出层按 16 字节，约 85 GB，对 AdamW 的 112 GB。

**易错点**：
- 说 Muon 对所有参数都用。嵌入、输出层和一维参数仍用 AdamW。

</details>

## train-sys-013 为什么大模型训练用 AdamW 而不用 SGD
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：Adam 按坐标自适应缩放梯度。AdamW 将衰减项移出二阶矩归一化，每步衰减因子仍取决于学习率与衰减系数的乘积。

**要点**：
- Loshchilov 和 Hutter 命题 2：自适应方法里 L2 正则不等于 weight decay，L2 的梯度被 √v̂ 除掉，梯度大的参数正则得少。
- AdamW：w ← w − η(m̂/(√v̂ + ε) + λw)，衰减不经过归一化。
- Zhang 等 2024：Transformer 各块 Hessian 谱差异大（块异质性），CNN 相近；SGD 单一学习率受最陡块限制，平坦块几乎不动。异质性越大两者差距越大。
- Kunstner 等 2023：batch 加到全量数据差距仍在，batch 越大 Adam 越好，说明噪声不是主因；大 batch 下 Adam 接近带动量的 sign descent。
- 代价：两份矩，每参数多 8 字节。
- [正文 · 为什么默认是 AdamW 而不是 SGD](README.md#27-为什么默认是-adamw-而不是-sgd)

**追问链**：
1. CNN 上为什么 SGD 常常够用？→ 论文测到 ResNet、VGG 的块间 Hessian 谱相近，单一学习率不吃亏，SGD 和 Adam 表现相当。
2. 用 Adam 加 L2 和 AdamW 在 SGD 上有区别吗？→ 在不带动量的普通 SGD 上没有区别：L2 系数 λ 加进 loss，等价于每步把权重乘 (1 − ηλ)；论文命题 1 的写法是两者系数差一个学习率的比例，学习率变化时要跟着重设。带动量时 L2 梯度会进入动量缓冲，和直接衰减已经不同，论文因此另提了 SGDW。自适应方法里差别最大。
3. 想省掉 Adam 的显存怎么办？→ 例如 Muon 只存一份动量（2.6 节）。嵌入和一维参数通常仍用 AdamW。

**易错点**：
- 只说“Adam 收敛快、对噪声稳健”。全量 batch 实验说明噪声不是主要原因，要讲块间曲率差异和 decoupled weight decay。

</details>

## train-sys-014 怎么判断预训练 loss 降够了
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：结合分域验证损失、下游指标和额外算力的边际收益。先区分学习率平台、数据重复和异常批次，再决定是否停止训练。

**要点**：
- 即使只训练一轮，数据重复、打包方式和采样配比也可能使训练损失与验证损失有差异。使用固定验证集，并按域统计。
- Chinchilla 附录 B：cosine 周期比实际步数长 25% 以上，最终 loss 明显变差，周期要和目标 token 数匹配。
- Hägele 等 2024：常数学习率加约 20% 的 cooldown 能追平 cosine，cooldown 时训练和验证 loss 都突然下降。
- Chinchilla 式 10：数据项随 D^0.28 衰减，数据翻倍只去掉它的约 18%；70B、1.4T 时只降约 0.029 nat。
- PaLM 第 5.1 节：最大模型约 20 次尖峰，从尖峰前约 100 步重启并跳过 200 到 500 个 batch。
- [正文 · 预训练停止条件](README.md#预训练的停止条件)

**追问链**：
1. loss 变平了，怎么区分是饱和还是学习率还没衰减？→ 在中途检查点上做一次短 cooldown 看还能降多少；常数学习率阶段的平台通常不是终点。
2. 训练 loss 还在降，下游指标不涨，怎么办？→ 先看分域验证 loss 是否某域变差、数据是否重复；下游指标在小模型上可能有噪声，用多个探针和固定评测集看趋势。
3. 尖峰是不是坏数据造成的？→ PaLM 把尖峰附近的 batch 放到更早的检查点上训，没有尖峰，说明是数据和参数状态的组合，所以回滚加跳批有效。

**易错点**：
- 把 Chinchilla 的计算最优当成“该停”的标准。它只回答固定算力下参数和数据怎么分；为了推理便宜，小模型常常训得远超这个点。

</details>
