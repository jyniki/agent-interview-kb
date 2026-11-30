# Embedding 与向量检索基础

> 层级：通用层 · 预计 150 分钟 · 题目：[questions.md](questions.md)
> 前置：[core/01 LLM 与 Transformer 基础](../01-llm-foundations/README.md)（注意力、池化、last token）、[core/07 RAG、搜索与 Deep Research](../07-rag-search/README.md)（检索在 RAG 里的位置）

## 1 这一章解决什么问题

[core/07](../07-rag-search/README.md) 讲 RAG 链路时，把两件事当成了现成的：embedding 已经训好，向量库直接能用。面试里往下问一层，这两件假设都会塌：

- embedding 怎么训出来的？为什么两个塔分开编码还能对齐？InfoNCE 的式子从哪来，温度 τ 调大调小会怎样？
- 为什么 1536 维降到 512 维还能用？为什么余弦和点积有时等价、有时不等价？
- HNSW 凭什么比暴力扫描少算几个数量级的距离、又不丢太多召回？`M`、`efConstruction`、`efSearch` 各控制什么？
- 带权限过滤的检索，为什么候选会不够？过滤条件加在检索前和检索后差多少？
- 产品要求把 1 亿条向量塞进单机内存，PQ 压缩 32 倍后召回掉多少？

这些问题没有一个是“调库”能回答的。它们要求你能把训练目标写成式子、把索引的访问代价数出来、把过滤的损失算成概率。这一章就做这三件事，每个结论要么有推导、要么有可运行模拟。

链路怎么编排（切块、融合、重排、生成、评测体系）在 [core/07](../07-rag-search/README.md)；本章只讲 embedding 与索引本身。

学完你应该能：

- 从 softmax 交叉熵推出 InfoNCE，说清批内负例为什么几乎不花额外计算；
- 推导 τ 对梯度的影响，讲清难负例挖掘（ANCE 式）在优化什么、代价是什么；
- 判断什么时候余弦和点积可以互换，什么时候不能；
- 说清 flat、IVF、PQ、HNSW 的原理、复杂度和适用规模，会设 HNSW 的三个参数；
- 写出过滤检索候选不足的概率，选出 pre-filter / post-filter / 混合策略；
- 算出 PQ 的压缩比和召回损失的量级，知道二值化什么时候能用；
- 用 Recall@k、MRR、nDCG 在 embedding 层面评测，而不是只看端到端。

**本章符号**（后文沿用）：

| 符号 | 含义 |
|---|---|
| q、d | 查询、文档（一段文本） |
| E_q(·)、E_d(·) | 查询编码器、文档编码器，输出一个向量 |
| B | 一个训练 batch 里的（查询，正例文档）对数 |
| s_ij | 第 i 个查询与第 j 个文档的相似度，默认是归一化后的内积（即余弦） |
| τ | 温度，softmax 里的缩放系数 |
| D | 向量维度 |
| N | 索引里的向量总数 |
| nlist、nprobe | IVF 的聚类数、每次查询扫描的聚类数 |
| m、k\* | PQ 把向量切成的段数、每段的聚类中心数 |
| M、efConstruction、efSearch | HNSW 的每个节点连接数、建图时的候选队列长度、查询时的候选队列长度 |
| s | 过滤条件的选择率：满足条件的文档占比（第 6 节），别和相似度混淆 |

## 2 双塔与对比学习：InfoNCE 从哪来

### 2.1 双塔是“可分解”逼出来的结构

![稠密检索的离线建索引路径和在线查询路径](assets/retrieval-paths.svg)

稠密检索的相似度必须能分解成两个单塔输出的函数：

```text
sim(q, d) = f(E_q(q), E_d(d))     典型取 f(a, b) = aᵀb（余弦或内积）
```

原因不是效果好，而是工程约束：文档塔的输出 `E_d(d)` 与查询无关，可以在建索引时对全库算一次、存下来。查询来时只跑一次 `E_q(q)`，再在预计算好的向量集合里找最近邻。如果打分需要查询和文档逐 token 交互（交叉编码器），每个候选都要重新过一遍模型，1 亿篇文档就是 1 亿次前向，在线延迟无法接受。

这个分割也决定了双塔的天花板：文档被压成一个向量时还不知道要回答什么问题，信息只能按“平均有用”的方式压缩。交叉编码器为什么更准、贵多少，[core/07 第 5.1 节](../07-rag-search/README.md#51-交叉编码器为什么更准) 已经算过，这里不重复。

### 2.2 从 softmax 交叉熵到 InfoNCE

训练双塔的目标是：对每个查询，正例文档的相似度要比所有其他文档高。把它写成一个 B 分类问题——第 i 个查询的正例就在这 B 个文档里，答案是“第 i 个”：

```text
p(j | q_i) = exp(s_ij / τ) / Σ_{l=1..B} exp(s_il / τ)         j = 1..B
L_i        = − log p(i | q_i)
```

这就是 InfoNCE（van den Oord 等，2018-07，原用于对比预测编码）。它和 softmax 交叉熵是同一个式子：B 个文档当 B 个类别，标签是 one-hot 的 e_i。把 B 个查询和 B 个文档拼成 B × B 相似度矩阵，对角线是正例，其余 B² − B 个位置全是负例。每个查询一次就得到 B − 1 个负例，这就是“批内负例”：矩阵乘法本来就要做，负例是顺带的，几乎不增加计算。

对相似度求梯度。记 p_i 是第 i 行经 softmax 后的概率向量（B 维），e_i 是 one-hot 标签：

```text
∂L_i/∂s_ij = (1/τ) · ( p_ij − [j = i] )                       （推导：softmax 交叉熵的标准结果）
```

写成向量形式：`∂L_i/∂s_i = (p_i − e_i) / τ`。

含义可以直接读出来：正例那一项的梯度是 `(p_ii − 1)/τ < 0`，把它往上推；负例那一项是 `p_ij/τ > 0`，把它往下压。**每个负例被压的力度正比于它当前的软概率 p_ij**——已经被模型认为是“难负例”的文档，梯度最大。第 4 节的代码验证这个式子，一个元素都不差。

这里的“负例”只有 B − 1 个，而且全来自同一批。批内负例的偏置也很具体：如果一个 batch 恰好按主题聚集，负例都很容易，梯度信号就弱；如果 batch 很大，难负例被稀释。这两点是后面所有采样技巧的出发点。

### 2.3 温度 τ 做了什么

τ 进 softmax 的分母。把它代入上面的梯度：

```text
p_ij = softmax_j(s_ij / τ)        τ 小 → 分布更尖（更接近 argmax）
                                  τ 大 → 分布更平（更接近均匀）
梯度模长 ‖∂L_i/∂s_i‖ = ‖p_i − e_i‖ / τ
```

两个效应同时发生：

1. **τ 小**：相似度之间的差距被放大，softmax 把几乎全部概率给最相似的那几个。梯度集中在最难的负例上，学得更“狠”。代价是：梯度方差大，早期训练时一个噪声负例就能主导更新；τ 太小还会让训练不稳定。
2. **τ 大**：所有负例被更均匀地压，每个负例都得到一点梯度，信号平滑但弱；τ 过大时正负例的区分被抹平，模型学不到尖锐的排序。

τ 还承担一个校准作用：`s/τ` 的尺度要和相似度的分布匹配。归一化向量的内积落在 [−1, 1]，τ 取 0.05 时，正负例差距 0.2 就能在 softmax 里拉开 e⁴ ≈ 55 倍。CLIP（Radford 等，2021-02）没有把 τ 写死，而是当可学习参数初始化成 1/0.07（即 logit_scale = log(1/0.07)），训练中自己调。SimCSE（Gao 等，2021-04）在句向量任务上用的是 0.05。本章的推导解释了为什么这些值都落在 0.01–0.1 这个量级：它们让 softmax 处在“足够尖但不到 argmax”的区间。

### 2.4 难负例挖掘：ANCE 在优化什么

批内负例有个结构性缺陷：负例的分布由 batch 的组成决定，不由当前模型决定。随着训练推进，模型已经把随机负例推得很远，这些负例的 p_ij 接近 0，梯度也接近 0——**训练信号自己消失了**。

难负例的做法是：用当前的模型去检索，取“看起来很像但其实不相关”的文档当负例。ANCE（Xiong 等，2020-07）把这件事做到极致：维护一个全库的异步索引，每隔若干步用最新模型刷新，训练时从检索结果里采样负例。这样负例分布会跟着模型一起漂移，永远有“当前模型会搞错”的样本可学。

代价有两层：

- **工程**：要在线维护一个向量索引，和训练进程异步同步；索引过期会造成负例分布和模型不一致。
- **统计**：真负例和假负例（标注漏掉的相关文档）都很难，模型会被迫把它们都推开，造成假负例偏差。这就是为什么做难负例挖掘时，通常从混合里保留一部分批内负例做正则。

第 4 节的温度实验给了同一件事的另一面：负例的梯度权重正比于 p_ij，已经被推远的负例 p_ij 接近 0，对更新几乎没有贡献。

### 2.5 对称与非对称检索

| 形式 | 查询、文档是什么 | 典型任务 | 编码器 |
|---|---|---|---|
| 对称 | 两边长度、体裁相当 | 相似问题推荐、去重、聚类 | 查询塔和文档塔可以是同一个模型 |
| 非对称 | 短查询对长文档 | 搜索、问答、RAG | 两塔分开，或同一模型加不同前缀/指令 |

非对称是搜索的常态。“北京地铁 末班车”和一段 800 字的运营公告，长度差了一个数量级，分布也不同。做法有三种：

1. **两塔分开训**（DPR，Karpukhin 等，2020-04）：独立的查询编码器和文档编码器，各自从 BERT 初始化。
2. **同一模型加非对称前缀**：E5（Wang 等，2022-12）在训练和推理时给查询加 `query: `、给文档加 `passage: ` 前缀。前缀让同一个模型内部走两条不同的“模式”。
3. **指令式 embedding**：把任务描述拼进查询，例如“Given a web search query, retrieve relevant passages that answer the query”。多任务模型靠这个区分场景。

对称与非对称的选择会反过来约束训练数据：非对称任务需要（短查询，长文档）的配对，用对称数据训出来的模型，在短查询上往往召回很差。这是第 10 节“训练/推理前缀不一致”坑的来源。

## 3 embedding 的工程口径

### 3.1 归一化，以及余弦和内积什么时候等价

设 a、b 是未归一化的输出，â = a/‖a‖、b̂ = b/‖b‖。那么：

```text
cos(a, b) = aᵀb / (‖a‖ ‖b‖) = âᵀb̂
```

所以**只要两边都做了 L2 归一化，内积就等于余弦**，用内积索引检索和用余弦排序结果完全一致。不归一化时，内积等于 `‖a‖‖b‖ cos`，向量的模长会参与排序：一个把所有维度都放大 2 倍的文档，和所有查询的内积都翻倍，会挤到前面。这个效应在真实模型上不是理论问题——有些模型的输出模长和文本长度、词频相关，不归一化就会系统性偏爱长文档。

工程上的三个规则：

- **训练时用什么，推理时就用什么。** 训练用余弦（归一化后的内积），索引里就必须归一化；训练用原始内积，索引就往内积索引里灌未归一化向量。
- **归一化放在编码之后、入库之前。** 有些库（Faiss 的 `IndexFlatIP`）不会替你归一化，`IndexFlatL2` 也不会——它算的是欧氏距离。
- **L2 和余弦在归一化后等价**：`‖â − b̂‖² = 2 − 2âᵀb̂`，距离和余弦是一一对应的单调关系。所以用 L2 索引存归一化向量，排出来的名次和余弦相同。

### 3.2 维度：存多少、算多少

索引的存储和查询代价都正比于 N × D × 每维字节数。1 亿条、1024 维、fp32：

```text
存储 = 1e8 × 1024 × 4 B = 409.6 GB
fp16 → 204.8 GB      int8 → 102.4 GB      768 维 fp32 → 307.2 GB
```

单机 256 GB 内存放不下 fp32 的 1024 维。要么降维、要么降精度、要么上 PQ/IVF 分片，索引在第 5 节，压缩在第 7 节。

降维为什么不太掉效果？一个常见的解释来自 Johnson–Lindenstrauss 引理：n 个点投影到 `O(log n / ε²)` 维，两两距离能以 1 ± ε 的相对误差保持。它给的是“存在这样的线性映射”，不保证你的模型学出来的前 k 维就是那个映射。实践中能降维的原因是：

- 预训练模型输出的能量集中在少数几个主方向上（各向异性），后几百维的方差很小；
- 对比学习目标把信息压进了“区分正负例”所需的方向，冗余度高。

主流检索模型维度多在 384–1024，已经是效果和成本的折中。MRL（Matryoshka Representation Learning，Kusupati 等，2022-05）把多个维度前缀同时纳入训练损失，让 256 维前缀本身就是可用的向量，可以在精度和成本之间动态截断。

### 3.3 精度：fp32、fp16、int8 与更低

| 精度 | 每维字节 | 相对 fp32 的存储 | 精度风险 | 适用 |
|---|---|---|---|---|
| fp32 | 4 | 1× | 无 | 小规模、基线 |
| fp16 / bf16 | 2 | 1/2 | 极小 | 大多数在线服务 |
| int8（标量量化） | 1 | 1/4 | 小，通常召回掉 1 个点以内 | 大规模；需要每维或全局的缩放因子 |
| PQ 码（第 7 节） | m 字节/向量，与 D 无关 | 可达 1/32 甚至更多 | 明显，需评测 | 十亿级、内存受限 |
| 二值化 | D/8 字节 | 32× | 大，靠维度换 | 粗筛 + 重排 |

int8 的做法是给每一维（或整个向量）估一个缩放因子 `scale` 和零点 `zero_point`，把浮点值线性映射到 0–255。因为归一化后的每一维分布窄，int8 的量化误差很小；代价是内积要用整数指令或反量化，索引库的支持程度不一样。低精度在推理里的通用权衡（分组、校准）见 [inference/04 量化](../../tracks/inference/04-quantization/README.md)，那里的对象是模型权重和 KV，机制相同但量化误差的传播路径不同。

### 3.4 池化：CLS、mean、last-token

编码器输出的是每个 token 一个向量（形状 T × D），检索要的是一个向量。三种池化：

```text
CLS 池化：  v = h_0                      取 [CLS] 位置的输出（BERT 式编码器）
mean 池化： v = (1/T) Σ_t h_t            对所有 token 取平均
last-token：v = h_{T−1}                  取最后一个 token（因果 LM 式编码器）
```

- **CLS**：BERT 预训练时 `[CLS]` 的下一句预测头让它汇总了整句信息，微调时加一个投影层。缺点是这个能力是预训练给的，句向量任务上不一定最强。
- **mean**：对 token 平均，不依赖某个特殊位置。它的好处是可以推导：`q̂ᵀd̂` 近似是“查询 token 与文档 token 两两相似度的加权平均”，每个 token 权重相同。这意味着长文档里每个 token 只贡献 1/T，主题多时会被稀释——[core/07 第 5.2 节](../07-rag-search/README.md#52-代价有多大) 的构造例子演示了这种稀释。
- **last-token**：用在 decoder-only 模型（如 LLM 当编码器）上。因果注意力下最后一个 token 能看见前面所有 token，所以它能当“整句摘要”。注意它看见的是“从前到后”的信息，和双向编码器的双向可见不同。

工程规则：**池化方式是模型的一部分**，换池化等于换模型。用别人训好的 embedding 模型时，池化方式写在模型卡或 config 里（例如 `pooling: mean` / `cls`），照做；自己微调时，池化方式在训练和推理里必须一致。

### 3.5 多语言与领域微调

- **多语言**：跨语言检索要求查询语言和文档语言共享一个向量空间。做法是在多语言语料上做对比训练，让平行句对成为正例（翻译对、双语标题）。评测时要分“同语言检索”和“跨语言检索”两组，后者的召回通常低一截，不能混在一起看平均值。
- **领域微调**：通用模型在专业术语、内部缩写、产品代号上常常分不开。微调的三条路，成本从低到高：
  1. 用领域数据继续做对比训练（批内负例 + 难负例）；
  2. 用更强的重排器或更大的模型做蒸馏，让学生模型拟合教师的排序分布；
  3. 从领域数据自监督构造正例（同一文档的两次增强、标题-正文对），再微调。

  微调前必须先建评测集，否则无法判断是变好还是变坏。第 8 节讲怎么在 embedding 层面测。

## 4 实现：InfoNCE、温度与归一化

下面这段代码在一个玩具分布上把第 2、3 节的结论全部验证一遍：

1. 手写 InfoNCE 的 loss 和梯度，和数值梯度对齐；
2. 验证批内负例的结构：B × B 矩阵的对角线是正例，梯度里 `p − e` 的每个元素都对得上；
3. 验证 τ 对梯度分布的影响：τ 小，梯度集中在少数最难负例上；
4. 验证归一化前后内积与余弦的关系，以及 L2 距离和余弦的单调对应。

```python
import numpy as np

rng = np.random.default_rng(0)
B, D = 8, 16                                   # batch 里 8 对，向量 16 维


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def info_nce(q, d, tau):
    """q, d: (B, D)，已归一化。返回 loss、∂L/∂z（z = q·dᵀ 是 B×B 余弦矩阵）和概率矩阵。"""
    z = q @ d.T                                # (B, B)：第 i 行是查询 i 对所有文档的余弦
    p = softmax(z / tau)
    loss = -np.mean(np.log(p[np.arange(B), np.arange(B)]))
    g = (p - np.eye(B)) / (tau * B)            # 每个查询贡献 (p − e)/τ，batch 取均值再除 B
    return loss, g, p


q = rng.normal(size=(B, D))
q /= np.linalg.norm(q, axis=1, keepdims=True)
d = q + 0.8 * rng.normal(size=(B, D)) / np.sqrt(D)   # 正例文档 = 查询加噪声，模拟训到一半的模型
d /= np.linalg.norm(d, axis=1, keepdims=True)

# 1) 梯度公式和数值梯度一致。z_ij = q_i·d_j，所以 ∂L/∂d_j = Σ_i g_ij · q_i，即 gᵀ q
loss, g, p = info_nce(q, d, 0.1)
gd = g.T @ q                                   # (B, B)ᵀ @ (B, D) → (B, D)，第 j 行是 ∂L/∂d_j
gq = g @ d                                     # 第 i 行是 ∂L/∂q_i
eps = 1e-6
for j, k in [(0, 0), (3, 5), (7, 1)]:
    for x, grad in ((d, gd), (q, gq)):
        x[j, k] += eps
        l_plus = info_nce(q, d, 0.1)[0]
        x[j, k] -= 2 * eps
        l_minus = info_nce(q, d, 0.1)[0]
        x[j, k] += eps
        assert abs((l_plus - l_minus) / (2 * eps) - grad[j, k]) < 1e-6
print("梯度公式 (p − e)/τ 与数值梯度一致")

# 2) 批内负例的结构：对角线是正例，梯度对正例为负、对负例为正
assert np.allclose(p.sum(1), 1)
assert np.all(np.diag(g) < 0)
assert (g[~np.eye(B, dtype=bool)] > 0).all()
assert np.allclose(g.sum(1), 0)                # 每行负例梯度之和 = −正例梯度，因为 Σ_j p_ij = 1

# 3) 温度：τ 小则概率更尖，负例梯度集中在最难的那个上
share = {}
for tau in (0.02, 0.05, 0.1, 0.5, 2.0):
    _, gt, pt = info_nce(q, d, tau)
    neg = np.where(np.eye(B, dtype=bool), 0, pt)
    share[tau] = (neg.max(1) / neg.sum(1)).mean()   # 最难负例占全部负例权重的比例
    print(f"τ={tau:<5} 正例概率 {np.diag(pt).mean():.3f}  最难负例占负例权重 {share[tau]:.3f}")
assert share[0.02] > share[0.1] > share[2.0]
assert abs(share[2.0] - 1 / (B - 1)) < 0.05    # τ 很大时负例接近均匀，每个约 1/7

# 4) 归一化：内积 = 余弦；L2 距离和余弦一一对应
a, b = rng.normal(size=(2, D)) * 3
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
assert not np.isclose(a @ b, cos)              # 不归一化时内积受模长影响
ah, bh = a / np.linalg.norm(a), b / np.linalg.norm(b)
assert abs(ah @ bh - cos) < 1e-12
assert abs(np.linalg.norm(ah - bh) ** 2 - (2 - 2 * cos)) < 1e-12
print("归一化后内积 = 余弦；‖x−y‖² = 2 − 2·cos")
```

输出：

```text
梯度公式 (p − e)/τ 与数值梯度一致
τ=0.02  正例概率 1.000  最难负例占负例权重 0.909
τ=0.05  正例概率 0.999  最难负例占负例权重 0.802
τ=0.1   正例概率 0.967  最难负例占负例权重 0.653
τ=0.5   正例概率 0.375  最难负例占负例权重 0.271
τ=2.0   正例概率 0.174  最难负例占负例权重 0.171
```

读这张表：同一组向量，τ 从 2 降到 0.02，正例概率从 0.17 升到接近 1，loss 看起来已经训好了。同时最难负例在全部负例权重里的占比从 0.17（接近均匀的 1/7）升到 0.91：小 τ 让梯度几乎只推那一个最像的负例。难负例里混着假负例时，这就是小 τ 不稳定的来源。τ 太大则相反，负例被一视同仁，模型学不到细粒度的区分。

## 5 向量索引：flat、IVF、PQ、HNSW

设 N 个向量、维度 D。暴力搜索（flat）每次查询算 N 次 D 维距离，复杂度 O(ND)。所有近似索引都在做同一件事：**少算一些距离，用可接受的召回损失换速度**。

### 5.1 flat：基线

遍历全部 N 个向量，逐个算距离取前 k。复杂度 O(ND)，召回 100%。N 在十万以内、查询不密集时，flat 常常是正确选择：没有建图开销、没有参数、结果确定。用 numpy 的矩阵乘算距离，十万级向量单次查询在毫秒级。

### 5.2 IVF：先分桶再扫描

IVF（inverted file）用 k-means 把 N 个向量聚成 `nlist` 个簇。每个簇是一个倒排表，记录“属于这个簇的向量 id”。查询时：

```text
1. 算查询到 nlist 个簇心的距离，取最近的 nprobe 个簇
2. 只在这 nprobe 个簇内部的向量上算距离

距离计算次数 ≈ nlist·D + (nprobe/nlist)·N·D
```

第一项是选簇的代价，第二项是扫描。nprobe 越大召回越高、越慢；`nprobe = nlist` 就退化成 flat。关键假设是：**最近的向量大概率落在离查询最近的几个簇里**。如果查询恰好落在簇边界附近，真近邻可能在相邻簇里，就被漏掉了。这是 IVF 召回损失的主要来源，也是要设 `nprobe` 大于 1 的原因。

`nlist` 的经验取法是 Faiss 文档给的 `nlist ≈ 4√N` 到 `16√N`，每个簇里平均几十到几百个向量。簇太大扫描慢，簇太多选簇的代价和内存开销上升。

### 5.3 PQ：把向量压成短码

PQ（Product Quantization，Jégou 等，2011）把 D 维向量切成 m 段，每段 d' = D/m 维，每段用一个独立的码本量化：

```text
x = [x_1 | x_2 | … | x_m]       每段 d' 维
第 t 段的码本 C_t = {c_{t,1}, …, c_{t,k*}}，k* 个 d' 维中心（k-means 得到）
编码：code_t = argmin_j ‖x_t − c_{t,j}‖²      每段存一个 j
码长：m · log2(k*) bit；k* = 256 时每段 1 字节，总长 m 字节
```

- **存储**：D=768 的 fp32 是 3072 B。按 m=96、k\*=256 存，每向量 96 B，压缩 32 倍。与 D 的解耦是 PQ 的关键：码长由 m 决定，不由 D 决定。
- **距离**：查询 q 也切成 m 段，预先算一张 m × k\* 的表 `T[t, j] = ‖q_t − c_{t,j}‖²`，之后每个库向量的距离就是 m 次查表和加法。这叫 ADC（asymmetric distance computation）：查询不量化，库向量量化。

代价是量化误差。设 `x ≈ x̂ = Σ_t c_{t, code_t}`，则 `‖q − x‖² = ‖q − x̂‖² + ‖x̂ − x‖² + 2(q − x̂)ᵀ(x̂ − x)`。交叉项不为零，所以用 `‖q − x̂‖²` 排序和真实距离的排序有偏差，偏差的量级由重构误差 `‖x − x̂‖²` 决定。第 7 节会模拟出召回损失。

### 5.4 HNSW：分层可导航小世界图

HNSW（Malkov 和 Yashunin，2016-03，2018 年 TPAMI 发表）把“跳表 + 近邻图”合在一起：

- 每个节点建图时随机抽一个层级 `l = ⌊−ln(U) · mL⌋`，`U ~ Uniform(0,1)`，`mL = 1/ln(M)` 是层级归一化因子。`M` 是每层最多保留的邻居数（第 0 层通常放 2M）。
- 第 0 层包含所有节点，往上每层是下一层的稀疏抽样。顶层节点最少，用来“粗定位”。
- 每层是一张近邻图，每个节点连到本层里离它最近的 M 个节点。

查询分两阶段：

```text
1. 从顶层入口点开始，贪心走向离查询更近的邻居，走到局部最近就下到下一层
2. 到第 0 层用 efSearch 宽度的候选队列做最佳优先搜索，最后取前 k

每层的贪心是 O(M · 层数)，层数 ≈ log_M(N)
第 0 层的最佳优先搜索访问大约 O(efSearch · M) 个节点
```

**HNSW 为什么快**：图里任意两点之间只有很少的“跳数”（小世界性质），每跳只比较 M 个邻居。顶层稀疏、底层稠密，等价于先用大跨度跳到查询附近，再在小范围内精搜——和跳表用高层索引定位、底层链表遍历是同一个思路。

三个参数：

| 参数 | 作用 | 调大的后果 | 典型值 |
|---|---|---|---|
| `M` | 每层连接数 | 图更密，召回上升，内存和建图时间上升 | 16–64；低维数据 16 够用 |
| `efConstruction` | 建图时每层保留的候选数 | 图质量更好（邻居更接近真近邻），建图更慢 | 100–400 |
| `efSearch` | 查询时候选队列长度 | 召回上升，延迟线性上升；需 ≥ k | 从 64 起试，按召回-延迟曲线定 |

`efSearch` 和召回的关系是本章要验证的核心经验：**召回随 `efSearch` 单调不降**（在固定图、固定查询下，从严格搜索意义上成立——队列更大，能覆盖的路径只会更多），而访问次数大致线性增长。第 5.5 节的模拟把这条曲线画出来，并和 IVF 的 `nprobe` 曲线对照。

内存：每个向量的原始向量 (D × 字节) 加每层的邻接表（M × 4 字节 × 层数系数）。D=768、M=32 时原始向量 fp32 是 3072 B，邻接表约 2×32×4 = 256 B（第 0 层 64 个邻居算），索引开销约 8%。这也是 HNSW 内存压力大的原因：它不压缩原始向量。

### 5.5 实现：IVF 与 HNSW 的召回-访问次数曲线

下面的代码在一份合成的 1500 点、16 维数据上分别建 IVF（k-means 分簇）和简化的 HNSW（分层图 + 最佳优先搜索），测量**每次查询真实算了多少次距离**和 **Recall@10（对暴力搜索）**，画出两条曲线并 assert 单调。

这是教学版实现，和真实库的差别写在代码后：

- IVF 用普通 k-means；真实库用更快的近似聚类，nlist 也大得多。
- HNSW 的邻居按距离直接取最近的 M 个，省略了真实库的多样性选择启发式（让邻居分布在不同方向），所以高召回区间比真实库差一些。曲线形状是对的，绝对数值不代表 Faiss/HNSWlib 的水平。
- 访问计数器 `count` 记录的是 `dist()` 实际处理的向量数（已去重），IVF 的计数包含选簇时算的质心距离。

```python
import heapq
import numpy as np

rng = np.random.default_rng(0)
N, D, C = 1500, 16, 300          # 点数、维度、簇数（簇内点近，簇间远）
centers = rng.normal(0, 1, size=(C, D))
X = (centers[rng.integers(0, C, N)] + rng.normal(0, 0.5, (N, D))).astype(np.float32)
Q = (centers[rng.integers(0, C, 30)] + rng.normal(0, 0.5, (30, D))).astype(np.float32)
K = 10


def dist(q, A):
    return np.sqrt(((A - q) ** 2).sum(-1))


# 暴力搜索（真值）
truth = np.argsort(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1), 1)[:, :K]


def recall(got):
    return np.mean([len(set(g) & set(t)) / K for g, t in zip(got, truth)])


# ---------- IVF ----------
class IVF:
    def __init__(self, X, nlist, iters=20, seed=0):
        r = np.random.default_rng(seed)
        self.X = X
        self.cent = X[r.choice(len(X), nlist, replace=False)].copy()
        for _ in range(iters):                                  # k-means
            lab = ((X[:, None, :] - self.cent[None]) ** 2).sum(-1).argmin(1)
            for j in range(nlist):
                if (lab == j).any():
                    self.cent[j] = X[lab == j].mean(0)
        self.lab = ((X[:, None, :] - self.cent[None]) ** 2).sum(-1).argmin(1)
        self.lists = [np.where(self.lab == j)[0] for j in range(nlist)]

    def search(self, q, k, nprobe):
        order = np.argsort(dist(q, self.cent))[:nprobe]         # 选最近的 nprobe 个簇
        cand = np.concatenate([self.lists[j] for j in order])
        self.count = len(self.cent) + len(cand)                 # 选簇 + 扫描
        return cand[np.argsort(dist(q, self.X[cand]))[:k]]


ivf = IVF(X, nlist=48)
rows_ivf = []
for nprobe in (1, 2, 4, 8, 16, 48):
    got, cnt = [], []
    for q in Q:
        got.append(ivf.search(q, K, nprobe))
        cnt.append(ivf.count)
    rows_ivf.append((nprobe, recall(got), int(np.mean(cnt))))
    print(f"IVF nprobe={nprobe:<3} recall@10={rows_ivf[-1][1]:.3f} 访问 {rows_ivf[-1][2]} 个点")


# ---------- HNSW（简化版） ----------
class HNSW:
    def __init__(self, X, M=8, ef_construction=40, seed=0):
        self.X, self.M, self.M0, self.efC = X, M, 2 * M, ef_construction
        r = np.random.default_rng(seed)
        self.nbr = {}                                          # (节点, 层) → 邻居列表
        self.ep, self.top, self.count = -1, -1, 0
        for i in range(len(X)):
            lv = int(-np.log(1 - r.random()) / np.log(M))       # 几何分布，mL = 1/ln(M)
            self._add(i, lv)

    def _search_layer(self, q, eps, ef, lid):
        visited = set(eps)
        d0 = dist(q, self.X[eps])
        self.count += len(eps)
        cand = [(dd, e) for dd, e in zip(d0.tolist(), eps)]    # 小顶堆：待扩展，按距离升序
        heapq.heapify(cand)
        res = [(-dd, e) for dd, e in cand]                     # 大顶堆：当前最好的 ef 个
        heapq.heapify(res)
        while len(res) > ef:
            heapq.heappop(res)
        while cand:
            dc, c = heapq.heappop(cand)
            if dc > -res[0][0] and len(res) >= ef:              # 最近的待扩展点都比结果里最差的远：停
                break
            nb = [v for v in self.nbr.get((c, lid), []) if v not in visited]
            if not nb:
                continue
            visited.update(nb)
            dn = dist(q, self.X[nb])
            self.count += len(nb)
            for dd, v in zip(dn.tolist(), nb):
                if len(res) < ef or dd < -res[0][0]:
                    heapq.heappush(cand, (dd, v))
                    heapq.heappush(res, (-dd, v))
                    if len(res) > ef:
                        heapq.heappop(res)
        return sorted((-nd, v) for nd, v in res)               # 按距离升序

    def _link(self, i, nb, lid):
        cap = self.M0 if lid == 0 else self.M
        self.nbr[(i, lid)] = list(nb)
        for j in nb:                                           # 双向连边，超过上限就只留最近的 cap 个
            lst = self.nbr.setdefault((j, lid), [])
            lst.append(i)
            if len(lst) > cap:
                dj = dist(self.X[j], self.X[lst])
                self.nbr[(j, lid)] = [lst[t] for t in np.argsort(dj)[:cap]]

    def _add(self, i, lv):
        if self.ep < 0:
            self.ep, self.top = i, lv
            return
        x, ep = self.X[i], [self.ep]
        for l in range(self.top, lv, -1):                       # 上层：宽度 1 的贪心下降
            ep = [self._search_layer(x, ep, 1, l)[0][1]]
        for l in range(min(self.top, lv), -1, -1):              # 本层及以下：宽度 efC 找邻居
            W = self._search_layer(x, ep, self.efC, l)
            self._link(i, [j for _, j in W[: self.M0 if l == 0 else self.M]], l)
            ep = [j for _, j in W]
        if lv > self.top:
            self.top, self.ep = lv, i

    def search(self, q, k, ef):
        ep = [self.ep]
        for l in range(self.top, 0, -1):
            ep = [self._search_layer(q, ep, 1, l)[0][1]]
        return [i for _, i in self._search_layer(q, ep, max(ef, k), 0)[:k]]


g = HNSW(X, M=8, ef_construction=40)
rows_hnsw = []
for ef in (10, 16, 32, 64, 128):
    got, cnt = [], []
    for q in Q:
        g.count = 0
        got.append(g.search(q, K, ef))
        cnt.append(g.count)
    rows_hnsw.append((ef, recall(got), int(np.mean(cnt))))
    print(f"HNSW efSearch={ef:<4} recall@10={rows_hnsw[-1][1]:.3f} 访问 {rows_hnsw[-1][2]} 个点")

# 单调性：访问次数和召回都随参数单调不降（固定图、固定查询下成立）
for rows in (rows_ivf, rows_hnsw):
    assert [r[2] for r in rows] == sorted(r[2] for r in rows)
    assert [r[1] for r in rows] == sorted(r[1] for r in rows)
assert rows_ivf[-1][1] == 1.0                  # 扫全部簇就是暴力搜索
# 同样约 0.98 的召回，HNSW 访问的点数比 IVF 少
ivf_098 = min(c for _, r, c in rows_ivf if r >= 0.97)
hnsw_098 = min(c for _, r, c in rows_hnsw if r >= 0.97)
assert hnsw_098 < ivf_098
# 低访问量区间 HNSW 明显更好：访问不到 130 个点时，IVF 召回 < 0.7，HNSW > 0.9
assert max(r for _, r, c in rows_ivf if c < 130) < 0.7 < 0.9 < rows_hnsw[0][1]
print("两条曲线都单调；同等召回下 HNSW 访问更少")
```

输出：

```text
IVF nprobe=1   recall@10=0.460 访问 85 个点
IVF nprobe=2   recall@10=0.653 访问 124 个点
IVF nprobe=4   recall@10=0.773 访问 201 个点
IVF nprobe=8   recall@10=0.913 访问 354 个点
IVF nprobe=16  recall@10=0.977 访问 643 个点
IVF nprobe=48  recall@10=1.000 访问 1548 个点
HNSW efSearch=10   recall@10=0.903 访问 127 个点
HNSW efSearch=16   recall@10=0.920 访问 165 个点
HNSW efSearch=32   recall@10=0.947 访问 252 个点
HNSW efSearch=64   recall@10=0.980 访问 390 个点
HNSW efSearch=128  recall@10=0.983 访问 593 个点
两条曲线都单调；同等召回下 HNSW 访问更少
```

怎么读：

- **两条曲线形状一样**：召回随访问次数上升，先陡后平。索引选型不是“哪个召回高”，而是“在你能接受的延迟下，谁的曲线更高”。
- **低访问量区间差距最大**：访问约 125 个点时，IVF 召回 0.65，HNSW 0.90。IVF 的误差来自“近邻落在没被选中的簇里”，nprobe 小时这个概率很高；HNSW 沿图走，每一步都朝查询靠近。
- **饱和点**：HNSW 从 efSearch 64 到 128，访问多了一半，召回只多 0.003。实践中就是沿曲线找拐点。
- **为什么 HNSW 到不了 1.0**：图的连通性有缺口，加大 efSearch 只能补一部分。图本身的质量由 `M` 和 `efConstruction` 决定，这两个值太小时邻居连错了，查询时再加 efSearch 也救不回来。IVF 扫全部簇就退化成暴力搜索，所以一定能到 1.0。

## 6 过滤检索：召回怎么掉的

### 6.1 三种做法

真实检索几乎总带过滤条件：权限、时间范围、租户、文档类型。做法有三类：

| 做法 | 流程 | 优点 | 问题 |
|---|---|---|---|
| pre-filter | 先按条件筛出允许的文档集合，再只在这个子集里做向量检索 | 召回不受过滤影响（子集内仍是最优解） | 子集大时等于全扫；子集小时索引退化成暴力；HNSW 这种图索引难以“只在子集里走” |
| post-filter | 先在全集里取 top-K，再丢掉不满足条件的 | 实现简单，索引不用改 | 条件苛刻时返回条数不够；想凑够 k 条要把 K 调得很大 |
| 混合（filtered search） | 把过滤条件编进索引结构或搜索过程（按过滤字段分区建子索引、按连通性调整 efSearch、边搜边过滤） | 兼顾召回和延迟 | 依赖引擎实现；条件多变时索引要重建 |

### 6.2 post-filter 为什么会不够：算成一个概率

设过滤条件的选择率是 s（满足条件的文档占比），post-filter 先取 top-K，则这 K 条里满足条件的条数服从二项分布：

```text
X ~ Binomial(K, s)                      （近似：top-K 的文档在过滤字段上彼此独立）
P(返回不足 k 条) = P(X < k) = Σ_{i=0}^{k−1} C(K, i) s^i (1−s)^{K−i}
```

想以 99% 的概率凑够 k 条，需要解 `P(X ≥ k) ≥ 0.99`，K 会迅速变大。s = 0.01、k = 5 时，K = 100 有超过 99% 的概率不够；K 要上千才行。而 K 变大就直接把延迟推上去——每次查询要取回并过滤几千条结果。

这也解释了为什么“把过滤条件在应用层做”是错的：应用层拿到的结果已经被截断了，信息在截断那一刻就丢了。core/07 讲过权限过滤必须在检索层做，这里是它的量化版本。

### 6.3 实现：选择率与候选不足的概率

下面的代码在 2 万个 8 维向量上模拟过滤检索。过滤条件和向量独立，所以 6.2 节的二项分布应该精确成立：

1. 对几组（选择率 s，取回数 K），比较 post-filter 的召回和“不足 k 条”的经验频率，和二项分布预测对照；
2. 算出以 99% 概率凑够 k 条所需的 K，看它和 k/s 的倍数关系。

```python
import math
import numpy as np

rng = np.random.default_rng(0)
N, D, k = 20000, 8, 5
X = rng.normal(size=(N, D))
Q = rng.normal(size=(400, D))


def p_short(K, s, k):
    """post-filter 取 top-K 后，满足条件的不足 k 条的概率：P(X < k)，X ~ Binomial(K, s)。"""
    return sum(math.comb(K, i) * s ** i * (1 - s) ** (K - i) for i in range(k))


def K_needed(s, k, target=0.99):
    K = k
    while 1 - p_short(K, s, k) < target:
        K += 1
    return K


# 1) 模拟：过滤条件和向量独立时，经验频率应该和二项分布一致
print(" s      K   post召回  不足k条（模拟）  二项分布预测")
for s, K in ((0.5, 10), (0.1, 50), (0.1, 100), (0.02, 250)):
    keep = rng.random(N) < s
    rec, short = [], 0
    for q in Q:
        order = np.argsort(((X - q) ** 2).sum(1))
        truth = order[keep[order]][:k]                         # pre-filter：子集内精确 top-k
        topK = order[:K]
        post = topK[keep[topK]][:k]                            # post-filter：先取 K 条再过滤
        rec.append(len(set(post) & set(truth)) / k)
        short += len(post) < k
    emp, pred = short / len(Q), p_short(K, s, k)
    print(f"{s:<5} {K:4d} {np.mean(rec):8.3f} {emp:14.3f} {pred:14.3f}")
    assert abs(emp - pred) < 0.06
    # post-filter 返回的条目一定在真 top-k 里（它是按距离排好的前缀），召回损失只来自“不够”
    assert np.mean(rec) <= 1.0

# 2) 闭式结论：s = 0.01、k = 5 时，K = 100 几乎必然不够
assert p_short(100, 0.01, 5) > 0.99
# 3) 想以 99% 的概率凑够 k 条，K 大约是 k/s 的 2 倍，s 越小倍数越接近一个常数
for s in (0.5, 0.1, 0.01):
    Kn = K_needed(s, k)
    print(f"s={s:<5} 需要 K={Kn:<5} k/s={k / s:<5.0f} 倍数 {Kn / (k / s):.2f}")
assert K_needed(0.01, k) > 1.9 * k / 0.01
```

输出：

```text
 s      K   post召回  不足k条（模拟）  二项分布预测
0.5     10    0.868          0.385          0.377
0.1     50    0.829          0.425          0.431
0.1    100    0.988          0.045          0.024
0.02   250    0.828          0.438          0.439
s=0.5   需要 K=19    k/s=10    倍数 1.90
s=0.1   需要 K=113   k/s=50    倍数 2.26
s=0.01  需要 K=1157  k/s=500   倍数 2.31
```

怎么读：

- **K = k/s 只够一半的查询**。前四行里 K 都约等于 k/s 的 2 倍以内，不足 k 条的概率仍有 40% 左右。期望值够，不等于每次都够。
- **post-filter 的召回损失全部来自“不够”**。它返回的是按距离排好的前缀，留下来的条目一定在真 top-k 里，缺的是没取回来的那几条。
- **要 99% 的查询凑够 k 条，K 约为 k/s 的 2 倍多**。s = 0.01、k = 5 时要取回 1157 条再过滤。s 再小，过采样到几千条，延迟已经和把过滤下推到索引层差不多，而且仍不保证够。

所以在系统工程上：

- 选择率高的条件（s > 0.1）：post-filter 可行，过采样 2–10 倍。
- 选择率低的强条件（权限、租户、时间窗）：**必须 pre-filter 或 filtered search**。Qdrant 的做法是先估过滤基数，基数小就转成“按过滤条件遍历 + 暴力打分”，基数大再走 HNSW 加过滤；pgvector 用迭代扫描（iterative scan）在过滤后结果不足时继续搜。
- 过滤字段要建普通的标量索引（倒排或位图），让“哪些 id 满足条件”这一步是 O(1) 量级的位图操作，而不是全表扫描。

### 6.4 HNSW 加过滤为什么会更难

HNSW 的搜索沿图走，图里没有“过滤字段”的概念。三件事会同时坏掉：

1. **连通性断裂**：如果满足条件的节点在图中不连通（比如某个租户的文档很少、彼此离得远），搜索路径可能根本走不到它们。
2. **efSearch 不够**：候选队列里大部分是不满足条件的节点，真正能扩展的节点变少，等效的“有效 efSearch”下降。引擎通常的做法是动态放大 efSearch，直到凑够 k 条。
3. **入口点问题**：如果过滤条件排除了入口点所在的区域，搜索起点就是错的。

这就是“混合”策略要做的事：把过滤信息编进图（按租户分区建子图），或者让搜索过程感知基数（先算出候选子集大小，再决定走图还是暴力）。

## 7 量化与压缩：PQ 的误差与召回

### 7.1 PQ 的压缩比与误差

D 维、fp32 的向量占 `4D` 字节。PQ 把向量切成 m 段、每段用 k\* 个中心（k\*=256 时每段 1 字节）编码，占 `m` 字节：

```text
压缩比 = 4D / m
D=768, m=96 → 32 倍（3072 B → 96 B）
D=1536, m=192 → 32 倍（6144 B → 192 B）
```

误差来自两个地方：

1. **重构误差**：每段被替换成离它最近的码本中心，`‖x − x̂‖²` 是 m 段误差之和。段内维度 d' = D/m 越小，段内结构越简单、k-means 拟合越好；m 越大，总误差越小，但码越长。这是 PQ 的 m–k\* 权衡。
2. **排序偏差**：ADC 用 `‖q − x̂‖²` 排序，交叉项 `2(q − x̂)ᵀ(x̂ − x)` 不为零。它导致距离相近的向量排序可能翻转——召回损失的主要来源不是“距离算错了很多”，而是“前 k 名的边界上排错了”。

### 7.2 二值化

把每一维按符号取 0/1，每维 1 bit，D 维就是 D/8 字节，压缩 32 倍（相对 fp32）。距离用 Hamming 距离（异或后数 1 的个数），可以用 popcount 指令算得极快。

它为什么能工作？Charikar（STOC 2002）的随机超平面 LSH 给了一个精确结论：对一个随机方向 r，两个向量 a、b 落在 r 两侧的概率是 θ/π，θ 是它们的夹角。所以 D 个独立随机方向上的 Hamming 距离，期望是 D·θ/π，夹角越小、符号越一致。

直接对 embedding 的每一维取符号，相当于把坐标轴当成“随机方向”。这只在各维大致独立、均值接近 0 时近似成立；预训练模型的输出常常各向异性（少数方向方差很大），取符号前先中心化，必要时做一次随机旋转。维度越高，Hamming 距离对 θ 的估计越准（方差约正比于 1/D），所以二值化在 1024 维上比在 64 维上好用得多。

实践中二值化很少单独用：把它当粗筛（取 top-1000），再用 fp16 或 PQ 重排，这是“二值 + 重排”的标准结构。

### 7.3 实现：PQ 的召回损失

下面的代码在 2000 个 64 维单位向量上比较几种压缩，真值是精确内积的 top-10：

1. PQ（每段 256 个中心，码 1 字节/段），m 从 2 加到 16，看重构误差和召回怎么一起变；
2. int8 标量量化和二值化做量级对照；
3. 二值粗筛 top-200 再用原始向量重排，看能补回多少。

```python
import numpy as np

rng = np.random.default_rng(0)
N, D, K = 2000, 64, 10
# 有结构的向量：5 个簇 + 噪声，模拟“语义相近的文本聚在一起”
cent = rng.normal(0, 1, size=(5, D))
X = cent[rng.integers(0, 5, N)] + rng.normal(0, 0.6, (N, D))
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = cent[rng.integers(0, 5, 50)] + rng.normal(0, 0.6, (50, D))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
TRUTH = [set(np.argsort(-(X @ q))[:K]) for q in Q]           # 精确内积的 top-10


def recall(score_fn):
    """score_fn(q) 返回 (N,) 的相似度，越大越相似。"""
    return np.mean([len(set(np.argsort(-score_fn(q))[:K]) & t) / K for q, t in zip(Q, TRUTH)])


def kmeans(A, k, iters=15, seed=0):
    r = np.random.default_rng(seed)
    C = A[r.choice(len(A), k, replace=False)].copy()
    for _ in range(iters):
        lab = ((A[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = A[lab == j].mean(0)
    return C


def build_pq(m, kstar=256):
    """m 段，每段 kstar 个中心。kstar = 256 时每段码 1 字节，每向量 m 字节。"""
    d = D // m
    books = [kmeans(X[:, t * d:(t + 1) * d], kstar, seed=t) for t in range(m)]
    codes = np.stack([((X[:, None, t * d:(t + 1) * d] - b[None]) ** 2).sum(-1).argmin(1)
                      for t, b in enumerate(books)], 1)        # (N, m)
    recon = np.concatenate([b[codes[:, t]] for t, b in enumerate(books)], 1)

    def score(q):                                              # ADC：查询不量化，查表求和
        T = np.stack([((q[t * d:(t + 1) * d] - b) ** 2).sum(-1) for t, b in enumerate(books)])  # (m, kstar)
        return -T[np.arange(m), codes].sum(1)                  # 距离越小越相似

    err = ((X - recon) ** 2).sum(1).mean()                     # 平均重构误差 ‖x − x̂‖²
    return score, err


print(" 方案          字节/向量  压缩比  重构误差  recall@10")
rows = []
for m in (2, 4, 8, 16):
    score, err = build_pq(m)
    rows.append((m, err, recall(score)))
    print(f" PQ m={m:<2}       {m:<9} {4 * D / m:5.0f}x  {err:8.4f}  {rows[-1][2]:.3f}")

scale = 127 / np.abs(X).max()                                  # int8 标量量化：每维 1 字节
Xq = np.round(X * scale).astype(np.int32)
r_int8 = recall(lambda q: Xq @ np.round(q * scale).astype(np.int32))
print(f" int8          {D:<9} {4:5.0f}x  {'-':>8}  {r_int8:.3f}")

Xb = np.packbits(X > 0, axis=1)                                # 二值化：每维 1 bit，Hamming 距离
r_bin = recall(lambda q: -np.unpackbits(Xb ^ np.packbits(q > 0), axis=1).sum(1))
print(f" 二值          {D // 8:<9} {32:5.0f}x  {'-':>8}  {r_bin:.3f}")

# 二值粗筛 top-200，再用原始向量重排
def bin_rerank(q, R=200):
    cand = np.argsort(np.unpackbits(Xb ^ np.packbits(q > 0), axis=1).sum(1))[:R]
    s = np.full(N, -np.inf)
    s[cand] = X[cand] @ q
    return s
r_bin_rr = recall(bin_rerank)
print(f" 二值+重排200  {D // 8:<9} {32:5.0f}x  {'-':>8}  {r_bin_rr:.3f}")

errs, recs = [e for _, e, _ in rows], [r for *_, r in rows]
assert errs == sorted(errs, reverse=True)                      # 段越多，重构误差越小
assert recs == sorted(recs)                                    # 召回随之上升
assert r_int8 > 0.95                                           # int8 接近精确
assert r_bin < recs[-1] and r_bin_rr > 0.85                    # 二值单用损失大，粗筛 10% 再重排补回大半
print("m 越大误差越小、召回越高；二值必须配重排")
```

输出：

```text
 方案          字节/向量  压缩比  重构误差  recall@10
 PQ m=2        2           128x    0.1738  0.170
 PQ m=4        4            64x    0.1379  0.240
 PQ m=8        8            32x    0.0884  0.446
 PQ m=16       16           16x    0.0331  0.638
 int8          64            4x         -  0.952
 二值          8            32x         -  0.174
 二值+重排200  8            32x         -  0.892
m 越大误差越小、召回越高；二值必须配重排
```

怎么读：

- **PQ 是可控的近似**：m 从 2 加到 16，重构误差降到五分之一，召回从 0.17 升到 0.64。每一行都是一个可选的工作点，选哪个取决于内存预算。这份数据只有 2000 条、5 个簇，簇内向量彼此很近，前 10 名的边界很挤，所以 PQ 的绝对召回偏低；真实库里 PQ 也几乎总要配重排。
- **int8 往往性价比最高**：4 倍压缩，召回 0.95，不用建码本。内存差 4 倍还不够时才考虑 PQ。
- **二值化单用损失大，配重排就能用**：同样 32 倍压缩，二值单用召回 0.17，粗筛 10% 再用原始向量重排就到 0.89。这就是“二值 + 重排”成为标准结构的原因。

## 8 评测：Recall@k、MRR、nDCG，以及在 embedding 层测

### 8.1 三个指标的定义与适用

设一个查询的相关文档集合（或带分级的相关度）为 Rel，系统返回的排序列表为 L：

```text
Recall@k = |L 前 k 个 ∩ Rel| / |Rel|                   前 k 个里找回了多少相关文档
MRR      = 平均( 1 / 第一个相关文档的名次 )              没找到记 0
nDCG@k   = DCG@k / IDCG@k
  DCG@k  = Σ_{i=1..k} (2^{rel_i} − 1) / log2(i + 1)    rel_i 是第 i 位的相关度（二值或分级）
  IDCG@k = 把相关文档按相关度降序排在最前时的 DCG@k
```

| 指标 | 关心什么 | 适用 | 不适用 |
|---|---|---|---|
| Recall@k | 有没有进前 k，不看顺序 | 召回阶段（后面还有重排） | 无重排、用户只看第一条时 |
| MRR | 第一个相关的名次 | 单答案问答、导航类查询 | 多个相关文档时浪费信息 |
| nDCG@k | 位置加权、支持分级相关度 | 有多个相关文档、相关度有强弱的排序 | 只需“进了没有”的召回评估 |

RAG 的召回阶段主要看 Recall@k（k 取送进重排的条数），重排后看送进上下文那几条的 Recall 或 nDCG。完整链路的分层评测见 [core/07 第 10 节](../07-rag-search/README.md#10-rag-评测)。

### 8.2 为什么要在 embedding 层测，而不是端到端

端到端指标（答案正确率、引用准确率）把 embedding、索引、重排、生成混在一起。换了 embedding 模型，端到端掉 3 个点，你无法判断是 embedding 变差、还是切块和它不匹配、还是生成阶段对格式更敏感。

embedding 层的评测把其他环节固定：

```text
固定语料和切块 → 固定索引参数 → 只换编码器 → 看 Recall@k / MRR / nDCG
```

这样一次实验只动一个变量，结论可归因。成本也低：不需要生成，只算向量和排序。要注意的边界是：**embedding 层变好，端到端不一定变好**。原因包括：

- 召回进了前 k，但内容块对生成没用（切块问题）；
- 模型对长上下文的利用方式和你的排布不匹配（Lost in the Middle）；
- 端到端评测集太小，噪声盖过真实差异。

所以两层都要测：embedding 层做快速迭代和归因，端到端做最终验收。

### 8.3 指标的计算与稳定性

下面第 9 节的代码把三个指标在一组手造数据上算一遍，并用 bootstrap 给出置信区间。小评测集上“涨了 2 个点”经常落在噪声里——**报告指标时必须带区间**，这是区分“真的改了”和“随机波动”的最低要求。

## 9 数值例子：一组数字走一遍

用一个 6 条结果的小例子手算三个指标，再跑 bootstrap 看小样本的波动。

```python
import numpy as np

# 6 条结果，按系统排序；rel 是分级相关度（2=很相关，1=有点相关，0=不相关）
rel = np.array([2, 0, 1, 0, 2, 0])
K = 6

# Recall@3：前 3 条里相关（rel > 0）的有 2 条；总共相关 3 条
assert (rel[:3] > 0).sum() == 2 and (rel > 0).sum() == 3
recall3 = 2 / 3
# MRR：第一个相关在第 1 位
mrr = 1 / 1
# nDCG@6：DCG = Σ (2^rel − 1)/log2(i+1)；IDCG 把 [2,2,1,0,0,0] 排在前
disc = 1 / np.log2(np.arange(1, K + 1) + 1)
dcg = ((2.0 ** rel - 1) * disc).sum()
idcg = ((2.0 ** np.array([2, 2, 1, 0, 0, 0]) - 1) * disc).sum()
ndcg = dcg / idcg
print(f"Recall@3={recall3:.3f}  MRR={mrr:.3f}  nDCG@6={ndcg:.3f}  (DCG={dcg:.2f}, IDCG={idcg:.2f})")
assert round(recall3, 3) == 0.667 and round(ndcg, 3) == 0.864
# 手算：DCG = 3/1 + 1/log2(4) + 3/log2(6) = 3 + 0.5 + 1.161 = 4.66；IDCG = 3 + 3/log2(3) + 1/2 = 5.39


# 二值相关度的 nDCG：只看"进了前 k"和"位置"，不区分强弱
rel2 = (rel > 0).astype(float)
dcg2 = (rel2 * disc).sum()
idcg2 = (np.array([1, 1, 1, 0, 0, 0]) * disc).sum()
assert abs(dcg2 / idcg2 - 0.885) < 0.001       # 比分级的 0.864 高：第 5 位的强相关不再被看重

# bootstrap：40 个查询，每个查询的 Recall@10 在 [0, 1] 上取值，看均值的 95% 区间
rng = np.random.default_rng(0)
per_query = rng.binomial(10, 0.8, size=40) / 10       # 真值 0.8
boot = rng.choice(per_query, size=(10000, 40), replace=True).mean(1)
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"40 个查询：均值 {per_query.mean():.3f}，95% 区间 [{lo:.3f}, {hi:.3f}]，半宽 {(hi-lo)/2:.3f}")
assert (hi - lo) / 2 > 0.03                            # 40 个查询的半宽超过 3 个点，3 个点的差异不可信
# 400 个查询时区间收窄约 sqrt(10) 倍
per_query2 = rng.binomial(10, 0.8, size=400) / 10
boot2 = rng.choice(per_query2, size=(10000, 400), replace=True).mean(1)
lo2, hi2 = np.percentile(boot2, [2.5, 97.5])
print(f"400 个查询：均值 {per_query2.mean():.3f}，95% 区间 [{lo2:.3f}, {hi2:.3f}]，半宽 {(hi2-lo2)/2:.3f}")
assert 2.5 < (hi - lo) / (hi2 - lo2) < 4             # 查询数 ×10，区间约收窄 √10 ≈ 3.2 倍
```

输出：

```text
Recall@3=0.667  MRR=1.000  nDCG@6=0.864  (DCG=4.66, IDCG=5.39)
40 个查询：均值 0.782，95% 区间 [0.740, 0.825]，半宽 0.042
400 个查询：均值 0.792，95% 区间 [0.779, 0.805]，半宽 0.013
```

读法：

- 三个指标对同一组结果的评价不同：MRR 是 1.0（第一个就相关），Recall@3 只有 0.667（第三个相关文档没进前三），nDCG 是 0.864。选哪个指标取决于业务：用户只看第一条，MRR 就够了；后面还有重排，Recall 才对。
- 40 个查询时 95% 区间的半宽约 0.04，**“涨了 3 个点”在 40 个查询上分辨不出来**。400 个查询时半宽降到 0.013，约是原来的 1/√10。评测集至少要几百个查询，或者用配对比较（同一个查询上 A/B 的差值）降低方差。

## 10 工程细节与常见坑

每条写现象、原因、排查、处理。

**1. 训练和推理的分词、前缀、指令不一致**

- 现象：离线评测很好，上线后检索质量断崖；或者同一模型在不同的调用方式下（有的加 `query: ` 前缀，有的不加）top-1 命中率差一截。
- 原因：非对称检索模型训练时查询和文档各用一种前缀，推理时漏掉前缀，等于用了一个没训过的输入分布。分词器版本不同、大小写/空白处理不同、截断长度不同（训练 512、推理传 8192 被静默截断）都有同样效果。
- 排查：把“训练时怎么构造输入”写成代码里的一个函数，推理复用同一个函数；抓一条真实查询，打印经过完整预处理后的字符串，和训练数据的样本逐字符对比；对比加不加前缀两种调用的 embedding 余弦。
- 处理：前缀、指令、分词器、最大长度都固化成配置，和模型版本绑定；上线前跑一遍“预处理一致性”测试。

**2. 归一化漏做**

- 现象：换了索引库后同样的数据排序变了；或者长文档系统性排前面。
- 原因：训练用余弦，索引写了未归一化的向量，用内积排序；或索引是 L2，但训练目标不是 L2。第 4 节验证过：不归一化时模长乘进内积，排序会被文档长度带偏。
- 排查：抽样检查入库向量的模长是否都在 1 附近（`np.linalg.norm` 全等于 1）；用同一个查询分别按余弦和按内积排，看前 10 是否一致。
- 处理：归一化放在编码函数内部，不让调用方决定；索引层的距离类型和归一化状态写在同一个配置里。

**3. 索引不更新**

- 现象：新文档搜不到；删掉的文档还在被引用；召回率随时间缓慢下降。
- 原因：HNSW/IVF 都是静态索引，向量化的批次任务跑完就不再加新文档。删除在有些实现里是“逻辑删除”（标记后过滤），会拖慢查询并把回收压力留到最后。文档更新了内容但没重新嵌入，索引里还是旧向量。
- 排查：对账“源文档数 vs 索引向量数”；用最近 24 小时新增的文档造查询，测召回；看索引的删除标记比例。
- 处理：增量写入要有明确的路径（HNSW 支持增量插入，IVF 需要定期重训簇心）；删除用物理删除或定期重建；文档变更触发重新嵌入，用内容哈希去重。

**4. 过滤条件没进索引**

- 现象：带权限/租户条件的检索，偶尔返回越权文档，或者返回条数明显偏少。
- 原因：过滤在应用层做（拿回 top-k 再筛），既漏召回（第 6 节的 K 不够）又有越权风险（top-k 里包含了无权限文档，只要日志或异常路径泄露就出事）；过滤字段没建标量索引，每次查询全表扫。
- 排查：统计返回条数 < 请求条数的比例；用只属于某个租户的查询测，看结果是否全在该租户内；看查询计划里过滤字段是否走了索引。
- 处理：过滤下推到检索层，字段建标量索引；选择率低的强条件改 pre-filter 或 filtered search；返回条数不足时显式告警而不是静默返回。

**5. 索引参数按默认值上线**

- 现象：召回率比离线评测低；P99 延迟不稳定。
- 原因：`efSearch`、`nprobe` 用了库的默认值，和你的数据规模、维度、召回目标不匹配。HNSW 在小数据上默认参数很好，数据量涨 10 倍后同样的 `efSearch` 召回会掉——图的规模变大，需要的搜索宽度也变大。
- 排查：在自己的数据上跑第 5.5 节那样的召回-访问次数曲线，把工作点画出来；监控线上召回（用一个小的人工标注集定期抽样）。
- 处理：按数据量重设参数；把召回和延迟一起做回归测试，参数变更走 A/B。

**6. 过度压缩**

- 现象：内存省下来了，但 top-10 的相关性明显变差，重排也救不回来。
- 原因：PQ 的 m 太小（重构误差大），或二值化没有加重排；或者用 PQ 距离直接当最终排序。
- 排查：对同一批查询，比较压缩前后 top-k 的重合度（第 7.3 节的 Recall@k）；看损失集中在 m 很小的配置还是所有配置。
- 处理：压缩向量只做粗筛，取 10–50 倍 k 的候选，用原始向量或 fp16 重排；PQ 的 m 按召回曲线选。

**7. 用错距离度量**

- 现象：离线评测正常，线上排序像是随机的。
- 原因：模型训练用内积（未归一化），索引配了 L2；或模型训练用余弦，索引配了内积但向量没归一化；或用了 `IndexFlatIP` 却忘了数据是 fp16 截断的。
- 排查：取 10 条向量，手算余弦、内积、L2 三种距离的排序，和索引返回的顺序对比。
- 处理：距离度量、归一化、索引类型三者绑定成一个配置项；单元测试里固定一组向量验证排序。

**8. 评测集不代表线上分布**

- 现象：离线 Recall 很高，线上用户抱怨搜不到。
- 原因：评测集来自人工构造的“标准问法”，线上是长尾口语、错别字、多语言混用；或者评测集只覆盖了热门文档。
- 排查：从线上真实查询里分层抽样（按查询长度、语言、是否有结果），人工标一部分；看离线集和线上集的长度/词汇分布差异。
- 处理：评测集定期从线上补样；分层报告指标，不只报平均值。

## 11 对比与取舍

### 11.1 索引结构

| 结构 | 原理 | 查询复杂度 | 召回 | 内存 | 适用规模 | 主要代价 |
|---|---|---|---|---|---|---|
| flat | 全扫 | O(ND) | 100% | 原始向量 | < 10 万 | 延迟随 N 线性涨 |
| IVF | k-means 分簇，扫 nprobe 个簇 | O(nlist·D + nprobe/nlist·N·D) | 高（nprobe 可调） | 原始向量 + 簇心 | 10 万–1 亿 | 簇边界漏召回；需要重训簇心 |
| IVF-PQ | IVF + PQ 编码 | 同上，但距离用码表 | 中（PQ 误差） | 大幅压缩 | 1 亿–百亿 | 建码本、召回损失 |
| HNSW | 分层近邻图 | O(log N · M)；第 0 层约 O(efSearch·M) | 高（efSearch 可调） | 原始向量 + 图（约 8%） | 10 万–1 亿 | 建图慢、内存大、删除麻烦 |
| 二值 + 重排 | 1 bit/维，Hamming 粗筛 | O(N·D/64) | 低（靠重排补） | 1/32 | 十亿级 | 必须加重排 |

选型顺序：先看规模（< 10 万用 flat），再看内存（能不能全放 fp16），最后看是否要过滤和更新。**HNSW 是默认选择，IVF-PQ 是内存不够时的选择，二值 + 重排是极致规模下的选择。**

### 11.2 训练目标与负例策略

| 策略 | 负例从哪来 | 优点 | 缺点 | 什么时候用 |
|---|---|---|---|---|
| 批内负例 | 同 batch 的其他文档 | 零额外计算，稳定 | 训练后期梯度消失；受 batch 组成影响 | 默认起点；batch 尽量大 |
| 难负例（离线挖） | 用旧模型检索出的 top 非相关 | 实现简单，效果好 | 负例分布随模型过时 | 有现成的检索索引时 |
| ANCE（在线挖） | 用最新模型的异步索引检索 | 负例分布持续更新 | 工程复杂，假负例偏差 | 大规模、追求极限效果 |
| 蒸馏 | 教师模型的排序分布 | 学生小模型也能学到好排序 | 要训练/运行教师 | 压缩模型、领域适配 |

### 11.3 压缩手段

| 手段 | 压缩比 | 召回损失 | 需要额外结构 | 建议用法 |
|---|---|---|---|---|
| fp16 | 2× | 几乎为 0 | 无 | 默认 |
| int8 | 4× | 小 | 每维缩放因子 | 大多数大规模场景 |
| PQ(m=8, D=64) | 32× | 明显 | 码本、查询码表 | 十亿级内存受限 |
| 二值 | 32× | 大 | 无 | 粗筛 + 重排 |

## 12 自测清单

- [ ] 从 softmax 交叉熵推出 InfoNCE，写出 `∂L/∂s = (p − e)/τ`，解释批内负例为什么几乎不花额外计算
- [ ] 说清 τ 调大调小对梯度分布和训练稳定性的影响，解释 CLIP 为什么把 τ 设为可学习参数
- [ ] 说出批内负例在训练后期为什么失效，ANCE 怎么解决、代价是什么
- [ ] 区分对称与非对称检索，说出三种处理非对称的方法
- [ ] 证明归一化后内积等于余弦，说出 L2 与余弦的单调关系，以及不归一化会怎样
- [ ] 算出 1 亿条 1024 维向量在 fp32/fp16/int8 下的存储
- [ ] 说清 CLS、mean、last-token 三种池化的原理和适用模型
- [ ] 写出 flat、IVF、PQ、HNSW 的复杂度，说清 HNSW 的 `M`、`efConstruction`、`efSearch` 各控制什么
- [ ] 画出（或描述）召回-访问次数曲线，解释它为什么先陡后平
- [ ] 写出 post-filter 返回不足 k 条的概率，算出 K 需要放大多少倍
- [ ] 算出 PQ 的压缩比，说出它的误差来自哪两处
- [ ] 说出二值化背后的 θ/π 关系、为什么维度越高越好用，以及为什么必须配合重排
- [ ] 区分 Recall@k、MRR、nDCG 的适用场景，说出为什么要在 embedding 层评测
- [ ] 说出至少五个生产里的坑，以及每个的现象和排查方法

## 资料

- van den Oord、Li、Vinyals，[Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)，arXiv 1807.03748，2018-07（InfoNCE 的出处）
- Radford 等，[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)，arXiv 2103.00020，2021-02（CLIP，可学习的温度）
- Gao、Yao、Chen，[SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821)，arXiv 2104.08821，2021-04（句向量对比学习、温度 0.05）
- Xiong 等，[Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval](https://arxiv.org/abs/2007.00808)，arXiv 2007.00808，2020-07（ANCE）
- Karpukhin 等，[Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)，arXiv 2004.04906，2020-04（DPR，双塔与非对称检索）
- Wang 等，[Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533)，arXiv 2212.03533，2022-12（E5 与 `query:` / `passage:` 前缀）
- Kusupati 等，[Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147)，arXiv 2205.13147，2022-05（可变维度 embedding）
- Malkov、Yashunin，[Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)，arXiv 1603.09320，2016-03（HNSW；2018 年发表于 IEEE TPAMI）
- Jégou、Douze、Schmid，[Product Quantization for Nearest Neighbor Search](https://ieeexplore.ieee.org/document/5432202)，IEEE TPAMI 2011（PQ；DOI 10.1109/TPAMI.2010.57）
- Johnson、Douze、Jégou，[Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734)，arXiv 1702.08734，2017-02（Faiss；`nlist ≈ 4√N` 等经验值见其 wiki）
- Charikar，[Similarity Estimation Techniques from Rounding Algorithms](https://doi.org/10.1145/509907.509965)，STOC 2002（随机超平面 LSH，二值化的理论基础）
- Faiss 文档，[Guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index)（索引选型与 `nlist` 经验值）、[Faiss wiki](https://github.com/facebookresearch/faiss/wiki)，2026-11 查阅
- Qdrant 文档，[Filtering](https://qdrant.tech/documentation/concepts/filtering/)（基于基数估计的 pre-filter / post-filter 策略切换），2026-11 查阅
- pgvector 文档，[Filtering](https://github.com/pgvector/pgvector#filtering)（iterative index scan 与 `hnsw.ef_search` 的关系），2026-11 查阅
- Muennighoff 等，[MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316)，arXiv 2210.07316，2022-10（embedding 的分任务评测）
