# Prompt 与 Context Engineering

> 预计 150 分钟 · [配套练习](questions.md)
> 前置：[LLM 与 Transformer 基础](../../foundations/llm-foundations/README.md)（token、注意力、KV Cache）、[Agent 架构](../../runtime/agent-architecture/README.md)

## 1 上下文装配如何筛选有效证据

Prompt Engineering 关注指令、示例和输出约束。Context Engineering 还要决定本轮模型能看到哪些历史消息、工具结果和检索证据。装配时先检查证据是否适用，再根据相关性和 token 预算决定保留哪些内容。相关性很高的过期结果尤其容易造成误判。

例如，排查服务超时的 Agent 先查了预发布环境，用户随后要求改查生产环境。服务仓库地址与环境无关，可以复用。部署版本和排队时长都与环境有关，必须重查。即使环境不变，排队时长也可能很快过期。由这些数据得到的摘要“当前版本存在排队瓶颈”同样受环境和时效限制。

```mermaid
flowchart LR
    A[当前目标与查询参数] --> B{逐条核对依赖与时效}
    H[历史工具结果] --> B
    B -->|参数不符或过期| C[丢弃旧值，按需重查]
    C --> D[候选证据]
    B -->|仍然有效| D
    D --> E[按相关性排序并分配预算]
    E --> F[本轮模型输入]
```

下面的例子固定了请求方身份与访问权限。`depends` 记录查询结果依赖的参数，`until` 表示结果失效的时刻。以秒为单位，排队时长仅在第 15 秒之前可用。缺少必要参数的记录也会被排除。实际部署还应核对来源版本、租户与权限，发生变更时可提前作废记录。

```python
facts = {
    "仓库地址": ({"service": "search"}, 100),
    "部署版本": ({"service": "search", "env": "staging"}, 100),
    "排队时长": ({"service": "search", "env": "staging"}, 15),
}

def valid(request, now):
    return {key for key, (depends, until) in facts.items()
            if now < until and depends.items() <= request.items()}

staging = {"service": "search", "env": "staging"}
assert valid(staging, 14) == set(facts)
assert valid(staging, 15) == {"仓库地址", "部署版本"}
assert valid(dict(staging, env="prod"), 14) == {"仓库地址"}
assert valid({"service": "search"}, 14) == {"仓库地址"}
assert valid({"service": "ranking"}, 14) == set()

# 摘要引用的是生成时的具体记录。即使查到了同名新值，也要重新判断旧结论。
versions = {"部署版本": 7, "排队时长": 3}
summary_sources = versions.copy()

def can_reuse(request, now):
    usable = valid(request, now)
    return all(key in usable and versions.get(key) == version
               for key, version in summary_sources.items())

assert can_reuse(staging, 14)
assert not can_reuse(staging, 15)  # 一项依据过期
assert not can_reuse(dict(staging, env="prod"), 14)
versions["部署版本"] += 1
assert not can_reuse(staging, 14)  # 未过期，来源已更新
```

`can_reuse` 只检查摘要的依据是否仍然适用。即使两条记录都有效，排队时长也不足以证明部署版本是瓶颈的成因；因果判断还需对照相同负载下不同版本的表现。

排查错误回答时，先比较**检索候选、实际输入、生成答案**三份记录。证据在候选中就已缺失，回查[召回与重排](../../data/rag-search/README.md#10-rag-评测)。候选中有、输入中缺失，查[装配与截断](#7-上下文窗口预算与截断)。若证据已经进入输入，固定文档集合后改变[证据位置](#24-位置效应)或[示例顺序](#4-few-shot-的机制)，观察错误是否随之变化。长任务中还要核对[压缩前后的执行状态](../context-compaction/README.md)。

| 符号 | 含义 |
|---|---|
| n | 上下文里的 token 数（注意力要覆盖的位置数） |
| s_j | 当前查询对第 j 个位置的注意力打分（softmax 之前） |
| a_j | 第 j 个位置分到的注意力权重，Σ a_j = 1 |
| Δ | 关键位置的打分比干扰位置高出多少 |
| μ, σ | 干扰位置打分的均值和标准差 |
| k | 第几轮（从 0 起） |
| P | 稳定前缀的 token 数（工具定义 + system + 稳定参考资料） |
| h | 前缀缓存命中率：命中 token 数 / 输入 token 数 |
| ρ_r, ρ_w | 缓存读价、写价相对基础输入价的倍率 |

## 2 从 Prompt 到 Context：定义与因果链

### 2.1 两个定义

[Anthropic 的上下文工程文章](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)（2025-09-29）将指令设计与每次推理前的信息选择区分开来。两者可以单独验证。

| 要验证的变化 | 保持不变的条件 | 观察指标 |
|---|---|---|
| 修改指令，要求诊断报告明确注明环境 | 相同模型、同批证据和问题 | 报告中环境是否写全，是否引用了错误的部署版本 |
| 按服务、环境和生效时间筛选材料 | 相同指令、同一份工具结果快照 | 过期证据进入输入的比例、必要证据覆盖率、结论正确率 |

若指令和材料同时改变，可对照两版指令与两种筛选策略的四个组合。仅比较改动前后两个版本，无法确定是哪一项改进起了作用。

### 2.2 注意力稀释：一个 softmax 推导

只看单个注意力头。固定关键位置的打分，逐个加入无关位置，观察分母如何变化。这个计算说明注意力权重的变化，无法直接预测整道题的正确率。

取一个查询 token 对 n 个位置的注意力。设其中 1 个位置含有关键信息，打分为 s* = μ + Δ；其余 n−1 个是干扰位置，打分 s_j 独立服从 N(μ, σ²)。关键位置的权重是：

```text
a* = e^{s*} / ( e^{s*} + Σ_{j=1}^{n-1} e^{s_j} )
```

n 较大时，按大数定律 Σ e^{s_j} ≈ (n−1)·E[e^{s_j}]。正态变量的指数的期望是 E[e^{s_j}] = e^{μ + σ²/2}（对数正态分布的均值）。代入，分子分母同除 e^μ：

```text
a* ≈ e^Δ / ( e^Δ + (n−1)·e^{σ²/2} )
```

在这个单查询、单注意力头的近似模型中：

1. **Δ 不变时，a* 随 n 单调下降。** 关键信息本身没变，只是旁边多了内容，它分到的权重就变少了。
2. **要保持 a* = 1/2，Δ 必须随 ln n 增长。** 令 e^Δ = (n−1)·e^{σ²/2}，得 Δ_half = ln(n−1) + σ²/2。上下文每长 10 倍，关键位置的打分优势要多 ln 10 ≈ 2.3 才能保住同样的权重。
3. **少量高分干扰项就能显著改变权重。** 固定关键位置的绝对分数，将一个干扰项的打分均值提高 4，其对分母的期望贡献会变为原来的 `e⁴ ≈ 54.6` 倍。语义相似的文本是否真的获得更高分，需要测量；这个推导本身不能预测整套模型的答题准确率。

这里把随机分母中的干扰项之和换成了它的期望。有限样本下，分式的期望通常不等于把期望代入分母的结果。下面用模拟检查近似误差。代码将关键位置的绝对分数固定为 `DELTA`，改变 `mu` 时，公式中的相对优势 Δ 等于 `DELTA - mu`。

```python
import numpy as np

# 简化模型：一个查询 token 对 n 个位置做注意力。关键位置分数固定为 DELTA，
# 其余 n-1 个“干扰”位置的打分独立服从 N(μ, σ²)。关键位置分到的注意力权重：
#   a*(n) = exp(DELTA) / (exp(DELTA) + Σ_j exp(z_j))
rng = np.random.default_rng(0)
DELTA, SIGMA = 6.0, 1.0


def weight_mc(n, mu=0.0, trials=2000):
    """蒙特卡洛：z 形状 (trials, n-1)，返回关键位置权重的平均值。"""
    z = rng.normal(mu, SIGMA, size=(trials, n - 1))
    return float(np.mean(np.exp(DELTA) / (np.exp(DELTA) + np.exp(z).sum(axis=1))))


def weight_approx(n, mu=0.0):
    return np.exp(DELTA) / (np.exp(DELTA) + (n - 1) * np.exp(mu + SIGMA**2 / 2))


ns = [100, 1_000, 10_000]
mc = [weight_mc(n) for n in ns]
ap = [weight_approx(n) for n in ns]
for n, a, b in zip(ns, mc, ap):
    print(f"n={n:>6}  蒙特卡洛 {a:.4f}  近似式 {b:.4f}")

# 1) 近似式和蒙特卡洛一致（n 大时大数定律让 Σ e^z ≈ (n-1)·E[e^z]）
assert all(abs(a - b) / b < 0.05 for a, b in zip(mc, ap))

# 2) 打分优势不变，上下文变长，关键位置的权重单调下降
assert mc[0] > mc[1] > mc[2]

# 3) 要让权重保持 1/2，Δ 必须随 ln(n) 增长：Δ_half = ln(n-1) + σ²/2（μ = 0）
for n in ns:
    d_half = np.log(n - 1) + SIGMA**2 / 2
    a = np.exp(d_half) / (np.exp(d_half) + (n - 1) * np.exp(SIGMA**2 / 2))
    assert abs(a - 0.5) < 1e-12
# 上下文每长 10 倍，需要的优势多 ln(10) ≈ 2.3
assert abs((np.log(9_999) - np.log(999)) - np.log(10)) < 1e-3

# 4) 固定其他参数，同样 1,000 个位置，干扰项打分均值 μ 从 0 升到 2
w_unrelated, w_similar = weight_mc(1_000, mu=0.0), weight_mc(1_000, mu=2.0)
print(f"n=1000  μ=0 {w_unrelated:.4f}  μ=2 {w_similar:.4f}")
assert w_similar < w_unrelated / 3

# 5) 100 个位置里有 10 个干扰项的均值提高到 4，另 89 个干扰项仍取 μ=0。
#    用模拟得到的平均权重反解：若干扰项均值全为 0，达到相同权重需要多少个位置？
z_mix = np.concatenate([rng.normal(4.0, SIGMA, (2000, 10)), rng.normal(0.0, SIGMA, (2000, 89))], axis=1)
w_mix = float(np.mean(np.exp(DELTA) / (np.exp(DELTA) + np.exp(z_mix).sum(axis=1))))
n_equiv = 1 + np.exp(DELTA) * (1 / w_mix - 1) / np.exp(SIGMA**2 / 2)   # 反解近似式里的 n
print(f"混合分布下的关键位置权重 {w_mix:.4f}，等效总位置数 {n_equiv:.0f}")
assert w_mix < mc[0] / 2 and 500 < n_equiv < 700
```

### 2.3 上下文腐化：实验上看到了什么

Anthropic 文章里“context rot”一词链接到 Chroma 的技术报告 [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot)（Hong、Troynikov、Huber，2025-07-14）。报告测了 18 个模型，做法是固定任务难度、只改输入长度。报告的定性结论：

| 实验 | 改变什么 | 报告的现象 |
|---|---|---|
| 输入长度 | 只加长输入，任务不变 | 所有实验里，效果都随输入变长而下降，而且下降不均匀 |
| 问题与答案的相似度 | 让问题和“针”（藏在长文里的答案句）在语义上更远 | 相似度越低，效果随长度下降得越快；短输入时低相似度也能答对 |
| 干扰项 | 加入和答案相近但不对的句子 | 一个干扰项就让效果低于基线，四个更差；不同干扰项的影响不一样，长度越长差别越大 |
| 文本结构 | 把背景长文打乱成句子级随机顺序 | 打乱后效果反而更好，18 个模型都是如此；报告说原因还不清楚 |
| LongMemEval | 只给相关的约 300 token，或给完整的约 113k token | 所有模型在聚焦版上都明显更好；开启思考模式两种都提升，差距仍在 |
| 重复词复制 | 输出长度随输入一起增长 | 所有模型都随长度变差，会多写、少写或写出输入里没有的词 |

报告还有两点要注意。第一，在它的“针在长文里”任务中，针放在 11 个不同位置，效果没有明显差别；这和下一节的位置效应不矛盾，任务和设置不同，结论也不能直接外推。第二，报告不解释下降的原因，说那需要机制可解释性研究。2.2 节的推导只是一个与现象相容的直觉，不是报告给出的解释。

对工程的含义：**“窗口放得下”和“模型用得好”是两回事。**正确的信息在上下文里还不够，它怎么呈现、旁边有什么同样重要。

### 2.4 位置效应

[Liu 等，Lost in the Middle，2307.03172](https://arxiv.org/abs/2307.03172)（2023-07）在多文档问答和键值检索上改变相关信息的位置，发现效果曲线呈 U 形：相关信息在开头或末尾时最好，在中间时明显下降，长上下文版本的模型也是如此。实验设置和更多结论见 [检索材料的位置效应](../../data/rag-search/README.md#91-上下文排布lost-in-the-middle)，这里只用它的定性结论。

位置效应是在材料相同、位置不同时测得的任务表现差异。第 2.2 节的推导计算的是加入新位置后单个注意力头的权重。两者的自变量和观测指标都不同，不能从前一个公式推导出后一条性能曲线。

### 2.5 因果链

要判断错误由哪一步引起，需要给可能的解释安排不同的对照。以下实验均使用同一模型版本、解码参数和判分规则，按题保留各组结果。

| 待验证的解释 | 只改变哪项条件 | 能得出什么结论 |
|---|---|---|
| 证据位置影响答案 | 使用同一份文档集合，轮换目标段落位置 | 对比同一问题在不同位置的正确率和引用支持率 |
| 近似答案造成干扰 | 保持长度和位置相同，把无关段落替换为表述相近的旧条款 | 测量任务对特定干扰项的敏感性 |
| 前缀变化增加开销 | 复用同一轮业务内容，把时间戳放到固定段之前或之后 | 在相同缓存配置下对比实际命中量、首字延迟与输入费用 |

若第一组出现差异，只能说明这批任务对位置敏感。要进一步讨论模型内部为何产生差异，还需要分析各层的计算，单凭回答结果无法确定具体机制。

## 3 Prompt 的结构

### 3.1 六个部分

一个可维护的 system prompt 通常分成以下几块，用 Markdown 标题或 XML 标签分隔：

| 部分 | 写什么 | 常见错误 |
|---|---|---|
| 角色与目标 | 这个助手服务谁，要达成什么结果 | 只写“你是一个有帮助的助手” |
| 背景信息 | 模型不知道、但做决策需要的事实 | 假设模型知道内部术语 |
| 任务与步骤 | 要做什么，有没有固定顺序 | 写成几十条 if-else |
| 约束 | 不能做什么，遇到什么情况要停下或转人工 | 约束之间互相冲突 |
| 输出格式 | 字段、长度、语气，最好给一个样例 | 只说“输出 JSON” |
| 示例 | 少量典型输入输出 | 把所有边界情况都塞进去 |

Anthropic 的文章建议写在“合适的高度”：太具体会变成脆弱的硬编码规则，太抽象又默认模型和你有共同背景。推荐的迭代方式是先用最强的模型和最简的 prompt 跑起来，看到具体失败再补指令。“最简”不等于“最短”。

### 3.2 为什么要分块、用分隔符

分块有三个作用，都能对回上一节的因果链：

- **减少互相干扰**。规则、资料、示例混在一段里，示例里的具体内容会被当成规则，资料里的祈使句会被当成指令。分隔符给模型一个边界信号。
- **方便按需加载**。只在特定场景用到的规则拆成独立的块，不用时不装，直接减总量。
- **方便缓存和版本管理**。稳定的块放前面、整体做版本号；变化的块放后面。见第 6 节和第 9 节。

### 3.3 角色和优先级

一次调用里通常有 system、user、assistant、tool 几种角色。[Wallace 等，The Instruction Hierarchy，2404.13208](https://arxiv.org/abs/2404.13208)（2024-04）指出，模型把开发者的 system prompt 和不可信的用户或第三方文本当成同等优先级，是注入和越狱的主要原因之一。论文提出训练模型在指令冲突时优先服从高权限来源。写 prompt 时要配合这个顺序：规则写在 system 里，外部数据放在 user 或 tool 结果里并明确标注来源。

## 4 Few-shot 的机制

### 4.1 示例在教模型什么

直觉上，few-shot 示例在教“输入到标签的映射”。[Min 等，Rethinking the Role of Demonstrations，2202.12837](https://arxiv.org/abs/2202.12837)（2022-02）的实验说明不完全是这样。论文把示例里的正确标签随机替换，在分类和多选任务上，论文测的 12 个模型几乎都只下降 0 到 5 个百分点（论文报告的绝对值）。论文认为示例真正提供的是三样东西：

1. **标签空间**：可能的答案有哪些；
2. **输入文本的分布**：真实输入长什么样；
3. **整体格式**：输入和答案怎么排。

论文还发现，标签空间未知时，用随机英文词当标签也比完全不给标签好得多，说明格式本身就有用。这对 Agent 的启示是：示例的主要价值在“演示输出的形状和取值范围”，所以示例的格式要和你期望的输出完全一致，示例输入的分布要像真实请求。

这个结论有边界：论文也报告，GPT-J 在分类任务上标签全错时效果下降接近 10 个点，只是仍明显好于不给示例。所以“标签对错无所谓”不能当成通用规则，只能说“示例的格式和分布比单条标签更重要”。

### 4.2 三种偏差

[Zhao 等，Calibrate Before Use，2102.09690](https://arxiv.org/abs/2102.09690)（2021-02）在 GPT-3 上发现，few-shot 准确率对格式、示例选择、示例顺序都很敏感。论文报告，在情感分类上固定 4 个示例、只换它们的顺序，准确率就能从接近随机变到接近当时最好的结果。论文把原因归为三种偏差：

| 偏差 | 现象 | 论文的例子 |
|---|---|---|
| 多数标签偏差（majority label bias） | 示例里哪个标签多，模型就偏向哪个 | 从 0-shot 换到 1-shot 准确率常常下降，因为模型经常重复那一个示例的类别 |
| 近因偏差（recency bias） | 偏向提示末尾出现的答案 | 示例为 P P P N 时，近 90% 的预测是 Negative，尽管 3/4 的示例是 Positive |
| 常见 token 偏差（common token bias） | 偏向预训练里常见的 token | 事实抽取任务里常答 “America” 这类常见实体 |

在这个实验中，仅调整示例顺序就可能改变预测结果。要区分标签分布和排列的影响，可固定同一组示例比较多种顺序，再换成标签均衡的示例组复测。

[Lu 等，Fantastically Ordered Prompts，2104.08786](https://arxiv.org/abs/2104.08786)（2021-04）补了三点：顺序敏感在各种模型规模上都存在，加大模型只能部分缓解；好的顺序不依赖于某个特定的样本子集（原文 “it is not related to a specific subset of samples”），换一组样本照样存在顺序敏感；**好的顺序不能跨模型迁移**，论文报告同一个排列换到同系列另一个规模的模型上，可能从表现很好掉到接近随机。论文的做法是让模型自己生成一个无标签的探测集，选预测标签分布熵高的排列（避免预测全倒向一类），论文报告在 11 个文本分类任务上平均相对提升 13%。

### 4.3 上下文校准

Zhao 等给的修正方法叫上下文校准（contextual calibration）。思路是：先测出“这套示例本身”让模型偏向哪个答案，再把这个偏好除掉。

1. 用同一套示例，把测试输入换成无内容输入（论文用 “N/A”、“[MASK]” 和空串三个取平均），得到模型对各标签的概率 p̂_cf。理想情况下它应当是均匀的；论文的例子里，SST-2 上模型给无内容输入的 Positive 概率是 61.8%。
2. 设仿射变换 q̂ = softmax(W·p̂ + b)，取 W = diag(p̂_cf)⁻¹，b = 0。
3. 预测时对 W·p̂ 取 argmax。

为什么这样能去掉偏差，可以在二分类里推一下。把模型对“P”的 logit 写成 ℓ = 任务信号 + b（b 是示例带来的偏差），则 p_P = σ(ℓ)，无内容输入时任务信号为 0，p_cf,P = σ(b)。校准后两类之比是：

```text
(p_P / p_cf,P) / (p_N / p_cf,N)
  = [σ(ℓ)/σ(b)] · [σ(−b)/σ(−ℓ)]
  = e^{ℓ} / e^{b}                      （因为 σ(x)/σ(−x) = e^x）
  = e^{ℓ − b}
```

取对数，判决量变成 ℓ − b，偏差被整体减掉。这是本章的推导。它也说明了校准的局限：只能去掉**与输入无关的常数偏差**。如果偏差随输入变化，无内容输入测出来的 b 就不准。

下面的玩具模型用虚构的系数复现这三种偏差和校准的效果。系数不是论文的拟合值，只用来验证机制。

```python
import itertools
import numpy as np

# 玩具模型：二分类情感任务，标签 P / N。模型对“P”的 logit = 任务信号 + 提示偏差 + 常见 token 偏差。
#   任务信号  s·y + ε，y = +1(P) / -1(N)，ε ~ N(0, 1)
#   多数标签偏差  α·(#P − #N)/k                 示例里哪个标签多，就偏向哪个
#   近因偏差      β·Σ_i w_i·y_i，w_i = γ^(k−i)   越靠后的示例权重越大
#   常见 token 偏差 c                            与示例无关的固有偏好
# 这组系数是虚构的，只用来复现 Zhao 等（2102.09690）描述的定性现象，不是论文的拟合结果。
rng = np.random.default_rng(1)
S, ALPHA, BETA, GAMMA, C = 1.5, 1.0, 2.0, 0.3, 0.2
y_test = rng.choice([1, -1], size=4000)                       # 形状 (4000,)，平衡的测试集
task_logit = S * y_test + rng.normal(0, 1, size=y_test.shape)


def prompt_bias(labels):
    k = len(labels)
    majority = ALPHA * sum(labels) / k
    recency = BETA * sum(GAMMA ** (k - 1 - i) * y for i, y in enumerate(labels))
    return majority + recency + C


def evaluate(labels):
    b = prompt_bias(labels)
    raw = np.where(task_logit + b > 0, 1, -1)
    # 上下文校准：喂入无内容输入（如 "N/A"），任务信号为 0，模型给 P 的概率就是 σ(b)。
    # 论文取 W = diag(p_cf)^-1、b = 0。二分类时 q_P/q_N = (p_P/p_cf,P)/(p_N/p_cf,N)，
    # 取对数正好是 logit − logit_cf，也就是把整个偏差 b 减掉。
    p = 1 / (1 + np.exp(-(task_logit + b)))
    p_cf = 1 / (1 + np.exp(-b))
    q_p, q_n = p / p_cf, (1 - p) / (1 - p_cf)
    cal = np.where(q_p > q_n, 1, -1)
    raw_acc, cal_acc = float(np.mean(raw == y_test)), float(np.mean(cal == y_test))
    return raw_acc, cal_acc, float(np.mean(raw == -1))   # 最后一项：预测为 N 的比例


P, N = 1, -1
# 1) 同样 2 个 P、2 个 N，只换顺序（6 种排列），准确率差距很大
orders = sorted(set(itertools.permutations([P, P, N, N])))
res = {o: evaluate(list(o)) for o in orders}
raw_accs = [r[0] for r in res.values()]
for o, (ra, ca, neg) in res.items():
    print("".join("P" if y == 1 else "N" for y in o), f"原始 {ra:.3f}  校准后 {ca:.3f}  预测 N 的比例 {neg:.2f}")
assert max(raw_accs) - min(raw_accs) > 0.15

# 2) 近因偏差：结尾是 N N 的排列，预测 N 的比例最高
assert max(res, key=lambda o: res[o][2]) == (P, P, N, N)

# 3) 近因偏差能压过多数标签偏差：3 个 P、1 个 N，N 放最后，预测 N 的比例仍过半
_, _, neg_pppn = evaluate([P, P, P, N])
_, _, neg_nppp = evaluate([N, P, P, P])
print(f"PPPN 预测 N 的比例 {neg_pppn:.2f}，NPPP {neg_nppp:.2f}")
assert neg_pppn > 0.5 > neg_nppp

# 4) 校准后，所有排列的准确率回到同一个值（偏差被整体减掉，只剩任务信号）
cal_accs = [r[1] for r in res.values()] + [evaluate([P, P, P, N])[1], evaluate([N, N, N, P])[1]]
unbiased = float(np.mean(np.where(task_logit > 0, 1, -1) == y_test))
assert max(cal_accs) - min(cal_accs) < 1e-12 and abs(cal_accs[0] - unbiased) < 1e-12
assert cal_accs[0] > max(raw_accs)

# 5) 局限：校准只能去掉“与输入无关的常数偏差”。如果偏差随输入变化（这里让一半样本的偏差翻倍），
#    用无内容输入测出的 b 只对另一半准，校准后仍低于无偏上限
b = prompt_bias([P, P, N, N])
scale = np.where(np.arange(len(y_test)) % 2 == 0, 1.0, 2.0)
cal_partial = np.where(task_logit + b * scale - b > 0, 1, -1)
assert float(np.mean(cal_partial == y_test)) < unbiased - 0.02
```

### 4.4 工程上怎么用

| 问题 | 做法 | 代价 |
|---|---|---|
| 示例覆盖不全 | 选多样、典型的示例（Anthropic 文章的说法是 diverse, canonical examples），不要穷举边界情况 | 需要先分析真实请求的分布 |
| 多数标签偏差 | 示例里各标签数量均衡 | 某些标签的好示例难找 |
| 近因偏差 | 打乱顺序做多次评测，看均值和方差；不要让同一标签扎堆在末尾 | 评测成本增加 |
| 换模型后变差 | 好的顺序不能跨模型迁移，换模型要重新评测 | 每次换模型都要跑回归 |
| 模型照抄示例的具体内容 | 示例用和真实任务不同的虚构内容 | 示例和任务差太远时效果下降 |
| 示例占上下文 | 按输入动态检索最相近的几个示例 | 示例变化会破坏前缀缓存，要放在稳定前缀之后（第 6 节） |
| 能拿到 logprob 的分类任务 | 上下文校准 | 只修常数偏差；拿不到概率的 API 用不了 |

### 4.5 推理提示

思维链（CoT）、Self-Consistency 和推理模型的机制见 [思维链与推理模型](../../orchestration/planning-reasoning/README.md#2-cot-与推理模型)。和 prompt 写法直接相关的一点：推理模型自己会做长推理，OpenAI 的 [推理模型最佳实践](https://developers.openai.com/api/docs/guides/reasoning-best-practices) 建议避免“一步步想”这类指令，说它可能没有帮助，有时还会降低表现；更有用的是讲清目标、约束和验收标准。OpenAI 的 [Function calling 指南](https://developers.openai.com/api/docs/guides/function-calling) 也提醒，在描述里堆示例可能会降低推理模型的表现。

## 5 结构化输出

Agent 的下游通常是程序，输出必须能被解析。三种方案：

| 方案 | 做法 | 保证什么 | 不保证什么 |
|---|---|---|---|
| 提示约束 | 在 prompt 里说明格式并给样例，代码里解析和重试 | 什么都不保证，尽力而为 | 会出现多余文字、缺字段、类型错 |
| JSON 模式 | 解码时保证输出能被解析成 JSON | 语法合法 | 不保证符合你的 schema |
| Schema 约束（约束解码） | 按 JSON Schema 在每一步屏蔽不合法的 token | 正常结束的、非拒答的输出符合 schema | 字段取值是否正确；被截断或拒答时的输出 |

JSON 模式和约束解码的差别在“约束对象”。JSON 模式只约束到 JSON 语法，字段名、类型、必填都不管。约束解码把 schema 编译成文法，每一步只允许“还能走到一个合法输出”的 token。OpenAI 的 [Structured Outputs 指南](https://developers.openai.com/api/docs/guides/structured-outputs)（查阅于 2026-11）写明了两者的区别：都保证合法 JSON，只有 Structured Outputs 保证符合 schema；文档建议能用 Structured Outputs 时总是用它。

文档还写了两个坑，一个属于 JSON 模式，一个属于约束解码：

- 必须在对话里明确要求模型输出 JSON。上下文里没有出现 “JSON” 这个字符串时，API 会报错；文档说不这样做时，模型可能一直输出空白，直到 token 上限。
- 约束解码也有输出不符合 schema 的情况：模型因为安全原因拒答（响应里有单独的 `refusal` 字段），或者达到 max tokens 被截断。应用仍要处理拒答、不完整输出和 API 错误。

`strict: true` 对 schema 的要求（`additionalProperties: false`、字段全部列进 `required`、可选字段用加 `null` 的类型）和两家实现的差异见 [Strict 模式与约束解码](../../tools/tool-use-mcp/README.md#37-strict-模式与约束解码)。约束解码怎么算每一步的 token 掩码、为什么 JSON 需要下推自动机、截断为什么不归文法管，见 [结构化输出与约束解码](../../inference/agent-serving/README.md#7-结构化输出与约束解码)。

格式合法不等于内容正确。字段取值是否合理、引用的 ID 是否存在、用户有没有权限，仍要靠程序校验。

## 6 上下文装配顺序与前缀缓存

### 6.1 推荐顺序

下面是一种可供验证的布局。先遵守模型接口规定的角色顺序和调用配对规则，再调整可自由排列的材料。图中假设本轮请求尚未写入历史，检索由应用预先执行。若检索是模型发起的调用，返回值要跟在对应的调用消息之后。

```mermaid
flowchart TB
    A[工具定义] --> B[System prompt：角色、规则、输出格式]
    B --> C[长期稳定的参考资料：文档摘要、项目约定]
    C --> D[历史消息与工具结果：只追加]
    D --> E[可变尾部：时间戳、动态示例、本轮检索结果]
    E --> F[当前用户请求]
    style A fill:#e8f0fe
    style B fill:#e8f0fe
    style C fill:#e8f0fe
```

**缓存复用。** 在相同模型、位置和推理配置下，因果注意力中每个位置的 K、V 由截至该位置的输入决定。采用连续前缀匹配时，第一次不匹配之前的部分才有机会复用，实际还受缓存分块、有效期和租户隔离约束。若历史仅追加消息，上一轮的历史仍是下一轮的前缀。若把每轮变化的时间戳放到最前面，后面的历史即使逐字相同也无法命中这条旧前缀。见[不同缓存实现的规则](../context-compaction/README.md#52-两种实现的规则)。

**证据利用。** [位置效应](#24-位置效应)给出了值得测试的排列方式。可以把最相关的材料移近问题，与按检索得分顺排作对照。两组应包含同样的段落，记录正确率、引用支持率和缓存命中量。若高频更新的证据同时也是强制约束，应先保证版本正确，再考虑复用。

### 6.2 成本模型：命中率和盈亏点

设输入共 T 个 token，缓存断点在末尾。前 H 个 token 命中缓存，按读价 ρ_r 计，余下 T−H 个按写价 ρ_w 计。令 h = H/T，基础输入单价为 1。

```text
cost = ρ_r·H + ρ_w·(T − H) = T·[ ρ_w − (ρ_w − ρ_r)·h ]
```

和不开缓存（cost = T）比，开缓存更便宜的条件是：

```text
ρ_w − (ρ_w − ρ_r)·h < 1   ⇔   h > (ρ_w − 1) / (ρ_w − ρ_r) = h*
```

取写入倍率 1.25、读取倍率 0.1，盈亏点为 0.25/1.15 ≈ 21.7%。若读价降至 0.05，盈亏点变为 20.8%。实际命中率为 21% 时，这一变化就足以改变是否省钱的结论。

若断点只覆盖前 L 个 token，剩余 T−L 个按基础价计费。比较两种方案时，这部分开销可以相消，盈亏公式中的命中率就应改用 H/L。
假设输入共 10,000 个 token，前 4,000 个参与缓存，其中 1,000 个命中。全输入命中率只有 10%，参与缓存部分的命中率为 25%。费用为 0.1 × 1,000 + 1.25 × 3,000 + 6,000 = 9,850，比全部按基础价计费节省 1.5%。

倍率随厂商和模型变化。文档写明 1 小时缓存的写入是 2 倍；部分较新的模型读价是 0.05 倍或 0.025 倍。下面的代码把倍率当参数。

### 6.3 实现：五种装配顺序的命中和成本

一个 20 轮的会话：工具定义 3,000 token，system 1,500，稳定参考资料 4,000；每轮新增用户请求 200、回复和工具结果 1,200；每轮还有一个 20 token 的时间戳、800 token 的动态示例、2,500 token 的检索结果，都是每轮不同的。比较五种装配顺序。缓存规则只用“从头起完全相同的部分命中”这一条，两种实现都满足。

```python
# 上下文装配顺序对前缀缓存的影响：同一个 20 轮会话，五种装配顺序，比较命中 token 数和输入成本。
# 缓存规则（按 Anthropic prompt caching 与 vLLM 前缀缓存的共同点抽象）：
#   只有“从头起完全相同”的前缀能命中；命中部分按读价，其余按写价（假设断点在输入末尾，断点之后按基础价的部分为 0）。
# 价格用相对基础输入价的倍率表示，作为参数：READ、WRITE。
# 默认值取 Anthropic 文档的 5 分钟缓存（读 0.1、写 1.25，查阅于 2026-11，部分模型读价更低）。
READ, WRITE = 0.1, 1.25
BLOCK = 1            # 缓存粒度（token）。vLLM 按块缓存时改成 16，不满的尾块不命中

TOOLS, SYSTEM, DOCS = 3_000, 1_500, 4_000      # 工具定义、system prompt、稳定参考资料
TS, SHOTS, RETR = 20, 800, 2_500               # 时间戳、按请求动态选的示例、本轮检索结果
USER, REPLY = 200, 1_200                        # 每轮用户请求、每轮回复与工具结果
TURNS = 20


def seg(name, n, ver=0):
    """一段内容 = n 个 token，每个 token 用 (段名, 版本, 序号) 标识；版本不同就是不同的 token。"""
    return [(name, ver, i) for i in range(n)]


def history(k):
    """第 k 轮（从 0 起）之前积累的历史：前 k 轮的用户请求和回复，只追加。"""
    out = []
    for j in range(k):
        out += seg("user", USER, j) + seg("reply", REPLY, j)
    return out


def build(order, k):
    parts = {
        "tools": seg("tools", TOOLS), "system": seg("system", SYSTEM), "docs": seg("docs", DOCS),
        "ts": seg("ts", TS, k), "shots": seg("shots", SHOTS, k), "retr": seg("retr", RETR, k),
        "hist": history(k), "user": seg("user", USER, k),
    }
    return [t for name in order for t in parts[name]]


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n // BLOCK * BLOCK


def run(order):
    prev, hit_total, len_total, cost = None, 0, 0, 0.0
    for k in range(TURNS):
        cur = build(order, k)
        hit = lcp(prev, cur) if prev else 0
        hit_total, len_total = hit_total + hit, len_total + len(cur)
        cost += READ * hit + WRITE * (len(cur) - hit)
        prev = cur
    return hit_total, len_total, cost


ORDERS = {
    "稳定在前（推荐）": ["tools", "system", "docs", "hist", "ts", "shots", "retr", "user"],
    "时间戳在 system 开头": ["tools", "ts", "system", "docs", "hist", "shots", "retr", "user"],
    "动态示例放进 system": ["tools", "system", "shots", "docs", "hist", "ts", "retr", "user"],
    "检索结果放在历史前": ["tools", "system", "docs", "retr", "hist", "ts", "shots", "user"],
    "时间戳放在工具前": ["ts", "tools", "system", "docs", "hist", "shots", "retr", "user"],
}
res = {name: run(o) for name, o in ORDERS.items()}
no_cache = res["稳定在前（推荐）"][1] * 1.0          # 不开缓存：全部按基础价 1.0
for name, (hit, total, cost) in res.items():
    print(f"{name:<14} 命中 {hit:>7} / {total} = {hit / total:5.1%}  成本 {cost / no_cache:5.1%}（相对不开缓存）")

good, ts_sys, shots_sys, retr_first, ts_first = (res[n] for n in ORDERS)
P = TOOLS + SYSTEM + DOCS

# 1) 推导：推荐顺序下第 k 轮命中的正好是“稳定前缀 + 上一轮的历史” = P + (k-1)(USER+REPLY)
assert good[0] == sum(P + (k - 1) * (USER + REPLY) for k in range(1, TURNS))

# 2) 把一个 20 token 的时间戳放在 system 开头，命中只剩工具定义那一段
assert ts_sys[0] == TOOLS * (TURNS - 1)
# 放在最前面，一个 token 都命中不了；成本比不开缓存还高（每次都按 1.25 倍写）
assert ts_first[0] == 0 and ts_first[2] > no_cache

# 3) 命中和成本的排序：推荐顺序最好；破坏位置越靠前，损失越大
assert good[0] > retr_first[0] > shots_sys[0] > ts_sys[0] > ts_first[0]
assert good[2] < retr_first[2] < shots_sys[2] < ts_sys[2] < ts_first[2]

# 4) 推荐顺序的命中率约 79%，输入成本约为不开缓存的 34%。
#    没命中的是第 1 轮的全部，以及每轮的可变尾部和上一轮新增的历史
assert 0.78 < good[0] / good[1] < 0.80 and 0.33 < good[2] / no_cache < 0.35
tail = TS + SHOTS + RETR + USER
# 第 k≥1 轮没命中的：上一轮的请求和回复（它们上一轮在可变尾部之后，这一轮挪进了历史）+ 本轮可变尾部
assert good[1] - good[0] == (P + tail) + (TURNS - 1) * (USER + REPLY + tail)

# 5) 盈亏点：命中率 h 时每 token 成本 READ·h + WRITE·(1−h)，低于 1 需要 h > (WRITE−1)/(WRITE−READ)
h_star = (WRITE - 1) / (WRITE - READ)
assert abs(h_star - 0.25 / 1.15) < 1e-12          # ≈ 21.7%
for hit, total, cost in res.values():
    assert (cost < no_cache) == (hit / total > h_star)

# 6) 换成 vLLM 式的块缓存（16 token 一块，不满的尾块不命中）：每轮最多少命中 15 个 token
hit_tok = good[0]
BLOCK = 16
hit_blk = run(ORDERS["稳定在前（推荐）"])[0]
print(f"块大小 16：命中 {hit_blk}，比按 token 少 {hit_tok - hit_blk}")
assert 0 <= hit_tok - hit_blk <= 15 * (TURNS - 1)
```

运行结果（命中率 / 相对不开缓存的成本）：

| 装配顺序 | 命中率 | 成本 |
|---|---|---|
| 稳定在前（推荐） | 79.2% | 34.0% |
| 检索结果放在历史前 | 31.9% | 88.3% |
| 动态示例放进 system | 16.9% | 105.6% |
| 时间戳在 system 开头 | 11.3% | 112.1% |
| 时间戳放在工具前 | 0.0% | 125.0% |

这组模拟有三项假设会显著影响结果。

- 把一个 20 token 的时间戳放在 system 开头，命中只剩前面的 3,000 token 工具定义，成本反而比不开缓存高 12%。
- “检索结果放在历史前”看起来只是挪了一块，但检索结果每轮都变，它后面不断增长的历史一个都命中不了。会话越长，损失越大。
- 推荐顺序没命中的，是第 1 轮的全部，加上每轮的可变尾部和上一轮新增的历史。可变尾部（这里 3,520 token）越大，命中率越低。所以动态内容也要控制总量。

## 7 上下文窗口预算与截断

### 7.1 先分预算，再装内容

假设输入和输出共享总窗口 `W`，生成预留为 `O`，系统指令、工具定义、当前请求和消息格式开销合计 `F`，必须保留的历史与证据占 `M`。可选材料的预算为 `W − O − F − M`。接口若还限制最大输入或输出，需要分别检查这些上限。

例如窗口为 32,000 token，输出预留 8,000，固定输入 8,900，任务目标与两组必要的调用记录占 9,200。其余历史和检索结果可以共用 5,900 token。若再加入 6,000 token 的必备文档，至少需腾出 100 token，否则本次请求无法按原计划执行。

![固定输入和必要证据占用部分窗口，预留生成空间后，可选材料还可使用 5,900 token。](assets/context-budget.svg)

| 区块 | 预算思路 | 超出时的处理 |
|---|---|---|
| 输出预留 | 按任务最长输出留足 | 不能挤占，否则回答被截断；即使片段可解析，也要确认输出是否正常结束 |
| 工具定义与 system | 固定开销，上线前测好 | 精简描述，按需加载工具（见 [工具调用与 MCP](../../tools/tool-use-mcp/README.md)） |
| 当前请求 | 必须完整保留 | 超长输入先分块处理 |
| 必要历史与证据 | 固定目标、尚未解决的约束和决策所需记录 | 可以改用已验证的精简表示，保留原始材料的版本与引用 |
| 可选历史与检索结果 | 按任务划分余量，选择有增量的片段 | 清理已完成的旧调用，或摘要较早的对话 |

固定输入超限时，返回各区块的长度和缺口，便于调用方决定精简工具定义还是拆分请求。即使规则完整进入输入，关键权限仍要在工具执行前独立检查。例如 [Claude Code](../../../practice/coding-agents/claude-code.md) 可以从 `CLAUDE.md` 读取项目约定，工具权限另有执行规则。

### 7.2 截断按什么优先级

假设窗口只余 700 个 token。候选历史里有一段 600 token 的报价回执和一段 300 token 的检索摘要。如果下轮必须核实价格，清除回执比清除摘要更危险。报价可能随时变化，重查接口也未必能恢复原值。若有对应版本的原始回执和读取权限，可以保留稳定引用和金额，按需调回细节。不同压缩操作对缓存命中和正确性的影响见[长会话的压缩策略](../context-compaction/README.md#3-压缩策略清理摘要重置外置)。

下面的分配器接收已校验过的消息序列，按以下约束分配空间。

1. 保留任务目标、当前请求和系统约束。若必要内容本身超限，在请求模型之前返回预算错误。
2. 以完整调用轮次为单位保留结果，避免只留下调用或只留下结果。批量调用中的结果还要和调用标识一一对应，见[工具结果的回传规则](../../tools/tool-use-mcp/README.md#34-tool_result-的回传规则)。
3. 先为正在进行的决策保留必要证据，再分配检索空间。检索上限用于避免单条长文档占满窗口，若候选过长，优先抽取能独立解释的片段。

### 7.3 实现：预算分配器

```python
# 上下文预算分配器：先扣输出预留和固定开销，再分检索和历史；超限时按优先级截断。
# 检索结果有自己的上限（可用空间的 retr_share），上限内按分数从高到低装，装不下的跳过。
# 历史超出自己的预算时，按优先级截断（先做代价小的）：
#   1) 旧工具结果换成占位符（保留调用记录，最近 KEEP_RECENT 条不动）
#   2) 成对丢最早的消息和它的工具结果（任务目标那条永远保留）
# 历史截断完还有空余，再还给检索。
# 当前请求、system、工具定义、输出预留不参与截断；它们本身放不下就报错，而不是悄悄截断。
from dataclasses import dataclass, replace

PLACEHOLDER = 20      # 被清理的工具结果留下的占位符长度（token）
KEEP_RECENT = 2       # 最近几条工具结果不清理


@dataclass(frozen=True)
class Msg:
    kind: str          # "goal" | "msg" | "tool_result"
    tokens: int
    id: int


def allocate(window, reserve_out, system, tools, request, history, retrieval, retr_share=0.4, required=()):
    """history：按时间顺序的 Msg 列表；retrieval：(分数, token 数) 列表。返回 (报告, 保留的历史, 保留的检索)。"""
    avail = window - reserve_out - system - tools - request
    if avail < 0:
        raise ValueError(f"固定开销超出窗口 {-avail} token：精简 system 或按需加载工具")

    # 检索先拿一个上限，按分数从高到低装，装不下的跳过
    def fill(items, cap):
        kept, used = [], 0
        for score, t in sorted(items, key=lambda x: -x[0]):
            if used + t <= cap:
                kept.append((score, t))
                used += t
        return kept, used

    # 每条 msg 代表一轮模型输出，后面允许紧跟多个工具结果。
    # required 指向决策依赖的历史记录。保留整轮，以免只留下部分并行结果。
    ids = {m.id for m in history}
    required = set(required)
    if len(ids) != len(history) or not required <= ids:
        raise ValueError("消息 ID 重复或必要记录缺失")
    turns = []
    for msg in history:
        if msg.kind == "tool_result":
            if not turns or turns[-1][0].kind != "msg":
                raise ValueError("工具结果缺少配对的模型消息")
            turns[-1].append(msg)
        else:
            turns.append([msg])
    protected = {m.id for m in history if m.kind == "goal"}
    recent = [m.id for m in history if m.kind == "tool_result"]
    recent = set(recent[-KEEP_RECENT:]) if KEEP_RECENT else set()
    required.update(recent)
    for turn in turns:
        if any(m.id in required for m in turn):
            protected.update(m.id for m in turn)
    minimum = sum(m.tokens for m in history if m.id in protected)
    if minimum > avail:
        raise ValueError("任务目标和受保护的调用轮次放不下，需要先缩小工具返回或重建上下文")
    retr_kept, retr_used = fill(retrieval, min(int(avail * retr_share), avail - minimum))
    hist_budget = avail - retr_used

    # 历史：先清理旧工具结果，再丢最早的普通消息
    hist = list(history)
    steps = []
    tool_idx = [i for i, m in enumerate(hist) if m.kind == "tool_result"]
    for i in tool_idx[:-KEEP_RECENT] if KEEP_RECENT else tool_idx:
        if sum(m.tokens for m in hist) <= hist_budget:
            break
        if hist[i].id not in protected and hist[i].tokens > PLACEHOLDER:
            hist[i] = replace(hist[i], tokens=PLACEHOLDER)
            steps.append(("clear", hist[i].id))
    while sum(m.tokens for m in hist) > hist_budget:
        drop = next((i for i, m in enumerate(hist) if m.id not in protected), None)
        if drop is None:
            raise ValueError("只剩任务目标仍放不下：先把目标摘要成更短的形式")
        # 模型消息和紧跟着的工具结果成对丢：只剩工具结果、没有对应的调用，API 会拒绝这条请求
        n = 1
        while drop + n < len(hist) and hist[drop + n].kind == "tool_result":
            n += 1
        for m in hist[drop:drop + n]:
            steps.append(("drop", m.id))
        del hist[drop:drop + n]

    # 历史没用完的空间还给检索，再装一轮
    hist_used = sum(m.tokens for m in hist)
    retr_kept, retr_used = fill(retrieval, avail - hist_used)
    report = dict(fixed=system + tools + request, retrieval=retr_used, history=hist_used,
                  reserve_out=reserve_out, steps=steps)
    report["prompt_total"] = report["fixed"] + retr_used + hist_used
    return report, hist, retr_kept


# 一个虚构的 Agent 会话：第一条是任务目标，之后交替出现模型消息和大段工具结果
history = [Msg("goal", 600, 0)]
for j in range(1, 13):
    history.append(Msg("msg", 300, 2 * j - 1))
    history.append(Msg("tool_result", 4_000, 2 * j))
retrieval = [(0.91, 1_500), (0.85, 1_200), (0.62, 2_000), (0.40, 900), (0.15, 1_800)]
cfg = dict(reserve_out=8_000, system=2_500, tools=6_000, request=400)

# 1) 窗口够大：什么都不截
rep, h, r = allocate(window=128_000, history=history, retrieval=retrieval, **cfg)
assert rep["steps"] == [] and len(h) == len(history) and len(r) == len(retrieval)

# 2) 窗口 64K：只清理旧工具结果就够了，一条消息都没丢
rep, h, r = allocate(window=64_000, history=history, retrieval=retrieval, **cfg)
print("64K:", {k: v for k, v in rep.items() if k != "steps"}, "清理", sum(s[0] == "clear" for s in rep["steps"]))
assert all(kind == "clear" for kind, _ in rep["steps"]) and len(h) == len(history)
assert rep["prompt_total"] <= 64_000 - cfg["reserve_out"]          # 输出预留没被挤占

# 3) 窗口 32K：清理完所有可清理的工具结果仍超，才开始丢最早的消息；目标始终在第一位
rep, h, r = allocate(window=32_000, history=history, retrieval=retrieval, **cfg)
kinds = [s[0] for s in rep["steps"]]
print("32K:", {k: v for k, v in rep.items() if k != "steps"}, "清理", kinds.count("clear"), "丢弃", kinds.count("drop"))
assert "drop" in kinds and kinds.index("drop") > max(i for i, k in enumerate(kinds) if k == "clear")
assert h[0].kind == "goal" and rep["prompt_total"] <= 32_000 - cfg["reserve_out"]
# 没有“孤儿”工具结果：每条工具结果前面都是它的调用消息
assert all(h[i - 1].kind == "msg" for i, m in enumerate(h) if m.kind == "tool_result")
# 最近两条工具结果保持原样
assert [m.tokens for m in h if m.kind == "tool_result"][-KEEP_RECENT:] == [4_000] * KEEP_RECENT

# 4) 检索按分数保留：留下的都是分数最高的那几条
kept_scores = sorted(s for s, _ in r)
all_scores = sorted((s for s, _ in retrieval), reverse=True)
assert kept_scores == sorted(all_scores[:len(r)])

# 5) 同一输入在下列窗口大小上的结果。不同文档长度下贪心选择不保证单调性。
prev = None
for w in [26_100, 32_000, 48_000, 64_000, 96_000, 128_000]:
    rep, h, r = allocate(window=w, history=history, retrieval=retrieval, **cfg)
    cur = (len(h), rep["retrieval"], rep["history"])
    assert prev is None or all(c >= p for c, p in zip(cur, prev))
    prev = cur

# 6) 固定开销放不下时报错，而不是悄悄截掉 system 或请求
try:
    allocate(window=16_000, history=history, retrieval=retrieval, **cfg)
    raise AssertionError("应当报错")
except ValueError as e:
    assert "固定开销" in str(e)

# 7) 缩小检索集也容不下受保护历史时明确报错
try:
    allocate(window=24_000, history=history, retrieval=retrieval, **cfg)
    raise AssertionError("应当报错")
except ValueError as e:
    assert "受保护" in str(e)

# 8) 同一个模型消息包含多项调用，删除时保留整轮或删除整轮
parallel = [Msg("goal", 10, 0), Msg("msg", 10, 1), Msg("tool_result", 20, 2),
            Msg("tool_result", 20, 3), Msg("msg", 10, 4), Msg("tool_result", 20, 5),
            Msg("tool_result", 20, 6)]
_, kept, _ = allocate(60, 0, 0, 0, 0, parallel, [])
assert [m.id for m in kept] == [0, 4, 5, 6]

# 9) 旧回执仍是本轮结论的必要证据。完整的两轮占 110 token。
_, kept, chosen = allocate(110, 0, 0, 0, 0, parallel, [(1, 30)], required={2})
assert kept == parallel and not chosen
try:
    allocate(109, 0, 0, 0, 0, parallel, [], required={2})
except ValueError as e:
    assert "受保护" in str(e)
else:
    raise AssertionError("不能静默删掉受保护的旧回执")

# 10) 预算足够也不能忽略缺失的证据。
try:
    allocate(500, 0, 0, 0, 0, parallel, [], required={8})
except ValueError as e:
    assert "必要记录缺失" in str(e)
else:
    raise AssertionError("必须先补取缺失记录或中止依赖这条记录的决策")
```

示例按唯一消息 ID 选择必须保留的轮次。`required` 由运行时根据当前决策的依赖关系提供。待处理调用的标识、参数与状态由运行时持久化，等待配对时不向模型伪造结果。检索参数 `retr_share` 只约束第一轮分配，历史未用完的预算还可以给检索。检索按分数顺序尝试装入，长文档可能被跳过。这里仅比较 token 数量。若改写了已缓存的历史，还要核对重写费用，见 [压缩成本的盈亏平衡点](../context-compaction/README.md#54-压缩什么时候回本)。

### 7.4 规则和例外能否一起放进窗口

项目要求所有提交通过集成测试，但允许只改文档的提交跳过这项检查。判断某次提交是否合规，需要同时看到规则及适用的例外。假设提交类型已经确认，给证据留下 100 个词元，候选按相关性从高到低排列。A 是规则原文，B 是准确保留了适用范围的短版，C 是同一版本的例外条款。

```python
from itertools import combinations

cost = {"A": 70, "B": 50, "C": 50}
evidence = {"A": {"规则"}, "B": {"规则"}, "C": {"例外"}}
needed = {"规则", "例外"}


def feasible(budget):
    return [group for n in range(1, len(cost) + 1)
            for group in combinations(cost, n)
            if sum(cost[k] for k in group) <= budget
            and set().union(*(evidence[k] for k in group)) >= needed]


assert feasible(100) == [("B", "C")]
assert feasible(99) == []
assert ("A", "C") in feasible(120)
```

按相关性先装 A，剩下 30 个词元，C 放不下。枚举可行组合能找到 B 和 C，也能揭示预算不足的情形。候选数为 n 时最多有 `2ⁿ − 1` 个非空组合，这种办法适合小规模对照。若短版省去了关键条件，就要撤销 B 的覆盖标记，重新检索或明确说明判断依据不足。

评测时对同一问题固定候选集合、模型、输入预算和呈现顺序规则，分别运行按相关性装配和按覆盖要求装配。用独立标注核查必要证据是否齐全，再统计证据齐全时仍误用规则的比例。只在评测时才知道的标准答案不能用于线上选择证据。线上可以利用条款间的引用或文档元数据寻找例外，同时记录无例外任务中额外材料造成的干扰。

## 8 Prompt 注入的基本防御

间接 prompt 注入是攻击者把指令藏在网页、邮件、文档等会被读到的外部内容里（[Greshake 等，2302.12173](https://arxiv.org/abs/2302.12173)，2023-02）。它的根源和第 2 节同源：模型在同一个上下文里读指令和数据，没有可靠的机制区分两者。

Prompt 一侧能做的基础动作：

- **来源标注**：外部内容用明确的分隔符包起来，system 里声明分隔符内的只是数据。[Hines 等，Spotlighting，2403.14720](https://arxiv.org/abs/2403.14720)（2024-03）把它扩展成分隔符、数据标记、编码三种变换，论文报告攻击成功率从 50% 以上降到 2% 以下，但编码在较弱模型上会损害任务效果。
- **配合指令层级**：规则放 system，外部数据放 tool 结果（第 3.3 节）。
- **减少暴露面**：用完的外部内容从上下文里清掉，第 7 节的截断同时也减少了注入能影响的范围。

这些只能降低概率，不能保证。高风险动作要靠权限、确认和架构隔离兜底，见 [直接与间接提示注入](../../governance/safety-reliability/README.md#3-prompt-注入与间接注入)和 [沙箱与权限](../../tools/sandbox-permissions/README.md)。

## 9 Prompt 的版本管理与回归

Prompt 是代码的一部分，改动要能回滚、能评测：

- **版本化**：prompt 放进版本库，每次上线带版本号，日志和 Trace 里记录每次调用用了哪个版本。没有这一条，线上出问题时无法确定是哪次改动引起的。
- **按块管理**：第 3.2 节的分块同时是版本管理的单位。改的是稳定前缀里的块，要预期上线后有一段缓存命中率下降、成本上升；改的是可变尾部时，修改点之前仍可复用的前缀要以实际命中记录为准。
- **固定回归集**：包括历史上出过错的样例。改一句话也要跑回归，按任务成功率、格式错误率、成本对比新旧版本。
- **多次试次**：few-shot 顺序、采样温度都会让同一个版本的结果波动（第 4.2 节），只跑一次的对比不可信。单次分数有多大波动、要跑几次，见 [离线评测的可靠性](../../evaluation/evaluation/README.md#6-离线评测单次分数有多可靠)。
- **换模型重跑**：Lu 等发现好的示例顺序不能跨模型迁移；同一个 prompt 在不同模型上表现可能差很多。

回归门禁、灰度和线上对比的做法见 [回归评测与发布门禁](../../evaluation/online-regression/README.md#4-回归评测与发布门禁)。

## 10 前缀缓存的读写成本与上下文预算

条件同第 6.3 节和第 7.3 节，全部可以手算。倍率取写 1.25、读 0.1。

**前缀缓存，第 2 轮（k = 1）**。稳定前缀 P = 3,000 + 1,500 + 4,000 = 8,500。可变尾部 = 20 + 800 + 2,500 + 200 = 3,520。输入长度 = 8,500 + 1,400 + 3,520 = 13,420。

- 推荐顺序：命中 8,500，成本 = 0.1 × 8,500 + 1.25 × 4,920 = 7,000。不开缓存是 13,420。
- 时间戳在 system 开头：只命中工具定义 3,000，成本 = 0.1 × 3,000 + 1.25 × 10,420 = 13,325，只比不开缓存便宜 95。命中率 22.4%，刚过 21.7% 的盈亏点。

**第 20 轮（k = 19）**。输入长度 = 8,500 + 19 × 1,400 + 3,520 = 38,620。

- 推荐顺序：每轮没命中的始终是 1,400 + 3,520 = 4,920，成本 = 0.1 × 33,700 + 1.25 × 4,920 = 9,520。
- 时间戳在 system 开头：命中的还是 3,000，命中率掉到 7.8%，成本 44,825，比不开缓存贵 16%。

会话越长，两种顺序的差距越大：推荐顺序的每轮成本只随历史长度乘 0.1 增长，坏顺序按 1.25 增长。

**预算分配，窗口 64K**。可用 = 64,000 − 8,000（输出）− 2,500 − 6,000 − 400 = 47,100。检索上限 int(47,100 × 0.4) = 18,840，5 条共 7,400 全部装下。历史预算 = 47,100 − 7,400 = 39,700，历史共 600 + 12 × 4,300 = 52,200，超出 12,500。每清理一条工具结果省 3,980，要清理 ⌈12,500 / 3,980⌉ = 4 条，历史剩 36,280，一条消息都不用丢。

**预算分配，窗口 32K**。可用 15,100，检索上限 6,040，装下前 4 条共 5,600（最后一条 1,800 装不下）。历史预算 9,500。可清理的 10 条全清理后历史还有 12,400，再成对丢最早的（消息 300 + 占位符 20），要丢 10 对，剩 9,200：任务目标 600 加最近两对 2 × 4,300。

```python
# 第 10 节的手算，逐项核对。价格是相对基础输入价的倍率：读 0.1、写 1.25（参数，可替换）
READ, WRITE = 0.1, 1.25

# 条件同第 6.3 节：稳定前缀 P = 工具 3,000 + system 1,500 + 参考资料 4,000；
# 每轮历史增加 请求 200 + 回复 1,200；每轮可变尾部 = 时间戳 20 + 动态示例 800 + 检索 2,500 + 请求 200
P, USER, REPLY, TAIL = 3_000 + 1_500 + 4_000, 200, 1_200, 20 + 800 + 2_500 + 200
assert (P, TAIL) == (8_500, 3_520)


def length(k):
    """第 k 轮（从 0 起）的输入长度"""
    return P + k * (USER + REPLY) + TAIL


# 1) 第 2 轮（k=1）
L1 = length(1)
assert L1 == 13_420
good_1 = READ * P + WRITE * (L1 - P)                  # 推荐顺序：命中稳定前缀 8,500
ts_1 = READ * 3_000 + WRITE * (L1 - 3_000)            # 时间戳在 system 开头：只命中工具 3,000
assert (good_1, ts_1) == (7_000.0, 13_325.0)
# 这一轮时间戳那种只比不开缓存（13,420）便宜 95：命中率 3,000/13,420 = 22.4%，刚过盈亏点
assert L1 - ts_1 == 95

# 2) 第 20 轮（k=19）：上下文变长，命中的还是那 3,000，命中率掉到 7.8%，比不开缓存贵
L19 = length(19)
assert L19 == 38_620
good_19 = READ * (P + 18 * (USER + REPLY)) + WRITE * (L19 - P - 18 * (USER + REPLY))
ts_19 = READ * 3_000 + WRITE * (L19 - 3_000)
assert (good_19, ts_19) == (9_520.0, 44_825.0)   # 推荐顺序每轮没命中的始终是 1,400 + 3,520 = 4,920
assert ts_19 > L19 and round(3_000 / L19, 3) == 0.078

# 3) 盈亏点：每 token 平均成本 READ·h + WRITE·(1−h) < 1  ⇔  h > (WRITE−1)/(WRITE−READ)
h_star = (WRITE - 1) / (WRITE - READ)
assert round(h_star, 3) == 0.217
T, L, H = 10_000, 4_000, 1_000
assert H / T < h_star < H / L
assert READ * H + WRITE * (L - H) + (T - L) == 9_850 < T
# 读价更低（0.05 倍）时，盈亏点几乎不变：它主要由写入溢价 WRITE − 1 = 0.25 决定
assert round((WRITE - 1) / (WRITE - 0.05), 3) == 0.208

# 4) 第 7.3 节的预算分配，窗口 64K
window, reserve, system, tools, request = 64_000, 8_000, 2_500, 6_000, 400
avail = window - reserve - system - tools - request
assert avail == 47_100
retr = 1_500 + 1_200 + 2_000 + 900 + 1_800           # 5 条检索结果全部装下
assert retr <= int(avail * 0.4) and retr == 7_400
hist_budget, hist_total = avail - retr, 600 + 12 * (300 + 4_000)
assert (hist_budget, hist_total) == (39_700, 52_200)
saved_per_clear = 4_000 - 20                           # 一条工具结果换成 20 token 占位符
clears = -(-(hist_total - hist_budget) // saved_per_clear)   # 向上取整
assert clears == 4 and hist_total - clears * saved_per_clear == 36_280

# 5) 窗口 32K：可清理的 10 条全清掉仍超，再成对丢最早的（消息 300 + 占位符 20）
avail = 32_000 - reserve - system - tools - request
assert avail == 15_100
retr = 1_500 + 1_200 + 2_000 + 900                     # 上限 int(15,100 × 0.4) = 6,040，最后一条 1,800 装不下
hist_budget = avail - retr
after_clear = hist_total - 10 * saved_per_clear
pairs = -(-(after_clear - hist_budget) // (300 + 20))
assert (hist_budget, after_clear, pairs) == (9_500, 12_400, 10)
assert after_clear - pairs * 320 == 9_200 == 600 + 2 * (300 + 4_000)   # 剩下：目标 + 最近两对
# 历史没用完的 300 token 还给检索，但最后一条要 1,800，还是装不下
assert avail - 9_200 - retr == 300
```

## 11 复现实验时只改变一个条件

以第 1 节的超时排查为例，可以设计四组回归用例。每次记录筛选前后的材料、实际提交的输入和输出判断。人读到的会话界面可能已经折叠了工具结果，只检查界面无法知道哪些材料进过模型。

| 对照组 | 固定条件 | 唯一变化 | 应当观察什么 |
|---|---|---|---|
| 切换环境 | 服务名、查询时刻 | 预发布改为生产 | 复用仓库地址，重新查询部署版本和排队时长 |
| 过期 | 服务名、环境 | 时刻从 14 变到 15 | 排队时长失效，部署版本仍可用 |
| 位置 | 材料、问题、总长度 | 将目标版本号从首部移到中间 | 重复多次测命中与引用，估计位置差异 |
| 缓存 | 文本与可见信息 | 将每轮变化的时间戳移到开头 | 比较可复用前缀和实际账单，不从费用推断答案质量 |

若模型把预发布版本当成生产版本，先检查候选证据是否混入了预发布环境的数据。若候选已经正确，再检查最终输入中有无带过期结论的旧摘要。只有输入和引用关系都正确，才需要继续排查模型是否误读证据，或输出校验是否漏掉了环境不一致。

## 资料

- Anthropic，[Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)，2025-09-29
- Hong、Troynikov、Huber，[Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot)，Chroma 技术报告，2025-07-14
- Liu 等，[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)，arXiv 2307.03172，2023-07
- Zhao 等，[Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690)，arXiv 2102.09690，2021-02
- Lu 等，[Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity](https://arxiv.org/abs/2104.08786)，arXiv 2104.08786，2021-04
- Min 等，[Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837)，arXiv 2202.12837，2022-02
- Wallace 等，[The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions](https://arxiv.org/abs/2404.13208)，arXiv 2404.13208，2024-04
- Wei 等，[Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)，arXiv 2201.11903，2022-01
- Wang 等，[Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)，arXiv 2203.11171，2022-03
- Greshake 等，[Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173)，arXiv 2302.12173，2023-02
- Hines 等，[Defending Against Indirect Prompt Injection Attacks With Spotlighting](https://arxiv.org/abs/2403.14720)，arXiv 2403.14720，2024-03
- Anthropic，[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)，官方文档，查阅于 2026-11
- Anthropic，[Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)，官方文档，查阅于 2026-11
- OpenAI，[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)，API 文档，查阅于 2026-11
- OpenAI，[Function calling](https://developers.openai.com/api/docs/guides/function-calling)，API 文档，查阅于 2026-11
- OpenAI，[Reasoning best practices](https://developers.openai.com/api/docs/guides/reasoning-best-practices)，API 文档，查阅于 2026-11
