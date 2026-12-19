# LLM 与 Transformer 基础

> 预计 275 分钟 · [配套练习](questions.md)
> 前置：无。这是通用层的第一章。
> 后续：[后训练入门](../../training/post-training-basics/README.md)、[KV Cache 与显存估算](../../inference/kv-cache-memory/README.md)

## 1 从输入文本到下一个 token

自回归语言模型在每个位置给出下一个 token 的条件分布。解码器根据分布选出一个 token，把它追加到前缀，再计算下一步。贪心解码每次都取当前概率最高的 token，它能保证整段输出的概率也最高吗？

```mermaid
flowchart LR
    A[提示词与已有输出] --> B[分词与位置编号]
    B --> C[因果注意力与前馈层]
    C --> D[当前词表上的分数]
    D --> E[选择下一个 token]
    E -->|未结束| F[追加到已有前缀]
    F --> C
    E -->|结束| G[解析完整答案]
```

以生成分类标签为例，假设 `A1`、`A2`、`B1` 都恰好由两个 token 组成，随后必定结束。第一个位置上，`A` 的概率为 0.6，`B` 为 0.4。接在 `A` 后面的 `1` 和 `2` 各有一半机会，接在 `B` 后面的一定是 `1`。贪心解码会走进 `A` 分支，得到的标签概率只有 0.6 × 0.5 = 0.3。概率最高的完整标签却是 `B1`，概率为 0.4。第 12 节进一步讨论候选长度不同时如何计入结束符。

推导单层计算时，可以从[点积缩放](#32-为什么除以-d_k点积方差推导)读到[位置旋转](#42-rope旋转推导)，再[估算每个 token 的计算量](#56-flops-估算每-token-前向约-2n训练约-6n)。如果关心输出为何变化，直接比较[采样温度](#62-温度)、[浮点归约](#65-温度设为-0-为什么结果还会变)与[完整候选评分](#12-为什么最可能的第一个词会把答案带偏)。

| 符号 | 含义 |
|---|---|
| V | 词表大小 |
| T | 序列长度（token 数） |
| d | 隐藏维度（config 里的 `hidden_size`），也写作 d_model |
| L | 层数（`num_hidden_layers`） |
| n_h, n_kv | 查询头数、KV 头数；MHA 时 n_kv = n_h |
| d_h | 每个头的维度，通常 d_h = d / n_h；注意力公式里也写作 d_k |
| d_ff | FFN 中间层宽度（`intermediate_size`） |
| q_i, k_j, v_j | 位置 i 的查询向量，位置 j 的键、值向量 |
| s_ij, a_ij | 位置 i 对位置 j 的打分和注意力权重 |
| θ_i, λ_i | RoPE 第 i 对维度的旋转频率（弧度 / 位置）和波长 2π/θ_i |
| N, D, C | 参数量、训练 token 数、训练算力（FLOPs） |
| τ | 采样温度（为避免和序列长度 T 混淆，本章用 τ） |

## 2 Tokenizer：BPE 的训练、编码与词表大小

### 2.1 问题：模型只能处理有限个离散符号

模型的输入是一个整数序列，每个整数查嵌入表得到一个 d 维向量。切分粒度有三种选择：

| 方案 | 做法 | 优点 | 代价 |
|---|---|---|---|
| 字符级 | 每个字符一个 token | 词表小，没有未登录词 | 序列很长，注意力开销按 T² 增长 |
| 词级 | 按空格或分词器切词 | 序列短 | 词表巨大，新词、拼写错误、代码标识符无法表示 |
| 子词（BPE 等） | 高频片段合成一个 token，低频词拆成几段 | 长度和覆盖率折中 | 切分结果依赖训练语料，跨语言不均衡 |

[Sennrich 等，2015-08](https://arxiv.org/abs/1508.07909) 把 BPE 压缩算法用到机器翻译。BPE 原本是把最高频的字节对替换成一个没用过的字节；论文改成合并字符或字符序列，生僻词被拆成几个常见片段，不再有“未登录词”。

### 2.2 训练：反复合并最高频的相邻对

论文 3.2 节的算法：

1. 初始符号表 = 语料里出现的所有字符，再加一个词尾符号（论文写作 `·`，常见实现写作 `</w>`），用来在解码时还原词的边界。
2. 把每个词拆成字符序列，按词频加权统计所有相邻符号对的出现次数。为了效率，**不统计跨词的对**。
3. 取出现次数最多的对 (A, B)，把所有出现处替换成新符号 AB，记下这条合并规则。
4. 重复 2、3，直到合并次数达到设定值。

最终词表大小 = 初始符号数 + 合并次数。合并次数是唯一的超参数。

论文的玩具语料是 `low`×5、`lower`×2、`newest`×6、`widest`×3。第一步统计：(e, s) 出现在 newest 和 widest 里，计数 6 + 3 = 9；(s, t) 也是 9；(l, o) 是 5 + 2 = 7。并列时取先出现的，于是第一条规则是 e + s → es。第二步 (es, t) 计数 9，合成 est。第三步 (est, </w>) 合成 `est</w>`。后面依次学到 lo、low、ne、new。下面代码会逐条复现。

### 2.3 编码：按规则学到的顺序合并

训练得到的是一张有序的合并规则表。编码一个新词时：

1. 拆成字符，加词尾符号；
2. 在当前序列的所有相邻对里，找到**规则表里排名最靠前（rank 最小）**的那一对，合并；
3. 重复，直到没有相邻对在规则表里。

GPT-2 的 `encoder.py` 就是这么写的：每轮取 `min(pairs, key=bpe_ranks.get)`。

为什么不能用“从左到右取最长的已知片段”？因为结果会和训练时的切分不一致。以 `nest` 为例：按 rank，(e, s) 排第 1，先合并，接着合成 `est</w>`，结果是 `n` + `est</w>`。最长匹配会先吃掉 `ne`（它也在词表里），剩下的 s、t 再也合不成训练时见过的片段，结果是 4 个 token。同一个词两种切法，模型在训练中见到的是前一种。

字节级 BPE（GPT-2 起常用）把初始符号表换成 256 个 UTF-8 字节，任何字符串都能编码，没有未登录字符。代价是：训练语料里少见的文字会被切到字节级。一个常用汉字是 3 个 UTF-8 字节，如果没有学到对应的合并，就要 3 个 token。

SentencePiece（[Kudo 和 Richardson，2018-08](https://arxiv.org/abs/1808.06226)）直接在原始句子上训练，空格也当普通字符，不依赖预分词，适合中文、日文这类没有空格分词的语言。它支持 BPE 和 Unigram 两种算法。

### 2.4 实现：最小 BPE

下面的代码实现训练和按 rank 编码，用论文的玩具语料核对前几条规则，演示 `nest` 在两种编码方式下的差别，再在一段小语料上看合并次数和总 token 数、最冷门 token 频次的关系。

```python
import collections

def train_bpe(word_freq, num_merges):
    """word_freq: {词: 频次}。返回按学到的先后排好的合并规则列表 [(a, b), ...]。"""
    # 每个词表示成符号元组，末尾加词尾符号 "</w>"（Sennrich 论文里写作 '·'）
    vocab = {tuple(w) + ("</w>",): f for w, f in word_freq.items()}
    merges = []
    for _ in range(num_merges):
        pairs = collections.Counter()
        for sym, f in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[a, b] += f                     # 相邻对按词频加权计数，不跨词
        if not pairs:
            break
        best = max(pairs, key=pairs.get)             # 频次并列时取先出现的，和论文 Algorithm 1 一致
        merges.append(best)
        new_vocab = {}
        for sym, f in vocab.items():                 # 把所有 (a, b) 替换成新符号 a+b
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1]); i += 2
                else:
                    out.append(sym[i]); i += 1
            new_vocab[tuple(out)] = f
        vocab = new_vocab
    return merges


def encode_word(word, merges):
    """按合并规则的“学到顺序”（rank）编码：每次合并当前序列里 rank 最小的相邻对。"""
    rank = {p: i for i, p in enumerate(merges)}
    sym = list(word) + ["</w>"]
    while True:
        cands = [(rank[p], i) for i, p in enumerate(zip(sym, sym[1:])) if p in rank]
        if not cands:
            return sym
        _, i = min(cands)
        sym[i:i + 2] = [sym[i] + sym[i + 1]]


# 1) 论文 Algorithm 1 的玩具语料：low×5, lower×2, newest×6, widest×3，合并 10 次
corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = train_bpe(corpus, 10)
print(merges)
# 第一步：(e, s) 出现在 newest、widest 里，6 + 3 = 9 次，是最高频相邻对
assert merges[:4] == [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o")]
# 词表大小 = 初始字符表大小 + 合并次数（论文 3.2 节）
init = {c for w in corpus for c in w} | {"</w>"}
assert len(init) + len(merges) == len(init | {a + b for a, b in merges})

# 2) 编码训练时没见过的词：lowest 被切成两个学到的片段，没有未登录词
assert encode_word("lowest", merges) == ["low", "est</w>"]
assert encode_word("newer", merges) == ["new", "e", "r", "</w>"]
# 同一串字符在不同边界下切法不同："low" 作为整词是 low</w>，作为 lowest 的前缀是 low
assert encode_word("low", merges) == ["low</w>"]

# 3) 编码必须按 rank，不能“贪心找最长匹配”或随意顺序：两种顺序结果可以不同
def encode_left_to_right(word, merges):
    vocab = {a + b for a, b in merges} | set(word) | {"</w>"}
    s, out = word + "</w>", []
    while s:                                          # 每次取能匹配的最长前缀
        for j in range(len(s), 0, -1):
            if s[:j] in vocab:
                out.append(s[:j]); s = s[j:]; break
    return out
assert encode_word("widest", merges) == ["wi", "d", "est</w>"]
# "nest"：按 rank 先合并 (e, s)，得到 n + est</w>；最长匹配先吃掉 "ne"，剩下的 s、t 再也合不上
assert encode_word("nest", merges) == ["n", "est</w>"]
assert encode_left_to_right("nest", merges) == ["ne", "s", "t", "</w>"]

# 4) 词表大小的取舍：合并次数越多，语料总 token 数越少，但最冷门 token 的出现次数也越少
text = ("the quick brown fox jumps over the lazy dog " * 3 +
        "a quick test of the tokenizer on the lazy fox " * 2).split()
freq = collections.Counter(text)
lengths, min_counts = [], []
for k in [0, 10, 20, 40]:
    m = train_bpe(freq, k)
    toks = collections.Counter()
    for w, f in freq.items():
        for t in encode_word(w, m):
            toks[t] += f
    lengths.append(sum(toks.values()))
    min_counts.append(min(toks.values()))
print("总 token 数", lengths, "最冷门 token 出现次数", min_counts)
assert lengths == sorted(lengths, reverse=True) and lengths[0] > 2 * lengths[-1]
assert min_counts[-1] <= min_counts[0]

# 5) 字节级 BPE 的起点：UTF-8 字节。常用汉字每个 3 字节，没有合并时 1 个汉字 = 3 个 token
s = "注意力机制"
assert len(s.encode("utf-8")) == 3 * len(s)
assert len("attention".encode("utf-8")) == len("attention")
```

### 2.5 词表大小的取舍

词表 V 影响三件事：

**序列长度**。V 越大，高频片段越长，同样的文字切出的 token 越少。上面的小语料里，合并 0、10、20、40 次，总 token 数从 224 降到 61。token 少意味着推理更快、上下文能装更多内容、注意力的 T² 项更小。公开例子：Llama 3 用 128K 词表，由 tiktoken 的 100K token 加 28K 个补充非英语的 token 组成；在英语样本上，压缩率从 Llama 2 的每 token 3.17 个字符提高到 3.94 个（[Llama 3 技术报告](https://arxiv.org/abs/2407.21783)，3.2 节）。按这个比例，同样 8K token 的上下文能多装约 24% 的英文文本（第 9 节代码）。

**嵌入参数**。输入嵌入是 V × d 的表，输出头（把隐藏状态投成 V 个 logits）也是 d × V。不共享时合计 2·V·d。Llama 3 8B 的 V = 128,256、d = 4096，这两块共 1.05B 参数，占总参数 8.03B 的 13%（第 5.7 节代码从 config 数出）。小模型里这个比例更高。输出头每个 token 还要做一次 d × V 的矩阵乘，占前向计算量的一部分。

**低频 token**。V 越大，排在后面的 token 在语料里越少见，对应的嵌入行得到的梯度更新越少。上面的小语料里，最冷门 token 的出现次数从 3 降到 2；真实词表里，最后几千个 token 可能在训练数据里几乎没出现。[Land 和 Bartolo，2024-05](https://arxiv.org/abs/2405.05417) 把这类 tokenizer 里有、训练中几乎或完全没见过的 token 叫作“训练不足的 token”（under-trained tokens），也就是常说的 glitch token。输入里出现它们，模型可能产生幻觉或乱码输出。原因是 tokenizer 和模型分开训练：tokenizer 的语料里高频的片段，不一定在模型的训练数据里高频。

经验上的折中是：V 足够大，让目标语言和代码的压缩率合理；又不能大到嵌入表占掉大部分参数、尾部 token 训练不足。多语言模型通常需要更大的词表，因为每种语言都要分到足够的合并次数。

### 2.6 和 Agent 的关系

- 计费、上下文预算、截断都按 token 算，不按字数算。同一段中文在不同模型上的 token 数可以差很多，预算要用目标模型的 tokenizer 实测。
- 对话模板里的特殊 token（角色分隔、工具调用起止）是模型和推理框架之间的协议。模板拼错，模型会把工具结果当成用户输入，或者不停输出。SFT 的 chat template 和 loss mask 见 [对话模板、损失掩码和样本拼接](../../training/post-training-basics/README.md#3-sftchat-templateloss-mask-与-packing)。
- 字符串拼接后再分词，和分别分词再拼接，结果可能不同（上面代码里 `low` 作为整词和作为 `lowest` 前缀切法不同）。按 token 截断工具结果再解码，可能在多字节字符中间截断，产生乱码。

## 3 Self-Attention 与 KV 头的演进

出处：[Vaswani 等，Attention Is All You Need，2017-06](https://arxiv.org/abs/1706.03762)。

### 3.1 从定义出发

一层注意力的输入是 T 个隐藏向量 x_1..x_T（每个 d 维）。每个位置用三个投影矩阵得到查询、键、值：

```text
q_i = W_Q x_i      k_j = W_K x_j      v_j = W_V x_j          （每个 d_k 维）
```

位置 i 的输出是所有值向量的加权平均，权重由 q_i 和每个 k_j 的相似度决定：

```text
s_ij = q_i · k_j / √d_k                     打分
a_ij = exp(s_ij) / Σ_j' exp(s_ij')           softmax，Σ_j a_ij = 1
o_i  = Σ_j a_ij · v_j                         加权求和
```

写成矩阵形式就是论文的公式：

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) · V        Q: (T, d_k)  K: (T, d_k)  V: (T, d_v)
```

`Q Kᵀ` 是 T × T 的打分矩阵，计算量随 T 平方增长；朴素实现把整个矩阵存下来，显存也随 T 平方增长。FlashAttention 这类分块实现不存完整矩阵，显存降到随 T 线性增长，但计算量仍是平方。这是长上下文贵的根本原因。

### 3.2 为什么除以 √d_k：点积方差推导

论文脚注 4 给出的理由：假设 q 和 k 的各分量独立，均值 0，方差 1。则

```text
E[q·k]   = Σ_m E[q_m] E[k_m] = 0
Var[q·k] = Σ_m Var[q_m k_m]                    （各项独立，方差相加）
         = Σ_m E[q_m²] E[k_m²] − (E[q_m] E[k_m])²
         = Σ_m 1·1 − 0 = d_k
```

在这些假设下，点积的标准差为 √d_k。取 d_k = 128，标准差约为 11.3。若同一个查询对不同键的打分相差很大，softmax 会把大部分概率集中到分数最高的键上。

softmax 接近 one-hot 时梯度很小。softmax 的雅可比是 ∂a_i/∂s_j = a_i(δ_ij − a_j)。如果某个 a_i ≈ 1、其余 ≈ 0，每一项 a_i(δ_ij − a_j) 都接近 0：最大的那项是 1·(1 − 1)，其余是 0·(…)。论文的原话是，点积变大会把 softmax 推到“梯度极小”的区域。

除以 √d_k 后，独立单位方差模型给出的打分方差为 1。若改为除以 d_k，方差变成 1/d_k。键的数量固定时，维度越大，后者的注意力分布就越接近均匀。

两个常见误解：缩放不是为了“归一化概率”，归一化是 softmax 做的；推导假设的“方差 1”是初始化附近的近似，训练后 q、k 的尺度会变，所以还有 QK-Norm 等做法直接归一化 q、k。

### 3.3 因果 mask

解码器做下一个 token 预测，位置 i 只能看到 j ≤ i。实现上在 softmax 前把 j > i 的打分设成 −∞：

```text
s_ij = q_i · k_j / √d_k    若 j ≤ i
s_ij = −∞                   若 j > i          → exp(−∞) = 0，a_ij = 0
```

这样训练时一次前向就能并行算出所有位置的预测，每个位置都不会偷看答案。推理时它带来一个重要性质：历史位置的 K、V 不会因为后面追加 token 而改变，所以能缓存。完整推导见 [从注意力出发：为什么缓存 K、V，不缓存 Q](../../inference/kv-cache-memory/README.md#21-从注意力出发为什么缓存-kv不缓存-q)。

不带 mask、不带位置编码的注意力是置换等变的：打乱输入顺序，输出跟着同样打乱，每个位置的值不变。所以注意力本身不知道顺序，要另外注入位置信息（第 4 节）。

### 3.4 多头注意力

论文把 d 维向量投影成 h 组 d_k = d/h 维的 Q、K、V，每组独立算注意力，把 h 个输出拼接后乘 W_O：

```text
head_r = Attention(X W_Q^r, X W_K^r, X W_V^r)        r = 1..h，每个 (T, d/h)
MultiHead(X) = Concat(head_1, ..., head_h) · W_O      (T, d)
```

论文的解释：多头让模型能同时关注不同表示子空间、不同位置的信息；单头时，加权平均会把这些信息混在一起。每个头一个 softmax，就能有一个头看前一个 token、另一个头看句首、另一个头看匹配的括号。由于每个头的维度变成 d/h，总计算量和单头全维度注意力相近。原论文用 h = 8、d_k = 64。

### 3.5 MHA、MQA、GQA：参数和 KV 对比

解码时每一步都要读出所有历史 token 的 K 和 V，瓶颈常常在显存带宽，而不是算力（推导见 [每步读写多少字节：为什么 Decode 受带宽限制](../../inference/kv-cache-memory/README.md#23-每步读写多少字节为什么-decode-受带宽限制)）。于是出现了减少 KV 头数的方案：查询仍是 n_h 个头，K、V 只有 n_kv 个头，每 n_h/n_kv 个查询头共享一组 K、V。

每层的参数和每 token 每层缓存的元素数（d_h = d/n_h）：

| 方案 | W_Q | W_K + W_V | W_O | 每层参数 | 每 token 每层 KV 元素 |
|---|---|---|---|---|---|
| MHA（n_kv = n_h） | d² | 2d² | d² | 4d² | 2·n_h·d_h = 2d |
| GQA（1 < n_kv < n_h） | d² | 2d²·n_kv/n_h | d² | (2 + 2n_kv/n_h)·d² | 2·n_kv·d_h |
| MQA（n_kv = 1） | d² | 2d²/n_h | d² | ≈ 2d² | 2·d_h |

Llama 3 8B 是 n_h = 32、n_kv = 8，每层注意力参数是 2.5d²，KV 是 MHA 的 1/4。

| 方案 | 出处 | 做法 | 代价 |
|---|---|---|---|
| MHA | Vaswani 等，2017-06 | 每个查询头有自己的 K、V 头 | KV Cache 最大 |
| MQA | [Shazeer，1911.02150](https://arxiv.org/abs/1911.02150)，2019-11 | 所有查询头共享一组 K、V | 解码快，质量有一定损失 |
| GQA | [Ainslie 等，2305.13245](https://arxiv.org/abs/2305.13245)，2023-05 | 查询头分组，每组共享一组 K、V，组数介于 1 和头数之间 | 质量接近 MHA，速度接近 MQA |
| MLA | [DeepSeek-V2，2405.04434](https://arxiv.org/abs/2405.04434)，2024-05 | 把 K、V 压缩成一个低维潜向量再缓存 | 实现更复杂，和 RoPE 结合要额外处理 |

两个可以核对的数字：GQA 论文提出可以用原预训练算力的 5% 把已有的 MHA 模型继续训练（uptraining）成 MQA 或 GQA；DeepSeek-V2 报告和 DeepSeek 67B 相比 KV Cache 减少 93.3%。Llama 3 的 8B、70B、405B 都用 GQA，KV 头数都是 8。

MQA、GQA 减少的主要是 KV 的显存和读取带宽，注意力打分的计算量不变：每个查询头仍要和全部历史的 K 做点积。MLA 的吸收技巧、GQA 的 KV 头复制和上训练的均值池化，见 [MQA / GQA / MLA 对 KV 的影响](../../inference/kv-cache-memory/README.md#4-mqa--gqa--mla-对-kv-的影响)。

### 3.6 实现：缩放、因果 mask 和 GQA

下面的代码验证四件事：点积方差等于 d_k；不缩放时 softmax 饱和，雅可比变小；带因果 mask 的多头注意力里，MHA、GQA、MQA 只差在 K、V 的头数，改最后一个 token 不影响前面位置；不带 mask 和位置编码时注意力置换等变。

```python
import numpy as np

rng = np.random.default_rng(0)

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)          # 减最大值防溢出，不改变结果
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

# 1) 点积方差：q、k 各分量独立、均值 0、方差 1 时，q·k 的方差是 d_k
for d_k in [16, 128, 1024]:
    q = rng.standard_normal((20000, d_k))
    k = rng.standard_normal((20000, d_k))
    dots = (q * k).sum(-1)                           # 形状 (20000,)
    assert abs(dots.var() / d_k - 1) < 0.05          # 未缩放：方差 ≈ d_k
    assert abs((dots / np.sqrt(d_k)).var() - 1) < 0.05   # 除以 √d_k 后方差 ≈ 1

# 2) softmax 饱和：一个查询对 n 个键打分。不缩放时最大权重接近 1，熵接近 0
def stats(d_k, scale, n=64, trials=200):
    maxw, ent, grad = [], [], []
    for _ in range(trials):
        q = rng.standard_normal(d_k)
        K = rng.standard_normal((n, d_k))
        s = K @ q / (np.sqrt(d_k) if scale else 1.0) # 打分，形状 (n,)
        p = softmax(s)
        maxw.append(p.max())
        ent.append(-(p * np.log(p + 1e-30)).sum())
        J = np.diag(p) - np.outer(p, p)              # softmax 的雅可比 ∂p/∂s，形状 (n, n)
        grad.append(np.abs(J).sum())
    return np.mean(maxw), np.mean(ent), np.mean(grad)

for d_k in [64, 512]:
    m0, e0, g0 = stats(d_k, scale=False)
    m1, e1, g1 = stats(d_k, scale=True)
    print(f"d_k={d_k}: 不缩放 最大权重 {m0:.3f} 熵 {e0:.3f} 雅可比 {g0:.4f}；"
          f"缩放 最大权重 {m1:.3f} 熵 {e1:.3f} 雅可比 {g1:.4f}")
    assert m0 > 0.75 and m1 < 0.3                    # 不缩放几乎是 one-hot
    assert g0 < g1 / 3                               # 梯度（雅可比的大小）小很多
# 缩放后的统计量和 d_k 无关：打分方差都是 1
assert abs(stats(64, True)[1] - stats(512, True)[1]) < 0.1

# 3) 带因果 mask 的多头注意力，以及 MHA / GQA / MQA 只差在 K、V 的头数
def attention(x, Wq, Wk, Wv, Wo, n_h, n_kv):
    T, d = x.shape
    d_h = d // n_h
    Q = (x @ Wq).reshape(T, n_h, d_h).transpose(1, 0, 2)    # (n_h, T, d_h)
    K = (x @ Wk).reshape(T, n_kv, d_h).transpose(1, 0, 2)   # (n_kv, T, d_h)
    V = (x @ Wv).reshape(T, n_kv, d_h).transpose(1, 0, 2)
    K = np.repeat(K, n_h // n_kv, axis=0)                   # 每组 n_h/n_kv 个查询头共用一个 KV 头
    V = np.repeat(V, n_h // n_kv, axis=0)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(d_h)             # (n_h, T, T)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)        # j > i 的位置是未来
    S = np.where(mask, -np.inf, S)
    A = softmax(S)                                          # 每行对 j ≤ i 归一化
    O = (A @ V).transpose(1, 0, 2).reshape(T, d)            # 拼接各头
    return O @ Wo, A

T, d, n_h = 6, 32, 8
d_h = d // n_h
x = rng.standard_normal((T, d))
Wq, Wo = rng.standard_normal((d, d)) / np.sqrt(d), rng.standard_normal((d, d)) / np.sqrt(d)
for n_kv in [8, 2, 1]:                                      # MHA、GQA、MQA
    Wk = rng.standard_normal((d, n_kv * d_h)) / np.sqrt(d)
    Wv = rng.standard_normal((d, n_kv * d_h)) / np.sqrt(d)
    out, A = attention(x, Wq, Wk, Wv, Wo, n_h, n_kv)
    assert np.allclose(A.sum(-1), 1) and np.all(np.triu(A[0], 1) == 0)   # 看不到未来
    # 因果性：改最后一个 token，前面位置的输出一个数都不变
    x2 = x.copy(); x2[-1] += 10
    out2, _ = attention(x2, Wq, Wk, Wv, Wo, n_h, n_kv)
    assert np.allclose(out[:-1], out2[:-1]) and not np.allclose(out[-1], out2[-1])
    # K、V 投影的参数量和每 token 缓存都按 n_kv / n_h 缩小
    assert Wk.size == d * d * n_kv // n_h

# 4) 不带 mask、不带位置编码的注意力对输入顺序是置换等变的：打乱输入，输出跟着同样打乱
def attn_nomask(x):
    Wk = np.eye(d); S = x @ Wq @ (x @ Wk).T / np.sqrt(d)
    return softmax(S) @ x
perm = rng.permutation(T)
assert np.allclose(attn_nomask(x)[perm], attn_nomask(x[perm]))
```

结果：d_k = 512 时，不缩放的最大注意力权重平均 0.93，熵 0.18，雅可比的绝对值和约 0.20；缩放后最大权重约 0.11，熵约 3.68（64 个键的均匀分布熵是 ln 64 ≈ 4.16），雅可比约 1.92，大了近 10 倍。缩放后的统计量在 d_k = 64 和 512 下几乎一样，这就是“方差回到 1、和维度无关”的效果。

### 3.7 线性注意力：把 KV 压成一个固定大小的状态

前面几种结构都只减少 KV 头数，KV 仍然随长度 T 线性增长，打分仍然是 T × T。线性注意力换了一条路：去掉 softmax，用矩阵乘法的结合律把计算重新排一遍。

去掉 softmax 后，因果注意力的输出是

```text
o_t = Σ_{j≤t} (q_t · k_j) v_j = ( Σ_{j≤t} v_j k_jᵀ ) q_t = S_t q_t
S_t = S_{t−1} + v_t k_tᵀ                         S_t: (d_v, d_k)
```

S_t 是一个 d_v × d_k 的矩阵，叫状态（state）。它把前 t 个 token 的全部 K、V 压在一起。推理时每步只更新这个矩阵，读写量和 T 无关；训练时按 `(Q Kᵀ ⊙ M) V` 的平行形式算，M 是下三角 mask。两种写法结果一样（第 3.9 节代码核对）。

代价也从这个式子里看得出来：d_k 维的键空间最多只有 d_k 个互相正交的方向。写进去的键值对远多于 d_k 时，它们在 S 里互相叠加，按某个键读回来的值是一堆旧值的混合。softmax 注意力保留了每个 token 的 K、V，没有这个上限。这就是线性注意力做精确检索（大海捞针、按原话回忆）偏弱的原因。Gated DeltaNet 论文摘要的说法是，线性 Transformer 在检索和长上下文任务上一直吃力。

**delta 规则和门控。** 纯累加的 S_t 只会加、不会改。Gated DeltaNet（Yang、Kautz、Hatamizadeh，arXiv 2412.06464，ICLR 2025）把两种改进合在一起。论文第 2 节分别写出两者，第 3.1 节式 (10) 合并：

```text
Mamba2（门控）：     S_t = α_t S_{t−1} + v_t k_tᵀ
DeltaNet（delta）：  S_t = S_{t−1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ
Gated DeltaNet：     S_t = S_{t−1} · α_t (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ        o_t = S_t q_t
```

- α_t ∈ (0, 1) 由输入算出，控制整个状态衰减多少。α_t → 0 时一步清空旧记忆。
- β_t ∈ (0, 1) 是写入强度。把 delta 式展开，S_t = S_{t−1} − β_t (S_{t−1} k_t − v_t) k_tᵀ，正好是对 ½‖S k_t − v_t‖² 走一步梯度下降、步长 β_t。所以 delta 规则是“先读出这个键当前存的值，再朝新值改一步”。k_t 归一化、β_t = 1 时，旧值被完整替换成新值。
- 论文摘要的概括是：门控负责快速擦除，delta 规则负责定点更新，两者互补。α_t → 1 时退化成 DeltaNet。

**Kimi Delta Attention（KDA）。** Kimi Linear（Kimi Team，arXiv 2510.26692，2025-10）第 3 节式 (1) 把 Gated DeltaNet 的标量门换成按通道的门：α_t ∈ [0, 1]^{d_k}，写成 Diag(α_t)，每个键维度有自己的遗忘速度。论文第 1 节说 Gated DeltaNet 是“粗粒度的按头遗忘门”。注意 Kimi 论文的状态是 d_k × d_v，和 Gated DeltaNet 的写法互为转置，读公式时别对错。

**lightning attention。** MiniMax-01（MiniMax，arXiv 2501.08313，2025-01）第 2.2.1 节：lightning attention 是 TransNormer 线性注意力的 IO 感知实现。纯递推形式无法并行，平行形式的因果 mask 又要做前缀和（cumsum），很慢。它的做法是分块：块内用左乘 `(Q_b K_bᵀ ⊙ M) V_b`，块间用右乘 `Q_b · KV`，KV 是前面所有块累加的 `Σ K_bᵀ V_b`。复杂度 O(nd² + nBd)，B 是块大小，训练用 B = 256。论文的推导省略了归一化和门控，第 3.9 节代码也只核对省略后的形式。

### 3.8 混合层与稀疏注意力：线性层负责压缩，全注意力层负责检索

纯线性注意力检索弱，纯全注意力 KV 大。2025 年的几个模型都用同一个折中：大部分层是线性注意力，每隔几层放一个全注意力层。下表的层数和布局都来自官方 config 或论文，2026-12 查阅：

| 模型 | 线性层 | 全注意力层 | 布局 | 出处 |
|---|---|---|---|---|
| Qwen3-Next-80B-A3B | Gated DeltaNet | Gated Attention（16 个查询头、2 个 KV 头、head_dim 256） | 48 层 = 12 × (3 个 Gated DeltaNet + 1 个 Gated Attention) | 模型卡与 config.json（`full_attention_interval` 4） |
| Kimi-Linear-48B-A3B | KDA | MLA，不加位置编码（NoPE） | 3:1；config 里 27 层，全注意力层是第 4、8、…、24、27 层，共 7 层 | 论文第 4 节、config.json 的 `linear_attn_config` |
| MiniMax-Text-01 | lightning attention | softmax 注意力（GQA，8 个 KV 头） | 80 层，每 7 个 lightning 层后接 1 个 softmax 层，共 70 + 10 | 论文第 1、2 节，config.json 的 `attn_type_list` |

三个值得说清的细节：

- **为什么要留全注意力层。** MiniMax-01 第 2.2.2 节说纯 lightning attention 的检索能力有限，所以每 8 层换一个 softmax 层。Kimi Linear 第 5.2 节 Table 1 消融了比例：3:1 的验证困惑度最低，7:1 训练困惑度相当、验证更差。
- **位置信息放在哪里。** Kimi Linear 的 MLA 层全部不用位置编码，论文第 4 节说 KDA 层是“主要的位置感知算子”。
- **KV 只看全注意力层。** 线性层每层的状态大小固定，不随 T 增长；只有全注意力层的 KV 随 T 增长。长度足够长时，KV 约等于“全注意力层占比 × 同结构全注意力模型的 KV”。Kimi Linear 摘要报告 KV Cache 最多减少 75%，正好是 3:1 时去掉的那 3/4；1M 上下文的 Decode 吞吐最多是全 MLA 的 6 倍。推理侧的账见 [混合线性注意力：只有全注意力层的 KV 随长度增长](../../inference/long-context-serving/README.md#44-混合线性注意力只有全注意力层的-kv-随长度增长)。

**稀疏注意力：不改状态，只少算。** DeepSeek-V3.2（DeepSeek-AI，arXiv 2512.02556，2025-12）走的是另一条路。第 2.1 节的 DeepSeek Sparse Attention（DSA）由两部分组成：

```text
闪电索引器：  I_{t,s} = Σ_{j=1..H^I} w^I_{t,j} · ReLU(q^I_{t,j} · k^I_s)      （式 1）
选择：        对每个查询 t，只取 I_{t,s} 最大的 k 个 s，主注意力只在这 k 个 KV 上算
```

- 索引器头数 H^I 很少，可以用 FP8 实现；ReLU 是为了吞吐。config 里 `index_n_heads` 64、`index_head_dim` 128、`index_topk` 2048，论文第 2.1.1 节也写每个查询选 2,048 个 KV。
- 第 2.3 节：主注意力从 O(L²) 降到 O(Lk)；索引器本身仍是 O(L²)，但计算量比 MLA 小得多。
- DSA 建在 MLA 的 MQA 模式上（每个潜向量被所有查询头共享），是 DeepSeek-V3.1-Terminus 唯一的结构改动。训练分两步：先冻住主模型，用 KL 损失让索引器拟合主注意力的分布（论文报告 1,000 步、约 2.1B token）；再打开 top-k 选择训练全部参数。
- 名字容易混：DSA 的“闪电索引器”（lightning indexer）和 MiniMax 的 lightning attention 没有关系。

稀疏注意力和线性注意力的根本区别：**DSA 不省 KV 显存**。每个 token 的潜向量仍然全部缓存，下一个查询可能选中任何一个历史位置。它省的是每步的注意力计算和读取量（只读选中的 k 个）。线性注意力省的是显存，代价是把历史压成固定大小后丢掉了细节。

**压缩加稀疏：DeepSeek-V4 的 CSA 和 HCA。** DeepSeek-V4（DeepSeek-AI，arXiv 2606.19348，2026-04）把两条路合在一起，用 KV 压缩省显存，再在压缩后的条目上做 DSA 式的稀疏选择。第 2.3 节定义了两种层：CSA（Compressed Sparse Attention）把每 m 个 token 的 KV 压成一个条目（相邻块有重叠，序列长度变成 1/m），再用闪电索引器选 top-k 个压缩条目做注意力；HCA（Heavily Compressed Attention）用大得多的压缩率 m′（不重叠），不做稀疏选择，查询对全部压缩条目做稠密注意力。两种层的主注意力都是 MQA，每个压缩条目同时当 key 和 value。因果约束下一个查询看不到自己所在块里的其他 token，所以两种层都另外保留最近 n_win 个未压缩的 KV（第 2.3.3 节，滑动窗口）。第 4.2.1 节给出 V4-Pro 的配置：61 层，m = 4，m′ = 128，top-k = 1024，n_win = 128，前两层用 HCA，之后 CSA 和 HCA 交替；config.json 的 `compress_ratios` 前两项是 128，之后 4 和 128 交替，61 层里 CSA 30 层、HCA 31 层（2026-12 查阅）。摘要报告 1M 上下文下 V4-Pro 的单 token 推理 FLOPs 是 V3.2 的 27%，KV Cache 是 10%；第 2.3.4 节说这里还叠加了 KV 的 FP8 存储（RoPE 维度保留 BF16）等手段，对比 BF16 的 GQA8（head_dim 128）基线约为 2%。和上面的 DSA 对照：CSA 的稀疏选择沿用了 DSA，但压缩让被缓存的条目本身变少了，这一步省的才是显存。

### 3.9 实现：线性注意力、delta 规则、分块和 top-k 稀疏

下面的代码验证五件事：线性注意力的递推和平行形式相等；lightning 式分块和逐步递推相等；delta 规则是一步梯度下降，β = 1 时替换旧值；写入的键值对多于 d_k 时读回误差变大，delta 比纯累加好；top-k 稀疏注意力在 k 覆盖全部历史时等于稠密注意力。

```python
import numpy as np

rng = np.random.default_rng(0)
T, d_k, d_v = 64, 16, 16


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# 1) 线性注意力：o_t = S_t q_t，S_t = Σ_{j≤t} v_j k_jᵀ 是 (d_v, d_k) 的固定大小状态
Q, K, V = rng.standard_normal((3, T, d_k))
parallel = np.tril(Q @ K.T) @ V                    # 平行形式 (QKᵀ ⊙ M) V，形状 (T, d_v)
S = np.zeros((d_v, d_k))
rec = []
for t in range(T):                                 # 递推形式：每步只更新一个 d_v × d_k 的矩阵
    S = S + np.outer(V[t], K[t])
    rec.append(S @ Q[t])
assert np.allclose(parallel, np.array(rec))
assert S.size == d_v * d_k                         # 状态大小和 T 无关；softmax 的 KV 是 2·T·d_k 个元素

# 2) lightning attention 的分块（MiniMax-01 Algorithm 1，省略归一化和门控）：
#    块内左乘 (Q_b K_bᵀ ⊙ M) V_b，块间右乘 Q_b · KV，KV 累加前面所有块的 K_bᵀ V_b
B = 16
KV = np.zeros((d_k, d_v))
out = np.zeros((T, d_v))
for s in range(0, T, B):
    Qb, Kb, Vb = Q[s:s + B], K[s:s + B], V[s:s + B]
    out[s:s + B] = np.tril(Qb @ Kb.T) @ Vb + Qb @ KV
    KV += Kb.T @ Vb
assert np.allclose(out, parallel)


# 3) Gated DeltaNet 式 (10)：S_t = S_{t−1} · α(I − β k kᵀ) + β v kᵀ；alpha=1 就是 DeltaNet
def delta(S, k, v, beta, alpha=1.0):
    return S @ (alpha * (np.eye(len(k)) - beta * np.outer(k, k))) + beta * np.outer(v, k)


k = rng.standard_normal(d_k)
k /= np.linalg.norm(k)
v1, v2 = rng.standard_normal((2, d_v))
S_add = np.outer(v1, k) + np.outer(v2, k)          # 纯累加：同一个键写两次
assert np.allclose(S_add @ k, v1 + v2)             # 读出来是两次的和，旧值没被覆盖
S_del = delta(delta(np.zeros((d_v, d_k)), k, v1, 1.0), k, v2, 1.0)
assert np.allclose(S_del @ k, v2)                  # delta 规则 β=1：旧值被替换成新值
S0, beta = rng.standard_normal((d_v, d_k)), 0.3
assert np.allclose(delta(S0, k, v1, beta), S0 - beta * np.outer(S0 @ k - v1, k))   # 一步梯度下降
assert np.allclose(delta(S0, k, v1, 1.0, alpha=0.0), np.outer(v1, k))           # α=0：清空旧记忆


# 4) 容量：d_k 维的键最多 d_k 个正交方向。写入 n 个随机键值对，再按键逐个读回，看相对误差
def recall_err(n, rule):
    Ks = rng.standard_normal((n, d_k))
    Ks /= np.linalg.norm(Ks, axis=1, keepdims=True)
    Vs = rng.standard_normal((n, d_v))
    S = np.zeros((d_v, d_k))
    for kk, vv in zip(Ks, Vs):
        S = S + np.outer(vv, kk) if rule == "add" else delta(S, kk, vv, 1.0)
    return np.mean(np.linalg.norm(Ks @ S.T - Vs, axis=1) / np.linalg.norm(Vs, axis=1))


Qo = np.linalg.qr(rng.standard_normal((d_k, d_k)))[0]          # d_k 个正交键：两种规则都能完美读回
S = np.zeros((d_v, d_k))
Vo = rng.standard_normal((d_k, d_v))
for kk, vv in zip(Qo, Vo):
    S = S + np.outer(vv, kk)
assert np.allclose(Qo @ S.T, Vo)
e_add, e_del = recall_err(4 * d_k, "add"), recall_err(4 * d_k, "delta")
assert recall_err(4, "delta") < 0.3 < 1.0 < e_del < e_add     # 键越多越糊，delta 比纯累加好
# softmax 注意力保留每个 token 的 K、V：查询和第 10 个键对齐时，几乎原样取回它的值
Ks = rng.standard_normal((4 * d_k, d_k))
Vs = rng.standard_normal((4 * d_k, d_v))
o = softmax(4 * Ks[10] @ Ks.T) @ Vs
assert np.linalg.norm(o - Vs[10]) / np.linalg.norm(Vs[10]) < 1e-6


# 5) DSA 式 top-k 稀疏：索引器打分，只在分数最高的 k 个历史位置上做 softmax 注意力
def sparse_attn(q, K, V, idx_score, k):
    keep = np.argsort(-idx_score)[:k]
    return softmax(q @ K[keep].T / np.sqrt(len(q))) @ V[keep], keep


q = rng.standard_normal(d_k)
dense = softmax(q @ K.T / np.sqrt(d_k)) @ V
score = np.maximum(0, rng.standard_normal((4, d_k)) @ q) @ np.maximum(0, rng.standard_normal((4, T)))
o_all, _ = sparse_attn(q, K, V, score, T)
assert np.allclose(o_all, dense)                   # k 覆盖全部历史时就是稠密注意力
_, keep = sparse_attn(q, K, V, score, 2048)
assert len(keep) == T                              # T < 2048 时 DSA 等价于全选
L_ctx, topk = 131_072, 2_048
assert L_ctx * topk / L_ctx ** 2 == 1 / 64         # 128K 时主注意力的打分量是稠密的 1/64

print("recall err add", round(e_add, 2), "delta", round(e_del, 2), "| small n", round(recall_err(4, "delta"), 2))
```

运行输出（assert 只检查大小关系，换随机种子数值会略有不同）：

```text
recall err add 2.0 delta 1.29 | small n 0.22
```

键的维度固定为 16。只写入 4 对键值时，delta 规则的相对误差约为 22%。写入 64 对后，纯累加和 delta 规则的相对误差分别约为 2 和 1.3，同一组输入下 softmax 注意力仍能接近原样地取回值。这里的数字取决于键之间的相关性和写入次序。若两个不同的值使用同一个键，后写入的值会干扰对旧值的读取，即使只写两次也可能发生。

## 4 位置编码与长度外推

### 4.1 问题：注意力本身对顺序不敏感

第 3.6 节验证了：不带 mask 和位置编码时，打乱输入，每个 token 得到的输出不变。因果 mask 会带来一些隐式的位置信息，但实践中仍加显式位置编码。

| 方案 | 出处 | 做法 | 外推能力 |
|---|---|---|---|
| 正弦绝对位置 | Vaswani 等，2017 | 每个位置一个固定向量，加到输入上 | 弱 |
| 可学习绝对位置 | 早期 GPT、BERT | 每个位置一个可训练向量 | 超过训练长度就没有对应向量 |
| ALiBi | [Press 等，2108.12409](https://arxiv.org/abs/2108.12409)，2021-08 | 不加位置向量，按距离给注意力打分加线性惩罚 | 论文中 1.3B 模型在 1024 长度上训练，在 2048 长度上困惑度和直接用 2048 训练的正弦模型相当 |
| RoPE | [Su 等，2104.09864](https://arxiv.org/abs/2104.09864)，2021-04 | 按位置把 Q、K 的每两维旋转一个角度 | 训练长度以外会退化，需要扩展方法 |

### 4.2 RoPE：旋转推导

我们想要一个变换 f(x, m)，作用在位置 m 的向量上，使得变换后的内积只依赖相对位置 m − n：

```text
⟨f(q, m), f(k, n)⟩ = g(q, k, m − n)
```

**二维情况**。把二维向量看成复数 q̃ = q_0 + i·q_1。令 f(q, m) = q̃ · e^{imθ}，也就是把向量逆时针转 mθ 弧度。两个复数 a、b 对应的二维向量内积是 Re[a · conj(b)]，于是

```text
⟨f(q, m), f(k, n)⟩ = Re[ q̃ e^{imθ} · conj(k̃ e^{inθ}) ]
                   = Re[ q̃ · conj(k̃) · e^{i(m−n)θ} ]
```

m 和 n 只以 m − n 的形式出现。原因很直接：旋转是正交变换，R(m)ᵀR(n) = R(n − m)，两边各转一次，内积里只剩下相对的那一段转角。旋转不改变向量长度，所以 RoPE 不改变 q、k 的范数。

写成实数矩阵就是

```text
R(mθ) = [ cos mθ   −sin mθ ]
        [ sin mθ    cos mθ ]
```

**高维情况**。把 d_h 维向量按相邻两维分成 d_h/2 对，第 i 对用自己的频率 θ_i 旋转：

```text
θ_i = base^(−2i/d_h)，i = 0, 1, …, d_h/2 − 1          原论文 base = 10000

⟨R(m)q, R(n)k⟩ = Σ_i Re[ q̃_i · conj(k̃_i) · e^{i(m−n)θ_i} ]
```

每一对的内积都只依赖 m − n，求和后仍然只依赖 m − n。RoPE 作用在每一层的 q、k 上，不加到输入嵌入上，也不作用在 v 上。

**频率谱**。第 0 对 θ_0 = 1，每个位置转 1 弧度，波长 λ_0 = 2π ≈ 6.3 个 token。最后一对 θ 接近 1/base，波长很长。Llama 3 用 base = 500,000、d_h = 128，最长波长约 250 万个 token（第 9 节代码）。高频对分辨相邻 token，低频对编码远距离的粗略位置。原论文还证明了这种频率设置下，内积的上界随相对距离增大而衰减（论文称为 long-term decay）。

**实现上的一个坑**：原论文和上面的推导是相邻两维 (2i, 2i+1) 配对。Hugging Face 的 Llama 实现用 `rotate_half`，把前一半和后一半配对（第 i 维和第 i + d_h/2 维）。两种写法数学上等价，但权重的排列不同；Hugging Face 的转换脚本在导入 Meta 原始权重时，对 W_Q、W_K 做了一次 `permute` 重排。自己拼权重、混用两种实现时，结果会悄悄出错。

### 4.3 RoPE 为什么不能直接外推

内积只依赖相对位置，看起来应该能处理任意长度。实际上超过训练长度后效果会明显变差。

用波长来看。训练长度为 L 时，波长 λ_i < L 的维度对，在训练中已经转过完整的若干圈，每个角度都见过；波长 λ_i > L 的维度对，在训练中连一圈都没转满，只见过 [0, L·θ_i) 这一段角度。推理时超过 L，这些低频维度出现训练时从未见过的角度，注意力打分偏离训练分布。PI 论文还指出，直接外推可能产生极大的注意力分数。

YaRN 论文用的就是这个视角：一些维度的波长比预训练最大长度还长，这些维度实际上在编码绝对位置。以 d_h = 128、base = 10000、训练长度 4096 为例，64 对维度里有 18 对转不满一圈（第 4.6 节代码，推导）。

ALiBi 走的是另一条路：不旋转，直接在打分上加 −m·(i − j)，m 是每个头固定的斜率。8 个头时斜率是 1/2、1/4、…、1/256 的几何序列。距离越远惩罚越大，偏向近处的 token。它没有“没见过的角度”这个问题，所以外推更平滑，代价是远距离信息被线性压低。

### 4.4 长度扩展：PI、NTK、YaRN

三种方法都在改“位置 → 角度”的映射，区别在于改哪些频率、改多少。设训练长度为 L，目标长度为 L'，扩展倍数 s = L'/L。

**Position Interpolation（PI）**（[Chen 等，2306.15595](https://arxiv.org/abs/2306.15595)）：把位置下标线性缩小，m → m/s。新长度 [0, L') 的位置全部落回训练过的范围 [0, L)，没有外推。代价是所有频率都被压小 s 倍：最高频那对，相邻 token 的角度差从 1 弧度变成 1/s 弧度，模型分辨近邻 token 的能力被削弱，需要微调恢复。论文把 LLaMA 扩到 32768，在 Pile 上微调 1000 步；论文还推导出插值后注意力分数的上界比外推小约 600 倍。

**NTK-aware**（开源社区提出，YaRN 论文附录 A.2 给出形式）：不动位置，改底数。新底数 b' = b · s^(d_h/(d_h−2))。这个式子的推导条件是：最高频（i = 0）不变，最低频（最后一对）正好缩小 s 倍，和 PI 一样。中间的频率按几何级数过渡，高频改得少，低频改得多。缺点是最优底数难定，有些维度会被轻微外推，所以实际要把 s 设得比目标倍数大。Code Llama 把底数手动调到 1M，也是这个思路。

**YaRN**（[Peng 等，2309.00071](https://arxiv.org/abs/2309.00071)）由两部分组成：

1. **NTK-by-parts 插值**。按每对维度在训练长度内转的圈数 r = L/λ 分三段：r < α（转不满一圈的低频维度）完全按 PI 插值；r > β（转了很多圈的高频维度）不插值；中间用线性斜坡过渡。论文给 Llama 系列的取值是 α = 1、β = 32。
2. **注意力温度**。在 softmax 前把打分除以 t，论文推荐 √(1/t) = 0.1·ln(s) + 1，s = 8 时约 1.208。实现时把 q、k 都乘 √(1/t)，等价于打分乘 1/t，可以直接并进 RoPE 的 cos、sin 表，推理时零开销。

论文称 YaRN 所需 token 比此前方法少 10 倍、训练步数少 2.5 倍。实验里，s = 16 的模型在 64K 长度的数据上微调 400 步；s = 32 的模型从 s = 16 的检查点再训 200 步，同样只用 64K 数据，能外推到 128K。

另一个方向是预训练时就把底数调大。Llama 3 把 RoPE 底数调到 500,000，技术报告说这样能更好地支持长上下文。

### 4.5 三个长度

训练时使用的序列长度、位置编码外推后能接受的长度、完成某项任务时能有效利用的长度，各自回答不同的问题。假设模型支持 128K，先固定问题和证据，把同一段证据依次移到开头、中间和结尾，再改变总长度。比较各位置的答对率，才能判断上下文变长和证据位置各自影响了多少。多跳任务还要分别移动不同证据，见 [的 Lost in the Middle](../../context/prompt-context/README.md)。

### 4.6 实现：RoPE、PI、NTK、YaRN、ALiBi

下面的代码实现原论文的相邻配对 RoPE，assert 内积只依赖相对位置、和复数闭式一致；再分别实现 PI、NTK-aware 底数变换、YaRN 的分段插值，assert 各自改了哪些频率；最后实现 ALiBi 的斜率。

```python
import numpy as np

rng = np.random.default_rng(0)

def rope_freqs(d_h, base=10000.0):
    """θ_i = base^(-2i/d_h)，i = 0..d_h/2-1。第 i 对维度每前进一个位置转 θ_i 弧度。"""
    return base ** (-np.arange(0, d_h, 2) / d_h)            # 形状 (d_h/2,)

def rope(x, pos, theta):
    """x: (..., d_h)，相邻两维 (x[2i], x[2i+1]) 组成一对，按角度 pos·θ_i 旋转。"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    ang = pos * theta
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out

d_h = 64
theta = rope_freqs(d_h)
q, k = rng.standard_normal(d_h), rng.standard_normal(d_h)

# 1) 旋转不改长度
assert np.isclose(np.linalg.norm(rope(q, 37, theta)), np.linalg.norm(q))

# 2) 内积只依赖相对位置 m - n：(m, n) 整体平移任意距离，打分不变
def score(m, n):
    return rope(q, m, theta) @ rope(k, n, theta)
for m, n in [(5, 2), (100, 97), (4000, 3997)]:
    assert np.isclose(score(m, n), score(3, 0))
assert not np.isclose(score(5, 2), score(5, 3))             # 相对距离变了，打分就变

# 3) 闭式：<R(m)q, R(n)k> = Σ_i Re[ q̃_i · conj(k̃_i) · e^{i(m-n)θ_i} ]，q̃_i = q[2i] + i·q[2i+1]
qc, kc = q[0::2] + 1j * q[1::2], k[0::2] + 1j * k[1::2]
for m, n in [(7, 3), (3, 7), (50, 0)]:
    assert np.isclose(score(m, n), np.real((qc * np.conj(kc) * np.exp(1j * (m - n) * theta)).sum()))

# 4) 频率谱：第 0 对每个位置转 1 弧度，最后一对几乎不转。波长 λ_i = 2π/θ_i
lam = 2 * np.pi / theta
assert np.isclose(theta[0], 1.0) and lam[-1] > 40_000
# d_h = 128、底数 10000、训练长度 4096 的配置：有多少对维度在训练长度内转不满一圈（推导）
lam128 = 2 * np.pi / rope_freqs(128, 10000.0)
assert (lam128 > 4096).sum() == 18
# Llama 3 8B：底数 500,000，d_h = 128，config 里的训练长度 8192：29 对转不满一圈（推导）
assert (2 * np.pi / rope_freqs(128, 500000.0) > 8192).sum() == 29

# 5) Position Interpolation：位置乘 L/L'，新长度的位置全部落回训练范围 [0, L)
L, L_new = 2048, 8192
s = L_new / L
pos = np.arange(L_new)
assert (pos / s).max() < L
# 代价：相邻 token 在最高频维度上的角度差从 1 弧度缩成 1/s 弧度
assert np.isclose((1 / s) * theta[0], 0.25)

# 6) NTK-aware：改底数 b' = b · s^(d/(d-2))，最高频不变，最低频正好缩小 s 倍（YaRN 附录 A.2）
b_new = 10000.0 * s ** (d_h / (d_h - 2))
th_ntk = rope_freqs(d_h, b_new)
assert np.isclose(th_ntk[0], theta[0])                       # 高频保持
assert np.isclose(th_ntk[-1], theta[-1] / s)                 # 最低频等于线性插值

# 7) YaRN 的 NTK-by-parts：r = L/λ 是训练长度内转了几圈。r < α 完全按 PI 插值，r > β 不动
alpha, beta = 1, 32                                          # 论文给 Llama 系列的取值
r = L / lam
gamma = np.clip((r - alpha) / (beta - alpha), 0, 1)
th_yarn = (1 - gamma) * theta / s + gamma * theta
assert np.isclose(th_yarn[0], theta[0])                      # 高频（转很多圈）不插值
assert np.isclose(th_yarn[-1], theta[-1] / s)                # 低频（转不满一圈）全插值
# 注意力温度：sqrt(1/t) = 0.1·ln(s) + 1，s = 8 时约 1.208（论文式 23）
assert round(0.1 * np.log(8) + 1, 3) == 1.208

# 8) ALiBi：不旋转，打分加 -m·(i - j)。8 个头的斜率是 1/2, 1/4, ..., 1/256
n_heads = 8
slopes = 2.0 ** (-8 * np.arange(1, n_heads + 1) / n_heads)
assert np.allclose(slopes, [1 / 2 ** i for i in range(1, 9)])
i = 10
bias = -slopes[:, None] * (i - np.arange(i + 1))             # (头, j=0..i)
assert np.all(bias[:, -1] == 0) and np.all(np.diff(bias, axis=1) > 0)   # 越近惩罚越小
```

## 5 Transformer 块：归一化、FFN、参数与 FLOPs

### 5.1 一个块的结构：Pre-LN 和 Post-LN

解码器由 L 个相同的块堆成。每个块有两个子层：注意力和 FFN（前馈网络），每个子层外面包一个残差连接。区别在归一化放在哪里：

```text
Post-LN（原始 Transformer）：  h = LN(h + Sublayer(h))
Pre-LN（GPT-2 起的主流）：     h = h + Sublayer(LN(h))         最后一个块之后再加一个 LN
```

原论文写的是 `LayerNorm(x + Sublayer(x))`，即 Post-LN。[Xiong 等，2002.04745](https://arxiv.org/abs/2002.04745) 用平均场理论证明：初始化时，Post-LN 靠近输出层的参数梯度的期望很大，直接用大学习率训练不稳定，所以必须有学习率 warm-up；Pre-LN 初始化时梯度表现良好，论文实验里去掉 warm-up 也能达到可比的效果，训练时间和调参都更少。

直观的原因在残差路径上。Pre-LN 展开后：

```text
h_L = h_0 + Σ_{l=1..L} Sublayer_l(LN(h_{l−1}))
```

输入 h_0 经过一条恒等路径直通到最后一层，梯度也能沿这条路径直接回传。Post-LN 每一层都对残差和做一次归一化，恒等路径被 L 次归一化打断。Pre-LN 的代价是残差流上没有归一化，它的范数随深度增长，深层子层的贡献相对变小。所以最后要再加一个 LN，有些模型还会调整初始化或加额外的归一化。

现在的主流开源模型（Llama、Qwen 等）都用 Pre-LN，归一化层换成 RMSNorm。Hugging Face 的 Llama 实现里，每层有 `input_layernorm`（注意力前）和 `post_attention_layernorm`（FFN 前），两个都作用在子层输入上，名字里的 post 指“注意力之后”，不是 Post-LN。

下图用 Llama 3 8B 的配置把一个块展开（数字的推导见 5.5 节和第 9 节）：

![Llama 3 8B 解码器一层的数据流：输入经 128,256 × 4096 的嵌入进入 32 个相同的块；每块是 Pre-LN 结构，残差流形状始终为 T × 4096，先经 RMSNorm、Q/K/V 投影（Q 32 头、K/V 8 头，每头 128 维）、带 RoPE 和因果 mask 的注意力和 W_O 加回残差，再经 RMSNorm、gate/up 投影展宽到 14336、SiLU 门控和 W_down 加回残差；注意力每层 2.5d²、FFN 10.5d²，最后经 RMSNorm 和输出头得到 logits](assets/transformer-layer.svg)

### 5.2 RMSNorm

LayerNorm 对每个 token 的 d 维向量减均值、除标准差，再乘增益 g、加偏置 b：

```text
LayerNorm(x) = (x − μ) / √(σ² + ε) ⊙ g + b         μ、σ² 是 x 在 d 维上的均值和方差
RMSNorm(x)   = x / √(mean(x²) + ε) ⊙ g              没有减均值，没有偏置
```

[Zhang 和 Sennrich，1910.07467](https://arxiv.org/abs/1910.07467) 用均方根归一化代替减均值和除标准差。在输入均值为零、增益和 ε 相同且 LayerNorm 偏置为零时，两式相等。若忽略 ε，给非零输入乘以任意正标量，RMSNorm 的分子和分母会按同一比例变化。若 ε 与均方值相近，这个性质只能近似成立。

以 `LlamaRMSNorm` 为例，计算均方值时可以先将 BF16 输入转成 float32，归一化后再转回输入精度。这里计算的是 `mean(x²)`，当 x 的均值不为零时，它与方差相差 `mean(x)²`。

### 5.3 SwiGLU

原始 Transformer 的 FFN 是两个矩阵加一个激活：

```text
FFN(x)    = ReLU(x W_1) W_2                         W_1: d × d_ff，W_2: d_ff × d，d_ff = 4d
FFN_SwiGLU(x) = (SiLU(x W_gate) ⊙ x W_up) W_down     SiLU(z) = z · sigmoid(z)
```

SwiGLU 出自 [Shazeer，2002.05202](https://arxiv.org/abs/2002.05202)。gate 分支经过 SiLU 后逐元素乘 up 分支，相当于让网络自己学一个“门”。它有三个矩阵，为了和两矩阵 FFN 的参数量、计算量对齐，论文把 d_ff 缩小到原来的 2/3。论文实验里 d_ff 从 3072 改成 2048，GEGLU 和 SwiGLU 的困惑度最好。

Llama 3 的 d_ff 就是这么来的：4d = 16384，取 2/3 得 10922，乘 `ffn_dim_multiplier` = 1.3 得 14198，向上取整到 `multiple_of` = 1024 的倍数，得 14336（Meta `llama-models` 仓库里的计算方式，第 5.7 节代码复现）。

### 5.4 实现：归一化、SwiGLU、Pre-LN 和 Post-LN

先比较整体缩放和整体平移，再把向量缩到 ε 不可忽略的范围。例子还核对了 SwiGLU 对齐参数量时需要的宽度，并用 48 个随机块观察 Pre-LN 和 Post-LN 的残差范数。

```python
import numpy as np

rng = np.random.default_rng(0)
d = 64

def layernorm(x, g, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g

def rmsnorm(x, g, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g      # 不减均值，没有偏置

g = rng.uniform(0.5, 1.5, d)
x = rng.standard_normal(d) * 3 + 2

# 正比例缩放下，若均方值远大于 eps，两种归一化近似保持不变。
assert np.allclose(layernorm(5 * x, g), layernorm(x, g))
assert np.allclose(rmsnorm(5 * x, g), rmsnorm(x, g))
assert np.allclose(layernorm(x + 7, g), layernorm(x, g))
assert not np.allclose(rmsnorm(x + 7, g), rmsnorm(x, g))
# 均值为 0 时两者相同：RMSNorm 去掉的只是“减均值”这一步
x0 = x - x.mean()
assert np.allclose(layernorm(x0, g, eps=0), rmsnorm(x0, g, eps=0))
tiny = x * 1e-5
assert not np.allclose(rmsnorm(tiny, g), rmsnorm(5 * tiny, g))
assert np.allclose(rmsnorm(tiny, g, eps=0), rmsnorm(5 * tiny, g, eps=0))
# 参数：LayerNorm 有增益和偏置 2d 个，RMSNorm（Llama 式实现）只有增益 d 个

# 2) SwiGLU：gate 分支过 SiLU 后逐元素乘 up 分支，再过 down。三个矩阵
def silu(z):
    return z / (1 + np.exp(-z))
d_ff = 172
W_gate, W_up = rng.standard_normal((d, d_ff)) * 0.1, rng.standard_normal((d, d_ff)) * 0.1
W_down = rng.standard_normal((d_ff, d)) * 0.1
y = (silu(x @ W_gate) * (x @ W_up)) @ W_down
assert y.shape == (d,)
# 宽度取 2/3·4d 时，三矩阵 SwiGLU 和 d_ff = 4d 的两矩阵 FFN 参数量相同
assert 3 * d * (2 * 4 * d // 3) <= 2 * d * 4 * d < 3 * d * (2 * 4 * d // 3 + 1)

# 3) Pre-LN 和 Post-LN：同样 48 个随机初始化的残差块
L = 48
Ws = [rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(L)]
ones = np.ones(d)
def f(h, W):                                                            # 一个简化的子层
    return np.tanh(h @ W)

def post_ln(h):
    norms = []
    for W in Ws:
        h = layernorm(h + f(h, W), ones)                               # 残差之后归一化
        norms.append(np.linalg.norm(h))
    return h, norms

def pre_ln(h):
    norms = []
    for W in Ws:
        h = h + f(layernorm(h, ones), W)                               # 只归一化子层的输入
        norms.append(np.linalg.norm(h))
    return layernorm(h, ones), norms                                    # 最后要再归一化一次

h0 = rng.standard_normal(d)
_, n_post = post_ln(h0)
_, n_pre = pre_ln(h0)
# Post-LN：每块之后范数都被拉回 √d；Pre-LN：残差流上没有归一化，范数随深度增长
assert np.allclose(n_post, np.sqrt(d), rtol=1e-3)
assert n_pre[-1] > 3 * n_pre[0]
# 恒等路径：Pre-LN 里第 l 块的输出 = 输入 + Σ 各块子层输出，输入经残差直通到最后一层。
# 把所有子层置 0 时，Pre-LN 的残差流原样保留输入；Post-LN 每层都做一次 LN，输入被反复改写
Ws_saved = list(Ws)
Ws[:] = [np.zeros((d, d))] * L
h_pre = h0.copy()
for W in Ws:
    h_pre = h_pre + f(layernorm(h_pre, ones), W)
assert np.allclose(h_pre, h0)
assert not np.allclose(post_ln(h0)[0], h0)
Ws[:] = Ws_saved
```

### 5.5 参数量估算：每层约 12d²

Kaplan 等（[2001.08361](https://arxiv.org/abs/2001.08361)）式 2.1 给出的经典估算，前提是 MHA、两矩阵 FFN、d_attn = d、d_ff = 4d，不算偏置和归一化：

```text
注意力：W_Q、W_K、W_V、W_O 各 d × d              4d²
FFN：   W_1 是 d × 4d，W_2 是 4d × d             8d²
每层                                            12d²
非嵌入参数 N ≈ 12 · L · d²
```

嵌入（V × d）和位置嵌入不算进 N。Kaplan 发现不算嵌入时，loss 和 N 的幂律关系更干净。

现代模型要修正两处：

1. **GQA 让注意力变小**：W_K、W_V 只有 d × (n_kv·d_h)。Llama 3 8B 是 n_kv/n_h = 1/4，注意力 = (1 + 0.25 + 0.25 + 1)·d² = 2.5d²。
2. **SwiGLU 的宽度不是 4d**：三个矩阵共 3·d·d_ff。Llama 3 8B 的 d_ff = 14336 = 3.5d，FFN = 10.5d²。

合计 13d²，套 12d² 会低估约 8%。所以面试估算可以先说 12d²，再说明 GQA 和 SwiGLU 怎么改它。嵌入不能随手忽略：Llama 3 8B 的嵌入加输出头 1.05B，占总参数 13%。

### 5.6 FLOPs 估算：每 token 前向约 2N，训练约 6N

**前向 2N**。矩阵乘 y = xW，W 是 m × n，每个输出元素是 m 次乘加，共 m·n 次乘加。每次乘加记 2 次浮点运算（一次乘，一次加），所以每个参数每个 token 贡献 2 FLOPs。线性层合起来是 2N。

**注意力的额外项**。打分 q·kᵀ 和加权 Σ a_j v_j 不涉及参数，不在 N 里。位置 t 的一个头对 t 个键打分是 t·d_h 次乘加，加权求和也是 t·d_h 次乘加。所有头、所有层合计 4·L·d_attn·t FLOPs。Kaplan 的式 2.2 是 C_forward ≈ 2N + 2·n_layer·n_ctx·d_attn，系数是 2 而不是 4。论文 Table 1 把它列为 “Attention: Mask” 一行。按位置求和可以对上这个数：因果 mask 下位置 t 只看 t 个键，Σ_t 4·L·d·t 摊到每个 token 正好是 2·L·d·T（第 9 节代码验证两个口径数值一致）。论文指出，d_model > n_ctx/12 时上下文项占比较小，所以训练算力估算里忽略了它。上下文很长时不能忽略：Llama 3 8B 在 8K 位置上，注意力约占每 token 前向的 22%（第 5.7 节代码，推导）。

**输入嵌入和输出头**。输入嵌入是查表，不做乘法；输出头是一次 d × V 的矩阵乘，要算 2·d·V。

**训练 6N**。反向传播要算两份梯度：对激活的梯度（往前传）和对权重的梯度（用于更新），各一次和前向同规模的矩阵乘，约是前向的 2 倍。所以训练每 token 约 2N + 4N = 6N，整个训练

```text
C ≈ 6 · N · D          D 是训练 token 数
```

Kaplan 用 C ≈ 6NBS（B 是批大小，S 是步数，BS 就是 D）。Chinchilla 论文附录 F 按每个操作精确计数，和 6ND 的比值在 0.99 到 1.10 之间，论文结论是差别很小、不影响分析。

**推理和训练的区别**：推理只有前向。Prefill T 个 token 约 2N·T 加注意力项；Decode 每步 2N 加注意力项，但每步要读一遍全部权重和 KV，瓶颈在带宽，见 [每步的计算量：有缓存和没缓存](../../inference/kv-cache-memory/README.md#22-每步的计算量有缓存和没缓存)。

### 5.7 实现：从 config 数参数量，和官方数字对上

下面的代码读 Llama 3 8B 和 Qwen2.5-7B 的 config.json 字段，按上面的公式数参数，assert 和 Hugging Face 上 safetensors 的参数总数一个不差；再复现 d_ff = 14336 的来历、12d² 和 13d² 的差别，以及 2N、6ND 的几个数字。Qwen2.5 的注意力有 QKV 偏置（模型卡写明），要算进去。

```python
# 原样摘自 Hugging Face config.json（2026-11 查阅），只保留估算要用的字段。
# Llama 3 8B 取自与官方权重同结构的镜像 unsloth/llama-3-8b（官方仓库需要登录）。
LLAMA3_8B = {"hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
             "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256,
             "tie_word_embeddings": False, "attention_bias": False}
QWEN25_7B = {"hidden_size": 3584, "intermediate_size": 18944, "num_hidden_layers": 28,
             "num_attention_heads": 28, "num_key_value_heads": 4, "vocab_size": 152064,
             "tie_word_embeddings": False, "attention_bias": True}   # 模型卡：Attention QKV bias
# Hugging Face API 里 safetensors 的 BF16 参数总数（2026-11 查阅）
OFFICIAL = {"llama3_8b": 8_030_261_248, "qwen25_7b": 7_615_616_512}


def count(c):
    d, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    nh, nk, ff = c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"]
    dh = d // nh
    attn = d * nh * dh + 2 * d * nk * dh + nh * dh * d                 # Wq, Wk, Wv, Wo
    if c["attention_bias"]:
        attn += nh * dh + 2 * nk * dh                                   # q、k、v 的偏置
    mlp = 3 * d * ff                                                    # SwiGLU：gate、up、down
    norms = 2 * d                                                       # 每层两个 RMSNorm 的增益
    body = L * (attn + mlp + norms) + d                                 # 加最后一个 RMSNorm
    emb = V * d * (1 if c["tie_word_embeddings"] else 2)                # 输入嵌入 + 输出头
    return body + emb, body, emb, attn, mlp


for name, c in [("llama3_8b", LLAMA3_8B), ("qwen25_7b", QWEN25_7B)]:
    total, body, emb, attn, mlp = count(c)
    print(f"{name}: 总 {total:,}，非嵌入 {body/1e9:.2f}B，嵌入 {emb/1e9:.2f}B，占 {emb/total:.1%}")
    assert total == OFFICIAL[name]                                      # 一个参数都不差

# 1) Llama 3 8B 的 FFN 宽度从 4d 推出来：取 2/3（三个矩阵代替两个），乘 1.3，向上取整到 1024 的倍数
d = 4096
h = int(2 * 4 * d / 3)
h = int(1.3 * h)
h = 1024 * ((h + 1024 - 1) // 1024)
assert h == LLAMA3_8B["intermediate_size"] == 14336

# 2) 经典估算“每层 12d²”的前提：MHA、两矩阵 FFN、d_ff = 4d → 4d²（注意力）+ 8d²（FFN）
d = 4096
assert 4 * d * d + 2 * d * (4 * d) == 12 * d * d
# 套到 Llama 3 8B：GQA 让注意力只有 2.5d²，SwiGLU 的 3·d·14336 = 10.5d²，合计 13d²
_, body, emb, attn, mlp = count(LLAMA3_8B)
assert attn == 2.5 * d * d and mlp == 10.5 * d * d
assert abs(32 * 12 * d * d / body - 0.92) < 0.01                       # 12d² 低估约 8%
assert abs(32 * 13 * d * d / body - 1) < 0.001
# 嵌入不能忽略：词表 128K 时嵌入加输出头约 1.05B，占总参数 13%
assert round(emb / 1e9, 2) == 1.05

# 3) 每 token 前向 FLOPs ≈ 2N（每个参数一次乘加）+ 注意力打分和加权 4·L·d_attn·T
#    输入嵌入是查表，不做乘法；输出头是一次 d×V 的矩阵乘，要算进去
total, body, emb, _, _ = count(LLAMA3_8B)
L, d_attn = 32, 4096
N_matmul = body + emb // 2                                             # 只算参与矩阵乘的参数
for T in [1, 8192]:
    F = 2 * N_matmul + 4 * L * d_attn * T
    print(f"T={T}: 每 token 前向 {F/1e9:.1f} GFLOPs，注意力占 {4*L*d_attn*T/F:.1%}")
assert round(2 * N_matmul / 1e9, 1) == 15.0                            # 约 2 × 7.5B
# 按这个式子，8K 上下文时注意力的打分和加权约占每 token 前向的 22%（推导）
F8k = 2 * N_matmul + 4 * L * d_attn * 8192
assert 0.22 < 4 * L * d_attn * 8192 / F8k < 0.23

# 4) 训练 C ≈ 6ND：前向 2N，反向约 2 倍。Chinchilla 70B × 1.4T，和 Gopher 的 5.76e23 同量级
C = 6 * 70e9 * 1.4e12
assert round(C / 1e23, 2) == 5.88 and abs(C / 5.76e23 - 1) < 0.03
# Llama 3 405B 用 15.6T token：6ND = 3.79e25，和技术报告给的 3.8e25 FLOPs 预算一致
assert round(6 * 405e9 * 15.6e12 / 1e25, 1) == 3.8
```

两个模型都对上了：Llama 3 8B 是 8,030,261,248，Qwen2.5-7B 是 7,615,616,512。Qwen2.5-7B 数出的非嵌入参数 6.53B，也和模型卡一致。数参数是验证 config 读法的好办法：漏掉偏置、搞错 head_dim、忘了输出头是否共享，都会差出一截。

## 6 解码策略

### 6.1 每一步从分布里选一个 token

模型每一步输出 V 个 logits z_1..z_V，softmax 后是词表上的概率分布。解码策略决定怎么从中选 token。

| 策略 | 做法 | 适合 | 代价 |
|---|---|---|---|
| 贪心 | 每步取概率最大的 token | 抽取、分类、工具参数 | 容易重复，缺少多样性 |
| Beam Search | 同时保留多个候选序列 | 翻译等输出较确定的任务 | 开放生成里容易变得平淡和重复 |
| 温度 | logits 除以 τ 再 softmax。τ 小于 1 分布变尖，大于 1 变平 | 调节随机程度 | τ 太高会出现不通顺的内容 |
| top-k | 只在概率最高的 k 个 token 里采样 | 截掉长尾 | k 固定，不随分布形状变化 |
| top-p（nucleus） | 只在累计概率达到 p 的最小集合里采样 | 开放生成 | 和温度一起调时效果不直观 |

### 6.2 温度

```text
p_i(τ) = exp(z_i / τ) / Σ_j exp(z_j / τ)
```

对于有限的 logits，τ = 1 给出原分布，τ 趋于无穷时各候选等概率。当 τ 从正数趋近 0，若有唯一最大值，其概率趋于 1。若有 r 个并列最大值，除以同一个正温度后它们仍然相等，极限概率各为 1/r。

公式不能直接代入 τ = 0。下面约定 0 表示贪心解码，分数并列时选索引最小者。因此，两个并列最大值在极小正温度下各有一半概率，在本例的贪心规则下则永远选前一个。复现实验还要记录并列处理规则和实际输入的 logits。

### 6.3 top-k 和 top-p

**top-k**：把概率排序，只保留前 k 个，重新归一化后采样。[Fan 等，1805.04833](https://arxiv.org/abs/1805.04833) 在故事生成里用 k = 10 的 top-k 采样，比束搜索效果好。

**top-p**（[Holtzman 等，1904.09751](https://arxiv.org/abs/1904.09751)）：把概率从大到小排序，取累计概率第一次达到 p 的最小前缀：

```text
V_p = 最小的集合，使 Σ_{i∈V_p} p_i ≥ p
p'_i = p_i / Σ_{j∈V_p} p_j    若 i ∈ V_p，否则 0
```

固定 p = 0.9，如果第一个候选就有 0.95 的概率，只需保留一个。若十个候选等概率，需要九个才能达到阈值。正温度缩放保留 logits 的相对排序，却会改变累积概率，因而可能改变进入 top-p 的候选数。

**组合顺序会改变采样结果。** 设三个候选原本的概率为 0.6、0.25、0.15，先取 top-k = 2。重新归一化后，第一个候选的概率为 0.6 / 0.85 ≈ 0.706，单独就能满足 top-p = 0.7。若直接在原分布算 top-p，再与 top-k 取交集，就会保留两个候选。对比不同实现时，要先对齐每个步骤用的是哪一份分布。

### 6.4 实现：温度、top-k、top-p

下面先用一维 logits 验证截断和并列处理，再用采样频率核对概率。批量输入的处理见[编程题参考实现](../../../coding/solutions/code-model-008.py)。

```python
import numpy as np

rng = np.random.default_rng(0)

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def filter_probs(logits, temperature=1.0, top_k=None, top_p=None):
    """输入为有限 logits 构成的一维数组，1 ≤ k ≤ 词表大小，0 < p ≤ 1。"""
    if temperature == 0:                              # 约定：温度 0 等于贪心
        p = np.zeros_like(logits); p[np.argmax(logits)] = 1.0
        return p
    p = softmax(logits / temperature)
    keep = np.ones_like(p, dtype=bool)
    if top_k is not None:
        keep &= p >= np.sort(p)[-top_k]               # 保留与第 k 名并列的候选
        p = np.where(keep, p, 0.0)
        p /= p.sum()                                  # top-p 基于截断后的分布
    if top_p is not None:
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(p[order])
        n = int(np.searchsorted(cum, top_p) + 1)      # 累计概率第一次 ≥ p 的最小前缀
        nucleus = np.zeros_like(keep); nucleus[order[:n]] = True
        keep &= nucleus
    p = np.where(keep, p, 0.0)
    return p / p.sum()

logits = np.log(np.array([0.50, 0.20, 0.15, 0.10, 0.04, 0.01]))   # 6 个 token，概率已知

# 1) 唯一最大值与并列最大值的零温极限不同
tied = np.array([1., 1., 0.])
assert np.allclose(filter_probs(tied, 0.01), [0.5, 0.5, 0.])
assert np.array_equal(filter_probs(tied, 0), [1., 0., 0.])
assert np.allclose(filter_probs(logits, 1.0), np.exp(logits))
assert filter_probs(logits, 0.1).max() > 0.99
assert np.ptp(filter_probs(logits, 100.0)) < 0.02
ent = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
assert ent(filter_probs(logits, 0.5)) < ent(filter_probs(logits, 1.0)) < ent(filter_probs(logits, 2.0))
assert all(np.argmax(filter_probs(logits, t)) == 0 for t in [0.1, 1, 10])

# 2) top-p = 0.8：0.50 + 0.20 = 0.70 < 0.8，再加 0.15 = 0.85 ≥ 0.8，保留 3 个
example = np.log([0.6, 0.25, 0.15])
assert np.count_nonzero(filter_probs(example, top_p=0.7)) == 2
assert np.array_equal(filter_probs(example, top_k=2, top_p=0.7), [1., 0., 0.])
p = filter_probs(logits, top_p=0.8)
assert (p > 0).sum() == 3 and np.allclose(p[:3], np.array([0.50, 0.20, 0.15]) / 0.85)
# top-k 的 k 固定，top-p 留下的个数随分布形状变：尖分布只留 1 个，平分布留很多
sharp = np.log(np.array([0.95, 0.02, 0.01, 0.01, 0.005, 0.005]))
flat = np.zeros(6)
assert (filter_probs(sharp, top_p=0.9) > 0).sum() == 1
assert (filter_probs(flat, top_p=0.9) > 0).sum() == 6
# 温度和 top-p 有交互：先升温，分布变平，同样的 p 会放进更多 token
assert (filter_probs(logits, 2.0, top_p=0.8) > 0).sum() > (filter_probs(logits, 1.0, top_p=0.8) > 0).sum()

# 3) 蒙特卡洛核对：按 filter_probs 采样 10 万次，经验频率和分布一致
p = filter_probs(logits, temperature=0.7, top_k=4, top_p=0.9)
draws = rng.choice(len(p), size=100_000, p=p)
freq = np.bincount(draws, minlength=len(p)) / len(draws)
assert np.abs(freq - p).max() < 0.01 and freq[4:].sum() == 0

# 4) 温度 0 也不确定的根源：浮点加法不满足结合律，归约顺序变了结果就变
a, b, c = np.float32(1e8), np.float32(1.0), np.float32(-1e8)
assert (a + b) + c == 0.0 and (a + c) + b == 1.0
# 同一组数按不同块数分段求和（模拟不同批大小下内核选了不同的归约切分）
x = rng.standard_normal(4096).astype(np.float32)
def chunked_sum(v, n_chunks):
    total = np.float32(0)
    for ch in np.array_split(v, n_chunks):
        s = np.float32(0)
        for e in ch:
            s = np.float32(s + e)
        total = np.float32(total + s)
    return total
sums = {float(chunked_sum(x, n)) for n in [1, 2, 4, 8, 16, 32, 64, 128, 256]}
assert len(sums) > 1                                   # 数学上相等，浮点上不等
# 两个 logit 只差 1 个 ulp（float32 在 3.0 附近的最小间隔约 2.4e-7）时，
# 把较小值提高两个 ulp，会反转两个候选的顺序
l1 = np.float32(3.0)
l2 = np.nextafter(l1, np.float32(4.0))
ulp = l2 - l1
assert 2e-7 < ulp < 3e-7
assert np.argmax([l1, l2]) == 1 and np.argmax([l1 + ulp + ulp, l2]) == 0
```

### 6.5 温度设为 0 为什么结果还会变

[Thinking Machines，Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)（2025-09）的分析分三层：

1. **浮点加法不满足结合律**。(a + b) + c 和 (a + c) + b 在浮点下可以不等。上面代码里 (1e8 + 1) − 1e8 = 0，而 (1e8 − 1e8) + 1 = 1。同一组数按不同方式分块求和，结果可以差几个 ulp（最小可表示间隔）。
2. **固定输入和批次可以排除一部分变化。** 博客所测前向实现中，固定批次后重复运行得到相同结果。换用其他后端时，还要检查归约顺序和所选算子是否确定。
3. **批大小可能改变归约顺序**。服务端的批大小随负载变化。矩阵乘、RMSNorm、注意力这三类涉及归约的内核，会按批大小选不同的切分和归约顺序。于是同一条请求的数值结果取决于它和谁拼在一批。当两个 token 的 logit 只差一个 ulp 时，舍入误差可能改变排序。贪心选择一旦不同，下一步的输入也随之改变。

博客的实验：Qwen3-235B-A22B-Instruct-2507，温度 0，同一个提示生成 1000 次、每次 1000 token。默认内核下有 80 种不同结果，第一次分叉出现在第 103 个 token；改用批不变的内核后，1000 次全部一致。代价是性能：博客报告的端到端测试里，默认 vLLM 26 秒，未优化的确定性版本 55 秒，改进注意力内核后 42 秒。

对 Agent 的启示：不要假设温度 0 就能复现。需要复现时，记录完整轨迹并回放，见 [Trace 与回放](../../services/tracing-replay/README.md)。

## 7 KV Cache 为什么存在，有多大

在增量解码中，模型每次只处理一个新位置。以生成代码 `return total + tax` 为例，前缀 `return total` 已经完成计算。假设下一步追加一个表示 ` +` 的 token，每一层只需为这个新位置计算 Q、K、V。新位置的 Q 与可见前缀和当前位置的 K 做注意力计算，再对相应的 V 加权求和。因果掩码使旧位置看不到新 token。模型、位置规则、前缀和可见范围都不变时，可以复用旧位置的 K 和 V。后续位置的计算用不到旧位置的 Q。

对每个位置，常规缓存保存每层、每个 KV 头的两条向量。若 K 与 V 头维度相同、精度相同，每个位置占用 `2 × 层数 × KV 头数 × 头维度 × 每元素字节数`。第 9 节用 Llama 3 8B 验证这一计算。批量服务还要考虑不同序列的实际长度、分页和前缀共享，见[从配置估算显存](../../inference/kv-cache-memory/README.md#32-实现从-config-估算显存)。

```mermaid
flowchart LR
    H[历史词元] --> K[历史 K 与 V]
    N[新位置] --> Q[新 Q]
    N --> V[新 K 与 V]
    K --> A[本轮查询可见的键值]
    V --> A
    Q --> R[注意力打分与加权]
    A --> R
    V --> C[追加到下一步的缓存]
    K --> C
```

缓存减掉的是历史位置的重复前向计算。在全注意力中，新位置仍需读取可见历史。前缀命中后追加相同数量的新词，若历史更长，注意力读取量仍会增加。具体计算见[长上下文推理](../../inference/long-context-serving/README.md)。

## 8 预训练目标与 Scaling Law

### 8.1 目标：下一个 token 预测

解码器模型最小化交叉熵：

```text
loss = −(1/T) Σ_t log p_θ(x_t | x_<t)
```

因果 mask 让一次前向同时得到所有位置的预测，T 个位置的 loss 一起算。对话数据做 SFT 时，通常只在助手回复上算 loss，系统提示和用户输入被 mask 掉（Llama 3 技术报告 4.1.3 节：在目标 token 上用标准交叉熵，mask 掉 prompt token 的 loss）。细节见 [对话模板、损失掩码和样本拼接](../../training/post-training-basics/README.md#3-sftchat-templateloss-mask-与-packing)。

#### 从损失到参数更新

对一个有效位置，记输出分数为 $z$，正确类别为 $y$。交叉熵可以改写成 $L=\log\sum_j e^{z_j}-z_y$。对第 $i$ 个分数求导，第一项给出 softmax 概率 $p_i$，第二项只在 $i=y$ 时贡献 $-1$。因此梯度是 $p_i-\mathbf{1}[i=y]$。同一位置各类的梯度之和为零，这与所有分数同时平移不改变概率相符。

若输出层为 $z=Wh$，第 $i$ 行权重的梯度就是 $(p_i-\mathbf{1}[i=y])h^T$。对 $N$ 个有效位置的平均损失，先把这些外积求和再除以 $N$。这里的分母决定了每个 token 的贡献。把两个微批次各自的平均梯度再平均，只有在有效位置数相同等条件下才与合批等价。

```python
# 两个微批次在同一个参数分量上的梯度，忽略填充位置。
a, b = [1.0], [-1.0, -1.0, -1.0]
naive = (sum(a) / len(a) + sum(b) / len(b)) / 2
pooled = (sum(a) + sum(b)) / (len(a) + len(b))
assert naive == 0.0 and pooled == -0.5
```

如果目标是让每条序列具有相同权重，先按序列求平均反而可能符合目标。复现时要写清掩码、归一化单位和并行归约方式。梯度确定后，优化器才根据学习率和历史状态计算参数更新；[训练系统](../../training/training-systems/README.md)进一步说明这些状态的显存开销。

### 8.2 Kaplan：loss 随规模呈幂律下降

[Kaplan 等，2001.08361](https://arxiv.org/abs/2001.08361)，2020-01。主要结论（第 1.1 节）：

- loss 和非嵌入参数 N、数据量 D、训练算力 C 各自呈幂律关系，前提是另外两个不成为瓶颈：L(N) = (N_c/N)^α_N，α_N ≈ 0.076；L(D) 的 α_D ≈ 0.095；L(C_min) 的 α_C ≈ 0.050。趋势跨越六个数量级以上。
- 在合理范围内，loss 对宽深比等其他结构超参数依赖很弱。
- 过拟合的程度取决于 N^0.74/D：模型变大 8 倍，数据只需多约 5 倍就能避免损失。
- 大模型更省样本。给定算力时，最优做法是训练很大的模型，并在远没收敛时停止。
- 最优分配：N ∝ C_min^0.73，数据只按 D ∝ C^0.27 缓慢增长。算力乘 10，最优模型变大约 5 倍。

### 8.3 Chinchilla：参数和数据同比例增长

[Hoffmann 等，2203.15556](https://arxiv.org/abs/2203.15556)，2022-03。论文训练了 400 多个 70M 到 16B 的模型，用三种方法估计 N_opt ∝ C^a 和 D_opt ∝ C^b：

| 方法 | a | b |
|---|---|---|
| 1. 每个模型取训练曲线的最低包络 | 0.50 | 0.50 |
| 2. 等算力曲线（IsoFLOP profiles） | 0.49 | 0.51 |
| 3. 拟合参数化 loss | 0.46 | 0.54 |
| Kaplan 等（2020） | 0.73 | 0.27 |

结论：给定算力，参数量和训练 token 数应同比例增长，模型大一倍，数据也要多一倍。当时的大模型（大多约 300B token）普遍训练不足。验证实验：70B 的 Chinchilla 用 1.4T token 训练，和 280B 的 Gopher 用相同算力（5.76 × 10²³ FLOPs）。

方法 3 拟合的 loss 形式是

```text
L(N, D) = E + A / N^α + B / D^β         E = 1.69，A = 406.4，B = 410.7，α = 0.34，β = 0.28
```

E 是数据本身的熵，不可约；第二项是模型容量有限带来的损失；第三项是数据有限、训练没收敛带来的损失。

**从拟合式推出最优分配**（论文式 4）。约束 C = 6ND，代入 D = C/(6N)：

```text
L(N) = E + A·N^(−α) + B·(C/6)^(−β)·N^β
dL/d(ln N) = −α·A·N^(−α) + β·B·(C/6)^(−β)·N^β = 0
→ N_opt = G · (C/6)^(β/(α+β))，  D_opt = G⁻¹ · (C/6)^(α/(α+β))，  G = (αA / (βB))^(1/(α+β))
```

所以 a = β/(α+β)，b = α/(α+β)。用正文里的 α = 0.34、β = 0.28 代入，得 a = 0.45，和 Table 2 的 0.46 差 0.01，Gopher 算力下的最优模型约 32B，而论文说约 40B。[Besiroglu 等，2404.10102](https://arxiv.org/abs/2404.10102) 的复现指出，论文 TeX 源码注释里未取整的值是 α = 0.3392、β = 0.2849，取整对数据项的影响很大。代回未取整的值，a = 0.46、N_opt ≈ 40B，都对上了（第 8.5 节代码）。同一篇复现还认为方法 3 的置信区间窄得不合理，并且和方法 1、2 不一致。这说明拟合常数本身不稳，结论应该记“同比例增长”，不要记具体常数。

### 8.4 两篇结论为什么不同

Chinchilla 论文自己给出的主要原因：Kaplan 对所有模型用固定的训练 token 数和学习率调度。用一个按 130B token 设计的余弦调度，中途取出的 loss 会高估“按更短调度训练”的模型的 loss，从而低估了小模型多训数据的效果。Chinchilla 发现学习率调度的长度应大致和训练 token 数匹配。另外 Kaplan 的模型大多小于 100M 参数，Chinchilla 的大多大于 500M。

[Pearce 和 Song，2406.12907](https://arxiv.org/abs/2406.12907) 给出了另一个解释：Kaplan 只数非嵌入参数，又是在小规模上分析。小模型里嵌入参数占比高，只数非嵌入参数会让系数偏大。他们在 Kaplan 的条件下模拟 Chinchilla 的研究，得到局部系数 0.78，接近 Kaplan 的 0.73；改用总参数，得到 0.51，接近 Chinchilla 的 0.50。

**“每参数 20 token”**来自 1.4T ÷ 70B，是 Chinchilla 这一个实验的比例，不是定律。按拟合式，最优 D/N 随算力变化。实际训练还要考虑推理成本：模型要服务大量请求时，用更多数据训练更小的模型更划算。Llama 3 技术报告说，405B 旗舰模型接近其训练预算（3.8 × 10²⁵ FLOPs）下的计算最优规模，而小模型训练得远超计算最优，在相同推理预算下效果更好。8B 模型按 20 倍只需约 160B token，实际预训练语料约 15T token。

Scaling Law 拟合的是预训练 loss。loss 和下游任务指标的关系不一定平滑，要单独评测。

### 8.5 实现：用 Chinchilla 的拟合式求最优分配

下面的代码用论文式 10 的常数，在 C = 6ND 约束下求闭式最优解，并用数值扫描核对；再用未取整的常数复现 a = 0.46 和 40B；最后验证同样算力下 70B / 1.4T 的拟合 loss 低于 280B / 300B。

```python
import numpy as np

# Chinchilla Approach 3 的拟合（论文式 10）：L(N, D) = E + A/N^α + B/D^β
E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28

def loss(N, D):
    return E + A / N ** alpha + B / D ** beta

# 1) 在约束 C = 6ND 下求最优：代入 D = C/(6N)，对 log N 求导令其为 0，得到论文式 4
G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
a, b = beta / (alpha + beta), alpha / (alpha + beta)
def optimum(C):
    return G * (C / 6) ** a, (C / 6) ** b / G
assert round(a, 2) == 0.45 and round(b, 2) == 0.55   # 和 Table 2 的 0.46 / 0.54 差 0.01，原因见下

# 2) 数值核对：扫描 N，等算力线上 loss 的最小点和闭式一致
C = 5.76e23                                           # Gopher 的训练算力
Ns = np.logspace(9, 12, 20001)
best = Ns[np.argmin(loss(Ns, C / (6 * Ns)))]
N_opt, D_opt = optimum(C)
assert abs(best / N_opt - 1) < 0.01
# 用论文正文里四舍五入后的 α、β，算出约 32B；Besiroglu 等从论文 TeX 源码注释里找到
# 未取整的 α = 0.3392、β = 0.2849，代回去约 40B，和论文 Figure 4 说明的 40B 一致
assert 30e9 < N_opt < 34e9
alpha, beta = 0.3392, 0.2849
G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
a, b = beta / (alpha + beta), alpha / (alpha + beta)
N_opt, D_opt = optimum(C)
assert round(a, 2) == 0.46 and round(b, 2) == 0.54   # 和 Table 2 的 0.46 / 0.54 对上
assert round(N_opt / 1e9) == 40
print(f"Gopher 算力下 Approach 3 最优：N ≈ {N_opt/1e9:.0f}B, D ≈ {D_opt/1e12:.1f}T")

# 3) 同样的算力，280B 训 300B token（Gopher）不如 70B 训 1.4T token（Chinchilla）
C_gopher = 6 * 280e9 * 300e9
C_chin = 6 * 70e9 * 1.4e12
assert abs(C_gopher / C_chin - 1) < 0.15              # 6ND 口径下两者算力接近
assert loss(70e9, 1.4e12) < loss(280e9, 300e9)

# 4) 指数的含义：算力乘 10，最优 N 乘 10^a。Kaplan 的 0.73 下 N 涨 5.4 倍，Chinchilla 的 0.5 下涨 3.2 倍
assert round(10 ** 0.73, 1) == 5.4 and round(10 ** 0.5, 1) == 3.2
# “20 token / 参数”只是 1.4T / 70B，不是从拟合推出的常数：闭式下 D/N 随算力变化
r1 = optimum(1e22)[1] / optimum(1e22)[0]
r2 = optimum(1e25)[1] / optimum(1e25)[0]
assert 1.4e12 / 70e9 == 20 and r2 > r1
```

## 9 从 Llama 3 8B 的配置推算参数量和计算量

先用技术报告表 3 和 `config.json` 核对层数、隐藏维度和注意力头配置。参数量统计中，输入嵌入和输出投影是否共享权重会直接改变总数。

| 量 | 值 | 来源 |
|---|---|---|
| 层数 L | 32 | Table 3 |
| d / d_ff | 4096 / 14336 | Table 3 |
| 查询头 / KV 头 | 32 / 8 | Table 3 |
| 词表 V | 128,256（Table 3 写作 128,000；config 里多出的 256 个是特殊 token 位） | config.json |
| RoPE 底数 | 500,000 | Table 3 |

手算步骤：

1. **参数**。每层注意力 2.5d²，FFN 3·4096·14336 = 10.5d²，两个 RMSNorm 2d，合计 13d² + 2d。32 层约 6.98B。嵌入加输出头 2 × 128,256 × 4096 ≈ 1.05B。总数 8,030,261,248。
2. **每 token 前向**。2 ×（6.98B + 0.53B 输出头）≈ 15.0 GFLOPs。位置 8192 上再加注意力 4 × 32 × 4096 × 8192 ≈ 4.3 GFLOPs，合计约 19.3 GFLOPs。
3. **Prefill 8K token**。线性层 8192 × 15.0 GFLOPs ≈ 123 TFLOPs；注意力按因果 mask 平均每个位置看一半，约 18 TFLOPs；合计约 141 TFLOPs。注意力约占 12%。
4. **KV Cache**。2 × 32 × 8 × 128 × 2 字节 = 128 KiB / token，8K 上下文 1 GiB。
5. **Tokenizer**。每 token 3.94 个英文字符，8K token 约 3.2 万个字符；用 Llama 2 的 tokenizer 约 2.6 万个。
6. **注意力缩放**。d_h = 128，不缩放时打分的标准差约 11.3。
7. **RoPE**。最高频一对波长 6.3 个 token，最低频一对约 250 万个 token。
8. **训练算力**。按“20 token / 参数”是 161B token，6ND ≈ 7.7 × 10²¹ FLOPs。实际预训练语料约 15T token，是这个数的近百倍，这正是第 8.4 节说的“为推理成本多训数据”。

```python
import math

# Llama 3 8B（技术报告 Table 3 与 config.json）：32 层，d = 4096，32 个查询头，8 个 KV 头，
# FFN 宽 14336，词表 128,256，RoPE 底数 500,000，输入嵌入和输出头不共享
L, d, n_h, n_kv, d_ff, V, base = 32, 4096, 32, 8, 14336, 128_256, 500_000.0
d_h = d // n_h

# (a) 参数：每层 13d²，非嵌入 6.98B；嵌入 + 输出头 1.05B；总数 8,030,261,248
per_layer = d * d + 2 * d * n_kv * d_h + d * d + 3 * d * d_ff + 2 * d
body = L * per_layer + d
emb = 2 * V * d
assert body + emb == 8_030_261_248
assert per_layer - 2 * d == 13 * d * d

# (b) 一个 token 的前向 FLOPs：2 ×（非嵌入 + 输出头）+ 注意力 4·L·d·T
f_linear = 2 * (body + V * d)
f_attn = lambda T: 4 * L * n_h * d_h * T
assert round(f_linear / 1e9, 1) == 15.0
assert round((f_linear + f_attn(8192)) / 1e9, 1) == 19.3

# (c) Prefill 8K token：线性层 8192 × 15 GFLOPs；因果注意力平均每个位置看 T/2 个键
T = 8192
prefill = T * f_linear + sum(f_attn(t + 1) for t in range(T))
assert round(prefill / 1e12) == 141                     # 约 141 TFLOPs
assert 0.11 < sum(f_attn(t + 1) for t in range(T)) / prefill < 0.13
# 摊到每个 token：注意力平均 ≈ 2·L·d·T，和 Kaplan 式 2.2 里的上下文项 2·n_layer·n_ctx·d_attn 数值一致
attn_avg = sum(f_attn(t + 1) for t in range(T)) / T
assert abs(attn_avg / (2 * L * d * T) - 1) < 1e-3

# (d) KV Cache：2 × 32 × 8 × 128 × 2 字节 = 128 KiB / token，8K 上下文 1 GiB
kv = 2 * L * n_kv * d_h * 2
assert kv == 128 * 1024 and kv * 8192 == 2 ** 30

# (e) 8K token 大约是多少英文：Llama 3 tokenizer 每 token 3.94 字符，Llama 2 是 3.17
assert round(8192 * 3.94) == 32_276 and round(8192 * 3.17) == 25_969
assert round(3.94 / 3.17 - 1, 3) == 0.243               # 同样的上下文多装约 24% 文本

# (f) 注意力缩放：d_h = 128，未缩放的打分标准差约 √128 ≈ 11.3（分量方差 1 的假设下）
assert round(math.sqrt(d_h), 1) == 11.3

# (g) RoPE：最高频一对每个位置转 1 弧度（波长 6.3 个 token），最低频一对波长约 250 万个 token
theta = [base ** (-2 * i / d_h) for i in range(d_h // 2)]
lam = [2 * math.pi / t for t in theta]
assert round(lam[0], 1) == 6.3 and 2.4e6 < lam[-1] < 2.6e6

# (h) 训练：按“每参数 20 token”，8B 的计算最优数据量是 160B token，6ND ≈ 7.7e21 FLOPs。
#     Llama 3 的预训练语料约 15T token，技术报告说小模型训练得远超计算最优
N = (body + emb)
assert round(20 * N / 1e9) == 161
assert round(6 * N * 20 * N / 1e21, 1) == 7.7
print(f"前向 {f_linear/1e9:.1f} GFLOPs/token，Prefill 8K {prefill/1e12:.0f} TFLOPs，KV {kv//1024} KiB/token")
```

## 10 定位批量推理与单条推理的输出差异

同一条输入单独生成和成批生成时，若输出不一致，可以沿着输入 ID、位置编号、注意力可见范围、输出分数和采样选择逐段比较。先找第一个分歧点，避免把模板错误归因于解码随机性。

**1. 按字数估 token，或者用别的模型的 tokenizer 估**

- 现象：上下文预算算好了，线上仍然报超长；同一段中文换了模型，费用差了一截。
- 原因：token 数取决于 tokenizer 的训练语料和词表大小。字节级 BPE 下，没学到合并的汉字一个要 3 个 token；学到了则一个词一个 token。
- 排查：用目标模型自己的 tokenizer 对真实样本统计“字符 / token”比，按语种、按内容类型（代码、JSON、自然语言）分别统计。
- 处理：预算按实测比例并留余量；截断按 token 截，截完检查是否切在多字节字符中间。

**2. 特殊 token 和 chat template 不匹配**

- 现象：模型不停输出、不调用工具，或者把工具结果当成用户的话来回应。
- 原因：角色分隔符、结束符、工具调用标记是训练时的约定。手工拼 prompt 时漏了结束符、用错了模板版本，或者把特殊 token 的字面字符串当普通文本分词，模型看到的就是训练时没见过的序列。
- 排查：打印最终送进模型的 token id，和官方模板（如 `apply_chat_template` 的输出）逐个比对；确认结束符 id 在推理框架的停止条件里。
- 处理：用模型自带的模板生成 prompt，不手工拼；用户输入里的特殊 token 字面量要转义。

**3. 训练不足的 token（glitch token）**

- 现象：某些罕见字符串让模型输出乱码、复读或者完全答非所问。
- 原因：tokenizer 和模型分开训练，词表里有些 token 在模型训练数据里几乎没出现，嵌入没被训练好（第 2.5 节）。
- 排查：Land 和 Bartolo 的思路是看嵌入的统计特征，例如输出头里某些行和“未使用 token”的行很接近。业务里更直接的做法是对出问题的输入逐 token 二分定位。
- 处理：输入侧做规范化或过滤；训练自己的模型时，tokenizer 的语料要和模型的训练数据同分布。

**4. 注意力里用低精度做 softmax**

- 现象：长上下文时输出质量下降，或者出现 NaN；FP16 下比 BF16 更容易出问题。
- 原因：打分很大时 exp 溢出；softmax 的求和在半精度下累积误差大。所以实现都先减最大值，并在 float32 下算 softmax。Hugging Face 的 Llama eager 实现里就是 `softmax(..., dtype=torch.float32)` 再转回原精度。
- 排查：检查自己写的注意力是否减了最大值、softmax 精度是多少；对比 float32 参考实现的输出。
- 处理：softmax 和 RMSNorm 的统计量用 float32；用经过验证的注意力 kernel。

**5. 因果 mask 和填充 mask 写错**

- 现象：训练 loss 低得反常（偷看了答案）；或者同一条 prompt 单独跑和放进 batch 跑结果不同。
- 原因：mask 的方向写反（`triu` 和 `tril`、k = 0 和 k = 1）；左填充时填充位置没被 mask 掉，或者位置下标没有按每条序列的真实起点算；packing 多个文档进一条序列时没有加文档间 mask。Llama 3 技术报告提到，他们用了阻止同一序列内不同文档互相注意的 mask，在超长序列的继续预训练里很重要。
- 排查：第 3.6 节的测试：改最后一个 token，前面位置的输出必须不变；单条和 batch 的 logits 逐元素比。
- 处理：mask 和位置下标写成单元测试，每次改注意力代码都跑。

**6. RoPE 的配对方式和权重排列不一致**

- 现象：从原始权重转换来的模型能跑，但输出是乱的；或者自己实现的 RoPE 和框架的结果对不上。
- 原因：原论文是相邻两维配对，Hugging Face Llama 是前后两半配对（`rotate_half`）。两种写法需要不同的 W_Q、W_K 列排列，转换脚本里做了 `permute`。混用就等于把位置信息加错了维度。
- 排查：拿一个小 q、k，用两种实现分别算 ⟨R(m)q, R(n)k⟩，确认在同一套权重排列下一致。
- 处理：只用一种约定，并在权重转换处写明。

**7. 长度扩展配置和训练时不一致**

- 现象：模型标称 128K，超过某个长度后困惑度陡增或开始胡言乱语；或者短文本上反而变差。
- 原因：`rope_scaling` 的类型、倍数、`original_max_position_embeddings` 和模型实际训练时的设置不一致；或者推理框架不支持某种 scaling，静默忽略了。YaRN 的温度、NTK 的底数都要和微调时相同。
- 排查：读 config 里的 `rope_theta` 和 `rope_scaling`，和模型卡对照；在不同长度上测困惑度和大海捞针，看拐点在哪。
- 处理：按模型卡设置；只在需要长上下文时开启扩展，部分框架的静态缩放会影响短文本。

**8. 参数量或 FLOPs 估算漏项**

- 现象：估出来的参数和模型卡差几个百分点到十几个百分点；MFU（实际算力利用率）算出来大于 100% 或低得离谱。
- 原因：用了 12d² 但模型是 GQA + SwiGLU（Llama 3 8B 差 8%）；忘了嵌入和输出头（占 13%）；忘了 QKV 偏置；输入输出嵌入是否共享看错；长上下文训练时忽略了注意力项（8K 时约占前向的 22%）。
- 排查：照第 5.7 节，从 config 数出参数和官方数字对到个位。
- 处理：参数按 config 精确数；FLOPs 用 6N 加注意力项，并说明 N 是否含嵌入。

**9. 采样参数的边界**

- 现象：温度设成 0.001 结果和贪心不一样；top-p 设成 0 报错或只输出一个 token；不同框架同样的参数输出风格不同。
- 原因：正温度接近 0 时，若两个最大值十分接近，较小者仍有机会被采到。某些实现还限制了最小正温度，对温度 0 另走贪心分支；温度、top-k、top-p、重复惩罚的应用顺序在不同框架里可能不同；top-p 的“累计到 p”是含还是不含边界那个 token，实现可能不同。
- 排查：读所用框架的采样代码，确认处理器的顺序和边界；对同一组 logits 离线算出过滤后的分布。
- 处理：需要确定输出时直接用贪心模式，不靠极小温度；跨框架迁移时重新调参。

**10. 把温度 0 当作可复现**

- 现象：同一请求温度 0 跑几次，结果在中途开始分叉；离线复现不了线上的失败。
- 原因：服务端批大小随负载变化，归约顺序变了，logit 的最后几位变了，接近并列的 token 被翻转（第 6.5 节）。
- 排查：同一请求在空闲时和高负载时各跑多次，比较第一次分叉的位置。
- 处理：Agent 记录完整轨迹并回放工具结果；确实需要逐位确定时，用批不变的内核，接受性能代价。

## 11 分词、网络结构与解码策略的选择

### 11.1 分词方案

| 方案 | 初始符号 | 训练 | 编码 | 适合 |
|---|---|---|---|---|
| BPE（字符级起点） | 字符 + 词尾符号 | 反复合并最高频相邻对 | 按合并顺序（rank）合并 | 有空格分词的语言 |
| 字节级 BPE | 256 个字节 | 同上，通常先用正则预切分 | 同上 | 通用，任何输入都能编码 |
| SentencePiece | 原始句子里的字符，空格也是字符 | BPE 或 Unigram | 同训练算法 | 中文、日文等不依赖空格的语言 |

### 11.2 注意力结构

| 结构 | 每层注意力参数 | 每 token 每层 KV 元素 | 什么时候选 |
|---|---|---|---|
| MHA | 4d² | 2d | 老模型；新模型基本不选 |
| GQA | (2 + 2n_kv/n_h)·d² | 2·n_kv·d_h | 默认选择，生态和 kernel 支持最好 |
| MQA | ≈ 2d² | 2·d_h | 极端看重 Decode 速度，能接受质量风险 |
| MLA | 见 [MLA：缓存潜向量，用吸收避免展开](../../inference/kv-cache-memory/README.md#43-mla缓存潜向量用吸收避免展开) | 潜向量 + 解耦 RoPE 键 | 长上下文、大并发，引擎要有 MLA kernel |
| 线性注意力（单独用） | Q、K、V、O 投影，外加门控和 β 的小投影 | 0；每层一个固定大小的状态 d_v × d_k（每头） | 很少单独用：精确检索弱 |
| 混合线性层（Qwen3-Next、Kimi Linear、MiniMax-01） | 按层混合，见第 3.8 节 | 只有全注意力层随 T 增长，长序列时约为占比 × 全注意力 | 超长上下文、高并发；引擎要支持状态缓存 |
| 稀疏注意力（DSA） | 主注意力不变，另加小索引器 | 与底座相同（DSA 建在 MLA 上），不省显存 | 长上下文下省计算和读取量；需要专门训练索引器 |

### 11.3 位置编码与长度扩展

| 方法 | 改什么 | 高频维度 | 低频维度 | 需要微调 |
|---|---|---|---|---|
| 直接外推 | 不改 | 不变 | 出现训练外的角度 | — |
| PI | 位置 m → m/s | 压小 s 倍，近邻难分辨 | 压小 s 倍 | 需要，论文 1000 步 |
| NTK-aware | 底数 b → b·s^(d_h/(d_h−2)) | 基本不变 | 最低频压小 s 倍 | 不微调时比 PI 好；微调后不如 PI（YaRN 附录 A.2） |
| YaRN | 按 r = L/λ 分段插值 + 注意力温度 | 不变（r > β） | 按 PI 插值（r < α） | 少量，论文 400 步 |
| ALiBi | 打分加 −m·距离 | 无旋转 | 无旋转 | 训练时就要用 |
| 预训练加大底数 | base 调大（Llama 3 用 500,000） | 不变 | 波长更长 | 在预训练里完成 |

### 11.4 归一化与 FFN

| 选项 | 优点 | 代价 | 现状 |
|---|---|---|---|
| Post-LN | 每层输出尺度固定 | 初始化时输出层附近梯度大，需要 warm-up | 原始 Transformer、BERT |
| Pre-LN | 恒等路径直通，训练稳定 | 残差流范数随深度增长，要加最终 LN | 主流 |
| LayerNorm | 平移和缩放都不变 | 多一次归约，多一组偏置 | 较早的模型 |
| RMSNorm | 少一次归约，论文报告提速 7% 到 64% | 不对平移不变 | Llama、Qwen 等 |
| ReLU/GELU FFN（d_ff = 4d） | 简单 | — | 较早的模型 |
| SwiGLU（d_ff ≈ 8d/3） | 同参数量下困惑度更好（Shazeer 2020） | 三个矩阵，宽度要凑整 | 主流 |

### 11.5 解码参数怎么选

| 场景 | 设置 | 理由 |
|---|---|---|
| 工具参数、抽取、分类 | 贪心，配合结构化输出约束 | 便于限制输出格式，但逐步取最大值不保证完整答案概率最高 |
| 开放生成、写作 | 温度 0.7 左右加 top-p 0.9 左右，按任务调 | 截掉长尾，保留多样性 |
| 多次采样投票、生成多个方案 | 温度较高 | 需要候选之间有差异 |
| 需要逐位复现 | 贪心 + 批不变内核，或者直接回放记录 | 温度 0 本身不保证复现 |

## 12 为什么最可能的第一个词会把答案带偏

在一个受限的自动补全任务中，允许输出 `A1`、`A2` 和 `B`。它们是三个完整标识，生成后还必须输出结束符。这里只比较生成概率，不假设概率最高的标识一定符合业务事实。对任一候选，完整生成概率等于沿途各次条件概率与结束概率的乘积。

| 生成位置 | 当前前缀 | 下一步的条件分布 |
|---|---|---|
| 1 | 空 | `A` 为 0.6，`B` 为 0.4 |
| 2 | `A` | `1` 和 `2` 各为 0.5 |
| 2 | `B` | 结束为 1 |
| 3 | `A1` 或 `A2` | 结束为 1 |

贪心解码第一步选 `A`，第二步无论怎样处理并列，完整概率都只有 0.3。枚举三个合法结果则可以找到概率 0.4 的 `B`。用对数相加实现该计算，可以避免长序列中大量小概率连乘造成下溢。

```python
from math import log, exp, isclose

branches = {"": {"A": .6, "B": .4}, "A": {"1": .5, "2": .5},
            "A1": {"end": 1.}, "A2": {"end": 1.}, "B": {"end": 1.}}

def score(name):
    prefix, total = "", 0.
    for token in [*name, "end"]:
        total += log(branches[prefix][token])
        prefix += token
    return total

names = ["A1", "A2", "B"]
assert max(branches[""], key=branches[""].get) == "A"
assert max(names, key=score) == "B"
assert isclose(sum(exp(score(n)) for n in names), 1.)
# 允许 B 后继续生成 X。B 本身要在此处结束，才是合法答案之一。
branches["B"] = {"end": .5, "X": .5}
assert isclose(exp(score("B")), .2)
assert score("A1") > score("B")
assert isclose(sum(exp(score(n)) for n in names), .8)
```

第二次计算中，剩余 0.2 的质量落在以 `BX` 开头的输出上。若丢掉结束符，仍会把 `B` 的前缀概率 0.4 当作完整答案概率。三选一任务可以把三个合法答案的概率除以 0.8，得到条件于合法集合的分布。它不同于每一步先删除非法 token 再归一化。后一种做法在 `B` 后只允许结束，保持了分支概率 0.4，甚至可能改变最优候选。

实际分词时，先把输入和候选放进同一份生成模板，检查分界处有没有跨段合并，再计算候选标签的对数概率。比较完整标签的生成概率时，应把各步的对数概率相加。改成每个 token 的平均分，就改变了优化目标。若多个标签指向同一类别，还应把这些互斥输出的概率相加，再比较类别概率。

## 资料

论文：

- Sennrich 等，[Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)，arXiv 1508.07909，2015-08（3.2 节 BPE 算法与 Algorithm 1）
- Kudo、Richardson，[SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226)，arXiv 1808.06226，2018-08
- Land、Bartolo，[Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models](https://arxiv.org/abs/2405.05417)，arXiv 2405.05417，2024-05
- Vaswani 等，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)，arXiv 1706.03762，2017-06（3.2.1 节脚注 4 的方差推导，3.2.2 节多头）
- Shazeer，[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)，arXiv 1911.02150，2019-11
- Ainslie 等，[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)，arXiv 2305.13245，2023-05
- DeepSeek-AI，[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)，arXiv 2405.04434，2024-05
- Yang、Kautz、Hatamizadeh，[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)，arXiv 2412.06464，2024-12，ICLR 2025（第 2.1、2.2 节 Mamba2 与 DeltaNet，第 3.1 节式 (10)），2026-12 查阅
- Kimi Team，[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)，arXiv 2510.26692，2025-10（第 3 节式 (1) KDA，第 4 节 3:1 混合与 NoPE，第 5.2 节 Table 1 比例消融，摘要的 75% 与 6 倍），2026-12 查阅
- MiniMax，[MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313)，arXiv 2501.08313，2025-01（第 2 节架构，第 2.2.1 节 lightning attention 与 Algorithm 1，第 2.2.2 节混合层），2026-12 查阅
- DeepSeek-AI，[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)，arXiv 2512.02556，2025-12（第 2.1 节式 (1) 闪电索引器与 top-k 选择，第 2.1.1 节两阶段训练，第 2.3 节复杂度），2026-12 查阅
- Su 等，[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)，arXiv 2104.09864，2021-04（3.2 节旋转推导，3.3 节长程衰减）
- Press 等，[Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)，arXiv 2108.12409，2021-08（第 3 节斜率）
- Chen 等，[Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)，arXiv 2306.15595，2023-06
- Peng 等，[YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)，arXiv 2309.00071，2023-08（3.2、3.3 节，附录 A.2 NTK-aware 底数推导，第 4 节训练设置）
- Xiong 等，[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)，arXiv 2002.04745，2020-02
- Zhang、Sennrich，[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)，arXiv 1910.07467，2019-10
- Shazeer，[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)，arXiv 2002.05202，2020-02
- Kaplan 等，[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)，arXiv 2001.08361，2020-01（1.1、1.2 节结论，2.1 节式 2.1、2.2 与 Table 1）
- Hoffmann 等，[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)，arXiv 2203.15556，2022-03（Table 2、式 4、式 10，附录 F 的 FLOPs 计数）
- Besiroglu 等，[Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102)，arXiv 2404.10102，2024-04
- Pearce、Song，[Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907)，arXiv 2406.12907，2024-06
- Fan 等，[Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833)，arXiv 1805.04833，2018-05（top-k 采样）
- Holtzman 等，[The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)，arXiv 1904.09751，2019-04
- Grattafiori 等（Meta Llama Team），[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)，arXiv 2407.21783，2024-07（3.2 节 Table 3 与词表，4.1.3 节 SFT loss mask）

博客、配置与源码：

- Thinking Machines Lab（Horace He 等），[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)，2025-09-10
- [unsloth/llama-3-8b config.json](https://huggingface.co/unsloth/llama-3-8b)（与 meta-llama/Meta-Llama-3-8B 同结构的公开镜像；官方仓库需登录，两者 Hugging Face API 的参数总数都是 8,030,261,248），2026-11 查阅
- Qwen 团队，[Qwen2.5-7B 模型卡与 config.json](https://huggingface.co/Qwen/Qwen2.5-7B)，2026-11 查阅
- Qwen 团队，[Qwen3-Next-80B-A3B-Instruct 模型卡与 config.json](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)（48 层布局、`full_attention_interval`、Gated DeltaNet 与 Gated Attention 的头数），2026-12 查阅
- Moonshot AI，[Kimi-Linear-48B-A3B-Instruct config.json](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)（`linear_attn_config` 的 `kda_layers`、`full_attn_layers`），2026-12 查阅
- MiniMax，[MiniMax-Text-01 config.json](https://huggingface.co/MiniMaxAI/MiniMax-Text-01)（`attn_type_list`、`num_key_value_heads`），2026-12 查阅
- DeepSeek-AI，[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)，arXiv 2606.19348，2026-04（第 2.3 节 CSA、HCA 与滑动窗口，第 2.3.4 节 KV 估算，第 4.2.1 节模型配置），2026-12 查阅
- DeepSeek-AI，[DeepSeek-V4-Pro 模型卡与 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)（`compress_ratios`、`index_topk`、`sliding_window`），2026-12 查阅
- DeepSeek-AI，[DeepSeek-V3.2 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)（`index_n_heads`、`index_head_dim`、`index_topk`），2026-12 查阅
- Meta，[llama-models 的 `sku_list.py`](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)（`ffn_dim_multiplier`、`multiple_of`）和 [llama3 的 `model.py`](https://github.com/meta-llama/llama3/blob/main/llama/model.py)（FFN 宽度计算），main 分支，2026-11 查阅
- OpenAI，[gpt-2 的 `encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py)（按 `bpe_ranks` 编码），2026-11 查阅
- Hugging Face transformers 源码，[`modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)（`LlamaRMSNorm`、`rotate_half`、float32 softmax）、[`convert_llama_weights_to_hf.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/convert_llama_weights_to_hf.py)（`permute`）、[`generation/utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py)（采样处理器顺序），main 分支，2026-11 查阅
- vLLM 源码，[`sampling_params.py`](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py)（温度 0 与最小温度），main 分支，2026-11 查阅
