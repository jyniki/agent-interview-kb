# 检索增强生成与搜索

> 预计 225 分钟 · [配套练习](questions.md)
> 前置：[04 工具调用、MCP 与 Skills](../../tools/tool-use-mcp/README.md)、[05 规划与推理](../../orchestration/planning-reasoning/README.md)

## 1 答案引用了文档，为什么还会出错？

某份报销制度从七月起生效。员工询问六月的出差费用，系统检索到了新版制度，正确摘录了其中的金额，结论却仍然错误。

检索增强生成（RAG）将外部资料放进模型的输入。要定位上面的错误，先看索引是否保留了旧版，再看查询是否带上了时间条件，最后核对模型选择的证据和引用。向量表示与近邻搜索的细节见[检索基础](../embedding-retrieval/README.md)。

| 排查问题 | 先检查什么 | 继续阅读 |
|---|---|---|
| 相关文档没有进入候选集 | 切块是否保留了完整条款，编码器能否区分相似标识 | [切块](#3-切块) · [混合检索](#4-混合检索与融合) |
| 召回有依据，模型输入却没有 | 重排是否淘汰了例外条款，装配时是否截断 | [重排](#5-重排) · [分层诊断](#10-rag-评测) |
| 一次检索不足以回答问题 | 后续查询能否预先确定，什么条件下停止 | [控制权](#21-检索架构与控制权) · [Agentic RAG](#7-agentic-rag) · [Deep Research](#8-deep-research) |
| 回答流畅，引用却不支持结论 | 区分版本不符、引用错误和证据本身不完整 | [历史快照](#47-金融检索与历史快照) · [引用校验](#92-引用校验) |
| 考虑用训练改进回答 | 固定证据和输入长度，再比较模型行为 | [检索与训练的选择](#118-怎么选) |

| 符号 | 含义 |
|---|---|
| q、d | 查询、文档（或块） |
| t | 一个词（token 或分词后的词） |
| tf(t, d) | 词 t 在文档 d 里出现的次数（词频） |
| dl、avgdl | 文档长度（词数）、语料里的平均文档长度 |
| N | 语料里的文档总数 |
| n(t) | 包含词 t 的文档数（文档频率） |
| k1、b | BM25 的两个参数：词频饱和速度、长度归一化强度 |
| E_q(·)、E_d(·) | 查询编码器、文档编码器，输出一个向量 |
| r_i(d) | 文档 d 在第 i 路检索结果里的名次，从 1 开始 |
| k | RRF 的平滑常数（论文取 60）；也用在 Recall@k 里表示截断位置，看上下文区分 |

## 2 RAG 链路与失败点

RAG 这个名字来自 Lewis 等（2020-05）：把预训练的生成模型（参数记忆）和一个用神经检索器搜索的维基百科向量索引（非参数记忆）组合起来。今天的工程链路比原论文长得多。

![RAG 的两条路径：离线路径把文档解析、切块（块前加标题路径或 50-100 token 的上下文）、嵌入，建成向量索引和 BM25 索引；在线路径每个问题经查询改写、两份索引同时查的多路召回（带权限过滤）、按名次 1/(60 + r) 的 RRF 融合、取 150 条留 20 条的交叉编码器重排，最后生成并引用；底部是按顺序排查相关块在哪一环丢了的四步，以及 Contextual Retrieval 的 top-20 召回失败率从 5.7% 依次降到 3.7%、2.9%、1.9%](assets/rag-two-paths.svg)

| 环节 | 常见失败 | 表现 | 本章位置 |
|---|---|---|---|
| 解析 | 表格、PDF 版面、扫描件解析错 | 检索到了也读不懂 | 第 3.3、13 节 |
| 切块 | 一个完整意思被切断；块里缺上下文 | 召回的块“看起来相关但答不了” | 第 3 节 |
| 嵌入 | 专有名词、编号、代码在向量空间里区分不开 | 搜“错误码 E1023”召回一堆别的错误码 | 第 4.2 节 |
| 召回 | 用户问法和文档写法差别大 | 相关文档没进候选集 | 第 4、6 节 |
| 重排 | 候选太多或太少；长块被截断 | 好文档排在后面被截掉 | 第 5 节 |
| 生成 | 模型不用检索结果，或混入参数知识；相关段落放在中间被忽略 | 答案和资料不符 | 第 9 节 |
| 引用 | 引用的段落不支持该句话 | 看起来有出处，其实没有 | 第 9 节 |

先考虑只有一轮检索、后续步骤只能删减候选的系统。如果每道题都有唯一的必要证据，且缺少它就不能判为有据可查，那么有据可查的答对率不会超过必要证据的命中率。多条证据可互相替代时，取回其中一条就可能足够。此时文档级 Recall@k 不能直接充当答对率上界。允许二次检索时，还要统计后续补回的证据。

1. 相关块有没有进召回候选？没有，问题在切块、嵌入或召回。
2. 进了候选，重排后还在不在前 k？不在，问题在重排或截断条数。
3. 进了上下文，模型用没用？没用，问题在上下文排布或生成。
4. 用了，引用对不对？不对，问题在引用校验。

### 2.1 检索架构与控制权

选择检索架构时，先判断检索前能否确定证据来源和查询步骤。员工问“六月出差的住宿费上限是多少”，往往只需查当时生效的差旅标准。若问“项目垫付的住宿费超出公司标准，能否按合同报销”，还得核对项目合同、适用条款和例外审批记录。需要多份证据的任务，仍可能通过预先编排的查询完成。

| 证据条件 | 谁决定检索 | 哪些结果改变后续动作 | 对照实验 |
|---|---|---|---|
| 制度很短，可以完整放进上下文 | 应用按版本选定全文 | 出差日期与适用地区决定条款 | 固定题集，对比全文输入和分块召回 |
| 库内条款多，单条就能回答 | 固定检索流程 | 排名决定呈交哪些段落 | 保持候选预算相同，比较关键词、向量、融合 |
| 需要同时核对两份已知制度 | 程序并行取两类证据 | 缺一类便注明缺口 | 按题统计两类证据是否同时齐备 |
| 材料类型和检索路径依赖中间结果 | 控制器读取已取回的证据再决定 | 合同引用另一份附件时查附件，要求特批时查审批记录 | 固定工具预算，统计新增有效证据和无效重复次数 |

若每份报销单都带有项目编号，可以预先规定先读报销单、再按编号查合同。第二步的参数依赖第一步，流程仍然固定。若合同可能指向不同种类的附件，且引用层数不固定，控制器就需要根据已有证据决定下一次查询及停止条件。比较两种方案时，要列出首轮候选数、总调用次数与生成上下文长度，避免把增加检索预算带来的收益归给控制器。

**补一次检索是否值得**。固定 100 道题，首次检索 70 道证据完整。控制器对其中 8 道误触发补查，对缺证据的题触发 20 次。第二轮补齐 12 道，但替换候选时又丢了 3 道原有完整证据。净增量与第二轮命中次数有明显差别。

```python
initial = set(range(70))
retry = set(range(62, 90))
recovered = set(range(70, 82))
displaced = {62, 63, 64}
final = (initial - displaced) | recovered
assert len(retry - initial) == 20 and len(retry & initial) == 8
assert recovered <= retry - initial and displaced <= retry & initial
assert len(final) == 79 and len(final) - len(initial) == 9
assert len(retry) == 28  # 若每道触发题只加一次查询，总计 128 次
```

若只统计补查找到了什么，就会高估净增量。可以再做一组实验，固定拼接预算，仅改变证据保留策略。比较保留旧证据和全量重排时两组题的变化。保留旧证据也有代价，过期或互相矛盾的条款可能占满输入。最终还要检查引用是否支持回答。

## 3 切块

块是检索的最小单位。块太大，一个块里混着几个话题，向量被稀释，检索不精确，还占上下文；块太小，丢了主语和前提，召回了也答不了问题。

| 方法 | 做法 | 适合 | 代价 |
|---|---|---|---|
| 固定长度 + 重叠 | 按 token 数切，相邻块重叠一部分 | 结构松散的长文本 | 会切断句子和段落；重叠只在切口恰好落进重叠区时有用 |
| 按结构切 | 按标题、段落、列表、代码函数切，块前加标题路径 | 文档有清楚结构，如手册、Wiki | 依赖解析质量；块长不均 |
| 语义切块 | 相邻句子 embedding 相似度骤降处切开 | 结构差但主题变化明显的文本 | 建索引时多一轮计算 |
| 父子块 | 用小块检索，返回它所在的大块 | 既要精确召回又要完整上下文 | 存储翻倍，上下文变长 |
| 加上下文 | 给每个块前面加一段说明它在全文中位置的文字 | 块单独看缺主语、缺时间 | 每块多一次模型调用 |

### 3.1 跨块引用：固定长度切块丢掉了什么

手册、合同、规范里，正文常用“本型号”“该条款”“上述方法”指代标题里的对象。主语在标题里，事实在正文里。按结构切并在块前加上标题路径，两者在同一个块里；按固定长度切，切口可能恰好落在标题和正文之间，事实所在的块里就没有主语。

这个块对“X200 的保修期”这样的查询有两种坏结果。一是检索不到：查询里的“X200”在这个块里不出现。二是检索到了也答错：块里写着“本型号保修期为两年”，模型不知道“本型号”是 X100 还是 X200。

下面的代码构造两个章节结构完全相同的型号，比较两种切块在 BM25 下的 top-1 命中率。“命中”要求块里同时有型号和事实。

```python
import math
from collections import Counter

# 一份虚构的产品手册：两个型号的章节结构相同，正文用“本型号”指代标题里的型号。
# 正文里的型号只出现在标题里，这就是“跨块引用”：正文的主语在另一个块。
manual = [
    ("X100 > 保修", "本型号 保修期 为 一年 人为 损坏 不在 保修 范围 内 维修 需 提供 购买 凭证"),
    ("X100 > 电池", "本型号 电池 容量 为 3000 毫安时 充满 约 需 两 小时"),
    ("X200 > 保修", "本型号 保修期 为 两年 人为 损坏 不在 保修 范围 内 维修 需 提供 购买 凭证"),
    ("X200 > 电池", "本型号 电池 容量 为 5000 毫安时 充满 约 需 三 小时"),
]


def fixed_chunks(size):
    """固定长度切块：把“标题 + 正文”拼成一条 token 流，每 size 个 token 切一刀，不重叠。"""
    stream = []
    for path, body in manual:
        stream += path.replace(">", " ").split() + body.split()
    return [" ".join(stream[i:i + size]) for i in range(0, len(stream), size)]


def structure_chunks():
    """按结构切块：一个小节一块，块前加上标题路径（结构化版的“加上下文”）。"""
    return [path.replace(">", " ") + " " + body for path, body in manual]


def bm25_rank(chunks, q, k1=1.2, b=0.75):
    D = [c.split() for c in chunks]
    N, avg = len(D), sum(map(len, D)) / len(D)
    df = Counter(t for d in D for t in set(d))
    def s(d):
        tf, B = Counter(d), 1 - b + b * len(d) / avg
        return sum(math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * (k1 + 1) / (tf[t] + k1 * B)
                   for t in q.split() if tf[t])
    return sorted(range(N), key=lambda i: -s(D[i]))


def answers(chunk, fact):
    """块能回答问题 = 同时包含型号和事实（只有事实没有型号，读者分不清是哪个型号的）。"""
    return all(t in chunk.split() for t in fact)


tests = [   # (查询, 回答所需的 token)
    ("X200 保修期", ["X200", "两年"]),
    ("X100 保修期", ["X100", "一年"]),
    ("X200 电池 容量", ["X200", "5000"]),
    ("X100 电池 容量", ["X100", "3000"]),
]


def recall_at_1(chunks):
    hit = 0
    for q, fact in tests:
        top = chunks[bm25_rank(chunks, q)[0]]
        hit += answers(top, fact)
    return hit / len(tests)


fixed, struct = fixed_chunks(size=8), structure_chunks()
# 固定长度切块把“X200 保修”和“保修期 为 两年”切到了不同的块
assert any("X200" in c.split() and "两年" not in c.split() for c in fixed)
assert any("两年" in c.split() and "X200" not in c.split() for c in fixed)
r_fixed, r_struct = recall_at_1(fixed), recall_at_1(struct)
print("fixed", r_fixed, "structure", r_struct)
assert r_struct == 1.0 and r_fixed <= 0.5

# 块变大能缓解，但代价是块里混进别的小节，检索不精确：size=40 时一块装了两个小节
big = fixed_chunks(size=40)
assert any("X100" in c.split() and "X200" in c.split() for c in big)

# 重叠也只是在“切口刚好落在重叠区”时才救得回来；主语离事实越远，需要的重叠越大
def fixed_overlap(size, overlap):
    stream = []
    for path, body in manual:
        stream += path.replace(">", " ").split() + body.split()
    step = size - overlap
    return [" ".join(stream[i:i + size]) for i in range(0, len(stream), step)]

assert recall_at_1(fixed_overlap(8, 2)) < 1.0
```

结果：按结构切 4 题全对，固定 8 个 token 切只对 2 题。X200 的两道题都检索到了 X100 的块，因为“保修期”“电池 容量”这些词两个型号的块里都有，而 X200 的标题被切到了上一块的末尾。加 2 个 token 的重叠也救不回来。

### 3.2 Contextual Retrieval

上面的“块前加标题路径”是一种便宜的上下文补全，前提是文档有结构。更一般的做法是 Anthropic 的 Contextual Retrieval（2024-09）：把整篇文档和一个块交给模型，让它写一段说明这个块在全文中位置的文字，文章说通常 50-100 token，加在块前面，再同时建向量索引和 BM25 索引。

文章用 1 − recall@20（top-20 召回失败率）衡量，在几个知识领域上取平均：

| 配置 | 失败率 | 相对基线下降 |
|---|---|---|
| 基线（普通嵌入） | 5.7% | — |
| 上下文嵌入 | 3.7% | 35% |
| 上下文嵌入 + 上下文 BM25 | 2.9% | 49% |
| 再加重排（先取 150 条，重排后留 20 条） | 1.9% | 67% |

成本靠 prompt 缓存控制：整篇文档缓存一次，为每个块生成说明时复用。文章在“800 token 的块、8K token 的文档、50 token 的指令、每块 100 token 的上下文”的假设下，算出一次性成本为每百万文档 token 1.02 美元（2024-09 的价格）。文章还建议：知识库小于 20 万 token（约 500 页）时，可以不做 RAG，直接全放进 prompt。

切块大小没有通用最优值。DPR 把维基百科切成不重叠的 100 词段落，并报告重叠切分没有带来好处；这是它在自己数据上的结论，不能直接搬。要在自己的数据上，固定其他环节，只换切块方式和大小，用检索评测集比 Recall@k。

### 3.3 复杂文档：表格、附件和版面结构

这里假定文档已经恢复出标题、单元格和来源位置。扫描图、文本层、跨页表头的处理见[文档解析与版面理解](../data-engineering/README.md#21-文档解析与版面理解)。本节考虑如何把这些结构转成检索单元。

将续表作为单独片段检索时，金额往往留在下一页，表头、币种和单位却还在上一页。[版面解析](../data-engineering/README.md#21-文档解析与版面理解)负责恢复原始关系。切块时要让检索单元保留这些关系，并且能反查标题和数值各自的来源位置。

**原则**：解析时保留结构，切块时把结构写进块里，块上带定位元数据，引用时用元数据指回原文。

1. **解析成带类型的元素，而不是一串文字**。Docling（Auer 等，arXiv 2408.09869，2024）的流水线是一个例子：第 3.2 节用版面分析模型预测每页元素的框和类别（段落、标题、图注、图、表格），再用 TableFormer 恢复表格的行列结构、表头和合并单元格，结果映射回 PDF 里的文字单元，避免对表格图像重新识别文字；第 3.3 节把结果装配成一个定义好的文档类型，并做阅读顺序修正、图和图注配对。它可以导出 JSON 和 Markdown；附录说明合并单元格在 Markdown 里按列重复，JSON 保留每个单元格的跨行跨列信息。扫描件走 OCR，第 3.2 节报告 CPU 上每页可能超过 30 秒，这是建索引成本里要单独估的一项。
2. **表格按行切，每行带表头**。一行数值单独成块时，前面加上表名和列名，检索“X200 的保修期”才能命中“型号 = X200，保修期 = 两年”这一行。很大的表另存一份结构化数据，给慢路径一个表格查询工具，不硬塞进向量索引。
3. **块前加结构路径**。和第 3.1 节一样，块前写“文件名 > 附件 3 > 第 2 节 > 表 4”。附件要记它属于哪份主文件，否则检索到附件条款时不知道它的生效范围。
4. **块上带定位元数据**。至少有文档 ID、版本、页码、元素类型、结构路径，表格行再带行号。这些字段不进向量，存在块的元数据里，生成时随块一起放进上下文，引用时原样带出来。

**引用怎么指回原位**。Anthropic 的 [Citations](https://platform.claude.com/docs/en/build-with-claude/citations) 文档（2026-12 查阅）给了三种定位方式，可以当作设计参考：纯文本文档按句切分，引用给出字符区间（从 0 计，右端不含）；PDF 抽文字后按句切分，引用给出页码区间（从 1 计，右端不含），图片里的内容不能引用；自定义内容文档不再切分，引用给出块下标区间（从 0 计，右端不含）。自己做 RAG 时，第三种最实用：把每个检索块作为一个内容块传入，引用回来的下标就能查到块的元数据，再映射到页码和表格行。

下面的代码把一份带表格和附件的文档切成块，验证两件事：按行加表头的块能被检索到；答案引用的块能映射回页码和行号。

```python
from collections import Counter
import math

# 一份虚构的产品手册：正文一段、一张保修表、一个附件。解析器已经给出元素类型、页码和结构路径
doc = {
    "doc_id": "manual-v3",
    "elements": [
        {"type": "para", "page": 1, "path": "手册 > 第 1 节 保修", "text": "保修期 以 下表 为准 。"},
        {"type": "table", "page": 2, "path": "手册 > 第 1 节 保修 > 表 1",
         "header": ["型号", "保修期", "电池 保修"],
         "rows": [["X100", "一年", "六个月"], ["X200", "两年", "一年"]]},
        {"type": "para", "page": 7, "path": "手册 > 附件 A 延保条款", "text": "延保 需 在 购买 后 30 天 内 登记 。"},
    ],
}

def chunk(doc, header_per_row=True):
    chunks = []
    for el in doc["elements"]:
        meta = {"doc_id": doc["doc_id"], "page": el["page"], "path": el["path"], "type": el["type"]}
        if el["type"] == "table":
            for r, row in enumerate(el["rows"]):
                if header_per_row:   # 每行带上表头：“型号 X100 保修期 一年 ……”
                    text = " ".join(f"{h} {v}" for h, v in zip(el["header"], row))
                else:                # 对照：表格被拉平，只有数值
                    text = " ".join(row)
                chunks.append({"text": el["path"].replace(">", " ") + " " + text, "meta": dict(meta, row=r)})
        else:
            chunks.append({"text": el["path"].replace(">", " ") + " " + el["text"], "meta": meta})
    return chunks

def search(chunks, query):
    """词重叠打分，带一个简单的 IDF，只用来演示"""
    df = Counter(w for c in chunks for w in set(c["text"].split()))
    n = len(chunks)
    def score(c):
        words = set(c["text"].split())
        return sum(math.log(1 + n / df[w]) for w in query.split() if w in words)
    return max(range(n), key=lambda i: score(chunks[i]))

good, flat = chunk(doc, True), chunk(doc, False)

# 1) 按行加表头：“X200 保修期”命中 X200 那一行，块里同时有型号和保修期
i = search(good, "X200 保修期")
assert good[i]["meta"]["row"] == 1 and "保修期 两年" in good[i]["text"]

# 2) 拉平的表格块里没有“保修期”这个词，查询只能靠“X200”匹配，块里看不出“两年”是哪一列
j = search(flat, "X200 保修期")
assert "保修期 两年" not in flat[j]["text"]

# 3) 引用回溯：答案引用的是第 i 个块（自定义内容文档的块下标），用元数据映射回原位
cite = {"start_block_index": i, "end_block_index": i + 1}   # 右端不含，和 Citations 文档的约定一致
src = [good[k]["meta"] for k in range(cite["start_block_index"], cite["end_block_index"])]
assert src == [{"doc_id": "manual-v3", "page": 2, "path": "手册 > 第 1 节 保修 > 表 1", "type": "table", "row": 1}]

# 4) 附件的块带着结构路径，检索到它时知道它属于哪份手册、哪个附件
k = search(good, "延保 登记")
assert good[k]["meta"]["page"] == 7 and "附件 A" in good[k]["meta"]["path"]
print("ok")
```

## 4 混合检索与融合

精确型号常能用关键词检索定位，同义改写则可能需要向量检索。选择双路召回之前，先在相同的候选预算下比较两路各自找回了哪些文档。两路结果高度重合时，增加一路未必能抵消额外的查询和重排开销。

### 4.1 BM25：从词频到打分

BM25 来自 Robertson 等人的概率相关性框架，综述见 Robertson 和 Zaragoza（2009）。它的打分是查询里每个词的得分之和：

```text
score(q, d) = Σ_{t ∈ q}  IDF(t) · TF部分(t, d)
```

两部分分开推。

**IDF：越罕见的词越能区分文档。** 概率框架把一个词的权重定义为“相关文档里出现它”和“不相关文档里出现它”的对数几率比（RSJ 权重）：

```text
w(t) = log [ p (1 − q') / ( q' (1 − p) ) ]
  p  = P(t 出现 | 相关)        q' = P(t 出现 | 不相关)
```

没有相关性标注时，综述的处理是取 p = 0.5（等价于在 RSJ 公式里令 R = r = 0），并用全体文档近似不相关文档，q' ≈ n(t)/N。代入：

```text
w(t) = log [ (1 − q') / q' ] = log [ (N − n(t)) / n(t) ]
加 0.5 平滑，防止 n = 0 或 n = N 时出现无穷：
IDF_RSJ(t) = log [ (N − n(t) + 0.5) / (n(t) + 0.5) ]
```

这个式子在 n(t) > N/2 时为负：一个出现在一半以上文档里的词，出现反而扣分。Lucene 的实现改成 `log(1 + (N − n + 0.5)/(n + 0.5))`，恒为正，且仍随 n 单调递减（Lucene `BM25Similarity` 文档）。

**TF 部分之一：词频要饱和。** 综述用“精英性”（eliteness）解释词频：一篇文档要么是在讲这个词的主题（精英），要么只是顺带提到。词频是“是否精英”的带噪证据。在 2-Poisson 模型下推出的权重随 tf 增长，但有上限，极限就是“确知文档是精英”时的权重。综述把这叫饱和：一个词对文档得分的贡献，出现再多次也不会超过某个上限。BM25 用一个形状相近的简单函数近似它：

```text
tf / (k1 + tf)          k1 > 0 控制饱和速度
```

它有三个性质，代码里都会验证：

- tf = 0 时为 0，tf → ∞ 时趋于 1；
- tf = k1 时到达上限的一半，k1 越大饱和越慢；
- k1 → 0 时退化成“出现就算 1”的二值权重；k1 → ∞ 时 (k1+1)·tf/(k1+tf) → tf，退化成线性词频，也就是传统的 tf·idf。

饱和的实际后果是：查询有两个词时，两个词各出现一次的文档，胜过把一个词重复十次的文档。线性词频做不到这一点，关键词堆砌就能刷分。

**TF 部分之二：长度归一化。** 长文档的词频天然更高。综述给了两个极端假设。啰嗦假设：作者用更多的词说同样的事，此时应该把 tf 除以文档长度。范围假设：作者讲了更多的内容，此时长文档确实更可能相关，不该归一化。现实是两者的混合，所以用软归一化：

```text
B = (1 − b) + b · dl / avgdl        0 ≤ b ≤ 1
tf' = tf / B
```

b = 0 关掉归一化；b = 1 完全归一化，tf 按 dl/avgdl 等比例缩放。把 tf' 代入饱和函数，再乘 IDF，就是经典 BM25（综述式 3.15）：

```text
BM25(q, d) = Σ_{t∈q}  IDF(t) · tf(t,d) · (k1 + 1) / ( tf(t,d) + k1 · ((1 − b) + b · dl/avgdl) )
```

分子上的 (k1 + 1) 对所有词相同，不改变排序。综述说加它是为了让 tf = 1 时的权重和单独用 RSJ 权重一致。Lucene 当前的实现就省掉了这一项（源码里的 `doScore` 只算 `weight · freq / (freq + norm)`）。所以不同库的 BM25 绝对分数不能直接比。

**参数怎么取**：综述说模型本身不给设定方法，实验表明 0.5 < b < 0.8、1.2 < k1 < 2 在许多场景下效果不错，最优值和文档、查询类型有关。Lucene 的默认值是 k1 = 1.2、b = 0.75。

下面从零实现 BM25，并用 assert 验证饱和、长度归一化和 IDF 的性质。

```python
import math
from collections import Counter


class BM25:
    """docs 是已分好词的文档（空格分隔）。idf 用 Lucene 的写法，保证非负。"""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = [d.split() for d in docs]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.N
        self.df = Counter(t for d in self.docs for t in set(d))   # 文档频率 n(t)
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def idf(self, t):
        n = self.df.get(t, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def tf_part(self, tf, dl):
        B = 1 - self.b + self.b * dl / self.avgdl                 # 软长度归一化
        return tf * (self.k1 + 1) / (tf + self.k1 * B)            # 饱和函数，上限 k1+1

    def score(self, query, i):
        tf, dl = self.tf[i], len(self.docs[i])
        return sum(self.idf(t) * self.tf_part(tf[t], dl) for t in query.split() if tf[t] > 0)

    def search(self, query, k=10):
        s = [(self.score(query, i), i) for i in range(self.N)]
        return [i for sc, i in sorted(s, key=lambda x: (-x[0], x[1])) if sc > 0][:k]


filler = "说明 内容 包括 若干 普通 词语 用于 凑长度"
docs = [
    "退款 退款 退款 退款 退款 退款 退款 退款 退款 退款",          # 0 关键词堆砌
    "退款 期限 为 签收 后 十五 天",                                # 1 两个查询词各出现一次
    "期限 " + filler,                                              # 2
    "运费 由 买家 承担 " + filler,                                 # 3
]
bm = BM25(docs)
k1 = bm.k1

# 1) 词频饱和：同一个词多出现一次，增益越来越小，总贡献不超过 idf·(k1+1)
g = [bm.tf_part(tf, bm.avgdl) for tf in range(0, 1001)]          # dl = avgdl 时 B = 1
assert g[2] - g[1] > g[10] - g[9] > g[100] - g[99] > 0
assert g[1000] < k1 + 1 and abs(g[1000] - (k1 + 1)) < 0.01
assert abs(bm.tf_part(k1, bm.avgdl) - (k1 + 1) / 2) < 1e-12      # tf = k1·B 时到达上限的一半

# 2) 饱和的后果：查询“退款 期限”，两个词各出现一次的文档胜过把一个词堆 10 次的文档
assert bm.search("退款 期限")[0] == 1
# 对照：线性词频（tf·idf，不饱和）会把堆砌文档排第一
lin = lambda i: sum(bm.idf(t) * bm.tf[i][t] for t in "退款 期限".split())
assert max(range(4), key=lin) == 0

# 3) 长度归一化
short, pad = "退款 期限 十五 天", "退款 期限 十五 天 " + filler
twice = short + " " + short                                       # 把同一篇文档拼两遍
for b in (0.0, 0.75, 1.0):
    m = BM25([short, pad, twice, filler], b=b)
    s_short, s_pad, s_twice = (m.score("期限", i) for i in range(3))
    if b == 0.0:
        assert abs(s_short - s_pad) < 1e-12          # 不归一化：塞无关词不扣分
        assert s_twice > s_short                      # 词频翻倍就加分
    if b == 0.75:
        assert s_pad < s_short < s_twice              # 部分归一化
    if b == 1.0:
        assert abs(s_short - s_twice) < 1e-12         # 完全归一化：tf 和 dl 同时翻倍，分数不变
        assert s_pad < s_short

# 4) IDF：越罕见越重要；经典 RSJ 形式在 n > N/2 时为负，Lucene 加 1 后恒为正
N = 10
rsj = lambda n: math.log((N - n + 0.5) / (n + 0.5))
luc = lambda n: math.log(1 + (N - n + 0.5) / (n + 0.5))
assert rsj(1) > rsj(3) > rsj(4) > 0 and rsj(5) == 0 and 0 > rsj(6) > rsj(9)   # n = N/2 时恰为 0
assert all(luc(n) > 0 for n in range(N + 1))
assert all(luc(a) > luc(a + 1) for a in range(N))
print("BM25 ok", [round(bm.score('退款 期限', i), 3) for i in range(4)])
```

### 4.2 稠密检索：双塔与余弦

稠密检索用两个编码器把查询和文档各自压成一个 d 维向量，按向量相似度排序。DPR（Karpukhin 等，2020-04）是代表：

```text
sim(q, d) = E_q(q)ᵀ E_d(d)
```

DPR 论文明确说了为什么要这种形式：更有表达力的打分（比如多层交叉注意力）当然存在，但相似度函数必须可分解，文档的表示才能提前算好并建索引。可分解是双塔的全部意义：建索引时把每个文档过一遍文档塔，存下向量；查询时只过一遍查询塔，再在向量索引里找最近邻。

**余弦和点积**：向量做了 L2 归一化后，点积就等于余弦，取值在 [−1, 1]。不归一化时，点积还受向量长度影响。用哪个要和模型训练时一致，模型卡会写。

**训练：批内负样本。** 一个 batch 有 B 个（问题，正例段落）对。把 B 个问题向量和 B 个段落向量相乘，得到 B × B 的相似度矩阵，对角线是正例，其余都当负例。每个问题就有 B − 1 个负例，几乎不增加计算。DPR 最好的配置是批内负例再加一个 BM25 检索到的难负例。论文报告，在多个开放域问答数据集上，DPR 的 top-20 段落检索准确率比 Lucene-BM25 高 9 到 19 个百分点（绝对值）。

**稠密检索的盲区**：一个向量要装下整段的意思，训练目标又是让“意思相近”的文本靠近。形状相近、语义类别相同的编号（E1021、E1023、E1025），在这种目标下没有被推开的理由，常常挤在一起。罕见专有名词、代码标识符也类似。这是机制上的解释；第 4.5 节的代码用“所有编号映射到同一个概念”模拟它，展示 BM25 怎么补上。

### 4.3 晚交互：ColBERT

双塔把文档压成一个向量，再和查询比，细节在压缩时就丢了。ColBERT（Khattab 和 Zaharia，2020-04）保留每个 token 的向量，打分时再交互：

```text
S(q, d) = Σ_{i ∈ q 的 token}  max_{j ∈ d 的 token}  E_q,i · E_d,j        （MaxSim）
```

每个查询 token 在文档里找和自己最像的 token，取相似度，再对查询 token 求和。论文里的设置：

- 每个向量线性投影到 128 维并做 L2 归一化，点积即余弦；
- 查询固定 32 个 token，不足的用 BERT 的 `[mask]` 补齐，论文叫查询增广，让模型在补位上学出类似查询扩展的向量；
- 文档的 token 向量离线算好存盘，查询时只编码查询。

论文报告，做重排时它比当时基于 BERT 的排序模型快 170 倍以上，每次查询的 FLOPs 少约 14,000 倍，效果和它们相当。代价是存储：每个 token 一个向量。在 MS MARCO（约 900 万段落）上，128 维、每维 4 字节时索引占 286 GiB；压到 24 维、每维 2 字节时只要 27 GiB，MRR@10 只差 1%。

MaxSim 为什么比单向量好，第 5.2 节的代码给了一个构造例子：一篇讲八个话题的文档，单向量被稀释，MaxSim 不受影响。

### 4.4 两路为什么互补

| 检索方式 | 擅长 | 不擅长 | 索引 |
|---|---|---|---|
| 关键词（BM25） | 专有名词、编号、错误码、代码标识符 | 同义改写、跨语言 | 倒排表 |
| 稠密向量（双塔） | 措辞不同但意思相近 | 精确匹配、罕见词 | 每文档一个向量，近似最近邻索引 |
| 多向量（ColBERT） | 两者之间，按 token 级细粒度匹配 | 索引体积大 | 每 token 一个向量 |
| 结构化过滤 | 时间、类别、权限 | 无法表达语义 | 普通字段索引 |

Contextual Retrieval 文章描述的标准做法也是两路：BM25 找精确匹配，嵌入找语义相似，再用排名融合合并去重。

### 4.5 融合：RRF

同一份文档在两个检索器上的分数，往往不能按相同单位解释。

- 对固定查询和语料，词频项会饱和。跨查询、跨索引时，IDF、查询词数和实现细节都会改变 BM25 分数的范围。
- 余弦在 [−1, 1]，不同嵌入模型的分布也不一样，有的模型所有文档的余弦都挤在 0.7-0.9 之间。

假设 A、B 的 BM25 分数分别为 10 和 9，余弦相似度分别为 0.3 和 0.9。直接相加，A 以 10.3 比 9.9 领先。把 BM25 同时除以 10，两路各自的排序都没变，合计却变成 1.3 比 1.8，B 反超。可以先归一化，再在验证集上确定权重。

**RRF**（Reciprocal Rank Fusion，Cormack、Clarke、Büttcher，SIGIR 2009）只看名次：

```text
RRF(d) = Σ_i  1 / (k + r_i(d))          论文取 k = 60
```

r_i(d) 是文档 d 在第 i 路的名次，从 1 开始。某一路没有返回 d，就不计这一项。只要候选集和并列名次的处理方式不变，对分数做严格递增变换不会改变 RRF 的结果。

**k 的作用**：论文说 k 用来削弱“个别系统把某个文档排得很高”的影响。推导一下：两路都排第 10 的文档得 2/(k+10)，只在一路排第 1 的得 1/(k+1)。令两者相等，k = 8。k > 8 时两路的共识胜出，k < 8 时单路第一胜出。k = 60 时第 1 名的贡献只比第 10 名多约 15%（70/61），所以“多路都靠前”比“某一路第一”更重要。论文的 k = 60 是在一组试点实验里定下、之后不再调整的；试点结果显示 60 接近最优，但取值并不关键。

下面在一个小语料上跑 BM25、模拟的嵌入和 RRF，计算 recall@3 和 MRR，并验证 RRF 对分数缩放不敏感、直接相加则敏感。

```python
import math
from collections import Counter
import numpy as np

# 小语料：虚构的设备售后知识库，已分词。查询和文档都去掉停用词，否则“了”这种词会让 BM25 命中无关文档
STOP = {"了", "的", "要", "再", "能", "不", "什么", "一次", "请", "时", "在", "后"}
toks = lambda s: [t for t in s.split() if t not in STOP]
docs = [
    "错误码 E1021 表示 电池 温度 过高",                       # 0
    "错误码 E1024 表示 网络 超时 请 检查 网络 连接",          # 1
    "错误码 E1025 表示 权限 不足 请 联系 管理员",             # 2
    "退款 一般 在 三 个 工作日 内 原路 返回",                 # 3
    "申请 退货 时 在 订单 页 点击 退货 按钮",                 # 4
    "设备 无法 开机 时 先 长按 电源 键 十 秒",                # 5
    "存储 空间 不足 会 导致 应用 闪退",                       # 6
    "修改 密码 后 所有 设备 需要 重新 登录",                  # 7
    "网络 连接 不稳定 时 建议 重启 路由器",                   # 8
    "固件 版本 V2.3.1 修复 了 蓝牙 断连 问题",                # 9
    "错误码 E1022 表示 风扇 故障",                            # 10
    "错误码 E1023 表示 磁盘 已满 请 清理 存储 空间",          # 11
]
queries = [                                   # (查询, 标注的相关文档)
    ("E1023", {11}),                          # 精确编号：BM25 的强项
    ("V2.3.1 修复 了 什么", {9}),              # 精确版本号
    ("钱 多久 能 退回", {3}),                  # 换了说法：嵌入的强项
    ("手机 打 不 开", {5}),
    ("账号 口令 改 了 要 再 登 一次", {7}),
    ("E1024 断网", {1, 8}),                    # 两个相关文档
    ("内存 满 了 软件 崩溃", {11, 6}),
]
N = len(docs)

# ---------- 第一路：BM25（Lucene 的 idf，k1=1.2，b=0.75） ----------
D = [toks(d) for d in docs]
avgdl = sum(map(len, D)) / N
df = Counter(t for d in D for t in set(d))
TF = [Counter(d) for d in D]


def bm25(q, i, k1=1.2, b=0.75):
    s, B = 0.0, 1 - b + b * len(D[i]) / avgdl
    for t in toks(q):
        if TF[i][t]:
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * TF[i][t] * (k1 + 1) / (TF[i][t] + k1 * B)
    return s


# ---------- 第二路：模拟的稠密嵌入（双塔） ----------
# 嵌入模型学到了“同义词靠近”，但常把形状相似的编号压到同一片区域。
# 前者用“词 → 概念”映射模拟，后者把所有编号映射成同一个概念“编号”。
# 概念计数向量随机投影到 256 维再 L2 归一化，点积就是余弦。
concept = {
    "钱": "退款", "退回": "退款", "返回": "退款", "原路": "退款", "退款": "退款",
    "多久": "时间", "工作日": "时间", "秒": "时间",
    "手机": "设备", "设备": "设备", "打": "开机", "开": "开机", "开机": "开机", "电源": "开机",
    "账号": "账号", "登录": "登录", "登": "登录", "口令": "密码", "密码": "密码", "改": "修改", "修改": "修改",
    "断网": "网络", "网络": "网络", "连接": "网络", "路由器": "网络", "超时": "网络",
    "内存": "存储", "存储": "存储", "磁盘": "存储", "空间": "存储", "满": "满", "已满": "满", "不足": "满",
    "软件": "应用", "应用": "应用", "崩溃": "闪退", "闪退": "闪退",
    "固件": "版本", "版本": "版本", "修复": "修复", "蓝牙": "蓝牙",
}
is_code = lambda t: t[:1] in "EV" and any(c.isdigit() for c in t)
cvocab = sorted(set(concept.values()) | {"编号"})
R = np.random.default_rng(0).normal(size=(256, len(cvocab))) / 16   # 随机投影 (256, |概念|)


def embed(text):
    v = np.zeros(len(cvocab))
    for t in toks(text):
        c = "编号" if is_code(t) else concept.get(t)
        if c:
            v[cvocab.index(c)] += 1
    e = R @ v
    return e / (np.linalg.norm(e) + 1e-12)


Edoc = np.stack([embed(d) for d in docs])     # 文档塔：离线算好 (N, 256)


def rank(scores, keep=lambda s: True):
    return [i for i in sorted(range(N), key=lambda i: (-scores[i], i)) if keep(scores[i])]


def rrf(rankings, k=60):
    s = Counter()
    for r in rankings:
        for pos, i in enumerate(r, 1):        # 排名从 1 开始
            s[i] += 1 / (k + pos)
    return [i for i, _ in sorted(s.items(), key=lambda x: (-x[1], x[0]))]


def recall_at(r, rel, k):
    return len(set(r[:k]) & rel) / len(rel)


def mrr(r, rel):
    return next((1 / p for p, i in enumerate(r, 1) if i in rel), 0.0)


K = 3
runs = {"bm25": [], "dense": [], "rrf": []}
for q, rel in queries:
    sb = [bm25(q, i) for i in range(N)]
    sd = Edoc @ embed(q)                      # 查询塔：在线只编码查询
    rb = rank(sb, keep=lambda s: s > 0)       # BM25 只返回有词命中的文档
    rd = rank(sd)
    for name, r in (("bm25", rb), ("dense", rd), ("rrf", rrf([rb, rd]))):
        runs[name].append((recall_at(r, rel, K), mrr(r, rel)))
mean = {n: np.mean(v, 0) for n, v in runs.items()}
print({n: tuple(v.round(3)) for n, v in mean.items()})

# 1) 两路各有盲区
assert [x[0] for x in runs["bm25"][2:5]] == [0, 0, 0]     # 换说法的查询，BM25 一个词都没命中
assert runs["dense"][0] == (0.0, 0.2)                      # E1023 在嵌入里和 E1021、E1022 挤在一起，排第 5
# 2) RRF 融合后的 recall@3 不低于较好的一路，MRR 也更高（这个构造的例子上）
assert mean["rrf"][0] >= max(mean["bm25"][0], mean["dense"][0])
assert mean["rrf"][1] > max(mean["bm25"][1], mean["dense"][1])
assert abs(mean["rrf"][0] - 6.5 / 7) < 1e-12 and abs(mean["dense"][0] - 5.5 / 7) < 1e-12

# 3) 为什么不直接把分数相加：相加的结果取决于两路分数的尺度，RRF 只看名次。
#    把 BM25 分数整体乘 0.1（换一个语料、换 k1，BM25 的绝对值就会变），名次不变，
#    RRF 结果不变，“分数相加”的排序却变了
def fused_sum(q, scale):
    sb = [scale * bm25(q, i) for i in range(N)]
    return rank([a + b for a, b in zip(sb, Edoc @ embed(q))])

def fused_rrf(q, scale):
    sb = [scale * bm25(q, i) for i in range(N)]
    return rrf([rank(sb, keep=lambda s: s > 0), rank(Edoc @ embed(q))])

q = "E1023"
assert fused_rrf(q, 1.0) == fused_rrf(q, 0.1)
assert fused_sum(q, 1.0)[0] == 11 and fused_sum(q, 0.1)[0] != 11   # 缩小后被嵌入的并列第一盖过
bm_max = max(bm25(q, i) for q, _ in queries for i in range(N))
assert bm_max > 2                                             # BM25 分数可超过 1，余弦在 [-1, 1]

# 4) RRF 的 k：两路都排第 10，和只在一路排第 1，谁分高？
one_top, both_tenth = (lambda k: 1 / (k + 1)), (lambda k: 2 / (k + 10))
assert both_tenth(60) > one_top(60)       # k=60：2/70 ≈ 0.0286 > 1/61 ≈ 0.0164，两路的共识胜出
assert one_top(0) > both_tenth(0)         # k=0：1 > 0.2，单路第一胜出
assert abs(one_top(8) - both_tenth(8)) < 1e-12               # 交点 k = 8
assert abs((1 / 61) / (1 / 70) - 1.1475) < 1e-3              # k=60 时第 1 名只比第 10 名多 15%
```

固定语料、查询和正的 `k1` 时，本例单词的词频因子至多为 `k1 + 1`。把查询中各词的非负 IDF 加起来再乘以该因子，就得到这个查询的一个得分上界。查询和语料变化后上界也会变化，因此不能直接把 BM25 分数当作余弦相似度。

本例假设 BM25 对三条改写查询均未命中任何词，嵌入也未能区分三个错误码。RRF 的 recall@3 是 6.5/7，高于嵌入的 5.5/7，MRR 也更高。RRF 不保证在所有数据上都不低于较好的一路：如果一路很差，又把很多错误文档排在前面，融合会把它们带进来。所以融合后仍要在自己的评测集上比。

### 4.6 权限过滤要在检索层做

企业知识库问答里，用户只能看到有权限的文档。如果检索后再让模型“别说出来”，信息已经进了上下文；如果检索后再删，删完可能一条不剩。正确做法是把用户的可读范围作为过滤条件，交给向量检索和 BM25，召回阶段就只看得到有权文档。完整设计见 [design/01 企业知识库问答](../../../design/01-enterprise-kb-qa/README.md)。

### 4.7 金融检索与历史快照

某家虚构企业披露了同一季度的两版数据。5 月 5 日的报告写着收入 120 万元，6 月 2 日的更正公告将收入改为 115 万元。查询“截至 5 月底已披露的一季度收入”与“按更正后的口径回看一季度”应该返回不同结果。只给文本附一个季度标签，会把后来才知道的信息混入历史回答。

```mermaid
flowchart LR
    Q[问题] --> K[实体与指标定义]
    K --> B[报告期与可见时间]
    B --> T[结构化事实与单位]
    B --> D[公告正文与附注]
    T --> V{主体、期间、范围、版本相符吗}
    D --> V
    V -->|是| A[复算并引用原始披露]
    V -->|否| X[分列差异或请求澄清]
```

**确定事实的身份**。用稳定的主体标识代替简称。将指标定义、报告期起止、合并范围、币种、单位和披露版本一起带入候选。收入是期间累计量，余额是时点量。不能把半年累计收入当作第二季度收入。用半年值减第一季度值时，先确认两者采用相同的会计范围和重述口径。

**确定时间边界**。回看当时已公开的资料，按公开时刻过滤。重现系统当时的回答，还需检查资料何时进入索引。迟到的数据在这两种查询里可能得到不同结果。下例将所有时刻简化为同一时区的日终，假设相同事实的两次披露有明确的替代关系，且每个版本发布日唯一。

```python
from datetime import date

rows = [  # 主体、期间、范围、公开日期、可检索日期、万元、披露版本
    ("A", "Q1", "合并", "2025-05-05", "2025-05-06", 120, "v1"),
    ("A", "Q1", "母公司", "2025-05-22", "2025-05-22", 80, "p1"),
    ("A", "Q1", "合并", "2025-06-02", "2025-06-04", 115, "v2"),
]

def select(day, replay=False):
    cutoff = date.fromisoformat(day)
    eligible = [r for r in rows if r[:3] == ("A", "Q1", "合并")
                and date.fromisoformat(r[3]) <= cutoff
                and (not replay or date.fromisoformat(r[4]) <= cutoff)]
    if not eligible:
        return None
    latest = max(eligible, key=lambda r: r[3])
    return latest[5] * 10_000, latest[6]

assert select("2025-05-01") is None
assert select("2025-05-31") == (1_200_000, "v1")
assert select("2025-06-03") == (1_150_000, "v2")
assert select("2025-06-03", replay=True) == (1_200_000, "v1")
```

**合并不同来源**。若附注、新闻转载和数据接口都引用同一份报告，它们仍只代表一份原始披露。用披露标识和原文位置归并，分开保留转述与原始材料。对明确更正的字段采用生效版本，未被更正的字段仍要回到适用的原文。若两份同日材料互相冲突且缺少替代关系，分别给出来源和差异，不能按检索分数裁决哪个金额为真。

[SEC 的 EDGAR 接口说明](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)展示了按主体、分类标准、概念与单位组织事实的方式，也列出了聚合接口覆盖的事实范围。其中 `frames` 为每个主体选取最近申报且与日历期间最接近的一条记录。若要重现某个历史时点能看到的数字，应保留当时的原始披露及其可见时间。上述记录为教学构造。评测时可以分别抽取初次披露后、更正已公开但尚未入库、更正入库后三个时点，分开统计实体选错、时间越界、范围不符、单位转换和引用缺失。若比较的结果须从多行汇总得到，转入[按指标粒度查询](../data-engineering/README.md#22-nl2sql-与数据分析)。

### 4.8 索引更新与版本切换

重建索引时，文档库仍在接收更新。假设新索引从序号 100 的快照开始构建，序号 101 删除了文档 A，102 修改了文档 B。直接把查询别名切到新索引，会让 A 重新出现，也会让 B 回到旧版。向量数量与旧索引相近并不能排除这两类错误。

更稳妥的做法是先记下快照边界，按文档版本回放此后的变更，删除也要携带版本。对同一文档，旧版本事件不能覆盖新版本的删除标记。追平后抽查已删除文档、最近修改的段落和权限刚刚变化的对象，再切换读入口。切换期间仍要同步新增变更，或短暂协调写入并记录最终边界。只切换别名无法保证增量没有丢失。

一次检索可能同时访问倒排索引、向量索引和原文。给整次请求绑定同一个发布版本，并在取原文时核对文档版本，可以避免用旧段落的分数引用新正文。权限撤回还要独立于索引发布时间生效。回滚前先确认旧版本也已追上必要的删除与权限变更；否则只能回滚检索算法，不能恢复过期数据。

## 5 重排

召回阶段为了快，查询和文档是分开编码的（双塔）或只按词匹配（BM25），精度有限。好文档常常进了前 150，却没进前 10。

### 5.1 交叉编码器为什么更准

交叉编码器把查询和文档拼成一个序列送进模型，直接输出相关度。monoBERT（Nogueira 和 Cho，2019-01）是早期代表：查询作句子 A、段落作句子 B，查询截断到 64 个 token，拼接后总长不超过 512 个 token；取 `[CLS]` 向量过一个单层网络，输出“相关”的概率；对 BM25 返回的前 1000 个段落逐个打分后重新排序。

它准的原因在结构上：

- **每一层都有查询和文档之间的注意力。** 查询里的“期限”可以直接看文档里的“十五天”，文档里的“本型号”可以看查询里的型号。双塔里，两边在最后一步点积之前互相看不见。
- **文档表示依赖查询。** 同一篇文档，面对不同的查询，模型关注的部分不同。双塔必须提前把文档压成一个和查询无关的向量，一个向量要服务所有可能的查询。
- **代价就是不可分解。** 分数不能写成 f(q)·g(d)，文档侧没有任何东西能提前算。DPR 论文选择双塔，正是为了换取可分解性（第 4.2 节）。

### 5.2 代价有多大

推导：设模型参数量为 P，每个 token 前向约 2P FLOPs（忽略注意力的二次项），查询 L_q 个 token、文档 L_d 个 token、候选 n 条。

```text
双塔（在线部分）      ≈ 2P · L_q  +  n · 2d             只编码查询，再做 n 次 d 维点积
ColBERT（在线部分）   ≈ 2P · L_q  +  n · L_q · L_d · 2m   m 是 token 向量维度
交叉编码器            ≈ n · 2P · (L_q + L_d)             每个候选整段过一遍模型

交叉编码器 / 双塔 ≈ n · (L_q + L_d) / L_q
```

若两种编码器参数量相同，取 L_q = 32、L_d = 180、n = 150，则 `150 × 212 / 32 ≈ 994`。这里比较的是在线编码的近似计算量，双塔已经离线算好了文档向量。向量索引查询、批处理效率和设备利用率都会影响真实延迟，不能从这个比值推出请求慢了近千倍。

下面的代码验证两件事：一是 MaxSim 能处理单向量被多话题稀释的情况；二是上面的计算量估算。

```python
import numpy as np

rng = np.random.default_rng(0)
dim = 64
# 词向量表：每个“概念”一个单位向量，两两正交（理想化：不同概念完全不相似）
vocab = ["保修", "期限", "电池", "容量", "屏幕", "尺寸", "颜色", "重量", "价格", "售后"]
W = np.linalg.qr(rng.normal(size=(dim, len(vocab))))[0].T   # (10, 64)，行向量两两正交、长度为 1
vec = {w: W[i] for i, w in enumerate(vocab)}
unit = lambda x: x / np.linalg.norm(x)

# 文档 A：一篇“规格总表”，八个话题各一句，其中有“保修 期限”
docA = ["电池", "容量", "屏幕", "尺寸", "颜色", "重量", "价格", "保修", "期限"]
# 文档 B：一句只提到“保修”的短文，没说期限，答不了问题
docB = ["保修"]
query = ["保修", "期限"]

# 1) 双塔（单向量）：文档先压成一个向量，和查询无关。话题越多，每个话题被稀释得越厉害
single = lambda toks: unit(np.mean([vec[t] for t in toks], 0))
cos_A, cos_B = single(query) @ single(docA), single(query) @ single(docB)

# 2) 晚交互（ColBERT 的 MaxSim）：每个查询 token 找文档里最像的 token，再求和
def maxsim(q, d):
    Q, D = np.stack([vec[t] for t in q]), np.stack([vec[t] for t in d])   # (Lq, dim), (Ld, dim)
    return (Q @ D.T).max(1).sum()                                          # (Lq, Ld) → (Lq,) → 标量
ms_A, ms_B = maxsim(query, docA), maxsim(query, docB)

print(f"单向量 cos: A={cos_A:.3f} B={cos_B:.3f}   MaxSim: A={ms_A:.3f} B={ms_B:.3f}")
assert abs(ms_A - 2) < 1e-9               # 两个查询词都在 A 里找到了自己：每个贡献 1
assert ms_A > ms_B                       # MaxSim 把真正能回答的 A 排第一
assert cos_B > cos_A                     # 单向量把只沾一个词的 B 排第一：A 被 7 个无关话题稀释
assert abs(cos_A - 2 / np.sqrt(2 * 9)) < 1e-9   # 正交时 cos_A = 2/√(2·9) ≈ 0.471
assert abs(cos_B - 1 / np.sqrt(2)) < 1e-9       # cos_B = 1/√2 ≈ 0.707

# 3) 双塔能离线算的原因：分数可以分解成 f(q)·g(d)，g(d) 不依赖查询
G = np.stack([single(d) for d in (docA, docB)])        # 建索引时算好 (n_docs, dim)
assert np.allclose(G @ single(query), [cos_A, cos_B])  # 在线只编码查询，再做一次矩阵乘

# 4) 代价估算（推导，BERT-base 约 1.1 亿参数 P，每 token 约 2P FLOPs，忽略注意力的二次项）
N_param, Lq, Ld, n_cand = 110e6, 32, 180, 150
cross = n_cand * 2 * N_param * (Lq + Ld)    # 每个候选都要把 (查询 + 文档) 整段过一遍模型
bi = 2 * N_param * Lq + n_cand * 768 * 2     # 只编码查询，再做 150 次 768 维点积
colbert = 2 * N_param * Lq + n_cand * Lq * Ld * 128 * 2   # 编码查询 + MaxSim（128 维，ColBERT 论文的设置）
print(f"cross={cross:.2e} bi={bi:.2e} colbert={colbert:.2e} FLOPs")
# 比值 ≈ n_cand·(Lq+Ld)/Lq = 150·212/32 ≈ 994：交叉编码器比双塔贵约三个数量级
assert abs(cross / bi - n_cand * (Lq + Ld) / Lq) / (cross / bi) < 0.01 and cross / bi > 900
assert bi < colbert < cross
assert cross / colbert > 100
# 交叉编码器的成本和候选数成正比，所以只能用在召回后的少量候选上
assert abs(n_cand * 2 * N_param * (Lq + Ld) / (2 * N_param * (Lq + Ld)) - 150) < 1e-9

# 5) ColBERT 的存储代价：每个 token 存一个向量，而不是每个文档一个
n_docs, tok_per_doc = 9_000_000, 70          # 约 900 万段落（MS MARCO 规模），平均 token 数为假设值
single_bytes = n_docs * 768 * 4
colbert_bytes = n_docs * tok_per_doc * 128 * 2
assert colbert_bytes / single_bytes > 5      # 每段落 70 个 128 维 FP16 向量，是单个 768 维 FP32 向量的约 5.8 倍
```

### 5.3 几类重排器

| 类型 | 做法 | 精度 | 速度 |
|---|---|---|---|
| 双塔（召回用） | 查询和文档分别编码，算相似度 | 低 | 快，文档向量可预先算好 |
| 晚交互（ColBERT） | 分别编码，但保留 token 级向量，最后做 MaxSim | 中 | 中，存储大 |
| 交叉编码器 | 查询和文档拼在一起送进模型打分 | 高 | 慢，每对都要算一次 |
| LLM 重排 | 让大模型判断相关性或排序 | 高 | 最慢、最贵，还受候选顺序和长度影响 |

典型做法是两段式：先召回较多候选（例如上百条），再用重排模型选出少量（例如十几条）放进上下文。Contextual Retrieval 文章用的是先取 150 条、重排后留 20 条；它还比较了最终放 5、10、20 条，20 条最好，但这和数据与模型相关，要自己试。

## 6 查询改写与多跳

用户的问题和文档的写法不一样，或者一个问题需要好几步才能查清。

| 方法 | 做法 | 适合 | 代价 |
|---|---|---|---|
| 改写 | 补全指代、去口语化，例如把“它的退款期限”改成“X 产品的退款期限” | 多轮对话 | 改写错会带偏检索 |
| 多查询 | 生成几个不同表述，分别检索再用 RRF 融合 | 问法多样 | 检索次数成倍 |
| HyDE | 先让模型写一个假想答案，用它的 embedding 去检索真实文档 | 问题短、文档长，两者措辞差别大 | 多一次生成；假答案可能把检索带偏 |
| 分解 | 把复合问题拆成子问题分别检索 | “A 和 B 的保修政策有什么区别” | 拆错就全错 |
| 交替检索（IRCoT） | 推理一步，用这一步的结果再检索，循环 | 多跳问题，下一步查什么取决于上一步 | 延迟随跳数增加 |

**HyDE**（Gao 等，2022-12）解决的是“查询和文档不在一个分布上”：问题是短句，答案段落是陈述句。它让指令模型（论文用 InstructGPT，温度 0.7）按指令写几篇“假想文档”，用无监督对比学习训练的编码器（Contriever）编码，把它们的向量和查询本身的向量取平均作为检索向量：

```text
v_q = 1/(N+1) · [ Σ_{k=1..N} f(d̂_k) + f(q) ]
```

论文的解释是：假想文档里可能有错误细节，但编码器的稠密瓶颈像一个有损压缩器，会把这些细节过滤掉；用这个向量在语料里找最近邻，找回的仍是真实文档。所以 HyDE 的输出是语料里的真文档，假答案只用来定位。它的风险是：模型对问题理解错时，假答案会把检索带到错误的区域。

**IRCoT**（Trivedi 等，2022-12）处理的是多跳：第二跳查什么，要等第一跳的结果。流程是：

1. 先用问题本身检索一批段落；
2. 推理步：根据问题、已检索的段落和已写的思维链，写下一句思维链；
3. 检索步：用刚写的那一句当查询，再检索一批段落，加进已收集的集合；
4. 重复 2、3，直到思维链里出现 “answer is”，或者步数到上限（论文实验设为 8）。已收集段落总数也有上限（论文设为 15），为了给少样本示例留出上下文。

## 7 Agentic RAG

用户问“它比上代贵多少”，先要确认“它”指哪种型号。查到新版价格后，若旧版记录采用另一种计价单位，还需要补查单位换算依据。是否继续检索取决于已经取到的证据。

判断检索流程是否需要模型自主决策，要看**谁选择下一步**。程序按预设阈值切换数据源也能纠正召回错误，模型则可以根据证据提出新的查询。下表比较几种检索控制方法，决策权和训练目标各不相同。

| 方法 | 做法 | 出处 |
|---|---|---|
| Self-RAG | 训练模型输出特殊的反思 token，自己决定何时检索，并评价检索段落和自己的输出 | Asai 等，2023-10 |
| CRAG | 用一个轻量评估器给检索结果打分，按置信度决定直接用、改用网页搜索，或者两者结合 | Yan 等，2024-01 |
| Search-o1 | 推理模型在推理中途遇到不确定时发起搜索，用单独的模块先把长而杂的文档提炼后再放回推理链 | Li 等，2025-01 |
| Search-R1 | 用 RL 训练模型在推理中多次发起搜索；检索回来的 token 在 loss 中屏蔽；只用结果奖励 | Jin 等，2025-03 |

**Self-RAG 的四类反思 token**：

| token | 取值 | 判断什么 |
|---|---|---|
| Retrieve | yes / no / continue | 现在要不要检索 |
| IsRel | relevant / irrelevant | 检索到的段落对解题有没有用 |
| IsSup | fully supported / partially supported / no support | 生成的内容是否被段落支持 |
| IsUse | 5 到 1 | 整体回答有多有用 |

推理时，模型先预测 Retrieve；要检索时，对每个段落并行生成候选，再按 IsRel、IsSup、IsUse 给候选排序。因为这些判断是模型输出的 token，推理时可以调整它们的权重，控制“更重视有出处”还是“更重视流畅”。

**CRAG 的三档动作**：评估器用 T5-large 初始化后微调，论文强调它只有 0.77B，比 Self-RAG 的 7B 评判模型轻得多。它给每个检索文档一个置信分，设上下两个阈值：

- 至少一个文档高于上阈值，判为 Correct：把文档拆成细粒度的知识条，过滤掉无关条，再重组；
- 全部低于下阈值，判为 Incorrect：丢掉检索结果，改用网页搜索；
- 介于两者之间，判为 Ambiguous：两种知识都用。

Search-R1 的训练细节（多轮 rollout、检索 token 的 loss mask、奖励设计）见 [training/04 第 6 节](../../training/agentic-rl/README.md#6-search-agent-的-rl以-search-r1-为例)和[论文精读](../../../papers/08-search-r1.md)。

| | 固定流程 RAG | Agentic RAG |
|---|---|---|
| 检索次数 | 固定 | 模型决定 |
| 多跳 | 要专门设计 | 自然支持 |
| 延迟和成本 | 可预测 | 不可预测，要设上限 |
| 调试 | 简单 | 要看完整轨迹 |
| 适合 | 问题类型集中的问答 | 开放问题、多跳、需要判断资料够不够 |

选型和 [02 章](../../runtime/agent-architecture/README.md) 一样：固定流程能解决就别上 Agent。大多数企业知识库问答，固定流程加好的检索就够了。

**另一种选择：让 Agent 直接搜文件**。编程助手常用 grep、读文件这类工具代替向量检索：代码里的标识符精确，文件结构清楚，而且代码一直在变，索引容易过时。代价是每次搜索都要多轮工具调用。

### 7.1 GraphRAG：答案不在任何一个段落里的问题

“这批访谈里大家最关心哪几件事”“这一年的新闻里有哪些主要主题”。这类问题要综合整个语料，Edge 等（arXiv 2404.16130，2024-04）把它叫作 sensemaking 问题，本质上是面向查询的摘要，不是检索。向量 RAG 取回 top-k 个块，只能看到语料的一小角；论文第 1 节也承认，答案集中在少数记录里的问题，向量 RAG 效果很好。

**建索引**（论文第 3.1 节）：

1. 文档切成文本块（第 4.1.1 节用 600 token 的块、100 token 重叠）。块越长调用越少，但抽取的召回下降：附录 A.2 报告 600 token 的块抽到的实体引用几乎是 2400 token 的两倍。
2. 模型从每个块里抽实体和关系（可选抽 claim）。
3. 同一实体、同一关系的多次描述聚合成一段摘要，关系重复出现的次数作为边权。
4. 在图上用 Leiden 算法做层次社区检测，在每个社区里递归找子社区，直到叶子社区。
5. 为每个社区写一份报告式的摘要。高层社区装不下全部元素摘要时，用更短的子社区摘要代替。

**查询**（第 3.1.6 节，全局问题的 map-reduce）：社区摘要随机打乱、按固定 token 数分组；每组并行生成一个部分答案，同时给出 0 到 100 的有用度分，0 分的丢掉；剩下的按分数从高到低放进新的上下文，装满为止，再写最终答案。层级 C0 到 C3 从根到叶，C0 社区最少、摘要最短。

**论文报告的结果和代价**：评测问题是按人物和任务生成的全局问题，每个数据集 125 道，用模型评委比较全面性、多样性、赋能性，以及作为对照的直接性（第 3.2、3.3 节）。第 5.1 节报告，所有社区层级在全面性和多样性上都胜过向量 RAG；向量 RAG 的回答最直接，论文指出直接性和全面性、多样性本来就此消彼长。成本上，按表 2 的 token 数算，根层级 C0 比直接对原文做 map-reduce 摘要少约 38 倍（Podcast）到 43 倍（News），第 5.1 节的说法是少 97% 以上；表 2 标题里的“9x–43x”下限是 C0 和 C1 层级之比，不是和原文比。建索引要逐块调用模型，第 4.1.3 节报告 Podcast 数据集用 gpt-4-turbo 建索引花了 281 分钟。

[GraphRAG 官方文档](https://microsoft.github.io/graphrag/query/overview/)（2026-12 查阅）把查询分成四种：global 在全部社区报告上做 map-reduce，适合要理解整个数据集的问题，文档说它很耗资源；local 把图里和问题相关的实体、关系与原文块结合起来，适合问具体实体的问题；DRIFT 在 local 的基础上引入社区信息，把问题细化成追问；basic 是一个普通的向量 RAG，便于对比。

**什么时候值得**（工程判断）：

| 问题类型 | 选什么 | 理由 |
|---|---|---|
| 答案在一两个段落里（条款、参数、步骤） | 向量 RAG 或混合检索 | 便宜、直接，GraphRAG 的建图成本换不来收益 |
| 问一个实体和它的关系（某供应商和哪些项目有关） | GraphRAG 的 local，或在检索结果上补实体关系 | 图把分散在多个块里的关系连起来 |
| 问整个语料的主题、趋势、共识和分歧 | GraphRAG 的 global | top-k 看不到全貌 |
| 语料频繁更新、要求实时 | 慎用 | 抽取和社区摘要都要随语料重算，成本和延迟要先估 |

下面的代码用标准库模拟这条链路：一个小的实体共现图，用标签传播代替 Leiden 找社区，社区摘要做 map-reduce。它验证的是结构上的结论：全局问题要看到所有社区，top-k 只看到一部分。

```python
from collections import Counter, defaultdict

# 已经从块里抽好的实体关系（边权 = 这对实体在多少个块里一起出现）。两个主题：电池问题、物流延误
edges = {("电池", "续航"): 3, ("电池", "发热"): 2, ("续航", "发热"): 1,
         ("物流", "延误"): 3, ("物流", "仓库"): 2, ("延误", "仓库"): 1,
         ("发热", "仓库"): 1}   # 一条弱的跨主题边
graph = defaultdict(dict)
for (a, b), w in edges.items():
    graph[a][b] = graph[b][a] = w

# 1) 社区检测：加权标签传播（Leiden 的替身）。按固定顺序更新，结果确定
label = {v: v for v in graph}
for _ in range(10):
    changed = False
    for v in sorted(graph):
        score = Counter()
        for u, w in graph[v].items():
            score[label[u]] += w
        best = max(sorted(score), key=lambda l: score[l])
        if best != label[v]:
            label[v], changed = best, True
    if not changed:
        break
communities = defaultdict(set)
for v, l in label.items():
    communities[l].add(v)
groups = sorted(sorted(c) for c in communities.values())
assert groups == [["仓库", "延误", "物流"], ["发热", "电池", "续航"]]   # 弱边没有把两个主题合并

# 2) 社区摘要（真实系统由模型写报告；这里取社区内权重最高的边）
def summary(c):
    inner = [(w, a, b) for (a, b), w in edges.items() if a in c and b in c]
    w, a, b = max(inner)
    return f"{a}-{b}"
summaries = [summary(set(c)) for c in groups]

# 3) map-reduce：每份摘要给出部分答案和 0~100 的有用度，0 分丢掉，按分数从高到低拼成最终答案
def map_step(s, question):
    helpful = 80 if question == "用户主要在抱怨什么" else 0
    return (helpful, s)
partial = [map_step(s, "用户主要在抱怨什么") for s in summaries]
final = [s for h, s in sorted(partial, reverse=True) if h > 0]
assert len(final) == 2   # 全局问题的答案覆盖两个主题

# 4) 对照：向量 RAG 只取 top-1 块，只看到一个主题
chunks = ["电池 续航 短", "电池 发热", "物流 延误 三天", "仓库 延误"]
q = "电池 续航 物流"
top1 = max(chunks, key=lambda c: len(set(c.split()) & set(q.split())))
topics_seen = {g[0] for g in groups if set(g) & set(top1.split())}
assert len(topics_seen) == 1
print(summaries, final)
```

## 8 Deep Research

有些问题一次检索装不下，需要像研究员一样：拆问题、多轮搜索、交叉验证、写成带引用的报告。

### 8.1 流程

Anthropic 公开过其研究功能的结构（2025-06）：

1. 主 Agent 先想清楚做法，把计划存进记忆。原因是上下文超过 20 万 token 会被截断，计划不能丢。
2. 主 Agent 派出若干子 Agent，每个子 Agent 拿到一个具体的研究任务，在自己的上下文里独立搜索、评估工具结果，再把发现交回。
3. 主 Agent 汇总结果，判断要不要继续研究。要继续就派新的子 Agent 或调整策略。
4. 信息够了，退出研究循环，把所有发现交给引用 Agent。引用 Agent 在文档和报告里找到每个论断对应的出处位置。

文章还给了两条搜索策略。第一，按复杂度分配投入：简单事实查询用 1 个 Agent、3-10 次工具调用；直接比较用 2-4 个子 Agent，各 10-15 次；复杂研究用 10 个以上子 Agent。第二，先宽后窄：Agent 默认会写又长又具体的查询，返回很少结果；文章的做法是提示它先用短而宽的查询看看有什么，再逐步收窄。

角色分工、token 成本和并行带来的问题见 [08 多 Agent 系统](../../orchestration/multi-agent/README.md)，整题设计见 [design/03 Deep Research](../../../design/03-deep-research/README.md)。

### 8.2 停止条件

研究任务的结束原因决定了可以交付怎样的结论。预算耗尽或连续几轮没有新材料时，报告可能仍然缺证据。只有必要问题都已覆盖且关键冲突已核实，才能按完整报告交付。冲突未消除时，可以继续定向检索，或标明分歧并返回部分结果。

下例将一轮检索消耗的调用次数设为常数。`facts` 是去重前的事实标识，`hit_subqs` 仅包含已有充分证据且没有未决冲突的子问题。为简化计算，示例假设已经核实的事实不会因后续证据而失效。实际研究中还需记录来源依赖和冲突，见[研究助手的独立证据](../../../design/03-deep-research/README.md#54-研究报告里的独立证据)。

```python
# Deep Research 的停止条件：预算、覆盖、收益递减，任何一个触发都停
def research(new_facts_per_round, subqs, budget_calls=30, calls_per_round=5, patience=2):
    covered, seen, calls, stale = set(), set(), 0, 0
    for r, (facts, hit_subqs) in enumerate(new_facts_per_round):
        if calls + calls_per_round > budget_calls:
            return "budget", r
        calls += calls_per_round
        fresh = set(facts) - seen
        seen |= fresh
        covered |= set(hit_subqs)
        if covered >= subqs:
            return "covered", r + 1
        stale = 0 if fresh else stale + 1
        if stale >= patience:
            return "no_new_info", r + 1
    return "exhausted", len(new_facts_per_round)

subqs = {"a", "b", "c"}
# 第 1、2 轮有新发现，之后两轮都是重复内容，子问题 c 始终查不到
rounds = [(["f1", "f2"], ["a"]), (["f3"], ["b"]), (["f1"], []), (["f2", "f3"], []), (["f9"], ["c"])]
assert research(rounds, subqs) == ("no_new_info", 4)          # 收益递减先触发
assert research(rounds, subqs, patience=3) == ("covered", 5)  # 放宽耐心，第 5 轮覆盖全部子问题
assert research(rounds, subqs, budget_calls=12, patience=3) == ("budget", 2)   # 预算先触发
```

这说明停止条件的参数要和预算一起调：耐心太短，查不到最后一个子问题就停了；预算太紧，有新信息也停了。停下时还有子问题没覆盖，报告里要写明。

## 9 引用与可溯源

答案附了引用，但引用的段落并不支持那句话；或者相关段落进了上下文，模型却没用上。

### 9.1 上下文排布：Lost in the Middle

Liu 等（2023-07）做了一个控制实验：多文档问答里只有一篇文档含答案，改变它在输入里的位置。论文报告的结论：

- 性能曲线呈 U 形。相关信息在输入的最开头（首因效应）或最末尾（近因效应）时效果最好，在中间时明显下降。
- 中间位置的效果可以比不给任何文档还差。论文报告，有的模型在相关文档放在中间时，多文档问答的表现低于闭卷设置（不给文档）。
- 多给文档的收益很快饱和。论文在 NaturalQuestions-Open 上发现，检索器的召回还在涨，模型的表现早已不涨：文档从 20 篇加到 50 篇，读者模型只多答对一两个百分点。
- 长上下文版本的模型，在这项任务上的表现和对应的短上下文版本常常一样。

工程上的推论：

1. 不要把重排后的所有候选都塞进去。召回率高不等于模型能用上，条数要在端到端评测上定。
2. 比较按相关度顺排和把高相关材料分放两端的效果。保持段落集合和总长度不变，单独测量位置的影响。
3. 当前问题放在检索结果之后，紧挨着末尾；上下文装配的顺序和前缀缓存的关系见 [03 第 6 节](../../context/prompt-context/README.md#6-上下文装配顺序与前缀缓存)。

### 9.2 引用校验

| 做法 | 作用 |
|---|---|
| 检索结果带稳定 ID 放进上下文，要求每句话标 ID | 引用可以机器校验 |
| 生成后逐句校验：被引段落是否蕴含这句话 | 发现无依据的句子和引错段落 |
| 资料里没有就说没有 | 减少用参数知识补空 |
| 按第 9.1 节排布上下文 | 减少“资料在但没被用上” |
| 来源质量过滤 | Anthropic 的研究系统早期就出现过偏好 SEO 内容农场、忽视学术 PDF 等权威来源的问题，在提示词里加入来源质量规则后解决 |

假设说明书 A 写明“保修两年”，文档 B 只列维修地址。回答写“保修两年 [B]”，结论能从完整上下文推出，标出的出处却不支持它。下面的示例每句只引用一段，分别统计整份上下文和被引段落能支持多少条主张。

一句话也可能需要多条证据。例如 A 列出原价，B 列出折扣规则，折后价需合并两条证据才能推出。此时先检查引用集合是否足够，再逐条检查有无无关引用。两种问题的统计单位分别是主张和引用，详见 [ALCE 的引用评测](https://arxiv.org/abs/2305.14627)。

```python
# 生成侧：上下文排布、引用校验、忠实度。都是机制的最小模拟。

# 1) 上下文排布：Lost in the Middle 说开头和结尾最容易被用上。
#    把按相关度排好的列表交错放到两端，最相关的在两头，最不相关的在中间
def edge_order(ranked):
    head, tail = [], []
    for i, x in enumerate(ranked):
        (head if i % 2 == 0 else tail).append(x)
    return head + tail[::-1]

ranked = ["d1", "d2", "d3", "d4", "d5", "d6"]          # d1 最相关
ctx = edge_order(ranked)
assert ctx == ["d1", "d3", "d5", "d6", "d4", "d2"]
assert {ctx[0], ctx[-1]} == {"d1", "d2"}                # 前两名在两端
assert set(ctx[2:4]) == {"d5", "d6"}                    # 最不相关的在中间


# 2) 引用校验 + Ragas 式忠实度 F = |V| / |S|：S 是答案拆出的论断，V 是被上下文支持的那些。
#    真实系统用模型判断“段落是否蕴含论断”；这里用“论断的实词全在被引段落里”做替身
passages = {
    "p1": "X200 保修期 为 两年",
    "p2": "X200 电池 容量 为 5000 毫安时",
}
claims = [                                    # (论断, 它引用的段落)
    ("X200 保修期 两年", "p1"),               # 支持
    ("X200 电池 容量 5000 毫安时", "p2"),     # 支持
    ("X200 防水 等级 IP68", "p2"),            # 有引用，但段落不支持：看起来有出处，其实没有
    ("X200 电池 容量 5000 毫安时", "p1"),     # 内容对，引用错了段落
]
supported = lambda claim, pid: set(claim.split()) <= set(passages[pid].split())
ctx_text = " ".join(passages.values()).split()
faithful = [set(c.split()) <= set(ctx_text) for c, _ in claims]     # 忠实度只看“整个上下文”
cite_ok = [supported(c, p) for c, p in claims]                       # 引用准确率看“被引的那段”
F = sum(faithful) / len(claims)
cite_acc = sum(cite_ok) / len(claims)
assert F == 0.75 and cite_acc == 0.5          # 两个指标不同：内容忠实不等于引用正确
```

## 10 RAG 评测

比较两个版本时，把查询、访问范围和文档快照固定下来。对每道有答案的题标出足以支持结论的证据组合，并按段落 ID 和版本追踪这些证据。不同切块策略的块 ID 不一定能对齐，需要映射回同一份原文的段落或字符区间。

| 层 | 指标 | 要什么数据 |
|---|---|---|
| 检索 | Recall@k、MRR、nDCG | 问题和相关文档的标注 |
| 上下文 | 上下文是否包含答案所需信息；无关内容占比 | 问题和参考答案 |
| 生成：忠实度 | 答案里的每个论断能否从检索内容推出 | 不需要参考答案，可用模型判断 |
| 生成：相关性 | 答案是否回答了问题 | 不需要参考答案 |
| 端到端 | 答案正确率、引用准确率、拒答是否恰当 | 参考答案、来源版本和允许访问的范围 |

**怎样定位第一处证据缺失？** 假设要判断商品能否退货，依据可以是通用政策 A 和例外条款 B，也可以是覆盖两者的正式细则 C。三者都已通过版本与权限检查。仅检查某个固定块是否命中，会把取到 C 的正确路径记成失败。

```python
# 只考察一次检索、重排、装配依次缩小候选集的流程。
sufficient = [{"A", "B"}, {"C"}]

def first_gap(recalled, reranked, assembled):
    assert assembled <= reranked <= recalled
    for stage, ids in [("召回", recalled), ("重排", reranked), ("装配", assembled)]:
        if not any(group <= ids for group in sufficient):
            return stage
    return "证据齐全，继续查答案与引用"

assert first_gap({"A", "D"}, {"A"}, {"A"}) == "召回"
assert first_gap({"A", "B", "D"}, {"A", "D"}, {"A"}) == "重排"
assert first_gap({"A", "B"}, {"A", "B"}, {"A"}) == "装配"
assert first_gap({"C", "D"}, {"C"}, {"C"}).startswith("证据齐全")
```

示例假设每个标识代表一条完整证据。若装配时截去条款中的否定词，即使块 ID 保留，也应按缺失处理。多轮检索还会补入新材料，此时应逐轮记录证据的增加与丢失，再核对最终输入。

### 10.1 检索指标的定义

[向量检索第 8 节](../embedding-retrieval/README.md#81-三个指标的定义与适用)给出 Recall、MRR、nDCG 的公式与分母。这里把它们用在一条需要两份证据的查询上。设 A 是退货期限，B 是特殊商品的例外条款，两个条件都需要核实。第 12 节使用二值相关度，此时 `2^rel − 1` 和 `rel` 相等。

| 返回前三条 | 任一命中 Hit@3 | Recall@3 | 首个相关项的倒数排名 | 两份证据齐全 |
|---|---:|---:|---:|---:|
| A、C、D | 1 | 1/2 | 1 | 否 |
| C、A、B | 1 | 2/2 | 1/2 | 是 |

第一种排序把相关项放得更靠前，却漏掉会改变结论的例外。MRR 对上表的倒数排名列跨查询取平均。对多跳任务，还应逐题检查必要证据是否齐全。召回时证据齐全、最终回答却出错，就要在重排、截断、送入模型这几个位置重新核对证据。无答案题单列评估拒答，不混入有答案题的召回率。

### 10.2 Ragas 的三个指标

Ragas（Es 等，2023-09）提出了一套不需要人工标注参考答案的指标，都用模型来判断：

- **忠实度** F = |V| / |S|。先让模型把答案拆成若干简短论断 S，再逐条判断能否从上下文推出，V 是被支持的那些。
- **答案相关性** AR = (1/n) Σ sim(q, q_i)。让模型根据答案反推 n 个可能的问题 q_i，计算它们和原问题 q 的嵌入余弦，取平均。答案不完整或有多余内容，反推出的问题就会偏离原问题。它不管答案对不对。
- **上下文相关性** CR = 抽出的句子数 / 上下文总句子数。让模型从上下文里抽出回答问题所必需的句子。CR 低说明上下文里有大量冗余，浪费 token，还可能干扰生成。

用模型当评委有位置偏差、冗长偏差等问题，要和人工标注对一致性，见 [evaluation/02 LLM-as-Judge](../../evaluation/llm-as-judge/README.md)。

### 10.3 评测集与 Deep Research 的评测

评测集从线上真实问题抽样，人工标注相关文档和参考答案；可以补充模型生成的合成问题，但要人工抽检。要专门放三类题：无答案题（测拒答）、权限题（测过滤）、多跳题。

Deep Research 类任务没有唯一答案。BrowseComp（Wei 等，2025-04）用 1266 道“很难找、但答案短且容易核对”的问题测浏览 Agent 的检索能力；它不测长文写作。长报告的评测通常用评委模型按事实准确、引用准确、完整性、来源质量打分，再加人工抽检。Anthropic 的文章提到，早期从约 20 条代表真实使用的查询起步就能看出大改动的效果。

## 11 检索还是把知识训进模型

产品手册每月更新一次，客服还要在答复中给出适用条款。把事实保存在可更新的索引里，便于检查版本和出处。若问题出在模型看见例外条款后仍不会应用它，则应检验示范、提示或训练能否改变这一行为。两类改动可以分别做对照实验。

先分清缺的是什么。模型缺**知识**，是指它不知道某个事实（新产品的保修期、上周的价格调整）。模型缺**行为**，是指它知道或能读到事实，但答的方式不对（格式、语气、该拒答时不拒答、不会引用）。后训练主要改行为，见 [core/11 第 2 节](../../training/post-training-basics/README.md#2-后训练的几个阶段)。下文讲知识这一侧。

### 11.1 几条路各改了什么

| | 知识放在哪 | 改一条事实要做什么 | 能引用、能按权限过滤吗 | 主要问题 |
|---|---|---|---|---|
| RAG | 外部索引 | 改索引里的块（第 13 节第 9 条） | 能，检索层按权限过滤（第 4.6 节） | 召回不到就答不了；每次查询多一次检索和更长的输入 |
| SFT、LoRA | 权重 | 重新训练，还要防遗忘 | 不能，权重里分不出来源，也分不出用户 | 新事实学得慢，学进去还会增加幻觉（11.2 节） |
| 继续预训练（含合成数据） | 权重 | 重做一轮继续预训练 | 不能 | 要大量多样的表述，成本高（11.3 节） |
| 知识编辑 | 权重的局部 | 按条编辑 | 不能 | 相关事实不跟着变（11.4 节） |
| 长上下文 | 每次请求的输入 | 改输入文档 | 能引用；按权限过滤要按用户拼不同的上下文 | 每次请求都要处理全部文档，长了会被淹没（11.5 节） |

### 11.2 为什么微调不擅长加入新事实

三组证据从不同角度指向同一个结论：模型的事实知识主要来自预训练，在少量文档上做微调很难把新事实变成能回答问题的知识。

**直接对比 RAG 和微调**。Ovadia 等（arXiv 2312.05934）在 Llama2、Mistral、Orca2 三个 7B 模型上比较无监督微调（在知识文本上继续训 next-token loss）和 RAG。最能说明问题的是“时事”任务：用 2023 年 8 月到 11 月的美国事件构造 910 道选择题，都是模型预训练时没见过的。表 2 里 Mistral 7B 的准确率：基座 0.481，加 RAG 0.875，普通微调 0.504，在 10 份改写上微调 0.588，改写微调再加 RAG 0.830。三个模型都是只用 RAG 最好；Llama2 普通微调后从 0.353 降到 0.219，比不微调还差。第 6 节的解释是：知识要“以多种方式重复”，只记住句子不等于知道内容。训练 loss 在每个 epoch 结束后骤降（图 3），作者把它归为在背训练文本、过拟合。

**新知识学得慢，学进去会增加幻觉**。Gekhman 等（arXiv 2405.05904，EMNLP 2024）用 PaLM 2-S 在 EntityQuestions 上做闭卷问答微调。他们先用采样估计模型对每道题的掌握程度（SliCK，第 3 节）：多次采样全都答不对的题记为 Unknown，相当于新知识。结论有三条：

1. Unknown 的样本比 Known 的样本拟合得慢得多。在早停点，大部分 Known 样本已经拟合，Unknown 只拟合了一小部分（第 4.3 节）。
2. 拟合 Unknown 样本会降低测试准确率。第 4.4 节的线性拟合里，拟合 Unknown 的系数是 −8.3，拟合 Known 的是 +7.3，R² = 0.86。所以训到收敛比早停差，Unknown 占比越高差得越多（第 4.1 节）。
3. 去掉 Unknown 样本后，早停时的准确率几乎不变，过拟合风险却小了很多（第 4.2 节、第 8 节）。最有用的是模型“有时答对”的那部分样本（MaybeKnown，第 5 节）。

作者的解读是：模型的事实知识主要来自预训练，微调教它更有效地使用已有知识。常见的引申是：在新事实上逼模型给出答案，等于教它在不知道时也要编一个答案。

**同一事实要见很多次、换很多种说法**。Allen-Zhu、Li 用合成的人物传记做受控实验（Physics of Language Models 3.1，arXiv 2309.14316）：10 万个虚构人物，每人 6 个属性。每人只有一篇固定写法的传记时，预训练能把传记背下来，但之后用一半人的问答做微调，另一半人的问答准确率只有 9.7%；每人 5 篇不同写法、句序打乱的传记，准确率升到 96.6%（Result 2、3，图 3）。探针实验显示，没有多样表述时，属性只在传记里紧挨着它的前一个位置上能线性读出，从人名的位置读不出来（Result 4、5）。同一系列的 3.3（arXiv 2404.05405）给出容量的量级：每条知识在训练中见过 1000 次时，模型能存约每参数 2 bit（第 5 节 Result 1）；只见过 100 次时约降到每参数 1 bit（第 6 节 Result 4）。

把这三组证据放在一起：几百条新事实、每条在训练数据里出现一两次，正是最难学进权重的情况。下面 11.7 节的玩具实验演示了同一个现象。

### 11.3 非要训进去：合成数据继续预训练

既然缺的是“多次、多样的表述”，一个办法是用模型把小语料扩写成大语料，再继续预训练。Yang 等（Synthetic continued pretraining，arXiv 2409.07431）的 EntiGraph 先从文档里抽实体，再让模型写“随机选出的几个实体之间有什么关系”的文本：

- 源语料是 QuALITY 的 265 篇文章和短书，共 1.3M token；用 gpt-4-turbo 扩写成 455M token，在 Llama 3 8B Base 上继续预训练 2 个 epoch，同时回放 RedPajama 数据（第 3、4.1 节）。
- 闭卷问答（4,609 道选择题）准确率从基座的 39.49% 升到 56.22%；直接在原文上继续预训练反而低于基座（第 4.2 节、图 2）。准确率随合成 token 数大致呈对数线性增长。
- 有检索时两者能叠加：基座加 RAG 是 60.35%，EntiGraph 模型加 RAG 是 62.60%（第 5 节表 3）。EntiGraph 单独带来的提升约是 RAG 提升的 80%。

代价是：1.3M token 的源语料换来 455M token 的合成数据和一轮继续预训练，源文档每改一次都要重来。所以它适合的是**稳定、要在没有检索时也能用**的领域知识，不适合天天变的事实。继续预训练在训练流程里的位置（中训练、学习率退火、数据配比）见 [training/01 第 6 节](../../training/trajectory-data/README.md#6-中训练与后训练的分工)。

### 11.4 知识编辑：改得了一条，带不动一片

知识编辑直接定位并修改存储某条事实的权重。MEMIT（Meng 等，arXiv 2210.07229，2022-10）能在 GPT-J（6B）和 GPT-NeoX（20B）上一次编辑上千条关联。问题在于事实之间有联系。Cohen 等（arXiv 2307.12976，TACL 2024）构造了 5K 条编辑的 RippleEdits 基准：改了“A 是 B 的儿子”，“A 是 B 女儿的兄弟”也应该跟着变。摘要报告现有编辑方法都改不出一致的知识，反而是把新事实写进上下文的简单基线得分最高。所以在工程上，知识编辑适合少量、孤立的纠错，不适合维护一个会变的知识库。

### 11.5 长上下文：知识库小时不用检索

知识库小于约 20 万 token 时，Contextual Retrieval 文章建议直接全放进 prompt，配合 prompt 缓存（第 3.2 节）。这样省掉切块和召回，也就没有“召回不到”这个失败点。限制有三个：

- **成本和延迟**：每次请求都要处理全部文档。前缀缓存能省掉重复的 Prefill，但文档一改缓存就失效，见 [inference/08 第 7.1 节](../../inference/long-context-serving/README.md#71-前缀缓存在长上下文下更值钱)；长输入的 Decode 每步还要读全部 KV，见 [inference/08 第 3 节](../../inference/long-context-serving/README.md#3-长-decodekv-读取随上下文线性增长)。
- **质量**：相关信息在中间时用得差（第 9.1 节、[inference/08 第 8 节](../../inference/long-context-serving/README.md#8-长上下文的质量风险lost-in-the-middle)），无关内容越多，关键信息的注意力权重越低（[core/03 第 2.2 节](../../context/prompt-context/README.md#22-注意力稀释一个-softmax-推导)）。
- **权限**：所有用户共用一份上下文时，做不到按用户过滤文档；要过滤就得按权限组拼不同的上下文，缓存也按组分开。

### 11.6 混合：训行为，检索事实

常见的组合是：用微调教模型**怎么用**检索结果，事实本身留在索引里。

**RAFT**（Zhang 等，arXiv 2403.10131）在领域问答上做检索感知的微调。每条训练样本是问题、若干文档和一段带引用的推理答案（第 3 节）：

- 一部分样本的文档里有含答案的“黄金文档”，外加干扰文档；其余样本只有干扰文档，目标答案不变。论文实验常用 1 篇黄金文档加 4 篇干扰文档（第 5.1 节）。
- 答案先写推理，用 `##begin_quote##` 和 `##end_quote##` 原样引用文档里的句子，再给结论。
- 含黄金文档的比例 P 是超参数，论文在三个数据集上的最优值分别是 40%、60%、100%（第 4.4 节图 5）。训练时只给黄金文档，比带着干扰文档训效果差（第 5.1 节图 6）。

表 1 里一个值得注意的现象：只做领域微调的模型（DSF）再加 RAG，在五个数据集里有四个反而变差，例如 HotpotQA 从 6.38 降到 4.41；RAFT 在同样的检索设置下是 35.28。Ovadia 等也看到“微调再加 RAG”不如只用 RAG。RAFT 和 DSF 的区别正是训练数据按推理时的样子带上了检索文档和干扰项。EntiGraph 模型加 RAG 仍有提升（11.3 节），说明训进权重和检索本身不冲突。

实践中的分工：

- 输出格式、语气、工具调用写法、引用格式、资料不够时说不知道：放微调，见 [core/11](../../training/post-training-basics/README.md)。
- 会变的事实、需要出处的事实、按用户可见范围不同的事实：放检索。
- 领域术语多、模型连问题都读不懂：考虑继续预训练补底子（11.3 节），事实仍然走检索。

### 11.7 一个最小实验：曝光次数、更新代价和回放

下面的代码把“模型”简化成一个线性联想记忆 W：每条事实是一对（键向量，答案向量），训练让 W·键 接近答案。它的容量受维度限制，事实之间会互相干扰，这一点和真实模型类似；具体数字不能类比到真实模型。检索的一方把（键，答案）原样存成表，按最近邻查。训练语料里每条事实出现的次数服从 Zipf 分布，模拟“少数事实常见、大部分事实只出现一次”。

```python
import numpy as np

# 玩具设定（都是假设，只用来看趋势）：
# - 一条事实 = (键, 答案)。键是 d_k 维单位向量，代表“实体加关系”；答案是 n_ans 个候选之一。
# - “训进模型”：一个线性联想记忆 W，形状 (d_v, d_k)，W·键 ≈ 答案向量，逐条 SGD（delta 规则）训练。
#   它的容量受 d_k 限制，事实之间会互相干扰，这一点和真实模型类似，具体数字不可类比。
# - “检索”：把 (键, 答案) 原样存成一张表，按最近邻查键，读出答案。
# - 训练语料里每条事实出现的次数服从 Zipf：第 i 条出现 round(200 / i) 次，至少 1 次。
rng = np.random.default_rng(0)
d_k, d_v, n_fact, n_ans = 128, 32, 300, 40

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

keys = unit(rng.normal(size=(n_fact, d_k)))        # (n_fact, d_k)
answers = unit(rng.normal(size=(n_ans, d_v)))      # (n_ans, d_v)，候选答案的向量
truth = rng.integers(0, n_ans, size=n_fact)        # (n_fact,)，每条事实的答案编号
expo = np.maximum(1, np.round(200 / np.arange(1, n_fact + 1))).astype(int)  # (n_fact,)

def train(W, stream, target, lr=0.1):
    for i in stream:                                # 每一步看一条事实，W ← W − lr·(W·k − v)·kᵀ
        k = keys[i]
        W -= lr * np.outer(W @ k - answers[target[i]], k)
    return W

def answer_of(W, q):                                # q: (m, d_k) → (m,)
    return np.argmax((q @ W.T) @ answers.T, axis=1)

stream = rng.permutation(np.repeat(np.arange(n_fact), expo))
W = train(np.zeros((d_v, d_k)), stream, truth)
hit_param = answer_of(W, keys) == truth
buckets = {"1 次": expo == 1, "2~9 次": (expo >= 2) & (expo <= 9), ">=10 次": expo >= 10}
acc = {b: hit_param[m].mean() for b, m in buckets.items()}

# 1) 训进参数：见得越多记得越牢；只出现一次的长尾事实几乎记不住
assert acc["1 次"] < 0.2 < acc["2~9 次"] < 0.7 < acc[">=10 次"] == 1.0
assert buckets["1 次"].sum() > n_fact / 2           # 而长尾占了一半以上的事实

# 2) 检索：命中率和事实在语料里出现过几次无关。查询带“换了说法”的噪声
table_keys, table_ans = keys.copy(), truth.copy()
q = unit(keys + 2.0 * rng.normal(size=keys.shape) / np.sqrt(d_k))
top1 = np.argmax(q @ table_keys.T, axis=1)
hit_retr = table_ans[top1] == truth
assert all(hit_retr[m].mean() > 0.95 for m in buckets.values())
assert (answer_of(W, q) == truth).mean() < hit_retr.mean()

# 3) 更新 10 条已经记牢的事实（比如价格改了）
changed = rng.choice(np.where(hit_param & (expo >= 10))[0], size=10, replace=False)
others = np.setdiff1d(np.where(hit_param)[0], changed)   # 原来答对、这次没改的事实
new = truth.copy()
new[changed] = (truth[changed] + rng.integers(1, n_ans, size=10)) % n_ans

#   a) 只在新事实上微调 30 轮：新事实学会了，原来答对的其他事实丢了约三成
W_ft = train(W.copy(), np.tile(changed, 30), new)
assert (answer_of(W_ft, keys[changed]) == new[changed]).mean() == 1.0
keep_ft = (answer_of(W_ft, keys[others]) == new[others]).mean()
assert keep_ft < 0.8

#   b) 混入旧事实回放：基本不忘，但训练步数从 300 涨到 500 多，而且要留着旧数据
mix = np.concatenate([np.tile(changed, 30), np.repeat(others, 3)])
W_rp = train(W.copy(), rng.permutation(mix), new)
keep_rp = (answer_of(W_rp, keys[others]) == new[others]).mean()
assert keep_rp > 0.95 and len(mix) > 500

#   c) 检索：改表里的 10 行，其他行一个字节都不动
table_ans[changed] = new[changed]
assert (table_ans[changed] == new[changed]).all() and (table_ans[others] == truth[others]).all()

# 4) 非要训进去：把长尾事实各“改写”成 10 份（Allen-Zhu、Li 的知识增强、EntiGraph 的思路）。
#    玩具里改写只体现为多见几次，真实改写还提供不同的说法。长尾记住了，
#    但参数容量是固定的：总共多了约 1500 次曝光，原来 2~9 次那一档被挤掉一大半
tail = np.where(buckets["1 次"])[0]
expo_aug = expo.copy()
expo_aug[tail] = 10
W_aug = train(np.zeros((d_v, d_k)), rng.permutation(np.repeat(np.arange(n_fact), expo_aug)), truth)
hit_aug = answer_of(W_aug, keys) == truth
assert hit_aug[tail].mean() > 0.8 > acc["1 次"] * 4
assert hit_aug[buckets["2~9 次"]].mean() < acc["2~9 次"] - 0.2

print({b: round(float(v), 2) for b, v in acc.items()},
      "检索命中", round(float(hit_retr.mean()), 3),
      "只训新事实后保留", round(float(keep_ft), 2), "加回放后保留", round(float(keep_rp), 2),
      "增强后长尾", round(float(hit_aug[tail].mean()), 2), "增强后 2~9 次", round(float(hit_aug[buckets["2~9 次"]].mean()), 2))
```

几个结论和上文的对应关系：

1. 只出现一次的事实记住的比例约 10%，见过 10 次以上的全部记住。这和 11.2 节“新事实学得慢、要多次曝光”方向一致。
2. 检索的命中率和事实在语料里出现过几次无关，查询带噪声时仍在 95% 以上；同样的带噪查询直接问 W，准确率低得多。
3. 改 10 条事实：只在新事实上微调，新事实学会了，原来答对的其他事实丢了约三成（灾难性遗忘）；混入旧事实回放能保住，但要留着旧数据，训练量变大。检索只改表里 10 行。
4. 把长尾事实增强成 10 份，长尾记住了，但容量固定，中间那档被挤掉一大半。真实模型容量大得多，但每参数能存的知识有上限，这是 11.2 节 Physics of Language Models 3.3 的结论。

### 11.8 怎么选

先选一批有可靠标注的失败题，替换为人工核实过的证据，并尽量保持段落数量、长度与位置一致。若答案明显改善，回查索引、召回、重排和装配，找出原证据在哪一环失效。若答案仍错，进一步检查问题歧义、判分规则、干扰段落和模型能否完成所需计算。一次替换实验无法直接确定是否需要微调。

| 维度 | 偏向检索 | 偏向训进模型 |
|---|---|---|
| 更新频率 | 天、周级别更新；要能立即删除 | 几个月不变 |
| 引用和权限 | 要给出处；不同用户可见范围不同 | 不需要出处，所有用户看到的一样 |
| 数据量 | 若授权文档可完整装入窗口，可把全文输入作为对照 | 要有足够多样的表述，或能合成（11.3 节） |
| 延迟和成本 | 能接受每次查询多一次检索、输入更长 | 查询量极大、延迟要求极严，愿意付训练成本 |
| 缺口类型 | 必要证据在生成前已缺失 | 固定证据后仍反复违反输出格式或引用规则，且有代表性训练样本 |

大多数企业知识库问答落在左列：检索放事实，必要时用 RAFT 式的微调教模型读资料、引用和拒答。题目见 [core-rag-013](questions.md#core-rag-013-什么时候用检索什么时候把知识训进模型) 和 [core-rag-014](questions.md#core-rag-014-为什么在新事实上微调效果差还会增加幻觉非要把知识训进模型该怎么做)。

## 12 数值例子

用一组能手算的数字把 BM25、RRF 和三个检索指标走一遍。

**BM25 单个词的分数**。语料 N = 1000 篇，词 t 出现在 n = 10 篇里，k1 = 1.2，b = 0.75。

```text
IDF = log(1 + (1000 − 10 + 0.5) / (10 + 0.5)) = log(1 + 94.33) = 4.557

文档长度等于平均长度（B = 1）时，TF 部分 = tf · 2.2 / (tf + 1.2)：
  tf = 1 → 1.000     tf = 2 → 1.375     tf = 5 → 1.774     tf = 10 → 1.964     上限 2.2

tf = 2，文档长一倍（B = 0.25 + 0.75·2 = 1.75）：2·2.2 / (2 + 2.1) = 1.073
tf = 2，文档短一半（B = 0.25 + 0.75·0.5 = 0.625）：2·2.2 / (2 + 0.75) = 1.600
```

词频从 1 涨到 10，得分只从 1.0 涨到 1.96。同样出现 2 次，在长一倍的文档里得分少 22%。

**RRF**。BM25 返回 [A, B, C]，嵌入返回 [B, D, E]，k = 60：

```text
B = 1/62 + 1/61 = 0.03252      A = 1/61 = 0.01639      D = 1/62 = 0.01613
C = 1/63 = 0.01587             E = 1/63 = 0.01587
融合顺序：B, A, D, C, E
```

如果直接相加原始分数，BM25 给 A、B、C 的是 12.0、7.5、3.1，嵌入给 B、D、E 的余弦是 0.82、0.80、0.78，相加后的顺序就是 BM25 自己的顺序，嵌入那一路几乎不起作用。

**指标**。相关文档是 {B, D}：

```text
只用 BM25 [A, B, C]：Recall@3 = 1/2，MRR = 1/2
RRF [B, A, D, C, E]：Recall@3 = 2/2，MRR = 1
                     nDCG@3 = (1/log2 2 + 1/log2 4) / (1/log2 2 + 1/log2 3) = 1.5 / 1.631 = 0.920
```

nDCG 不到 1，是因为 D 排在第 3 位而不是第 2 位。

```python
import math

# 1) BM25 单个词的分数，手算核对。N=1000 篇文档，这个词出现在 n=10 篇里；k1=1.2，b=0.75
N, n, k1, b = 1000, 10, 1.2, 0.75
idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
assert round(idf, 3) == 4.557
tf_part = lambda tf, ratio: tf * (k1 + 1) / (tf + k1 * (1 - b + b * ratio))   # ratio = dl/avgdl
assert [round(tf_part(t, 1.0), 3) for t in (1, 2, 5, 10)] == [1.0, 1.375, 1.774, 1.964]
assert round(tf_part(2, 2.0), 3) == 1.073          # 文档长一倍：B = 1.75，tf=2 的得分从 1.375 降到 1.073
assert round(tf_part(2, 0.5), 3) == 1.6            # 文档短一半：B = 0.625，得分升到 1.6
assert round(idf * tf_part(2, 1.0), 3) == 6.266

# 2) RRF 手算：两路各给 3 条
bm25_list, dense_list = ["A", "B", "C"], ["B", "D", "E"]
score = {}
for lst in (bm25_list, dense_list):
    for r, d in enumerate(lst, 1):
        score[d] = score.get(d, 0) + 1 / (60 + r)
fused = sorted(score, key=lambda d: (-score[d], d))
assert fused == ["B", "A", "D", "C", "E"]
assert round(score["B"], 5) == 0.03252 and round(score["A"], 5) == 0.01639

# 对照：原始分数直接相加。BM25 分数是几分到十几分，余弦不到 1，嵌入那一路几乎不起作用
bm25_s = {"A": 12.0, "B": 7.5, "C": 3.1}
cos_s = {"B": 0.82, "D": 0.80, "E": 0.78}
raw = {d: bm25_s.get(d, 0) + cos_s.get(d, 0) for d in "ABCDE"}
assert sorted(raw, key=lambda d: -raw[d]) == ["A", "B", "C", "D", "E"]   # 就是 BM25 的顺序

# 3) 检索指标：相关文档是 {B, D}
rel = {"B", "D"}
recall = lambda lst, k: len(set(lst[:k]) & rel) / len(rel)
mrr = lambda lst: next((1 / i for i, d in enumerate(lst, 1) if d in rel), 0.0)
def ndcg(lst, k):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(lst[:k], 1) if d in rel)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / idcg
assert recall(bm25_list, 3) == 0.5 and mrr(bm25_list) == 0.5
assert recall(fused, 3) == 1.0 and mrr(fused) == 1.0
assert round(ndcg(fused, 3), 4) == 0.9197          # (1 + 1/log2 4) / (1 + 1/log2 3) = 1.5 / 1.6309
```

## 13 工程细节与常见坑

每条写现象、原因、排查、处理。

**1. 解析出错，后面全白做**

- 现象：某类文档（扫描 PDF、多栏排版、带合并单元格的表格）上召回率明显低于其他文档；召回的块里是乱序文字、表头和数值对不上。
- 原因：PDF 文本抽取按坐标顺序拼字，多栏会串栏；表格被拉平成一行行文字，数值脱离了表头；扫描件没有文字层。
- 排查：按文档类型分桶统计 Recall@k；抽几十个块人工看原文和块文本是否一致。
- 处理：表格单独解析成结构化数据，按行加表头，或者给慢路径一个表格查询工具；扫描件先 OCR；解析质量做成上线前的检查项。

**2. 固定长度切块丢掉主语**

- 现象：同一类问题，换个型号或条款编号就答错，而且总是答成相邻章节的内容；召回的块“看起来相关”，答案却张冠李戴。
- 原因：主语在标题里，事实在正文里，切口把两者分开（第 3.1 节的代码）。
- 排查：统计召回块里以代词或“本型号”“该条款”开头的比例；对标注了相关段落的问题，看命中的块里有没有问题里的关键实体。
- 处理：按结构切并在块前加标题路径；没有结构时用 Contextual Retrieval 生成上下文说明；父子块。

**3. 编号、版本号在向量检索里搜不准**

- 现象：搜“E1023”召回 E1021、E1025；搜版本号召回别的版本的发布说明。
- 原因：嵌入的训练目标让意思相近的文本靠近，形状相似的编号没有被推开的理由（第 4.2 节）。分词器还可能把编号拆成几段。
- 排查：从日志里挑出含编号、型号、代码标识符的查询，单独算这一类的 Recall@k，对比 BM25 和向量两路。
- 处理：加 BM25 路做混合检索；查询里识别出编号时，加精确匹配过滤或提高 BM25 路的权重。

**4. BM25 的分词和语料统计**

- 现象：中文查询 BM25 召回很差；加了一批新文档后，老查询的排序整体变了。
- 原因：中文没有空格，按字切或分词词典缺专有名词，都会让词匹配失效。IDF 和 avgdl 依赖整个语料，语料变了分数就变，分片索引里每个分片的统计量也不同。
- 排查：打印查询和命中文档的分词结果；对比单分片和多分片的分数。
- 处理：中文用分词器加领域词典，或者字和词的 n-gram 两路都建；分片场景下要知道分数用的是分片内还是全局统计量；不要把 BM25 绝对分数当阈值用。

**5. 两路分数直接相加**

- 现象：混合检索的效果和只用 BM25 几乎一样；换了语料或嵌入模型后，融合效果大幅波动。
- 原因：BM25 分数的范围取决于查询和语料，余弦在 [−1, 1] 内。原始分数的相对尺度改变可能使融合排序反转，见第 4.5 节的缩放实验。
- 排查：看融合结果和单路结果的重合度；看两路分数的分布。
- 处理：用 RRF；要用加权和，先按每个查询做归一化，并在评测集上调权重。

**6. 重排截断太狠，或者把长块截断了**

- 现象：召回的 Recall@150 很高，最终答案却缺信息；长块的重排分数普遍偏低。
- 原因：重排后只留少数几条，第 6 名以后的相关块被丢掉；交叉编码器有输入长度上限（monoBERT 是 512 token），超出部分被截掉，答案恰好在后半段的块得分偏低。
- 排查：分别算召回后和重排后的 Recall@k，看损失发生在哪一步；统计超长块的比例。
- 处理：块长控制在重排模型的上限以内；截断条数在端到端评测上定。

**7. 上下文塞太多，相关段落被淹没**

- 现象：k 从 10 加到 30，召回率涨了，答案正确率不涨甚至下降；延迟和成本上升。
- 原因：Lost in the Middle：模型对中间位置的信息利用差，多给文档的收益很快饱和（第 9.1 节）。
- 排查：固定一个含答案的段落，改变它在上下文里的位置，看正确率；画“条数 vs 正确率”曲线。
- 处理：减少条数，最相关的放两端；用上下文相关性指标发现冗余。

**8. 引用看起来有，其实不支持**

- 现象：答案每句都带引用编号，人工抽查发现不少引用的段落里根本没有这个说法。
- 原因：模型先凭参数知识写答案，再挑一个看起来相关的段落挂上编号。忠实度和引用准确率是两回事（第 9.2 节的代码）。
- 排查：逐句检查“被引段落是否蕴含这句话”，单独统计引用准确率。
- 处理：生成后做逐句蕴含校验，不支持的句子删掉或标注；提示里要求资料里没有就说没有。

**9. 索引和源文档不同步**

- 现象：文档已经改了或删了，答案还在引用旧内容；权限收回后，用户还能问出那篇文档的内容。
- 原因：增量更新只加不删；向量索引和 BM25 索引分别维护，一边更新了另一边没有；缓存里留着旧结果。
- 排查：定期抽样对比索引里的块和源文档的最新版本；权限变更后用该用户的身份跑一遍测试查询。
- 处理：按文档 ID 维护块映射，文档变更时删掉所有旧块再写新块，两个索引同一事务或同一任务里更新；缓存按权限和文档版本做键。

**10. Agentic RAG 和 Deep Research 跑飞**

- 现象：简单问题也搜十几轮；token 用量的长尾很重；同一个查询换着说法反复搜。
- 原因：没有预算和停止条件，或者“新信息”按返回条数判断而不是按内容去重（第 8.2 节）。
- 排查：看轨迹里的检索次数分布和重复查询比例；按问题类型统计成本。
- 处理：按复杂度给预算；检测重复查询；连续几轮无新内容就停；到预算时用已有结果作答并注明没覆盖的部分。

## 14 对比与取舍

### 14.1 检索方式

| | BM25 | 双塔稠密 | ColBERT | 交叉编码器 |
|---|---|---|---|---|
| 打分 | 词匹配，IDF × 饱和 TF | 两个向量的点积或余弦 | 每个查询 token 的 MaxSim 之和 | 拼接后整段过模型 |
| 可分解 | 是（倒排表） | 是 | 部分（token 向量可预存） | 否 |
| 在线计算 | 很小 | 编码查询 + 近邻搜索 | 编码查询 + MaxSim | 每个候选一次前向 |
| 存储 | 倒排表 | 每文档一个向量 | 每 token 一个向量 | 只存模型 |
| 擅长 | 精确词、编号 | 同义改写 | 细粒度匹配 | 精排 |
| 用在 | 召回 | 召回 | 召回或重排 | 重排 |

### 14.2 什么时候用什么

| 场景 | 建议 |
|---|---|
| 知识库很小（Contextual Retrieval 文章的参考是 20 万 token 以内） | 不做检索，全放进 prompt，配合 prompt 缓存；代价和权限问题见第 11.5 节 |
| 想“把知识微调进模型” | 先判断缺的是知识还是行为；事实放检索，格式和用法放微调，见第 11.8 节 |
| 文档结构清楚（手册、Wiki、代码） | 按结构切，块前加标题路径 |
| 大量编号、型号、代码标识符 | 通常要加 BM25 这类关键词检索路，做混合检索；嵌入模型对这类标识符区分得好时可以先评测再定 |
| 用户问法口语化、和文档措辞差别大 | 稠密检索；查询改写或 HyDE |
| 召回够了但排序不准 | 加交叉编码器重排 |
| 多跳问题 | 查询分解或 IRCoT；类型不集中时用 Agentic RAG |
| 开放研究问题 | Deep Research，先定预算和停止条件 |
| 代码库问答 | 考虑 grep 和读文件，不一定要向量索引 |

### 14.3 融合方法

| 方法 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| 分数直接相加 | 原始分数求和 | 简单 | 得分范围较大的检索器可能主导排序 |
| 归一化加权 | 每路用 min-max 或 z-score 归一化后再加权 | 能利用分数大小 | 权重要调，每个查询的分布不同 |
| RRF | 只看名次，Σ 1/(k + r) | 对分数尺度不敏感，平滑常数可在验证集上选择 | 丢掉了分数的间距信息 |
| 合并后统一重排 | 两路候选取并集交给交叉编码器 | 查询和文档可以联合编码 | 重排成本随候选数增长 |

## 资料

- 论文精读：[Search-R1](../../../papers/08-search-r1.md)
- Lewis 等，[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)，arXiv 2005.11401，2020-05
- Apache Lucene，[BM25Similarity](https://lucene.apache.org/core/9_9_0/core/org/apache/lucene/search/similarities/BM25Similarity.html) 文档与[源码](https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java)（默认 k1 = 1.2、b = 0.75，IDF 写法），2026-11 查阅
- Karpukhin 等，[Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)（DPR），arXiv 2004.04906，2020-04
- Khattab、Zaharia，[ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)，arXiv 2004.12832，2020-04
- Nogueira、Cho，[Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)，arXiv 1901.04085，2019-01
- Anthropic，[Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)，2024-09-19
- Gao 等，[Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496)（HyDE），arXiv 2212.10496，2022-12
- Trivedi 等，[Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509)（IRCoT），arXiv 2212.10509，2022-12
- Asai 等，[Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)，arXiv 2310.11511，2023-10
- Yan 等，[Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)，arXiv 2401.15884，2024-01
- Li 等，[Search-o1: Agentic Search-Enhanced Large Reasoning Models](https://arxiv.org/abs/2501.05366)，arXiv 2501.05366，2025-01
- Jin 等，[Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)，arXiv 2503.09516，2025-03
- Edge 等，[From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)，arXiv 2404.16130，2024-04（核对 v2：第 3.1 节流水线、第 3.3 节评测维度、第 4.1 节块大小和建索引耗时、第 5.1 节与表 2、附录 A.2）
- Microsoft，[GraphRAG Query overview](https://microsoft.github.io/graphrag/query/overview/)，官方文档，2026-12 查阅（global、local、DRIFT、basic 四种查询）
- Auer 等，[Docling Technical Report](https://arxiv.org/abs/2408.09869)，arXiv 2408.09869，2024-08（第 3.2 节版面分析和 TableFormer、第 3.3 节装配与导出、OCR 耗时）
- Anthropic，[Citations](https://platform.claude.com/docs/en/build-with-claude/citations)，官方文档，2026-12 查阅（字符区间、页码区间、内容块下标三种定位）
- Ovadia 等，[Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs](https://arxiv.org/abs/2312.05934)，arXiv 2312.05934，2023-12（v3 2024-01）。第 4.3 节时事数据集，表 2，第 6 节改写数量与解释
- Gekhman 等，[Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904)，arXiv 2405.05904，2024-05（EMNLP 2024）。第 3 节 SliCK，第 4.1 到 4.4 节拟合速度、早停与过滤，第 5 节 MaybeKnown
- Allen-Zhu、Li，[Physics of Language Models: Part 3.1, Knowledge Storage and Extraction](https://arxiv.org/abs/2309.14316)，arXiv 2309.14316，2023-09（v3 2024-07）。Result 2 到 5：无增强时 9.7%，multi5+permute 时 96.6%，探针
- Allen-Zhu、Li，[Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws](https://arxiv.org/abs/2404.05405)，arXiv 2404.05405，2024-04。第 5 节 Result 1（1000 次曝光约 2 bit/参数），第 6 节 Result 4（100 次约 1 bit/参数）
- Yang 等，[Synthetic continued pretraining](https://arxiv.org/abs/2409.07431)，arXiv 2409.07431，2024-09（v2 2024-10）。第 3 节 QuALITY 设定，第 4.2 节图 2，第 5 节表 3 与 RAG 叠加
- Zhang 等，[RAFT: Adapting Language Model to Domain Specific RAG](https://arxiv.org/abs/2403.10131)，arXiv 2403.10131，2024-03（v2 2024-06）。第 3 节数据构造，表 1，第 4.4 节图 5，第 5.1 节图 6
- Meng 等，[Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229)（MEMIT），arXiv 2210.07229，2022-10。摘要：GPT-J、GPT-NeoX 上上千条编辑
- Cohen 等，[Evaluating the Ripple Effects of Knowledge Editing in Language Models](https://arxiv.org/abs/2307.12976)，arXiv 2307.12976，2023-07（TACL 2024）。摘要：RippleEdits 5K 条编辑，上下文编辑基线最好
- Anthropic，[How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)，2025-06-13
- Liu 等，[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)，arXiv 2307.03172，2023-07
- Es 等，[Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)，arXiv 2309.15217，2023-09
- Wei 等，[BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents](https://arxiv.org/abs/2504.12516)，arXiv 2504.12516，2025-04
