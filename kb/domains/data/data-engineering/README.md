# 文档、结构化查询与数据质量

> 预计 180 分钟 · [配套练习](questions.md)
> 前置：[core/09 Agent 评测](../../evaluation/evaluation/README.md)（评测集与分数的可靠性）、[core/11 后训练基础](../../training/post-training-basics/README.md)（SFT 数据长什么样）
> 相关：[training/01 轨迹数据](../../training/trajectory-data/README.md)（拒绝采样、合成质量控制、MinHash/LSH、配比）、[core/14 Embedding 与向量检索](../embedding-retrieval/README.md)（嵌入相似度）、[evaluation/01 评测设计](../../evaluation/eval-design/README.md)（评测集构造与统计检验）

## 1 一条训练样本如何追溯到原始资料

一张年报表格被转成三段摘要，进了检索库、训练集和测试集。后来发现表头写的是“万元”，摘要却按元解释。要纠正错误，先得查到同一份源文件衍生了哪些数据。若只按网址划分训练与测试样本，还可能把同一道问题的答案同时放进两边。

数据管线应能回答三个问题。哪些资料进入了当前版本，筛选时据何保留或删除，评测集变化后哪些样本需要重新检查。记录来源、内容指纹和每一步筛选依据，才能在质量指标变化时追查受影响的样本。

相关推导见[training/01](../../training/trajectory-data/README.md)、[evaluation/01](../../evaluation/eval-design/README.md)、[evaluation/02 第 5.3 节](../../evaluation/llm-as-judge/README.md#53-cohens-kappa从定义推导)。

**本章符号**：

| 符号 | 含义 |
|---|---|
| t | 质量分数的阈值，分数 ≥ t 的样本保留 |
| π | 候选数据里“好样本”的比例 |
| S₁(t)、S₀(t) | 好样本、差样本的分数 ≥ t 的概率（生存函数） |
| r(t)、P(t) | 保留率、保留下来的样本里好样本的比例（精度） |
| n | n-gram 的长度（词数） |
| L、M、V | 评测题长度、训练语料长度、词表大小（第 5 节的模型） |
| ε | 泄漏题被改动的比例（每个词独立被换掉的概率） |
| c、a₀、a_c | 评测集被污染的比例、模型在干净题和污染题上的准确率 |
| p_o、p_e | 实际一致率、偶然一致率 |
| m | 每题的标注人数 |

## 2 数据管线的分层

![数据管线七层：采集、解析、过滤、去重、去污染、标注/合成、版本化，每层都输出删掉的样本](assets/data-pipeline.svg)

| 层 | 输入 → 输出 | 典型做法 | 失败方式（通常不报错） |
|---|---|---|---|
| 采集 | URL 列表、数据集清单、日志 → 原始文件 | 爬虫、下载公开集、导出业务日志 | 来源和许可证没记下；同一来源被抓两次；采样窗口偏（只抓到工作日） |
| 解析 | HTML、PDF、JSON → 纯文本或结构化样本 | 正文抽取、表格和代码块保留、编码归一 | 导航栏和版权声明混进正文；公式、代码缩进丢失；乱码 |
| 过滤 | 样本 → 保留的样本 + 每条的分数 | 语言识别、规则过滤、模型打分 | 阈值删掉某一类好数据（方言、少数话题、代码）；分数分布随来源漂移 |
| 去重 | 样本 → 去重后的样本 + 重复簇 ID | 归一化后哈希、段落哈希、MinHash | 归一化太弱查不出，太强误伤；留下的是低质量的那份 |
| 去污染 | 训练样本 + 评测集 → 删掉重合部分 | n-gram 重叠、嵌入相似度、模型复核 | 评测集更新了但没重跑；改写过的题查不出 |
| 标注/合成 | 样本 → 标签、偏好对、合成样本 | 人工标注、模型打分、拒绝采样 | 标注指南有歧义；多数票被不可靠的标注者带偏；合成数据和被测模型同源 |
| 版本化 | 以上全部 → 带版本号的清单 | 样本级来源字段、内容哈希、流水线配置 | 训练和评测各自用了哪一版说不清；删除请求找不到样本 |

对被过滤的样本，按允许的保留范围记录标识、原因和分数。未经许可的原文无需跟着进入审计记录。每一步的配置版本都进入最终清单（第 8 节）。同一批文件换用不同的版面解析器，就可能得到不同的训练样本。

DeepSeekMath 的数学语料管线是一个完整的实例：用 fastText 从 Common Crawl 迭代召回数学网页，再按 10-gram 去污染，细节见 [papers/02 第 2.8 节](../../../papers/02-deepseekmath-grpo.md#28-rl-的起点预训练语料与-sft第-23-节)。

### 2.1 文档解析与版面理解

一份虚构的运营简报上半页是双栏文字，下面横跨两栏排了一张表。左栏第二行的纵坐标比右栏第一行大。如果把所有文本框按纵坐标排序，两个段落会交替出现。换成先按横坐标排，又会把跨栏标题和表格插进左栏。段落边界和表头关系要在拼接文本之前确定。

```mermaid
flowchart LR
    A[版面区域与页码] --> B{区域有可靠文本层吗}
    B -->|有| C[字符与原始位置]
    B -->|无| D[区域 OCR 与置信度]
    C --> E[统一坐标与去除重叠]
    D --> E
    E --> F[段落顺序与标题层级]
    E --> G[表头树与单元格跨度]
    F --> H[带来源的文档结构]
    G --> H
```

**从页面还原阅读顺序**。先给每个区域保留页码和边界框。将旋转页、裁切页和扫描图映射到同一坐标系，保存逆变换以供引用定位。对正文，可以让贯穿整页宽度的标题或表格划分上下区域，在区域内部按栏、栏内按行排列。跨栏浮动图若插入段落中间，另存图题与正文的引用关系。遇到重叠框或顺序成环，保留局部图像等待复查，避免强制拼成一句话。

**引用框怎样回到原页**。假设先裁切页面，再用原尺寸的两倍渲染裁切区，最后将图像顺时针旋转 90° 供 OCR 识别。取页面左上角为原点，纵轴向下，框的坐标表示边界。原页坐标先减裁切偏移，再乘图像缩放比例。旋转前图像高为 `H`，其边界点 `(x, y)` 旋转后位于 `(H − y, x)`。把 OCR 的检测框还原时，按相反的顺序撤销这三次变换。

```python
left, top, scale, height = 40, 120, 2, 400


def page_point(u, v):
    return left + v / scale, top + (height - u) / scale


# OCR 检测框为 (240, 60) 到 (280, 180)，取四个角计算外接矩形。
corners = [page_point(u, v) for u in (240, 280) for v in (60, 180)]
xs, ys = zip(*corners)
assert (min(xs), min(ys), max(xs), max(ys)) == (70, 180, 130, 200)
assert page_point(0, 0) == (40, 320)
assert page_point(height, 0) == (40, 120)
```

若存的是像素索引，最后一行是 `H − 1`。若存的是连续边界，整张图的下边界是 `H`。这两个定义差一个像素。实际 PDF 可能另有页面原点和旋转信息，应记录每次变换的矩阵与坐标单位，最后把框叠加到原页检查。斜向文本保留四边形可以避免外接矩形误盖邻行。原始 PDF 与渲染器的坐标约定可对照 [PyMuPDF 坐标说明](https://pymupdf.readthedocs.io/en/latest/app3.html#origin-point-point-size-and-y-axis)。

**从文本层和图像取字**。页面能选中文字，只说明存在文本层。抽取结果若大量出现替代字符，或文本框与可见内容明显偏离，可只对该区域做光学字符识别（OCR）。同一行同时有文本层和 OCR 结果时，先按位置配对，再比较读数。若小数点、括号或负号不一致，保留两份候选和原图位置。直接按字符串去重会把相邻两列恰好相同的金额合并。

**恢复单元格语义**。表格检测给出区域，结构识别给出行列、合并跨度和表头层级。两者分开评估。假设一张表的列标题分为“实际”和“预算”两组，各有“上期”和“本期”两列。第 8 页写着单位为万元，第 9 页续表只印了数据行。只有在表号、列位置和表头层级都能对上时，才把上一页的表头和单位带下来。相邻页的另一张表也可能有同样的列数。

| 行项目 | 实际 / 上期 | 实际 / 本期 | 预算 / 上期 | 预算 / 本期 |
|---|---:|---:|---:|---:|
| 运费 | 9 | 12 | 11 | 15 |

下例用列区间还原合并表头。区间左闭右开。若只按末级列名建字典，预算值会覆盖实际值。两种解析都能正确读出四个数字。

```python
headers = [(0, 2, "实际"), (2, 4, "预算")]
period = ["上期", "本期", "上期", "本期"]
values = [9, 12, 11, 15]
assert dict(zip(period, values))["本期"] == 15  # 丢了上级表头
cells = {}
for col, amount in enumerate(values):
    group, = [name for lo, hi, name in headers if lo <= col < hi]
    key = ("运费", group, period[col])
    assert key not in cells
    cells[key] = {"yuan": amount * 10_000, "source": (9, 1, col + 1), "header_page": 8}
actual = cells["运费", "实际", "本期"]
assert actual["yuan"] == 120_000 and actual["source"] == (9, 1, 2)
assert cells["运费", "预算", "本期"]["yuan"] == 150_000
```

这段实验从已识别的结构开始，验证的是表头关联。若引入原始页面，还应分别统计字符错误率、成对阅读顺序正确率、单元格与完整表头匹配率、数字连同单位和符号的准确率。只统计识别出来的单元格会漏算整行缺失，分母应来自标注表。最终回放“本期实际运费”这类问题，要求答案能定位到金额所在行和单位所在页。

在电子表格中还要保留工作表名、单元格地址、公式和缓存值，明确是否重算。文档有可用的原生段落样式、合并单元格信息或公式源码时，保留这些结构与渲染结果的对应关系。翻译回写可以通过节点 ID 替换可译的文本，重新渲染后检查跨页、溢出和数字变化。供检索使用的段落如何切分见[结构化切块](../rag-search/README.md#33-复杂文档表格附件和版面结构)。可对照 [Docling 技术报告](https://arxiv.org/abs/2408.09869)中的版面分析和表格结构识别任务。

### 2.2 NL2SQL 与数据分析

“按地区统计六月到账退款额，只看含有图书的订单。”这里的金额可以指整单的退款，也可以指图书行项目的退款。若退款表没有商品行分摊，第二个问题无法从现有数据唯一还原。下面采用第一种定义，即订单含图书便计入其所有符合时间条件的退款。

先做模式链接（schema linking），将用户用词对到实际字段和表之间的关联键。列名相似度可以产生候选，表的粒度和关联方向决定用哪条路径。金额用整数分，日期已按业务时区归一为日，订单地区取订单创建时的快照。

| 数据关系 | 每行代表什么 | 在统计中的职责 |
|---|---|---|
| `orders(id, region)` | 一个订单 | 按地区分组，每单一个地区 |
| `items(order_id, line_id, category)` | 一行商品 | 判断该订单是否包含图书 |
| `refunds(refund_id, order_id, paid_on, cents)` | 一笔到账退款 | 过滤到账日，按退款流水求和 |

将两张明细表按订单号直接连接，若一个订单有 $m$ 行图书、$n$ 笔退款，就会得到 $mn$ 行。每笔退款被重复计算 $m$ 次。把商品表变成存在性条件，可以保留退款流水的粒度。下面在内存中以常量构造数据，只执行只读查询。

```python
import sqlite3

def amount(two_lines, variant):
    data = """WITH orders(id, region) AS (VALUES (1, '华东'), (2, '华西')),
      items(order_id, line_id, category) AS
        (VALUES (1, 1, '图书'), (1, 2, :category), (2, 1, '文具')),
      refunds(refund_id, order_id, paid_on, cents) AS (VALUES
        (1, 1, '2025-06-01', 500), (2, 1, '2025-06-30', 500),
        (3, 1, '2025-07-01', 800), (4, 2, '2025-06-20', 300))"""
    agg = "SUM(DISTINCT r.cents)" if variant == "distinct" else "SUM(r.cents)"
    join, condition = "", ""
    if variant == "exists":
        condition = "AND EXISTS (SELECT 1 FROM items i WHERE i.order_id=o.id AND i.category='图书')"
    else:
        join = "JOIN items i ON i.order_id=o.id AND i.category='图书'"
    query = f"""{data} SELECT o.region, {agg} FROM orders o
        JOIN refunds r ON r.order_id=o.id {join}
        WHERE r.paid_on >= :start AND r.paid_on < :stop {condition}
        GROUP BY o.region"""
    args = dict(category="图书" if two_lines else "文具", start="2025-06-01", stop="2025-07-01")
    db = sqlite3.connect(":memory:")
    try:
        return db.execute(query, args).fetchall()
    finally:
        db.close()

assert amount(False, "join") == amount(False, "exists") == [("华东", 1000)]
assert amount(True, "join") == [("华东", 2000)]
assert amount(True, "distinct") == [("华东", 500)]
assert amount(True, "exists") == [("华东", 1000)]
```

`DISTINCT` 作用于金额时，两笔合法的同额退款会合成一笔。应依据业务标识确定唯一性。若源表还保留每笔退款的多个状态版本，先按流水版本确定截至查询时刻的有效记录。`EXISTS` 只能消除商品表引入的重复，无法自动处理源表重复。

#### 统计截止时刻与到账日期

对同一笔退款，六月的到账记录在七月被撤销。六月结账时看到的金额和今天回看六月的有效金额可以不同。这里假设每笔退款的修订号严格递增，撤销会取代原状态，字段 `known_on` 表示系统第一次看到该版本的日期。若业务采用独立的冲正流水，应按记账规则汇总正负发生额，不能套用这个替代模型。

```mermaid
flowchart LR
    A[全部流水版本] --> B[按可见时刻截取快照]
    B --> C[按退款 ID 选最高修订号]
    C --> D{仍有效且在六月到账吗}
    D -->|是| E[按地区汇总并核对笔数]
    D -->|否| F[排除并保留原因]
```

下面的窗口函数为每笔退款单独排序。若在窗口计算前就剔除 `void`，撤销记录会消失，原来的到账状态又会成为可见的最新版本。

```python
import sqlite3
from contextlib import closing

sql = """WITH ledger(id, rev, known_on, paid_on, status, cents) AS (VALUES
    (1, 1, '2025-06-15', '2025-06-15', 'paid', 500),
    (1, 2, '2025-07-03', NULL, 'void', 500),
    (2, 1, '2025-06-30', '2025-06-30', 'paid', 700)),
ranked AS (
    SELECT *, row_number() OVER (PARTITION BY id ORDER BY rev DESC) AS pos
    FROM ledger WHERE known_on < :cutoff
)
SELECT count(*), sum(cents) FROM ranked
WHERE pos = 1 AND status = 'paid'
  AND paid_on >= '2025-06-01' AND paid_on < '2025-07-01'"""

with closing(sqlite3.connect(':memory:')) as db:
    def total(cutoff, query=sql):
        return db.execute(query, {'cutoff': cutoff}).fetchone()

    assert total('2025-06-01') == (0, None)
    assert total('2025-07-01') == (2, 1200)
    assert total('2025-07-04') == (1, 700)
    wrong = sql.replace('FROM ledger WHERE', "FROM ledger WHERE status = 'paid' AND")
    assert total('2025-07-04', wrong) == (2, 1200)
```

`cutoff` 采用不含右端点的日期。窗口只对可见记录排序，同一笔退款的修订号需要唯一。若存在同版本冲突，先核对上游记录。没有符合条件的行时，SQLite 的 `count(*)` 返回 0，`sum(cents)` 返回 `NULL`。对账时还可增加 `count(cents)`，借此区分缺失金额和没有流水。具体语义见 SQLite 的[窗口函数](https://www.sqlite.org/windowfunctions.html)与[聚合函数](https://www.sqlite.org/lang_aggfunc.html)。

#### 从查询到报告

将已确认的指标、维度、时间范围和过滤条件保存成结构化请求。常见指标由模板生成查询，超出模板的组合再选择表、连接路径和聚合函数。执行前检查解析树中的关系和操作是否在允许范围内，通过只读数据服务执行，限制扫描规模和耗时。参数绑定适用于筛选值，表名与聚合表达式来自受控目录。限制返回行数未必减少聚合之前的扫描量。

分析多个指标时，分别聚合到共同粒度再合并，保留币种、时间范围和来源版本。图表明确显示“含图书订单的到账退款额”，不能把标题缩成“图书退款额”。若某地区没有行，先判断是查询结果为空还是数据未到齐，只有在数据完整并且指标定义允许时才补零。

**怎样评测查询**。按问题分别记录字段链接、可执行性和结果等价。无排序要求时按保留重复项的多重集合比较，有排名要求时连同顺序和并列规则一起核对。上面两种查询在第一份数据上结果相同，加入第二行图书才显出错误。按这个思路构造空组、重复金额、月界、缺失维度等反例。多组数据上的一致性仍然不能证明任意数据上都等价，参见 [Zhong 等的测试套件评测](https://arxiv.org/abs/2010.02840)。

## 3 质量过滤

### 3.1 规则过滤

规则过滤用便宜、可解释的统计量删掉明显不是“正常文本”的样本。Gopher（Rae 等，arXiv 2112.11446，附录 A.1.1）给 MassiveWeb 定的规则是常被引用的一套：

- 词数不在 50 到 100,000 之间，或平均词长不在 3 到 10 个字符之间，删；
- `#` 或省略号与词数之比大于 0.1，删；
- 超过 90% 的行以项目符号开头，或超过 30% 的行以省略号结尾，删；
- 少于 80% 的词含有字母，删；
- 不含 the、be、to、of、and、that、have、with 中至少两个词（停用词过滤），删。用来挡掉“看起来是英文、实际不是连贯英文”的页面。

另有一组重复度规则（同一附录，表 A1）：重复行占比超过 0.30、重复段落占比超过 0.30、重复行的字符占比超过 0.20、重复段落的字符占比超过 0.20；出现最多的 2、3、4-gram 字符占比分别超过 0.20、0.18、0.16；重复的 5 到 10-gram 字符占比从 0.15 逐级降到 0.10。超过任何一个阈值就删。

为什么既算“重复行占比”又算“重复行的字符占比”：前者抓“很多短的重复行”（导航栏、标签云），后者抓“少数几段很长的重复”（同一段正文贴了两次）。下面的代码各给一个例子。

这些阈值是在英文网页上定的。FineWeb（Penedo 等，arXiv 2406.17557，第 3.5、3.6 节）在这套规则之上做了消融，有两点值得记住：

- **单条规则删掉的量差别很大**。C4 的“行必须以标点结尾”规则单独用时提升最大，但删掉约 30% 的 token；C4 其余规则合起来只删约 7%。FineWeb 最终没用这一条。
- **阈值可以从数据里找**。FineWeb 拿一个快照的两个版本当“高质量”和“低质量”参照（第 4.3 节会讲它们怎么来的），比较 50 多个统计量的分布，在低质量版本密度更高的区间设阈值，得到 16 个候选；在 28B token 的消融里挑出 3 条：以标点结尾的行占比 ≤ 0.12（删 10.14% 的 token）、重复行的字符占比 ≥ 0.1（删 12.47%；Gopher 的阈值是 0.2）、短于 30 个字符的行占比 ≥ 0.67（删 3.73%），三条合起来删约 22%。

规则的盲区是“格式正常、内容空洞”的文本（SEO 软文、模板生成的页面），这要靠模型过滤（第 3.3 节）。

### 3.2 实现：Gopher 式规则过滤

阈值按 Gopher 附录 A.1.1 和表 A1；只实现了长度、词长、符号比、项目符号、省略号、字母词、停用词和两条重复行规则。“重复”的口径（每种行第一次出现不算重复）是本文自定的，论文没有给出计数细节。

```python
import re

STOP = {"the", "be", "to", "of", "and", "that", "have", "with"}   # Gopher 附录 A.1.1 的 8 个词
BULLETS = ("•", "-", "*", "·")

def gopher_like(doc):
    """返回第一条不通过的规则名；全部通过返回 None。阈值按 Gopher 附录 A.1.1 与表 A1。"""
    words = doc.split()
    lines = [l for l in doc.splitlines() if l.strip()]
    n = len(words)
    if not 50 <= n <= 100_000:
        return "word_count"
    if not 3 <= sum(map(len, words)) / n <= 10:
        return "mean_word_len"
    if doc.count("#") / n > 0.1 or (doc.count("...") + doc.count("…")) / n > 0.1:
        return "symbol_ratio"
    if sum(l.lstrip().startswith(BULLETS) for l in lines) / len(lines) > 0.9:
        return "bullet_lines"
    if sum(l.rstrip().endswith(("...", "…")) for l in lines) / len(lines) > 0.3:
        return "ellipsis_lines"
    if sum(bool(re.search(r"[A-Za-z]", w)) for w in words) / n < 0.8:
        return "alpha_words"
    if len(STOP & {w.lower().strip(".,;:!?") for w in words}) < 2:
        return "stop_words"
    f_line, f_char = dup_line_stats(lines)
    if f_line > 0.30:
        return "dup_line_frac"
    if f_char > 0.20:
        return "dup_line_char_frac"
    return None

def dup_line_stats(lines):
    """重复行占比、重复行字符占比。口径（本文自定）：每种行第一次出现不算重复"""
    seen, dup_lines, dup_chars = set(), 0, 0
    for l in lines:
        if l in seen:
            dup_lines += 1; dup_chars += len(l)
        seen.add(l)
    return dup_lines / len(lines), dup_chars / sum(map(len, lines))

good = ("The committee met on Tuesday to review the budget. Members agreed that the plan "
        "should be revised with clearer targets, and the chair asked staff to prepare a draft "
        "of the new schedule. Several speakers noted that costs have risen over the past year, "
        "so the reserve fund will be used to cover the gap until the next review in spring.")
short = "Buy cheap flights now. Best prices of the year."
seo = " ".join(["cheap flights london paris deals discount tickets booking"] * 8)
tags = good + " " + " ".join(f"#tag{i}" for i in range(12))
nav = good + "\n" + "\n".join(["Home | About | Contact | Login"] * 4 + ["Privacy policy and cookies"] * 3)
quote = "\n".join([good, good, "Posted by admin", "Tags: budget", "Share this", "Comments (0)"])  # 一段长正文被贴了两次

result = {k: gopher_like(v) for k, v in
          dict(good=good, short=short, seo=seo, tags=tags, nav=nav, quote=quote).items()}
print(result)
assert result == {"good": None, "short": "word_count", "seo": "stop_words",
                  "tags": "symbol_ratio", "nav": "dup_line_frac", "quote": "dup_line_char_frac"}
# nav：8 行里 5 行是重复（导航 4 行 → 3 行重复，隐私声明 3 行 → 2 行重复）
f_line, f_char = dup_line_stats([l for l in nav.splitlines() if l.strip()])
assert f_line == 5 / 8
# quote：6 行里只有 1 行重复（0.17 < 0.30），但这一行占了约 47% 的字符。两个指标各管一种情况
q_line, q_char = dup_line_stats(quote.splitlines())
print(f"nav 重复行 {f_line:.3f}；quote 重复行 {q_line:.3f}、重复字符 {q_char:.3f}")
assert q_line == 1 / 6 and 0.4 < q_char < 0.5
```

```text
{'good': None, 'short': 'word_count', 'seo': 'stop_words', 'tags': 'symbol_ratio', 'nav': 'dup_line_frac', 'quote': 'dup_line_char_frac'}
nav 重复行 0.625；quote 重复行 0.167、重复字符 0.466
```

`seo` 是一串重复的关键词，词数、词长、符号比都正常，挡住它的是停用词规则；`nav` 是正文后面挂了一堆导航行，按行数算重复占 0.625；`quote` 只有 1 行重复，行数占比 0.167 过得去，字符占比 0.466 过不去。

### 3.3 模型过滤

规则可以直接核对格式、重复度和可执行约束。需要按内容或领域筛选时，也可训练分类器或请模型评分。以下三种方法的分数含义不同。

| 做法 | 打分方式 | 出处或实例 | 代价与偏差 |
|---|---|---|---|
| 线性分类器（fastText 一类） | 用“正例集”（维基、教材、人工挑的高质量页面）和“负例集”（随机网页）训一个 n-gram 词袋分类器，分数是正类概率 | fastText（Joulin 等，arXiv 1607.01759）；DeepSeekMath 用 OpenWebMath 当种子迭代召回数学网页 | 极便宜，CPU 上能跑全量；学到的是“像不像正例集”，正例集的偏差会原样放大 |
| 困惑度过滤 | 在目标域（如维基）上训一个小语言模型，困惑度越低越像目标域 | CCNet（Wenzek 等，arXiv 1911.00359，第 3.4 节）：每种语言用维基训 5-gram Kneser-Ney 模型（KenLM），按困惑度三等分成 head、middle、tail | 重复、模板化的文本困惑度也低；Gopher 附录 A.1.1 明确说高似然不等于高质量，没有采用 |
| LLM 打分 + 蒸馏 | 用大模型按评分标准给一批样本打分，再训一个小分类器去打全量 | FineWeb-Edu（arXiv 2406.17557，第 4 节）：Llama-3-70B-Instruct 给 46 万网页打 0 到 5 分的“教育价值”，在 41 万条上训线性回归头，阈值取 3，验证集 F1 为 82%（论文报告） | 评分标准决定了留下什么；FineWeb-Edu 的提示特意限定在中小学知识，避免偏向 arXiv 摘要这类高技术页面 |

三者的共同点：分数只是“像不像某个参照”，阈值决定删多少。下一节把这个“删多少”和“删对多少”的关系写成式子。

### 3.4 阈值、保留率与精度（推导）

设候选数据里好样本占比 π。好样本的分数分布记为 f₁，差样本记为 f₀；保留分数 ≥ t 的样本。定义生存函数 S₁(t) = P(分数 ≥ t | 好)，S₀(t) = P(分数 ≥ t | 差)。由全概率公式：

```text
保留率   r(t) = π S₁(t) + (1 − π) S₀(t)
精度     P(t) = π S₁(t) / r(t)               保留的样本里好样本的比例
好样本召回     S₁(t)                          好样本被留下的比例
```

**精度随阈值单调吗**。把精度改写成：

```text
P(t) = 1 / ( 1 + ((1 − π)/π) · S₀(t)/S₁(t) )
```

P(t) 随 t 上升，当且仅当 S₀(t)/S₁(t) 随 t 下降。分数满足“单调似然比”（f₁/f₀ 随分数上升）时这一条成立，例如两个等方差高斯。把所有分数乘以 2 会改变校准，却保持排序和各个保留集合不变。若实测精度回落，先看高分段还剩多少标注，再检查该段是否集中出现某类误判。

**按目标精度选阈值**。目标精度 p\*，由上式反解：

```text
P(t) ≥ p*   ⇔   S₀(t)/S₁(t) ≤ π(1 − p*) / ((1 − π) p*)
```

在满足条件的阈值里取最小的那个（保留最多）。π = 0.4、p\* = 0.9 时右边是 0.4 × 0.1 / (0.6 × 0.9) ≈ 0.0741。

**由此推出两点**：

1. **π 变了，同一个阈值的精度就变了**。右边的界和 π 有关：换到好样本更少的数据源，同样的 S₀/S₁ 给出更低的精度。下面的代码里 π 从 0.4 降到 0.2，阈值不变，精度从 0.90 掉到 0.77。所以阈值要按数据源分别标定，或者至少在新源上抽样复核。
2. **小样本测量的误差**。按点估计选取刚好达标的阈值，容易选中精度被高估的候选。第 3.5 节以 [Wilson 下界](../../evaluation/eval-design/README.md#62-wilson-区间通过率接近-0-或-1-时) 代替点估计。该组模拟中，阈值未达标的比例下降，但通过筛选的样本也减少。

**调阈值与验收要分开**。单个固定阈值的 Wilson 下界只能给出近似的逐点置信水平。反复用同一批标注筛选阈值，会把偶然的高分也选进来。可以用第一批标注找阈值，锁定后用第二批独立抽样的标注验收。若验收失败又调了阈值，下次需换一批验收数据。

### 3.5 实现：精度-保留率曲线与按目标精度选阈值

模拟一个已知标签的质量分类器：好样本分数 ~ N(1, 1)，差样本 ~ N(−1, 1)，π = 0.4。先用 20 万条样本验证闭式曲线，再演示选阈值。容差按二项比例的标准误取 5 个 SE。

```python
import math
import numpy as np

rng = np.random.default_rng(0)
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))

# 模拟：质量分类器的分数。好文档 ~ N(+1, 1)，差文档 ~ N(−1, 1)，好文档占比 π = 0.4
pi, mu = 0.4, 1.0
N = 200_000
y = rng.random(N) < pi
s = np.where(y, rng.normal(mu, 1, N), rng.normal(-mu, 1, N))

def curve_closed(t, pi=pi):
    """保留率 r(t) = π S1(t) + (1−π) S0(t)；精度 P(t) = π S1(t) / r(t)。S 是生存函数"""
    s1, s0 = 1 - Phi(t - mu), 1 - Phi(t + mu)
    r = pi * s1 + (1 - pi) * s0
    return r, pi * s1 / r, s1                       # 保留率、精度、好文档召回

ts = np.linspace(-2, 3, 26)
for t in ts:
    keep = s >= t
    k = keep.sum()
    r, p, _ = curve_closed(t)
    # 容差：保留率 SE = sqrt(r(1−r)/N)，精度 SE = sqrt(p(1−p)/k)；取 5 个 SE
    assert abs(keep.mean() - r) < 5 * math.sqrt(r * (1 - r) / N)
    assert abs(y[keep].mean() - p) < 5 * math.sqrt(p * (1 - p) / k)

for t in (-1.0, 0.0, 0.5, 1.0, 2.0):            # 精度-保留率曲线上的几个点（闭式）
    r, p, rec = curve_closed(t)
    print(f"t={t:+.1f}  保留率 {r:.3f}  精度 {p:.3f}  好文档召回 {rec:.3f}")

# 1) 精度随阈值单调升、保留率单调降（等方差高斯的似然比单调）
R, P, _ = np.array([curve_closed(t) for t in ts]).T
assert np.all(np.diff(P) > 0) and np.all(np.diff(R) < 0)

# 2) 按目标精度选阈值：在满足 P(t) ≥ 0.9 的阈值里取最小的那个（保留最多）
fine = np.linspace(-3, 4, 7001)
P_f = np.array([curve_closed(t)[1] for t in fine])
t90 = fine[np.argmax(P_f >= 0.9)]
r90, p90, rec90 = curve_closed(t90)
print(f"t*={t90:.3f} 保留率={r90:.3f} 精度={p90:.3f} 好文档召回={rec90:.3f}")
# 闭式反解：P ≥ p* ⇔ S0/S1 ≤ π(1−p*)/((1−π)p*) = 0.0741
assert abs(t90 - 0.683) < 0.002 and abs(r90 - 0.277) < 0.002 and abs(rec90 - 0.624) < 0.002

# 3) 只有 m 条人工标注时：用点估计选阈值，真实精度约一半概率低于目标；用 Wilson 下界选更稳
def wilson_lo(k, n, z=1.645):
    if n == 0: return 0.0
    p = k / n; d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d

def pick(ss, yy, target, lower):
    best = None
    for t in np.sort(ss)[::-1]:                     # 从高到低扫阈值，保留越来越多
        kept = yy[ss >= t]
        est = wilson_lo(kept.sum(), kept.size) if lower else kept.mean()
        if kept.size >= 20 and est >= target:
            best = t                                # 仍满足目标，就继续往低处放
    return best

m, reps = 400, 300
miss, none, kept_r = {False: 0, True: 0}, {False: 0, True: 0}, {False: [], True: []}
for _ in range(reps):
    yy = rng.random(m) < pi
    ss = np.where(yy, rng.normal(mu, 1, m), rng.normal(-mu, 1, m))
    for lower in (False, True):
        t = pick(ss, yy, 0.9, lower)
        if t is None:                                # 一个阈值都达不到：这一批不保留，不算失守
            none[lower] += 1; continue
        miss[lower] += curve_closed(t)[1] < 0.9
        kept_r[lower].append(curve_closed(t)[0])
for k in (False, True):
    print("Wilson 下界" if k else "点估计", "低于目标的比例", round(miss[k] / (reps - none[k]), 3), "无阈值", none[k],
          "平均保留率", round(float(np.mean(kept_r[k])), 3))
# 300 次重复，比例的 SE ≤ sqrt(0.25/300) ≈ 0.029；点估计的期望约 0.5，Wilson 约 0.05
assert miss[False] / reps > 0.5 - 3 * 0.029 and miss[True] / (reps - none[True]) < 0.05 + 3 * 0.029
assert np.mean(kept_r[True]) < np.mean(kept_r[False])          # 代价：保留得更少

# 4) 同一阈值换到好文档占比 π = 0.2 的新数据源，精度从 0.90 掉到约 0.77
_, p_shift, _ = curve_closed(t90, pi=0.2)
print(f"π=0.2 时同一阈值的精度 {p_shift:.3f}")
assert abs(p_shift - 0.772) < 0.001
```

```text
t=-1.0  保留率 0.691  精度 0.566  好文档召回 0.977
t=+0.0  保留率 0.432  精度 0.780  好文档召回 0.841
t=+0.5  保留率 0.317  精度 0.873  好文档召回 0.691
t=+1.0  保留率 0.214  精度 0.936  好文档召回 0.500
t=+2.0  保留率 0.064  精度 0.987  好文档召回 0.159
t*=0.683 保留率=0.277 精度=0.900 好文档召回=0.624
点估计 低于目标的比例 0.55 无阈值 0 平均保留率 0.282
Wilson 下界 低于目标的比例 0.065 无阈值 38 平均保留率 0.192
π=0.2 时同一阈值的精度 0.772
```

在这组模拟里，阈值从 −1 升到 2，保留率从 0.691 降到 0.064，精度从 0.566 升到 0.987，好样本召回从 0.977 降到 0.159。目标精度 0.9 对应 t\* ≈ 0.683，保留 27.7% 的数据，好样本只留下 62.4%。若要保留更多好样本，需要改变精度目标或提高分类器的区分能力。400 条标注、按点估计选阈值，300 次重复里有 55% 的真实精度低于 0.9；按 Wilson 下界选，只有 6.5%，平均保留率从 0.282 降到 0.192，另有 38 次连一个达标的阈值都找不到。最后一行是推论 1：π 降到 0.2，同一阈值的精度只剩 0.772。

## 4 去重

### 4.1 为什么要去重

Lee 等（arXiv 2107.06499）在 C4、RealNews、LM1B、Wiki-40B 四个数据集上做了系统的去重实验，论文报告：

- **重复很普遍**。按近似去重（NearDup）算，C4 有 3.04%、RealNews 有 13.63% 的训练样本是近重复（表 2）；按 50 token 的精确子串（ExactSubstr）算，C4 有 7.18% 的 token 落在重复子串里（表 3）。C4 里有一句 61 个词的英文句子重复了 6 万多次。
- **重复会被背出来**。在原始 C4 上训的 1.5B 模型，无提示生成的 token 里超过 1% 属于从训练集原样复制的 50 token 片段；去重后降到约 0.1%，约 10 倍（表 4）。
- **重复会污染评测**。C4 验证集里有 4.60% 的样本和训练集有近重复（表 2）。在没去重的数据上算的验证集困惑度偏乐观。

“去重让模型更好”的具体含义是：用更少的训练步数达到相同或更好的困惑度，背诵大幅减少。它不保证所有下游任务都涨。

### 4.2 去重的粒度

| 粒度 | 怎么做 | 抓得到 | 抓不到 / 副作用 |
|---|---|---|---|
| 文档级精确 | 归一化（大小写、空白、Unicode NFKC）后对整篇算哈希 | 镜像站、重复抓取 | 只差一个字就查不出 |
| 文档级近似 | MinHash + LSH 估计 n-gram 集合的 Jaccard 相似度，超过阈值成簇，簇里留一份 | 模板页、只换了实体的页面 | 阈值要调；推导和参数见 [training/01 第 4.4 节](../../training/trajectory-data/README.md#44-去重minhash-与-lsh) |
| 段落 / 行级精确 | 对每段（或每行）归一化后哈希，全库只保留第一次出现 | 页眉页脚、免责声明、导航栏 | 会把一篇文档掏空，掏空后要再过一遍过滤；CCNet（论文第 3.2 节）在一个快照内按段落去重，说重复段落占文本的 70% |
| 子串级（n-gram / 后缀数组） | 后缀数组找出所有长度 ≥ k 的重复子串并删掉 | 文档中间夹带的长段重复（引用、转载） | 删完的文档可能不连贯；Lee 等取 k = 50 个 BPE token |

Lee 等发现两种方法删掉的内容高度重合：NearDup 从 C4 删掉的样本里，77% 至少有一段 50 token 的精确匹配被 ExactSubstr 找到。LM1B 是反例，90% 的文档短于 50 token，子串法几乎删不了，NearDup 删掉的量是它的 8 倍。**粒度要按样本长度选**：短样本（问答对、单轮指令）做整条精确和近似去重；长文档要叠加段落级或子串级。

近似去重的参数在不同工作里差别很大，直接决定删多少：Lee 等用 5-gram、签名长 9000，候选再用编辑相似度 > 0.8 确认；Gopher 用 13-gram，Jaccard > 0.8 判为近重复（附录 A.1.1）；FineWeb 用 5-gram、112 个哈希分成 14 段、每段 8 个，目标是相似度至少 75% 的文档（第 3.4 节）。按 training/01 的候选概率公式，FineWeb 这组参数的阈值约 (1/14)^(1/8) ≈ 0.719（推导，下面代码验证）。

### 4.3 去重的范围和顺序

**范围：全局去重不一定更好**。FineWeb（第 3.4 节）先对 96 个 Common Crawl 快照做全局 MinHash 去重，从最新的快照往旧的走；最旧的快照被删掉了多达 90%。结果在 350B token 的子集上训练，几乎没有比不去重好。作者拿 2013-48 快照做对照：全局去重后留下的约 10% 数据，质量反而不如被删掉的 90%（人工看，留下的广告、关键词堆砌更多）。原因是高质量页面在每个快照里都会被重新抓到，全局去重时被当成“重复”删掉了，留下的是只出现过一次的长尾。改成每个快照各自去重后，效果追平了 RefinedWeb。论文的假设：去重的主要收益来自删掉几十万份的超大簇，再去删只有几份重复的小簇，反而可能伤性能。

工程上的结论：**去重删掉的不是随机样本**，它系统性地改变数据分布。去重前后都要抽样看，并在消融里比较“去重后留下的”和“被删掉的”各自的训练效果。

**顺序**：

- **先粗过滤、再去重、再细过滤**。语言识别和便宜的规则先做，减少去重的计算量；段落级去重之后，有些文档只剩模板段落或几行字，要再过一次长度和质量过滤。
- **去重时决定“留哪一份”**。默认留第一次出现的那份，结果取决于处理顺序。更好的做法是按来源优先级（书籍、维基 > 论坛 > 一般网页）或质量分排序后再去重，留分数最高的。
- **跨数据源去重**要在合并之后做一次。各数据源自己去过重，不代表合起来没有重复：维基被大量网页转载，代码数据和网页里都有同一个 README。合并后不去重，这些内容的实际权重就超过了配比里设的值。

**评测集优先**。确认评测内容泄漏时，优先保留评测集，从训练集移除泄漏部分。短小的公共模板也会造成匹配，需检查重合片段是否含题干、答案或关键推导。Lee 等的做法是：一段文本同时出现在训练和验证/测试划分里，保留验证/测试里的副本，从训练集删除（第 5 节）。这就是第 5 节的去污染。

### 4.4 实现：去重粒度、顺序与跨源优先级

五条样本：三条网页共用一个订阅模板段，其中一条和另一条只差大小写和空白；一本书和一个网页有同一句正文。

```python
import hashlib
import re
import unicodedata

def norm(t):
    """精确去重前的归一化：NFKC、小写、合并空白。归一化越强，“精确”去重抓到的越多"""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t).lower()).strip()

h = lambda t: hashlib.sha256(norm(t).encode()).hexdigest()

boiler = "Subscribe to our newsletter for weekly updates and exclusive offers."
docs = {   # (来源, 文本)
    "web/1": ("web", f"Rice needs steady water.\n\n{boiler}"),
    "web/2": ("web", f"Wheat tolerates dry soil.\n\n{boiler}"),
    "web/3": ("web", f"RICE  needs steady   water.\n\n{boiler}"),        # 只差大小写和空白
    "web/4": ("web", f"Barley grows fast.\n\n{boiler}\n\n{boiler}"),
    "book/1": ("book", "Rice needs steady water."),                        # 高质量来源里的同一句
}

# 1) 文档级精确去重：只抓到 web/3 = web/1
seen, doc_keep = {}, []
for k, (_, t) in docs.items():
    if h(t) not in seen:
        seen[h(t)] = k; doc_keep.append(k)
assert doc_keep == ["web/1", "web/2", "web/4", "book/1"]

# 2) 段落级：模板段落在全库只留一次，正文保留。按来源优先级决定留哪一份
priority = {"book": 0, "web": 1}                                         # 小的优先
order = sorted(docs, key=lambda k: (priority[docs[k][0]], k))
owner, kept = {}, {k: [] for k in docs}
for k in order:
    for para in docs[k][1].split("\n\n"):
        key = h(para)
        if key not in owner:
            owner[key] = k; kept[k].append(para)
print({k: v for k, v in kept.items()})
assert kept["book/1"] == ["Rice needs steady water."]
assert kept["web/1"] == [boiler]             # 正文让给了 book/1，只剩模板段（全库第一次出现）
assert kept["web/3"] == [] and kept["web/4"] == ["Barley grows fast."]
# 段落去重后要再过一遍过滤：web/1 只剩模板段，应该整篇丢掉——去重和过滤的顺序会影响结果
after = {k: v for k, v in kept.items() if v and not all(p == boiler for p in v)}
assert set(after) == {"book/1", "web/2", "web/4"}

# 3) 跨来源去重：若按处理顺序（web 先）而不是优先级，保留的会是网页版本
owner2 = {}
for k in docs:
    for para in docs[k][1].split("\n\n"):
        owner2.setdefault(h(para), k)
assert owner2[h("Rice needs steady water.")] == "web/1" and owner[h("Rice needs steady water.")] == "book/1"

# 4) FineWeb 的 MinHash 参数：14 段、每段 8 个哈希。候选概率 1 − (1 − s^8)^14（公式见 training/01 §4.4）
cand = lambda s, b=14, r=8: 1 - (1 - s ** r) ** b
print(f"阈值 (1/14)^(1/8) = {(1/14) ** (1/8):.3f}；J=0.75 → {cand(0.75):.3f}，J=0.9 → {cand(0.9):.3f}，J=0.5 → {cand(0.5):.3f}")
assert abs((1 / 14) ** (1 / 8) - 0.719) < 1e-3 and abs(cand(0.75) - 0.771) < 1e-3
assert cand(0.9) > 0.999 and cand(0.5) < 0.06
```

```text
{'web/1': ['Subscribe to our newsletter for weekly updates and exclusive offers.'], 'web/2': ['Wheat tolerates dry soil.'], 'web/3': [], 'web/4': ['Barley grows fast.'], 'book/1': ['Rice needs steady water.']}
阈值 (1/14)^(1/8) = 0.719；J=0.75 → 0.772，J=0.9 → 1.000，J=0.5 → 0.053
```

文档级精确去重只抓到 `web/3`（归一化后与 `web/1` 相同），模板段在三篇网页里都还在。段落级去重按来源优先级排序后，书里的那句正文留在 `book/1`，`web/1` 只剩全库第一次出现的模板段，所以要再过一遍过滤把它整篇删掉。如果按处理顺序而不是优先级，同一句正文会留在网页版本里。最后一行是 FineWeb 参数的候选概率：J = 0.75 时约 0.77，J = 0.9 时几乎必中，J = 0.5 时约 0.05。

## 5 评测集去污染

### 5.1 n-gram 重叠检测

做法：把评测题和训练语料都切成连续 n 个词的片段（n-gram），评测题的任何一个 n-gram 在语料里出现过，就标为“脏”（dirty）。GPT-3 论文（Brown 等，arXiv 2005.14165，附录 C）的细节常被引用：

- **训练集过滤**：在所有评测集的测试/开发划分和训练数据之间找 13-gram 重叠，删掉撞上的 13-gram 及其周围 200 个字符的窗口，把原文档切成几段；短于 200 个字符的段丢弃，被切成 10 段以上的文档整篇删除。gram 定义为小写、按空白切分、去掉标点的词。
- **忽略高频 13-gram**：在超过 10 篇训练文档里出现过的 13-gram 不算，人工检查发现它们多是常见文化短语、法律模板这类希望模型学到的内容。
- **评测侧的重叠分析**：每个评测集的 n 取该集样本长度的第 5 百分位（按词计），非合成任务的下限是 8（太小会有大量偶然撞车），上限是 13。
- **论文承认的缺陷**：过滤代码有 bug，对书这类长文档失效，因为成本没有重训，几个语言建模评测几乎完全重叠，直接不报。

DeepSeekMath 用的是另一组参数（10-gram，短于 10-gram 的评测文本用至少 3-gram 精确匹配），见 [papers/02 第 2.8 节](../../../papers/02-deepseekmath-grpo.md#28-rl-的起点预训练语料与-sft第-23-节)。Gopher 则对整篇文档算 13-gram Jaccard 相似度，超过 0.8 就删训练文档（附录 A.1.1）。

### 5.2 n 的选择：误报和漏报（推导）

用一个最简单的模型把 n 的作用写出来。词表大小 V，词独立均匀；评测题长 L 个词，训练语料长 M 个词。

**误报**（干净的题被标脏）：题里有 L − n + 1 个 n-gram，每个 n-gram 在语料的 M − n + 1 个位置上碰巧相同的概率是 V^(−n)。期望撞车数是 λ = (L − n + 1)(M − n + 1) / V^n，至少撞一次的概率按泊松近似：

```text
P(误报) ≈ 1 − exp( −(L − n + 1)(M − n + 1) / V^n )
```

它随 n 指数下降。真实文本的词不独立、分布高度不均，常见短语的撞车率远高于这个模型，所以真实的 n 要取得比模型给出的更大，这也是 GPT-3 设下限 8 的原因。

**漏报**（泄漏的题没被查出）：泄漏进语料的版本被轻度改动过（换个数字、改个人名、调个语序），每个词独立以概率 ε 被换掉。只要题里还剩一段连续 n 个没被改的词，就能查出。设 q_k 是“扫到当前位置、末尾连续未改的词数为 k、还没检出”的概率，按位置递推：

```text
q'_0 = ε · Σ_k q_k                  这个词被改，长度清零
q'_k = (1 − ε) · q_{k−1}            没改，长度加一（k = 1..n−1）
检出 += (1 − ε) · q_{n−1}           长度达到 n，吸收
```

扫完 L 个词后，漏报 = 1 − 检出。它随 n 上升；n = L（整题当一个 n-gram）时漏报是 1 − (1 − ε)^L，任何一个词被改都查不出。

所以 n 小误报多、n 大漏报多，两条曲线方向相反。实际取值是在“常见短语撞车”和“轻度改写逃逸”之间折中；n 的下限由语料里的高频短语决定，上限由评测题的长度决定。

### 5.3 实现：n 对误报和漏报的影响

V = 50、L = 30、M = 20 万词，10% 的词被改动。400 道干净题、400 道泄漏题，把模拟频率和上面两个闭式对比。题数 400 时比例的标准误不超过 0.025，容差取 4 个 SE。换掉的词有 1/V 的概率换回原词，实际改动率是 ε(1 − 1/V)，代码里按这个值对比。

```python
import math
import numpy as np

rng = np.random.default_rng(0)
V, L, M = 50, 30, 200_000          # 词表大小、评测题长度（词）、训练语料长度（词）；词均匀独立
eps = 0.1                          # 泄漏进语料的题被轻度改动：每个词独立以概率 eps 被换掉

def p_detect(n, L=L, eps=eps):
    """泄漏题至少保留一段连续 n 个未改动的词的概率（精确 DP，状态 = 当前连续未改动长度）"""
    st = np.zeros(n); st[0] = 1.0; hit = 0.0
    for _ in range(L):
        new = np.zeros(n)
        new[0] = st.sum() * eps                     # 这个词被改：长度清零
        new[1:] = st[:-1] * (1 - eps)               # 没改：长度 +1
        hit += st[-1] * (1 - eps)                   # 长度达到 n：检出，吸收
        st = new
    return hit

def p_false(n, L=L, M=M, V=V):
    """干净题的 L−n+1 个 n-gram 里至少一个碰巧出现在语料里（泊松近似）"""
    return 1 - math.exp(-(L - n + 1) * (M - n + 1) / V ** n)

corpus = rng.integers(0, V, M)
def grams(x, n):                                    # n-gram 编码成整数（V^n < 2^63）
    w = V ** np.arange(n)[::-1]
    return np.lib.stride_tricks.sliding_window_view(x, n) @ w

T = 400
clean = rng.integers(0, V, (T, L))                  # 没泄漏的题
leaked = rng.integers(0, V, (T, L))                 # 泄漏的题：改动后的版本写进语料
edited = np.where(rng.random((T, L)) < eps, rng.integers(0, V, (T, L)), leaked)
full = np.concatenate([corpus, edited.ravel()])     # 拼接处的跨题 n-gram 可忽略

rows = []
for n in (3, 4, 5, 8, 13):
    S = set(grams(full, n).tolist())
    fp = np.mean([any(g in S for g in grams(q, n).tolist()) for q in clean])
    tp = np.mean([any(g in S for g in grams(q, n).tolist()) for q in leaked])
    rows.append((n, fp, p_false(n), tp, p_detect(n)))
    print(f"n={n:2d}  误报 {fp:.3f}（理论 {p_false(n):.3f}）  检出 {tp:.3f}（理论 {p_detect(n):.3f}）")
    # 容差：T = 400 题，比例 SE ≤ sqrt(0.25/400) = 0.025，取 4 个 SE
    # 换掉的词有 1/V 的概率换回原词，实际改动率是 eps(1 − 1/V)，检出率略高于理论值
    assert abs(fp - p_false(n)) < 0.1 and abs(tp - p_detect(n, eps=eps * (1 - 1 / V))) < 0.1

# 1) n 越大，误报越低、漏报越高：两条曲线方向相反
fps, tps = [r[1] for r in rows], [r[3] for r in rows]
assert all(a >= b for a, b in zip(fps, fps[1:])) and all(a >= b for a, b in zip(tps, tps[1:]))
# 2) 闭式：10% 改动率下，n = 13 漏报约 34%，n = 8 约 4%；n = 5 的误报约 1.7%
assert abs(1 - p_detect(13) - 0.343) < 0.001 and abs(1 - p_detect(8) - 0.037) < 0.001
assert abs(p_false(5) - 0.017) < 0.001
# 3) 把整题当成一个 n-gram（n = L）：任何一个词被改就漏，漏报 = 1 − 0.9^30 ≈ 96%
assert abs(1 - p_detect(L) - (1 - 0.9 ** L)) < 1e-12
```

```text
n= 3  误报 1.000（理论 1.000）  检出 1.000（理论 1.000）
n= 4  误报 0.613（理论 0.579）  检出 1.000（理论 1.000）
n= 5  误报 0.025（理论 0.017）  检出 0.998（理论 1.000）
n= 8  误报 0.000（理论 0.000）  检出 0.968（理论 0.963）
n=13  误报 0.000（理论 0.000）  检出 0.637（理论 0.657）
```

读输出：n = 3 时干净题全部被标脏；n = 4 时误报仍有约 60%；n = 5 降到约 2%，n ≥ 8 是 0。检出率方向相反：n ≤ 5 几乎全检出，n = 8 约 96%，n = 13 只有约 64% 到 66%。闭式值是：10% 改动率下 n = 13 漏报 34.3%，n = 8 漏报 3.7%。这个玩具模型的词表只有 50，所以误报在 n = 5 就消失了；真实词表大得多但分布极不均匀，“the United States of America”这类短语决定了实际的下限。

### 5.4 嵌入相似度与改写题

n-gram 只认字面。换了说法、翻译过、把题和答案拆开放的泄漏，n-gram 重叠为 0。[evaluation/04 第 7.1 节](../../evaluation/benchmarks/README.md#71-污染从哪来怎么查)有一个改写追及问题的演示：13-gram、8-gram、4-gram 都是 0，降到 2-gram 才有重叠，而无关文本的 2-gram 重叠一样多。

嵌入相似度是下一层：把评测题和训练样本都编码成向量（编码与检索见 [core/14](../embedding-retrieval/README.md)），对每道评测题检索训练集里最近的 k 条，余弦超过阈值的送复核。它的局限：

- **相似不等于同一道题**。同一模板、不同数字的题嵌入几乎一样，答案却不同；同一道题换了说法，嵌入可能离得不近。阈值同样有误报和漏报的取舍，而且没有 n-gram 那样的闭式，要在人工标注过的“是不是同一道题”样本上画曲线定。
- **计算量**：训练集上亿条时要建向量索引，召回率由索引参数决定（[core/14 第 5 节](../embedding-retrieval/README.md#5-向量索引flativfpqhnsw)）。

Yang 等（arXiv 2311.04850）的做法是嵌入检索找候选，再让一个强模型判断“两道题是不是同一道”，在几个公开训练集里发现了 n-gram 查不出的改写泄漏（数字见 evaluation/04）。实践里常见的三层：n-gram 全量粗筛 → 嵌入找候选 → 模型或人工复核。

### 5.5 污染让分数虚高多少（推导）

评测集里比例 c 的题被污染。模型在干净题上准确率 a₀，在污染题上 a_c（见过答案，通常更高）。全集分数：

```text
全集 = (1 − c) a₀ + c a_c
真实能力（干净题上） = a₀
虚高 = c (a_c − a₀)
```

c = 10%、a₀ = 0.60、a_c = 0.95 时，全集 0.635，虚高 3.5 个点。

常用的检查是 GPT-3 式的 **clean 子集对比**：把检测为脏的题去掉，在剩下的“干净子集”上重新算分，和全集比。问题在于检测有漏报。检出率为 d 时，漏掉的 c(1 − d) 比例的污染题留在干净子集里：

```text
干净子集 = [ (1 − c) a₀ + c (1 − d) a_c ] / (1 − c d)
```

d = 0.657（上一节 n = 13、10% 改动率）时，干净子集是 0.6128：比全集只低 2.2 个点，比真实能力还高 1.3 个点。所以 **clean-vs-all 的差是虚高的下界**；“去掉脏题后分数几乎不变”可能只是检测没查出来。

另一个方向的偏差 GPT-3 论文自己也提到了：被标脏的题和干净的题可能来自不同分布。DROP 的例子里绝大多数题被标脏，剩下的少数题更难，两组之间的差距不全是污染造成的。


```python
# 1) 污染对评测分数的偏差（推导）：c 比例的题泄漏，模型在泄漏题上准确率 a_c，干净题 a_0
c, a0, ac = 0.10, 0.60, 0.95
full = (1 - c) * a0 + c * ac
assert abs(full - 0.635) < 1e-12                       # 虚高 3.5 个点
# 13-gram 检测在 10% 改动率下只抓到 65.7% 的泄漏题（第 5.3 节的 p_detect(13)），漏掉的留在“干净子集”
det = 0.657
flagged, left = c * det, c * (1 - det)
clean = ((1 - c) * a0 + left * ac) / (1 - flagged)
print(f"全集 {full:.4f}  干净子集 {clean:.4f}  差 {full - clean:.4f}  干净子集仍虚高 {clean - a0:.4f}")
assert abs(clean - 0.6128) < 1e-4 and abs((full - clean) - 0.0222) < 1e-4
# 结论：clean-vs-all 的差 2.2 个点低估了 3.5 个点的真实虚高；干净子集本身还高 1.3 个点
```

```text
全集 0.6350  干净子集 0.6128  差 0.0222  干净子集仍虚高 0.0128
```

输出和推导一致：全集 0.635，干净子集 0.6128，差 2.2 个点，比真实的 3.5 个点小，干净子集本身还高 1.3 个点。

## 6 标注质量

### 6.1 一致性指标：从 Cohen's κ 到 Fleiss' κ

两名标注者时用 Cohen's κ（Cohen 1960）：

```text
κ = (p_o − p_e) / (1 − p_e)
p_o = 两人标得相同的比例
p_e = Σ_k p_A(k) · p_B(k)             两人按各自的类别比例独立乱标时的一致率
```

推导、2×2 闭式和它随类别比例变化的局限，在 [evaluation/02 第 5.3 节](../../evaluation/llm-as-judge/README.md#53-cohens-kappa从定义推导)，这里不重复。

**多于两名标注者**：数据标注里常见每题 m 个人标（m ≥ 2），而且每题的标注者不一定是同一批人。Fleiss（1971）把 κ 推广到这种情况，思路是把“两人一致”换成“从这道题的 m 个标注里随机抽两个，一致的概率”。

设 N 道题、K 个类别，n_ik 是第 i 题被标成类别 k 的人数（Σ_k n_ik = m）。第 i 题里有序抽两个不同标注的方式有 m(m − 1) 种，其中两个都是 k 的有 n_ik(n_ik − 1) 种，所以：

```text
P_i  = Σ_k n_ik (n_ik − 1) / ( m (m − 1) )      第 i 题的一致率
P̄    = (1/N) Σ_i P_i                             实际一致率
p_k  = (1/(N m)) Σ_i n_ik                        类别 k 在全部标注里的比例
P̄_e  = Σ_k p_k²                                  偶然一致率：两个标注都从同一个边际分布里独立抽
κ_F  = (P̄ − P̄_e) / (1 − P̄_e)
```

和 Cohen's κ 的区别在 P̄_e：Cohen 用两人各自的边际相乘，Fleiss 用所有人合并的边际平方，假设标注者可以互换。m = 2 时 P̄ 就是 p_o，但两人边际不同时 Fleiss 的 P̄_e 更大（Σ ((a_k + b_k)/2)² ≥ Σ a_k b_k，差是 Σ (a_k − b_k)²/4），所以 κ_F ≤ Cohen's κ。下面的代码用一个例子验证：A 判正 60、B 判正 50、两人都判正 45，Cohen 是 0.600，Fleiss 是 0.596。

数据有缺失（每题标注人数不同）、标签是有序或连续量时，用 Krippendorff's α，它把“一致”换成可定义的距离函数（Hayes 与 Krippendorff 2007），这里不展开。

### 6.2 一致性低时怎么办

一致性低通常不是“标注者不认真”，按下面的顺序排查：

1. **看混淆在哪两个类之间**。κ 只是一个数。把两两混淆矩阵画出来，分歧集中在某两个相邻类别（“部分正确”和“错误”），说明边界没定义清楚。
2. **改指南，不改标签**。把分歧最大的 20 到 50 条拿出来讨论，写进指南当正反例，用新指南在一批新样本上重测 κ。[evaluation/01 第 4 节](../../evaluation/eval-design/README.md#4-数据集构造与标注)讲过：分歧大的题多半是题面有歧义，改题比投票有效。
3. **合并或拆分类别**。五档打分 κ 很低、二分类 κ 尚可，说明标注者能分好坏但分不出程度，下游用二分类。
4. **找出不可靠的标注者**。每个人和其余人多数票的一致率、或者下一节 Dawid-Skene 估出的混淆矩阵，能把接近乱标的人挑出来，复训或剔除。
5. **接受任务本身主观**。偏好标注（哪个回答更好）的一致率天然不高。这时不要逼高 κ，而是保留分歧：多数票之外记录票数分布，训练时把低共识样本降权或用软标签。

κ 多少才够没有通用阈值，常被引用的 Landis 与 Koch（1977）分档是经验划分，不是统计结论。更有用的参照是**同一任务上人与人之间的 κ**：模型评委或新标注者达到人与人的水平，就不必再要求更高。

### 6.3 多人标注的聚合：多数票与 Dawid-Skene

**多数票**一人一票，隐含假设所有标注者同样可靠。有人接近乱标时，他的票和可靠的人等权，会把结果拉偏。

**Dawid-Skene**（Dawid 与 Skene 1979）给每个标注者 j 一个混淆矩阵 θ_j[k, l] = P(j 标成 l | 真类是 k)，真实标签当隐变量，用 EM 估计：

```text
E 步：对每道题 i，后验 T_ik ∝ ρ_k · Π_j θ_j[k, l_ij]       ρ_k 是类别先验，l_ij 是 j 给 i 的标签
M 步：ρ_k = (1/N) Σ_i T_ik
      θ_j[k, l] = Σ_i T_ik · 1[l_ij = l] / Σ_i T_ik
```

E 步就是朴素贝叶斯：可靠的标注者 θ_j 接近单位阵，他的票对后验影响大；乱标的标注者 θ_j 两行接近，他的票几乎不改变后验，相当于自动降权。用多数票的结果初始化 T，迭代几十轮。

能用的前提和局限：

- **每个标注者要标足够多的题**，否则混淆矩阵估不准。只标了几道题的人，退回到多数票或给一个先验。
- **假设标注者之间条件独立**（给定真类）。几个人用同一份有歧义的指南、犯同一种错时，Dawid-Skene 会把这个共同错误当成真相，和 [evaluation/02 第 6.3 节](../../evaluation/llm-as-judge/README.md#63-错误相关时投票有上限推导)里的“错误相关时投票有上限”是同一个问题。
- **标签对称性**。将潜在标签重新编号，并相应置换先验和各个混淆矩阵，观测似然不变。多数票初始化能提供一个起点，还需要少量可信标签确认类别的实际含义。

### 6.4 标注成本与样本量（推导）

假设每题独立抽取，每位标注者的准确率 a 已知且大于 0.5，两类错误对称，给定真实类别后各人的判断相互独立。固定 B 次标注预算，比较两种采样方式。

- **单标**：标 B 道题，每题 1 次；
- **三标多数票**：标 B/3 道题，每题 3 次，多数票准确率 a₃ = a³ + 3a²(1 − a)。a = 0.85 时 a₃ = 0.939。

**要估的是总体比例时**（例如评测集通过率 p），标签噪声可以用 Rogan-Gladen 反解（[evaluation/01 第 4.1 节](../../evaluation/eval-design/README.md#41-评分器有误判时分数差距会被压缩)）：观测比例 q = (1 − a) + (2a − 1)p，校正后标准误是 √(q(1 − q)/n) / (2a − 1)。p = 0.7、B = 3000 时：单标 SE ≈ 0.0125，三标 SE ≈ 0.0169。**单标更省**：重复标注降噪的收益（分母从 0.70 变成 0.88）抵不过题数减为三分之一（√3 ≈ 1.73 倍）。

**若不校正，结论可能反转**。直接报告观测比例 q 时，均方误差为 `q(1−q)/n + (q−p)²`。在同一组参数下，单标的均方误差约 0.003677，三标约 0.000810。三标减少的系统误差抵消了样本数变少带来的方差。若准确率来自另一小批标注，还需把估计准确率的误差算入区间。

若目标是获得单题标签，三标可把这组参数下的错误率从 15% 降到约 6%。也可对高价值样本追加标注。用这些样本反推总体比例时，还要考虑选样概率。

### 6.5 实现：Fleiss' κ、Dawid-Skene 与标注预算

五名标注者，准确率分别是 0.92、0.88、0.85、0.55、0.52（后两人接近乱标），2000 道二分类题，正类 30%。容差：每个人准确率的估计在 N = 2000 时标准误约 0.011，取 4 个 SE。

```python
import numpy as np

rng = np.random.default_rng(0)

def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    K = max(a.max(), b.max()) + 1
    po = np.mean(a == b)
    pe = sum(np.mean(a == k) * np.mean(b == k) for k in range(K))
    return (po - pe) / (1 - pe)

def fleiss_kappa(counts):
    """counts: (题数 N, 类别数 K)，每行和为每题标注人数 m"""
    counts = np.asarray(counts, float)
    m = counts.sum(1)[0]
    P_i = (np.sum(counts * (counts - 1), 1)) / (m * (m - 1))     # 第 i 题随机抽两人一致的比例
    p_j = counts.sum(0) / counts.sum()
    Pbar, Pe = P_i.mean(), np.sum(p_j ** 2)
    return (Pbar - Pe) / (1 - Pe)

# 1) 手算例子：100 题，A 判正 60，B 判正 50，两人都判正 45
a = np.r_[np.ones(45), np.ones(15), np.zeros(5), np.zeros(35)].astype(int)
b = np.r_[np.ones(45), np.zeros(15), np.ones(5), np.zeros(35)].astype(int)
assert abs(cohen_kappa(a, b) - (0.80 - 0.50) / 0.50) < 1e-12           # p_o = 0.80，p_e = 0.6×0.5 + 0.4×0.5 = 0.50
# 两人时 Fleiss' κ 和 Cohen's κ 不同：Fleiss 用两人合并的边际算 p_e
fk = fleiss_kappa(np.stack([a + b, 2 - a - b], 1))
pe_f = 0.55 ** 2 + 0.45 ** 2
assert abs(fk - (0.80 - pe_f) / (1 - pe_f)) < 1e-12 and fk < cohen_kappa(a, b)
print(f"Cohen κ={cohen_kappa(a, b):.3f}  Fleiss κ={fk:.3f}")

# 2) 多人标注聚合：1 个真实二分类标签，5 名标注者准确率不同，其中 2 人接近乱标
N, acc = 2000, np.array([0.92, 0.88, 0.85, 0.55, 0.52])
z = (rng.random(N) < 0.3).astype(int)                                  # 真实标签，正类 30%
correct = rng.random((N, acc.size)) < acc
L = np.where(correct, z[:, None], 1 - z[:, None])                     # (N, 5) 的标注矩阵

mv = (L.sum(1) >= 3).astype(int)

def dawid_skene(L, iters=50):
    """二分类 Dawid-Skene：每名标注者一个 2×2 混淆矩阵，EM 交替估计后验与混淆矩阵"""
    T = np.stack([1 - L.mean(1), L.mean(1)], 1)                        # 用投票比例初始化后验
    for _ in range(iters):
        prior = T.mean(0)
        conf = np.empty((L.shape[1], 2, 2))                            # conf[j, 真类, 标的类]
        for j in range(L.shape[1]):
            for k in range(2):
                conf[j, k, 1] = (T[:, k] * L[:, j]).sum() / T[:, k].sum()
                conf[j, k, 0] = 1 - conf[j, k, 1]
        conf = np.clip(conf, 1e-6, 1 - 1e-6)
        logp = np.log(prior)[None, :] + sum(np.log(conf[j][:, L[:, j]]).T for j in range(L.shape[1]))
        T = np.exp(logp - logp.max(1, keepdims=True)); T /= T.sum(1, keepdims=True)
    return T.argmax(1), conf

ds, conf = dawid_skene(L)
acc_mv, acc_ds = np.mean(mv == z), np.mean(ds == z)
est_acc = np.array([0.7 * conf[j, 0, 0] + 0.3 * conf[j, 1, 1] for j in range(acc.size)])  # 按类别先验加权
print(f"多数票 {acc_mv:.3f}  Dawid-Skene {acc_ds:.3f}  估出的准确率 {np.round(est_acc, 2)}")
# 估出的每人准确率和真值接近（N = 2000，SE ≈ sqrt(0.25/2000) ≈ 0.011，取 4 个 SE）
assert np.all(np.abs(est_acc - acc) < 0.045)
assert acc_ds > acc_mv + 0.02                                          # 按可靠性加权胜过一人一票

# 独立条件下的理论值：只用前 3 名可靠的人做多数票
p3 = acc[:3]
maj3 = p3[0]*p3[1]*p3[2] + p3[0]*p3[1]*(1-p3[2]) + p3[0]*(1-p3[1])*p3[2] + (1-p3[0])*p3[1]*p3[2]
assert abs(np.mean((L[:, :3].sum(1) >= 2) == z) - maj3) < 4 * np.sqrt(maj3 * (1 - maj3) / N)

# 3) 预算 3000 次标注，要估一个通过率 p = 0.7：单标 3000 题，还是 3 人标 1000 题再多数票？
def se_corrected(p, a, n):
    """每题的标签以准确率 a 对称出错；用 Rogan-Gladen 反解后的标准误"""
    q = (1 - a) + (2 * a - 1) * p
    return np.sqrt(q * (1 - q) / n) / (2 * a - 1)
a1 = 0.85
a3 = a1**3 + 3 * a1**2 * (1 - a1)                                     # 三人多数票准确率 0.939
se1, se3 = se_corrected(0.7, a1, 3000), se_corrected(0.7, a3, 1000)
print(f"单标 3000 题 SE={se1:.4f}；三标 1000 题 SE={se3:.4f}")
assert abs(a3 - 0.93925) < 1e-5 and se1 < se3

def raw_mse(p, a, n):
    q = 1 - a + (2 * a - 1) * p
    return q * (1 - q) / n + (q - p) ** 2

raw1, raw3 = raw_mse(0.7, a1, 3000), raw_mse(0.7, a3, 1000)
assert np.allclose([raw1, raw3], [0.003677, 0.000810], atol=1e-6)
assert raw3 < raw1
```

```text
Cohen κ=0.600  Fleiss κ=0.596
多数票 0.909  Dawid-Skene 0.963  估出的准确率 [0.92 0.87 0.87 0.56 0.51]
单标 3000 题 SE=0.0125；三标 1000 题 SE=0.0169
```

读输出：Fleiss' κ（0.596）略低于 Cohen's κ（0.600），差来自两人的边际不同（判正 60 和 50）。五人多数票的准确率是 0.909，Dawid-Skene 是 0.963；它估出的每人准确率 [0.92, 0.87, 0.87, 0.56, 0.51] 和真值 [0.92, 0.88, 0.85, 0.55, 0.52] 都在 0.02 以内，两个乱标的人被自动降权。最后一行是第 6.4 节的预算对比。

## 7 隐私与合规

本节只讲工程做法，不构成法律意见；数据能不能用、要满足哪些条件，以法务和数据合规团队的结论为准。

### 7.1 PII 检测与脱敏

训练数据里的个人信息（PII，personally identifiable information）有两个风险：模型可能把它背出来（第 4.1 节，重复越多越容易背），以及数据集本身成为一个敏感数据副本。

**检测分三层**：

| 层 | 抓什么 | 做法 | 局限 |
|---|---|---|---|
| 规则 | 格式固定的：邮箱、手机号、身份证号、银行卡号、IP、API 密钥 | 正则 + 校验位（身份证的 ISO 7064 校验码、银行卡的 Luhn） | 抓不到姓名、地址；不加校验位时订单号、流水号会被误杀 |
| 模型 | 姓名、地址、机构名等实体 | 命名实体识别模型 | 有漏报；对罕见名字和多语言混排效果差 |
| 上下文 | “我叫…”、“住在…”这类自述；病历、简历这类整段敏感文本 | 文档级分类器，命中后整篇处理 | 成本高，阈值要标定 |

**脱敏方式**：替换成类型占位符（`<EMAIL>`），或替换成格式一致的假值。占位符简单，但模型会学到“这里有个占位符”；假值保留了文本的形态，但要保证假值本身不是某个真实的人。评测集和训练集的占位符要一致，否则模型在评测时见到的是没见过的 token。

**脱敏要 fail closed**：检测器报错、超时、遇到无法解析的编码时，丢弃整条样本，不原样放行。这和 [harness/06 第 8 节](../../services/tracing-replay/README.md#8-隐私保留与访问控制)讲的 Trace 脱敏是同一条原则；Trace 侧关心的是线上数据的保留和访问，训练数据侧多了一个问题：数据一旦进了训练，删除请求就要能定位到样本、定位到用过它的模型版本（第 8 节）。

**度量**：在一批人工标注过 PII 的样本上分别算每类 PII 的召回和误杀率，脱敏器版本写进数据清单。上线前对模型做抽取测试：用训练数据里的前缀提示模型，看续写里出现 PII 的比例。

下面的代码是规则层的最小实现：邮箱、手机号、身份证号（带校验码），以及 fail closed 的批处理。示例数据全部虚构。

```python
import re

# 规则检测器：邮箱、手机号（中国大陆 11 位）、身份证号（18 位，校验码）。示例数据全部虚构
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
IDNO = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")

def id_checksum_ok(s):
    w = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    return "10X98765432"[sum(int(c) * k for c, k in zip(s[:17], w)) % 11] == s[17].upper()

def redact(text):
    """返回 (脱敏后文本, 命中数)。任何一步异常都抛出，由调用方丢弃整条样本（fail closed）"""
    n = 0
    def sub(tag):
        def f(m):
            nonlocal n; n += 1; return f"<{tag}>"
        return f
    text = EMAIL.sub(sub("EMAIL"), text)
    text = IDNO.sub(lambda m: sub("ID")(m) if id_checksum_ok(m.group()) else m.group(), text)
    text = PHONE.sub(sub("PHONE"), text)
    return text, n

def make_id(prefix17):
    w = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    return prefix17 + "10X98765432"[sum(int(c) * k for c, k in zip(prefix17, w)) % 11]

fake_id = make_id("11010519900101123")
t = f"联系 test.user@example.com 或 13800001234，证件 {fake_id}；订单号 20240101123456789X"
out, n = redact(t)
print(out, n)
assert "<EMAIL>" in out and "<PHONE>" in out and "<ID>" in out and n == 3
assert "20240101123456789X" in out           # 校验码不对的 18 位订单号不当成身份证，减少误杀

def clean_corpus(samples):
    kept, dropped = [], 0
    for s in samples:
        try:
            if not isinstance(s, str):
                raise TypeError("非文本样本")
            kept.append(redact(s)[0])
        except Exception:
            dropped += 1                       # fail closed：脱敏出错就丢，不原样放行
    return kept, dropped

kept, dropped = clean_corpus(["邮件 a@b.io", None, "无敏感信息"])
assert kept == ["邮件 <EMAIL>", "无敏感信息"] and dropped == 1
```

```text
联系 <EMAIL> 或 <PHONE>，证件 <ID>；订单号 20240101123456789X 3
```

校验码不对的 18 位订单号没有被当成身份证脱敏。`None` 那条样本让脱敏函数抛异常，被整条丢弃，其余两条正常输出。

### 7.2 许可证与来源记录

工程上要做到的是：**每条样本都能回答“从哪来、按什么条款拿到的、能用在哪”**。

- **采集时记录，不要事后补**。来源 URL 或数据集名称与版本、抓取时间、许可证标识（用 SPDX 标识符，如 `CC-BY-4.0`，查不到就写 `unknown`，不要猜）、采集方式（公开下载、API、爬取、用户授权）。
- **许可证跟着样本走**。合并、去重、改写之后，样本的许可证字段要保留；合成数据要记录生成它的模型和种子数据的许可证，因为有些模型的使用条款限制了输出的用途。
- **按用途筛选**。商用模型、研究用模型、评测集可以用的数据范围不同，清单里有字段，就能按用途直接筛。
- **`unknown` 是一个待办**，不是一个许可证。统计 `unknown` 的占比，定期清理。

公开数据集的许可证标注本身也不可靠。Longpre 等（arXiv 2310.16787，Data Provenance Initiative）审计了 1800 多个文本数据集，论文报告托管网站上的许可证缺失率超过 70%、错误率超过 50%。所以要追到原始发布方的许可证，而不是只看托管页面上的标签。Gebru 等的 Datasheets for Datasets（arXiv 1803.09010）给了一份数据集文档应该回答的问题清单，可以直接当模板。

## 8 数据版本化与可追溯

### 8.1 要记什么

**样本级字段**：

| 字段 | 例子 | 用途 |
|---|---|---|
| `sample_id` | 归一化文本的 SHA-256 前 16 位 | 去重、跨版本对齐、删除请求定位 |
| `source` | `book/1`、`web:example.org/…` | 来源追溯、按源统计 |
| `license` | `CC-BY-4.0`、`unknown` | 按用途筛选 |
| `collected_at` | 抓取或导出时间 | 时间切分、和模型训练截止日期对比 |
| `filters` | 每个过滤器的分数和是否通过 | 事后调阈值，不用重跑 |
| `dup_cluster` | 近重复簇 ID | 分析去重的影响 |
| `decontam` | 命中的评测集名称和版本 | 污染审计 |
| `annotations` | 每个标注者的原始标签、聚合方法 | 重新聚合、剔除不可靠标注者 |

**数据集级**：清单（所有 `sample_id` 及其关键字段）+ 流水线配置（每一层的代码版本和参数）→ 对整个清单求哈希，得到数据集版本号。

### 8.2 为什么版本号要由内容决定

手工起的版本号（`v2-final`）不能保证“同一个版本号对应同一份数据”。由清单内容的哈希决定版本号，有三个性质：

- 同样的样本和配置，不论顺序，版本号相同；
- 任何一条样本、任何一个字段（包括许可证）、任何一层配置（包括去污染用的评测集版本）变了，版本号就变；
- 训练任务和评测报告只需要记一个版本号，就能还原用了哪些数据。

**和结果的关联**：训练任务记录数据集版本号，模型权重记录训练任务 ID，评测报告记录模型 ID、评测集版本号和去污染时用的评测集版本。这样“评测集 v6 上的分数是否被训练数据污染”这个问题，可以通过比较训练数据清单里的 `decontam` 版本和评测集版本直接回答：去污染用的是 v5，评测用的是 v6，v6 新增的题就没被查过。

### 8.3 实现：由内容决定的版本号

```python
import hashlib
import json

# 数据集版本：清单 = 每条样本的内容哈希 + 来源字段，版本号由清单哈希决定
def sample_id(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def manifest(samples, pipeline):
    rows = sorted((sample_id(s["text"]), s["source"], s["license"]) for s in samples)
    body = json.dumps({"pipeline": pipeline, "rows": rows}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:12], rows

S = [{"text": "Rice needs steady water.", "source": "book/1", "license": "CC-BY-4.0"},
     {"text": "Wheat tolerates dry soil.", "source": "web/2", "license": "unknown"}]
P = {"filter": "gopher_like@v3", "dedup": "para-sha256", "decontam": "13gram@eval-v5"}
v1, _ = manifest(S, P)
assert manifest(list(reversed(S)), P)[0] == v1                          # 与样本顺序无关
assert manifest(S, {**P, "decontam": "13gram@eval-v6"})[0] != v1       # 评测集换版本 → 数据版本也变
S2 = [dict(S[0]), dict(S[1], license="CC0-1.0")]
assert manifest(S2, P)[0] != v1                                         # 只改了许可证字段，版本也变
# 许可证待核实的样本能按字段直接筛出来，回溯到具体来源
assert [r[1] for r in manifest(S, P)[1] if r[2] == "unknown"] == ["web/2"]
print("version", v1)
```

```text
version 2afb2ee2ac5e
```

版本号和样本顺序无关；评测集版本、许可证字段任何一处变化都会换版本号；`unknown` 许可证的样本能按字段直接筛出来。

## 9 数值例子：20 万条候选 SFT 样本走一遍

把前面几节串起来。20 万条候选样本，各层的参数用前面代码里的值：

1. **规则过滤**删掉 15%（示意值），剩 170,000 条。
2. **模型过滤**：剩下的样本里好样本占 π = 0.4，即 68,000 条。用第 3.5 节按目标精度 0.9 选出的阈值 t\* = 0.683：好样本保留 62.4%，即 42,458 条；差样本保留 4.6%（S₀(0.683) ≈ 0.0462），即 4,711 条。合计 47,169 条，精度 0.900。被扔掉的好样本有 25,542 条。
3. **段落级去重**再删 8%（示意值），剩 43,395 条。
4. **去污染**：其中 600 条和评测集重合（示意值），被轻度改动过，13-gram 在 10% 改动率下检出 65.7%，删掉 394 条，**漏掉 206 条**。最后剩 43,001 条，是候选的 21.5%。

下面的代码复算这组数字。

```python
import math

Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
n0 = 200_000                                   # 候选 SFT 样本
n1 = round(n0 * (1 - 0.15))                    # 规则过滤删 15%
good = round(n1 * 0.4)                         # 其中 40% 是好样本（π = 0.4）
t = 0.683                                      # 第 3.5 节按目标精度 0.9 选出的阈值
s1, s0 = 1 - Phi(t - 1), 1 - Phi(t + 1)
kept_good, kept_bad = round(good * s1), round((n1 - good) * s0)
n2 = kept_good + kept_bad
n3 = round(n2 * (1 - 0.08))                    # 段落级去重再删 8%
leak = 600                                     # 其中和评测集重合的样本
caught = round(leak * 0.657)                   # 13-gram 在 10% 改动率下的检出率（第 5.3 节）
n4 = n3 - caught
print(n1, good, kept_good, kept_bad, n2, n3, caught, leak - caught, n4)
assert (n1, good, kept_good, kept_bad, n2, n3, caught, n4) == (170_000, 68_000, 42_458, 4_711, 47_169, 43_395, 394, 43_001)
assert abs(kept_good / n2 - 0.900) < 0.002 and abs(n4 / n0 - 0.215) < 0.001
```

```text
170000 68000 42458 4711 47169 43395 394 206 43001
```

这组数字说明三件事。第一，模型过滤是删得最多的一层，它扔掉的好样本（25,542 条）是留下的差样本（4,711 条）的 5 倍多，想要更多数据，先看阈值能不能放松，而不是加采集。第二，第 2 步的精度 0.9 是在 π = 0.4 的数据上标定的，换个数据源要重新标（第 3.4 节推论 1）。第三，漏掉的 206 条污染样本会让评测分数虚高，按第 5.5 节，clean 子集对比只能看到一部分。

## 10 工程细节与常见坑

**1. 过滤器删掉了一整类好数据**

- 现象：过滤后某个下游能力（代码、数学、某种语言）掉分；过滤前后按来源或主题统计，某一类的保留率远低于平均。
- 原因：规则是在一般英文网页上定的。代码的符号比高、行短，数学的字母词比例低，非英文文本过不了停用词规则；分类器的正例集里缺这类数据，打分就低。
- 排查：按来源、语言、主题、长度分桶统计保留率；从每桶被删的样本里抽 50 条人工看。
- 处理：按数据类型分流，代码、数学、多语言走各自的规则和阈值；分类器的正例集补齐这些类型。

**2. 阈值在新数据源上失效**

- 现象：同一个分类器、同一个阈值，新数据源的保留率正常，但抽检发现差样本明显变多。
- 原因：第 3.4 节推论 1，精度依赖好样本占比 π；分数分布本身也可能随来源漂移（不同站点的模板不同）。
- 排查：在新源上抽 200 到 400 条人工标注，画该源的精度-保留率曲线，和原有数据源的对比。
- 处理：阈值按来源分别标定，用置信下界而不是点估计；分数分位数随数据量一起记录，漂移时报警。

**3. 去重后数据质量反而下降**

- 现象：去重删掉了很多数据，但训练效果没提升甚至变差。
- 原因：FineWeb 观察到的情况（第 4.3 节）：全局去重把在多个快照里反复出现的高质量页面当重复删了，留下的是只出现一次的长尾。也可能是“留哪一份”按处理顺序决定，留下了质量较差的副本。
- 排查：从“被删的”和“留下的”各抽一批，比较质量分分布；小规模消融各训一个模型比较。
- 处理：限制去重范围（按快照、按来源）；簇内按质量分或来源优先级选保留的样本；只删大簇，小簇交给质量过滤。

**4. 去污染查不出，分数却可疑**

- 现象：13-gram 检查报告污染率接近 0，但模型在某个评测上的分数明显高于同类，或高于在新题上的表现。
- 原因：泄漏的是改写、翻译、或者题和答案分开出现的版本；训练数据里的合成数据由见过评测题的模型生成；去污染用的评测集版本比当前评测集旧。
- 排查：对比去污染时用的评测集版本；用嵌入检索找近邻候选，抽查；按时间切分，比较训练截止日期前后发布的题的分数（[evaluation/04 第 7.1 节](../../evaluation/benchmarks/README.md#71-污染从哪来怎么查)）。
- 处理：评测集一更新就重跑去污染，版本写进清单；加嵌入层和模型复核；报告分数时同时报干净子集和全集，并注明 clean-vs-all 只是下界（第 5.5 节）。

**5. 去污染误删了大量训练数据**

- 现象：去污染删掉的训练数据比预期多得多，被删的多是维基、法律文本、新闻。
- 原因：n 太小，或者评测集本身取自这些来源（阅读理解题的原文段落就是维基），常见短语和背景材料被当成泄漏。GPT-3 附录 C 讨论过这两类误报（高频 13-gram、SQuAD 和 DROP 的背景段落）。
- 排查：统计每个命中的 n-gram 在训练集里出现的文档数；把命中的训练文档按来源分组。
- 处理：忽略在很多文档里都出现的高频 n-gram（GPT-3 用“超过 10 篇”）；只删命中片段周围的窗口而不是整篇；区分“题目和答案泄漏”和“背景材料重合”。

**6. 标注一致性高，标签却是错的**

- 现象：κ 很高，但专家抽查发现一类样本被系统性标错；用这批标签训出的模型在这类样本上稳定犯同一种错。
- 原因：指南写错了或有歧义，所有人按同一种理解标；或者标注者看到了模型的预标注，跟着它标（锚定）。一致性测的是“标得一样”，不是“标得对”。
- 排查：准备一批专家标注的金标题，混在任务里，算每个人对金标的准确率；对比有、无预标注两种条件下的标签分布。
- 处理：金标题常驻，按准确率而不只是一致性考核；预标注只在确有必要时提供，并定期抽一批不给预标注的样本对照。

**7. PII 脱敏只在一个环节做了**

- 现象：训练集已脱敏，但模型仍能输出某些手机号或邮箱；或者评测集、RAG 语料、日志里还有原文。
- 原因：脱敏只接在预训练语料的管线上，SFT 数据、合成数据（生成模型可能把 PII 写进去）、RAG 语料各走各的路径；或者脱敏器出错时样本被原样放行。
- 排查：对所有进入训练和检索的数据源跑同一个检测器，统计每个源的命中率；检查脱敏失败的处理分支。
- 处理：脱敏做成所有管线共用的一层，fail closed；检测器版本写进清单；上线前做抽取测试（第 7.1 节）。

**8. 说不清模型用了哪份数据**

- 现象：发现某条数据有问题（侵权、含 PII、是评测题），查不出哪些模型用过它；或者两次训练的结果对不上，不知道数据是否一样。
- 原因：数据集版本靠人工命名，文件被原地覆盖；样本没有稳定 ID；训练任务没有记录数据版本。
- 排查：比较两次训练的数据清单哈希；按 `sample_id` 反查包含它的数据集版本。
- 处理：版本号由内容哈希决定（第 8.3 节）；数据只追加不覆盖；训练、评测、模型三处都记录版本号。

## 11 对比与取舍

### 11.1 质量过滤

| 方法 | 成本 | 能删掉的 | 删不掉 / 偏差 | 什么时候用 |
|---|---|---|---|---|
| 规则过滤 | 极低，可解释 | 太短太长、乱码、符号堆砌、重复行、非自然语言 | 格式正常的低质量文本 | 永远先做，作为第一层 |
| fastText 类分类器 | 低，CPU 全量可跑 | 不像正例集的文本 | 正例集里没有的好数据也被删 | 有明确的“目标风格”参照（如数学、教育） |
| 困惑度过滤 | 中 | 远离目标域的文本 | 重复、模板文本困惑度也低；偏向目标域风格 | 要“像维基”的语料；常和规则配合 |
| LLM 打分 + 蒸馏 | 打分阶段高，蒸馏后低 | 可以按细粒度标准删（教育价值、推理密度） | 评分标准和打分模型的偏好 | 标准难写成规则、又有预算标几十万条时 |

### 11.2 去重

| 粒度 | 适合的样本 | 代价 |
|---|---|---|
| 文档级精确哈希 | 所有数据，第一步 | 几乎为零 |
| 文档级 MinHash | 网页、合成数据（同模板换实体） | 要调 n、签名长度、分段；簇内选保留谁 |
| 段落 / 行级哈希 | 长文档里的模板段（页眉页脚、声明） | 要在之后再过滤一次 |
| 子串级（后缀数组） | 长文档里夹带的长段重复 | 实现和计算最重；删完的文档可能不连贯 |
| 嵌入语义去重 | 换说法的重复（问答、指令） | 阈值难定，会误删同主题的不同样本 |

### 11.3 去污染

| 方法 | 误报 | 漏报 | 成本 |
|---|---|---|---|
| n-gram 精确匹配（n 取 8 到 13） | n 小时高；背景材料重合 | 改写、翻译、拆开放 | 低，可全量 |
| 文档级 n-gram Jaccard（Gopher 式） | 低 | 只有部分重合的长文档 | 低 |
| 嵌入相似度 | 同模板不同题 | 换说法较大的改写 | 中，要建索引 |
| 模型复核 | 取决于复核模型 | 取决于复核模型 | 高，只用于候选 |
| 按时间切分 / 新题 | 无 | 无（不依赖训练数据） | 要持续出新题 |

### 11.4 标注聚合

| 方法 | 前提 | 优点 | 风险 |
|---|---|---|---|
| 单标 | 估总体比例、标注者可靠 | 预算全用在题数上 | 单条标签噪声大 |
| 多数票 | 标注者可靠性相近 | 简单，不需要估参数 | 被不可靠的标注者拉偏 |
| Dawid-Skene | 每人标的题足够多，错误条件独立 | 自动给可靠的人加权，顺带估出每人的混淆矩阵 | 共同错误被当成真相；可能收敛到对调解 |
| 专家复核分歧样本 | 有专家预算 | 可澄清边界案例并修订标注规范 | 会漏掉一致性错误，需另抽取一致样本复核 |

## 资料

以下资料均于 2026-11-30 查阅核对。

- Lee 等，[Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)，arXiv 2107.06499，v1 2021-07-14，v2 2022-03-24。核对 v2 PDF：摘要与第 1 节（超过 1% 的输出为背诵、约 10 倍、验证集 4% 以上重叠、61 词句子重复 6 万多次）、第 4.1 节（k = 50 token）、第 4.2 节（5-gram、签名 9000、编辑相似度 0.8）、第 5 节与表 2 到表 4
- Brown 等，[Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)，arXiv 2005.14165，2020-05-28。核对第 4 节与附录 C（13-gram 过滤、200 字符窗口、10 段、高频 13-gram 忽略、N 取第 5 百分位长度且在 8 到 13 之间、长文档过滤的 bug、DROP 的例子）
- Rae 等，[Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446)，arXiv 2112.11446，2021-12-08。核对附录 A.1.1 的质量过滤、重复过滤、文档去重（13-gram、Jaccard 0.8）、测试集过滤，以及表 A1 的阈值
- Penedo 等，[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)，arXiv 2406.17557，v1 2024-06-25，v2 2024-10-31。核对 v2 PDF：第 3.3 节（基础过滤）、第 3.4 节（MinHash 参数、全局与按快照去重）、第 3.5 节（C4 规则的消融）、第 3.6 节（三条自定义规则及删除比例）、第 4 节（FineWeb-Edu 的标注、阈值 3、F1 82%）
- Wenzek 等，[CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359)，arXiv 1911.00359，2019-11-01。核对第 3.2 节（段落归一化与哈希去重，重复段落占 70%）、第 3.4 节（5-gram KenLM 困惑度、三等分）
- Joulin 等，[Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759)，arXiv 1607.01759，2016-07-06（fastText，仅引用）
- Yang 等，[Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850)，arXiv 2311.04850，2023-11-08（改写题检测，仅核对标题与日期；具体数字见 evaluation/04）
- Longpre 等，[The Data Provenance Initiative: A Large Scale Audit of Dataset Licensing & Attribution in AI](https://arxiv.org/abs/2310.16787)，arXiv 2310.16787，2023-10-25。核对摘要（1800 多个数据集，许可证缺失率 70% 以上、错误率 50% 以上）
- Gebru 等，[Datasheets for Datasets](https://arxiv.org/abs/1803.09010)，arXiv 1803.09010，2018-03-23（仅引用）
- 知识章：[training/01 轨迹数据](../../training/trajectory-data/README.md)（MinHash/LSH 推导）、[papers/02 DeepSeekMath](../../../papers/02-deepseekmath-grpo.md)（语料管线与 10-gram 去污染）、[evaluation/02 LLM-as-Judge](../../evaluation/llm-as-judge/README.md)（Cohen's κ 推导）、[evaluation/04 Benchmark](../../evaluation/benchmarks/README.md)（污染的行为检测）

**本章自己的推导**（均有代码验证）：第 3.4 节的精度-保留率关系、按目标精度选阈值、π 变化的影响、置信下界选阈值；第 5.2 节 n-gram 误报和漏报的闭式；第 5.5 节污染虚高与 clean 子集的偏差；第 6.1 节 m = 2 时 Fleiss' κ ≤ Cohen's κ；第 6.4 节单标与多标的标准误对比。第 3.2、4.4、7.1 节的代码是示意实现，规则阈值来自 Gopher，其余口径为本文自定。
