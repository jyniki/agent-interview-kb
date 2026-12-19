# Hindsight：从跨会话事件中检索证据、归纳规律

Hindsight 为应用提供独立的记忆库。它能保存带时间的材料，围绕人物、事件和实体关系检索事实，也能根据多条记录生成综合判断。应用可以只取证据，交给自己的 Agent 回答；也可以把查找、补充和综合证据的过程委托给 Hindsight。两种调用的返回值、延迟和评测方法都不同。

![Hindsight 在记忆库中分别维护事实和后台归纳结果，检索结果可直接返回或交给推理过程使用](assets/hindsight.svg)

## 一个记忆库里有哪些数据

`bank_id` 指定本次读写的记忆库。按用户划分，便于管理个人历史；按项目划分，便于共享团队事实。应用需要先核验调用者可使用的库，再把可信的标识传给客户端。标签可以缩小检索范围，但不能代替授权。例如，Python 客户端的 `tags_match="any"` 也允许命中无标签记录，严格排除无标签材料要使用相应的严格匹配模式。

| 对象 | 从哪里来 | 适合回答什么 |
| --- | --- | --- |
| 文档与原文片段 | 输入的材料，可附来源标识、上下文和时间 | 原话是什么，抽取时是否遗漏了限定条件 |
| `world`、`experience` | 区分外部事实和 Agent 自身经历的抽取结果 | 何时发生了什么，谁做过什么 |
| `observation` | 后台根据相关事实形成的归纳，保留支持证据 | 哪些倾向在多次记录中反复出现 |
| Mental model | 围绕预先定义的问题生成并保存的答案，可按策略刷新 | 每次启动都要读取的稳定概况 |

事实已经过抽取，和原文并不等价。一个归纳结论可以来自多条事实，而多条事实也可能来自同一份输入。判断证据是否独立时，需要回到来源，不能直接数返回条目。

## Retain：写入和归纳分开完成

`retain` 接收内容、事件时间和可选的 `document_id`。在常规事实抽取路径中，系统识别实体、时间和关系，对实体进行归一化，并为后续检索建立索引。同一文档有新内容时，`update_mode` 可以表达替换或追加。后台归纳随后依据相关事实更新 observation；如果业务需要立刻读到最新变化，应先查询事实，不要等待一份已有摘要恰好刷新。

```mermaid
sequenceDiagram
    participant A as 应用
    participant E as 记忆引擎
    participant W as 后台任务
    participant B as Bank
    A->>E: retain_async=True，提交材料和 operation_id
    E-->>A: 返回操作标识
    E->>W: 安排抽取任务
    W->>B: 写入事实、时间与关联
    A->>E: 核实写入已完成后查询事实
    E->>B: 按库和条件检索
    B-->>E: 返回候选
    E-->>A: 返回选出的事实
    opt 开启后台归纳，完成时间独立
        W->>B: 创建或修订 observation
    end
```

三个标识各有用途：`bank_id` 决定范围，`document_id` 指向材料，`operation_id` 标识一次异步提交。若网络中断导致确认丢失，调用方可以用相同的 UUID 重试同一次异步提交，服务端返回原操作，避免重复排队。同步 `retain` 忽略这个参数；新的材料也不应复用上次的操作标识。参见[客户端参数](https://github.com/hindsightai/hindsight/blob/8fab6bae82c5f10056434c5b014df2dbd7fc7b5c/hindsight-clients/python/hindsight_client/hindsight_client.py#L554)和[异步提交实现](https://github.com/hindsightai/hindsight/blob/8fab6bae82c5f10056434c5b014df2dbd7fc7b5c/hindsight-api-slim/hindsight_api/engine/memory_engine.py#L25523)。

## Recall：先找候选，再决定哪些证据值得带回

[检索引擎](https://github.com/hindsightai/hindsight/blob/8fab6bae82c5f10056434c5b014df2dbd7fc7b5c/hindsight-api-slim/hindsight_api/engine/memory_engine.py#L10094)按事实类型组织候选。向量检索适合不同措辞的同一语义，关键词检索保留精确名称，图检索沿实体与事件关系找到间接相关的记录。有时间约束且产生相应结果时，再加入时间候选。查询“上周”时应指定查询时间基准 `query_timestamp`，否则不同日期重放同一个问题，检索窗口可能已经变化。

常规融合路径使用倒数排名融合（RRF）：候选在各路排名越靠前，累加的贡献越高。这样无需把关键词分数直接与向量相似度相加。源码还提供交错合并分支，不能把 RRF 当成所有配置的固定步骤。融合之后再排序、选择和裁剪；`budget` 影响检索过程投入，`max_tokens` 限制主要返回内容，二者作用不同。

同时查询事实与归纳时，`prefer_observations` 可以折叠已被归纳覆盖的来源事实。需要审计结论时，可请求 `include_source_facts`，需要核对原话时再请求 `include_chunks`。两类附加材料有各自的预算，宿主拼装提示时仍要计算总长度。

## Reflect：谁负责最后的判断

[`reflect_async`](https://github.com/hindsightai/hindsight/blob/8fab6bae82c5f10056434c5b014df2dbd7fc7b5c/hindsight-api-slim/hindsight_api/engine/memory_engine.py#L17321) 可以通过只读工具查阅已保存的概况、检索事实、寻找归纳，或展开原文，经过多次取证后形成回答。这条查询路径不会自动把回答写回成新事实。若应用每次都把生成的总结再次当作独立材料写入，模型推断就可能在下次查询时成为自己的证据。

应用已有统一的回答模型和引用规范时，直接使用 `recall` 更容易控制输入与归因。需要综合多段经历、且允许额外工具调用时，可以评估 `reflect`。同一个概况如果被反复询问，还可以预先定义 Mental model，把生成开销移到刷新阶段，并单独检查内容的新鲜度。

## 接入与面试推演

本地可用 Python 嵌入式服务验证一组材料，也可独立部署 API 与数据库，供多个应用共享。下例假定本机已按[项目部署说明](https://github.com/hindsightai/hindsight/blob/8fab6bae82c5f10056434c5b014df2dbd7fc7b5c/README.md)启动服务、配置模型并安装 `hindsight-client`，使用独立测试库。

```python no-run
from hindsight_client import Hindsight

client = Hindsight(base_url="http://localhost:8888")
bank = "release-policy-test"
for date, rule in [("2025-04-01", "每周二发布"), ("2025-06-01", "改为每周四发布")]:
    client.retain(bank_id=bank, content=f"自 {date} 起，项目{rule}。",
                  timestamp=f"{date}T00:00:00Z", document_id=f"policy-{date}")

question = "五月和七月分别在哪一天发布？何时发生了变化？"
evidence = client.recall(bank_id=bank, query=question, types=["world"], trace=True)
answer = client.reflect(bank_id=bank, query=question, include_facts=True)
print(evidence, answer)
```

**只查到新规则，回答碰巧正确，算成功吗？** 对当前规则的单点查询可能足够；对这道比较题，预期证据同时包含四月与六月的记录。检查五月为周二、七月为周四、变更日为六月一日三个判断，并单独统计必要证据是否齐全。`reflect` 可以自行再次取证，应检查它实际使用的事实，不能把上一次 `recall` 的结果当成它的完整输入。

可以把证据覆盖与答案正确性分别评分。下面的离线检查接受已经核对过的文档 ID 和三个结构化判断。第一种结果答对了，但缺少旧规则的依据；第二种取全了证据，却把变更月份说错了。

```python
def grade_policy(document_ids, claims):
    required = {"policy-2025-04-01", "policy-2025-06-01"}
    expected = {"五月": "周二", "七月": "周四", "变更日": "2025-06-01"}
    coverage = len(required.intersection(document_ids)) / len(required)
    correct = sum(claims.get(k) == v for k, v in expected.items())
    return coverage, correct / len(expected)


claims = {"五月": "周二", "七月": "周四", "变更日": "2025-06-01"}
old, new = "policy-2025-04-01", "policy-2025-06-01"
assert grade_policy([new, new], claims) == (0.5, 1)
assert grade_policy([old, new], dict(claims, 变更日="2025-07-01")) == (1, 2 / 3)
```

文档 ID 只负责去重。实际打分前还要核对每段原文是否支持对应判断，不能把引用过某份文档等同于引用正确。

[记忆系统对比](README.md) · [检索与融合](../../domains/data/rag-search/README.md) · [对应练习：如何评测记忆系统](../../domains/context/memory/questions.md#core-memory-007-怎么评测一个记忆系统)

> 资料核对：2026-12-19。源码依据：`8fab6bae82c5`，文中链接指向该提交。
