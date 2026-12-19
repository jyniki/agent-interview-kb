# Mem0：把对话中的信息变成可查询、可修改的记忆条目

Mem0 提供一组读写长期记忆的接口。应用可以在生成回答前按用户或任务搜索相关条目，在一轮对话结束后提交新消息，也可以让用户直接修改或删除某条记忆。模型最终看见哪些内容、发现冲突时相信哪一条，仍取决于调用它的应用。

下文分析开源 Python SDK 的同步 `Memory` 类和普通文本路径。托管平台、其他语言 SDK 与不同版本的接口和内部策略可能不同。

![Mem0 的模型抽取与直接创建两条路径汇入记忆存储，应用按范围搜索、按标识修改条目](assets/mem0.svg)

## 接入时先定作用域

`user_id` 表示记忆所属的用户，`agent_id` 区分助理，`run_id` 可以限定一次运行。调用 `add` 时通过命名参数传入这些标识；调用 `search`、`get_all` 时通过 `filters` 指定检索范围。仅按用户查询与按用户、助理共同查询，能看到的集合可能不同。若希望跨会话延续偏好，却每次都带上新生成的 `run_id` 做过滤，旧偏好就可能被排除。

作用域应由应用根据登录身份和业务关系决定。尤其是 `get`、`update`、`delete` 这样的单条操作，外层服务要先确认该 ID 属于当前调用者可操作的范围。列表查询带过 `filters`，不会自动约束下一次按 ID 发出的修改。

## 两条写入路径

[`Memory.add`](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L760) 规范化消息和作用域后，把普通文本交给 `_add_to_vector_store`。默认的 `infer=True` 适合从自然对话中提炼信息；如果上游已经得到明确、可直接使用的陈述，可以选择 `infer=False`。

```mermaid
flowchart TD
    A[消息和作用域] --> B{需要抽取事实吗}
    B -->|是| C[取近期消息并检索相关旧条目]
    C --> D[模型抽取候选记忆]
    D --> E{有通过去重的条目吗}
    E -->|有| F[写入向量和元数据]
    E -->|没有| G[没有新增条目]
    B -->|否| H[跳过系统消息，逐条处理有效消息]
    H --> F
    F --> I[记录变更历史并返回条目标识]
```

默认路径有两个容易混淆的步骤：

- **给抽取模型提供上下文。** 此版本读取最近最多 10 条消息，再用新输入检索同范围内最多 10 条相关旧记忆。前者帮助理解指代，后者帮助判断哪些内容已有记录。这两个上限属于所引版本的实现细节，不是应用必须采用的检索参数。
- **对候选文本去重。** [增量写入实现](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L1008)比较已取回条目与本批候选的文本摘要值。它能过滤这两个集合中的相同文本，但覆盖不到未取回的旧条目，也不能仅凭文本相等判断两句话是否语义冲突。

因此，不能把 `add` 当作“一定找到旧偏好并覆盖”的接口。这个版本的普通抽取路径产生新增条目；想更正已知记录，应显式调用 `update`。直接创建路径则绕过上述抽取和候选去重，仍要计算向量。若调用方重放相同输入，必须自己处理重复事件。

## 搜索时，关键词能否补回向量漏掉的记录

在 [`_search_vector_store`](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L1642) 中，系统先处理查询文本、识别实体并计算查询向量。它会多取一些语义候选，在后端支持时还会取得关键词分数，并根据实体关联构造加分信号。

关键在于送入 `score_and_rank` 的候选集合。该实现遍历语义结果构造列表，默认跳过过期条目，再把关键词分数和实体信号交给排序函数。**只有关键词检索命中、却没有进入语义候选集的条目，不能仅靠关键词加分进入这条路径的结果。** 这与把多个候选集合取并集再排序的检索器不同。

如果专有名词检索效果差，先查目标 ID 有没有进入语义候选，再检查阈值与排序。若候选阶段已经缺失，调高关键词权重不会补回目标；若候选存在但排名靠后，则可以检查关键词后端是否可用、实体是否被识别，以及阈值是否过严。

## 更正、过期与删除是三种不同的操作

下面的代码以应用已经确认的偏好为输入，故意跳过自动抽取，以便单独观察同一条记忆的生命周期。执行前需安装 `mem0ai`，按[开源版说明](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/README.md)配置模型、嵌入服务和测试存储。

```python no-run
from uuid import uuid4
from mem0 import Memory

memory = Memory()
user = f"format-test-{uuid4()}"
try:
    result = memory.add("导出表格默认使用 CSV。", user_id=user, infer=False)
    record_id = result["results"][0]["id"]
    memory.update(record_id, text="导出表格默认使用 XLSX。")
    print(memory.get(record_id))
    print(memory.search("导出格式", filters={"user_id": user}, top_k=3))
    print(memory.history(record_id))
finally:
    memory.close()
```

`get` 用来检查已知 ID 的当前值，`search` 用来验证真实查询能否找到它，`history` 用来追踪变化。后两者无法互相替代。[更新实现](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L2052)在文本变化后更新向量、文本索引字段与历史，并尝试重建实体关联；通过 `metadata` 不能把原条目改归另一用户。

设置 `expiration_date` 后，过期条目默认不出现在搜索和列表里，但仍有显式查看过期记录的选项。`delete` 则删除对应向量记录，并把先前的值写入删除历史。这意味着“检索不到”和“所有副本已清除”是两种验收标准。若业务要求彻底清除，还需核对历史、原始消息、缓存和备份各自的保留策略。

下面用离线代码检查一次更正。假设应用已经按当前用户和偏好名过滤，把结果整理成 `(记忆 ID, 文本)`。先检查指定 ID，再检查搜索能否找到新值，最后检查旧值是否仍与新值一起出现。

```python
def check_update(record_id, current, hits, expected):
    if current != expected:
        return "指定记录尚未更新"
    if (record_id, expected) not in hits:
        return "检索缺少更新后的记录"
    if any(text != expected for _, text in hits):
        return "同一偏好存在冲突值"
    return "本次查询只返回当前值"


old = ("a", "CSV")
new = ("b", "XLSX")
assert check_update("b", "XLSX", [old], "XLSX") == "检索缺少更新后的记录"
assert check_update("b", "XLSX", [new, old], "XLSX") == "同一偏好存在冲突值"
assert check_update("b", "XLSX", [new], "XLSX") == "本次查询只返回当前值"
```

这项检查只能判断返回的候选集合。若需要证明存储中没有旧值，还要按业务键枚举记录；不能用一次有数量限制的搜索替代。

## 部署取舍与面试推演

单个 Python 应用可以直接嵌入 SDK，自选模型、嵌入服务与存储后端。多个服务需要共享记忆时，可部署独立服务，统一身份映射和访问规则。迁移后应分别检查向量记录、变更历史与实体关联：它们的写入步骤不同，不能仅凭主记录存在就认定其他数据都已同步。

**用户改了偏好，却仍然收到旧格式，怎么定位？** 先按已知 ID 读取当前值。若当前值正确，再按实际作用域检索，检查是否另有旧条目并存。若检索结果正确，继续看宿主是否沿用旧缓存或在裁剪提示时删掉了更新。若业务规定只能有一个当前值，应用可以维护“用户、偏好名 → 记忆 ID”的映射，由业务层处理并发修改和版本冲突。

[记忆系统对比](README.md) · [长期记忆](../../domains/context/memory/README.md) · [向量检索题库](../../domains/data/embedding-retrieval/questions.md)

[对应练习：新旧记忆冲突处理](../../domains/context/memory/questions.md#core-memory-004-新旧记忆冲突怎么处理)

> 资料核对：2026-12-19。源码依据：`01e71093f862`，文中链接指向该提交。
