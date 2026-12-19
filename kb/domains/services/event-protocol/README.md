# 从模型输出到用户界面

> 预计 105 分钟 · [练习与追问](questions.md) · [系统总览](../../../overview.md)

流式交互至少要分别跟踪事件是否送达、模型是否结束生成、业务操作是否生效。这三种状态由不同的组件维护。客户端断线后可能重复收到已经显示过的事件，即使模型只运行了一次，界面也可能重复追加文本或出现两个操作按钮。

例如，数据助手生成查询结果后，允许用户确认导出。重连时客户端应恢复同一份导出预览。若它把回放的确认事件当成新请求，已有导出任务也可能被重复提交。

## 1 三种边界

一次网络读取可以只拿到半个字符，也可能拿到多条事件。传输层负责把字节还原为事件。模型适配器再把增量文本、工具调用片段和结束原因组装为完整提议。界面消费的是应用已经解释过的事件，例如“展示导出预览”“等待用户确认”“导出任务已创建”。这三种边界通常不重合。

| 从哪里读 | 如何确定完成 | 允许改变什么 |
|---|---|---|
| 字节流 | 解码器得到一个完整事件帧 | 缓冲区和读游标 |
| 单次生成 | 指定调用收到正确的终止标记，字段完整并通过业务校验 | 生成草稿或候选操作 |
| 业务操作 | 收到可核对的导出任务编号或终态查询结果 | 任务状态与用户通知 |

[网关的流式输出](../gateway-reliability/README.md#6-流式输出)解释 SSE 分帧和断流。按照 [HTML 标准中的事件流规则](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation)，事件 ID 可以用于重连。以下应用自己定义了递增序号及快照规则。服务必须实际保存可回放的记录，连接协议本身无法补出服务端已经删除的事件。

## 2 结构化输出何时生效

模型可能同时准备两项工具调用。每段参数都要归到具体的调用标识下，按该调用的片段顺序合并。若两次尝试都使用了局部序号 0，再加上尝试编号。一次生成因长度耗尽而结束时，即便最后一段恰好是合法 JSON，也不能当作完整的调用提议。

下面的导出工具只接受 CSV 和 JSON 两种格式，最大行数必须是 1 到 1000 的整数。示例保留 JSON 对象中的所有键值对，在转成字典之前检查重名键。若直接采用最后一个值，预览组件和执行组件可能对同一对象作出不同解释。

```python
import json


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('字段重名')
    return obj


def proposal(parts, finished):
    if not finished:
        return None
    obj = json.loads(''.join(parts), object_pairs_hook=unique)
    if type(obj) is not dict or set(obj) != {'format', 'limit'}:
        return None
    if obj['format'] not in ('csv', 'json'):
        return None
    if type(obj['limit']) is not int or not 1 <= obj['limit'] <= 1000:
        return None
    return obj


parts = ['{"format":"c', 'sv","limit":1000}']
assert proposal(parts, True) == {'format': 'csv', 'limit': 1000}
assert proposal(parts, False) is None
assert proposal(['{"format":"csv","limit":true}'], True) is None
assert proposal(['{"format":"csv","limit":1001}'], True) is None
try:
    proposal(['{"format":"csv","format":"json","limit":1}'], True)
except ValueError:
    pass
else:
    raise AssertionError('重名字段未被拒绝')
```

字段不完整时可以要求模型补齐参数。请求符合格式也可能没有权限，例如用户获准查看聚合结果，却无权导出明细。业务服务还要核对身份、数据范围和操作权限。解析错误要在适配器处转成明确的失败事件，避免界面把未闭合的草稿永久显示成“正在提交”。

## 3 让界面可以重建

把任务事件写成 `(run, seq, kind, payload)`。`run` 标识一次运行，`seq` 由该运行的单一追加点分配。它在这条可见事件流内连续，重复投递的同一序号必须具有相同内容。同一条消息的两个相同字可能都是真的，不能按文字去重。

| 事件 | 内容 | 页面变化 |
|---|---|---|
| `draft` | 一段文字 | 追加到当前草稿 |
| `offer` | 结果集标识与预览版本 | 替换旧操作区，只显示一个可选项 |
| `receipt` | 已核验的导出任务编号 | 结束等待，显示结果，移除选择控件 |

```python
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class View:
    run: str
    seq: int = 0
    text: str = ''
    offer: str = ''
    receipt: str = ''


def apply(v, event):
    run, seq, kind, payload = event
    if run != v.run or seq <= v.seq:
        return v
    if seq != v.seq + 1:
        raise LookupError(v.seq + 1)
    if v.receipt:
        raise ValueError('运行已结束')
    if kind == 'draft':
        return replace(v, seq=seq, text=v.text + payload)
    if kind == 'offer':
        return replace(v, seq=seq, offer=payload)
    if kind == 'receipt':
        return replace(v, seq=seq, offer='', receipt=payload)
    raise ValueError(kind)


rows = [('r', 1, 'draft', '结果已就绪'), ('r', 2, 'offer', 'report7@3'),
        ('r', 3, 'receipt', 'export11')]
v = apply(View('r'), rows[0])
assert apply(v, rows[0]) == v
assert apply(v, ('other', 2, 'draft', '查询失败')) == v
try:
    apply(v, rows[2])
except LookupError as e:
    assert e.args == (2,)
else:
    raise AssertionError('漏掉了序号缺口')
end = apply(apply(v, rows[1]), rows[2])
assert end.receipt == 'export11' and not end.offer and end.text == '结果已就绪'
```

这里的 `seq <= v.seq` 依赖一个前提。事件存储必须保证同一运行的每个序号只对应一条不可变记录。若客户端先收到序号 6 的预览，重连却又收到序号 6 的收据，直接丢弃第二条会掩盖冲突。服务端应限制 `(run, seq)` 唯一，写入重试时比较事件种类和内容。客户端若发现冲突，应暂停应用增量并重新读取权威状态。

客户端遇到缺口时请求缺失区间。若服务端已清理这些记录，则读取一份带有高水位序号的完整快照，原子替换本地视图，再从高水位之后继续。若快照内容来自序号 41，游标却取在另一次读取时的 43，第 42、43 条事件会被永久跳过。快照和高水位必须对应同一逻辑时刻。

从多条内部流合成外部流时，先做可见性过滤，再分配面向该订阅的连续序号。否则每个隐藏事件都表现为客户端无法填补的缺口。如果服务只能给出单调但不连续的游标，客户端应将其作为不透明的恢复位置，不能继续使用上面的加一判断。

### 在重连时合并实时事件与历史事件

假设客户端重连时最后确认序号为 5。它若先读到历史末尾 7，随后才注册实时订阅，那么两步之间新写入的 8 可能永久缺失。可以让服务端提供“从游标开始一直订阅”的单一接口。若只能独立读取历史和订阅实时流，则先建立订阅并等待服务端确认，再取当前历史高水位。这期间到达的实时事件暂存在本地。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 事件服务
    C->>S: 建立订阅，暂存新事件
    S-->>C: 确认订阅生效
    S-->>C: 实时事件 7
    C->>S: 读取游标 5 之后的历史
    S-->>C: 事件 6、7，高水位 7
    S-->>C: 实时事件 8
    Note over C: 应用 6、7，跳过重复的 7，再应用 8
```

一次重连可能同时带来乱序和重复。下例只处理一个运行的不可变事件，序号在这条流里连续。暂存器只交付连续前缀，缺口以后的内容保留到补齐为止。

```python
def contiguous(cursor, events):
    pending, emitted = {}, []
    for seq, text in events:
        if seq <= cursor:
            continue
        pending[seq] = text
        while cursor + 1 in pending:
            cursor += 1
            emitted.append(pending.pop(cursor))
    return cursor, emitted, pending


rows = [(7, '已'), (6, '结果'), (7, '已'), (8, '就绪')]
assert contiguous(5, rows) == (8, ['结果', '已', '就绪'], {})
assert contiguous(5, [rows[0], rows[-1]]) == (5, [], {7: '已', 8: '就绪'})
```

若重复序号可能携带不同内容，需要对正文摘要做一致性检查，出现冲突就重新读取权威快照。若缺口一直没有填补，按事件数、字节量和等待时间限制暂存区，超过上限时切换到快照恢复。否则仅漏掉一个小事件就能让后续所有输出在内存里积压。

## 4 确认、取消与重连

用户确认的是结果集 `report7` 的第 3 版预览。若服务端已切换到 `report8@4`，直接读取当前页面状态就会导出未经确认的数据。提交时应携带用户看到的结果集标识和预览版本。每个版本都绑定具体的数据快照、格式和行数。服务端在一次条件更新中核对版本与待确认状态，发现不匹配就刷新预览，请用户重新确认。

```python
def decide(current, seen, state):
    if state == 'confirmed':
        return 'show_receipt'
    if state == 'submitted':
        return 'reconcile'
    if state != 'offered' or seen != current:
        return 'refresh'
    return 'eligible'


assert decide('report8@4', 'report7@3', 'offered') == 'refresh'
assert decide('report7@3', 'report7@3', 'submitted') == 'reconcile'
assert decide('report7@3', 'report7@3', 'confirmed') == 'show_receipt'
```

`eligible` 只是判断结果。实际提交还要解决两个客户端同时确认的问题。可以令业务服务在预期状态仍为待确认时写入唯一操作记录，冲突者读取已有记录。用户关闭浏览器只会中断订阅。取消任务需要单独指令，已经生成的导出文件还要按访问策略撤销下载链接，已下载的数据无法通过取消任务收回。

每秒 20 条增量、平均每条 300 字节、保留 5 分钟，一条持续活跃的流需要约 1.8 MB 原始事件。若只保留最后一段文字，重连后就无法恢复候选状态。可压缩的是可合并的增量，确认与撤销的因果顺序必须保留。测试时在每一个事件边界断开一次，比较回放后的视图和未断开的视图，再独立核对实际创建的导出任务数。
