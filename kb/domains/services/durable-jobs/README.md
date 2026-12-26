# 长任务的执行权、超时与写回

> 预计 130 分钟 · [练习与追问](questions.md) · [系统总览](../../../overview.md)

执行长任务时，工作进程可能在租约过期后恢复运行。即使旧进程提交的文件内容完全正确，存储端仍要检查它是否持有当前执行权、生成时读取的输入是否仍然有效，以及同一批次是否已经交付。最后写入者可能恰好是使用旧数据的进程。

以每日故障摘要为例，周一的生成任务失联，调度器重新派发。运维人员修订了告警分类，新进程读取修订版并发布摘要。旧进程恢复后仍持有原始告警快照。若发布接口只核对文件格式，已修订的告警就会被错误地改回旧分类。

## 1 业务批次与执行尝试

本例用业务日期、项目标识和任务类型确定一个批次，另存所读数据的版本。一次日历触发可以产生零次或多次执行尝试。午夜后重跑前一天的任务，业务日期仍然是前一天。补跑时若按进程启动时间选取输入，就会把昨天缺失的批次和今天的新批次混在一起。

```mermaid
stateDiagram-v2
    [*] --> Ready
    Ready --> Running: 领取批次与代次
    Running --> Ready: 租约过期且没有外部提交
    Running --> Staged: 候选产物完成
    Staged --> Rejected: 验收失败或输入过期
    Staged --> Published: 原子提交成功
    Staged --> Uncertain: 已发送但提交结果不明
    Uncertain --> Published: 核对到同批次收据
    Uncertain --> Ready: 已确认未提交且旧请求失效
    Rejected --> Ready: 修订输入后重新排队
```

运行时定期续约，只能减少重复执行，不能阻止暂停的旧进程在恢复后继续写入。每次重新领取任务时递增代次，写入方把代次一同交给最终存储。最终存储必须能判别过期代次。若只在工作进程发起请求前检查一次，检查结束后仍有被暂停的窗口。

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Attempt:
    batch: str
    epoch: int
    source: int


def publish(row, candidate):
    # 用一次不可分割的状态转换模拟数据库条件写入。
    if row['batch'] != candidate.batch or row['epoch'] != candidate.epoch:
        return 'stale_owner'
    if row['source'] != candidate.source:
        return 'stale_input'
    if row['receipt'] is not None:
        return 'already_done'
    row['receipt'] = (candidate.batch, candidate.source)
    return 'published'


current = dict(batch='search-mon', epoch=5, source=8, receipt=None)
assert publish(current, Attempt('search-mon', 4, 8)) == 'stale_owner'
assert publish(current, Attempt('search-mon', 5, 7)) == 'stale_input'
new = Attempt('search-mon', 5, 8)
assert publish(current, new) == 'published'
assert publish(current, new) == 'already_done'
```

还要明确租约到期与执行权失效是否同时发生。上例在新领取者推进代次之后才拒绝旧写入。假设租约在 10:00 到期，10:02 才有人重新领取，旧进程在 10:01 提交时仍能通过代次检查。若业务要求到期立即禁止提交，存储端必须在同一次条件写入中按可信时钟检查 `now < expires_at`。仅在进程侧先读时间再发请求，仍有跨过截止时刻的可能。

示例的 `already_done` 假设一个批次只能有一个交付物。订正版应当有独立修订号，仍需明确原版能否继续展示。若多个存储参与提交，常用做法是先写不可变的内容，再用条件写入更新发布清单的指针。失败产生的孤立文件可以稍后回收，客户端不会读到组装了一半的报告。

## 2 时间预算从哪里消耗

某次任务的上限是 180 秒。排队用了 25 秒，第一次生成用了 75 秒，两次尝试之间等待 10 秒。验收和写回需要预留 35 秒，第二次生成最多还剩 35 秒。给每次调用重新分配 180 秒会使总时长失去上界。

```python
def allot(deadline, now, reserve, per_call):
    return max(0, min(per_call, deadline - now - reserve))


assert allot(180, 25 + 75 + 10, 35, 90) == 35
assert allot(180, 146, 35, 90) == 0
assert allot(180, 20, 35, 90) == 90
```

同一进程内用单调时钟计算经过时间。跨进程保存可共享的截止时刻，接收方换算剩余预算时要考虑时钟误差。两个并行分支分别用时 40 秒和 60 秒，若同时开始，等待两者只消耗 60 秒墙钟时间，计算用量却可能要算 100 秒。服务费与用户等待时间应分别入账。

故障诊断需要足够细的事件。每条记录至少有批次、代次、阶段、开始或结束、相对时间和产物标识。看一次虚构运行的末尾记录。

| 已用秒数 | 已知事实 | 还不能判断什么 |
|---:|---|---|
| 25 | 工作进程领取了批次 | 模型调用是否已发出 |
| 100 | 首次生成结束，校验发现缺段 | 重试能否补齐内容 |
| 110 | 第二次生成开始 | 是否还在消耗资源 |
| 145 | 调度器停止等待 | 下游是否真正停止 |

缺少结束事件只能定位等待区间。若调度器同时记录了取消请求，仍需核对工作进程退出状态、远端任务状态以及收据。延长超时之前，先看耗时集中在排队、外部调用还是验收，三者需要的措施不同。

## 3 候选产物和写回凭据

验收时逐项核对输入和报告中的告警标识。告警编号只在服务内唯一，两个服务各有一条编号为 42 的告警。只比较编号集合，会漏掉缺失的服务。把服务名和编号一起作为键，同时检查各键的出现次数，才能发现汇总时的重复或遗漏。

```python
from collections import Counter


def acceptable(expected, result):
    return (Counter(expected) == Counter(result)
            and len(set(result)) == len(result))


expected = [('api', 42), ('worker', 42)]
assert acceptable(expected, list(reversed(expected)))
assert not acceptable(expected, [expected[0]] * 2)
assert not acceptable(expected, expected + [expected[0]])
```

验收完成后记录输入版本、候选内容摘要、校验规则版本和目标批次。提交时重新比较输入版本，并绑定刚才验收的同一份不可变产物。若目标服务支持条件写入，可对照 [HTTP 条件请求中的 If-Match](https://www.rfc-editor.org/rfc/rfc9110.html#section-13.1.1) 理解对象版本变化时的处理。对象版本、任务代次和业务去重分别解决不同问题，条件写入只提供其中一项。

### 从进程结束到发布内容可见

单条记录写入成功后，还要证明客户端看见的是通过验收的那一版。可以将一次发布拆为四个可独立核对的对象。工作进程在版本 `v7` 上生成内容，校验器对内容摘要 `d1` 签发检查结果，提交者尝试把基线从 `v7` 推进到 `v8`，客户端再从实际服务入口读取清单。每一步失败时可采取的下一步各不相同。

| 最后可证实的状态 | 可能的原因 | 恢复动作 |
|---|---|---|
| 只有生成报告 | 进程在保存候选摘要前退出 | 检查候选是否可读取，缺失时重新生成 |
| 有候选和检查结果，基线已变化 | 运维人员或另一个批次更新了清单 | 读取新基线，重新合并、检查 |
| 当前清单已指向正确摘要，回执丢失 | 提交成功但回传中断 | 恢复收据，避免第二次发布 |
| 发布清单正确，客户端仍拿到旧版 | 只读副本或缓存尚未刷新 | 记录传播延迟，检查实际读取路径 |

下面的模型中，存储以不可变字节保存文件，摘要只证明字节一致。检查记录必须来自可信校验器，摘要相同并不能单独证明候选通过了检查。`commit` 模拟一次带条件的状态更新。实际系统须由存储端保证原子性。

```python
from hashlib import sha256


def commit(current, expected, content, approved):
    digest = sha256(content).hexdigest()
    if digest != approved:
        return 'check_again', current
    if current == (expected + 1, digest):
        return 'already_visible', current
    if current[0] != expected:
        return 'rebase', current
    return 'published', (expected + 1, digest)


body = b'api:42, worker:42'
checked = sha256(body).hexdigest()
old = (7, 'prev')
status, live = commit(old, 7, body, checked)
assert status == 'published' and live == (8, checked)
assert commit(live, 7, body, checked) == ('already_visible', live)
assert commit(old, 7, body + b'!', checked) == ('check_again', old)
assert commit((8, 'other'), 7, body, checked)[0] == 'rebase'
```

这段模型只判断目标内容是否可见。两个执行者可能恰好生产相同字节，即使清单满足预期，也无法凭摘要判断是谁完成了发布。需要做业务结算或逐次审计时，要另存批次、执行代次、提交者与收据之间的关联。

### 已有执行收据，为什么仍要恢复投递

执行结果和通知送达是两个独立的事实。进程在提交成功后、通知送达前退出，恢复程序若把“未通知”解释为“未执行”，就会重复写入。可把执行收据和待投递记录放在同一个本地事务中；外部服务无法参与事务时，先按稳定业务键核对结果，再补记收据。投递使用另一把键，由收据、目标渠道和消息用途组成。

| 恢复时可验证的事实 | 下一步 | 仍需保留的状态 |
|---|---|---|
| 提交已发出，结果未知 | 按原业务键查询，查询暂不可用时退避 | 原输入版本和请求标识 |
| 已有提交收据，目标权限暂不可查 | 等待鉴权恢复，重新检查当前接收方 | 待投递记录及截止时间 |
| 已明确撤销投递权限 | 停止向原目标发送，记录原因 | 已完成的执行收据 |
| 投递已发出但回执丢失 | 查渠道记录或按原投递键去重 | 投递标识和最后一次尝试 |

若渠道既不支持按键去重也不支持查询，系统无法仅凭本地记录保证恰好送达一次。应由业务决定允许重复通知还是进入人工核对。[OpenClaw 网关](../../../practice/personal-agents/openclaw.md)展示了运行与渠道交付分别恢复时的权限判断。

## 4 定时触发与故障演练

每日报告缺一天就影响结算，应逐日补齐。只展示最新状态的候选推荐可以合并错过的触发，直接重算最新快照。策略取决于下游是否依赖中间状态。按本地日期生成任务时还应明确时区、跨日归属和重复触发规则。

可以在测试存储上安排三次故障。第一次在产物生成后停止工作进程，预期客户端仍读到旧清单。第二次在验收后更新输入，预期条件提交被拒绝。第三次在清单更新完成后丢弃调用回执，预期下次按批次取回同一收据。三个实验都要检查最终可见内容与提交次数。进程退出码只能回答进程是否按约定结束。

单次会话如何恢复工具结果见[上下文与检查点](../../context/context-compaction/README.md)。怎样从父子调用还原并行耗时见[Trace 与回放](../tracing-replay/README.md)。
