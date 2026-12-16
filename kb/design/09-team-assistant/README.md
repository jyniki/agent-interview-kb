# 团队主动型助手与事件订阅

> 限时 45 分钟 · [练习与追问](questions.md) · [系统总览](../../overview.md)

## 1 题面

开源文档维护者订阅构建提醒。相同版本连续失败只提醒一次，修复后补发恢复消息。订阅可暂停，成员离组后应停止接收。设计一个能持续跟进这些事件的团队助手，并估算集中重跑时的通知延迟。

## 2 先确定通知的单位

团队主动型助手（Super Agent）在这里负责跟踪已经订阅的事项。能否主动发出通知取决于订阅约定和故障状态，生成模型只负责摘要。

一个提交会触发多个构建任务，同一个构建又能重试。按事件编号去重只能消除重复投递。两台机器分别报告同一版本的失败，会有两个不同的事件编号。维护者关心的却是同一条发布线是否出现了新的故障。

设上游提供每条发布线按顺序递增的状态版本。事件给出的是完整状态，允许合并中间更新。告警键由项目、发布线、故障起始版本、通知类型、订阅和投递目标组成。故障起始版本只在健康变为故障时改变。恢复后再次失败，即使代码版本相同，也会创建新故障。

```python
def transitions(rows):
    seen, opened, actions = -1, None, []
    for version, failed in rows:
        if version <= seen:
            continue
        seen = version
        if failed and opened is None:
            opened = version
            actions.append((opened, 'notify'))
        elif not failed and opened is not None:
            actions.append((opened, 'resolve'))
            opened = None
    return actions


history = [(1, False), (2, True), (3, True), (3, True), (4, False),
           (2, True), (5, True)]
assert transitions(history) == [(2, 'notify'), (2, 'resolve'), (5, 'notify')]
assert transitions([(4, False), (2, True)]) == []
```

最后一个断言暴露了方案的代价。若只关心当前状态，丢弃迟到的失败避免误报。若要求所有短暂故障都入审计记录，则需先保存完整事件，检测版本缺口，回补后按序重放。每次故障都需要通知的订阅必须读取这条完整历史。

## 3 架构与职责

```mermaid
flowchart LR
    E[构建事件] --> I[事件收件箱]
    I --> S[按发布线更新故障状态]
    S --> O[同一事务写通知意图]
    O --> P{投递前复核订阅}
    P -->|仍有效| D[按目标发送与查收据]
    P -->|已撤销| X[终止并记录原因]
    S -. 可选 .-> M[生成摘要]
    M -. 仅补充说明 .-> P
```

把故障状态与待发送记录放进同一事务。否则进程在更新状态后退出，重试看到状态没有变化，会永远漏掉这条通知。发送发生在事务之外。收件方若支持业务键，重试沿用同一个键。没有去重或查询能力时，已发出但未收到回执的操作停在待核实状态。具体提交过程见[长任务写回](../../domains/services/durable-jobs/README.md)。

特定团队能查看的构建日志，可能包含其他团队不应接收的内容。先按接收范围选取允许的结构化字段，再生成摘要。模型可以解释失败集中在哪些章节，不能决定谁是订阅者。摘要超时时仍可发送项目、版本、错误类别和受控详情入口。

## 4 峰值估算与通知合并

假设十分钟重跑 12,000 次，每次上报 4 条状态，平均每秒 80 条。假设只有 2% 触发状态变化，每次变化平均对应 5 个投递目标。平均每秒产生 8 个投递意图。若前一分钟收到一半意图，发送器每秒只能处理 12 个，在首分钟内均匀到达、队列起初为空且发送器能持续满载的假设下，第一分钟结束时仍有 1,680 个排队。

```python
intents = 12000 * 4 * 2 // 100 * 5
backlog = intents // 2 - 60 * 12
assert intents == 4800 and backlog == 1680
assert backlog / 12 == 140  # 不再进入新请求时，清空所需的秒数
assert (600 - 60) * 12 >= backlog + intents // 2
```

140 秒是停止入队后的清空时间。若余下的 2,400 个意图在 540 秒内均匀进入，净消化速度约为每秒 7.56 个，清空已有积压约需 222 秒。按团队设定摘要窗口可以减少通知次数，但不能合并不同接收权限的内容。延迟目标若只有一分钟，就要额外增加并行发送能力，或者减少首批通知的扇出。

## 5 失败模式与人工监督

收到旧订阅产生的待办时，不能把它发给新订阅指定的频道。每一个意图需要绑定具体订阅版本。成员离组、订阅暂停和频道迁移都要在交付前重新检查。对已经送达的消息，撤销订阅只能影响后续交付，无法使接收者忘记原文。

```python
def route(intent, subscription, outstanding):
    if not subscription['active'] or intent['rev'] != subscription['rev']:
        return 'stop'
    if intent['key'] in outstanding:
        return 'reconcile'
    return 'eligible'


item = dict(rev=2, key=('books', 4, 'notify', 'west'))
assert route(item, dict(active=True, rev=3), set()) == 'stop'
assert route(item, dict(active=False, rev=2), set()) == 'stop'
assert route(item, dict(active=True, rev=2), {item['key']}) == 'reconcile'
```

判断与真正交付之间仍有时间间隔。严格撤销需要在交付服务端以当前订阅版本为条件接受发送，或只交付无敏感内容的提示，并在用户打开详情时重新校验。不要把读取权限快照描述成即时撤回保证。

## 6 演进与验收

第一版只在测试通道记录拟发送的意图，按完整历史和人工清单核对。第二版允许小范围订阅，提供暂停、恢复和待投递队列。收到大量重复提醒后，先分析是上游重复、同一故障多次上报还是发送回执缺失，再决定在哪一层去重。只有当人工需要反复阅读很多同类日志时，才引入模型摘要。

验收分别统计漏报率、每个应投目标多收的消息数、撤销后新增投递数、从故障发生到用户可见的时间。恢复通知只对已经观察到故障通知的目标发送。若故障与恢复都发生在摘要窗口内，可以改发一条包含持续时间的摘要，但须事先约定产品语义。

### 6.1 两个收件人，一次故障

假设甲已经收到失败提醒，乙的消息还在排队。这时构建恢复，系统按故障编号发一条全员恢复消息，乙就可能先看到恢复、再看到失败。按目标维护投递状态可以消除这种倒序。下面采用一种明确的订阅约定，恢复时尚未发送的故障合并成一条摘要，已经发出但收据未知的消息先核对。

```python
def after_recovery(delivery, active):
    if not active:
        return 'suppress'
    return {'delivered': 'resolve', 'queued': 'summary',
            'in_flight': 'reconcile'}[delivery]


state = {'甲': 'delivered', '乙': 'queued'}
assert [after_recovery(v, True) for v in state.values()] == ['resolve', 'summary']
assert after_recovery('in_flight', True) == 'reconcile'
assert after_recovery('delivered', False) == 'suppress'
```

`summary` 要在一次状态变更中取代原待办。若发送器抢先领取，合并失败后重新读取状态，进入核对流程。测试时应交换“构建恢复”和“发送器领取”两个事件的顺序，核对甲、乙实际收到的内容和先后次序。仅比较总通知数无法发现这个错误。

## 7 评分要点

| 维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 通知语义 | 每条输入都发送 | 按事件 ID 去重 | 区分故障周期与投递目标，并解释迟到事件的处理 |
| 故障恢复 | 靠重复触发补发 | 持久化待办 | 说明状态和待办如何原子提交，以及回执未知时如何核对 |
| 高峰容量 | 只报平均值 | 算出积压 | 算出排队时间，说明合并窗口与时限的冲突 |
| 订阅撤销 | 沿用旧订阅发送 | 派发前重查 | 说明检查与实际交付的时间差，以及能承诺的边界 |
