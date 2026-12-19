# Agent Loop 与 Harness 的边界

[执行框架选型：pi 与 DeepSeek Harness](../../../practice/harness/README.md)

> 预计 185 分钟 · [配套练习](questions.md)
> 前置：[Agent 架构与设计模式](../agent-architecture/README.md)（模型、工具与状态）
> 相关：[上下文压缩](../../context/context-compaction/README.md)（Event Log、Checkpoint、崩溃恢复）、[沙箱与权限](../../tools/sandbox-permissions/README.md)（审批策略）、[工具编排](../../tools/tool-orchestration/README.md)（并发、幂等、工具层的死循环）

## 1 执行循环与任务验收

[Agent Loop](../agent-architecture/README.md) 将工具结果写回上下文，驱动模型继续决策。Harness 管理这个循环的执行条件，包括哪些工具可用、还能消耗多少预算、失败后如何恢复，以及什么证据足以判定任务完成。

接入编程助手时，客户端可能先收到命令回执，再收到工具结果，最后收到模型回复。它们分别说明输入已经处理或排队、某次调用已经返回、模型给出了候选答案。只有核对交付物，才能判断用户要求是否满足。

例如，用户要求汇总三个测试套件的执行结果。统计程序只从成功记录出发，生成的 CSV 格式正确，却漏掉了没有通过用例的套件。以下时序展示了运行时如何把验收失败的原因交还模型，在预算允许时修正统计逻辑。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant H as 运行时
    participant M as 模型
    participant T as 统计工具
    participant V as 验收程序
    C->>H: 汇总全部测试套件的通过率
    H-->>C: 接收任务 R8
    H->>M: 提供统计口径与工具定义
    M-->>H: 按成功记录汇总
    H->>T: 核对权限后执行查询
    T-->>H: 候选表 v1
    H->>M: 返回候选表
    M-->>H: 提交 v1
    H->>V: 核对套件清单与执行记录
    V-->>H: 漏掉了没有成功记录的套件
    H->>M: 返回失败原因和缺失的套件标识
    M-->>H: 按完整套件清单关联执行记录
    H->>T: 重新计算
    T-->>H: 候选表 v2
    H->>V: 重新核对
    V-->>H: v2 通过
    H-->>C: R8 已完成，附 v2
```

这里的验收目标是报告准确。全部用例失败的套件应显示 0%，没有执行任何用例的套件应标为“未运行”。两者的通过数都是零，只有保留执行总数才能区分。若任务还要求修复所有失败用例，报告通过验收也只能说明统计工作已经完成。

后续状态机和预算计算使用以下记号。

| 符号 | 含义 |
|---|---|
| S | 本例中返回响应的模型调用次数，超时重试另计 |
| P | 第一次调用时的上下文长度（system prompt、工具定义、用户消息），单位 token |
| g | 每一步追加进上下文的 token 数（模型输出加工具结果），先按常数算 |
| B | 预算上限（token 或美元） |
| c_max | 单次调用费用上限，含可能的缓存写入费、最高输出费用及其他计费项 |
| k | 共用同一个预算、能同时在途的调用数（并行子 Agent 或一批付费工具调用） |

## 2 最小 Loop 与它缺的东西

[最小 ReAct 循环](../agent-architecture/README.md#3-实现最小-react-循环)展示了模型如何根据工具结果继续决策。循环交还控制权时，运行时还需要判定任务是否已经达到验收条件。

| 约束 | 缺少约束的后果 | 负责模块 |
|---|---|---|
| 步数、token、金额、时间上限 | 模型一直调工具，成本和延迟没有上限 | Harness：预算与终止 |
| 工具异常处理 | 超时可能中断整个任务，也可能被错误地解释成查询结果为空 | Loop：错误写回 |
| 权限检查 | 模型写什么就执行什么，包括删文件、发消息 | Harness：权限，见 [沙箱与权限](../../tools/sandbox-permissions/README.md) |
| 上下文增长控制 | 历史工具输出挤占后续证据的空间 | Harness：压缩，见 [上下文压缩与断点续跑](../../context/context-compaction/README.md) |
| 持久化 | 进程退出后无法恢复到最近已确认的步骤 | Harness：Event Log 与 Checkpoint |
| 取消与暂停 | 取消不能及时生效，等待审批期间仍占用资源 | Harness：人在回路 |
| 结果校验 | 未通过检查的产物被当作最终结果 | Harness：完成判定 |

同一 SDK 可以同时实现循环和部分控制机制。以工具超时为例，循环需要把超时信息关联到原调用，重试策略还需判断这次操作是否可重放、剩余预算是否足够。

一轮包含多个调用时，若在处理第一项异常时直接退出，后续调用就缺少对应结果。Anthropic 的文档要求，每个 `tool_use` 块都要在下一条 user 消息里有一个对应的 `tool_result` 块，工具失败了也要有；结果必须紧跟在调用之后。缺了结果，下一次请求会报错，错误信息类似 “tool_use ids were found without tool_result blocks immediately after”。所以“每个调用都有结果”是 Loop 必须维持的不变量，第 3.3 节的状态机把它写成了规则。

## 3 Task、Turn、Step 与状态机

### 3.1 三个粒度

从一次用户请求到完成任务，模型可能被调用多次，一次模型响应也可能包含多个工具调用。这里分别统计业务目标、交互轮次和循环步骤。

| 粒度 | 定义 | 编程助手里的例子 | 典型控制 |
|---|---|---|---|
| Task | 为一个用户目标做的一组工作，有完成标准 | “修好登录模块的失败测试” | 总预算、总时长、完成判定、Checkpoint |
| Turn | 用户发一条消息，到系统给出回复 | 用户追问“顺便把注释补上” | 单轮时延、单轮 token 上限 |
| Step | Loop 里的一次“调模型 → 执行动作 → 写回” | 一次跑测试，或一次读文件 | 单步超时、重试次数、权限检查 |

会话（Session）保存交互历史，任务记录保存目标和验收状态。任务可以跨会话继续，同一会话也可能包含多个互不相关的任务。若要在重连后继续审批，应按任务标识找回待批准操作，不能把当前打开的会话当成任务本身。

接入 SDK 时，先把它的计数单位映射到应用层：

| SDK | 叫法 | 含义 | 对应本章 |
|---|---|---|---|
| OpenAI Agents SDK | `max_turns` 里的 turn | 一次 LLM 调用（文档原文 “agent-loop turns (LLM calls)”）。一次 `Runner.run` 是聊天里的一个逻辑 turn | Step；`Runner.run` 对应 Turn |
| Claude Agent SDK | turn | 模型输出一次，SDK 执行其中的工具调用，结果送回模型。最后那次只有文字的回复也算一个 turn | Step |
| LangGraph | super-step | 图执行的一个离散步；并行的节点共用一个 super-step，串行的节点各占一个 | 一个图节点可调用模型多次，也可以完全不调用模型 |

例如，两次模型回复分别要求调用工具，第三次才给出答案。按模型调用计数时，限制为两步会截断最终回复。把两次独立的读取放进同一次模型响应，可能只需两步。参见[编程助手怎样统计轮次](../../../practice/coding-agents/README.md)。

失败后的处理也取决于统计粒度：

- Step 失败时，可恢复的只读调用可以在预算内重试。写入结果不明时先对账。
- Turn 超时后返回已有结果和实际状态，只有后台任务仍在运行时才承诺继续处理。
- Task 超预算：停下来，请用户决定是否追加，或者交付已有结论。

预算至少要在 Task 和 Step 两层同时设。限制一次调用的时长可以避免单步无限等待；限制任务总费用才能约束跨轮次、跨子任务的累计开销。

### 3.2 Step 状态机

把 Step 内部画成状态机，是为了让每条失败路径都有确定的去处。

```mermaid
stateDiagram-v2
    [*] --> 装配上下文
    装配上下文 --> 调用模型: 所有终止条件都未触发
    装配上下文 --> 终止: 任一终止条件触发
    调用模型 --> 解析输出: 成功，步数加 1
    调用模型 --> 调用模型: 超时或限流，重试未超上限
    调用模型 --> 终止: 重试用完
    解析输出 --> 权限检查: 工具调用
    解析输出 --> 校验: 最终答案
    解析输出 --> 装配上下文: 无法解析，提示写回
    权限检查 --> 执行工具: 全部放行
    权限检查 --> 等待审批: 有调用需要人确认
    权限检查 --> 装配上下文: 拒绝，原因写回
    等待审批 --> 执行工具: 同意
    等待审批 --> 装配上下文: 拒绝，原因写回
    执行工具 --> 装配上下文: 成功或失败都写回
    校验 --> 完成: 通过
    校验 --> 装配上下文: 不通过，缺什么写回
    完成 --> [*]
    终止 --> [*]: 返回部分结果、进度、原因
```

三条原则：错误要写回上下文，模型才能换路；每个重试都有上限；终止不能返回空。“等待审批”是一个可能持续几小时的状态，必须能存盘，见第 8 节。

### 3.3 状态、转移和守卫

图只说了“能从哪到哪”。实现时还要写清每条转移的守卫（什么条件下走）和副作用（走的时候写什么）。

| 从 | 到 | 守卫 | 写什么 |
|---|---|---|---|
| 装配上下文 | 调用模型 | 取消、步数、token、金额、墙钟、累计被拒、校验失败次数、循环检测都未触发 | 日志：本步开始 |
| 装配上下文 | 终止 | 上面任一条件触发 | 结束原因、已完成部分 |
| 调用模型 | 解析输出 | 响应返回 | 步数 +1，token 和金额累加 |
| 调用模型 | 调用模型 | 超时或限流，且已重试次数 < 上限 | 重试计数 +1 |
| 调用模型 | 终止 | 重试用完 | 结束原因 `model_error` |
| 解析输出 | 权限检查 / 校验 / 装配上下文 | 有工具调用 / 只有文字 / 都不是 | 无法解析时写回提示 |
| 权限检查 | 装配上下文 / 等待审批 / 执行工具 | 有拒绝或未知决策 / 其余情况下有待审批项 / 全部放行 | 整批拒绝时，对每个调用分别写回原因，累计一次拒绝 |
| 等待审批 | 执行工具 / 装配上下文 | 同意 / 拒绝或超时 | 审批结果进日志 |
| 执行工具 | 装配上下文 | 所有调用都有了结果 | 每个调用一条结果，异常也写成结果 |
| 校验 | 完成 / 装配上下文 | 完成标准满足 / 不满足 | 不满足时写回缺什么，校验失败计数 +1 |

两个不变量贯穿全表：

1. **每个工具调用都有结果**。放行、拒绝、超时、异常、取消，都要写一条结果回去。第 2 节说过，缺了结果下一次请求会报错。
2. **本例在装配上下文时检查是否还能启动下一步**。已经开始的调用可能超时或中断。程序恢复时要核对在途操作，不能从缺少结果推断它未执行。若要求严格截止时间，每次派发也要检查剩余时长，参见[时间预算](../../services/durable-jobs/README.md#2-时间预算从哪里消耗)。

### 3.4 步数上限在什么条件下保证终止

仅给出步数上限还不能保证任务结束。以下证明假设每个状态都能在有限时间内退出，审批有截止时间，工具批次有限，且所有重试都有次数上限。

看上表：回到“装配上下文”的每一条路径，都经过一次成功的“调用模型”，步数 +1。唯一不加步数的环是“调用模型 → 调用模型”，它受重试上限 r 约束，而且每次成功调用会把重试计数清零。所以二元组

```text
V = (max_steps − steps,  r − retries)
```

按字典序每次转移都不增，且每绕一圈严格减小。V 有下界，状态机不可能无限运行。

再数一次最长的一圈：装配 → 调用（1）→ 重试 r 次（r）→ 解析（1）→ 权限（1）→ 审批（1）→ 执行（1）→ 回到装配（1），共 r + 6 次转移。所以

```text
总转移数 ≤ max_steps · (r + 6) + 1
```

最后的 +1 是步数用完后“装配 → 终止”那一次。第 3.6 节的代码 assert 了这个上界。

这个推导也说明了哪些改动会破坏终止性：让“校验不通过”或“无法解析”绕过步数计数直接重新调用模型；在“执行工具”里自动重试而不设上限；把“等待审批”做成没有超时的阻塞。

### 3.5 Task 和 Turn 的状态

Step 状态机是 Loop 的内部。Task 在外层还有自己的状态，调用方和界面看到的是这一层：

| Task 状态 | 含义 | 进入条件 | 离开条件 |
|---|---|---|---|
| running | Loop 在跑 | 创建，或从 paused 恢复 | 进入下面任一状态 |
| paused | 等人审批或补充输入，进程已释放 | Step 进入“等待审批” | 审批结果到达；审批超时按拒绝处理 |
| succeeded | 校验通过 | Step 到“完成” | 用户追问时新开 Turn，Task 回到 running |
| stopped | 终止条件触发，带原因 | Step 到“终止” | 调用方追加预算或改条件后恢复 |
| failed | 无法继续，例如外部状态查不清 | 恢复时对账失败 | 转人工 |

stopped 和 failed 要分开。stopped 是 Harness 按规则主动停下，带着进度，追加预算就能接着跑；failed 是系统自己不知道该怎么办。把超预算当成 failed 上报，调用方就会去重试整个 Task，而不是从断点继续。

Turn 的状态最简单：收到消息，处理中，已回复。它的作用是给用户的消息和 Task 之间建立对应：一个 Turn 可能推动一个 Task，也可能新开一个 Task（第 8.6 节）。

### 3.6 实现：带状态机的最小 Loop

下面的代码把第 3.3 节的转移表写成一个 Loop，用假的“模型”函数驱动。假模型可以按脚本返回回复，也可以永远不收尾。代码做三件事：

1. 每次状态转移都记下来，结束时 assert 每一条都在允许的转移表里，并且第 3.4 节的转移数上界成立；
2. 用“响应序号、批内序号”区分本轮各次调用，逐项检查回执。真实协议应使用原始调用 ID；
3. 用假模型逐个触发 11 种结束方式：正常完成、步数、token、金额、墙钟、循环检测、策略拒绝、审批拒绝、校验不通过、模型重试用完、用户取消。最后一例确认超时重试、工具异常、无法解析的输出都不会终止任务。

```python
import hashlib
import json

# Step 内部的状态和允许的转移（对应第 3.3 节的转移表）
ASSEMBLE, CALL, PARSE, PERMIT, AWAIT, EXEC, VALIDATE = (
    "assemble", "call_model", "parse", "permission", "await_approval", "exec_tools", "validate")
DONE, STOPPED = "done", "stopped"
ALLOWED = {
    (ASSEMBLE, CALL), (ASSEMBLE, STOPPED),
    (CALL, PARSE), (CALL, CALL), (CALL, STOPPED),
    (PARSE, PERMIT), (PARSE, VALIDATE), (PARSE, ASSEMBLE),
    (PERMIT, EXEC), (PERMIT, AWAIT), (PERMIT, ASSEMBLE),
    (AWAIT, EXEC), (AWAIT, ASSEMBLE),
    (EXEC, ASSEMBLE),
    (VALIDATE, DONE), (VALIDATE, ASSEMBLE),
}
LIMITS = dict(max_steps=20, max_tokens=10**6, max_cost=100.0, max_seconds=3600,
              max_model_retries=2, max_denials=3, max_invalid_finals=2, max_same_result=3)


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def run(model, tools, *, policy=lambda c: "allow", approver=lambda c: True,
        validator=lambda text, msgs: True, clock=None, cancelled=lambda: False, **over):
    lim = {**LIMITS, **over}
    clock = clock or (lambda: 0.0)
    t0 = clock()
    msgs, trans = [], []
    c = dict(steps=0, tokens=0, cost=0.0, retries=0, denials=0, invalid=0)
    seen = {}                                    # (调用, 结果) 的哈希 → 出现次数
    state, reply, reason = ASSEMBLE, None, None

    def go(nxt):
        nonlocal state
        trans.append((state, nxt))
        state = nxt

    while state not in (DONE, STOPPED):
        if state == ASSEMBLE:                    # 所有终止条件都在调模型前检查，信息源都在服务端
            reason = ("cancelled" if cancelled() else
                      "max_steps" if c["steps"] >= lim["max_steps"] else
                      "max_tokens" if c["tokens"] >= lim["max_tokens"] else
                      "max_cost" if c["cost"] >= lim["max_cost"] else
                      "wall_time" if clock() - t0 >= lim["max_seconds"] else
                      "too_many_denials" if c["denials"] >= lim["max_denials"] else
                      "invalid_final" if c["invalid"] >= lim["max_invalid_finals"] else
                      "loop_detected" if seen and max(seen.values()) >= lim["max_same_result"] else None)
            go(STOPPED if reason else CALL)
        elif state == CALL:
            try:
                reply = model(msgs)
                c["retries"] = 0
                c["steps"] += 1
                c["tokens"] += reply.get("tokens", 0)
                c["cost"] += reply.get("cost", 0.0)
                go(PARSE)
            except TimeoutError:
                c["retries"] += 1
                if c["retries"] > lim["max_model_retries"]:
                    reason = "model_error"
                    go(STOPPED)
                else:
                    go(CALL)                     # 有上限的重试
        elif state == PARSE:
            calls = [{**item, "id": (c["steps"], i)}
                     for i, item in enumerate(reply.get("tool_calls", []))]
            msgs.append({**reply, "role": "assistant", "tool_calls": calls})
            if calls:
                go(PERMIT)
            elif "text" in reply:
                go(VALIDATE)
            else:
                msgs.append({"role": "system", "content": "输出无法解析，请重新给出"})
                go(ASSEMBLE)
        elif state == PERMIT:
            verdicts = [policy(call) for call in calls]
            if any(v not in ("allow", "ask") for v in verdicts):
                c["denials"] += 1
                for call in calls:   # 简化：一个被拒，整批不执行；每个调用都写回结果
                    msgs.append({"role": "tool", "id": call["id"], "content": "拒绝：本批未获授权"})
                go(ASSEMBLE)
            else:
                go(AWAIT if "ask" in verdicts else EXEC)
        elif state == AWAIT:
            if all(approver(call) is True for call, v in zip(calls, verdicts) if v == "ask"):
                go(EXEC)
            else:
                c["denials"] += 1
                for call in calls:
                    msgs.append({"role": "tool", "id": call["id"], "content": "审批人拒绝了这次调用"})
                go(ASSEMBLE)
        elif state == EXEC:
            for call in calls:     # 每个调用都要有结果，失败也写回
                try:
                    out = tools[call["name"]](**call["args"])
                except Exception as e:
                    out = f"error: {type(e).__name__}: {e}"
                key = h([call["name"], call["args"], out])
                seen[key] = seen.get(key, 0) + 1
                msgs.append({"role": "tool", "id": call["id"], "content": out})
            go(ASSEMBLE)
        elif state == VALIDATE:
            if validator(reply["text"], msgs):
                go(DONE)
            else:
                c["invalid"] += 1
                msgs.append({"role": "system", "content": "完成标准未满足，继续"})
                go(ASSEMBLE)

    assert all(t in ALLOWED for t in trans), set(trans) - ALLOWED
    issued = [x["id"] for m in msgs if m["role"] == "assistant" for x in m["tool_calls"]]
    returned = [m["id"] for m in msgs if m["role"] == "tool"]
    assert sorted(issued) == sorted(returned)  # 允许结果乱序，不能重复或漏回
    progress = [m["content"] for m in msgs if m["role"] == "tool"]
    return dict(reason=reason or "success", **c, progress=progress, transitions=len(trans),
                answer=reply.get("text") if state == DONE else None)


# ---------- 用假模型逐个触发终止条件 ----------
import itertools


def script(*replies):                    # 按顺序返回给定的回复；异常对象表示这次调用超时
    it = iter(replies)

    def model(msgs):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return model


def forever(make):                       # 永不收尾的模型：第 i 次调用返回 make(i)
    n = itertools.count()
    return lambda msgs: make(next(n))


tools = {"read": lambda path: f"content of {path}", "fail": lambda: 1 / 0}
call = lambda name, **a: {"tool_calls": [{"name": name, "args": a}], "tokens": 1000, "cost": 0.01}
final = lambda t: {"text": t, "tokens": 500, "cost": 0.01}
fresh = lambda i: call("read", path=f"f{i}.py")          # 每次读不同文件，不会被当成循环

r = run(script(call("read", path="a.py"), final("ok")), tools)
assert r["reason"] == "success" and r["steps"] == 2 and r["answer"] == "ok"

# 两个调用只有第二个需要审批。策略缺少返回值时，两项都不执行。
batch = {"tool_calls": [fresh(i)["tool_calls"][0] for i in (1, 2)]}
r = run(script(batch, final("ok")), tools,
        policy=lambda item: "ask" if item["id"][1] else "allow",
        approver=lambda item: item["args"]["path"] == "f2.py")
assert r["progress"] == ["content of f1.py", "content of f2.py"]
r = run(script(batch), tools, policy=lambda item: None, max_denials=1)
assert r["reason"] == "too_many_denials" and r["progress"] == ["拒绝：本批未获授权"] * 2

r = run(forever(fresh), tools)
assert r["reason"] == "max_steps" and r["steps"] == 20 and len(r["progress"]) == 20  # 进度不为空
assert r["transitions"] <= LIMITS["max_steps"] * (LIMITS["max_model_retries"] + 6) + 1   # 第 3.4 节的上界

r = run(forever(lambda i: {**fresh(i), "tokens": 400_000}), tools)
assert r["reason"] == "max_tokens" and r["steps"] == 3 and r["tokens"] == 1_200_000  # 超了 20 万

r = run(forever(lambda i: {**fresh(i), "cost": 30.0}), tools)
assert r["reason"] == "max_cost" and r["cost"] == 120.0                              # 调用后记账，超 20 美元

ticks = itertools.count(0, 700)                          # 假时钟：每读一次前进 700 秒
r = run(forever(fresh), tools, clock=lambda: next(ticks))
assert r["reason"] == "wall_time" and r["steps"] == 5

r = run(forever(lambda i: call("read", path="same.py")), tools)
assert r["reason"] == "loop_detected" and r["steps"] == 3

r = run(forever(fresh), tools, policy=lambda c: "deny")
assert r["reason"] == "too_many_denials" and r["steps"] == 3

r = run(forever(fresh), tools, policy=lambda c: "ask", approver=lambda c: False)
assert r["reason"] == "too_many_denials" and r["progress"][0] == "审批人拒绝了这次调用"

r = run(forever(lambda i: final("全部完成！")), tools, validator=lambda text, msgs: False)
assert r["reason"] == "invalid_final" and r["answer"] is None                        # 模型说完成，校验不认

r = run(script(TimeoutError(), TimeoutError(), TimeoutError()), tools)
assert r["reason"] == "model_error" and r["steps"] == 0                              # 重试 2 次后放弃

r = run(forever(fresh), tools, cancelled=lambda: True)
assert r["reason"] == "cancelled" and r["steps"] == 0

# 一次超时重试、一次工具异常、一次无法解析的输出，都不终止任务，错误写回后继续
r = run(script(TimeoutError(), call("fail"), {"tokens": 5}, final("修好了")), tools)
assert r["reason"] == "success" and r["progress"][0].startswith("error: ZeroDivisionError")
```

这个状态机把工具批次作为授权单位：任一项未获许可，整批都不执行，但仍按调用标识逐条返回结果。只比较数量会漏掉一种错误：同一个调用收到两次回执，另一个没有回执，两边总数仍然相等。这里的批内编号只在单次运行有效，跨进程恢复还要保留调用方给出的操作标识。

计费示例在调用返回后才累加用量。每步 40 万 token 时，100 万的上限在第 3 步后才触发，累计已达 120 万；金额预算同样可能超支。未返回用量的超时请求在这个模拟中视为零成本，真实结算要另查提供方账单。

## 4 Harness 的职责清单

| 职责 | 做什么 | 放在状态机的哪个位置 |
|---|---|---|
| 预算 | 计步数、token、金额、墙钟时间，按 Task 和 Step 两层 | “装配上下文”里检查，“调用模型”返回后累加 |
| 终止 | 多个独立条件，任一触发就停 | “装配上下文”的守卫 |
| 权限 | 按工具加参数判定放行、拒绝或交给人 | “权限检查” |
| 上下文 | 装配、裁剪、压缩 | “装配上下文” |
| 日志 | 记下每一步的输入、输出、工具调用和结果 | 每次状态转移时追加 |
| 恢复 | 从 Checkpoint 加后续日志重建状态 | 启动时，以及从 paused 回到 running 时 |
| 校验 | 检查完成标准、格式、引用 | “校验” |

![Harness 的职责挂在 Loop 的哪一步：中间一行是 Step 状态机，装配上下文、调用模型、解析输出、权限检查、执行工具；上下文装配和终止守卫挂在装配上下文，预算在装配前检查、调用返回后累加，权限按工具加参数定级，人在回路在等审批时暂停；解析出最终答案后进入校验，不通过就把缺什么写回上下文，工具结果成功或失败也都写回；日志在每次状态转移时追加，恢复靠 Checkpoint 加后续日志；底部是第 9 节的例子，100 万 token 预算在第 28 到 29 步之间触发，调用后记账最多花到接近 1.60 美元](assets/harness-layers.svg)

日志按 Step 记，并带上 Task ID 和 Turn ID。只记到 Turn 粒度，出问题时只知道“哪一轮错了”，不知道是哪一步的工具结果导致的。Trace 的字段设计和回放见 [Trace 与回放](../../services/tracing-replay/README.md)。

设计质量检查时，可以进一步区分动作前的引导和动作后的反馈。以下根据 Birgitta Böckeler 的[分类](https://martinfowler.com/articles/harness-engineering.html)整理，例子来自编程助手：

| 检查时机 | 可执行规则 | 语义判断 |
|---|---|---|
| 修改前 | 读取项目的语言版本、构建入口与可用命令 | 根据任务选择适用的项目约定和技能 |
| 修改后 | 检查最后一次修改后是否执行了指定测试，核对退出状态 | 由独立审查者判断改动是否满足需求、是否遗漏边界条件 |

例如，项目指令可以说明测试命令，执行记录才能证明命令实际运行过。受测版本、匹配用例数和结果可由程序核对；需求是否覆盖完整，则要回到用户约束与修改内容。引导、验收和权限检查解决不同的问题，不能用一条提示同时替代三者。

## 5 终止条件

运行时需要分别记录**执行结束原因**和**交付结果**。用户取消后，运行时应停止派发新动作。已经提交的写入可能仍在处理，取消这次运行无法证明远端已撤销写入。恢复时先核实已有操作，再决定是否继续。

![验收通过可以交付，预算耗尽要说明未完成项，取消后仍需核实已发出的写入。](assets/run-outcomes.svg)

例如，验收条件要求在指定提交上通过一组回归测试。测试进程退出码为零，只能说明命令正常退出。筛选表达式可能没有匹配任何用例，或者测试的代码已经过期。验收程序应核对提交、用例清单和每条用例的终态。若目标只是统计测试结果，失败用例也应计入报告，见[测试结果汇总的反例](#12-一次失败的验收)。

| 条件 | 信息源 | 防什么 | 第 3.6 节的结束原因 |
|---|---|---|---|
| 模型给出最终答案且校验通过 | 模型 + 校验器 | 正常结束 | `success` |
| 步数上限 | 服务端计数 | 无限循环 | `max_steps` |
| token 或金额预算 | 服务端计量 | 成本失控 | `max_tokens`、`max_cost` |
| 墙钟时间 | 服务端计时 | 用户等不起 | `wall_time` |
| 循环检测 | 规则：相同调用加相同结果重复、来回打转、连续多步没有新信息 | 来回打转 | `loop_detected` |
| 累计被拒 | 权限层计数 | 模型反复尝试被禁止的动作 | `too_many_denials` |
| 校验累计不通过 | 校验器计数 | 模型反复宣布完成 | `invalid_final` |
| 模型调用重试用完 | 网关 | 下游故障 | `model_error` |
| 用户取消 | 用户 | 用户不要了 | `cancelled` |

步数和费用由执行器计量，超时由时钟判断，取消来自用户，任务验收读取交付物或外部状态。若这些信号都由模型自行报告，一次错误判断就可能使多个检查同时失效。

上限首先受可用费用、服务超时和用户等待时间约束。在这些约束内，用评测集比较不同上限下的成功率和额外成本。只统计已完成任务会遗漏被现有上限截断的慢任务，需要单独检查这些任务继续执行能否获益。切换模型或工具后，应重新测量调用分布。若要跨框架比较上限，先按[计数单位](#31-三个粒度)还原实际模型调用和工具执行，再看[终止信号](#111-三个框架的循环结构)。

终止记录至少应包含任务标识、结束原因、已验证的产物版本、尚未完成的步骤和结果未知的外部写入。只给调用方一条错误消息，无法判断是可以重试、需要对账，还是已有可交付的部分结果。

还要区分协议结束、调用成功和交付通过。以 [Claude Agent SDK](../../../practice/coding-agents/claude-code.md) 为例，`subtype` 为 `success` 时仍要检查 `is_error`。若流先返回错误结果再抛异常，两者可能对应同一次尝试。应按尝试标识合并记录，再判断能否重试。

Anthropic 的[长任务实践](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)用功能清单记录各项验收状态。若测试只覆盖单个接口，不能据此勾选整个端到端流程。对无法完全自动判定的质量要求，可以让独立评估者对照原始需求检查候选结果，保留判断依据。

**提前收工**：有的模型接近上下文上限时会提前收尾（context anxiety），应对办法见 [上下文压缩](../../context/context-compaction/README.md)。

## 6 预算：怎么计、什么时候查、会超多少

### 6.1 token 是按步累积的

Loop 每一步都把整个上下文重新发给模型。第 i 步（从 0 数）发出的上下文是 P + i·g，S 步累计的输入 token 是一个等差数列求和：

```text
T_in(S) = Σ_{i=0}^{S-1} (P + i·g) = S·P + g·S·(S−1)/2
```

二次项 g·S²/2 很快占主导。由此推出三件事：

1. **步数和 token 不是一回事**。步数翻倍，累计输入接近 4 倍。只设步数上限，管不住 token。
2. **反过来能解出 token 预算允许的最大步数**。解 T_in(S) ≤ B 即可。
3. **压缩的收益也在这里**。把 g 压小，或者每隔几步把上下文缩回接近 P，二次项就变成分段的小二次项。压缩策略见 [上下文压缩与断点续跑](../../context/context-compaction/README.md)。前缀缓存降的是单价，不降 token 数，见 [Agent 推理服务](../../inference/agent-serving/README.md)。

预留金额前，要确定单次费用上限 c_max。若已知输入长度上限、最大输出、最高适用费率和额外收费项，可按缓存未命中估算输入费用，再加上输出和其他费用上限。若服务端会自动追加无法估量的内容，或工具还能派生未计费的子请求，这个估算无法保证总额不超支。

代入一组数（单价是虚构的，只为演示算法）：

```python
P, g, S = 8_000, 2_000, 30            # 初始上下文、每步新增（模型输出 + 工具结果）、步数


def total_input(P, g, S):
    """第 i 步（从 0 起）发给模型的上下文是 P + i·g，累计输入是等差数列求和。"""
    return S * P + g * S * (S - 1) // 2


assert total_input(P, g, S) == sum(P + i * g for i in range(S)) == 1_110_000
assert P + (S - 1) * g == 66_000      # 最后一步的上下文
# 步数翻倍，累计输入接近 4 倍：二次项 g·S²/2 占主导
ratio = total_input(P, g, 2 * S) / total_input(P, g, S)
assert 3.5 < ratio < 4 and round(ratio, 2) == 3.62

# 反过来：给定 token 预算 T_max，最多能跑几步（解 S·P + g·S(S-1)/2 ≤ T_max）
T_max = 1_000_000
S_ok = max(s for s in range(1, 200) if total_input(P, g, s) <= T_max)
assert S_ok == 28                     # 设 30 步上限时，token 预算先触发

# 单次调用最坏花费 c_max（单价是虚构的，只为演示算法）
price_in, price_out = 3 / 1e6, 15 / 1e6
c_max = 20_000 * price_in + 4_000 * price_out   # 输入 20K token 全部未命中缓存，输出按 max_tokens=4K 算
assert abs(c_max - 0.12) < 1e-12

# 数值例子：token 预算 100 万，调用后检查 vs 调用前预估
assert total_input(P, g, 28) == 980_000           # 前 28 步累计
ctx_29 = P + 28 * g                               # 第 29 步要发的上下文
assert ctx_29 == 64_000
# 调用后检查：980K < 1M，第 29 步照常发出，结束时累计 1,044,000，超出 4.4%
assert total_input(P, g, 29) == 1_044_000
# 调用前预估：980K + 64K > 1M，第 29 步不发
assert total_input(P, g, 28) + ctx_29 > T_max
```

结果：P = 8K、g = 2K 时，30 步累计输入 111 万 token，最后一步的上下文是 6.6 万；步数翻到 60，累计输入变成 3.62 倍。若每步都在调用前预留输入额度，100 万 token 预算最多支持 28 步，若在调用前核算，先触发的是 token 预算。

### 6.2 调用前检查，还是调用后记账

先考虑串行调用。以下比较假设单次费用有可靠上界，未计入并发调用。

| 做法 | 规则 | 超不超 | 代价 |
|---|---|---|---|
| 调用后记账 | 调用前看“已花 < B”，返回后累加 | 会超，最多超在途调用的花费 | 实现简单，用的是真实计量 |
| 调用前预估 | 调用前看“已花 + 本次最坏花费 ≤ B” | 不超 | 要算 c_max；最后总有一截预算花不出去 |

用上面的数字走一遍：28 步后累计 98 万 token，第 29 步要发 6.4 万。

- 调用后记账：98 万 < 100 万，第 29 步照常发出。结束时累计 104.4 万，超出 4.4%。
- 调用前预估：98 万 + 6.4 万 > 100 万，第 29 步不发。结束时 98 万，有 2 万 token 没用上。

**Claude Agent SDK 用的是第一种**。它的文档写明：花费在每次模型响应到达后才和 `max_budget_usd` 比较，因为每次响应的花费来自 API 随响应返回的 token 用量；触达上限的那次响应仍会完成，并计入 `total_cost_usd`。所以实际花费可能超出上限，最多超出那一次响应的花费，再加上那一刻仍在运行的子 Agent 在停下之前的花费。文档的建议是设上限时留出余量。

同一份文档还写了几条相关行为：预算覆盖子 Agent，它们的花费计入总数；花费达到上限后再派生子 Agent 会失败，报 `Budget limit reached`，仍在后台运行的子 Agent 会被停掉；这些执行行为要求 Claude Code v2.1.217 或更高。流式输入模式下，一个 turn 因 `max_turns` 结束时还在排队的消息会开一个新 turn，`max_turns` 计数从头开始；预算则在同一个会话的多条消息之间累加，花费达到 `maxBudgetUsd` 后，后续消息都以 `error_max_budget_usd` 结束。

### 6.3 并发下最多超多少

串行执行时，最多只有一笔未结算费用。下面将 k 定义为同时已放行、尚未结算的调用数上限，包含响应丢失但可能计费的调用。已结算费用须在下次放行时可见。若记账存在延迟，仅知道工作线程数无法推出 k。

**推导上界**。设 t* 是最后一次发出调用的时刻。调用后记账的规则保证 t* 时已花 spent(t*) < B。t* 之后不再发新调用，所以最终花费只来自 t* 时已经在途的调用，最多 k 个，每个最多 c_max：

```text
spent_final ≤ spent(t*) + k·c_max < B + k·c_max
超支 < k·c_max
```

这个界是紧的。构造：k 个调用同时发出、同时返回，每个都花满 c_max，并且让 B 刚好比某一轮结束时的已花多一点点。那一轮结束时已花仍小于 B，下一轮 k 个调用全部放行，超支就是 k·c_max − ε。

假设预算 1 美元，每笔最多 0.12 美元，主任务不另行计费。若最多有四笔费用未结算，最终花费严格小于 1.48 美元。若按整美分结算，最后放行时最多已花 0.99 美元，加上四笔 0.12 美元，实际可达到 1.47 美元。只允许一笔未结算时，花费严格小于 1.12 美元。

**两种不超的做法**：

1. **预留**。发调用前按 c_max 预留，条件是“已花 + 已预留 + c_max ≤ B”；返回后按实际花费结算，退回差额。已花加预留始终不超过 B。代价：结束时最多剩下不到一个 c_max 没用上，和 k 无关，前提是任务持续有新请求，直到在途费用全部结算后仍没有足够余额预留下一次调用。
2. **降阈值**。仍然调用后记账，但把内部阈值设成 B − k·c_max。代价：要让出 k·c_max 的预算，并发越高让得越多。

共享预算时，检查余额和预留必须原子执行。也可以预先分配互不重叠的子预算，各执行器只在自己的额度内派发。后一种方式能避免集中争用，但一个分支可能用尽配额，而其他分支仍有闲置余额。

下面的离散事件模拟验证这三条：调用后记账的超支严格小于 k·c_max；预留模式过程中“已花 + 预留”从不超过 B，且最终花费大于 B − c_max；降阈值后最终花费小于 B。

```python
import heapq
import random


def simulate(budget, k, c_max, mode, seed, n_tasks=200):
    """k 个并发 worker（子 Agent 或并行分支）共用一个预算计数器，离散事件模拟。

    mode="post"：调用前只看“已花 < 上限”，花费在响应返回后才记账（Claude Agent SDK 文档描述的做法）。
    mode="reserve"：调用前按最坏花费 c_max 预留，返回后按实际花费结算、退回差额。
    返回 (最终花费, 过程中“已花 + 预留”的最大值)。
    """
    rng = random.Random(seed)
    spent, reserved, peak = 0.0, 0.0, 0.0
    events = []                                   # (完成时间, worker, 实际花费)
    now, started = 0.0, 0

    def try_start(w):
        nonlocal reserved, started, peak
        if started >= n_tasks:
            return
        if mode == "post" and spent >= budget:
            return
        if mode == "reserve" and spent + reserved + c_max > budget:
            return
        cost = rng.uniform(0.2, 1.0) * c_max      # 实际花费在返回前不知道
        if mode == "reserve":
            reserved += c_max
        started += 1
        peak = max(peak, spent + reserved)
        heapq.heappush(events, (now + rng.uniform(1, 10), w, cost))

    for w in range(k):
        try_start(w)
    while events:
        now, w, cost = heapq.heappop(events)
        spent += cost                             # 响应返回，这时才知道花了多少
        if mode == "reserve":
            reserved -= c_max
        peak = max(peak, spent + reserved)
        try_start(w)
    return spent, peak


B, C = 1.00, 0.12                                 # 预算 1 美元；单次调用最坏 0.12 美元（第 6.1 节算出）
for k in (1, 2, 4, 8):
    over = [simulate(B, k, C, "post", s)[0] - B for s in range(300)]
    # 推导的上界：最多 k 个调用在“已花 < B”时同时发出，每个最多花 c_max
    assert max(over) < k * C, (k, max(over))
    res = [simulate(B, k, C, "reserve", s) for s in range(300)]
    assert all(peak <= B + 1e-9 for _, peak in res)            # 预留模式从不超
    assert all(spent > B - C for spent, _ in res)              # 代价：最后剩下不到一个 c_max 没花，和 k 无关
    print(f"k={k}  post 模式最大超支 {max(over):.3f}（上界 {k*C:.3f}）"
          f"  reserve 模式最少花到 {min(s for s, _ in res):.3f}")

# 上界是紧的：构造一个最坏情况。k 个调用同时发出、同时返回、每次都花满 c_max。
# 两轮之后已花 2·k·C = B - ε，仍小于 B，于是第三轮 k 个调用全部放行。
k, eps = 4, 1e-6
B_tight, spent, rounds = 2 * k * C + eps, 0.0, 0
while spent < B_tight:
    spent += k * C
    rounds += 1
assert rounds == 3 and abs((spent - B_tight) - (k * C - eps)) < 1e-9

# 以整数美分计费，已结算 8×12 + 3 = 99 美分，可以同时放行最后一批。
for pending in (4, 5):
    paid = 8 * 12 + 3
    assert paid < 100 and paid + pending * 12 == {4: 147, 5: 159}[pending]
    # 若每笔固定为 12 美分，已结算费用只能取 12 的整数倍。
    assert (99 // 12 + pending) * 12 == {4: 144, 5: 156}[pending]

# 只有调用后检查、又想硬保证不超 B：把内部阈值降到 B - k·c_max
for seed in range(300):
    spent, _ = simulate(B - 4 * C, 4, C, "post", seed)
    assert spent < B
assert round(4 * C / B, 2) == 0.48                  # 代价：4 路并发时要让出 48% 的预算
```

模拟里随机花费的超支（k = 4 时 0.436 美元）低于上界 0.48 美元，因为随机情况下 k 个调用很难同时在最坏时刻发出、又都花满。设余量要按上界，不能按观察到的平均值。

**并发从哪来**。Claude Agent SDK 文档写明，同一个 turn 里的多个工具调用，只读工具（`Read`、`Glob`、`Grep` 和标了只读的 MCP 工具）可以并发，修改状态的工具（`Edit`、`Write`、`Bash`）串行；自定义工具默认串行，设了 `readOnlyHint` 才并行。工具本身不花模型 token，但如果一个工具会调用付费 API，或者派生子 Agent，它就是预算里的一路并发。并发执行器的设计见 [工具编排](../../tools/tool-orchestration/README.md)。

### 6.4 预算用完时还有调用在途

停止派发新调用时，已经发出的请求可能尚未结束。处理方式取决于能否确认执行结果。

| 方式 | 做法 | 适合 |
|---|---|---|
| 等它结束 | 不再发新调用，等在途调用返回，把结果写进日志和进度 | 只读调用，或者马上就能结束的调用 |
| 取消 | 先请求取消，确认取消生效后再写入“已取消” | 长时间的只读调用 |
| 标为未知 | 有副作用、取消后不确定是否生效的调用，在日志里记成“结果未知” | 写操作；恢复时先查外部状态，见第 8.3 节 |

不管哪种，都要保持第 3.3 节的不变量：每个调用都有一条结果。

### 6.5 超时后还剩多少可用额度

假设一次调用只按输出词元收费，服务端严格限制最大输出。总额 100，A、B 各预留 50。A 的连接断了，客户端只收到了 20 个词元。服务端可能还在生成，因而这 20 个词元只能作为用量下界。若此时释放 30，C 用掉这 30，A 和 B 各用满 50，总用量就达到 130。

设已结算用量为 S，所有未结算调用的预留上限之和为 R。可用余额为 `B − S − R`，未知用量仍包含在 R 中。收到 A 的最终账单 20 时，在同一次事务里把 S 加 20、R 减 50。下例串行重放账本事件，生产环境需要按预算账户原子执行，并持久化每次尝试的唯一编号。

```python
pending, paid = {}, {}


def available():
    return 100 - sum(pending.values()) - sum(paid.values())


def reserve(attempt, cap):
    if attempt in pending or attempt in paid or not 0 < cap <= available():
        return False
    pending[attempt] = cap
    return True


def settle(attempt, used):
    if attempt in paid:
        return "重复" if paid[attempt] == used else "账单冲突"
    if attempt not in pending or not 0 <= used <= pending[attempt]:
        return "待核对"
    paid[attempt] = used
    del pending[attempt]
    return "已结算"


assert reserve("A", 50) and reserve("B", 50)
assert not reserve("C", 30)  # A 超时，仍未结算
assert settle("A", 20) == "已结算" and available() == 30
assert reserve("C", 30) and not reserve("D", 1)
assert settle("A", 20) == "重复" and settle("A", 25) == "账单冲突"
assert available() == 0 and sum(pending.values()) == 80
```

若迟迟拿不到最终账单，可以按上限占用该笔预算，另行对账。衡量代价时，在相同调用序列上分别重放即时结算和延迟结算，比较被延迟挡住的请求数、等待时长和任务完成率。用历史 P95 估计上限可以做容量规划，但除非服务端真能在该值截停调用，否则仍有超支风险。

## 7 三种失败模式与检测

重复调用是否有用，取决于它是否带来新的任务信息。查询状态从排队变为运行中，说明等待仍有意义。若连续查询只改变了响应时间戳，系统还要检查进度字段、轮询间隔和截止时间。下表列出三类可从事件记录中发现的异常。

| 失败模式 | 现象 | 原因 | 检测信号 |
|---|---|---|---|
| 工具死循环 | 步数涨得快，token 涨得慢；日志里一两个工具名反复出现 | 工具结果没给出模型需要的信息；错误信息不够具体；模型忘了已经试过 | 同一调用加同一结果重复；调用序列有周期；连续多步结果没有新内容 |
| 过早宣布完成 | 很快就结束，`success` 比例高，但人工抽查或端到端测试不过 | 模型只能看到自己上下文里的证据；自评偏宽松 | 最后一次修改之后没有通过的测试；完成清单里还有未通过项 |
| 无限重规划 | 每隔几步输出一份新计划，工具调用很少；token 主要花在输出上 | 计划和执行脱节；遇到一个错误就推翻整个计划 | 计划内容变了，但两次计划之间没有新的工具结果 |

### 7.1 检测规则怎么写

**先判断结果是否有进展。** 同一任务从排队变为运行中，即使查询参数未变也有新信息。反过来，若状态一直是运行中，只有响应时间戳在变化，直接比较整份响应会漏掉重复。可按工具约定提取状态、进度和结果版本，单独记录时间戳。轮询还要受间隔和截止时间约束。

**等价性由工具契约决定。** JSON 对象的键可以排序，数组顺序、原文空白和文件名应保留。写入 `"a"` 和 `" a"` 会产生不同内容。只有检索服务明确忽略某类字符差异时，才对相应查询字段做同样的归一化。详见[工具编排](../../tools/tool-orchestration/README.md)。

**来回打转要单独查调用序列**。A、B 两个调用交替出现，参数不变，但结果每次略有不同（例如带时间戳或请求 ID），按“调用 + 结果”计的完全重复永远不会触发。检查调用序列末尾是否有周期 2 或 3 的重复模式，连续 3 轮就记录一次周期告警。结果也相同时，完全重复会先触发。

**“无新信息”看结果，不看调用**。翻页搜索每次参数都不同，但每页都是空的。用结果的哈希判断这一步有没有带来上下文里没有过的内容，连续多步都没有就触发。

**过早宣布完成用确定性规则**。编程任务里最简单的一条：最后一次修改文件之后，最近一轮必测用例必须通过。这条规则只看 Harness 记的工具事件，不看模型说了什么。更一般的做法是第 5 节的完成清单：模型给出最终答案时，校验器检查清单里每一项的状态。

**无限重规划要先把计划变成事件**。让模型用一个专门的工具或固定格式写计划，Harness 才能比较两次计划是否不同。计划变了、但期间没有任何新的工具结果，记一次空转；连续 3 次就触发。计划之间有新信息，改计划是正常的，计数清零。

### 7.2 实现：检测器

```python
import hashlib
import json


def key(name, args):
    """本例只处理 JSON 数据，忽略对象键顺序，保留字符串和数组的原值。"""
    raw = json.dumps([name, args], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class Monitor:
    """三类失败模式的检测器。输入为已提取业务字段的事件。命中规则只表示需要检查。"""

    def __init__(self, max_repeat=3, max_cycle_rounds=3, max_idle=4, max_replans=3):
        self.max_repeat, self.max_cycle_rounds = max_repeat, max_cycle_rounds
        self.max_idle, self.max_replans = max_idle, max_replans
        self.count, self.keys, self.seen_results = {}, [], set()
        self.idle, self.replans_without_progress, self.plan = 0, 0, None

    def on_tool(self, name, args, result):
        k = key(name, args)
        kr = key(name, [args, result])               # 完全重复 = 同一调用拿到同一结果
        self.count[kr] = self.count.get(kr, 0) + 1
        self.keys.append(k)                         # 周期候选只看调用顺序
        result_key = key(name, result)
        new_info = result_key not in self.seen_results
        self.seen_results.add(result_key)
        self.idle = 0 if new_info else self.idle + 1
        if new_info:
            self.replans_without_progress = 0
        if self.count[kr] >= self.max_repeat:
            return "exact_repeat"
        for p in (2, 3):                                    # 周期为 2、3 的来回打转：A B A B A B
            w = p * self.max_cycle_rounds
            tail = self.keys[-w:]
            if len(tail) == w and len(set(tail)) == p and all(
                    tail[i] == tail[i % p] for i in range(w)):
                return f"cycle_period_{p}"
        if self.idle >= self.max_idle:
            return "no_new_info"
        return None

    def on_plan(self, steps):
        """模型给出新计划。计划变了但期间没有任何新信息，记一次空转重规划。"""
        h = key("plan", steps)
        if self.plan is not None and h != self.plan:
            self.replans_without_progress += 1
        self.plan = h
        return "replan_loop" if self.replans_without_progress >= self.max_replans else None


# 对象键的顺序无关，文件名、原文和数组顺序有意义。
assert key("read", {"path": "src/a.py", "lines": [1, 50]}) == key("read", {"lines": [1, 50], "path": "src/a.py"})
assert key("write", {"text": "a"}) != key("write", {"text": " a"})
assert key("read", {"path": "ａ"}) != key("read", {"path": "a"})
assert key("join", [1, 2]) != key("join", [2, 1])

# 2. 完全重复：第 3 次触发
m = Monitor()
hits = [m.on_tool("read", {"path": "a.py"}, "same") for _ in range(3)]
assert hits == [None, None, "exact_repeat"]

# 对照：轮询任务状态，参数完全相同，但结果在变，不算重复
m = Monitor()
hits = [m.on_tool("job_status", {"id": "j1"}, s) for s in ["queued", "running", "running 60%", "done"]]
assert hits == [None] * 4

# 3. 来回打转：参数不变但每次结果不同，躲过了“完全重复”，但 A B A B A B 的模式被抓住
m = Monitor(max_repeat=10, max_idle=99)
seq = [("open", {"f": "x"}), ("close", {"f": "x"})] * 3
hits = [m.on_tool(n, a, f"r{i}") for i, (n, a) in enumerate(seq)]
assert hits[:5] == [None] * 5 and hits[5] == "cycle_period_2"

# 4. 无新信息：参数都不同（翻页），结果都一样（每页都是空的）
m = Monitor()
hits = [m.on_tool("search", {"q": "foo", "page": i}, "[]") for i in range(5)]
assert hits.index("no_new_info") == 4          # 第 1 次是新信息，之后连续 4 次没有

# 5. 无限重规划：计划改了 3 次，期间没有拿到任何新信息
m = Monitor()
m.on_tool("ls", {}, "a.py b.py")
plans = [["读 a", "改 a"], ["读 b", "改 b"], ["读 a", "改 a"], ["先跑测试", "读 a"]]
hits = [m.on_plan(p) for p in plans]
assert hits == [None, None, None, "replan_loop"]

# 对照：计划之间有新的工具结果，就不算空转
m = Monitor()
for i, p in enumerate(plans):
    m.on_tool("read", {"path": f"f{i}"}, f"content {i}")
    assert m.on_plan(p) is None


def premature_done(events):
    """过早宣布完成的一条确定性规则：最后一次修改之后，最近一轮必测用例必须通过。

    events 是 Harness 自己记的工具事件 (工具名, 结果)，不是模型的自述。
    """
    last_edit = max((i for i, (t, _) in enumerate(events) if t in ("edit", "write")), default=-1)
    tests = [r for t, r in events[last_edit + 1:] if t == "run_tests"]
    return last_edit >= 0 and (not tests or tests[-1] != "pass")


# 本例只跟踪同一套必测用例，最近一次失败会使早先的通过记录失效。
assert premature_done([("edit", "ok"), ("run_tests", "pass"), ("run_tests", "fail")])
# 6. 过早宣布完成：测试通过之后又改了代码，没有再跑
assert premature_done([("edit", "ok"), ("run_tests", "pass"), ("edit", "ok")])
assert premature_done([("edit", "ok"), ("run_tests", "fail")])
assert not premature_done([("edit", "ok"), ("run_tests", "fail"), ("edit", "ok"), ("run_tests", "pass")])
```

### 7.3 触发之后怎么办

检测到不等于马上终止。按代价从低到高：

1. **写回提示**。“你已经用相同参数调用过这个工具，结果相同”，把上次的结果附上。很多死循环是模型忘了已经试过。
2. **限制工具**。本 Task 内暂时禁用这个工具，或者强制模型先总结已有信息。OpenAI Agents SDK 有一个相关的框架内置机制：`reset_tool_choice` 默认为 `True`，工具调用后把 `tool_choice` 重置为 `"auto"`。文档的解释是，工具结果送回模型后，如果 `tool_choice` 仍强制使用工具，模型会再生成一次工具调用，无限循环下去。
3. **终止**。返回部分结果和原因 `loop_detected`，交给调用方决定。

周期检测只看调用顺序。交替查询两个后台任务也会出现 A、B、A、B，若进度在更新，直接中断就会误判。先在历史轨迹上记录告警，把合法轮询和实际停滞分组，分别统计误拦和漏检，再确定哪些规则可以中止执行。

## 8 人在回路：审批、中断与恢复

### 8.1 四种介入方式

| 方式 | 人做什么 | 适合 | 代价 |
|---|---|---|---|
| 执行前确认 | 对单个高风险动作点同意或拒绝 | 不可逆、对外、越过沙箱边界的动作 | 每次都要等人；问多了人会不看就点 |
| 计划确认 | 先批一份计划，符合计划的动作不再逐个问 | 长任务、成本高的任务 | 计划对了，执行时仍可能偏 |
| 中断 | 用户中途叫停，或补充一条约束 | 用户发现方向错了 | 要处理执行到一半的工具调用 |
| 接管 | Agent 卡住或终止后，人从断点接手 | 长尾难题 | 交接信息要足够完整 |

哪些动作要确认、审批弹窗太多怎么办，见 [沙箱与权限](../../tools/sandbox-permissions/README.md)。这一节只讲 Loop 这一侧：暂停、存盘、恢复。

### 8.2 暂停与恢复的状态机

```mermaid
stateDiagram-v2
    [*] --> running
    running --> paused: 需要审批，写 await_approval 事件，释放进程
    paused --> paused: 误唤醒，没有决定，不写新事件
    paused --> reconciling: 审批结果到达，写 approval 事件
    paused --> reconciling: 审批超时，按拒绝写 approval 事件
    running --> reconciling: 进程崩溃后重启
    reconciling --> running: 结果未知的步骤都查清了
    reconciling --> failed: 查不清，转人工
    running --> succeeded: 校验通过，写 final 事件
    running --> stopped: 终止条件触发
```

关键在“reconciling”（对账）这个状态。不管是从审批恢复，还是从崩溃恢复，都先经过它：从日志重建状态，把“发出了请求、没记下结果”的步骤逐个去外部系统查一遍，查清了才继续跑。

**暂停必须持久化**。等审批可能要几小时，Loop 不能一直占着进程和连接。暂停时把状态写进日志，人回复后从日志重建状态继续。三个框架的做法：

- **LangGraph**：`interrupt()` 要求配置 checkpointer（生产用持久化的那种）和 config 里的 thread ID；`interrupt()` 的载荷要能 JSON 序列化。恢复时用同一个 thread ID 调用图，传 `Command(resume=...)`，这个值就是 `interrupt()` 的返回值。
- **OpenAI Agents SDK**：工具设 `needs_approval`（布尔值，或按调用判断的函数）。需要审批且没有已存的决定时，运行暂停，`result.interruptions` 里是待审批的 `ToolApprovalItem`。用 `result.to_state()` 转成 `RunState`，调 `state.approve(...)` 或 `state.reject(...)`，再用 `Runner.run(agent, state)` 恢复。`RunState` 可以用 `to_json()` / `to_string()` 存进数据库或队列，之后用 `RunState.from_json(...)` / `from_string(...)` 重建；序列化内容包括审批决定、待执行的工具调用和工具参数。
- **Claude Agent SDK**：权限模式为 `"default"` 时，需要审批且没被允许规则覆盖的调用会交给 `canUseTool` 回调；没有回调就拒绝。会话按 `session_id` 恢复，可以配 `session_store` 把轨迹同步到自己的存储，让另一台主机恢复。

### 8.3 恢复时会不会重做已经做过的事

恢复时需要先确定重放从哪里开始。重放范围内的写操作如果已经生效，盲目重试会造成重复执行。

**LangGraph 按节点粒度**。文档写明，恢复时运行时从头重新执行整个节点，不是从调用 `interrupt` 的那一行继续，`interrupt` 之前的代码会再执行一次。所以它要求：`interrupt` 之前的副作用最好幂等；不要在 `interrupt` 之前做非幂等的操作；副作用放在 `interrupt` 之后，或者拆到单独的节点。同一个节点里有多个 `interrupt` 时，恢复值严格按调用顺序的下标匹配，所以不能有条件地跳过某个 `interrupt`，也不要在一个节点里写 `while True` 加 `interrupt()`。另外，不要用裸的 `try/except` 包住 `interrupt`：它靠抛异常暂停，被捕获了就传不回图。

**OpenAI Agents SDK 按 `RunState` 快照**。文档说恢复的运行“从停下的地方继续”。它同时警告：审批允许一个工具调用执行，但不保证只执行一次。从一个更早的、已经批准的快照恢复，可能再执行一次工具；文档举的例子是一笔付款已经完成，但存下的快照里没有付款结果。建议给每个逻辑动作分配稳定的幂等键；结果仍不确定时，记成未知，不要自动重放。服务端还要协调存储，防止并发或重复的提交把同一个快照恢复两次。

**推广到自己实现**。任何“暂停 → 恢复”的实现都要回答三个问题：

1. 暂停前做过的事，恢复时会不会再做一遍？
2. 一个副作用发出去了、结果还没记下进程就崩了，恢复时怎么办？
3. 同一个审批被提交两次，或者被两个进程同时恢复，会怎样？

一个能同时回答三个问题的设计：

- **事件日志是唯一的状态来源**。只追加，任务进度只从持久化记录重建。外部写操作是否已经生效，仍需查询下游。
- **每个副作用拆成两个事件**：发出前写 `intent`（带幂等键），拿到结果后写 `result`。有 `intent` 没 `result` 的步骤就是“结果未知”。
- **幂等键标识一次逻辑操作**。本例每个步骤只执行一次，键可用 Task ID 加步骤名。一般情况下，恢复前要核对审批对象、参数和去重期限，按 [断点恢复流程](../../context/context-compaction/README.md#44-恢复流程) 处理未决调用。
- **审批也是事件**。只接受“当前确实在等的那一步”的审批，已经审批过的再提交就拒绝。

### 8.4 实现：审批暂停后从磁盘恢复

下面的代码用一个 JSONL 文件做事件日志。一个四步的任务（读配置、写文件、部署、通知），部署需要审批。每次 `run` 都新建一个 `Store` 对象，只从磁盘读状态，模拟进程重启。代码 assert 六件事：

- A：跑到部署前暂停，前两步各执行一次；没有审批时误唤醒，不重复记事件；
- B：审批通过后从磁盘恢复，四步各执行一次，没有重做前两步；同一个审批提交两次，第二次被拒；
- C：已完成的 Task 再被调度一次，什么都不发；
- D：进程崩在“写文件”的副作用生效之后、结果写盘之前，恢复时先查外部状态补记结果，没有再发一次；
- E：审批拒绝时部署不执行，“rejected”作为结果写回，假模型据此收尾；
- F：对照组，按 LangGraph 的语义“整个节点从头重跑”，暂停点之前没有幂等键的写操作被执行了两次。

```python
import json
import os
import tempfile


class External:
    """外部世界：进程崩了它也还在。带幂等键的接口，同一个键只生效一次。"""

    def __init__(self):
        self.sent = {}        # 动作名 → Harness 实际发出的请求次数（含重复）
        self.effects = {}     # 幂等键 → 结果

    def execute(self, key, action):
        self.sent[action] = self.sent.get(action, 0) + 1
        return self.effects.setdefault(key, f"{action}:ok")

    def status(self, key):    # 查询接口：这个键执行过没有
        return self.effects.get(key)


class Store:
    """只追加的事件日志，每个 Task 一个 JSONL 文件。状态全部从日志重建。"""

    def __init__(self, root):
        self.root = root

    def path(self, task):
        return os.path.join(self.root, f"{task}.jsonl")

    def append(self, task, **event):
        with open(self.path(task), "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # 写盘之后才算发生过

    def events(self, task):
        if not os.path.exists(self.path(task)):
            return []
        with open(self.path(task), encoding="utf-8") as f:
            return [json.loads(line) for line in f]


def replay(events):
    s = dict(results={}, intents=set(), awaiting=None, decisions={}, done=False)
    for e in events:
        t = e["type"]
        if t == "intent":
            s["intents"].add(e["step"])
        elif t == "result":
            s["results"][e["step"]] = e["out"]
        elif t == "await_approval":
            s["awaiting"] = e["step"]
        elif t == "approval":
            s["decisions"][e["step"]] = e["decision"]
            s["awaiting"] = None
        elif t == "final":
            s["done"] = True
    s["unknown"] = s["intents"] - set(s["results"])    # 发出了请求、没记下结果
    return s


PLAN = ["read_config", "write_file", "deploy", "notify"]
NEEDS_APPROVAL = {"deploy"}


def fake_model(state):
    """假模型：按计划给出下一个没做的动作；部署被拒就直接收尾。"""
    if state["results"].get("deploy") == "rejected":
        return None
    for step in PLAN:
        if step not in state["results"]:
            return step
    return None


class Crash(Exception):
    pass


def run(task, store, ext, crash_after=None):
    s = replay(store.events(task))
    if s["done"]:
        return "done"
    for step in sorted(s["unknown"]):                   # 先对账，再继续
        st = ext.status(f"{task}:{step}")
        if st is not None:
            store.append(task, type="result", step=step, out=st)
    while True:
        s = replay(store.events(task))
        step = fake_model(s)
        if step is None:
            store.append(task, type="final")
            return "done"
        if step in NEEDS_APPROVAL and step not in s["decisions"]:
            if s["awaiting"] != step:
                store.append(task, type="await_approval", step=step)
            return "paused"                             # 释放进程，什么都不留在内存里
        if s["decisions"].get(step) == "reject":
            store.append(task, type="result", step=step, out="rejected")  # 拒绝也写回
            continue
        key = f"{task}:{step}"                          # 幂等键 = Task ID + 步骤
        store.append(task, type="intent", step=step, key=key)
        out = ext.execute(key, step)
        if step == crash_after:
            raise Crash(step)                           # 副作用已生效，结果还没写盘
        store.append(task, type="result", step=step, out=out)


def decide(task, store, step, decision):
    """审批人提交决定。只接受当前确实在等的那一步，重复提交被拒。"""
    s = replay(store.events(task))
    if s["awaiting"] != step:
        raise ValueError("没有在等这一步的审批，或已经审批过")
    store.append(task, type="approval", step=step, decision=decision)


with tempfile.TemporaryDirectory() as root:
    ext = External()

    # A. 跑到部署前暂停：读配置、写文件各做一次，部署没做
    assert run("t1", Store(root), ext) == "paused"
    assert ext.sent == {"read_config": 1, "write_file": 1}
    # 没人审批时再唤醒一次（比如定时器误触发），仍然停在原地，不重复记事件
    n = len(Store(root).events("t1"))
    assert run("t1", Store(root), ext) == "paused" and len(Store(root).events("t1")) == n

    # B. “进程重启”：换一个全新的 Store 对象，只从磁盘读状态；审批通过后恢复
    decide("t1", Store(root), "deploy", "approve")
    try:
        decide("t1", Store(root), "deploy", "approve")  # 同一个审批提交两次
        raise AssertionError("重复审批应该被拒")
    except ValueError:
        pass
    assert run("t1", Store(root), ext) == "done"
    assert ext.sent == {"read_config": 1, "write_file": 1, "deploy": 1, "notify": 1}

    # C. 已完成的 Task 再被调度一次：什么都不发
    assert run("t1", Store(root), ext) == "done"
    assert sum(ext.sent.values()) == 4

    # D. 崩在副作用之后、记结果之前：恢复时先查外部状态，不重发
    ext2 = External()
    try:
        run("t2", Store(root), ext2, crash_after="write_file")
    except Crash:
        pass
    assert replay(Store(root).events("t2"))["unknown"] == {"write_file"}
    assert run("t2", Store(root), ext2) == "paused"
    assert ext2.sent["write_file"] == 1                 # 对账补记了结果，没有再发一次

    # E. 审批拒绝：部署不执行，“rejected” 写回，模型据此收尾
    decide("t2", Store(root), "deploy", "reject")
    assert run("t2", Store(root), ext2) == "done"
    assert "deploy" not in ext2.sent and "notify" not in ext2.sent

# F. 对照：恢复时“整个节点从头重跑”，而副作用放在暂停点之前
sent = {"write_file": 0}


def node(resume_value=None):
    sent["write_file"] += 1                             # 暂停点之前的副作用，且没有幂等键
    if resume_value is None:
        return "interrupt"
    return "deployed" if resume_value == "approve" else "skipped"


assert node() == "interrupt"
assert node(resume_value="approve") == "deployed"
assert sent["write_file"] == 2                          # 写了两次
```

这段代码省掉了生产里必须有的几样：日志的并发写保护（同一个 Task 只能有一个 Loop 在跑，用租约或乐观锁保证）、审批人的鉴权、审批超时。OpenAI 的文档特别提醒，`RunState` 的加载函数不验证快照本身和提交它的人，这层要自己做。

### 8.5 暂停很久之后要检查什么

审批通过不等于可以直接执行。暂停了一晚上，外部世界可能变了：

- 外部状态：要部署的分支有没有新提交，工单是不是已经被别人关了，文件有没有被改过。
- 依赖：工具和下游服务是否可用，凭据是否过期。
- 版本：prompt、模型、工具定义是否已经升级；升级了，旧快照里的待执行调用可能已经不合法。

OpenAI Agents SDK 有一个对应的开关，在 `RunConfig(tool_execution=ToolExecutionConfig(...))` 里设置：`pre_approval_tool_input_guardrails=True` 时，函数工具的输入 Guardrail 在发出审批中断之前先跑一次；通过的调用在批准之后还会再跑一次，用来复查和时间有关的条件。默认值是 `False`，即只在批准之后、执行之前跑。

### 8.6 用户中途发新消息

先判断它是补充约束还是新目标。补充约束并入当前 Task，更新工作状态；新目标则新开 Task，或先问用户是否取消当前 Task。

正在执行的工具调用，要么等它结束，要么取消并把“已取消”写回上下文，不能留下一个没有结果的调用。Claude Agent SDK 的流式输入模式下，一个 turn 因 `max_turns` 结束时还在排队的消息，不会塞进这个 turn 的最后一次模型调用，而是开一个新 turn 处理，并且 `max_turns` 计数从头开始。

**拒绝要写回原因**。模型不知道自己被拒，会换个参数再调同一个工具。Claude Agent SDK 的做法是把拒绝消息作为工具结果交给模型；OpenAI Agents SDK 可以给 `state.reject(...)` 传 `rejection_message`。审批界面展示的内容要由执行器从真实参数生成，不能用模型写的说明，见 [沙箱与权限](../../tools/sandbox-permissions/README.md)。

## 9 如何为单个任务分配调用预算

把第 6 节的数字串起来，给一个虚构的编程任务配一套预算。条件：

- 主 Agent 第一次调用的上下文 P = 8K token，每步追加 g = 2K token；
- token 预算 100 万，步数上限 30；
- 主 Agent 会同时派出 4 个子 Agent，金额预算 1 美元，单次调用最坏花费 c_max = 0.12 美元（输入 20K 全按未命中，输出按 `max_tokens` = 4K，单价虚构）。

**第一步：哪个上限先触发**。T_in(28) = 98 万，T_in(29) = 104.4 万。100 万 token 的预算在第 28 到 29 步之间触发，早于 30 步的上限。想让步数上限成为主要约束，要么把 token 预算放宽到 T_in(30) = 111 万以上，要么压缩上下文把 g 降下来。

**第二步：调用后记账会超多少 token**。第 29 步发出前已花 98 万，小于上限，照常发出，结束时 104.4 万，超 4.4%。调用前预估则停在 98 万。

主 Agent 同时等待 4 个子 Agent 时，若它自己的请求均已结算，最多有 4 笔待结算费用。若它还保留一笔未结费用，就按 k = 5 计算。后一种情况下，已结算金额小于 1 美元，另有最多 5 × 0.12 = 0.60 美元待结算。总额严格小于 1.60 美元，按整美分计费时最多为 1.59 美元。

下表比较 k = 5 时的三种处理方法，假设单次费用不超过 0.12 美元。

| 选择 | 结果 | 代价 |
|---|---|---|
| 维持调用后记账，告诉调用方“最多 1.60 美元” | 上限是软的，但有确定的界 | 对外承诺要按 1.60 算 |
| 内部阈值降到 1 − 0.60 = 0.40 美元 | 保证不超 1 美元 | 已结算费用达到 0.40 美元就停止放行，最终花费还取决于在途请求 |
| 在共享计数器中预留 c_max | 保证不超 1 美元，可释放未花完的预留款 | 每次放行都需要原子检查并预留 |

假设前四笔各花 0.10 美元且均已结算。如果此时没有在途调用，降阈值方案会留下 0.60 美元未用。预留方案仍可继续派发。只有待结费用全部结清，且任务仅因无法预留下一笔固定额度而停止，才能断言剩余预算小于 c_max。

## 10 把编程助手接入报告系统

一份自动生成的测试报告可能格式正确，却引用了另一轮执行的数据。要判断报告是否可交付，宿主必须能回答四个问题：当前任务从哪里继续，哪些尝试被采纳，哪些事件属于本轮，以及预算是否足够。以下实验用简化记录分别验证这些条件。

### 恢复时沿父指针找分支

开发者先按失败数排序，又想按失败率查看各套件。两次分析可以从同一份清洗结果分叉。如果日志按时间追加，直接取最后三行，会把旧图混入新分支。[pi 的会话记录](../../../practice/harness/pi.md)展示了这个区别。这里仅保留父子关系。

```python
parent = {"清洗": None, "按失败数": "清洗", "旧图": "按失败数",
          "按失败率": "清洗", "新图": "按失败率"}

def branch(tip):
    path = []
    while tip is not None:
        path.append(tip)
        tip = parent[tip]
    return path[::-1]

assert branch("新图") == ["清洗", "按失败率", "新图"]
assert "旧图" in list(parent)[-3:] and "旧图" not in branch("新图")
```

切换分支只改变本次读取的记录。若两次绘图都写入同一路径，切回旧分支也无法找回被覆盖的图片。需要复现时，给输出文件单独保存版本。

### 区分尝试记录与模型历史

测试套件有 30 条用例，其中 2 条跳过。第一次生成尚未完成就失败，重试后才提交正确统计。审计时需要两次尝试，下一步推理只应读到被采纳的回复。下面借用 [DeepSeek Harness 的日志类型](../../../practice/harness/deepseek-harness.md)演示筛选规则。

```python
log = [('assistant/attempt', '实际执行 30 条用例'),
       ('assistant/message', '实际执行 28 条用例')]


def assistant_history(records):
    return [text for kind, text in records if kind == 'assistant/message']


assert assistant_history(log[:1]) == []
assert assistant_history(log) == ['实际执行 28 条用例']
assert len(log) == 2
```

日志只能说明采纳了哪次回复。若重试期间测试又运行了一遍，还要检查两次读取的数据版本是否相同。

### 用任务标识过滤迟到事件

同一线程先生成预览，再生成正式表。若旧预览的一行在正式表生成期间才到达，按套件名合并会错误地补齐缺项。参考 [Codex 的线程与轮次](../../../practice/coding-agents/codex.md)，以下先按线程和轮次筛选，再核对终态和套件集合。

```python
def evaluate(events, active, required):
    reports = {}
    terminal = None
    for thread, turn, kind, key, value in events:
        if (thread, turn) != active:
            continue
        if kind == "candidate":
            reports[key] = value
        elif kind == "turn/completed":
            terminal = value
    if terminal != "completed":
        return "等待或检查终态"
    return "通过" if reports.keys() == required else "套件集合不符"

rows = [("t", 2, "candidate", "A", 0.25), ("t", 2, "candidate", "B", 0.0)]
old = ("t", 1, "candidate", "C", 0.7)
end = ("t", 2, "turn/completed", "completed", "completed")
expected = {"A", "B", "C"}
assert evaluate(rows, ("t", 2), expected) == "等待或检查终态"
assert evaluate(rows + [old, rows[0], end], ("t", 2), expected) == "套件集合不符"
assert evaluate(rows + [("t", 2, "candidate", "C", None), end], ("t", 2), expected) == "通过"
```

`candidate` 是应用解析候选表后生成的内部记录。这里的“通过”只表示套件齐全，C 的 `None` 表示未运行。相同通知可以重复送达，原文件里的重复行却应单独检查。最终仍需按执行记录复算分子和分母。

### 按模型响应统计轮数

一次模型响应可能包含多次工具调用，也可能拆成多段消息。参考 [Claude Agent SDK 的执行循环](../../../practice/coding-agents/claude-code.md)，假设每个响应有唯一标识，没有重试和子任务。读取清单和读取记录互不依赖，能否并行提出两次调用，会直接影响轮数预算。

```python
def count_turns(blocks):
    return len({message for message, _ in blocks})


parallel = [('m1', '读取套件清单'), ('m1', '读取执行记录'), ('m2', '写表'), ('m3', '答复')]
serial = [('m1', '读取套件清单'), ('m2', '读取执行记录'), ('m3', '写表'), ('m4', '答复')]
assert len(parallel) == len(serial) == 4
assert count_turns(parallel) == 3 and count_turns(serial) == 4
```

若预算仅允许三轮，串行方案完成写表后就无法再生成答复。此时文件可能完整，交互却没有正常结束。恢复前先校验已有文件和交付记录，避免重发报告。反过来，交互正常结束也不能证明统计没有漏项。

## 11 执行循环、预算控制与恢复粒度

### 11.1 三个框架的循环结构

用同一个任务比较三种控制方式：读取两个文件、生成差异并等待确认，获批后写入目标目录。表中列出宿主需要观察的信号，具体接口见项目解析。

| 决策 | [OpenAI Agents SDK](../../../practice/frameworks/openai-agents-sdk.md) | [Claude Agent SDK](../../../practice/coding-agents/claude-code.md) | [LangGraph](../../../practice/frameworks/langgraph.md) |
|---|---|---|---|
| 下一步由谁推进 | `Runner` 根据模型响应处理工具、交接或最终输出 | 内置编程循环执行工具并回传结果 | 应用定义节点与边，节点内可再运行模型循环 |
| 限制的是什么 | `max_turns` 限制模型调用轮次 | `max_turns` 包括最后的纯文本响应，`max_budget_usd` 限制费用 | `recursion_limit` 约束图的执行步，不能直接限制节点内的模型调用 |
| 到达上限如何识别 | 未配置兜底处理时，轮数超限抛 `MaxTurnsExceeded` | 结果子类型可区分 `error_max_turns` 和 `error_max_budget_usd` | 捕获 `GraphRecursionError`，另查未完成节点 |
| 怎样批准写入 | 从 `result.interruptions` 取待审操作，保存 `RunState` | 通过工具规则、Hooks 或授权回调处理 | 用 `interrupt()` 暂停，按原线程与检查点恢复 |

若两个文件在一次模型响应中同时请求读取，工具执行次数是两次。若把两个读取节点放在图的同一步，两次读取只占一个图执行步。若把整个模型循环放进一个节点，即使图只前进了一步，节点内部也可能花掉全部任务预算。跨框架对比应记录真实调用数、外部写入次数、时间和费用。

最后验证一项与框架无关的条件：用户批准的是哪一版差异？若等待期间目标文件已更新，需要重新计算差异并核对原批准是否仍适用。仅凭会话已恢复或审批标志为真无法回答这个问题。

### 11.2 预算的三种执行方式

| | 调用后记账 | 降阈值 | 预留 |
|---|---|---|---|
| 规则 | 已花 < B 就发 | 已花 < B − k·c_max 就发 | 已花 + 预留 + c_max ≤ B 才发 |
| 最坏超支 | < k·c_max | 不超 | 不超 |
| 仅因余额不足而停止且所有费用已结算时的剩余预算 | 无正余额 | 至多 k·c_max | 若下一笔仍需预留 c_max，余额小于 c_max |
| 前提 | 能获得已结算用量 | 已知 k 和单次费用上限 | 共享预算时须原子预留，单次费用有可靠上限 |
| 适合 | 内部工具、对外不承诺硬上限 | 并发低、实现要简单 | 对外承诺硬上限的多租户平台 |

### 11.3 恢复粒度

| 粒度 | 例子 | 恢复时重做什么 | 要求 |
|---|---|---|---|
| 节点或步骤快照 | LangGraph checkpointer | 整个节点 | 暂停点之前的副作用幂等，或拆出去 |
| 运行状态快照 | OpenAI `RunState` | 从快照点继续；旧快照可能重做已执行的工具 | 幂等键；防止同一快照恢复两次 |
| 事件日志 + 两段式副作用 | 第 8.4 节 | 只在能安全重试时重发未决写入 | 需核对下游去重期限或取得未生效的确证 |

粒度越细，重做得越少，但每一步都要写盘，下游也要配合。多数系统的选择是：只读步骤按节点粒度，接受重做；有副作用的步骤用两段式记录加幂等键。

[Harness 设计实践](https://www.anthropic.com/engineering/harness-design-long-running-apps)建议更换模型时逐项验证辅助机制。可以固定任务、工具和模型，一次只调整循环检测阈值或修正次数上限，比较成功率、误停率和额外费用。业务授权、数据隔离和强制评审属于外部约束，模型能力提升不改变这些要求。

## 12 一次失败的验收

某次回归测试要求汇总 A、B、C 三个套件。A 执行 40 条，通过 10 条。B 执行 40 条，全部失败。C 未启动。编程助手生成的报告只有 A 一行，声称整体通过率为 25%。工具没有报错，SDK 也返回成功。如何核对结论并确定重做范围？

<details><summary>核对计算与恢复位置</summary>

按实际执行的用例数计算，A 为 25%，B 为 0%，C 没有定义通过率。整体通过率为 `10 / (40 + 40) = 12.5%`。C 应单独标明未运行。若验收要求所有套件都必须执行，还需要排查 C 未启动的原因。

先核对任务指定的套件清单、测试运行标识和聚合前的关联结果。若从通过记录出发做内连接，B 和 C 在聚合前就会消失。应从完整套件清单出发，左连接各套件的执行数与通过数。按原始输入复算后再核对报告。若测试版本和运行记录均已确认，修复报告本身只需重做统计与验收。

```python
suites = {"A", "B", "C"}
executed = {"A": 40, "B": 40}
passed = {"A": 10}

# 以成功记录为起点，分母也会被错误地限制到通过数大于零的套件。
assert sum(passed.values()) / sum(executed[k] for k in passed) == 0.25
rates = {k: passed.get(k, 0) / executed[k] if executed.get(k) else None for k in suites}
assert rates == {"A": 0.25, "B": 0.0, "C": None}
assert sum(passed.get(k, 0) for k in suites) / sum(executed.get(k, 0) for k in suites) == 0.125
```

</details>

## 资料

- Anthropic（Justin Young），[Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)，2025-11-26（过早宣布完成、JSON 功能清单）
- Anthropic（Prithvi Rajasekaran），[Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)，2026-03-24（自评偏宽松、生成与评估分离、组件即假设）
- Birgitta Böckeler（Thoughtworks），[Harness engineering for coding agent users](https://martinfowler.com/articles/harness-engineering.html)，martinfowler.com，2026-04-02，2026-12 查阅（引导与感知、计算型与推断型、示例表）
- Anthropic，[How the agent loop works](https://code.claude.com/docs/en/agent-sdk/agent-loop)，Claude Agent SDK 文档，2026-11 查阅（turn 的定义、`max_turns` 计数、`max_budget_usd` 与 Budget headroom、结果 `subtype`、并行工具、`usage` 与 `model_usage`、预算对子 Agent 和流式输入的约束、权限模式表）
- Anthropic，[Configure permissions](https://code.claude.com/docs/en/agent-sdk/permissions)，Claude Agent SDK 文档，2026-12 查阅（hooks、deny 规则、ask 规则、权限模式、allow 规则、`canUseTool` 的判定顺序）
- Anthropic，[Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)，Claude API 文档，2026-11 查阅（每个 `tool_use` 都要有 `tool_result`、`is_error` 与重试上限）
- OpenAI，[Running agents](https://openai.github.io/openai-agents-python/running_agents/)，OpenAI Agents SDK 文档，2026-11 查阅（循环、`max_turns`、`error_handlers`、`ToolExecutionConfig.pre_approval_tool_input_guardrails`）
- OpenAI，[Agents](https://openai.github.io/openai-agents-python/agents/)，OpenAI Agents SDK 文档，2026-11 查阅（`tool_use_behavior`、`reset_tool_choice`）
- OpenAI，[Human-in-the-loop](https://openai.github.io/openai-agents-python/human_in_the_loop/)，OpenAI Agents SDK 文档，2026-11 查阅（`needs_approval`、`RunState` 序列化与恢复、不保证只执行一次）
- OpenAI，[`src/agents/run_config.py`](https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py)，openai-agents-python 源码，main 分支，2026-11 查阅（`pre_approval_tool_input_guardrails` 的默认值）
- LangChain，[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)，LangGraph 文档，2026-11 查阅（checkpointer 与 thread ID、节点重跑、按下标匹配恢复值、不要用裸 `try/except`）
- LangChain，[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)，LangGraph 文档，2026-11 查阅（super-step、`recursion_limit` 计数方式、`GraphRecursionError`）
- Liuliming，[2025–2026 国内大厂 Agent 面经：从 RAG 到 Harness Engineering](https://keepkeen.github.io/blog/china-agent-interview-guide-2025-2026/)，2026-08
