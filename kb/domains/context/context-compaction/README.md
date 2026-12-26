# 上下文装配、压缩与断点续跑

> 预计 180 分钟 · [配套练习](questions.md)
> 前置：[Prompt 与 Context Engineering](../prompt-context/README.md)、[Agent Loop 与 Harness 的边界](../../runtime/loop-and-harness/README.md)

## 1 压缩后的上下文如何保留任务状态

压缩上下文时，需要分开处理可重新读取的原始材料、必须准确恢复的执行状态和本轮推理所需的证据。大段工具结果可以移出输入窗口，已经发出的写请求却要保留操作标识、参数和结果。仅凭一句“构建已完成”，恢复程序无法判断哪个提交通过了测试，甚至无法确认构建请求是否被接收。

例如，编程助手分析了三万行构建日志，定位到一个失败的测试。下一轮模型只需要失败位置、错误摘要和相关的代码差异。如果用户追问“失败发生在修改之前还是之后”，系统还要能按构建编号找到当时的提交和测试日志。

| 保存位置 | 这个任务要留下什么 | 恢复时怎样使用 |
|---|---|---|
| 执行事件日志 | 用户要求、工具调用意图、操作键、构建编号和未决请求 | 从检查点之后按顺序恢复，核对未决请求，避免重复触发构建 |
| 版本化材料 | 代码提交、构建配置、完整日志和测试产物 | 按版本回查边界条件，不能把新提交的测试结果当作原版本的证据 |
| 本轮上下文 | 当前故障、已验证的条件、日志引用和尚待验证的假设 | 随预算重建，优先保留下一步判断需要的依据 |

[单次装配](../prompt-context/README.md)讨论哪些证据有资格进入本轮。长期任务多了一项约束，压缩前后要能识别同一笔业务操作，并知道上一次执行到哪一步。

| 符号 | 含义 |
|---|---|
| P | 固定前缀，含工具定义、系统提示和固定的记忆快照 |
| U | 用户的任务描述 |
| a | 每步模型输出的 token 数，含工具调用参数 |
| r | 每步工具结果的 token 数 |
| g | 不压缩时每步新增，g = a + r |
| k, n | 第 k 次模型调用；一共 n 次 |
| C_k | 第 k 次调用时的上下文长度 |
| S_n | 累计输入 token，S_n = C_1 + … + C_n |
| W | 本节可用于输入的窗口，已扣除输出预留 |
| K | 清理时保留最近 K 个工具结果 |
| T, s | 摘要的触发阈值、摘要长度 |
| w, ρ | 缓存写入、读取的价格，相对基础输入价的倍数 |

## 2 上下文由哪些部分装配

### 2.1 六个组成部分

![上下文的六个组成部分，以及清理、外置、摘要、重置四种压缩手段](assets/context-assembly.svg)

[单次装配的预算分配器](../prompt-context/README.md#73-实现预算分配器)处理一轮输入。要估算多轮成本，还需要区分每次都出现的前缀、每步累积的内容和按需替换的材料。

| 部分 | 变化频率 | 怎么增长 | 排列与预算原则 |
|---|---|---|---|
| 工具定义 | 受任务、权限和加载策略影响 | 工具越多，初始开销越大 | 先确定允许调用的集合，再固定同一集合的顺序和序列化方式 |
| 系统提示、项目规则 | 通常只随版本变化 | 同一版本长度相对固定 | 按接口要求排列，避免夹入时间戳或请求 ID |
| 长期记忆、用户偏好 | 快照或按需读取 | 每轮检索量可变 | 核验时效与访问范围，再按预算选择[记忆](../memory/README.md) |
| 模型输出 | 每步一段 | 每步加 a，通常几百 token | 只追加 |
| 工具结果 | 每步不同 | 每步加 r，文件、网页、日志动辄上千 | 返回时就裁剪；大块内容存外部、留引用 |
| 当前指令 | 每轮更新 | 不累积 | 放末尾，靠近生成位置 |

下文假设同一任务中工具定义、系统提示和注入的记忆快照固定，合计为 `P`。用户目标 `U` 在各次调用中相同。只有模型输出和工具结果逐步累积。若记忆动态刷新或用户追加指令，应按每轮实际长度重新求和。

### 2.2 增长模型：工具结果是主要增长源

不压缩时，第 k 次调用的上下文是固定部分加上前 k−1 步的输出和结果：

```text
C_k = P + U + (k − 1)·g,          g = a + r

S_n = Σ_{k=1..n} C_k
    = n·(P + U) + g·(0 + 1 + … + (n − 1))
    = n·(P + U) + g·n(n − 1)/2                   （平方项）

第一次超窗：C_k > W  ⇔  k − 1 > (W − P − U)/g
           k* = ⌊(W − P − U)/g⌋ + 2    （g > 0，P + U ≤ W）
```

这里把 W 当作可用输入预算。如果上下文窗口还要容纳输出，就先扣掉输出预留。能追加的完整步数是余量除以 g 向下取整。第 1 次调用还没有历史，填满后再加一步才超窗，所以加 2。若 P + U > W，第一次请求已经超窗。若 g = 0 且初始能装下，此模型永远不会超窗。

缩短固定前缀 P 可以推迟超窗。减少每步追加量 g 则同时降低增长速度和累计输入。只有二次项远大于固定前缀开销时，步数翻倍才会使累计输入接近四倍。

第 8 节的例子中，模型输出 `a = 300`，工具返回 `r = 2,500`，后者占每步新增量的 89%。如果能在工具端按行筛选日志，将返回量减半，`g` 会从 2,800 降到 1,550。反过来，若任务主要是生成代码，工具只返回一个测试状态，裁剪工具结果的收益就很小。要判断该改哪里，应分开统计每步新增的两项，累计输入与输出之比还包含重复发送的历史，不能据此反推出工具返回量。

缓存改变计费，未必改变累计输入的增长阶数。假设历史只追加，每次都能完整复用上一次的输入，读价为 ρ，新增部分的写价为 w：

```text
第 1 次：全部写入            w·(P + U)
第 k 次（k ≥ 2）：读 C_{k−1}，写 g

总成本 = w·(P + U) + ρ·Σ_{k=2..n} C_{k−1} + w·g·(n − 1)
       = w·(P + U) + ρ·(S_n − C_n) + w·g·(n − 1)
```

若不缓存时每个输入 token 的单价为 1，缓存成本与原成本之比为 `ρ + (w − ρ) · C_n / S_n`。首次请求只能写入，比值为 w。随着历史增长且每次都能复用前缀，比值才逐渐接近读价 ρ。压缩改写了历史时，需要重新计算可复用长度，见第 5 节。

### 2.3 为什么不全塞进去

除了成本，还有效果。Anthropic 引用“大海捞针”类研究说明：窗口里的 token 越多，模型准确回忆其中信息的能力越差，所有模型都有这个现象，只是程度不同。文中叫 context rot，给出两个原因：n 个 token 之间有 n² 对注意力关系；训练数据里短序列更多。结论是把上下文当成边际收益递减的有限资源。

位置也有影响。Liu 等人的 Lost in the Middle 论文报告：相关信息在输入开头或结尾时，表现通常最好；在长上下文的中间时，表现明显下降，显式支持长上下文的模型也一样。这是“当前指令放末尾”的依据。Manus 的做法也是同一个思路：任务进行中不断改写一个 todo.md，把全局计划“复述”到上下文末尾，放进模型最近的注意力范围。

**按需加载**。另一种做法是不预先装入数据，只放轻量的引用（文件路径、查询语句、链接），让 Agent 用工具在需要时读取。Anthropic 文中说 Claude Code 是混合做法：项目说明文件一开始就装入，具体文件用 glob 和 grep 按需读。代价是运行时探索比预先算好的检索慢。

## 3 压缩策略：清理、摘要、重置、外置

### 3.1 四种手段各丢什么、留什么

先判断后续步骤还要读哪些事实，以及能否按原版本恢复原文。下面的增长斜率是假设新调用不断产生、策略稳定生效后的平均增量。

| 手段 | 做法 | 留下什么 | 丢掉什么 | 能找回吗 | 对增长的作用 |
|---|---|---|---|---|---|
| 清理 | 旧工具结果换成占位符，可选连调用参数一起清 | 模型的每一步决策、调用了什么 | 结果原文 | 原文留在日志或可按版本重读时能 | 斜率从 a + r 降到 a + 占位符 |
| 外置 | 结果原文写进文件或对象存储，上下文只留路径和一行摘要；Agent 主动写笔记、进度 | 引用和摘要行 | 原文不进上下文 | 能按原版本读回且未过期时能 | 斜率降到 a + 引用长度 |
| 摘要 | 把早期轮次换成一段摘要，同一个 Agent 继续 | 摘要里写到的内容 | 摘要没写到的一切，包括措辞和细节 | 只有原文另存才能 | 长度回落到 P + U + s，锯齿形 |
| 重置 | 清空上下文，开一个新会话，用结构化交接文件接上 | 交接文件里的字段 | 其余全部，包括“为什么这样做” | 只有原文另存才能 | 回到起点 |

Manus 的文章把这件事说得很直接：任何不可逆的压缩都有风险，所以他们的压缩策略总是可恢复的。网页内容可以从上下文里丢掉，只要 URL 还在；文档内容可以省略，只要它在沙箱里的路径还在。实际回放时还要区分“能再读”和“能读到同一版”。网页和路径下的文件都可能变化。需要原样复核时，保存有权限和保留期限的版本化副本，引用带版本或内容摘要。哈希只能检测变化，原文丢失后无法靠哈希还原。

**现场练习**。同一轮并行发出 A、B 两个工具调用，A 已完成，B 写入超时。现在需要清理历史。可以把 A 的长正文外置，保留调用 ID、证据位置和简短结果。B 给模型回传“结果未知，等待核对”，工作状态里保留调用意图和幂等键。对要求整轮回传的接口，调用与两份结果要保持完整。若移除整轮消息，仍要在新视图中明确 B 待核对，恢复过程依第 4 节处理。

几个出处里写明的做法：

- **API 侧的清理**。Claude API 的 context editing 提供 `clear_tool_uses_20250919` 策略：上下文超过阈值时，按时间顺序清掉最旧的工具结果，每个换成一段占位文本，告诉模型它被删了。默认 `trigger` 是 100,000 输入 token，`keep` 是最近 3 次工具调用；`exclude_tools` 列出永远不清的工具；`clear_tool_inputs` 设为 true 时连调用参数一起清。这个清理在服务端做，客户端保留完整、未改动的历史。
- **API 侧的摘要**。阈值压缩和按需压缩对已摘要消息的处理不同。先根据所用接口确认摘要有效，再决定怎样组织下一次请求。
- **Claude Code 的压缩示例**。Anthropic 在[上下文工程文章](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)中描述过一版实现，把架构决策、未解决的问题和实现细节压进摘要，重新提供最近访问的五个文件。这个数量只描述该案例。若日历文件排在第六位，业务正确性就要靠版本化引用和按需重读来维持。
- **调摘要 prompt**。Anthropic 建议在复杂轨迹上先把召回做满，再提精确度。原因是两种错误代价不对称：漏了关键信息，后面要多花很多步才能补回，甚至补不回；多留一点冗余，只是多花一些 token。
- **长期规则放在哪**。Claude Agent SDK 文档提醒：压缩会把早期消息换成摘要，开头的具体指令可能保不住。长期规则应该放在每次请求都会重新注入的项目说明文件里，不要只写在第一条消息里。SDK 提供 `PreCompact` hook，可以在压缩前把完整轨迹存档。

#### 何时可以替换上下文中的原消息

以下两种 Claude API 接口按 2026 年 12 月 17 日的官方说明列出。消息列表是发送给模型的视图，原始事件及未决操作另存于业务系统。

| 接口 | 触发条件 | 获得有效摘要后怎样继续 |
|---|---|---|
| [阈值压缩](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)，`compact-2026-01-12` | `compact_20260112` 默认在 150,000 输入 token 时触发，下限 50,000 | 可把返回的内容块接在原消息后，服务端忽略有效压缩块之前的消息 |
| [按需压缩](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)，`compact-2026-09-04` | 单独请求 `compaction`，类型为 `summarize` | 先确认返回唯一 `compaction` 块的 `content` 和 `signature`，再确认 `stop_reason` 为 `compaction`；在列表开头原样保留该签名块，移除已摘要的消息，后续消息按原顺序接上。携带摘要块的请求仍需对应的 beta 请求头 |

阈值压缩的 `instructions` 会替换默认摘要提示。开启 `pause_after_compaction` 后，即使服务没有生成摘要，请求也可能暂停。先找到 `compaction` 块并检查 `content`，再根据停止原因处理后续动作。

| 返回情况 | 如何处理历史 |
|---|---|
| `stop_reason` 为 `compaction`，内容为空 | 没有可用摘要。保留原消息和未决操作，检查摘要生成是否尝试调用工具 |
| `stop_reason` 为 `refusal`，内容为空 | 安全机制阻止了摘要生成。保留历史，检查可用的 `stop_details`，不要用空块开启新会话 |
| 压缩块包含有效摘要 | 按接口规则继续，保留压缩期间新增的消息，不重复拼入已摘要的旧内容 |

按需压缩同样需要检查摘要是否有效。最后一轮助手消息若以尚未返回结果的工具调用结束，应先回传工具结果，再请求按需压缩。两种接口不能在一次请求里混用 `compaction` 和 `context_management`。

**保留最近几轮的原文。** Anthropic 的 [Compaction that keeps recent turns](https://platform.claude.com/docs/en/build-with-claude/compaction-keep-recent-turns)（2026-12-26 查阅）由客户端决定切分点。按需接口会摘要收到的全部消息，没有指定保留轮数的参数。要保留最近两轮，就只提交更早的前缀。切分点两侧都不能留下跨界的工具调用与结果；一条助手消息中有多个调用时，要等整组闭合，或把切分点移到这条消息之前。

后台压缩时，记下会话分支、前缀版本和切分位置。设发起压缩时历史是 `P + R`，其中 `R` 是主动保留的原文；等待期间又追加了 `N`。确认当前分支仍以同一版本的 `P` 开头后，只替换 `P`，得到 `签名摘要 + R + N`。原文中的思考块和工具结果都保持原序。若用户编辑了前缀、切换分支，或另一份摘要已覆盖它，应丢弃过期结果。用发起请求时的快照覆盖整段历史会丢掉 `N`；把当前完整历史接在摘要后又会重复 `P`。

以下离线实验演示没有预留原文时的特例。压缩只覆盖 `prefix`，`tail` 在生成摘要时才到达。示例用字符串代替完整的消息，省略实际的 API 请求与签名校验。

```python
def history(prefix, tail, block, mode, stop_reason):
    if not block or not block.get('content'):
        return prefix + tail
    if mode == 'threshold':
        return prefix + [block] + tail
    if mode == 'on_demand' and stop_reason == 'compaction' and block.get('signature'):
        return [block] + tail
    return prefix + tail


before, after = ['读取构建 17 的日志', '超时原因待核对'], ['先检查网络配置']
summary = {'content': '构建 17 超时原因待核对', 'signature': 'demo'}
for reason in ('compaction', 'refusal'):
    assert history(before, after, {'content': None}, 'threshold', reason) == before + after
assert history(before, after, None, 'threshold', 'end_turn') == before + after
assert history(before, after, {'content': '摘要'}, 'threshold', 'end_turn') == before + [{'content': '摘要'}] + after
assert history(before, after, summary, 'on_demand', 'compaction') == [summary] + after
assert history(before, after, None, 'on_demand', 'max_tokens') == before + after
```

按需压缩的常见错误可以从下一次请求中区分。若签名块之前还有旧消息，请求会因位置不正确而被拒绝。若把旧消息留在签名块之后，请求可能正常返回，但模型会再次读到已经摘要的内容。若后续请求遗漏签名块，模型也可能正常回复，却失去摘要中的信息。测试时除了检查响应状态，还应验证下一次请求恰好携带一个原样签名块，后面只保留压缩期间新到的消息。

### 3.2 对正确性的影响：丢的是哪类信息

四种手段丢的东西不同，坏掉的方式也不同。

| 丢了什么 | 典型来源 | 现象 |
|---|---|---|
| 失败过的路径和原因 | 摘要只写“已完成” | 重复尝试已经失败的方案，步数变多，通过率可能不变（第 6 节代码） |
| 用户原话里的硬约束 | 摘要把约束“改写”成更宽松的说法 | 输出格式不对、越过了用户说的范围 |
| 还没确认结果的副作用 | 摘要写成“已提交” | 恢复后重复提交，或者以为提交了其实没有 |
| 精确的标识符 | 摘要里把 ID、路径、版本号写成概称 | 后续工具调用参数错误，要重新查 |
| 旧工具结果的具体数字 | 清理 | 模型需要时会重新调工具，多花一步；如果它没意识到被清了，可能凭印象编 |

所以有一张“不能压掉”的清单：

- 任务目标和用户原话里的硬约束；
- 权限边界和输出格式要求；
- 失败过的路径和失败原因。Manus 的经验是把走错的路留在上下文里：抹掉失败就抹掉了证据，模型看到失败的动作，会降低重复同样动作的倾向；
- 未完成的步骤和还没确认结果的副作用；
- 已经引用过的来源编号、文件路径、ID。

摘要格式要固定，例如“目标 / 约束 / 已完成 / 失败过的 / 待办 / 产物引用”，方便逐项检查（第 6 节）。

### 3.3 实现：几种策略的 token 曲线

下面按第 2.2 节的模型模拟 300 步，比较五种策略。每次调用的上下文表示成片段列表，同时算两个量：累计输入 token，以及按 Anthropic 5 分钟缓存价（w = 1.25、ρ = 0.1）算的带缓存成本。

- `none`：不压缩；
- `clear`：每步都把第 K 步以前的工具结果换成占位符（K = 3）；
- `clear_batch`：攒够 20 个旧结果再一次清掉，对应 API 里 `clear_at_least` 的思路；
- `offload`：结果原文进文件，上下文只留 60 token 的引用；
- `summary`：超过 T = 100K 就把历史换成 4K 的摘要；
- `clear+summary`：两者叠加。

```python
# 上下文长度随步数的增长，以及几种压缩策略的 token 曲线和带缓存的成本
P, U = 8_000, 500        # 固定前缀（工具定义 + 系统提示）、用户任务描述
a, r = 300, 2_500        # 每步模型输出（含工具调用参数）、每步工具结果
g = a + r                # 不压缩时每步新增
n, W = 300, 200_000      # 步数、窗口（不压缩的曲线超窗后只作理论对照）
K, ph = 3, 20            # 清理：保留最近 K 个工具结果，旧的换成 ph token 的占位符
M = 20                   # 批量清理：攒够 M 个可清理的旧结果才一次清掉（对应 clear_at_least）
ref = 60                 # 外置：结果原文写进文件，上下文里只留路径和一行摘要
T, s = 100_000, 4_000    # 摘要：上下文超过 T 就把历史换成 s token 的摘要


def run(policy):
    """返回每次模型调用的上下文（片段列表），片段 = (名字, token 数)。"""
    hist, summary, n_compact, ctxs = [], None, 0, []
    for k in range(1, n + 1):
        def view():
            head = [("prefix", P + U)] + ([summary] if summary else [])
            return head + [seg for step in hist for seg in step]
        ctx = view()
        if policy in ("summary", "clear+summary") and sum(x for _, x in ctx) > T:
            summary, hist, n_compact = (f"summary{k}", s), [], n_compact + 1
            ctx = view()
        ctxs.append(ctx)
        res = (f"r{k}", ref) if policy == "offload" else (f"r{k}", r)
        hist.append([(f"a{k}", a), res])
        old = [st for st in hist[:-K] if st[1][1] == r]       # 还没清理的旧结果
        if policy in ("clear", "clear+summary") or (policy == "clear_batch" and len(old) >= M):
            for st in old:
                st[1] = (st[1][0] + "-cleared", ph)
    return ctxs, n_compact


def length(ctx):
    return sum(x for _, x in ctx)


def cached_cost(ctxs, write=1.25, read=0.1):
    """断点放在末尾：和上一次请求相同的前缀按读价，其余按 5 分钟写价。单位：基础输入价。"""
    cost, prev = 0.0, []
    for ctx in ctxs:
        hit = 0
        for x, y in zip(ctx, prev):
            if x != y:
                break
            hit += x[1]
        cost += read * hit + write * (length(ctx) - hit)
        prev = ctx
    return cost


policies = ["none", "clear", "clear_batch", "offload", "summary", "clear+summary"]
R = {p: run(p) for p in policies}
L = {p: [length(c) for c in R[p][0]] for p in policies}
S = {p: sum(L[p]) for p in policies}                          # 累计输入 token
C = {p: cached_cost(R[p][0]) for p in policies}
for p in policies:
    print(f"{p:14s} 第80步 {L[p][79]:>8,}  峰值 {max(L[p]):>8,}  累计 {S[p]:>12,}"
          f"  带缓存成本 {C[p]:>12,.0f}  摘要 {R[p][1]} 次")

# 1) 不压缩：C_k = P+U+(k-1)g，累计 S_n = n(P+U) + g·n(n-1)/2，平方量级
assert all(L["none"][k - 1] == P + U + (k - 1) * g for k in range(1, n + 1))
assert S["none"] == n * (P + U) + g * n * (n - 1) // 2 == 128_130_000
k_star = next(k for k, c in enumerate(L["none"], 1) if c > W)  # 第一次超窗
assert k_star == (W - P - U) // g + 2 == 70
# 恰好装满仍可调用。把预算调到恰好容纳 68 个增量，再减 1 做边界对照。
exact = P + U + 68 * g
for limit, expected in [(exact, 70), (exact - 1, 69), (P + U, 2)]:
    observed = next(k for k, size in enumerate(L["none"], 1) if size > limit)
    assert observed == (limit - P - U) // g + 2 == expected

# 不压缩、带缓存：第 1 次全写，之后每次读上一请求的全部（0.1 倍）、写新增的 g（1.25 倍）
# 总成本 = 1.25(P+U) + 0.1·(S_n − C_n) + 1.25·g·(n−1)，平方项还在，只是乘了 0.1
assert abs(C["none"] - (1.25 * (P + U) + 0.1 * (S["none"] - L["none"][-1])
                        + 1.25 * g * (n - 1))) < 1e-6

# 2) 清理和外置只降斜率：K 步以后每步只涨 a + ph（或 a + ref），还是线性增长
assert all(L["clear"][k] - L["clear"][k - 1] == a + ph for k in range(K + 1, n))
assert all(L["offload"][k] - L["offload"][k - 1] == a + ref for k in range(1, n))
assert max(L["clear"]) > T                                    # 300 步时清理一项不够用

# 3) 摘要：锯齿形，峰值不超过 T，周期 floor((T-P-U-s)/g) + 1 = 32 步
assert max(L["summary"]) <= T and (T - P - U - s) // g + 1 == 32 and R["summary"][1] == 9
assert R["clear+summary"][1] == 1                             # 先清理，摘要从 9 次降到 1 次

# 4) 不算缓存时，清理把累计输入降到约 15%
assert 0.14 < S["clear"] / S["none"] < 0.16

# 5) 算上缓存，结论会变：逐步清理每步都改写第 k−K 步那一段，它之后的内容每步都要重写缓存
assert S["clear"] < S["clear_batch"]          # 按 token 数，逐步清理更省
assert C["clear_batch"] < C["clear"]          # 按带缓存的成本，批量清理更省
# 只追加的两种（外置、摘要）带缓存最便宜；每步都改历史的（逐步清理）最贵
assert C["offload"] < C["summary"] < C["clear_batch"] < C["clear"] < C["none"]
assert C["summary"] < C["clear+summary"]      # 叠加逐步清理后，缓存账反而变差
print(f"带缓存：逐步清理 / 批量清理 = {C['clear'] / C['clear_batch']:.2f} 倍")
assert 1.2 < C["clear"] / C["clear_batch"] < 1.35

```

输出（截取）：

| 策略 | 第 80 步上下文 | 300 步内峰值 | 累计输入 | 带缓存成本（基础价 × token） | 摘要次数 |
|---|---|---|---|---|---|
| none | 229,700 | 845,700 | 128,130,000 | 13,785,555 | 0 |
| clear | 41,220 | 111,620 | 19,119,120 | 4,797,515 | 0 |
| clear_batch | 80,900 | 153,300 | 26,053,200 | 3,766,245 | 0 |
| offload | 36,940 | 116,140 | 18,696,000 | 2,003,161 | 0 |
| summary | 51,700 | 99,300 | 16,360,800 | 2,621,055 | 9 |
| clear+summary | 41,220 | 99,780 | 16,138,320 | 4,474,963 | 1 |

从这张表能读出四件事：

1. **清理和外置只降斜率**。斜率从 2,800 降到 320 或 360，曲线仍是直线往上。300 步时清理一项已经到了 11 万，再长的任务迟早要摘要或重置。
2. **摘要把曲线变成锯齿**。长度卡在 T 以下，周期是 ⌊(T − P − U − s)/g⌋ + 1 = 32 步。先清理再摘要，300 步里只摘要 1 次，有损操作的次数从 9 次降到 1 次。
3. **只数 token，逐步清理比批量清理省；算上缓存，结论反过来**。逐步清理每步都改写第 k − K 步那个工具结果，它后面的内容每步都要按写价重写缓存。批量清理每 20 步才改写一次，累计 token 多了 36%，带缓存成本却只有逐步清理的 1/1.27。外置和摘要两种在两次改写之间都只追加，带缓存最便宜。叠加了逐步清理的 `clear+summary` 累计 token 最少，带缓存成本却比单做摘要高 70%。
4. **压缩策略要同时看两本账**。只看上下文长度选出来的方案，上线后账单可能更高。第 5.4 节把“一次清理多久回本”写成公式。

这里的模型做了简化：每步 a、r 固定；摘要本身那次模型调用的成本没算；缓存不过期。结论的方向不依赖这些简化，具体数字要用你自己的 a、r 分布重算。

### 3.4 压缩还是重置，阈值怎么定

**压缩和重置怎么选**。Anthropic 的 Harness 设计文章说：压缩保留了连续性，但没给 Agent 一张白纸。有的模型接近上下文上限时会提前收工（context anxiety），压缩解决不了，要靠重置加结构化交接。作者在较早的模型上用重置解决了这个问题，换到更新的模型后去掉了重置，改用 SDK 的自动压缩。哪种合适取决于模型，要测。

可以按任务的形状粗分：

| 情况 | 选择 | 理由 |
|---|---|---|
| 同一阶段、后面还要用到前面的细节 | 摘要，保留最近几轮原文 | 连续性重要 |
| 进入新阶段，前一阶段的过程不再需要 | 重置，写交接文件 | 交接文件比摘要更可检查 |
| 模型在接近上限时提前收工 | 重置 | 摘要后上下文仍然“很满” |
| 工具结果占大头 | 先清理或外置 | 能找回，不必动摘要 |

**阈值**：设软、硬两个。软阈值触发摘要；硬阈值触发重置，并给本步的输出和工具结果留出余量。阈值按评测里质量开始下降的拐点定，不按窗口百分比定。换一个更大窗口的模型，拐点不一定跟着后移。

阈值也不是越低越好。第 3.3 节的表说明，摘要和清理每做一次都要重写缓存。阈值太低，压缩次数变多，省下的 token 可能被缓存写入吃掉。

## 4 Event Log、Checkpoint 与 Resume

### 4.1 问题：上下文不能是唯一的状态

一次提交操作发出后，进程在收到回执前退出。恢复时，即使摘要完整保留了“准备提交”四个字，也无法判断外部系统是否已经受理。反过来，如果已经保存了回执，模型不必在每轮输入里重复读取整份结果。

可以借用事件溯源（Event Sourcing）的做法：把状态变化按顺序写入日志，需要某时刻的状态时，依次应用截至该时刻的事件。模型输入只选本轮决策需要的部分。下表假设日志完整，检查点可以从日志重建。

| 概念 | 是什么 | 特点 |
|---|---|---|
| Event Log | 用户、模型、工具、审批、系统事件按顺序追加的记录 | 只追加不修改，是事实来源 |
| 工作状态 | 对日志做折叠（reduce）得到的结构化状态：目标、步骤号、已完成的副作用、进行中的调用 | 是日志的函数，可以随时重算 |
| Checkpoint | 某个日志位置上的工作状态快照 | 只为加速，和全量折叠的结果必须一致 |
| Resume | 最近的 Checkpoint 加上之后的日志，折叠出工作状态，再继续 | 继续之前处理结果未知的调用 |
| Context | 下一次模型调用实际看到的内容 | 从日志和工作状态装配出来的视图 |

写成式子：

```text
state_t  = fold(apply, EMPTY, log[0:t])
         = fold(apply, snapshot[j], log[j:t])        （j ≤ t 是最近的 Checkpoint 位置）
context_t = view(log[0:t], state_t, 压缩策略)
```

等式要求 `snapshot[j]` 恰好覆盖 `log[0:j]`，并使用相同的事件解释规则。若旧事件只保存文件引用，还要保证对应版本可读。日志已被截断时，截断点之前的状态可能只剩一份快照，此时检查点本身也必须可靠保存。

不同系统的“恢复”承诺不同。[pi](../../../practice/harness/pi.md) 按当前分支构造会话历史，切换分支不会恢复工作目录。[DeepSeek Harness](../../../practice/harness/deepseek-harness.md) 可以补齐被中断的工具调用记录，但补上的错误结果无法证明外部提交失败。前者需要单独核对文件版本，后者需要查询外部系统的受理状态。

重建状态也不保证模型再次采样出相同的动作。要复查原轨迹，应读取当时记录的输出；重新调用模型属于另一次实验，见 [Trace 与回放](../../services/tracing-replay/README.md)。

### 4.2 重放和副作用：为什么恢复时不能重新执行

Fowler 在同一篇文章里指出了重放的陷阱：如果事件会触发发往外部系统的消息，重放时就会出错，因为外部系统分不清真实处理和重放。他的办法是把外部系统包一层网关（Gateway），重建状态时关掉网关，由网关决定是否真的发出去，领域逻辑本身不变。

Agent 的恢复有同样的结构，还多了两个麻烦：

1. **模型输出不确定**。重新调用模型，第 7 步可能选了另一个工具。所以模型输出本身也是事件，要写进日志。恢复时如果日志里已经有第 7 步的模型输出，直接用它，不重新采样。
2. **外部调用可能做了一半**。进程可以死在三个位置：

| 崩溃位置 | 日志里有什么 | 外部世界 | 恢复时怎么做 |
|---|---|---|---|
| 写调用意图之前 | 只有模型输出 | 没动 | 按模型输出正常执行这一步 |
| 写了意图，调外部之前 | 意图 | 没动 | 结果未知，按下方规则核对或去重重试 |
| 外部生效后，结果写回之前 | 意图 | 已生效 | 结果未知：先查，查到就补记结果，不再执行 |

第二、三行在日志里看起来完全一样，Harness 分不出来。所以凡是“有意图没结果”的调用，都按结果未知处理：

- 下游保证去重且仍在有效期内，重试同一操作时复用原键和原参数。键可以是首次生成并随意图持久化的 UUID。详见 [工具调用的幂等键](../../tools/tool-orchestration/README.md#65-幂等键)。
- 有查询接口时，查到最终结果就补记。查不到可能是原请求仍在排队，或查询副本尚未更新。只有确认原请求没有生效、以后也不会再生效时，才可在重新校验权限后安全重发不支持去重的操作。
- 两者都没有，交给人确认，不盲目重做。

读操作若要求最新状态，可重读并记录新版本。若任务要求同一快照，按原版本读，版本已不可用时将依赖它的结论标为待核。

**回执丢失实验**。在仓库根目录运行 [job_recovery.py](job_recovery.py)，观察同一份本地日志对应的两种下游状态。实验只用 Python 标准库。调用方把意图写入临时数据库，构建服务在独立的 SQLite 连接中保存任务。恢复时重新打开调用方数据库，只有原操作键和目标提交可用。

```bash
python3 kb/domains/context/context-compaction/job_recovery.py
```

| 恢复方法 | 请求未送到 | 服务已创建任务，调用方未收到回执 |
|---|---|---|
| 按键查询 | 未查到，保持待确认 | 找回任务 1，服务端共 1 个任务 |
| 原键重试 | 创建任务 1 | 取回任务 1，服务端共 1 个任务 |
| 换键重试 | 创建任务 1 | 新建任务 2，服务端共 2 个任务 |

换键重试是反例。下游以操作键区分两次请求，目标提交相同也会创建两个任务。实验假设服务端一直保留去重记录，按键核对目标提交，并在同一事务中检查参数与创建任务。它只模拟单个客户端顺序恢复，没有模拟并发、网络延迟和去重记录过期。任务编号只证明服务接收了请求，构建是否通过仍需查看运行结果。

**LangGraph 里的对应物**。LangGraph 的 checkpointer 按 `thread_id` 存图状态的快照，用于人工介入、回到历史状态和故障恢复。几条和恢复直接相关的规则（以当前文档为准）：

- 同一个 super-step 里有节点失败时，其他已经成功的节点的写入会作为 pending writes 存下，恢复时不再重跑它们。
- 持久化有三种模式：`exit` 只在图执行退出时持久化，中途崩溃无法恢复；`async` 在下一步执行时异步写，崩溃时有小概率没写上；`sync` 在下一步开始前同步写完。
- 从 `interrupt()` 恢复时，节点从头重新执行，不是从 `interrupt()` 那一行接着跑。文档因此要求 `interrupt()` 之前的副作用要幂等，或者放到 `interrupt()` 之后，或者拆成单独的节点；长时间暂停后，执行写操作前要重新读外部状态。
- 内存版 saver 进程重启就丢，生产要用数据库版本；长对话的快照会不断累积，要设保留策略。

Claude Agent SDK 按 `session_id` 恢复或分叉会话，可以把会话轨迹同步到自己的存储，让另一台主机恢复。

### 4.3 实现：事件日志、重建与崩溃恢复

下面的模拟有一个四步的编程任务：读两个文件、创建合并请求、在合并请求上发一条评论。`create_pr` 支持幂等键；`post_comment` 不去重，只能按 token 查询。模拟假设只有一个执行进程，调用同步完成，查询能立即看见所有已生效的操作，崩溃后没有仍在途的请求。在这些条件下，查不到评论才足以证明可以重发。代码做四件事：

1. `apply` 是纯函数，工作状态只由日志折叠得到；每 4 个事件打一次 Checkpoint。
2. `Faults` 在每个“边界”计数：写日志前、调外部前、外部生效后。依次在每个边界杀一次进程，再恢复。
3. 每次恢复后 assert：工作状态、日志、装配出的上下文都和不崩溃的参照运行一致；合并请求和评论各恰好一个；重建状态的过程不调外部。
4. 反例：恢复时不先查询就重做 `post_comment`，评论发了两次。

```python
import copy
import json


class Crash(Exception):
    pass


class Faults:
    """在第 crash_at 个“边界”处抛出 Crash，模拟进程被杀。边界见 append 和 call。"""
    def __init__(self, crash_at=None):
        self.n, self.crash_at = 0, crash_at

    def tick(self):
        self.n += 1
        if self.n == self.crash_at:
            raise Crash(self.n)


class Disk:
    """持久化存储：崩溃后还在。log 只追加；snapshots 是 Checkpoint，键是它覆盖到的日志长度。"""
    def __init__(self):
        self.log, self.snapshots = [], {}


class World:
    """外部系统。create_pr 支持幂等键；post_comment 不去重，但能按客户端 token 查询。"""
    def __init__(self):
        self.prs, self.comments, self.by_key, self.calls = {}, [], {}, 0

    def create_pr(self, key, title):
        self.calls += 1
        if key not in self.by_key:
            pid = f"PR-{len(self.prs) + 1}"
            self.prs[pid], self.by_key[key] = title, pid
        return self.by_key[key]

    def post_comment(self, key, pr, text):
        self.calls += 1
        cid = f"C-{len(self.comments) + 1}"
        self.comments.append((key, pr, text, cid))
        return cid

    def query(self, key):
        if key in self.by_key:
            return self.by_key[key]
        return next((c[3] for c in self.comments if c[0] == key), None)


FILES = {"spec.md": "需求：给 /health 加超时", "main.py": "def health(): ..."}
SIDE_EFFECT = {"create_pr", "post_comment"}
TASK = "task-42"


def apply(state, ev):
    """纯函数 reducer：状态只由日志折叠得到，不碰外部世界。"""
    s = copy.deepcopy(state)
    t = ev["type"]
    if t == "user":
        s["goal"] = ev["text"]
    elif t == "model":
        s["pending"] = ev["action"]           # 模型已经决定、还没执行的动作
    elif t == "intent":
        s["pending"] = None
        s["inflight"][ev["key"]] = {"tool": ev["tool"], "args": ev["args"]}
    elif t == "result":
        it = s["inflight"].pop(ev["key"])
        if it["tool"] == "read_file":
            s["read"].append(it["args"]["path"])
        elif it["tool"] == "create_pr":
            s["pr"] = ev["result"]
        elif it["tool"] == "post_comment":
            s["comment"] = ev["result"]
        s["step"] += 1
    elif t == "finish":
        s["pending"], s["done"] = None, True
    return s                                   # "resumed" 不改工作状态


EMPTY = {"goal": None, "step": 0, "read": [], "pr": None, "comment": None,
         "inflight": {}, "pending": None, "done": False}


def fold(events, state=EMPTY):
    for e in events:
        state = apply(state, e)
    return state


def rebuild(disk):
    """Resume 的第一步：最近的 Checkpoint + 之后的日志。"""
    seq = max([q for q in disk.snapshots if q <= len(disk.log)], default=0)
    base = disk.snapshots.get(seq, EMPTY)
    return fold([json.loads(x) for x in disk.log[seq:]], base)


def decide(state):
    """模型的桩：按工作状态决定下一步。真实模型不确定，所以它的输出也要进日志。"""
    plan = [("read_file", {"path": "spec.md"}), ("read_file", {"path": "main.py"}),
            ("create_pr", {"title": "health 超时"}),
            ("post_comment", {"pr": state["pr"], "text": "已加 5s 超时"}),
            ("finish", {})]
    tool, args = plan[state["step"]]
    return {"tool": tool, "args": args}


def run(disk, world, faults, query_before_redo=True):
    def append(ev):
        faults.tick()                          # 边界 1：写日志之前崩
        disk.log.append(json.dumps(ev, ensure_ascii=False))
        if len(disk.log) % 4 == 0:             # 每 4 个事件打一次 Checkpoint
            disk.snapshots[len(disk.log)] = rebuild(disk)

    def call(key, it):
        faults.tick()                          # 边界 2：已写意图、还没调外部
        if it["tool"] == "read_file":
            r = FILES[it["args"]["path"]]
        else:
            r = getattr(world, it["tool"])(key, **it["args"])
        faults.tick()                          # 边界 3：外部已生效、结果还没记
        return r

    state = rebuild(disk)
    if disk.log:
        append({"type": "resumed"})
    for key, it in list(state["inflight"].items()):     # 结果未知的调用
        r = world.query(key) if (it["tool"] in SIDE_EFFECT and query_before_redo) else None
        if r is None:
            r = call(key, it)                   # 本模拟中查询无延迟，也没有在途旧请求
        ev = {"type": "result", "key": key, "result": r}
        append(ev)
        state = apply(state, ev)
    if state["goal"] is None:
        ev = {"type": "user", "text": "给 /health 加超时并提 PR"}
        append(ev)
        state = apply(state, ev)
    while not state["done"]:
        action = state["pending"]               # 日志里已有模型输出：直接用，不重新采样
        if action is None:
            action = decide(state)
            ev = {"type": "model", "step": state["step"], "action": action}
            append(ev)
            state = apply(state, ev)
        if action["tool"] == "finish":
            append({"type": "finish"})
            state = apply(state, {"type": "finish"})
            break
        key = f"{TASK}:{state['step']}"         # 幂等键 = Task ID + 步骤编号
        ev = {"type": "intent", "key": key, **action}
        append(ev)
        state = apply(state, ev)
        ev = {"type": "result", "key": key, "result": call(key, action)}
        append(ev)
        state = apply(state, ev)
    return state


def build_context(log, keep_results=None):
    """上下文是日志的视图。keep_results=K 时只展开最近 K 个工具结果，其余换成占位符。"""
    evs = [json.loads(x) for x in log]
    res_idx = [i for i, e in enumerate(evs) if e["type"] == "result"]
    keep = set(res_idx if keep_results is None else res_idx[-keep_results:])
    out = []
    for i, e in enumerate(evs):
        if e["type"] == "user":
            out.append(f"user: {e['text']}")
        elif e["type"] == "intent":
            out.append(f"call {e['tool']}({e['args']})")
        elif e["type"] == "result":
            out.append(f"result: {e['result']}" if i in keep else "result: [已清理，原文在日志]")
    return out


strip = lambda log: [x for x in log if json.loads(x)["type"] != "resumed"]

# 参照：不崩溃跑一遍
ref_disk, ref_world, f0 = Disk(), World(), Faults()
ref_state = run(ref_disk, ref_world, f0)
N = f0.n                                        # 一次完整运行经过的边界数
assert ref_state["done"] and ref_state["pr"] == "PR-1" and len(ref_world.comments) == 1

# 在每一个边界崩一次，再恢复
for k in range(1, N + 1):
    disk, world = Disk(), World()
    try:
        run(disk, world, Faults(k))
        raise AssertionError("应该崩溃")
    except Crash:
        pass
    calls_before = world.calls
    rebuild(disk)
    assert world.calls == calls_before          # 重建状态只读日志，不调外部
    state = run(disk, world, Faults())          # Resume
    assert state == ref_state                   # 工作状态一致
    assert strip(disk.log) == ref_disk.log      # 事件日志逐条一致（除恢复标记）
    assert world.prs == ref_world.prs and len(world.comments) == 1   # 副作用恰好一次
    assert build_context(disk.log) == build_context(ref_disk.log)    # 装配出的上下文一致
    assert rebuild(disk) == fold([json.loads(x) for x in disk.log])  # Checkpoint 和全量折叠一致
print(f"{N} 个崩溃点全部恢复一致")

# 反例：恢复时不先查询，直接重做结果未知的 post_comment
def first_crash_after_comment():
    for k in range(1, N + 1):
        d, w = Disk(), World()
        try:
            run(d, w, Faults(k))
        except Crash:
            st = rebuild(d)
            if len(w.comments) == 1 and any(i["tool"] == "post_comment" for i in st["inflight"].values()):
                return k
k = first_crash_after_comment()
d, w = Disk(), World()
try:
    run(d, w, Faults(k))
except Crash:
    pass
run(d, w, Faults(), query_before_redo=False)
assert len(w.comments) == 2                     # 评论发了两次：这就是不查就重做的后果

# 压缩只改视图：清理旧工具结果后上下文变短，日志一条没少
full, cleared = build_context(ref_disk.log), build_context(ref_disk.log, keep_results=1)
assert len(" ".join(cleared)) < len(" ".join(full))
assert FILES["spec.md"] in " ".join(full) and FILES["spec.md"] not in " ".join(cleared)
assert len(ref_disk.log) == len(strip(ref_disk.log))   # 压缩不写日志、不删日志
```

输出是“23 个崩溃点全部恢复一致”。这段代码里有几处设计，每一处去掉都会让某个 assert 失败：

- **模型输出进日志，恢复时不重新采样**。如果不把 `model` 事件折叠进状态，崩在“模型输出已写、意图未写”时，恢复后会再调一次模型，日志里多出一条 `model` 事件，“日志一致”的 assert 在 23 个崩溃点里有 5 个失败。真实模型每次可能选不同的动作，这个问题只会更严重。
- **先写意图，再调外部**。意图是“结果未知”的唯一证据。先调外部再写日志，崩在中间时日志里什么都没有，恢复后会当作没做过，直接再执行一遍。这和数据库的预写日志（WAL）是同一个道理。
- **结果未知时先查**。反例那段把 `query_before_redo` 关掉，`post_comment` 就发了两次。`create_pr` 不受影响，因为它带幂等键，重做也只生效一次。
- **Checkpoint 只是缓存**。每次都 assert 快照加尾部日志的折叠结果，和从头折叠的结果相同。快照和日志不一致时，以日志为准。

### 4.4 恢复流程

把上面的代码抽成步骤：

```text
resume(task_id):
    state = load_checkpoint(task_id)            # 最近的快照
    for e in log_after(state.checkpoint_seq):   # 只折叠日志，不重新执行任何调用
        state = apply(state, e)
    append(log, "resumed")                      # 恢复本身也是事件，方便审计
    verify_environment(state)                   # 先核对权限、资源版本和任务有效期
    for call in list(state.inflight):           # 在途集合会随着状态更新而变化
        if call.has_side_effect:
            r = query_if_supported(call)        # 查询接口与幂等写是两种能力
            if not is_terminal(r):
                if still_processing(r):
                    return pause_for_reconciliation(call)
                if not (dedup_still_valid(call) or definitely_not_applied(r)):
                    return pause_for_reconciliation(call)
                r = execute_original(call)      # 保留已持久化的键、参数和作用域
        else:
            r = read_with_required_version(call)
        if not is_terminal(r):
            return pause_for_reconciliation(call)
        event = result(call, r)
        append(log, event)
        state = apply(state, event)             # 更新内存状态，清除已完成的待执行动作
    return continue_loop(state)                 # 有待执行模型输出就沿用，不重新采样
```

`verify_environment` 要查的东西：工作区和依赖还在不在；下游服务是否可用；prompt 和模型版本有没有升级，升级了要不要按新版本继续；长时间暂停后外部数据（价格、库存、权限）是否过期。

### 4.5 长任务的跨会话交接

进程崩溃是被动中断；任务太长、要分多个会话做，是主动中断。Anthropic 的长任务文章用三样东西把多个会话接起来：一个进度文件、git 提交历史、一份 JSON 功能清单。每个会话开始时先确认工作目录，读进度文件和提交记录，挑一个未完成的功能，先跑一遍基本的端到端检查再写新代码；结束时提交代码、更新进度文件，留下可以合并的干净状态。他们选 JSON 而不是 Markdown 存清单，因为模型更少不当地改写 JSON 文件。

新会话可以从提交和功能清单重建工作状态。分支指针可能变化，交接时要固定提交标识，校验这份清单对应哪次构建。若多个执行者可能同时交付，还需要[在最终存储核对执行权与输入版本](../../services/durable-jobs/README.md#1-业务批次与执行尝试)。

## 5 稳定前缀与 KV Cache 命中

### 5.1 原理：只有从头起完全相同的部分能复用

在相同模型、位置和缓存配置下，历史改写的位置决定还有多长的连续前缀能命中。改写第 200 个 token 后，普通前缀缓存最多复用前 199 个 token。若以完整的 16 token 块为单位，实际可命中的上限降至 192 个。缓存过期、淘汰或隔离规则还会进一步降低命中数。原理见[推理侧的前缀缓存](../../inference/agent-serving/README.md)。本节只计算修改历史对后续调用的影响。

### 5.2 两种实现的规则

| | Anthropic API 的 prompt caching | vLLM 自动前缀缓存 |
|---|---|---|
| 缓存单位 | 到 `cache_control` 断点为止的前缀，最多 4 个断点 | 固定大小的 KV 块，按“前缀哈希 + 本块 token”算哈希 |
| 前缀顺序 | `tools` → `system` → `messages`，某一层变了，这层和之后都失效 | 按 token 序列从头匹配 |
| 怎么找到旧条目 | 从断点往回逐块查找以前写过的条目，最多查 20 个位置 | 从第一块起逐块查哈希，第一次不命中就停 |
| 不缓存的情况 | 短于模型最小可缓存长度的前缀（按模型从 512 到 4,096 token 不等），不报错，直接不缓存 | 不满的最后一块不缓存 |
| 过期 | 默认 5 分钟，被使用时免费刷新；可选 1 小时，写入价更高 | 引用数为 0 的块进空闲队列，按 LRU 淘汰 |
| 怎么看命中 | 响应里的 `cache_read_input_tokens` 和 `cache_creation_input_tokens` | 引擎的命中指标 |

价格以 Anthropic 文档为例：5 分钟缓存的写入是基础输入价的 1.25 倍，1 小时是 2 倍；读取是 0.1 倍，部分较新的模型读取倍率更低（文档脚注列出 0.05 倍和 0.025 倍）。以上倍率查阅于 2026-11，具体模型以当时的定价表为准。

两条容易漏的细节：

- **`input_tokens` 不是全部输入**。文档写明，总输入 = `cache_read_input_tokens` + `cache_creation_input_tokens` + `input_tokens`，其中 `input_tokens` 只是最后一个断点之后的部分。只看 `input_tokens` 统计用量会严重低估。成本统计口径见 [Trace 与回放](../../services/tracing-replay/README.md)。
- **20 个位置的回看窗口**。断点每次往回最多查 20 个块。对话一次增长 20 个块以上（例如一轮里多段文本和图片交替），上一次写入的条目会落在窗口外，命中为 0。文档的建议是在更靠前的位置预先加第二个断点。

### 5.3 实现：三种操作对命中率的影响

下面按 vLLM 的规则模拟（块大小 16，只缓存满块，块哈希串着前一块的哈希）。一个 40 步的会话：12 个工具定义共 1,800 token，系统提示 1,000 token，每步追加用户消息、模型输出和工具结果。比较六种情况：

- `baseline`：只追加；
- `ts_at_end`：每轮把当前时间写进最新的用户消息；
- `ts_in_system`：每轮把当前时间写在系统提示开头；
- `tool_shuffle`：每轮按“相关度”重排工具；
- `tool_added`：第 20 步追加一个工具；
- `compact`：每 10 步把历史换成一段摘要。

```python
import random

B = 16                                   # 块大小（vLLM 风格：只缓存写满的块，块哈希串着前一块）
N_TOOLS, TOOL_LEN, SYS_LEN = 12, 150, 1_000
A, R, PH, STEPS = 300, 400, 20, 40       # 每步模型输出、工具结果、占位符长度、步数


def seg(tag, n):
    return [f"{tag}.{i}" for i in range(n)]


TOOLS = [seg(f"tool{t}", TOOL_LEN) for t in range(N_TOOLS)]
SYSTEM = seg("sys", SYS_LEN)


class PrefixCache:
    def __init__(self):
        self.blocks = set()

    def lookup_and_insert(self, toks):
        """返回命中的 token 数（从开头起连续命中的满块），再把本请求的满块写进缓存。"""
        h, hit, missed = 0, 0, False
        for i in range(0, len(toks) // B * B, B):
            h = hash((h, tuple(toks[i:i + B])))
            if not missed and h in self.blocks:
                hit += B
            else:
                missed = True
                self.blocks.add(h)
        return hit


def session(scenario, seed=0):
    """模拟一个 Agent 会话，返回每次请求的 (总长度, 命中长度)。"""
    rng, cache, hist, out = random.Random(seed), PrefixCache(), [], []
    tools = list(TOOLS)
    for k in range(STEPS):
        if scenario == "tool_shuffle":
            rng.shuffle(tools)                               # 每次按“相关度”重排工具
        if scenario == "tool_added" and k == STEPS // 2:
            tools = tools + [seg("tool_new", TOOL_LEN)]      # 中途追加一个工具
        if scenario == "compact" and k > 0 and k % 10 == 0:
            hist = [seg(f"summary{k}", 800)]                 # 历史整体换成摘要
        system = SYSTEM
        if scenario == "ts_in_system":
            system = seg(f"now{k}", 8) + SYSTEM              # 系统提示开头写“当前时间”
        new = seg(f"user{k}", 40)
        if scenario == "ts_at_end":
            new = new + seg(f"now{k}", 8)                    # 时间放进本轮的最新消息
        hist.append(new)
        toks = [t for x in tools for t in x] + system + [t for x in hist for t in x]
        out.append((len(toks), cache.lookup_and_insert(toks)))
        hist.append(seg(f"model{k}", A))                     # 模型输出和工具结果追加到历史
        hist.append(seg(f"result{k}", R))
    return out


def hit_rate(out):
    return sum(h for _, h in out) / sum(L for L, _ in out)


def cost_ratio(out, write=1.25, read=0.1):
    """缓存断点放在末尾时的输入成本 / 不开缓存的成本：命中部分按读价，其余按写价。"""
    return sum(read * h + write * (L - h) for L, h in out) / sum(L for L, _ in out)


res = {s: session(s) for s in
       ["baseline", "ts_at_end", "ts_in_system", "tool_shuffle", "tool_added", "compact"]}
for s, out in res.items():
    print(f"{s:13s} 命中率 {hit_rate(out):6.1%}  成本/不开缓存 {cost_ratio(out):.2f}")

base = res["baseline"]
# 1) 只追加时，第 k 次请求命中的正好是上一请求长度向下取整到块
assert all(h == prev // B * B for (_, h), (prev, _) in zip(base[1:], base[:-1]))
assert hit_rate(base) > 0.9
# 2) 时间戳放末尾几乎不影响；放在系统提示开头，只剩工具定义那段能命中
assert hit_rate(res["ts_at_end"]) > 0.9
tools_len = N_TOOLS * TOOL_LEN
assert all(h == tools_len // B * B for _, h in res["ts_in_system"][1:])
# 命中率从 >90% 掉到个位数，成本反而比不开缓存还高：每次都按 1.25 倍写入、几乎读不到
assert hit_rate(res["ts_in_system"]) < 0.15 and cost_ratio(res["ts_in_system"]) > 1.0
# 3) 工具每次重排：工具在最前面，整条前缀几乎全部失效
assert hit_rate(res["tool_shuffle"]) < 0.05
# 4) 中途追加工具：只有那一次请求掉到“旧工具定义”那一段，之后恢复
add = res["tool_added"]
k = STEPS // 2
assert add[k][1] == tools_len // B * B and add[k + 1][1] == add[k][0] // B * B
# 5) 压缩：压缩那一次只命中工具 + 系统提示，历史部分要重写；之后又按只追加的规律命中
comp = res["compact"]
fixed = (tools_len + SYS_LEN) // B * B
assert all(comp[j][1] == fixed for j in (10, 20, 30))
assert hit_rate(base) > hit_rate(comp)
```

输出：

| 情况 | 命中率 | 输入成本 / 不开缓存 |
|---|---|---|
| baseline | 95.4% | 0.15 |
| ts_at_end | 95.4% | 0.15 |
| ts_in_system | 10.1% | 1.13 |
| tool_shuffle | 0.7% | 1.24 |
| tool_added | 93.2% | 0.18 |
| compact | 88.1% | 0.24 |

对比表中几种改动，关键在于**第一次变化的位置，以及变化是否重复发生**。同样的 8 个时间戳 token 若每轮出现在系统提示开头，只有更早的工具定义还能复用。在这组读写价格和输入长度下，总费用比不开缓存高 13%。若时间戳随新消息追加，原历史仍能复用。

本例把工具定义放在最前面，每轮重排都可能破坏几乎整个前缀。中途只追加一次工具，则只有切换那一轮需要重写后续内容，前提是新列表此后保持稳定、缓存仍可用。工具集合如何随权限变化，见[工具编排](../../tools/tool-orchestration/README.md)。

压缩也有类似的代价。本例从历史开头改写，仍可复用工具和系统提示。若只清理靠后的旧结果，清理点之前的历史也可能命中。

### 5.4 压缩什么时候回本

设清理前长 C 的输入已全部命中缓存。清理保留长度为 p 的前缀，净减少 X 个 token，剩下的后缀需要重新写入。假设缓存持续有效，两组请求之后追加的内容完全相同，且窗口足够容纳这些内容。以下只比较缓存读写费用。

```text
不清理，下一次请求：读 C              → ρ·C
清理，下一次请求：  读 p，写 C − X − p → ρ·p + w·(C − X − p)
清理那次多付：      Δ = w·(C − X − p) − ρ·(C − p)
之后每次请求少读 X：  省 ρ·X

连续盈亏点          m* = Δ / (ρ·X)     （ρ > 0，X > 0）
清理后所需请求数    max(0, ceil(m*))
```

清理量越小，每次少读的 token 越少，需要重写的后缀还越长。因此即使只清理一小段历史，也可能需要很多次请求才能收回成本。Claude API 的 `clear_at_least` 可指定单次至少要移除多少输入 token。若清理量不足，服务会跳过本次清理。

```python
# 清理一次值不值：上下文 C，清理点之前的稳定前缀 p，清掉 X 个 token
# 清理那次请求多付 w(C−X−p) − ρ(C−p)；之后每次请求少读 X，省 ρ·X
def breakeven(C, p, X, w=1.25, rho=0.1):
    if not (0 <= p < C and 0 < X <= C - p and rho > 0):
        raise ValueError("检查前缀长度、净清理量和读取费率")
    return (w * (C - X - p) - rho * (C - p)) / (rho * X)


def cost(reqs, w=1.25, rho=0.1):
    """reqs：每次请求的片段列表。和上一请求相同的前缀按读价，其余按写价。"""
    total, prev = 0.0, []
    for ctx in reqs:
        hit = 0
        for x, y in zip(ctx, prev):
            if x != y:
                break
            hit += x[1]
        total += rho * hit + w * (sum(n for _, n in ctx) - hit)
        prev = ctx
    return total


def recover_at(C, p, X, g=2_800, w=1.25, rho=0.1):
    """逐请求模拟：第 1 次请求做清理，返回第几次请求起累计成本不再高于不清理。"""
    before = [("p", p), ("X", X), ("rest", C - X - p)]
    after = [("p", p), ("rest", C - X - p)]
    keep, clear = [before], [before]                    # 第 0 次：缓存已经是热的
    for k in range(1, 2_000):
        tail = [(f"new{j}", g) for j in range(1, k + 1)]
        keep.append(before + tail)
        clear.append(after + tail)
        if cost(clear, w, rho) <= cost(keep, w, rho):
            return k


be = breakeven(100_000, 10_000, 50_000)
print(f"清掉 50K，清理后还要 {recover_at(100_000, 10_000, 50_000) - 1} 次请求回本")
assert abs(be - 8.2) < 1e-9
assert breakeven(100_000, 10_000, 90_000) < 0  # 清掉整个后缀，当次就能省钱
assert recover_at(100_000, 10_000, 90_000) == 1
assert recover_at(100_000, 10_000, 50_000) == 1 + 9     # 清理那次 + ceil(8.2) 次
assert abs(breakeven(100_000, 10_000, 5_000) - 194.5) < 1e-9
assert recover_at(100_000, 10_000, 5_000) == 1 + 195    # 只清 5K，含清理当次共 196 次
# 读价更低（0.05 倍）时，缓存更值钱，清理更难回本
be05 = breakeven(100_000, 10_000, 50_000, rho=0.05)
assert abs(be05 - 18.2) < 1e-9 and recover_at(100_000, 10_000, 50_000, rho=0.05) == 1 + 19
```

代入 C = 100K、p = 10K，清掉 50K 时，首次改写多付 41,000 个基础输入单价。之后每次省 5,000。后续 8 次仍差 1,000，第 9 次才回本。只清 5K 时，需再发 195 次。若把 90K 后缀全部移除，原来要读取的 90K 不再计费，也没有剩余后缀需要重写，清理当次就能省钱。

按示例每次新增 2,800 个 token，若窗口仅 200K，不清理的方案在再追加 36 次后就超窗。因此 195 次是忽略窗口上限的理论值。实际决策还要估计任务剩余步数、缓存过期时间，以及压缩对完成率的影响。

摘要也一样，只是 X 换成“被摘要替换掉的长度减去摘要长度”。Claude API 的阈值压缩文档给了一个减小 Δ 的办法：在系统提示末尾单独放一个 `cache_control` 断点。这样压缩时系统提示的缓存仍然有效，只有摘要要作为新条目写入；不加这个断点，系统提示要和摘要一起重写。

### 5.5 设计约束和排查

由此得出的设计约束：

| 约束 | 常见的破坏方式 |
|---|---|
| 系统提示里不放每次都变的内容 | 开头写“当前时间：…”、请求 ID、用户名 |
| 工具定义的顺序和序列化固定 | 按相关度给每个请求重排工具；JSON 键顺序不固定 |
| 动态内容放在稳定部分之后 | 把检索结果插在系统提示中间 |
| 历史只追加 | 每步改写早期消息的格式；逐步清理旧工具结果 |
| 压缩成批做 | 阈值太低，或者每步清一点 |
| 改参数也算改前缀 | 换 `tool_choice`、加减图片、改 thinking 配置，都会让 messages 层失效（Anthropic 失效表） |

序列化要特别小心。Manus 的文章提醒：很多语言和库不保证 JSON 对象的键顺序稳定，这会悄悄打破缓存。Python 里 `json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))` 这类固定写法，比依赖字典插入顺序可靠。

**命中率低先查什么**：比对相邻两个请求，找第一个不同的 token 在哪。常见原因是时间戳、无序序列化、工具顺序变化、参数变化，以及请求间隔超过了缓存有效期。按请求记下 `cache_read_input_tokens / 总输入`，看它从哪一次开始掉。

## 6 压缩对正确性的影响怎么评测

### 6.1 四种方法

压缩后通过率不变，完成任务却多跑了三步，可能是摘要漏掉了失败记录，也可能是工具超时触发重试。固定模型、任务和工具响应，对照两次轨迹首次分叉的位置，再检查缺失的事实能否解释多出的调用。

| 方法 | 做法 | 发现什么问题 |
|---|---|---|
| 关键事实保留 | 从压缩前抽出目标、约束、已得到的结论、失败过的路径，对压缩后的上下文提同样的问题 | 摘要漏掉了硬约束或失败记录 |
| 下一步行为对比 | 同一个断点，分别用压缩前和压缩后的上下文让模型选下一步，比较动作是否一致 | 压缩改变了决策 |
| 端到端对比 | 评测集上开、关压缩各跑多次，比通过率、步数、重复调用次数、成本 | 整体是否划算 |
| 上线监控 | 统计每次压缩后的重复调用和步数变化 | 线上分布和评测集不同 |

几个做法上的要求：

- 关键事实先用规则抽结构化字段（约束、ID、数字、失败的工具调用），再人工抽查一部分。用模型抽要人工校准。
- 下一步动作不一致不一定是坏事，可能换了一条等价的路。要看最终结果和步数，再人工看分歧样本。
- 构造评测要用和线上相似的长轨迹。用不相关内容填出来的长上下文，测出的结论偏乐观。
- 同一题跑多次看分布，统计方法见 [评测体系](../../evaluation/evaluation/README.md)。

### 6.2 实现：通过率看不出的退化

下面的模拟把第 3.2 节的第一行变成数字。任务是在 12 个候选方案里找到唯一能通过测试的那个。策略桩只会避开上下文里写着“失败过”的候选，每 4 步压缩一次。好的摘要保留失败记录，坏的摘要只留“目标 / 已完成”。

```python
import random

# 压缩对正确性的影响：一个摘要漏掉“失败过的路径”，通过率几乎不变，步数和重复调用明显变多
N_CAND, MAX_STEPS, EVERY = 12, 40, 4     # 候选方案数、步数上限、每 4 步压缩一次


def trial(keep_failures, seed):
    rng = random.Random(seed)
    answer = rng.randrange(N_CAND)           # 只有一个候选能通过测试
    ctx_failed, tried, repeats = set(), [], 0
    for step in range(1, MAX_STEPS + 1):
        options = [c for c in range(N_CAND) if c not in ctx_failed]
        c = rng.choice(options)              # 策略桩：只避开上下文里写着失败过的候选
        repeats += c in tried
        tried.append(c)
        if c == answer:
            return True, step, repeats, ctx_failed
        ctx_failed.add(c)
        if step % EVERY == 0 and not keep_failures:
            ctx_failed = set()               # 摘要只留“目标 / 已完成”，漏掉失败记录
    return False, MAX_STEPS, repeats, ctx_failed


def evaluate(keep_failures, n=4000):
    runs = [trial(keep_failures, s) for s in range(n)]
    return (sum(r[0] for r in runs) / n,              # 通过率
            sum(r[1] for r in runs) / n,              # 平均步数
            sum(r[2] for r in runs) / n)              # 平均重复调用


def fact_retention(keep_failures):
    """关键事实保留：压缩前已知的失败候选，压缩后还能“问”出来的比例。"""
    rng, ok, total = random.Random(1), 0, 0
    for _ in range(500):
        before = set(rng.sample(range(N_CAND), EVERY))
        after = before if keep_failures else set()
        ok, total = ok + len(before & after), total + len(before)
    return ok / total


good, bad = evaluate(True), evaluate(False)
print(f"保留失败记录：通过率 {good[0]:.1%}  步数 {good[1]:.2f}  重复调用 {good[2]:.2f}")
print(f"丢掉失败记录：通过率 {bad[0]:.1%}  步数 {bad[1]:.2f}  重复调用 {bad[2]:.2f}")

assert good[0] == 1.0 and bad[0] > 0.97          # 只看通过率，只差一两个点
assert good[2] == 0 and bad[2] > 3.0             # 重复调用：0 对 4 次左右
assert bad[1] > 1.5 * good[1]                    # 平均步数多出五成以上
assert abs(good[1] - (N_CAND + 1) / 2) < 0.2     # 不重复抽样的期望步数 (N+1)/2 = 6.5
assert fact_retention(True) == 1.0 and fact_retention(False) == 0.0
```

输出：

| 摘要 | 通过率 | 平均步数 | 平均重复调用 | 失败记录保留率 |
|---|---|---|---|---|
| 保留失败记录 | 100.0% | 6.43 | 0.00 | 100% |
| 丢掉失败记录 | 98.2% | 10.50 | 4.02 | 0% |

只看通过率，两者差不到两个点，单次评测的噪声就可能盖过去。步数多了六成，重复调用从 0 到 4 次，这才是摘要坏了的信号。关键事实保留率直接指出了原因：失败记录一条没留下。保留失败记录时，平均步数是不放回抽样的期望 (12 + 1)/2 = 6.5，代码也 assert 了这一点。

这个桩很简化，真实模型不会完全随机重试。但方向是一样的：漏掉失败记录，代价体现在步数和成本上，不一定体现在通过率上。

上线前应按任务长度和工具类型分组，配对比较新旧版本的通过率、步数与重复调用，报告差值及不确定性。遗漏用户禁令、重复提交等高风险错误应单独设为阻断条件。通过离线检查后再逐步放量，保留回滚开关，见[线上评测、A/B 与回归门禁](../../evaluation/online-regression/README.md)。

## 7 用子 Agent 隔离上下文

### 7.1 做法和出处

主 Agent 把一个子任务交给子 Agent。子 Agent 用一个干净的上下文去探索，可能花掉几万 token，只交回一段精简的总结。Anthropic 文中说这段总结通常是 1,000 到 2,000 token。Claude Agent SDK 文档也写明，子 Agent 只把最终回复交回，主 Agent 的上下文只增长一段总结。

从第 2.2 节的模型推导：子 Agent 做的事是把一条长曲线切成几段短曲线。累计输入的平方项 g·n²/2 变成 J 段各自的 g·m²/2，m = n/J，加起来是 J·g·(n/J)²/2 = g·n²/(2J)，原来的 1/J。主上下文只增长 J 段派单和总结。

### 7.2 实现：什么时候隔离反而更贵

下面比较两种做法：主 Agent 自己做 5 个子任务、每个 15 步；或者每个子任务派给一个子 Agent。子 Agent 也要装配自己的固定前缀，还可能要重读主 Agent 已经读过的材料。

```python
# 子 Agent 隔离：同样的探索工作，放在主 Agent 里做和交给子 Agent 做，各花多少 token
P, a, r = 8_000, 300, 2_500     # 固定前缀、每步模型输出、每步工具结果
J, m = 5, 15                    # 5 个子任务，每个要探索 15 步
brief, back = 500, 1_500        # 交给子 Agent 的任务说明、交回的总结


def inline():
    """主 Agent 自己探索：所有工具结果都进主上下文。"""
    ctx, calls = P, []
    for _ in range(J * m):
        calls.append(ctx)
        ctx += a + r
    return ctx, calls


def isolated(reread=0):
    """每个子任务派给子 Agent。reread：子 Agent 要重新读一遍主 Agent 已经读过的内容。"""
    main, calls = P, []
    for _ in range(J):
        calls.append(main)              # 主 Agent 发出派单
        main += brief
        sub = P + brief + reread        # 子 Agent 自己的上下文从头装配
        for _ in range(m):
            calls.append(sub)
            sub += a + r
        main += back                    # 只有总结回到主上下文
    calls.append(main)                  # 主 Agent 汇总
    return main, calls


main_in, calls_in = inline()
main_iso, calls_iso = isolated()
print(f"主上下文：自己探索 {main_in:,}，派给子 Agent {main_iso:,}")
print(f"累计输入：自己探索 {sum(calls_in):,}，派给子 Agent {sum(calls_iso):,}")

assert main_in == P + J * m * (a + r) == 218_000      # 已经超过 200K 窗口
assert main_iso == P + J * (brief + back) == 18_000   # 主上下文只多了 J 段派单和总结
assert max(calls_iso) < 0.25 * max(calls_in)

# 推导：同样的工作，平方项被切成 J 段，累计输入反而更少
assert sum(calls_iso) < sum(calls_in)
# 但每个子 Agent 都要从头装配：固定前缀重付一次，还可能重读主 Agent 已有的材料。
# 重读量 x 让每个子 Agent 的 m 次调用都多 x，盈亏平衡点 x* = 差额 / (J·m)
x_star = (sum(calls_in) - sum(calls_iso)) / (J * m)
print(f"子 Agent 每个重读超过 {x_star:,.0f} token，累计输入就超过自己探索")
assert 80_000 < x_star < 85_000
assert sum(isolated(reread=int(x_star) + 1)[1]) > sum(calls_in)
```

输出：主上下文从 218,000 降到 18,000；累计输入从 8,370,000 降到 2,185,500。但每个子 Agent 要重读的材料超过约 8.2 万 token 时，累计输入就超过主 Agent 自己做。

这个模型只数了输入 token，还漏了两项真实成本：

- 子 Agent 之间不共享缓存前缀时，每个子 Agent 的固定前缀都要按写价付一次；
- 主 Agent 汇总、检查子 Agent 结果的步数。

所以多 Agent 系统的实际 token 用量往往比单 Agent 高得多，量级和出处见 [多 Agent 协作](../../orchestration/multi-agent/README.md) 的成本一节。上面的模拟说明的是隔离本身的账：子任务之间越独立、要重读的共享材料越少，隔离越划算。

### 7.3 代价和适用条件

- **成本**：每个子 Agent 都是一次独立装配加多步调用，见上一节。
- **信息丢失**：子 Agent 看不到主 Agent 的完整上下文，可能误解任务；总结在层层传递中会走样。Anthropic 多 Agent 研究系统文章的做法是让子 Agent 把产物写到外部存储，只给主 Agent 传轻量的引用。

什么时候拆：子任务能独立完成、中间过程很长、主 Agent 只需要结论时才拆。子任务之间强依赖时，拆开反而要反复交接。Anthropic 的建议是：来回对话多的任务适合压缩，有明确阶段目标的迭代开发适合结构化笔记，能并行探索的复杂研究适合多 Agent。多 Agent 的编排和失败处理见 [多 Agent 协作](../../orchestration/multi-agent/README.md)。

**交接要显式**：传过去的是目标、约束、输出格式、完成标准；交回来的是约定好字段的结构化结果（结论、证据引用、未解决问题），方便主 Agent 用代码汇总和检查。子 Agent 的权限不能比主 Agent 更宽，花费计入 Task 总预算。

## 8 80 步任务的输入增长与压缩成本

用第 3.3 节的参数手算一遍：固定前缀和任务描述 P + U = 8,500，每步模型输出 a = 300、工具结果 r = 2,500，窗口 200K，Anthropic 5 分钟缓存价。

**1. 什么时候撞窗口**。g = 2,800。k* = ⌊(200,000 − 8,500) / 2,800⌋ + 2 = 68 + 2 = 70。第 69 次调用是 198,900，第 70 次是 201,700。

**2. 80 步累计输入多少**。S_80 = 80 × 8,500 + 2,800 × 80 × 79 / 2 = 680,000 + 8,848,000 = 9,528,000。前一项是固定前缀，后一项是平方项，后者占 93%。（第 70 步以后其实已经超窗，这里按理论值算。）

**3. 开缓存、只追加，能省多少**。总成本 = 1.25 × 8,500 + 0.1 × (9,528,000 − 229,700) + 1.25 × 2,800 × 79 = 10,625 + 929,830 + 276,500 ≈ 1,216,955（基础输入价 × token），约为不开缓存的 12.8%。缓存把账单降到八分之一，但没解决撞窗口。

**4. 清理旧工具结果**。工具结果占每步新增的 2,500 / 2,800 = 89.3%。保留最近 3 个、其余换成 20 token 的占位符后，斜率从 2,800 降到 320，是原来的 1/8.75。80 步时上下文 41,220，离窗口还很远。

**5. 只用摘要**。T = 100K、s = 4K：第 33 次调用的上下文是 98,100，还没超过 T；只在长度严格超过阈值时触发。第一次摘要发生在第 ⌊(100,000 − 8,500) / 2,800⌋ + 2 = 34 次调用，之后每 32 次一次。若恰好等于阈值，仍可继续当前调用。

```python
# 第 8 节的手算：P+U = 8,500，每步新增 2,800（工具结果 2,500），80 步
PU, g, r, n, W = 8_500, 2_800, 2_500, 80, 200_000
w, rho = 1.25, 0.1

C = [PU + (k - 1) * g for k in range(1, n + 1)]
S = n * PU + g * n * (n - 1) // 2
def first_over(limit):
    # 第一次严格超过上限。第 1 次调用就包含 PU 个 token。
    return 1 if limit < PU else (limit - PU) // g + 2


k_star = first_over(W)
assert first_over(PU - 1) == 1 and first_over(PU) == 2
assert first_over(PU + 3 * g) == 5
assert sum(C) == S == 9_528_000
assert k_star == 70 and C[68] == 198_900 and C[69] == 201_700

# 只追加 + 缓存：第 1 次全写，之后读上一请求全部、写新增 g
cached = w * PU + rho * (S - C[-1]) + w * g * (n - 1)
assert round(cached) == 1_216_955 and 0.12 < cached / S < 0.13

# 工具结果占每步新增的比例，以及清理（K=3、占位符 20）后的斜率
assert round(r / g, 3) == 0.893 and g / (g - r + 20) == 8.75

# 摘要（T=100K，s=4K）：第一次触发的步数和之后的周期
T, s = 100_000, 4_000
first, period = first_over(T), (T - PU - s) // g + 1
assert (first, period) == (34, 32) and C[32] <= T < C[33]
print(k_star, S, round(cached), first, period)
```

## 9 压缩边界上的一致性实验

摘要程序读取了前两条事件，此时构建还在排队。摘要生成期间，构建开始运行，随后测试失败并记录终态。若按摘要写完时的日志长度记录覆盖范围，恢复程序会误以为这两条新事件都已处理，模型读到的状态就会一直停在排队。

```mermaid
sequenceDiagram
    participant L as 事实日志
    participant S as 摘要任务
    participant H as 恢复程序
    L->>S: 读取事件 1 到 2
    L->>L: 追加 3 开始运行和 4 测试失败
    S->>H: 摘要仅覆盖到 2
    L->>H: 重放事件 3 到 4
    H->>H: 核对任务编号与失败状态
```

给摘要附上它实际读取的最后一个事件序号。恢复时只重放超过该序号的事件。下面把一次结构化摘要简化成字段的最新值，便于验证同一条日志从任一截断点恢复都得到相同的状态。

```python
log = [(1, "job", 17), (2, "status", "queued"),
       (3, "status", "running"), (4, "status", "failed")]

def apply(state, tail):
    result = state.copy()
    for _, key, value in tail:
        result[key] = value
    return result

def restore(snapshot, through):
    return apply(snapshot, [row for row in log if row[0] > through])

baseline = apply({}, log)
for boundary in range(len(log) + 1):
    projected = apply({}, log[:boundary])
    assert restore(projected, boundary) == baseline
stale = restore(apply({}, log[:2]), 4)
assert stale == {"job": 17, "status": "queued"}
assert baseline == {"job": 17, "status": "failed"}
```

这里的每条记录都能覆盖同名字段。累计计费、计数器等操作对重复事件敏感，需要按事件标识去重并检查序号是否连续。分支会话还要保留分支标识和读入时的版本，避免另一个分支恰好有同样的事件序号。

自然语言摘要不能承担完整恢复。对已经对外生效的操作、用户确认、精确数值和材料版本，应单独保留可重放的结构化状态。验收时再以同一批任务对照两组结果。第一组检查恢复后的事实、未决操作和业务版本是否相同，第二组检查模型的引用、重复调用次数和累计输入。前者错误时，改善后者的平均值也不能弥补一次重复提交。

## 资料

- Anthropic（Prithvi Rajasekaran 等），[Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)，2025-09
- Anthropic（Justin Young），[Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)，2025-11
- Anthropic（Prithvi Rajasekaran），[Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)，2026-03
- Anthropic（Lance Martin 等），[Scaling Managed Agents: Decoupling the brain from the hands](https://www.anthropic.com/engineering/managed-agents)，2026-04-08
- Anthropic，[How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)，2025-06
- Anthropic，[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)，Claude API 文档，2026-11 查阅
- Anthropic，[Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)，Claude API 文档，2026-11 查阅
- Anthropic，[Compaction at a token threshold](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)，Claude API 文档，2026-12-17 核对阈值、暂停与空摘要处理
- Anthropic，[Compaction on demand](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)，Claude API 文档，2026-12-17 核对[签名块的放置和错误处理](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand.md)
- Anthropic，[How the agent loop works](https://code.claude.com/docs/en/agent-sdk/agent-loop)，Claude Agent SDK 文档，2026-11 查阅
- Yichao Ji，[Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)，Manus 博客，2025-07-18
- Nelson F. Liu 等，[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)，arXiv 2307.03172，2023-07
- vLLM，[Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)，设计文档，2026-11 查阅
- LangChain，[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)、[Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)、[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)，LangGraph 文档，2026-11 查阅
