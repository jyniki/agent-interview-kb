# 多 Agent 运行时：调度、交接与故障恢复

> 预计 180 分钟 · [配套练习](questions.md)
> 前置：[Agent Loop 与 Harness 的边界](../../runtime/loop-and-harness/README.md)、[上下文装配、压缩与断点续跑](../../context/context-compaction/README.md)、[工具注册、路由、并发与错误恢复](../../tools/tool-orchestration/README.md)、[多 Agent 系统](../multi-agent/README.md)

[团队应用：DeepSeek Super Agent 的工单与交付](../../../practice/team-agents/super-agent.md)

## 1 并行分派后的任务归属

多 Agent 运行时要分别跟踪任务、执行尝试和业务操作。一次任务可以重试多次，每次尝试都可能产生费用。如果多次尝试对应同一笔业务写入，就要复用同一个操作键，避免重复生效。

例如主 Agent 并行派出八项调研。用户取消时，六项已完成，一项超时，一项仍在运行。运行时要保留已完成的证据，核实超时任务的费用，并通知运行中的分支停止。迟到的结果可以用于结算，但不能把已取消的任务改回成功。恢复时需要依据父子关系、尝试状态、预算预留和结果版本，判断哪些工作仍可继续。

| 运行时现象 | 优先核对 | 对应机制 |
|---|---|---|
| 多个分支几乎同时启动，任务却迟迟未完成 | 必须等齐的分支、部分交付规则和剩余时间 | [等待策略](#3-fan-out-的等待策略截断截止与对冲) |
| 单个子任务都未超额，合计费用却超出上限 | 启动前是否预留费用、汇总成本有没有单列 | [任务树预算](#4-并发与预算在任务树上的分配) |
| 重启后重复写入，或旧结果覆盖了新版本 | 执行尝试标识、操作键和版本条件 | [共享状态](#5-共享状态写冲突幂等写与权限边界) · [故障恢复](#6-故障处理与任务树恢复) |
| 用户取消后还有任务继续计费 | 远端是否收到取消、尝试是否真的终止 | [取消与预算传播](#7-取消与预算传播) · [跨服务任务](#91-a2a-跨服务任务) |

| 符号 | 含义 |
|---|---|
| n | 一次 fan-out 派出的子 Agent 数 |
| T_i | 第 i 个子 Agent 的耗时，随机变量；T_(k) 是第 k 个完成的耗时（次序统计量） |
| μ | 单个子 Agent 耗时的均值 |
| H_m | 调和数 1 + 1/2 + … + 1/m，H_0 = 0 |
| D | 截止时间：到点不再等，用已完成的结果继续 |
| h | 对冲阈值：子任务跑了 h 秒还没完成，再派一个副本 |
| K | 一棵任务树能同时占用的并发槽数 |
| B | 一棵任务树的总预算（美元或 token） |
| W | 不拆时一个 Agent 串行做完的工作量（秒） |
| a | 每个子 Agent 的固定开销：装配上下文、读交接包、写总结 |
| b | 主 Agent 汇总一份子结果的开销 |

---

## 2 执行语义：派发、交接包与结果回收

![多 Agent 任务树：交接包从父节点切给子节点，结果按结构化字段回收，失败只重跑子树，取消向下传播](assets/multi-agent-tree.svg)

### 2.1 三种派发方式

| 方式 | 主 Agent 在等什么 | 子 Agent 结果怎么回来 | 典型实现 | 适合 |
|---|---|---|---|---|
| 同步调用 | 等这一个子 Agent 跑完 | 作为一次工具结果写回主 Agent 的上下文 | 子 Agent 包成工具（agents-as-tools） | 子任务之间有依赖，要串行 |
| 并行 fan-out / fan-in | 等这一批（全部、前 k 个或到截止时间） | 一批结果合并后一次性写回 | 一轮里发多个子 Agent 调用；LangGraph 的 `Send` | 互相独立的只读调研 |
| 异步队列 | 不等；派完继续做别的，之后轮询或被通知 | 写进外部存储或任务系统，主 Agent 之后去取 | 任务队列；MCP Tasks；A2A 的推送通知 | 跑几十分钟以上、或跨进程跨组织的子任务 |

派发时要分别考虑任务之间的依赖和任务的存活时间。独立的调研可以同时启动。如果父任务在当前步骤内等齐结果，它要负责取消和收尾。若调研跨越多次会话，就把执行状态交给任务系统，用任务 ID 查询、取消和恢复。并行任务也可以由异步队列执行。

假设三份调研中有一份是交付必需的合规意见。最快的两份都已返回，仍要检查其中是否包含这份意见。等待前 k 份只限制等待数量，无法保证内容覆盖。此时可以先交草稿，注明缺项，保存后台任务 ID，等结果到齐再定稿。

Anthropic 的多 Agent 研究系统（2025-06）用的是第二种：主 Agent 并行启动 3 到 5 个子 Agent，每个子 Agent 自己也并行调用 3 个以上工具。文中写明当前是同步执行，主 Agent 等一批子 Agent 全部完成才继续，并把这列为瓶颈：主 Agent 没法中途引导子 Agent，子 Agent 之间没法协调，整个系统可能被一个还在搜索的子 Agent 卡住。文中也说改成异步会带来结果协调、状态一致性和错误跨子 Agent 传播的问题。文中报告两层并行一起把复杂查询的研究时间缩短了最多 90%。

**交接（handoff）和子 Agent 当工具是两种不同的语义**。OpenAI Agents SDK 文档（2026-11-30 查阅）把两者分开：

- handoff 对模型表现为一个工具，默认名字是 `transfer_to_<agent 名>`。调用后接手方“接管对话”，默认看到之前完整的对话历史；`input_filter` 可以改写接手方收到的历史。文档写明 handoff 发生在同一次 run 之内。控制权转移了，原 Agent 不会再拿回结果做汇总。
- `Agent.as_tool()` 把一个 Agent 包成工具，中心 Agent 调用它但不交出控制权。嵌套的 run 是独立的：文档写明父 run 的对话状态不会自动继承，默认只收到一个字符串参数 `input`；`custom_output_extractor` 可以在结果交回中心 Agent 之前改写它。

所以“主 Agent 拆分、汇总”的结构对应的是 `as_tool` 这一类：子 Agent 只拿到主 Agent 写的交接包，交回一份结果。handoff 更接近“转接”：客服分诊把对话转给退款 Agent，之后由退款 Agent 直接回答用户。本章后文说的派发都指前一种。

### 2.2 交接包里放什么

[三种方式](../multi-agent/README.md#41-三种方式) 给了交接内容的四要素：目标、输出格式、可用工具和资料范围、任务边界。这四项是写给模型看的。运行时还要在同一个交接包里放一组写给 Harness 看的字段，子 Agent 的循环靠它们知道自己能花多少、什么时候必须停、能写什么：

| 字段 | 例子 | 谁用它 | 缺了会怎样 |
|---|---|---|---|
| `task_path` | `root/research/C2` | Trace、检查点、幂等键 | 恢复时分不清哪个子任务做完了 |
| `attempt` | `2` | 去重、成本归因 | 重试的花费和首跑混在一起 |
| `deadline` | 绝对时间戳 | 子 Agent 的每个调用算剩余时间 | 子 Agent 按自己的固定超时跑，父任务早就放弃了它 |
| `budget` | 从父预算里预留的额度 | 子 Agent 的预算检查 | 多个子 Agent 共用父预算，超支上界随并发数增长 |
| `max_steps` | `20` | 子 Agent 的终止条件 | 死循环一直跑到父预算耗尽 |
| `tools` / `scopes` | 只读搜索；可写 `sources/C2` | 权限检查 | 子 Agent 拿到比任务需要更宽的权限 |
| `output_schema` | `{summary, sources[], open_questions[]}` | 结果校验 | 返回自由文本，主 Agent 汇总时丢事实 |
| `context_refs` | `store://run42/plan.json` | 子 Agent 按需读取 | 主 Agent 把大段材料塞进交接包，或者干脆不给 |

`context_refs` 对应 Anthropic 文中的做法：子 Agent 把产物写进外部系统，只把轻量的引用交回主 Agent；主 Agent 的计划也存进记忆，上下文超过 200,000 token 被截断后还能取回。交接包里传引用不传全文，[交接为什么会丢信息](../multi-agent/README.md#42-交接为什么会丢信息) 推导过这样做为什么不丢信息。

两条约束：子 Agent 的 `scopes` 只能是主 Agent 权限的子集（[代价和适用条件](../../context/context-compaction/README.md#73-代价和适用条件)）；`budget` 和 `deadline` 是从父节点切出来的，不是另给的，所以整棵树的花费和时间天然有上界（第 4 节、第 7 节）。

### 2.3 结果怎么回收与合并

fan-in 时，主 Agent 收到 n 份结果。合并有两种做法：

1. **交给模型合并**：把 n 份结构化结果都写进主 Agent 的上下文，让它写最终答案。灵活，但每份结果都占上下文，n 大时主 Agent 的汇总本身就是一次长上下文调用（第 4.3 节的 b·n 项）。
2. **先用代码合并，再交给模型**：结构化字段（来源列表、发现的实体、打分）用确定的规则合并，只把合并后的摘要交给模型。LangGraph 的 `Send` 就是这个形状：文档（2026-11-30 查阅）把它描述为 map-reduce 或 orchestrator-worker，条件边返回一组 `Send`，每个 `Send` 指定目标节点和那次调用的输入，这些调用并行运行；多个 worker 写同一个状态键时由 reducer 合并它们的更新。

第二种做法要求合并规则对重复和乱序安全，第 5 节专门讲。结果校验放在合并之前：每份结果先按 `output_schema` 校验，不合格的走第 6 节的故障处理，不进入合并。

## 3 fan-out 的等待策略：截断、截止与对冲

### 3.1 推导

[并行的延迟：最慢者决定关键路径](../multi-agent/README.md#53-并行的延迟最慢者决定关键路径) 给出了结论：同步等 n 个子 Agent 全部完成，期望耗时是 E[max T_i]，指数分布下等于 μ·H_n，随 n 对数增长；还用对数正态模拟了截止时间下的完成个数。这一节换三个角度：只等前 k 个、截止时间下的期望等待、对冲请求，并且算它们各自多花多少。

**只等前 k 个**。T_i 独立同分布于均值 μ 的指数分布。第一个完成的等待是 n 个指数变量的最小值，均值 μ/n；由无记忆性，剩下 n−1 个从此刻起仍是独立的指数分布，下一个完成再等 μ/(n−1)；依此类推，第 k 个完成的时刻是前 k 段之和：

```text
E[T_(k)] = μ/n + μ/(n−1) + … + μ/(n−k+1) = μ · (H_n − H_{n−k})
```

k = n 时退化成 μ·H_n。省下的是最后 n−k 段：μ·H_{n−k}。n = 10、k = 8 时，H_10 − H_2 = 2.929 − 1.5 = 1.429，期望等待从 2.93μ 降到 1.43μ，少等 2 个就省了约一半。原因是最后几段最长：最后一段单独就是 μ/1。

**截止时间 D**。总等待是 min(max T_i, D)。用 E[X] = ∫₀^∞ P(X > t) dt：

```text
E[min(max T_i, D)] = ∫₀^D P(max T_i > t) dt = ∫₀^D [1 − (1 − e^{−t/μ})^n] dt
完成个数的期望 = n · P(T ≤ D) = n · (1 − e^{−D/μ})
```

对被积函数作二项式展开，第一式等于 `μ Σ_{j=1..n} (−1)^(j+1) C(n,j) (1−exp(−jD/μ))/j`。n 较大时交替求和容易损失精度，也可直接数值积分。

**对冲（hedged request）**。子任务跑到 h 秒还没完成，就派一个同样的副本，两者谁先完成用谁，然后取消另一个。由无记忆性，到 h 时原件剩余的时间仍是 Exp(μ)，副本也是 Exp(μ)，两者取最小是 Exp(μ/2)。所以单个子任务的完成时间 T' 的分布是：

```text
P(T' ≤ t) = 1 − e^{−t/μ}                          t ≤ h
P(T' ≤ t) = 1 − e^{−h/μ} · e^{−2(t−h)/μ}           t > h
E[T'] = E[min(T, h)] + P(T > h) · μ/2 = μ(1 − e^{−h/μ}) + e^{−h/μ} · μ/2 = μ · (1 − e^{−h/μ}/2)
```

令 `F(t) = P(T′ ≤ t)`。各对原请求与副本相互独立时，等齐 n 个逻辑任务的期望为 `∫₀^∞ [1 − F(t)^n] dt`。若 10 项任务均值为 60 秒，在第 60 秒对冲，积分约为 117.8 秒。每个子任务需要补发的概率为 `e^(−h/μ)`，整批平均多发约 3.68 个请求。

这个结果依赖副本能独立执行。反例是两份请求都在等待同一个上游事件。若只有原请求完成后副本才能返回，两者取最小值仍是原请求的完成时刻。即使原请求的边际分布依然符合上述假设，对冲也无法缩短等待。

**对冲的成本**。按“Agent 运行秒数”计，原件和副本在 h 之后并跑到先完成者为止：

```text
E[成本] = E[min(T, h)] + P(T > h) · 2 · (μ/2) = μ(1 − e^{−h/μ}) + μ e^{−h/μ} = μ
```

在独立指数耗时、立即取消且只按运行时长计费的条件下，副本的新增工时恰好由原件的提前结束抵消。若每次请求另有固定费用，平均每个子任务还会增加 `exp(−h/μ)` 份固定费用。耗时集中的分布正好相反：设 T 均匀分布在 40 到 80 秒，h = 60。原件跑过 60 秒时剩余不到 20 秒，副本至少要 40 秒，永远追不上，对冲只多花钱，延迟一点不降。多花的是 P(T > 60) × E[T − 60 | T > 60] = 0.5 × 10 = 5 秒。

决定是否对冲时，比较运行 h 秒后仍未完成的任务还需等多久，以及副本能否更早返回。若两个请求共享同一拥堵队列，独立样本的估算会高估收益。

### 3.2 实现：解析式和模拟对照

模拟使用固定种子，重复 20 万次。样本均值的标准误估计为样本标准差除以 √M。以下断言允许均值与解析值相差 5 个标准误。以等待十路全部完成为例，标准误约 0.17 秒，5 倍约为 0.85 秒，低于期望值的 1%。该容差用于检查实现与推导的一致性。

```python
# fan-out 的等待策略：等全部、等前 k 个、截止时间、对冲。指数分布下先推导解析式，再用模拟核对
import numpy as np

mu, n, M = 60.0, 10, 200_000                 # 单个子 Agent 平均 60 秒（假设），10 个子任务，20 万次模拟
H = lambda m: sum(1 / i for i in range(1, m + 1))
rng = np.random.default_rng(7)
T = rng.exponential(mu, (M, n))
srt = np.sort(T, axis=1)


def close(sample, expect):
    """模拟均值与解析值之差不超过 5 个标准误。"""
    se = sample.std() / np.sqrt(len(sample))
    return abs(sample.mean() - expect) < 5 * se


# 1) 等前 k 个：E[T_(k)] = mu · (H_n − H_{n−k})
for k in (5, 8, 9, 10):
    ana = mu * (H(n) - H(n - k))
    print(f"等前 {k:2d} 个：解析 {ana:6.1f}s  模拟 {srt[:, k - 1].mean():6.1f}s")
    assert close(srt[:, k - 1], ana)
assert round((H(10) - H(2)) / H(10), 2) == 0.49      # 少等最慢的 2 个，期望等待约减半

# 2) 截止时间 D：E[min(max, D)] = ∫_0^D 1 − (1 − e^{−t/mu})^n dt；完成个数期望 n(1 − e^{−D/mu})
D = 120.0
t = np.linspace(0, D, 200_001)
ana_D = np.trapezoid(1 - (1 - np.exp(-t / mu)) ** n, t)
wait_D = np.minimum(srt[:, -1], D)
done = (T <= D).sum(1)
print(f"截止 {D:.0f}s：期望等待 解析 {ana_D:.1f}s 模拟 {wait_D.mean():.1f}s；完成 {done.mean():.2f}/{n}")
assert close(wait_D, ana_D)
assert close(done, n * (1 - np.exp(-D / mu)))

# 3) 对冲：子任务到 h 秒还没完成，再发一个副本，取先完成的。
#    无记忆性：剩余时间是两个 Exp(mu) 的最小值，即 Exp(mu/2)。
#    单个：E = mu(1 − e^{−h/mu}/2)；多发调用期望 e^{−h/mu} 次；
#    n 个取最慢：F(t) = 1 − e^{−t/mu}（t ≤ h），1 − e^{−h/mu}·e^{−2(t−h)/mu}（t > h）
for h in (60.0, 180.0):
    T2 = rng.exponential(mu, (M, n))
    Th = np.where(T <= h, T, np.minimum(T, h + T2))
    tt = np.linspace(0, 40 * mu, 400_001)
    F = np.where(tt <= h, 1 - np.exp(-tt / mu), 1 - np.exp(-h / mu) * np.exp(-2 * (tt - h) / mu))
    ana_max = np.trapezoid(1 - F ** n, tt)
    extra = np.exp(-h / mu)
    print(f"对冲 h={h:.0f}s：单个 {Th[:, 0].mean():5.1f}s  10 个取最慢 解析 {ana_max:6.1f}s 模拟 {Th.max(1).mean():6.1f}s"
          f"  多发调用 {(T > h).mean():.3f}/子任务")
    assert close(Th[:, 0], mu * (1 - extra / 2))
    assert close(Th.max(1), ana_max)
    assert close((T > h).astype(float).ravel(), extra)
    assert ana_max < mu * H(n)                       # 对冲总能缩短最慢者

# 4) 对冲的成本：副本和原件并跑到先完成者为止，然后取消另一个。按“Agent 运行秒数”计：
#    指数分布无记忆，E[成本] = E[min(T, h)] + P(T > h)·2·(mu/2) = mu，和不对冲一样。
#    耗时集中的分布（均匀 40–80 秒）里，副本至少要 40 秒，永远追不上已跑 60 秒的原件：只多花钱。
h = 60.0
T2 = rng.exponential(mu, (M, n))
rem = np.minimum(T - h, T2)
cost_exp = np.where(T <= h, T, h + 2 * rem)
U, U2 = rng.uniform(40, 80, (M, n)), rng.uniform(40, 80, (M, n))
rem_u = np.minimum(U - h, U2)
cost_u = np.where(U <= h, U, h + 2 * rem_u)
gain_u = (np.where(U <= h, U, h + rem_u) < U).mean()
print(f"对冲成本 h=60s：指数 {cost_exp.mean():.1f}s/子任务（不对冲 {mu:.0f}s）；"
      f"均匀 {cost_u.mean():.1f}s（不对冲 60s），副本胜出比例 {gain_u:.3f}")
assert close(cost_exp.ravel(), mu)
assert close(cost_u.ravel(), 65.0) and gain_u == 0.0     # 0.5 × E[U − 60 | U > 60] = 0.5 × 10 = 5 秒
```

运行结果：

```text
等前  5 个：解析   38.7s  模拟   38.7s
等前  8 个：解析   85.7s  模拟   85.7s
等前  9 个：解析  115.7s  模拟  115.7s
等前 10 个：解析  175.7s  模拟  175.5s
截止 120s：期望等待 解析 114.2s 模拟 114.3s；完成 8.65/10
对冲 h=60s：单个  48.9s  10 个取最慢 解析  117.8s 模拟  117.7s  多发调用 0.368/子任务
对冲 h=180s：单个  58.3s  10 个取最慢 解析  162.3s 模拟  162.1s  多发调用 0.050/子任务
对冲成本 h=60s：指数 60.0s/子任务（不对冲 60s）；均匀 65.0s（不对冲 60s），副本胜出比例 0.000
```

换种子 1、2、3 结果在第一位小数上浮动，assert 都成立。

### 3.3 部分结果可用时的质量与延迟

“只等前 k 个”和“截止时间”都是用完整度换延迟。代价落在答案上：缺了的方向要么在最终答案里注明，要么被悄悄漏掉。三条做法：

- **按方向而不是按个数截断**。只等前 k 个时，被丢掉的是最慢的那几个，而慢往往意味着那个方向难、资料少。如果某些方向是答案的必要部分，给它们标“必须等”，截断只作用于可选方向。
- **截止时间用剩余时间算**。子 Agent 的截止时间取“整棵树的截止时间减去汇总要花的时间”，不是一个固定值，否则主 Agent 等到最后一刻，没时间汇总。
- **未完成的不一定取消**。截止时间到了，可以先用已有结果给出答案，让慢的子 Agent 继续跑到它自己的预算上限，完成后作为补充。这就从 fan-out 变成了异步队列，要接受第 7.2 节的孤儿风险。

### 3.4 对冲副本能挽回多少次超时

给只读任务设定截止时间 D。先启动主请求，等到 h 时刻仍未返回才发副本。以 A 表示主请求在 D 前未能返回合格结果，B 表示副本在剩余的 `D − h` 内也未能返回合格结果。假设主请求未命中截止时间的情形都会触发副本，副本也不改变主请求的耗时，则两路都超时的概率为 `P(A) × P(B | A)`。

假设一万次调用中有两千次触发副本，主请求原本有五百次超时。两套调度方案的副本都超时了四百次。区别在于，第一套的四百次中有一百次和主请求重合，第二套有三百五十次重合。

```python
# 每行依次为：都超时、仅主超时、仅副本超时、都按时。只列触发副本的请求。
for counts, expected in [((100, 400, 300, 1200), 0.01),
                         ((350, 150, 50, 1450), 0.035)]:
    both, main_only, copy_only, on_time = counts
    assert sum(counts) == 2000 and both + main_only == 500
    assert (both + copy_only) / sum(counts) == 0.20
    conditional = both / (both + main_only)
    assert round(0.05 * conditional, 4) == expected
```

触发副本的代价相同，第一套挽回 400 次，第二套只挽回 150 次。两路共用拥堵的队列时容易一起超时，换一个模型名未必能分散风险。若线上总在第一份合格结果返回后取消另一路，输掉的请求本来会不会超时通常无法观察。可在限流的只读样本中等到截止时间再计数，另用不发副本的对照组检查额外流量是否拖慢原请求。

验收标准也会改变决策。若任务只需要一份指定版本的原始记录，先到且校验通过的一份即可采用。若交付要求独立交叉验证，就要等不同来源，两个副本转述同一记录仍只有一个来源。

## 4 并发与预算在任务树上的分配

### 4.1 预算：先给主 Agent 留汇总的钱

[并发下最多超多少](../../runtime/loop-and-harness/README.md#63-并发下最多超多少) 推导过：k 个调用共用一个计数器、调用后记账时，超支上界是 k·c_max；改成调用前按 c_max 预留就不超。任务树上同一个问题多了一层：子 Agent 自己也是循环，一个子 Agent 的“一次调用”可能是几十次模型调用。做法是把预留做成两级：

1. 主 Agent 派发子 Agent 时，从树的账本里给它预留一个额度 c_child（交接包的 `budget` 字段）；账本放不下就不派，排队等前面的子 Agent 结算；
2. 子 Agent 内部每次模型调用，再从自己的额度里预留；
3. 子 Agent 结束时按实际花费结算，退回差额，排队的子 Agent 才能放行。

主 Agent 自己的规划和汇总也要花钱，必须先留出来。否则子 Agent 把预算花完，所有结果都收回来了，主 Agent 却没钱写最终答案。设主 Agent 留 c_lead，同时能放行的子 Agent 数是 ⌊(B − c_lead) / c_child⌋。第 10 节算了一组数。

c_child 怎么定：按这类子任务的历史花费取一个高分位（例如 p95），而不是平均值。取平均值，花费超过均值的子 Agent 会在中途撞上自己的额度上限，交回不完整的结果。花费通常右偏，均值高于中位数，所以撞上限的不到一半，但比例仍然不小（指数分布下约 e⁻¹ ≈ 37%）；取最大值，预留太多，能并发的子 Agent 太少。

### 4.2 并发上限和限流

并发上限至少有三层：全局（网关能承受的总在途请求数）、每租户、每棵任务树（K）。K 限制的是一棵树同时在跑的子 Agent 数，防止一个用户的一次大查询占满整个租户的配额。

**嵌套 fan-out 会死锁**。设树的并发槽 K = 4，主 Agent 派出 4 个子 Agent，每个子 Agent 又要派 2 个孙 Agent，并且在等孙 Agent 时一直占着自己的槽。4 个槽全被等待中的子 Agent 占着，孙 Agent 拿不到槽，子 Agent 永远等不到结果。这和线程池里“任务等待同一个池里的子任务”是同一个问题。处理方法：等待子任务时释放自己的槽（槽只计“正在调用模型或工具”的 Agent）；或者每一层用独立的槽池；或者限制委派深度，最简单的是子 Agent 不允许再派子 Agent。

**限流时的排队与降级**。网关返回 429 时（三种 429 的区分见 [三种 429 和租户隔离](../../services/gateway-reliability/README.md#35-三种-429-和租户隔离)），重试由网关做，Harness 这一层要决定的是任务树怎么收缩：

| 手段 | 做法 | 代价 |
|---|---|---|
| 排队 | 子 Agent 在树的队列里等槽，关键路径上的（必须等的方向）优先 | 延迟增加 |
| 收窄 fan-out | 主 Agent 重新规划，把 n 个方向合并成更少的子任务 | 每个子任务更大，第 3 节的长尾更明显 |
| 降级模型 | 子 Agent 改用更便宜、配额更宽的模型 | 子结果质量下降，要在 Trace 里标出来 |
| 部分交付 | 到截止时间用已有结果作答，注明缺失的方向 | 答案不完整 |

不要做的是让每个子 Agent 各自退避重试。n 个子 Agent 同时撞上限流、同时退避、同时醒来，又同时撞上，退避的抖动要在网关一层统一做（[退避、抖动与重试预算](../../tools/tool-orchestration/README.md#64-退避抖动与重试预算)）。

**滚动并发要依据执行状态补位。** 假定三个任务时长分别是 9、2、3 秒，并发上限为 2。分批等待前两个全部完成，需要 12 秒；第二个任务结束就补入第三个，只需 9 秒。如果第二个任务在第 2 秒仅仅是等待超时，工作线程仍在运行，此时补位会让实际并发变成 3。

```mermaid
stateDiagram-v2
    [*] --> 排队
    排队 --> 执行中: 获得槽位并通过预算检查
    执行中 --> 等待退出: 超时或发起取消
    等待退出 --> 已退出: 确认停止
    执行中 --> 已退出: 正常结束
    已退出 --> [*]: 释放槽位
```

费用结算与槽位释放也有时间差。[Hermes Agent](../../../practice/personal-agents/hermes-agent.md) 的滚动调度可以根据已结算费用停止后续派发。若限额为 2 美元，账面已用 1.80 美元，还有两个各需 0.25 美元的调用在途，即使立即停止派发，最终仍会达到 2.30 美元。严格限额要求在启动前原子检查 `已结算 + 在途预留 + 新请求上限 ≤ 可用预算`。远端只确认收到取消请求时，费用预留仍须保留到结算或明确免计费。

### 4.3 fan-out 宽度：关键路径与成本的权衡

拆得越细，每份越小，等最慢者的时间越短；但每个子 Agent 有固定开销 a，主 Agent 汇总每份结果还要 b。把串行要 W 秒的工作平均拆给 n 个子 Agent，每份耗时取均值 W/n 的指数分布（推导）：

```text
延迟  L(n) = a + (W/n) · H_n + b · n
成本  C(n) = n · a + W + b · n           （按 Agent 运行秒数计）
```

(W/n)·H_n ≈ W·(ln n + 0.577)/n 随 n 下降，b·n 随 n 线性上升，所以 b 相对 W 不大时 L(n) 先降后升，有一个最优宽度；成本 C(n) 随 n 单调上升，成本最优总是 n = 1。只要 b < W/4，L(2) − L(1) = b − W/4 < 0，拆开就能降延迟，延迟最优的宽度大于 1，和成本最优不重合；b ≥ W/4 时汇总开销太大，延迟最优也是 n = 1，两者重合，这时根本不该拆。

并发上限 K < n 时，子任务排队，L(n) 不再成立。拆成比 K 多的份数还有一点好处：排队把长尾摊平，一个慢的子任务只占一个槽，其他槽继续处理别的；但每个槽要串行付 n/K 次固定开销 a，拆得太细延迟又回升。

```python
# fan-out 宽度怎么选：串行要 W 秒的工作拆给 n 个子 Agent。
# 每个子 Agent 有固定开销 a（装配上下文、读任务描述、写总结），主 Agent 汇总每份结果花 b 秒。
# 推导（工作耗时取指数分布，均值 W/n）：
#   延迟 L(n) = a + (W/n)·H_n + b·n        成本 C(n) = n·a + W + b·n   （按 Agent 运行秒数计）
# 并发上限 K < n 时子任务排队，延迟用模拟算。
import heapq
import numpy as np

W, a, b, M = 600.0, 20.0, 5.0, 100_000          # 参数均为假设
H = lambda m: sum(1 / i for i in range(1, m + 1))
L = lambda n: a + W / n * H(n) + b * n
C = lambda n: n * (a + b) + W

show = (1, 2, 4, 8, 16, 32)
best = min(range(1, 65), key=L)
print("n     " + "".join(f"{n:6d}" for n in show))
print("延迟  " + "".join(f"{L(n):6.0f}" for n in show))
print("成本  " + "".join(f"{C(n):6.0f}" for n in show))
print(f"延迟最小的 n = {best}：L = {L(best):.0f}s，成本 {C(best):.0f}")
assert all(L(n) > L(n + 1) for n in range(1, best))          # 先降
assert all(L(n) < L(n + 1) for n in range(best, 64))         # 过了最优点就升：汇总开销 b·n 压过并行收益
assert best == 17 and C(best) > 1.6 * C(1)                # 延迟最优点的成本是串行的 1.64 倍

rng = np.random.default_rng(3)
for n in (4, best):                                          # 模拟核对 L(n)
    sim = a + rng.exponential(W / n, (M, n)).max(1) + b * n
    assert abs(sim.mean() - L(n)) < 5 * sim.std() / np.sqrt(M)


def makespan(durs, K):
    """K 个并发槽，按派发顺序排队执行，返回全部完成的时刻。"""
    slots = [0.0] * K
    for d in durs:
        heapq.heappush(slots, heapq.heappop(slots) + d)
    return max(slots)


K, R = 4, 20_000
cap = {}
for n in (4, 8, 16):
    lat = np.array([makespan(a + rng.exponential(W / n, n), K) for _ in range(R)]) + b * n
    cap[n] = lat.mean()
    print(f"并发上限 K={K}，n={n:2d}：延迟 {lat.mean():5.0f}s  成本 {C(n):5.0f}")
    if n == 4:                                               # n = K 时不排队，回到解析式
        assert abs(lat.mean() - L(4)) < 5 * lat.std() / np.sqrt(R)
assert cap[8] < cap[4]                  # 拆成 2K 份：排队把长尾摊平，延迟下降
assert cap[16] > cap[8] + 20            # 拆成 4K 份：每份的固定开销 a 在 K 个槽里串行累加，延迟回升
```

运行结果：

```text
n          1     2     4     8    16    32
延迟     625   480   352   264   227   256
成本     625   650   700   800  1000  1400
延迟最小的 n = 17：L = 226s，成本 1025
并发上限 K=4，n= 4：延迟   354s  成本   700
并发上限 K=4，n= 8：延迟   312s  成本   800
并发上限 K=4，n=16：延迟   352s  成本  1000
```

W = 600、a = 20、b = 5 时，延迟最优是 n = 17，延迟 226 秒，成本 1,025，是串行的 1.64 倍。n 从 16 到 32，延迟从 227 秒回升到 256 秒，成本从 1,000 涨到 1,400。并发上限 K = 4 时，n = 8 的延迟 312 秒比 n = 4 的 354 秒短，n = 16 又回到 352 秒。换种子 4、5、6，排队那三行的数字在 ±3 秒内浮动，三条 assert 都成立。

实际怎么选：先定延迟目标，在满足目标的宽度里选最窄的。宽度的上限再受 K 和预算约束（第 4.1 节）。

## 5 共享状态：写冲突、幂等写与权限边界

[共享状态与并发写](../multi-agent/README.md#43-共享状态与并发写) 用黑板演示了丢失更新，以及用版本号做乐观并发控制。运行时里还有三件事：

**重复送达**。同一份子结果会被提交多次：网络超时后客户端重试；进程崩溃恢复后重跑了已经提交过的子任务；异步队列通常是至少一次投递。合并层必须幂等。两种办法：

- 对同一份结果的重复投递，可以按任务路径、尝试号和字段去重。若不同尝试产生了不同内容，要明确采用合并、按版本替换还是仅接受一次成功提交。简单覆盖无法解决乱序写入。对外部业务写入，重试时保留原操作键，尝试号仅用于追踪。
- reducer 本身幂等、可交换、可结合（集合并就是），这样重复和乱序都不影响结果。LangGraph 的并行 worker 写同一个键时由 reducer 合并。它的文档没有要求 reducer 满足这些性质；源码 `pregel/_algo.py` 的 `apply_writes` 在应用同一个 super-step 的写入前，先按任务路径排序，所以框架内并行分支的合并顺序是确定的，不取决于谁先完成（2026-12 查阅 main 分支）。但这份确定性只在框架内部成立：结果经过自己的队列、重试或崩溃恢复再提交时，用列表追加当 reducer，乱序会改变列表顺序，重复送达会被追加两次。所以自己写的合并层仍要选幂等、可交换的 reducer。

**权限边界**。默认子 Agent 对共享状态只读，写只发生在两个地方之一：子 Agent 提交结果时写自己名下的字段；或者由主 Agent 在汇总时写。主 Agent 的计划、其他子 Agent 的字段，子 Agent 都不能写。这条规则要在合并层用代码检查，不能只写在交接包里请模型遵守。原因和 [过度拆分、信息丢失与协作失效](../multi-agent/README.md#8-过度拆分信息丢失与协作失效) 第 3 条一样：并行写者看不到彼此的决策，写集中才能保持一致。

**对外部世界的写**。注意区分尝试号与业务操作键。比如第 1 次尝试创建了工单，回复丢失后重派给第 2 次尝试。两份执行记录要分别计费，创建工单却要沿用同一个操作键。子 Agent 如果要改外部系统（提交代码、发消息、改数据库），那就不只是共享状态的问题了，是带副作用的工具调用，按 [有副作用工具的串行化](../../tools/tool-orchestration/README.md#55-有副作用工具的串行化) 串行化并带幂等键；并行的子 Agent 最好只做只读调查。

下面的合并层同时处理重复送达、越权写和乱序。验证方法：7 条消息取 720 种到达顺序，最终结果必须只有一种。

```python
# 结果回收：子 Agent 的结果可能重复送达（重试、恢复后重跑、at-least-once 队列）、乱序到达，
# 还可能越权写别人的字段。合并层用三条规则挡住：按 (子任务路径, 尝试号, 字段) 去重、按字段归属校验写权限、用可交换的 reducer 合并。
import itertools
import random


class ResultStore:
    def __init__(self, owners):
        self.owners = owners                    # 字段 → 允许写它的子任务路径；没登记的字段子 Agent 只读
        self.seen, self.data, self.rejected = set(), {}, []

    def submit(self, path, attempt, field, items):
        if self.owners.get(field) != path:      # 先查权限，越权写不占用幂等键
            self.rejected.append((path, field))
            return "forbidden"
        key = (path, attempt, field)            # 幂等键：同一子任务、同一次尝试、同一字段只算一次
        if key in self.seen:
            return "duplicate"
        self.seen.add(key)
        old = self.data.get(field, frozenset())
        self.data[field] = old | frozenset(items)   # 集合并：可交换、可结合、幂等，到达顺序不影响结果
        return "ok"


owners = {"sources/A": "A", "sources/B": "B", "sources/C": "C"}
msgs = [
    ("A", 1, "sources/A", ["a1", "a2"]),
    ("B", 1, "sources/B", ["b1"]),
    ("B", 1, "sources/B", ["b1"]),          # 网络重试，重复送达
    ("C", 2, "sources/C", ["c1", "c2"]),    # C 第 1 次崩溃，第 2 次成功
    ("C", 2, "sources/C", ["c1", "c2"]),    # 恢复后重放了同一条
    ("C", 2, "sources/A", ["c-wrong"]),     # C 想改 A 的字段
    ("A", 1, "plan", ["rewrite plan"]),     # 子 Agent 想改主 Agent 的计划
]

finals = set()
for perm in itertools.islice(itertools.permutations(msgs), 0, 5040, 7):   # 720 种到达顺序
    s = ResultStore(owners)
    statuses = [s.submit(*m) for m in perm]
    finals.add(tuple(sorted((k, tuple(sorted(v))) for k, v in s.data.items())))
    assert statuses.count("duplicate") == 2 and statuses.count("forbidden") == 2

print("不同到达顺序下的最终结果种数:", len(finals))
print(dict(list(finals)[0]))
assert len(finals) == 1                                           # 顺序无关
assert dict(list(finals)[0])["sources/A"] == ("a1", "a2")         # 越权写没有生效

# 对照：用列表追加做合并，重复送达会多算，且结果依赖顺序
random.seed(0)
naive = set()
for _ in range(200):
    m = msgs[:5]
    random.shuffle(m)
    out = []
    for _, _, _, items in m:
        out += items
    naive.add(tuple(out))
assert len(naive) > 1 and all(len(o) == 8 for o in naive)         # 8 条里有 3 条是重复的
```

运行结果：

```text
不同到达顺序下的最终结果种数: 1
{'sources/A': ('a1', 'a2'), 'sources/B': ('b1',), 'sources/C': ('c1', 'c2')}
```

先查权限再查幂等键：越权写不应该占掉一个合法的幂等键。

## 6 故障处理与任务树恢复

### 6.1 子 Agent 的四类故障

| 故障 | 现象 | 怎么检测 | 主 Agent 怎么处理 | 能不能自动重试 |
|---|---|---|---|---|
| 返回格式错 | 自由文本、缺字段、字段类型不对 | 按 `output_schema` 校验 | 把校验错误写回子 Agent，让它修一次；还不对就记为失败，保留原文作证据 | 修复重试 1 次 |
| 死循环 | 同一动作反复出现，步数涨到上限 | 子 Agent 循环里的重复检测（[三种失败模式与检测](../../runtime/loop-and-harness/README.md#7-三种失败模式与检测)） | 终止子 Agent，记为失败；不用同一份交接包重跑，重跑大概率还是循环 | 不重试；主 Agent 可以改写交接包重派 |
| 超时 | 到截止时间没交回结果 | 交接包里的 `deadline` | 取子 Agent 已有的部分结果（结论、已查到的来源），标注不完整 | 剩余时间够才重派，一般不重试 |
| 崩溃 | 进程、沙箱或连接断开，没有任何结果 | 子任务异常退出或心跳超时 | 环境问题可能是暂时的，同一份交接包重试 1 次；还失败就标为“恢复时重跑” | 重试 1 次 |

处理策略的差别来自故障原因。格式错和崩溃多半和这次运行的偶然性有关，再试一次有机会成功；死循环来自交接包本身（目标不清、边界不清），重跑同一份输入只会再循环一次，要么改交接包，要么放弃这个方向。超时要看原因：子任务本身太大，重跑还会超时，应该拆小；偶发的卡住才值得重派（第 3 节的对冲就是自动化的重派）。

超时时要能拿到部分结果，前提是子 Agent 持续把中间结论写到外部存储，而不是只在最后一步写。Anthropic 文中提到一条经验：告诉 Agent 某个工具在失败，让它自己调整，效果出奇地好。对应到这里，子 Agent 失败的原因（超时、哪个工具挂了）要写进主 Agent 收到的工具结果，让主 Agent 决定是换方向、重派还是接受缺失。

### 6.2 部分失败下的重试与补偿

一批 n 个子 Agent 里有几个失败，主 Agent 有三种选择：用已有结果继续并注明缺失；只重派失败的；整体失败。选哪个由任务定义，不由运行时猜：交接包里标“必须”的方向失败了才整体失败，其余缺失时继续。

重试要计入预算。重派的子 Agent 从同一个树账本里预留额度，重试的花费在 Trace 上用尝试号区分（第 8 节），否则成本报表里看不出钱花在重试上。

补偿只对有副作用的子 Agent 有意义。一个子 Agent 已经在外部系统里建了一条记录，后续子 Agent 失败导致整个任务放弃，那条记录要撤销。做法和 Saga 一样：每个有副作用的子任务登记一个补偿动作，放弃时按完成顺序的逆序执行补偿；补偿本身也要幂等，因为它也可能失败重试。只读的子 Agent 不需要补偿，这是“并行子 Agent 只读”的又一个好处。

### 6.3 检查点与只重跑失败的子树

[Event Log、Checkpoint 与 Resume](../../context/context-compaction/README.md#4-event-logcheckpoint-与-resume) 讲了单个 Agent 的事件日志与恢复：日志是事实，状态是日志的折叠，恢复时已有结果的步骤不重做。任务树上的规则是同一个思路，单位换成节点：

1. 每个节点（子任务）完成时，把它的终局结果写进检查点：成功、部分成功、确定性失败（死循环、格式修不好）。
2. 可重试的失败（崩溃）不写终局结果，只记录失败；
3. 恢复时从根往下走：检查点里有终局结果的节点直接用，不重跑；没有的节点重跑；中间节点在子节点都有结果后重新合并。

这样恢复只会重跑失败的那棵子树，以及它到根的路径上的合并。确定性失败写进检查点、恢复时不重跑，是有意的：恢复不该把已经确认会循环的子 Agent 再跑一遍。

LangGraph 的检查点机制是同一个思路（文档 2026-11-30 查阅）：每个 super-step 边界保存一次检查点，一个 super-step 里所有被调度的节点可能并行执行；某个节点失败时，同一 super-step 里已经成功的节点的写入作为 pending writes 保存下来，从这个 super-step 恢复时不重跑这些成功的节点。文档也写明只能从检查点（super-step 边界）恢复，节点函数内部没有中间检查点，所以节点里的副作用要自己保证幂等。

Anthropic 文中的做法和理由：Agent 有状态、错误会累积，重启代价大，所以系统要能从出错时 Agent 所在的位置恢复，配合重试逻辑和定期检查点这类确定性的保护。

叶子节点有副作用时，“完成后写检查点”和“副作用生效”之间可能崩溃：副作用生效了，检查点没写，恢复时又跑一遍。这就是叶子要带幂等键的原因（[重放和副作用：为什么恢复时不能重新执行](../../context/context-compaction/README.md#42-重放和副作用为什么恢复时不能重新执行)）。

### 6.4 实现：四类故障与子树恢复

任务树：A、B 是叶子，C 下面有 C1、C2，D、E 是叶子。B 第一次返回自由文本；C2 首跑时沙箱崩溃（重试一次仍崩）；D 死循环；E 太慢，到截止步数只交回部分结果。首跑后检查点落盘，第二次运行时环境恢复正常。

```python
# 子 Agent 的四类故障（格式错、死循环、超时、崩溃）各自怎么处理；任务树检查点恢复时只重跑失败的子树
import json

DEADLINE, REPEAT = 8, 3       # 截止步数；同一动作连续出现 3 次算死循环


def fake_agent(kind, run):
    """假子 Agent：逐步产出动作，最后产出结果。run 是第几次整体运行（1 首跑，2 恢复）。"""
    if kind == "crash" and run == 1:
        yield "search a"
        raise ConnectionError("sandbox died")
    if kind == "loop":
        while True:
            yield "search same query"
    steps = 10 if kind == "slow" else 2
    for i in range(steps):
        yield f"search {i}"
    yield {"summary": f"{kind} done", "sources": [f"doc-{kind}"]}


def valid(out):
    return isinstance(out, dict) and isinstance(out.get("summary"), str) and isinstance(out.get("sources"), list)


def run_child(kind, run, attempt):
    """执行一个子 Agent，返回 (status, result, steps)。status ∈ done / partial / failed。"""
    gen, actions = fake_agent(kind, run), []
    try:
        for step, item in enumerate(gen, 1):
            if not isinstance(item, str):                       # 子 Agent 交回结果
                if kind == "bad_once" and attempt == 1:
                    item = "here is my summary: ..."             # 第一次返回自由文本
                if not valid(item):
                    return "bad_format", None, step
                return "done", item, step
            actions.append(item)
            if len(actions) >= REPEAT and len(set(actions[-REPEAT:])) == 1:
                return "failed", {"reason": "loop", "last": item}, step
            if step >= DEADLINE:                                # 到截止步数：交回已有的部分
                return "partial", {"summary": "incomplete", "sources": [], "done_steps": actions}, step
    except ConnectionError as e:                                # 子 Agent 进程或沙箱崩溃
        return "crashed", {"reason": str(e)}, len(actions)


def supervise(path, kind, run, log):
    """主 Agent 侧的处理策略：格式错带错误信息重试一次；崩溃重试一次；死循环和超时不重试。"""
    for attempt in (1, 2):
        status, res, steps = run_child(kind, run, attempt)
        log.append((path, attempt, status))
        if status == "bad_format" and attempt == 1:
            continue                                           # 把“格式不符合 schema”写回，再给一次机会
        if status == "crashed" and attempt == 1:
            continue                                           # 环境故障可能是暂时的
        if status == "bad_format":
            status = "failed"
        if status == "crashed":
            status = "failed_retryable"                        # 留给恢复时重跑
        return status, res


TREE = {"A": "ok", "B": "bad_once", "C": {"C1": "ok", "C2": "crash"}, "D": "loop", "E": "slow"}
side_effects = []                                               # 叶子任务完成时写一次外部存储


def run_tree(tree, run, ckpt, prefix="", log=None):
    results = {}
    for name, spec in tree.items():
        path = prefix + name
        if path in ckpt and ckpt[path]["status"] in ("done", "partial", "failed"):
            results[name] = ckpt[path]                         # 检查点里已有终局结果：不重跑
            continue
        if isinstance(spec, dict):                             # 中间节点：先跑子树，再合并
            sub = run_tree(spec, run, ckpt, path + "/", log)
            ok = all(r["status"] in ("done", "partial") for r in sub.values())
            entry = {"status": "done" if ok else "failed_retryable",
                     "result": {k: v["status"] for k, v in sub.items()}}
            log.append((path, 1, "merge"))
        else:
            status, res = supervise(path, spec, run, log)
            entry = {"status": status, "result": res}
            if status == "done":
                side_effects.append(f"{path}:write")
        if entry["status"] != "failed_retryable":
            ckpt[path] = entry                                 # 只把终局结果写进检查点
        results[name] = entry
    return results


ckpt, log1 = {}, []
r1 = run_tree(TREE, run=1, ckpt=ckpt, log=log1)
print("首跑:", {k: v["status"] for k, v in r1.items()})
saved = json.dumps(ckpt)                                        # 进程退出，检查点落盘

ckpt2, log2 = json.loads(saved), []
r2 = run_tree(TREE, run=2, ckpt=ckpt2, log=log2)
print("恢复:", {k: v["status"] for k, v in r2.items()})
print("恢复时执行的节点:", [(p, s) for p, _, s in log2])

assert [s for p, _, s in log1 if p == "B"] == ["bad_format", "done"]       # 格式错重试一次就好
assert [s for p, _, s in log1 if p == "C/C2"] == ["crashed", "crashed"]   # 崩溃重试一次仍失败
assert r1["D"]["status"] == "failed" and r1["D"]["result"]["reason"] == "loop"
assert r1["E"]["status"] == "partial"                                     # 超时交回部分结果
assert r1["C"]["status"] == "failed_retryable"
assert {p for p, _, _ in log2} == {"C/C2", "C"}                            # 恢复只重跑失败的子树
assert r2["C"]["status"] == "done" and r2["D"]["status"] == "failed"       # 死循环不自动重跑
assert sorted(side_effects) == ["A:write", "B:write", "C/C1:write", "C/C2:write"]  # 每个叶子只写一次
```

运行结果：

```text
首跑: {'A': 'done', 'B': 'done', 'C': 'failed_retryable', 'D': 'failed', 'E': 'partial'}
恢复: {'A': 'done', 'B': 'done', 'C': 'done', 'D': 'failed', 'E': 'partial'}
恢复时执行的节点: [('C/C2', 'done'), ('C', 'merge')]
```

恢复时只执行了 C2 和 C 的合并。D 在检查点里是确定性失败，没有被重跑；A、B、C1 的外部写入各只发生一次。

## 7 取消与预算传播

### 7.1 取消信号怎么往下传

用户取消主任务、主任务超预算或超时，都要让整棵树停下来。分进程内和跨进程两种情况。

**进程内：结构化并发**。父任务结束之前，它派生的所有子任务必须已经结束。Python 的 `asyncio.TaskGroup` 就是这个语义，文档（Python 3.11，2026-11-30 查阅）写明：`async with` 退出时等待组内所有任务完成；组内任务第一次以非取消异常失败时，其余任务被取消；`async with` 的主体因异常退出（包括父任务被取消）时，按同样方式处理，其余任务被取消并等待它们结束。所以父任务被取消，取消会自动传到所有子任务，而且父任务返回时子任务一定都结束了。

**截止时间往下传**。每一层的超时取“树的绝对截止时间减去现在”，不是自己的固定值（[超时不等于没执行](../../tools/tool-orchestration/README.md#61-超时不等于没执行) 引的 Google SRE 的 deadline 传递）。这样即使取消信号丢了，子任务也会在树的截止时间到达时自己停下。

**跨进程：取消是请求，不是保证**。

- MCP 的 `notifications/cancelled`（规范 2025-11-25 版，2026-11-30 查阅）：任一方都可以发；接收方应当停止处理、释放资源、不再发响应；但如果请求已完成、未知或不能取消，接收方可以忽略。规范专门说明取消通知可能在处理完成甚至响应发出之后才到，双方必须处理这种竞争。
- MCP Tasks（同一版本引入，标为实验性）：用 `tasks/cancel` 取消，接收方必须在响应前把任务置为 `cancelled`，即使执行仍在继续直到完成或失败，任务也必须保持 `cancelled`；对已是终止态的任务，取消请求以 `-32602` 拒绝。2026-07-28 版把 Tasks 移出核心协议，改成官方扩展 `io.modelcontextprotocol/tasks`：去掉阻塞式的 `tasks/result`，改为用 `tasks/get` 轮询，新增 `tasks/update` 让客户端补输入，去掉 `tasks/list`（[changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)，2026-12 查阅）。本节按 2025-11-25 版写，接新版服务端时把 `tasks/result` 换成轮询 `tasks/get`。
- A2A 的 `CancelTask`（规范 1.0，2026-11-30 查阅）：服务端尝试取消，规范写明不保证成功；对已完成、失败或已取消的任务返回 `TaskNotCancelableError`。

三份规范共同的含义：发出取消之后，主 Agent 不能假设子任务已经停了。在途的模型调用可能照样计费，已经发出的写操作可能已经生效。所以取消之后还要做三件事：等待取消确认或者等到截止时间；把在途调用按 [预算用完时还有调用在途](../../runtime/loop-and-harness/README.md#64-预算用完时还有调用在途) 记为“已取消”或“结果未知”；对可能已生效的写操作走第 6.2 节的补偿。

### 7.2 孤儿任务

孤儿是父任务已经结束、自己还在跑的子任务。它占着并发槽和沙箱，继续花钱，可能继续写共享状态，写的结果没人读。来源：

- 进程内用“派出即不管”的方式起子任务（`create_task` 后不持有、不等待），父任务被取消时它们没收到取消；
- 跨进程的子任务，取消通知丢了，或者对方忽略了（7.1 节的 MAY）；
- 主 Agent 进程崩溃，没有机会发取消。

处理：进程内一律用结构化并发；跨进程的子任务持有一个租约，定期续约，主 Agent 那边负责续约，主 Agent 消失后租约过期，子任务自己停（这是常见做法，不是上述协议的规定）；运维上定期扫描“父任务已终止、自己还在运行”的任务，作为一个告警指标。

### 7.3 实现：结构化取消与孤儿

三个子 Agent 分别要跑 3、6、9 步，每步 0.10 美元、10 毫秒，预算 1 美元。结构化版本里，c2 预留失败时通知父任务取消整棵树；对照版本派出后不跟踪，c0 完成时用户取消父任务。

```python
# 取消与预算传播：子 Agent 从整棵树共用的账本里预留额度；预算用完时父任务取消整棵树。
# 对照：用 create_task 派出后不跟踪，父任务被取消后子任务继续跑、继续花钱，成了孤儿。
import asyncio


class Budget:
    """一棵任务树共用的账本：先预留再调用，返回后按实际花费结算。"""
    def __init__(self, limit):
        self.limit, self.spent, self.reserved = limit, 0.0, 0.0

    def reserve(self, amt):
        if self.spent + self.reserved + amt > self.limit + 1e-9:
            return False
        self.reserved += amt
        return True

    def settle(self, reserved, actual):
        self.reserved -= reserved
        self.spent += actual


COST, STEP_TIME = 0.10, 0.01          # 每步花 0.10 美元、10 毫秒；按单步最大花费 0.10 预留
STEPS = (3, 6, 9)                     # 三个子 Agent 各要跑的步数，全跑完共 18 步 = 1.80 美元


async def child(name, steps, budget, events, on_exhaust):
    done = 0
    try:
        for _ in range(steps):
            if not budget.reserve(COST):
                events.append((name, "budget_exhausted"))
                on_exhaust()                      # 通知父任务：树的预算用完了
                await asyncio.Event().wait()      # 不再发调用，等父任务传来的取消
            try:
                await asyncio.sleep(STEP_TIME)    # 一次在途的模型调用
                budget.settle(COST, COST)
            except asyncio.CancelledError:
                budget.settle(COST, 0.0)          # 在途调用被取消：退回预留（假设取消的调用不计费）
                raise
            done += 1
        events.append((name, "done"))
    except asyncio.CancelledError:
        events.append((name, f"canceled_after_{done}"))
        raise


async def structured(limit):
    """结构化并发：TaskGroup 退出前，所有子任务一定已经结束。"""
    budget, events = Budget(limit), []
    me = asyncio.current_task()
    try:
        async with asyncio.TaskGroup() as tg:
            for i, s in enumerate(STEPS):
                tg.create_task(child(f"c{i}", s, budget, events, me.cancel))
    except asyncio.CancelledError:
        events.append(("parent", "canceled"))
    return budget, events


async def fire_and_forget(limit):
    """派出后不跟踪；c0 完成时用户取消了父任务。"""
    budget, events, spawned = Budget(limit), [], []
    me = asyncio.current_task()
    user_cancel = asyncio.Event()

    async def watch_c0():
        await spawned[0]
        user_cancel.set()

    try:
        for i, s in enumerate(STEPS):
            spawned.append(asyncio.create_task(child(f"c{i}", s, budget, events, lambda: None)))
        asyncio.create_task(watch_c0())
        await user_cancel.wait()
        raise asyncio.CancelledError              # 父任务被取消，但没有把取消传给子任务
    except asyncio.CancelledError:
        events.append(("parent", "canceled"))
    spent_at_parent_end = budget.spent
    orphans = sum(not t.done() for t in spawned)
    await asyncio.gather(*spawned)                # 没人取消它们：孤儿一直跑到自己结束
    return budget, events, orphans, spent_at_parent_end


async def main():
    b, ev = await structured(limit=1.0)
    print("结构化:", ev, f"spent={b.spent:.2f} reserved={b.reserved:.2f}")
    assert ev[-1] == ("parent", "canceled")
    assert {n for n, _ in ev if n != "parent"} == {"c0", "c1", "c2"}   # 每个子任务都有终局事件
    assert ("c0", "done") in ev and ("c2", "done") not in ev
    assert b.spent <= 1.0 + 1e-9 and abs(b.reserved) < 1e-9             # 预留制不超支；取消后预留全部退回

    b2, ev2, orphans, at_end = await fire_and_forget(limit=10.0)
    print(f"不跟踪: 父任务结束时孤儿 {orphans} 个，已花 {at_end:.2f}，最终花 {b2.spent:.2f}")
    assert orphans == 2                                                  # c1、c2 还在跑
    assert abs(b2.spent - COST * sum(STEPS)) < 1e-9                      # 18 步全跑完：取消后还在花钱
    assert b2.spent - at_end > 0.5

    # 截止时间向下传：子任务的超时取“树的绝对截止时间 − 现在”，不是自己的固定值
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 0.05
    t0 = loop.time()
    try:
        await asyncio.wait_for(asyncio.sleep(1), timeout=max(0.0, deadline - loop.time()))
    except TimeoutError:
        pass
    assert loop.time() - t0 < 0.5


asyncio.run(main())
```

运行结果：

```text
结构化: [('c0', 'done'), ('c2', 'budget_exhausted'), ('c1', 'canceled_after_3'), ('c2', 'canceled_after_3'), ('parent', 'canceled')] spent=0.90 reserved=0.00
不跟踪: 父任务结束时孤儿 2 个，已花 0.90，最终花 1.80
```

结构化版本里，第 4 轮 c1 预留成功、c2 预留失败（0.9 + 0.1 + 0.1 > 1.0），c2 触发取消，c1 的在途调用被取消、预留退回，最终花 0.90 美元，账本里没有残留的预留。对照版本里父任务结束时还有 2 个子任务在跑，它们一直跑完，最终花 1.80 美元，是父任务结束时的 2 倍。这里给对照版本放宽了预算（10 美元），是为了显示孤儿会一直跑；如果它们共用一个 1 美元的账本，账本能挡住超支，挡不住它们继续占着并发槽和沙箱。

## 8 可观测：任务树的 Trace 与归因

[Trace 的数据模型](../../services/tracing-replay/README.md#2-trace-的数据模型) 讲了 Span 树和自身耗时，第 4.1 节讲了 OpenTelemetry GenAI 约定里的 `invoke_agent` Span。任务树的 Trace 结构是：主 Agent 一个 `invoke_agent` 根 Span；每个子 Agent 一个 `invoke_agent` 子 Span，挂在派发它的那次主 Agent 调用下面；子 Agent 的 `chat`、`execute_tool` 挂在自己的 `invoke_agent` 下面。每个 Span 带 `task_path` 和尝试号作为属性。

几个任务树特有的规则：

- **异步派发的子 Agent 用 Span Link**。子任务进了队列，几分钟后才被执行，执行时开新的 Trace，用 Span Link 指回派发它的 Span（[异步与长任务](../../services/tracing-replay/README.md#43-异步与长任务)）。同步和 fan-out 的子 Agent 直接做子 Span。
- **重试是新的 Span，不是覆盖**。同一个子任务的第 2 次尝试是一个新的 Span，`attempt = 2`；这样重试的耗时和成本能单独统计。
- **跨进程用 `traceparent` 传**。远端子 Agent 的请求头里带上派发 Span 的上下文，对方以它为父开 Span（[跨进程传播](../../services/tracing-replay/README.md#23-跨进程传播)）。

**成本归因**：一个子 Agent 的成本是它整棵子树的成本之和，包括它的重试；主 Agent 自身的成本是总成本减去所有子 Agent 子树。这样能回答“子 Agent 值不值”（[归因到谁](../../services/tracing-replay/README.md#75-归因到谁)）。

**失败归因**：父 Span 的错误可能由子调用传播。最深的错误 Span 只是排查起点。例如子任务报告超时，原因可能是父任务排队过久，传下去的时间预算已接近耗尽。应核对各层的时间线、传入参数、取消事件和上游状态。

```python
# 任务树的 Trace：每个子 Agent 一个 invoke_agent Span，模型调用和工具调用挂在它下面。
# 归因三件事：每个子 Agent 子树的成本、失败从哪个叶子冒上来、重试花掉的钱算在谁头上。
from collections import defaultdict

spans = [  # (span_id, parent_id, name, agent, cost_usd, status, attempt)
    ("r",  None, "invoke_agent lead",   "lead", 0.00, "error", 1),
    ("l1", "r",  "chat",                "lead", 0.04, "ok",    1),
    ("a",  "r",  "invoke_agent search", "A",    0.00, "ok",    1),
    ("a1", "a",  "chat",                "A",    0.12, "ok",    1),
    ("a2", "a",  "execute_tool web",    "A",    0.01, "ok",    1),
    ("b",  "r",  "invoke_agent search", "B",    0.00, "error", 1),
    ("b1", "b",  "chat",                "B",    0.30, "ok",    1),
    ("b2", "b",  "execute_tool web",    "B",    0.00, "error", 1),   # 超时
    ("b3", "b",  "execute_tool web",    "B",    0.00, "error", 2),   # 重试再超时
    ("b4", "b",  "chat",                "B",    0.25, "ok",    2),
    ("c",  "r",  "invoke_agent code",   "C",    0.00, "ok",    1),
    ("c1", "c",  "chat",                "C",    0.08, "ok",    1),
    ("l2", "r",  "chat",                "lead", 0.05, "ok",    1),
]
kids, by_id = defaultdict(list), {}
for s in spans:
    by_id[s[0]] = s
    kids[s[1]].append(s[0])


def subtree_cost(sid):
    return by_id[sid][4] + sum(subtree_cost(c) for c in kids[sid])


def error_origin(sid):
    """定位最深的出错 Span，作为排查起点。还需核对父层的预算、参数和取消事件。"""
    bad = [c for c in kids[sid] if by_id[c][5] == "error"]
    return error_origin(bad[0]) if bad else sid


total = subtree_cost("r")
per_agent = {by_id[c][3]: round(subtree_cost(c), 2) for c in kids["r"] if by_id[c][2].startswith("invoke_agent")}
lead_self = round(total - sum(per_agent.values()), 2)
retry_cost = sum(s[4] for s in spans if s[6] > 1)
print(f"总成本 {total:.2f}；主 Agent 自身 {lead_self}；各子 Agent {per_agent}")
print("失败根因:", error_origin("r"), by_id[error_origin("r")][2], "；重试花费", round(retry_cost, 2))

assert abs(total - 0.85) < 1e-9
assert per_agent == {"A": 0.13, "B": 0.55, "C": 0.08} and lead_self == 0.09
assert error_origin("r") == "b2"                       # 根因是 B 的工具超时，不是 lead 或 B 本身
assert round(per_agent["B"] / total, 2) == 0.65        # 一个失败的子 Agent 花了全树 65% 的钱
assert round(retry_cost / per_agent["B"], 2) == 0.45   # 其中 45% 花在重试上
```

运行结果：

```text
总成本 0.85；主 Agent 自身 0.09；各子 Agent {'A': 0.13, 'B': 0.55, 'C': 0.08}
失败根因: b2 execute_tool web ；重试花费 0.25
```

全树 0.85 美元，失败的子 Agent B 花了 0.55 美元，占 65%，其中 0.25 美元（45%）花在第 2 次尝试上；根因是 B 的第一次 `execute_tool web` 超时，不是主 Agent 也不是 B 的模型调用。只看根 Span 的 Error 状态，这些都看不出来。

Anthropic 文中提到，加上完整的生产 Trace 后才能系统地诊断 Agent 为什么失败；他们监控 Agent 的决策模式和交互结构，而不监控单个对话的内容。后一点对应 [隐私、保留与访问控制](../../services/tracing-replay/README.md#8-隐私保留与访问控制) 的隐私要求：归因用的结构化字段（路径、尝试号、成本、状态）和对话正文分开存。

## 9 协议层：MCP 与 A2A 在运行时里各管什么

调用同一进程中的函数时，父任务通常能追踪执行对象。请求一旦交给独立服务，连接、任务、业务结果就有了不同的生命周期。MCP 面向能力调用，A2A 面向独立 Agent 之间的消息与任务。两者都有长任务机制，选择时要看由谁解释目标、维护状态和交付结果。工具接口见 [MCP](../../tools/tool-use-mcp/README.md#6-mcp)。

| 子 Agent 在哪 | 怎么调用 | 生命周期在谁手里 | 取消 | 恢复时 |
|---|---|---|---|---|
| 同一进程 | 函数调用或工具 | 父任务 | 请求取消，等待子任务完成清理 | 载入检查点，核对未决写入 |
| MCP 2025-11-25 实验性任务 | `tools/call` 携带 `task` 参数 | 接收方，保留期字段 `ttl` | 支持时用 `tasks/cancel` | `tasks/get` 查状态，`tasks/result` 取结果 |
| MCP 2026-07-28 [Tasks 扩展](https://modelcontextprotocol.io/extensions/tasks/overview) | 双方声明支持扩展，服务端可返回任务句柄 | 接收方，保留期字段 `ttlMs` | `tasks/cancel` | `tasks/get` 轮询状态与结果，需补充信息时用 `tasks/update` |
| 另一个团队或组织的 Agent | A2A `SendMessage` / `SendStreamingMessage` | 远端，A2A Task | `CancelTask`，尽力而为 | 有 taskId 就 `GetTask`，或用 `SubscribeToTask` 重新订阅 |

### 9.1 A2A 跨服务任务

跨服务委派中，一次通信、一次任务和一份成果的生命周期各不相同。按 [A2A 1.0 规范](https://a2a-protocol.org/v1.0.0/specification/)，客户端要根据响应类型选择后续动作。询问评测服务支持哪些指标，可能当场得到回复。要求服务评测候选模型时，对方可能要先确认数据集版本，再分配计算资源、运行评测并返回报告。客户端需要保存任务标识，才能在通知中断后继续查询进度。

**先选择接口**。客户端读取服务方的 Agent Card，检查声明的技能、输入输出形式和可选能力。从 `supportedInterfaces` 按偏好顺序选出双方都能使用的协议版本和传输绑定，使用该项的地址及租户信息。业务软件的发布版本与接口中的 `protocolVersion` 分开演进。卡片描述了服务能处理什么，服务端仍需核对本次请求的身份、授权与资源范围。

**消息、任务与成果**。`Message` 表示一次通信，包含一个或多个 `Part`，可承载文本、结构化内容或文件。`Task` 是具有独立状态的工作单元。`Artifact` 表示任务产生的成果，可分片传输。`SendMessage` 可以直接返回 `Message`，也可以返回 `Task`。若对方只返回消息，客户端没有可供查询的远端任务 ID。

| 标识 | 模型评测中的用途 | 约束 |
|---|---|---|
| `messageId` | 提交评测目标与补充数据集版本各用一条新消息 | 服务可据此识别重复消息，业务去重仍需单独约定 |
| `contextId` | 关联对同一个候选模型的多轮讨论 | 同一上下文可以关联多次评测任务 |
| `taskId` | 关联待补充输入的评测任务，对应 `Task.id` | 沿用原任务时需检查状态，终态任务不能继续接收消息 |
| `artifactId` | 区分同一任务的指标摘要和错误明细 | 一份成果可能有多个分片，首片到达时内容未必完整 |

```mermaid
sequenceDiagram
    participant C as 评测客户端
    participant R as 远端评测服务
    C->>R: SendMessage 提交候选模型与评测目标
    R-->>C: Task T7 等待数据集版本
    Note over C: 保存任务 T7 与上下文 C2
    C->>R: SendMessage 补充数据集版本，关联 T7、C2 和新消息 ID
    R-->>C: T7 正在运行
    Note over C,R: 通知中断，任务可能仍在进行
    C->>R: GetTask 查询 T7
    R-->>C: T7 已完成，返回指标摘要和错误明细
    Note over C: 核对模型、数据集与运行编号，按业务键登记
```

图中第二次发送要求立即返回。等待式请求则可以持续到任务中断或结束。若需要增量结果，先确认对方支持流式传输，再选 `SendStreamingMessage`。流的第一项可能是单条消息，也可能是任务快照，只有后者才有后续状态与成果事件。长时间离线的客户端还可以在服务声明支持时设置推送，收到通知后读取任务现状。

**状态决定客户端能做什么**。为便于阅读，表里省略枚举前缀 `TASK_STATE_`。

| 观察到的状态 | 本地处理 |
|---|---|
| `SUBMITTED`、`WORKING` | 等待、按预算轮询或订阅现有任务 |
| `INPUT_REQUIRED` | 向用户索取缺失条件，以新消息继续原任务 |
| `AUTH_REQUIRED` | 等待身份验证流程完成，依据服务约定恢复 |
| `COMPLETED` | 读取并验证成果，检查是否满足本地交付条件 |
| `FAILED`、`REJECTED`、`CANCELED` | 记录终态，核对已发生的业务效果。若要重新评测，先核对权限和剩余额度 |
| `UNSPECIFIED` 或未识别状态 | 保留原始值，查询当前快照或交给人工判断 |

`SubscribeToTask` 用于未结束的任务。它在订阅开始时先返回当前快照。若查询时仍在运行，订阅时却已完成，服务可以拒绝这次订阅。客户端再次读取 `GetTask`，无须重新发起评测。`CancelTask` 允许重复请求，但任务可能已经完成，取消也不会自动撤销已经生效的操作。

### 9.2 断线后恢复与重复通知

断线后先看本地有没有保存任务 ID。已保存时，先调用 `GetTask` 查原任务。若服务已经启动评测，客户端却在收到响应前断线，就要按提交前保存的业务键查询远端运行记录。`TaskNotFoundError` 也可能表示不可访问、已过期或已清理。贸然重发可能产生两次计算费用。若服务不提供核对渠道，保留“结果待确认”状态，详见[写操作恢复](../../context/context-compaction/README.md#42-重放和副作用为什么恢复时不能重新执行)。

下例模拟查询与订阅之间任务恰好完成的情况。假定客户端提交前生成 `eval-7`，业务约定同一键只对应一次评测。`run-21` 是评测系统分配的运行编号。示例用内存字典模拟串行处理已核验的任务快照。

```python
terminal = {"COMPLETED", "FAILED", "CANCELED", "REJECTED"}

def next_action(state, streaming):
    if state in terminal:
        return "verify" if state == "COMPLETED" else "reconcile"
    if state == "INPUT_REQUIRED":
        return "ask"
    if state == "AUTH_REQUIRED":
        return "wait_for_auth"
    if state in {"SUBMITTED", "WORKING"}:
        return "subscribe" if streaming else "poll"
    return "inspect"

assert next_action("INPUT_REQUIRED", True) == "ask"
assert next_action("WORKING", True) == "subscribe"
# 订阅时服务端已结束。再次 GetTask，读取最终快照。
delivered = {}

def register(key, run_id):
    if key not in delivered:
        delivered[key] = run_id
        return "registered"
    return "duplicate" if delivered[key] == run_id else "conflict"

snapshots = [("COMPLETED", "run-21"), ("COMPLETED", "run-21")]
outcomes = [register("eval-7", run_id) for state, run_id in snapshots
            if next_action(state, True) == "verify"]
assert outcomes == ["registered", "duplicate"]
assert register("eval-7", "run-22") == "conflict"
assert delivered == {"eval-7": "run-21"}
assert not any(next_action(s, True) == "subscribe" for s in terminal)
assert next_action("UNSPECIFIED", True) == "inspect"
```

并发处理通知时，应由持久化存储保证业务键唯一，并原子地完成登记。两个不同运行编号出现在同一业务键下，可能意味着服务执行了两次。应保留冲突记录，暂停后续交付，核对远端运行与计费明细。本地登记去重只能防止重复接收成果，无法追回重复执行产生的费用。

### 9.3 成果分片与任务终态

假设评测服务先发一份指标摘要，再逐批发回错误明细。按照 [A2A 1.0 第 4.1.7 和 4.2.2 节](https://a2a-protocol.org/v1.0.0/specification/)，成果标识只保证在任务内唯一。客户端还要区分服务与任务。`append` 为真时把内容追加到同一成果，`lastChunk` 为真时这份成果的最后一片已到。另一份成果可能仍在生成，任务也可能随后失败。

```mermaid
sequenceDiagram
    participant R as 远端评测服务
    participant C as 评测客户端
    R-->>C: T7 指标摘要 A 完整送达
    Note over C: 保存 A，任务仍在进行
    R-->>C: T7 错误明细 B 的第一部分
    Note over R,C: 通知中断
    C->>R: GetTask 查询 T7
    R-->>C: T7 完成，附完整的 A 与 B
    Note over C: 用完整快照替换草稿，核对两份成果
```

示例假设双方约定完成时可取回两份完整成果，且正常连接上的更新按序送达。用字符串代替单个文本 `Part`，给定一条流中的 `(任务, 成果, 内容, 是否追加, 是否最后一片)`。重复接收最后一片时，以下代码会实际演示误拼接。

```python
parts, ended = {}, set()


def receive(task, artifact, text, append, last):
    key = task, artifact
    if append and key not in parts:
        return 'fetch_snapshot'
    parts[key] = parts[key] + text if append else text
    if last:
        ended.add(key)
    else:
        ended.discard(key)
    return 'stored'


receive('T7', 'A', 'failed=2', False, True)
assert ('T7', 'A') in ended and ('T7', 'B') not in ended
receive('T7', 'B', 'case-1,', False, False)
assert receive('T8', 'B', 'case-2,', True, True) == 'fetch_snapshot'
for _ in range(2):  # 同一条增量被投递两次
    receive('T7', 'B', 'case-2,', True, True)
assert parts['T7', 'B'] == 'case-1,case-2,case-2,'

# 取回完成时的完整快照，仅替换 T7 的成果。重复应用快照不改变结果。
for _ in range(2):
    for aid, text in [('A', 'failed=2'), ('B', 'case-1,case-2,')]:
        receive('T7', aid, text, False, True)
assert parts['T7', 'B'] == 'case-1,case-2,'
```

若两条合法增量恰好是相同文字，按文本哈希去重也会丢字。规范第 3.7 节说明重连期间可能丢失状态消息，历史记录也未必完整。客户端应在切换快照时停用旧订阅的迟到事件。没有可重建的快照或额外约定的分片序号时，保留缺口，向服务方核对原始成果。应用自己控制的有序事件流可以采用[快照与高水位](../../services/event-protocol/README.md#3-让界面可以重建)。

## 10 八路并行任务的等待时间与预算

假设一个调研任务拟派出 8 个子 Agent，耗时独立，服从均值 60 秒的指数分布。预算 2 美元，主 Agent 预留 0.20 美元。本例为每个子 Agent 设置可强制执行的 0.30 美元额度上限。历史费用的 P95 可用于估计常见开销，但不能保证单次费用不超过这个数。

```python
# 数值例子：一个调研任务派 8 个子 Agent。耗时取指数分布、均值 60 秒；预算 2 美元；单个子 Agent 最多花 0.30 美元。
import math
import numpy as np

mu, n, D, h = 60.0, 8, 120.0, 90.0
H = lambda m: sum(1 / i for i in range(1, m + 1))

wait_all = mu * H(n)                                   # 等全部
wait_6 = mu * (H(n) - H(n - 6))                         # 等前 6 个
p = 1 - math.exp(-D / mu)
done_D, all_D = n * p, p ** n                           # 截止 120 秒
hedge_one = mu * (1 - math.exp(-h / mu) / 2)            # 对冲 h = 90 秒，单个子任务的期望耗时
extra = n * math.exp(-h / mu)                           # 期望多发几个副本
t = np.linspace(0, 40 * mu, 400_001)                    # 对冲后 8 个取最慢：对 1 − F(t)^n 积分（F 见第 3.1 节）
F = np.where(t <= h, 1 - np.exp(-t / mu), 1 - np.exp(-h / mu) * np.exp(-2 * (t - h) / mu))
hedge_max = float(np.trapezoid(1 - F ** n, t))

B, c_child, lead = 2.00, 0.30, 0.20                     # 预算、单个子 Agent 上限、主 Agent 规划加汇总
max_children = int((B - lead) // c_child)               # 预留制下同时能放行的子 Agent 数

print(f"等全部 {wait_all:.0f}s；等前 6 个 {wait_6:.0f}s；截止 {D:.0f}s 平均完成 {done_D:.2f}/8，全完成概率 {all_D:.2f}")
print(f"对冲 h={h:.0f}s：单个 {hedge_one:.1f}s，平均多发 {extra:.2f} 个副本，8 个取最慢 {hedge_max:.0f}s；预算可同时放行 {max_children} 个子 Agent")
assert round(wait_all) == 163 and round(wait_6) == 73
assert round(done_D, 2) == 6.92 and round(all_D, 2) == 0.31
assert round(hedge_one, 1) == 53.3 and round(extra, 2) == 1.79 and round(hedge_max) == 125
assert max_children == 6                                # 8 个里有 2 个要等前面的结算后才放行
```

运行结果：

```text
等全部 163s；等前 6 个 73s；截止 120s 平均完成 6.92/8，全完成概率 0.31
对冲 h=90s：单个 53.3s，平均多发 1.79 个副本，8 个取最慢 125s；预算可同时放行 6 个子 Agent
```

下面前四项假设八个子任务都能同时启动，并有足够的资源派出对冲副本。最后一项单独检验预算。只有六个可用名额时，应按实际排队过程重算等待时间。

- 等全部：60 × H_8 = 60 × 2.718 ≈ 163 秒。
- 只等前 6 个：60 × (H_8 − H_2) = 60 × 1.218 ≈ 73 秒，不到一半。代价是每次丢掉最慢的 2 个方向。
- 截止 120 秒：平均完成 8 × (1 − e⁻²) ≈ 6.92 个，8 个全完成的概率只有 0.31。
- 对冲 h = 90 秒：单个子任务期望 60 × (1 − e^{−1.5}/2) ≈ 53.3 秒；8 个平均多发 8 × e^{−1.5} ≈ 1.79 个副本，指数分布下期望成本不变；8 个取最慢降到约 125 秒。
- 主 Agent 预留 0.20 美元后，第一批最多可放行 ⌊(2.00 − 0.20) / 0.30⌋ = 6 个子任务。首批若都用足额度，剩下两项就无法启动。若要求八项全部完成，每项均分额度只有 0.225 美元，必须缩小任务范围、重分额度或追加预算。仅靠排队不能解决总额不足。

## 11 并发阻塞、取消失效与重复写入的排查

**1. 嵌套派发耗尽执行槽位**

- 现象：任务一直不结束，CPU 和 token 消耗都接近 0；Trace 里一批子 Agent 的 Span 都开着，下面没有新的调用。
- 原因：子 Agent 等孙 Agent 时占着并发槽，槽被等待者占满，孙 Agent 拿不到槽（第 4.2 节）。
- 排查：统计“占着槽、但处于等待子任务状态”的 Agent 数，等于 K 时就是这个问题。
- 处理：等待时释放槽；每层独立的槽池；限制委派深度。

**2. 子 Agent 把预算花完，主 Agent 没钱汇总**

- 现象：Trace 里子 Agent 都成功了，最终答案缺失或只有一句话；任务以“超预算”结束。
- 原因：主 Agent 的汇总没有预留，子 Agent 共用的账本被花光（第 4.1 节）。
- 排查：看超预算时刻主 Agent 处于哪个阶段。
- 处理：派发子 Agent 之前先给主 Agent 预留汇总额度。

**3. 取消后账单还在涨**

- 现象：用户取消任务后几分钟内，这个任务的 token 计量还在增加。
- 原因：子任务是派出即不管的，没收到取消；或者远端子 Agent 忽略了取消（MCP 的 MAY、A2A 的尽力而为）。
- 排查：按 `task_path` 查父任务终止时间之后还有新 Span 的子任务。
- 处理：进程内用结构化并发；截止时间往下传；远端子任务加租约；把“父终止后的花费”做成指标。

**4. 恢复后外部写入重复**

- 现象：恢复后外部系统里出现两条一样的记录，或者共享状态里一份结果被合并了两次。
- 原因：叶子在副作用生效之后、写检查点之前崩溃；合并层对重复提交不幂等（第 5 节、第 6.3 节）。
- 排查：按幂等键查重复；对比检查点和外部系统的状态。
- 处理：叶子的副作用带稳定的幂等键（`task_path` 加步骤号）；reducer 用幂等的合并规则。

**5. 恢复时把死循环的子 Agent 又跑了一遍**

- 现象：恢复后花费和首跑差不多，同一个子 Agent 又跑到步数上限。
- 原因：检查点只记“成功”，所有失败都当成可重试。
- 排查：看恢复时重跑的节点里，首跑失败原因是什么。
- 处理：检查点区分确定性失败和可重试失败，前者写终局结果，恢复时不重跑（第 6.3 节）。

**6. 对冲让成本上升、延迟不降**

- 现象：开了对冲后子 Agent 调用数上升，P99 延迟没变化。
- 原因：耗时的尾巴来自任务本身大，不是偶然卡住；已经跑了 h 秒的任务剩余时间比新副本短，副本追不上（第 3.1 节的均匀分布例子）。
- 排查：统计“副本先完成”的比例，接近 0 就说明对冲无效。
- 处理：关掉对冲；把慢的子任务拆小；对冲阈值 h 取在耗时分布的高分位上，只对少数真正卡住的任务生效。

**7. 子 Agent 越权改了主 Agent 的计划**

- 现象：后半程子 Agent 的方向和最初计划不一致；共享状态里计划字段的写者是某个子 Agent。
- 原因：共享状态没有按字段做写权限检查，只在交接包里写了“不要修改计划”。
- 排查：审计共享状态每次写入的写者和字段。
- 处理：合并层按字段归属检查写权限，默认子 Agent 只读（第 5 节）。

**8. 远端子任务在恢复后变成两个**

- 现象：远端 Agent 那边对同一个子任务有两个 A2A 任务在跑，结果都回来了。
- 原因：发出 `SendMessage` 后、记下 taskId 前进程崩溃，恢复时重发了一次；协议不支持客户端指定 taskId。
- 排查：对比本地日志里“准备派发”的记录和远端的任务列表。
- 处理：派发前写日志并带关联标识；恢复时先查后发（第 9 节）。

**9. Trace 里看不出钱花在重试上**

- 现象：某类任务的成本突然翻倍，按 Agent 名统计看不出原因。
- 原因：重试复用了首跑的 Span 或者没有尝试号，重试的花费算进了首跑。
- 排查：看同一 `task_path` 下的 Span 数和总成本。
- 处理：每次尝试一个新 Span，带 `attempt` 属性；成本报表单列重试花费（第 8 节）。

**10. 格式错的子结果被模型“将就着用了”**

- 现象：最终答案里出现了子 Agent 没查到的内容，或者引用和来源对不上。
- 原因：子结果没有按 schema 校验，直接把自由文本写进主 Agent 的上下文，主 Agent 从中“理解”出了不存在的事实。
- 排查：对每份子结果记录校验结果；从最终答案反查每个论断落在哪份子结果的哪个字段上。
- 处理：校验放在合并之前，不合格的走修复重试，修不好就记为失败，不进入合并（第 2.3 节、第 6.1 节）。

## 12 任务派发、等待策略与跨服务协议

### 12.1 派发方式

| 方式 | 延迟 | 失败隔离 | 取消 | 恢复 | 什么时候选 |
|---|---|---|---|---|---|
| 同步调用（子 Agent 当工具） | 子任务串行相加 | 一个失败不影响已完成的 | 结构化，可靠 | 按步骤恢复 | 子任务有依赖 |
| handoff | 只有接手方在跑 | 接手方失败就是整个对话失败 | 同一次 run 内 | 跟随对话 | 转接给专家直接面对用户，不需要汇总 |
| fan-out / fan-in | 一批取最慢者，可截断 | 部分失败可以继续 | 结构化，可靠 | 只重跑失败子树 | 独立的只读调研 |
| 异步队列 | 主 Agent 不阻塞 | 好，但错误传播更晚被发现 | 靠任务 ID，尽力而为 | 按任务 ID 查询 | 长任务、跨进程 |

### 12.2 等待策略

| 策略 | 期望等待（指数分布） | 额外成本 | 结果完整度 | 适合 |
|---|---|---|---|---|
| 等全部 | μ·H_n | 0 | 完整 | n 小，或每个方向都必须有 |
| 只等前 k 个 | μ·(H_n − H_{n−k}) | 被取消的 n−k 个已花的部分 | 缺最慢的 n−k 个 | 方向可替代，多数就够 |
| 截止时间 D | ∫₀^D [1 − (1 − e^{−t/μ})^n] dt | 被取消的部分 | 平均 n(1 − e^{−D/μ}) 个 | 有硬延迟目标 |
| 对冲 h | 见第 3.1 节 | 指数分布下 0；耗时集中时为正 | 完整 | 长尾来自偶然卡住 |

### 12.3 协议

| | 进程内 | MCP | A2A |
|---|---|---|---|
| 子 Agent 的身份 | 一个函数 | 一个工具（服务端内部可以是 Agent） | 一个有 Agent Card 的远端 Agent |
| 长任务 | 自己管 | MCP Tasks（实验性），轮询 `tasks/get` | Task，流式订阅或推送通知 |
| 取消 | 可靠 | 尽力而为 | 尽力而为 |
| 中途要补信息 | 直接返回给主 Agent | `input_required` | input-required、auth-required |
| 适合 | 同一系统内 | 把能力当工具接入 | 跨团队、跨组织的 Agent 协作 |

## 资料

- Anthropic（Hadfield 等），[How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)，2025-06-13，2026-11-30 查阅
- OpenAI，[Agents SDK：Handoffs](https://openai.github.io/openai-agents-python/handoffs/) 与 [Tools：Agents as tools](https://openai.github.io/openai-agents-python/tools/)，官方文档，2026-11-30 查阅
- A2A Project，[A2A Protocol Specification](https://a2a-protocol.org/latest/specification/)（1.0，第 3.1.5、3.3、3.4、4.1.3 节），2026-11-30 查阅
- Model Context Protocol，[Cancellation](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/cancellation) 与 [Tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks)（规范 2025-11-25 版，Tasks 标为实验性），2026-11-30 查阅
- LangChain，[LangGraph Graph API：Send 与 Super-steps](https://docs.langchain.com/oss/python/langgraph/graph-api) 与 [Checkpointers：Pending writes](https://docs.langchain.com/oss/python/langgraph/checkpointers)，官方文档，2026-11-30 查阅
- Python 文档，[asyncio：Task Groups](https://docs.python.org/3.11/library/asyncio-task.html#task-groups)（3.11），2026-11-30 查阅
