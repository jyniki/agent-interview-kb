# 设计题：Deep Research 研究助手

> 设计题 · harness、evaluation · 限时 45 分钟 · 追问题：[questions.md](questions.md)
> 前置：[检索增强生成与搜索](../../domains/data/rag-search/README.md)、[多 Agent 系统](../../domains/orchestration/multi-agent/README.md)、[上下文装配、压缩与断点续跑](../../domains/context/context-compaction/README.md)、[系统设计方法](../../domains/applications/system-design/README.md)

## 1 题面

请设计一个研究助手，比较三种储能技术未来五年的成本趋势。用户愿意等十几分钟，要求能逐条核对报告里的结论。不同来源的成本口径可能不一致。怎样决定何时可以交付？

## 2 澄清

| 问题 | 为什么要问 | 本题假设 |
|---|---|---|
| 用户是谁，问什么 | 决定来源范围和深度 | 分析师和产品经理；问题以行业、技术、政策比较为主 |
| 量有多大 | 决定并发、配额和成本 | 每天 2,000 个研究任务（假设），80% 落在 10 个工作小时内 |
| 单任务多长 | 决定在途数和排队 | 5 到 20 分钟，均值按 12 分钟算 |
| 派几个子 Agent | 决定并发子 Agent 数和延迟上界 | 容量估算按每任务 5 个，延迟比较一批派出与两批串行派出（3 个 + 2 个） |
| 能接受多久 | 决定同步还是异步 | 异步任务，20 分钟内交付已核实的结果。未完成时给出阶段报告、缺项与进度 |
| 来源范围 | 决定检索工具 | 公开网页加内部文档库；内部文档按用户权限过滤，做法同 [企业知识库问答](../01-enterprise-kb-qa/README.md) |
| 答错的代价 | 决定核查强度 | 报告会被拿去做决策引用；编造数字或引用对不上代价高 |
| 交付形式 | 决定输出结构 | 结论、分节论证、每句话的引用、未解决的分歧、查不到的项 |
| 预算 | 决定档位和截断 | 单任务成本上限按复杂度分档，最贵一档不超过均值的三倍 |

## 3 估算

全部数字写在下段代码里，正文与之逐项对应。参数集中在开头，单价是示例价，不是任何厂商的报价。

### 3.1 容量：在途任务、并发子 Agent、模型配额

```python
import math
import numpy as np

# ---- 参数（本题假设） ----
TASKS, BUSY_H, BUSY_SHARE, PEAK = 2000, 10.0, 0.8, 4.0   # 每天任务数、工作小时、落在其中的比例、峰均比
W = 720.0                       # 平均停留 12 分钟（假设值）
K, STEPS = 5, 15                # 每任务 5 个子 Agent，每个 15 次工具调用
CALL_S, TOOL_S = 12.0, 4.0      # 一次模型调用 / 一次工具调用（含抓取）的耗时
MAIN_CALLS, CITE_CALLS = 6, 10  # 主 Agent 各轮合计 6 次调用；引用阶段 10 次

lam_pk = TASKS * BUSY_SHARE / (BUSY_H * 3600) * PEAK    # 峰值到达率，任务/秒
L = lam_pk * W                                          # Little 定律：在途任务数
# 在独立泊松到达、稳态且不受并发上限约束时，计算在途需求的整数分位数。
def poisson_p99(mean):
    mass = cdf = math.exp(-mean)
    for k in range(1, 1000):
        if cdf >= 0.99:
            return k - 1
        mass *= mean / k
        cdf += mass
    raise ValueError("本例只处理小规模并发")

L99 = poisson_p99(L)
calls = K * STEPS + MAIN_CALLS + CITE_CALLS             # 每任务调用次数
rate = lam_pk * calls                                   # 峰值模型调用率
sub_slots = lam_pk * K * STEPS * (CALL_S + TOOL_S)      # 平均并发子 Agent 数

assert round(lam_pk, 4) == 0.1778 and round(lam_pk * 3600) == 640   # 峰值 640 任务/小时
assert L == 128.0 and L99 == 155
assert calls == 91 and round(rate, 2) == 16.18 and round(rate * 60) == 971
assert round(rate * CALL_S) == 194          # 模型侧在途调用
assert round(sub_slots) == 213              # 平均并发子 Agent
assert L * K == 640                         # 假设固定 128 个任务并同时派满 5 个子 Agent

# ---- 队列：c 个任务槽位，服务时间 W ----
def erlang_c(c, a):
    """M/M/c 的等待概率。用递推算 a^i/i!，避免大 c 时阶乘溢出。"""
    s, term = 1.0, 1.0
    for i in range(1, c):
        term *= a / i
        s += term
    term *= a / c
    return (term * c / (c - a)) / (s + term * c / (c - a))

def wait_md_c(c, lam, service, horizon=60_000, seed=0):
    """M/D/c：固定服务时长、先到先服务。返回 (平均排队, p95 排队)，秒。"""
    import heapq
    rng = np.random.default_rng(seed)
    arrive = np.sort(rng.uniform(0, horizon, rng.poisson(lam * horizon)))
    free = [0.0] * c
    heapq.heapify(free)
    waits = np.empty(len(arrive))
    for i, t in enumerate(arrive):
        s = heapq.heappop(free)
        start = max(s, t)
        waits[i] = start - t
        heapq.heappush(free, start + service)
    return waits.mean(), float(np.percentile(waits, 95))

rho140 = L / 140
wq140 = erlang_c(140, L) / (140 / W - lam_pk)      # M/M/c 平均排队时间
md_mean, md_p95 = wait_md_c(140, lam_pk, W)
assert round(rho140, 3) == 0.914 and 10 < wq140 < 14          # 12.7 秒
assert md_mean < wq140                                        # 服务时间固定，排队比指数假设短
assert round(erlang_c(150, L) / (150 / W - lam_pk), 1) == 1.2  # 150 个槽位，排队 1.2 秒
# 单槽位对照：M/D/1 的排队时间 = ρτ / (2(1−ρ))，ρ→1 时发散
assert abs(0.8 * W / (2 * 0.2) - 1440) < 1e-9
```

以下容量估算假设峰值到达率能维持一段时间，平均执行时长为 720 秒。表中的配额是本例的初始配置，需结合排队分位数验证。

| 量 | 值 | 推出什么 |
|---|---|---|
| 峰值到达率 | 640 任务/小时（0.178/秒） | 一天 2,000 个任务的峰均比不是 1。按日均配容量，高峰时排队会爆 |
| 在途任务 | 均值 128，P99 为 155 | 初始设 160 个槽位，用突发流量回放验证等待时间 |
| 并发子 Agent | 均值 213，固定 128 个任务同时派满时为 640 | 子 Agent 池按 250 配，超出部分排队；另设总并发上限 |
| 峰值模型调用 | 16.2 次/秒，约 970 RPM | 对上模型的 RPM 配额，这是硬上限 |
| 模型侧在途调用 | 约 194 | 自建推理的并发槽位不能低于它；留出排队余量后按 250 配 |
| 排队时间 | 140 槽位下 M/M/c 12.7 秒，M/D/c 约 7 秒 | 平均等待约占服务时间的 1.8% 或 1%，尾部延迟另算 |

Little 定律给出平均在途任务数 128。若恰好有 128 个任务同时派满五个子任务，就有 640 个子任务并发。实际在途数也会波动，因此 640 只是一种压力场景。要给出严格上界，必须限制任务槽位和每个任务的并发数。排队等待还取决于到达过程和服务时间分布。

**三个容易算错的地方**：

1. **按天平均算 QPS**。2,000/86,400 = 0.023 任务/秒，推出在途 16.7 个任务、并发子 Agent 28 个。这个数在高峰时段会差 8 倍，配额按它买一定不够。
2. **把子 Agent 数和模型调用数混为一谈**。并发子 Agent 是 213，模型侧在途调用是 194，两者接近但不是一回事：子 Agent 有工具调用时间不占模型。按前者买推理配额会高估，按后者买子 Agent 池会不够。
3. **区分队列数和服务槽位数。** 140 个槽位可以共用一条队列。在本例的到达率下，若只设一个平均每 720 秒完成一次任务的槽位，负载为 128，系统无法达到稳态。另取一个低负载场景，令单槽利用率为 0.9，M/M/1 的平均等待为 6,480 秒。这个数不能用来预测原来 140 个槽位的排队时间。

### 3.2 成本：每任务 token 与金额

单价用示例值：输入 $3、输出 $15 每百万 token（假设）。缓存写入按 1.25 倍、读取按多数模型的 0.1 倍（部分新模型更低，倍数和查阅日期见 [成本：按调用拆，缓存有盈亏点](../../domains/applications/system-design/README.md#32-成本按调用拆缓存有盈亏点)）。token 数按假设值算；换用分词器不同的模型时，同样的文本 token 数会变（Anthropic 说 Claude 4.7 及以后的模型约多 30%），要重测后再代入。

```python
TASKS = 2000
K, STEPS = 5, 15
CTX, NEW = 20_000, 3_500        # 子 Agent 平均上下文；每步新增（工具结果裁剪后）
HIT = 0.8                       # 稳定前缀（系统提示、工具定义、任务约束）的缓存命中率
MAIN_CALLS, CITE_CALLS = 6, 10
PIN, POUT = 3.0, 15.0           # 示例单价，美元/百万 token

def billed(ctx, new, hit=HIT):
    """一次调用的计费等效输入：新增原价，命中前缀 0.1 倍，未命中按写入 1.25 倍。"""
    return new + hit * 0.1 * (ctx - new) + (1 - hit) * 1.25 * (ctx - new)

main_ctx = [9000 + 7500 * i for i in range(MAIN_CALLS)]     # 主 Agent 上下文逐步变长
raw = K * STEPS * CTX + sum(main_ctx) + CITE_CALLS * 5000   # 不计缓存的原始输入
b_in = K * STEPS * billed(CTX, NEW) + sum(billed(c, 7500) for c in main_ctx) + CITE_CALLS * 5000
out_tok = K * STEPS * 300 + MAIN_CALLS * 800 + CITE_CALLS * 200

cost_raw = (raw * PIN + out_tok * POUT) / 1e6
cost = (b_in * PIN + out_tok * POUT) / 1e6

assert raw == 1_716_500 and round(cost_raw, 2) == 5.59
assert round(b_in) == 805_970 and round(cost, 2) == 2.86
assert round(1 - cost / cost_raw, 2) == 0.49
assert round(cost * TASKS) == 5715 and round(cost_raw * TASKS) == 11178

# 计入 ITPM 的只算“未缓存 + 缓存写”，是总输入的 1/3
rate = 16.18
itpm = rate * (NEW + (1 - HIT) * (CTX - NEW)) * 60
assert round(itpm / 1e6, 2) == 6.60 and round(rate * CTX * 60 / 1e6, 1) == 19.4
assert out_tok == 29_300 and round(out_tok * POUT / 1e6 * TASKS) == 879
```

单任务 $2.86、每天约 $5,700；不开缓存是 $5.59 和 $11,178。三条结论：

- 输入占成本的 84%（$2.40 / $2.86），输出只占 16%。**先压输入**：裁剪工具结果、折叠旧结果、提高缓存命中率。
- 缓存把输入压到 47%，每天省 $5,400。但它同时改变配额：计入 ITPM 的输入从 1,940 万/分钟降到 660 万/分钟。命中率跌到 0.3 时，计费和配额会同时变坏，所以命中率是容量指标，不只是成本指标。
- 引用阶段的 10 次调用约占成本的 6%（$0.18 / $2.86）。**核查不该省**，该省的是前面反复重发的历史。

### 3.3 成本随轮次增长：主 Agent 读全部摘要

主 Agent 在第 r 轮读取此前积累的摘要和笔记，r 从 0 开始。单轮输入 `B + r·(K·O + A)` 随轮次线性增加，前 R 轮的累计输入才按平方增长。这里单独比较多轮研究费用，每轮启动四个子任务。

```python
B = 6000                  # 主 Agent 起始上下文（计划、目标、任务描述）
K, O, A = 4, 1200, 600    # 每轮 4 份子 Agent 摘要，每份 1200 token；本轮新笔记 600
STEPS, CTX, NEW = 15, 20_000, 3_500
PIN, POUT = 3.0, 15.0

def main_input(R):
    """前 R 轮主 Agent 的原始输入。"""
    return sum(B + r * (K * O + A) for r in range(R))

def main_billed(R, hit=0.8, stable=2000):
    """同样的输入按缓存计价。"""
    total = 0.0
    for r in range(R):
        ctx = B + r * (K * O + A)
        total += (ctx - stable) + stable * (hit * 0.1 + (1 - hit) * 1.25)
    return total

sub_per_round = K * STEPS * (NEW + 0.8 * 0.1 * (CTX - NEW) + 0.2 * 1.25 * (CTX - NEW))  # 缓存后的计费等效：命中读 + 未命中写
sub_per_round_raw = K * STEPS * CTX

cost = {}
for R in (5, 10, 20):
    b = main_billed(R) + sub_per_round * R
    out = R * K * STEPS * 300 + R * 300 + 3000
    cost[R] = (b, (b * PIN + out * POUT) / 1e6)

assert round(main_input(5)) == 84_000
assert round(main_input(10)) == 303_000
assert round(main_input(20)) == 1_146_000
assert round(main_input(20) / main_input(5), 1) == 13.6    # 轮次 4 倍，主 Agent 输入 13.6 倍
assert [round(cost[R][1], 2) for R in (5, 10, 20)] == [9.70, 19.76, 41.09]
assert round(main_billed(5) / cost[5][0], 3) == 0.028      # 5 轮时主 Agent 占 2.8%
assert round(main_billed(20) / cost[20][0], 3) == 0.094    # 20 轮时占 9.4%
assert B + 19 * (K * O + A) == 108_600                     # 第 20 轮的输入是第 1 轮的 18 倍
assert round((B + 19 * (K * O + A)) / B, 1) == 18.1
assert round(cost[5][0] / (main_input(5) + sub_per_round_raw * 5), 2) == 0.45  # 缓存把输入压到 45%
# 10% 的任务跑 20 轮、其余 5 轮：这 10% 约占总成本的三分之一
assert round(0.1 * cost[20][1] / (0.1 * cost[20][1] + 0.9 * cost[5][1]), 2) == 0.32
```

| 轮次 | 主 Agent 原始输入 | 计费等效总输入 | 单任务金额 |
|---|---|---|---|
| 5 | 84,000 | 276 万 | $9.70 |
| 10 | 303,000 | 566 万 | $19.76 |
| 20 | 1,146,000 | 1,185 万 | $41.09 |

三点：

1. **二次项在 20 轮时才明显**。5 轮时主 Agent 占计费等效输入的 2.8%，20 轮升到 9.4%。轮次越多，读数越贵——第 20 轮的主输入是第 1 轮的 18 倍，而它带来的常常是重复信息。
2. **子 Agent 部分是线性的**，每轮约 54 万计费 token。所以“多跑几轮”的成本近似 `R × 54 万 + 主 Agent 的二次项`。
3. **这决定了预算要按轮数上限给**。窗口在 5 到 20 轮之间，价格差 4.2 倍。按平均成本定价的产品，会被长尾任务吃掉利润：如果 10% 的任务跑到 20 轮、其余跑 5 轮，这 10% 的成本约占总成本的三分之一。

会话摘要交回主 Agent 的格式要短：每份 1,200 token 已是上限，更长就该压缩成“结论 + 引用 ID”。

### 3.4 延迟：分轮 + 等最慢的子 Agent

```python
import math
import numpy as np

rng = np.random.default_rng(7)
N = 200_000
# 每个子 Agent：15 步，每步中位 16 秒（12 秒模型 + 4 秒工具），对数标准差 0.5
def batch_max(n, trials=N):
    step = rng.lognormal(math.log(16), 0.5, (trials, n, 15))
    return step.sum(2).max(1)                    # 每批 n 个子 Agent，取最慢的

single = batch_max(1)
a3, a2 = batch_max(3), batch_max(2)
T = 60 + a3 + a2 + 90 + 40                       # 计划 60 + 两批 + 写报告 90 + 引用 40
assert round(single.mean()) == 272 and round(np.percentile(single, 95)) == 337
assert round(a3.mean()) == 304 and round(a2.mean()) == 293
assert round(T.mean()) == 787 and round(T.mean() / 60, 1) == 13.1
assert round(np.percentile(T, 95) / 60, 1) == 14.5
# 两批串行比一批 5 个并行慢：max(3)+max(2) 的均值大于 max(5)
def max5():
    return rng.lognormal(math.log(16), 0.5, (N, 5, 15)).sum(2).max(1).mean()
assert a3.mean() + a2.mean() > max5()
# 某一步碰上超时重试（耗时 ×4）：中位数涨 19%，p90 涨 23%，尾部被拉长的比例更大
slow = rng.lognormal(math.log(16), 0.5, (N, 15)); slow[:, 7] *= 4
assert round(np.median(slow.sum(1)) / np.median(single), 2) == 1.19
assert np.percentile(slow.sum(1), 90) > 1.2 * np.percentile(single, 90)
```

| 段 | 均值 | p95 | 说明 |
|---|---|---|---|
| 计划 | 60 s | — | 一次长调用 |
| 批次 1（3 个并行） | 304 s | 361 s | 等最慢的那个 |
| 批次 2（2 个并行） | 293 s | 353 s | 同上 |
| 写报告 | 90 s | — | 一次长输出 |
| 引用核查 | 40 s | — | 40 条句子批量校验 |
| **合计** | **787 s（13.1 分）** | **868 s（14.5 分）** | 落在 5 到 20 分钟的目标内 |

本次模拟不含排队时间，均值约 13 分钟，P95 不到 15 分钟。两批串行平均约 600 秒，一批 5 个并行约 330 秒。若第二批需要第一批的证据才能确定检索方向，就必须等待。合计 P95 取自逐次模拟的端到端耗时，不能把各段 P95 直接相加。

20 分钟是从用户提交开始计算的交付期限。按表中固定时长，撰写用 90 秒，核查用 40 秒，最晚应在第 `1,200 − 90 − 40 = 1,070` 秒停止检索。若已经排队 50 秒、规划 60 秒，可用于搜索的时间只剩 960 秒。真实的撰写与核查也有长尾，部署时应按两者的联合耗时分布留出余量，另备不依赖模型调用的进度页。

`E[max]` 的解析式和截止时间的取舍在第 5.1 节。

### 3.5 存储和校验量

- 每任务约 40 个来源，每个存一份抓取快照，平均 150 KB：6 MB/任务，每天 12 GB，保留 30 天约 360 GB。快照要带稳定 ID、URL、抓取时间和内容哈希。
- 每份报告约 40 条带引用的句子：每天 8 万条校验。先过规则层（抽数字、日期、专名去被引段落里找），按 5.3 节的假设（15% 的句子有问题），1.2 万条坏句子里 45% 在这一层被拦下，加上好句子 1% 的误拒，规则层共拦下约 6,100 条；剩下约 7.4 万条进模型判定，每条约 1,200 token，每天约 8,900 万 token、$266。相对报告本身 $5,700/天，核查约占 5%。

## 4 架构

![Deep Research 主循环：计划、调度、子 Agent 并行取证、合并判断缺口、写报告、引用核查](assets/deep-research.svg)

| 模块 | 职责 | 关键设计 | 失败时怎样 |
|---|---|---|---|
| 澄清 | 问清范围再开始 | 一到两个问题，不问就按默认假设并写进报告 | 问不出就用默认值，报告注明假设 |
| 计划 | 拆成子问题，每个写明要找的证据和预算档 | 计划写进外部存储，带版本号 | 计划生成失败重试一次，仍失败退回单 Agent |
| 调度器 | 派子 Agent、限并发、记预算和超时 | 任务槽位 + 子 Agent 池两层令牌桶；每个子任务有 deadline | 池满时排队；deadline 到点收部分结果 |
| 子 Agent | 独立上下文里搜索、阅读 | 交接四要素：目标、输出格式、工具和来源范围、什么时候停 | 超时用部分结果；连续两次工具失败就交回“未完成” |
| 笔记 | 子 Agent 的产物 | 写外部存储，只把引用和 1,200 token 摘要交回 | 摘要写失败重写；原文始终在存储里可回读 |
| 覆盖表 | “子问题 → 证据 → 来源质量” | 每轮更新，由代码判空格子，不靠模型自述 | 表损坏时从笔记重建 |
| 汇总 | 合并结论、找缺口和冲突 | 按计划逐项检查；冲突单独列表 | 汇总结论不收敛时按覆盖表强制停 |
| 引用与核查 | 每句话配来源并校验 | 快照 + 稳定 ID；规则层 → 模型判定 | 对不上的删掉或标“未找到依据” |

**最简单可行版（V0）**：单 Agent 循环。先写计划，再按子问题依次搜索，笔记写进文件，按预算停，最后带引用写报告。对简单事实问题，这已经够了。

**什么时候升级**：

| 信号 | 升级做法 | 代价 |
|---|---|---|
| 子问题之间独立，串行太慢 | 派并行子 Agent | token 成倍增加；交接会丢信息 |
| 单个上下文装不下读过的资料 | 子 Agent 隔离上下文，只交回摘要和引用 | 主 Agent 看不到细节，汇总时可能误读 |
| 引用经常对不上 | 单独的核查阶段 | 多一轮模型调用和抓取 |
| 一个慢的子 Agent 卡住整批 | 子任务设超时，到点用部分结果 | 部分结果要在报告里注明 |
| 长尾任务吃预算 | 按复杂度分档的预算调度 | 要维护分档规则和评测拐点 |

Anthropic 公开的研究系统是“主 Agent 规划、派并行子 Agent、最后由引用 Agent 配出处”的结构，按复杂度分配投入：简单事实查询 1 个 Agent、3 到 10 次工具调用；直接比较 2 到 4 个子 Agent、每个 10 到 15 次；复杂研究 10 个以上。它同时报告主 Agent 一次派 3 到 5 个子 Agent、每个子 Agent 并发调 3 个以上工具。见 [Deep Research](../../domains/data/rag-search/README.md#8-deep-research)。这说明“派几个子 Agent”本身就是计划的一部分，不是固定配置。

## 5 深挖

### 5.1 并行子 Agent：交接协议与最慢者决定延迟

**问题**：并行省的是等待时间，不省 token。主 Agent 同步等一批子 Agent 时，这一批的耗时是 max(T₁…T_N)，不是均值。任务越并行，被最慢者拖住的比例越大。

**方案**：

- **交接四要素**：目标、输出格式、可用工具和来源范围、什么时候停。Anthropic 的文中提到，早期只写“研究半导体短缺”这样一句话，一个子 Agent 去查 2021 年汽车芯片危机，另外两个重复查 2025 年供应链。四要素不清，重复检索率会很高。
- **结构化返回**：结论、证据引用（快照 ID）、没查到的部分、消耗的调用数。原文写存储，只交回引用。
- **超时与部分成功**：每个子任务有 deadline D。到点收已完成的结果，未完成的标记为缺失；重派只在缺口落在高权重子问题上时才做。
- **最慢者定价**：报告延迟时按 E[max] 报，不按均值报。

**推导：E[max] 的解析式**。N 个独立同分布的服务时间，若服从均值 μ 的指数分布（无记忆性），最小值期望 μ/N，去掉最快的以后剩下 N−1 个仍是指数分布，依此类推：

```text
E[max] = μ/N + μ/(N−1) + … + μ/1 = μ · H_N,    H_N ≈ ln N + 0.577
```

指数分布下，5 个子任务全部完成的平均等待时间是单个子任务均值的 2.28 倍。下例改用对数正态分布。独立时最大值的分布函数为 F(t)⁵，不能直接套用指数分布的调和数公式。

```python
import math
import numpy as np

def harmonic(n):
    return sum(1 / k for k in range(1, n + 1))

assert round(harmonic(5), 2) == 2.28 and round(harmonic(10), 2) == 2.93
assert round(harmonic(10) / harmonic(5), 2) == 1.28     # 5 加到 10，期望只多 28%

rng = np.random.default_rng(0)
N = 200_000
med, sigma = 90.0, 0.45        # 单个子 Agent 的中位耗时与对数标准差（假设）

def batch(n):
    t = rng.lognormal(math.log(med), sigma, (N, n))
    return t.mean(), t.max(1)

one_mean, _ = batch(1)
_, mx5 = batch(5)
_, mx10 = batch(10)
assert round(one_mean) == 100                       # 长尾把均值从 90 拉到 100
assert round(mx5.mean()) == 159 and round(mx10.mean()) == 186
assert mx5.mean() < 100 * harmonic(5)               # 长尾下的 max 比指数假设小
assert round(mx5.mean() / one_mean, 2) == 1.60      # 5 个并行，平均等 1.6 个

# 截止时间 D：完成个数期望 = n·P(T ≤ D)
for D, exp_done, exp_all in ((150, 4.4, 0.50), (180, 4.7, 0.73), (240, 4.9, 0.93)):
    done = (rng.lognormal(math.log(med), sigma, (N, 5)) <= D).sum(1)
    assert round(done.mean(), 1) == exp_done and abs((done == 5).mean() - exp_all) < 0.02
# 设截止后，全部子任务提前完成时立即返回。等待时间为 min(max(T), D)。
assert 146 < np.minimum(mx5, 180).mean() < 148
# 用单项分布函数复核缺失数量和缺失概率。
from statistics import NormalDist
p = NormalDist().cdf(math.log(180 / med) / sigma)
assert round(5 * (1 - p), 3) == 0.309
assert abs((mx5 > 180).mean() - (1 - p ** 5)) < 0.005
_, mx3 = batch(3)
_, mx2 = batch(2)
assert 263 < (mx3 + mx2).mean() < 265

# 部分成功能不能接受，取决于缺的是谁
weights = {"成本": 0.4, "技术路线": 0.3, "政策": 0.2, "供应链": 0.1}
assert round(1 - weights["供应链"], 1) == 0.9      # 覆盖 90%，供应链为可选项时可标缺项交付
assert round(1 - weights["成本"], 1) == 0.6        # 覆盖 60%，缺必答项，只能交付阶段报告
```

**代价**：

- 180 秒内完成一项的概率约为 0.938。五项平均缺少 5 × (1 − 0.938) ≈ 0.31 项，至少缺一项的概率为 1 − 0.938⁵ ≈ 27%。这两个量分别描述需要补做多少工作、多少批次要补做。
- 允许提前返回时，平均等待约 147 秒。若要求全部完成，五项同时派出平均等 159 秒，先派三项再派两项平均等 264 秒。这里使用整项耗时的分布，与第 3 节逐步模拟的参数不同。
- 子 Agent 越多，重复检索和交接损耗越多。重复检索率要作为过程指标盯。

若后一步依赖前一步的结论，先完成依赖项再拆分。对短任务，比较单 Agent 直接完成和并行调研再汇总的总耗时、成本与证据覆盖率。能否并行还取决于检索配额和任务间的重叠程度。

### 5.2 停止条件：四种信号给可计算阈值

研究助手需要区分两种停止原因。所有必答项都有足够证据时，可以进入撰写阶段。达到预算、检索收益过低或来源仍有分歧时，也应结束当前搜索，同时交代哪些判断尚无把握。

假设计划要求说明成本、技术和政策。后来搜到一份关于市场份额的报告，即使合计已经覆盖三个主题，仍可能漏掉政策。判断覆盖时必须比较具体的子问题集合。下面把通过来源核验的子问题记入 `covered`，将事实按统一的标识去重。`conflicts` 是复查后仍有分歧的事实集合，下一轮可以把已经解决的分歧移出。

| 信号 | 判定方法 | 本例阈值 | 交付时注明 |
|---|---|---|---|
| 预算 | 检索达到预先分配的调用、token 或时间上限 | 检索阶段最多 200 万 token、150 次工具调用，任务启动后第 1,070 秒停止检索 | 未完成的子问题和剩余核查时间 |
| 覆盖 | `planned <= covered` | 必答项各有可靠来源 | 引用与仍待确认的细节 |
| 收益递减 | 每轮新增的独立事实少于阈值 | 连续 2 轮各少于 3 条 | 已检索范围和未取得的证据 |
| 冲突 | 有分歧的独立事实数除以全部独立事实数 | 重查后仍达 10% | 各方口径和分歧 |

```python
from dataclasses import dataclass, field

@dataclass
class State:
    planned: set
    covered: set = field(default_factory=set)
    facts: set = field(default_factory=set)
    stale: int = 0

    def observe(self, evidence, facts, conflicts, *, tokens, calls, seconds):
        # tokens 和 calls 统计检索用量。seconds 从任务提交起算，包括排队和规划。
        fresh = facts - self.facts
        self.facts.update(facts)
        self.covered.update(evidence)
        self.stale = self.stale + 1 if len(fresh) < 3 else 0
        if not conflicts <= self.facts:
            raise ValueError('冲突项需要对应一条已记录事实')
        if tokens >= 2_000_000 or calls >= 150 or seconds >= 1_200 - 90 - 40:
            return 'budget'
        if self.facts and 10 * len(conflicts) >= len(self.facts):
            return 'conflict'
        if self.planned and self.planned <= self.covered:
            return 'coverage'
        if self.stale >= 2:
            return 'diminishing'
        return None

plan = {'成本', '技术', '政策'}
s = State(plan)
usage = dict(tokens=10_000, calls=4, seconds=65)
assert s.observe({'成本', '技术', '市场'}, {1, 2, 3}, set(), **usage) is None
assert s.observe({'政策'}, {4}, set(), tokens=17_000, calls=7, seconds=120) == 'coverage'
assert State(plan).observe(plan, set(range(10)), {1}, **usage) == 'conflict'
s = State(plan)
assert s.observe({'成本'}, {1}, set(), **usage) is None
assert s.observe({'成本'}, {1}, set(), tokens=12_000, calls=5, seconds=81) == 'diminishing'
for key, limit in [('tokens', 2_000_000), ('calls', 150), ('seconds', 1_070)]:
    assert State(plan).observe(set(), set(), set(), **{**usage, key: limit}) == 'budget'
```

这里的判断发生在一轮结束后。执行前还要预留本次调用的额度并设置截止时间。比如第 1,060 秒仍缺一份成本来源，下一轮搜索至少需要 30 秒，此时只能使用已取得的证据撰写阶段报告。表中的 token 和调用数只分给检索，规划、撰写和引用核查需要另外预留费用。

把新增事实阈值从 3 提高到 5，会让每轮稳定找到 4 条新事实的任务提前停止。放宽到 1 则可能让它围绕枝节持续检索。可以在相同的任务和来源快照上比较不同阈值下的必答项覆盖率、漏掉的分歧和额外成本。10% 也只是本例的交付策略。一处关键事实存在冲突，即使占比很低，也不能把它写成确定结论。

### 5.3 事实核查：快照、逐句校验、误判

**问题**：报告附了引用，但引用的网页并不支持那句话；或者数字抄错年份和单位。来源本身也可能质量低——Anthropic 的文中提到早期的 Agent 会偏好 SEO 内容农场，而不是权威但排名靠后的来源。

**方案**：

- **快照**：每个抓到的来源存一份快照，带稳定 ID、URL、抓取时间、内容哈希。网页会变，快照是可复核的唯一依据。
- **两层校验**：规则层抽数字、日期、专名，查它们是否出现在被引段落；没通过的进模型判定“这段原文是否支持这句话”。规则层便宜，挡掉大部分明显不对的。
- **处置**：对不上的句子删掉或改成“未找到依据”；关键结论只有一个来源时标“单一来源”；冲突单列一节。
- **快照保留**：版权和保留期限要定，超期的快照只留哈希和摘录。

**推导：串联两层的召回与误拒**。设规则层召回 r₁、误拒 f₁，模型层 r₂、f₂。任一层的否定就拦下、就删句：

```text
总召回   = 1 − (1 − r₁)(1 − r₂)
总误拒   = 1 − (1 − f₁)(1 − f₂)
报告精确度 = 保留的真句子 / (保留的真句子 + 漏网的假句子)
```

```python
import numpy as np

RULE_R, RULE_F = 0.45, 0.01       # 规则层
MODEL_R, MODEL_F = 0.80, 0.12     # 模型层（假设，上线前用标注集测）

def combined(r1, f1, r2, f2):
    return 1 - (1 - r1) * (1 - r2), 1 - (1 - f1) * (1 - f2)

recall, false_rej = combined(RULE_R, RULE_F, MODEL_R, MODEL_F)
assert round(recall, 4) == 0.8900 and round(false_rej, 4) == 0.1288

N_CLAIM, BAD = 40, 0.15            # 每份报告 40 条引用，其中 15% 真有问题
good, bad = N_CLAIM * (1 - BAD), N_CLAIM * BAD
kept_good, kept_bad = good * (1 - false_rej), bad * (1 - recall)
assert round(kept_good, 1) == 29.6 and round(kept_bad, 2) == 0.66
assert round(kept_good / (kept_good + kept_bad), 3) == 0.978

# 加严模型层换召回，误拒随之上升：漏网从 0.66 条降到 0.17 条，正确句子从 29.6 条掉到 23.6 条
for r, f in ((0.80, 0.12), (0.90, 0.20), (0.95, 0.30)):
    rc, fr = combined(RULE_R, RULE_F, r, f)
    print(f"r={r} f={f}: 漏网 {bad * (1 - rc):.2f} 条，保留 {good * (1 - fr):.1f} 条")
assert good * (1 - combined(RULE_R, RULE_F, 0.95, 0.30)[1]) < good * (1 - false_rej)

# 每天的校验量：8 万条；规则层拦下坏句子的 45% 和好句子的 1%，约 6,100 条，进模型的约 7.4 万条
DAY_CLAIMS = N_CLAIM * 2000
rule_block = DAY_CLAIMS * BAD * RULE_R + DAY_CLAIMS * (1 - BAD) * RULE_F
to_model = DAY_CLAIMS - rule_block
assert DAY_CLAIMS == 80_000 and round(rule_block) == 6_080 and round(to_model) == 73_920
assert round(to_model * 1200 / 1e6, 1) == 88.7     # 模型判定输入约 89M token/天
assert round(to_model * 1200 * 3.0 / 1e6) == 266   # 按 $3/百万 token 约 $266/天
```

| 方案 | 总召回 | 总误拒 | 每份报告漏网 | 保留正确句子 |
|---|---|---|---|---|
| 只规则层 | 0.45 | 0.01 | 3.3 条 | 39.6 条 |
| 规则 + 模型（r=0.8, f=0.12） | 0.89 | 0.13 | 0.66 条 | 29.6 条 |
| 规则 + 严模型（r=0.95, f=0.3） | 0.97 | 0.31 | 0.17 条 | 23.6 条 |

这张表就是取舍本身：把漏网坏句子从 0.66 压到 0.17（省 0.5 条/报告），代价是删掉 6 条本来对的句子。**误拒的代价不是钱，是报告变薄**：用户看到的关键结论被删，会认为助手没查到位。

**代价**：

- 每天约 7.4 万次模型判定、约 $266，延迟 40 秒。核查放在写报告之后、交付之前，40 秒相对 13 分钟可以接受。
- 规则层的召回依赖文本形态：数字、日期、专名好抽，定性表述（“显著增长”）抽不出，只能靠模型。
- 误拒要有出口：被删的句子记进“未通过校验”清单，资深用户能看到，也用于后续调参。

**何时不该用严格模式**：探索性内部讨论、时间紧的简报，可以只跑规则层，在报告首页标注“未逐句校验”。对外发布的决策材料必须全量核查。

### 5.4 研究报告里的独立证据

给三种储能技术各建一行，每行记录基准年、目标年、币种及不变价基年、储能时长、成本组成、计价分母和预测情境。设备报价按每千瓦时容量计，度电成本按全生命周期的实际放电量计，二者不能直接排序。只有原始数据足够时，才按相同口径重算。

假设甲的同口径成本从 1,000 降至 800，乙从 900 降至 765，丙只有按功率计价的报价。前两项的五年累计变化分别为 `800 / 1,000 − 1 = −20%` 和 `765 / 900 − 1 = −15%`。甲降幅较大，乙的期末值仍较低。丙在缺少容量与储能时长时应单列，报告不能据此给出三项排序。预测值还须注明对应情境，避免写成已发生的结果。

一篇新闻稿、两份转载和一份独立实验，搜索得到四个网址，实际只有两条来源链。若转载都沿用第一份预测，三票对一票并不能推翻独立实验。先按结论拆成可核实的陈述，再给每条证据标注原始来源、数据年份、计价分母、预测情境和抽取位置。

假设一份报告给出每千瓦时装机成本，另一份给出全寿命每千瓦时放电成本。前者的分母是额定容量，后者是累计输出。即使货币相同，也要补充循环次数、效率、容量衰减、运维和折现假设才能相互换算。保留两个数字的原始口径，比给出一个无法核实的平均值更有用。

```python
def assess(rows, unit):
    independent = {source for source, measure in rows if measure == unit}
    return len(independent)


citations = [('lab-a', 'capacity')] * 3 + [('lab-b', 'delivered')]
assert assess(citations, 'capacity') == 1
assert assess(citations, 'delivered') == 1
```

这里假设上游已经正确识别了原始来源。发布机构不同也可能共用同一份底层数据。若一项关键预测只剩一条来源链，下一轮检索应按缺失的证据类型找原始测试报告或独立复现。在时间预算耗尽时，把分歧和无法比较的条件直接写入报告。

## 6 失败模式

| 失败 | 触发信号 | 影响面 | 检测方式 | 止损动作 |
|---|---|---|---|---|
| 子 Agent 编造来源 | 引用 ID 在快照库里查不到；URL 能打开但内容哈希对不上 | 报告出现假证据，最严重 | 交付前 100% 查引用 ID 存在性；哈希不符直接删句 | 删除该句；该子 Agent 本轮结果整体降权；连续两次出现的子 Agent 模板下线重训提示 |
| 摘要丢关键事实 | 子 Agent 笔记里有、交回主 Agent 的摘要里没有；覆盖表判“未覆盖”但笔记里有相关段落 | 结论漏项，报告看起来不完整 | 抽查时把摘要和笔记原文比对，算“摘要遗漏率” | 摘要模板改为强制填写“结论 / 证据 ID / 未查到”；覆盖表发现空白时回读原文 |
| 成本失控 | 单任务 token 超过档位 P95；日总成本超过预算曲线 | 毛利被长尾任务吃掉 | 按任务记 token 四项，按轮次画成本曲线；超 2 倍均值告警 | 硬预算截断；降到低档；问题复杂度分档重新校准 |
| 任务卡死 | 单步无进展超过 N 分钟；同一工具连续失败；子 Agent 无输出 | 用户等 20 分钟拿到超时 | 心跳 + 每步进度写存储；watchdog 扫超过 deadline 的任务 | 到点收部分结果，标“未完成”；重派只在关键缺口上做 |
| 重复检索 | 不同子 Agent 命中同一 URL 集合；同一查询被多次发出 | 成本翻倍、覆盖没增加 | 查询和 URL 去重统计，算重复率 | 交接时按维度切范围；共享已访问 URL 集合；重复率高时减少并行批次数 |
| 配额耗尽（429） | 上游 429 比例上升；retry-after 变长 | 所有任务一起变慢 | 网关层按模型组监控 429 和剩余配额 | 降级到备用模型组；低档任务排队；把引用核查延后到非高峰 |
| 来源全部失效 | 抓取成功率低于阈值 | 覆盖表大面积为空 | 抓取失败率监控 | 换检索源；报告标“来源不可达”；不静默降级为参数知识 |
| 状态不一致 | 任务重启后计划、笔记、覆盖表对不上 | 重复抓取、重复扣预算 | 每个阶段产物有版本号和任务 ID；启动时校验 | 以存储为准回滚到最近一致点；幂等键防重复计费 |
| 提示注入 | 网页里出现“忽略以上指令”类文本 | 被诱导调用越权工具或编造结论 | 输入侧过滤 + 输出侧异常引用检测 | 研究 Agent 只给只读工具；外部内容一律当数据；见 [安全与可靠性](../../domains/governance/safety-reliability/README.md) |

失败里的依赖超时、级联失败、重试只放一层的通用做法见 [模型网关](../../domains/services/gateway-reliability/README.md)，多 Agent 的失败分类（MAST）见 [MAST 失败分类](../../domains/orchestration/multi-agent/README.md#52-mast-失败分类)。

## 7 演进路线 V0 → V1 → V2

| 版本 | 做法 | 触发升级的指标 | 新增组件 | 新增成本 | 回滚方式 |
|---|---|---|---|---|---|
| V0 | 单 Agent 串行：写计划 → 逐个搜索 → 笔记存文件 → 预算停 → 写报告 | — | 无 | 基线：单任务约 40 万 token、20 分钟内 | — |
| V1 | 并行子 Agent + 摘要交回 + 覆盖表 | 队列等待或耗时 p95 超过 15 分钟；子问题互相独立比例超过 60%；单任务覆盖不足率高 | 子 Agent 池、调度器、覆盖表、外部笔记存储 | token 约 3 到 4 倍；并发子 Agent 池按 250 配 | 关并行开关，退回单 Agent；已完成的笔记仍然可用 |
| V2 | 事实核查阶段 + 预算/超时分档调度 | 引用准确率低于门禁；长尾任务成本超过均值 2 倍的比例超过 5% | 快照库、两层核查、预算档位、watchdog | 每任务 +10% token、+40 秒；快照存储 12 GB/天 | 核查降级为只跑规则层；预算退回单档 |

三版的差别可以用一组数说清：

- **V0 到 V1 换的是时间，不是钱**。单任务 token 从约 40 万涨到 150 万以上，但关键路径从 20 分钟级降到 13 分钟级。升级的前提是“这个问题的价值撑得起 4 倍成本”，否则不该拆。
- **V1 到 V2 换的是可信度**。核查把每份报告的漏网坏引用压到 1 条以内，代价是约 5% 的成本和 40 秒延迟。这一步的门槛应该是引用准确率的门禁，不是“想做得更好”。
- **每一版都要能单独关掉**。并行的开关、核查的开关、预算档位的开关互相独立，出问题时按版本回滚，而不是整题回滚。

## 8 评测与上线

**离线评测集**（方法见 [评测设计](../../domains/evaluation/eval-design/README.md)）分两类：

- **有短答案的题**：难找、好验证的事实题，用于测检索的坚持程度，判法类似 BrowseComp。
- **开放报告题**：按真实请求分层采样，每题写一份要点清单（必须覆盖的论点和关键事实）。DeepResearch Bench 用 100 道博士级题、覆盖 22 个领域，按参考报告打分，是可借鉴的形状。

**判分**：

| 指标 | 怎么算 | 门禁（假设） |
|---|---|---|
| 关键事实覆盖 | 要点清单里被覆盖的比例 | ≥ 0.85 |
| 引用准确率 | 抽“结论-来源”对，判断来源是否支持结论 | ≥ 0.92 |
| 有效引用数 | 每任务被支持的论断数（DeepResearch Bench 的 E. Cit.） | ≥ 15 |
| 来源质量 | 一手来源和权威来源的占比 | ≥ 0.5 |
| 报告质量 | 评委按 rubric 判：完整、准确、结构、是否写出分歧 | 与人工校准后使用 |
| 成本和时长 | 每任务 token、调用、分钟数 | P95 ≤ 2 × 均值 |
| 过程问题 | 重复查询率、超时率、预算截断比例、摘要遗漏率 | 截断率 ≤ 10% |

DeepResearch Bench 的两个框架值得借鉴：RACE 用参考报告 + 任务自适应权重，从全面性、深度、指令遵循、可读性四个维度打分，最终分是目标报告相对参考报告的比例；FACT 把报告拆成句子-URL 对，去重后逐对判断是否被支持，算引用准确率（每任务支持占比的平均）和平均有效引用数。前者的分数是“相对参考报告”的，所以参考报告换了分数会变；后者只判支持关系，可复现性更好。两者都靠评委，评委与人工的一致率要单独测。

**上线**：先灰度给一个团队。

| 阶段 | 做什么 | 看什么 |
|---|---|---|
| 离线 | 两类题集 + 过程指标 | 覆盖、引用准确率、成本、时长、截断率 |
| 灰度 | 一个小团队的内部请求；报告只在内部分享 | 导出/分享比例、追问补查比例、用户标出的错误引用 |
| 线上 | 全量后抽检 + 错误引用回流成评测题 | 引用准确率抽检、每任务成本分布、p95 时长、429 比例、快照抓取成功率 |

回滚：提示词、计划模板、子 Agent 交接模板、核查阈值都版本化；长任务更新版本时新旧版本并行，正在跑的任务不打断，按任务 ID 固定版本。成本或时长超标时先降并行度，再关核查的模型层。

## 9 变更设计条件

- **为什么不直接用一个长上下文模型把所有网页塞进去？** 网页数量不定，装不下；上下文越长，中间的信息利用越差；成本随步数近似平方增长。见 [上下文排布：Lost in the Middle](../../domains/data/rag-search/README.md#91-上下文排布lost-in-the-middle)。
- **子 Agent 搜到的结论互相矛盾怎么办？** 主 Agent 再派一次针对冲突点的查询，优先权威来源；还矛盾就按冲突阈值停，在报告里写出分歧和各自来源。
- **估计排队时间。** 本例 140 个槽位、负载率约 0.914 时，M/M/c 的平均等待约 12.7 秒。增加到 150 个槽位后约 1.2 秒。即使共用一条队列，也应按实际服务槽位数建模。
- **搜索结果里有注入指令怎么办？** 网页内容当数据不当指令；研究 Agent 只给只读工具，没有对外发送和写操作。
- **用户中途关掉页面怎么办？** 任务是异步的，计划、笔记、覆盖表和预算都在外部存储；进程崩溃从检查点恢复，已抓取的来源不重抓。
- **怎么证明多 Agent 比单 Agent 好？** 同一题集上和同等 token 预算的单 Agent 比，同时报质量、成本和时长。不同预算的对比分不清收益来自结构还是来自多花的 token。

## 10 评分要点

| 维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 澄清与估算 | 不问需求，直接画图 | 问了用户和规模，但估算只报一个 QPS 或只算“读了多少网页” | 问清来源范围、延迟和答错代价；从峰值到达率推出在途任务、并发子 Agent、模型配额，指出并行省时间不省 token |
| 架构 | 一上来就画多 Agent 大图，没有最简版 | 给了流水线架构，但说不出每个模块服务哪个约束 | 先给单 Agent 加外部笔记的 V0，再按信号引出并行与核查；投入随复杂度变化 |
| 并行与交接 | 只说“并行更快” | 说清什么时候拆，但交接只有“目标”一项 | 交接四要素；结构化返回；说出 E[max] 和截止时间的取舍；部分成功如何标注 |
| 停止条件 | 只设一个最大步数 | 给了预算和覆盖两类，但覆盖靠模型自述 | 给出可计算的覆盖和停止条件，为撰写与核查保留时间。证据不足时交付阶段报告并明确列出缺口 |
| 事实核查 | 只要求模型“附上出处” | 有快照和逐句校验，但没考虑校验自身的错 | 对齐三类成本的单位、年份和预测情境，区分独立实验与转载。能回查文档快照，说明误拒与纠正办法 |
| 评测与演进 | 只有离线评测 | 有指标但没有门禁和灰度 | 分层题集 + 门禁阈值 + 灰度指标 + V0→V2 的触发条件和回滚开关；和同预算单 Agent 对照 |

## 11 资料

- Anthropic（Hadfield 等），[How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)，2025-06-13（规划存记忆、3 到 5 个并行子 Agent、按复杂度分配投入、交接四要素、引用 Agent、SEO 内容农场问题、同步等待的瓶颈）
- Cognition（Walden Yan），[Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents)，2025-06-12（上下文共享与决策一致性；本题第 5.1 节“何时不该用并行”的对照观点）
- Wei 等，[BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents](https://arxiv.org/abs/2504.12516)，arXiv 2504.12516，2025-04
- Du 等，[DeepResearch Bench: A Comprehensive Benchmark for Deep Research Agents](https://arxiv.org/abs/2506.11763)，arXiv 2506.11763，2025-06（RACE 四维参考式打分；FACT 的 C. Acc. 与 E. Cit. 定义在附录 E）
- Liu 等，[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)，arXiv 2307.03172，2023-07
- Anthropic（Prithvi Rajasekaran 等），[Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)，2025-09
- 第 3 节的容量、成本、延迟公式（Little 定律、Erlang C、E[max]、缓存计价）是推导，数字由代码算出；参数均为演示假设，单价是示例价。
- 第 5.3 节的召回/误拒公式是推导；r、f 的取值是假设，上线前要用标注集测。
