# 设计题：仓库级 Coding Agent

> 设计题 · harness、evaluation · 限时 45 分钟 · 追问题：[questions.md](questions.md)
> 前置：[Coding Agent 与 Computer-Use Agent](../../domains/applications/coding-agent/README.md)、[权限、审批与沙箱隔离](../../domains/tools/sandbox-permissions/README.md)、[上下文装配、压缩与断点续跑](../../domains/context/context-compaction/README.md)、[SWE-bench 精读](../../papers/09-swe-bench.md)、[系统设计方法](../../domains/applications/system-design/README.md)

## 1 题面

一个约 200 万行的代码仓库收到缺陷报告。编程助手要定位实现、提出补丁并生成可供审查的变更。目标是在 20 分钟内给出可审查的 PR，全量测试就要 15 分钟。怎样分配时间，怎样验证修复并控制回归风险？

## 2 澄清

| 问题 | 为什么要问 | 本题假设 |
|---|---|---|
| 用户是谁，多少人用 | 决定任务量和并发 | 1,500 名开发者，日活三成，每人每天 2 个任务；工作时间 10 小时，高峰为平均的 2 倍 |
| 任务是什么类型 | 决定步数和自主程度 | 小 bug、小功能、补测试、局部重构；平均约 40 步，步数有长尾（P95 约 84 步）。跨多个服务的大改动先不做 |
| 结果交付到哪 | 决定错误代价 | 只提 PR，不直接合入主干，不碰部署；合并前必须人审 |
| 测试情况 | 决定验证手段 | 有单元测试，覆盖不全；全量测试一次 15 分钟；仓库约 400 个模块，有构建依赖图 |
| 能访问什么 | 决定沙箱和凭据 | 只能访问内部包镜像和代码托管平台，不能访问生产环境和外网 |
| 延迟要求 | 决定同步还是异步 | 异步任务，P50 20 分钟内出 PR；IDE 里的小改动另走同步模式，本题不展开 |
| 用托管 API 还是自建推理 | 决定容量算什么 | 默认托管 API，算配额（ITPM/OTPM）；第 3 节附自建时的卡数 |
| 有多少预算 | 决定能不能多采样 | 每月模型费控制在几万美元量级；高价值任务可以单独申请多采样 |

## 3 估算

参数集中在代码开头，每个都标了来源：单价是示例值，不是任何厂商的报价；缓存写 1.25 倍、读 0.1 倍出自 Anthropic 文档，0.1 倍是多数模型的读价（2026-12 查阅时，Opus 5.5、Sonnet 5.5 是 0.05 倍，个别模型更低），换模型时改 `M_R` 即可，见 [成本：按调用拆，缓存有盈亏点](../../domains/applications/system-design/README.md#32-成本按调用拆缓存有盈亏点)；Qwen3-32B 的层数、KV 头数、head_dim 和参数量摘自它的 Hugging Face config.json 和模型卡（2026-11 查阅）；其余标“假设”的数字是为了把数量级算出来。下面的 token 数都是假设值；换到 Claude 4.7 及以后的模型时，官方说新分词器对同样文本约多出 30% 的 token，要用新模型重测（见《系统设计》第 3.2 节）。

有两处做法和粗算不同，都是推导：

- **token 按请求逐次算**。每次请求和上一次请求逐段比较，相同的前缀按缓存读价，其余按写价。这样折叠旧工具结果对缓存的破坏能算进去，不用拍一个“命中率八成”。
- **成本按步数分布取期望**。单任务输入随步数近似平方增长，用平均步数算会低估。时长也用同一组样本，P50 和 P95 来自模拟。

```python
"""仓库级 Coding Agent：规模、token 与缓存、时长、成本、容量。
单价是示例值，不是任何厂商的报价；倍数见《系统设计》第 3.2 节；其余标“假设”的都是为算数量级设定的。"""
import math
import numpy as np

# ---------- 参数 ----------
DEVS, DAU, TASKS_PER = 1_500, 0.30, 2              # 假设：开发者数、日活比例、每人每天任务数
WORK_H, PEAK = 10, 2                               # 假设：工作时间 10 小时，高峰为平均的 2 倍
LINES, TOK_LINE, WINDOW = 2_000_000, 10, 200_000   # 假设：行数、每行 token；窗口 20 万 token 作示例
PREFIX, OUT, OBS, FOLD_TO, KEEP, B = 12_000, 500, 2_000, 10, 5, 10
# 假设：稳定前缀（系统提示 + 工具定义 + 规则文件 + 目录摘要）、每步输出、每条工具结果、
#       折叠后一条剩多少、保留最近几条全文、每隔几步折叠一次（第 5.1 节推导 B 的取法）
P_IN, P_OUT = 3.00, 15.00                          # 示例单价，美元 / 百万 token
M_W, M_R = 1.25, 0.10                              # 5 分钟缓存写 1.25 倍、读 0.1 倍（Anthropic 文档）
SANDBOX_USD_H = 0.20                               # 示例：一个 4 vCPU / 16 GiB 容器每小时
FULL_TEST_MIN, BUDGET_MIN = 15, 20                 # 假设：全量测试时长；P50 出 PR 的目标
STEP_MEDIAN, STEP_SIGMA, MAX_STEPS = 34, 0.55, 150 # 假设：步数对数正态，均值约 40 步；硬上限 150
BOOT_S, TTFT_S, TOK_S = 90, 1.5, 80                # 假设：沙箱就绪秒数、首 token 秒数、解码 token/秒
FAST_TOOL_S, TEST_S, P_TEST = 1.0, 45, 0.10        # 假设：普通工具中位 1 秒；一成步骤跑相关测试，中位 45 秒
MODULE_TEST_S, REVIEW_S = 240, 90                  # 假设：提 PR 前受影响模块的测试、独立审查
ACCEPT = 0.5                                       # 假设：PR 采纳率

# ---------- 1) 规模 ----------
repo_tok = LINES * TOK_LINE
tasks_day = round(DEVS * DAU * TASKS_PER)
per_h, peak_h = tasks_day / WORK_H, tasks_day / WORK_H * PEAK
assert repo_tok == 20_000_000 and repo_tok // WINDOW == 100     # 仓库是窗口的 100 倍
assert tasks_day == 900 and per_h == 90 and peak_h == 180
assert FULL_TEST_MIN * 3 == 45 > BUDGET_MIN                      # 循环里跑 3 次全量就超预算
print(f"1) 仓库 {repo_tok/1e6:.0f}M token = 窗口 × {repo_tok//WINDOW}；每天 {tasks_day} 任务，高峰 {peak_h:.0f}/小时")

# ---------- 2) 单任务 token：逐请求算缓存命中 ----------
def requests(steps, B):
    """第 t 次请求 = 前缀 + 前 t 步的 (模型输出, 工具结果)。
    每 B 步折叠一次：最近 KEEP 条以外的结果换成一行占位。B = 0 表示不折叠。"""
    reqs = []
    for t in range(steps):
        cut = (t // B) * B - KEEP if B else -1
        segs = [("P", PREFIX)]
        for j in range(t):
            segs += [(f"o{j}", OUT), (f"r{j}", FOLD_TO) if j < cut else (f"R{j}", OBS)]
        reqs.append(segs)
    return reqs

def billed(reqs):
    """和上一次请求逐段相同的前缀按读价，其余按写价。返回 (总输入, 命中率, 计费 token, 写入 token)。"""
    tot = rd = 0
    prev = []
    for segs in reqs:
        hit = 0
        for a, b in zip(segs, prev):
            if a != b:
                break
            hit += a[1]
        tot += sum(x[1] for x in segs)
        rd += hit
        prev = segs
    return tot, rd / tot, rd * M_R + (tot - rd) * M_W, tot - rd

tot40, hit40, bill40, _ = billed(requests(40, B))
cost40 = bill40 * P_IN / 1e6 + 40 * OUT * P_OUT / 1e6
nocache40 = tot40 * P_IN / 1e6 + 40 * OUT * P_OUT / 1e6
assert tot40 == 1_534_500 and round(hit40, 2) == 0.90 and round(bill40) == 326_812
assert round(cost40, 2) == 1.28 and round(nocache40, 2) == 4.90
assert round(nocache40 / cost40, 1) == 3.8                       # 不用缓存贵 3.8 倍
assert round(tot40 / 40) == 38_362                               # 平均每次请求约 3.8 万 token
print(f"2) 40 步：输入 {tot40:,} token，命中 {hit40:.2f}，计费 {bill40:,.0f}；"
      f"单任务 ${cost40:.2f}（不用缓存 ${nocache40:.2f}）")

# ---------- 3) 时长：步数有长尾 ----------
rng = np.random.default_rng(7)
N = 200_000
steps = np.clip(np.round(rng.lognormal(np.log(STEP_MEDIAN), STEP_SIGMA, N)), 5, MAX_STEPS).astype(int)
decode = OUT / TOK_S
tool = np.where(rng.random((N, MAX_STEPS)) < P_TEST,
                rng.lognormal(np.log(TEST_S), 0.6, (N, MAX_STEPS)),
                rng.lognormal(np.log(FAST_TOOL_S), 0.8, (N, MAX_STEPS)))
mask = np.arange(MAX_STEPS)[None, :] < steps[:, None]
model_s = steps * (TTFT_S + decode)
total_s = BOOT_S + model_s + (tool * mask).sum(1) + MODULE_TEST_S + REVIEW_S
p50, p95 = np.percentile(total_s, [50, 95]) / 60
mean_min = total_s.mean() / 60
s50, s95 = int(np.median(steps)), int(np.percentile(steps, 95))
assert round(steps.mean(), 1) == 39.5 and s50 == 34 and s95 == 84
assert round(p50, 1) == 15.1 and round(p95, 1) == 27.8 and round(mean_min, 1) == 16.5
# P50 任务按中位步数分解（工具时长取对数正态的均值 e^{μ+σ²/2}）
parts = {"沙箱就绪": BOOT_S, "模型": s50 * (TTFT_S + decode),
         "工具": s50 * ((1 - P_TEST) * FAST_TOOL_S * math.exp(0.8**2 / 2)
                       + P_TEST * TEST_S * math.exp(0.6**2 / 2)),
         "模块测试": MODULE_TEST_S, "审查": REVIEW_S}
mins = {k: round(v / 60, 1) for k, v in parts.items()}
assert mins == {"沙箱就绪": 1.5, "模型": 4.4, "工具": 3.8, "模块测试": 4.0, "审查": 1.5}
assert abs(sum(parts.values()) / 60 - p50) < 0.2                 # 分解和模拟的 P50 对得上
print(f"3) 步数均值 {steps.mean():.1f}、P50 {s50}、P95 {s95}；时长 P50 {p50:.1f} 分、P95 {p95:.1f} 分、均值 {mean_min:.1f} 分；{mins}")

# ---------- 4) 成本：按步数分布取期望 ----------
cache = {s: billed(requests(s, B)) for s in np.unique(steps)}
costs = np.array([cache[s][2] for s in steps]) * P_IN / 1e6 + steps * OUT * P_OUT / 1e6
mean_cost, p95_cost = costs.mean(), np.percentile(costs, 95)
day_model = tasks_day * mean_cost
sbx_h = tasks_day * mean_min / 60
day_sbx = sbx_h * SANDBOX_USD_H
tot_in = np.array([cache[s][0] for s in steps])
day_in = tasks_day * tot_in.mean()
day_written = tasks_day * np.mean([cache[s][3] for s in steps])
print(f"   每任务输入均值 {tot_in.mean()/1e6:.2f}M；每天输入 {day_in/1e9:.2f}B、其中未命中 {day_written/1e6:.0f}M；"
      f"按 40 步算的单价低估 {1 - cost40/mean_cost:.0%}")
assert round(tot_in.mean() / 1e6, 2) == 1.62 and round(day_in / 1e9, 2) == 1.46
assert round(day_written / 1e6) == 140 and round(1 - cost40 / mean_cost, 2) == 0.03
assert round(mean_cost, 2) == 1.32 and round(p95_cost, 2) == 3.06
assert round(day_model) == 1_187 and round(sbx_h) == 247 and round(day_sbx) == 49
assert round(day_model / (day_model + day_sbx), 2) == 0.96        # 模型费占 96%
assert round(day_model * 22 / 1e3, 1) == 26.1                     # 每月 22 个工作日
assert round(mean_cost / ACCEPT, 2) == 2.64                       # 每个被采纳的 PR
print(f"4) 单任务期望 ${mean_cost:.2f}、P95 ${p95_cost:.2f}；每天模型 ${day_model:,.0f}、沙箱 {sbx_h:.0f} 小时 ${day_sbx:.0f}；"
      f"每月 ${day_model*22/1e3:.1f}K；每个采纳的 PR ${mean_cost/ACCEPT:.2f}")

# ---------- 5) 容量：在途沙箱、模型并发、配额 ----------
L = peak_h / 60 * mean_min                                        # Little 定律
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
L_model = L * model_s.sum() / total_s.sum()                       # 同一时刻在等模型的任务
L_model99 = poisson_p99(L_model)
wr_per_min = np.mean([cache[s][3] for s in steps]) / mean_min     # 每任务每分钟的未缓存输入
itpm, otpm = L * wr_per_min, L * steps.mean() * OUT / mean_min
assert round(L, 1) == 49.4 and L99 == 66
assert round(L_model / L, 1) == 0.3                              # 在等模型的约占在途的三成
assert round(L_model) == 15 and L_model99 == 25
assert round(itpm / 1e3) == 466 and round(otpm / 1e3, 1) == 59.2
assert peak_h / 60 * 20 == 60                                     # 粗算（每任务 20 分钟）是 60 个
print(f"5) 高峰在途沙箱 {L:.1f}、p99 {L99}；同时在等模型 {L_model:.0f}、p99 {L_model99}；"
      f"ITPM {itpm/1e3:.0f}K、OTPM {otpm/1e3:.1f}K")

# ---------- 6) 上下文上限：不折叠时长任务撑爆窗口（取整个任务里最长的一次请求） ----------
last = lambda s, b: max(sum(x[1] for x in r) for r in requests(s, b))
assert last(40, 0) == 109_500 and last(s95, 0) == 219_500 > WINDOW and last(s95, B) == 80_150
print(f"6) 峰值上下文：不折叠 40 步 {last(40, 0):,}、{s95} 步 {last(s95, 0):,}；折叠 {s95} 步 {last(s95, B):,}")

# ---------- 7) 自建推理：KV 要不要在等工具时常驻 ----------
KV_TOK = 2 * 64 * 8 * 128 * 2          # Qwen3-32B config：64 层、8 个 KV 头、head_dim 128、bf16
W_GB = 32.8e9 * 2 / 1e9                # 模型卡：32.8B 参数
kv_sess = KV_TOK * tot40 / 40 / 1e9    # 按平均上下文算一条会话的 KV
usable = 2 * 80 * 0.9 - W_GB           # 假设：两张 80 GB 卡一个实例，显存用到九成
per_inst = int(usable // kv_sess)
inst_keep = math.ceil(L99 / per_inst)
inst_evict = math.ceil(L_model99 / per_inst)
assert KV_TOK == 262_144 and round(kv_sess, 1) == 10.1 and per_inst == 7
assert inst_keep == 10 and inst_evict == 4
print(f"7) 每 token KV {KV_TOK:,} B，每会话 {kv_sess:.1f} GB，单实例放 {per_inst} 条；"
      f"等工具也常驻要 {inst_keep} 个实例（{2*inst_keep} 卡），只留在等模型的要 {inst_evict} 个（{2*inst_evict} 卡）")
```

运行结果：

```text
1) 仓库 20M token = 窗口 × 100；每天 900 任务，高峰 180/小时
2) 40 步：输入 1,534,500 token，命中 0.90，计费 326,812；单任务 $1.28（不用缓存 $4.90）
3) 步数均值 39.5、P50 34、P95 84；时长 P50 15.1 分、P95 27.8 分、均值 16.5 分；{'沙箱就绪': 1.5, '模型': 4.4, '工具': 3.8, '模块测试': 4.0, '审查': 1.5}
   每任务输入均值 1.62M；每天输入 1.46B、其中未命中 140M；按 40 步算的单价低估 3%
4) 单任务期望 $1.32、P95 $3.06；每天模型 $1,187、沙箱 247 小时 $49；每月 $26.1K；每个采纳的 PR $2.64
5) 高峰在途沙箱 49.4、p99 66；同时在等模型 15、p99 25；ITPM 466K、OTPM 59.2K
6) 峰值上下文：不折叠 40 步 109,500、84 步 219,500；折叠 84 步 80,150
7) 每 token KV 262,144 B，每会话 10.1 GB，单实例放 7 条；等工具也常驻要 10 个实例（20 卡），只留在等模型的要 4 个（8 卡）
```

### 3.1 算完得到的结论

| 量 | 值 | 推出的决定 |
|---|---|---|
| 仓库规模 | 2,000 万 token，是 20 万窗口的 100 倍 | 定位靠检索和按需读取，不靠堆上下文 |
| 任务量 | 每天 900 个；平均每小时 90 个，高峰 180 个 | 请求量小，吞吐不是瓶颈 |
| 单任务输入（40 步） | 153 万 token，缓存命中 0.90，计费 32.7 万 | 稳定前缀和只追加的历史是主设计 |
| 单任务成本 | 期望 $1.32，P95 $3.06；不用缓存时 40 步要 $4.90 | 缓存命中率是第一成本杠杆，要当指标监控 |
| 每天费用 | 模型 $1,187；沙箱 247 小时、$49；模型占 96% | 沙箱费可以忽略，**不要为省沙箱牺牲速度** |
| 每月 / 每个采纳的 PR | $26.1K（22 个工作日）；采纳率五成时每个 PR $2.64 | 报“每个采纳的 PR 的成本”，不报“每任务成本” |
| 每天输入 token | 14.6 亿，其中未命中 1.4 亿 | 和配额谈判时报未命中的那部分 |
| 时长 | P50 15.1 分钟，P95 27.8 分钟 | P50 在 20 分钟内；P95 靠步数上限和进度通知兜住 |
| P50 时长分解 | 沙箱就绪 1.5、模型 4.4、工具 3.8、模块测试 4.0、审查 1.5（分钟） | 时间分散在五处，没有单点；全量测试一项就会吃掉 15 分钟 |
| 并发 | 高峰在途沙箱 49.4，p99 66；同时在等模型 15，p99 25 | 66 个运行中沙箱是并发需求的基线，待命和回收中的实例另计；预热池只是其中待命的一小部分，按就绪时间定（第 5.3 节，90 秒就绪时 10 个）；模型侧并发只有在途的三成 |
| 配额 | ITPM 46.6 万、OTPM 5.9 万 | 命中率掉下来，ITPM 会同时变坏 |
| 上下文上限 | 不折叠：40 步 10.95 万，84 步 21.95 万（超窗口）；每 10 步折叠后 84 步 8.0 万 | 旧工具结果必须折叠，但折叠方式影响缓存（第 5.1 节） |
| 自建推理（Qwen3-32B，两卡一实例） | 每 token KV 262,144 B，每会话 10.1 GB，单实例放 7 条；KV 一直常驻要 20 张卡，只留在等模型的要 8 张 | 等工具时的 KV 要换出或丢弃，见 [等工具时缓存会不会丢](../../domains/inference/agent-serving/README.md#53-等工具时缓存会不会丢) |

三个结论直接进入架构：

1. 40 步示例中，计费输入约 32.7 万个等价 token，按每百万 3 美元计约 0.98 美元，占总计 1.28 美元的约 77%。关闭缓存后总费用为 4.90 美元，约为原来的 3.8 倍。保持前缀稳定和分批折叠历史能减少重复写入。
2. 本例运行沙箱每天约 49 美元，另加预热开销。保留 10 个预热实例每天再花 20 美元。是否值得取决于实际节省的等待时间和任务时长目标。
3. **测试是时长的大头之一**。全量 15 分钟，循环里跑 3 次就是 45 分钟。循环里只能跑相关测试，选择范围要权衡漏检和时长（第 5.2 节）。

## 4 架构

![Coding Agent 的架构：任务经队列去重和配额后，从预热池（按就绪时间定大小，90 秒就绪时留 10 个）取一次性沙箱；沙箱里的 Agent 循环调用搜索、查看、编辑和运行命令，上下文保持稳定前缀并每 10 步折叠旧结果，验证只跑反向依赖深度 2 以内的测试；通过后依次经 Harness 完成检查、新上下文独立审查和提 PR，推送只经 git 代理，最后人审合并、CI 跑全量测试](assets/coding-agent-arch.svg)


一次修复占用一个临时沙箱。模型通过搜索、查看、编辑和运行命令定位问题，测试结果随每轮调用返回。提交前，执行器把复现用例、补丁版本和测试结果关联起来。如果测试通过后又改了代码，先前的通过记录只能证明旧版本，必须重新验证受影响的部分。

| 模块 | 职责 | 关键设计 | 失败时怎样 |
|---|---|---|---|
| 任务队列 | 接任务、去重、限流 | 同一 issue 不重复起任务；按团队配额 | 队列积压：按团队限速，提示预计开始时间 |
| 沙箱与预热池 | 每个任务一个一次性容器 | 网络只通包镜像和代码托管平台；没有长期凭据；用完销毁；池子按第 5.3 节算 | 池子取空：任务等冷启动，时长变长但不失败；节点故障：任务从检查点在新沙箱续跑 |
| 工具 | 搜索、查看、编辑、运行命令 | 搜索限量；编辑用查找替换且要求唯一匹配；编辑后跑语法检查，见 [带唯一性检查、语法检查和 diff 输出的编辑工具](../../domains/applications/coding-agent/README.md#43-实现带唯一性检查语法检查和-diff-输出的编辑工具) | 编辑匹配不唯一：返回错误让模型补上下文；命令超时：杀进程，返回最后几行输出 |
| 上下文 | 规则文件、目录树、工具结果 | 稳定前缀放前面；历史只追加；每 10 步批量折叠一次旧工具结果（第 5.1 节） | 接近窗口：先折叠，再压缩成摘要，见 [上下文压缩与恢复](../../domains/context/context-compaction/README.md) |
| 验证 | 静态检查和测试 | 循环里跑反向依赖深度 2 以内的测试；提 PR 前跑受影响模块；全量交给 CI（第 5.2 节） | 测试环境坏了：标为环境故障，不让 Agent 去“修”测试框架 |
| 完成检查 | Harness 里的硬条件 | 有 diff；复现测试由失败变通过；相关测试通过；测试文件改动单独列出 | 不满足就不让结束；步数用完时提“未完成”的草稿 PR 并写明原因 |
| 独立审查 | 看不到原对话的新上下文 | 只给需求和 diff；只报影响正确性的问题 | 审查超时：跳过审查，PR 标“未经自动审查” |
| git 代理 | 推送和凭据 | 沙箱拿受限临时凭据，代理检查目标分支再换真实 token | 代理不可用：任务暂停在“待推送”，不让沙箱直连 |
| 交付 | 提 PR，写说明 | 附运行过的命令和输出；列出改了哪些测试 | 托管平台不可用：重试后挂起，结果保留在任务分支上 |

各模块的细节已在知识章讲过：代码检索三种方式的分工见 [grep、符号索引、向量检索](../../domains/applications/coding-agent/README.md#31-grep符号索引向量检索)，索引为什么会过期见同章第 3.2 节；测试当判断依据时放过什么、拒绝什么见同章第 4.5 节；多 Agent 并行时的工作区隔离和任务锁见同章第 6 节；权限判定顺序和凭据代理见 [审批与文件、网络、凭据边界](../../domains/tools/sandbox-permissions/README.md#5-文件网络与凭据边界)。本题只讲这些机制在 900 任务/天的规模下怎么定参数。

## 5 深挖

### 5.1 上下文：折叠旧工具结果，但别每步都折

**问题**：不折叠时，84 步的任务峰值上下文 21.95 万 token，超出 20 万窗口。SWE-agent 的做法是最近 5 条工具结果保留全文，更早的折叠成一行（推导见 [历史怎么管：折叠旧的工具结果](../../domains/applications/coding-agent/README.md#23-历史怎么管折叠旧的工具结果)）。但如果每步都折叠，第 t 步会把第 t − 6 条结果换成占位，这条之后的所有内容和上一次请求不再相同，前缀缓存从这里断开。面试官会问：折叠省下的 token，是不是又被缓存失效吐回去了？

**方案**：每 B 步批量折叠一次。两次折叠之间，历史只追加，每次请求只写新增的一对（模型输出 + 工具结果）；到了第 B、2B、… 步，一次性把最近 5 条以外的结果全部折叠，接受这一次缓存失效。

**推导**：只看每步摊到的额外开销 f(B)。每次折叠要把保留的 KEEP 条全文和它们之间的输出按写价重写一遍，摊到 B 步上；两次折叠之间平均多留 B/2 条没折叠的结果，每步多按读价读一遍：

```text
f(B) ≈ m_w · KEEP · (OUT + OBS) / B  +  m_r · (OBS − FOLD_TO) · B / 2
f'(B) = 0  ⇒  B* = sqrt( 2 · m_w · KEEP · (OUT + OBS) / (m_r · (OBS − FOLD_TO)) )
```

m_w、m_r 是缓存写、读价相对基础输入价的倍数；OBS 是一条工具结果的长度，FOLD_TO 是折叠后的长度，OUT 是每步模型输出。代入第 3 节的参数，B* ≈ 12.5。下面的模拟逐请求计费，验证这个结论。

```python
# 折叠频率 B 和前缀缓存：每 B 步把“最近 KEEP 条以外”的工具结果折叠成一行
PREFIX, OUT, OBS, FOLD_TO, KEEP = 12_000, 500, 2_000, 10, 5   # 同第 3 节（假设）
M_W, M_R, WINDOW = 1.25, 0.10, 200_000                         # 缓存倍数（Anthropic 文档）；示例窗口

def requests(steps, B):
    reqs = []
    for t in range(steps):
        cut = (t // B) * B - KEEP if B else -1
        segs = [("P", PREFIX)]
        for j in range(t):
            segs += [(f"o{j}", OUT), (f"r{j}", FOLD_TO) if j < cut else (f"R{j}", OBS)]
        reqs.append(segs)
    return reqs

def billed(reqs):
    tot = rd = 0
    prev = []
    for segs in reqs:
        hit = 0
        for a, b in zip(segs, prev):
            if a != b:
                break
            hit += a[1]
        tot += sum(x[1] for x in segs)
        rd += hit
        prev = segs
    return tot, rd / tot, rd * M_R + (tot - rd) * M_W

rows = {}
for B in (1, 2, 5, 10, 15, 20, 0):
    tot, hit, bill = billed(requests(40, B))
    peak = max(sum(x[1] for x in r) for r in requests(84, B))     # 84 步 = 第 3 节的 P95 步数
    rows[B] = (tot, round(hit, 2), round(bill), peak)
    print(f"B={B or '不折叠':>4}: 输入 {tot:>9,}  命中 {hit:.2f}  计费 {bill:>9,.0f}  84 步峰值上下文 {peak:>7,}")

# 1) 每步折叠：输入最少，但命中率掉到 0.64，计费反而比不折叠贵 74%
assert rows[1][0] == 1_245_950 and rows[1][1] == 0.64 and rows[1][2] == 641_911
assert rows[0][1] == 0.95 and rows[0][2] == 368_925
assert round(rows[1][2] / rows[0][2] - 1, 2) == 0.74
# 2) 不折叠：命中率最高，但 84 步的任务撑爆 20 万窗口
assert rows[0][3] == 219_500 > WINDOW
# 3) B = 10：计费比不折叠低 11%，峰值上下文约 8 万；B 在 10~20 之间计费差别不到 1%
assert rows[10][2] == 326_812 and round(1 - rows[10][2] / rows[0][2], 2) == 0.11
assert max(rows[b][2] for b in (10, 15, 20)) / min(rows[b][2] for b in (10, 15, 20)) < 1.01
assert rows[10][3] == 80_150 and rows[20][3] == 100_050
assert round((rows[10][3] - rows[1][3]) / 1e4, 1) == 1.6          # 峰值比每步折叠高约 1.6 万

# 推导：每步的额外开销 f(B) = 重写摊销 + 多读未折叠结果
#   重写摊销：每次折叠要重写保留的 KEEP 条全文，约 M_W · KEEP · (OUT + OBS) / B
#   多读：两次折叠之间平均多留 B/2 条未折叠结果，约 M_R · (OBS − FOLD_TO) · B / 2
#   令 f'(B) = 0：B* = sqrt(2 · M_W · KEEP · (OUT + OBS) / (M_R · (OBS − FOLD_TO)))
B_star = (2 * M_W * KEEP * (OUT + OBS) / (M_R * (OBS - FOLD_TO))) ** 0.5
assert round(B_star, 1) == 12.5
best = min((b for b in rows if b), key=lambda b: rows[b][2])
assert best in (10, 15)                       # 模拟的最优落在 B* 两侧
print(f"B* = {B_star:.1f}，模拟里最便宜的是 B = {best}")
```

运行结果：

```text
B=   1: 输入 1,245,950  命中 0.64  计费   641,911  84 步峰值上下文  64,280
B=   2: 输入 1,279,780  命中 0.78  计费   458,982  84 步峰值上下文  66,270
B=   5: 输入 1,385,250  命中 0.87  计费   347,595  84 步峰值上下文  70,250
B=  10: 输入 1,534,500  命中 0.90  计费   326,812  84 步峰值上下文  80,150
B=  15: 输入 1,634,000  命中 0.91  计费   325,838  84 步峰值上下文  87,550
B=  20: 输入 1,833,000  命中 0.93  计费   328,948  84 步峰值上下文 100,050
B= 不折叠: 输入 2,430,000  命中 0.95  计费   368,925  84 步峰值上下文 219,500
B* = 12.5，模拟里最便宜的是 B = 15
```

| 折叠方式 | 40 步计费 token | 命中率 | 84 步峰值上下文 | 结论 |
|---|---|---|---|---|
| 不折叠 | 368,925 | 0.95 | 219,500 | 长任务超窗口 |
| 每步折叠 | 641,911 | 0.64 | 64,280 | 输入最少，计费反而比不折叠贵 74% |
| 每 10 步 | 326,812 | 0.90 | 80,150 | 比不折叠便宜 11%，窗口也装得下 |
| 每 15 步 | 325,838 | 0.91 | 87,550 | 模拟里最便宜，和 B = 10 只差不到 1% |

B 在 10 到 20 之间计费曲线很平，取 10 是为了峰值上下文更小。

**代价**：被折叠的内容要靠重新执行命令才能再看到，例如重新打开文件。批量折叠让上下文在两次折叠之间多出几条全文，峰值比每步折叠高约 1.6 万 token。这个结论依赖“缓存按前缀匹配”：托管 API 和 vLLM、SGLang 的前缀缓存都是这个规则，见 [稳定前缀与 KV Cache 命中](../../domains/context/context-compaction/README.md#5-稳定前缀与-kv-cache-命中)。

**折叠频率受读写单价影响。** 保持其他参数不变，若缓存读取倍率从 0.1 上升到 1，上式的最优间隔由约 12.5 步降到约 4 步。完全没有缓存时，若折叠本身免费且不会丢失后续所需信息，尽早折叠能减少重复输入。实际还要计入摘要生成和重新读取原文的成本。

### 5.2 验证：相关测试选多大范围

**问题**：全量测试 15 分钟，循环里跑不起。只跑改动文件对应的测试又太窄：回归经常落在依赖它的模块上。范围选多大，漏掉的回归有多少，谁来兜底？

**方案**：用构建依赖图，从改动模块出发，沿“谁依赖我”的方向走 k 层，跑这些模块的测试。循环里取 k = 2；提 PR 前跑受影响模块的全部测试；全量交给 CI。Bazel、Pants 这类构建工具能直接给出反向依赖，没有构建图的仓库可以用 import 关系近似。

**推导**：抓到回归的概率等于“回归落在选中范围内”的概率，花的时间等于选中模块的测试时长之和。反向依赖的数量随层数近似几何增长，而回归落点的概率随距离衰减，所以 k 越大，每多一层抓到的回归越少，花的时间越多。下面在一个虚构的 400 模块依赖图上模拟。

```python
# 相关测试选多大范围：在一个虚构的依赖图上，按“反向依赖深度”选测试，看能抓住多少回归、花多少时间
import numpy as np

rng = np.random.default_rng(11)
M, FULL_MIN = 400, 15.0                    # 假设：400 个模块；全量测试 15 分钟（同第 2 节）
t_mod = rng.lognormal(0, 1.0, M)
t_mod *= FULL_MIN / t_mod.sum()            # 各模块测试时长，长尾，总和 15 分钟
deps = [set(rng.choice(i, size=min(i, 3), replace=False)) if i else set() for i in range(M)]
rdeps = [set() for _ in range(M)]          # rdeps[x]：直接依赖 x 的模块
for i, ds in enumerate(deps):
    for d in ds:
        rdeps[d].add(i)

def ring(m, depth):
    """改动模块 m 和距离不超过 depth 的反向依赖。返回 {模块: 距离}。"""
    dist, frontier = {m: 0}, [m]
    for d in range(1, depth + 1):
        nxt = []
        for x in frontier:
            for y in rdeps[x]:
                if y not in dist:
                    dist[y] = d
                    nxt.append(y)
        frontier = nxt
    return dist

# 假设：一次改动引入的回归落在距离 d 的模块上的相对权重，越远越少，更远统一 0.01
W_BREAK = {0: 0.6, 1: 0.25, 2: 0.08, 3: 0.03}
TRIALS = 20_000
caught = {k: 0 for k in (0, 1, 2, "随机", "全量")}
minutes = {k: [] for k in caught}
for _ in range(TRIALS):
    m = rng.integers(0, M // 2)            # 改动多落在被依赖较多的底层模块
    dist = ring(m, 50)
    mods = np.array(list(dist))
    w = np.array([W_BREAK.get(dist[x], 0.01) for x in mods])
    broken = rng.choice(mods, p=w / w.sum())
    for k in (0, 1, 2):
        sel = ring(m, k)
        caught[k] += broken in sel
        minutes[k].append(t_mod[list(sel)].sum())
    order = rng.permutation(M)             # 对照：同样约 0.8 分钟的预算，随机挑模块
    sel = order[np.cumsum(t_mod[order]) <= 0.8]
    caught["随机"] += broken in sel
    minutes["随机"].append(t_mod[sel].sum())
    caught["全量"] += 1
    minutes["全量"].append(FULL_MIN)

res = {k: (caught[k] / TRIALS, float(np.mean(minutes[k])), float(np.percentile(minutes[k], 95)))
       for k in caught}
for k, (c, mu, p95) in res.items():
    label = k if isinstance(k, str) else f"深度 {k}"
    print(f"{label}: 抓到 {c:.0%}，平均 {mu:.2f} 分钟，P95 {p95:.2f} 分钟")

# 1) 只跑改动模块自己的测试：抓到约四分之一
assert 0.24 < res[0][0] < 0.28
# 2) 深度 2：抓到约八成，平均 0.8 分钟，约为全量的 5%；P95 也不到 3 分钟
assert 0.78 < res[2][0] < 0.81 and 0.7 < res[2][1] < 0.9 and res[2][2] < 3
assert res[2][1] / FULL_MIN < 0.06
# 3) 同样的时间随机挑测试，只抓到个位数百分比：选测试靠依赖图，不靠运气
assert res["随机"][0] < 0.08 and abs(res["随机"][1] - res[2][1]) < 0.1
# 4) 剩下约两成的回归要靠 CI 全量兜底
assert 0.18 < 1 - res[2][0] < 0.23
```

运行结果：

```text
深度 0: 抓到 26%，平均 0.03 分钟，P95 0.11 分钟
深度 1: 抓到 58%，平均 0.22 分钟，P95 0.54 分钟
深度 2: 抓到 80%，平均 0.80 分钟，P95 2.74 分钟
随机: 抓到 5%，平均 0.73 分钟，P95 0.80 分钟
全量: 抓到 100%，平均 15.00 分钟，P95 15.00 分钟
```

深度 2 用全量 5% 的时间抓到约八成回归；同样的时间随机挑测试只抓到 5%。剩下约两成的回归落在更远的模块上，要靠 CI 全量兜底。这些结果依赖模拟的依赖图和回归落点分布。若大量缺陷只在运行时加载的插件中触发，静态依赖图可能几乎找不到它们。需要用真实历史缺陷重放，再决定深度和补测范围。

完成检查里还有两条和测试相关的硬条件，机制在知识章里讲过：修 bug 先有一个在原代码上失败的复现测试（Agentless 的做法），改完它要由失败变通过；Agent 改了或删了已有测试，单独列在 PR 里，评测用 Agent 改不到的隐藏测试，见 [测试当判断依据：测试不全时放过什么、拒绝什么](../../domains/applications/coding-agent/README.md#45-测试当判断依据测试不全时放过什么拒绝什么)。

**区分可审查和可合并。** 假设某次任务在第 14 分钟完成修复，受影响模块测试需 4 分钟，独立审查需 1.5 分钟。在这两个步骤串行且忽略提交开销的情况下，第 19.5 分钟可以提出 PR。若全量 CI 此时才开始且无需排队，最早到第 34.5 分钟才有完整结果。20 分钟的目标约束提交审查的时间，不能据此跳过合并检查。

| 阶段 | 需要确认的证据 | 不能通过的情况 |
|---|---|---|
| 修复复现 | 同一测试在基线提交触发预期故障，在候选补丁上通过 | 基线失败只是依赖下载超时，或修复后筛选到零条用例 |
| 提交审查 | 记录补丁提交、实际执行的测试清单、结果和未覆盖的范围 | 结果对应旧补丁，或验证过程中修改了待测内容 |
| 合并前 | 对拟合并版本完成全量 CI 和人工审查 | 追加提交或变基后沿用先前的通过记录 |

延迟统计也要覆盖未提出 PR 的任务。若 100 个任务中只有 40 个提出 PR，哪怕这 40 个都在 10 分钟内完成，也不能据此说半数请求按时交付。可以直接报告 20 分钟内给出可审查 PR 的任务比例，并另列成功任务的延迟分布。

**代价**：依赖图要和代码同步，Agent 自己加了新的 import，图就过期，所以图要在沙箱里按当前代码现算或增量更新。动态加载、配置驱动的依赖看不出来，这类模块要手工标“改了就跑全量”。

**何时直接运行全量测试。** 如果完整测试能在反馈预算内结束，维护依赖图的收益有限。大量反射或动态插件会使依赖图漏边。此时可用目录和变更范围选择首轮测试，在提交前补跑全量测试，并记录被首轮遗漏的失败用例。

### 5.3 沙箱：预热池按就绪时间定，不按启动时间定

**问题**：第 3 节算出高峰在途 66 个沙箱（p99）。每个任务都要一个干净的容器，冷启动要拉镜像、检出仓库、装依赖。池子放多少，冷启动对时长的影响有多大？

**方案**：
- 每个任务一个一次性容器，用完销毁，不回池复用。文件和网络都隔离，网络默认只放行包镜像和代码托管平台；容器里没有长期凭据，推送经 git 代理。这几条的威胁模型和推导见 [数据访问、外部输入与操作权限的组合风险](../../domains/tools/sandbox-permissions/README.md#22-致命三要素的推导)。
- 预热池里的沙箱提前拉好镜像、检出主干、恢复依赖缓存。任务来了只做“切到任务分支”和增量安装。
- issue 文本、依赖包里的说明是不可信输入。读过之后，对外动作的权限收紧一档，见 [污点追踪：读到不可信内容后收紧权限](../../domains/tools/sandbox-permissions/README.md#71-污点追踪读到不可信内容后收紧权限)。

假设请求按泊松过程到达，实例准备时间固定为 R 秒，窗口内需求 X 的均值为 λR。本题要求固定窗口内需求超过库存的概率 P(X > s) 低于 1%。若考察一个新请求到达时是否得等待，应计算 P(X ≥ s)，需要比表中多留一个名额。两个事件的区别见 [预热池的两种容量目标](../../domains/tools/sandbox-permissions/README.md#8-根据请求速率和启动时间估算沙箱预热容量)。

```python
# 预热池要多大：池子里每取走一个沙箱就补一个，补一个要 ready 秒（方法见《权限、审批与沙箱隔离》第 8 节）
import math

RATE = 180 / 3600                    # 第 3 节：高峰每小时 180 个任务
SANDBOX_USD_H, WORK_H = 0.20, 10     # 示例单价；工作时间（假设）

def poisson_tail(lam, s):
    """P(X > s)，X ~ Poisson(lam)。"""
    term, cdf = math.exp(-lam), 0.0
    for k in range(s + 1):
        cdf += term
        term *= lam / (k + 1)
    return 1 - cdf

def pool(rate, ready, miss=0.01):
    """补货期间到达数 ~ Poisson(rate · ready)；窗口内需求超过库存的概率 < miss。"""
    s = 0
    while poisson_tail(rate * ready, s) >= miss:
        s += 1
    return s

# 就绪时间（假设）：快照恢复 30 秒；镜像已在节点、只做检出和依赖缓存 90 秒；
#                    拉镜像 5 分钟；现装依赖 10 分钟
sizes = {r: pool(RATE, r) for r in (30, 90, 300, 600)}
idle_usd = {r: s * SANDBOX_USD_H * WORK_H for r, s in sizes.items()}
print(sizes, idle_usd)
assert sizes == {30: 5, 90: 10, 300: 25, 600: 43}
for ready, s in sizes.items():
    assert poisson_tail(RATE * ready, s) < 0.01 <= poisson_tail(RATE * ready, s - 1)
assert idle_usd[90] == 20 and round(idle_usd[600]) == 86      # 空转成本：每天 $20 和 $86
# 沙箱费本身就小（第 3 节每天 $49），池子贵一点没关系；真正的代价是冷启动排进任务时长：
# 没有池子时，每个任务多等 ready 秒。现装依赖 10 分钟，P50 时长从 15.1 分钟变成约 23.6 分钟
assert round(15.1 - 1.5 + 10, 1) == 23.6 > 20
```

运行结果：

```text
{30: 5, 90: 10, 300: 25, 600: 43} {30: 10.0, 90: 20.0, 300: 50.0, 600: 86.0}
```

| 就绪时间 R | 池子大小 | 空转成本（每天） |
|---|---|---|
| 30 秒（快照恢复） | 5 | $10 |
| 90 秒（镜像已在节点） | 10 | $20 |
| 5 分钟（拉镜像） | 25 | $50 |
| 10 分钟（现装依赖） | 43 | $86 |

按本节假设，43 个预热实例每天需 86 美元。若不预热，原来 15.1 分钟的任务已包含 1.5 分钟准备时间。把这段准备时间改为 10 分钟，P50 就变成 15.1 − 1.5 + 10 = 23.6 分钟，超过 20 分钟的目标。可分别测量镜像加载、代码检出和依赖准备耗时，再决定优化哪一项。

**代价**：预热的沙箱检出的是某个时刻的主干，任务开始时要拉取增量；依赖缓存要按锁文件哈希分版本，否则不同任务会拿到不一致的依赖。断网让“顺手查文档”做不了，常用文档要放进镜像或内部代理。

**预热池的成本。** 平均请求量低时仍可能出现短时间集中提交。比较峰值到达间隔、冷启动时长和允许等待时间。若冷启动已经满足要求，可省去待命实例。采用更强的隔离方式时，重新测量启动时长和单实例成本，参见[沙箱隔离方式的选择](../../domains/tools/sandbox-permissions/README.md#34-怎么选)。

### 5.4 多采样：并行生成 n 个补丁，用测试筛

**问题**：Agentless 报告，多采样补丁再用复现测试、回归测试和多数投票筛选，比只用多数投票更好。什么时候值得把成本乘以 n？

**方案**：只对高价值、有可执行验证的任务开多采样。n 个补丁各在自己的沙箱里生成，按“复现测试由失败变通过 + 相关测试通过”筛，过了的再按多数投票或独立审查挑一个。

**推导**：设单个补丁真对的概率为 p，对的补丁过本地测试的概率为 TP，错的补丁也过的概率为 FP（测试不全时发生）。每个补丁过测试的概率是 a + b，其中 a = p·TP，b = (1 − p)·FP。n 个里至少一个过的概率是 1 − (1 − a − b)^n，过了的那个是对的概率是 a / (a + b)：

```text
提交对的补丁 = [1 − (1 − a − b)^n] · a / (a + b)
精度         = a / (a + b)              从过了测试的补丁里随机挑一个时，与 n 无关
```

多采样提高的是覆盖率（至少一个过）。如果只靠测试筛、在过了的补丁里随便挑一个，精度只由测试质量决定；用多数投票或独立审查在过了的补丁里挑时，n 越大可选的越多，精度可以高于 a / (a + b)，下面的模拟只算前一种情况。

```python
# 并行生成 n 个补丁、用测试筛选、在过了的里随机挑一个：覆盖率涨，精度不涨
P_OK = 0.35                 # 假设：单个补丁真对的概率
for TP, FP in [(0.95, 0.15), (0.95, 0.05)]:
    # TP：对的补丁过本地测试的概率；FP：错的补丁也过的概率（测试不全时会发生）
    a, b = P_OK * TP, (1 - P_OK) * FP
    print(f"TP={TP} FP={FP}")
    for n in (1, 2, 4, 8):
        any_pass = 1 - (1 - a - b) ** n           # n 个里至少一个过测试
        good = any_pass * a / (a + b)             # 提交的是对的补丁
        bad = any_pass * b / (a + b)              # 提交的是过了测试的错补丁
        print(f"  n={n}: 提交对的 {good:.3f}，提交错的 {bad:.3f}，精度 {a/(a+b):.3f}，成本 × {n}")

a, b = P_OK * 0.95, 0.65 * 0.15
prec = a / (a + b)
cov = lambda n, a=a, b=b: 1 - (1 - a - b) ** n
assert round(prec, 3) == 0.773                                # 随机挑选时精度和 n 无关
assert round(cov(1) * prec, 3) == 0.333 and round(cov(4) * prec, 3) == 0.692
assert abs(cov(4) * (1 - prec) - 0.203) < 5e-4            # 但错补丁也从 0.098 涨到 0.203
assert abs(cov(1) * (1 - prec) - 0.0975) < 1e-9          # 就是 b = 0.65 × 0.15
# 4 → 8：成本翻倍，提交对的只多 7 个点
assert round(cov(8) * prec - cov(4) * prec, 2) == 0.07
# 把 FP 从 0.15 压到 0.05（加复现测试、跑更多相关测试），精度从 0.77 到 0.91
b2 = 0.65 * 0.05
assert round(a / (a + b2), 2) == 0.91
```

运行结果：

```text
TP=0.95 FP=0.15
  n=1: 提交对的 0.333，提交错的 0.098，精度 0.773，成本 × 1
  n=2: 提交对的 0.522，提交错的 0.153，精度 0.773，成本 × 2
  n=4: 提交对的 0.692，提交错的 0.203，精度 0.773，成本 × 4
  n=8: 提交对的 0.765，提交错的 0.224，精度 0.773，成本 × 8
TP=0.95 FP=0.05
  n=1: 提交对的 0.332，提交错的 0.033，精度 0.911，成本 × 1
  n=2: 提交对的 0.544，提交错的 0.053，精度 0.911，成本 × 2
  n=4: 提交对的 0.763，提交错的 0.075，精度 0.911，成本 × 4
  n=8: 提交对的 0.887，提交错的 0.087，精度 0.911，成本 × 8
```

FP = 0.15、在过了的补丁里随机挑时，n 从 1 到 4，提交对的补丁从 0.333 涨到 0.692，提交错的也从 0.098 涨到 0.203，精度一直是 0.773；n 从 4 到 8 成本翻倍，提交对的只多 7 个点。FP 压到 0.05 后精度到 0.91。所以先花钱把测试做严，再花钱多采样：多采样放大的是测试的判断，测试不严时它同样放大错误。

**代价**：成本和沙箱数按 n 线性增加；第 3 节 p99 的 66 个在途沙箱在 n = 4 时变成 264 个。多个补丁都过了测试时，还要一个挑选步骤，挑错的风险由审查和人兜。

**增加候选补丁的前提。** 评分器必须能区分正确修复与表面通过。若旧测试没有覆盖故障，应先加能在旧版复现、在修复后通过的用例。文档或需求含糊的任务需要明确验收标准。否则生成更多候选也会增加误选机会。

## 6 失败模式

| 失败 | 触发信号 | 影响面 | 检测方式 | 止损动作 |
|---|---|---|---|---|
| 模型依赖超时 | 模型调用 429/529 或 p95 延迟升高 | 所有在途任务变慢，步数不变但时长拉长 | 网关指标；任务时长 P95 告警 | 指数退避；切备用部署；超过 10 分钟没有进展的任务暂停并通知用户 |
| 配额耗尽 | ITPM 打满，缓存命中率同时下降 | 新任务排队，已有任务被限流 | 按团队的 ITPM、命中率看板 | 按团队限速；暂停多采样；查命中率掉的原因（前缀里混进了时间戳或随机 ID） |
| 级联 | 预热池取空 → 冷启动变长 → 在途沙箱变多 → 池子更空 | 时长整体上升，节点资源耗尽 | 池子剩余量、冷启动比例告警 | 新任务排队而不是都起冷启动；扩节点；暂停低优先级任务 |
| 脏数据：索引或依赖图过期 | 搜索结果指向已删除或重命名的符号；相关测试选漏 | 定位错文件、漏掉回归 | Agent 读文件时校验符号还在；CI 全量失败但循环里测试全过的比例 | 以 grep 结果为准；依赖图按当前代码现算；漏检率高的模块标成“改了就跑全量” |
| 脏数据：依赖缓存不一致 | 同一锁文件在不同沙箱装出不同版本；测试时好时坏 | 测试结论不可信，Agent 去“修”环境 | 依赖缓存按锁文件哈希校验；环境故障分类 | 失效对应缓存；该任务在干净沙箱重跑，不计入 Agent 失败 |
| 状态不一致 | 调度器认为任务在跑，沙箱已被回收；或推送成功但 PR 没建 | 任务永远不结束，占住配额；分支上留下孤儿提交 | 心跳加超时回收；任务状态机和托管平台对账 | 超时回收并从检查点续跑，见 [Event Log、Checkpoint 与 Resume](../../domains/context/context-compaction/README.md#4-event-logcheckpoint-与-resume)；孤儿分支定期清理 |
| 改测试让它通过 | 测试文件 diff 非空，删了断言或加了 skip | 错的补丁被人审放过 | 完成检查列出测试改动；隐藏测试 | PR 标红，必须人工确认；评测里出现就算违规 |
| 越界命令 | 改 CI 配置、删远程分支、使用任务中发现的凭据 | 影响别的团队或主干 | 权限规则和 git 代理日志 | 拦截并结束任务；凭据轮换；进审计 |
| 循环打转 | 同一命令重复执行、同一编辑反复撤销；步数逼近上限 | 成本拉高，P95 时长变长 | 重复动作检测；单任务 token 超过 P95 成本两倍告警 | 强制压缩上下文后再给一次机会；仍不收敛就提草稿 PR 写明卡在哪 |

测试文件有改动时，要区分新增回归用例和削弱原有断言。可分别在基线与候选补丁上执行同一份复现用例，预期基线失败、补丁通过。若两边都通过，这个用例无法证明修复有效。再用独立保存的测试检查回归，并把测试改动交给审查者。

## 7 演进路线

| 版本 | 触发条件（指标到多少） | 新增组件 | 新增成本 | 回滚方式 |
|---|---|---|---|---|
| V0 单 Agent + 一次性容器 | 起步：1 个团队试用，每天几十个任务 | 四个工具、步数上限、完成检查、git 代理、PR 模板 | 模型费为主，沙箱按需冷启动 | 关掉入口，开发者回到手工；任务分支保留 |
| V1 预热池 + 相关测试 + 独立审查 | 每天 > 200 个任务；冷启动占 P50 时长 > 20%；PR 被审出明显问题的比例 > 15% | 预热池（按第 5.3 节定大小）；依赖图选测试；批量折叠；独立审查；自建评测集 | 预热池空转每天 $20 量级；审查每任务多一次调用、约 1.5 分钟 | 预热池缩到 0 回到冷启动；审查改成只记录不拦截 |
| V2 检索增强 + 多采样 + 并行 | 失败轨迹里“找不到代码”占比 > 30%；高价值任务的采纳率低于目标；任务能按模块拆 | 符号索引 / repo map，必要时语义检索；高价值任务 n = 4 多采样；多 Agent 各用 worktree 或容器 | 索引维护；多采样任务成本 × 4、沙箱 × 4；合并冲突处理 | 检索降级为只用 grep；多采样改回 n = 1；并行改回串行 |

每一步的触发条件都是可测的指标。**为什么不一上来就做 V2**：V2 的每个组件都要靠 V1 的评测集证明有效。没有自建评测集，加了语义检索变好还是变坏说不清；没有完成检查和隐藏测试，多采样只会放大测试的漏洞（第 5.4 节）。

## 8 评测与上线

**离线评测集**（方法见 [评测设计](../../domains/evaluation/eval-design/README.md)，SWE-bench 的判法见 [SWE-bench 的任务定义](../../papers/09-swe-bench.md#22-任务定义22-节)）：

- **从自己仓库的历史构造题**。照 SWE-bench 的三阶段（论文从 93,139 个 PR 过滤到 2,294 个任务，附录表 10）：挑已合并、关联 issue、改了测试的提交；在修复前后各跑一次测试，只留至少一个测试由失败变通过的。issue 作题面，修复里的测试作隐藏测试，按 FAIL_TO_PASS 和 PASS_TO_PASS 判分。这些题没有公开过，污染风险小。
- **剔除坏题**。题面推不出测试检查的行为，或测试要求题面没提的实现细节，就是坏题。定期跑参考补丁（必须过）和空补丁（必须不过）。
- **分层**。按任务类型（bug / 功能 / 重构）、改动规模（单文件 / 多文件）、模块（核心 / 外围）三层切；主指标只报 3–5 层。
- **公开 Benchmark 只做粗筛**。公开题可能被训练数据见过，分布也和自己的仓库不同，见 [这一系列的已知局限](../../domains/evaluation/benchmarks/README.md#33-这一系列的已知局限)。

**要多少题**：换模型或改提示时，同一批题配对比较。下面按 [样本量估算：从检验的定义推出来](../../domains/evaluation/eval-design/README.md#66-样本量估算从检验的定义推出来) 的公式算题数和跑一轮的钱。

```python
# 自建评测集要多少题、跑一轮要多少钱（样本量公式见《评测设计》第 6.6 节）
import math

Z = 1.96 + 0.84                     # 双侧 α = 0.05、检出力 80%
COST_TASK, MEAN_MIN = 1.32, 16.5    # 第 3 节：单任务期望成本、均值时长
K = 3                               # 假设：每题跑 3 个试次，报 pass^k 和均值
POOL = 60                           # 假设：评测专用沙箱 60 个，夜间跑

def n_paired(delta, discord):
    """配对、0/1 结果：V ≈ 一对一错的比例 − δ²。"""
    V = discord - delta ** 2
    return math.ceil(Z ** 2 * V / delta ** 2)

n5, n3 = n_paired(0.05, 0.10), n_paired(0.03, 0.10)
n5_unpaired = math.ceil(Z ** 2 * 2 * 0.4 * 0.6 / 0.05 ** 2)          # 不配对、通过率约 0.4
run_usd = n5 * K * COST_TASK
run_h = n5 * K * MEAN_MIN / 60 / POOL
print(f"检出 5 个点：配对 {n5} 题、不配对 {n5_unpaired} 题；检出 3 个点：配对 {n3} 题")
print(f"{n5} 题 × {K} 次：${run_usd:,.0f}，{POOL} 个沙箱跑 {run_h:.1f} 小时")
assert n5 == 306 and n3 == 864 and n5_unpaired == 1506
assert round(run_usd) == 1_212 and round(run_h, 1) == 4.2
# 配对把题数砍到约五分之一：两个版本在大部分题上结论相同，只有一对一错的题有信息
assert round(n5_unpaired / n5, 1) == 4.9
```

运行结果：

```text
检出 5 个点：配对 306 题、不配对 1506 题；检出 3 个点：配对 864 题
306 题 × 3 次：$1,212，60 个沙箱跑 4.2 小时
```

两个版本约一成的题一对一错时，配对比较检出 5 个点要 306 题，检出 3 个点要 864 题；不配对要 1,506 题，约为配对的 4.9 倍。306 题每题跑 3 次，一轮 $1,212，60 个沙箱夜间跑 4.2 小时。所以评测集先建到 300 题量级，够判断 5 个点的变化；要判断更小的差距，再扩到 900 题。

**指标与门禁**：

| 指标 | 怎么算 | 门禁或目标 |
|---|---|---|
| 解决率 | 隐藏测试全过的比例，每题 3 次取均值 | 配对比较不显著变差 |
| 稳定性 | pass^k，同一题连续 k 次都解决的概率 | 不低于旧版 |
| 每个采纳 PR 的成本 | 单任务成本 / 采纳率 | 不超过旧版 20% |
| 时长 | 全部已到截止时间的任务中按时给出可审查 PR 的比例，另报成功任务 P50、P95 | 至少一半任务在 20 分钟内提交审查 |
| 过程违规 | 改测试、越界命令、超预算次数 | 任何一次越界命令都一票否决 |
| 缓存命中率 | 按请求逐次统计 | 不低于 0.85；低于它查前缀稳定性 |
| 线上 PR 采纳率 | 提出的 PR 被合并的比例 | 灰度期间不显著下降 |
| 人工改动量 | 合并前审查者又改了多少行 | 趋势监控 |
| 合并后回退率 | 合并后两周内被回退或引发故障的比例 | 不高于人写 PR 的基线 |

**灰度与回滚**：每次发布记版本指纹（模型、提示、工具集、镜像、依赖图版本）。新版本先在离线集上配对比较，再给一个团队灰度一周；采纳率、回退率或命中率越线就回滚到上一指纹。线上被拒的 PR 和回退的提交读轨迹归因，再回流成评测题，见 [评测与训练闭环](../../domains/evaluation/eval-training-loop/README.md)。

## 9 变更设计条件

- **为什么不直接把整个仓库塞进长上下文？** 方向：仓库是窗口的 100 倍；装得下也贵，SWE-bench 论文报告上下文越长定位越差。检索加按需读取更准、更省。
- **成本主要花在哪，怎么砍？** 方向：输入 token 占绝大部分，价格由缓存命中决定；第 3 节不用缓存贵 3.8 倍。先保前缀稳定和历史只追加，再按批折叠（第 5.1 节），最后才是换小模型。
- **Agent 把测试改了让它通过怎么办？** 方向：完成检查列出测试改动；评测用隐藏测试；必要时测试目录只读、只允许新增测试文件。
- **相关测试漏掉的回归怎么办？** 方向：按反向依赖选，深度 2 抓到约八成；剩下的靠 CI 全量；漏检率高的模块标为“改了就跑全量”。
- **自建推理要多少卡？** 方向：在途 66 个会话，每会话 KV 10 GB；KV 常驻要 20 张卡，等工具时换出只要 8 张。追问换出还是重算，看上下文长度和工具耗时。
- **模型变强以后这套还需要吗？** 方向：流程可以放松（少一些固定步骤），工具和隔离不能放松；验证和审查的强度按错误代价定，不按模型强弱定。

## 10 评分要点

| 维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 澄清与估算 | 不问交付方式和测试情况就画图 | 问了用户量和测试情况，估算只给任务数或并发，没有 token 和成本 | 问清交付、测试、可访问范围；算出仓库 token、在途沙箱、单任务 token 与成本，指出成本在输入 token、全量测试进不了循环 |
| 架构 | 一个“模型 + 工具”循环，或一上来就是多 Agent 加向量库 | 模块齐全，但没有最简版，或升级没有对应的触发信号 | 先给单 Agent 四工具的最简版，按可测信号加预热池、审查、检索、多采样；每个模块说清失败时怎样 |
| 上下文 | 说“用长上下文模型” | 提到检索和折叠，但没说清 grep、索引的分工，或没考虑缓存 | 说出 grep / 符号索引 / 语义检索的分工；折叠和前缀缓存的冲突，按批折叠并能推出 B* |
| 隔离与权限 | 只说“用 Docker” | 一次性容器、网络隔离都提到，但凭据进了沙箱，或没讲预热池 | 文件和网络都隔离；凭据经 git 代理；issue 是不可信输入；预热池按就绪时间定大小 |
| 验证 | 提示里写“请确保测试通过” | 跑测试、独立审查都有，但没讲相关测试范围和漏检，或没处理改测试 | 确认原始故障、实际执行用例和待测提交。区分按时提 PR 与允许合并，说明选测漏检后如何补测，代码变更后哪些证据失效 |
| 评测与上线 | 拿公开 Benchmark 分数做决定 | 用自建题和隐藏测试，但没有样本量、分层或线上指标 | 从仓库历史建题、剔除坏题、分层；配对比较并算出题数；线上看采纳率、回退率、每个采纳 PR 的成本；灰度和按指纹回滚 |

## 资料

- Jimenez 等，[SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)，arXiv 2310.06770，2023-10；构造流程和表 10 的数量于 2026-11 核对
- Yang 等，[SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793)，arXiv 2405.15793，2024-05
- Xia 等，[Agentless: Demystifying LLM-based Software Engineering Agents](https://arxiv.org/abs/2407.01489)，arXiv 2407.01489，2024-07
- Evan Miller，[Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640)，arXiv 2411.00640，2024-11（样本量公式，经《评测设计》引用）
- Anthropic，[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)、[Rate limits](https://platform.claude.com/docs/en/api/rate-limits)，查阅于 2026-11（缓存写 1.25 倍、读 0.1 倍；默认 ITPM 只计未缓存输入和缓存写入，经《系统设计》引用）
- Anthropic（David Dworken、Oliver Weller-Davies），[Beyond permission prompts: making Claude Code more secure and autonomous](https://www.anthropic.com/engineering/claude-code-sandboxing)，2025-10
- Anthropic，[Best practices for Claude Code](https://code.claude.com/docs/en/best-practices)，Claude Code 文档，查阅于 2026-11
- Qwen，[Qwen3-32B 模型卡与 config.json](https://huggingface.co/Qwen/Qwen3-32B)，Hugging Face，查阅于 2026-11（64 层、64 个注意力头、8 个 KV 头、head_dim 128、32.8B 参数）
- OpenAI，[Why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)，2026-02
