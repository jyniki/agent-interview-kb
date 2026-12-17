# 设计题：多租户 Agent 推理服务

> 设计题 · inference、harness · 限时 45 分钟 · 追问题：[questions.md](questions.md)
> 前置：[inference/01 KV Cache 与显存估算](../../domains/inference/kv-cache-memory/README.md)、[inference/02 批处理与 PD 分离](../../domains/inference/batching-pd/README.md)、[inference/05 面向 Agent 的推理](../../domains/inference/agent-serving/README.md)、[harness/05 模型网关](../../domains/services/gateway-reliability/README.md)、[core/13 系统设计方法](../../domains/applications/system-design/README.md)

## 1 题面

16 张 H100 要为三类任务提供同一个 8B 模型的推理服务。编程助手和客服都有首字与后续输出的延迟要求，离线评测可以等待。如何估计容量，怎样让空闲算力服务于评测？

## 2 澄清

| 问题 | 为什么要问 | 本题假设 |
|---|---|---|
| 模型和精度 | 决定权重和每 token KV | Qwen3-8B，BF16，单卡一个副本（TP=1，TP 是张量并行的卡数） |
| 硬件 | 决定显存、带宽、算力 | 2 台机器 × 8 张 H100 SXM 80 GB，共 16 张；带宽 3.35 TB/s，稠密 BF16 约 990 TFLOPS |
| 流量形态 | Agent 和聊天负载差别很大 | 在线两个租户合计高峰每秒 3 个任务；每个任务 10 轮模型调用；全天平均是高峰的 40% |
| 每轮的 token | 决定 Prefill 和 KV | 系统提示加工具定义 6,000 token；每轮新增 1,500 token（上一轮输出加工具结果）；每轮输出约 300 token |
| 工具等待 | 决定会话在显存里空闲多久 | 每轮模型约 3 秒，之后等工具平均 5 秒 |
| SLO | 决定调度和要不要分离 | 在线租户 TTFT P95 ≤ 1 秒，TPOT P95 ≤ 50 ms；离线评测每天 2 万个任务，当天跑完即可 |
| 隔离要求 | 决定缓存和配额怎么做 | 不同租户的数据和缓存互相不可见；每个租户有 token 配额 |
| 主机内存 | 决定 KV 能不能换出 | 每台机器 2 TB 主机内存（假设） |

TTFT 是首 token 延迟，TPOT 是之后每个输出 token 的平均间隔，定义见 [inference/02 第 2.1 节](../../domains/inference/batching-pd/README.md#21-ttfttpotitl)。

## 3 估算

KV 公式和单卡 KV 预算的推导见 [inference/01 第 3.3 节](../../domains/inference/kv-cache-memory/README.md#33-数值例子一张卡能放几条会话)，Prefill 和 Decode 的瓶颈分析见 [inference/02 第 4 节](../../domains/inference/batching-pd/README.md#4-prefill-与-decode-的计算特点)。这里直接用结论：每 token KV 147,456 字节（144 KiB），单卡 KV 预算 51.6 GB（引擎用 90% 显存、预留 4 GB）。

Prefill 的有效利用率取 50%（假设）。代码同时给两种口径：只算线性层（2N 每 token，N 是参数量），和加上注意力项（4·L·d·位置，L 是层数，d 是注意力总维度）。上下文 1 万多 token 时注意力项让 Prefill 多 25% 到 35%，不能忽略。

```python
"""多租户 Agent 推理服务：规模、容量（显存、Prefill、Decode）估算。
参数来源：Qwen3-8B 的 config.json（36 层、32 个注意力头、8 个 KV 头、head_dim 128）；
H100 SXM 的带宽和 BF16 稠密算力用公开规格；其余是第 2 节的假设，注释在行尾。"""
GB = 1e9
P, L, NH, KVH, HD = 8.2e9, 36, 32, 8, 128          # 公开规格
BW, PEAK = 3.35e12, 990e12                          # 公开规格：B/s、FLOP/s
NGPU = 16
USABLE, RESERVE, MFU = 0.9, 4 * GB, 0.5             # 引擎可用比例、运行时预留、Prefill 利用率（假设）
RATE, TURNS, SYS, DELTA, OUT = 3.0, 10, 6000, 1500, 300   # 流量形态（假设）
T_MODEL, T_TOOL = 3.0, 5.0                          # 每轮模型、工具等待（假设）
KV = 2 * L * KVH * HD * 2                           # 每 token KV 字节
W = 2 * P                                           # BF16 权重字节
BUDGET = 80 * GB * USABLE - W - RESERVE             # 单卡留给 KV 的字节
# ---- 规模与显存 ----
ctx = [SYS + DELTA * (k - 1) for k in range(1, TURNS + 1)]   # 第 k 轮的 prompt 长度
avg_ctx = sum(ctx) / TURNS
sess = avg_ctx * KV                                 # 一个会话平均占的 KV
per_card = int(BUDGET // sess)
stay = TURNS * (T_MODEL + T_TOOL)                   # 一个任务的停留时间
inflight = RATE * stay                              # Little 定律：在途会话
calls = RATE * TURNS                                # 模型调用/秒
running = calls * T_MODEL                           # 同时在跑模型的调用
waiting = inflight - running
print(f"每 token KV {KV:,} B；单卡 KV 预算 {BUDGET/GB:.1f} GB；会话平均 {sess/GB:.2f} GB，单卡 {per_card} 个")
print(f"在途会话 {inflight:.0f}（在跑 {running:.0f}，等工具 {waiting:.0f}）；"
      f"KV 需求 {inflight*sess/GB:.0f} / {NGPU*BUDGET/GB:.0f} GB，约 {inflight*sess/BUDGET:.1f} 张卡")
print(f"等工具会话换到 CPU 要 {waiting*sess/GB:.0f} GB 主机内存")
assert KV == 147_456 and round(KV / 1024) == 144
assert round(BUDGET / GB, 1) == 51.6 and avg_ctx == 12_750 and ctx[-1] == 19_500
assert round(sess / GB, 2) == 1.88 and per_card == 27
assert (stay, inflight, running, waiting) == (80, 240, 90, 150)
assert round(inflight * sess / GB) == 451 and round(NGPU * BUDGET / GB) == 826
assert round(inflight * sess / BUDGET, 1) == 8.7 and round(waiting * sess / GB) == 282
# ---- Prefill：线性层 2N 每 token，注意力 4·L·d·(位置) 每 token ----
def flops(a, b):
    """前缀 a 个 token 已在缓存里，现算位置 a 到 b 的 Prefill FLOPs。"""
    n = b - a
    return 2 * P * n + 4 * L * NH * HD * (a + 1 + b) * n / 2
rate = PEAK * MFU
lin_tps = rate / (2 * P)                            # 只算线性层的单卡 Prefill token/秒
new_avg = (SYS + (TURNS - 1) * DELTA) / TURNS       # 完美复用时每次调用的新 token
f_none = sum(flops(0, c) for c in ctx) / TURNS
f_reuse = (flops(0, SYS) + sum(flops(ctx[k - 1], ctx[k]) for k in range(1, TURNS))) / TURNS
cards = {
    "不复用（只算线性层）": calls * avg_ctx / lin_tps,
    "完美复用（只算线性层）": calls * new_avg / lin_tps,
    "不复用（含注意力）": calls * f_none / rate,
    "完美复用（含注意力）": calls * f_reuse / rate,
}
for k, v in cards.items():
    print(f"Prefill {k}：{v:.1f} 张卡")
hit = 1 - new_avg / avg_ctx                         # 命中率 = 命中的 prompt token / prompt token
def prefill_cards(h):
    """命中率为 h 时的 Prefill 卡数（只算线性层，和上面口径一致）。"""
    return calls * avg_ctx * (1 - h) / lin_tps
print(f"完美复用的命中率 {hit:.1%}；命中率 50% 时 {prefill_cards(0.5):.1f} 张卡")
assert round(lin_tps, -3) == 30_000 and new_avg == 1950
assert [round(v, 1) for v in cards.values()] == [12.7, 1.9, 15.9, 2.6]
assert round(hit, 3) == 0.847 and round(prefill_cards(0.5), 1) == 6.3
# ---- Decode：一步读一遍权重和在批会话的 KV ----
k_card = running / NGPU                             # 每卡在批的请求数
step = (W + k_card * sess) / BW
dec_tps = NGPU * k_card / step
full_step = (W + per_card * sess) / BW              # 单卡塞满 27 个会话时
print(f"Decode：每卡 {k_card:.1f} 个，一步 {step*1e3:.1f} ms，16 卡 {dec_tps:,.0f} token/s（需求 {calls*OUT:,.0f}）")
print(f"单卡塞满 {per_card} 个会话时一步 {full_step*1e3:.1f} ms")
assert round(k_card, 1) == 5.6 and round(step * 1e3, 1) == 8.1
assert round(dec_tps, -2) == 11_200 and calls * OUT == 9000
assert round(full_step * 1e3) == 20
```

运行结果：

```text
每 token KV 147,456 B；单卡 KV 预算 51.6 GB；会话平均 1.88 GB，单卡 27 个
在途会话 240（在跑 90，等工具 150）；KV 需求 451 / 826 GB，约 8.7 张卡
等工具会话换到 CPU 要 282 GB 主机内存
Prefill 不复用（只算线性层）：12.7 张卡
Prefill 完美复用（只算线性层）：1.9 张卡
Prefill 不复用（含注意力）：15.9 张卡
Prefill 完美复用（含注意力）：2.6 张卡
完美复用的命中率 84.7%；命中率 50% 时 6.3 张卡
Decode：每卡 5.6 个，一步 8.1 ms，16 卡 11,177 token/s（需求 9,000）
单卡塞满 27 个会话时一步 20.0 ms
```

成本和延迟。单价都是示例值，不是任何厂商的报价。

```python
"""成本与延迟。单价是示例值，不是任何厂商的报价；其他参数同上一段。"""
import numpy as np
P, L, NH, HD, KV = 8.2e9, 36, 32, 128, 147_456
W, BW, RATE_F = 16.4e9, 3.35e12, 990e12 * 0.5      # 权重字节、带宽、Prefill 有效算力
NGPU, GPU_H = 16, 2.0                               # 每卡每小时 2 美元（示例价）
RATE, TURNS, SYS, DELTA, OUT, T_TOOL = 3.0, 10, 6000, 1500, 300, 5.0
AVG_OVER_PEAK = 0.4                                 # 全天平均流量 / 高峰（假设）
OFF_TASKS = 20_000                                  # 离线评测每天的任务数（假设）
API_IN, API_HIT, API_OUT = 0.20, 0.02, 0.80         # 托管 API 每百万 token：新输入、命中、输出（示例价）
ctx = [SYS + DELTA * (k - 1) for k in range(1, TURNS + 1)]
def flops(a, b):
    n = b - a
    return 2 * P * n + 4 * L * NH * HD * (a + 1 + b) * n / 2
# ---- 成本：每任务的 token 与金额 ----
tok_prompt, tok_new, tok_out = sum(ctx), SYS + (TURNS - 1) * DELTA, TURNS * OUT
tok_hit = tok_prompt - tok_new
api_reuse = (tok_new * API_IN + tok_hit * API_HIT + tok_out * API_OUT) / 1e6
api_none = (tok_prompt * API_IN + tok_out * API_OUT) / 1e6
day_cost = NGPU * 24 * GPU_H
on_tasks = RATE * 86_400 * AVG_OVER_PEAK
self_per_task = day_cost / on_tasks
print(f"每任务 prompt {tok_prompt:,}（新 {tok_new:,}，命中 {tok_hit:,}），输出 {tok_out:,}")
print(f"托管 API：复用 ${api_reuse:.4f}/任务，不复用 ${api_none:.4f}/任务")
print(f"自建：每天 ${day_cost:.0f}，在线 {on_tasks:,.0f} 任务，摊到每任务 ${self_per_task:.4f}")
assert (tok_prompt, tok_new, tok_hit, tok_out) == (127_500, 19_500, 108_000, 3_000)
assert round(api_reuse, 4) == 0.0085 and round(api_none, 4) == 0.0279
assert day_cost == 768 and on_tasks == 103_680 and round(self_per_task, 4) == 0.0074
# 离线评测放进低谷：塞满 27 个会话时单卡 Decode 吞吐，加上复用后的 Prefill
per_card = 27
dec_card_tps = per_card / ((W + per_card * 12_750 * KV) / BW)
off_dec_h = OFF_TASKS * tok_out / dec_card_tps / 3600
off_pre_h = OFF_TASKS * (flops(0, SYS) + sum(flops(ctx[k - 1], ctx[k]) for k in range(1, TURNS))) / RATE_F / 3600
idle_h = NGPU * 24 * (1 - AVG_OVER_PEAK)            # 粗算：全天空闲的卡·小时
print(f"离线 {OFF_TASKS:,} 任务：Decode {off_dec_h:.1f} + Prefill {off_pre_h:.1f} 卡·小时，"
      f"空闲 {idle_h:.0f} 卡·小时")
assert round(dec_card_tps) == 1347 and round(off_dec_h, 1) == 12.4 and round(off_pre_h, 1) == 4.8
# 上式假设离线任务也按会话顺序跑、轮间复用前缀；乱序灌入、每次调用整段重算时 Prefill 约 29.5 卡·小时
off_pre_none_h = OFF_TASKS * sum(flops(0, c) for c in ctx) / RATE_F / 3600
assert round(off_pre_none_h, 1) == 29.5 and off_dec_h + off_pre_none_h < idle_h
assert round(idle_h) == 230
# ---- 延迟：一次调用和一个任务的分解 ----
t_hit = [flops(0, SYS) / RATE_F] + [flops(ctx[k - 1], ctx[k]) / RATE_F for k in range(1, TURNS)]
t_miss = [flops(0, c) / RATE_F for c in ctx]
tpot = (W + 90 / 16 * 12_750 * KV) / BW                 # 每卡 90/16 ≈ 5.6 个在批，见上一段
print(f"TTFT 计算下界：命中 第 2 轮 {t_hit[1]*1e3:.0f} ms / 第 10 轮 {t_hit[-1]*1e3:.0f} ms；"
      f"首轮 {t_hit[0]*1e3:.0f} ms；不命中第 10 轮 {t_miss[-1]*1e3:.0f} ms")
assert [round(t_hit[i] * 1e3) for i in (0, 1, 9)] == [220, 62, 83]
assert round(t_miss[-1] * 1e3) == 873 and round(tpot * 1e3, 1) == 8.1
rng = np.random.default_rng(0)
n = 200_000
out = rng.lognormal(np.log(OUT) - 0.5 ** 2 / 2, 0.5, (n, TURNS))   # 每轮输出长度，σ=0.5（假设）
tool = rng.exponential(T_TOOL, (n, TURNS - 1))                     # 工具等待，均值 5 秒（假设）
call = np.array(t_hit) + out * tpot                                # 每轮：TTFT + 输出 × TPOT
task = call.sum(1) + tool.sum(1)
pc = [round(float(np.percentile(call[:, 5], q)), 2) for q in (50, 95)]
pt = [round(float(np.percentile(task, q)), 1) for q in (50, 95)]
share = round(float(tool.sum(1).mean() / task.mean()), 2)
print(f"第 6 轮调用 P50 {pc[0]} s / P95 {pc[1]} s；任务端到端 P50 {pt[0]} s / P95 {pt[1]} s；工具占 {share:.0%}")
mean_call = round(float(call.mean(1).mean()), 2)
print(f"每轮调用平均 {mean_call} s（第 2 节按 3 秒估，偏保守）")
assert pc == [2.21, 4.92] and pt == [68.4, 98.1] and share == 0.64 and mean_call < 3
```

运行结果：

```text
每任务 prompt 127,500（新 19,500，命中 108,000），输出 3,000
托管 API：复用 $0.0085/任务，不复用 $0.0279/任务
自建：每天 $768，在线 103,680 任务，摊到每任务 $0.0074
离线 20,000 任务：Decode 12.4 + Prefill 4.8 卡·小时，空闲 230 卡·小时
TTFT 计算下界：命中 第 2 轮 62 ms / 第 10 轮 83 ms；首轮 220 ms；不命中第 10 轮 873 ms
第 6 轮调用 P50 2.21 s / P95 4.92 s；任务端到端 P50 68.4 s / P95 98.1 s；工具占 64%
每轮调用平均 2.5 s（第 2 节按 3 秒估，偏保守）
```

**算完得到的结论**：

| 量 | 数值 | 对设计的含义 |
|---|---|---|
| 单会话平均 KV | 1.88 GB，单卡常驻 27 个 | 会话数而不是请求数决定 KV |
| 在途会话 | 240 个，其中 150 个在等工具 | 等工具的会话引用计数为 0，最先被淘汰 |
| KV 需求 / 总预算 | 451 / 826 GB，约 8.7 张卡 | 能放下，但流量到 1.8 倍就满（第 5.5 节），1.5 倍就开始淘汰（第 5.4 节） |
| Prefill（不复用 → 完美复用） | 12.7 → 1.9 张卡（只算线性层）；15.9 → 2.6 张卡（含注意力） | 复用省掉约 85% 的 Prefill，命中率是容量指标 |
| 命中率 85% → 50% | Prefill 1.9 → 6.3 张卡 | 业务方改一次提示，Prefill 需求变成 3 倍多 |
| Decode | 每卡 5.6 个在批，一步 8.1 ms；16 卡约 1.1 万 token/s，需求 9,000 | TPOT 离 50 ms 很远，Decode 不是瓶颈 |
| TTFT 计算下界 | 命中 62–83 ms，首轮 220 ms，第 10 轮不命中 873 ms | TTFT 达标靠命中；不命中的长会话贴着 1 秒 |
| 任务端到端 | P50 68.4 s，P95 98.1 s，工具占 64% | 推理不是任务时长的大头，优化 TTFT 对端到端帮助有限 |
| 每任务成本 | 自建摊销约 0.0074 美元；托管 API 复用时 0.0085、不复用 0.0279 美元（示例价） | 自建是否划算取决于利用率；不复用时托管 API 贵 3 倍多 |
| 离线评测 | 按会话顺序跑、复用前缀时约 17 卡·小时；每次调用都不命中时约 42 卡·小时；全天空闲约 230 卡·小时 | 离线放进低谷就够，不需要专用卡；复用省下的是低谷卡时，第 5.3 节按不命中的最坏情况算隔离 |

这些都是下界估算。真实引擎的利用率、调度开销和 batch 波动会让实际值更差，上线前要用真实轨迹压测（第 8 节）。

## 4 架构

![Agent Serving 的架构：两个在线租户和离线评测的请求先经模型网关做鉴权、token 配额和离线在批上限，再由路由按会话 ID 粘滞、新会话两选一，分到两台机器共 16 个单卡引擎副本；每台机器的 2 TB 主机内存做 CPU KV 层接住等工具的会话；计量与监控按租户记 token 和命中率，结果回流给网关调配额和扩缩容](assets/agent-serving-arch.svg)


先讲最简单可行方案：**16 个独立副本，网关做会话粘滞和配额，引擎开前缀缓存、Chunked Prefill 和优先级调度**。第 3 节说明它在假设流量下够用，下面每个模块都是为了守住其中一个数。

| 模块 | 职责 | 关键设计 | 失败时怎样 |
|---|---|---|---|
| 模型网关 | 鉴权、配额、准入 | 每租户一个 token 桶，按实际用量退还，见 [harness/05 第 3 节](../../domains/services/gateway-reliability/README.md#3-配额与限流)；离线请求在每个副本的在批数量设上限 | 网关挂了全部请求失败，所以网关要多副本无状态；配额存储不可用时按上次配额放行并报警 |
| 路由 | 同一会话回到同一副本 | 按会话 ID 粘滞；新会话用“两选一”挑较闲的副本（第 5.2 节） | 副本故障时会话迁走，接受一次整段重算 |
| 引擎副本 | 批处理、缓存、抢占 | 单卡一个副本；`--scheduling-policy priority`；`max_num_batched_tokens` 约 1K（第 5.3 节） | 进程崩溃时它上面约 15 个会话的 KV 全丢，约 6.3 卡·秒重算（第 5.4 节） |
| CPU KV 层 | 接住等工具的会话 | vLLM `--kv-offloading-size` 或 SGLang 分层缓存，用法见 [inference/05 第 5.3 节](../../domains/inference/agent-serving/README.md#53-等工具时缓存会不会丢) | 关掉后退化为“被淘汰就重算”，命中率下降但服务不中断 |
| 计量与监控 | 计费、容量规划、报警 | 按租户记未缓存输入、命中、输出 token；命中率按租户画曲线 | 计量丢失不影响服务，但配额会失真，要能从引擎日志补算 |

为什么不用一个 TP=8 的大副本：8B 模型单卡放得下；TP 每层都要通信，小模型上通信占比高；16 个独立副本故障面也更小。

## 5 深挖

### 5.1 前缀复用：命中率靠什么保住

按第 3 节的线性层估算，完整复用能把 Prefill 需求从 12.7 张卡降到 1.9 张。这个差额取决于每轮实际跳过的 token 数。若在提示开头插入变化的时间戳，即便回到原副本也无法沿用后续块。若只在末尾追加工具结果，还要检查原副本在等待的 5 秒里是否保留了这些块。

**方案**：

- **Harness 侧保前缀稳定**：系统提示和工具定义固定顺序；时间戳、请求 ID 放末尾；历史只追加不改写。这条要写进接入规范，规则见 [inference/05 第 5.4 节](../../domains/inference/agent-serving/README.md#54-harness-怎么配合)。
- **路由侧保同副本**：第 5.2 节。
- **引擎侧保不被淘汰**：第 5.4 节。
- **缓存隔离**：按租户给请求加 `cache_salt`。vLLM 设计文档写明，salt 被注入第一个块的哈希，所以只有同一个 salt 的请求能复用缓存块，用来防止靠延迟差推断别人缓存了什么。

**推导**：vLLM 的块哈希是链式的，块 i 的哈希包含块 i−1 的哈希。所以：

- 前缀第 j 个 token 改动，第 ⌊j/16⌋ 块及之后全部失效，失效的位置决定损失，和改了多少个 token 无关。
- salt 只混进第一块，就足以让整条链都不同。

下面用一个最小实现核对这两点，并算加 salt 的代价。

```python
"""前缀缓存按块做链式哈希：块哈希 = H(父块哈希, 本块 token)，salt 只混进第一块。"""
import hashlib
B = 16                                              # 每块 token 数（示例取 16，和 inference/05 第 8 节一致）
def block_hashes(tokens, salt=""):
    out, parent = [], b""
    for i in range(len(tokens) // B):               # 只有写满的块才进缓存
        first = salt.encode() if i == 0 else b""
        parent = hashlib.sha256(parent + first + repr(tokens[i * B:(i + 1) * B]).encode()).digest()
        out.append(parent)
    return out
def hit_tokens(cache, tokens, salt=""):
    """沿链从头匹配，遇到第一个不在缓存里的块就停。"""
    n = 0
    for h in block_hashes(tokens, salt):
        if h not in cache:
            break
        n += B
    return n
shared = list(range(5000))                          # 两个租户恰好共用的 5,000 token 系统提示
a = shared + [10_000 + i for i in range(1000)]
b = shared + [20_000 + i for i in range(1000)]
cache = set(block_hashes(a, "tenant-A"))
same = hit_tokens(cache, a, "tenant-A")
cross_plain = hit_tokens(set(block_hashes(a)), b)
cross_salt = hit_tokens(cache, b, "tenant-B")
a2 = a.copy(); a2[100] = -1                         # 前缀第 100 个 token 被改（例如插了时间戳）
moved = hit_tokens(cache, a2, "tenant-A")
print(f"同租户命中 {same}；不加 salt 跨租户命中 {cross_plain}；加 salt 跨租户命中 {cross_salt}；"
      f"第 100 个 token 改动后命中 {moved}")
assert (same, cross_plain, cross_salt, moved) == (6000, 4992, 0, 96)
# 加 salt 的代价：同租户内仍然复用，B 的第二个首轮调用照样命中自己那份 5,000 token
b2 = shared + [30_000 + i for i in range(1000)]
cache |= set(block_hashes(b, "tenant-B"))
assert hit_tokens(cache, b2, "tenant-B") == 4992
# 所以多出来的只是每个副本上 B 那份前缀：算一次，再多存一份
card_tps, KV, BUDGET = 30_183, 147_456, 51.6e9      # 单卡 Prefill 线性部分 token/秒；每 token KV 字节；单卡 KV 预算
once_s = 5000 / card_tps
dup_gb = 5000 * KV / 1e9
print(f"每副本多算一次 {once_s:.2f} 秒，多存 {dup_gb:.2f} GB（KV 预算的 {dup_gb * 1e9 / BUDGET:.1%}）")
assert round(once_s, 2) == 0.17 and round(dup_gb, 2) == 0.74
```

运行结果：

```text
同租户命中 6000；不加 salt 跨租户命中 4992；加 salt 跨租户命中 0；第 100 个 token 改动后命中 96
每副本多算一次 0.17 秒，多存 0.74 GB（KV 预算的 1.4%）
```

**代价**：两个租户恰好共用 5,000 token 的前缀时，加 salt 后各存各的。同一租户内仍然复用，所以不是每个首轮调用都重算，而是每个副本上每个租户第一次用到时算一次（约 0.17 秒），之后多占一份 0.74 GB 的 KV，约为单卡 KV 预算的 1.4%、不到半个会话。这份副本被淘汰后要重算，所以真正的代价是 KV 空间。本题两个租户的系统提示本来就不同，损失更小。同一租户内部不同用户之间要不要再分 salt，取决于用户之间的数据是否互相可见。

**何时不该用**：单租户、内部可信环境下不用加 salt；几乎都是单轮短请求的负载，复用收益本来就小，不值得为它约束业务方的提示格式。

### 5.2 路由：粘滞会造成多大的热点

把 240 个会话按 ID 分到 16 个副本，平均每个副本只有 15 个会话。即使集群还有空闲显存，只要有一个副本超过 27 条的容量，就可能淘汰仍会用到的 KV。因此要估算最忙副本的负载分布。

**方案**：粘滞只管“已有会话回到原副本”，新会话的落点用“两选一”（power of two choices）：随机抽两个副本，放到在途会话较少的那个。SGLang 的路由器在亲和策略没有偏好副本时也退回这个做法，见 [inference/05 第 5.1 节](../../domains/inference/agent-serving/README.md#51-三种路由策略)。

**推导**：哈希分配时，每个副本是一个 M/G/∞ 队列，在途会话数服从均值 λW/16 = 3 × 80 / 16 = 15 的泊松分布。16 个独立副本里最大值的中位数，落在单副本分布的 0.5^(1/16) ≈ 95.8% 分位：

```text
P(max ≤ k) = F(k)^16
中位数取满足 F(k) ≥ 0.5^(1/16) ≈ 0.958 的最小整数 k
```

泊松(15) 的 95.8% 分位是 22。也就是说，**平均只用了 56% 的容量，最忙的副本经常已经用到 81%**。

```python
import math
import numpy as np
R, STAY, NREP, CAP = 3.0, 80.0, 16, 27        # 任务/秒、停留秒数、副本数、单卡能常驻的会话数
MEAN = R * STAY / NREP                        # 每副本平均在途会话：15
def sim(policy, horizon=20_000, seed=7):
    """会话开始时选副本，之后整段粘滞。停留时间按指数分布（假设）。
    从第 200 秒起每秒采样一次“最忙副本的在途会话数”。"""
    rng = np.random.default_rng(seed)
    starts = np.cumsum(rng.exponential(1 / R, int(R * horizon)))
    ends = starts + rng.exponential(STAY, len(starts))
    events = sorted([(s, 1, i) for i, s in enumerate(starts)] + [(e, -1, i) for i, e in enumerate(ends)])
    load, where, samples, nxt = np.zeros(NREP, int), {}, [], 200.0
    for tt, d, i in events:
        while tt > nxt:
            samples.append(load.max()); nxt += 1.0
        if d == 1:
            if policy == "哈希粘滞":
                r = int(rng.integers(NREP))
            elif policy == "两选一":                     # 随机挑两个副本，放到较闲的那个
                a, b = rng.choice(NREP, 2, replace=False)
                r = int(a if load[a] <= load[b] else b)
            else:                                        # 最少会话
                r = int(load.argmin())
            where[i] = r; load[r] += 1
        else:
            load[where.pop(i)] -= 1
    s = np.array(samples)
    return int(np.median(s)), int(np.percentile(s, 99)), round(float((s > CAP).mean()), 3)
res = {p: sim(p) for p in ("哈希粘滞", "两选一", "最少会话")}
for p, (med, p99, over) in res.items():
    print(f"{p}：最忙副本 中位 {med}、P99 {p99} 个会话；超过 {CAP} 的时间占 {over:.1%}")
# 解析核对：哈希粘滞时每个副本是 M/G/∞，在途数服从均值 15 的泊松分布。
# 16 个独立副本的最大值，中位数落在单副本分布的 0.5^(1/16) ≈ 95.8% 分位。
def pois_cdf(k, m):
    return sum(math.exp(-m) * m ** j / math.factorial(j) for j in range(k + 1))
q = 0.5 ** (1 / NREP)
k_med = next(k for k in range(100) if pois_cdf(k, MEAN) >= q)
p_over = 1 - pois_cdf(CAP, MEAN) ** NREP              # 某一时刻至少一个副本超过 27
print(f"解析：最大值中位数 ≈ {k_med}（{q:.1%} 分位），任一副本超过 {CAP} 的概率 {p_over:.1%}")
assert MEAN == 15 and round(q, 3) == 0.958 and k_med == 22
assert pois_cdf(28, MEAN) ** NREP < 0.99 <= pois_cdf(29, MEAN) ** NREP
assert res["哈希粘滞"][0] == k_med                       # 模拟和解析一致
assert abs(res["哈希粘滞"][2] - p_over) < 0.01
assert res["两选一"][1] < CAP and res["最少会话"][1] < CAP
```

运行结果：

```text
哈希粘滞：最忙副本 中位 22、P99 30 个会话；超过 27 的时间占 3.4%
两选一：最忙副本 中位 17、P99 19 个会话；超过 27 的时间占 0.0%
最少会话：最忙副本 中位 16、P99 18 个会话；超过 27 的时间占 0.0%
解析：最大值中位数 ≈ 22（95.8% 分位），任一副本超过 27 的概率 2.7%
```

这里的泊松模型计算的是不设容量上限时的需求分布。超过 27 表示出现容量压力，不能直接解读为请求被拒绝的概率。按理论分布，最大值的 P99 是 29。上表记录的是一次有限时长模拟的分位数，连续采样点相互关联，实际独立样本量较小。停留时间取指数分布本身不会破坏 M/G/∞ 的稳态泊松结论。

**代价**：两选一要知道各副本的实时在途会话数，网关要维护一张负载表；网关多副本时各自的表不一致，会让两个网关同时把会话塞给同一个“看起来最闲”的副本，所以用两选一而不是全局最少负载。

**何时不该用**：副本数很少（2 到 3 个）时，两选一和全局最少负载差不多，直接选最少负载；不同会话共享很长的系统提示、粘滞之外还想命中别的会话的前缀时，要上前缀感知路由。

### 5.3 租户隔离：优先级为什么不够

**问题**：离线评测如果不按会话顺序跑，而是一次塞进大量长 prompt，就不命中前缀（每条 12,750 token 全算，第 3 节容量账里的最坏情况），会占满批位和 KV，在线的 TTFT 和 TPOT 一起变差。

**方案**：四层，缺一层就漏：

1. **网关准入**：每租户一个 token 桶，超配额直接 429，不进引擎队列。
2. **引擎优先级**：vLLM `--scheduling-policy priority`，文档写明值越小越先处理，同值按到达时间。在线给小值，离线给大值。
3. **离线在批上限**：每个副本上同时在批的离线请求不超过一个固定数（本题取 4）。这一条在网关做：按副本记录在途的离线请求数。
4. **限制单步 token 预算**：`max_num_batched_tokens`（vLLM 文档：一次迭代最多处理的 token 数）设小，长 Prefill 被切块，原理见 [inference/02 第 6.2 节](../../domains/inference/batching-pd/README.md#62-token-预算怎样同时影响-ttft-和-tpot)。

每步总预算包括正在解码的序列和新处理的 Prefill token。若有 d 条序列各需解码一个 token，本步可用于 Prefill 的预算最多为 `budget − d`。在下文的串行耗时模型中，设纯解码耗时为 t，Prefill 吞吐为 R，要求单步不超过 50 ms，就有

```text
Prefill token 数 ≤ floor((0.050 − t) × R)   （t 用秒，且 t ≤ 0.050）
```

按平均在批量估计，t 约为 8.052 ms，R 约为 30,183 token/s，得到约 1,266 个 Prefill token。若先把 t 舍入到 8.1 ms，结果约为 1,264 个。以上均为基于平均负载的估算。要给每步保证上限，还需要约束解码并发、最长上下文和其他开销。若 t 已超过 50 ms，再减小 Prefill 预算也无济于事。

**逐步约束与服务验收。** 假设线上要求 TTFT 和 TPOT 的第 95 百分位分别不超过 1 秒和 50 毫秒。即使两个指标各有 95% 请求达标，同一条请求同时满足两者的比例仍可能只有 90%。若还要求每个用户在输出过程中都没有超过 50 毫秒的停顿，就需要额外记录逐 token 间隔。上述单步预算是用于压测的候选配置，不能从两个边际百分位反推唯一预算。

在相同到达序列下依次增加离线并发，每个在线租户单独记录联合达标率、排队时间和最长停顿，并记录离线任务能否在截止时间前完成。若在线指标越界，先停止新增离线任务。若已在批的长请求仍阻塞在线请求，再降低下一轮的在批上限或预留独立容量。

下面是一个单卡的逐步模拟：在线调用按第 3 节的形状到达（每卡每秒 1.875 次），离线请求每秒灌入 1 个。

```python
import numpy as np
W, KV, BW = 16.4e9, 147_456, 3.35e12
LIN = 990e12 * 0.5 / (2 * 8.2e9)               # Prefill 线性部分：约 3 万 token/秒/卡
SYS, DELTA, OUT, OFF_CTX = 6000, 1500, 300, 12_750
def sim(budget, prio=True, off_rate=0.0, off_cap=10**9, max_seqs=32,
        on_rate=30 / 16, horizon=400, seed=1):
    """单卡连续批处理，一步一个循环（Chunked Prefill）。
    每步先给在 Decode 的请求各 1 token，剩下的 token 预算按队列顺序切给 Prefill。
    步耗时 = 读权重和 KV 的时间 + Prefill token 的线性计算时间（两项相加，偏保守）。
    在线调用：1/10 是首轮（Prefill 6,000），其余命中前缀只算 1,500；离线调用不命中，Prefill 12,750。
    max_seqs：同时在批里的请求上限；off_cap：离线请求同时在批里的上限（网关准入）。
    返回在线 TTFT P95（秒）、在线 TPOT P95（毫秒）、有在线请求的步的耗时 P99（毫秒）、离线完成数。
    简化：不做抢占，已在批里的离线请求会一直占着批位直到输出完。"""
    rng = np.random.default_rng(seed)
    arr = []
    for rate, tag in ((on_rate, 0), (off_rate, 1)):
        t = 0.0
        while rate and t < horizon:
            t += rng.exponential(1 / rate)
            if tag == 0:
                k = rng.integers(1, 11)
                pre, ctx = (SYS, SYS) if k == 1 else (DELTA, SYS + DELTA * (k - 1))
            else:
                pre = ctx = OFF_CTX
            arr.append((t, tag, pre, ctx))
    arr.sort()
    now, i, wait, run = 0.0, 0, [], []
    ttft, itl, steps, off_done = [], [], [], 0
    while now < horizon:
        while i < len(arr) and arr[i][0] <= now:
            t0, tag, pre, ctx = arr[i]
            wait.append({"t0": t0, "tag": tag, "left": pre, "ctx": ctx, "out": 0})
            i += 1
        if prio:
            wait.sort(key=lambda r: (r["tag"], r["t0"]))
        for r in list(wait):                     # 进批：受 max_seqs 和离线上限约束
            n_off = sum(x["tag"] for x in run)
            if len(run) >= max_seqs:
                break
            if r["tag"] == 1 and n_off >= off_cap:
                continue
            wait.remove(r); run.append(r)
        if not run:
            now = arr[i][0] if i < len(arr) else horizon
            continue
        dec = [r for r in run if r["left"] == 0]
        room, pre_tok, fin = budget - len(dec), 0, []
        order = sorted(run, key=lambda r: (r["tag"], r["t0"])) if prio else run
        for r in order:
            if r["left"] and room > 0:
                c = min(room, r["left"])
                r["left"] -= c; room -= c; pre_tok += c
                if r["left"] == 0:
                    fin.append(r)
        kv_tok = sum(r["ctx"] + r["out"] for r in dec)
        dt = (W + kv_tok * KV) / BW + pre_tok / LIN
        now += dt
        if any(r["tag"] == 0 for r in dec):
            steps.append(dt)
        for r in fin:
            r["t1"] = now
            if r["tag"] == 0:
                ttft.append(now - r["t0"])
        for r in dec:
            r["out"] += 1
            if r["out"] == OUT - 1:
                run.remove(r)
                if r["tag"] == 0:
                    itl.append((now - r["t1"]) / (OUT - 1))
                off_done += r["tag"]
    return (round(float(np.percentile(ttft, 95)), 2),
            round(float(np.percentile(itl, 95)) * 1e3, 1),
            round(float(np.percentile(steps, 99)) * 1e3, 1), off_done)
solo = {b: sim(b) for b in (512, 2048, 8192)}
for b, (t, tp, st, _) in solo.items():
    print(f"只有在线，预算 {b:>5}：TTFT P95 {t} s，TPOT P95 {tp} ms，在线步耗时 P99 {st} ms")
mix = {name: sim(2048, off_rate=1.0, **kw) for name, kw in
       (("先来先服务", dict(prio=False)), ("只设优先级", {}), ("优先级 + 离线在批 ≤ 4", dict(off_cap=4)))}
for name, (t, tp, st, n) in mix.items():
    print(f"离线每秒 1 个灌入，{name}：TTFT P95 {t} s，TPOT P95 {tp} ms，离线完成 {n}")
assert all(v[0] < 1 and v[1] < 50 for v in solo.values())          # 在线单独跑：两个 SLO 都满足
assert solo[512][2] < solo[2048][2] / 2                              # 预算小，步耗时尾部小一半以上
assert solo[512][0] > solo[8192][0]                                  # 代价：TTFT 变长
assert mix["先来先服务"][0] > 60 and mix["只设优先级"][0] > 1         # 优先级不够：批位被离线占住
assert mix["优先级 + 离线在批 ≤ 4"][0] < 1 and mix["优先级 + 离线在批 ≤ 4"][1] < 50
# 推导：一步最多多出 budget / LIN 的 Prefill 时间。要让单步也守住 50 ms，预算有上限
dec_step = (W + 90 / 16 * 12_750 * KV) / BW          # 每卡 5.6 个在批时纯 Decode 一步（第 3 节）
b_max = (0.050 - dec_step) * LIN
print(f"预算 512 / 2048 一步最多多 {512/LIN*1e3:.0f} / {2048/LIN*1e3:.0f} ms；平均解码负载下 Prefill 上限 {int(b_max)}")
assert round(512 / LIN * 1e3) == 17 and round(2048 / LIN * 1e3) == 68 and round(b_max, -1) == 1270
```

运行结果：

```text
只有在线，预算   512：TTFT P95 0.31 s，TPOT P95 14.2 ms，在线步耗时 P99 26.7 ms
只有在线，预算  2048：TTFT P95 0.23 s，TPOT P95 14.2 ms，在线步耗时 P99 58.2 ms
只有在线，预算  8192：TTFT P95 0.21 s，TPOT P95 14.2 ms，在线步耗时 P99 57.3 ms
离线每秒 1 个灌入，先来先服务：TTFT P95 66.3 s，TPOT P95 47.1 ms，离线完成 330
离线每秒 1 个灌入，只设优先级：TTFT P95 2.5 s，TPOT P95 45.3 ms，离线完成 286
离线每秒 1 个灌入，优先级 + 离线在批 ≤ 4：TTFT P95 0.27 s，TPOT P95 30.5 ms，离线完成 226
预算 512 / 2048 一步最多多 17 / 68 ms；平均解码负载下 Prefill 上限 1266
```

三点结论：

- **只设优先级不够**。优先级只决定排队顺序，已经进批的离线请求要把 300 个 token 输出完才离开。离线流量持续灌入时，批位和 Prefill 预算都被离线占着，在线 TTFT P95 仍然到 2.5 秒。真实引擎在显存不足时会抢占，但批位没满、显存够时不会主动赶走低优先级请求。
- **本次模拟中限制离线在批数即可达标**。每卡最多 4 个离线请求，在线 TTFT P95 回到 0.27 秒，离线完成数比只设优先级少约 20%（226 对 286）。
- **预算 512 时在线步耗时 P99 是 2,048 时的一半以下**，代价是 TTFT P95 从 0.21 秒（预算 8,192）涨到 0.31 秒（预算 512）。两个都在 SLO 内，取 1K 左右是折中。

**代价**：离线在批上限让离线吞吐变低；静态上限在夜间在线流量很低时浪费容量，所以上限要随在线负载调，例如按在线 KV 占用动态放宽。抢占离线请求会丢掉它的 KV，重跑浪费算力；离线可能饿死，要设最长等待时间或保底份额。

**何时不该用**：离线量很大、要求当天出结果且在线流量有明显低谷时，最简单的做法是把离线集中到低谷跑，或固定拆出两三张卡专跑离线，不在同一副本上混部。拆卡的代价是两组卡的空闲不能互相借。

### 5.4 等工具的会话：KV 什么时候开始被淘汰

**问题**：第 3 节算的是平均值，平均每卡 15 个会话，上限 27 个。会话数有波动，流量涨了以后波动先顶到上限。被淘汰的会话下一轮要整段重算，TTFT 从几十毫秒跳到半秒以上。

**方案**：显存不够时，把空闲会话换到 CPU 内存，而不是丢掉。换入和重算的代价对比、引擎参数见 [inference/05 第 5.3 节](../../domains/inference/agent-serving/README.md#53-等工具时缓存会不会丢)，这里只算本题的数。CPU 层按显存池的 3 倍配（约 155 GB 每卡，假设），一台机器 8 卡约 1.2 TB。

**推导**：单卡在途会话近似服从泊松分布，均值 m = 每卡到达率 × 80 秒。基线 m = 15，P(超过 27) 很小；1.5 倍时 m = 22.5，波动已经经常顶到 27；2 倍时 m = 30，平均值就超过上限。下面用事件模拟核对：会话按 LRU 淘汰，工具等待取指数分布（均值 5 秒）。

```python
import heapq
import numpy as np
KV = 147_456                                   # Qwen3-8B 每 token KV 字节
GPU_TOK = int(51.6e9 // KV)                    # 单卡 KV 池能放的 token 数
SYS, DELTA, TURNS, OUT = 6000, 1500, 10, 300
T_MODEL, T_TOOL = 3.0, 5.0                     # 每轮模型 3 秒；工具等待指数分布，均值 5 秒（假设）
def sim(rate, cpu_tok=0, horizon=20_000, seed=0):
    """单卡副本。会话按泊松到达（rate 个/秒），每个会话 10 轮。
    显存放不下时按 LRU 淘汰空闲会话；有 CPU 层时被淘汰的块先换出，CPU 也满才丢。
    返回第 2 轮起每次调用的 (显存命中, CPU 换入, 重算) 比例。"""
    rng = np.random.default_rng(seed)
    ev, t, sid = [], 0.0, 0
    while t < horizon:
        t += rng.exponential(1 / rate)
        heapq.heappush(ev, (t, "start", sid, 1))
        sid += 1
    gpu, cpu, busy = {}, {}, set()             # 会话 -> (token 数, 上次使用时刻)
    cnt = {"hit": 0, "swap": 0, "miss": 0}
    while ev:
        now, kind, s, k = heapq.heappop(ev)
        if kind == "end":                      # 这一轮模型算完，进入等工具
            busy.discard(s)
            if s in gpu:
                gpu[s] = (gpu[s][0], now)
            if k == TURNS:
                gpu.pop(s, None); cpu.pop(s, None)
            else:
                heapq.heappush(ev, (now + rng.exponential(T_TOOL), "start", s, k + 1))
            continue
        need = SYS + DELTA * (k - 1) + OUT
        if k > 1:
            key = "hit" if s in gpu else ("swap" if s in cpu else "miss")
            cnt[key] += 1
        gpu.pop(s, None); cpu.pop(s, None)
        while sum(v[0] for v in gpu.values()) + need > GPU_TOK:
            idle = [(v[1], x) for x, v in gpu.items() if x not in busy]
            if not idle:
                break                          # 全在跑：真实引擎会抢占，这里先超额放
            _, x = min(idle)
            v = gpu.pop(x)
            if sum(c[0] for c in cpu.values()) + v[0] <= cpu_tok:
                cpu[x] = v
        gpu[s] = (need, now)
        busy.add(s)
        heapq.heappush(ev, (now + T_MODEL, "end", s, k))
    n = sum(cnt.values())
    return tuple(round(cnt[x] / n, 3) for x in ("hit", "swap", "miss"))
res = {}
for mult in (1.0, 1.5, 2.0):
    r = 3 / 16 * mult
    res[mult] = (sim(r), sim(r, cpu_tok=3 * GPU_TOK))
    (h, _, m), (h2, sw, m2) = res[mult]
    print(f"{mult}× 基线（每卡 {r:.3f} 任务/秒）：只有显存 命中 {h:.1%} 重算 {m:.1%}；"
          f"加 3 倍 CPU 层 命中 {h2:.1%} 换入 {sw:.1%} 重算 {m2:.1%}")
assert res[1.0][0][2] < 0.005                              # 基线：平均 15 个会话，偶尔顶到 27
assert 0.02 < res[1.5][0][2] < 0.05                        # 1.5×：平均 22.5 个，波动已经顶到 27
assert 0.15 < res[2.0][0][2] < 0.25
assert res[2.0][1][2] == 0.0 and res[2.0][1][1] == res[2.0][0][2]   # CPU 层把重算全部变成换入
# 换入和重算的代价：第 6 轮的前缀 13,500 token
T6 = SYS + 5 * DELTA
swap_ms = T6 * KV / 64e9 * 1e3                           # PCIe Gen5 单向按 64 GB/s（同 inference/05 第 5.3 节的假设）
recompute_ms = (2 * 8.2e9 * T6 + 4 * 36 * 32 * 128 * T6 * (T6 + 1) / 2) / (990e12 * 0.5) * 1e3
print(f"第 6 轮前缀 {T6:,} token：换入 {swap_ms:.0f} ms，重算 {recompute_ms:.0f} ms")
assert round(swap_ms) == 31 and round(recompute_ms) == 556
```

运行结果：

```text
1.0× 基线（每卡 0.188 任务/秒）：只有显存 命中 99.9% 重算 0.1%；加 3 倍 CPU 层 命中 99.9% 换入 0.1% 重算 0.0%
1.5× 基线（每卡 0.281 任务/秒）：只有显存 命中 97.3% 重算 2.7%；加 3 倍 CPU 层 命中 97.3% 换入 2.7% 重算 0.0%
2.0× 基线（每卡 0.375 任务/秒）：只有显存 命中 80.5% 重算 19.5%；加 3 倍 CPU 层 命中 80.5% 换入 19.5% 重算 0.0%
第 6 轮前缀 13,500 token：换入 31 ms，重算 556 ms
```

- 基线下几乎不淘汰。1.5 倍时约 3% 的调用要重算，2 倍时约 20%。这比“平均值没超就没事”的直觉早得多。
- 加 CPU 层后，被淘汰的会话全部变成换入。一次换入约 31 ms，一次重算约 556 ms，TTFT 尾部保住了。
- 这里的“重算”只算了 Prefill 时间，没算重算本身占掉的 Prefill 算力。2 倍流量下 20% 的调用整段重算，Prefill 需求又涨一截，两个效应叠加。

**代价**：CPU 层占主机内存，换入换出和别的拷贝争 PCIe；引擎要支持，且换出的块要和前缀缓存的哈希对得上。工具等待长到分钟级时，换出的会话在 CPU 层也会被挤掉。

**何时不该用**：上下文短（几千 token）时重算只要几十毫秒，直接接受淘汰；工具等待在几百毫秒以内时，会话几乎一直占着显存，CPU 层用不上。

### 5.5 流量涨了先撞哪面墙，什么时候上 PD 分离

**问题**：业务方说下个季度流量翻倍。要加卡，还是先做别的？很多人会直接说“上 PD 分离”，但第 3 节显示 Prefill 只占两三张卡。

**方案**：先找最先到顶的那一项，再决定加什么。

**推导**：

```text
KV 常驻上限：16 × 27 = 432 个会话；基线 240 个 → 1.8 倍到顶
FP8 KV（每元素 1 字节）：每卡 54 个，864 个会话 → 3.6 倍到顶
Prefill 占卡时间：基线 16%（含注意力 2.6 张卡 / 16），随流量线性涨
```

在上述平均负载下，BF16 KV 会先耗尽。可以先评估 CPU 卸载和 FP8 KV。即使把 KV 容量提高一倍，流量达到基线的 3.6 倍时，Prefill 也要占约 59% 的卡时间。剩余时间能否满足 Decode 的延迟目标，需要对混合负载做压测。

工具变慢也会增加常驻会话数。按 Little 定律，在途会话数约为任务到达率乘以轮数，再乘以每轮的模型时间与工具等待之和。模型仍用 3 秒，工具等待从 5 秒增加到 11.4 秒时，驻留需求就达到基线的 1.8 倍。

PD 分离要传 KV。传多少取决于 Decode 侧是否保留会话：

```python
"""流量涨了先撞哪面墙，以及 PD 分离要传多少 KV。参数同第 3 节。"""
P, L, NH, HD = 8.2e9, 36, 32, 128
KV_BF16, GBPS = 147_456, 1e9 / 8                    # 每 token KV 字节；1 Gb/s 折成 B/s
BUDGET, NGPU, RATE_F = 51.6e9, 16, 990e12 * 0.5
SYS, DELTA, TURNS, AVG_CTX = 6000, 1500, 10, 12_750
INFLIGHT, CALLS = 240, 30                           # 基线：在途会话、模型调用/秒
ctx = [SYS + DELTA * (k - 1) for k in range(1, TURNS + 1)]
def flops(a, b):
    n = b - a
    return 2 * P * n + 4 * L * NH * HD * (a + 1 + b) * n / 2
f_reuse = (flops(0, SYS) + sum(flops(ctx[k - 1], ctx[k]) for k in range(1, TURNS))) / TURNS
# ---- 1) 流量乘以 m：KV 常驻和 Prefill 占卡时间各在多少倍时到顶 ----
def per_card_sessions(kv_bytes):
    return int(BUDGET // (AVG_CTX * kv_bytes))
m_kv_bf16 = per_card_sessions(KV_BF16) * NGPU / INFLIGHT          # 全部常驻的上限倍数
m_kv_fp8 = per_card_sessions(KV_BF16 // 2) * NGPU / INFLIGHT      # FP8 KV：每元素 1 字节
pre_share = CALLS * f_reuse / RATE_F / NGPU                       # 基线时每卡有多少时间在做 Prefill
print(f"KV 全部常驻：BF16 到 {m_kv_bf16:.2f}× 到顶，FP8 KV 到 {m_kv_fp8:.2f}×")
print(f"Prefill 占卡时间：基线 {pre_share:.0%}，{m_kv_bf16:.1f}× 时 {pre_share*m_kv_bf16:.0%}，"
      f"{m_kv_fp8:.1f}× 时 {pre_share*m_kv_fp8:.0%}")
assert per_card_sessions(KV_BF16) == 27 and per_card_sessions(KV_BF16 // 2) == 54
assert round(m_kv_bf16, 2) == 1.80 and round(m_kv_fp8, 2) == 3.60
assert round(pre_share, 2) == 0.16 and round(pre_share * m_kv_fp8, 2) == 0.59
# ---- 2) PD 分离：每次调用要从 Prefill 实例搬到 Decode 实例的 KV ----
full = AVG_CTX * KV_BF16                            # Decode 侧不留会话，每次搬整段
delta = DELTA * KV_BF16                             # Decode 侧留着会话，只搬本轮新增
for name, b in (("整段", full), ("只搬新增", delta)):
    print(f"{name} {b/1e9:.2f} GB：100 Gb/s {b/(100*GBPS)*1e3:.0f} ms，400 Gb/s {b/(400*GBPS)*1e3:.0f} ms")
assert round(full / 1e9, 2) == 1.88 and round(full / (100 * GBPS), 2) == 0.15
assert round(delta / 1e9, 2) == 0.22 and round(delta / (100 * GBPS) * 1e3) == 18
# 链路要多快才能让逐层传输藏在 Prefill 后面（inference/02 第 7.3 节的门槛）
need = KV_BF16 * 990e12 / (2 * P) / GBPS
print(f"满算力 Prefill 的 KV 产出速率 {need:.0f} Gb/s")
assert round(need) == 71
# 整个集群每秒要搬的 KV：30 次调用 × 整段 / 只搬新增
print(f"集群 KV 流量：整段 {CALLS*full/GBPS:.0f} Gb/s，只搬新增 {CALLS*delta/GBPS:.0f} Gb/s")
assert round(CALLS * full / GBPS) == 451 and round(CALLS * delta / GBPS) == 53
# ---- 3) 停留时间变长：Little 定律下在途会话什么时候超过 16 × 27 = 432 ----
CAP_ALL = 16 * per_card_sessions(KV_BF16)
t_tool_wall = CAP_ALL / (3.0 * TURNS) - 3.0          # 模型 3 秒不变时，工具等待到多少秒撞墙
print(f"集群常驻上限 {CAP_ALL} 个会话；工具等待从 5 s 涨到 {t_tool_wall:.1f} s 就装不下")
assert CAP_ALL == 432 and round(t_tool_wall, 1) == 11.4
# ---- 4) 一个副本宕机：它上面的会话迁到别处，要整段重算 ----
lost = INFLIGHT / NGPU                              # 平均 15 个会话
recompute_card_s = lost * AVG_CTX / (RATE_F / (2 * P))
print(f"宕机一个副本：{lost:.0f} 个会话共 {lost*AVG_CTX:,.0f} token 要重算，约 {recompute_card_s:.1f} 卡·秒")
assert lost == 15 and round(recompute_card_s, 1) == 6.3
```

运行结果：

```text
KV 全部常驻：BF16 到 1.80× 到顶，FP8 KV 到 3.60×
Prefill 占卡时间：基线 16%，1.8× 时 29%，3.6× 时 59%
整段 1.88 GB：100 Gb/s 150 ms，400 Gb/s 38 ms
只搬新增 0.22 GB：100 Gb/s 18 ms，400 Gb/s 4 ms
满算力 Prefill 的 KV 产出速率 71 Gb/s
集群 KV 流量：整段 451 Gb/s，只搬新增 53 Gb/s
集群常驻上限 432 个会话；工具等待从 5 s 涨到 11.4 s 就装不下
宕机一个副本：15 个会话共 191,250 token 要重算，约 6.3 卡·秒
```

- 每次调用都搬整段时，单次 1.88 GB、100 Gb/s 上要 150 ms，集群每秒要搬 451 Gb/s。多轮 Agent 下这笔账很难看。
- Decode 侧保留会话、只搬本轮新增 1,500 token 时，单次 18 ms，集群 53 Gb/s。但这要求 Prefill 实例能读到 Decode 侧的历史 KV 来做下一轮的前缀复用，也就是一个跨实例的 KV 池，Mooncake 一类系统做的就是这件事，见 [inference/02 第 7.2 节](../../domains/inference/batching-pd/README.md#72-三个代表系统)。
- 链路门槛 71 Gb/s（逐层传输藏在 Prefill 后面所需的带宽）的推导见 [inference/02 第 7.3 节](../../domains/inference/batching-pd/README.md#73-kv-传输量与带宽估算)。同一台机器内走 NVLink 远高于这个门槛；跨机的单条 100 Gb/s 链路刚过门槛，只有约 40% 余量，一台机器上几张卡同时做 Prefill 共用网卡时就不够，要么每卡配一条链路，要么上 400 Gb/s。

**代价**：两类实例、两套调度，两边配卡比例要随流量调；Prefill 和 Decode 之间的 KV 传输加到 TTFT 上；多轮会话的前缀复用要跨实例。

基线中 Prefill 只占约 16% 的卡时间。先在混部环境下调整分块预算，记录长提示到达时 TPOT 的尾延迟和新请求的 TTFT。若降低每轮预算后，前者达标而后者持续超时，再用相同卡数和同一段请求轨迹测试分离部署。比较时把 KV 传输和排队都计入延迟，统计两项约束同时达标的请求速率，见 [inference/02 第 2.2 节](../../domains/inference/batching-pd/README.md#22-goodput)。

## 6 失败模式

| 失败 | 触发信号 | 影响面 | 检测方式 | 止损动作 |
|---|---|---|---|---|
| 依赖超时（工具慢） | 某租户工具等待 P95 从秒级涨到分钟级 | 在途会话按 Little 定律涨；工具等到 11.4 秒全集群 KV 就装不下，所有租户命中率一起掉 | 按租户统计每轮之间的间隔；KV 占用和淘汰率 | 给工具设超时上限；超过阈值的会话主动换出到 CPU 或放弃缓存；该租户降配额 |
| 级联（副本故障） | 副本心跳丢失、Xid 错误 | 约 15 个会话迁到别处整段重算，约 6.3 卡·秒；接手的副本 TTFT 抖动，若它也接近上限会继续被挤爆 | 副本存活、迁移后 TTFT 和淘汰率 | 迁移走两选一而不是全部塞给一个副本；迁移期间临时收紧离线在批上限；连续故障就整机摘除 |
| 脏数据（前缀被改） | 某租户命中率突然从 85% 掉到 50% 以下 | Prefill 需求变成 3 倍多，所有租户的 TTFT 受影响 | 按租户的命中率曲线；对比请求前缀的哈希分布 | 先查业务是否改了系统提示或在前缀插了时间戳；回滚接入变更；该租户临时降配额 |
| 配额耗尽 | 某租户 429 比例上升 | 该租户任务中途失败，多轮任务前几轮的算力白花 | 按租户的 token 桶余量和 429 次数 | 按任务而不是按请求预留配额，任务开始时预扣整段；离线租户可借用空闲配额，在线回来时归还 |
| 离线挤占 | 在线 TTFT P95 上升，同时离线在批数上升 | 在线 SLO 违约 | 每副本的离线在批数、在线 TTFT | 收紧离线在批上限（第 5.3 节）；离线暂停入队 |
| 状态不一致（路由表和缓存） | 粘滞的副本已重启，网关仍把会话发过去；或网关多副本的负载表不一致 | 命中率下降，热点副本过载 | 每次路由记录副本的启动代次；命中率按副本分 | 副本重启后代次加一，网关看到代次变化就当作新会话重新分配 |
| 跨租户缓存泄露 | 审计发现请求未带 salt；或租户能通过延迟差推断其他租户的提示 | 数据隔离被破坏 | 网关强制校验每个请求带租户 salt；定期做延迟探测 | 网关拒绝未带 salt 的请求；salt 由网关按租户注入，不信任客户端 |

前三条是本题特有的。**命中率下降是静默的**：服务不报错，只是卡突然不够用，所以命中率要按租户报警，而不只是看 TTFT。

## 7 演进路线

| 版本 | 触发条件 | 组成 | 新增成本 | 回滚方式 |
|---|---|---|---|---|
| **V0 独立副本** | 起点 | 16 个 TP=1 副本；网关做配额和会话粘滞；引擎开前缀缓存、Chunked Prefill、优先级调度；离线在批上限；`cache_salt` | 接入规范（前缀稳定）、按租户计量 | — |
| **V1 CPU KV 层 + FP8 KV** | 单卡淘汰率 > 2%（第 5.4 节：约 1.5 倍基线流量）；或 KV 占用 P95 > 85% | 引擎开 KV 卸载到 CPU；FP8 KV 先在一部分副本灰度 | 主机内存；FP8 KV 要在各租户任务上回归，见 [inference/04 第 8 节](../../domains/inference/quantization/README.md#8-量化对-agent-能力的影响) | 关掉卸载参数，退回“被淘汰就重算”；FP8 KV 按副本切回 BF16 |
| **V2 前缀感知路由 / 分离部署** | Prefill 占卡时间 > 50%（约 3.1 倍基线流量）；或命中率持续 < 70%、调小 token 预算后 TPOT 尾部仍超标 | 前缀感知路由；同节点 PD 分离，Decode 侧保留会话、跨实例 KV 池 | 两类实例、两套调度；KV 传输；路由要分词和维护前缀索引 | 路由开关切回会话粘滞；分离实例切回混部，两种部署用同一套引擎版本 |

每一步都要说清“为什么不是更早”：

- V0 到 V1 的门槛是**量出来的淘汰率**。基线下淘汰率约 0.1%，CPU 层是空的。
- V1 到 V2 的门槛是 **Prefill 占比**。基线 16%，分离省不下多少卡，反而多了 KV 传输。

## 8 评测与上线

**离线压测**：

- **按租户分层**：编码、客服、离线评测三层分别回放，每层从脱敏后的真实轨迹里抽样，保留轮数、每轮 token、工具等待的分布，不用均匀随机的合成请求。
- **加一层坏情况**：离线突增、一个副本宕机后会话迁移、工具等待变长到分钟级、业务方改提示导致命中率归零。
- **指标**：goodput 曲线（在 SLO 内的最大任务到达率）、按租户的 TTFT/TPOT 分位数、命中率、淘汰率。
- **门禁阈值**（示例）：在线两个租户在 1.2 倍基线流量下 TTFT P95 ≤ 1 秒、TPOT P95 ≤ 50 ms；命中率相对上一版下降不超过 2 个百分点；会改变输出的改动（量化、FP8 KV）要过各租户任务评测，不退化才放行，判定方法见 [evaluation/05 第 4 节](../../domains/evaluation/online-regression/README.md#4-回归评测与发布门禁)。

**灰度与回滚**：引擎版本和调度参数按副本灰度，先切 1 到 2 个副本，比较同时段的 TTFT、命中率和淘汰率。回滚靠保留旧版本副本和路由开关；会话粘滞让灰度副本上的会话自然结束后再切回，不强行迁移。

**线上信号**：

| 指标 | 怎么看 | 报警阈值（示例） |
|---|---|---|
| TTFT、TPOT | 按租户分 P50、P95、P99 | 在线 P95 超 SLO 持续 5 分钟 |
| 前缀命中率 | 按租户看命中 token 比例 | 比 7 天均值低 10 个百分点 |
| KV 占用和淘汰 | 每副本占用 P95；被淘汰后又回来的会话比例 | 淘汰率 > 2% |
| 最忙副本 / 平均 | 在途会话的最大值和平均值之比 | > 1.8 |
| 离线在批数和抢占 | 在线被抢占要报警，离线被抢占是正常的 | 在线抢占 > 0 |
| 每任务 token 和成本 | 按租户汇总，用于配额和计费 | 偏离基线 30% |

## 9 变更设计条件

- **为什么不用 TP=8 跑一个大副本？** → 单卡放得下；TP 每层通信；独立副本故障面小。比较两种部署时用 goodput 而不是吞吐。
- **一个租户要跑 128K 上下文怎么办？** → 一条会话约 19.3 GB KV，单卡只放两条。给它单独的副本组，必要时 TP=2，配额单独算，别和短会话混在一个副本里抢 KV。
- **客户想用自己的 LoRA？** → 同一副本加载多个 LoRA；vLLM 的块哈希包含 LoRA ID，不同 LoRA 不会误用缓存。要算的是 LoRA 换入换出和批内多 LoRA 的 kernel 开销。
- **网关和引擎各管什么？** → 网关管准入、配额、路由、计量、salt 注入；引擎管批处理、缓存、抢占。重试只放在网关一层，见 [harness/05 第 2.2 节](../../domains/services/gateway-reliability/README.md#22-为什么模型调用只在网关一层重试)。
- **投机解码要不要开？** → TPOT 本来就有余量，收益主要在低负载时段；大 batch 时验证不再免费，见 [inference/03 第 6 节](../../domains/inference/speculative-decoding/README.md#6-和大批量服务的冲突)。按负载开关。
- **自建和用托管 API 怎么选？** → 第 3 节：每任务 0.0074 对 0.0085 美元（示例价），差距取决于利用率。全天平均只有高峰 40% 时自建的卡大部分时间空着，低谷要靠离线任务填。
- **命中率怎么定义才不误导？** → 按 token 算，不按请求算；分租户；首轮天然不命中，要单独看第 2 轮之后的命中率。

## 10 评分要点

每项计 0 到 2 分。采用不同部署方案时，可按相同的流量和资源预算核对估算过程，并检查延迟目标和租户隔离如何验收。

| 维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 澄清与估算 | 只给出副本数 | 能估算单卡容量，遗漏工具等待或缓存重算 | 区分在途会话和活跃调用，分别核算缓存驻留、预填和解码资源，并说明哪项假设改变会使瓶颈转移 |
| 架构 | 只列部署组件 | 有路由和调度，但未说明故障路径 | 给出能满足资源预算的最小方案，说明如何应对热点、实例故障和离线积压，给出升级依据 |
| 前缀复用 | 只说“开前缀缓存” | 说出要前缀稳定，没讲同副本和淘汰 | 说出三个前提（前缀稳定、同副本、不被淘汰）、链式哈希下失效位置决定损失、命中率掉到 50% 时卡数变成 3 倍多 |
| 租户隔离 | 只说“设优先级” | 说出配额和优先级，没说离线已在批怎么办 | 准入、优先级、离线在批上限、缓存 salt 四层都提到，并说出只设优先级挡不住批位被占 |
| SLO 与调度 | 混淆首字、平均输出间隔和单步延迟 | 能说明预填分块的代价，但无法核算预算 | 扣除解码时间和位置数，给出候选预算，按租户验收延迟与达标吞吐，同时核查离线截止时间 |
| 权衡与演进 | 只讲优点 | 说出两三个代价，没有触发条件 | 每次升级都说出代价和量化门槛：粘滞的热点、CPU 层的 PCIe、PD 分离的 KV 传输，V0 到 V2 各有指标 |

三档的锚点：

- **0 分**是“说了，但没说清是什么”。比如“用前缀缓存提高性能”没有数字。
- **1 分**是“知道有这回事，没法量化”。比如“流量涨了 KV 会不够”，但说不出 1.5 倍就开始淘汰。
- **2 分**是“能算出量级并据此做决定”。比如“平均每卡 15 个会话，但哈希分配时最忙的副本中位 22 个，所以新会话用两选一”。

## 资料

- vLLM，[Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)（`--scheduling-policy`、`--max-num-batched-tokens`、`--kv-cache-dtype`、`--kv-offloading-size`），2026-11 查阅
- vLLM，[Automatic Prefix Caching 设计文档](https://docs.vllm.ai/en/latest/design/prefix_caching.html)（链式块哈希、只缓存满块、`cache_salt` 注入第一块），2026-11 查阅
- Zhong 等，[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)，arXiv 2401.09670，2024-01
- Zheng 等，[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)，arXiv 2312.07104，2023-12
- Qwen 团队，[Qwen3-8B 模型卡与 config.json](https://huggingface.co/Qwen/Qwen3-8B)，Hugging Face，2026-11 查阅
- NVIDIA，[H100 Tensor Core GPU 产品页](https://www.nvidia.com/en-us/data-center/h100/)，2026-11 查阅
