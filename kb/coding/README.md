# 手撕题怎么用

> 题目：[questions.md](questions.md)，共 34 道。`code-model-` 为模型侧，`code-eng-` 为工程侧。

## 怎么练

1. 只看标题，自己写。标题里给了要实现什么、输入输出形状或函数签名。先写骨架，再补边界条件，限时 15 到 25 分钟。
2. 写完再对照“一句话答案”和“要点”。要点里列的是关键步骤、形状和边界条件，逐条检查自己的代码有没有覆盖。
3. 写一个小测试验证。模型侧的题大多有一个现成的检验方法，例如 RoPE 检查内积只依赖相对距离，KV Cache 解码检查和整段前向结果一致，GAE 检查 λ = 0 和 λ = 1 的特例。
4. 最后过一遍“追问链”和“易错点”。面试官常在你写完后顺着追问改需求，比如把 MHA 改成 GQA、给 LRU 加 TTL。

题目只给要点和关键几行伪代码，不给完整实现。写不出来时，先回到对应章节把原理看懂，再回来写。

## 推荐顺序

先打基础，再写组合题。同一行内的题互相独立，可以任选顺序。

| 阶段 | 题目 | 说明 |
|---|---|---|
| 1 张量基本功 | code-model-006 RMSNorm、code-model-001 MHA、code-model-012 GQA 头复制 | 练形状变换和广播 |
| 1b Transformer 块 | code-model-019 LayerNorm / BatchNorm / RMSNorm、code-model-020 FFN 与 SwiGLU、code-model-022 完整 GQA 前向 | 019 在 006 的基础上对比归一化轴；022 在 012 的基础上补齐投影和 mask |
| 1c 数值稳定 | code-model-023 安全 softmax 与 KL、code-model-024 全局范数梯度裁剪 | 023 是 013、004、002 里 log 概率的底层写法 |
| 2 位置与解码 | code-model-005 RoPE、code-model-008 top-k / top-p 采样、code-model-007 KV Cache 解码循环 | 007 会用到 001、005、008 |
| 3 训练 loss | code-model-013 loss mask 交叉熵、code-model-003 LoRA、code-model-004 DPO | 先把 SFT 的 mask 写对 |
| 4 RL | code-model-010 GAE、code-model-009 PPO loss、code-model-002 GRPO | 先 GAE 再 PPO，最后对比 GRPO 省掉了什么 |
| 5 分词 | code-model-011 BPE 训练 | 纯 Python 字典和计数 |
| 6 推理与 MoE | code-model-015 投机解码接受规则、code-model-016 约束解码 logits 掩码、code-model-014 MoE 路由与负载均衡 | 015 用到 008 的采样；016 是在采样前改 logits |
| 7 推理系统深挖 | code-model-017 分块注意力与在线 softmax、code-model-018 分页 KV Cache 块表、code-model-021 MLA 的 KV 压缩与吸收 | 017 在 001 的基础上去掉完整分数矩阵；018 的 decode 注意力复用 017 的合并；021 用到 005 的 RoPE 和 007 的 decode 循环 |
| 8 工程基础 | code-eng-004 LRU、code-eng-009 LFU、code-eng-002 令牌桶、code-eng-003 指数退避重试 | 数据结构和并发；009 在 004 的基础上按频率分桶 |
| 9 Agent 工程 | code-eng-001 Agent Loop、code-eng-005 流式工具调用拼接、code-eng-006 检索选工具、code-eng-007 语义缓存 | 005 是 001 的流式版本 |
| 10 服务与观测 | code-eng-010 异步批处理调度器、code-eng-008 Trace 采样器 | 010 练 asyncio 的 Future、超时和取消 |

只有一两天准备时间，优先练 001、005、007、008、009、010、013 和 eng-001、eng-005。

## 每题对应的章节

| 题号 | 题目 | 先读 |
|---|---|---|
| code-model-001 | Multi-Head Attention | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md) |
| code-model-002 | GRPO 组内优势与 loss | [GRPO 及其变体](../tracks/training/03-grpo-family/README.md) |
| code-model-003 | LoRA 线性层 | [后训练入门](../core/11-post-training-basics/README.md) |
| code-model-004 | DPO loss | [后训练入门](../core/11-post-training-basics/README.md) |
| code-model-005 | RoPE | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md) |
| code-model-006 | RMSNorm | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)（章节未展开归一化层，以题目要点为准） |
| code-model-007 | 带 KV Cache 的解码循环 | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)、[KV Cache 与显存估算](../tracks/inference/01-kv-cache-memory/README.md) |
| code-model-008 | top-k / top-p 采样 | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md) |
| code-model-009 | PPO clip loss 与价值 loss | [强化学习入门](../core/12-rl-basics/README.md) |
| code-model-010 | GAE | [强化学习入门](../core/12-rl-basics/README.md) |
| code-model-011 | BPE 训练 | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md) |
| code-model-012 | GQA 的 KV 头复制 | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)、[KV Cache 与显存估算](../tracks/inference/01-kv-cache-memory/README.md) |
| code-model-013 | 带 loss mask 的交叉熵 | [后训练入门](../core/11-post-training-basics/README.md) |
| code-model-014 | MoE 路由与负载均衡 | [MoE 训练](../tracks/training/08-moe-training/README.md) |
| code-model-015 | 投机解码的接受规则 | [投机解码](../tracks/inference/03-speculative-decoding/README.md)、[论文精读：投机解码，用小模型猜、大模型验](../papers/12-speculative-decoding.md) |
| code-model-016 | 约束解码的 logits 掩码 | [面向 Agent 的推理](../tracks/inference/05-agent-serving/README.md)（第 7 节结构化输出与约束解码） |
| code-model-017 | 分块注意力与在线 softmax | [GPU 与性能基础](../core/15-gpu-performance/README.md)（第 5.2 节分块与在线 softmax，第 5.4 节数 HBM 读写） |
| code-model-018 | 分页 KV Cache 块表 | [论文精读：PagedAttention 与 vLLM](../papers/11-pagedattention-vllm.md)（第 2.3、2.4 节）、[KV Cache 与显存估算](../tracks/inference/01-kv-cache-memory/README.md) |
| code-model-019 | LayerNorm、BatchNorm 与 RMSNorm | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)（第 5.2 节 RMSNorm，第 5.4 节实现） |
| code-model-020 | FFN 与 SwiGLU 的宽度 | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)（第 5.3 节 SwiGLU，第 5.5 节参数量） |
| code-model-021 | MLA 的 KV 压缩与吸收 | [KV Cache 与显存估算](../tracks/inference/01-kv-cache-memory/README.md)（第 4.3、4.4 节） |
| code-model-022 | 完整的 GQA 注意力前向 | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)（第 3.5、3.6 节）、[KV Cache 与显存估算](../tracks/inference/01-kv-cache-memory/README.md)（第 4.2 节） |
| code-model-023 | 数值安全的 softmax 与 KL | [LLM 与 Transformer 基础](../core/01-llm-foundations/README.md)（第 10 节）、[强化学习入门](../core/12-rl-basics/README.md)（第 6.2 节） |
| code-model-024 | 按全局范数裁剪梯度 | [RL 训练框架、并行与显存估算](../tracks/training/07-training-systems/README.md)（第 6.3 节） |
| code-eng-001 | 最小 Agent Loop | [Agent 架构与设计模式](../core/02-agent-architecture/README.md) |
| code-eng-002 | 令牌桶限流器 | [模型网关、流式、缓存与熔断降级](../tracks/harness/05-gateway-reliability/README.md) |
| code-eng-003 | 带抖动的指数退避重试 | [工具注册、路由、并发与错误恢复](../tracks/harness/04-tool-orchestration/README.md)、[模型网关、流式、缓存与熔断降级](../tracks/harness/05-gateway-reliability/README.md) |
| code-eng-004 | LRU 缓存 | [面向 Agent 的推理](../tracks/inference/05-agent-serving/README.md)（前缀缓存按 LRU 淘汰） |
| code-eng-005 | 流式工具调用增量拼接 | [面向 Agent 的推理](../tracks/inference/05-agent-serving/README.md) |
| code-eng-006 | 按工具描述检索选工具 | [工具注册、路由、并发与错误恢复](../tracks/harness/04-tool-orchestration/README.md) |
| code-eng-007 | 语义缓存 | [模型网关、流式、缓存与熔断降级](../tracks/harness/05-gateway-reliability/README.md) |
| code-eng-008 | Trace 采样器 | [Trace、回放与成本统计](../tracks/harness/06-tracing-replay/README.md)（第 5 节采样） |
| code-eng-009 | LFU 缓存 | [面向 Agent 的推理](../tracks/inference/05-agent-serving/README.md)（章节只讲 LRU 淘汰，LFU 以题目要点为准） |
| code-eng-010 | 异步批处理调度器 | [连续批处理与 Prefill / Decode 分离](../tracks/inference/02-batching-pd/README.md)（第 3 节静态批）、[工具注册、路由、并发与错误恢复](../tracks/harness/04-tool-orchestration/README.md)（asyncio 并发） |

## 另刷 Hot100

本库的手撕题只覆盖模型侧和 Agent 工程侧。很多面试还会出一两道算法题，一般按 LeetCode Hot100 的难度准备。LeetCode 题目不收进本库，按题号自己去刷。

面试常用 ACM 模式：没有现成的函数签名，要自己读 stdin、写 stdout。先练熟一个模板：

```text
import sys

def solve(nums, k):
    ...

def main():
    data = sys.stdin.read().split()    # 一次读完，按空白切开，比逐行 input() 快
    it = iter(data)
    n, k = int(next(it)), int(next(it))
    nums = [int(next(it)) for _ in range(n)]
    print(solve(nums, k))

main()
```

- 先问清输入格式：有没有组数 T、是否多组数据读到 EOF、数组前面有没有长度。
- 输出格式要严格一致：空格还是换行分隔、行尾有没有多余空格、浮点保留几位。
- 递归深的题（DFS、树）先 `sys.setrecursionlimit`，或者改成显式栈。

建议的题号：3、5、15、19、20、23、25、32、33、42、56、72、88、124、139、200、215、239、300、322、394。
