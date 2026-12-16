# 编程练习

按题号打开题面，先独立实现并写一个边界用例，再展开答案查看参考实现。比如，写 KV Cache 时，将逐步解码与整段前向的结果对照。写 GAE 时，分别检查 λ 为 0 和 1 的结果。

从模型侧入门，可以先写多头注意力，再加位置编码与缓存。做工程题时，可以先实现执行循环，再让它处理流式工具调用。每道题的参考实现可独立运行，在本目录执行 `python3 solutions/code-model-001.py` 即可检查第一题。

| 题号 | 题目 | 先读 |
|---|---|---|
| [code-model-001](questions.md#code-model-001-手写因果多头自注意力输入-x-的形状为-btd四个投影矩阵均为-dd头数-h-整除-d返回-btd) | Multi-Head Attention | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md) |
| [code-model-002](questions.md#code-model-002-手写-grpo给出按问题连续分组的奖励-n组大小-g新旧策略对数概率和有效位置掩码-nt返回组内优势与按有效-token-平均的裁剪损失组内用总体标准差) | GRPO 组内优势与 loss | [GRPO 及其变体](../domains/training/grpo-family/README.md) |
| [code-model-003](questions.md#code-model-003-手写-lora输入-x冻结权重-w-outin秩-r-和缩放参数-α初始化低秩矩阵实现前向并返回合并后的权重) | LoRA 线性层 | [后训练入门](../domains/training/post-training-basics/README.md) |
| [code-model-004](questions.md#code-model-004-手写-dpo给出同一批偏好对的策略和参考模型对数概率胜者和败者各一组形状均为-b输入缩放系数-β输出每对样本的损失) | DPO loss | [后训练入门](../domains/training/post-training-basics/README.md) |
| [code-model-005](questions.md#code-model-005-手写-rope给-qk-加旋转位置编码输入-b-h-t-d位置-t) | RoPE | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md) |
| [code-model-006](questions.md#code-model-006-手写-rmsnorm输入-b-t-d) | RMSNorm | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)（章节未展开归一化层，以题目要点为准） |
| [code-model-007](questions.md#code-model-007-手写带-kv-cache-的批量贪心解码输入模型左填充的-prompt最大新增长度和-eos返回每条序列的完整-token-列表保留输入和首次生成的-eos) | 带 KV Cache 的解码循环 | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)、[KV Cache 与显存估算](../domains/inference/kv-cache-memory/README.md) |
| [code-model-008](questions.md#code-model-008-手写-top-k--top-p-采样输入-logits-b-vtemperaturekp输出下一个-token) | top-k / top-p 采样 | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md) |
| [code-model-009](questions.md#code-model-009-手写-ppo-的-clip-策略-loss-和价值-loss输入新旧-logprob优势新旧价值回报目标mask形状都是-b-t) | PPO clip loss 与价值 loss | [强化学习入门](../domains/training/rl-basics/README.md) |
| [code-model-010](questions.md#code-model-010-手写-gae输入-rewardsvaluesnext_valuesdonestruncated形状-t输出优势和回报目标) | GAE | [强化学习入门](../domains/training/rl-basics/README.md) |
| [code-model-011](questions.md#code-model-011-手写-bpe-训练输入词频表-词-次数-和合并次数-n输出合并规则列表相邻对次数相同时优先选第二项为独立词尾标记的对再取字典序最小的一对) | BPE 训练 | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md) |
| [code-model-012](questions.md#code-model-012-手写-gqa-的-kv-头复制kv-形状-b-n_kv-t-d复制成-b-n_q-t-d) | GQA 的 KV 头复制 | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)、[KV Cache 与显存估算](../domains/inference/kv-cache-memory/README.md) |
| [code-model-013](questions.md#code-model-013-手写带-loss-mask-的交叉熵输入-logits-b-t-vinput_ids-b-t每个-token-的角色只在-assistant-token-上算-loss) | 带 loss mask 的交叉熵 | [后训练入门](../domains/training/post-training-basics/README.md) |
| [code-model-014](questions.md#code-model-014-手写-moe-路由与负载均衡输入-hidden-t-h门控权重-h-etop-kcapacity-factor输出每个-token-的专家与权重-t-k被丢弃的-token-和-switch-辅助损失) | MoE 路由与负载均衡 | [MoE 训练](../domains/training/moe-training/README.md) |
| [code-model-015](questions.md#code-model-015-手写投机解码的接受规则输入草稿-token-γ草稿分布-q-γ-v目标分布-p-γ1-v输出本轮产出的-token) | 投机解码的接受规则 | [投机解码](../domains/inference/speculative-decoding/README.md)、[论文精读：投机解码，用小模型猜、大模型验](../papers/12-speculative-decoding.md) |
| [code-model-016](questions.md#code-model-016-手写约束解码的-logits-掩码输入正则描述的有限状态机和多字符-token-词表每步输出合法-token-集合并把其余-logits-置为-inf) | 约束解码的 logits 掩码 | [面向 Agent 的推理](../domains/inference/agent-serving/README.md)（第 7 节结构化输出与约束解码） |
| [code-model-017](questions.md#code-model-017-手写分块注意力前向flashattention-式在线-softmax输入-q-b-h-tq-dkv-b-h-tk-d块大小-bc是否因果不构造完整分数矩阵输出-o-和每行-logsumexp并写出两段-kv-结果的合并) | 分块注意力与在线 softmax | [GPU 与性能基础](../domains/foundations/gpu-performance/README.md)（第 5.2 节分块与在线 softmax，第 5.4 节数 HBM 读写） |
| [code-model-018](questions.md#code-model-018-手写分页-kv-cache-的块表物理池-num_blocks-block_size-d实现-allocateappendforkfree-和按块表做-decode-注意力fork-后写入要写时复制) | 分页 KV Cache 块表 | [论文精读：PagedAttention 与 vLLM](../papers/11-pagedattention-vllm.md)（第 2.3、2.4 节）、[KV Cache 与显存估算](../domains/inference/kv-cache-memory/README.md) |
| [code-model-019](questions.md#code-model-019-手写-layernormbatchnorm训练与推理两种模式和-rmsnorm-的前向输入-b-t-d说明各自在哪些轴上求统计量) | LayerNorm、BatchNorm 与 RMSNorm | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)（第 5.2 节 RMSNorm，第 5.4 节实现） |
| [code-model-020](questions.md#code-model-020-手写标准两层-ffn-和-swiglu-ffn输入-b-t-d推出-swiglu-隐藏宽度取约-83d-才能和-d_ff--4d-的-ffn-参数量相同) | FFN 与 SwiGLU 的宽度 | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)（第 5.3 节 SwiGLU，第 5.5 节参数量） |
| [code-model-021](questions.md#code-model-021-手写-mla-的-kv-压缩隐藏状态下投影到潜向量-c_kv只缓存潜向量和解耦-rope-键用时上投影成-kv并用吸收技巧在-decode-时不展开-kv) | MLA 的 KV 压缩与吸收 | [KV Cache 与显存估算](../domains/inference/kv-cache-memory/README.md)（第 4.3、4.4 节） |
| [code-model-022](questions.md#code-model-022-手写完整的-gqa-注意力前向输入-x-b-t-dn_h-个查询头n_kv-个-kv-头含-qkv-投影分组因果-masksoftmax-和输出投影) | 完整的 GQA 注意力前向 | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)（第 3.5、3.6 节）、[KV Cache 与显存估算](../domains/inference/kv-cache-memory/README.md)（第 4.2 节） |
| [code-model-023](questions.md#code-model-023-手写数值安全的-softmaxlog-softmax-和从-logits-计算-klpqlogits-在-1e3-量级时不溢出并处理零概率) | 数值安全的 softmax 与 KL | [LLM 与 Transformer 基础](../domains/foundations/llm-foundations/README.md)（第 10 节）、[强化学习入门](../domains/training/rl-basics/README.md)（第 6.2 节） |
| [code-model-024](questions.md#code-model-024-手写按全局范数裁剪梯度输入一组形状不同的梯度张量和-max_norm返回裁剪后的梯度和裁剪前的全局范数并和逐张量裁剪按值裁剪对比) | 按全局范数裁剪梯度 | [RL 训练框架、并行与显存估算](../domains/training/training-systems/README.md)（第 6.3 节） |
| [code-eng-001](questions.md#code-eng-001-实现最小-agent-loop输入模型工具注册表初始消息和最大步数返回最终结果与停止原因工具调用须按-id-关联结果并处理参数错误) | 最小 Agent Loop | [Agent 架构与设计模式](../domains/runtime/agent-architecture/README.md) |
| [code-eng-002](questions.md#code-eng-002-实现令牌桶限流器输入桶容量-c每秒补充速率-r初始满桶实现-try_acquiren返回布尔值失败时不扣减令牌) | 令牌桶限流器 | [模型网关、流式、缓存与熔断降级](../domains/services/gateway-reliability/README.md) |
| [code-eng-003](questions.md#code-eng-003-实现带抖动的指数退避重试retryfn-max_attempts-base-cap) | 带抖动的指数退避重试 | [工具注册、路由、并发与错误恢复](../domains/tools/tool-orchestration/README.md)、[模型网关、流式、缓存与熔断降级](../domains/services/gateway-reliability/README.md) |
| [code-eng-004](questions.md#code-eng-004-实现-lru-缓存getkey-和-putkey-value-都是-o1容量满时淘汰最久未使用的项) | LRU 缓存 | [面向 Agent 的推理](../domains/inference/agent-serving/README.md)（前缀缓存按 LRU 淘汰） |
| [code-eng-005](questions.md#code-eng-005-实现流式工具调用增量的拼接与解析输入-openai-兼容格式的-单个回复选项的-chunk-流输出完整的工具调用列表) | 流式工具调用增量拼接 | [面向 Agent 的推理](../domains/inference/agent-serving/README.md) |
| [code-eng-006](questions.md#code-eng-006-实现按工具描述做-top-k-检索选工具select_toolsquery-tools-k每个工具有名字描述和参数-schema) | 按工具描述检索选工具 | [工具注册、路由、并发与错误恢复](../domains/tools/tool-orchestration/README.md) |
| [code-eng-007](questions.md#code-eng-007-实现简单的语义缓存lookupquery-和-storequery-answer嵌入相似度达到阈值就命中) | 语义缓存 | [模型网关、流式、缓存与熔断降级](../domains/services/gateway-reliability/README.md) |
| [code-eng-008](questions.md#code-eng-008-实现-trace-采样器头部采样-keep_headtrace_id-rate-和尾部采样-on_spanspan处理缓冲上限和超时未结束的-trace) | Trace 采样器 | [Trace、回放与成本统计](../domains/services/tracing-replay/README.md)（第 5 节采样） |
| [code-eng-009](questions.md#code-eng-009-实现-lfu-缓存getkey-和-putkey-value-都是-o1淘汰访问次数最少的项同频率时淘汰最久未用的) | LFU 缓存 | [面向 Agent 的推理](../domains/inference/agent-serving/README.md)（章节只讲 LRU 淘汰，LFU 以题目要点为准） |
| [code-eng-010](questions.md#code-eng-010-实现异步批处理调度器submitx-返回自己的结果凑满-max_batch-或最老的请求等满-max_wait-秒就发一批用-asyncio) | 异步批处理调度器 | [连续批处理与 Prefill / Decode 分离](../domains/inference/batching-pd/README.md)（第 3 节静态批）、[工具注册、路由、并发与错误恢复](../domains/tools/tool-orchestration/README.md)（asyncio 并发） |
