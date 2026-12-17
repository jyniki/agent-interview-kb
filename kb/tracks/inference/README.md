# inference：推理与部署

模型公司的 Agent 岗、端侧 Agent 岗会加考这部分，也适用于 Agent 推理服务优化。它通常作为配套方向，和 training 或 harness 一起选。专职推理引擎岗（CUDA kernel、引擎开发）不在本库范围。

**前置章节**（来自 [track.json](track.json)）：[core/01 LLM 与 Transformer 基础](../../domains/foundations/llm-foundations/README.md)。[core/15 GPU 与性能基础](../../domains/foundations/gpu-performance/README.md)不是硬性前置，但第 7、8 章直接引用它，其他章的带宽和算力估算也用得上，建议先读。

| 顺序 | 章节 | 预计分钟 | 学习优先级 | 配套题目 |
|---|---|---|---|---|
| 1 | [KV Cache 与显存估算](../../domains/inference/kv-cache-memory/README.md) | 180 | 高 | [6 题](../../domains/inference/kv-cache-memory/questions.md) |
| 2 | [连续批处理与 Prefill / Decode 分离](../../domains/inference/batching-pd/README.md) | 150 | 中 | [10 题](../../domains/inference/batching-pd/questions.md) |
| 3 | [投机解码](../../domains/inference/speculative-decoding/README.md) | 150 | 中 | [10 题](../../domains/inference/speculative-decoding/questions.md) |
| 4 | [量化：权重、激活与 KV 量化](../../domains/inference/quantization/README.md) | 220 | 高 | [11 题](../../domains/inference/quantization/questions.md) |
| 5 | [面向 Agent 的推理：前缀缓存、多轮 KV 复用与流式工具输出](../../domains/inference/agent-serving/README.md) | 150 | 高 | [10 题](../../domains/inference/agent-serving/questions.md) |
| 6 | [端侧部署：模型选型、运行时与端云协同](../../domains/inference/on-device/README.md) | 150 | 低 | [9 题](../../domains/inference/on-device/questions.md) |
| 7 | [MoE 推理与专家并行](../../domains/inference/moe-inference/README.md) | 150 | 中 | [9 题](../../domains/inference/moe-inference/questions.md) |
| 8 | [长上下文推理](../../domains/inference/long-context-serving/README.md) | 170 | 中 | [10 题](../../domains/inference/long-context-serving/questions.md) |

优先级用于学习教练安排章节。时间有限时，优先读与当前任务相关的部分。

**相关设计题**：[05 多租户 Agent 推理服务](../../design/05-agent-serving/README.md)、[06 端云协同的手机个人助理](../../design/06-on-device-assistant/README.md)、[07 Agentic RL 训练平台](../../design/07-agentic-rl-platform/README.md)。

**相关论文精读**：[PagedAttention / vLLM](../../papers/11-pagedattention-vllm.md)、[Speculative Decoding](../../papers/12-speculative-decoding.md)、[AWQ](../../papers/13-awq.md)。
