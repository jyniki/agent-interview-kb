# inference：推理与部署

模型公司的 Agent 岗、端侧 Agent 岗会加考这部分，也适用于 Agent 推理服务优化。它通常作为配套方向，和 training 或 harness 一起选。专职推理引擎岗（CUDA kernel、引擎开发）不在本库范围。选这个方向的依据见[方向调研](../README.md)。

**前置章节**（来自 [track.json](track.json)）：[core/01 LLM 与 Transformer 基础](../../core/01-llm-foundations/README.md)。[core/15 GPU 与性能基础](../../core/15-gpu-performance/README.md)不是硬性前置，但第 7、8 章直接引用它，其他章的带宽和算力估算也用得上，建议先读。

| 顺序 | 章节 | 预计分钟 | 面试频率 |
|---|---|---|---|
| 1 | [KV Cache 与显存估算](01-kv-cache-memory/README.md) | 180 | 高 |
| 2 | [连续批处理与 Prefill / Decode 分离](02-batching-pd/README.md) | 150 | 中 |
| 3 | [投机解码](03-speculative-decoding/README.md) | 150 | 中 |
| 4 | [量化：权重、激活与 KV 量化](04-quantization/README.md) | 220 | 高 |
| 5 | [面向 Agent 的推理：前缀缓存、多轮 KV 复用与流式工具输出](05-agent-serving/README.md) | 150 | 高 |
| 6 | [端侧部署：模型选型、运行时与端云协同](06-on-device/README.md) | 150 | 低 |
| 7 | [MoE 推理与专家并行](07-moe-inference/README.md) | 150 | 中 |
| 8 | [长上下文推理](08-long-context-serving/README.md) | 170 | 中 |

合计 1320 分钟，约 22 小时，不含复习。“面试频率”对应 track.json 的 `weight`：3 为高，2 为中，1 为低。时间紧时先读“高”的章节；目标是端侧岗时，第 6 章提到最前面。

**相关设计题**：[05 多租户 Agent 推理服务](../../design/05-agent-serving/README.md)、[06 端云协同的手机个人助理](../../design/06-on-device-assistant/README.md)、[07 Agentic RL 训练平台](../../design/07-agentic-rl-platform/README.md)。

**相关论文精读**：[PagedAttention / vLLM](../../papers/11-pagedattention-vllm.md)、[Speculative Decoding](../../papers/12-speculative-decoding.md)、[AWQ](../../papers/13-awq.md)。
