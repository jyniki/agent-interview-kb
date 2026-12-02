# training：Agent 后训练与 Agentic RL

面向 Agent 后训练、Agentic RL、中训练（Midtrain）数据、推理模型训练岗位。选这个方向的依据见[方向调研](../README.md)。

**前置章节**（来自 [track.json](track.json)）：[core/01 LLM 与 Transformer 基础](../../core/01-llm-foundations/README.md)、[core/11 后训练入门](../../core/11-post-training-basics/README.md)、[core/12 强化学习入门](../../core/12-rl-basics/README.md)、[core/09 评测与 Benchmark](../../core/09-evaluation/README.md)。

| 顺序 | 章节 | 预计分钟 | 面试频率 |
|---|---|---|---|
| 1 | [轨迹数据：合成、蒸馏、配比与中训练](01-trajectory-data/README.md) | 195 | 高 |
| 2 | [DPO 及其变体](02-preference-optimization/README.md) | 180 | 中 |
| 3 | [GRPO 及其变体：Dr. GRPO、DAPO、GSPO](03-grpo-family/README.md) | 235 | 高 |
| 4 | [Agentic RL：多轮 rollout 与工具返回 mask](04-agentic-rl/README.md) | 210 | 高 |
| 5 | [奖励与 Verifier：结果奖励、过程奖励与 reward hacking](05-reward-verifier/README.md) | 150 | 高 |
| 6 | [训练环境与用户模拟器](06-environments/README.md) | 150 | 中 |
| 7 | [RL 训练框架、并行与显存估算](07-training-systems/README.md) | 205 | 中 |
| 8 | [MoE 训练](08-moe-training/README.md) | 180 | 中 |
| 9 | [长上下文训练](09-long-context-training/README.md) | 180 | 中 |
| 10 | [GUI Agent 训练：Grounding、原生 GUI 模型与在线 RL](10-gui-agent-training/README.md) | 180 | 中 |

合计 1870 分钟，约 31.2 小时，不含复习。“面试频率”对应 track.json 的 `weight`：3 为高，2 为中，1 为低。时间紧时先读“高”的章节。

**相关设计题**：[07 Agentic RL 训练平台](../../design/07-agentic-rl-platform/README.md)、[08 让开源模型学会调用企业内部工具](../../design/08-tool-agent-post-training/README.md)。

**相关论文精读**：GRPO 系四篇按 [02](../../papers/02-deepseekmath-grpo.md) → [05](../../papers/05-dr-grpo.md) → [04](../../papers/04-dapo.md) → [06](../../papers/06-gspo.md) 的顺序读，其余见[论文精读](../../papers/README.md)。
