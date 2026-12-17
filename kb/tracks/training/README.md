# training：Agent 后训练与 Agentic RL

面向 Agent 后训练、Agentic RL、中训练（Midtrain）数据、推理模型训练岗位。

**前置章节**（来自 [track.json](track.json)）：[core/01 LLM 与 Transformer 基础](../../domains/foundations/llm-foundations/README.md)、[core/11 后训练入门](../../domains/training/post-training-basics/README.md)、[core/12 强化学习入门](../../domains/training/rl-basics/README.md)、[core/09 评测与 Benchmark](../../domains/evaluation/evaluation/README.md)。

| 顺序 | 章节 | 预计分钟 | 学习优先级 | 配套题目 |
|---|---|---|---|---|
| 1 | [轨迹数据：合成、蒸馏、配比与中训练](../../domains/training/trajectory-data/README.md) | 200 | 高 | [12 题](../../domains/training/trajectory-data/questions.md) |
| 2 | [DPO 及其变体](../../domains/training/preference-optimization/README.md) | 180 | 中 | [9 题](../../domains/training/preference-optimization/questions.md) |
| 3 | [GRPO 及其变体：Dr. GRPO、DAPO、GSPO](../../domains/training/grpo-family/README.md) | 235 | 高 | [12 题](../../domains/training/grpo-family/questions.md) |
| 4 | [Agentic RL：多轮 rollout 与工具返回 mask](../../domains/training/agentic-rl/README.md) | 210 | 高 | [10 题](../../domains/training/agentic-rl/questions.md) |
| 5 | [奖励与 Verifier：结果奖励、过程奖励与 reward hacking](../../domains/training/reward-verifier/README.md) | 150 | 高 | [9 题](../../domains/training/reward-verifier/questions.md) |
| 6 | [训练环境与用户模拟器](../../domains/training/environments/README.md) | 150 | 中 | [9 题](../../domains/training/environments/questions.md) |
| 7 | [RL 训练框架、并行与显存估算](../../domains/training/training-systems/README.md) | 205 | 中 | [14 题](../../domains/training/training-systems/questions.md) |
| 8 | [MoE 训练](../../domains/training/moe-training/README.md) | 180 | 中 | [9 题](../../domains/training/moe-training/questions.md) |
| 9 | [长上下文训练](../../domains/training/long-context-training/README.md) | 180 | 中 | [9 题](../../domains/training/long-context-training/questions.md) |
| 10 | [GUI Agent 训练：Grounding、原生 GUI 模型与在线 RL](../../domains/training/gui-agent-training/README.md) | 180 | 中 | [10 题](../../domains/training/gui-agent-training/questions.md) |

优先级用于学习教练安排章节。时间有限时，优先读与当前任务相关的部分。

**相关设计题**：[07 Agentic RL 训练平台](../../design/07-agentic-rl-platform/README.md)、[08 让开源模型学会调用企业内部工具](../../design/08-tool-agent-post-training/README.md)。

**相关论文精读**：GRPO 系四篇按 [02](../../papers/02-deepseekmath-grpo.md) → [05](../../papers/05-dr-grpo.md) → [04](../../papers/04-dapo.md) → [06](../../papers/06-gspo.md) 的顺序读，其余见[论文精读](../../papers/README.md)。
