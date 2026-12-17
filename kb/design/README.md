# 系统设计整题

设计题考的是把前面各章的知识组合起来：先澄清和估算，再给出最简单可行的架构，然后挑两三处深挖，最后讲评测与上线。答题框架见 [core/13 Agent 系统设计方法](../domains/applications/system-design/README.md)，它用一个售后客服 Agent 演示了完整过程，这里不再重复客服题。

题目清单和对应方向在 [design.json](design.json)。学习教练会在计划末尾排上和你所选方向相关的设计题，复习日也会推荐一道。

| 题目 | 主要方向 | 重点考什么 | 设计追问 |
|---|---|---|---|
| [01 企业知识库问答 Agent](01-enterprise-kb-qa/README.md) | harness、evaluation | 路由、权限过滤检索、引用校验、评测集构造 | [7 题](01-enterprise-kb-qa/questions.md) |
| [02 仓库级 Coding Agent](02-coding-agent/README.md) | harness、evaluation | 代码上下文、沙箱、测试验证、并行工作区 | [8 题](02-coding-agent/questions.md) |
| [03 Deep Research 研究助手](03-deep-research/README.md) | harness、evaluation | 研究计划、并行子 Agent、停止条件、事实核查 | [9 题](03-deep-research/questions.md) |
| [04 Agent 评测平台](04-agent-eval-platform/README.md) | evaluation、harness | 任务与环境管理、评分器、显著性、回归门禁 | [8 题](04-agent-eval-platform/questions.md) |
| [05 多租户 Agent 推理服务](05-agent-serving/README.md) | inference、harness | 前缀缓存、调度与 SLO、会话粘滞、容量估算 | [8 题](05-agent-serving/questions.md) |
| [06 端云协同的手机个人助理](06-on-device-assistant/README.md) | inference、harness | 端侧模型选型、端云路由、GUI 操作、隐私 | [9 题](06-on-device-assistant/questions.md) |
| [07 Agentic RL 训练平台](07-agentic-rl-platform/README.md) | training、inference | rollout 与训练协同、环境规模化、奖励、稳定性 | [8 题](07-agentic-rl-platform/questions.md) |
| [08 让开源模型学会调用企业内部工具](08-tool-agent-post-training/README.md) | training、evaluation | 数据合成、SFT 到 RL、奖励设计、上线评测 | [8 题](08-tool-agent-post-training/questions.md) |
| [09 团队主动型助手与事件订阅](09-team-assistant/README.md) | harness、evaluation | 故障周期、通知合并、订阅撤销与交付确认 | [3 题](09-team-assistant/questions.md) |
