# 按岗位备考

先试答本方向的一道题，再根据回答暴露的问题选择章节。每个方向都列有前置知识、专项题目和相关设计题。跨方向准备时，可以从[基础路径](../core/README.md)查漏补缺。

| 岗位与专项路径 | 先试一道题 | 系统设计追问 |
|---|---|---|
| [Agent 工程与运行时](harness/README.md) | [执行循环与 Harness 怎么分工？](../domains/runtime/loop-and-harness/questions.md) | [仓库级 Coding Agent](../design/02-coding-agent/questions.md) |
| [后训练与训练系统](training/README.md) | [Agent 轨迹与普通 SFT 数据有何区别？](../domains/training/trajectory-data/questions.md) | [工具调用后训练](../design/08-tool-agent-post-training/questions.md) |
| [Agent 评测](evaluation/README.md) | [怎样定义任务成功？](../domains/evaluation/eval-design/questions.md) | [评测平台](../design/04-agent-eval-platform/questions.md) |
| [推理与部署](inference/README.md) | [Prefill 和 Decode 的瓶颈为何不同？](../domains/inference/kv-cache-memory/questions.md) | [多租户推理服务](../design/05-agent-serving/questions.md) |

准备跨岗位追问时，可以选同一项工程决策，分别解释实现和验证方法。例如，遇到长任务超时，工程方向需要说明如何恢复执行，评测方向需要设计能发现重复写入的测试。更多练习见[系统设计](../design/README.md)和[项目连续追问](../method/project-chains.md)。
