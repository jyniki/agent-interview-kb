# 15 分钟 Agent 面试自测

[返回首页](../../README.md) · [按岗位备考](README.md#按岗位备考) · [技术总览](../overview.md)

选下面五道题，每道用两分钟口述，一分钟对照答案。题目链接直接打开题库，先保留答案折叠状态。说完第一遍，再尝试回答表中的追问。

首次使用命令行教练时，可在仓库根目录运行 `python3 skills/interview-coach/scripts/coach.py diagnose -n 5` 取出下面五题。已有学习画像时，诊断会沿个人路径选题。

## 五道基础题

| 题目 | 加一道追问 | 回看原理 |
|---|---|---|
| [Agent 和 Workflow 怎么选？](../domains/runtime/agent-architecture/questions.md#core-agent-002-agent-和-workflow-怎么选) | 两次运行的工具顺序相同，能据此判断谁在规划吗？ | [决策与控制流](../domains/runtime/agent-architecture/README.md) |
| [Function Calling、MCP 和 Skills 如何配合？](../domains/tools/tool-use-mcp/questions.md#core-tool-012-function-callingmcp-和-agent-skills-分别在哪一层怎么配合) | 如果工具就在本地，还需要部署 MCP Server 吗？ | [工具与协议](../domains/tools/tool-use-mcp/README.md) |
| [上下文快满了，先删什么？](../domains/context/prompt-context/questions.md#core-prompt-006-上下文快满了怎么分配预算先删什么) | 工具调用还在等待返回，压缩历史时需要保留什么？ | [上下文管理](../domains/context/prompt-context/README.md) |
| [如何评测 RAG？](../domains/data/rag-search/questions.md#core-rag-007-怎么评测一个-rag-系统) | 标准答案的依据已经召回，模型仍然答错，下一步查哪里？ | [检索与生成](../domains/data/rag-search/README.md) |
| [Agent 什么时候可以停止？](../domains/runtime/loop-and-harness/questions.md#harness-loop-003-agent-什么时候该停为什么不能只靠模型说完成) | 测试命令返回成功，但实际执行了零条用例，能交付吗？ | [执行循环与验收](../domains/runtime/loop-and-harness/README.md) |

<details><summary>答完再看五个追问的判断依据</summary>

1. 看决定下一步的代码和模型输出。固定分支和模型动态选择可以产生相同的轨迹。改变一次工具的返回值，再追踪下一步由谁决定。
2. 宿主可以直接注册本地函数。模型给出调用建议，宿主检查权限并执行。Skill 可以说明任务步骤，跨应用共享工具时再考虑协议接入。
3. 保留未完成调用的标识、参数和状态，工具返回时按标识配对。已结束的调用可以压缩为结论和可回查的出处。
4. 对照召回列表、重排结果和实际模型输入。如果证据在截断时丢失，应先改输入装配。如果原文已进入输入，再核对答案是否忠实于原文。
5. 先检查测试筛选条件、实际执行的用例和目标代码版本。若验收要求覆盖指定回归用例，零条执行就缺少通过证据。预算用尽也只能停止执行，不能据此判定成功。

</details>

每题能讲清机制记 1 分，能说明追问中的适用条件或给出反例再记 1 分。选一道失分题，写下具体缺口，读完对应小节后换个输入再答。要保存记录，可用[学习教练](../../skills/interview-coach/README.md#不用-agent直接用脚本)按原题号练习。这里的自测分数只用于选复习内容。

## 专项练习

以下四题可独立选做。每题满分 2 分，数字均为练习设定。

### 写请求超时后能直接重试吗？

构建服务收到请求后会创建一个任务。调用方只保存了发起请求的记录，重启后没有找到回执，远端查询暂时不可用。此时重新提交有什么风险？

<details><summary>展开恢复条件与对照实验</summary>

- **1 分**　请求可能尚未送达、仍在处理，也可能任务已创建但回执丢失。先将操作标为待确认。仅从本地检查点重跑可能触发两次构建。
- **再得 1 分**　若首次调用就携带稳定的操作键，服务端保证同键同参数去重并且记录仍有效，可以沿用原键重试。否则先恢复查询或人工核对。用于串联日志的请求编号本身没有去重保证。

在仓库根目录运行[恢复实验](../domains/context/context-compaction/job_recovery.py)，比较相同本地记录下服务端实际创建的任务数。

```bash
python3 kb/domains/context/context-compaction/job_recovery.py
```

| 恢复策略 | 首次未送达 | 首次已创建但回执丢失 |
|---|---|---|
| 只按原键查询 | 0 个，仍待确认 | 1 个，取回任务号 |
| 用原键重试 | 1 个，新建任务 | 1 个，返回已有任务号 |
| 换键重试 | 1 个，新建任务 | 2 个，重复创建 |

实验用两个独立的 SQLite 数据库分别保存本地意图和服务端状态，假设操作键不会过期，仅模拟顺序执行。真实服务还要核查并发请求和去重保留期。取回任务号说明服务端已受理，构建成功与否要看最终状态。

[读恢复流程](../domains/context/context-compaction/README.md#44-恢复流程) · [练 harness-ctx-004](../domains/context/context-compaction/questions.md#harness-ctx-004-进程在第-7-步崩溃第-7-步是一次写操作怎么恢复才不重复副作用)

</details>

### 换了模型，为什么成功率提高了？

团队同时更换了模型和检索器。旧组合能正确回答 100 道技术文档问答题中的 60 道，新组合答对 78 道。能把净增的 18 道归给后训练吗？下一轮实验怎么排？

<details><summary>展开实验设计，再算一次</summary>

固定题目、文档快照、工具预算和评分规则，交叉运行四个组合。假设补跑后得到下表。

| 正确题数 | 旧检索器 | 新检索器 |
|---|---:|---:|
| 旧模型 | 60 | 72 |
| 新模型 | 64 | 78 |

- **1 分**　提出保持检索器不变再比较模型。旧检索器下净增 4 题，新检索器下净增 6 题。
- **再得 1 分**　说明两个增益相差 2 题。以旧组合为起点，可以将总差分解成模型 4、检索器 12、交互项 2。样本有限，不能凭这 2 题断言存在稳定协同。

想知道新模型是否更会使用证据，怎么隔离检索？把同一批检索结果按相同顺序喂给两模型。这测的是给定证据后的答题能力，仍需另测自主选工具与改写查询的能力。

[读环境复现条件](../domains/training/environments/README.md#32-让环境可复现一项项固定随机源) · [练 train-env-002](../domains/training/environments/questions.md#train-env-002-搜索或业务-api-类工具训练时用在线还是离线)

</details>

### 通过率涨了，还要看什么？

在同一批 100 道题上，旧版通过 80 道，新版通过 83 道。请提出两组都符合总分的逐题结果，说明你会先查哪些失败。

<details><summary>展开两份对照表</summary>

| 情形 | 都过 | 仅旧版过 | 仅新版过 | 都没过 |
|---|---:|---:|---:|---:|
| A | 80 | 0 | 3 | 17 |
| B | 63 | 17 | 20 | 0 |

- **1 分**　看出两种情形净增都是 3，但 A 只有 3 题发生变化，B 有 37 题改变。
- **再得 1 分**　先看 B 中 17 道退步题的严重程度。把“向无权用户展示受限文档”和“引用格式不一致”分开，检查是否同版本、同预算、同重试策略。保留配对结果，估计差异的不确定性。

如果每题跑了五次，能直接当成 500 道独立的题吗？同题多次运行共享难度和题目条件。可以按题聚合或以题为单位重采样。

[读配对比较](../domains/evaluation/eval-design/README.md#64-比较两个版本配对比较) · [练 eval-design-005](../domains/evaluation/eval-design/questions.md#eval-design-005-在-100-道题的-agent-评测集上新版本比旧版本高-3-个点能说它更好吗)

</details>

### 两个 95% 能通过 93% 的联合要求吗？

100 次请求中，95 次首字等待达标，95 次后续输出的平均间隔达标。上线要求至少 93 次同时达标。还缺哪个数据？

<details><summary>展开边界和反例</summary>

- **1 分**　两个指标各有 5 个失败。如果完全重合，有 95 次联合达标。如果完全错开，只有 90 次。两个边际比例还不能决定是否达标。
- **再得 1 分**　要拿到两组失败请求的交集。设重合数为 x，联合达标数就是 `100 − (5 + 5 − x) = 90 + x`。至少 3 个失败请求重合才能通过。可按请求 ID 直接复算。

如果用户仍说输出偶尔停顿，下一步看什么？单请求的平均间隔会掩盖一次长停顿，检查逐 token 的间隔分布和每条请求最长的停顿。

[运行联合达标示例](../domains/inference/batching-pd/README.md#22-goodput) · [练 infer-batch-003](../domains/inference/batching-pd/questions.md#infer-batch-003-ttfttpot-和-goodput-分别是什么调度怎么影响它们)

</details>

## 继续练习

[系统设计整题](../design/README.md)适合练习跨模块取舍。[模拟面试](../method/04-mock-and-debrief.md)可以在整场结束后集中评分。想结合项目经历回答，按[项目追问链](../method/project-chains.md)准备一个具体决策及其验证方法。
