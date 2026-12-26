# Hermes Agent：把长期偏好、历史对话和可复用技能分开管理

Hermes Agent 是一个能从终端或消息平台使用的个人助理。它可以调用模型和工具完成任务，也能把任务中发现的偏好、操作方法保留下来，供未来的会话使用。理解这里的“学习”，要看一次操作究竟改变了什么：更新用户档案、写入一份技能说明、索引一段对话，都可以改变后续行为，无需更新模型参数。

![内置记忆在会话开始时加载，技能和历史会话按任务需要进入上下文](assets/hermes-agent.svg)

## 从入口到工具执行

终端入口 `hermes` 用于交互；消息网关把多个平台的消息交给助理，并负责将结果送回指定渠道。定时调度还可以在无人值守时触发任务。运行时根据当前环境和可用工具准备提示，模型据此决定直接回答、查阅技能或调用工具。工具执行结果回到当前对话，供下一步判断。

这三种入口对权限和失败处理的要求不同。终端任务遇到歧义时可以请操作者选择；定时任务没有人在场，必须事先定义可用工具、交付目标和停止条件。调度器分别处理执行、保存和交付，因此排查“没收到报告”时，先确认是否产生了运行结果，再查投递记录。直接重跑整个任务可能重复已经完成的外部操作。

## 哪些信息值得常驻

| 材料 | 适合保存的内容 | 如何回到上下文 |
| --- | --- | --- |
| `USER.md` | 跨任务稳定的用户偏好 | 内置记忆在新会话开始时读取 |
| `MEMORY.md` | 环境约定、稳定事实、需要长期记住的修正 | 同样进入会话快照 |
| 历史会话 | 当时的原话、执行记录、一次性决定 | 需要细节时用 `session_search` 检索 |
| Skill | 触发条件、操作步骤、检查方法和配套材料 | 先提供目录，按需用 `skill_view` 展开 |

把完整操作手册塞进用户档案，每次对话都要为这段内容付出上下文成本。反过来，只把稳定偏好留在历史记录里，每次都需要先意识到应该搜索它。选择存放位置时，应同时考虑信息复用频率、适用范围和过期方式。

[内置记忆工具](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/tools/memory_tool.py)在会话开始时固定系统提示中的记忆快照。会话中通过 `memory` 工具成功写入文件后，当前轮次可以根据工具返回确认操作，但旧的系统提示前缀不会就地改写。这样有利于复用模型端的前缀缓存，也意味着测试新偏好时，应该分别检查文件里的值、本轮可见的结果和新会话加载的快照。

## 技能怎样从一段经验变成可调用的方法

[`build_skills_system_prompt`](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/prompt_builder.py#L1385) 构造技能索引。模型先根据名称和描述判断相关性，再通过 [`skill_view`](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/tools/skills_tool.py#L993) 读取正文，必要时另取引用文件。具备管理工具时，助理还可以用 `skill_manage` 创建或修订技能。写出技能文件、选中技能、执行技能中的步骤，是三件可分别验证的事。

```mermaid
sequenceDiagram
    participant A as 助理
    participant S as 技能目录
    participant T as 执行工具
    S-->>A: 名称和描述
    A->>S: skill_view 读取匹配的技能
    S-->>A: 操作步骤与可用附件
    opt 需要更多细节
        A->>S: 指定引用文件
        S-->>A: 返回该文件的内容
    end
    A->>T: 按当前环境和权限执行
    T-->>A: 实际结果
    opt 有可复用的改进且允许写入
        A->>S: skill_manage 更新说明
    end
```

技能只说明方法，不能授予执行权限。一个在本机可用的步骤，换到容器或远程终端后，路径、依赖和工具集合都可能变化。可复用的技能应说明前置检查、成功条件和失败后的停止位置。验证它时，既要看相似任务中能否正确加载，也要看不相关任务中会不会误用。

## 接入外部记忆后，哪些操作会阻塞当前回合

[`MemoryManager`](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/memory_manager.py#L358) 管理记忆提供方，提供三种不同的调用时机：

1. `build_system_prompt` 汇总各提供方非空的固定提示块。它适合加载长期信息，无法反映这一轮检索是否成功。
2. `prefetch_all` 按当前查询和会话标识取回相关材料。显式调用技能时，输入可能包含整段技能正文，管理器先提取用户指令。只有技能名、没有额外指令时，这条路径可能没有可检索内容。
3. `sync_all` 将符合保留条件的已完成回合交给后台工作线程，按顺序同步给提供方。用户已经收到回复时，外部存储仍可能尚未完成写入。

外部预取超出等待时间后，宿主可以继续本轮，后台调用却可能还在运行。后续预取还可能因先前的调用仍未结束而跳过。因此，观察到空上下文时，应分别记录未发起、被跳过、超时、正常无结果与返回后被裁剪。把这些情况都记成“未命中”，就无法判断应调整的是检索策略还是等待时间。

## 一次委派能启动多少个子 Agent

`delegate_task` 可以一次提交多项任务。`delegation.max_tasks_per_call` 限制这次能提交多少项，`max_concurrent_children` 限制其中能同时运行多少项。即使任务按交付方式分组、使用不同的执行器，同一次调用仍共享一个[并发窗口 `WaveGate`](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/subagents/waves.py#L1-L21)。有空位就能启动下一项，无需等待整批结束。

```mermaid
flowchart TD
    Q[子任务等待启动] --> B{同组失败触发取消<br/>或本次费用已达阈值？}
    B -->|是| N[标记未启动]
    B -->|否| S{有空位且轮到自己？}
    S -->|否| W[等待状态变化]
    W --> B
    S -->|是| R[执行子任务]
    R --> T{上报结果时<br/>工作线程已退出？}
    T -->|是| F[结算费用并释放名额]
    T -->|否| H[保留名额至线程退出]
    H --> F
```

图中省略了主动停止和等待超时。[选择下一项时](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/subagents/waves.py#L95-L129)，只比较已在等待的任务索引。不同组的工作线程到达时间不同，启动顺序可能与提交顺序不同。上报超时也不代表线程已经退出。若超时线程仍占满所有名额且超过等待期限，队列中的任务可以直接得到未启动的结果，避免继续增加实际并发。

**费用阈值能保证不超支吗？** 设 `max_cost_usd_per_call` 为 1 美元，两个子任务同时在运行。第一项结算 1.05 美元后，等待项不能再启动，第二项仍可继续，若最终又花费 0.30 美元，总额就是 1.35 美元。实现按[子任务上报的估算费用及线程退出时的差额](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/subagents/waves.py#L185-L223)决定是否继续派发。若业务要求严格封顶，宿主还需在发出付费请求前预留额度并限制单次消耗。

费用和失败的作用范围也不同。启用 `fail_fast` 后，某个交付组的任务失败会取消同组的排队项，并请求仍在运行的同组任务停止。其他组可以继续。汇总时应区分 `not_started` 和 `cancel_requested_by`：前者说明任务未启动，后者只能说明发出过停止请求。

[对应练习：任务树中的预算分配与并发限制](../../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-004-预算-2-美元的任务树要派-8-个子-agent预算和并发上限该怎么在主子-agent-之间分)

## 部署取舍与面试推演

可先用 `hermes setup` 配置模型和必要工具，在终端确认记忆写入与技能加载，再通过 `hermes gateway setup` 配置消息入口。若需求只是保留少量稳定偏好，先使用内置文件即可。需要跨会话查大量事实、按时间检索或让多个应用共享记忆时，再评估外部提供方的访问范围、延迟和删除语义。

**怎样证明一个新技能改善了助理能力？** 先保留未安装该技能时的任务结果，固定模型、工具权限和任务分布。安装后分开看目录能否让模型选对技能、步骤能否在目标环境执行、最终结果是否通过验收。若强制加载后成功、自动选择时失败，优先检查描述与触发条件；若两种方式都失败，应检查步骤和执行环境。对无关任务还要检查误触发和额外输入成本。

原始资料：[项目入口与安装](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/README.md) · [内置记忆文档](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory) · [调度与交付](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/cron/scheduler.py#L2893-L2992)

[个人助理对比](README.md) · [独立记忆系统](../memory/README.md) · [提示与上下文](../../domains/context/prompt-context/README.md) · [对应练习：长期记忆的写入条件](../../domains/context/memory/questions.md#core-memory-002-什么信息值得写进长期记忆什么时候写)

> 资料核对：2026-12-26。源码依据：`4f19896848cf`，文中链接指向该提交。
