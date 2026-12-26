# Deep Agents：子任务的上下文和文件怎样共享

Deep Agents 是 LangChain 提供的 Agent Harness，适合需要读写材料、分派任务、整理中间结果的应用。比如审查一份接口变更，兼容性分析需要逐条比对新旧契约，迁移评估还要查各个调用方。主 Agent 需要两份可以相互核对的结论，但未必需要把两组搜索记录都放进自己的上下文。

[项目说明](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/README.md#L19-L32)列出了预装的组件。这里讨论嵌入 Python 应用的 SDK。安装 `deepagents==0.7.56` 并配置模型后，宿主调用 [`create_deep_agent`](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L330-L351)，传入工具、子任务定义和存储配置，得到可调用的图。它把文件操作、子任务委派、历史摘要等功能[装配为中间件](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L1025-L1075)，交给 LangChain 的 `create_agent`；图的调度和检查点由 [LangGraph](../frameworks/langgraph.md) 提供。

如果检查需要人工批准，可以用 [`interrupt_on`](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L583-L601) 指定暂停的工具，并配置检查点。声明式子 Agent 默认继承顶层审批配置，自行指定时会替换原配置。预编译的子图则要在内部配置审批，不能只审查主 Agent 的参数。

![Deep Agents 在委派时分别处理会话消息和图状态，文件操作按路径选择线程状态或跨线程存储。](assets/deep-agents.svg)

## 子 Agent 到底看到了什么

主 Agent 调用同步工具 `task`，指定 `subagent_type` 和 `description`。类型决定采用哪套子 Agent 配置，描述决定交给它的具体任务。只写「检查刚才提到的兼容性问题」容易丢失对象，因为默认模式下，子 Agent 的初始对话里只有这条任务描述。更可靠的委派是「对比 `/input/v1.json` 和 `/input/v2.json`，列出新增必填字段、对应路径和受影响的请求」，前提是两份文件确实对它可读。

[`_validate_and_prepare_state`](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/middleware/subagents.py#L912-L945)对不同类型的信息分别处理：

| 信息 | 默认的 `isolated` 模式 | 对应用的影响 |
| --- | --- | --- |
| 对话消息 | 用委派描述构造一条新的用户消息 | 父会话中口头约定的版本范围要写进描述 |
| 待办与结构化结果 | `todos`、`structured_response` 等字段被排除 | 子任务不会自动接管主任务的完整进度表 |
| 其他图状态 | 过滤排除项和私有字段后，其余字段可以传给子图 | 仍需明确哪些数据允许子任务读取，不能把短对话视为访问隔离 |
| 文件与工具 | 取决于后端、工具配置及权限 | 共享后端时，两个子任务可能读写同一个文件 |

若判断依赖此前多轮讨论，例如同一字段为什么只对一类客户端保留，可以评估实验性的 [`mode="fork"`](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/middleware/subagents.py#L264-L278)。它沿用父会话的有效上下文，再加入分派的任务。历史已被压缩时，子任务拿到的也可能是摘要。若只依赖两份确定的文件，用默认模式明确传入路径，更容易限定输入和复查结论。

## 文件能保留多久，由哪一层决定

文件工具使用的路径可以是虚拟路径。省略 `backend` 时，[工厂选择 `StateBackend`](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L774)。它把更新写入图状态的 [`files` 字段](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/backends/state.py#L38-L48)。这适合本次审查的临时材料。要在进程重启后继续工作，还需要持久化检查点并找回原线程；另开一条线程不会自动读到这些文件。

若同一项目的多次审查要复用一份已批准的接口规范，可以把它单独放入跨线程存储。以下接入代码需要安装上文的 SDK。`store` 和 `checkpointer` 由调用方初始化，`scope` 是服务端鉴权后确定的租户和项目标识元组。这份实例只服务该范围。

```python no-run
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend


def build_reviewer(model, store, checkpointer, scope: tuple[str, str]):
    specs = StoreBackend(store=store, namespace=lambda _rt: (*scope, "specs"))
    backend = CompositeBackend(default=StateBackend(), routes={"/specs/": specs})
    return create_deep_agent(model=model, backend=backend, checkpointer=checkpointer)
```

[`CompositeBackend`](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/backends/composite.py#L195-L249)优先匹配最长的目录前缀，去掉匹配部分再转交后端。`/specs/api.json` 交给 `StoreBackend` 时，路径是 `/api.json`；`/specs-old/api.json` 没有命中目录边界，仍由 `StateBackend` 管理。若另一个挂载点也指向同一存储、同一[命名空间](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/backends/store.py#L111-L140)，去掉前缀后相同的路径可能指向同一份数据。

可以用下面的简化模型检查一份挂载表。只考虑已经规范化的文件路径，用“存储范围、后端路径”表示文件身份。给同一份规范加一个 `/approved/` 别名，再把草案单独挂载到 `/specs/drafts/`，三条路径会落到几份数据上？

```python
def file_key(path, project, thread):
    mounts = {"/specs/": "specs", "/approved/": "specs", "/specs/drafts/": "drafts"}
    for prefix in sorted(mounts, key=len, reverse=True):
        if path.startswith(prefix):
            return ("store", project, mounts[prefix]), "/" + path[len(prefix):]
    return ("state", project, thread), path


spec = file_key("/specs/api.json", "A", 1)
assert spec == (("store", "A", "specs"), "/api.json")
assert spec == file_key("/approved/api.json", "A", 2)  # 跨线程、不同别名，仍是同一份
assert spec != file_key("/specs/api.json", "B", 1)
assert file_key("/specs/drafts/api.json", "A", 1) == (("store", "A", "drafts"), "/api.json")
assert file_key("/specs-old/api.json", "A", 1) != file_key("/specs-old/api.json", "A", 2)
```

三个挂载点下的 `api.json` 实际只对应两份数据。因此，只限制通过 `/approved/` 写入，仍可能从 `/specs/` 改掉同一份规范。若规范必须只读，应让存储端拒绝普通审查任务的写入。内置文件工具的[权限检查](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L552-L576)不约束直接访问同一存储的自定义工具。类似地，恢复上周的线程检查点，也不能假设共享规范回到了上周的内容。要求复现审查时，应在任务里记录规范的确切版本。

## 为什么选中了技能，模型却看不到对应的工具

在 Deep Agents 中，技能目录、技能正文和模型本轮可调用的工具分别生成。目录中能查到一项技能，只表明系统发现了它的元数据。要让工具随技能进入模型请求，还要经过文件读取和工具筛选。

```mermaid
flowchart TD
    A[pinned_skills 中的技能名] --> B[从元数据解析 SKILL.md 路径]
    B --> C{文件规则允许直接读取？}
    C -->|拒绝或需要审批| D[跳过本次自动加载]
    C -->|允许| E[下载并检查文件内容]
    E -->|正文有效| F[将技能消息加入上下文]
    F --> G[SkillsMiddleware 解析 include_tools]
    G --> H[ToolSearchMiddleware 筛选延迟加载的工具]
    H --> I[本次模型请求的工具列表]
```

**自动加载不会代替审批。** 把技能名放进 `pinned_skills` 后，[模型调用前的钩子](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/middleware/skills.py#L1337-L1397)在下载前按文件规则筛选路径。需要人工审批的读取可以通过正常的 `read_file` 调用申请；自动加载无法发起审批，因此同样会[跳过该文件并清空本次待加载列表](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/middleware/skills.py#L828-L879)。排查时应核对上下文中是否真的出现了相应技能消息。

**可见性取决于中间件顺序。** `metadata.include_tools` 可以列出预先注册、需要随技能加载的工具。对于由技能中间件管理的专用工具，只有相应的读取或固定加载记录仍在上下文中，模型才能使用它。对于注册在主 Agent 上、标记为延迟加载的工具，技能也能[让它提前出现在请求中](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/middleware/skills.py#L978-L998)。启用客户端工具搜索时，[工厂先装配技能中间件，再装配搜索中间件](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L1065-L1075)。顺序颠倒时，搜索中间件可能已把待发现的工具从请求移除，技能再引用名称也无从匹配。

**子任务要单独检查。** [通用子 Agent](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L965-L972)沿用父级工具搜索。对于[声明式子 Agent](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/graph.py#L831-L870)，自身未配置搜索中间件时，`fork` 和未声明 `tools` 的子任务继承父级搜索；普通隔离子任务显式写出 `tools=[]` 则不会继承。即使继承了搜索，隔离子任务仍需配置自己的技能来源。最后，工具能被发现，并不代表后端允许它访问指定资源。

## 主 Agent 怎样合并审查结论

同步子任务完成时，[返回逻辑](https://github.com/langchain-ai/deepagents/blob/a24a2dd8022bd6a37ed6aab753b13e1b724b0a66/libs/deepagents/deepagents/middleware/subagents.py#L846-L895)把结果封装成一条与原调用 ID 对应的 `ToolMessage`。有结构化结果时优先序列化该结果；普通成功路径会从后向前找到最后一条含有效文本的助手消息。每次搜索和工具输出不会逐条追加到主对话。与此同时，符合条件且发生变化的状态字段也可以通过 `Command.update` 返回。

**面试追问：两项检查都成功，为什么只剩一份报告？**

假设应用另行挂载了可写的共享目录 `/reports/`，两个子任务都把详情写到 `/reports/latest.md`。主 Agent 可能收到两条不同的完成消息，打开文件却只看到最后一次写入的内容。消息关联解决了「谁回答了哪次调用」，没有解决「哪个写入应当保留」。

一种做法是让两个子任务分别生成 `兼容性` 和 `迁移范围` 两份独立产物，以审查批次、子任务和尝试编号区分路径。主 Agent 只合并针对同一对契约版本的结果，确认两份报告都存在后，再由一个写入者更新最终索引。如果流程要求两项检查必做、任何一项缺失都不能发布，应用可把它们定义为显式图节点并设置汇合条件。仅向模型提供 `task` 工具，不能保证每次都按要求分派。

[多 Agent 运行时](../../domains/orchestration/multi-agent-runtime/README.md) · [Harness 对比](README.md) · [项目索引](../README.md)

[对应练习：多个子 Agent 写回共享状态，怎样处理重复、乱序与越权？](../../domains/orchestration/multi-agent-runtime/questions.md#harness-multi-005-多个子-agent-把结果写回共享状态怎么保证重复送达乱序和越权写都不出错)

> 资料核对：2026-12-26。源码依据为 Python 包 `deepagents==0.7.56` 对应的 `a24a2dd8022b`。委派过程以同步 `task` 为例。
