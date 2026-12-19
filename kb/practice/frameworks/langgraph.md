# LangGraph：用状态图编排可暂停、可恢复的任务

LangGraph 把工作流写成一组读取状态、返回局部更新的节点。节点可以调用模型，也可以只执行普通代码。开发者决定哪些步骤能够同时运行、哪些结果必须汇合、遇到什么条件需要等待人工决定。对于包含多条分支和长时间等待的业务流程，这些规则往往比某一轮提示词更值得单独建模。

![LangGraph 把状态图编译成按步调度的运行时，节点读取当前快照，更新合并后才对下一步可见，检查点另行保存](assets/langgraph.svg)

## 先确定什么可以同时发生

审阅一份技术提案时，成本估算和依赖分析都只需要原文，可以并行。最终评审必须同时看到两份结果。如果一个分支失败，不能把“尚未返回”当成“没有风险”。下面的图把汇合条件和人工决定分成两个不同节点。

```mermaid
flowchart LR
    A[读取提案版本] --> B[成本估算]
    A --> C[依赖分析]
    B --> D[汇总两份意见]
    C --> D
    D --> E{人工确认}
    E -->|通过| F[登记结论]
    E -->|退回| G[返回待修改项]
```

在 Python 3.11 及以上环境中安装 `langgraph==1.3.5`。用 [StateGraph](https://github.com/langchain-ai/langgraph/blob/452cf7cd7941c826eac700af27374650198dca13/libs/langgraph/langgraph/graph/state.py#L135) 声明状态类型，调用 `add_node` 注册函数。汇合处写 `builder.add_edge(["cost", "dependencies"], "summarize")`，表示两路都完成才调度汇总。通过 `add_conditional_edges` 将确认结果映射到后继节点。最后调用 `compile(checkpointer=...)` 得到可以执行的图。

把同一个汇总节点分别接在两条独立的边后面，含义就不同了。若两条分支恰好在同一步结束，两个写法可能给出相同结果；给其中一条分支增加一次预处理，单独的边就可能提前触发汇总。测试汇合条件时，故意让分支具有不同的步数。

## 并行节点能读到什么

图编译后由 [Pregel 运行时](https://github.com/langchain-ai/langgraph/blob/452cf7cd7941c826eac700af27374650198dca13/libs/langgraph/langgraph/pregel/main.py#L487-L503) 调度。每个执行步先选出要运行的节点，再执行这些节点，最后把本步的写入合并到状态通道。本步内，成本节点即使很快返回，依赖节点也不能靠读图状态看到这次更新。若依赖分析确实需要新的成本估算，应该在图上建立先后关系。

并发控制还取决于字段的合并方式。普通字段常使用 [LastValue](https://github.com/langchain-ai/langgraph/blob/452cf7cd7941c826eac700af27374650198dca13/libs/langgraph/langgraph/channels/last_value.py#L19) 通道，同一步收到多个值会报错。若两个节点分别写 `cost` 和 `dependencies`，直接使用独立字段即可。若都产生风险条目，可以为字段声明归并函数（reducer），明确两批结果怎样合成一批。

列表拼接可以保留每个结果，却无法区分重复投递和两个独立发现。以下离线示例按“检查项、提案版本”合并。同一项同一版本的不同判断需要复核，不能让后写的值无条件覆盖先前结论。

```python
def merge_findings(left, right):
    merged = dict(left)
    for key, verdict in right.items():
        if key in merged and merged[key] != verdict:
            raise ValueError(key)
        merged[key] = verdict
    return merged

cost = {("cost", "v3"): "通过"}
deps = {("dependencies", "v3"): "需复核"}
assert merge_findings(cost, deps) == merge_findings(deps, cost)
assert merge_findings(cost, cost) == cost
try:
    merge_findings(cost, {("cost", "v3"): "超限"})
except ValueError as exc:
    assert exc.args == (("cost", "v3"),)
else:
    raise AssertionError("同一版本的矛盾判断被覆盖")
```

这里用元组便于展示复合键。接入实际检查点存储前，需确认序列化格式能保留键的类型，或改用两层字符串字典。图状态的合并规则也只约束图内字段，两个节点直接修改同一份外部文件仍会竞争。

## 检查点、待合并写入和外部动作

传入检查点存储后，应用通过 `configurable.thread_id` 找到状态所属的执行历史。需要跨进程恢复时，存储本身必须在进程退出后仍可读取。业务系统还要记录提案版本与线程之间的对应关系，不能让同一个账号的两份提案无意中续接同一份状态。

如果成本分析已成功，依赖分析随后失败，整个执行步尚未完成。已持久化的成功任务写入可以在恢复时由[运行循环](https://github.com/langchain-ai/langgraph/blob/452cf7cd7941c826eac700af27374650198dca13/libs/langgraph/langgraph/pregel/_loop.py#L694-L707)重新应用，避免重算成功分支。能否复用取决于写入是否保存、恢复时任务能否匹配。进程刚发出外部请求就退出，检查点中可能没有任何能证明请求结果的记录。

[持久化时机](https://github.com/langchain-ai/langgraph/blob/452cf7cd7941c826eac700af27374650198dca13/libs/langgraph/langgraph/pregel/main.py#L2855-L2861)也影响恢复成本。`sync` 在下一步开始前等待保存，`async` 允许保存与下一步并行，`exit` 把保存推迟到图退出。选择时应先估算可以容忍多少重算，再衡量等待存储带来的延迟。三种模式都不能把远程业务写入自动纳入检查点事务。

## 人工确认为什么单独设一个节点

确认节点调用 `interrupt(payload)`，向调用方返回需要审阅的信息。审批后，应用在原线程上以 `Command(resume=decision)` 继续。[中断实现与约定](https://github.com/langchain-ai/langgraph/blob/452cf7cd7941c826eac700af27374650198dca13/libs/langgraph/langgraph/types.py#L981-L998)规定恢复会从节点开头重新执行。同一任务内有多个中断时，恢复值按调用顺序对应；如果恢复前后改变了分支条件，顺序也可能变化。

因此，确认节点只读取已保存的意见并请求决定。发送通知、登记结果等操作放在独立节点，用提案版本和操作类型生成稳定业务键。如果审批期间提案从 v3 变为 v4，应重新评审变更内容，不能把 v3 的同意直接用于 v4。

**面试追问：把登记操作移到中断之后，就能保证只登记一次吗？** 这样能避免恢复确认节点时重复执行中断前的动作，却仍然存在“登记已成功，任务结果尚未保存”的窗口。恢复时需按业务键查询登记结果，或由登记服务原子去重。

[开发框架对比](README.md) · [工作流与 Agent](../../domains/runtime/agent-architecture/README.md) · [审批恢复练习](../../domains/runtime/loop-and-harness/questions.md#harness-loop-010-审批暂停后进程重启怎么保证恢复时不重复执行已完成的步骤)

> 资料核对：2026-12-19。Python 包 `langgraph` [1.3.5](https://github.com/langchain-ai/langgraph/releases/tag/1.3.5)，对应提交 `452cf7cd7941`。
