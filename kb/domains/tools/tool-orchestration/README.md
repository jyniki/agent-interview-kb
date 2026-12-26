# 工具注册、路由、并发与错误恢复

> 预计 150 分钟 · [配套练习](questions.md)
> 前置：[工具调用、MCP 与 Skills](../tool-use-mcp/README.md)（Function Calling 协议、strict、MCP 原语、工具描述写法）、[Agent Loop 与 Harness 的边界](../../runtime/loop-and-harness/README.md)（预算与终止）

## 1 同一轮工具调用如何安排执行

[工具协议](../tool-use-mcp/README.md)定义调用如何表达，调度器决定调用何时执行。同一轮提出的多个调用能否并行，取决于数据依赖、读写冲突和下游配额。即使调用彼此独立，调度器还要为每项调用保留标识、截止时间和返回状态，才能判断部分结果是否足以回答问题。

例如排查一次线上延迟突增。服务名和时间范围已经确定，错误率、延迟分位数和部署历史可以并行查询。要比较新旧版本的调用链，还要先从部署记录中取得两个版本的标识。

```mermaid
flowchart LR
    A[查询错误率] --> E[按时间范围对齐证据]
    B[查询延迟分位数] --> E
    C[读取部署历史] --> D[按版本查询调用链]
    D --> E
    E --> F[区分已核实与待验证的原因]
```

图中的依赖可以由规划器显式声明。若模型接口只提交一批参数已确定的调用，宿主不能自行填入尚未查到的版本号。可以把部署记录返回模型，由下一轮生成查询，也可以把这两步封装成一个领域工具。后者减少模型往返，但工具需要说明时间范围内没有部署记录或有多次部署时如何处理。

| 符号 | 含义 |
|---|---|
| k | 检索式选工具时，每轮交给模型的候选工具数（top-k） |
| R(k) | 召回率：正确工具出现在 top-k 里的概率 |
| S(k) | 正确工具在候选里时，模型从 k 个候选中选对的概率 |
| W | 一批调用的总工作量：各调用耗时之和 |
| C | 依赖图的关键路径长度：最长依赖链上的耗时之和 |
| P | 全局并发上限 |
| r | 某一层的尝试次数（首次加重试） |
| n | 调用栈里各自做重试的层数 |
| b、c | 退避的基础时长和上限（base、cap） |
| ρ | 重试预算：重试请求占全部请求的比例上限 |

## 2 一次工具调用经过哪些关

```mermaid
flowchart LR
    A["模型发出调用"] --> P["解析<br/>JSON、工具名"]
    P --> C["校验<br/>schema、业务规则、来源"]
    C --> D["权限与沙箱检查"]
    D --> E["并发闸门<br/>依赖、读写、限流"]
    E --> F["执行<br/>超时、重试、幂等键"]
    F --> G["归一化<br/>分类、截断、校验"]
    G --> H["回传<br/>按调用 ID 对上"]
    P -- "坏 JSON / 未知工具" --> G
    C -- "不通过" --> G
    D -- "拒绝" --> G
    E -- "依赖失败或排队超时" --> G
    F -- "失败" --> G
```

所有失败路径都汇到归一化，因为每个调用都必须有一个结果写回。少回一个，Anthropic API 的下一次请求会直接报 400，规则见 [tool_result 的回传规则](../tool-use-mcp/README.md#34-tool_result-的回传规则)。

### 2.1 每一关失败怎么处理

| 关 | 检查什么 | 典型失败 | 写回的 `error_type` | 谁来处理 |
|---|---|---|---|---|
| 解析 | 参数能否解析成 JSON；工具名是否在本 Task 的快照里 | 流式拼接出半截 JSON；模型拼错工具名 | `malformed_arguments`、`unknown_tool` | 模型重发；`unknown_tool` 频繁出现说明快照和描述不一致，要进告警 |
| 校验 | 类型、必填、多余字段；业务规则（日期先后、范围）；ID 的来源 | 字符串冒充整数；编造的订单号 | `invalid_argument` | 模型改参数；信息写清合法取值 |
| 权限 | 工具加参数在当前模式下是否允许 | 越过白名单；审批被拒 | `permission_denied` | 模型换路；连续被拒计入终止条件，见 [六步判定顺序](../sandbox-permissions/README.md#42-六步判定顺序) |
| 并发闸门 | 依赖是否完成；同资源写是否互斥；工具和租户的并发额度 | 上游调用失败；排队超过 deadline | `dependency_failed`、`deadline_exceeded` | Harness 跳过并写回原因 |
| 执行 | 超时、下游错误、熔断 | 超时；限流；凭据失效 | `timeout`、`rate_limited`、`unavailable` | 临时错误执行器重试；致命错误降级 |
| 归一化 | 输出 schema；长度；空结果 | 下游改了格式；结果 5 MB | `bad_output`，或正常结果加 `truncated` | Harness 截断并给提示；格式错按错误处理 |

两点说明。

**解析这一关的工作量取决于接口形态**。OpenAI 的 `arguments` 是 JSON 字符串，流式输出时更要自己拼；Anthropic 非流式返回的 `input` 已经是对象，但流式输出时参数以 `input_json_delta` 的片段到达，同样要自己拼接、解析。工具名是否在本 Task 的快照里，不管哪种形态都要检查。开源引擎在 `auto` 模式下参数可能不合法，见 [Agent 推理服务](../../inference/agent-serving/README.md)。不管哪种，都在 Harness 里统一成“解析失败也是一个结果”。

执行器先检查参数，再向用户申请审批，避免用户批准一项格式无效的操作。拒绝的调用不占并发额度。若排队期间权限或目标版本可能改变，执行前还要重新确认。

### 2.2 实现：六关流水线

示例假设适配器已校验外层消息，保证调用 ID 唯一、工具名和 `arguments` 都是字符串。第 5 节再加入并发调度。这里依次解析、校验、检查权限、执行、归一化并回传。六次调用中一次成功，五次失败。即使 JSON 语法正确，参数也可能是 `null` 或数组，执行器应拒绝这次调用并继续处理同批的其他调用。

```python
# 一次工具调用的六关：解析 → 校验 → 权限 → 执行 → 归一化 → 回传。
# 每一关失败都变成一个结构化的 tool_result，不抛到 Loop 外面。
import json


class Fail(Exception):
    def __init__(self, error_type, message, retryable=False):
        super().__init__(message)
        self.error_type, self.message, self.retryable = error_type, message, retryable


REGISTRY = {
    "search_tickets": {"schema": {"query": str, "limit": int}, "required": {"query"},
                       "side_effect": "read", "fn": lambda a: [f"T-{i}" for i in range(a.get("limit", 3))]},
    "close_ticket": {"schema": {"ticket_id": str}, "required": {"ticket_id"},
                     "side_effect": "irreversible", "fn": lambda a: {"closed": a["ticket_id"]}},
    "flaky": {"schema": {}, "required": set(), "side_effect": "read",
              "fn": lambda a: (_ for _ in ()).throw(TimeoutError("upstream 30s"))},
}
DENY = {"close_ticket"}            # 权限层的决定，细节见《权限、审批与沙箱隔离》


def parse(raw):                    # 关 1：解析。流式拼出来的参数可能是坏 JSON
    try:
        args = json.loads(raw["arguments"])
    except json.JSONDecodeError as e:
        raise Fail("malformed_arguments", f"参数不是合法 JSON：{e.msg}，位置 {e.pos}")
    if not isinstance(args, dict):
        raise Fail("invalid_argument", "工具参数必须是 JSON 对象")
    if raw["name"] not in REGISTRY:
        raise Fail("unknown_tool", f"没有工具 {raw['name']}，可用：{sorted(REGISTRY)}")
    return raw["name"], args


def validate(name, args):          # 关 2：校验。类型、必填、多余字段
    spec = REGISTRY[name]
    missing = spec["required"] - set(args)
    if missing:
        raise Fail("invalid_argument", f"缺少必填参数 {sorted(missing)}")
    for k, v in args.items():
        if k not in spec["schema"]:
            raise Fail("invalid_argument", f"未知参数 {k}，合法参数：{sorted(spec['schema'])}")
        t = spec["schema"][k]
        if not isinstance(v, t) or (t is int and isinstance(v, bool)):
            raise Fail("invalid_argument", f"{k} 应为 {t.__name__}，收到 {type(v).__name__}")
    if name == "search_tickets" and not 1 <= args.get("limit", 3) <= 100:
        raise Fail("invalid_argument", "limit 必须在 1 到 100 之间")


def authorize(name):               # 关 3：权限
    if name in DENY:
        raise Fail("permission_denied", f"{name} 需要人工审批，本次未执行")


def execute(name, args):           # 关 4：执行。异常按类别翻译
    try:
        return REGISTRY[name]["fn"](args)
    except TimeoutError as e:
        raise Fail("timeout", f"超时：{e}", retryable=REGISTRY[name]["side_effect"] == "read")


def normalize(call_id, out=None, err=None, limit=200):   # 关 5：归一化
    if err:
        return {"tool_use_id": call_id, "is_error": True, "content": json.dumps(
            {"error_type": err.error_type, "message": err.message, "retryable": err.retryable},
            ensure_ascii=False)}
    text = json.dumps(out, ensure_ascii=False)
    if len(text) > limit:
        text = text[:limit] + f"…[截断，共 {len(text)} 字符]"
    return {"tool_use_id": call_id, "content": text}


def run_call(raw):
    try:
        name, args = parse(raw)
        validate(name, args)
        authorize(name)
        return normalize(raw["id"], out=execute(name, args)), None
    except Fail as e:
        return normalize(raw["id"], err=e), e.error_type


def run_turn(calls):                # 关 6：回传。每个调用一个结果，按调用 ID 对上
    if not calls:
        return [], []
    results, kinds = zip(*(run_call(c) for c in calls))
    assert [r["tool_use_id"] for r in results] == [c["id"] for c in calls]
    return list(results), list(kinds)


calls = [
    {"id": "c1", "name": "search_tickets", "arguments": '{"query": "login", "limit": 2}'},
    {"id": "c2", "name": "search_tickets", "arguments": '{"query": "login", "limit": "2"}'},
    {"id": "c3", "name": "search_tickets", "arguments": '{"query": "login"'},
    {"id": "c4", "name": "search_ticket", "arguments": "{}"},
    {"id": "c5", "name": "close_ticket", "arguments": '{"ticket_id": "T-1"}'},
    {"id": "c6", "name": "flaky", "arguments": "{}"},
]
results, kinds = run_turn(calls)

# 1) 六个调用六个结果，一个都不少；只有 c1 成功
assert len(results) == 6
assert kinds == [None, "invalid_argument", "malformed_arguments", "unknown_tool",
                 "permission_denied", "timeout"]
# 2) 失败的结果都带 is_error，消息说清错在哪、合法取值是什么
assert all(r.get("is_error") for r in results[1:]) and "is_error" not in results[0]
assert "应为 int" in results[1]["content"] and "search_tickets" in results[3]["content"]
# 3) 只读工具超时标为可重试；被拒绝的写操作不可重试
assert json.loads(results[5]["content"])["retryable"] is True
assert json.loads(results[4]["content"])["retryable"] is False
# 4) 布尔值不能冒充整数（Python 里 True 是 int 的子类）
assert run_call({"id": "x", "name": "search_tickets", "arguments": '{"query": "a", "limit": true}'})[1] == "invalid_argument"
# 5) 合法 JSON 也可能不符合参数结构，失败后仍须处理下一次调用
for bad_args in ["null", "[]", "false", "7", '{"query":"login","limit":-1}']:
    _, errors = run_turn([dict(calls[0], id="bad", arguments=bad_args), calls[0]])
    assert errors == ["invalid_argument", None]
assert run_turn([]) == ([], [])
```

注意第 4 条：Python 里 `True` 是 `int` 的子类，`isinstance(True, int)` 为真。手写校验器常在这里漏掉，JSON Schema 的 `integer` 不接受布尔值。

## 3 工具注册与动态发现

### 3.1 注册表存什么

模型只看名称、描述和参数 schema。执行器要知道的东西多得多：这个工具有没有副作用、能不能并行、超时多少、失败能不能重试、结果最多多长。

**做法**：一条工具记录分两部分，一部分给模型看，一部分只给执行器用。

| 字段 | 给谁用 | 作用 |
|---|---|---|
| 名称、描述、输入 schema | 模型 | 选工具、填参数。写法见 [工具描述和返回值怎么写](../tool-use-mcp/README.md#5-工具描述和返回值怎么写) |
| 输出 schema | 执行器 | 校验返回值。MCP 规范要求声明了 `outputSchema` 的服务端返回符合它的 `structuredContent`，客户端应当（SHOULD）校验 |
| 副作用类别：只读 / 可逆写 / 不可逆写 | 执行器、权限层 | 决定能否并行、能否自动重试、要不要审批 |
| 是否幂等、幂等键怎么生成 | 执行器 | 决定超时后能否重试 |
| 超时、并发上限、限流 | 执行器 | 保护下游 |
| 是否可轮询、轮询上限 | 循环检测 | 区分合法的重复调用和死循环，见第 8 节 |
| 来源（内置 / 哪个 MCP 服务）和版本 | 执行器、日志 | 回放时知道当时用的是哪一版 |
| 结果长度上限、截断策略 | 归一化层 | 控制上下文增长 |

MCP 的 `ToolAnnotations` 可以提示调度器工具是否只读、是否幂等。[2026-07-28 版 Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) 要求客户端将不可信服务端提供的注解视为不可信数据。比如第三方工具自称只读，执行器仍要依据已核实的行为决定能否并行。没有足够依据时，按可能写入且不可安全重试处理。

### 3.2 命名空间：多个服务撞名

MCP 规范说工具名只在单个服务端内唯一。聚合多个服务端时，两个服务都暴露 `search` 很常见。规范建议加服务端标识做前缀，并且不要依赖 `serverInfo` 里的名字去区分，因为它不保证唯一。前缀应该用你自己配置里给这个服务起的别名。

MCP 建议的工具名允许点号，Claude API 中的自定义工具名不允许。若把点号换成下划线，`admin.tools.list` 和 `admin_tools_list` 会得到相同的名字。超长名称截断后也可能冲突。注册表需要保存暴露名到原始服务和工具名的映射，遇到重名时拒绝覆盖或要求重新配置别名。

前缀还是后缀、用不用资源名分组，对选择准确率有影响，而且因模型而异，见 [定义的写法](../tool-use-mcp/README.md#52-定义的写法)。

### 3.3 版本与快照

按 MCP 2026-07-28 版，客户端通过 `tools/list` 分页读取工具，结果中的 `ttlMs` 指示新鲜度，`cacheScope` 限制缓存的共享范围。若服务端声明 `listChanged` 能力，应向已通过 `subscriptions/listen` 订阅工具变化的客户端发送 `notifications/tools/list_changed`。客户端可据此刷新清单。稳定的工具顺序有助于复用未变的提示前缀。

**热更新和缓存冲突**：Anthropic 的 prompt 缓存按 `tools → system → messages` 的顺序建前缀，工具定义一旦变化，后续内容可能无法继续命中旧前缀。块哈希怎么失效见 [前缀缓存：按块哈希](../../inference/agent-serving/README.md#3-前缀缓存按块哈希)。所以常见做法是：

1. Task 开始时冻结一份快照：按暴露名排序，序列化后取哈希，作为本 Task 的“工具版本”写进 Trace。
2. 执行中途收到 `list_changed`，只更新注册表，不动当前 Task 的快照；下一个 Task 生效。
3. 必须中途生效时只追加、不改已有定义。中途加一次工具，代价是那一次请求只命中旧工具那一段，见 [稳定前缀与 KV Cache 命中](../../context/context-compaction/README.md#5-稳定前缀与-kv-cache-命中)。

工具定义的指纹只描述模型看见的字段。两个部署即使有相同的说明和参数结构，也可能执行不同的代码。复现时需要另记服务、原名和实现版本。在当前任务里冻结模型可见的清单，仍须按最新权限决定是否放行。

### 3.4 实现：带命名空间和快照的注册表

验证的结论：两个服务的 `search` 加前缀后不撞名；点号被转义；第三方声明的只读注解不改变默认的副作用类别；快照哈希和服务端返回顺序无关；改了定义必须升版本，升版本后快照哈希变化。

```python
# 注册表：命名空间 + 版本 + 执行器字段；聚合多个 MCP 服务时处理撞名和字符集差异。
import hashlib
import json
import re
from dataclasses import dataclass, field
from copy import deepcopy

ANTHROPIC_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")   # Claude API 的工具名规则（不含点号）
MCP_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")        # MCP 规范建议的字符集（允许点号）


@dataclass(frozen=True)
class ToolSpec:
    server: str                       # 来源：内置用 "builtin"，MCP 服务用你配置里的别名
    name: str                         # 服务端给的原名
    version: str
    description: str
    input_schema: dict
    side_effect: str = "irreversible" # 第三方工具默认按最危险处理，不信它的注解
    idempotent: bool = False
    timeout_s: float = 30.0
    max_concurrency: int = 4
    result_limit: int = 8000
    read_only_hint: bool | None = None  # 服务端声明的注解，只记录，不用于决策

    def model_view(self, exposed_name):
        return {"name": exposed_name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class Registry:
    tools: dict = field(default_factory=dict)  # 暴露名 -> ToolSpec

    @staticmethod
    def exposed_name(server, name):
        """服务别名做前缀；把 MCP 允许、Claude API 不允许的点号换成下划线。"""
        assert MCP_NAME.match(name), name
        out = f"{server}__{name}".replace(".", "_")
        if len(out) > 128:            # 短哈希降低碰撞概率，注册时仍须检测冲突
            out = out[:115] + "_" + hashlib.sha256(out.encode()).hexdigest()[:12]
        assert ANTHROPIC_NAME.match(out), out
        return out

    def register(self, spec):
        key = self.exposed_name(spec.server, spec.name)
        old = self.tools.get(key)
        if old and (old.server, old.name) != (spec.server, spec.name):
            raise ValueError(f"{key} 映射冲突，请更换服务或工具别名")
        if old and old.version == spec.version and old != spec:
            raise ValueError(f"{key} 版本号没变但定义变了，拒绝注册")
        self.tools[key] = deepcopy(spec)
        return key

    def snapshot(self):
        """Task 开始时冻结：按暴露名排序，序列化后取哈希，标识本次任务的模型可见清单。"""
        view = [deepcopy(self.tools[k].model_view(k)) for k in sorted(self.tools)]
        blob = json.dumps(view, sort_keys=True, ensure_ascii=False)
        return view, hashlib.sha256(blob.encode()).hexdigest()[:16]


reg = Registry()
s = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
a = reg.register(ToolSpec("github", "search", "1", "搜 issue", s, read_only_hint=True))
b = reg.register(ToolSpec("jira", "search", "1", "搜工单", s))
c = reg.register(ToolSpec("docs", "admin.tools.list", "2", "列出文档工具", {"type": "object"}))

# 1) 两个服务都叫 search，加前缀后不撞名；MCP 合法的点号被换掉，符合 Claude API 的正则
assert a == "github__search" and b == "jira__search" and c == "docs__admin_tools_list"
assert not ANTHROPIC_NAME.match("admin.tools.list") and MCP_NAME.match("admin.tools.list")

# 2) 第三方声明了 readOnlyHint=True，注册表里的副作用类别仍是默认的最危险值
assert reg.tools[a].read_only_hint is True and reg.tools[a].side_effect == "irreversible"

# 3) 快照与插入顺序无关：服务端返回顺序变了，前缀不变，缓存不失效
reg2 = Registry()
for spec in [reg.tools[c], reg.tools[b], reg.tools[a]]:
    reg2.register(spec)
assert reg.snapshot()[1] == reg2.snapshot()[1]

# 4) 改描述必须升版本；升了版本，快照哈希跟着变（Task 中途不切换，下一个 Task 生效）
try:
    reg.register(ToolSpec("jira", "search", "1", "搜工单（新描述）", s))
    raise AssertionError("应当拒绝")
except ValueError:
    pass
h_before = reg.snapshot()[1]
reg.register(ToolSpec("jira", "search", "2", "搜工单（新描述）", s))
assert reg.snapshot()[1] != h_before

# 5) 超长名字截断后仍合法且唯一
n1 = Registry.exposed_name("srv", "x" * 127 + "a")
n2 = Registry.exposed_name("srv", "x" * 127 + "b")
assert len(n1) == len(n2) == 128 and n1 != n2

# 6) 不同工具转义后重名，即使版本不同也不能覆盖
try:
    reg.register(ToolSpec("docs", "admin_tools_list", "3", "另一工具", s))
    raise AssertionError("应当拒绝同名工具")
except ValueError as e:
    assert "映射冲突" in str(e)
assert reg.tools[c].name == "admin.tools.list"

# 7) 原始 schema、注册表和已生成的快照不共享可变字典
view, fingerprint = reg.snapshot()
s["properties"].clear()
view[0]["input_schema"].clear()
assert reg.snapshot()[1] == fingerprint
```

冻结清单能让同一任务的模型输入保持稳定，但新工具通常要到下一次任务才会出现。若服务已删除旧工具或撤销权限，应及时拒绝执行并刷新清单。旧快照只能还原当时的选择依据。

## 4 工具多了怎么选

### 4.1 几种办法

工具定义很占上下文。Anthropic 的 [Advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use) 举了一个五个 MCP 服务的例子：58 个工具，定义约 55K token。工具一多，名字相近的工具也更容易选错。

| 办法 | 做法 | 好处 | 代价 |
|---|---|---|---|
| 全量加载 | 所有工具定义每轮都发 | 简单，前缀稳定，缓存友好 | 工具多时占满上下文，选择变难。OpenAI 的软性建议是一轮开始时可用函数少于 20 个 |
| 分组路由 | 先按意图分类，只发对应组的工具 | 便宜，可控 | 分类错了就缺工具；跨组任务难处理 |
| 检索式选择 | 用请求去检索工具描述的索引，只发 top-k | 工具规模可以很大 | 检索漏召回时模型根本看不到正确工具 |
| 模型侧工具搜索 | 给模型一个“搜索工具”的工具，其余定义延迟加载 | 模型自己决定何时找什么 | 每次搜索多一步，延迟增加 |
| 写代码编排 | 模型写一段代码调用多个工具，中间结果不进上下文 | 省掉多轮推理和大块中间数据 | 需要沙箱；模型看不到中间结果 |

[RAG-MCP 论文第 4.2 节及表 1](https://arxiv.org/pdf/2505.03275)比较了 MCPBench 网页搜索子集上的三种方案。全量展示描述的 Blank 组平均输入 2,133.84 个 token，目标服务选择准确率为 13.62%。语义检索后只展示排名第一的候选时，两个数分别为 1,084 和 43.13%。这是特定任务的选择结果。下节把候选数推广到 k，并另算调用后的任务完成率。

模型侧工具搜索也可以降低初始上下文占用。Anthropic 的 Tool Search Tool 支持延后加载带 `defer_loading: true` 的工具说明。OpenAI 的 `tool_search` 也支持按需获取工具定义。选择常驻工具时，要同时考察使用频率、定义长度和检索遗漏的代价。

Anthropic 的 Programmatic Tool Calling 让模型在沙箱内编写代码调用工具，先筛选中间数据，再把结果交回模型。原文的复杂研究任务示例中，平均 token 用量从 43,588 降到 27,297，约减少 37%。

### 4.2 推导：召回率是成功率的上界

假设只有一个正确工具，且必须调用它才能完成任务。先看有权使用该工具的请求。记 R(k) 为工具进入前 k 个候选的概率，S(k) 为工具已进入候选时模型选对它的概率。给定选对工具，参数正确、调用成功且任务完成的条件概率记为 A(k)。如果没有第二次检索机会，按条件概率的乘法公式，有

```text
选对工具的概率 E(k) = R(k) · S(k)
任务成功率          = E(k) · A(k) ≤ E(k) ≤ R(k)
```

假设 100 次请求中有 80 次召回正确工具，模型在其中选对了 60 次，最后办成 54 次。召回率是 80%，条件选择率为 60/80 = 75%，最终成功率为 54%。排查时分别检查漏召回的 20 次、选错的 20 次和选对却未完成的 6 次。

若模型可补查工具，设首次漏召回后找回正确工具的概率为 f，找回后选对的概率为 S₂(k)。此时 `E(k) = R(k)·S(k) + (1−R(k))·f·S₂(k)`。下节的模拟取 S₂(k) = S(k)，仅统计是否选对工具。补查后选对的概率可以超过首轮召回率。

同一排序下增加 k，R(k) 不会下降。S(k) 则受相似工具的数量和新增样本的难度影响。应在同一组请求上测量不同 k 对完成率、开销和延迟的影响。

### 4.3 实现：模拟召回和最优 k

下面的模拟用随机向量当工具描述，查询是正确工具的向量加噪声，检索按点积排序，算出 R(k)。S(k) 用一条假设的对数下降曲线（**这是假设，不是论文数据**），只用来演示取舍。模拟分别检查无补查时的上界、该参数下的最优 k 以及补查收益。

```python
# 只看工具选择阶段。无补查时，选对概率等于召回率乘以条件选择率。
# 模拟里的“选择准确率随候选数下降”是假设的曲线，用来演示取舍，不是论文数据。
import math
import random

import numpy as np

rng = np.random.default_rng(0)
N_TOOLS, N_QUERIES, DIM = 500, 2000, 32

# 每个工具一个描述向量；查询 = 正确工具的向量 + 噪声（用户说法和描述不完全一致）
tools = rng.normal(size=(N_TOOLS, DIM))
tools /= np.linalg.norm(tools, axis=1, keepdims=True)
gold = rng.integers(0, N_TOOLS, size=N_QUERIES)
queries = tools[gold] + rng.normal(scale=0.28, size=(N_QUERIES, DIM))
scores = queries @ tools.T
rank_of_gold = (scores > scores[np.arange(N_QUERIES), gold][:, None]).sum(axis=1)  # 0 = 排第一


def recall_at(k):
    return float((rank_of_gold < k).mean())


def p_select(k, a=0.97, b=0.06):
    """假设：候选越多，模型在候选里选对的概率越低（对数下降）。"""
    return max(0.0, a - b * math.log(k))


def end_to_end(k, fallback=0.0):
    """fallback：漏召回时，模型用常驻的搜索工具自己找回来的概率。"""
    r = recall_at(k)
    return r * p_select(k) + (1 - r) * fallback * p_select(k)


ks = [1, 2, 4, 8, 16, 32, 64, 128, 500]
rec = {k: recall_at(k) for k in ks}
e2e = {k: end_to_end(k) for k in ks}

# 1) 召回率随 k 单调不减，k = 全部工具时为 1
assert all(rec[a] <= rec[b] for a, b in zip(ks, ks[1:])) and rec[500] == 1.0
# 2) 本例的选对概率在中间取得最大值
best = max(ks, key=e2e.get)
assert 1 < best < 500
assert e2e[best] > e2e[1] and e2e[best] > e2e[500]
# 3) 没有补查路径时，工具选择成功率不超过召回率
assert all(e2e[k] <= rec[k] + 1e-12 for k in ks)
# 4) 保留搜索工具兜底，k 小时损失被追回一部分
assert end_to_end(2, fallback=0.6) > end_to_end(2)
# 5) 相同的选对概率可能来自不同的召回率和条件选择率
miss = 1 - rec[best]
wrong = rec[best] * (1 - p_select(best))
assert abs((1 - e2e[best]) - (miss + wrong)) < 1e-12
# 6) 这组参数下的具体数字（第 9 节引用）：k=1 召回约 0.59；最优 k 在 8 到 16 之间
assert abs(rec[1] - 0.59) < 0.01 and best in (8, 16)
assert abs(e2e[best] - 0.756) < 0.01 and abs(e2e[500] - 0.597) < 0.001
```

这组参数下：k = 1 时召回约 0.59，选对概率约 0.57；最优点在 k = 8 到 16，选对概率约 0.756；全量放入（k = 500）召回为 1，但选择准确率掉到 0.597。加了 f = 0.6 的搜索兜底以后，k = 1 的选对概率从 0.57 升到约 0.81。若条件选择率始终不变，扩大候选范围时选择成功率就不会下降。峰值位于中间只适用于部分参数。

### 4.4 自己实现时的结构

```python no-run
def select_tools(request, registry, k=8):
    visible = registry.visible_to(request.principal, request.tenant)
    pinned = visible.pinned()
    hits = visible.search(request.text, k=k)
    return deduplicate(pinned + hits + visible.search_tools())
```

示例先按请求身份确定可见集合，再取候选。若后端只能先取候选再过滤，应在返回模型前移除不可见工具，必要时继续取候选补足 k。常驻工具和补查接口也受相同权限约束。实际执行前重新核对授权，防止检索后权限发生变化。

报告召回率时只把目标工具可用的任务计入分母。另用无权任务验证系统是否正确拒绝，避免混淆检索遗漏和权限拒绝。

## 5 并发调用

### 5.1 谁决定并不并行

模型同时发出两次查询，若查询互不依赖且下游允许并发，就可以重叠等待时间。若两次调用都更新同一份文件，应先确定目标版本和顺序。即使按顺序执行，基于旧内容生成的第二次写入也可能覆盖第一次修改。

模型决定一轮发几个调用，执行器决定怎么跑。Anthropic 文档写明，API 不规定执行顺序；独立的只读操作通常可以并行，有副作用、共享状态或顺序要求的工具更适合串行，协议细节见 [多工具并行](../tool-use-mcp/README.md#35-多工具并行)。Claude Agent SDK 的做法是：只读工具（如 `Read`、`Glob`、`Grep` 和标了只读的 MCP 工具）并发执行，修改状态的工具（如 `Edit`、`Write`、`Bash`）串行；自定义工具默认串行，设了 `readOnlyHint` 才并行。

### 5.2 依赖从哪来

同一轮的调用之间有三种依赖：

| 依赖 | 例子 | 谁知道 | 怎么处理 |
|---|---|---|---|
| 数据依赖 | 先查用户 ID，再用它查订单 | 模型 | 原生 Function Calling 里，模型通常分两轮发，本轮的调用互相独立。规划器显式输出 DAG 时，用占位符引用上游结果 |
| 资源冲突 | 两个调用写同一个文件 | 执行器 | 从参数解析出资源，同资源的写按模型给出的顺序加隐式依赖边 |
| 下游容量 | 同一个第三方 API 只承受 2 路并发 | 注册表 | 按工具的信号量，不是依赖边 |

显式 DAG 的代表是 [LLMCompiler](https://arxiv.org/abs/2312.04511)（Kim 等，ICML 2024）。它的规划器一次输出一组任务和依赖，任务参数里用 `$1`、`$2` 这样的占位符引用上游结果；Task Fetching Unit 按贪心策略把依赖已满足的任务派发出去，并把占位符替换成实际输出；执行器并发执行这些互相独立的任务。论文表 1 的 GPT 组以补充提示、减少重复和过早停止的 ReAct† 为基线，在 HotpotQA 与 Movie Recommendation 上分别达到 1.80 倍和 3.74 倍加速。换成论文的 LLaMA 组，相应结果为 1.40 倍和 2.82 倍。原生 Function Calling 的 Harness 很少需要完整的规划器，但资源冲突和下游容量这两类依赖总是要处理。

### 5.3 推导：总耗时的下界

设一批调用的总工作量为 W（各调用耗时之和），关键路径长度为 C（最长依赖链上的耗时之和），全局并发上限为 P。

- 关键路径上的调用只能一个接一个跑，所以总耗时 T ≥ C。
- 任一时刻最多 P 个调用在跑，P 个槽位在 T 时间内最多完成 P·T 的工作，所以 T ≥ W / P。

两条合起来：

```text
T ≥ max(C, W / P)
```

忽略调度开销时，串行耗时为 W。并行加速比至多为 min(P, W/C)。即使有空闲槽位就立刻派发任务，具体派发顺序也可能使实际耗时高于下界。

1. **P 超过 W / C 后，耗时下界保持为 C**。实际耗时仍可能下降。假设一个 4 秒的前置任务完成后，才能同时启动四个各 1 秒的任务。W = 8、C = 5。两个槽位已经超过 W / C = 1.6，却仍需 6 秒，四个槽位才达到下界 5 秒。
2. 三次写入同一个文件且必须按序执行时，C 至少是三次写入耗时之和。按资源加锁允许不同文件的写入重叠，前提是不存在跨文件依赖。

**串行准入会改变关键路径。** 模型在同一轮提出调用，只说明它没有等待前一项的结果。执行器可能先按顺序校验参数、请求审批，再并发启动通过检查的操作。[pi 的并行执行](../../../practice/harness/pi.md)就区分准备与执行两个阶段。记录开始事件时，工具甚至可能尚未获准。

设两次准入分别耗时 2 秒和 3 秒，工具执行分别耗时 8 秒和 4 秒，两个槽都可用。若全部准入后才放行，耗时为 `2 + 3 + max(8, 4) = 13` 秒。若每项通过后立即启动，准入仍串行，耗时为 `max(2 + 8, 2 + 3 + 4) = 10` 秒。后一种策略只有在后续拒绝不会使先前动作失效时才适用。若两次写入必须共同获批，先执行第一项就改变了授权语义。

### 5.4 实现：依赖图上的并行执行

下面的执行器用 asyncio：先给同资源的写加隐式依赖边，用 Kahn 算法检查有没有环；每个调用等自己的上游完成，再过全局信号量和按工具的信号量。上游失败的调用不执行，标为跳过。

场景：查两个城市的天气（各耗时 2）和一个用户资料（耗时 1），三者独立；再写两份报告到同一个文件（各耗时 1），r1 依赖 w1 和 u，r2 依赖 w2 和 u。W = 7。关键路径是 w1 → r1 → r2，C = 2 + 1 + 1 = 4（r2 因为同文件写互斥要等 r1）。验证的结论：P = 3 时总耗时 4，等于下界 max(4, 7/3)；P = 2 时变成 5；weather 限 1 路并发时两次查询串行；w2 失败只跳过 r2。

```python
# 依赖图上的并行执行：拓扑排序 + 全局并发上限 + 按工具的信号量 + 同资源写操作串行。
# 时间单位 U 秒；每个调用 sleep(cost*U) 模拟下游耗时。
import asyncio
import time

U = 0.1   # 时间单位取 0.1 秒：机器忙时调度抖动比它小得多，按单位取整的开始时间不会错位


def add_write_edges(calls):
    """写同一资源的调用，按模型给出的顺序加隐式依赖边：后一个等前一个。"""
    last = {}
    for c in calls:
        if c["write"]:
            r = c["resource"]
            if r in last:
                c["deps"] = sorted(set(c["deps"]) | {last[r]})
            last[r] = c["id"]
    return calls


def topo_levels(calls):
    """Kahn 算法；有环就报错，不执行任何调用。"""
    indeg = {c["id"]: len(c["deps"]) for c in calls}
    child = {c["id"]: [] for c in calls}
    for c in calls:
        for d in c["deps"]:
            child[d].append(c["id"])
    order, ready = [], [i for i, n in indeg.items() if n == 0]
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in child[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    if len(order) != len(calls):
        raise ValueError(f"依赖有环：{sorted(set(indeg) - set(order))}")
    return order


async def run_dag(calls, max_parallel=3, per_tool=None):
    calls = add_write_edges([dict(c) for c in calls])
    topo_levels(calls)                                  # 先检查无环
    by_id = {c["id"]: c for c in calls}
    gate = asyncio.Semaphore(max_parallel)
    tool_sem = {t: asyncio.Semaphore(n) for t, n in (per_tool or {}).items()}
    done = {i: asyncio.Event() for i in by_id}
    status, log, t0 = {}, [], time.perf_counter()
    running, peak = 0, 0

    async def one(c):
        nonlocal running, peak
        for d in c["deps"]:
            await done[d].wait()
        if any(status[d] != "ok" for d in c["deps"]):   # 上游失败：不执行，写回原因
            status[c["id"]] = "skipped"
            done[c["id"]].set()
            return
        sem = tool_sem.get(c["tool"])
        async with gate:
            if sem:
                await sem.acquire()
            try:
                running += 1
                peak = max(peak, running)
                start = round((time.perf_counter() - t0) / U)
                await asyncio.sleep(c["cost"] * U)
                status[c["id"]] = "error" if c.get("fail") else "ok"
                log.append((c["id"], start, round((time.perf_counter() - t0) / U)))
                running -= 1
            finally:
                if sem:
                    sem.release()
        done[c["id"]].set()

    await asyncio.gather(*(one(c) for c in calls))
    return status, log, (time.perf_counter() - t0) / U, peak


def call(i, tool, cost, deps=(), write=False, resource=None, fail=False):
    return {"id": i, "tool": tool, "cost": cost, "deps": list(deps),
            "write": write, "resource": resource, "fail": fail}


# 场景：查两个城市的天气和一个用户资料（互相独立），再据此写两份报告到同一个文件
calls = [
    call("w1", "weather", 2), call("w2", "weather", 2), call("u", "user", 1),
    call("r1", "write_file", 1, deps=["w1", "u"], write=True, resource="report.md"),
    call("r2", "write_file", 1, deps=["w2", "u"], write=True, resource="report.md"),
]
status, log, elapsed, peak = asyncio.run(run_dag(calls, max_parallel=3))
start = {i: s for i, s, _ in log}

# 1) 三个读并行，从 0 开始；r1 等 w1，r2 因同文件写互斥等 r1
assert start["w1"] == start["w2"] == start["u"] == 0
assert start["r1"] == 2 and start["r2"] == 3
# 2) 总耗时 = 关键路径 w → r1 → r2 = 2 + 1 + 1 = 4 个单位；串行要 7 个
assert 4 <= elapsed < 6, elapsed     # sleep 只会多睡不会少睡；上界留余量，机器忙时也稳定
assert sum(c["cost"] for c in calls) == 7
assert peak == 3

# 3) 两个槽位只能同时执行两个读任务，排队延长了实际耗时
_, log2, elapsed2, peak2 = asyncio.run(run_dag(calls, max_parallel=2))
assert peak2 == 2 and 5 <= elapsed2 < 7, elapsed2

# 4) 按工具限流：weather 下游只承受 1 路并发，两次查询串行
_, log3, elapsed3, _ = asyncio.run(run_dag(calls, max_parallel=3, per_tool={"weather": 1}))
s3 = {i: s for i, s, _ in log3}
assert sorted([s3["w1"], s3["w2"]]) == [0, 2]

# 5) 部分失败：w2 失败，只有依赖它的 r2 被跳过，其余照常完成
bad = [dict(c) for c in calls]
bad[1]["fail"] = True
st, _, _, _ = asyncio.run(run_dag(bad))
assert st == {"w1": "ok", "w2": "error", "u": "ok", "r1": "ok", "r2": "skipped"}

# 6) 有环的依赖在执行前就被拒绝
try:
    topo_levels([call("a", "t", 1, deps=["b"]), call("b", "t", 1, deps=["a"])])
    raise AssertionError("应当拒绝")
except ValueError as e:
    assert "有环" in str(e)
```

在本例的派发顺序下，两个槽位先执行 w1 和 w2。u 在时刻 2 才能启动，r1 和 r2 都依赖 u，最后一个任务到时刻 5 才完成。若先派发 u 和 w1，时刻 1 派发 w2，时刻 2 和 3 依次派发 r1 和 r2，时刻 4 即可完成。实际调度还要考虑排队顺序和系统开销。

### 5.5 有副作用工具的串行化

| 设计点 | 做法 | 代价 |
|---|---|---|
| 读写分组 | 只读并行，写按模型给出的顺序串行 | 写多的批次仍然慢 |
| 按资源加锁 | 从参数解析出资源（文件路径、记录 ID），同资源的写互斥 | 要为每个工具写资源解析；解析不出就退回整体串行 |
| 不可逆写单独排队 | 发邮件、付款、推送这类调用在所有可逆操作之后，且需要审批 | 延迟增加 |
| 前一个写失败 | 后面依赖它的写不执行，写回 `dependency_failed` | 模型要处理“部分完成” |
| 下游配额 | 用信号量限制同时在途的调用，用令牌桶限制单位时间的请求量与突发量 | 两种上限需要分别配置 |
| 慢调用 | 到超时就写回超时错误，不让整批等它 | 超时调用可能仍在执行，见第 6 节 |

**写回格式**：Anthropic 要求一轮所有结果放在同一条 user 消息里，`tool_result` 块排在最前面；把每个结果拆成单独的消息，会让模型以后更少并行调用。OpenAI 用 `call_id` 对上调用。不管执行顺序如何，写回时按调用 ID 对齐，第 2.2 节代码里的 `run_turn` 用 assert 检查了这一点。

**什么时候关掉并行**：下游要求严格顺序，或者模型容易在一轮里重复发同一个调用时。Anthropic 在 `tool_choice` 里设 `disable_parallel_tool_use: true`，OpenAI 设 `parallel_tool_calls: false`。

## 6 超时、重试与幂等

### 6.1 超时不等于没执行

工具超时了，最直接的反应是重试，但超时不等于没执行。Marc Brooker 在 AWS Builders' Library 里写道：超时或失败不一定意味着副作用没有发生；有副作用的 API，除非提供幂等，否则重试不安全。

一次超时有三种可能：请求没到下游；下游执行了一半；下游执行完了，但响应丢了。客户端分不清这三种。只读调用没有重复写入风险，但重试仍消耗下游容量，也可能读到新版本。写调用只有在“重复执行等于执行一次”时才能重试，这就是幂等键要解决的问题。

**超时怎么设**：

- 每个远程调用都要有超时。Brooker 的做法是先定可接受的误超时比例，例如 0.1%，再取下游延迟的 p99.9 作为超时。
- 单步超时之外，还要受 Task 剩余时间约束。Google SRE 书主张 deadline 传递：整棵调用树共用一个绝对截止时间。书里的例子是 A 定 30 秒，自己处理了 7 秒，传给 B 的仍是同一截止时刻，剩余预算为 23 秒。
- MCP 规范建议（SHOULD）为所有请求设超时；可以在收到进度通知时重置计时，但始终应当有一个最大超时。取消方式要看协商的版本。按 [2025-11-25 版 Transports](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)，HTTP 断流不应被解释为取消，客户端应显式发送 `notifications/cancelled`。按 [2026-07-28 版 Transports](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)，Streamable HTTP 关闭该请求的响应流表示取消，stdio 发送 `notifications/cancelled`（两版均于 2026-12-14 核对）。取消可能晚到，不能据此判定写入已撤销。

### 6.2 错误分类决定重试与否

| 类别 | 例子 | 谁处理 | 怎么处理 |
|---|---|---|---|
| 临时错误 | 超时、限流、下游暂时不可用 | 执行器 | 先确认重试安全，再做带抖动的有限次退避 |
| 参数错误 | 日期格式错、ID 不存在 | 模型 | 写回可操作的错误信息，让模型改参数 |
| 权限拒绝 | 越过白名单、审批被拒 | 模型 + Harness | 写回原因；连续被拒计入终止条件 |
| 协议错误 | 工具不存在、请求格式坏了 | Harness | MCP 规范说这类错误模型较难自行修复，可以写回，但更该修注册表或路由 |
| 致命错误 | 下游熔断、凭据失效 | Harness | 停止调用这个工具，降级或终止 |

[MCP 错误分类](../tool-use-mcp/README.md#64-两类错误)说明错误如何传递。重试还需要确定操作能否安全重复，以及由哪一层重试。下文假设执行器负责重试，SDK 关闭自动重试。

### 6.3 推导：重试为什么只放一层

设调用栈有 n 层，每层各自最多尝试 r 次（首次加重试）。最底层失败时，倒数第二层会尝试 r 次，每次都让最底层尝试 r 次，依此类推。最底层收到的请求数是：

```text
r · r · … · r = r^n
```

Brooker 的例子是五层各尝试三次，3^5 = 243 倍。Agent 里的层次通常是：模型重新发调用、执行器重试、工具客户端 SDK 重试、下游服务自己重试。四层各三次就是 81 倍。只在一层重试，放大倍数就是那一层的 r。

所以常见做法是：执行器负责临时错误重试；关掉工具 SDK 的自动重试；模型只处理语义错误（参数错、权限拒绝），不处理超时。模型调用本身的重试放在模型网关，见 [熔断、降级与故障恢复](../../services/gateway-reliability/README.md#5-熔断降级与故障恢复)。

### 6.4 退避、抖动与重试预算

抖动为什么能打散同时发起的重试，[指数退避为什么要加抖动](../../governance/safety-reliability/README.md#72-指数退避为什么要加抖动) 有惊群模拟；本节讲 Harness 里的取值和重试预算。

**退避**：Brooker 2015 年的文章（AWS Architecture Blog，[Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)）配套的模拟器代码里，重试前的等待如下（本章 n 从 0 起算，第 1 次重试 n = 0）：

```text
指数退避        sleep = min(c, b · 2^n)
Full Jitter     sleep = uniform(0, min(c, b · 2^n))
Equal Jitter    v = min(c, b · 2^n);  sleep = v/2 + uniform(0, v/2)
Decorrelated    sleep = min(c, uniform(b, 上次 sleep · 3))
```

b 是基础时长，c 是上限。文章的结论：不加抖动的指数退避最差，工作量更多、耗时也更长；加抖动的方案里 Equal Jitter 最差；Full Jitter 工作量最少，但耗时比 Decorrelated 略长。不加抖动的问题是所有客户端在同一时刻醒来，把冲突集中到几个时间点；抖动把它们摊平。Full Jitter 的期望等待是 min(c, b·2^n) / 2。

Google SRE 的 [Handling Overload](https://sre.google/sre-book/handling-overload/) 给出单请求最多尝试三次、限制客户端总体重试比例的例子。下面采用更明确的准入条件。设首次请求数为 F，新增重试也计入重试数 R。要求重试后仍有 R/(F + R) < ρ，就得到 R < F·ρ/(1 − ρ)。ρ = 0.1 时 R < F/9，故放大倍数严格小于 10/9。也可以按进程设置固定额度，例如 [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/) 中的每分钟最多 60 次重试。

### 6.5 幂等键

**Stripe 的语义**（[Idempotent requests](https://docs.stripe.com/api/idempotent_requests)，2026-11 查阅）：

- 客户端生成幂等键，最长 255 个字符；文档建议用 V4 UUID 或足够随机的字符串，并提醒不要用邮箱这类敏感数据。
- API v1：端点开始执行后，保存第一次请求的状态码和响应体；同一个键的重试返回保存的响应，包括 500。
- 幂等层会比较参数，和原请求不同就报错，防止误用。
- 参数校验失败，或者和另一个正在执行的同键请求冲突时，不保存结果（端点没开始执行），这些请求可以重试。
- API v1 的键至少保留 24 小时后才可能被清理；清理之后再用同一个键，会被当作新请求。
- API v1 的所有 `POST` 都接受幂等键；`GET`、`DELETE` 本身幂等，带键没有作用。
- API v2 的语义不同：重试不会重复已成功的操作，Stripe 会尽量把失败或部分失败的工作做完，返回更新后的响应。

**Agent 里键怎么生成**。以创建工单为例。第一次发出前生成 UUID，连同作用域、操作类型和参数摘要写入持久化意图。响应丢失或进程重启后，从意图取回原键。固定计划也可以用任务 ID、步骤号和本步调用序号组合，前提是这些编号在重规划后仍能唯一标识原操作。重排步骤时重新编号，可能让同一次写入拿到新键，或使两个不同操作共用一个键。

**下游不支持幂等怎么办**。先查询执行状态。如果读副本还没有同步，或者原请求还在排队，查不到工单也可能稍后创建成功。只有原请求已确定不会生效时，才可以重新核对授权和参数后重发。超过下游去重保留期时同样处理。恢复流程见 [恢复流程](../../context/context-compaction/README.md#44-恢复流程)。

### 6.6 实现：退避、预算和幂等去重

下面用假时钟和固定随机种子，结果可复现。验证的结论：前两次超时、第三次成功，共 3 次尝试；一直失败最多 3 次；剩余时间不够等就不重试；没有幂等的写操作超时后不重试；1,000 个请求在下游持续失败时，按下文的令牌预算，总流量恰好为 1.11 倍；响应丢失后带同一个键重试，下游只执行一次；同键换参数报错；每次重试换新键会重复扣款。

```python
# 超时、重试与幂等：Full Jitter 退避 + 重试预算 + deadline + 服务端幂等键（按 Stripe v1 的语义）。
# 用假时钟，不真的 sleep；随机数固定种子，结果可复现。
import random


class Clock:
    def __init__(self):
        self.t = 0.0

    def sleep(self, s):
        self.t += s


def full_jitter(n, base=0.1, cap=5.0, rng=random):
    """第 n 次重试前的等待：uniform(0, min(cap, base·2^n))。和 AWS 模拟器的 ExpoBackoffFullJitter 一致。"""
    return rng.uniform(0, min(cap, base * 2 ** n))


class RetryBudget:
    """每次首次调用积 1 分，重试消耗 cost 分。只统计一个预算周期，用整数避免浮点误差。"""

    def __init__(self, cost=10, initial=10):
        self.cost, self.credits = cost, initial * cost
        self.first, self.retries = 0, 0

    def on_first(self):
        self.first += 1
        self.credits += 1

    def try_spend(self):
        if self.credits >= self.cost:
            self.credits -= self.cost
            self.retries += 1
            return True
        return False


class Transient(Exception):
    pass


class IdemServer:
    """幂等层：执行开始后保存第一次的结果（包括 500）；同键不同参数报错；同键同参数直接回放。"""

    def __init__(self, effect):
        self.effect, self.saved, self.executions = effect, {}, 0

    def handle(self, key, params):
        if key in self.saved:
            p, resp = self.saved[key]
            if p != params:
                return {"status": 400, "error": "idempotency_key_reused_with_different_params"}
            return resp
        self.executions += 1
        resp = self.effect(params, self.executions)
        self.saved[key] = (params, resp)
        return resp


def call_with_retry(fn, *, clock, budget, deadline, max_attempts=3, retryable=True, rng):
    if clock.t >= deadline:
        return {"error_type": "deadline_exceeded"}, 0
    budget.on_first()
    attempts = 0
    for n in range(max_attempts):
        attempts += 1
        try:
            return fn(), attempts
        except Transient:
            if not retryable:
                return {"error_type": "timeout", "retryable": False}, attempts
            wait = full_jitter(n, rng=rng)
            if clock.t + wait >= deadline:                 # 等完就过 deadline：不再重试
                return {"error_type": "deadline_exceeded"}, attempts
            if n + 1 == max_attempts or not budget.try_spend():
                return {"error_type": "retry_exhausted"}, attempts
            clock.sleep(wait)
    raise AssertionError("unreachable")


rng = random.Random(0)

# 1) 前两次超时、第三次成功：共 3 次尝试，退避等待落在各自的 [0, base·2^n] 内
clock, budget = Clock(), RetryBudget()
outcomes = iter([Transient, Transient, "ok"])


def flaky():
    o = next(outcomes)
    if o is Transient:
        raise Transient()
    return o


res, n = call_with_retry(flaky, clock=clock, budget=budget, deadline=60, rng=rng)
assert res == "ok" and n == 3 and budget.retries == 2
assert 0 <= clock.t <= 0.1 + 0.2

# 2) 一直失败：最多 3 次尝试（Google SRE 的单请求上限），即 2 次重试
clock, budget = Clock(), RetryBudget()
always = lambda: (_ for _ in ()).throw(Transient())
res, n = call_with_retry(always, clock=clock, budget=budget, deadline=60, rng=rng)
assert res["error_type"] == "retry_exhausted" and n == 3 and budget.retries == 2

# 3) deadline 剩得不多：不会为了重试越过 Task 的截止时间
clock, budget = Clock(), RetryBudget()
clock.t = 59.99
res, n = call_with_retry(always, clock=clock, budget=budget, deadline=60.0, rng=random.Random(1))
assert res["error_type"] == "deadline_exceeded" and clock.t < 60.0

# 4) 有副作用、没有幂等键：超时就停，不重试
clock, budget = Clock(), RetryBudget()
res, n = call_with_retry(always, clock=clock, budget=budget, deadline=60, retryable=False, rng=rng)
assert n == 1 and res["retryable"] is False

# 初始请求就已过期，不能再调用工具，首次调用也不记入预算
budget = RetryBudget()
res, n = call_with_retry(always, clock=clock, budget=budget, deadline=clock.t, rng=rng)
assert res["error_type"] == "deadline_exceeded" and n == budget.first == 0

# 5) 1,000 次首次调用，每 10 次挣 1 次重试额度，另有初始额度 10 次
budget, clock = RetryBudget(cost=10, initial=10), Clock()
for _ in range(1000):
    call_with_retry(always, clock=clock, budget=budget, deadline=1e9, rng=rng)
assert budget.first == 1000 and budget.retries == 110
assert (budget.first + budget.retries) / budget.first == 1.11
assert budget.retries / (budget.first + budget.retries) < 0.10

# 6) 幂等键：第一次执行后响应丢了（客户端看到超时），带同一个键重试，下游只执行一次
server = IdemServer(lambda p, k: {"status": 200, "charge": f"ch_{k}", "amount": p["amount"]})
lost = {"first": True}


def charge(key, params):
    resp = server.handle(key, params)
    if lost.pop("first", False):                     # 执行了，但响应在网络上丢了
        raise Transient()
    return resp


key = "task-42:step-7"                               # Task ID + 步骤号，崩溃恢复后不变
clock, budget = Clock(), RetryBudget()
res, n = call_with_retry(lambda: charge(key, {"amount": 500}), clock=clock, budget=budget,
                         deadline=60, rng=rng)
assert n == 2 and server.executions == 1 and res["charge"] == "ch_1"

# 7) 同键换参数：报错，不执行；第一次结果是 500 也照样回放（Stripe v1 的语义）
assert server.handle(key, {"amount": 900})["status"] == 400 and server.executions == 1
s500 = IdemServer(lambda p, k: {"status": 500})
assert s500.handle("k", {}) == s500.handle("k", {}) == {"status": 500} and s500.executions == 1

# 8) 对照：每次重试生成新的随机键，同一笔扣款执行了两次
server2 = IdemServer(lambda p, k: {"status": 200, "charge": f"ch_{k}"})
server2.handle("uuid-a", {"amount": 500})
server2.handle("uuid-b", {"amount": 500})
assert server2.executions == 2
```

**为什么同样说“10%”，能重试的次数却不同？** 第 6.4 节用全部请求做分母，要求 `R/(F+R) < 10%`。若 F = 1,000，最多重试 111 次。第 5 条代码用首次调用做分母，另给 10 次初始额度，所以 `R ≤ 10 + ⌊F/10⌋`，恰好可以重试 110 次。两种规则在小流量下差别更大。第一笔请求失败后，严格占比规则不允许重试，初始额度却可以支持连续两次重试。实现硬上限时应先检查加入下一次重试后的占比。若需要限制瞬时突发，还要限制余额上限或使用滚动时间窗。

## 7 结果归一化与校验

### 7.1 统一格式

接口可能返回 HTML、JSON、异常堆栈或文件。归一化时先区分调用失败、查询无结果和结果过长三种情况。下例因日期范围无效而拒绝查询，没有可供截断的数据。成功但数据过长的例子见第 7.3 节。

```json
{
  "status": "error",
  "error_type": "invalid_argument",
  "message": "start_date 必须早于 end_date，收到 2026-11-30 和 2026-11-01",
  "retryable": false,
  "content": null,
  "truncated": false,
  "hint": "请将起始日期设为 2026-11-01，结束日期设为 2026-11-30。",
  "meta": {"tool": "tickets_search", "version": "3", "duration_ms": 812}
}
```

| 处理 | 做什么 | 为什么 |
|---|---|---|
| 分类 | 带上 `error_type` 和 `retryable` | 模型和 Harness 都能按类处理，不用猜 |
| 截断 | 超长结果截断并给出提示 | 控制上下文；提示让模型知道怎么缩小范围 |
| 分页 | 大列表返回一页加游标 | 模型按需翻页，不一次拿全 |
| 结构校验 | 按输出 schema 校验，不符合按错误处理 | 防止下游改了格式、模型照单全收 |
| 内容标记 | 外部来源的内容放在工具结果里，不拼进 system 或用户消息 | Anthropic 文档建议把不可信内容留在 `tool_result` 块里，降低间接注入风险；完整设计见 [Prompt 注入与高危操作识别](../sandbox-permissions/README.md#7-prompt-注入与高危操作识别) |
| 元数据 | 记下工具版本、耗时、是否截断 | 进日志，供 [Trace、回放与成本统计](../../services/tracing-replay/README.md) 使用；不一定给模型看 |

### 7.2 截断、分页与空结果

**截断保留什么**：测试输出、构建日志、堆栈的关键信息通常在末尾（失败用例、最后的报错）。只保留开头，模型会以为全部通过。常见做法是保留开头一小段（看清是什么命令、什么格式）和末尾一大段，中间写明省略了多少、总共多少、怎么缩小范围。

**游标应绑定查询条件。** 示例把偏移量和原查询条件一起编码，换条件时可拒绝旧游标。如果底层数据会增删，单靠偏移量仍可能重复或漏项。需要稳定排序并记录上次读到的排序键，或在同一数据快照上分页。MCP 的 `tools/list` 用 `cursor` 和 `nextCursor` 表达翻页，客户端不应自行解释游标内容。

**空结果也要附提示**。schema 通过只说明格式对，不说明内容对。搜索返回空列表是合法结果，但如果是因为参数填错导致的空，模型会以为“没有数据”，然后据此给出错误的最终答案。附一句提示，例如“没有匹配项，确认 user_id 是否来自 lookup_user 的结果”。

**错误信息要可操作**：写清哪里错、合法取值是什么、下一步该调什么。对比：

| 不可操作 | 可操作 |
|---|---|
| `Error 400` | `start_date 必须早于 end_date，收到 2026-11-30 和 2026-11-01` |
| `Traceback (most recent call last): ...` | `下游超时（30 s），已重试 2 次；可稍后再试，或缩小 date 范围` |
| `[]` | `没有匹配 'usr_x' 的记录；确认 ID 是否来自之前的结果` |
| `failed` | `限流，60 秒后重试`（Anthropic 文档的例子） |

### 7.3 实现：截断、游标分页、空结果

验证的结论：10,000 行日志截断到 400 字符后末尾的报错还在，只截开头会丢；95 条命中每页 20 条，5 页拿全、无重复无遗漏；换了条件的旧游标被拒绝；空结果带提示。

```python
# 结果归一化：超长结果保留头尾、给出总量和缩小范围的提示；大列表改成游标分页；空结果附提示。
import base64
import json


def truncate(text, limit=400, head_ratio=0.3):
    """保留开头一小段和末尾一大段：测试输出、日志的关键信息通常在末尾（失败用例、报错）。"""
    if len(text) <= limit:
        return text, False
    marker = "\n…[中间省略 {n} 字符，共 {total} 字符；可用 grep 或行号范围缩小]…\n"
    budget = limit - len(marker.format(n=len(text), total=len(text)))
    if budget <= 0 or not 0 <= head_ratio < 1:
        raise ValueError("截断预算须能容纳提示和尾部内容，开头占比应在 [0, 1) 内")
    h = int(budget * head_ratio)
    t = budget - h
    omitted = len(text) - h - t
    return text[:h] + marker.format(n=omitted, total=len(text)) + text[-t:], True


def encode_cursor(offset, query):
    return base64.urlsafe_b64encode(json.dumps({"o": offset, "q": query}).encode()).decode()


def decode_cursor(cursor, query):
    d = json.loads(base64.urlsafe_b64decode(cursor))
    if d["q"] != query:                                   # 游标和查询绑定，换了条件不能接着翻
        raise ValueError("cursor 属于另一个查询，请不带 cursor 重新查询")
    return d["o"]


def search_page(rows, query, cursor=None, page_size=20):
    if page_size <= 0:
        raise ValueError("page_size 必须为正数")
    hits = [r for r in rows if query in r]
    start = decode_cursor(cursor, query) if cursor else 0
    page = hits[start:start + page_size]
    nxt = start + page_size
    out = {"items": page, "total": len(hits)}
    if nxt < len(hits):
        out["next_cursor"] = encode_cursor(nxt, query)
        out["hint"] = f"共 {len(hits)} 条，本页 {len(page)} 条；带 next_cursor 翻页，或加条件缩小范围"
    if not hits:
        out["hint"] = f"没有匹配 {query!r} 的记录；确认关键词是否来自之前的结果，或放宽条件"
    return out


# 1) 一段 10,000 行的测试日志，失败信息在末尾；截断后长度受控，末尾的报错还在
log = "\n".join(f"test_{i} PASSED" for i in range(10_000)) + "\nFAILED test_login: AssertionError: 401 != 200"
short, cut = truncate(log)
assert cut and len(short) <= 400
assert short.endswith("AssertionError: 401 != 200") and "共 " in short
# 对照：只保留开头，失败信息丢了，模型会以为全部通过
assert "FAILED" not in log[:400]

# 2) 短结果原样返回
assert truncate("ok") == ("ok", False)

# 3) 分页：95 条命中，每页 20 条，翻 5 页拿全，没有重复和遗漏
rows = [f"ticket {i} login error" if i % 2 == 0 else f"ticket {i} billing" for i in range(190)]
seen, cur, pages = [], None, 0
while True:
    r = search_page(rows, "login", cur)
    seen += r["items"]
    pages += 1
    cur = r.get("next_cursor")
    if not cur:
        break
assert pages == 5 and len(seen) == len(set(seen)) == r["total"] == 95

# 4) 游标绑定查询：换了关键词还拿旧游标，返回可操作的错误
first = search_page(rows, "login")
try:
    search_page(rows, "billing", first["next_cursor"])
    raise AssertionError("应当拒绝")
except ValueError as e:
    assert "重新查询" in str(e)

# 5) 空结果不是一个光秃秃的 []：附提示，模型才不会把“参数错了”当成“没有数据”
empty = search_page(rows, "usr_unknown")
assert empty["items"] == [] and "确认关键词" in empty["hint"]
```

截断的上限按字符还是 token 算：执行器里通常按字符或字节先粗截（便宜），写回前再按 token 精确核一遍。token 粗估和计数见 [预算：怎么计、什么时候查、会超多少](../../runtime/loop-and-harness/README.md#6-预算怎么计什么时候查会超多少)。

## 8 工具死循环与参数幻觉

### 8.1 区分重复调用与正常轮询

执行前可以比较工具名、参数、所读对象的版本以及查询目的。相同的文件路径在内容更新后需要重新读取，同一个作业标识在任务结束前也可能需要多次查询。执行后的[任务监测](../../runtime/loop-and-harness/README.md#7-三种失败模式与检测)再结合实际结果判断任务是否取得进展。

LLMCompiler 论文的附录 A 给了一个具体现象：在 HotpotQA 上，ReAct 搜索结果信息不够时会反复调用同一个函数，约 10% 的样例需要四次以上的调用，通常以死循环或发散告终。

### 8.2 检测规则

| 检测规则 | 实现 | 触发后 |
|---|---|---|
| 完全重复 | 对“工具名 + 规范化参数”求哈希，在最近 w 次调用的滑动窗口里计数 | 第 2 次执行前提示并附上次结果；第 3 次拒绝执行 |
| 可轮询工具 | 注册表里标出 `job_status` 这类工具，不按重复算，单独限总次数 | 超过次数就拒绝，提示先做别的或交给人 |
| 同错重复 | 同一工具连续 N 次返回同一 `error_type` | 写回更强的提示；再犯就本 Task 内禁用该工具 |
| 单工具过量 | 每个工具在一个 Task 内的调用次数上限 | 停止并请模型总结已有信息 |

在长任务里，隔几十步重读一次刚修改的文件很合理。检测器只统计最近 w 次调用，还应检查文件版本、页码和执行状态是否变化。窗口过小会漏掉交替调用，过大容易误判。可以用正常任务和已知循环轨迹分别测误报与漏报后选择 w。

**规范化范围。** 假设示例中的搜索接口会对 `q` 做 NFKC 归一化并去掉两端空白，检测器才能对这个字段做相同处理。对其他字段保留原值。`limit=10` 与 `limit=20` 请求的结果数量不同，原文编辑中的空格也可能改变结果。

### 8.3 参数幻觉

模型编造了一个不存在的 ID、日期、文件路径，或者漏填必填参数。

| 手段 | 能防什么 | 不能防什么 |
|---|---|---|
| 严格模式 `strict: true` | Anthropic 用语法约束采样，保证输入符合 schema、工具名有效。细节见 [strict 模式与约束解码](../tool-use-mcp/README.md#37-strict-模式与约束解码) | 值合法但编造的 ID |
| 枚举和格式约束 | 取值范围有限的参数 | 自由文本 |
| 输入示例 `input_examples` | 格式约定、可选参数何时填。Anthropic 报告它提高了复杂参数的处理准确率，建议每个工具 1 到 5 个示例 | 每个示例都占输入 token |
| 程序注入已知值 | 当前用户 ID、租户、工作目录由代码填，不让模型填 | 只适用于程序已知的值 |
| 来源检查 | 要求 ID 必须出现在之前的工具结果或用户输入里，否则拒绝并提示先查询 | 要维护“本 Task 见过的 ID”集合；ID 格式要能识别 |
| 改描述 | Anthropic 文档说调用无效通常意味着信息不够，开发时先补详细描述 | 要靠评测验证 |

来源检查能发现没有出现在输入和已知记录中的 ID。一个 ID 出现在文字里，并不证明对象存在或当前用户有权操作它。涉及写入时，还应通过可信数据源核对资源归属、当前状态和调用权限。

### 8.4 实现：重复检测器和来源检查

以下例子演示窗口计数、轮询次数上限和 ID 来源检查。先校验参数类型和必填项，再检查 ID 是否曾出现。这个简化检测器只检查字符串的出现记录。

```python
# 工具层的重复调用检测（滑动窗口 + 参数哈希）和参数来源检查。
# 《执行循环与 Harness》第 7.2 节的 Monitor 管 Task 级的三种失败模式；这里管单个工具调用在执行前怎么拦。
import hashlib
import json
import re
import unicodedata
from collections import deque


def call_hash(name, args):
    data = dict(args)
    if name == "search" and isinstance(data.get("q"), str):
        data["q"] = unicodedata.normalize("NFKC", data["q"]).strip()
    raw = json.dumps([name, data], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class RepeatGuard:
    """最近 window 次调用里，同一 (工具, 规范化参数) 出现到 warn 次先提示，到 block 次拒绝。
    可轮询工具（job_status 这类）不按重复算，单独限次数。"""

    def __init__(self, window=8, warn=2, block=3, pollable=None):
        self.window, self.warn, self.block = window, warn, block
        self.recent = deque(maxlen=window)
        self.cache = {}                                  # 哈希 -> 上次结果，提示时附上
        self.pollable = pollable or {}                   # 工具名 -> 本 Task 最多调用次数
        self.poll_count = {}

    def check(self, name, args):
        if name in self.pollable:
            self.poll_count[name] = self.poll_count.get(name, 0) + 1
            if self.poll_count[name] > self.pollable[name]:
                return "block", f"{name} 本 Task 已轮询 {self.pollable[name]} 次，先做别的或交给人"
            return "allow", None
        h = call_hash(name, args)
        self.recent.append(h)             # 窗口含本次，先淘汰过期记录
        n = self.recent.count(h)
        if n >= self.block:
            return "block", f"窗口内已有 {n - 1} 次相同请求，本次不执行；换参数或换工具"
        if n >= self.warn:
            return "warn", f"相同参数调用过，上次结果：{self.cache.get(h)}"
        return "allow", None

    def record(self, name, args, result):
        self.cache[call_hash(name, args)] = result


class Provenance:
    """来源检查：形如 ID 的参数值，必须在本 Task 之前的工具结果或用户输入里出现过。"""

    ID = re.compile(r"\b(?:usr|ord|tkt)_[A-Za-z0-9]{6,}\b")

    def __init__(self, id_fields, producers):
        self.seen, self.id_fields, self.producers = set(), id_fields, producers

    def observe(self, text):
        self.seen.update(self.ID.findall(text))

    def check(self, name, args):
        for f in self.id_fields.get(name, ()):
            v = args.get(f)
            if v is not None and v not in self.seen:
                return False, f"{f}={v} 没在之前的结果里出现过；先调 {self.producers[f]} 查到真实 ID"
        return True, None


# 1) 规范化：键顺序、首尾空白、全角字符不同，算同一个调用
assert call_hash("search", {"q": " foo ", "n": 5}) == call_hash("search", {"n": 5, "q": "ｆｏｏ"})

assert call_hash("write", {"text": "a"}) != call_hash("write", {"text": " a"})
assert call_hash("search", {"q": "x", "n": 5}) != call_hash("search", {"q": "x", "n": 10})

# 2) 第 2 次提示并附上次结果，第 3 次拒绝
g = RepeatGuard()
g.record("search", {"q": "foo"}, "[]")
verdicts = [g.check("search", {"q": "foo "})[0] for _ in range(3)]
assert verdicts == ["allow", "warn", "block"]
g2 = RepeatGuard()
g2.check("search", {"q": "foo"}); g2.record("search", {"q": "foo"}, "[]")
assert "上次结果：[]" in g2.check("search", {"q": "foo"})[1]

# 3) 滑动窗口：中间隔了足够多的其他调用，旧的那次滑出窗口，不再算重复
g = RepeatGuard(window=4)
g.check("read", {"p": "a"})
for i in range(3):  # 本次请求进入窗口时，第一次读 a 恰好移出
    g.check("read", {"p": f"other{i}"})
assert g.check("read", {"p": "a"})[0] == "allow"

# 4) 可轮询工具：参数相同、结果在变，是正常的；只限总次数
g = RepeatGuard(pollable={"job_status": 5})
v = [g.check("job_status", {"id": "j1"})[0] for _ in range(6)]
assert v == ["allow"] * 5 + ["block"]

# 5) 来源检查：编造的 ID 在执行前被拦下，错误信息指向该先调的工具
p = Provenance(id_fields={"refund": ["order_id"]}, producers={"order_id": "find_orders"})
assert p.check("refund", {"order_id": "ord_9f8e7d6c"}) == (
    False, "order_id=ord_9f8e7d6c 没在之前的结果里出现过；先调 find_orders 查到真实 ID")
p.observe('{"orders": [{"id": "ord_9f8e7d6c", "amount": 120}]}')
assert p.check("refund", {"order_id": "ord_9f8e7d6c"}) == (True, None)

# 6) 形式符合约束的 ID 仍可能缺少来源记录
schema_ok = bool(re.fullmatch(r"ord_[A-Za-z0-9]{8}", "ord_00000000"))
assert schema_ok and p.check("refund", {"order_id": "ord_00000000"})[0] is False
```

触发后的处理顺序（提示 → 限制工具 → 终止）和阈值怎么校准，见 [触发之后怎么办](../../runtime/loop-and-harness/README.md#73-触发之后怎么办)。

## 9 工具重试、并行调度与预算估算

重试上限约束单个请求的最坏调用次数，重试预算限制整个服务在统计窗口内允许的额外流量。五层各尝试三次，单个原始请求最多触发 243 次底层调用。这个上界与长期平均放大率相差很大，容量评审时应分别列出。

| 问题 | 条件 | 结果 | 出处 |
|---|---|---|---|
| 重试放大 | 五层各尝试 3 次 | 最底层 3^5 = 243 倍 | Brooker，Builders' Library |
| 重试放大 | 只在执行器一层尝试 3 次 | 3 倍 | 推导，第 6.3 节 |
| 重试预算 | 重试占比 < 10%，下游持续失败 | 总流量 < 1 + 1/9 ≈ 1.11 倍 | Google SRE 书，推导见第 6.4 节 |
| deadline 传递 | A 定 30 秒，自己用了 7 秒 | B 的剩余时间预算为 23 秒 | Google SRE 书 |
| 退避等待 | b = 0.1 s，c = 5 s，Full Jitter | 前 3 次重试（n = 0、1、2）期望等待 0.05 + 0.1 + 0.2 = 0.35 s；n = 6，即第 7 次重试起碰到上限 | 推导 |
| DAG 耗时 | W = 7，C = 4，P = 3 | 下界 max(4, 7/3) = 4，加速比上限 7/4 = 1.75 | 推导，第 5.3 节 |
| 检索选工具 | RAG-MCP 表 1 | prompt token 2133.84 → 1084（约减 49%），选择准确率 13.62% → 43.13% | 论文报告 |
| 工具名长度 | 前缀 `jira__`，Claude API 上限 128 | 原名最多 122 个字符 | 推导 |

RAG-MCP 摘要里写的是 prompt token “减少超过 50%”，按表 1 的两个平均值算出来是 49.2%。引用时写表里的原始数字更稳妥。

```python
# 第 9 节数值例子：把几个关键数字算一遍。
import math

# 1) 重试放大：n 层各尝试 r 次，最底层负载是 r^n 倍（Brooker：五层各三次 = 243 倍）
assert 3 ** 5 == 243
# 只在一层重试（其余层 1 次），放大倍数就是那一层的尝试次数
assert 3 * 1 ** 4 == 3

# 2) 重试占比严格小于 10% 时，放大倍数严格小于 10/9。
#    重试占比 = R / (F + R) < 0.1  ⇒  R < F/9  ⇒  总流量 (F + R)/F < 1 + 1/9
F = 1000
R = (F - 1) // 9
assert R == 111 and 9 * R < F <= 9 * (R + 1)
assert 1.11 < (F + R) / F < 10 / 9

# 3) deadline 传递（SRE 书的例子）：A 定 30 秒，自己用掉 7 秒，发B 的剩余时间预算为 23 秒
assert 30 - 7 == 23

# 4) Full Jitter 的期望等待是指数退避的一半：E[uniform(0, v)] = v/2；base 0.1 s、cap 5 s 时前 3 次重试
base, cap = 0.1, 5.0
v = [min(cap, base * 2 ** n) for n in range(3)]
assert v == [0.1, 0.2, 0.4] and abs(sum(x / 2 for x in v) - 0.35) < 1e-12
# 什么时候碰到上限：base·2^n ≥ cap ⇒ n ≥ log2(50) ≈ 5.6，即 n = 6（n 从 0 起算，是第 7 次重试）
assert math.ceil(math.log2(cap / base)) == 6

# 5) DAG：5 个调用总工作量 7 个单位；关键路径 4；并发上限 P 时下界 max(关键路径, 工作量 / P)
work, critical = 7, 4
assert max(critical, math.ceil(work / 3)) == 4 and max(critical, math.ceil(work / 1)) == 7
assert round(work / critical, 2) == 1.75                         # 理论加速比上限

# 6) RAG-MCP 表 1：平均 prompt token 1084 对 2133.84，按表里的数算是减少约 49%（摘要写的是“超过 50%”，
#    正文引用表里的原始数字）；准确率 43.13% 对 13.62%，约 3.2 倍
assert round(1 - 1084 / 2133.84, 3) == 0.492 and round(43.13 / 13.62, 1) == 3.2

# 7) 工具名：前缀 "jira__" 占 6 个字符，Claude API 名字上限 128，原名最多还剩 122
assert 128 - len("jira__") == 122
```

## 10 批量查询何时可以结束

批量查询的结束条件由用户需要的结论决定。设三条推理服务的队列使用同一资源快照，同型号的空闲 GPU 数分别为 A 队列 4 张、B 队列 0 张、C 队列查询超时。已知结果能证明 A 至少有 3 张空闲卡。若要找出空闲卡唯一最多的队列，还需要知道 C 的结果或可信上界。

### 10.1 把结束条件写成可检验的断言

对于存在性问题，任何一个满足条件的响应都能证明答案为真。要证明没有符合条件的队列，则需排除所有候选。对于唯一最大值，已知最高值必须严格大于其余每个队列的观测值或上界。假如 C 的配额上限是 4，仍然可能并列。若上限是 3，就可以提前确定 A 唯一最多。

```python
def unique_winner(bounds, observed):
    if not observed:
        return None
    if not observed.keys() <= bounds.keys():
        raise ValueError("队列不在本次查询范围")
    if any(n < 0 for n in bounds.values()) or any(
        not 0 <= n <= bounds[k] for k, n in observed.items()
    ):
        raise ValueError("需要核对快照与配额上限")
    winner = max(observed, key=observed.get)
    for k, limit in bounds.items():
        if k != winner and observed.get(k, limit) >= observed[winner]:
            return None
    return winner

seen = {"A": 4, "B": 0}
capacity = {"A": 8, "B": 6, "C": 7}
assert unique_winner(capacity, seen) is None
assert unique_winner(dict(capacity, C=4), seen) is None  # 可能并列
assert unique_winner(dict(capacity, C=3), seen) == "A"
assert unique_winner(capacity, dict(seen, C=5)) == "C"
assert unique_winner(capacity, dict(seen, C=4)) is None  # 已确认并列
```

函数只判断能否证明唯一最大值。返回 `None` 时，调用者还要区分结果缺失与已确认并列。以上推理限定在同一快照、同型号和同一配额口径内。真实作业若要求三张卡位于同一节点，还需查卡的分布，空闲总数不足以证明作业能被调度。

### 10.2 结束回答与结束计费

当用户只要一个合格候选时，提前返回可以缩短等待。调度器可以取消未发出的请求。对在途只读请求，先发出取消意图，再根据下游确认和实际用量结算。若已向队列提交作业，页面关闭时仍应保留提交记录和业务键，查询作业是否已被接受。未返回的请求不能假装为空结果，也不能在同批工具记录里无声消失。

若要检验提前结束策略，可把同一份带时间戳的结果以不同顺序送进调度器。记录返回时刻、当时可证明的结论、最终结果、取消确认和总费用。只有满足任务条件且没有夸大结论的提前返回，才能计作一次有效的时延改善。

## 资料

- Anthropic（Bin Wu 等），[Introducing advanced tool use on the Claude Developer Platform](https://www.anthropic.com/engineering/advanced-tool-use)，2025-11-24
- Anthropic，[Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)、[Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)、[Define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)、[Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)，Claude API 文档，查阅于 2026-11
- Anthropic，[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)，Claude API 文档，查阅于 2026-11
- Anthropic，[How the agent loop works](https://code.claude.com/docs/en/agent-sdk/agent-loop)，Claude Agent SDK 文档，查阅于 2026-11
- OpenAI，[Function calling](https://developers.openai.com/api/docs/guides/function-calling)、[Tool search](https://developers.openai.com/api/docs/guides/tools-tool-search)，官方文档，查阅于 2026-11
- Model Context Protocol，[Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[Cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/utilities/cancellation)、[schema.ts（ToolAnnotations）](https://github.com/modelcontextprotocol/specification/blob/main/schema/2026-07-28/schema.ts)，规范 2026-07-28 版，查阅于 2026-11
- Gan、Sun，[RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation](https://arxiv.org/abs/2505.03275)，arXiv 2505.03275，2025-05
- Kim 等，[An LLM Compiler for Parallel Function Calling](https://arxiv.org/abs/2312.04511)，arXiv 2312.04511（v3，2024-06），ICML 2024
- Marc Brooker（AWS），[Timeouts, retries, and backoff with jitter](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter)，Amazon Builders' Library，2019-12
- Google，[Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)、[Handling Overload](https://sre.google/sre-book/handling-overload/)，Site Reliability Engineering 第 22 章、第 21 章，查阅于 2026-11
- Stripe，[Idempotent requests](https://docs.stripe.com/api/idempotent_requests)，API 文档，查阅于 2026-11
- Liuliming，[2025–2026 国内大厂 Agent 面经：从 RAG 到 Harness Engineering](https://keepkeen.github.io/blog/china-agent-interview-guide-2025-2026/)，2026-08
