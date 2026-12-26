# 工具调用、MCP 与 Skills

> 预计 165 分钟 · [配套练习](questions.md)
> 前置：[Agent 架构](../../runtime/agent-architecture/README.md)、[Prompt 与 Context Engineering](../../context/prompt-context/README.md)

## 1 把模型提出的动作交给应用

Function Calling 让模型用工具名和参数表达调用意图。宿主负责校验参数与权限、执行调用、把结果交回模型。执行端可以是本地函数，也可以是通过 MCP 接入的服务。Skill 则描述一类任务该怎样使用这些能力，例如怎样定位失败的构建并核实修复结果。

![宿主按需加载技能，核对模型提出的动作后直接执行本地工具，或通过 MCP 客户端调用服务。](assets/tool-boundaries.svg)

一次推理可以产生多个同名调用。假设 Coding Agent 同时查询两个提交的构建状态，后发的请求先完成。若按返回顺序填入结果，就会把失败的提交报告为通过。即使两份响应都符合输出格式，结论也可能错。

```mermaid
sequenceDiagram
    participant M as 模型
    participant H as 宿主应用
    participant S as 构建服务
    M->>H: c1 查提交 a13，c2 查提交 b82
    H->>S: 请求 71 查询 a13
    H->>S: 请求 72 查询 b82
    S-->>H: 72，b82 通过
    S-->>H: 71，a13 失败
    H->>M: c1 失败，c2 通过
```

宿主保存模型调用 ID 与远端请求 ID 的映射 `c1 → 71`、`c2 → 72`。收到 72 的响应时，即使 71 仍在执行，也知道应把它关联到 `c2`。有多个连接时还要区分请求 ID 所属的连接。

如果下一步要重新触发构建，需再区分一次请求和一次业务操作。服务端若支持业务幂等键，响应丢失后的重试可以使用新请求号，但要沿用原操作键。用户后来主动要求再跑一次时，才为新操作分配新键。详见[工具调度](../tool-orchestration/README.md)。

| 符号 | 含义 |
|---|---|
| c_i | Toolformer 里插在位置 i 的一次 API 调用（工具名和输入） |
| r_i | 这次调用的工具结果 |
| L_i(z) | 以 z 为前缀时，模型对位置 i 之后 token 的加权交叉熵 |
| τ_f | Toolformer 的过滤阈值 |
| N | 安装的 Skill 个数 |
| m | 一个 Skill 元数据（`name` 加 `description`）的 token 数 |
| B | 一个 Skill 正文（`SKILL.md`）的 token 数 |

## 2 概念边界

| 机制 | 参与方 | 可以直接核查的内容 |
|---|---|---|
| Function Calling | 模型与宿主应用 | 模型提出的工具名、调用标识和参数 |
| 工具定义 | 工具提供方与调用方 | 名称、用途、输入约束和结果含义 |
| MCP | 宿主中的客户端与工具服务 | 能力声明、工具清单、调用请求和响应 |
| A2A | 任务发起方与远端 Agent | 任务、状态、补充输入和交付物 |
| Agent Skills | 技能作者与加载技能的宿主 | 适用范围、操作说明、参考资料和可选脚本 |

模型发出 `build_status` 调用时，单凭这个名字无法判断宿主使用了哪种接入方式。对照模型请求中的工具定义、宿主的路由记录和最终执行日志，才能区分本地函数、MCP 工具和其他适配器。若模型没有找到合适的工具，可从[工具选择错误的排查](#9-工具选择错误的排查)开始复盘。

## 3 Function Calling 的协议

### 3.1 一次往返

```mermaid
sequenceDiagram
    participant App as 应用
    participant LLM as 模型 API
    participant Tool as 工具
    App->>LLM: tools（名称、描述、JSON Schema）+ messages
    LLM-->>App: stop_reason=tool_use，一个或多个 tool_use 块（id、name、input）
    App->>App: 校验参数、检查权限
    App->>Tool: 执行
    Tool-->>App: 结果或异常
    App->>LLM: 原样放回 assistant 消息 + 一条 user 消息，内含每个调用的 tool_result（按 id 对应）
    LLM-->>App: 最终回答，或再来一轮 tool_use
```

OpenAI [Function calling 指南](https://developers.openai.com/api/docs/guides/function-calling) 和 Anthropic [Tool use 文档](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) 的流程一致：

1. 应用把工具定义和用户消息一起发给模型；
2. 模型返回一个或多个工具调用（名称和参数），而不是最终答案；
3. 应用执行工具；
4. 应用把结果发回模型，用调用 ID 对应；
5. 模型给出最终回复，或继续发起调用。

图中展示的是自定义客户端工具。模型返回调用请求，应用负责校验、授权、执行和回传结果。若使用服务商托管的工具，实际执行位置和结果事件要按该工具的 API 约定判断。

### 3.2 工具定义

以 Anthropic 的自定义客户端工具为例，[Messages API](https://platform.claude.com/docs/en/api/messages/create) 要求提供 `name` 和 `input_schema`，并强烈建议填写 `description`。字段的写法见 [Define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)（2026-12-14 核对）。

| 字段 | 要求 |
|---|---|
| `name` | 必须匹配 `^[a-zA-Z0-9_-]{1,128}$` |
| `description` | 纯文本，说明做什么、什么时候用（什么时候不用）、每个参数的含义、有哪些限制。文档建议每个工具至少 3 到 4 句，并说描述是影响工具表现最重要的因素 |
| `input_schema` | 一个 JSON Schema 对象，描述参数 |
| `input_examples`（可选） | 一组符合 schema 的示例输入，用于嵌套对象或格式敏感的参数 |

OpenAI 的字段名是 `parameters`，含义相同。

```json
{
  "name": "get_weather",
  "description": "查询一个城市当前的气温。city 用中文城市名；unit 只能是 celsius 或 fahrenheit，默认 celsius。只返回气温，不返回天气预报。",
  "input_schema": {
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
    },
    "required": ["city"],
    "additionalProperties": false
  }
}
```

工具名称、说明和参数结构会占用输入 token。服务商还可能加入工具调用的系统提示。估算时可以固定同一组消息，分别统计未提供工具、提供常用工具和提供完整清单时的输入长度，再按实际模型与调用模式核对[计费说明](https://platform.claude.com/docs/en/about-claude/pricing)。不同模型的分词器和系统提示可能不同。

### 3.3 模型输出的结构

两家的结构略有不同，写解析代码时最容易在这里出错：

| | Anthropic Messages | OpenAI Responses |
|---|---|---|
| 怎么知道要调工具 | `stop_reason: "tool_use"` | `output` 里有 `type: "function_call"` 的项 |
| 一个调用的字段 | `type: "tool_use"`、`id`、`name`、`input` | `type: "function_call"`、`call_id`、`name`、`arguments` |
| 参数的类型 | `input` 是 JSON 对象 | `arguments` 是 JSON 编码后的字符串，要自己 `json.loads` |
| 调用前的文字 | 同一条消息里可以先有 `text` 块 | 独立的 message 项 |

沿用上一节的 `get_weather`，自定义客户端工具的响应可以包含以下内容。

```json
{
  "stop_reason": "tool_use",
  "content": [
    {"type": "text", "text": "我查一下上海当前的气温。"},
    {"type": "tool_use", "id": "toolu_01A09q90qw90lq917835lq9", "name": "get_weather",
     "input": {"city": "上海", "unit": "celsius"}}
  ]
}
```

**控制调用的参数**：

| 参数 | 作用 |
|---|---|
| `tool_choice` | Anthropic：`auto`（有工具时的默认值）、`any`（必须调一个，不指定哪个）、`tool`（必须调指定的那个）、`none`（不调用）。OpenAI：`auto` / `required` / 指定函数 / `none` |
| 并行开关 | Anthropic 在 `tool_choice` 里设 `disable_parallel_tool_use: true`；OpenAI 设 `parallel_tool_calls: false`，文档说这样一轮只会有零个或一个调用 |
| `strict` | 让参数严格符合 schema，见 3.7 |

Anthropic 文档提醒：用了 prompt 缓存时，改 `tool_choice` 会让缓存的消息块失效。工具定义和系统提示仍然命中，消息部分要重算。

### 3.4 tool_result 的回传规则

Anthropic 的 [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) 写明了回传步骤：

1. 对每个 `tool_use` 块，执行它指定的工具；
2. 在新请求里保留之前的消息，把模型这次的 `content` 原样作为 `assistant` 消息加回去；
3. 加一条 `user` 消息，里面对每个 `tool_use` 块放一个 `tool_result` 块，工具失败也要放；
4. 用和第一次相同的 `tools` 发请求；
5. 如果下一次的 `stop_reason` 还是 `tool_use`，重复以上步骤。

结果块用 `type: "tool_result"` 标记。`tool_use_id` 对应原始调用的 ID，`content` 可以是字符串或内容块列表。若工具失败或调用不合法，可设置 `is_error: true`。

格式规则有三条，违反了会直接报 400：

- `tool_result` 必须紧跟在对应的 `tool_use` 消息后面，中间不能插别的消息；
- 在放结果的 `user` 消息里，`tool_result` 块必须排在最前面，文字只能放在所有结果之后；
- 每个 `tool_use` 都要有结果。少回一个，报错信息是 “tool_use ids were found without tool_result blocks immediately after”。

OpenAI 的回传是一个 `type: "function_call_output"` 的项，用 `call_id` 对应，`output` 一般是字符串，格式由你定。

**失败怎么回**。工具抛异常或者参数不合法，都作为结果写回，设 `is_error: true`，内容写清错在哪、怎么改。模型看到后可能改参数再调一次，所以文档提醒循环要限制重试次数。参数缺失这种错误，文档的解释是模型没拿到足够的信息，开发阶段先改描述。

### 3.5 多工具并行

模型一轮可以返回多个 `tool_use` 块。Anthropic 的 [Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use) 说执行顺序由你定：独立的只读操作通常可以并行；有副作用、共享状态或有顺序依赖的工具更适合串行。不管怎么跑，所有结果放在下一条 `user` 消息里一起回。某个调用你决定不跑（比如串行时前一个失败了），也要给它回一个 `is_error: true` 的结果，写一句原因。

并发闸门、按资源加锁、部分失败这些执行层的设计见 [并发调用](../tool-orchestration/README.md#5-并发调用)。

### 3.6 实现：最小 Function Calling 循环

示例用预设响应模拟 Anthropic Messages API。同一轮可以提出多个调用，执行器在这里按顺序执行。实际并发调度见 [工具依赖图与并发执行](../tool-orchestration/README.md#54-实现依赖图上的并行执行)。以下四点由断言验证。

1. 第一轮并行发两个调用，一个参数合法，一个把 `unit` 写成了 `"F"`；校验器拦下后者，写回一条说明合法取值的错误结果；
2. 假模型看到错误后改正重发，第三轮给出最终回答；
3. 少回一个结果、或者在结果前面放文字，格式检查都会报错；
4. 未知工具、执行异常都写成结果，不让循环崩掉。

```python
# 最小 Function Calling 循环（Anthropic Messages 的消息形状）：假模型 + JSON Schema 校验 + 错误回传
import json

TOOLS = [{
    "name": "get_weather",
    "description": "查询一个城市当前的气温。city 用中文城市名；unit 只能是 celsius 或 fahrenheit，默认 celsius。"
                   "只返回气温，不返回天气预报。",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"},
                       "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"],
        "additionalProperties": False,
    },
}]
CELSIUS = {"北京": 5, "上海": 12}
TYPES = {"object": dict, "string": str, "integer": int, "number": (int, float),
         "boolean": bool, "array": list, "null": type(None)}


def validate(schema, value, path="$"):
    """JSON Schema 的一个小子集：type / enum / required / properties / additionalProperties / minimum。"""
    t = schema.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        ok = any(isinstance(value, TYPES[x]) and not (x in ("integer", "number") and isinstance(value, bool))
                 for x in ts)
        if not ok:
            return [f"{path} 应为 {t}，收到 {value!r}"]
    errs = []
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path} 只能取 {schema['enum']} 之一，收到 {value!r}")
    if "minimum" in schema and value < schema["minimum"]:
        errs.append(f"{path} 不能小于 {schema['minimum']}，收到 {value!r}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        errs += [f"{path} 缺少必填参数 {k}" for k in schema.get("required", []) if k not in value]
        for k, v in value.items():
            if k in props:
                errs += validate(props[k], v, f"{path}.{k}")
            elif schema.get("additionalProperties", True) is False:
                errs.append(f"{path} 不认识参数 {k}，可用参数是 {sorted(props)}")
    return errs


def get_weather(city, unit="celsius"):
    if city not in CELSIUS:
        raise KeyError(f"没有 {city} 的数据，目前支持：{'、'.join(CELSIUS)}")
    c = CELSIUS[city]
    return {"city": city, "temp": c if unit == "celsius" else round(c * 9 / 5 + 32, 1), "unit": unit}


IMPL = {"get_weather": get_weather}


def execute(block):
    """应用侧执行一个 tool_use 块。无论成败都返回一个 tool_result，失败时 is_error=True。"""
    def err(text):
        return {"type": "tool_result", "tool_use_id": block["id"], "content": text, "is_error": True}
    tool = next((t for t in TOOLS if t["name"] == block["name"]), None)
    if tool is None:
        return err(f"没有工具 {block['name']}，可用工具：{[t['name'] for t in TOOLS]}")
    problems = validate(tool["input_schema"], block["input"])
    if problems:                                   # 参数错：可操作的错误信息，让模型自己改
        return err("参数校验失败：" + "；".join(problems))
    try:
        out = IMPL[block["name"]](**block["input"])
    except Exception as e:                         # 执行错：同样写回，不抛给循环
        return err(f"执行失败：{e}")
    return {"type": "tool_result", "tool_use_id": block["id"], "content": json.dumps(out, ensure_ascii=False)}


def fake_model(messages, tools):
    """按脚本回复的假模型。第一轮并行发两个调用，其中一个把 unit 写成了 'F'；看到错误后改正重发。"""
    last = messages[-1]["content"]
    if isinstance(last, str):
        return {"stop_reason": "tool_use", "content": [
            {"type": "text", "text": "我分别查两个城市。"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "北京", "unit": "fahrenheit"}},
            {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "上海", "unit": "F"}},
        ]}
    failed = [r for r in last if r.get("is_error")]
    if failed and "unit" in failed[0]["content"]:
        return {"stop_reason": "tool_use", "content": [
            {"type": "tool_use", "id": "toolu_3", "name": "get_weather", "input": {"city": "上海", "unit": "fahrenheit"}}]}
    temps = {}
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for r in m["content"]:
                if not r.get("is_error"):
                    d = json.loads(r["content"]); temps[d["city"]] = d["temp"]
    return {"stop_reason": "end_turn", "content": [
        {"type": "text", "text": "，".join(f"{c} {t}°F" for c, t in temps.items())}]}


def check_protocol(messages):
    """API 侧的格式检查：每个 tool_use 在紧接着的 user 消息里有且只有一个 tool_result，且结果块排在最前。"""
    for i, a in enumerate(messages):
        if a["role"] != "assistant":
            continue
        ids = [b["id"] for b in a["content"] if b["type"] == "tool_use"]
        if not ids:
            continue
        if i + 1 == len(messages) or messages[i+1]["role"] != "user":
            raise ValueError("tool_use 后缺少 user 消息")
        u = messages[i+1]
        if not isinstance(u["content"], list):
            raise ValueError("user 消息应包含 tool_result 块列表")
        types = [b["type"] for b in u["content"]]
        k = next((i for i, t in enumerate(types) if t != "tool_result"), len(types))
        if "tool_result" in types[k:]:                       # 结果块前面出现了别的内容
            raise ValueError("tool_result 必须排在 user 消息最前面")
        if sorted(b["tool_use_id"] for b in u["content"][:k]) != sorted(ids):
            raise ValueError("tool_use ids were found without tool_result blocks immediately after")


def run_loop(model, user_text, max_turns=5):
    messages = [{"role": "user", "content": user_text}]
    for _ in range(max_turns):
        resp = model(messages, TOOLS)
        messages.append({"role": "assistant", "content": resp["content"]})   # 原样放回，不改
        if resp["stop_reason"] == "end_turn":
            return messages
        if resp["stop_reason"] != "tool_use":
            raise RuntimeError(f"示例不处理这种停止原因：{resp['stop_reason']}")
        results = [execute(b) for b in resp["content"] if b["type"] == "tool_use"]
        messages.append({"role": "user", "content": results})              # 一轮的结果放进同一条消息
        check_protocol(messages)
    raise RuntimeError("超过最大轮数")                                      # 模型可能反复重试，要有上限


msgs = run_loop(fake_model, "北京和上海现在多少华氏度？")
# 1) 三次模型调用：并行两个 → 改正一个 → 最终回答
assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user", "assistant"]
assert msgs[-1]["content"][0]["text"] == "北京 41.0°F，上海 53.6°F"
# 2) 并行的两个调用一成一败，各有一个结果；失败的那个带着可操作的提示
r1, r2 = msgs[2]["content"]
assert "is_error" not in r1 and r2["is_error"] is True
assert "['celsius', 'fahrenheit']" in r2["content"] and "'F'" in r2["content"]
# 3) 校验器能抓到的几类错：类型、缺参、多余参数；布尔值不算整数
s = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}, "required": ["n"],
     "additionalProperties": False}
assert validate(s, {"n": "2"}) and validate(s, {}) and validate(s, {"n": 1, "x": 0})
assert validate(s, {"n": True}) and validate(s, {"n": 0}) and not validate(s, {"n": 2})
# 4) 执行异常和未知工具也写回结果，不中断循环
assert execute({"id": "t", "name": "get_weather", "input": {"city": "火星"}})["is_error"]
assert execute({"id": "t", "name": "search", "input": {}})["is_error"]
# 5) 漏回整条消息、少回一个结果或在结果前面放文字，都违反格式
try:
    check_protocol(msgs[:2]); raise AssertionError
except ValueError as e:
    assert "缺少 user" in str(e)
bad = msgs[:2] + [{"role": "user", "content": [r1]}]
try:
    check_protocol(bad); raise AssertionError
except ValueError as e:
    assert "without tool_result" in str(e)
bad = msgs[:2] + [{"role": "user", "content": [{"type": "text", "text": "结果如下"}, r1, r2]}]
try:
    check_protocol(bad); raise AssertionError
except ValueError as e:
    assert "最前面" in str(e)
print("ok")
```

几个实现上的要点：

- `validate` 只实现了 JSON Schema 的一个小子集。注意 Python 里 `True` 是 `int` 的子类，不单独排除的话布尔值会通过整数检查。
- 错误信息里带上合法取值和收到的值。模型改参数靠的就是这几个字。
- 循环要有 `max_turns`。模型可能在同一个错误上反复重试，这个上限在 Harness 里叫预算，见 [执行循环与 Harness](../../runtime/loop-and-harness/README.md)。

### 3.7 strict 模式与约束解码

这里比较显式开启和关闭 `strict` 的行为。省略该字段时，OpenAI 的 Responses API 默认将可兼容的 schema 规范化为严格模式，Chat Completions 则默认使用非严格模式。显式关闭后，整数参数 `passengers` 可能收到字符串 `"2"`。

开了 strict，两家都用约束解码实现：

- Anthropic 的 [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use) 说 `strict: true` 通过把 token 采样限制在合法输出上来保证参数符合 schema（文档的说法是 grammar-constrained sampling）。保证两件事：`input` 严格符合 `input_schema`，`name` 一定是合法的工具名。
- OpenAI 的指南说 strict 底层用的是 Structured Outputs，所以对 schema 有两条要求：每个 object 都要 `additionalProperties: false`；`properties` 里所有字段都要列进 `required`。可选字段写成 `"type": ["string", "null"]`。schema 不满足要求又开了 strict，请求会被拒绝。

约束解码怎么在每一步算出合法 token 的掩码、为什么 JSON 需要下推自动机，见 [结构化输出与约束解码](../../inference/agent-serving/README.md#7-结构化输出与约束解码)。这里只讲它对工具定义的影响。

**strict 保证不了什么**。约束解码只管“形状”：类型、必填、枚举、不能有多余字段。它不知道城市有没有数据、日期是不是将来、用户有没有权限。另外，两家都只支持 JSON Schema 的一个子集。Anthropic 的结构化输出文档说 SDK 会把 `minimum`、`maximum`、`minLength`、`maxLength` 这类不支持的约束从发出去的 schema 里删掉，改写进字段描述，再由 SDK 在本地校验返回值。也就是说，这些约束在解码时不是硬约束。应用侧的校验仍然要做。

**schema 第一次用时有额外开销**。OpenAI 文档说，微调模型的 schema 在第一次请求时要额外处理，之后缓存；schema 每次都变会增加延迟。Anthropic 文档说 schema 会缓存，从最后一次使用算起最多 24 小时。

以更新联系人为例。省略 `phone` 可能表示保留原值，传入 `null` 却可能表示清空号码。把可选字段改成必填且允许 `null` 后，需要显式区分“保留、更新、清空”三种意图，否则参数通过校验也可能改错数据。

下面的检查器只演示对象字段和数组元素的递归处理。示例转换适用于允许用 `null` 表达缺省值的字段，其他字段应先确定业务语义。

```python
# strict 模式对 schema 的要求（OpenAI Function calling 指南的 Strict mode 一节）：
#   1) 每个 object 都要 additionalProperties: false；2) properties 里的字段全部列进 required；
#   可选字段写成 type: ["T", "null"]。下面写一个检查器，并把一个普通 schema 改写成 strict 兼容的形状。
import copy


def strict_problems(schema, path="$"):
    out = []
    if schema.get("type") == "object" or "properties" in schema:
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is not False:
            out.append(f"{path}: additionalProperties 必须是 false")
        missing = sorted(set(props) - set(schema.get("required", [])))
        if missing:
            out.append(f"{path}: 这些字段没进 required：{missing}")
        for k, v in props.items():
            out += strict_problems(v, f"{path}.{k}")
    if "items" in schema:
        out += strict_problems(schema["items"], f"{path}[]")
    return out


def to_strict(schema):
    """把可选字段改成“必填但可为 null”，并封住所有 object。语义变了：调用方要把 null 当成“没传”。"""
    s = copy.deepcopy(schema)
    if s.get("type") == "object" or "properties" in s:
        props = s.get("properties", {})
        req = set(s.get("required", []))
        for k, v in props.items():
            props[k] = to_strict(v)
            if k not in req:
                t = props[k].get("type")
                if t is None:
                    raise ValueError(f"示例仅处理显式声明 type 的可选字段 {k}")
                types = t if isinstance(t, list) else [t]
                props[k]["type"] = types if "null" in types else types + ["null"]
                if "enum" in props[k] and None not in props[k]["enum"]:
                    props[k]["enum"] = props[k]["enum"] + [None]
        s["required"] = list(props)
        s["additionalProperties"] = False
    if "items" in s:
        s["items"] = to_strict(s["items"])
    return s


loose = {"type": "object",
         "properties": {"city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        "days": {"type": "array", "items": {"type": "object",
                                                            "properties": {"date": {"type": "string"}}}}},
         "required": ["city"]}
probs = strict_problems(loose)
assert len(probs) == 4                      # 顶层和数组里的 object 各有两处：没封口、有可选字段
s = to_strict(loose)
assert strict_problems(s) == []
assert s["required"] == ["city", "unit", "days"] and s["properties"]["unit"]["type"] == ["string", "null"]
assert None in s["properties"]["unit"]["enum"]
nullable = {"type": "object", "properties": {"x": {"type": ["string", "null"], "enum": ["x", None]}}}
assert to_strict(nullable)["properties"] == nullable["properties"]

# strict 只管“形状”：类型、必填、枚举。它不知道“上海”有没有数据、日期是不是将来的日子。
# 语义校验和权限检查仍然要在应用侧做，见第 3.6 节的循环。
legal_but_wrong = {"city": "火星", "unit": None, "days": []}
assert set(legal_but_wrong) == set(s["required"])
print("ok")
```

改写有代价：可选字段变成“必填但可以是 null”，执行函数要把 `null` 当作“没传”，不能当作一个真实的值。

## 4 模型是怎么学会调用工具的

协议只规定了格式。模型要先学会两件事，才能在格式里填对内容：什么时候该调工具，调的时候参数怎么填。早期的三篇论文各用了一种方式获得训练数据。

### 4.1 Toolformer：用损失下降做自监督过滤

出处：[Schick 等，Toolformer: Language Models Can Teach Themselves to Use Tools，arXiv 2302.04761](https://arxiv.org/abs/2302.04761)，2023-02，第 2 节和附录 A。基座是 6.7B 参数的 GPT-J，工具有五个：问答系统、Wikipedia 搜索、计算器、日历、机器翻译。

**调用怎么写进文本**。一次调用 c = (工具名 a_c, 输入 i_c) 和它的结果 r 被线性化成：

```text
e(c)    = <API> a_c(i_c) </API>
e(c, r) = <API> a_c(i_c) → r </API>
```

**第一步：采样候选位置和调用**。每个 API 写一个带少量演示的提示 P(x)，让模型在文本 x 里插入调用。对每个位置 i，算模型在这里开始一次调用的概率 p_i = p_M(<API> | P(x), x_{1:i−1})。只保留 p_i > τ_s 的位置，最多 k 个。在每个位置采样最多 m 个调用。论文默认 τ_s = 0.05、k = 5、m = 5。

**第二步：执行调用，按损失过滤**。定义以 z 为前缀时，模型对位置 i 之后各 token 的加权交叉熵：

```text
L_i(z) = − Σ_{j=i..n} w_{j−i} · log p_M(x_j | z, x_{1:j−1})
```

比较两种前缀：

```text
L_i^+ = L_i( e(c_i, r_i) )                         给调用，也给结果
L_i^- = min( L_i(ε), L_i( e(c_i, ε) ) )            不调用；或者只给调用、不给结果
保留条件：L_i^- − L_i^+ ≥ τ_f
```

ε 是空序列。逐项看这个条件为什么这样设计：

- L_i^+ 小，说明有了调用和结果之后，后面的文本更好预测，这个调用有用。
- L_i^- 取两者的最小值。如果“只给调用、不给结果”就已经让后文好预测，说明起作用的是问题本身（比如问题里已经泄露了答案），工具结果没有贡献。取 min 让这种调用过不了阈值。
- 阈值 τ_f 是“至少要好多少”。论文默认 τ_f = 1.0；计算器和翻译工具的候选太少，τ_s 设成 0，k = 20、m = 10，τ_f 降到 0.5。

**权重 w**。论文用 w̃_t = max(0, 1 − 0.2·t) 再归一化，t 是到调用位置的距离。推导：t ≥ 5 时 w̃_t = 0，只有调用后的 5 个 token 有权重，归一化常数是 1 + 0.8 + 0.6 + 0.4 + 0.2 = 3。论文给的理由是让调用发生在结果真正有用的位置附近。

**一个细节**。算损失时，e(c_i, r_i) 是作为整段文本的前缀给的，不是插在位置 i 中间。脚注的解释是：模型还没见过带调用的文本，插在中间会打断文本、和预训练语料不一致，反而让困惑度变差。

**第三步：微调**。把保留下来的调用插回原文，x* = x_{1:i−1}, e(c_i, r_i), x_{i:n}，用普通的语言模型目标微调。论文强调，除了插入的调用，增强后的数据集和原数据集文本完全相同，所以模型学到的只有“何时、怎样调用”。推理时正常解码，生成到 “→” 就暂停，去调 API，把结果和 `</API>` 接上再继续。

下面用一组虚构的 log 概率走一遍过滤条件：

```python
# Toolformer 的过滤条件：L_i^- − L_i^+ ≥ τ_f（Schick 等，2302.04761，第 2 节与第 4.1 节）
import numpy as np

# 权重：w̃_t = max(0, 1 − 0.2·t)，再归一化。t 是离调用位置的距离（j − i）
t = np.arange(10)
w_tilde = np.maximum(0.0, 1 - 0.2 * t)
w = w_tilde / w_tilde.sum()


def L(logp_after_i):
    """L_i(z) = −Σ_j w_{j−i} · log p(x_j | z, x_{1:j−1})，输入是位置 i 起每个 token 的 log 概率。"""
    lp = np.asarray(logp_after_i, dtype=float)
    k = min(len(lp), len(w))
    return float(-(w[:k] * lp[:k]).sum())


# 1) 推导：只有调用后 5 个 token 有权重，归一化常数是 1 + 0.8 + 0.6 + 0.4 + 0.2 = 3
assert np.isclose(w_tilde.sum(), 3.0) and np.count_nonzero(w) == 5
assert np.allclose(w[:5], [1 / 3, 0.8 / 3, 0.2, 0.4 / 3, 0.2 / 3])

# 一段文本“……北京今天的气温是 [调用] 5 摄氏度，适合……”，位置 i 之后的 6 个 token 在三种前缀下的 log 概率（虚构）
no_call     = [-4.0, -1.5, -0.5, -0.4, -0.3, -0.2]   # L_i(ε)：不调用
call_only   = [-3.8, -1.4, -0.5, -0.4, -0.3, -0.2]   # L_i(e(c, ε))：给了调用、没给结果
call_result = [-0.3, -0.6, -0.4, -0.4, -0.3, -0.2]   # L_i(e(c, r))：调用加结果 “→ 5”
L_plus = L(call_result)
L_minus = min(L(no_call), L(call_only))
tau_f = 1.0                                           # 论文默认值；计算器和翻译工具用 0.5
gain = L_minus - L_plus
# 手算：L^- = min(5.72, 5.44)/3，L^+ = 1.24/3，差 = 4.2/3 = 1.4
assert round(gain, 3) == 1.4 and gain >= tau_f       # 结果确实帮助预测“5”，保留

# 2) L^- 取两者的最小值：如果只给调用、不给结果就已经够好，说明有用的是“问题本身”，不是工具结果
leaky_call_only = [-0.6, -0.7, -0.4, -0.4, -0.3, -0.2]
assert min(L(no_call), L(leaky_call_only)) - L_plus < tau_f   # 被过滤掉

# 3) 第 6 个 token 及以后不进 L_i：结果在很远之后才有用的调用拿不到分，逼着调用靠近用得上的地方
far = [-4.0, -1.5, -0.5, -0.4, -0.3, -0.01]
assert np.isclose(L(far), L(no_call))

# 4) 另演示只监督模型动作时的掩码。这里用字符位置示意，真实训练应按分词结果对齐。
#    与上文 Toolformer 原论文的语言模型训练目标分开理解。
segments = [("text", "北京今天的气温是"), ("call", "<API>Weather(北京)"), ("result", "→ 5"),
            ("call", "</API>"), ("text", "5 摄氏度")]
mask = [0 if kind == "result" else 1 for kind, s in segments for _ in s]
n_result = sum(len(s) for kind, s in segments if kind == "result")  # 统计字符数
assert mask.count(0) == n_result == 3
print("ok")
```

### 4.2 Gorilla：检索增强微调

出处：[Patil 等，Gorilla: Large Language Model Connected with Massive APIs，arXiv 2305.15334](https://arxiv.org/abs/2305.15334)，2023-05。

按 [Gorilla 论文图 3](https://arxiv.org/pdf/2305.15334)，APIBench 收录 Torch Hub、TensorFlow Hub v2、Hugging Face 分别为 94、626、925 个 API，合计 1,645 个，配套 16,450 条指令。论文第 3.1 节另有一句将 Torch Hub 的数量写为 95，与同页总数不符。这里按图 3 和总数复算。作者为三个来源各编写 6 个示例，然后用 GPT-4 为每个 API 生成 10 条指令。

**训练**。基于 LLaMA-7B 微调。检索增强训练时，在指令后面附上 “Use this API documentation for reference: <检索到的 API 文档>”，让模型学会照着文档写调用。这样测试时文档改了，模型能跟着新文档走，而不是只记得训练时的版本。

**评测**。用 AST 子树匹配判断生成的调用在功能上是否正确，同时统计调用了不存在的 API 的比例（论文叫 API 幻觉）。

### 4.3 ToolLLM：大规模真实 API 和搜索式标注

出处：[Qin 等，ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs，arXiv 2307.16789](https://arxiv.org/abs/2307.16789)，2023-07。

**API 收集**。从 RapidAPI 抓了 10,853 个工具（53,190 个 API），测试后去掉返回 404、响应太慢、返回质量差的，留下 3,451 个工具（16,464 个 REST API），分属 49 个类别。

**指令生成**。让 ChatGPT 基于采样到的 API 生成指令，分三类：单工具、同类别多工具、同集合多工具。生成的指令里引用了不存在的 API 的，过滤掉。

**解路径标注**。论文说复杂指令连 GPT-4 的通过率都低，用 ReAct 标注效率很差。他们提出 DFSDT（深度优先搜索决策树）：在每一步可以回退、换一条路径继续，而不是一条路走到黑。最后得到 126,486 个“指令-解路径”对，用来微调 LLaMA 得到 ToolLLaMA。评测器 ToolEval 用 ChatGPT 算通过率和两条路径之间的胜率。

### 4.4 今天的做法与工具结果的 loss mask

设计工具调用训练数据时，可以把这三篇论文的方法分别用在样本筛选、工具说明和路径标注上。

| 思路 | 来自 | 今天的形态 |
|---|---|---|
| 用效果过滤数据，而不是人工标注调用位置 | Toolformer | 执行合成的轨迹，只保留调用成功、结果支持答案的 |
| 把文档放进上下文，学“照文档调用” | Gorilla | 工具定义本来就在上下文里；训练时随机换工具、改描述，防止模型背工具名 |
| 真实 API、多工具组合、搜索式标注 | ToolLLM | 在沙箱里跑真实环境，用结果奖励做 RL |

若 SFT 只监督助手回答，或策略更新只考虑模型采样的动作，工具返回应作为后续推理的上下文，返回位置的损失掩码设为 0。训练前还要按实际分词结果检查工具段的起止位置，防止把助手发出的参数也屏蔽掉。推导和代码见 [工具返回的 loss mask](../../training/agentic-rl/README.md#3-工具返回的-loss-mask)。

监督微调可以从示范中学习调用、纠错和停止。若多条路径都能完成任务，且有可信的结果判据，还可用强化学习比较这些路径的效果和成本。见 [Agentic RL](../../training/agentic-rl/README.md)。

## 5 工具描述和返回值怎么写

### 5.1 为什么描述决定了选择

在用户请求和对话历史相同的情况下，模型区分相近工具主要依靠名称、描述、参数结构和示例。假设 `search_people` 只能按姓名查联系人，而 `lookup_employee` 要求员工编号，说明里应分别给出合法输入和一个容易混淆的反例。

Anthropic 的 [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)（2025-09-11）列出了 Agent 用工具时的四类错误：调错工具、参数填错、调用太少、处理结果出错。下面每条建议都对着其中一类。

### 5.2 定义的写法

| 问题 | 做法 | 出处与例子 |
|---|---|---|
| 把每个 API 端点都包成工具 | 按高频任务设计少量工具，一个工具里可以做多次底层调用 | 文章例子：用 `search_contacts` 代替 `list_contacts`；用 `schedule_event` 代替 `list_users`、`list_events`、`create_event` 三个；用 `search_logs` 代替 `read_logs` |
| 总是连着调用的几个工具 | 合并 | 用 `get_customer_context` 一次拿到客户的近期信息，代替按 ID 查客户、列交易、列备注三个工具 |
| 多个服务的工具名相近 | 加命名空间，按服务分（`asana_search`、`jira_search`），也可以按资源分（`asana_projects_search`） | 文章说前缀还是后缀对评测结果有不小的影响，而且因模型而异，要自己测 |
| 描述太简略 | 像给新同事写说明：把隐含的查询格式、术语定义、资源之间的关系写出来 | Anthropic 文档：每个工具至少 3 到 4 句；写清什么时候不该用 |
| 参数含义模糊 | 名字精确，能用枚举就用枚举，用 schema 把输入输出约束住 | 用 `user_id` 而不是 `user`。OpenAI 指南：`toggle_light(on: bool, off: bool)` 允许非法状态，应该改成一个枚举 |
| 让模型填程序已知的值 | 当前用户、租户这类值由代码注入，不进 schema | 少一个让模型出错的机会 |

一个检验方法是 OpenAI 指南里的“实习生测试”：只给一个人模型能看到的信息，他能不能正确使用这个工具？如果他会问你问题，就把答案写进描述。Anthropic 的说法类似：人类工程师都说不清某个场景该用哪个工具，模型也做不到。

### 5.3 返回值的写法

返回值写回上下文以后，和描述一样占 token、影响后续决策。只改描述、不管返回值，是常见的漏项。

| 原则 | 做法 | 出处 |
|---|---|---|
| 只返回高信号信息 | 去掉 `uuid`、`256px_image_url`、`mime_type` 这类底层字段，保留 `name`、`image_url`、`file_type` | 文章说把随机的字母数字 UUID 换成有意义的名字（哪怕是从 0 开始的编号），能减少幻觉、提高检索精度 |
| 让模型选详细程度 | 加一个 `response_format` 枚举参数，取 `concise` 或 `detailed`。简洁模式只给内容，详细模式带上后续调用要用的 ID | 文章的 Slack 例子：详细返回 206 token，简洁返回 72 token，约三分之一 |
| 控制长度 | 分页、范围选择、过滤、截断，配合合理的默认值 | 文中用当时 Claude Code 的 25,000 词元限制说明为什么要分页 |
| 截断时给提示 | 告诉模型结果被截断了，建议用更精确的条件、多做几次小查询 | 同上 |
| 错误信息可操作 | 说明错在哪、正确格式是什么，不返回不透明的错误码或堆栈 | 同上；第 3.6 节的代码就是这样写的 |
| 格式要测 | XML、JSON、Markdown 哪个好没有定论，和任务、模型有关 | 文章的说法是按自己的评测选 |

### 5.4 工具太多怎么办

工具一多有两个问题：定义占上下文，名字相近的工具更容易选错。OpenAI 指南的软性建议是一轮开始时可用的函数少于 20 个，并强调要用不同数量实测。常用的办法：

| 办法 | 做法 | 代价 |
|---|---|---|
| 精简合并 | 删低频工具，合并总是连用的 | 要有调用日志做依据 |
| 按场景路由 | 先分类请求，只给相关的子集 | 分类错了就缺工具 |
| 按需检索工具 | 给模型一个搜索工具的工具，找到后再展开定义。OpenAI 的 `tool_search`、Anthropic 的 `defer_loading` 都是这个思路 | 多一次调用；动态加载可能破坏前缀缓存 |
| 限定可调用集合 | 工具列表不变，只用参数限制本轮能调哪些 | 依赖接口支持 |
| 写代码调用 | 见第 6.7 节 | 需要沙箱 |

每种办法的数据和实现见 [工具多了怎么选](../tool-orchestration/README.md#4-工具多了怎么选)。

### 5.5 工具也要评测

工具描述的修改要用评测来验证。文章建议用真实任务跑简单的 Agent 循环，除了正确率，还要收集：单个调用和整个任务的耗时、调用次数、token 消耗、工具报错。指标怎么读：

- 冗余调用多，可能是分页或返回长度的参数要调；
- 参数非法的报错多，可能是描述不清或缺例子；
- 要留一份不参与修改的测试集，防止描述对着评测集过拟合。

## 6 MCP

### 6.1 工具目录的发现与更新

MCP 把工具发现与工具调用分开。编辑器和持续集成助手都可以通过同一个 MCP Server 查询构建状态。服务端负责适配底层构建平台，客户端根据工具定义组织请求。工具定义还要说明业务语义，例如参数接受分支名还是提交哈希、查询不到构建与构建失败分别怎样表示。

以 [MCP 的工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)为准，客户端通过 `tools/list` 分页取得工具定义，再用 `tools/call` 调用工具。实践中要区分发现、执行和展示这三个操作。

| 阶段 | 构建服务 | 宿主应用 |
|---|---|---|
| 发现 | 声明工具、参数结构与输出结构 | 读取分页，记录提供方及定义版本，对当前调用者过滤 |
| 调用 | 按本次身份和资源核对参数、执行业务规则 | 关联模型调用和远端请求，保留超时与错误的区别 |
| 返回 | 用 `structuredContent` 返回仓库、提交哈希、构建编号和状态 | 按声明的 `outputSchema` 校验，再把当前任务需要的字段交给模型 |

一次目录刷新可能只成功取到第一页。此时若立即替换整份目录，第二页原有的工具就会间歇性消失。可以先在独立缓冲区构造候选目录，翻页完成后一次发布。若服务端没有承诺跨页一致性，原子发布仍可能发布来自不同版本的两页。检测到版本变化或重复名称时应放弃这次候选目录并重新发现。权限变化必须在执行时复核，旧目录只能解释此前模型见到了什么。

```python
def rebuild(pages):
    candidate, revisions, finished = {}, set(), False
    for revision, names, has_next in pages:
        if finished:
            raise ValueError("末页之后还有数据")
        revisions.add(revision)
        for name in names:
            if name in candidate:
                raise ValueError("同一服务重复声明工具")
            candidate[name] = revision
        finished = not has_next
    if not finished or len(revisions) != 1:
        return None
    return candidate

first = (7, ["build_status"], True)
assert rebuild([first]) is None
assert rebuild([first, (8, ["build_log"], False)]) is None
assert rebuild([first, (7, ["build_log"], False)]) == {"build_status": 7, "build_log": 7}
```

实验里的 `revision` 是示例服务提供的额外版本号。不能把普通分页游标解释成版本号。没有版本信号时，应按实际提供方的契约选择重新发现或显式降级。

### 6.2 参与方和两层结构

| 角色 | 是什么 | 例子 |
|---|---|---|
| Host | 协调一个或多个客户端的 AI 应用 | IDE、桌面助手、编程 Agent |
| Client | Host 内部的组件，每个 Client 对应一个 Server，按传输协议发送请求 | 编辑器可分别管理代码服务和文件服务的客户端 |
| Server | 向 Client 提供上下文和能力的程序，可在本地或远程运行 | 文件系统服务、数据库服务 |

协议分两层：

- **数据层**：基于 JSON-RPC 2.0。请求带 `id`，响应用同一个 `id` 回，结果放 `result`、失败放 `error`；不带 `id` 的是通知，对方不能回复。MCP 在这之上定义能力发现、原语和通知。
- **传输层**：stdio 和 Streamable HTTP。stdio 用于本地，Host 把 Server 作为子进程启动，消息按行分隔、消息里不能有换行；Server 的 stdout 只能写合法的 MCP 消息，日志写 stderr。Streamable HTTP 用于远程，每条消息是一次 HTTP POST，回复是一个 JSON 对象或一条和这个请求绑定的 SSE 流。远程服务如果要求授权，规范规定用基于 OAuth 的授权流程；授权本身是可选的（2025-06-18 版 Authorization 一节写明 “Authorization is OPTIONAL”）。

### 6.3 原语

服务端的三类原语：

| 原语 | 是什么 | 谁决定用 | 方法 |
|---|---|---|---|
| Tools | 可执行的函数 | 模型 | `tools/list`、`tools/call` |
| Resources | 提供上下文的数据，例如文件内容、表结构 | 应用 | `resources/list`、`resources/read` |
| Prompts | 可复用的交互模板 | 用户 | `prompts/list`、`prompts/get` |

客户端原语：2025-11-25 版有 Roots（告诉服务端能访问哪些目录）、Sampling（服务端请求客户端代为调用模型）、Elicitation（服务端请求用户补充信息或确认）。2026-07-28 版把 Roots、Sampling（以及 Logging 功能）标为弃用，见 6.5。

### 6.4 两类错误

[Tools 规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) 把错误分成两类，新旧两版的说法一致：

| | 协议错误 | 工具执行错误 |
|---|---|---|
| 例子 | 未知工具、请求不符合 `CallToolRequest` 的格式、服务端内部错误 | 下游 API 失败、参数校验失败（日期格式错、值越界）、业务规则不允许 |
| 放在哪 | JSON-RPC 的 `error`，例如 `{"code": -32602, "message": "Unknown tool: invalid_tool_name"}` | 正常的 `result`，`isError: true`，`content` 里写原因 |
| 给不给模型看 | 客户端可以（MAY）给模型，但规范说模型不太可能据此修好 | 客户端应当（SHOULD）给模型，让它改参数重试 |

Host 先看错误发生在哪一层。比如 `tools/call` 缺少必填的工具名，服务端无法分派请求，应返回 JSON-RPC 协议错误。若工具名正确，参数中的日期却写成了 2 月 30 日，工具可以用 `isError: true` 返回可修正的原因。此时 JSON-RPC 调用已经得到正常响应，业务仍然失败。只统计 HTTP 状态码会漏掉后一类失败。

根据 [MCP 2025-11-25 的错误处理约定](https://modelcontextprotocol.io/specification/2025-11-25/server/tools#error-handling)（2026-12-14 核对），客户端应把有助于纠错的执行错误反馈给模型。适配器按模型接口的工具结果格式传递，例如把 MCP 的 `isError` 映射到支持 `is_error` 的接口。对于无法靠改参数恢复的错误，应先核对工具清单、请求结构和服务状态，避免原样重试。

### 6.5 两版协议：有状态握手和无状态请求

以 `tools/list` 为例，2025-11-25 版要求客户端先完成初始化，2026-07-28 版允许客户端直接列出工具。两版请求携带的信息也随之变化。

**2025-11-25 版**在[初始化阶段](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)协商版本和能力。

1. Client 发 `initialize` 请求，带自己支持的协议版本（应当是最新的）、能力和 `clientInfo`；
2. Server 回复：支持这个版本就回同一个版本，否则回自己支持的另一个版本；同时带上自己的能力和 `serverInfo`；
3. Client 发 `notifications/initialized` 通知。服务端回复 `initialize` 之前，客户端除了 ping 不应发别的请求；收到这个通知之前，服务端除了 ping 和日志不应发别的请求；
4. 此后双方按协商结果通信。使用 [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#session-management) 时，后续请求必须携带 `MCP-Protocol-Version`。服务端可以在初始化响应中分配 `MCP-Session-Id`。只有分配后，客户端才必须在后续请求中带上它。

能力是一组开关。客户端能力有 `roots`、`sampling`、`elicitation` 等；服务端能力有 `tools`、`resources`、`prompts`、`logging`、`completions` 等。子能力 `listChanged` 表示列表变化时会发通知，`subscribe` 表示可以订阅单个资源。

**2026-07-28 版**将版本和能力移到每个请求中。使用 [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) 时还须设置 `MCP-Protocol-Version` 和 `Mcp-Method` 请求头。`tools/call`、`resources/read`、`prompts/get` 还须提供 `Mcp-Name`，其值与正文中的工具名、资源 URI 或提示模板名对应。

| 变化 | 内容 |
|---|---|
| 去掉握手 | 删除 `initialize` 和 `notifications/initialized`。每个请求在 `_meta` 里带 `io.modelcontextprotocol/protocolVersion` 和 `io.modelcontextprotocol/clientCapabilities`（两者必填），客户端应当再带 `clientInfo`；服务端应当在每个结果的 `_meta` 里带 `serverInfo` |
| 去掉会话 | Streamable HTTP 删除 `Mcp-Session-Id`。`tools/list` 等列表不再随连接变化。需要跨调用保存状态的服务端，自己生成一个句柄，作为普通的工具参数传 |
| 新增 `server/discover` | 服务端必须（MUST）实现，返回支持的版本列表、能力和身份。客户端可以先调它选版本，也可以直接发请求，版本不对时处理错误 |
| 版本不匹配 | 服务端返回 `UnsupportedProtocolVersionError`（-32022），`data.supported` 列出它支持的版本，客户端选一个重试 |
| 缺能力 | 处理请求需要客户端没声明的能力时，返回 `MissingRequiredClientCapabilityError`（-32021）。缺少必填 `_meta` 字段的请求按格式错误处理，返回 -32602 |
| 订阅式通知 | 用 `subscriptions/listen` 替代 HTTP GET 端点和 `resources/subscribe`：一条长连接的 POST 响应流，客户端按类型订阅（`toolsListChanged`、`promptsListChanged`、`resourcesListChanged`、`resourceSubscriptions`）。进度这类和某个请求相关的通知仍走那个请求自己的响应流 |
| 去掉的方法 | `ping`、`logging/setLevel`、`notifications/roots/list_changed`。日志级别改成每个请求在 `_meta` 里设 |
| 多轮请求 | 服务端需要额外信息时，不再反过来向客户端发请求（`roots/list`、`sampling/createMessage`、`elicitation/create`），而是返回 `resultType: "input_required"` 的结果，客户端补上 `inputResponses` 重发原请求 |
| `resultType` | 所有结果都带这个字段，普通结果是 `"complete"`。旧版服务端的结果没有这个字段，客户端按 `"complete"` 处理 |
| 断流处理 | Streamable HTTP 不再通过 `Last-Event-ID` 续传。服务端将客户端断开视为取消，已提交的写入仍可能生效。若要继续请求，须换新的 JSON-RPC ID。重试同一笔写入时要保留业务幂等键，没有可靠去重机制时先查执行结果。见 [工具调用超时](../tool-orchestration/README.md) |
| 缓存提示 | `server/discover`、`tools/list`、`prompts/list`、`resources/list`、`resources/read`、`resources/templates/list` 的结果必须带 `ttlMs` 和 `cacheScope`（新的 `CacheableResult` 接口）。`ttlMs` 是以毫秒计的新鲜度提示，客户端可以据此缓存、少轮询；`cacheScope` 取 `"public"` 或 `"private"`，决定共享的中间层能不能缓存。服务端还应当按确定的顺序返回工具，方便客户端缓存，也能提高 prompt 缓存命中率 |
| 弃用 | Roots、Sampling、Logging 三个功能标为弃用（仍可用，新实现不应再支持）。迁移建议：目录或文件用工具参数、资源 URI 或服务端配置传，代替 Roots；直接调模型 API，代替 Sampling；日志写 stderr 或用 OpenTelemetry，代替 Logging |
| 错误码 | 资源不存在的错误码从 -32002 改为 -32602（Invalid Params），和 JSON-RPC 规范对齐（SEP-2164） |

以上按 [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog) 整理，2026-12 查阅。

假设客户端从实例 A 列出工具，再向实例 B 发起调用。旧版若依赖 A 保存的协商状态，B 就需要读取共享会话，或让网关将请求转回 A。新版允许 B 从请求中读出版本和能力。但如果工具操作的是 A 在本机创建的临时文件，B 仍需能访问这个文件。跨请求的业务状态需要单独设计。

[兼容两版的客户端](https://modelcontextprotocol.io/specification/2026-07-28/basic/lifecycle)要按传输方式判断服务端支持哪个版本。

- [stdio](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio#backward-compatibility) 先调用 `server/discover`。收到 `DiscoverResult` 后选择双方支持的版本。探测超时或收到无法识别为新版的错误时，回退到 `initialize`。
- [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http#backward-compatibility) 可先发送新版请求。遇到 HTTP 400 时先读响应体。正文为空或不含可识别的新版错误时，才回退到旧版握手。

两种传输中，`-32022` 都说明服务端能理解新版协议。客户端应检查 `data.supported`，按双方共同支持的版本重试。若无共同版本，向调用方报告不兼容。

### 6.6 实现：JSON-RPC Server/Client 模拟

示例用内存中的单行 JSON 字符串模拟 stdio。每个 `Server` 实例只处理一条旧版连接。客户端预先选定版本，示例只实现初始化、发现、列举和调用工具的必要字段，不含 HTTP 和自动回退。运行后检查以下行为。

1. 两版都能完成 `tools/list` 和 `tools/call`；旧版必须先握手，新版不握手直接调；
2. 未知工具返回 JSON-RPC `error`（协议错误），参数越界返回 `isError: true` 的 `result`（执行错误）；
3. 两个实例使用同一套工具和数据时，新版客户端可跨实例列举和调用工具。
4. 版本不支持时返回 -32022 并列出支持的版本；坏 JSON 返回 -32700，未知方法返回 -32601，通知没有回复。

```python
# MCP 风格的 JSON-RPC Server/Client 最小模拟（内存里传字符串，模拟 stdio 的“一行一条消息”）
# 同时支持两版：2025-11-25（initialize 握手，有会话状态）和 2026-07-28（无状态，每个请求在 _meta 里带版本和能力）
import json

V_OLD, V_NEW = "2025-11-25", "2026-07-28"
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602
UNSUPPORTED_VERSION = -32022            # 2026-07-28 的 UnsupportedProtocolVersion
PV, CC = "io.modelcontextprotocol/protocolVersion", "io.modelcontextprotocol/clientCapabilities"


class Server:
    def __init__(self, versions=(V_NEW, V_OLD)):
        self.versions = list(versions)
        self.negotiated = self.initialized = False  # 旧版握手分两步
        self.tools = [{
            "name": "kb_search",
            "description": "在知识库里按关键词搜文章，返回标题列表。limit 默认 3，最大 10。",
            "inputSchema": {"type": "object", "properties": {"query": {"type": "string"},
                                                              "limit": {"type": "integer"}},
                            "required": ["query"]},
        }]
        self.docs = ["KV Cache 入门", "KV 量化", "前缀缓存", "工具调用"]

    def handle(self, line):
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return self._err(None, PARSE_ERROR, "Parse error")
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            return self._err(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "Invalid Request")
        if "id" not in msg:              # 通知：服务端不能回复
            if msg["method"] == "notifications/initialized" and self.negotiated:
                self.initialized = True
            return None
        mid, method, params = msg["id"], msg["method"], msg.get("params", {})
        if not isinstance(params, dict) or not isinstance(params.get("_meta", {}), dict):
            return self._err(mid, INVALID_PARAMS, "params and _meta must be objects")
        meta = params.get("_meta", {})

        if method == "initialize":       # 旧版握手：协商版本和能力
            if V_OLD not in self.versions:
                return self._err(mid, METHOD_NOT_FOUND, f"Use MCP {V_NEW}")
            # 本例只支持一种旧版，其他旧版提议也只能协商到 V_OLD。
            if not all(k in params for k in ("protocolVersion", "clientInfo", "capabilities")):
                return self._err(mid, INVALID_PARAMS, "missing initialization fields")
            self.negotiated = True
            return self._ok(mid, {"protocolVersion": V_OLD, "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "demo", "version": "0.1"}})
        new = PV in meta or CC in meta or method == "server/discover" or V_OLD not in self.versions
        if new:
            if V_NEW not in self.versions:
                return self._err(mid, METHOD_NOT_FOUND, "legacy server")
            if not isinstance(meta.get(PV), str) or not isinstance(meta.get(CC), dict):
                return self._err(mid, INVALID_PARAMS, "invalid protocolVersion or clientCapabilities")
            if meta[PV] != V_NEW:
                return self._err(mid, UNSUPPORTED_VERSION, "Unsupported protocol version",
                                 {"supported": self.versions, "requested": meta[PV]})
        elif not self.initialized:
            return self._err(mid, INVALID_REQUEST, "not initialized")

        cache = {"ttlMs": 60000, "cacheScope": "private"} if new else {}
        if method == "server/discover":
            return self._ok(mid, {"supportedVersions": self.versions, "capabilities": {"tools": {}}, **cache}, new)
        if method == "tools/list":
            return self._ok(mid, {"tools": self.tools, **cache}, new)
        if method == "tools/call":
            tool = next((t for t in self.tools if t["name"] == params.get("name")), None)
            if tool is None:             # 第一类：协议错误。请求本身有问题，模型多半修不好
                return self._err(mid, INVALID_PARAMS, f"Unknown tool: {params.get('name')}")
            args = params.get("arguments", {})
            if not isinstance(args, dict):
                return self._err(mid, INVALID_PARAMS, "arguments must be an object")
            if not isinstance(args.get("query"), str):
                return self._ok(mid, {"content": [{"type": "text", "text": "须提供字符串 query"}],
                                      "isError": True}, new)
            limit = args.get("limit", 3)
            if type(limit) is not int or not 1 <= limit <= 10:   # 第二类：工具执行错误，放在 result 里
                return self._ok(mid, {"content": [{"type": "text", "text":
                                f"limit 必须是 1 到 10 的整数，收到 {limit!r}。请改用 limit=10 或更小的值。"}],
                                      "isError": True}, new)
            hits = [d for d in self.docs if args["query"] in d][:limit]
            return self._ok(mid, {"content": [{"type": "text", "text": "\n".join(hits)}], "isError": False}, new)
        return self._err(mid, METHOD_NOT_FOUND, f"Method not found: {method}")

    @staticmethod
    def _ok(mid, result, new=False):
        if new:
            result = {"resultType": "complete", **result,
                      "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "demo", "version": "0.1"}}}
        return json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}, ensure_ascii=False)

    @staticmethod
    def _err(mid, code, message, data=None):
        e = {"code": code, "message": message, **({"data": data} if data is not None else {})}
        return json.dumps({"jsonrpc": "2.0", "id": mid, "error": e}, ensure_ascii=False)


class Client:
    def __init__(self, server, version):
        self.server, self.version, self.next_id = server, version, 0

    def request(self, method, params=None):
        self.next_id += 1
        params = dict(params or {})
        if self.version == V_NEW:
            params["_meta"] = {PV: self.version, CC: {},
                               "io.modelcontextprotocol/clientInfo": {"name": "c", "version": "0"}}
        line = json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        assert "\n" not in line          # stdio 传输：一条消息一行，消息里不能有换行
        resp = json.loads(self.server.handle(line))
        assert resp["id"] == self.next_id
        return resp

    def notify(self, method):
        line = json.dumps({"jsonrpc": "2.0", "method": method})
        assert self.server.handle(line) is None

    def connect(self):
        if self.version == V_OLD:        # 旧版：initialize → initialized 通知，之后才能发别的请求
            r = self.request("initialize", {"protocolVersion": V_OLD, "capabilities": {},
                                            "clientInfo": {"name": "c", "version": "0"}})
            assert r["result"]["protocolVersion"] == V_OLD
            self.notify("notifications/initialized")
        return self


def to_tool_result(resp, call_id):
    """Host 把 MCP 的响应翻译成 Function Calling 的 tool_result。两类错误都回给模型，但含义不同。"""
    if "error" in resp:
        return {"tool_use_id": call_id, "is_error": True,
                "content": f"协议错误 {resp['error']['code']}：{resp['error']['message']}"}
    r = resp["result"]
    if r.get("resultType", "complete") != "complete":
        raise ValueError("中间结果应交给交互流程，不能作为工具终态")
    # 本例接收文本块。多模态或纯结构化结果需要相应的宿主适配器。
    blocks = r.get("content", [])
    if not blocks or any(b.get("type") != "text" for b in blocks):
        raise ValueError("当前工具预期非空的文本块列表")
    return {"tool_use_id": call_id, "is_error": r.get("isError", False),
            "content": "\n".join(b["text"] for b in blocks)}


parts = [{"type": "text", "text": v} for v in ("unit: pass", "lint: fail")]
assert to_tool_result({"result": {"content": parts}}, "q") == {
    "tool_use_id": "q", "is_error": False, "content": "unit: pass\nlint: fail"}
for intermediate in ({"resultType": "input_required"}, {"content": []}):
    try:
        to_tool_result({"result": intermediate}, "q")
    except ValueError:
        pass
    else:
        raise AssertionError("不能静默省略尚未完成的步骤或不支持的结果")


for version in (V_OLD, V_NEW):
    srv = Server()
    c = Client(srv, version).connect()
    tools = c.request("tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["kb_search"]
    ok = c.request("tools/call", {"name": "kb_search", "arguments": {"query": "KV", "limit": 2}})
    assert ok["result"]["content"][0]["text"] == "KV Cache 入门\nKV 量化"
    # 第一类：未知工具 → JSON-RPC error，没有 result
    e1 = c.request("tools/call", {"name": "kb_delete", "arguments": {}})
    assert "result" not in e1 and e1["error"]["code"] == INVALID_PARAMS
    # 第二类：参数越界 → 正常的 result，isError=True，文字告诉模型怎么改
    e2 = c.request("tools/call", {"name": "kb_search", "arguments": {"query": "KV", "limit": 50}})
    assert "error" not in e2 and e2["result"]["isError"] is True and "limit=10" in e2["result"]["content"][0]["text"]
    # 两版的差别：只有新版结果带 resultType；只有旧版服务端记着连接状态
    assert ("resultType" in ok["result"]) == (version == V_NEW)
    assert srv.initialized == (version == V_OLD)
    assert to_tool_result(e2, "toolu_9")["is_error"] and to_tool_result(e1, "toolu_8")["content"].startswith("协议错误")

    for args in ({}, {"query": 7}, {"query": "KV", "limit": True}):
        assert c.request("tools/call", {"name": "kb_search", "arguments": args})["result"]["isError"]

# 只有 initialized 通知，缺少 initialize 请求，旧版仍未完成握手。
legacy = Client(Server(), V_OLD)
legacy.notify("notifications/initialized")
assert "error" in legacy.request("tools/list")
assert "error" in legacy.request("tools/list", {"_meta": {PV: V_OLD, CC: {}}})
# 新版可以跨实例调用。列表和发现结果还要包含缓存提示。
c = Client(Server(), V_NEW)
for method in ("server/discover", "tools/list"):
    result = c.request(method)["result"]
    assert result["cacheScope"] == "private" and result["ttlMs"] == 60000
c.server = Server()
assert "result" in c.request("tools/call", {"name": "kb_search", "arguments": {"query": "缓存"}})
# 只懂旧版的服务端可能不认识探测方法。示例选择返回 -32601。
old_only = Client(Server(versions=(V_OLD,)), V_NEW)
assert old_only.request("server/discover")["error"]["code"] == METHOD_NOT_FOUND
assert Client(old_only.server, V_OLD).connect().request("tools/list")["result"]["tools"]
# 新版服务端能识别请求，但不支持所声明的版本。
s = Server(versions=(V_NEW,))
probe = Client(s, V_OLD)  # 手动提供 _meta，避免 Client 自动写入 V_NEW
assert "error" in probe.request("initialize")
assert probe.request("tools/list", {"_meta": {PV: V_NEW}})["error"]["code"] == INVALID_PARAMS
r = probe.request("server/discover", {"_meta": {PV: "1900-01-01", CC: {}}})
assert r["error"]["code"] == UNSUPPORTED_VERSION and r["error"]["data"]["supported"] == [V_NEW]
# JSON-RPC 层的错误：坏 JSON、未知方法；通知没有回复
s = Server()
assert json.loads(s.handle("{oops"))["error"]["code"] == PARSE_ERROR
assert Client(s, V_NEW).request("tools/delete")["error"]["code"] == METHOD_NOT_FOUND
print("ok")
```

这里的 `to_tool_result` 只处理示例中的单个文本块，按 Anthropic 消息格式将 `isError` 映射到 `is_error`。实际适配器还要处理多块结果，并维护模型侧工具名到具体服务端及原工具名的映射。两个服务端都提供 `search` 时，Host 可以分别暴露为 `docs_search` 和 `issues_search`，调用时再还原原名。

#### 接口返回后谁来作决定

要把 `tools/call` 接到模型循环，宿主必须先识别返回形态，再决定是否形成终态。上面的 `to_tool_result` 只负责转换本例中的文本，不实现完整的客户端交互。以下处理依据 [MCP 2026-07-28 工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。

| 收到的内容 | 宿主如何处理 |
|---|---|
| JSON-RPC `error` | 保留请求标识与错误类型，先检查方法、工具目录和参数封装 |
| `resultType` 为 `input_required` | 把补充输入请求交给相应交互流程，仍需跟踪原调用 |
| `complete` 且 `isError` 为真 | 根据实际错误判断是否需要更正参数，不能把文本当成查询命中 |
| `complete` 且 `isError` 为假或缺省 | 保留全部受支持的结果块。若工具声明了 `outputSchema`，还要核对 `structuredContent` |

一次构建查询若分别返回单元测试和静态检查两个文本块，只读取第一块就可能漏掉失败项。可以调换这两个独立结果块的顺序，验证解析器始终提取到相同的检查项及状态。若某项根本没有返回，应标为未知。若多个块共同构成有序日志，则必须保留顺序。

### 6.7 代价和 Code execution with MCP

接了很多 MCP Server 以后有两个问题：

- 工具定义一次性全部加载，会占满上下文；
- 中间结果都要经过模型。比如从一个系统读一份长文档再写进另一个系统，整份文档要在上下文里进出两次。

**服务端列出的工具与模型实际看到的工具可以不同。** `tools/list` 支持分页。2025-11-25 版可通过 `listChanged` 声明工具清单变更通知能力，2026-07-28 版的订阅方式见[协议差异](#65-两版协议有状态握手和无状态请求)。Tools 一节写明，实现可以用任何适合自己的界面方式暴露工具，协议不规定具体的交互模型（[Tools，2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)，2026-12 查阅）。所以“接一个 Server 就把它的全部定义塞进每次请求”只是很多 Host 的默认做法，改它不需要改协议。几种改法：

| 做法 | 进上下文的是什么 | 什么时候用 | 代价 |
|---|---|---|---|
| 全量加载 | 所有工具的完整定义 | 工具少、每次请求都会用到 | 定义随 Server 数线性增长，名字相近时更容易选错 |
| 工具搜索 + 延迟加载 | 搜索工具和少数常用工具；搜到的工具才展开 | 工具多、定义大、聚合多个 Server | 多一次搜索；描述写得差就搜不到 |
| 写代码调用（本节下文） | 只读用到的那几个定义文件；数据在沙箱里过滤 | 中间结果大、要在多个系统之间搬数据 | 需要代码执行沙箱 |
| CLI | 一个通用的 shell 工具；命令用法在需要时查 `--help` | 已有成熟命令行工具，Agent 本来就有 shell | 需要沙箱和命令白名单；输出格式不受 schema 约束（推导，非文档结论） |
| Skill | 启动只有元数据；正文和脚本按需读、按需跑 | 要的是“一类事怎么做”，而不只是一个动作 | 宿主的发现范围、描述和显式选择都会影响触发 |

Anthropic 的 [Tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) 文档（2026-12 查阅）把延迟加载说得很具体：请求里仍然发送全部工具定义，`defer_loading: true` 只控制哪些进上下文；被延迟的工具不放进系统提示前缀，搜到后以 `tool_reference` 的形式在对话中展开，所以不会破坏前面的前缀缓存。文档建议工具达到 10 个以上、定义超过 10k token，或聚合多个 MCP Server 时用它；工具少于 10 个、每次都要用到时，直接全量加载更合适。它也建议把最常用的 3 到 5 个工具保持不延迟。

Anthropic 的 [Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp)（2025-11-04）提出：把 MCP Server 呈现成文件系统里的代码 API，Agent 写代码调用。它只读当前任务要用的定义文件，数据在执行环境里过滤后再把结果交给模型。文章的例子里 token 用量从 150,000 降到 2,000，节省 98.7%。代价是需要一个安全的代码执行沙箱，见 [权限、审批与沙箱隔离](../sandbox-permissions/README.md)。

### 6.8 安全原则

MCP 规范首页的 Security and Trust & Safety 一节（新旧两版都有）列了几条原则：

| 原则 | 内容 |
|---|---|
| 用户同意和控制 | 用户必须明确同意并理解所有数据访问和操作，能控制共享什么数据、执行什么动作 |
| 数据隐私 | Host 把用户数据暴露给 Server 之前要取得同意；未经同意不能把资源数据传到别处 |
| 工具安全 | 工具等同于任意代码执行。工具行为的描述（包括注解）要当作不可信，除非来自可信的 Server；调用任何工具之前要取得用户同意 |

2025-11-25 版还有第四条“LLM Sampling Controls”，新版随 Sampling 弃用而去掉。规范承认协议层无法强制这些原则，要求实现方自己做同意和授权流程。

落到工程上：

- **工具描述和返回内容都可能带注入**。第三方 Server 的描述会原样进模型上下文，返回内容也是。按不可信输入处理，见 [Prompt 注入与间接注入](../../governance/safety-reliability/README.md#3-prompt-注入与间接注入)。
- **注解不能当真**。`readOnlyHint` 这类注解只是提示，副作用类别要在自己的注册表里标，见 [工具注册与动态发现](../tool-orchestration/README.md#3-工具注册与动态发现)。
- **`serverInfo` 是自报的**。`server/discover` 页面写明它没有经过验证，只用于展示和日志，客户端不应据此改变行为。
- **最小权限**。远程 Server 要求授权时用 OAuth 拿令牌，只开放当前任务需要的工具；不要求授权的远程 Server 更要限制它能碰的数据。

## 7 A2A

A2A 用于 Agent 之间交换消息、跟踪任务和传递成果。选择协议时要明确由谁决定后续步骤。查询一次构建的运行日志，可以直接调用工具。若把“调查间歇性构建失败”委派给另一个能自行选择诊断步骤的服务，就要考虑它如何请求补充信息、报告进度和交付分析结果。

### 7.1 任务标识

如果诊断服务已创建任务，随后要求指定复现环境，调用方应在原任务上补充输入。发送一条新消息与新建一个诊断任务有不同的成本和副作用。任务、消息与成果之间的关系，以及断线后的恢复方式，见 [A2A 跨服务任务](../../orchestration/multi-agent-runtime/README.md#91-a2a-跨服务任务)。

### 7.2 和 MCP 的分工

同一诊断服务可以通过 A2A 接收任务，在内部通过 MCP 调用 `build_status` 和 `build_log`。诊断服务决定先查看哪个构建、如何对照多次失败、证据不足时要补充什么。MCP 工具也可以承载耗时操作，单看调用是否异步无法确定该用哪种协议。

## 8 Agent Skills 与渐进式加载

### 8.1 把办事规则和工具分开

工具提供可复用的动作，Skill 组织一类任务的判断规则。例如 `list_tests` 返回指定版本通过的测试编号，既可用来列出某次测试结果，也可用来判断两个候选版本能否在同一组基准用例上进行性能比较。后一项任务还需确认测试集、运行环境和可比用例的数量。

按 [Agent Skills 规范](https://agentskills.io/specification)，一个 Skill 用 `SKILL.md` 保存元数据和说明，还可以附带参考资料、脚本和资源。下例给性能对比设定了一个最小样本数，用于展示如何把可检验的条件写进说明。

```markdown
---
name: compare-benchmarks
description: 核对两次基准测试能否逐例比较。只需列出单次通过的用例时，直接查询测试结果。
---

确认测试集版本、硬件环境和计时方式一致，按稳定的用例 ID 对齐两次运行。
至少有三个用例在两次运行中都成功且有完整耗时，才计算配对耗时差。
单独列出失败或缺失的用例，结论仅覆盖参与比较的样本。
```

### 8.2 三级加载

1. **发现**。先提供名称和适用说明。用“列出本次通过的用例”和“比较这两次运行的性能”测试触发条件。若两条请求都加载了整份说明，先检查描述是否写清了适用范围。
2. **读取正文**。确认需要比较后，再读取环境约束、最低样本数和交付要求。若两次运行分别只有 8 和 2 个有效用例，配对数最多为 `min(8, 2) = 2`，可以提前判定样本不足。
3. **按需使用附件**。若两次都至少有三个有效用例，还要按 ID 取交集。宿主可在授权范围内执行核对脚本，只把配对与缺失结果交给模型。只有测试口径不明时，才需进一步读取基准说明。

```python
# 假设测试环境一致，两个集合仅包含成功且耗时完整的用例。
baseline = {"A", "B", "C", "D"}
candidate = {"C", "D", "E", "F"}
assert min(len(baseline), len(candidate)) >= 3
assert baseline & candidate == {"C", "D"}  # 仅两对，未达到本例门槛
assert len(baseline & {"B", "C", "D", "F"}) == 3
```

配对样本足够只说明可以执行上述计算。若慢用例在新版本中都超时，剩下样本的耗时差会高估整体改善，因此还要报告两版的失败率和未配对原因。

一次完整评测可分别记录“应该加载时是否加载”“不相关任务是否误加载”“加载后是否正确执行”和“为此多读了多少 token”。只看成功率，无法分辨描述含糊、附件未找到和算法写错。

### 8.3 实现：算一遍 token 账

下面构造 400 个 Skill（定宽编号，元数据长度相同），token 数用“字符数 / 4”粗估。验证：

1. 每个 Skill 的元数据和正文都落在文档给的量级内；
2. 启动开销严格线性，每加 100 个正好多 100·m；
3. 100 个 Skill 的启动开销约 6 千 token，全量加载是它的 100 倍以上；
4. 本例只把校验脚本的一行输出加入上下文。若宿主读入脚本原文，或脚本打印完整日志，节省的 token 也会随之减少。

```python
# Skills 渐进式加载的 token 账。按 Anthropic 文档的量级：元数据约 100 token/个，正文 5k token 以内，
# 附件和脚本不读不占。token 数用“字符数 / 4”粗估（英文的常见近似；只用来看量级和增长阶）
def tok(text):
    return max(1, len(text) // 4)


def make_skill(i):
    name = f"skill-{i:04d}"                                   # name ≤ 64 字符，小写字母、数字、连字符
    k = f"{i:04d}"                                           # 编号定宽，每个 Skill 的元数据长度相同
    desc = (f"Handles task family {k}: fills report template {k}, validates inputs with scripts/check_{k}.py. "
            f"Use when the user mentions topic-{k}, form-{k} or asks to generate a type-{k} report. "
            f"Do not use for editing existing reports.")       # 写清做什么、什么时候用、什么时候不用
    body = ("## Steps\n" + "Read the request, pick the template, run the check script, fix errors.\n" * 250)
    files = {f"reference/topic_{k}.md": "x" * 40_000, f"scripts/check_{k}.py": "y" * 20_000}
    assert len(name) <= 64 and len(desc) <= 1024
    return {"name": name, "description": desc, "body": body, "files": files}


def startup_cost(skills):
    """第 1 级：每个 Skill 的 name + description 进 system prompt。"""
    return sum(tok(f"- {s['name']}: {s['description']}\n") for s in skills)


def eager_cost(skills):
    """对照：把所有正文和附件一开始全部塞进上下文。"""
    return sum(tok(s["body"]) + sum(tok(v) for v in s["files"].values()) for s in skills)


def task_cost(skills, used, read_files=(), script_output="Validation passed"):
    """一次任务：启动元数据 + 用到的那个 Skill 的正文 + 真正读的附件 + 脚本的输出（脚本源码不进上下文）。"""
    s = skills[used]
    return (startup_cost(skills) + tok(s["body"]) + sum(tok(s["files"][f]) for f in read_files)
            + tok(script_output))


skills = [make_skill(i) for i in range(400)]
m = startup_cost(skills[:1])
B = tok(skills[0]["body"])
assert 50 <= m <= 150 and B < 5_000                          # 和文档给的量级一致

# 1) 启动开销随 Skill 个数线性增长：每加 100 个，多出的 token 数基本相同（名字长度一样）
c = [startup_cost(skills[:n]) for n in (100, 200, 300, 400)]
diffs = [b - a for a, b in zip(c, c[1:])]
assert diffs == [100 * m] * 3                                # 每 100 个正好多 100·m token，严格线性

# 2) 这里 100 个 Skill 的元数据约占 6,000 个 token，全量加载还包含所有附件。
n100 = startup_cost(skills[:100])
assert 5_000 <= n100 <= 15_000
assert eager_cost(skills[:100]) / n100 > 100

# 3) 一次任务的实际开销：启动 + 一份正文，远小于全量
t = task_cost(skills[:100], used=7, read_files=["reference/topic_0007.md"])
assert t < n100 + B + 11_000 and t < eager_cost(skills[:100]) / 50

# 4) 跑脚本比读脚本省：20,000 字符的脚本只换来一行输出
assert tok(skills[7]["files"]["scripts/check_0007.py"]) == 5_000 and tok("Validation passed") == 4

# 5) 线性但不是零：Skill 一多，元数据本身也会挤占窗口。这里每个 60 token，1,000 个就是 6 万；
#    按文档的 ~100 token/个就是 10 万。这时要按场景只挂一部分 Skill，或者先检索再加载元数据
c1000 = startup_cost([make_skill(i) for i in range(1000)])
assert c1000 == 10 * c[0] == 1000 * m
assert (m, B, n100, t) == (60, 4439, 6000, 20443)          # 第 10 节引用这几个数
print("ok")
```

### 8.4 编写约束

[Agent Skills 规范](https://agentskills.io/specification)区分元数据的格式要求与正文的写作建议。前者影响宿主能否正确发现技能，后者影响模型能否高效使用说明。

- `name` 为 1 至 64 个字符，由小写字母、数字和连字符组成。名称与技能目录名一致，不能以连字符开头或结尾，也不能出现连续的连字符。
- `description` 为 1 至 1,024 个字符，说明能力和适用条件。例如，区分“列出测试结果”和“比较两版性能”，有助于避免只查一次记录时误加载整套流程。
- 正文建议控制在 500 行以内。长篇说明可放在 `references/`，用相对路径从 `SKILL.md` 直接引用。可选的 `scripts/` 和 `assets/` 分别存放脚本与资源文件。

### 8.5 和工具、MCP 的区别

假设 `compare-benchmarks` 已经定义了配对规则。查询测试记录可以用本地函数，也可以由多个客户端通过 MCP 访问统一服务。两种实现都能把 `list_tests` 暴露给模型，Skill 说明的配对条件也可以相同。

| 需求变化 | 需要调整的位置 | 保持不变的部分 |
|---|---|---|
| 最少配对数由 3 改为 5 | 更新 Skill 的说明和相应校验脚本 | 记录查询工具 |
| 查询时需要区分硬件型号 | 若原接口未提供该字段，扩展查询工具的输入或输出 | 已确定的配对口径 |
| 编辑器和命令行都要使用查询服务 | 可将共同的查询能力包装成 MCP 服务，由宿主适配定义和返回值 | 各客户端的展示方式 |

接入多个同名工具时，宿主要保存可见名称与服务端、原始工具名之间的映射。[Claude 的技能编写指南](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)建议使用 `ServerName:tool_name`。具体写法取决于宿主提供的命名规则。服务端仍按本次身份和资源校验权限，加载 Skill 或在说明里提到某项操作都不构成授权。

### 8.6 工具目录更新后，Skill 还能按原计划执行吗

`compare-benchmarks` 需要从两套环境分别读取测试记录。两边都提供 `list_tests`，其中一边改用秒返回耗时，另一边仍用毫秒。若两边都返回数值型的 `duration`，仅校验字段类型会把相同耗时误判为相差一千倍。

宿主可以为 Skill 附一份依赖表，记录每个角色应连接的服务、工具原名及业务约定。下例用版本号代表包含计量单位的约定，服务标识来自宿主配置。这些是应用自己的数据，不是 [Agent Skills 规范](https://agentskills.io/specification)要求的字段，也不要求 MCP 返回统一版本号。

```python
required = {"base": ("ci_a", "list_tests", "ms-v1"),
            "candidate": ("ci_b", "list_tests", "ms-v1")}


def check(catalog, allowed):
    for role, binding in required.items():
        if role not in catalog:
            return "工具缺失"
        if catalog[role] != binding:
            return "重新核对来源和单位"
        if binding[:2] not in allowed:
            return "无权调用"
    return "可派发"


access = {spec[:2] for spec in required.values()}
assert check(dict(required, other=("ci_c", "ping", "v2")), access) == "可派发"
assert check({"base": required["base"]}, access) == "工具缺失"
assert check(dict(required, candidate=required["base"]), access) == "重新核对来源和单位"
assert check(dict(required, candidate=("ci_b", "list_tests", "s-v2")), access) == "重新核对来源和单位"
assert check(required, {("ci_a", "list_tests")}) == "无权调用"
```

加载时检查依赖，派发时按最新权限和实际目标复核。若只是新增无关工具，原计划仍可用。若服务方未声明单位，也没有相应的接口约定，宿主无法从数字本身推断单位，应该暂停比较。已发出的请求保留原绑定和调用标识，回执按原请求核对，避免目录刷新改变了历史记录的解释。服务端仍需执行本次请求的权限检查。

### 8.7 Skill 已加载，子 Agent 却找不到工具

先沿着一次调用分开检查三个条件。**可读**决定能否加载技能正文；**可发现**决定目标 Agent 的目录或搜索结果里有没有对应工具；**可执行**取决于当次调用的身份、资源范围和参数。固定加载一个 Skill 只改变加载时机，不能代替文件授权，也不能扩大子 Agent 的工具集合。

以 [Deep Agents 的工具发现](../../../practice/harness/deep-agents.md) 为例，若搜索中间件构建候选集时还不知道加载了哪些技能，本轮搜索就可能漏掉技能点名的工具。即便主 Agent 可以搜索该工具，也要核查子 Agent 是继承目录，还是显式声明了空集合。两种配置都可能在日志里表现为“没有找到工具”。

定位时固定模型输入，分别记录技能读取结果、目录版本、子 Agent 的候选工具名和执行器的授权结论。读取被拒时检查文件策略；已读但候选缺失时检查加载顺序和委派配置；已选中但执行受限时返回明确拒绝。放宽全部工具权限会掩盖前两个问题。

## 9 工具选择错误的排查

按从便宜到贵的顺序查：

1. **看轨迹**：模型看到的工具列表和描述，是不是你以为的那样？工具定义有没有因为截断或拼接错误丢失？聚合多个 MCP Server 时有没有撞名？
2. **给错误分类**：没调用、调错了工具、参数错，还是调用对了但没用好结果？这对应第 5.1 节的四类错误，修法各不相同。
3. **描述问题**：两个工具描述重叠？缺“什么时候不用”？参数格式没写清？参数错多半出在这里。
4. **数量问题**：工具是否太多？按第 5.4 节减少同时可见的工具。
5. **上下文问题**：关键信息被埋在长上下文中间，或者被旧工具结果淹没。返回值太长时先按第 5.3 节收紧。
6. **建评测集**：把出错的请求加进回归集，改描述后对比选择准确率、调用次数和报错数。
7. **最后才考虑训练**：描述和结构都改过仍然不行，再用正确轨迹做微调。

## 10 工具描述与结果传输的词元开销

| 量 | 数字 | 出处 |
|---|---|---|
| 简洁和详细返回的 token | 72 和 206，比值约 0.35 | Writing effective tools |
| Code execution with MCP | 150,000 降到 2,000，省 98.7% | Code execution with MCP |
| Skills 元数据和正文 | 约 100 token/个；5k token 以内 | Agent Skills 文档 |
| 文章撰写时的返回限制 | Claude Code 单次 25,000 token | Writing effective tools |
| ToolLLM 的 API 过滤 | 10,853 个工具（53,190 个 API）留下 3,451 个（16,464 个） | ToolLLM 第 2.1 节 |
| Gorilla 的 APIBench | 94 + 626 + 925 = 1,645 个 API，16,450 条指令 | Gorilla 图 3 |

把元数据、正文与附件分开计量。设有 100 个 Skill，每份元数据 100 个词元，每份正文 5,000 个词元。两种方案都保留元数据，启动时加载所有正文需要 510,000 个词元，只加载一份正文需要 15,000 个词元。若这次任务还要读一份 10,000 词元的附件，后者就变成 25,000。比较方案时要固定附件需求，并按实际加载的正文数量计算。第 8.3 节使用的是另一组自构造材料。

再看同一个窗口还容得下多少工具结果。设总容量为 200,000 个词元，已经加载的材料占 25,000，其他指令、历史消息和待生成的答复共需 15,000。剩下的 160,000 个词元只能容纳六份各 25,000 词元的完整结果。下一次调用要分页或缩小字段范围，不能把单次返回上限当成可用窗口。

```python
# 两个公开示例分别比较返回格式与执行方式，分母不同。
assert round(72 / 206, 2) == 0.35
assert round(1 - 2_000 / 150_000, 3) == 0.987

# 同一份技能目录，改变载入的正文数量。
N, metadata, body = 100, 100, 5_000
startup = N * metadata
one = startup + body
all_loaded = startup + N * body
assert (startup, one, all_loaded) == (10_000, 15_000, 510_000)
assert all_loaded / one == 34

attachment, reserved, limit = 10_000, 15_000, 200_000
available = limit - (one + attachment) - reserved
assert divmod(available, 25_000) == (6, 10_000)
assert limit - all_loaded - attachment - reserved < 0
# 5) ToolLLM 的过滤：10,853 个工具（53,190 个 API）留下 3,451 个工具（16,464 个 API）
assert round(3_451 / 10_853, 2) == 0.32 and round(16_464 / 53_190, 2) == 0.31
# 6) Gorilla 的 APIBench：94 + 626 + 925 = 1,645 个 API，每个 10 条指令
assert 94 + 626 + 925 == 1_645 and 1_645 * 10 == 16_450
print("ok")
```

## 11 在同一份记录里区分三类失败

| 观察到的现象 | 第一份要核对的记录 | 有区分力的实验 |
|---|---|---|
| 构建状态与提交哈希对应错误 | 调用 ID、远端请求号和回填顺序 | 颠倒两次查询的完成顺序，两个提交各自的状态应保持不变 |
| 新增服务后，一部分调用找不到定义 | 分页游标、目录版本和当前轮使用的快照 | 人为中止第二页加载，检查旧目录是否保留，并单独验证已撤销权限 |
| 配对样本不足却输出性能结论 | Skill 的加载记录、运行环境与两组用例 ID | 固定有效样本数，将两组用例的交集从两个增至三个，检查是否按约定开始比较 |

三项实验都可以固定模型输出，在宿主中重放。若重放已能复现错误，先修复适配器或业务判定，再测模型是否会正确选择工具。对应练习见 [工具调用、MCP 与 Skills 题库](questions.md)。

## 资料

- OpenAI，[Function calling](https://developers.openai.com/api/docs/guides/function-calling)，官方文档，查阅于 2026-11
- Anthropic，[Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)、[Define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)、[Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)、[Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)、[Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)，官方文档，查阅于 2026-11
- Anthropic，[Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)，官方文档，查阅于 2026-11
- Anthropic，[Writing effective tools for agents — with agents](https://www.anthropic.com/engineering/writing-tools-for-agents)，2025-09-11
- Anthropic，[Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol)，2024-11-25
- Model Context Protocol，[Architecture overview](https://modelcontextprotocol.io/docs/learn/architecture)，官方文档，查阅于 2026-11
- Model Context Protocol，[Specification 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25)：[Lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)、[Tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)，查阅于 2026-11
- Model Context Protocol，[Specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)：[Key Changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog)、[Lifecycle](https://modelcontextprotocol.io/specification/2026-07-28/basic/lifecycle)、[Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)、[Transports](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)，查阅于 2026-11
- JSON-RPC Working Group，[JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification)，查阅于 2026-11
- Anthropic，[Code execution with MCP: Building more efficient agents](https://www.anthropic.com/engineering/code-execution-with-mcp)，2025-11-04
- Google，[Announcing the Agent2Agent Protocol (A2A)](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/)，2025-04-09
- A2A Project，[A2A Protocol Specification](https://a2a-protocol.org/latest/specification/)（1.0.0）与 [A2A and MCP](https://a2a-protocol.org/latest/topics/a2a-and-mcp/)，查阅于 2026-11
- Anthropic，[Equipping agents for the real world with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)，2025-10-16
- Anthropic，[Agent Skills overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) 与 [Skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)，官方文档，查阅于 2026-11
- Agent Skills，[Overview 与 Specification](https://agentskills.io)，开放标准站点，查阅于 2026-12（格式最初由 Anthropic 开发，作为开放标准发布）
- Anthropic，[Tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)，官方文档，查阅于 2026-12（`defer_loading` 只控制进上下文的部分、何时用工具搜索、与前缀缓存的关系）
- Schick 等，[Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)，arXiv 2302.04761，2023-02
- Patil 等，[Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334)，arXiv 2305.15334，2023-05
- Qin 等，[ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789)，arXiv 2307.16789，2023-07
