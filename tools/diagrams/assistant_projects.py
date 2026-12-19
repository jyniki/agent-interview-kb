"""个人助理与长期记忆的架构图。"""
from svgkit import SVG, C, DIM, MUTED


def register(fig):
    @fig('openclaw', 'practice/personal-agents')
    def openclaw():
        s = SVG(940, 478, 'OpenClaw · 消息如何找到正确的会话',
                '渠道消息依次确定处理者和对话范围；同一会话的运行按队列调度。')
        s.group(260, 96, 420, 350, 'Gateway · 路由与调度', 'back')
        s.box(30, 138, 192, 98, '渠道适配器', ['账号、发送者', '群组或私聊'], 'front', 17, 14)
        s.box(285, 138, 370, 98, 'resolveAgentRoute', ['按 bindings 选 agentId', '按会话策略构造 sessionKey'], 'back', 17, 14)
        s.box(285, 320, 370, 98, '会话队列', ['先按实际会话串行执行', '再申请全局运行容量'], 'bus', 17, 14)
        s.box(718, 138, 192, 98, '会话存储', ['会话索引', '对话记录'], 'data', 17, 14)
        s.box(718, 320, 192, 98, 'Agent 运行时', ['调用模型和工具', '生成回复与事件'], 'cloud', 17, 14)
        s.box(30, 320, 192, 98, '控制端', ['WebSocket 连接', '发请求、收事件'], 'front', 17, 14)
        s.arrow([(222, 187), (285, 187)], C['front'][1])
        s.arrow([(470, 236), (470, 320)], C['back'][1])
        s.text(482, 284, 'sessionKey', 14, MUTED)
        s.arrow([(222, 369), (285, 369)], C['front'][1], both=True)
        s.arrow([(655, 369), (718, 369)], C['bus'][1], both=True)
        s.arrow([(814, 320), (814, 236)], C['data'][1], both=True)
        s.text(826, 284, '读写', 14, MUTED)
        return s.render()

    @fig('hermes-agent', 'practice/personal-agents')
    def hermes_agent():
        s = SVG(940, 466, 'Hermes Agent · 进入上下文的三条路径',
                '内置记忆提供稳定背景，技能按需展开，旧会话在需要证据时检索。')
        for x, source, details, action, note, kind in [
            (30, '内置记忆', 'MEMORY.md 和 USER.md', '会话开始时读取', '固定本次系统提示中的快照', 'data'),
            (340, '技能目录', '技能名、描述及配套文件', 'skill_view', '按任务读取正文或指定附件', 'back'),
            (650, '历史会话', '过去的消息与工具记录', 'session_search', '找回相关对话中的细节', 'cloud'),
        ]:
            s.box(x, 102, 260, 76, source, details, kind, 17, 14)
            s.arrow([(x + 130, 178), (x + 130, 222)], C[kind][1])
            s.box(x, 222, 260, 76, action, note, kind, 17, 14)
            s.arrow([(x + 130, 298), (x + 130, 348)], C[kind][1])
        s.box(30, 348, 880, 84, '当前回合 · 模型与工具',
              'memory 工具可以更新持久条目；更新结果可供本轮参考，新的快照在下次加载时生效。', 'front', 17, 14)
        return s.render()

    @fig('hindsight', 'practice/memory')
    def hindsight():
        s = SVG(940, 498, 'Hindsight · 从事件到可检索的证据',
                'bank_id 决定记忆范围。后台归纳具有独立的完成时间，查询可以直接利用已写入的事实。')
        s.group(30, 96, 880, 215, '记忆库 · Bank', 'data')
        s.box(52, 148, 208, 106, 'Retain', ['抽取事件、实体和时间', '归一化并建立索引'], 'front', 17, 14)
        s.box(352, 148, 236, 106, '原始事实', ['World · 外部事实', 'Experience · 自身经历'], 'data', 17, 14)
        s.box(680, 148, 208, 106, 'Observation', ['归纳多条事实', '保留支持证据'], 'bus', 17, 14)
        s.arrow([(260, 201), (352, 201)], C['front'][1])
        s.arrow([(588, 201), (680, 201)], C['bus'][1], dashed=True)
        s.text(634, 186, '后台', 14, MUTED, anchor='middle')
        s.box(52, 368, 208, 96, 'Recall', ['返回检索结果', '由调用方使用证据'], 'back', 17, 14)
        s.box(352, 368, 236, 96, '检索与排序', ['语义、关键词、图和时间', '融合、重排、预算裁剪'], 'back', 17, 14)
        s.box(680, 368, 208, 96, 'Reflect', ['结合证据进行推理', '生成综合回答'], 'cloud', 17, 14)
        s.arrow([(470, 254), (470, 368)], C['data'][1])
        s.arrow([(784, 254), (784, 333), (552, 333), (552, 368)], C['bus'][1])
        s.arrow([(352, 416), (260, 416)], C['back'][1])
        s.arrow([(588, 416), (680, 416)], C['back'][1])
        return s.render()

    @fig('mem0', 'practice/memory')
    def mem0():
        s = SVG(940, 480, 'Mem0 OSS · Python 同步接口的读写路径',
                '以普通文本记忆为例。add 接收作用域参数，search 通过 filters 指定检索范围。')
        s.box(30, 100, 214, 96, 'add · 默认抽取', ['消息与近期上下文', '同范围相关记忆'], 'front', 17, 14)
        s.box(348, 100, 244, 96, '抽取候选事实', ['模型生成条目', '按文本哈希过滤重复项'], 'back', 17, 14)
        s.box(696, 100, 214, 96, 'add · infer=False', ['跳过模型抽取', '按合格消息直接创建'], 'front', 17, 14)
        s.box(348, 246, 244, 76, '记忆记录', 'ID、文本、向量、元数据', 'data', 17, 14)
        s.box(30, 246, 214, 76, '按 ID 修改', 'update / delete', 'bus', 17, 14)
        s.box(696, 246, 214, 76, '变更历史', 'history', 'data', 17, 14)
        s.box(30, 372, 214, 76, 'search', '查询与范围过滤条件', 'front', 17, 14)
        s.box(348, 372, 244, 76, '候选与评分', '稠密检索、关键词、实体信号', 'back', 17, 14)
        s.box(696, 372, 214, 76, '应用层', '判断适用性后注入上下文', 'cloud', 17, 14)
        for start, end in [(244, 348), (592, 696)]:
            for y in (284, 410):
                s.arrow([(start, y), (end, y)], DIM)
        s.arrow([(244, 148), (348, 148)], C['front'][1])
        s.arrow([(470, 196), (470, 246)], C['back'][1])
        s.arrow([(803, 196), (803, 220), (556, 220), (556, 246)], C['front'][1])
        s.arrow([(470, 322), (470, 372)], C['data'][1])
        return s.render()
