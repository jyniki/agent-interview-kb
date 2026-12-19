"""开发框架的调度、运行状态和会话边界。"""
from svgkit import C, SVG, MUTED


def register(fig):
    @fig('langgraph', 'practice/frameworks')
    def langgraph():
        s = SVG(960, 488, 'LangGraph · 并行节点何时读到更新',
                '图按执行步推进。并行节点读取同一版图状态，本步合并后的字段供后续步骤读取。')
        s.box(26, 110, 210, 100, 'StateGraph', ['状态类型、节点与边', '声明汇合条件'], 'front', 16, 14)
        s.box(336, 110, 288, 100, 'Pregel 运行时', ['选择本步就绪的节点', '按图中的依赖关系调度'], 'back', 16, 14)
        s.box(724, 110, 210, 100, '检查点存储', ['按线程定位进度', '可保存任务写入'], 'data', 16, 14)
        s.arrow([(236, 160), (336, 160)], C['front'][1])
        s.tag(286, 160, 'compile', 13, MUTED)
        s.arrow([(624, 160), (724, 160)], C['data'][1], both=True)
        s.tag(674, 160, '读写', 13, MUTED)
        s.group(26, 260, 908, 202, '', 'back')
        s.text(480, 282, '一个执行步 · 节点内部可以调用模型或普通函数', 13, MUTED, anchor='middle')
        s.arrow([(480, 210), (480, 235), (150, 235), (150, 316)], C['back'][1])
        s.box(50, 316, 200, 108, '当前状态', ['提案原文', '版本标识'], 'data', 16, 14)
        s.box(358, 300, 244, 60, '成本估算 → cost', kind='front', size=15)
        s.box(358, 380, 244, 60, '依赖分析 → dependencies', kind='front', size=15)
        s.box(710, 316, 200, 108, '合并状态更新', ['保留两项结论', '下一步可读取'], 'data', 16, 14)
        for y in (330, 410):
            s.arrow([(250, 370), (304, 370), (304, y), (358, y)], C['data'][1])
            s.arrow([(602, y), (656, y), (656, 370), (710, 370)], C['front'][1])
        return s.render()

    @fig('openai-agents-sdk', 'practice/frameworks')
    def agents_sdk():
        s = SVG(960, 504, 'OpenAI Agents SDK · 一次运行的四种去向',
                '普通函数工具默认把结果交回模型；交接会改变当前 Agent，等待批准时由宿主保存运行快照。')
        s.box(28, 102, 240, 98, 'Session', ['对话历史', '可跨多次运行复用'], 'data', 16, 14)
        s.box(360, 102, 240, 98, 'Runner', ['当前 Agent 与模型输入', '处理本轮模型响应'], 'back', 16, 14)
        s.box(692, 102, 240, 98, 'RunState', ['暂停时的运行状态', '待决调用和审批记录'], 'data', 16, 14)
        s.arrow([(268, 151), (360, 151)], C['data'][1], both=True)
        s.tag(314, 151, '历史', 13, MUTED)
        s.arrow([(692, 151), (600, 151)], C['data'][1])
        s.tag(646, 151, '恢复', 13, MUTED)
        for x, label, note, kind in [
            (28, '调用函数', '执行工具并追加结果', 'back'),
            (260, '交接', '切换当前 Agent', 'bus'),
            (492, '暂停', '等待工具审批', 'sec'),
            (724, '返回结果', '结束本次运行', 'front'),
        ]:
            s.box(x, 268, 208, 94, label, note, kind, 16, 14)
            s.arrow([(480, 200), (480, 234), (x + 104, 234), (x + 104, 268)], C['back'][1])
        s.box(28, 412, 440, 64, '继续循环 · 下一轮模型调用', kind='back', size=15)
        s.box(492, 412, 440, 64, '宿主接手 · 处理待决项或验收结果', kind='front', size=15)
        for x in (132, 364, 596, 828):
            s.arrow([(x, 362), (x, 412)], C['back' if x < 480 else 'front'][1])
        return s.render()

    @fig('google-adk', 'practice/frameworks')
    def google_adk():
        s = SVG(960, 500, 'Google ADK · 一次调用的事件如何进入会话',
                '普通异步路径：用户会话可以承载多次调用，事件按调用关联，流式片段不直接写入会话历史。')
        s.box(26, 108, 244, 94, '客户端', ['用户、会话和新消息', '展示执行进度'], 'front', 16, 14)
        s.box(358, 108, 244, 94, 'Runner', ['定位会话', '准备调用上下文'], 'back', 16, 14)
        s.box(690, 108, 244, 94, '会话服务', ['事件历史与状态', '存储后端可替换'], 'data', 16, 14)
        s.arrow([(270, 155), (358, 155)], C['front'][1])
        s.arrow([(602, 155), (690, 155)], C['data'][1], both=True)
        s.tag(646, 155, '会话', 13, MUTED)
        s.box(26, 282, 244, 104, '事件流', ['增量先展示', '按来源和调用标识归类'], 'bus', 16, 14)
        s.box(358, 282, 244, 104, 'NodeRunner', ['执行 LlmAgent 或 Workflow', '输出、路由与状态变化'], 'back', 16, 14)
        s.box(690, 282, 244, 104, '非增量事件', ['追加记录并合并状态', '剔除临时状态字段'], 'data', 16, 14)
        s.arrow([(480, 202), (480, 282)], C['back'][1])
        s.arrow([(358, 334), (270, 334)], C['bus'][1])
        s.arrow([(148, 282), (148, 202)], C['bus'][1])
        s.arrow([(602, 334), (690, 334)], C['data'][1])
        s.arrow([(812, 282), (812, 202)], C['data'][1])
        s.tag(480, 242, '启动节点', 13, MUTED)
        s.tag(148, 242, '返回事件', 13, MUTED)
        s.tag(812, 242, '写入历史', 13, MUTED)
        s.box(26, 418, 908, 58, '应用验收：核对任务输出、错误信息和外部回执。单个 Agent 回复完成，不代表整个任务成功。', kind='gen', size=14)
        return s.render()
