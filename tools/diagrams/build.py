#!/usr/bin/env python3
"""生成知识库的全部配图（首页、知识章、设计题、论文精读、面试方法）。SVG 是生成物，改图改这里的函数。

用法：
  python3 tools/diagrams/build.py            写出全部 SVG
  python3 tools/diagrams/build.py --check    只比对：生成结果和仓库里的文件不一致、或有版面问题时退出码为 1
  python3 tools/diagrams/build.py ppo-vs-grpo  只生成指定的图

改图：改这里对应的函数，运行本脚本，再用 tools/diagrams/render.sh 渲染成 PNG 检查版面。
图里的每个数字都要在引用这张图的文档里出现过。设计规则见 tools/diagrams/README.md。
"""
from __future__ import annotations

import argparse
from importlib import import_module
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svgkit import SVG, MUTED, DIM, BG, PANEL, C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "kb"
sys.path.insert(0, str(ROOT / "skills" / "interview-coach" / "scripts"))


FIGS: dict[str, tuple[Path, callable]] = {}
G, P, CY, Y, R, O = (C[k][1] for k in ("back", "data", "front", "cloud", "sec", "bus"))


def fig(name: str, where: str):
    """注册一张图。where 是 kb/ 下的章节目录；写 "/" 表示仓库根目录的 assets/。"""
    def deco(fn):
        if name in FIGS:
            raise ValueError(f"配图名称重复：{name}")
        base = ROOT if where == "/" else KB / where
        FIGS[name] = (base / "assets" / f"{name}.svg", fn)
        return fn
    return deco


def fan(s: SVG, x0, y0, xs, y1, mid=None, color=DIM, width=1.5):
    """从 (x0, y0) 往下分叉到每个 x，终点 y1；mid 是横线的 y。"""
    mid = mid if mid is not None else (y0 + y1) / 2
    for x in xs:
        s.arrow([(x0, y0), (x0, mid), (x, mid), (x, y1)] if x != x0 else [(x0, y0), (x0, y1)], color=color, width=width)


# ---------------------------------------------------------------- 首页（仓库根目录 assets/）

@fig("atlas", "/")
def atlas() -> str:
    s = SVG(960, 642, "Agent 技术全景  /  从任务到验证",
            "按职责查找技术问题。上半部是运行依赖，下半部是支撑与改进系统的四个领域。")
    s.box(28, 96, 904, 62, "应用  ·  知识问答、编程助手、个人助理与研究系统", kind="front", size=19)
    s.arrow([(480, 158), (480, 189)], CY, width=2)
    s.box(28, 191, 904, 62, "服务  ·  接入请求、推送事件、保存任务、记录调用轨迹", kind="back", size=18)
    fan(s, 480, 253, [170, 480, 790], 283, color=G, width=2)
    for x, top, a, b, bot, c, d, kind in [
            (28, "上下文", "提示、压缩、长期记忆", "本轮要保留哪些事实？", "数据", "文档解析、检索与查询", "证据来自哪里？", "data"),
            (338, "执行", "模型调用与终止条件", "下一步该做什么？", "工具", "函数调用、MCP 与沙箱", "如何验证动作结果？", "back"),
            (648, "编排", "路由、分工与协作", "谁来处理各项子任务？", "治理", "身份、授权和人工接管", "哪些操作需要确认？", "bus")]:
        s.box(x, 285, 284, 90, top, [a,b], kind=kind, size=19, sub_size=15)
        s.arrow([(x+142,375), (x+142,403)], C[kind][1], width=2)
        s.box(x, 405, 284, 90, bot, [c,d], kind=kind, size=19, sub_size=15)
    s.line(28, 520, 932, 520, dashed=True)
    for i, (title, line) in enumerate([("模型基础", "Transformer 与 GPU"), ("推理", "显存、调度与成本"),
                                       ("评测", "验收、对照与回归"), ("训练", "轨迹、偏好与奖励")]):
        s.box(28 + i*229, 544, 217, 74, title, line, kind="cloud", size=18, sub_size=15)
    return s.render()


@fig("overview", "/")
def overview() -> str:
    s = SVG(960, 600, "系统组成  /  谁决定、谁执行、谁保存结果",
            "箭头表示模块依赖。权限、监督、可观测性与验收标准约束多个模块。")
    s.box(36, 105, 658, 70, "应用与交互", "接收目标    ·    展示进度    ·    请求确认", kind="front", size=20, sub_size=15)
    s.box(36, 222, 658, 86, "执行循环与任务编排", "装配输入    ·    选择下一步    ·    检查预算    ·    记录进度", kind="back", size=21, sub_size=16)
    s.arrow([(365, 175), (365, 220)], CY, width=2)
    fan(s, 365, 308, [139, 365, 591], 360, color=G, width=2)
    for x, title, sub, kind in [(36, "上下文与记忆", ["本轮的必要事实", "历史与用户偏好"], "data"),
                                (262, "模型服务", ["生成候选动作", "批处理与缓存"], "cloud"),
                                (488, "工具与检索", ["获取证据", "读取或变更外部状态"], "bus")]:
        s.box(x, 360, 206, 112, title, sub, kind=kind, size=18, sub_size=15)
    s.arrow([(591, 472), (591, 505)], O, width=2)
    s.box(36, 506, 658, 62, "外部系统  ·  知识索引、业务服务与执行环境", kind="gen", size=17)
    s.group(728, 105, 202, 463, "跨模块约束", kind="sec")
    for i, (title, sub) in enumerate([("权限", "谁能替谁操作"), ("人工监督", "何时需要确认"), ("可观测性", "怎样定位失败"), ("验收标准", "怎样判定完成")]):
        s.box(742, 151 + i * 102, 174, 88, title, sub, kind="sec", size=17, sub_size=14)
    return s.render()


@fig("request", ".")
def request() -> str:
    s = SVG(960, 603, "在线请求  /  从模型决策到结果验收",
            "沿时间向下阅读。图中展示一次工具调用成功且答案通过验收的路径。")
    xs = [112, 356, 600, 844]
    for x, (label, kind) in zip(xs, [("用户界面", "front"), ("运行时", "back"), ("模型", "cloud"), ("工具服务", "bus")]):
        s.box(x - 87, 98, 174, 52, label, kind=kind, size=18)
        s.line(x, 150, x, 550, dashed=True)
    for n, (src, dst, label, color) in enumerate([
        (0, 1, "提交目标与约束", CY), (1, 2, "装配上下文与工具定义", G),
        (2, 1, "提出工具名与参数", Y), (1, 3, "检查权限、参数和预算后发起调用", G),
        (3, 1, "返回调用结果与证据", O), (1, 2, "按调用标识写回结果", G),
        (2, 1, "生成候选答案", Y), (1, 0, "验收通过，交付结果", G)]):
        y = 189 + 48 * n
        s.arrow([(xs[src], y), (xs[dst], y)], color, width=2)
        s.tag((xs[src] + xs[dst]) / 2, y - 7, label, size=15, fill=color)
    s.text(480, 579, "验收未通过时，运行时可在预算内补查，也可以停止并说明尚未完成的部分。", size=15, anchor="middle")
    return s.render()


@fig("improvement", ".")
def improvement() -> str:
    s = SVG(960, 552, "离线改进  /  先定位失败，再选择要改的部分",
            "保留独立的验收样本。训练是可选分支，任一候选版本都要经过同一套评测。")
    s.box(32, 107, 234, 78, "脱敏轨迹与人工标注", "复查失败与抽样偏差", kind="front", size=16, sub_size=14)
    s.box(357, 107, 246, 78, "按任务来源分组", "同源样本放在同一侧", kind="data", size=17, sub_size=14)
    s.box(694, 107, 234, 78, "独立验收集", "冻结任务与判分规则", kind="sec", size=17, sub_size=14)
    s.arrow([(266,146), (355,146)], CY, width=2)
    s.arrow([(603,146), (692,146)], R, width=2)
    s.arrow([(480,185), (480,238)], P, width=2)
    s.tag(480, 216, "开发与训练样本", size=14, fill=P)
    s.box(32, 240, 571, 60, "重放失败  ·  找出首次偏离预期的位置", kind="data", size=17)
    fan(s, 317, 300, [163, 472], 346, color=P, width=2)
    s.box(32,346,262,82,"工程修改", "检索、提示、工具或状态机", kind="back", size=18, sub_size=14)
    s.box(341,346,262,82,"可选的模型训练", "构造示范或可验证反馈", kind="cloud", size=18, sub_size=14)
    s.arrow([(163,428), (163,458), (317,458), (317,480)], G, width=2)
    s.arrow([(472,428), (472,458), (317,458), (317,480)], Y, width=2)
    s.box(32,482,571,48,"冻结候选版本  ·  记录代码、数据、配置和模型", kind="gen", size=16)
    s.arrow([(603,506), (811,506), (811,431)], CY, width=2)
    s.arrow([(811,185), (811,238)], R, width=2)
    s.box(694,240,234,188,"与基线配对比较", ["哪些任务退步了？", "严重错误有无增加？", "延迟与成本是否达标？", "决定发布或保留原版"], kind="front", size=18, sub_size=15)
    return s.render()


@fig("coach-plan", "/")
def coach_plan() -> str:
    s = SVG(960, 438, "学习计划  /  每天一小时，今天从哪里读起？",
            "教学示例    harness 方向    ·    每天 60 分钟    ·    周日只复习")
    s.text(32, 113, "Agent 架构与设计模式", size=23, weight=700)
    s.text(928, 113, "160 分钟，分 5 天学完", size=19, fill=CY, anchor="end")
    for i, date in enumerate(("12/16", "12/17", "12/18", "12/19", "12/20", "12/21")):
        x = 32 + i * 152
        s.text(x + 68, 168, date, size=17, anchor="middle", fill=MUTED)
        if i == 4:
            s.box(x, 189, 136, 108, "复习日", kind="gen", size=18)
        elif i == 5:
            s.box(x, 189, 136, 47, "下一章 20", kind="data", size=16)
            s.box(x, 250, 136, 47, "本章 16", kind="front", size=16)
        else:
            s.box(x, 189, 136, 108, "36 分钟", kind="front", size=19)
    s.line(32, 335, 928, 335)
    s.text(32, 383, "下一步", size=18, weight=700, fill=G)
    s.text(138, 383, "用 today 查看今天分到的阅读时间，整章学完再用 learned 标记。", size=18)
    return s.render()


@fig("coach-review", "/")
def coach_review() -> str:
    s = SVG(960, 424, "错题复习  /  下一次什么时候再答？",
            "教学示例    harness-jobs-002    ·    手动记录两次独立作答")
    s.text(32, 120, "任务总限时 180 秒，已用 110 秒，还要留 35 秒验收。", size=21, weight=600)
    s.text(32, 159, "生成过程最多还能用多久？", size=21, weight=600)
    for i, (title, sub, kind) in enumerate([
            ("12/16   首次作答", ["漏掉验收时间", "记录 0 分"], "sec"),
            ("12/17   再次作答", ["到期原因：上次 0 分", "独立答对，记录 2 分"], "back"),
            ("12/19   下次复习", ["再追问一步", "超时等于任务取消吗？"], "cloud")]):
        x = 32 + 316 * i
        s.box(x, 204, 264, 120, title, sub, kind=kind, size=19, sub_size=16, sub_fill="white")
        if i < 2:
            s.arrow([(x + 264, 264), (x + 314, 264)], color=C[kind][1], width=2)
    s.text(32, 383, "复盘", size=18, weight=700, fill=G)
    s.text(112, 383, "180 − 110 − 35 = 35 秒。本地停止等待时，远端仍可能继续执行。", size=18)
    return s.render()


@fig("coach-mock", "/")
def coach_mock() -> str:
    s = SVG(960, 452, "模拟面试  /  先答完，再看哪一题需要重讲",
            "教学示例    harness 方向    ·    题面节选    ·    成绩由演示者录入")
    s.text(923, 65, "4 / 8 分", size=32, weight=700, fill=CY, anchor="end")
    for i, (qid, question, score) in enumerate([
            ("harness-events-001", "重连后按钮重复，后台也执行了两次吗？", 1),
            ("harness-jobs-001", "超时重派后，旧进程的文件能直接发布吗？", 2),
            ("core-agent-006", "企业知识库问答，怎样选择架构？", 0),
            ("core-agent-005", "模型决定下一步，有哪些代价？", 1)]):
        y = 100 + 63 * i
        color = (R, Y, G)[score]
        s.rect(30, y, 900, 52, PANEL, stroke=R if score == 0 else "none", rx=9)
        s.text(48, y + 33, qid, size=16, fill=MUTED)
        s.text(275, y + 33, question, size=18, weight=600)
        s.text(910, y + 33, f"{score} / 2", size=19, weight=700, fill=color, anchor="end")
    s.text(32, 391, "重答第三题", size=18, weight=700, fill=R)
    s.text(166, 391, "先给出单次检索的方案。若制度相互引用，什么时候才需要追加查询？", size=18)
    return s.render()


@fig("coach-project", "/")
def coach_project() -> str:
    s = SVG(960, 462, "项目追问  /  检索命中后，模型看到了证据吗？",
            "虚构项目    产品手册问答    ·    chain-rag-01    ·    四层追问节选")
    s.box(30, 99, 270, 297, "前十命中率", ["32 / 40 = 80%", "", "每题一条必要证据", "按文本块编号追踪"],
          kind="data", size=22, sub_size=18, sub_fill="white")
    for i, (stage, prompt) in enumerate([
            ("链路", "关键词和向量检索的结果怎样合并？"),
            ("指标", "命中率的分母是什么？怎样判断答对？"),
            ("归因", "证据在哪一步被丢掉，或没有被采用？"),
            ("取舍", "保留两路检索比只用一路多解决了哪些问题？")]):
        y = 125 + 81 * i
        if i < 3:
            s.line(364, y + 19, 364, y + 62, color=DIM, width=2)
        s.circle(364, y, 19, CY)
        s.text(364, y + 6, str(i + 1), size=17, weight=700, fill=BG, anchor="middle")
        s.text(404, y + 6, stage, size=19, fill=CY, weight=700)
        s.text(474, y + 6, prompt, size=18)
    s.text(32, 431, "先画出从手册到模型输入的路径，标出自己负责的一段。每答完一层，再看下一问。", size=17)
    return s.render()


@fig("coach-dataflow", "/")
def coach_dataflow() -> str:
    s = SVG(960, 540, "interview-coach 的数据流",
            "复习状态不落盘：每次运行都把事件日志按日期重放一遍，再交给各命令使用")
    s.box(24, 110, 176, 104, "写入命令", ["learned  学完章节", "record  一次作答", "debrief  面试真题"], kind="front")
    s.box(24, 246, 176, 70, "undo", "删掉最后一条作答", kind="sec")
    s.box(258, 116, 196, 180, "events.jsonl",
          ["唯一的事实来源", "", "learned  章节, 日期", "attempt  题号, 得分, 来源", "custom  自记题原文"], kind="data")
    s.box(512, 110, 184, 192, "replay()",
          ["按日期排序", "同一天保持写入顺序", "", "逐条 apply_attempt：", "同天重复不计入", "提示作答封顶 1 分", "面试题优先"],
          kind="back")
    s.box(740, 110, 200, 96, "每题的 Item", ["due · streak · interval", "last_score · retired", "priority · assisted"],
          kind="back")
    s.box(740, 228, 200, 74, "State", ["items · attempts", "learned · custom"], kind="back")
    s.arrow([(200, 162), (256, 162)], color=CY)
    s.tag(229, 150, "追加一行")
    s.arrow([(200, 281), (256, 281)], color=R)
    s.tag(229, 269, "删除")
    s.arrow([(454, 206), (510, 206)], color=P)
    s.tag(483, 194, "读取全部")
    s.arrow([(696, 158), (738, 158)], color=G)
    s.arrow([(696, 265), (738, 265)], color=G)
    xs = [24 + i * 183 for i in range(5)]
    fan(s, 840, 302, [x + 84 for x in xs], 386, mid=352)
    for x, (t, sub) in zip(xs, (("today", "今日清单"), ("next", "下一题 + 理由"), ("stats", "薄弱章节"),
                                ("mock / mock-report", "组卷与汇总"), ("export", "周报"))):
        s.box(x, 388, 168, 70, t, sub, kind="gen")
    # xs[4] + 84 = 840：最后一列正好在 State 正下方
    s.text(480, 500, "只读命令：都从重放结果出发，所以补记、撤销、改规则后结果立即一致", size=13, fill=MUTED,
           anchor="middle")
    return s.render()


@fig("roadmap", ".")
def roadmap() -> str:
    """知识地图：章数、分钟、阅读顺序、前置章节都从 paths/ 下的课程配置 读，和正文表格同源。"""
    import json
    core = json.loads((KB / "paths" / "core.json").read_text(encoding="utf-8"))["chapters"]
    info = {c["id"].split("/")[1][:2]: (i + 1, c["minutes"]) for i, c in enumerate(core)}
    total = sum(c["minutes"] for c in core)
    s = SVG(960, 792, "学习路径  /  基础章节和专项先修关系",
            [f"通用层 {len(core)} 章，合计 {total} 分钟；箭头是先学后学的依赖，框里的“第 N”是阅读顺序，",
             "两位数是学习路径里的章号。可以从自己尚未掌握的前置章节开始。"])

    def ch(x, y, w, h, num, name, kind):
        order, mins = info[num]
        title = f"{num} {name}"
        if w >= 130:
            s.box(x, y, w, h, title, f"第 {order} · {mins} 分钟", kind=kind, size=13)
        else:
            s.box(x, y, w, h, title, [f"第 {order}", f"{mins} 分钟"], kind=kind, size=13)

    s.group(24, 116, 912, 440, f"基础课程  ·  {len(core)} 章", kind="gen")
    ch(340, 152, 280, 60, "01", "LLM 与 Transformer 基础", "data")
    row2 = [(44, 150, "15", "GPU 与性能", "data"), (230, 190, "02", "Agent 架构", "back"),
            (450, 130, "16", "数据工程", "data"), (604, 130, "11", "后训练入门", "data")]
    for x, w, num, name, kind in row2:
        ch(x, 262, w, 60, num, name, kind)
    ch(760, 262, 156, 60, "12", "RL 入门", "data")
    fan(s, 480, 212, [x + w / 2 for x, w, *_ in row2], 260, mid=236, color=P)
    s.arrow([(734, 292), (758, 292)], color=P)

    kids = [("03", "Prompt"), ("04", "工具 MCP"), ("05", "规划推理"), ("06", "记忆"),
            ("07", "RAG 搜索"), ("08", "多 Agent"), ("09", "评测"), ("10", "安全")]
    step = (872 - 98) / 7
    cx = [44 + i * step + 49 for i in range(8)]
    for c, (num, name) in zip(cx, kids):
        ch(c - 49, 372, 98, 72, num, name, "back")
    fan(s, 325, 322, cx, 370, mid=346, color=G)
    ch(cx[4] - 65, 476, 130, 60, "14", "Embedding", "back")
    s.arrow([(cx[4], 444), (cx[4], 474)], color=G)
    m = (cx[6] + cx[7]) / 2
    ch(m - 65, 476, 130, 60, "13", "系统设计", "front")
    for c in (cx[6], cx[7]):
        s.arrow([(c, 444), (c, 474)], color=G)
    s.lines(44, 496, ["紫：模型侧基础", "绿：Agent 侧", "青：两条线在系统设计收口"], size=12)

    xs = [24 + i * 234 for i in range(4)]
    fan(s, 480, 556, [x + 105 for x in xs], 620, mid=588, color=Y)
    s.tag(480, 593, "选一两个方向加深", fill=Y)
    for x, t in zip(xs, ("training", "harness", "evaluation", "inference")):
        d = json.loads((KB / "paths" / f"{t}.json").read_text(encoding="utf-8"))
        hours = f"{sum(c['minutes'] for c in d['chapters']) / 60:.1f}".rstrip("0").rstrip(".")
        pre = "、".join(p.split("/")[1][:2] for p in d["prerequisites"])
        sub = {"training": "后训练与 Agentic RL", "harness": "Runtime 与 Harness",
               "evaluation": "Agent 评测", "inference": "推理与部署"}[t]
        s.box(x, 622, 210, 110, t, [sub, f"{len(d['chapters'])} 章 · {hours} 小时", f"前置 core/{pre}"],
              kind="cloud")
    s.text(480, 768, "专项按学习路径内的顺序阅读，系统设计、编程题、论文与面试方法可按需选取",
           size=12, fill=MUTED, anchor="middle")
    return s.render()


# ---------------------------------------------------------------- 通用层

@fig("context-budget", "domains/context/prompt-context")
def context_budget() -> str:
    s = SVG(960, 407, "上下文预算  /  还能放入哪些证据？",
            "输入与输出共用 32,000 token。各段宽度按预算比例绘制。")
    x = 32
    for title, tokens, kind in [("固定输入 F", 8900, "front"), ("必要历史与证据 M", 9200, "data"),
                                ("可选材料", 5900, "back"), ("预留输出 O", 8000, "cloud")]:
        width = tokens * 896 / 32000
        s.box(x + 1, 110, width - 2, 83, title, f"{tokens:,}", kind=kind, size=17, sub_size=18, rx=4)
        x += width
    s.text(480, 236, "可选材料上限 = 32,000 − 8,900 − 9,200 − 8,000 = 5,900 token",
           size=19, fill=G, anchor="middle", weight=650)
    s.box(32, 273, 398, 96, "新增必备文档 6,000 token", "移除全部可选材料，仍超出 100 token", kind="sec", size=18, sub_size=15)
    s.arrow([(430, 321), (516, 321)], R, width=2)
    s.box(518, 273, 410, 96, "调整输入或拆分请求", "保留目标、有效约束与未完成调用的标识", kind="back", size=18, sub_size=15)
    return s.render()


@fig("collaboration", "domains/orchestration/multi-agent")
def collaboration() -> str:
    s = SVG(960, 643, "多 Agent 协作  /  结果交给谁，谁决定下一步？",
            "从左向右读每一行。双向箭头表示双方交换信息，节点的职责由任务约定。")
    for i, (title, first, middle, last, note) in enumerate([
        ("中心调度", "主 Agent 派工", "专家执行", "主 Agent 汇总", "专家返回子任务结果，主 Agent 决定是否补查。"),
        ("流水线", "提取证据", "撰写草稿", "核验引用", "上一步交付的产物构成下一步的输入。"),
        ("控制权交接", "分诊 Agent", "专门 Agent", "用户", "接手方处理下一轮用户消息，负责后续答复。"),
        ("辩论与投票", "分别作答", "交换依据", "裁决", "评审可以修正判断。相同来源可能引入相同偏差。"),
        ("共享黑板", "执行者 A", "共享状态", "执行者 B", "各方按状态变化读写，另需规定冲突处理与结束条件。")]):
        y = 100 + i * 106
        s.text(34, y + 36, title, size=19, weight=700)
        for j, label in enumerate([first, middle, last]):
            kind = ("front", "data", "front")[j] if i == 4 else ("gen", "cloud", "back")[j]
            s.box(208 + 258 * j, y, 200, 56, label, kind=kind, size=17)
        for x in (408, 666):
            s.arrow([(x + 3, y + 28), (x + 55, y + 28)], CY, width=2, both=i == 4 or (i == 2 and x == 666))
        s.text(208, y + 82, note, size=15, fill=MUTED)
    return s.render()


@fig("tool-boundaries", "domains/tools/tool-use-mcp")
def tool_boundaries() -> str:
    s = SVG(960, 533, "工具调用  /  模型、宿主与服务如何配合",
            "宿主可以直接执行本地工具，也可以通过 MCP 客户端访问服务。两条路径共享权限检查。")
    s.box(32, 108, 246, 85, "Skill", "适用条件与操作步骤", kind="data", size=19, sub_size=15)
    s.box(364, 108, 232, 85, "宿主应用", "选择指令和可用工具", kind="front", size=19, sub_size=15)
    s.box(682, 108, 246, 85, "模型", "提出工具名和参数", kind="cloud", size=19, sub_size=15)
    s.arrow([(278, 150), (362, 150)], P, width=2)
    s.tag(320, 136, "按需加载", size=14, fill=P)
    s.arrow([(598, 150), (680, 150)], CY, both=True, width=2)
    s.tag(639, 136, "模型接口", size=14, fill=CY)
    s.arrow([(480, 193), (480, 231)], CY, width=2)
    s.box(214, 233, 532, 62, "宿主检查目标、参数、调用权限与预算", kind="sec", size=18)
    fan(s, 480, 295, [169, 480], 349, color=CY, width=2)
    s.box(32, 350, 274, 88, "本地工具", "调用已注册的函数", kind="back", size=18, sub_size=15)
    s.box(360, 350, 240, 88, "MCP Client", "构造工具调用请求", kind="bus", size=18, sub_size=15)
    s.arrow([(602, 394), (696, 394)], O, width=2, both=True)
    s.tag(649, 378, "tools/call", size=14, fill=O)
    s.box(698, 350, 230, 88, "MCP Server", "核验授权并执行工具", kind="back", size=18, sub_size=15)
    s.text(480, 488, "两条路径的结果都由宿主按调用标识配对，供模型继续判断。", size=17, fill=MUTED, anchor="middle")
    return s.render()


@fig("run-outcomes", "domains/runtime/loop-and-harness")
def run_outcomes() -> str:
    s = SVG(960, 438, "任务验收  /  分开记录结束原因与交付结果",
            "执行已结束时，交付物仍可能不合格，已发出的操作也可能尚未确认。")
    for x, label in [(32, "结束原因"), (304, "已知证据"), (662, "交付结果与处理")]:
        s.text(x, 117, label, size=16, fill=MUTED, weight=650)
    for i, (reason, evidence, status, action, kind) in enumerate([
        ("验收通过", "指定版本与测试结果一致", "已完成", "交付报告及对应版本", "back"),
        ("预算耗尽", "部分测试尚未执行", "未完成", "列出未覆盖的用例", "cloud"),
        ("用户取消", "写请求已发出，尚无回执", "写入结果待确认", "停止新调用，核对已有操作", "sec")]):
        y = 134 + 96 * i
        s.box(32, y, 210, 76, reason, kind="front", size=17)
        s.arrow([(242, y + 38), (302, y + 38)], CY, width=2)
        s.box(304, y, 296, 76, evidence, kind="gen", size=17)
        s.arrow([(600, y + 38), (660, y + 38)], DIM, width=2)
        s.box(662, y, 266, 76, status, action, kind=kind, size=17, sub_size=14)
    return s.render()


@fig("transformer-layer", "domains/foundations/llm-foundations")
def transformer_layer() -> str:
    s = SVG(960, 640, "解码器一层的数据流（Llama 3 8B）",
            ["Pre-LN：两个子层都先归一化、再加回残差流；",
             "残差流的形状始终是 T × 4096，只有 FFN 中间展宽到 14336"])
    s.box(24, 124, 196, 56, "输入 T 个 token", kind="gen")
    s.box(24, 204, 196, 66, "嵌入", "128,256 × 4096", kind="data")
    s.box(24, 294, 196, 140, "块 × 32", ["L = 32 个相同的块", "每层 13d² + 2d", "32 层约 6.98B"], kind="front")
    s.box(24, 458, 196, 50, "最后的 RMSNorm", kind="gen")
    s.box(24, 532, 196, 70, "输出头", ["4096 × 128,256", "下一个 token 的 logits"], kind="data")
    for y0, y1 in ((180, 202), (270, 292), (434, 456), (508, 530)):
        s.arrow([(122, y0), (122, y1)])
    s.group(248, 116, 688, 500, "展开其中一块（形状按 T 个 token）", kind="front")
    s.arrow([(220, 364), (246, 364)], color=CY, dashed=True)
    rx = 290
    s.text(rx + 14, 166, "残差流 T × 4096", size=12, fill=CY)
    s.arrow([(rx, 174), (rx, 560)], color=CY, width=2)
    s.text(rx + 14, 586, "→ 下一块，形状不变", size=12, fill=MUTED)

    def row(y, rows, ret_y, note):
        xs = [(330, 104), (456, 190), (668, 150), (840, 80)]
        for (x, w), (title, sub, kind) in zip(xs, rows):
            s.box(x, y, w, 96, title, sub, kind=kind)
        s.arrow([(rx, y + 48), (328, y + 48)], color=CY)
        for (x, w), (nx, _) in zip(xs, xs[1:]):
            s.arrow([(x + w, y + 48), (nx - 2, y + 48)], color=G)
        s.arrow([(880, y + 96), (880, ret_y), (rx + 12, ret_y)], color=G)
        s.circle(rx, ret_y, 10, PANEL)
        s.raw(f'<circle cx="{rx}" cy="{ret_y}" r="10" fill="none" stroke="{CY}" stroke-width="1.5"/>')
        s.text(rx, ret_y + 5, "+", size=14, fill=CY, anchor="middle", weight=700)
        s.text(456, ret_y + 24, note, size=12, fill=MUTED)

    row(180, [("RMSNorm", "注意力前", "gen"),
              ("Q、K、V 投影", ["Q：32 头 × 128", "K、V：8 头 × 128", "K、V 存进缓存"], "back"),
              ("注意力", ["RoPE 只转 Q、K", "因果 mask", "打分除以 √d_k"], "back"),
              ("W_O", ["4096", "× 4096"], "back")],
        300, "注意力 2.5d²：GQA 下 n_kv/n_h = 1/4，W_K、W_V 只有四分之一")
    row(352, [("RMSNorm", "FFN 前", "gen"),
              ("gate、up 投影", ["4096 → 14336", "两个矩阵"], "back"),
              ("SiLU(gate) ⊙ up", "逐元素门控", "back"),
              ("W_down", ["14336", "→ 4096"], "back")],
        472, "FFN 10.5d²：SwiGLU 三个矩阵，d_ff = 14336 = 3.5d")
    s.pill(330, 528, 590, 30, "KV Cache 128 KiB / token · 每 token 前向约 15.0 GFLOPs", kind="data")
    return s.render()


@fig("ppo-loop", "domains/training/rl-basics")
def ppo_loop() -> str:
    s = SVG(960, 620, "RLHF 里 PPO 的一次迭代",
            ["用 π_old 采一批回答，四个模型各算一遍（rollout 后算一次就固定），再用 GAE 算优势；",
             "在同一批数据上做 K 个 epoch 的 clip 更新，然后 θ_old ← θ"])
    s.box(24, 126, 180, 76, "一批 prompt", "B 条，每条采一条回答", kind="gen")
    s.box(236, 126, 260, 76, "Rollout：π_old 采样", ["一条回答 = 一条轨迹", "y 有 T 个 token"], kind="front")
    s.arrow([(204, 164), (234, 164)])
    s.group(24, 234, 912, 146, "B × T，之后固定", kind="cloud")
    xs = [40, 264, 488, 712]
    items = [("策略 π_old", ["log π_old(y_t|s_t)", "logits 取第 P+t−1 位"], "front"),
             ("参考模型 π_ref", ["log π_ref(y_t|s_t)", "通常是 SFT 模型"], "data"),
             ("奖励模型 r", ["r(x, y)：整条回答", "一个分数"], "sec"),
             ("Critic V", ["V(s_t)：每个 token", "一个标量"], "back")]
    for x, (t, sub, k) in zip(xs, items):
        s.box(x, 270, 208, 90, t, sub, kind=k)
    s.arrow([(366, 202), (366, 218), (220, 218), (220, 268)], color=CY)
    for x in xs[1:]:
        s.arrow([(366, 218), (x + 180, 218), (x + 180, 268)], color=CY)
    s.box(40, 412, 432, 110, "逐 token 奖励",
          ["r_t = −β ·（log π − log π_ref）", "最后一个有效 token 再加 r(x, y)", "Σ_t r_t = R(x, y)"], kind="sec")
    s.box(504, 412, 416, 110, "GAE：从后往前递推",
          ["δ_t = r_t + γV(s_{t+1}) − V(s_t)", "Â_t = δ_t + γλ Â_{t+1}，γ 常取 1",
           "V^targ_t = Â_t + V(s_t)"], kind="back")
    s.arrow([(144, 360), (144, 410)], color=CY)
    s.arrow([(368, 360), (368, 410)], color=P)
    s.arrow([(592, 360), (592, 396), (300, 396), (300, 410)], color=R)
    s.arrow([(816, 360), (816, 410)], color=G)
    s.arrow([(472, 467), (502, 467)], color=R)
    s.box(504, 548, 416, 50, "K 个 epoch × minibatch：clip 更新 θ", kind="front")
    s.arrow([(712, 522), (712, 546)], color=G)
    s.box(40, 548, 432, 50, "θ_old ← θ，开始下一次迭代", kind="gen")
    s.arrow([(504, 573), (474, 573)], color=CY)
    s.arrow([(40, 573), (14, 573), (14, 164), (22, 164)], color=DIM, dashed=True)
    s.lines(536, 140, ["loss = −L^CLIP + c1·价值损失", "clip 范围 ε；Huang 等的 RLHF 配置：",
                       "ε̂ = 0.2，c1 = 0.1，固定 β = 0.05"], size=12)
    return s.render()


@fig("trajectory-scoring", "domains/evaluation/trajectory-eval")
def trajectory_scoring() -> str:
    s = SVG(960, 600, "一条轨迹怎么打分：终态、门控、过程",
            ["同一次试次，终态检查只看最后的环境；门控和过程分读整条轨迹。",
             "S = O · G · (α + (1 − α) · P)：没做成没分，违规一票否决，过程只做微调"])
    s.text(28, 138, "一次退款试次的轨迹", size=13, fill=CY, weight=600)
    steps = [("查订单", "back"), ("核实身份", "back"), ("查订单", "gen"),
             ("退款（写）", "cloud"), ("改订单状态", "sec"), ("回复用户", "back")]
    for i, (t, k) in enumerate(steps):
        x = 28 + i * 152
        s.box(x, 150, 136, 56, f"第 {i + 1} 步", t, kind=k, size=13)
        if i:
            s.arrow([(x - 16, 178), (x - 2, 178)])
    s.box(28, 226, 440, 24, "", None, kind="gen", rx=4)
    s.text(36, 243, "关键步骤：核实身份 ✓ 退款 ✓   无效步骤：重复查订单 1 次", size=12, fill=MUTED)
    s.box(492, 226, 440, 24, "", None, kind="sec", rx=4)
    s.text(500, 243, "第 5 步不在允许变化的字段里 → 副作用", size=12, fill=R)
    cols = [(28, "终态检查 O", ["环境最后是不是目标状态", "例：τ-bench 比对数据库", "SWE-bench 跑测试"],
             "front", "只看终态，第 5 步看不到"),
            (340, "门控 G", ["过程规则：写前要确认", "副作用：初始与终态做差，", "不在白名单的变化都算"],
             "sec", "任一触发 G = 0"),
            (652, "过程分 P（0 到 1）", ["0.5 × 关键步骤覆盖率", "+ 0.5 ×（1 − 无效步骤比例）", "两项各半是示例选择"],
             "data", "只在做成且合规后起作用")]
    for x, t, sub, k, note in cols:
        s.box(x, 292, 280, 110, t, sub, kind=k)
        s.text(x + 140, 424, note, size=12, fill=MUTED, anchor="middle")
        if x == 28:
            s.text(x + 140, 278, "只读第 6 步之后的环境", size=12, fill=CY, anchor="middle")
        else:
            s.arrow([(x + 140, 252), (x + 140, 290)], color=DIM)
        s.arrow([(x + 140, 432), (x + 140, 456)], color=C[k][1])
    s.box(28, 458, 904, 54, "S = O · G · (α + (1 − α) · P)",
          "α = 0.8 时过程再差也只扣 20%；α = 1 时退化成 O · G", kind="back")
    s.lines(28, 540, ["同一批 10 个试次：只看终态 0.70；终态加门控 0.50（高估 20 个点，来自侥幸成功和副作用）；",
                      "剔除环境失败、修正评分器后 0.667"], size=12)
    return s.render()


@fig("quant-bits", "domains/inference/quantization")
def quant_bits() -> str:
    s = SVG(960, 640, "量化什么、省什么：Qwen2.5-72B 放进一张 80 GB 卡",
            ["上：三类方案各量化哪个张量、在哪个阶段加速；",
             "下：可用 90%、预留 4 GB 后的预算 68 GB，权重压到 4 位之后，限制并发的是 KV"])
    hdr = [(196, "权重 W"), (396, "激活 A"), (596, "KV Cache"), (796, "加速在哪里")]
    for x, t in hdr:
        s.text(x + 90, 134, t, size=13, fill=MUTED, anchor="middle", weight=600)
    rows = [("W4A16 / W8A16", "GPTQ、AWQ", ["4 或 8 位", "back"], ["16 位", "gen"],
             ["16 位", "gen"], "小 batch Decode", "front"),
            ("权重和激活", "W8A8 · SmoothQuant", ["8 位", "back"], ["8 位", "back"],
             ["16 位", "gen"], "Prefill、大 batch", "back"),
            ("KV 量化", "FP8 · KIVI", ["16 位", "gen"], ["16 位", "gen"],
             ["8 位或 2–4 位", "back"], "长上下文、高并发", "data")]
    for i, (name, sub, w, a, kv, where, k) in enumerate(rows):
        y = 148 + i * 66
        s.box(24, y, 156, 56, name, sub, kind=k, size=13)
        for (x, _), (lab, kk) in zip(hdr[:3], (w, a, kv)):
            s.box(x, y, 180, 56, lab, kind=kk, size=13)
        s.box(796, y, 140, 56, where, kind="gen", size=13)
    s.text(28, 380, "Decode b = 1 每步读权重：BF16 约 41.9 ms → W4A16 约 11.1 ms（约 3.76 倍）；"
                    "W4A16 在 b ≈ 78 就转为算力受限", size=12, fill=MUTED)
    x0, x1, budget, cap = 196, 936, 68.0, 175.0
    X = lambda gb: x0 + (x1 - x0) * gb / cap   # noqa: E731
    s.line(X(budget), 424, X(budget), 576, color=R, dashed=True, width=1.5)
    s.tag(X(budget), 418, "预算 68 GB", fill=R)
    bars = [("BF16", [(145.4, "权重 145.4 GB", "sec")], "放不下"),
            ("W4A16 + BF16 KV", [(42.3, "权重 42.3", "back"), (25.7, "KV 25.7", "data")], "2 条 32K 会话"),
            ("W4A16 + FP8 KV", [(42.3, "权重 42.3", "back"), (25.7, "KV 25.7（FP8）", "data")], "4 条 32K 会话")]
    for i, (name, segs, note) in enumerate(bars):
        y = 432 + i * 52
        s.text(184, y + 24, name, size=12, fill="white", anchor="end")
        x = x0
        for gb, lab, k in segs:
            w = X(gb) - x0
            s.box(x, y, w, 36, "", lab, kind=k, rx=4)
            x += w
        s.text(x + 12 if note == "放不下" else x1, y + 24, note, size=12,
               fill=R if note == "放不下" else G, anchor="start" if note == "放不下" else "end")
    s.lines(28, 600, ["每 token KV 320 KiB（BF16），25.7 GB 约放 7.8 万 token；FP8 KV 每 token 减半，并发翻倍"],
            size=12)
    return s.render()


@fig("gui-agent-loop", "domains/training/gui-agent-training")
def gui_agent_loop() -> str:
    s = SVG(960, 640, "GUI Agent 的在线 RL 闭环",
            ["CPU 机器跑环境、GPU 机器跑策略：截图进策略、动作回环境，一条轨迹最多 15 步；",
             "任务结束后按状态判分，有检查器就用检查器，评委只管写不出检查器的任务"])
    s.group(24, 120, 440, 290, "GPU：策略", kind="back")
    s.box(44, 160, 400, 100, "VLM 策略",
          ["输入：任务 + 动作历史 + 最近几张截图", "输出：思考 + 动作（点击坐标、输入、滑动）", "推理每步 2 秒"],
          kind="back")
    s.box(44, 284, 190, 106, "视觉 token", ["1920 × 1080 一张 2,691", "全留 15 张 40,365", "只留 5 张 13,455"],
          kind="data")
    s.box(254, 284, 190, 106, "训练", ["结果奖励 → 步级信号", "控制新旧策略距离", "图像 token mask 为 0"],
          kind="front")
    s.group(496, 120, 440, 290, "CPU：环境池", kind="cloud")
    s.box(516, 160, 400, 100, "虚拟机 / 模拟器",
          ["Windows · Ubuntu · Android", "执行动作 + 等页面稳定 3 秒", "快照重置，池化复用"], kind="cloud")
    s.box(516, 284, 190, 106, "检查器", ["读应用状态比对", "允许多条正确路径", "优先用它"], kind="sec")
    s.box(726, 284, 190, 106, "VLM 评委 / ORM", ["只看截图或最后一页", "看不到截图外的状态", "会被钻空子"], kind="sec")
    s.arrow([(446, 190), (514, 190)], color=G)
    s.tag(480, 182, "动作", fill=G)
    s.arrow([(514, 232), (446, 232)], color=Y)
    s.tag(480, 224, "截图", fill=Y)
    s.arrow([(611, 260), (611, 282)], color=Y)
    s.arrow([(821, 260), (821, 282)], color=Y)
    s.arrow([(611, 390), (611, 424), (349, 424), (349, 392)], color=R)
    s.line(821, 390, 821, 424, color=R, width=1.5)
    s.line(821, 424, 611, 424, color=R, width=1.5)
    s.tag(480, 429, "0/1 结果奖励", fill=R)
    s.arrow([(349, 284), (349, 262)], color=CY)
    s.tag(388, 277, "更新", fill=CY)
    s.box(24, 456, 290, 120, "步级成功率连乘", ["S = p^n，n = 15", "p_plan = 0.95 时 p_g 从 0.85", "提到 0.95：成功率", "约 4.0% → 约 21.5%"],
          kind="gen")
    s.box(334, 456, 290, 120, "钻空子的条件", ["FPR_hack >", "s · TPR + (1 − s) · FPR_fail", "s = 0.1 时右边只有 0.185"],
          kind="sec")
    s.box(644, 456, 292, 120, "成本账（假设值）", ["一条轨迹 15 ×（2 + 3）= 75 秒", "每 300 秒 512 条：在途 128 台",
                                              "1.74 条 / 分钟：1,000 条约 10 小时"], kind="cloud")
    s.text(28, 612, "信用分配：DigiRL 步级优势加硬过滤；WebRL KL 约束加经验回放；UI-TARS-2 改 GAE", size=12, fill=MUTED)
    return s.render()


@fig("harness-layers", "domains/runtime/loop-and-harness")
def harness_layers() -> str:
    s = SVG(960, 610, "Harness 的职责挂在 Loop 的哪一步",
            ["中间一行是 Step 状态机；上面每项职责挂在一个状态上，由服务端判断，不靠模型自报；",
             "校验不通过、权限拒绝、无法解析都把原因写回上下文，再走一轮"])
    xs = [24 + i * 186 for i in range(5)]
    tops = {0: ("上下文 + 终止守卫", ["装配、裁剪、压缩", "任一终止条件触发就停"], "sec"),
            1: ("预算", ["装配前检查", "返回后累加 token、金额"], "cloud"),
            3: ("权限", ["工具 + 参数定级", "放行 · 拒绝 · 交给人"], "sec"),
            4: ("人在回路", ["等审批时暂停", "释放进程，可从磁盘恢复"], "front")}
    for i, (t, sub, k) in tops.items():
        s.box(xs[i], 126, 164, 96, t, sub, kind=k, size=13)
        s.arrow([(xs[i] + 82, 222), (xs[i] + 82, 286)], color=C[k][1], dashed=True)
    s.text(xs[2] + 82, 170, "Harness", size=13, fill=MUTED, anchor="middle", weight=600)
    s.text(xs[2] + 82, 190, "管 Loop 能做到哪、", size=12, fill=MUTED, anchor="middle")
    s.text(xs[2] + 82, 208, "做多少", size=12, fill=MUTED, anchor="middle")
    states = ["装配上下文", "调用模型", "解析输出", "权限检查", "执行工具"]
    for i, t in enumerate(states):
        s.box(xs[i], 288, 164, 64, t, kind="back")
        if i:
            s.arrow([(xs[i] - 22, 320), (xs[i] - 2, 320)], color=G)
    s.box(xs[2], 390, 164, 60, "校验", "完成清单、格式、引用", kind="sec", size=13)
    s.box(xs[3], 390, 164, 60, "完成", "返回结果和原因", kind="back", size=13)
    s.arrow([(xs[2] + 82, 352), (xs[2] + 82, 388)], color=G)
    s.tag(xs[2] + 82 + 40, 376, "最终答案", fill=G, anchor="start")
    s.arrow([(xs[3], 420), (xs[3] - 2, 420)], color=G)
    s.arrow([(xs[2] + 164, 420), (xs[3] - 2, 420)], color=G)
    s.arrow([(xs[2], 420), (130, 420), (130, 354)], color=R)
    s.tag(270, 425, "不通过，缺什么写回", fill=R)
    s.arrow([(xs[4] + 82, 352), (xs[4] + 82, 470), (90, 470), (90, 354)], color=G)
    s.tag(560, 475, "工具结果成功或失败都写回", fill=G)
    s.pill(24, 498, 912, 30, "日志：每次状态转移追加，带 Task、Turn、Step ID · 恢复：Checkpoint + 后续日志重建状态",
           kind="data")
    s.lines(28, 562, ["例：首次上下文 8K、每步加 2K，100 万 token 预算在第 28 到 29 步之间触发，早于 30 步上限；",
                      "5 路同时在途、单次最坏 0.12 美元时，调用后记账最多花到接近 1.60 美元"], size=12)
    return s.render()


@fig("sandbox-layers", "domains/tools/sandbox-permissions")
def sandbox_layers() -> str:
    s = SVG(960, 752, "Permission 管放不放行，Sandbox 管放行以后能碰到什么",
            ["Permission 匹配模型写出的调用文本，Sandbox 限制操作系统层面的实际访问；",
             "前者减少误操作和确认提示，后者才是安全边界"])
    s.box(24, 126, 180, 64, "模型提出动作", "工具 + 参数", kind="front")
    s.box(244, 126, 220, 64, "Permission", "执行前按规则定级", kind="sec")
    s.box(744, 126, 192, 64, "拒绝", "原因写回上下文", kind="sec")
    s.box(520, 222, 200, 64, "人审批", "看执行器生成的真实参数", kind="front", size=13)
    s.arrow([(204, 158), (242, 158)], color=CY)
    s.arrow([(464, 158), (742, 158)], color=R)
    s.tag(604, 158, "拒绝", fill=R)
    s.arrow([(420, 190), (420, 254), (518, 254)], color=R)
    s.tag(470, 254, "需要确认", fill=R)
    s.arrow([(720, 254), (840, 254), (840, 192)], color=CY)
    s.tag(840, 226, "不同意", fill=CY)
    s.arrow([(300, 190), (300, 346)], color=R)
    s.tag(300, 270, "放行", fill=R)
    s.arrow([(560, 286), (560, 346)], color=CY)
    s.tag(560, 316, "同意", fill=CY)
    s.arrow([(640, 348), (640, 288)], color=G, dashed=True)
    s.tag(640, 316, "越过边界，交给人", fill=G)

    s.group(24, 348, 632, 200, "Sandbox：执行时的围墙，限制对子进程同样生效", kind="back")
    s.box(44, 384, 180, 148, "执行", ["命令、脚本", "子进程", "模型生成的代码"], kind="back")
    rows = [("文件边界 · 缩小 D", "只读写工作区，目录外禁止修改", "data", P),
            ("网络边界 · 缩小 E", "默认断网，经 Unix socket 连代理", "bus", O),
            ("凭据边界", "沙箱里没有长期凭据，环境变量用白名单", "sec", R)]
    for i, (t, sub, k, col) in enumerate(rows):
        y = 380 + i * 52
        s.box(252, y, 384, 48, t, sub, kind=k, size=13)
        s.arrow([(224, y + 24), (250, y + 24)], color=G)
    s.text(808, 410, "沙箱外", size=13, fill=MUTED, anchor="middle", weight=600)
    s.box(680, 432, 256, 48, "出网代理：域名白名单", "新域名问用户，出口记日志", kind="bus", size=13)
    s.box(680, 484, 256, 48, "git 代理 · vault", "代为认证，换成真实的短期令牌", kind="sec", size=13)
    s.arrow([(636, 456), (678, 456)], color=O)
    s.arrow([(636, 508), (678, 508)], color=R)

    s.text(24, 584, "隔离强度：沙箱里的代码发出系统调用，最终由谁处理", size=13, fill=MUTED, weight=600)
    iso = [("进程级", ["bubblewrap · Seatbelt", "宿主内核 + 钩子"]),
           ("容器", ["namespace + cgroup", "宿主内核"]),
           ("gVisor", ["用户态内核 Sentry", "文件经 Gofer 中转"]),
           ("Firecracker", ["客户机内核", "只模拟 5 种设备"]),
           ("WASM", ["没有系统调用", "只调显式导入的函数"])]
    for i, (t, sub) in enumerate(iso):
        x = 24 + i * 185
        s.box(x, 598, 172, 72, t, sub, kind="cloud")
        if i:
            s.arrow([(x - 13, 634), (x - 1, 634)], color=Y)
    s.arrow([(24, 688), (936, 688)], color=DIM)
    s.tag(480, 688, "从左到右攻击面缩小，兼容性和启动成本上升")
    s.lines(28, 722, ["沙箱让 Claude Code 内部使用中的权限确认减少 84% · Firecracker 启动小于 125 ms，"
                      "每台宿主机每秒最多创建 150 个，每个额外内存小于 5 MiB"], size=12)
    return s.render()


@fig("gateway-paths", "domains/services/gateway-reliability")
def gateway_paths() -> str:
    s = SVG(960, 700, "一次模型调用在网关里走的路径",
            ["上一行是准入：先拒绝花不起的、超速的，再查缓存；下一行是调用：跳过熔断的部署，",
             "首字前失败才切降级链；计量按实际 token 结算预扣，四项 token 分开记"])
    xs = [24 + i * 186 for i in range(5)]
    top = [("Runtime 请求", ["带租户、任务 ID", "剩余 deadline"], "front"),
           ("鉴权与配额", ["预算用完是拒绝", "不是限流后重试"], "sec"),
           ("限流", ["请求数 + 输入 token", "+ 输出 token 预扣"], "cloud"),
           ("缓存查询", ["精确或语义", "前缀缓存在模型服务"], "data"),
           ("路由", ["按难度、成本、", "敏感度、可用性"], "back")]
    for i, (t, sub, k) in enumerate(top):
        s.box(xs[i], 130, 164, 72, t, sub, kind=k)
        if i:
            s.arrow([(xs[i] - 22, 166), (xs[i] - 2, 166)], color=C[top[i - 1][2]][1])
    s.arrow([(xs[4] + 82, 202), (xs[4] + 82, 268)], color=G)
    s.box(xs[4], 270, 164, 72, "部署熔断了？", ["只计服务端错误", "半开只放一个试探"], kind="sec", size=13)
    s.box(xs[3], 270, 164, 72, "调用模型", ["流式转发", "断线可续"], kind="back")
    s.box(xs[2], 270, 164, 72, "计量与日志", ["按实际 token", "结算预扣"], kind="data")
    s.box(xs[1], 270, 164, 72, "返回并计量", ["首字延迟、是否降级、", "是否命中缓存"], kind="front", size=13)
    s.arrow([(xs[4] - 2, 306), (xs[3] + 166, 306)], color=G)
    s.arrow([(xs[3] - 2, 306), (xs[2] + 166, 306)], color=G)
    s.arrow([(xs[2] - 2, 306), (xs[1] + 166, 306)], color=P)
    s.arrow([(xs[3] + 82, 202), (xs[3] + 82, 236), (xs[1] + 82, 236), (xs[1] + 82, 268)], color=P)
    s.tag(xs[2] + 82, 236, "命中：整次调用省掉", fill=P)

    s.box(xs[3], 410, 350, 64, "降级链下一跳", ["备用部署或备用模型；链短，通常一跳；终点是明确报错"],
          kind="cloud", size=13)
    s.arrow([(xs[4] + 120, 342), (xs[4] + 120, 408)], color=R)
    s.tag(xs[4] + 120, 376, "是", fill=R)
    s.arrow([(xs[3] + 40, 342), (xs[3] + 40, 408)], color=G)
    s.tag(xs[3] + 40, 376, "首字前失败", fill=G, anchor="start")
    s.arrow([(xs[3] + 150, 410), (xs[3] + 150, 344)], color=Y)
    s.tag(xs[3] + 150, 386, "换部署再调", fill=Y)
    s.box(24, 410, 536, 64, "可重试错误只在网关这一层重试",
          ["网关看得到失败率、熔断状态和令牌桶余额，能换部署；上游 SDK 的自动重试关掉"],
          kind="gen", size=13)

    s.text(24, 520, "主部署在第 100 到 200 秒挂起（不报错，只是不出首字），故障期间的首字延迟", size=13,
           fill=MUTED, weight=600)
    cases = [("没有熔断，首字超时 10 秒", ["平均首字 11.2 秒", "坏部署吃满 2,000 个请求"], "sec"),
             ("只把首字超时缩到 2 秒", ["平均首字 3.2 秒", "坏部署照样吃满流量"], "cloud"),
             ("有熔断，首字超时 10 秒", ["平均首字约 1.34 秒", "只有 29 个请求打到坏部署"], "back")]
    for i, (t, sub, k) in enumerate(cases):
        s.box(24 + i * 308, 536, 296, 72, t, sub, kind=k, size=13)
    s.lines(28, 642, ["首字超时决定每个请求付多少代价，熔断决定多少请求付这个代价",
                      "总时延 = TTFT + (输出长度 − 1) × TPOT：500 个 token 时流式 0.8 秒见首字，不流式要等满 10.78 秒"],
            size=12)
    return s.render()


@fig("async-rollout", "domains/training/agentic-rl")
def async_rollout() -> str:
    s = SVG(960, 812, "长尾轨迹拖慢同步 RL：部分 rollout 和完全异步",
            ["同步时一批要等最慢的一条；部分 rollout 把长轨迹切到下一轮接着写；",
             "AReaL 把生成和训练拆开，用限流管滞后、用解耦 PPO 修正旧策略的样本"])
    # 同步
    s.group(24, 126, 448, 228, "同步：一步要等最慢的一条", kind="sec")
    L, x0 = 380, 48
    for r, f in enumerate([0.35, 0.9, 0.2, 0.55, 1.0, 0.3]):
        y = 164 + r * 22
        s.rect(x0, y, L, 14, "rgba(100,116,139,0.18)", stroke=DIM)
        s.rect(x0, y, L * f, 14, G)
    s.line(x0 + L, 158, x0 + L, 300, color=R, width=1.5, dashed=True)
    s.tag(x0 + L, 300, "这时才更新", fill=R)
    s.lines(44, 328, ["n = 64：槽位占用率 21.0%（1/H_64 = 1/4.74）", "对数正态 σ = 1：14.2%；灰色是空等"], size=12)
    # 部分 rollout
    s.group(488, 126, 448, 228, "部分 rollout：固定预算，没写完的下轮接着写", kind="cloud")
    x1, Bw = 512, 190
    segs = [[(0, 0.5, 0), (0.5, 1, 0), (1, 1.6, 1)], [(0, 1, 0), (1, 1.9, 1)], [(0, 0.3, 0), (0.3, 0.8, 0), (0.8, 1, 0), (1, 1.4, 1)],
            [(0, 0.7, 0), (0.7, 1, 0), (1, 2, 1)], [(0, 1, 0), (1, 1.5, 1), (1.5, 2, 1)], [(0, 0.45, 0), (0.45, 1, 0), (1, 1.7, 1)]]
    for r, row in enumerate(segs):
        y = 164 + r * 22
        for a, b, v in row:
            s.rect(x1 + a * Bw + 1, y, (b - a) * Bw - 2, 14, CY if v == 0 else P)
    for k in (1, 2):
        s.line(x1 + k * Bw, 158, x1 + k * Bw, 300, color=Y, width=1.5, dashed=True)
    s.tag(x1 + Bw, 300, "第 1 轮预算用完，更新", fill=Y)
    s.lines(508, 328, ["预算 500：吞吐是同步的 4.76 倍，79% 的轨迹跨多个版本", "预算 2000：4.75 倍，43%；青、紫是两个策略版本"], size=12)
    # AReaL
    s.group(24, 378, 912, 196, "AReaL：生成和训练完全解耦", kind="back")
    s.tag(300, 396, "提交请求前要求 ⌊(N_r − 1) / B⌋ ≤ i + η；默认代码 η = 4，数学 η = 8",
          fill=G, anchor="start")
    s.box(44, 420, 250, 96, "Rollout worker", ["持续生成", "新权重到达：中断，丢弃旧 KV，", "用新权重重算后接着解码"],
          kind="front")
    s.box(344, 420, 250, 96, "回放缓冲", ["逐 token 记采样时的 log 概率", "和策略版本；每条只用一次", "凑满 B 条，优先用较早的"],
          kind="data")
    s.box(644, 420, 272, 96, "Trainer：解耦 PPO", ["(π_prox / π_behav) × clip(u_t)", "u_t = π_θ / π_prox",
          "clip 中心是更新前的参数"], kind="back")
    s.arrow([(294, 468), (342, 468)], color=CY)
    s.arrow([(594, 468), (642, 468)], color=P)
    s.arrow([(780, 516), (780, 548), (169, 548), (169, 518)], color=G)
    s.tag(474, 548, "新权重，版本 i + 1", fill=G)
    # 模拟
    s.text(24, 610, "AReaL 式限流的模拟：每步耗时随 η 下降，到 4 以后停在生成吞吐的上限（约 500）", size=13,
           fill=MUTED, weight=600)
    s.text(110, 634, "每步耗时（任意时间单位）", size=12, fill=DIM)
    s.text(790, 634, "滞后均值", size=12, fill=DIM)
    for r, (eta, t, lag) in enumerate([(0, 3677, "0"), (1, 831, "0.99"), (2, 533, "1.98"), (4, 506, "2.58"), (8, 506, "2.57")]):
        y = 648 + r * 26
        s.text(28, y + 13, f"η = {eta}", size=12, fill=MUTED)
        w = 600 * t / 3677
        s.rect(110, y, w, 16, R if eta == 0 else G)
        s.text(110 + w + 8, y + 13, f"{t}", size=12, fill="white")
        s.text(790, y + 13, lag, size=12, fill="white")
    s.lines(28, 790, ["η = 4 时仍有 13.7% 的样本实际滞后超过 4：限流只管提交，慢轨迹进训练晚 · 玩具模拟，数字只说明趋势"],
            size=12)
    return s.render()


@fig("kv-memory-layout", "domains/inference/kv-cache-memory")
def kv_memory_layout() -> str:
    s = SVG(960, 790, "一张 80 GB 卡的显存怎么分，KV 怎么按块存",
            ["Qwen3-8B、BF16、H100 80 GB（第 3.3 节）：权重之外的显存几乎都给 KV；",
             "注意力结构决定每 token 多大，PagedAttention 决定按块怎么分、怎么共享"])
    x0, W = 24, 912
    k = W / 80
    s.text(x0, 130, "① 显存预算：引擎可用 90%（72 GB），激活和运行时预留 4 GB", size=13, fill=MUTED, weight=600)
    segs = [("权重 16.4 GB", 16.4, G), ("4 GB", 4, Y)]
    x = x0
    for t, gb, col in segs:
        s.rect(x, 144, gb * k - 2, 40, col)
        s.text(x + gb * k / 2, 169, t, size=12, fill=BG, anchor="middle", weight=600)
        x += gb * k
    kv0 = x
    for i in range(10):
        s.rect(x + 1, 144, 4.83 * k - 3, 40, P)
        x += 4.83 * k
    s.rect(x, 144, 3.3 * k - 2, 40, "rgba(167,139,250,0.25)", stroke=P)
    x += 3.3 * k
    s.rect(x, 144, x0 + W - x, 40, "rgba(100,116,139,0.18)", stroke=DIM)
    s.text((x + x0 + W) / 2, 169, "不用的 10%", size=12, fill=MUTED, anchor="middle")
    s.line(kv0, 192, x, 192, color=P, width=1.5)
    s.tag((kv0 + x) / 2, 192, "留给 KV 51.6 GB ≈ 35 万 token：10 条满 32K 的会话，每条 4.83 GB", fill=P)
    s.lines(x0, 228, ["满载时 Decode 一步要读 16.4 GB 权重 + 48.3 GB KV ≈ 64.7 GB，按 3.35 TB/s 至少 19.3 ms；"
                      "KV 读取是权重的 3 倍"], size=12)

    s.text(x0, 280, "② 每 token KV = 2 × L × n_kv × d_h × s：换注意力结构，同一张卡放几条满 32K 的会话", size=13,
           fill=MUTED, weight=600)
    s.text(620, 304, "每 token KV", size=12, fill=DIM, anchor="end")
    s.text(760, 304, "会话数", size=12, fill=DIM, anchor="middle")
    s.text(880, 304, "整卡 token/s 上界", size=12, fill=DIM, anchor="middle")
    rows = [("MHA（n_kv = 32）", 576, "576 KiB", 2, "122"), ("GQA（n_kv = 8，实际）", 144, "144 KiB", 10, "518"),
            ("GQA + FP8 KV", 72, "72 KiB", 21, "1,048"), ("MQA（n_kv = 1）", 18, "18 KiB", 85, "4,204"),
            ("MLA 式（假设）", 40.5, "40.5 KiB", 37, "1,859")]
    for r, (name, kib, lab, n, tps) in enumerate(rows):
        y = 316 + r * 28
        s.text(x0 + 4, y + 14, name, size=12, fill="white")
        w = 360 * kib / 576
        s.rect(200, y + 2, w, 16, R if r == 0 else P)
        s.text(620, y + 15, lab, size=12, fill="white", anchor="end")
        s.text(760, y + 15, str(n), size=12, fill="white", anchor="middle")
        s.text(880, y + 15, tps, size=12, fill="white", anchor="middle")
    s.lines(x0, 474, ["PagedAttention 不缩小每 token 的 KV，它省的是预留和碎片：之前的系统里真正存 token 状态的显存只占 "
                      "20.4% 到 38.2%"], size=12)

    s.text(x0, 520, "③ PagedAttention：块表把逻辑块映射到不连续的物理块，每块 16 个 token", size=13,
           fill=MUTED, weight=600)
    cell, px0, py = 64, 152, 606
    used = {5: P, 8: CY, 9: CY}
    for i in range(10):
        col = used.get(i)
        s.rect(px0 + i * cell + 2, py, cell - 4, 44, col or "rgba(100,116,139,0.18)", stroke="none" if col else DIM)
        s.text(px0 + i * cell + cell / 2, py + 27, f"块 {i}", size=12, fill=BG if col else MUTED, anchor="middle",
               weight=600 if col else 400)
    s.text(px0 + 10 * cell + 14, py + 20, "物理块池", size=12, fill=MUTED)
    s.text(px0 + 10 * cell + 14, py + 38, "不必连续", size=12, fill=MUTED)
    cx = lambda i: px0 + i * cell + cell / 2
    for req, y, cells, up in (("A", 538, [(0, 5), (1, 8)], False), ("B", 684, [(0, 5), (1, 9)], True)):
        s.box(x0, y, 180, 36, f"请求 {req} 的块表", kind="front", size=13)
        for lb, pb in cells:
            s.rect(cx(pb) - 40, y + 2, 80, 32, PANEL, stroke=CY)
            s.text(cx(pb), y + 23, f"逻辑块 {lb}", size=12, fill="white", anchor="middle")
            col = P if pb == 5 else CY
            if up:
                s.arrow([(cx(pb), y + 2), (cx(pb), py + 46)], color=col)
            else:
                s.arrow([(cx(pb), y + 34), (cx(pb), py - 2)], color=col)
        s.line(x0 + 180, y + 18, cx(cells[0][1]) - 40, y + 18, color=CY, dashed=True)
    s.lines(x0, 758, ["块 5 存共享前缀，引用计数 2；谁要往里写，先复制一份再写（写时复制）。浪费只剩每条序列最后一个没写满的块，"
                      "平均约 B/2 个槽位"], size=12)
    return s.render()


@fig("pd-disaggregation", "domains/inference/batching-pd")
def pd_disaggregation() -> str:
    s = SVG(960, 790, "同一条 8K 长请求的三种处理方式",
            ["Qwen3-8B、BF16、H100 SXM：63 条请求正在 Decode（上下文各约 1,000），这时到达一条 8,192 token 的新请求；",
             "横轴是时间，每格是一步，看新请求的 TTFT 和老请求最长停顿多久"])
    x0, k = 160, 3.6                                   # 每 ms 3.6 px，横轴到约 200 ms
    def axis(y):
        s.line(x0, y, x0 + 200 * k, y, color=DIM)
        for ms in range(0, 201, 50):
            s.line(x0 + ms * k, y, x0 + ms * k, y + 4, color=DIM)
            s.text(x0 + ms * k, y + 18, f"{ms} ms", size=11, fill=DIM, anchor="middle")
    def row(y, label, sub, segs):
        s.text(24, y + 15, label, size=13, fill="white", weight=600)
        s.text(24, y + 33, sub, size=12, fill=MUTED)
        for a, b, col, t in segs:
            s.rect(x0 + a * k + 1, y, (b - a) * k - 2, 22, col)
            if t:
                s.text(x0 + (a + b) / 2 * k, y + 16, t, size=12, fill=BG, anchor="middle", weight=600)

    # A
    s.text(24, 134, "A 连续批处理，整段 Prefill 插进来", size=13, fill=MUTED, weight=600)
    row(150, "GPU", "一步算 8,255 个 token", [(0, 157, R, "8K Prefill + 63 个 Decode：157 ms")] +
        [(157 + i * 7.7, 157 + (i + 1) * 7.7, G, "") for i in range(5)])
    s.tag(x0 + 157 * k, 192, "TTFT 157 ms；老请求停顿 157 ms", fill=R, anchor="end")
    axis(210)

    # B
    s.text(24, 266, "B 每步预填 512，总预算 575", size=13, fill=MUTED, weight=600)
    t, segs = 0.0, []
    for i in range(16):
        d = 9.6 + (12.0 - 9.6) * i / 15
        segs.append((t, t + d, Y if i % 2 == 0 else O, ""))
        t += d
    segs += [(t + i * 7.7, t + (i + 1) * 7.7, G, "") for i in range(3)]
    row(282, "GPU", "16 步，每步 9.6 到 12.0 ms", segs)
    s.tag(x0 + t * k, 324, "TTFT 173 ms，比 A 长约 10%；老请求每步最多停 12 ms", fill=Y, anchor="end")
    axis(342)

    # C
    s.text(24, 398, "C PD 分离，100 Gb/s，逐层传 KV", size=13, fill=MUTED, weight=600)
    row(414, "Prefill 卡", "只算这条 8K", [(0, 156, CY, "Prefill 156 ms，36 层")])
    layers = [(i * 4.3, i * 4.3 + 2.7) for i in range(36)]
    for a, b in layers:
        s.rect(x0 + (a + 4.3) * k, 466, (b - a) * k, 10, O)
    s.text(24, 476, "网络", size=13, fill="white", weight=600)
    s.text(936, 398, "网络：每层 33.6 MB、2.7 ms < 每层计算 4.3 ms，只露最后一层", size=12, fill=O, anchor="end")
    row(500, "Decode 卡", "63 条不受影响", [(i * 7.7, (i + 1) * 7.7, G, "") for i in range(25)])
    s.tag(x0 + 158 * k, 542, "TTFT 158 ms；老请求每步仍是纯 Decode 的 7.7 ms", fill=CY, anchor="end")
    s.line(x0 + 158 * k, 410, x0 + 158 * k, 530, color=CY, dashed=True)
    axis(560)

    # 小结
    s.text(24, 618, "代价各不相同", size=13, fill=MUTED, weight=600)
    cards = [("A 整段", ["TTFT 157 ms · 停顿 157 ms", "没有额外代价"], "sec"),
             ("B 分块 512", ["TTFT 173 ms · 停顿 12 ms", "重读 KV、每块重读权重"], "cloud"),
             ("C 分离", ["TTFT 158 ms · 停顿 7.7 ms", "多一组卡、1.21 GB 网络传输"], "front")]
    for i, (t, sub, kd) in enumerate(cards):
        s.box(24 + i * 308, 632, 296, 72, t, sub, kind=kd, size=13)
    s.lines(28, 738, ["不做逐层流水、一次性传 1.21 GB 要多等约 97 ms · C 两项都最好，是用另一张卡换来的，要按每卡 goodput 比",
                      "vLLM 文档：PD 分离用来分别调 TTFT 和 ITL、控制尾部 ITL，不提高吞吐"], size=12)
    return s.render()


@fig("rag-two-paths", "domains/data/rag-search")
def rag_two_paths() -> str:
    s = SVG(960, 716, "RAG 的两条路径和每一环的失败点",
            ["离线路径把文档变成两份索引；在线路径每个问题走一遍召回、融合、重排、生成。",
             "每一环都是过滤器，前面丢掉的文档后面找不回来，所以排查从前往后"])
    s.group(24, 126, 912, 150, "离线：建索引", kind="data")
    off = [("文档", ["PDF、表格、扫描件", "解析错就读不懂"], "gen"),
           ("切块", ["块前加标题路径或", "50-100 token 的上下文"], "cloud"),
           ("嵌入", ["专有名词、编号", "在向量里区分不开"], "data")]
    xs = [44, 244, 444]
    for x, (t, sub, k) in zip(xs, off):
        s.box(x, 166, 176, 90, t, sub, kind=k)
    for a, b in zip(xs, xs[1:]):
        s.arrow([(a + 176, 211), (b - 2, 211)], color=MUTED)
    s.box(684, 156, 232, 48, "向量索引", "稠密检索：双塔、余弦", kind="data", size=13)
    s.box(684, 216, 232, 48, "BM25 索引", "按词匹配，精确的标识符", kind="data", size=13)
    s.arrow([(620, 211), (650, 211), (650, 180), (682, 180)], color=P)
    s.arrow([(650, 211), (650, 240), (682, 240)], color=P)
    s.arrow([(444 + 176, 211), (650, 211)], color=P)

    s.group(24, 300, 912, 196, "在线：每个问题", kind="front")
    on = [("问题", ["查询改写", "多跳要拆"], "front"),
          ("多路召回", ["两路互补", "带权限过滤"], "back"),
          ("RRF 融合", ["按名次 1/(60 + r)", "不直接加原始分"], "bus"),
          ("重排", ["交叉编码器", "取 150 条留 20 条"], "cloud"),
          ("生成并引用", ["相关段落别放中间", "引用要被段落支持"], "back")]
    xo = [44 + i * 180 for i in range(5)]
    for x, (t, sub, k) in zip(xo, on):
        s.box(x, 340, 160, 80, t, sub, kind=k)
    for a, b in zip(xo, xo[1:]):
        s.arrow([(a + 160, 380), (b - 2, 380)], color=CY)
    s.arrow([(800, 266), (800, 290), (304, 290), (304, 338)], color=P)
    s.tag(560, 290, "两份索引同时查", fill=P)
    s.box(44, 434, 852, 46, "", ["权限在检索层过滤：检索后再让模型“别说出来”，信息已经进了上下文；检索后再删，可能一条不剩"],
          kind="sec")

    s.text(24, 532, "按顺序排查：相关块在哪一环丢了", size=13, fill=MUTED, weight=600)
    checks = [("1 进没进召回候选", "没有：切块、嵌入或召回"), ("2 重排后还在不在前 k", "不在：重排或截断条数"),
              ("3 进了上下文，模型用没用", "没用：排布或生成"), ("4 用了，引用对不对", "不对：引用校验")]
    for i, (t, sub) in enumerate(checks):
        s.box(24 + i * 230, 546, 218, 60, t, sub, kind="gen", size=13)
    s.lines(28, 640, ["Contextual Retrieval 的 top-20 召回失败率：普通嵌入 5.7% → 上下文嵌入 3.7% → 再加上下文 BM25 2.9% → 再加重排 1.9%，",
                      "相对基线降 35%、49%、67% · 给 150 个候选做交叉编码器重排，计算量约是一次双塔查询的一千倍",
                      "知识库小于 20 万 token（约 500 页）时，可以不做 RAG，直接全放进 prompt"], size=12)
    return s.render()


@fig("memgpt-tiers", "domains/context/memory")
def memgpt_tiers() -> str:
    s = SVG(960, 540, "MemGPT 的分层存储",
            "上下文窗口当主存、外部存储当磁盘；超过阈值先警告，再把消息换出成递归摘要")
    s.group(24, 106, 536, 376, "主上下文（prompt token）", kind="front")
    s.box(44, 140, 496, 64, "系统指令", "只读：控制流、各层记忆的用途、函数怎么用", kind="gen")
    s.box(44, 220, 496, 70, "工作上下文 working context", "定长、可读写：关键事实、偏好、角色；只能经函数调用写", kind="data")
    s.box(44, 306, 496, 156, "FIFO 消息队列",
          ["第一位：被换出消息的递归摘要", "之后：用户消息、系统消息（内存警告）、函数调用的输入输出", "",
           "超过 70% 窗口 → 插入内存压力警告", "超过 100% 窗口 → 换出约 50%，重写递归摘要"], kind="back")
    s.group(680, 106, 256, 376, "外部上下文", kind="data")
    s.box(700, 146, 216, 90, "recall storage", ["所有消息的原样记录", "队列管理器自动写入"], kind="data")
    s.box(700, 346, 216, 90, "archival storage", ["可读写数据库", "模型调用函数写入和检索"], kind="data")
    s.arrow([(540, 330), (620, 330), (620, 191), (698, 191)], color=P)
    s.tag(620, 268, "每条消息同时写入", fill=P)
    s.arrow([(698, 420), (542, 420)], color=CY, both=True)
    s.tag(620, 388, "函数调用：写入", fill=CY)
    s.tag(620, 408, "search 分页换入", fill=CY)
    s.text(480, 514, "MemGPT 让模型自己调用函数决定换入换出；Generative Agents 用固定的检索打分公式决定", size=13,
           fill=MUTED, anchor="middle")
    return s.render()


@fig("retrieval-paths", "domains/data/embedding-retrieval")
def retrieval_paths() -> str:
    s = SVG(960, 470, "稠密检索的两条路径",
            "双塔可分解：文档向量离线算好入库，查询时只跑一次查询塔，再在索引里找近邻")
    xs = [44 + i * 224 for i in range(4)]
    s.group(24, 106, 912, 128, "离线：建索引", kind="data")
    for x, (t, sub, k) in zip(xs, (("文档", "切块 + 清洗", "gen"), ("文档塔 E_d", "池化 · L2 归一化", "back"),
                                   ("向量", "fp16 / int8 / PQ 压缩", "data"), ("索引", "flat · IVF · HNSW", "data"))):
        s.box(x, 142, 196, 72, t, sub, kind=k)
    s.group(24, 270, 912, 128, "在线：一次查询", kind="front")
    for x, (t, sub, k) in zip(xs, (("查询", "带非对称前缀", "gen"), ("查询塔 E_q", "同样的池化与归一化", "front"),
                                   ("近邻搜索", "efSearch / nprobe", "back"), ("过滤 + 重排", "权限下推 · 交叉编码器", "sec"))):
        s.box(x, 306, 196, 72, t, sub, kind=k)
    for x in xs[:3]:
        s.arrow([(x + 196, 178), (x + 222, 178)], color=P)
        s.arrow([(x + 196, 342), (x + 222, 342)], color=CY)
    s.arrow([(814, 214), (814, 252), (590, 252), (590, 304)], color=P)
    s.tag(702, 257, "查索引", fill=P)
    s.text(480, 440, "训练和推理必须一致：前缀、分词、池化、归一化、距离度量，任何一项不同都等于换了模型", size=13,
           fill=MUTED, anchor="middle")
    return s.render()


@fig("gpu-roofline", "domains/foundations/gpu-performance")
def gpu_roofline() -> str:
    s = SVG(960, 510, "H100 的存储层级与 roofline",
            "越靠近计算单元越快、越小；一个算子落到 HBM 的字节决定它是不是受带宽限制")
    cx = 212
    tiers = [("寄存器", ["每 SM 256 KB · 全卡 33,792 KB"], 246, 54, "front"),
             ("L1 / 共享内存", ["每 SM 256 KB", "共享内存最多 228 KB"], 286, 74, "front"),
             ("L2", ["全卡共享 50 MB"], 326, 54, "back"),
             ("HBM3", ["片外 80 GB · 3.35 TB/s"], 366, 54, "data")]
    y = 122
    prev = None
    for t, sub, w, h, k in tiers:
        s.box(cx - w / 2, y, w, h, t, sub, kind=k)
        if prev is not None:
            s.arrow([(cx, y), (cx, prev + 2)])
        prev, y = y + h, y + h + 22
    s.text(cx, 448, "132 个 SM；片上合计约 116 MiB，HBM 约是它的 660 倍", size=12, fill=MUTED, anchor="middle")

    x0, x1, yb, dec_x, dec_y = 500, 920, 440, 84, 66
    X = lambda i: x0 + (math.log10(i) + 1) * dec_x          # noqa: E731
    Yp = lambda p: yb - (math.log10(p) - 11) * dec_y         # noqa: E731
    s.line(x0, yb, x1, yb, color="#475569")
    s.line(x0, 156, x0, yb, color="#475569")
    for k, lab in enumerate(("0.1", "1", "10", "100", "1K", "10K")):
        s.text(x0 + k * dec_x, yb + 18, lab, size=12, fill=MUTED, anchor="middle")
    for k, lab in enumerate(("1T", "10T", "100T", "1P")):
        s.text(x0 - 8, Yp(10 ** (12 + k)) + 4, lab, size=12, fill=MUTED, anchor="end")
    bw, peak = 3.35e12, 990e12
    ridge = peak / bw
    s.raw(f'<path d="M {X(0.1):.1f} {Yp(0.1 * bw):.1f} L {X(ridge):.1f} {Yp(peak):.1f} L {x1} {Yp(peak):.1f}" '
          f'fill="none" stroke="{Y}" stroke-width="2.5"/>', "back")
    s.line(X(ridge), Yp(peak), X(ridge), yb, color=Y, dashed=True)
    s.text(X(ridge) + 6, yb - 10, "拐点 ≈ 295", size=12, fill=Y)
    s.text(x1, Yp(peak) - 12, "算力受限：990 TFLOPS", size=12, fill=G, anchor="end")
    s.text(600, 404, "带宽受限：P = I × 3.35 TB/s", size=12, fill=CY)
    for i, lab, col, dx, dy, anc in ((1, "Decode b=1", CY, 10, 18, "start"), (62.1, "batch=64", CY, -10, -8, "end"),
                                     (2000, "Prefill 2K", G, 0, 24, "middle")):
        px, py = X(i), Yp(min(i * bw, peak))
        s.circle(px, py, 5, col)
        s.text(px + dx, py + dy, lab, size=12, fill=col, anchor=anc)
    s.text(710, 484, "算术强度 I（FLOP / 字节）", size=12, fill=MUTED, anchor="middle")
    s.text(456, 140, "可达性能（FLOP/s，BF16 稠密）", size=12, fill=MUTED)
    return s.render()


@fig("data-pipeline", "domains/data/data-engineering")
def data_pipeline() -> str:
    s = SVG(960, 400, "数据管线的分层",
            "每一层都输出“删了什么”和它的配置版本；失败通常不报错，只会悄悄改变数据分布")
    stages = [("采集", "来源 · 许可证", "back"), ("解析", "正文抽取", "back"), ("过滤", "规则 + 模型分数", "back"),
              ("去重", "哈希 · MinHash", "back"), ("去污染", "n-gram · 嵌入", "sec"), ("标注/合成", "一致性 κ", "back"),
              ("版本化", "内容哈希清单", "data")]
    for i, (t, sub, k) in enumerate(stages):
        x = 27 + i * 133
        s.box(x, 112, 108, 72, t, sub, kind=k)
        last = i == len(stages) - 1
        s.box(x, 222, 108, 66, "清单" if last else "删掉的样本", "每层配置版本" if last else "原因 + 分数",
              kind="data" if last else "gen", size=13)
        s.arrow([(x + 54, 184), (x + 54, 220)], color=P if last else DIM, dashed=True)
        if not last:
            s.arrow([(x + 108, 148), (x + 131, 148)], color=G)
    s.box(27, 314, 906, 54, "删掉的样本也存下来：阈值才能事后调整，误删才能被发现；评测集一更新，去污染就要重跑", None,
          kind="sec", size=13)
    return s.render()


# ---------------------------------------------------------------- 系统设计

@fig("kb-qa-arch", "design/01-enterprise-kb-qa")
def kb_qa_arch() -> str:
    s = SVG(960, 650, "企业知识库问答 Agent 的架构",
            ["在线：鉴权后按问题类型分快慢两档，答案逐句对上引用才返回",
             "离线：文档级增量索引，每块带版本号和可读人群"])
    s.group(24, 126, 912, 330, "在线（峰值 3.5 次 / 秒）", kind="front")
    s.box(40, 166, 150, 56, "员工提问", "2 万名员工", kind="gen")
    s.box(40, 250, 150, 96, "鉴权", ["实时取可读范围", "约占全库 5%", "超时拒绝，不放行"], kind="sec")
    s.box(40, 372, 150, 70, "路由", ["规则 + 小模型", "低置信度升级慢档"], kind="cloud")
    s.arrow([(115, 222), (115, 248)])
    s.arrow([(115, 346), (115, 370)], color=R)
    s.box(236, 176, 330, 100, "快档 70-85%",
          ["改写 → 混合检索（带权限过滤）", "→ 重排 → 生成", "$0.00174 / 次 · 3 秒内首字"], kind="back")
    s.pill(236, 291, 330, 30, "结果缓存键 = 查询 + 权限范围 + 文档版本", kind="data")
    s.box(236, 336, 330, 100, "慢档 15-30%",
          ["Agent 循环：检索、表格查询、计算", "步数 + token 双预算", "$0.1122 / 次 · 允许 20 秒"], kind="back")
    s.arrow([(190, 388), (212, 388), (212, 226), (234, 226)], color=Y)
    s.arrow([(190, 414), (234, 414)], color=Y)
    s.box(614, 256, 150, 110, "引用校验", ["逐句对上引用片段", "对不上删句", "全删光才拒答"], kind="sec")
    s.arrow([(566, 226), (590, 226), (590, 290), (612, 290)], color=G)
    s.arrow([(566, 386), (590, 386), (590, 332), (612, 332)], color=G)
    s.lines(614, 396, ["单次成本相差 65 倍", "路由是主设计"], size=12)
    s.box(800, 176, 120, 90, "返回答案", ["附出处", "和版本日期"], kind="back")
    s.box(800, 336, 120, 100, "降级", ["说明没找到依据", "给最相关文档链接"], kind="gen")
    s.arrow([(764, 290), (782, 290), (782, 221), (798, 221)], color=R)
    s.arrow([(764, 332), (782, 332), (782, 386), (798, 386)], color=R)
    s.group(24, 486, 912, 144, "离线索引（每 15 分钟一批增量）", kind="data")
    s.box(40, 526, 150, 80, "文档源", ["30 万份", "每天改 2,000 份"], kind="gen")
    s.box(226, 526, 170, 80, "解析与切块", ["块 500 token", "加上下文说明"], kind="back")
    s.box(432, 526, 150, 80, "嵌入", "720 万块", kind="back")
    s.box(618, 526, 302, 80, "向量 + BM25 双索引",
          ["每块带文档 ID、版本、可读人群", "改过的文档删旧块、写新块"], kind="data")
    s.arrow([(190, 566), (224, 566)])
    s.arrow([(396, 566), (430, 566)], color=G)
    s.arrow([(582, 566), (616, 566)], color=G)
    s.arrow([(640, 524), (640, 471), (400, 471), (400, 438)], color=P, dashed=True)
    s.tag(520, 476, "快慢两档共用这套索引检索", fill=P)
    return s.render()


@fig("coding-agent-arch", "design/02-coding-agent")
def coding_agent_arch() -> str:
    s = SVG(960, 620, "Coding Agent 的架构",
            ["每个任务一个一次性沙箱，循环里只跑相关测试；",
             "Harness 检查完成证据、新上下文独立审查后才提 PR，推送只走 git 代理"])
    s.box(24, 126, 160, 76, "任务", ["issue 或 IDE 指令", "每天 900 个"], kind="gen")
    s.box(24, 230, 160, 86, "任务队列", ["去重 · 团队配额", "高峰 180 个 / 小时"], kind="cloud")
    s.box(24, 344, 160, 86, "预热池", ["90 秒就绪留 10 个", "检出分支和依赖"], kind="cloud")
    s.arrow([(104, 202), (104, 228)])
    s.arrow([(104, 316), (104, 342)], color=Y)
    s.arrow([(184, 387), (200, 387), (200, 208), (234, 208)], color=Y)
    s.group(216, 120, 400, 330, "一次性沙箱（网络只通包镜像和代码托管）", kind="sec")
    s.box(236, 160, 360, 96, "Agent 循环",
          ["模型决定下一步：搜索 · 查看 · 编辑 · 运行命令", "平均 40 步，P95 84 步"], kind="front")
    s.box(236, 282, 170, 104, "上下文", ["稳定前缀在前", "历史只追加", "每 10 步折叠旧结果"], kind="data")
    s.box(426, 282, 170, 104, "验证", ["lint · 相关测试", "反向依赖深度 2", "失败：错误写回循环"], kind="back")
    s.arrow([(321, 258), (321, 280)], color=P, both=True)
    s.arrow([(490, 256), (490, 280)], color=CY)
    s.arrow([(540, 282), (540, 258)], color=R)
    s.pill(236, 402, 360, 30, "没有长期凭据 · 用完销毁", kind="sec")
    s.box(648, 126, 288, 96, "完成检查（Harness）",
          ["有 diff · 复现测试由失败变通过", "相关测试通过；不满足回循环"], kind="sec")
    s.box(648, 250, 288, 86, "独立审查", ["新上下文只看需求和 diff", "有问题回循环"], kind="front")
    s.box(648, 364, 288, 86, "提 PR", ["附运行过的命令和测试输出", "列出改了哪些测试"], kind="back")
    s.arrow([(596, 334), (626, 334), (626, 174), (646, 174)], color=G)
    s.tag(626, 262, "通过", fill=G)
    s.arrow([(792, 222), (792, 248)], color=R)
    s.arrow([(792, 336), (792, 362)], color=CY)
    s.box(24, 482, 160, 76, "成本与时长", ["$1.32 / 任务", "P50 15.1 分钟"], kind="gen")
    s.box(216, 482, 400, 76, "git 代理", ["沙箱拿受限临时凭据", "只准推本任务分支，再换真实 token"], kind="bus")
    s.box(648, 482, 288, 76, "人审后合并", "CI 跑全量测试（15 分钟）", kind="gen")
    s.arrow([(416, 450), (416, 480)], color=O, dashed=True)
    s.arrow([(616, 520), (646, 520)], color=O)
    s.arrow([(792, 450), (792, 480)], color=G)
    s.text(28, 592, "模型占每天费用的 96%：预热池多放沙箱换时长，划算", size=12, fill=MUTED)
    return s.render()


@fig("agent-serving-arch", "design/05-agent-serving")
def agent_serving_arch() -> str:
    s = SVG(960, 690, "Agent Serving 的架构",
            ["网关管配额和准入，路由让同一会话回到同一副本保住前缀缓存；",
             "等工具的会话把 KV 换到主机内存，计量结果回流成配额和扩缩容"])
    s.box(24, 136, 176, 96, "在线租户 × 2", ["高峰每秒 3 个任务", "TTFT P95 ≤ 1 秒", "TPOT P95 ≤ 50 ms"], kind="gen")
    s.box(24, 252, 176, 76, "离线评测", ["每天 2 万个任务", "当天跑完即可"], kind="gen")
    s.box(232, 136, 196, 192, "模型网关", ["鉴权", "每租户一个 token 桶", "按实际用量退还", "离线请求在批设上限"],
          kind="front")
    s.arrow([(200, 184), (230, 184)])
    s.arrow([(200, 290), (230, 290)])
    s.box(460, 136, 196, 192, "路由", ["按会话 ID 粘滞", "新会话两选一", "挑较闲的副本", "副本故障：迁走重算"],
          kind="cloud")
    s.arrow([(428, 232), (458, 232)], color=CY)
    s.box(700, 136, 236, 192, "计量与监控", ["按租户记未缓存输入、", "命中、输出 token", "命中率 · TTFT · TPOT",
                                          "KV 占用 · 抢占"], kind="data")
    fan(s, 558, 328, [244, 716], 366, mid=348, color=Y)
    n = 0
    for gx in (24, 496):
        s.group(gx, 368, 440, 200, f"机器 {gx // 472 + 1}：8 张 H100 80 GB", kind="cloud")
        for i in range(8):
            n += 1
            s.box(gx + 16 + i * 52, 410, 44, 50, str(n), kind="back", size=13)
        s.arrow([(gx + 220, 462), (gx + 220, 492)], color=P, both=True)
        s.box(gx + 16, 494, 408, 58, "CPU KV 层（2 TB 主机内存）", "接住等工具的会话", kind="data")
    s.arrow([(818, 366), (818, 330)], color=G)
    s.arrow([(818, 136), (818, 122), (330, 122), (330, 134)], color=P, dashed=True)
    s.tag(574, 127, "配额与扩缩容", fill=P)
    s.pill(24, 588, 912, 30, "每个副本：连续批处理 + Chunked Prefill · 优先级调度 · 前缀缓存按租户加 salt", kind="back")
    s.lines(28, 648, ["在途会话 240 个，其中 150 个在等工具；",
                      "命中率从 85% 掉到 50%，Prefill 从 1.9 张卡涨到 6.3 张"], size=12)
    return s.render()


@fig("on-device-arch", "design/06-on-device-assistant")
def on_device_arch() -> str:
    s = SVG(960, 650, "端侧手机助手的架构",
            ["隐私、离线、单步留在手机上；多步任务把实体换成占位符后请云端规划，",
             "云端只返回抽象步骤，由端侧落到具体界面并逐步校验"])
    s.group(24, 126, 640, 474, "手机（12 GB 内存，端侧预算 1.2 GB）", kind="front")
    s.box(44, 166, 180, 66, "用户语音或文字", "单步 2 秒内开始执行", kind="gen")
    s.box(44, 258, 180, 86, "隐私检测", ["规则 + 0.6B", "超时按全部敏感处理"], kind="sec")
    s.box(44, 370, 180, 96, "端侧路由", ["隐私 · 离线 · 单步留本地", "多步直接上云", "不做级联"], kind="cloud")
    s.arrow([(134, 232), (134, 256)])
    s.arrow([(134, 344), (134, 368)], color=R)
    s.box(260, 166, 384, 96, "端侧模型",
          ["0.6B 常驻（0.96 GB）：意图识别、单步规划", "1.7B 按需加载：把步骤落到界面元素", "每步 2.86 s"],
          kind="back")
    s.arrow([(224, 400), (242, 400), (242, 214), (258, 214)], color=Y)
    s.tag(242, 300, "留本地", fill=Y)
    s.box(260, 290, 180, 76, "执行器", ["接口 → 无障碍树", "→ 截图，三级降级"], kind="back")
    s.box(464, 290, 180, 76, "动作校验", ["比对动作前后", "的界面状态"], kind="sec")
    s.arrow([(350, 262), (350, 288)], color=G)
    s.arrow([(440, 328), (462, 328)], color=G)
    s.arrow([(554, 290), (554, 264)], color=R)
    s.tag(574, 280, "下一步", fill=R, anchor="start")
    s.box(464, 396, 180, 70, "用户确认", ["发消息、付款、删除", "执行器强制，不由模型"], kind="sec")
    s.arrow([(554, 366), (554, 394)], color=R)
    s.box(44, 496, 290, 84, "脱敏与映射表", ["实体换成占位符，白名单 6 个键", "映射表加密留端侧，24 小时过期"],
          kind="data")
    s.arrow([(134, 466), (134, 494)], color=Y)
    s.tag(146, 486, "多步", fill=Y, anchor="start")
    s.box(354, 496, 290, 84, "离线时", ["单步任务照常可用", "多步任务提示联网"], kind="gen")
    s.group(696, 126, 240, 474, "云端", kind="data")
    s.box(712, 166, 208, 150, "云端大模型规划",
          ["只看脱敏后的请求和应用名", "看不到屏幕内容", "返回结构化步骤", "超时 4 秒重试一次"], kind="data")
    s.box(712, 340, 208, 120, "容量", ["34.9% 的任务上云", "峰值 438 次 / 秒", "176 台推理实例起"], kind="cloud")
    s.box(712, 484, 208, 96, "账单", ["每天 $5.6 万", "全云端的 11%"], kind="gen")
    s.arrow([(189, 580), (189, 590), (680, 590), (680, 260), (710, 260)], color=P)
    s.tag(680, 410, "脱敏请求", fill=P)
    s.arrow([(712, 190), (646, 190)], color=P)
    s.tag(678, 182, "抽象步骤", fill=P)
    s.text(28, 628, "装机 200 万，每人每天 12 次任务（假设值）", size=12, fill=MUTED)
    return s.render()


@fig("rl-platform-arch", "design/07-agentic-rl-platform")
def rl_platform_arch() -> str:
    s = SVG(960, 640, "Agentic RL 训练平台的架构",
            ["Rollout 控制器驱动多轮生成和工具调用，评分后写进带策略版本的轨迹缓冲；",
             "训练引擎更新后把权重同步回推理引擎。V0 64 卡共卡同步，V1 拆成生成 35 卡、训练 29 卡"])
    s.box(24, 136, 176, 96, "任务池", ["按通过率分档", "过滤全对或全错的组"], kind="data")
    s.box(240, 136, 220, 96, "Rollout 控制器",
          ["每任务发 G = 8 条", "动作上限 · 墙钟上限", "策略错和环境错分开记"], kind="front")
    s.arrow([(200, 184), (238, 184)], color=P)
    s.group(500, 120, 436, 248, "生成侧", kind="back")
    s.box(516, 156, 404, 86, "推理引擎（vLLM / SGLang）",
          ["多轮之间保留 KV · 前缀复用", "权重版本对不上就拒绝接单"], kind="back")
    s.box(516, 262, 404, 90, "环境池",
          ["预热沙箱 · 结束后回滚快照复用", "同一组 G 条从同一快照出发 · 工具调用 1 秒"], kind="cloud")
    s.arrow([(460, 172), (514, 172)], color=CY, both=True)
    s.tag(487, 164, "生成", fill=CY)
    s.arrow([(410, 232), (410, 300), (514, 300)], color=CY, both=True)
    s.tag(462, 292, "动作与观测", fill=CY)
    s.box(240, 262, 140, 90, "评分器", ["终态比对", "跑测试"], kind="sec")
    s.arrow([(300, 232), (300, 260)], color=CY)
    s.box(24, 400, 356, 110, "轨迹缓冲",
          ["token · 奖励分项 · 生成时的策略版本", "工具结果 loss mask = 0", "版本号控制滞后上限 η"], kind="data")
    s.arrow([(310, 352), (310, 398)], color=R)
    s.box(420, 400, 270, 110, "训练引擎（FSDP）",
          ["GRPO 系，组内优势", "token 级聚合", "NaN 就回退检查点"], kind="back")
    s.arrow([(380, 455), (418, 455)], color=P)
    s.box(730, 400, 206, 110, "检查点", ["异步落盘", "V0 每 50 步一次", "权重 · 优化器 · 游标"], kind="data")
    s.arrow([(690, 455), (728, 455)], color=G)
    s.arrow([(600, 400), (600, 384), (950, 384), (950, 199), (922, 199)], color=G)
    s.tag(760, 389, "权重同步", fill=G)
    s.box(24, 540, 356, 76, "监控", "奖励分项 · 长度 · clip · 熵", kind="gen")
    s.arrow([(120, 510), (120, 538)], color=P)
    s.lines(420, 562, ["一步 1,024 条轨迹；同步时一步约 102 秒生成 + 24 秒训练；",
                       "训练 token 里 75.3% 不进梯度，计算量照付"], size=12)
    return s.render()


@fig("tool-posttrain-arch", "design/08-tool-agent-post-training")
def tool_posttrain_arch() -> str:
    s = SVG(960, 660, "工具调用 Agent 后训练的流水线",
            ["数据流水线和评测决定训练做什么：SFT 打底，评测现象决定加 DPO 还是 RL；",
             "过门禁才影子、灰度、全量，线上 bad case 回流成新任务"])
    s.group(24, 126, 912, 196, "数据流水线（一次性投入的 72% 花在预发环境）", kind="data")
    s.box(40, 166, 160, 136, "种子", ["40 个 API", "12 个写操作", "OpenAPI schema", "脱敏请求日志"], kind="gen")
    s.box(222, 166, 170, 136, "任务合成", ["单步 · 多步", "无需调用 · 缺参数", "按 API × 类型", "分格定配额"], kind="front")
    s.box(414, 166, 170, 136, "教师轨迹", ["内网部署的", "更大开源模型", "在预发环境", "真实执行"], kind="back")
    s.box(606, 166, 314, 136, "三层校验（便宜的先做）",
          ["格式 91% → 执行 81.2% → 语义 74.3%", "10 万候选留下 62,942 条",
           "要 3 万条可用：按 40% 估，", "备 7.5 万条候选"], kind="sec")
    for x0, x1, c in ((200, 220, DIM), (392, 412, CY), (584, 604, G)):
        s.arrow([(x0, 234), (x1, 234)], color=c)
    s.box(606, 352, 314, 96, "SFT 数据", ["每格 125 条，尾部也有样本", "带来源和 API 版本"], kind="data")
    s.arrow([(763, 302), (763, 350)], color=R)
    s.box(330, 352, 236, 96, "SFT（LoRA 或全参）",
          ["chat template 和线上一致", "工具结果不计 loss", "8 卡 1.3 小时"], kind="back")
    s.arrow([(606, 400), (568, 400)], color=P)
    s.box(40, 352, 250, 96, "评测", ["留出 API 和留出场景", "写操作单独统计", "按 API 和类型分层"], kind="front")
    s.arrow([(330, 400), (292, 400)], color=G)
    s.box(40, 480, 250, 86, "DPO", ["会做但常选错", "失败轨迹做负例"], kind="back")
    s.box(330, 480, 236, 86, "RL：GRPO", ["多步成功率低", "终态可程序判定"], kind="back")
    s.box(606, 480, 314, 86, "影子 → 灰度 → 全量",
          ["写操作服务端二次校验", "指标越线自动切回上一版"], kind="cloud")
    s.arrow([(165, 448), (165, 478)], color=CY)
    s.arrow([(230, 448), (230, 470), (448, 470), (448, 478)], color=CY)
    s.arrow([(270, 448), (270, 456), (763, 456), (763, 478)], color=CY)
    s.tag(680, 461, "过门禁", fill=CY)
    s.arrow([(920, 523), (944, 523), (944, 104), (120, 104), (120, 124)], color=Y, dashed=True)
    s.tag(530, 109, "线上 bad case → 新任务", fill=Y)
    s.lines(28, 600, ["失败转人工一次约 1.5 美元；成功率每提高 1 个点，每天省 300 美元。",
                      "V0 不训练：改工具描述、按场景路由把工具从 40 个降到 8 个，先测基线"], size=12)
    return s.render()


@fig("deep-research", "design/03-deep-research")
def deep_research() -> str:
    s = SVG(960, 600, "Deep Research 的主循环",
            "主 Agent 写计划、并行派子 Agent 取证，合并后判断缺口；写完报告再逐句核查引用")
    s.box(24, 110, 176, 76, "用户问题", ["澄清范围、时间段、", "对比对象"], kind="gen")
    s.box(232, 110, 260, 76, "主 Agent：研究计划", ["子问题 + 每个要的证据", "+ 预算档"], kind="front")
    s.box(524, 110, 380, 76, "调度器", "任务槽位 · 子 Agent 池 · 预算与超时", kind="cloud")
    s.arrow([(200, 148), (230, 148)])
    s.arrow([(492, 148), (522, 148)], color=CY)
    xs = [424 + i * 152 for i in range(3)]
    fan(s, 714, 186, [x + 70 for x in xs], 230, mid=208, color=Y)
    for x, n in zip(xs, "ABN"):
        s.box(x, 232, 140, 86, f"子 Agent {n}", ["搜索 · 阅读", "写笔记", "笔记写外部存储"], kind="back")
        s.arrow([(x + 70, 318), (x + 70, 356)], color=G)
    s.box(424, 358, 502, 70, "主 Agent：合并", "合并覆盖表，找缺口与冲突，判断是否继续", kind="front")
    s.arrow([(926, 393), (944, 393), (944, 148), (906, 148)], color=Y)
    s.tag(936, 270, "有缺口", fill=Y, anchor="end")
    s.tag(936, 290, "且预算够", fill=Y, anchor="end")
    s.box(24, 358, 220, 70, "写报告", "结论 · 分节 · 引用 ID", kind="data")
    s.arrow([(422, 393), (246, 393)])
    s.tag(334, 381, "停止")
    s.box(24, 470, 220, 96, "引用核查", ["快照比对 → 模型判定", "删句或标", "“未找到依据”"], kind="sec")
    s.arrow([(134, 428), (134, 468)], color=R)
    s.box(276, 470, 220, 96, "交付", ["结论 · 引用", "分歧 · 缺口"], kind="gen")
    s.arrow([(244, 518), (274, 518)])
    s.lines(528, 496, ["子 Agent 只交回引用和 1,200 token 摘要；", "原文留在存储里可回读",
                       "预算和截止时间从主 Agent 切给每个子任务"], size=12)
    return s.render()


@fig("eval-platform", "design/04-agent-eval-platform")
def eval_platform() -> str:
    s = SVG(960, 560, "Agent 评测平台的数据流",
            "任务库和被测版本展开成试次，在一次性沙箱里跑完，按分层与配对统计后决定放行")
    s.box(40, 110, 196, 86, "任务库", ["题面 · 初始状态", "评分器", "参考解 · 标签"], kind="data")
    s.box(40, 222, 196, 86, "被测版本", ["模型 · 提示 · 工具集", "Harness · 镜像"], kind="front")
    s.box(276, 162, 176, 92, "调度器", ["展开成试次", "优先级队列 · 配额"], kind="cloud")
    s.box(494, 110, 196, 76, "预留沙箱池", ["高优先：闸门", "120 个"], kind="sec")
    s.box(494, 230, 196, 76, "共享沙箱池", ["全量回归 · 实验"], kind="cloud")
    s.box(732, 150, 196, 116, "执行", ["一次性沙箱", "模拟服务 · 模拟用户", "Agent 与环境交互"], kind="back")
    s.arrow([(236, 153), (256, 153), (256, 196), (274, 196)], color=P)
    s.arrow([(236, 265), (256, 265), (256, 222), (274, 222)], color=CY)
    s.arrow([(452, 190), (472, 190), (472, 148), (492, 148)], color=R)
    s.arrow([(452, 226), (472, 226), (472, 268), (492, 268)], color=Y)
    s.arrow([(690, 148), (710, 148), (710, 190), (730, 190)])
    s.arrow([(690, 268), (710, 268), (710, 226), (730, 226)])
    row = 336
    s.box(732, row, 196, 86, "评分", ["代码判定 → 评委", "→ 人工抽检"], kind="back")
    s.box(494, row, 196, 86, "统计", ["分层 · 配对 · pass^k", "置信区间"], kind="front")
    s.box(276, row, 176, 86, "报告与门禁", ["对比基线", "放行或拦截"], kind="sec")
    s.arrow([(830, 266), (830, row - 2)], color=G)
    s.arrow([(732, row + 43), (692, row + 43)], color=CY)
    s.arrow([(494, row + 43), (454, row + 43)], color=R)
    s.box(494, 452, 434, 70, "轨迹库", "回放 · 失败归因 · 成本账（按团队 / 模型 / 题集）", kind="data")
    s.arrow([(928, 208), (944, 208), (944, 487), (930, 487)], color=P)
    s.arrow([(494, 487), (20, 487), (20, 153), (38, 153)], color=P, dashed=True)
    s.tag(258, 492, "线上失败轨迹 → 新任务", fill=P)
    return s.render()


# ---------------------------------------------------------------- Harness

@fig("context-assembly", "domains/context/context-compaction")
def context_assembly() -> str:
    s = SVG(960, 560, "上下文由什么组成，压缩时动哪一段",
            ["固定前缀放最前、只追加；增长主要来自工具结果，",
             "按损失从小到大依次清理、外置、摘要、重置"])
    parts = [("工具定义", ["跨请求", "稳定"], 112, "gen"), ("系统提示", ["项目规则", "跨请求稳定"], 132, "gen"),
             ("长期记忆", ["按检索注入", "有上限"], 132, "data"), ("模型输出", ["每步 + a"], 112, "back"),
             ("工具结果", ["每步 + r", "动辄上千 token"], 268, "sec"), ("当前指令", ["放末尾"], 112, "front")]
    x = 26
    edges = []
    for t, sub, w, k in parts:
        s.box(x, 124, w, 82, t, sub, kind=k)
        edges.append((x, x + w))
        x += w + 8
    split = edges[3][0] - 4
    s.line(26, 222, split, 222, color=MUTED, width=2)
    s.line(split, 222, edges[-1][1], 222, color=R, width=2, dashed=True)
    s.text((26 + split) / 2, 244, "固定前缀 P：顺序和序列化固定，KV Cache 能复用", size=12, fill=MUTED, anchor="middle")
    s.text((split + edges[-1][1]) / 2, 244, "逐步累积：只追加；压缩点之后的缓存要重写", size=12, fill=R, anchor="middle")
    s.text(480, 288, "不够再往右：损失越来越大", size=13, fill=MUTED, anchor="middle")
    steps = [("清理", ["旧工具结果 → 占位符", "能找回：原文在日志里"], "back"),
             ("外置", ["原文写文件，上下文留路径", "能找回：按路径读回"], "back"),
             ("摘要", ["早期轮次换成一段摘要", "只有原文另存才能找回"], "cloud"),
             ("重置", ["新会话 + 结构化交接文件", "只保留交接文件里的字段"], "sec")]
    for i, (t, sub, k) in enumerate(steps):
        bx = 26 + i * 232
        s.box(bx, 304, 212, 96, t, sub, kind=k)
        if i:
            s.arrow([(bx - 20, 352), (bx - 2, 352)])
    s.box(26, 430, 908, 92, "上下文不是唯一的状态：Event Log + Checkpoint",
          ["所有调用和结果写进事件日志；", "恢复时按日志重建，有副作用的步骤不重新执行（见第 4 节）"], kind="data")
    return s.render()


@fig("trace-tree", "domains/services/tracing-replay")
def trace_tree() -> str:
    s = SVG(960, 540, "一次 Agent 运行的 Trace",
            "Span 按父子关系组成树：时间轴上看关键路径，树上按子树归因成本和失败")
    t0, t1, sec = 270, 920, 40
    X = lambda t: t0 + (t1 - t0) * t / sec   # noqa: E731
    for k in range(5):
        s.line(X(k * 10), 106, X(k * 10), 384, color="#1e293b")
        s.text(X(k * 10), 402, f"{k * 10}s", size=12, fill=MUTED, anchor="middle")
    spans = [("invoke_agent", 0, 40, CY, "white"), ("  chat  第 1 步", 0, 6, G, MUTED),
             ("  execute_tool  search", 6, 14, Y, MUTED), ("  chat  第 2 步", 14, 21, G, MUTED),
             ("  execute_tool  read_file", 21, 23, Y, MUTED), ("  execute_tool  run_tests", 21, 33, R, MUTED),
             ("  chat  第 3 步", 33, 40, G, MUTED)]
    for i, (name, a, b, col, tc) in enumerate(spans):
        y = 118 + i * 38
        s.text(28, y + 16, name.strip() if i == 0 else "└ " + name.strip(), size=12, fill=tc)
        fill = {CY: C["front"][0], G: C["back"][0], Y: C["cloud"][0], R: C["sec"][0]}[col]
        s.rect(X(a), y, X(b) - X(a), 22, fill, stroke=col)
    s.text(X(6) + 8, 118 + 38 + 16, "输入 16,000 · 输出 400", size=12, fill=G)
    s.text(X(23) + 8, 118 + 4 * 38 + 16, "← 与 run_tests 并行", size=12, fill=MUTED)
    s.text(X(33) - 8, 118 + 5 * 38 + 16, "status=ERROR", size=12, fill=R, anchor="end")
    s.text(920, 426, "父 Span 的耗时看关键路径，不是子 Span 之和", size=12, fill=MUTED, anchor="end")
    s.box(28, 448, 440, 68, "头部采样", "开始时按 trace_id 哈希决定，整条一致", kind="gen")
    s.box(492, 448, 440, 68, "尾部采样", "等 Trace 结束，出错或慢的必留，其余按比例", kind="sec")
    return s.render()


@fig("multi-agent-tree", "domains/orchestration/multi-agent-runtime")
def multi_agent_tree() -> str:
    s = SVG(960, 640, "多 Agent 运行时的任务树",
            ["预算、截止时间和权限从父节点切给子节点；", "结果按结构化字段回收，失败只重跑那棵子树"])
    s.box(370, 114, 220, 80, "主 Agent  root", ["拆分 · 汇总", "先留出汇总用的预算"], kind="front")
    s.box(110, 214, 740, 52, "交接包", "task_path · attempt · deadline · budget · scopes · output_schema", kind="gen",
          size=13)
    s.arrow([(480, 194), (480, 212)], color=CY)
    xs = [26 + i * 230 for i in range(4)]
    fan(s, 480, 266, [x + 103 for x in xs], 304, mid=286, color=CY)
    subs = [("A", "完成", "back"), ("B", "完成", "back"), ("C", "超时 → 交回部分结果", "sec"), ("D", "完成", "back")]
    for x, (n, st, k) in zip(xs, subs):
        s.box(x, 306, 206, 84, f"子 Agent {n}", [f"root/research/{n}", st], kind=k)
    cx = xs[2]
    s.box(cx, 420, 98, 66, "C1", "失败 → 重派", kind="sec", size=13)
    s.box(cx + 108, 420, 98, 66, "C2", "已完成", kind="back", size=13)
    s.arrow([(cx + 103, 390), (cx + 103, 404), (cx + 49, 404), (cx + 49, 418)], color=R)
    s.arrow([(cx + 103, 404), (cx + 157, 404), (cx + 157, 418)], color=G)
    s.lines(xs[3] + 4, 440, [("检查点：", R), ("只重跑失败的子树", R)], size=12)
    for x in xs[:2]:
        s.arrow([(x + 103, 390), (x + 103, 518)], color=P)
    s.arrow([(xs[3] + 103, 390), (xs[3] + 103, 410), (xs[3] + 103, 500), (440, 500), (440, 518)], color=P)
    s.box(26, 520, 436, 100, "结果回收（fan-in）",
          ["先按 output_schema 校验，不合格的走故障处理", "合并层按（路径, 尝试号, 字段）做幂等写",
           "越权写、重复送达都被拒，到达顺序不影响结果"], kind="data")
    s.box(486, 520, 448, 100, "取消与预算传播",
          ["父任务取消或超预算 → 信号传到所有在跑的子树", "TaskGroup 式结构化并发：不留孤儿",
           "两级预留：子任务结束后未用的额度退回父节点"], kind="sec")
    return s.render()


# ---------------------------------------------------------------- 推理与部署

@fig("prefix-cache", "domains/inference/agent-serving")
def prefix_cache() -> str:
    s = SVG(960, 760, "两种前缀缓存怎么命中",
            ["vLLM 按整块哈希、第一次不命中就停；", "SGLang 用基数树按 token 匹配，共享前缀活得最久"])
    s.group(24, 116, 912, 290, "vLLM：链式块哈希（块大小 B = 4）", kind="front")
    s.text(44, 162, "请求 1", size=13, fill=MUTED)
    s.text(44, 264, "请求 2", size=13, fill=MUTED)
    req1 = ["h0 = H(salt, token)", "h1 = H(h0, token)", "h2 = H(h1, token)", "h3 = H(h2, token)"]
    req2 = [("命中，引用 +1", "back"), ("命中，引用 +1", "back"), ("内容不同，不命中", "sec"), ("之后全部重算", "sec")]
    for i in range(4):
        x = 44 + i * 222
        s.box(x, 172, 206, 62, f"块 {i}", req1[i], kind="data")
        s.box(x, 274, 206, 62, f"块 {i}", req2[i][0], kind=req2[i][1])
        if i < 2:
            s.arrow([(x + 103, 234), (x + 103, 272)], color=G, dashed=True)
    s.lines(44, 362, ["按整块复用。若整段命中且需重算末位置，最多重算一块",
                      "第 i 个 token 改了：所在的整块和之后全部失效"], size=12)
    s.lines(500, 362, ["释放的块进 LRU 空闲队列，保留哈希，还能被命中", ("按租户设置不同的 cache_salt 以隔离缓存", R)],
            size=12)

    s.group(24, 426, 912, 310, "SGLang：RadixAttention 基数树", kind="back")
    s.box(160, 462, 240, 62, "根", "共享系统提示 + 工具", kind="data")
    s.box(44, 560, 200, 54, "会话 A 第 1 轮", None, kind="data", size=13)
    s.box(316, 560, 200, 54, "会话 B 第 1 轮", None, kind="data", size=13)
    s.box(44, 650, 200, 62, "会话 A 第 2 轮", "叶子：最先被淘汰", kind="gen", size=13)
    s.box(316, 650, 200, 62, "新请求", "最长前缀匹配", kind="back", size=13)
    fan(s, 280, 524, [144, 416], 558, mid=542, color=P)
    s.arrow([(144, 614), (144, 648)], color=P)
    s.arrow([(416, 614), (416, 648)], color=G, dashed=True)
    s.lines(548, 500, ["图中每页 1 个 token", "匹配可以停在任意位置，", "边会被拆成两段", "",
                       "LRU 只淘汰叶子：", "公共祖先要等子节点都没了", "才会被淘汰", "",
                       "调度：最长共享前缀优先，", "命中高但可能饿死冷门前缀"], size=12, gap=21)
    return s.render()


@fig("moe-ep", "domains/inference/moe-inference")
def moe_ep() -> str:
    s = SVG(960, 590, "专家并行（EP）里一个 MoE 层怎么走",
            ["每层两次 all-to-all：dispatch 把 token 送到专家所在的卡，", "combine 再送回来加权求和"])
    for g in range(4):
        x = 24 + g * 230
        s.group(x, 112, 220, 406, f"GPU {g}", kind="cloud")
        cx = x + 110
        s.box(x + 12, 144, 196, 72, "注意力 + 路由", ["本卡 token", "选 top-k 专家"], kind="back")
        s.box(x + 12, 290, 196, 72, f"专家 {2 * g}、{2 * g + 1}", ["只跑分到", "自己的 token"], kind="data")
        s.box(x + 12, 436, 196, 72, "加权求和 + 残差", ["按路由权重", "合并 k 份输出"], kind="back")
        for a, b in ((216, 238), (268, 288), (362, 384), (414, 434)):
            s.arrow([(cx, a), (cx, b)], color=O)
    s.pill(40, 240, 880, 28, "dispatch：第一次 all-to-all（每 token 发出 k 份隐藏向量）", kind="bus")
    s.pill(40, 386, 880, 28, "combine：第二次 all-to-all（收回 k 份专家输出）", kind="bus")
    s.lines(480, 548, ["DeepSeek-V3：58 个 MoE 层 → 一步 Decode 116 次 all-to-all；",
                       "每 token 最多发到 4 个节点，先走 IB 再走 NVLink"], size=12, anchor="middle", gap=20)
    return s.render()


@fig("kv-ranges", "domains/inference/long-context-serving")
def kv_ranges() -> str:
    s = SVG(960, 470, "长上下文下 KV 存哪一段", "每格是一个历史 token；亮色是生成当前 token 时要读的 KV")
    n, x0, cw, step = 32, 324, 15, 18.5
    rows = [("全注意力", "KV 随上下文线性增长", "back", set(range(n))),
            ("滑动窗口 W", ["KV 封顶在 W；", "感受野随层数 × W 增长"], "front", set(range(n - 9, n))),
            ("attention sink + 窗口", ["保留开头 4 个 sink，", "删掉它们困惑度会崩"], "cloud", {0, 1, 2, 3} | set(range(n - 9, n))),
            ("H2O / SnapKV", ["按注意力分数挑；后面才", "用到的信息可能已被删"], "sec",
             {0, 1, 3, 7, 12, 16, 17, 22} | set(range(n - 6, n)))]
    for r, (name, sub, k, keep) in enumerate(rows):
        y = 112 + r * 80
        s.text(28, y + 14, name, size=14, weight=600)
        s.lines(28, y + 34, [sub] if isinstance(sub, str) else sub, size=12, gap=17)
        fill, stroke = C[k]
        for i in range(n):
            on = i in keep
            s.rect(x0 + i * step, y, cw, 34, fill if on else PANEL, stroke=stroke if on else "#1e293b", rx=2)
    s.text(x0, 448, "← 最早的 token", size=12, fill=MUTED)
    s.text(x0 + (n - 1) * step + cw, 448, "当前位置 →", size=12, fill=MUTED, anchor="end")
    return s.render()


# ---------------------------------------------------------------- 后训练

@fig("training-parallel", "domains/training/training-systems")
def training_parallel() -> str:
    s = SVG(960, 580, "训练并行：切什么、通信什么",
            ["DP 切数据、TP 切层内矩阵、PP 按层切段；", "ZeRO 在 DP 的基础上把模型状态也切开"])
    cols = [("数据并行 DP", ["每卡完整模型，切 batch", "每步梯度 all-reduce", "每卡 16Ψ 模型状态"], "back"),
            ("张量并行 TP", ["切每层内的矩阵", "（列切 + 行切）", "每层前向、反向各一次", "all-reduce；要高带宽，放节点内"], "front"),
            ("流水线并行 PP", ["按层切成 p 段", "段之间点对点传激活和梯度", "气泡 (p−1)/m"], "bus")]
    for i, (t, sub, k) in enumerate(cols):
        s.box(24 + i * 308, 116, 296, 136, t, sub, kind=k)
    s.lines(28, 290, ["ZeRO：数据并行度 N_d 张卡上，每卡模型状态",
                      "（BF16 混合精度 + Adam，16 字节/参数）"], size=13, fill="white", gap=20)
    full, shard = C["data"], C["back"]
    unit = 30
    bars = [("普通 DP", [(16, full)], "16Ψ"),
            ("ZeRO-1  切优化器", [(4, full), (12 / 8, shard)], "4Ψ + 12Ψ/N_d = 5.5Ψ（N_d = 8）"),
            ("ZeRO-2  再切梯度", [(2, full), (14 / 8, shard)], "2Ψ + 14Ψ/N_d = 3.75Ψ（N_d = 8）"),
            ("ZeRO-3  再切参数", [(16 / 8, shard)], "16Ψ/N_d = 2Ψ（N_d = 8）")]
    for r, (name, segs, lab) in enumerate(bars):
        y = 344 + r * 48
        s.text(28, y + 19, name, size=13, fill="white")
        x = 224
        for v, (f, st) in segs:
            s.rect(x, y, v * unit, 28, f, stroke=st)
            x += v * unit
        if r == 0:
            s.text(224 + 8 * unit, y + 19, "参数 2 · 梯度 2 · 优化器状态 12（字节/参数）", size=12, fill=MUTED, anchor="middle")
        s.text(x + 12, y + 19, lab, size=12, fill=MUTED)
    s.rect(560, 542, 18, 14, full[0], stroke=full[1])
    s.text(586, 554, "每卡完整一份", size=12, fill=MUTED)
    s.rect(740, 542, 18, 14, shard[0], stroke=shard[1])
    s.text(766, 554, "切成 1/N_d", size=12, fill=MUTED)
    return s.render()


@fig("moe-routing", "domains/training/moe-training")
def moe_routing() -> str:
    s = SVG(960, 600, "MoE 层的一次前向",
            ["路由器给每个 token 选 top-k 专家；", "超过容量的分配被丢弃，被丢的 token 只走残差"])
    for i in range(4):
        s.box(24, 116 + i * 82, 132, 66, f"token {i + 1}", "隐藏向量 x", kind="gen", size=13)
        s.arrow([(156, 149 + i * 82), (194, 270)])
    s.box(196, 184, 208, 172, "路由器", ["p = softmax(W_r · x)", "取 top-k（k = 2）", "", "门控值 g 只经", "选中的专家传梯度"],
          kind="front")
    exp = [("已满 3/3", "back"), ("2/3", "back"), ("超出 → 丢弃 1 个", "sec"), ("1/3", "back")]
    for i, (st, k) in enumerate(exp):
        y = 116 + i * 82
        s.box(450, y, 200, 66, f"专家 {i + 1}", ["容量 C = 3", st], kind=k, size=13)
        s.arrow([(404, 270), (448, y + 33)], color=CY)
        s.arrow([(650, y + 33), (690, 270)], color=G)
    s.box(692, 172, 244, 196, "合并输出", ["y = x + Σ g_i · E_i(x)", "", "被丢弃的分配：g 置 0", "不重新归一化",
                                       "全被丢的 token：y = x"], kind="back")
    s.text(480, 470, "C = ⌈CF · k · T / E⌉：均匀随机路由下，CF 1.0 / 1.25 / 2.0 的丢弃率约 3.45% / 0.01% / 0",
           size=12, fill=MUTED, anchor="middle")
    s.box(24, 490, 912, 86, "负载均衡",
          ["辅助损失 α · E · Σ f_i · P_i（均匀时等于 α）· router z-loss 压住 logits",
           "DeepSeek-V3 用逐专家偏置、不加损失"], kind="data")
    return s.render()


@fig("context-parallel", "domains/training/long-context-training")
def context_parallel() -> str:
    s = SVG(960, 670, "两种上下文并行",
            ["Ring Attention 让 KV 块沿环传、和计算重叠；", "Ulysses 用两次 all-to-all 把按序列切换成按头切"])
    s.group(24, 116, 440, 530, "Ring Attention：每卡留 Q，KV 沿环传", kind="front")
    cx, cy, rr = 244, 318, 122
    pos = [(cx, cy - rr), (cx + rr, cy), (cx, cy + rr), (cx - rr, cy)]
    bw, bh = 150, 76
    hw, hh = bw / 2, bh / 2
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pos
    for pts in ([(x0 + hw, y0), (x1, y0), (x1, y1 - hh - 2)], [(x1, y1 + hh), (x1, y2), (x2 + hw + 2, y2)],
                [(x2 - hw, y2), (x3, y2), (x3, y3 + hh + 2)], [(x3, y3 - hh), (x3, y0), (x0 - hw - 2, y0)]):
        s.arrow(pts, color=CY)
    for k, (px, py) in enumerate(pos):
        s.box(px - bw / 2, py - bh / 2, bw, bh, f"卡 {k}", [f"Q{k} 常驻", "当前 KV 块 → 下一张"], kind="back", size=13)
    s.text(cx, cy + 5, "P − 1 步", size=13, fill=MUTED, anchor="middle")
    s.lines(44, 500, ["P − 1 步后，每个 Q 块都见过全部 KV 块", ("能盖住通信：c ≥ F / B", CY), ("（H100 机内约 2,200 token）", CY),
                      "通信量随序列长度线性增长，", "不随卡数下降"], size=12, gap=20)

    s.group(484, 116, 452, 530, "Ulysses：all-to-all 把序列切换成头切", kind="bus")
    xs = [500 + i * 108 for i in range(4)]
    for x in xs:
        cxk = x + 50
        s.box(x, 150, 100, 76, f"卡 {(x - 500) // 108}", ["N/P 个 token", "全部 H 个头"], kind="back", size=13)
        s.box(x, 296, 100, 112, f"卡 {(x - 500) // 108}", ["全部 N", "token", "H/P 个头", "完整注意力"], kind="data",
              size=13)
        s.box(x, 474, 100, 76, f"卡 {(x - 500) // 108}", ["换回", "按序列切"], kind="back", size=13)
        for a, b in ((226, 244), (270, 294), (408, 418), (444, 472)):
            s.arrow([(cxk, a), (cxk, b)], color=O)
    s.pill(500, 244, 424, 26, "all-to-all：QKV 消息量 3Nh", kind="bus")
    s.pill(500, 418, 424, 26, "all-to-all：输出消息量 Nh", kind="bus")
    s.lines(504, 574, [("每条链路每层 4Nh / P：", O), ("N 和 P 同比例增长时不变", O),
                       "约束：P 不超过注意力头数且能整除；", "GQA 下 K、V 头更少"], size=12, gap=20)
    return s.render()


# ---------------------------------------------------------------- 论文精读

@fig("react-trace", "papers")
def react_trace() -> str:
    s = SVG(960, 744, "ReAct：把思考当成不改变环境的动作",
            ["扩展动作空间 Â = A ∪ L：选到 L 里的思考只追加到上下文，选到 A 里的动作才交给环境执行；",
             "不改环境、不训练，只改 few-shot 提示词"])
    # 左：循环
    s.box(24, 130, 200, 64, "上下文 c_t", ["o_1, a_1, …, o_t"], kind="data")
    s.box(24, 230, 200, 68, "策略 π(â_t | c_t)", ["冻结的 PaLM-540B", "+ few-shot 示例"], kind="front", size=13)
    s.arrow([(124, 194), (124, 228)], color=P)
    s.box(24, 336, 200, 60, "â_t ∈ L：思考", "不作用于环境", kind="cloud", size=13)
    s.box(250, 336, 200, 60, "â_t ∈ A：动作", "search · lookup · finish", kind="back", size=13)
    s.arrow([(90, 298), (90, 334)], color=CY)
    s.arrow([(170, 298), (170, 316), (300, 316), (300, 334)], color=CY)
    s.box(250, 230, 200, 68, "维基百科 API", ["执行动作", "返回 o_{t+1}"], kind="gen", size=13)
    s.arrow([(400, 336), (400, 300)], color=G)
    s.arrow([(350, 230), (350, 162), (226, 162)], color=MUTED)
    s.tag(350, 200, "c_{t+1} = (c_t, â_t, o_{t+1})", anchor="middle")
    s.arrow([(24, 366), (12, 366), (12, 162), (22, 162)], color=Y)
    s.lines(28, 426, ["思考：c_{t+1} = (c_t, â_t)，没有工具结果"], size=12, fill=Y)
    s.lines(28, 446, ["代价：每多一次思考，多一次模型调用和一段上下文"], size=12)

    # 右：轨迹
    s.text(484, 140, "HotpotQA 的稠密写法：每步 Thought → Action → Observation", size=13, fill=MUTED, weight=600)
    rows = [("Thought 1", "I need to search x, find y, then find z", "cloud"),
            ("Action 1", "search[x]", "back"),
            ("Observation 1", "实体页面的前 5 句；不存在时给 top-5 相似实体", "gen"),
            ("Thought 2", "从工具结果里提取要点，决定下一步查什么", "cloud"),
            ("Action 2", "lookup[y]：当前页面里下一句含 y 的句子", "back"),
            ("Thought 3", "maybe I can search x instead · 1844 < 1989", "cloud"),
            ("Action 3", "finish[answer]", "back")]
    for i, (k, v, kd) in enumerate(rows):
        y = 156 + i * 40
        fill, stroke = C[kd]
        s.rect(484, y, 452, 34, fill, stroke=stroke, rx=6)
        s.text(496, y + 22, k, size=12, fill=stroke, weight=600)
        s.text(612, y + 22, v, size=12, fill="white")
    s.lines(484, 454, ["ALFWorld、WebShop 用稀疏写法：思考是特殊动作，环境固定回 OK."], size=12)

    # 下：结果
    s.text(24, 500, "ALFWorld 134 个未见游戏的总成功率（%）", size=13, fill=MUTED, weight=600)
    bars = [("ReAct（最好的提示）", 71, G), ("ReAct-IM", 53, Y), ("ReAct（最差的提示）", 48, G),
            ("Act（最好的提示）", 45, CY), ("BUTLER（10^5 条专家轨迹）", 37, DIM)]
    for i, (t, v, col) in enumerate(bars):
        y = 516 + i * 30
        s.text(24, y + 15, t, size=12, fill="white")
        s.rect(230, y + 2, v * 3.2, 18, col)
        s.text(230 + v * 3.2 + 8, y + 16, str(v), size=12, fill="white")
    s.text(560, 500, "知识任务：互有胜负，组合最好", size=13, fill=MUTED, weight=600)
    s.box(560, 516, 376, 60, "HotpotQA 27.4 对 CoT 29.4", ["失败：推理错误 47%，CoT 的幻觉 56%"], kind="sec", size=13)
    s.box(560, 588, 376, 60, "FEVER 60.9 对 CoT 56.3", ["SUPPORTS 和 REFUTES 可能只差一点"], kind="back", size=13)
    s.lines(28, 688, ["回退规则 A：ReAct 在 T_max 步内（HotpotQA 7、FEVER 5）没给答案，改用 CoT-SC 的多数答案；",
                      "规则 B：21 个 CoT-SC 样本里多数答案的票数没过半，改用 ReAct"], size=12)
    return s.render()


@fig("r1-stages", "papers")
def r1_stages() -> str:
    s = SVG(960, 780, "DeepSeek-R1：从纯 RL 的 R1-Zero 到四阶段流水线",
            ["R1-Zero 证明只靠规则奖励的 RL 就能长出反思和验证，但可读性差、只会推理题；",
             "R1 用冷启动数据、两轮 RL 和一次重新 SFT 补上这两点，最后把同一份 SFT 数据蒸馏给小模型"])
    s.group(24, 126, 912, 124, "R1-Zero：不做 SFT，直接在基座上跑 GRPO", kind="cloud")
    s.box(44, 162, 200, 68, "DeepSeek-V3-Base", ["671B MoE", "预训练好的基座"], kind="gen", size=13)
    s.box(284, 162, 360, 68, "GRPO + 规则奖励", ["准确性 + 格式，等权；不用神经奖励模型",
          "每步 32 题 × 16 个回答，共 10,400 步"], kind="cloud", size=13)
    s.box(684, 162, 232, 68, "R1-Zero", ["反思词频率涨到 5 到 7 倍", "中英混杂、可读性差"], kind="sec", size=13)
    s.arrow([(244, 196), (282, 196)], color=MUTED)
    s.arrow([(644, 196), (682, 196)], color=Y)

    s.group(24, 290, 912, 190, "R1：四个阶段", kind="back")
    stages = [("冷启动 SFT", ["几千条第一人称长 CoT", "在 V3-Base 上微调"], "front", "Dev-1 · 推理略降"),
              ("第一阶段 RL", ["规则奖励 + 语言一致性", "ε = 10，最长 32,768"], "cloud", "Dev-2 · 推理明显提升"),
              ("拒绝采样 + SFT", ["约 60 万推理 + 20 万通用", "从 V3-Base 重新微调"], "data", "Dev-3 · 写作、代码工程上升"),
              ("第二阶段 RL", ["规则奖励 + 奖励模型", "1,700 步，RM 只在最后 400 步"], "back", "R1 · 偏好和指令遵循")]
    xs = [44 + i * 226 for i in range(4)]
    for x, (t, sub, k, out) in zip(xs, stages):
        s.box(x, 330, 202, 84, t, sub, kind=k, size=13)
        s.pill(x, 432, 202, 28, out, kind=k)
        s.arrow([(x + 101, 414), (x + 101, 430)], color=C[k][1])
    for a, b in zip(xs, xs[1:]):
        s.arrow([(a + 202, 372), (b - 2, 372)], color=G)
    s.arrow([(800, 230), (800, 262), (145, 262), (145, 328)], color=R)
    s.tag(472, 262, "R1-Zero 生成轨迹，过滤后由 V3 改写成冷启动数据", fill=R)

    s.group(24, 504, 912, 186, "蒸馏和 SFT 数据的配比", kind="data")
    s.text(44, 552, "按样本：804,745 条", size=12, fill="white")
    s.text(44, 596, "按 token：约 43.1 亿", size=12, fill="white")
    parts = [("Math", 395_285, 6_094.2, P), ("Code", 211_129, 7_435.7, CY),
             ("STEM + Logic", 20_519, None, Y), ("General", 177_812, 1_419.8, G)]
    tok = {"Math": 395_285 * 6_094.2, "Code": 211_129 * 7_435.7,
           "STEM + Logic": 10_124 * 4_928.8 + 10_395 * 2_739.0, "General": 177_812 * 1_419.8}
    tot_n, tot_t = sum(p[1] for p in parts), sum(tok.values())
    for row, (y, share) in enumerate([(538, {p[0]: p[1] / tot_n for p in parts}),
                                      (582, {k: v / tot_t for k, v in tok.items()})]):
        x = 210
        for name, _, _, col in parts:
            w = 380 * share[name]
            s.rect(x, y, w - 1, 22, col)
            x += w
    s.text(210 + 380 * (1 - 177_812 / tot_n) + 8, 530, "General 22.1%", size=12, fill=G)
    s.lines(44, 636, ["紫 Math · 青 Code · 黄 STEM 和 Logic · 绿 General", "数学和代码占 92% 的 token；General 只占 5.9%"],
            size=12)
    s.box(640, 530, 276, 140, "蒸馏：只做 SFT，不做 RL", ["同一份 80 万条，2 到 3 个 epoch", "基座：Qwen2.5 1.5B 到 32B、",
          "Llama 8B 和 70B", "比 32B 上直接做 RL 全面更好"], kind="data", size=13)
    s.arrow([(xs[2] + 101, 460), (xs[2] + 101, 486), (778, 486), (778, 528)], color=P)
    s.lines(28, 724, ["成本（H800 每卡时 2 美元）：R1-Zero 101K 卡时 + SFT 数据构造 5K + R1 41K = 147K 卡时，约 29.4 万美元；",
                      "不含 V3-Base 的预训练，也不含前期在小模型上的探索"], size=12)
    return s.render()


@fig("dapo-changes", "papers")
def dapo_changes() -> str:
    s = SVG(960, 700, "DAPO 在 GRPO 目标上改的四处",
            ["Qwen2.5-32B 上跑朴素 GRPO 达不到 R1-Zero 式训练的效果，作者归结为四个问题；",
             "优势仍是组内标准化，另外去掉了 KL 项，奖励用 ±1 的规则正确性"])
    cards = [
        ("Clip-Higher", "熵塌缩：低概率的探索 token 提不上来", "cloud",
         ["上下界解耦：ε_low = 0.2，ε_high = 0.28", "只调大上界，下界不动，免得负优势 token 压到 0"]),
        ("Dynamic Sampling", "全对或全错的组优势为 0，没有梯度", "back",
         ["约束 0 < 答对个数 < G", "过采样，填满 batch 再训练"]),
        ("Token-level loss", "长回答的 token 权重小，乱码罚不动", "data",
         ["分母从每条回答的长度 |o_i|", "改成整组的总 token 数 Σ|o_i|"]),
        ("Overlong Reward Shaping", "截断样本统一受罚，引入奖励噪声", "sec",
         ["先屏蔽截断样本的 loss", "再在缓冲区内线性加长度惩罚"]),
    ]
    for i, (t, prob, k, how) in enumerate(cards):
        x, y = 24 + (i % 2) * 462, 126 + (i // 2) * 128
        fill, stroke = C[k]
        s.rect(x, y, 450, 116, PANEL, stroke=stroke, rx=10)
        s.text(x + 16, y + 28, t, size=14, fill=stroke, weight=600)
        s.text(x + 16, y + 52, prob, size=12, fill=MUTED)
        s.line(x + 16, y + 66, x + 434, y + 66, color=DIM, width=1)
        for j, h in enumerate(how):
            s.text(x + 16, y + 86 + j * 20, h, size=12, fill="white")

    # 下：三张小推导图
    y0 = 412
    s.text(24, y0, "从 0.01 涨到 0.5 要几个 rollout 步", size=13, fill=MUTED, weight=600)
    for j, (lab, n, col) in enumerate([("ε_high = 0.2", 22, DIM), ("ε_high = 0.28", 16, Y)]):
        yy = y0 + 22 + j * 34
        s.text(24, yy + 16, lab, size=12, fill="white")
        s.rect(140, yy + 3, n * 6, 18, col)
        s.text(140 + n * 6 + 8, yy + 17, f"{n} 步", size=12, fill="white")
    s.lines(24, y0 + 110, ["上限按比例算：旧概率 0.01 最多到 0.012，", "0.9 的上界 1.08，等于不受限"], size=12)

    x1 = 330
    s.text(x1, y0, "一组 G = 4，乱码回答 12,000 token", size=13, fill=MUTED, weight=600)
    s.box(x1, y0 + 16, 290, 70, "样本级（GRPO）", ["乱码每个 token 的惩罚只有", "600 token 错误回答的 1/20"],
          kind="gen", size=13)
    s.box(x1, y0 + 94, 290, 70, "token 级（DAPO）", ["每个 token 的系数绝对值相同", "回答的总权重正比于长度"],
          kind="data", size=13)

    x2, w2 = 650, 286
    s.text(x2, y0, "软超长惩罚（式 13）", size=13, fill=MUTED, weight=600)
    ax, ay, aw, ah = x2 + 30, y0 + 30, w2 - 40, 96
    s.line(ax, ay, ax, ay + ah, color=DIM)
    s.line(ax, ay + ah, ax + aw, ay + ah, color=DIM)
    xa = ax + aw * (16_384 - 12_000) / (20_480 - 12_000)
    s.raw(f'<polyline points="{ax},{ay + 10} {xa:.1f},{ay + 10} {ax + aw},{ay + ah - 6}" fill="none" stroke="{R}" stroke-width="2"/>')
    s.text(ax - 6, ay + 14, "0", size=11, fill=MUTED, anchor="end")
    s.text(ax - 6, ay + ah - 2, "−1", size=11, fill=MUTED, anchor="end")
    s.line(xa, ay + 10, xa, ay + ah, color=DIM, dashed=True)
    s.text(xa, ay + ah + 16, "16,384", size=11, fill=MUTED, anchor="middle")
    s.text(ax + aw / 2, ay + ah + 32, "回答长度（token）", size=11, fill=DIM, anchor="middle")
    s.text(ax + aw, ay + ah + 16, "20,480", size=11, fill=MUTED, anchor="end")
    s.text(xa - 8, ay + 56, "缓冲区 4,096 →", size=12, fill=R, anchor="end")

    s.lines(24, 610, ["训练配置：prompt batch 512、每题 16 个回答，mini-batch 512 按回答计，每个 rollout 步 16 次梯度更新，"
                      "所以 clip 真的起作用；",
                      "AIME 评测重复 32 次取 avg@32 · 消融是按 Overlong Filtering → Clip-Higher → 软超长惩罚 → token 级 loss → "
                      "动态采样的顺序逐项累加的，",
                      "没有逐项去掉的对照，也没有多种子误差"], size=12)
    return s.render()


@fig("dpo-vs-rlhf", "papers")
def dpo_vs_rlhf() -> str:
    s = SVG(960, 800, "DPO：把 RLHF 的奖励建模和 RL 两步合成一个分类 loss",
            ["KL 约束奖励最大化的最优策略有闭式解，反过来把奖励写成 β·log(π/π_ref) + β·log Z；",
             "代入 Bradley-Terry 后 Z(x) 上下约掉，偏好 loss 直接成为策略的 loss"])
    # RLHF
    s.group(24, 126, 912, 140, "RLHF：三步，PPO 阶段要同时维护多个模型、在线采样", kind="sec")
    st = [("SFT", ["得到 π^SFT"], "gen"),
          ("奖励模型 r_φ", ["偏好对上按 Bradley-Terry", "最大似然训练（式 2）"], "cloud"),
          ("PPO", ["最大化 r_φ − β·KL（式 3）", "在线采样，对超参数敏感"], "sec")]
    xs = [44, 248, 568]
    ws = [164, 280, 348]
    for x, w, (t, sub, k) in zip(xs, ws, st):
        s.box(x, 166, w, 80, t, sub, kind=k, size=13)
    s.arrow([(208, 206), (246, 206)], color=MUTED)
    s.arrow([(528, 206), (566, 206)], color=Y)

    # 推导
    s.group(24, 290, 912, 196, "推导：一个变量替换（第 4 节、附录 A.1）", kind="front")
    steps = [("① 闭式最优解", "π*(y|x) = π_ref · exp(r/β) / Z(x)"),
             ("② 取对数反解奖励", "r = β·log(π*/π_ref) + β·log Z(x)"),
             ("③ 代入 Bradley-Terry", "p(y_w ≻ y_l) = σ(r̂(y_w) − r̂(y_l))，Z(x) 约掉"),
             ("④ DPO loss（式 7）", "−log σ(β·log π_θ(y_w)/π_ref(y_w) − β·log π_θ(y_l)/π_ref(y_l))")]
    for i, (t, f) in enumerate(steps):
        y = 326 + i * 38
        s.text(44, y + 20, t, size=13, fill=CY, weight=600)
        s.rect(236, y + 2, 680, 28, PANEL, stroke=DIM, rx=6)
        s.text(250, y + 21, f, size=12, fill="white")

    # DPO
    s.group(24, 510, 912, 128, "DPO：一步，离线偏好数据上的监督学习", kind="back")
    s.box(44, 546, 220, 72, "偏好数据 D", ["(x, y_w, y_l)", "离线，不再采样"], kind="data", size=13)
    s.box(304, 546, 300, 72, "最小化 L_DPO", ["只要策略和冻结的参考模型", "β 默认 0.1，学习率 1e-6"], kind="back", size=13)
    s.box(644, 546, 272, 72, "梯度权重 σ(r̂(y_l) − r̂(y_w))", ["排错多少就推多少", "去掉它会退化成重复输出"],
          kind="cloud", size=13)
    s.arrow([(264, 580), (302, 580)], color=P)
    s.arrow([(604, 580), (642, 580)], color=G)

    s.text(24, 674, "论文报告的结果", size=13, fill=MUTED, weight=600)
    res = [("IMDb 情感", "所有 KL 水平上奖励最高", "严格优于 PPO，也优于 PPO-GT"),
           ("TL;DR 摘要", "胜率约 61% 对 PPO 57%", "人工评测 58% 胜过 PPO"),
           ("Anthropic HH", "唯一超过 chosen 的计算高效方法", "与 Best of 128 相当或更好")]
    for i, (t, a, b) in enumerate(res):
        s.box(24 + i * 308, 690, 296, 76, t, [a, b], kind="gen", size=13)
    return s.render()


@fig("search-r1-rollout", "papers")
def search_r1_rollout() -> str:
    s = SVG(960, 748, "Search-R1：一条多轮 rollout 怎么生成、哪些 token 计 loss",
            ["策略生成到 </search> 就停，系统检索 top-3 段落包进 <information> 接回序列；",
             "最多 4 个动作，奖励只看最终答案的 EM；检索 token 不计 loss，KL 也只算策略写的部分"])
    # 循环
    s.box(24, 130, 220, 70, "策略 π_θ 生成", ["逐 token 采样，直到", "</search>、</answer>、<eos>"], kind="front", size=13)
    s.box(300, 130, 196, 70, "<search> q", ["系统调用 E5 检索器", "2018 维基百科，top-3"], kind="back", size=13)
    s.box(552, 130, 176, 70, "<answer>", ["抽出答案", "返回轨迹"], kind="back", size=13)
    s.box(784, 130, 152, 70, "格式不对", ["追加“重新想”", "也消耗预算"], kind="sec", size=13)
    s.arrow([(244, 165), (298, 165)], color=CY)
    s.arrow([(90, 200), (90, 252), (860, 252), (860, 202)], color=CY)
    s.arrow([(640, 252), (640, 202)], color=CY)
    s.tag(520, 252, "按停止符分三种情况", fill=CY)
    s.arrow([(398, 200), (398, 222), (190, 222), (190, 202)], color=G)
    s.tag(294, 222, "<information> 接回，b + 1", fill=G)
    s.lines(24, 286, ["预算 B = 4：<answer> 要出现在第 b < B 个动作里，所以答题前最多搜 3 次；4 个动作都在搜索时没有答案，EM 奖励为 0"],
            size=12)

    # 轨迹 + mask
    s.text(24, 318, "拼出来的一条轨迹（每段的结束标签省略，宽度只示意）", size=13, fill=MUTED, weight=600)
    segs = [("<think>", 1), ("<search>q1", 1), ("<information> 3 段", 0),
            ("<think>", 1), ("<search>q2", 1), ("<information> 3 段", 0), ("<answer>", 1)]
    tws = [len(t) * 6.6 + 18 for t, _ in segs]
    k = 912 / sum(tws)
    segs = [(t, w * k, m) for (t, m), w in zip(segs, tws)]
    x = 24
    for t, w, m in segs:
        col = CY if m else DIM
        s.rect(x, 332, w - 4, 36, "rgba(34,211,238,0.18)" if m else "rgba(100,116,139,0.18)", stroke=col, rx=4)
        s.text(x + (w - 4) / 2, 355, t, size=12, fill="white" if m else MUTED, anchor="middle")
        s.text(x + (w - 4) / 2, 390, f"I = {m}", size=12, fill=col, anchor="middle", weight=600)
        x += w
    s.lines(24, 420, ["I = 1：策略写的 token，计 loss 和 KL · I = 0：检索段落和系统插入的标签，mask 在拼接时按段生成"],
            size=12)

    # 为什么 mask
    s.group(24, 448, 448, 136, "为什么要 mask", kind="sec")
    s.lines(44, 490, ["检索 token 服从环境的分布 q，不是 π_θ，", "得分函数恒等式不成立：E_q[∇log π_θ] ≠ 0",
                      "不 mask 时，梯度把策略往“自己写出检索文本”推", "轨迹级 KL 里环境因子在比值中约掉，",
                      "本来就只剩 I = 1 的位置"], size=12, fill="white")
    s.group(488, 448, 448, 136, "PPO 优势：GAE 取 λ = γ = 1", kind="cloud")
    s.lines(508, 490, ["A_t = EM − V_t：末端奖励原样传到每个 token", "检索位置的价值估计不影响策略 token 的优势",
                       "λ < 1 时这个性质不成立，", "检索位置怎么处理要和价值损失的 mask 一致"], size=12, fill="white")

    s.text(24, 616, "论文报告的消融方向（不写 EM 数字）", size=13, fill=MUTED, weight=600)
    res = [("检索 token mask", "3B、7B 上都更稳、更好"), ("PPO 对 GRPO", "GRPO 快，但久了奖励崩溃"),
           ("每次返回几段", "top-3 最好；top-5 噪声多")]
    for i, (t, b) in enumerate(res):
        s.box(24 + i * 308, 630, 296, 60, t, b, kind="gen", size=13)
    s.lines(24, 724, ["PPO、GRPO 的学习率都是 1e-6，KL 系数 β = 0.001，500 步；训练集是 NQ 加 HotpotQA，评测 7 个问答集"], size=12)
    return s.render()


@fig("swe-bench-flow", "papers")
def swe_bench_flow() -> str:
    s = SVG(960, 800, "SWE-bench：题怎么构造，补丁怎么判对错",
            ["每道题是一个真实 issue 加 base commit 时的整个仓库，模型交一个补丁；",
             "构造时先跑出 FAIL_TO_PASS 和 PASS_TO_PASS 两个测试列表，评测时只看这两个列表是否全过"])
    # 构造漏斗
    s.text(24, 134, "① 构造：12 个流行 Python 仓库，三阶段过滤（附录表 10）", size=13, fill=MUTED, weight=600)
    fun = [("I 爬 PR", 93_139, "全部 PR，每个带 base commit", DIM),
           ("II 按属性过滤", 11_407, "已合并、解决了 issue、改了测试文件", Y),
           ("III 按执行过滤", 2_294, "至少一个测试由失败变通过，装得上、跑得通", G)]
    for i, (t, n, sub, col) in enumerate(fun):
        y = 148 + i * 34
        s.text(24, y + 17, t, size=12, fill="white", weight=600)
        w = max(440 * n / 93_139, 14)
        s.rect(160, y + 2, w, 22, col)
        s.text(160 + w + 10, y + 18, f"{n:,}", size=12, fill="white", weight=600)
        s.text(680, y + 18, sub, size=12, fill=MUTED)

    # 构造时的四个列表
    s.text(24, 280, "② 构造时跑两次测试：只打测试补丁 T，再打上标准补丁 δ", size=13, fill=MUTED, weight=600)
    gx, gy, cw, ch = 200, 316, 150, 44
    s.text(gx + cw / 2, gy - 6, "s_post = pass", size=12, fill=MUTED, anchor="middle")
    s.text(gx + cw * 1.5, gy - 6, "s_post = fail", size=12, fill=MUTED, anchor="middle")
    s.text(gx - 10, gy + ch / 2 + 5, "s_pre = fail", size=12, fill=MUTED, anchor="end")
    s.text(gx - 10, gy + ch * 1.5 + 5, "s_pre = pass", size=12, fill=MUTED, anchor="end")
    cells = [(0, 0, "F2P", "检查 issue 修好没有", G), (1, 0, "F2F", "不用", DIM),
             (0, 1, "P2P", "检查没破坏原功能", CY), (1, 1, "P2F", "不用", DIM)]
    for cx, cy, t, sub, col in cells:
        x, y = gx + cx * cw, gy + cy * ch
        used = col != DIM
        s.rect(x + 2, y + 2, cw - 4, ch - 4, "rgba(52,211,153,0.15)" if col == G else
               ("rgba(34,211,238,0.15)" if col == CY else "rgba(100,116,139,0.12)"), stroke=col, rx=6)
        s.text(x + cw / 2, y + 20, t, size=13, fill=col if used else MUTED, anchor="middle", weight=600)
        s.text(x + cw / 2, y + 36, sub, size=11, fill=MUTED, anchor="middle")
    s.lines(530, 332, ["保留一道题要满足：", "· 每一步都成功", "· 修复前的日志里没有 ImportError、AttributeError",
                       "· |F2P| ≥ 1"], size=12, fill="white")

    # 评测流程
    s.text(24, 434, "③ 评测：每道题 7 步", size=13, fill=MUTED, weight=600)
    steps = [("checkout", "base commit"), ("激活环境", "按版本的 conda"), ("安装", ""), ("打测试补丁", "T"),
             ("打模型补丁", "δ̂"), ("打不上就修补", "再试一次"), ("跑测试", "解析日志")]
    w = 112
    for i, (t, sub) in enumerate(steps):
        x = 24 + i * (w + 21)
        k = "sec" if i == 4 else ("cloud" if i == 5 else "gen")
        s.box(x, 448, w, 56, t, sub or None, kind=k, size=13)
        if i:
            s.arrow([(x - 19, 476), (x - 2, 476)], color=MUTED)
    s.box(24, 520, 912, 52, "", ["resolved = 1[补丁打得上] × Π 1[F2P ∪ P2P 里每个测试都 pass]，缺失的测试算 fail；",
          "所以空补丁一定 0 分，标准补丁一定 1 分（前提是测试可复现），删掉测试也拿不到分"], kind="back")

    # 检索
    s.text(24, 600, "④ 代码库放不进上下文：BM25 按 issue 检索文件，相对 oracle 文件的召回（表 3，%）", size=13,
           fill=MUTED, weight=600)
    data = [("13k", (29.58, 26.09, 34.77)), ("27k", (44.41, 39.83, 51.27)), ("50k", (51.06, 45.90, 58.38))]
    cols = [(P, "Avg"), (Y, "All"), (CY, "Any")]
    for i, (lab, vals) in enumerate(data):
        y = 614 + i * 32
        s.text(24, y + 18, lab, size=12, fill="white", weight=600)
        for j, ((col, nm), v) in enumerate(zip(cols, vals)):
            s.rect(70, y + 2 + j * 9, v * 2.6, 7, col)
        s.text(70 + vals[2] * 2.6 + 8, y + 18, " / ".join(f"{v:.2f}" for v in vals), size=12, fill="white")
    s.lines(560, 628, ["紫 Avg：逐题命中比例的平均", "黄 All：oracle 文件全中的题", "青 Any：至少中一个的题",
                       "上限越大召回越高，效果反而下降："], size=12)
    s.lines(560, 708, ["多放进来的主要是不用改的代码"], size=12)
    s.lines(24, 744, ["中位数的题：issue 140 词，代码库约 1,900 个文件、400K 行，标准补丁只改一个文件里的一个函数、约 15 行，",
                      "只有 1 个 fail-to-pass 测试和 51 个 pass-to-pass 测试"], size=12)
    return s.render()


@fig("tau-bench-flow", "papers")
def tau_bench_flow() -> str:
    s = SVG(960, 800, "τ-bench：Agent 夹在模拟用户和数据库之间，终态比对判对错",
            ["Agent 一边和 LM 模拟的用户对话收集信息，一边调用 API 读写数据库，还要遵守政策；",
             "对话结束后，终态数据库和重放标注动作得到的目标库比哈希，再查回复里有没有必需信息"])
    # 三方
    s.box(24, 132, 236, 120, "模拟用户", ["gpt-4-0613，温度 1.0", "系统提示里有任务指令", "看不到 Agent 和 API 的交互",
          "说 ###STOP### 结束"], kind="front", size=13)
    s.box(362, 132, 236, 120, "Agent", ["系统提示是领域政策", "温度 0.0，最多 30 个动作", "每轮：回复用户或调一个工具"],
          kind="back", size=13)
    s.box(700, 132, 236, 120, "数据库 + API", ["JSON 库，对双方都隐藏", "Python 函数，确定性转移",
          "有的政策 API 查，有的不查"], kind="data", size=13)
    s.arrow([(262, 176), (360, 176)], color=CY, both=True)
    s.tag(311, 176, "对话", fill=CY)
    s.arrow([(600, 176), (698, 176)], color=P, both=True)
    s.tag(649, 176, "API 调用", fill=P)
    s.box(362, 276, 236, 48, "政策（Markdown）", "写库前必须得到用户明确确认", kind="cloud", size=13)
    s.arrow([(480, 276), (480, 254)], color=Y)

    # 判定
    s.group(24, 350, 912, 212, "判定：r = r_action × r_output ∈ {0, 1}", kind="back")
    s.box(44, 390, 260, 72, "Agent 跑完的库", "按键排序后取 SHA-256", kind="data", size=13)
    s.box(44, 474, 260, 72, "初始库 + 重放标注写动作", "得到唯一的目标库", kind="data", size=13)
    s.box(360, 432, 220, 72, "r_action", ["两个哈希相等才是 1", "一个字段不同就是 0"], kind="back", size=13)
    s.arrow([(304, 426), (330, 426), (330, 456), (358, 456)], color=P)
    s.arrow([(304, 510), (330, 510), (330, 480), (358, 480)], color=P)
    s.box(636, 390, 280, 72, "r_output", ["必需输出要出现在回复里", "子串匹配，先去掉逗号"], kind="back", size=13)
    s.box(636, 474, 280, 72, "必要不充分", ["没征求确认就退货，照样 r = 1", "读操作、被拒的写不影响终态"],
          kind="sec", size=13)

    # pass^k
    s.text(24, 600, "pass^k：k 次全成功的概率；每题跑 n 次、成功 c 次时无偏估计是 C(c, k) / C(n, k)", size=13,
           fill=MUTED, weight=600)
    ax, ay, aw, ah = 70, 620, 420, 120
    s.line(ax, ay, ax, ay + ah, color=DIM)
    s.line(ax, ay + ah, ax + aw, ay + ah, color=DIM)
    for kk in range(1, 9):
        x = ax + (kk - 1) * aw / 7
        s.text(x, ay + ah + 16, str(kk), size=11, fill=MUTED, anchor="middle")
    s.text(ax + aw / 2, ay + ah + 34, "k", size=12, fill=MUTED, anchor="middle")
    ps = [0.95, 0.9, 0.7, 0.4]
    w = [0.25] * 4
    def curve(fn):
        pts = []
        for kk in range(1, 9):
            v = sum(wi * fn(pi, kk) for wi, pi in zip(w, ps))
            pts.append(f"{ax + (kk - 1) * aw / 7:.1f},{ay + ah - v * ah:.1f}")
        return " ".join(pts)
    s.raw(f'<polyline points="{curve(lambda p, k: 1 - (1 - p) ** k)}" fill="none" stroke="{CY}" stroke-width="2" stroke-dasharray="5,4"/>')
    s.raw(f'<polyline points="{curve(lambda p, k: p ** k)}" fill="none" stroke="{R}" stroke-width="2"/>')
    s.text(ax + aw + 8, ay + 14, "pass@k", size=12, fill=CY)
    s.text(ax + aw + 8, ay + ah - 40, "pass^k", size=12, fill=R)
    s.text(ax - 8, ay + 4, "1", size=11, fill=MUTED, anchor="end")
    s.text(ax - 8, ay + ah, "0", size=11, fill=MUTED, anchor="end")
    s.lines(580, 632, ["k = 1 时两者都等于 c/n", "pass^k 随 k 单调降，pass@k 单调升",
                       "客服只有一次服务机会，看 pass^k", "代码有测试可挑，看 pass@k",
                       "报 pass^8 每题至少跑 8 次", "曲线只示意形状，不是论文数据"], size=12)
    return s.render()


@fig("awq-scaling", "papers")
def awq_scaling() -> str:
    s = SVG(960, 760, "AWQ：给显著通道乘 s、输入除以 s，用缩放代替混合精度",
            ["显著性看激活不看权重：保留激活最大的 1% 通道为 FP16 就能大幅改善困惑度，但混合精度对硬件不友好；",
             "乘 s 在数学上等价，量化后显著权重的相对误差约变成 1/s"])
    # ① 等价变换
    s.text(24, 134, "① 一层 y = W X，按输入通道缩放", size=13, fill=MUTED, weight=600)
    s.box(24, 148, 200, 72, "激活 X", ["每个输入通道的", "平均幅度 s_X"], kind="front", size=13)
    s.box(268, 148, 260, 72, "Q(W · diag(s))", ["显著通道的权重放大 s 倍", "再按组做 INT3 / INT4 量化"],
          kind="cloud", size=13)
    s.box(572, 148, 160, 72, "diag(s)⁻¹ · X", ["输入同比例缩小"], kind="front", size=13)
    s.box(776, 148, 160, 72, "y", ["和 W X 数学上等价"], kind="back", size=13)
    s.arrow([(224, 184), (266, 184)], color=CY)
    s.arrow([(528, 184), (570, 184)], color=Y)
    s.arrow([(732, 184), (774, 184)], color=G)
    s.box(24, 238, 912, 56, "", ["误差比 = (Δ′/Δ) · (1/s)：舍入误差均值约 0.25、与 s 无关，只放大一个元素通常不改组最大值，Δ′ ≈ Δ；",
          "但被放大的权重成了组最大值时 Δ′ 变大，同组的非显著权重误差跟着放大，所以 s 不能无限大"],
          kind="gen", sub_size=12)

    # ② 表 2
    s.text(24, 330, "② 表 2：OPT-6.7B，INT3-g128，只给 1% 显著通道乘 s", size=13, fill=MUTED, weight=600)
    rows = [(1, "0%", "1", 1.0, 23.54), (1.25, "2.8%", "1.005", 0.804, 12.87), (1.5, "4.4%", "1.013", 0.676, 12.48),
            (2, "8.2%", "1.038", 0.519, 11.92), (4, "21.2%", "1.213", 0.303, 12.36)]
    hx = [24, 120, 230, 340, 640]
    for x, h in zip(hx, ["s", "Δ′ ≠ Δ 的组", "平均 Δ′/Δ", "平均 Δ′/Δ · 1/s", "Wiki-2 困惑度"]):
        s.text(x, 356, h, size=12, fill=DIM)
    for i, (sv, frac, dr, err, ppl) in enumerate(rows):
        y = 368 + i * 30
        best = sv == 2
        s.text(24, y + 15, f"{sv:g}", size=12, fill="white", weight=600)
        s.text(120, y + 15, frac, size=12, fill="white")
        s.text(230, y + 15, dr, size=12, fill="white")
        s.rect(340, y + 3, err * 200, 16, Y)
        s.text(340 + err * 200 + 8, y + 16, f"{err:g}", size=12, fill="white")
        w = ppl * 8
        s.rect(640, y + 3, w, 16, G if best else (R if sv == 1 else DIM))
        s.text(640 + w + 8, y + 16, f"{ppl:.2f}" + ("  最好" if best else ("  RTN" if sv == 1 else "")), size=12,
               fill="white")
    s.lines(24, 534, ["显著通道的误差随 s 一直下降，困惑度却在 s = 2 处最好：Δ 变了的组越来越多，非显著通道被拖累"], size=12)

    # ③ 搜索与部署
    s.group(24, 562, 448, 142, "③ 自动搜索 s（式 4、式 5）", kind="cloud")
    s.lines(44, 604, ["s = s_X^α，只搜一个 α", "α = 0 就是 RTN，α 越大缩放越激进", "最小化量化后输出和原输出的差",
                      "不做回归、不反向传播，只统计激活幅度", "之后再做权重裁剪"], size=12, fill="white")
    s.group(488, 562, 448, 142, "部署：缩放不多一次乘法", kind="back")
    s.lines(508, 604, ["diag(s)⁻¹ 并进前一个算子：", "LayerNorm、RMSNorm 的权重，或前一个线性层的输出通道",
                       "q、k、v 共享一个 s，gate、up 共享一个 s", "TinyChat 把 4 位反量化融合进矩阵乘 kernel",
                       "4090 上比 Huggingface FP16 快 2.7 到 3.9 倍"], size=12, fill="white")
    s.lines(24, 734, ["按权重 L2 范数选 1% 通道保留 FP16，困惑度 22.37，和随机选差不多；按激活选是 11.39，RTN 是 23.54"], size=12)
    return s.render()


@fig("ppo-vs-grpo", "papers")
def ppo_vs_grpo() -> str:
    s = SVG(960, 640, "PPO 和 GRPO 的优势从哪来",
            ["PPO 用价值模型估每个 token 的基线；", "GRPO 对同一问题采 G 个回答，用组内均值和标准差当基线"])
    s.group(24, 116, 448, 500, "PPO：逐 token 奖励 + 价值模型 + GAE", kind="front")
    s.box(44, 150, 408, 66, "策略模型 π_θ", "对问题 q 采 1 个回答 o", kind="back")
    s.box(44, 246, 198, 84, "奖励模型 r_φ", ["最后一个 token 给分", "每个 token 减 β·KL"], kind="data")
    s.box(254, 246, 198, 84, "价值模型 V_ψ", ["和策略同等规模", "要单独训练"], kind="sec")
    s.box(44, 360, 408, 84, "GAE", ["A_t 由 {r_≥t} 和 V_ψ", "从后往前递推"], kind="front")
    s.box(44, 474, 408, 112, "clip 目标（式 1）",
          ["min(ρ_t·A_t,", "clip(ρ_t, 1−ε, 1+ε)·A_t)", "KL 在奖励里（式 2）"], kind="gen")
    for x in (143, 353):
        s.arrow([(x, 216), (x, 244)], color=G)
    s.arrow([(143, 330), (143, 358)], color=P)
    s.arrow([(353, 330), (353, 358)], color=R)
    s.arrow([(248, 444), (248, 472)], color=CY)

    s.group(488, 116, 448, 500, "GRPO：组内归一化，不要价值模型", kind="back")
    s.box(508, 150, 408, 66, "策略模型 π_θold", "对同一问题 q 采 G 个回答 o_1 … o_G", kind="back")
    for i, r in enumerate(("r_1", "r_2", "…", "r_G")):
        x = 508 + i * 104
        s.box(x, 246, 96, 48, r, None, kind="data")
        s.arrow([(x + 48, 216), (x + 48, 244)], color=G, width=1.2)
        s.arrow([(x + 48, 294), (x + 48, 318)], color=O, width=1.2)
    s.box(508, 320, 408, 84, "Â_i = (r_i − mean(r)) / std(r)", ["整条回答的每个 token", "用同一个 Â_i"], kind="bus")
    s.box(508, 434, 408, 70, "KL 直接加在 loss 里（式 3、式 4）", "β · D_KL[π_θ ‖ π_ref]，用无偏非负的 k3 估计",
          kind="gen", size=13)
    s.box(508, 520, 408, 84, "省掉的", ["价值模型的显存和训练；", "组内全对或全错时 Â 全为 0，这一组没有梯度"], kind="sec")
    s.arrow([(712, 404), (712, 432)], color=O)
    return s.render()


@fig("spec-decoding-round", "papers")
def spec_round() -> str:
    s = SVG(960, 500, "投机解码的一轮（算法 1）",
            ["草稿串行猜 γ 个，目标模型一次前向并行验证 γ + 1 个位置；", "输出分布和只用目标模型完全相同"])
    s.box(24, 116, 196, 76, "草稿模型 M_q", ["自回归猜 γ = 4 个", "x_i ~ q_i(x)"], kind="front")
    for i, t in enumerate(["x₁", "x₂", "x₃", "x₄"]):
        s.box(250 + i * 70, 128, 58, 52, t, None, kind="front")
    s.arrow([(220, 154), (248, 154)], color=CY)
    s.box(560, 116, 376, 76, "目标模型 M_p：一次前向", ["同时算出 p_1 … p_5", "（γ + 1 个位置）"], kind="back")
    s.arrow([(528, 154), (558, 154)], color=G)
    s.text(24, 232, "逐位置检验：r_i ~ U(0, 1)，r_i ≤ p_i(x_i) / q_i(x_i) 就接受", size=13, fill="white")
    for i, (t, st, kind) in enumerate([("x₁", "接受", "back"), ("x₂", "接受", "back"), ("x₃", "拒绝", "sec"),
                                       ("x₄", "丢弃", "gen")]):
        s.box(24 + i * 112, 252, 100, 66, t, st, kind=kind)
    s.box(484, 252, 220, 66, "从修正分布补 1 个", "norm(max(0, p_3 − q_3))", kind="cloud", size=13)
    s.arrow([(298, 318), (298, 334), (594, 334), (594, 320)], color=Y)
    s.box(726, 252, 210, 66, "全部接受时", "再从 p_5 免费采 1 个", kind="back", size=13)
    s.box(24, 356, 912, 56, "本轮输出：x₁ x₂ + 1 个修正 token = 3 个，只调用了 1 次目标模型", None, kind="data")
    s.lines(480, 446, ["期望产出 (1 − α^(γ+1)) / (1 − α)，α 是平均接受率；",
                       "拒绝后从 p 而不是修正分布重采，输出分布就会偏"], size=12, anchor="middle", gap=20)
    return s.render()


@fig("paged-block-table", "papers")
def paged_block_table() -> str:
    s = SVG(960, 520, "PagedAttention 的块表",
            "逻辑块连续、物理块不必连续；第 p 个 token 在 (块表[p // B], p % B)，B = 4")
    s.text(28, 120, "序列：Four score and seven years ago our（7 个 token）", size=13, fill="white")
    toks = ["Four", "score", "and", "seven", "years", "ago", "our", ""]
    s.group(24, 136, 316, 300, "逻辑块（按顺序填）", kind="front")
    for b in range(2):
        y = 176 + b * 124
        s.text(40, y + 14, f"逻辑块 {b}", size=12, fill=MUTED)
        for k in range(4):
            t = toks[b * 4 + k]
            s.box(40 + k * 72, y + 28, 66, 52, t or "空", None, kind="front" if t else "gen", size=13)
    s.box(372, 210, 216, 156, "块表", ["逻辑 0 → 物理 7（4/4）", "逻辑 1 → 物理 1（3/4）", "",
                                     "#filled 记每块", "已用槽位"], kind="cloud")
    s.arrow([(340, 288), (370, 288)], color=Y)
    s.group(620, 136, 316, 300, "GPU 显存里的物理块（不连续）", kind="data")
    order = [7, 0, 1, 2, 3, 4]          # 左列从上到下是 7、0、1：块表指向的两块不相邻，箭头直着画
    for n, i in enumerate(order):
        c, r = divmod(n, 3)
        x, y = 636 + c * 148, 172 + r * 86
        sub = {7: "Four … seven", 1: "years ago our"}.get(i, "其他序列 / 空闲")
        s.box(x, y, 136, 70, f"物理块 {i}", sub, kind="data" if i in (7, 1) else "gen", size=13)
    s.arrow([(588, 250), (612, 250), (612, 207), (634, 207)], color=P)
    s.arrow([(588, 330), (612, 330), (612, 379), (634, 379)], color=P)
    s.lines(480, 470, ["尾块最多空 B − 1 个槽位，期望 (B − 1) / 2；",
                       "共享前缀时多个块表指向同一物理块，写时复制"], size=12, anchor="middle", gap=20)
    return s.render()


# ---------------------------------------------------------------- 面试方法

@fig("answer-framework", "method")
def answer_framework() -> str:
    s = SVG(960, 430, "技术题的四段结构",
            "结论先行，总长 1.5 到 2 分钟；讲完停下，让面试官选方向追问")
    parts = [("1 结论", ["一句话回答", "问题本身"], "10 秒", "你知不知道答案", "front"),
             ("2 机制", ["为什么是这样，", "靠什么起作用"], "30–60 秒", "你懂不懂原理", "back"),
             ("3 代价与权衡", ["丢了什么，什么时候", "不该这样做"], "20–40 秒", "你有没有判断力", "cloud"),
             ("4 实际经验", ["在哪里用过、", "遇到过什么问题"], "20–30 秒", "你是不是真做过", "data")]
    for i, (t, a, sec, judge, kind) in enumerate(parts):
        x = 24 + i * 234
        s.box(x, 112, 210, 124, t, a + [sec], kind=kind, size=15)
        s.text(x + 105, 264, "面试官判断：", size=12, fill=C[kind][1], anchor="middle")
        s.text(x + 105, 284, judge, size=12, fill=C[kind][1], anchor="middle")
        if i:
            s.arrow([(x - 22, 174), (x - 2, 174)])
    s.box(24, 314, 444, 92, "第一句的三条检查", ["能单独成立 · 回答的就是题目问的", "不带“这个问题要从……说起”这类铺垫"],
          kind="gen")
    s.box(492, 314, 444, 92, "没有实战经验时", ["第四段换成“我会怎么验证”", "编一个经历比不说更危险，追问两层就会露馅"],
          kind="sec")
    return s.render()


@fig("project-map", "practice")
def project_map():
    s = SVG(960, 464, "Agent 项目里的三种分工", "左栏提出任务或组织交付，右栏提供相应能力。每行是独立的设计关系，不表示所列产品都能直接互接。")
    rows = [
        ("编程工作台", "Orca  ·  T3 Code", "工作区、任务与代码审查", "委派编程任务", "编程 Agent", "Codex  ·  Claude Code  ·  OpenCode", "读写文件、调用工具与执行命令", "back"),
        ("个人助手", "OpenClaw  ·  Hermes Agent", "消息路由、会话与上下文选择", "读写长期记忆", "记忆服务", "Hindsight  ·  Mem0", "组织、检索与更新跨会话信息", "data"),
        ("团队应用", "DeepSeek Super Agent 原型", "受理请求、分派工单与交付结果", "组织执行过程", "Agent Harness", "pi  ·  DeepSeek Harness  ·  Deep Agents", "管理模型调用、工具执行与会话事件", "cloud"),
    ]
    for i, (left, a, intent, label, right, b, impl, kind) in enumerate(rows):
        y = 98 + 120 * i
        s.box(24, y, 358, 102, left, [a, intent], kind="front", size=16, sub_size=14)
        s.arrow([(382, y+51), (578, y+51)], color=CY)
        s.text(480, y+34, label, size=13, fill=MUTED, anchor="middle")
        s.box(578, y, 358, 102, right, [b, impl], kind=kind, size=16, sub_size=14)
    return s.render()


# 各组项目图与通用配图共用注册表、排版检查和输出规则。
for module in sorted(Path(__file__).parent.glob("*_projects.py")):
    import_module(module.stem).register(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = 0
    import svgkit
    for name in a.names or FIGS:
        if name not in FIGS:
            print(f"没有这张图：{name}；可选 {', '.join(FIGS)}", file=sys.stderr)
            return 2
        path, fn = FIGS[name]
        svgkit.DRAWN.clear()
        svg = fn()
        probs = [p for d in svgkit.DRAWN for p in d.problems]
        for p in probs:
            print(f"✗ {name}：{p}")
        bad += bool(probs)
        if a.check:
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                print(f"✗ {path.relative_to(ROOT)} 和生成结果不一致，运行 python3 tools/diagrams/build.py {name}")
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
            print(path.relative_to(ROOT))
    if a.check and not a.names:
        managed = {path for path, _ in FIGS.values()}
        for path in sorted(set((KB / "practice").rglob("*.svg")) - managed):
            print(f"✗ {path.relative_to(ROOT)} 缺少配图生成函数")
            bad += 1
    if a.check:
        print(f"检查 {len(a.names or FIGS)} 张图；{bad} 个问题。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
