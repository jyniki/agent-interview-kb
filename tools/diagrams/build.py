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
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svgkit import SVG, MUTED, DIM, BG, PANEL, C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "kb"
sys.path.insert(0, str(ROOT / "skills" / "interview-coach" / "scripts"))


def repo_counts() -> dict:
    """总览图里的数字从仓库现状算出，内容增减后重新生成即可，不会和 README 对不上。"""
    from kb import KB as Loader  # noqa: E402
    kb = Loader(ROOT)
    n = {g: sum(1 for c in kb.chapters if c.startswith(g + "/")) for g in
         ("core", "training", "harness", "evaluation", "inference", "design")}
    qs = list(kb.all_questions())
    n["questions"] = len(qs)
    n["coding"] = sum(1 for q in qs if q.id.startswith("code-"))
    n["papers"] = len([p for p in (KB / "papers").glob("*.md") if p.name != "README.md"])
    n["method"] = len([p for p in (KB / "method").glob("*.md") if p.name != "README.md"])
    return n
FIGS: dict[str, tuple[Path, callable]] = {}
G, P, CY, Y, R, O = (C[k][1] for k in ("back", "data", "front", "cloud", "sec", "bus"))


def fig(name: str, where: str):
    """注册一张图。where 是 kb/ 下的章节目录；写 "/" 表示仓库根目录的 assets/。"""
    def deco(fn):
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

@fig("overview", "/")
def overview() -> str:
    n = repo_counts()
    s = SVG(960, 740, "agent-interview-kb 由什么组成",
            "知识库按“先通用、再垂类”组织；学习教练读知识库出题排期，个人数据留在仓库外")
    s.group(24, 106, 912, 436, "kb/  知识库（仓库内，CC BY-SA 4.0）", kind="cloud")
    s.box(44, 140, 872, 66, f"通用层 core/  {n['core']} 章",
          "所有方向都要学：LLM 基础、Agent 架构、工具、规划、记忆、RAG、评测、安全、后训练、RL、GPU、数据……", kind="back")
    xs = [44 + i * 222 for i in range(4)]
    for x, (t, sub) in zip(xs, (("training", f"后训练与 Agentic RL · {n['training']} 章"), ("harness", f"Runtime 与 Harness · {n['harness']} 章"),
                                ("evaluation", f"Agent 评测 · {n['evaluation']} 章"), ("inference", f"推理与部署 · {n['inference']} 章"))):
        s.box(x, 254, 206, 66, t, sub, kind="back")
    fan(s, 480, 206, [x + 103 for x in xs], 252, mid=226, color=G)
    s.tag(480, 231, "先打通用层，再按岗位选一两个垂类")
    for x, (t, sub) in zip(xs, (("design/", f"{n['design']} 道系统设计整题"), ("coding/", f"{n['coding']} 道手撕题 + 参考实现"),
                                ("papers/", f"{n['papers']} 篇论文精读"), ("method/", f"{n['method']} 篇面试方法"))):
        s.box(x, 340, 206, 62, t, sub, kind="gen")
    s.box(44, 422, 872, 100, "每章 = README.md 知识正文 + questions.md 固定格式题目",
          ["正文：推导 → 可运行代码（assert 验证）→ 数值例子 → 常见坑 → 取舍",
           f"题目：一句话答案 / 要点 / 追问链 / 易错点；共 {n['questions']} 道，题号发布后不改"], kind="data")
    s.group(24, 566, 572, 150, "skills/interview-coach  学习教练", kind="front")
    s.box(44, 596, 260, 104, "SKILL.md + references/",
          ["宿主 agent 读的流程说明：", "排计划、每日任务、闭卷练习、", "模拟、复盘"], kind="front")
    s.box(326, 596, 250, 104, "scripts/coach.py",
          ["只用标准库，确定性计算：", "选题、排期、记录、统计、周报", "日期和得分不交给模型推算"], kind="front")
    s.arrow([(304, 648), (324, 648)], color=CY)
    s.box(676, 590, 260, 126, "~/.agent-interview-kb/",
          ["个人数据，不进仓库：", "profile.json  画像", "plan.json  新学计划", "events.jsonl  作答事件日志"], kind="sec")
    s.arrow([(576, 653), (674, 653)], color=R, both=True)
    s.tag(626, 640, "读写事件日志", fill=R)
    s.arrow([(451, 542), (451, 594)], color=P)
    s.tag(451, 558, "读题目", fill=P)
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


# ---------------------------------------------------------------- 通用层

@fig("memgpt-tiers", "core/06-memory")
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


@fig("retrieval-paths", "core/14-embedding-retrieval")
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


@fig("gpu-roofline", "core/15-gpu-performance")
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


@fig("data-pipeline", "core/16-data-engineering")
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

@fig("context-assembly", "tracks/harness/02-context-compaction")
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


@fig("trace-tree", "tracks/harness/06-tracing-replay")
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


@fig("multi-agent-tree", "tracks/harness/08-multi-agent-runtime")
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

@fig("prefix-cache", "tracks/inference/05-agent-serving")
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
    s.lines(44, 362, ["只缓存写满的块：命中长度是 B 的整数倍，最多丢 B − 1 个 token",
                      "第 i 个 token 改了：所在的整块和之后全部失效"], size=12)
    s.lines(500, 362, ["释放的块进 LRU 空闲队列，保留哈希，还能被命中", ("cache_salt 注入第一块：只有同一租户能共享", R)],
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
    s.lines(548, 500, ["页大小默认 1 token：", "匹配可以停在任意位置，", "边会被拆成两段", "",
                       "LRU 只淘汰叶子：", "公共祖先要等子节点都没了", "才会被淘汰", "",
                       "调度：最长共享前缀优先，", "命中高但可能饿死冷门前缀"], size=12, gap=21)
    return s.render()


@fig("moe-ep", "tracks/inference/07-moe-inference")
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


@fig("kv-ranges", "tracks/inference/08-long-context-serving")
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

@fig("training-parallel", "tracks/training/07-training-systems")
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


@fig("moe-routing", "tracks/training/08-moe-training")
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


@fig("context-parallel", "tracks/training/09-long-context-training")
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
    if a.check:
        print(f"检查 {len(a.names or FIGS)} 张图；{bad} 个问题。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
