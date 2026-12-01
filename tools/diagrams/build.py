#!/usr/bin/env python3
"""生成第二批知识库配图（第一批 17 张直接以 SVG 提交，没有生成脚本）。

用法：
  python3 tools/diagrams/build.py            写出全部 SVG 到各章 assets/
  python3 tools/diagrams/build.py --check    只比对：生成结果和仓库里的文件不一致时退出码为 1
  python3 tools/diagrams/build.py ppo-vs-grpo  只生成指定的图

改图：改这里对应的函数，运行本脚本，再用 tools/diagrams/render.sh 渲染成 PNG 检查版面。
图里的每个数字都要在对应章节的正文里出现过。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svgkit import SVG, MUTED, C  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "kb"
FIGS: dict[str, tuple[Path, callable]] = {}


def fig(name: str, where: str):
    def deco(fn):
        FIGS[name] = (KB / where / "assets" / f"{name}.svg", fn)
        return fn
    return deco


@fig("ppo-vs-grpo", "papers")
def ppo_vs_grpo() -> str:
    s = SVG(960, 440, "PPO 和 GRPO 的优势从哪来", "PPO 用价值模型估每个 token 的基线；GRPO 对同一问题采 G 个回答，用组内均值和标准差当基线")
    s.group(20, 78, 450, 342, "PPO：逐 token 奖励 + 价值模型 + GAE", kind="front")
    s.box(40, 108, 410, 46, "策略模型 π_θ", "对问题 q 采 1 个回答 o", kind="back", size=11, sub_size=8)
    s.box(40, 178, 196, 60, "奖励模型 r_φ", ["最后一个 token 给分", "每个 token 减 β·KL"], kind="data", size=10, sub_size=8)
    s.box(254, 178, 196, 60, "价值模型 V_ψ", ["和策略同等规模", "要单独训练"], kind="sec", size=10, sub_size=8)
    s.box(40, 262, 410, 52, "GAE", "A_t 由 {r_≥t} 和 V_ψ 从后往前递推", kind="front", size=11, sub_size=8)
    s.box(40, 338, 410, 60, "clip 目标（式 1）", ["min(ρ_t·A_t, clip(ρ_t, 1−ε, 1+ε)·A_t)", "KL 在奖励里（式 2）"], kind="gen", size=11, sub_size=8)
    s.arrow([(138, 154), (138, 176)], color="#34d399")
    s.arrow([(352, 154), (352, 176)], color="#34d399")
    s.arrow([(138, 238), (138, 260)], color="#a78bfa")
    s.arrow([(352, 238), (352, 260)], color="#fb7185")
    s.arrow([(245, 314), (245, 336)], color="#22d3ee")

    s.group(490, 78, 450, 342, "GRPO：组内归一化，不要价值模型", kind="back")
    s.box(510, 108, 410, 46, "策略模型 π_θold", "对同一问题 q 采 G 个回答 o_1 … o_G", kind="back", size=11, sub_size=8)
    for i, (r, a) in enumerate((("r_1", "Â_1"), ("r_2", "Â_2"), ("…", "…"), ("r_G", "Â_G"))):
        x = 510 + i * 104
        s.box(x, 178, 96, 40, r, None, kind="data", size=11)
        s.arrow([(x + 48, 154), (x + 48, 176)], color="#34d399", width=1.2)
    s.pill(510, 236, 410, 24, "Â_i = (r_i − mean(r)) / std(r)：整条回答的每个 token 用同一个 Â_i", kind="bus", size=8)
    for i in range(4):
        s.arrow([(558 + i * 104, 218), (558 + i * 104, 234)], color="#fb923c", width=1.2)
    s.box(510, 280, 410, 52, "KL 直接加在 loss 里（式 3、式 4）", "β · D_KL[π_θ ‖ π_ref]，用无偏非负的 k3 估计", kind="gen", size=10, sub_size=8)
    s.box(510, 350, 410, 48, "省掉的", "价值模型的显存和训练；组内全对或全错时 Â 全为 0，这一组没有梯度", kind="sec", size=10, sub_size=8)
    s.arrow([(715, 260), (715, 278)], color="#fb923c")
    return s.render()


@fig("spec-decoding-round", "papers")
def spec_round() -> str:
    s = SVG(960, 400, "投机解码的一轮（算法 1）", "草稿串行猜 γ 个，目标模型一次前向并行验证 γ + 1 个位置；输出分布和只用目标模型完全相同")
    s.box(30, 96, 180, 60, "草稿模型 M_q", ["自回归猜 γ = 4 个", "x_i ~ q_i(x)"], kind="front", size=11, sub_size=8)
    labels = ["x₁", "x₂", "x₃", "x₄"]
    for i, t in enumerate(labels):
        s.box(250 + i * 74, 104, 62, 44, t, None, kind="front", size=12)
    s.arrow([(210, 126), (248, 126)], color="#22d3ee")
    s.box(580, 96, 350, 60, "目标模型 M_p：一次前向", ["同时算出 p_1 … p_5（γ + 1 个位置）"], kind="back", size=11, sub_size=8)
    s.arrow([(546, 126), (578, 126)], color="#34d399")
    s.text(30, 196, "逐位置检验：r_i ~ U(0, 1)，r_i ≤ p_i(x_i) / q_i(x_i) 就接受", size=10, fill="white")
    status = [("x₁", "接受", "back"), ("x₂", "接受", "back"), ("x₃", "拒绝", "sec"), ("x₄", "丢弃", "gen")]
    for i, (t, st, kind) in enumerate(status):
        s.box(30 + i * 120, 214, 106, 52, t, st, kind=kind, size=12, sub_size=9)
    s.box(520, 214, 190, 52, "从修正分布补 1 个", "norm(max(0, p_3 − q_3))", kind="cloud", size=10, sub_size=8)
    s.arrow([(256, 266), (256, 280), (575, 280), (575, 268)], color="#fbbf24")
    s.box(740, 214, 190, 52, "全部接受时", "再从 p_5 免费采 1 个", kind="back", size=10, sub_size=8)
    s.box(30, 300, 900, 44, "本轮输出：x₁ x₂ + 1 个修正 token = 3 个，只调用了 1 次目标模型", None, kind="data", size=11)
    s.text(480, 370, "期望产出 (1 − α^(γ+1)) / (1 − α)，α 是平均接受率；拒绝后从 p 而不是修正分布重采，输出分布就会偏", size=9,
           fill=MUTED, anchor="middle")
    return s.render()


@fig("paged-block-table", "papers")
def paged_block_table() -> str:
    s = SVG(960, 400, "PagedAttention 的块表", "逻辑块连续、物理块不必连续；第 p 个 token 在 (块表[p // B], p % B)，B = 4")
    s.text(40, 98, "序列：Four score and seven years ago our （7 个 token）", size=10, fill="white")
    toks = ["Four", "score", "and", "seven", "years", "ago", "our", ""]
    s.group(30, 112, 300, 236, "逻辑块（按顺序填）", kind="front")
    for b in range(2):
        y = 142 + b * 100
        s.text(46, y + 18, f"逻辑块 {b}", size=9, fill=MUTED)
        for k in range(4):
            t = toks[b * 4 + k]
            kind = "front" if t else "gen"
            s.box(46 + k * 68, y + 26, 60, 40, t or "空", None, kind=kind, size=9)
    s.box(380, 170, 200, 120, "块表", ["逻辑 0 → 物理 7（4/4）", "逻辑 1 → 物理 1（3/4）", "", "#filled 记每块已用槽位"],
          kind="cloud", size=12, sub_size=9)
    s.arrow([(330, 230), (378, 230)], color="#fbbf24")
    s.group(630, 112, 300, 236, "GPU 显存里的物理块（不连续）", kind="data")
    order = [7, 0, 1, 2, 3, 4]          # 左列从上到下是 7、0、1：块表指向的两块不相邻，箭头直着画
    for n, i in enumerate(order):
        c, r = divmod(n, 3)
        x, y = 650 + c * 140, 142 + r * 66
        if i == 7:
            s.box(x, y, 124, 48, "物理块 7", "Four … seven", kind="data", size=10, sub_size=8)
        elif i == 1:
            s.box(x, y, 124, 48, "物理块 1", "years ago our", kind="data", size=10, sub_size=8)
        else:
            s.box(x, y, 124, 48, f"物理块 {i}", "其他序列 / 空闲", kind="gen", size=10, sub_size=8)
    s.arrow([(580, 205), (612, 205), (612, 166), (648, 166)], color="#a78bfa")
    s.arrow([(580, 255), (612, 255), (612, 298), (648, 298)], color="#a78bfa")
    s.text(480, 378, "尾块最多空 B − 1 个槽位，期望 (B − 1) / 2；共享前缀时多个块表指向同一物理块，写时复制", size=9,
           fill=MUTED, anchor="middle")
    return s.render()


@fig("answer-framework", "method")
def answer_framework() -> str:
    s = SVG(960, 340, "技术题的四段结构", "结论先行，总长 1.5 到 2 分钟；讲完停下，让面试官选方向追问")
    parts = [("1 结论", "一句话回答问题本身", "10 秒", "你知不知道答案", "front"),
             ("2 机制", "为什么是这样，靠什么起作用", "30–60 秒", "你懂不懂原理", "back"),
             ("3 代价与权衡", "丢了什么，什么时候不该这样做", "20–40 秒", "你有没有判断力", "cloud"),
             ("4 实际经验", "在哪里用过、遇到过什么问题", "20–30 秒", "你是不是真做过", "data")]
    for i, (t, a, sec, judge, kind) in enumerate(parts):
        x = 30 + i * 230
        s.box(x, 96, 210, 96, t, [a, sec], kind=kind, size=13, sub_size=9)
        s.text(x + 105, 214, f"面试官判断：{judge}", size=9, fill=C[kind][1], anchor="middle")
        if i:
            s.arrow([(x - 18, 144), (x - 2, 144)], color="#64748b")
    s.box(30, 240, 440, 72, "第一句的三条检查", ["能单独成立 · 回答的就是题目问的", "不带“这个问题要从……说起”这类铺垫"], kind="gen", size=11, sub_size=9)
    s.box(490, 240, 440, 72, "没有实战经验时", ["第四段换成“我会怎么验证”", "编一个经历比不说更危险，追问两层就会露馅"], kind="sec", size=11, sub_size=9)
    return s.render()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = 0
    for name in a.names or FIGS:
        if name not in FIGS:
            print(f"没有这张图：{name}；可选 {', '.join(FIGS)}", file=sys.stderr)
            return 2
        path, fn = FIGS[name]
        svg = fn()
        if a.check:
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                print(f"✗ {path.relative_to(ROOT)} 和生成结果不一致，运行 python3 tools/diagrams/build.py {name}")
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
            print(path.relative_to(ROOT))
    if a.check:
        print(f"检查 {len(a.names or FIGS)} 张图；{bad} 张不一致。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
