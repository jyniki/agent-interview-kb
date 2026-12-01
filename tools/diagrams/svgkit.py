"""知识库配图用的极小 SVG 工具：深色圆角卡片、语义配色、圆角组件框、折线箭头。只用标准库。

配色沿用 architecture-diagram skill：
  back 绿：计算 / 服务      data 紫：存储 / 状态      front 青：入口 / 用户侧
  cloud 黄：硬件 / 外部资源  bus 橙：通信 / 消息       sec 红：失败 / 约束 / 安全
  gen 灰：通用

字号下限（GitHub 把 960 宽的图缩到约 830–880 px 显示）：
  图标题 18、副标题 13、组件标题 14、分组标签 13、正文与小字 12，任何文字不小于 MIN_FONT = 11。
SVG 对象在画图时顺带做版面检查（字号、文字是否超出组件框或画布），问题记在 self.problems，
build.py 会把它们当错误报出来。用法见 tools/diagrams/README.md。
"""
from __future__ import annotations

from html import escape

FONT = ("'JetBrains Mono','SF Mono',Menlo,Consolas,'PingFang SC','Hiragino Sans GB',"
        "'Microsoft YaHei','Noto Sans CJK SC',monospace")
C = {
    "front": ("rgba(8,51,68,0.4)", "#22d3ee"),
    "back": ("rgba(6,78,59,0.4)", "#34d399"),
    "data": ("rgba(76,29,149,0.4)", "#a78bfa"),
    "cloud": ("rgba(120,53,15,0.3)", "#fbbf24"),
    "sec": ("rgba(136,19,55,0.4)", "#fb7185"),
    "bus": ("rgba(251,146,60,0.3)", "#fb923c"),
    "gen": ("rgba(30,41,59,0.5)", "#94a3b8"),
}
MUTED, DIM, BG, PANEL, BORDER = "#94a3b8", "#64748b", "#020617", "#0f172a", "#334155"
MIN_FONT = 11
TITLE, SUBTITLE, BOX_TITLE, LABEL, SMALL = 18, 13, 14, 13, 12
DRAWN: list["SVG"] = []           # 本进程里画过的图，build.py 从这里取版面问题


def tw(s: str, size: float) -> float:
    """估算文字渲染宽度（像素）：中日韩字符 1 个字号，等宽 ASCII 0.6 个字号。"""
    return sum(1.0 if ord(ch) > 0x2E7F else 0.6 for ch in s) * size


class SVG:
    def __init__(self, w: int, h: int, title: str = "", subtitle: str | list[str] = ""):
        self.w, self.h = w, h
        self.title = title
        self.back: list[str] = []     # 先画：连线、分组框
        self.front: list[str] = []    # 后画：组件、文字
        self.markers: dict[str, str] = {}
        self.problems: list[str] = []
        DRAWN.append(self)
        self.top = 84                 # 正文区域从这里开始
        if title:
            self.text(28, 42, title, size=TITLE, weight=700)
        subs = [subtitle] if isinstance(subtitle, str) else list(subtitle)
        for i, line in enumerate(l for l in subs if l):
            self.text(28, 66 + i * 20, line, size=SUBTITLE, fill=MUTED)
            self.top = 96 + i * 20

    # ---- 检查 ----
    def _check_text(self, x, y, s, size, anchor):
        if size < MIN_FONT:
            self.problems.append(f"字号 {size} 小于 {MIN_FONT}：{s}")
        w = tw(s, size)
        x0 = x - w / 2 if anchor == "middle" else (x - w if anchor == "end" else x)
        if x0 < 10 or x0 + w > self.w - 10 or y - size < 6 or y > self.h - 6:
            self.problems.append(f"文字超出画布：{s}")

    def _add(self, s: str, layer: str):
        (self.back if layer == "back" else self.front).append(s)

    def _marker(self, color: str) -> str:
        return self.markers.setdefault(color, f"ah{len(self.markers)}")

    # ---- 基本元素 ----
    def text(self, x, y, s, size=SMALL, fill="white", weight=400, anchor="start", layer="front"):
        self._check_text(x, y, s, size, anchor)
        x, y = round(x, 1), round(y, 1)
        self._add(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
                  f'text-anchor="{anchor}">{escape(s)}</text>', layer)

    def lines(self, x, y, rows, size=SMALL, fill=MUTED, anchor="start", gap=None, weight=400):
        """多行文字，行距默认字号 + 8。rows 里的元素可以是字符串或 (字符串, 颜色)。"""
        gap = gap or size + 8
        for i, r in enumerate(rows):
            s, c = (r, fill) if isinstance(r, str) else r
            self.text(x, y + i * gap, s, size=size, fill=c, anchor=anchor, weight=weight)

    def tag(self, x, y, s, size=SMALL, fill=MUTED, anchor="middle", pad=5):
        """带不透明底色的标签，压在连线上也看得清。y 是基线。"""
        w = tw(s, size) + pad * 2
        x0 = x - w / 2 if anchor == "middle" else (x - w + pad if anchor == "end" else x - pad)
        self._add(f'<rect x="{x0:.1f}" y="{y - size - 2:.1f}" width="{w:.1f}" height="{size + 8}" rx="4" '
                  f'fill="{BG}"/>', "front")
        self.text(x, y, s, size=size, fill=fill, anchor=anchor)

    def box(self, x, y, w, h, title, sub=None, kind="gen", size=BOX_TITLE, sub_size=SMALL, rx=8, sub_fill=MUTED):
        """组件框：标题加若干行小字，整体垂直居中。sub 可以是字符串或字符串列表。"""
        fill, stroke = C[kind]
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{PANEL}"/>', "front")
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                  f'stroke-width="1.5"/>', "front")
        rows = [sub] if isinstance(sub, str) else list(sub or [])
        lh = sub_size + 7
        block = (size if title else -lh + sub_size) + len(rows) * lh
        if block + 14 > h:
            self.problems.append(f"组件框高度 {h} 放不下 {len(rows) + 1} 行：{title}")
        for s, sz in [(title, size)] + [(r, sub_size) for r in rows]:
            if s and tw(s, sz) + 12 > w:
                self.problems.append(f"文字超出组件框（宽 {w}，约需 {tw(s, sz) + 12:.0f}）：{s}")
        top = y + (h - block) / 2
        ty = top + size * 0.82
        if title:
            self.text(x + w / 2, ty, title, size=size, weight=600, anchor="middle")
        else:
            ty = top + sub_size * 0.82 - lh
        for i, r in enumerate(rows):
            if r:
                self.text(x + w / 2, ty + (i + 1) * lh + 1, r, size=sub_size, fill=sub_fill, anchor="middle")

    def group(self, x, y, w, h, label, kind="cloud", dash="8,4", rx=12):
        """虚线分组框，标签在左上角。"""
        fill, stroke = C[kind]
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill.rsplit(",", 1)[0]},0.06)" '
                  f'stroke="{stroke}" stroke-width="1" stroke-dasharray="{dash}"/>', "back")
        if tw(label, LABEL) + 28 > w:
            self.problems.append(f"分组标签超出分组框：{label}")
        self.text(x + 14, y + 22, label, size=LABEL, weight=600, fill=stroke, layer="back")

    def pill(self, x, y, w, h, s, kind="bus", size=SMALL):
        """胶囊形横条，用来画总线或一句贯穿多列的说明。"""
        fill, stroke = C[kind]
        if tw(s, size) + h > w:
            self.problems.append(f"文字超出胶囊条：{s}")
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{PANEL}"/>', "front")
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{fill}" stroke="{stroke}" '
                  f'stroke-width="1"/>', "front")
        self.text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, fill=stroke, anchor="middle", weight=600)

    def arrow(self, pts, color=DIM, dashed=False, width=1.5, both=False):
        """折线箭头：pts = [(x, y), ...]，终点带箭头；both=True 两端都带。"""
        mk = self._marker(color)
        d = "M " + " L ".join(f"{round(x, 1)} {round(y, 1)}" for x, y in pts)
        self.path(d, color, dashed, width, mk, both)

    def path(self, d, color=DIM, dashed=False, width=1.5, mk=None, both=False):
        """任意路径（可以带曲线命令），终点带箭头。"""
        mk = mk or self._marker(color)
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        start = f' marker-start="url(#{mk}s)"' if both else ""
        self._add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}{start} '
                  f'marker-end="url(#{mk})"/>', "back")

    def line(self, x1, y1, x2, y2, color=DIM, width=1, dashed=False, layer="back"):
        dash = ' stroke-dasharray="4,4"' if dashed else ""
        self._add(f'<line x1="{round(x1, 1)}" y1="{round(y1, 1)}" x2="{round(x2, 1)}" y2="{round(y2, 1)}" '
                  f'stroke="{color}" stroke-width="{width}"{dash}/>', layer)

    def rect(self, x, y, w, h, fill, stroke="none", rx=3, layer="front"):
        self._add(f'<rect x="{round(x, 1)}" y="{round(y, 1)}" width="{round(w, 1)}" height="{round(h, 1)}" '
                  f'rx="{rx}" fill="{fill}" stroke="{stroke}"/>', layer)

    def circle(self, cx, cy, r, fill, layer="front"):
        self._add(f'<circle cx="{round(cx, 1)}" cy="{round(cy, 1)}" r="{r}" fill="{fill}"/>', layer)

    def raw(self, s: str, layer: str = "front"):
        self._add(s, layer)

    def render(self) -> str:
        defs = ['<pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">'
                '<path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" stroke-width="0.5"/></pattern>']
        for color, mid in self.markers.items():
            defs.append(f'<marker id="{mid}" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">'
                        f'<polygon points="0 0, 10 3.5, 0 7" fill="{color}"/></marker>')
            defs.append(f'<marker id="{mid}s" markerWidth="10" markerHeight="7" refX="1" refY="3.5" orient="auto">'
                        f'<polygon points="10 0, 0 3.5, 10 7" fill="{color}"/></marker>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">')
        # 卡片：圆角 + 细边框，GitHub 浅色模式下是一张有边界的深色卡片，而不是一块直角黑底。
        card = f'x="1" y="1" width="{self.w - 2}" height="{self.h - 2}" rx="16"'
        body = [head, f"<title>{escape(self.title)}</title>", "<defs>" + "".join(defs) + "</defs>",
                f'<rect {card} fill="{BG}"/>',
                f'<rect {card} fill="url(#grid)" stroke="{BORDER}" stroke-width="1.5"/>']
        return "\n".join(body + self.back + self.front + ["</svg>"]) + "\n"
