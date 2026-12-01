"""知识库配图用的极小 SVG 工具：深色背景、语义配色、圆角组件框、折线箭头。只用标准库。

配色沿用 architecture-diagram skill：
  back 绿：计算 / 服务      data 紫：存储 / 状态      front 青：入口 / 用户侧
  cloud 黄：硬件 / 外部资源  bus 橙：通信 / 消息       sec 红：失败 / 约束 / 安全
  gen 灰：通用

用法见 tools/diagrams/README.md。每张图一个 Python 函数，输出一个 SVG 字符串。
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
MUTED, DIM, BG, PANEL = "#94a3b8", "#64748b", "#020617", "#0f172a"


def wlen(s: str) -> float:
    """估算文字宽度：ASCII 记 1，中日韩字符记 1.9。"""
    return sum(1.9 if ord(ch) > 0x2E7F else 1.0 for ch in s)


class SVG:
    def __init__(self, w: int, h: int, title: str = "", subtitle: str = ""):
        self.w, self.h = w, h
        self.back: list[str] = []     # 先画：连线、分组框
        self.front: list[str] = []    # 后画：组件、文字
        self.markers: dict[str, str] = {}
        if title:
            self.text(24, 34, title, size=15, weight=700)
        if subtitle:
            self.text(24, 54, subtitle, size=10, fill=MUTED)

    def _add(self, s: str, layer: str):
        (self.back if layer == "back" else self.front).append(s)

    def _marker(self, color: str) -> str:
        return self.markers.setdefault(color, f"ah{len(self.markers)}")

    def text(self, x, y, s, size=11, fill="white", weight=400, anchor="start", layer="front"):
        self._add(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
                  f'text-anchor="{anchor}">{escape(s)}</text>', layer)

    def tag(self, x, y, s, size=9, fill=MUTED, anchor="middle", pad=4):
        """带不透明底色的标签，压在连线上也看得清。"""
        w = wlen(s) * size * 0.58 + pad * 2
        x0 = x - w / 2 if anchor == "middle" else (x - w if anchor == "end" else x - pad)
        self._add(f'<rect x="{x0:.1f}" y="{y - size - 1}" width="{w:.1f}" height="{size + 6}" rx="3" fill="{BG}"/>', "front")
        self.text(x, y, s, size=size, fill=fill, anchor=anchor)

    def box(self, x, y, w, h, title, sub=None, kind="gen", size=12, sub_size=9, rx=6):
        """组件框：标题加若干行小字，整体垂直居中。sub 可以是字符串或字符串列表。"""
        fill, stroke = C[kind]
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{PANEL}"/>', "front")
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                  f'stroke-width="1.5"/>', "front")
        rows = [sub] if isinstance(sub, str) else list(sub or [])
        ty = y + (h - (size + len(rows) * (sub_size + 5))) / 2 + size - 1
        self.text(x + w / 2, round(ty, 1), title, size=size, weight=600, anchor="middle")
        for i, r in enumerate(rows):
            self.text(x + w / 2, round(ty + (i + 1) * (sub_size + 5) + 1, 1), r, size=sub_size, fill=MUTED,
                      anchor="middle")

    def group(self, x, y, w, h, label, kind="cloud", dash="8,4", rx=12):
        """虚线分组框，标签在左上角。"""
        fill, stroke = C[kind]
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill.rsplit(",", 1)[0]},0.06)" '
                  f'stroke="{stroke}" stroke-width="1" stroke-dasharray="{dash}"/>', "back")
        self.text(x + 12, y + 17, label, size=10, weight=600, fill=stroke, layer="back")

    def pill(self, x, y, w, h, s, kind="bus", size=9):
        """胶囊形横条，用来画总线或一句贯穿多列的说明。"""
        fill, stroke = C[kind]
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{PANEL}"/>', "front")
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{fill}" stroke="{stroke}" '
                  f'stroke-width="1"/>', "front")
        self.text(x + w / 2, y + h / 2 + size / 2 - 1, s, size=size, fill=stroke, anchor="middle", weight=600)

    def arrow(self, pts, color=DIM, dashed=False, width=1.5, both=False):
        """折线箭头：pts = [(x, y), ...]，终点带箭头；both=True 两端都带。"""
        mk = self._marker(color)
        d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        start = f' marker-start="url(#{mk}s)"' if both else ""
        self._add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash}{start} '
                  f'marker-end="url(#{mk})"/>', "back")

    def line(self, x1, y1, x2, y2, color=DIM, width=1, dashed=False):
        dash = ' stroke-dasharray="4,4"' if dashed else ""
        self._add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{dash}/>', "back")

    def rect(self, x, y, w, h, fill, stroke="none", rx=3, layer="front"):
        self._add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>', layer)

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
        body = [head, "<defs>" + "".join(defs) + "</defs>",
                f'<rect width="{self.w}" height="{self.h}" rx="14" fill="{BG}"/>',
                f'<rect width="{self.w}" height="{self.h}" rx="14" fill="url(#grid)"/>']
        return "\n".join(body + self.back + self.front + ["</svg>"]) + "\n"
