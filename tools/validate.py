#!/usr/bin/env python3
"""校验知识库：题目格式、题号唯一、章节登记、站内链接和锚点、skill 元数据、SVG 图。

用法：python3 tools/validate.py        有错误时退出码为 1
"""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "interview-coach" / "scripts"))
from kb import KB, TAGS, chapter_dir, parse_questions  # noqa: E402

REQUIRED = ("**一句话答案**", "**要点**", "**追问链**")
PREFIX = {"core": "core-", "training": "train-", "harness": "harness-", "evaluation": "eval-",
          "inference": "infer-", "design": "design-", "code": "code-"}
ANSWER_MAX = 100
ALLOWED_KEYS = ["一句话答案", "要点", "追问链", "易错点"]
BOLD_KEY_RE = re.compile(r"^\*\*([^*\n]+)\*\*[：:]", re.M)
SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# 答案外面可能包一层 <details><summary>答案</summary> … </details>，这些行不算内容
WRAPPER_RE = re.compile(r"^\s*(?:<details>|<details\s[^>]*>|</details>|<summary>.*?</summary>|"
                        r"<details><summary>.*?</summary>)\s*$")


def rel(path: Path, root: Path = ROOT) -> str:
    """统一输出相对仓库根的路径；不在仓库里的路径原样输出。"""
    for base in (root, root.resolve()):
        try:
            return str(Path(path).relative_to(base))
        except ValueError:
            pass
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def relmsg(msg: str, root: Path = ROOT) -> str:
    """把消息里的绝对路径（kb.py 给出的）换成相对仓库根的路径。"""
    for base in sorted({str(root), str(root.resolve())}, key=len, reverse=True):
        msg = msg.replace(base + "/", "")
    return msg


def md_files(root: Path = ROOT) -> list[Path]:
    """仓库里要检查的 Markdown：跳过点开头的目录，但 .github 要查（issue 模板、PR 模板）。"""
    out = []
    for md in sorted(root.rglob("*.md")):
        parts = md.relative_to(root).parts
        if any(p.startswith(".") and p != ".github" for p in parts):
            continue
        out.append(md)
    return out


def section(body: str, key: str) -> str:
    """取 **键**：之后到下一个 **xx**： 之前的文本，去掉 <details> 包装行。"""
    idx = body.find(key)
    if idx < 0:
        return ""
    rest = body[idx + len(key):].lstrip("：: ")
    m = re.search(r"\n\*\*[^*\n]+\*\*[：:]", rest)
    text = rest[: m.start()] if m else rest
    return "\n".join(x for x in text.splitlines() if not WRAPPER_RE.match(x)).strip()


def check_question(q, where: str) -> list[str]:
    errs = []
    if q.level not in (1, 2, 3):
        errs.append(f"{where} 缺少 level 或取值不在 1-3")
    if not q.tags:
        errs.append(f"{where} 缺少 tags")
    for t in q.tags:
        if t not in TAGS:
            errs.append(f"{where} 未知 tag：{t}（可选 {', '.join(TAGS)}）")
    dup = sorted(t for t, n in Counter(q.tags).items() if n > 1)
    if dup:
        errs.append(f"{where} tags 重复：{', '.join(dup)}")
    for key in REQUIRED:
        if key not in q.body:
            errs.append(f"{where} 缺少 {key}")
    answer = section(q.body, "**一句话答案**")
    if not answer:
        errs.append(f"{where} 一句话答案为空")
    elif len(answer) > ANSWER_MAX:
        errs.append(f"{where} 一句话答案 {len(answer)} 字，超过 {ANSWER_MAX} 字上限（10 秒内要说完）")
    if "**要点**" in q.body and not section(q.body, "**要点**"):
        errs.append(f"{where} 要点为空")
    followups = section(q.body, "**追问链**")
    if "**追问链**" in q.body and not re.search(r"^\s*\d+\.", followups, re.M):
        errs.append(f"{where} 追问链为空，至少写一条“1. 追问 → 回答要点”")
    keys = BOLD_KEY_RE.findall(q.body)
    extra = [k for k in keys if k not in ALLOWED_KEYS]
    if extra:
        errs.append(f"{where} 出现了格式外的加粗字段 {extra}，会截断解析；正文小标题不要用 **xx**： 的写法")
    order = [k for k in keys if k in ALLOWED_KEYS]
    if order != sorted(order, key=ALLOWED_KEYS.index) or len(order) != len(set(order)):
        errs.append(f"{where} 字段顺序应为 一句话答案 → 要点 → 追问链 → 易错点，且不重复")
    for line in followups.splitlines():
        if re.match(r"^\s*\d+\.", line) and "→" not in line:
            errs.append(f"{where} 追问缺少 → 后的回答要点：{line.strip()[:40]}")
    group = q.chapter.split("/")[0] if q.chapter else "code"
    prefix = PREFIX.get(group)
    if prefix and not q.id.startswith(prefix):
        errs.append(f"{where} 题号应以 {prefix} 开头")
    return errs


def check_folded(path: Path, root: Path) -> list[str]:
    """每道题的答案要折叠：题头和 level/tags 之后是 <details><summary>答案</summary>，结尾是 </details>，前后各空一行。"""
    errs, lines = [], path.read_text(encoding="utf-8").splitlines()
    heads = [i for i, l in enumerate(lines) if re.match(r"^## [a-z][a-z0-9]*(?:-[a-z0-9]+)*-\d{3}\s", l)]
    for n, h in enumerate(heads):
        end = heads[n + 1] if n + 1 < len(heads) else len(lines)
        body = [l for l in lines[h + 1:end]]
        i = 0
        while i < len(body) and re.match(r"^- (level|tags):", body[i]):
            i += 1
        rest = [l for l in body[i:] if l.strip()]
        where = f"{rel(path, root)}:{h + 1}"
        if not rest or rest[0].strip() != "<details><summary>答案</summary>" or rest[-1].strip() != "</details>":
            errs.append(f"{where} 答案没有折叠：level/tags 之后用 <details><summary>答案</summary> 开头，</details> 结尾")
            continue
        o = i + body[i:].index(rest[0])
        c = len(body) - 1 - body[::-1].index(rest[-1])
        if o + 1 >= len(body) or body[o + 1].strip() or body[c - 1].strip():
            errs.append(f"{where} <summary> 后和 </details> 前要各空一行，否则 GitHub 不渲染里面的 Markdown")
    return errs


def check_questions(kb: KB) -> list[str]:
    errs = []
    for q in kb.all_questions():
        errs += check_question(q, f"{rel(q.file, kb.root)}:{q.line} {q.id}")
    for f in sorted({q.file for q in kb.all_questions()}):
        errs += check_folded(f, kb.root)
    return errs


def registry(root: Path = ROOT) -> list[tuple[Path, str]]:
    """(json 文件, 章节 id)，按登记顺序，含重复。"""
    files = [root / "kb" / "core" / "core.json",
             *sorted((root / "kb" / "tracks").glob("*/track.json")),
             root / "kb" / "design" / "design.json"]
    out = []
    for f in files:
        if f.exists():
            for c in json.loads(f.read_text(encoding="utf-8")).get("chapters", []):
                out.append((f, c["id"]))
    return out


def check_registry(kb: KB) -> list[str]:
    """章节 id 不能在 json 里重复；有 README 或 questions.md 的章节目录必须登记。"""
    root, errs = kb.root, []
    seen: dict = {}
    for f, cid in registry(root):
        if cid in seen:
            errs.append(f"章节 id 重复登记：{cid}（{rel(seen[cid], root)} 与 {rel(f, root)}），后一条会覆盖前一条")
        else:
            seen[cid] = f
    registered = {chapter_dir(root, cid).resolve() for cid in seen}
    dirs = [*(root / "kb" / "core").glob("*/"), *(root / "kb" / "design").glob("*/"),
            *(root / "kb" / "tracks").glob("*/*/")]
    for d in sorted(p for p in dirs if p.is_dir() and p.name != "assets"):
        if not ((d / "README.md").exists() or (d / "questions.md").exists()):
            continue
        if d.resolve() in registered:
            continue
        errs.append(f"{rel(d, root)} 没有在对应的 json 里登记，学习教练读不到它")
        qfile = d / "questions.md"
        if qfile.exists():
            group = rel(d, root).split("/")
            cid = f"{group[1]}/{d.name}" if group[1] in ("core", "design") else f"{group[2]}/{d.name}"
            qs, perrs = parse_questions(qfile)
            errs += [relmsg(e, root) for e in perrs]
            for q in qs:
                q.chapter = cid
                where = f"{rel(qfile, root)}:{q.line} {q.id}"
                if q.id in kb.questions:
                    other = kb.questions[q.id]
                    errs.append(f"{where} 题号与 {rel(other.file, root)}:{other.line} 重复")
                errs += check_question(q, where)
    return errs


_ANCHORS: dict = {}
HTML_ID_RE = re.compile(r"<a\s[^>]*?\b(?:id|name)\s*=\s*[\"']([^\"']+)[\"']", re.I)


def anchors(md: Path) -> set:
    """按 GitHub 的规则从标题生成锚点：小写、去掉标点、空格换成连字符、重名加 -1、-2。
    另外收 <a id="..."> / <a name="..."> 显式锚点。"""
    if md in _ANCHORS:
        return _ANCHORS[md]
    seen: dict = {}
    out = set()
    in_code = False
    for line in md.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\s{0,3}(```|~~~)", line):
            in_code = not in_code
        if in_code:
            continue
        out.update(HTML_ID_RE.findall(line))
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        slug = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        out.add(slug if n == 0 else f"{slug}-{n}")
        seen[slug] = n + 1
    _ANCHORS[md] = out
    return out


# [文字](目标) 或 ![替代](目标)，目标可以是 <带空格的路径>，后面可跟 "标题"
INLINE_RE = re.compile(r"(!?)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*(<[^>\n]*>|[^)\s]+)"
                       r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)")
REFDEF_RE = re.compile(r"^\s{0,3}\[([^\]]+)\]:\s*(<[^>\n]*>|\S+)")
HTML_ATTR_RE = re.compile(r"<(a|img|source)\b([^>]*)>", re.I)
ATTR_RE = re.compile(r"\b(href|src|alt)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')", re.I)
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
CODE_SPAN_RE = re.compile(r"(`+)(?:(?!\1).)+?\1")


def refs(md: Path):
    """逐个给出 (行号, 目标, 类型, 替代文字)。类型：link / image。跳过代码块和行内代码。"""
    in_code = False
    for no, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"^\s{0,3}(```|~~~)", line):
            in_code = not in_code
            continue
        if in_code:
            continue
        line = CODE_SPAN_RE.sub("", line)
        for bang, text, target in INLINE_RE.findall(line):
            yield no, target.strip("<>"), "image" if bang else "link", text
        m = REFDEF_RE.match(line)
        if m:
            yield no, m.group(2).strip("<>"), "link", None
        for tag, attrs in HTML_ATTR_RE.findall(line):
            vals = {k.lower(): a or b for k, a, b in ATTR_RE.findall(attrs)}
            for k in ("href", "src"):
                if k in vals:
                    kind = "image" if tag.lower() in ("img", "source") else "link"
                    yield no, vals[k], kind, vals.get("alt", "") if kind == "image" else None


def resolve(md: Path, target: str):
    """返回 (目标文件, 锚点)；外部链接返回 None。"""
    if SCHEME_RE.match(target) or target.startswith("//"):
        return None
    path, _, anchor = target.partition("#")
    path = unquote(path.split("?", 1)[0])
    return ((md.parent / path) if path else md), unquote(anchor)


def check_links(root: Path = ROOT) -> list[str]:
    errs = []
    for md in md_files(root):
        where = rel(md, root)
        for no, target, _kind, _alt in refs(md):
            r = resolve(md, target)
            if r is None:
                continue
            dest, anchor = r
            if not dest.exists():
                errs.append(f"{where}:{no} 链接指向不存在的文件：{target}")
            elif anchor and dest.suffix == ".md":
                names = anchors(dest)
                if anchor not in names and anchor.lower() not in names:
                    which = "本文件" if dest == md else "目标文件"
                    errs.append(f"{where}:{no} 链接的锚点在{which}里不存在：{target}")
    return errs


MODEL_RE = re.compile(r"(Opus|Sonnet|Haiku|Claude|GPT-?\d|o\d-|Gemini|Llama|Qwen|DeepSeek|Kimi|GLM|Mistral)", re.I)
SCORE_RE = re.compile(r"\d+(\.\d+)?\s*%")
SCORE_WORD_RE = re.compile(r"准确率|成功率|解决率|通过率|得分|分数|胜率|pass@|resolved|评测上|榜")


def check_scores(root: Path = ROOT) -> list[str]:
    """规则：不写模型在 Benchmark 上的分数和排名。同一行出现模型名、百分数和评分用语时报错。"""
    errs = []
    for md in sorted((root / "kb").rglob("*.md")):
        for no, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            if MODEL_RE.search(line) and SCORE_RE.search(line) and SCORE_WORD_RE.search(line):
                errs.append(f"{rel(md, root)}:{no} 疑似写了模型的评测分数（规则不允许）：{line.strip()[:80]}")
    return errs


def check_skills(root: Path = ROOT) -> list[str]:
    errs = []
    for sk in sorted((root / "skills").glob("*/SKILL.md")):
        where = rel(sk, root)
        text = sk.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if not m:
            errs.append(f"{where} 缺少 frontmatter")
            continue
        meta = dict(re.findall(r"^(\w[\w-]*):\s*(.+)$", m.group(1), re.M))
        name, desc = meta.get("name", ""), meta.get("description", "")
        if not SKILL_NAME_RE.match(name) or len(name) > 64 or name != sk.parent.name:
            errs.append(f"{where} name 不合规或与目录名不一致：{name}")
        if not 1 <= len(desc) <= 1024:
            errs.append(f"{where} description 长度应为 1-1024，现为 {len(desc)}")
        if len(text.splitlines()) > 500:
            errs.append(f"{where} 超过 500 行，细节应移到 references/")
    return errs


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
XML_NS = "http://www.w3.org/XML/1998/namespace"
SVG_ELEMENTS = {
    "svg", "g", "defs", "title", "desc", "symbol", "use", "rect", "circle", "ellipse", "line",
    "polyline", "polygon", "path", "text", "tspan", "textPath", "marker", "pattern",
    "linearGradient", "radialGradient", "stop", "clipPath", "mask", "filter", "feGaussianBlur",
    "feOffset", "feBlend", "feFlood", "feComposite", "feMerge", "feMergeNode", "feDropShadow",
    "feColorMatrix",
}
SVG_ATTRS = {
    "id", "class", "version", "viewBox", "preserveAspectRatio", "width", "height", "transform",
    "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "rx", "ry", "fx", "fy", "d", "points",
    "pathLength", "dx", "dy", "rotate", "textLength", "lengthAdjust", "startOffset",
    "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-dasharray",
    "stroke-dashoffset", "stroke-linecap", "stroke-linejoin", "stroke-miterlimit", "stroke-opacity",
    "opacity", "color", "visibility", "display", "overflow", "clip-path", "clip-rule", "mask",
    "filter", "style",
    "font-family", "font-size", "font-weight", "font-style", "font-variant", "text-anchor",
    "dominant-baseline", "alignment-baseline", "baseline-shift", "letter-spacing", "word-spacing",
    "text-decoration", "white-space", "writing-mode",
    "marker-start", "marker-mid", "marker-end", "markerWidth", "markerHeight", "markerUnits",
    "refX", "refY", "orient", "patternUnits", "patternContentUnits", "patternTransform",
    "gradientUnits", "gradientTransform", "spreadMethod", "offset", "stop-color", "stop-opacity",
    "clipPathUnits", "maskUnits", "maskContentUnits", "filterUnits", "primitiveUnits",
    "in", "in2", "result", "stdDeviation", "mode", "operator", "values", "type", "flood-color",
    "flood-opacity", "k1", "k2", "k3", "k4",
    "href", "xlink:href", "xml:space", "xml:lang", "lang",
    "role", "aria-label", "aria-labelledby", "aria-describedby", "aria-hidden", "focusable",
}
URL_REF_RE = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.I)


def svg_problems(text: str) -> list[str]:
    """按白名单检查 SVG：元素和属性都要在白名单里；不许脚本、样式表、外部资源、非 #片段 的链接。"""
    probs = []
    if re.search(r"<!DOCTYPE|<!ENTITY", text, re.I):
        probs.append("含 DOCTYPE 或实体声明")
    if re.search(r"<\?xml-stylesheet", text, re.I):
        probs.append("引用了外部样式表")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        return [f"不是合法的 SVG：{e}"]
    if root.tag != f"{{{SVG_NS}}}svg" or not root.get("viewBox"):
        probs.append("根元素要是带 viewBox 的 <svg>，并声明 xmlns=\"http://www.w3.org/2000/svg\"")
    for el in root.iter():
        ns, _, name = el.tag.rpartition("}")
        if ns.lstrip("{") != SVG_NS or name not in SVG_ELEMENTS:
            probs.append(f"不允许的元素 <{name}>")
            continue
        for key, val in el.attrib.items():
            ans, _, aname = key.rpartition("}")
            ans = ans.lstrip("{")
            if ans == XLINK_NS:
                aname = "xlink:" + aname
            elif ans == XML_NS:
                aname = "xml:" + aname
            elif ans:
                aname = key
            if aname not in SVG_ATTRS:
                probs.append(f"<{name}> 上不允许的属性 {aname}")
                continue
            compact = re.sub(r"\s+", "", val).lower()
            if "javascript:" in compact or "data:" in compact or "expression(" in compact:
                probs.append(f"<{name} {aname}> 含 javascript:/data:/expression()")
            if aname in ("href", "xlink:href") and not val.startswith("#"):
                probs.append(f"<{name} {aname}=\"{val[:40]}\"> 只能指向本图内的 #片段")
            for _q, u in URL_REF_RE.findall(val):
                if not u.startswith("#"):
                    probs.append(f"<{name} {aname}> 的 url({u[:40]}) 只能指向本图内的 #片段")
            if "@import" in compact:
                probs.append(f"<{name} {aname}> 含 @import")
    return sorted(set(probs))


def check_svgs(root: Path = ROOT) -> list[str]:
    """SVG 图：白名单检查、被至少一篇文档引用（Markdown 图片、链接或 <img src>）、引用处有替代文字。"""
    errs, used = [], set()
    for md in md_files(root):
        for no, target, kind, alt in refs(md):
            r = resolve(md, target)
            if r is None or r[0].suffix.lower() != ".svg":
                continue
            used.add(r[0].resolve())
            if kind == "image" and len((alt or "").strip()) < 8:
                errs.append(f"{rel(md, root)}:{no} 图片的替代文字太短，写一句完整说明：{target}")
    for svg in sorted(root.rglob("*.svg")):
        where = rel(svg, root)
        if any(p.startswith(".") for p in svg.relative_to(root).parts):
            continue
        for p in svg_problems(svg.read_text(encoding="utf-8")):
            errs.append(f"{where} {p}（GitHub 不会显示，也有安全风险）")
        if svg.resolve() not in used:
            errs.append(f"{where} 没有被任何文档引用")
    return errs


def run_all(root: Path = ROOT) -> tuple[KB, list[str]]:
    kb = KB(root)
    errs = ([relmsg(e, root) for e in kb.errors] + check_questions(kb) + check_registry(kb)
            + check_links(root) + check_scores(root) + check_skills(root) + check_svgs(root))
    return kb, errs


def main() -> int:
    kb, errs = run_all(ROOT)
    ready = sum(1 for c in kb.chapters.values() if c.ready)
    n = sum(1 for _ in kb.all_questions())
    for e in errs:
        print(f"✗ {e}")
    print(f"{len(kb.chapters)} 章（{ready} 章有题），{n} 道题，{len(errs)} 个问题。")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
