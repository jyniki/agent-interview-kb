#!/usr/bin/env python3
"""检查文档与数据的一致性。只用标准库。

检查项：
1. json 里每章的 minutes 与 README 头部的“预计 N 分钟”（设计题“限时 N 分钟”）一致。
2. README 的“内容状态”和知识地图里的题数、章节数、设计题数、时长与实际一致。
3. 每章 `## N` 的编号从 1 连续递增。
4. 每章 ```` ```python ```` 代码块不少于 MIN_CODE 段（--strict 时检查设计题的结构）。
5. json 里登记的 id 都能解析到目录。章节和题目都由 skills/interview-coach/scripts/kb.py 读取，
   与学习教练看到的一致（core.json、各 track.json、design.json、coding/questions.md）。

用法：python3 tools/check_docs.py [--strict]
  --strict  额外检查设计题：必须有可运行代码、失败模式、演进路线
退出码为发现的问题数（最多 100）。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "kb"
MIN_CODE = 3


def load_kb(root: Path = ROOT):
    sys.path.insert(0, str(root / "skills" / "interview-coach" / "scripts"))
    from kb import KB as Loader  # noqa: E402
    return Loader(root)


def layer_of(cid: str | None) -> str:
    """章节 id 的第一段：core / training / ... / design；手撕题没有章节，记为 code。"""
    return cid.split("/", 1)[0] if cid else "code"


def questions_by_layer(kb) -> Counter:
    c: Counter = Counter()
    for q in kb.all_questions():
        c[layer_of(q.chapter)] += 1
    return c


LABEL = {"通用层": "core", "training": "training", "harness": "harness",
         "evaluation": "evaluation", "inference": "inference"}


def tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """取出 Markdown 表格：[(表头, 行列表)]。单元格里的链接只留文字。"""
    out, cur = [], None
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cells = [re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", x).strip() for x in line.strip().strip("|").split("|")]
            if cur is None:
                cur = (cells, [])
            elif not all(re.fullmatch(r":?-+:?", x) for x in cells):
                cur[1].append(cells)
        elif cur is not None:
            out.append(cur)
            cur = None
    return out


def num(cell: str) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", cell)
    return float(m.group(1)) if m else None


def check_roadmap(roadmap: str, chs: list, by_layer: Counter) -> list[str]:
    """知识地图里的表格：按表头找列，和实际章数、题数、时长比对。"""
    errs = []
    n_by_layer: Counter = Counter(layer_of(ch.id) for ch in chs)
    min_by_layer: Counter = Counter()
    for ch in chs:
        min_by_layer[layer_of(ch.id)] += ch.minutes
    for head, rows in tables(roadmap):
        col = {h: i for i, h in enumerate(head)}
        for row in rows:
            if not row:
                continue
            name = row[0]
            layer = LABEL.get(name) or ("design" if name == "系统设计整题" else None)
            if layer is None:
                continue

            def cell(h):
                i = col.get(h)
                return num(row[i]) if i is not None and i < len(row) else None
            for h in ("数量", "章数"):
                v = cell(h)
                if v is not None and int(v) != n_by_layer[layer]:
                    errs.append(f"知识地图写 {name} {int(v)} 章，实际 {n_by_layer[layer]} 章")
            v = cell("题数")
            if v is not None and int(v) != by_layer[layer]:
                errs.append(f"知识地图写 {name} {int(v)} 题，实际 {by_layer[layer]} 题")
            v = cell("小时")
            if v is not None and abs(v - min_by_layer[layer] / 60) > 0.1:
                errs.append(f"知识地图写 {name} {v:g} 小时，实际 {min_by_layer[layer] / 60:.1f} 小时")
    m = re.search(r"通用层\*\*[^\n]*?(\d+) 章，合计 (\d+) 分钟", roadmap)
    if m:
        if int(m.group(1)) != n_by_layer["core"]:
            errs.append(f"知识地图写通用层 {m.group(1)} 章，实际 {n_by_layer['core']} 章")
        if int(m.group(2)) != min_by_layer["core"]:
            errs.append(f"知识地图写通用层合计 {m.group(2)} 分钟，实际 {min_by_layer['core']} 分钟")
    m = re.search(r"全部知识章约 (\d+) 小时", roadmap)
    total_min = sum(v for k, v in min_by_layer.items() if k != "design")
    if m and abs(int(m.group(1)) - total_min / 60) > 1:
        errs.append(f"知识地图写全部知识章约 {m.group(1)} 小时，实际 {total_min / 60:.1f} 小时")
    return errs


PATH_GROUPS = {"通用层": "core", "training": "training", "harness": "harness",
               "evaluation": "evaluation", "inference": "inference"}


def path_chapters(cell: str, minutes: dict, exclude: set) -> set:
    """把“通用层 01、15、02；training 全部 9 章；harness 其余 6 章”这类写法展开成章节 ID。"""
    ids: set = set()
    for part in [x.strip() for x in cell.split("；") if x.strip()]:
        m = re.match(r"(通用层|training|harness|evaluation|inference)\s*(.*)", part)
        if not m:
            raise ValueError(f"看不懂“{part}”")
        group, rest = PATH_GROUPS[m.group(1)], m.group(2)
        mine = [c for c in minutes if c.startswith(group + "/")]
        if rest.startswith("全部"):
            ids.update(mine)
        elif rest.startswith("其余"):
            ids.update(c for c in mine if c not in exclude)
        else:
            for tok in [t.strip() for t in rest.split("、") if t.strip()]:
                a, _, b = tok.partition("–")
                for n in range(int(a), int(b or a) + 1):
                    ids.update(c for c in mine if c.split("/")[1].startswith(f"{n:02d}-"))
    return ids


def check_six_week(readme: str, minutes: dict) -> list[str]:
    """README“6 周计划”表：每行的合计小时数按 json 的 minutes 重算，必读计全时、略读计一半，误差不超过 1 小时。"""
    errs = []
    for head, rows in tables(readme):
        if head[:4] != ["主方向", "必读", "略读", "合计"]:
            continue
        for row in rows:
            try:
                must = path_chapters(row[1], minutes, set())
                skim = path_chapters(row[2], minutes, must) - must
            except ValueError as e:
                errs.append(f"README 6 周计划 {row[0]} 行：{e}")
                continue
            hours = (sum(minutes[c] for c in must) + sum(minutes[c] for c in skim) / 2) / 60
            m = re.search(r"\d+(?:\.\d+)?", row[3])
            stated = float(m.group()) if m else None
            if stated is None or abs(stated - hours) > 1:
                errs.append(f"README 6 周计划 {row[0]} 行写 {row[3]}，按 json 算约 {hours:.0f} 小时")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    errs: list[str] = []

    kb = load_kb(ROOT)
    chs = list(kb.chapters.values())
    for ch in chs:
        cid, minutes, readme = ch.id, ch.minutes, ch.path / "README.md"
        if not readme.exists():
            errs.append(f"{cid} 在 json 里登记了，但 {readme.relative_to(ROOT)} 不存在")
            continue
        head = "\n".join(readme.read_text(encoding="utf-8").splitlines()[:5])
        m = re.search(r"(?:预计|限时) (\d+) 分钟", head)
        if not m:
            errs.append(f"{readme.relative_to(ROOT)} 头部缺少“预计 N 分钟”（设计题写“限时 N 分钟”）")
        elif int(m.group(1)) != minutes:
            errs.append(f"{readme.relative_to(ROOT)} 写 {m.group(1)} 分钟，json 是 {minutes}")

        text = readme.read_text(encoding="utf-8")
        nums = [int(x) for x in re.findall(r"^## (\d+) ", text, re.M)]
        if nums and nums != list(range(1, len(nums) + 1)):
            errs.append(f"{readme.relative_to(ROOT)} 的二级标题编号不连续：{nums}")
        n_code = len(re.findall(r"^```python\s*$", text, re.M))
        if n_code < MIN_CODE:
            errs.append(f"{readme.relative_to(ROOT)} 只有 {n_code} 段 ```python，至少应有 {MIN_CODE} 段")

        if args.strict and cid.startswith("design/"):
            for sec, hint in (("失败模式", "失败模式"), ("演进", "演进路线")):
                if sec not in text:
                    errs.append(f"{readme.relative_to(ROOT)} 缺少「{hint}」一节")
            if n_code == 0:
                errs.append(f"{readme.relative_to(ROOT)} 没有可运行代码（估算要写成 ```python 并用 assert 验证）")

    # 题目数量
    by_layer = questions_by_layer(kb)
    total = sum(by_layer.values())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"共 (\d+) 道题", readme)
    if m and int(m.group(1)) != total:
        errs.append(f"README 写共 {m.group(1)} 道题，实际 {total} 道")
    m = re.search(r"(\d+) 个知识章节", readme)
    n_ch = sum(1 for ch in chs if layer_of(ch.id) != "design")
    if m and int(m.group(1)) != n_ch:
        errs.append(f"README 写 {m.group(1)} 个知识章节，实际 {n_ch} 个")

    roadmap = (KB / "00-roadmap.md").read_text(encoding="utf-8")
    errs += check_roadmap(roadmap, chs, by_layer)
    errs += check_six_week(readme, {c.id: c.minutes for c in chs if c.id.split('/')[0] != 'design'})

    n_design = len(chs) - n_ch
    m = re.search(r"(\d+) 道系统设计整题", readme)
    if m and int(m.group(1)) != n_design:
        errs.append(f"README 写 {m.group(1)} 道系统设计整题，实际 {n_design} 道")
    errs += [f"kb 加载：{e.replace(str(ROOT) + '/', '')}" for e in kb.errors]

    for e in errs:
        print(f"✗ {e}")
    print(f"检查 {n_ch} 个知识章、{n_design} 道设计题、{total} 道题；{len(errs)} 个问题。")
    return min(len(errs), 100)


if __name__ == "__main__":
    sys.exit(main())
