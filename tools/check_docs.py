#!/usr/bin/env python3
"""检查文档与数据的一致性。只用标准库。

检查项：
1. json 里每章的 minutes 与 README 头部的“预计 N 分钟”（设计题“限时 N 分钟”）一致。
2. 学习路径的课程与题量和知识地图里的题数、章节数、设计题数、时长与实际一致。
3. 每章 `## N` 的编号从 1 连续递增。
4. 每章 ```` ```python ```` 代码块不少于 MIN_CODE 段（--strict 时检查设计题的结构）。
5. json 里登记的 id 都能解析到目录。章节和题目都由 skills/interview-coach/scripts/kb.py 读取，
   与学习教练看到的一致（paths/ 下的课程配置、design.json、coding/questions.md）。

6. 项目总入口直达正文及同类对比，项目有图源、公开依据与主讲章。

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
    return errs


def check_navigation(kb) -> list[str]:
    """当前课程要能从总览或学习路径进入，正文与题目都可直接打开。"""
    errors = []
    root = kb.root / 'kb'
    overview = (root / 'overview.md').read_text(encoding='utf-8')
    for ch in kb.chapters.values():
        group = layer_of(ch.id)
        path = root / 'design/README.md' if group == 'design' else root / 'paths' / f'{group}.md'
        index = path.read_text(encoding='utf-8')
        links = re.findall(r'\[([^\]]*)\]\(([^)#]+)', index)
        destinations = {(path.parent / target).resolve(): label for label, target in links}
        chapter_dir = ch.path.resolve()
        if chapter_dir / 'README.md' not in destinations:
            errors.append(f'{ch.id} 缺少学习路径入口')
        label = destinations.get(chapter_dir / 'questions.md')
        if label is None:
            errors.append(f'{ch.id} 缺少题目入口')
        elif label != f'{len(ch.questions)} 题':
            errors.append(f'{ch.id} 题目入口应标明 {len(ch.questions)} 题')
        if not ch.questions:
            errors.append(f'{ch.id} 没有可练习的题目')
        if group != 'design' and f'(domains/{ch.path.parent.name}/' not in overview:
            errors.append(f'{ch.id} 所在领域未列入系统总览')
    return errors


def check_projects(folder: Path) -> list[str]:
    """检查项目索引和同类对比，不对项目正文强制统一的章节模板。"""
    from validate import refs, resolve

    def local_links(page, kind='link'):
        return {dest[0].resolve() for _, link, typ, _ in refs(page)
                if typ == kind and (dest := resolve(page, link))}

    folder = folder.resolve()
    index = folder / 'README.md'
    if not index.is_file():
        return ['practice 缺少总入口']
    errors = []
    direct = local_links(index)
    pages = set(folder.rglob('*.md')) - {index}
    if not pages:
        errors.append('practice 缺少项目正文')
    for page in sorted(pages):
        rel = page.relative_to(folder)
        if len(rel.parts) != 2:
            errors.append(f'{rel} 应放在项目分类目录下')
            continue
        if page not in direct:
            errors.append(f'项目索引未直接链接 {rel}')
        if page.name == 'README.md':
            continue
        if not any(p.is_relative_to(folder.parent / 'domains') for p in local_links(page)):
            errors.append(f'{rel} 缺少原理或练习入口')
        if not any(typ == 'link' and (dest := resolve(page, link))
                   and dest[0].name == 'questions.md'
                   and dest[0].resolve().is_relative_to(folder.parent / 'domains')
                   and re.match(r'^[a-z0-9-]+-\d{3}-', dest[1])
                   for _, link, typ, _ in refs(page)):
            errors.append(f'{rel} 缺少直达具体知识题的链接')
        if page.parent / 'assets' / f'{page.stem}.svg' not in local_links(page, 'image'):
            errors.append(f'{rel} 未引用同名项目图')
        sources = [url for _, url, typ, _ in refs(page) if typ == 'link' and url.startswith('https://')]
        if not sources:
            errors.append(f'{rel} 缺少公开来源链接')
        for url in sources:
            if re.match(r'https://github[.]com/[^/]+/[^/]+/blob/(?![0-9a-f]{40}/)', url):
                errors.append(f'{rel} 的源码引用未锁定完整提交：{url}')
    for group in sorted({p.parent for p in pages if p.parent.parent == folder}):
        comparison = group / 'README.md'
        members = set(group.glob('*.md')) - {comparison}
        if len(members) < 2:
            if comparison in pages:
                errors.append(f'{group.name} 不足两个项目，无需对比页')
        elif comparison not in pages:
            errors.append(f'{group.name} 缺少同类对比页')
        else:
            for page in sorted(members - local_links(comparison)):
                errors.append(f'{group.name} 对比页未链接 {page.name}')
    return errors


def check_reading_paths(root: Path) -> list[str]:
    """学习路径允许逐层导览，项目解析要求从索引直接进入。"""
    from validate import refs, resolve

    errors = check_projects(root / 'practice')
    folder = (root / 'paths').resolve()
    index = folder / 'README.md'
    pages = set(folder.rglob('*.md'))
    if index not in pages:
        return errors + ['paths 缺少总入口']
    pending = [index]
    seen = set()
    while pending:
        page = pending.pop()
        if page in seen:
            continue
        seen.add(page)
        for _, link, kind, _ in refs(page):
            dest = resolve(page, link)
            if dest and kind == 'link' and dest[0].resolve() in pages:
                pending.append(dest[0].resolve())
    for page in sorted(pages - seen):
        errors.append(f'{page.relative_to(folder.parent)} 无法从 paths 入口访问')
    return errors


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

        if cid.startswith("design/"):
            sections = re.findall(r"^## (?:\d+ )?(.+)$", text, re.M)
            if not all(label in sections for label in ("题面", "评分要点")):
                errs.append(f"{cid} 缺少教练需要的题面或评分要点")
            if not any(row == ["维度", "0 分", "1 分", "2 分"] and rows
                       for row, rows in tables(text)):
                errs.append(f"{cid} 缺少分维度的三档评分表")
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

    for label, actual in [('知识题', total - by_layer['design'] - by_layer['code']),
                          ('设计追问', by_layer['design']), ('编程题', by_layer['code'])]:
        count = re.search(r"(\d+) 道" + label, readme)
        if count and int(count.group(1)) != actual:
            errs.append(f"README 的{label}数应为 {actual}")
    roadmap = (KB / "paths" / "README.md").read_text(encoding="utf-8")
    errs += check_roadmap(roadmap, chs, by_layer)
    errs += check_navigation(kb)
    errs += check_reading_paths(KB)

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
