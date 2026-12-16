#!/usr/bin/env python3
"""按术语表检查禁用叫法。只用标准库。

只收“在任何语境下都不对”的写法，避免把正常的构词误报成术语错误：
- 判定器 / 判分器 → 评分器
- 编排者 → 主 Agent
- 追踪与回放 / 轨迹与回放 / 记录与回放 → Trace 与回放
- 评审委员会 / 裁判模型 这类固定搭配允许，不作检查

范围：全部 Markdown，含 .github 下的模板；CONTRIBUTING.md 只跳过「术语」一节的表格。

用法：python3 tools/check_terms.py
退出码为发现的问题数（最多 100）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BANNED = [
    (r"判定器", "统一叫「评分器」"),
    (r"判分器", "统一叫「评分器」"),
    (r"编排者", "统一叫「主 Agent」"),
    (r"追踪与回放", "统一叫「Trace 与回放」"),
    (r"轨迹与回放", "统一叫「Trace 与回放」"),
    (r"记录与回放", "统一叫「Trace 与回放」"),
]


def files(root: Path = ROOT) -> list[Path]:
    """全部 Markdown，跳过点开头的目录，但 .github（issue 模板、PR 模板）要查。"""
    out = []
    for md in sorted(root.rglob("*.md")):
        parts = md.relative_to(root).parts
        if any(p.startswith(".") and p != ".github" for p in parts):
            continue
        out.append(md)
    return out


def skipped_lines(md: Path, lines: list[str]) -> set:
    """CONTRIBUTING.md 的「术语」一节要列出禁用叫法，这一节的表格行不查。"""
    if md.name != "CONTRIBUTING.md":
        return set()
    out, in_terms = set(), False
    for no, line in enumerate(lines, 1):
        if line.startswith("## "):
            in_terms = line.strip() == "## 术语"
        elif in_terms and line.startswith("|"):
            out.add(no)
    return out


def check(root: Path = ROOT) -> list[str]:
    errs: list[str] = []
    for md in files(root):
        rel = md.relative_to(root)
        lines = md.read_text(encoding="utf-8").splitlines()
        skip = skipped_lines(md, lines)
        for no, line in enumerate(lines, 1):
            if no in skip:
                continue
            for pat, hint in BANNED:
                if re.search(pat, line):
                    errs.append(f"{rel}:{no} 出现「{pat}」；{hint}")
    return errs


def main() -> int:
    errs = check()
    for e in errs:
        print(f"✗ {e}")
    print(f"检查 {len(BANNED)} 条术语规则；{len(errs)} 个问题。")
    return min(len(errs), 100)


if __name__ == "__main__":
    sys.exit(main())
