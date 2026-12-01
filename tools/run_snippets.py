#!/usr/bin/env python3
"""运行知识库里所有标成 ```python 的代码块，确认它们能跑、结尾的 assert 成立。

每个代码块在独立的子进程里运行，互不影响，默认按 CPU 核数并行。只允许标准库和 numpy。
不需要运行的代码块写成 ```python no-run 或 ```text。

用法：
  python3 tools/run_snippets.py                 运行 kb/ 下全部代码块和手撕题参考实现
  python3 tools/run_snippets.py kb/core/01-llm-foundations/README.md   只跑指定文件（可给目录）
  python3 tools/run_snippets.py kb/core/01-llm-foundations/README.md:120   只跑从第 120 行开始的那段
  python3 tools/run_snippets.py --changed       只跑相对 origin/main（没有时相对 HEAD）改过的文件
  python3 tools/run_snippets.py --list          只列出会运行的代码块
  python3 tools/run_snippets.py -j 4            并行数，默认 CPU 核数
  python3 tools/run_snippets.py --strict        警告（没有 assert、疑似漏标的 python 代码块）也算失败

退出码为失败的代码块数加格式错误数（最多 100）。
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "kb"
SOLUTIONS = KB / "coding" / "solutions"
TIMEOUT = 180   # 单段代码上限（秒）。最慢的几段单独跑要 15–18 秒，全部并行时会慢好几倍，60 秒不够
FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
# 像 python 但不会被运行的标注：多半是漏写或写错了
PYLIKE = {"py", "py3", "python3", "python2", "pycon", "ipython", "pyi"}

# 子进程的启动代码：不读 PYTHON* 环境变量（-E），保留用户 site-packages（pip install --user 的 numpy），
# 把空串和临时目录从 sys.path 里去掉，再用 runpy 以 __main__ 身份运行代码块。
# Python 3.11 起可以用 -P 达到同样效果，这里为了兼容 3.10 自己做。
BOOT = ("import os, runpy, sys\n"
        "f = sys.argv[1]\n"
        "d = os.path.dirname(os.path.abspath(f))\n"
        "sys.path[:] = [p for p in sys.path if p not in ('', '.', d) and os.path.abspath(p) != d]\n"
        "sys.argv = [f]\n"
        "runpy.run_path(f, run_name='__main__')\n")


@dataclass
class Block:
    file: Path
    line: int
    code: str

    @property
    def where(self) -> str:
        return f"{rel(self.file)}:{self.line}"


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def parse(md: Path, text: str | None = None) -> tuple[list[Block], list[str], list[str]]:
    """解析一个 Markdown 文件。返回 (要运行的代码块, 错误, 警告)。

    只运行信息串第一个词是 python 的代码块，带 no-run 的跳过。
    结束标记要和开始标记同一种字符、长度不短于开始标记，后面不能再跟文字。"""
    if text is None:
        text = md.read_text(encoding="utf-8")
    blocks, errs, warns = [], [], []
    fence = None   # (字符, 长度, 起始行号, 是否运行, 缩进)
    buf: list[str] = []
    for no, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if fence is None:
            if not m:
                continue
            mark, info = m.group(2), m.group(3).strip()
            if mark[0] == "`" and "`" in info:
                continue  # 行内代码，例如 ```` ```python ````
            words = info.split()
            lang = words[0] if words else ""
            run = lang == "python" and "no-run" not in words
            if not run and lang.lower() in PYLIKE | {"python"} and lang != "python":
                warns.append(f"{rel(md)}:{no} 代码块标成 ```{lang}，不会运行；要运行写 ```python，不运行写 ```python no-run")
            fence, buf = (mark[0], len(mark), no, run, len(m.group(1))), []
            continue
        ch, n, start, run, _indent = fence
        if m and m.group(2)[0] == ch and len(m.group(2)) >= n and not m.group(3).strip():
            if run:
                blocks.append(Block(md, start, textwrap.dedent("\n".join(buf))))
            fence = None
            continue
        buf.append(line)
    if fence is not None:
        errs.append(f"{rel(md)}:{fence[2]} 代码块没有结束标记，后面的正文都会被当成代码")
    return blocks, errs, warns


def has_assert(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(re.search(r"^\s*assert\b", code, re.M))
    return any(isinstance(n, ast.Assert) for n in ast.walk(tree))


def snippets(md: Path):
    """兼容旧接口：返回 (起始行号, 代码) 列表。"""
    return [(b.line, b.code) for b in parse(md)[0]]


# 并行时每段代码的 numpy 只用一个线程，否则 N 段同时跑会开 N×核数 个线程，互相抢 CPU 导致超时
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}


def run(code: str, single_thread: bool = False) -> tuple[bool, str]:
    env = {**os.environ, **ONE_THREAD} if single_thread else None
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "snippet.py"
        f.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-E", "-c", BOOT, str(f)], cwd=d, capture_output=True,
                               text=True, timeout=TIMEOUT, env=env)
        except subprocess.TimeoutExpired:
            return False, f"超时（{TIMEOUT} 秒）"
    if p.returncode == 0:
        return True, ""
    tail = (p.stderr or p.stdout).strip().splitlines()[-6:]
    return False, "\n".join(tail)


def changed_files() -> list[Path]:
    """相对 origin/main 的合并基点（没有时相对 HEAD）改过的文件，加上未提交和未跟踪的文件。"""
    def git(*args):
        p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
        return p.stdout.split("\n") if p.returncode == 0 else None
    base = git("merge-base", "HEAD", "origin/main")
    base = base[0].strip() if base and base[0].strip() else "HEAD"
    names = set()
    for args in (("diff", "--name-only", base), ("diff", "--name-only", "--cached"),
                 ("ls-files", "--others", "--exclude-standard")):
        names.update(x for x in (git(*args) or []) if x)
    return sorted(ROOT / n for n in names if (ROOT / n).exists())


def select(paths: list[str], changed: bool) -> tuple[list[Path], list[Path], dict]:
    """返回 (Markdown 文件, 参考实现 .py 文件, {文件: 只跑的起始行号集合})。"""
    only: dict = {}
    if changed:
        targets = changed_files()
    elif paths:
        targets = []
        for a in paths:
            m = re.match(r"^(.*):(\d+)$", a)
            p = Path(m.group(1) if m else a).resolve()
            if m:
                only.setdefault(p, set()).add(int(m.group(2)))
            targets += sorted(p.rglob("*")) if p.is_dir() else [p]
    else:
        targets = sorted(KB.rglob("*.md")) + sorted(SOLUTIONS.glob("*.py"))
    mds, pys = [], []
    for p in targets:
        p = p.resolve()
        if p.suffix == ".md" and (not changed or KB in p.parents):
            mds.append(p)
        elif p.suffix == ".py" and SOLUTIONS.resolve() in p.parents:
            pys.append(p)
    return sorted(set(mds)), sorted(set(pys)), only


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args(argv)
    mds, pys, only = select(a.files, a.changed)

    jobs: list[Block] = []
    errs, warns, no_assert = [], [], []
    for md in mds:
        blocks, e, w = parse(md)
        errs += e
        warns += w
        if md in only:
            blocks = [b for b in blocks if b.line in only[md]]
        for b in blocks:
            if not has_assert(b.code):
                no_assert.append(b.where)
        jobs += blocks
    jobs += [Block(py, 1, py.read_text(encoding="utf-8")) for py in pys]

    if a.list:
        for b in jobs:
            print(b.where)
        print(f"共 {len(jobs)} 段（其中 {len(pys)} 个参考实现文件）")
        return 0

    failed, flaky = [], []
    par = max(1, a.jobs) > 1
    with cf.ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for b, (ok, msg) in zip(jobs, ex.map(lambda b: run(b.code, single_thread=par), jobs)):
            if not ok:
                failed.append((b, msg))
    if par and failed:
        # 并行时机器负载高，计时类断言和超时可能误报：失败的段落单独再跑一次
        again = []
        for b, msg in failed:
            ok, msg2 = run(b.code)
            if ok:
                flaky.append(b.where)
            else:
                again.append((b, msg2))
        failed = again
    failed = [(b.where, msg) for b, msg in failed]

    for w in warns:
        print(f"! {w}")
    if no_assert:
        print(f"! {len(no_assert)} 段 ```python 没有 assert，跑通了也验证不了结论：")
        for w in no_assert:
            print(f"  {w}")
    if flaky:
        print(f"! {len(flaky)} 段并行时失败、单独重跑通过（可能依赖计时或负载），检查断言是否太紧：")
        for w in flaky:
            print(f"  {w}")
    for e in errs:
        print(f"✗ {e}")
    for where, msg in failed:
        print(f"✗ {where}\n  " + msg.replace("\n", "\n  "))
    n_warn = len(warns) + len(no_assert) + len(flaky)
    print(f"运行 {len(jobs)} 段代码，失败 {len(failed)} 段；格式错误 {len(errs)} 个，警告 {n_warn} 个。")
    bad = len(failed) + len(errs) + (n_warn if a.strict else 0)
    return min(bad, 100)


if __name__ == "__main__":
    sys.exit(main())
