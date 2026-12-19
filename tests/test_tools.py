"""校验脚本的单元测试：用临时目录造出有缺陷的知识库，确认每类缺陷都能被查出来。只用标准库。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "skills" / "interview-coach" / "scripts"))

import check_docs  # noqa: E402
import check_facts  # noqa: E402
import check_terms  # noqa: E402
import run_snippets  # noqa: E402
import validate  # noqa: E402

GOOD_Q = """\
## core-demo-001 一道正常的题
- level: 1
- tags: [core]

<details><summary>答案</summary>

**一句话答案**：一句话。

**要点**：
- 一条要点。
- [正文 · 小节](README.md#1-小节)

**追问链**：
1. 追问？→ 回答要点。

</details>
"""

GOOD_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            '<defs><marker id="m"><path d="M0 0L1 1"/></marker></defs>'
            '<rect x="0" y="0" width="10" height="10" fill="#000"/>'
            '<path d="M0 0L5 5" marker-end="url(#m)"/><text x="1" y="1">t</text></svg>')


def write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


class MiniKB(unittest.TestCase):
    """造一个最小的知识库：一个通用层章节、空的方向和设计题。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "repo"
        r = self.root
        write(r, "kb/paths/core.json", json.dumps({"chapters": [
            {"domain": "runtime", "id": "core/01-demo", "title": "演示", "minutes": 60}]}))
        for t in ("training", "harness", "evaluation", "inference"):
            write(r, f"kb/paths/{t}.json", json.dumps({"chapters": []}))
        write(r, "kb/design/design.json", json.dumps({"chapters": []}))
        write(r, "kb/domains/runtime/demo/README.md", "# 演示\n\n> 预计 60 分钟 · [题目](questions.md)\n\n## 1 小节\n")
        self.qfile = write(r, "kb/domains/runtime/demo/questions.md", "# 题目\n\n" + GOOD_Q)
        validate._ANCHORS.clear()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def errors(self) -> list:
        return validate.run_all(self.root)[1]

    def assertCaught(self, needle: str):
        errs = self.errors()
        self.assertTrue(any(needle in e for e in errs), f"没查出「{needle}」：{errs}")
        return errs


class QuestionTest(MiniKB):
    def test_clean_kb_passes(self):
        self.assertEqual(self.errors(), [])

    def test_unfolded_answer_is_rejected(self):
        q = GOOD_Q.replace("<details><summary>答案</summary>\n\n", "").replace("\n</details>\n", "")
        self.qfile.write_text(q, encoding="utf-8")
        self.assertCaught("答案没有折叠")

    def test_details_needs_blank_lines(self):
        q = GOOD_Q.replace("<details><summary>答案</summary>\n\n", "<details><summary>答案</summary>\n")
        self.qfile.write_text(q, encoding="utf-8")
        self.assertCaught("各空一行")

    def test_empty_points(self):
        self.qfile.write_text(GOOD_Q.replace("- 一条要点。\n", ""), encoding="utf-8")
        self.assertCaught("要点为空")

    def test_chapter_home_is_not_a_review_section(self):
        self.qfile.write_text(GOOD_Q.replace("README.md#1-小节", "README.md"), encoding="utf-8")
        self.assertCaught("缺少复习链接")

    def test_empty_followups(self):
        self.qfile.write_text(GOOD_Q.replace("1. 追问？→ 回答要点。\n", ""), encoding="utf-8")
        self.assertCaught("追问链为空")

    def test_followup_without_arrow(self):
        self.qfile.write_text(GOOD_Q.replace("→ 回答要点。", "回答要点。"), encoding="utf-8")
        self.assertCaught("追问缺少 →")

    def test_duplicate_tags(self):
        self.qfile.write_text(GOOD_Q.replace("[core]", "[core, core]"), encoding="utf-8")
        self.assertCaught("tags 重复：core")

    def test_answer_too_long(self):
        self.qfile.write_text(GOOD_Q.replace("一句话。", "长" * 101), encoding="utf-8")
        self.assertCaught("超过 100 字")

    def test_duplicate_chapter_id(self):
        write(self.root, "kb/paths/core.json", json.dumps({"chapters": [
            {"domain": "runtime", "id": "core/01-demo", "title": "演示", "minutes": 60},
            {"domain": "runtime", "id": "core/01-demo", "title": "又一次", "minutes": 60}]}))
        self.assertCaught("章节 id 重复登记：core/01-demo")

    def test_unregistered_chapter_is_parsed(self):
        write(self.root, "kb/domains/runtime/orphan/README.md", "# 孤儿\n")
        write(self.root, "kb/domains/runtime/orphan/questions.md", GOOD_Q.replace("core-demo-001", "core-demo-002")
              .replace("[core]", "[core, core]"))
        errs = self.assertCaught("kb/domains/runtime/orphan 没有在对应的 json 里登记")
        self.assertTrue(any("orphan/questions.md" in e and "tags 重复" in e for e in errs), errs)

    def test_kb_errors_are_relative(self):
        write(self.root, "kb/paths/core.json", json.dumps({"chapters": [
            {"domain": "runtime", "id": "core/01-demo", "title": "演示", "minutes": 60},
            {"domain": "runtime", "id": "core/09-missing", "title": "缺", "minutes": 60}]}))
        errs = self.errors()
        self.assertTrue(errs)
        for e in errs:
            self.assertNotIn(str(self.tmp), e)
            self.assertNotIn(str(self.tmp.resolve()), e)


class LinkTest(MiniKB):
    def link_errors(self, body: str) -> list:
        write(self.root, "kb/domains/runtime/demo/README.md", "# 演示\n\n## 1 小节\n\n" + body + "\n")
        validate._ANCHORS.clear()
        return validate.check_links(self.root)

    def test_good_links(self):
        self.assertEqual(self.link_errors(
            "[a](#1-小节) [b](questions.md#core-demo-001-一道正常的题) [c](https://example.com) "
            "[d](questions.md \"标题\") [e](<questions.md>)\n\n[r]: questions.md\n"
            "<a href=\"questions.md\">x</a> `[code](nope.md)`\n\n```\n[x](nope.md)\n```"), [])

    def test_same_file_anchor(self):
        self.assertTrue(any("本文件" in e for e in self.link_errors("[x](#no-such)")))

    def test_local_material_outside_repository_is_rejected(self):
        write(self.tmp, "private.md", "# sample")
        errors = self.link_errors("[资料](../../../../../private.md)")
        self.assertTrue(any("仓库外" in e for e in errors), errors)
        self.assertNotIn("private.md", str(errors))

    def test_link_with_title(self):
        self.assertTrue(self.link_errors('[a](nope.md "t")'))

    def test_angle_bracket_link(self):
        self.assertTrue(self.link_errors("[a](<nope file.md>)"))

    def test_reference_definition(self):
        self.assertTrue(self.link_errors("[r]: nope.md"))

    def test_html_href_and_src(self):
        errs = self.link_errors('<a href="nope.md">x</a> <img src="nope.svg" alt="一张不存在的图片">')
        self.assertEqual(len(errs), 2, errs)

    def test_html_anchor_target(self):
        self.assertEqual(self.link_errors('<a id="here"></a>\n\n[x](#here)'), [])

    def test_duplicate_heading_slug(self):
        write(self.root, "kb/domains/runtime/demo/questions.md", "# Q\n\n## 重名\n\n## 重名\n")
        self.assertEqual(self.link_errors("[a](questions.md#重名-1)"), [])
        self.assertTrue(self.link_errors("[a](questions.md#重名-2)"))


class SvgTest(MiniKB):
    def add_svg(self, svg: str, ref: str = "![一张演示用的示意图，说明结构](assets/x.svg)"):
        write(self.root, "kb/domains/runtime/demo/assets/x.svg", svg)
        write(self.root, "kb/domains/runtime/demo/README.md", "# 演示\n\n## 1 小节\n\n" + ref + "\n")
        return validate.check_svgs(self.root)

    def test_good_svg(self):
        self.assertEqual(self.add_svg(GOOD_SVG), [])

    def test_img_src_counts_as_reference(self):
        self.assertEqual(self.add_svg(GOOD_SVG, '<img src="assets/x.svg" alt="一张演示用的示意图，说明结构">'), [])

    def test_unreferenced(self):
        self.assertTrue(any("没有被任何文档引用" in e for e in self.add_svg(GOOD_SVG, "无引用")))

    def test_short_alt(self):
        self.assertTrue(any("替代文字" in e for e in self.add_svg(GOOD_SVG, "![图](assets/x.svg)")))

    def bad(self, inner: str):
        svg = GOOD_SVG.replace("</svg>", inner + "</svg>")
        probs = validate.svg_problems(svg)
        self.assertTrue(probs, f"没查出：{inner}")
        return probs

    def test_blocklist_cases(self):
        self.bad("<script>alert(1)</script>")
        self.bad('<a href="javascript:alert(1)"><text>x</text></a>')
        self.bad("<style>rect{fill:url(https://evil.example/x)}</style>")
        self.bad("<foreignObject><div/></foreignObject>")
        self.bad('<rect onclick="x()" width="1" height="1"/>')
        self.bad('<image href="https://example.com/a.png"/>')
        self.bad('<use href="other.svg#a"/>')
        self.bad('<rect fill="url(https://example.com/p)" width="1" height="1"/>')
        self.bad('<rect style="fill:url(other.svg#p)" width="1" height="1"/>')
        self.bad('<use xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="data:image/svg+xml,x"/>')

    def test_fragment_use_is_allowed(self):
        self.assertEqual(validate.svg_problems(GOOD_SVG.replace("</svg>", '<use href="#m"/></svg>')), [])

    def test_doctype_and_missing_viewbox(self):
        self.assertTrue(validate.svg_problems('<!DOCTYPE svg [<!ENTITY a "b">]><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"/>'))
        self.assertTrue(validate.svg_problems('<svg xmlns="http://www.w3.org/2000/svg"/>'))
        self.assertTrue(validate.svg_problems("<svg"))


class DocsTest(MiniKB):
    def test_project_index_and_peers(self):
        folder = self.root / 'kb/practice'
        index = write(folder, 'README.md', '[A](tools/a.md)')
        def article(name):
            return write(folder, f'tools/{name}.md',
                         f'![任务流程](assets/{name}.svg) [原理](../../domains/runtime/demo/README.md) '
                         '[配套题](../../domains/runtime/demo/questions.md#core-demo-001-一道正常的题) '
                         '[文档](https://example.org/docs)')
        article('a')
        self.assertEqual(check_docs.check_projects(folder), [])
        compare = write(folder, 'tools/README.md', '[A](a.md)')
        self.assertIn('不足两个项目', ' '.join(check_docs.check_projects(folder)))
        project = article('b')
        index.write_text('[对比](tools/README.md) [A](tools/a.md)')
        self.assertIn('对比页未链接 b.md', ' '.join(check_docs.check_projects(folder)))
        compare.write_text('[A](a.md) [B](b.md)')
        self.assertEqual(check_docs.check_projects(folder), ['项目索引未直接链接 tools/b.md'])
        index.write_text(index.read_text() + ' [B](tools/b.md)')
        self.assertEqual(check_docs.check_projects(folder), [])
        project.write_text(project.read_text().replace('#core-demo-001-一道正常的题', ''))
        self.assertIn('缺少直达具体知识题', ' '.join(check_docs.check_projects(folder)))
        project = article('b')
        project.write_text(project.read_text() + ' [源码](https://github.com/org/repo/blob/main/src.py)')
        self.assertIn('未锁定完整提交', ' '.join(check_docs.check_projects(folder)))

    def test_navigation_requires_the_matching_exercises(self):
        chapter = '../domains/runtime/demo/'
        write(self.root, 'kb/overview.md', '[执行](domains/runtime/demo/README.md)')
        index = write(self.root, 'kb/paths/core.md', f'[演示]({chapter}README.md)')
        kb = check_docs.load_kb(self.root)
        for dest, number, expected in [('other', 1, '缺少题目入口'), ('demo', 3, '应标明 1 题')]:
            with self.subTest(dest=dest, number=number):
                index.write_text(f'[演示]({chapter}README.md) [{number} 题](../domains/runtime/{dest}/questions.md)', encoding='utf-8')
                self.assertIn(expected, ' '.join(check_docs.check_navigation(kb)))
        index.write_text(f'[演示]({chapter}README.md) [1 题]({chapter}questions.md)', encoding='utf-8')
        self.assertEqual(check_docs.check_navigation(kb), [])

    def test_design_chapters_counted(self):
        write(self.root, "kb/design/design.json", json.dumps({"chapters": [
            {"id": "design/01-x", "title": "设计", "minutes": 45, "tags": ["harness"]}]}))
        write(self.root, "kb/design/01-x/README.md", "# 设计\n\n> 限时 45 分钟\n")
        write(self.root, "kb/design/01-x/questions.md", GOOD_Q.replace("core-demo-001", "design-x-001"))
        kb = check_docs.load_kb(self.root)
        self.assertIn("design/01-x", kb.chapters)
        self.assertEqual(check_docs.questions_by_layer(kb)["design"], 1)

    def test_roadmap_tables(self):
        kb = check_docs.load_kb(self.root)
        chs = list(kb.chapters.values())
        by = check_docs.questions_by_layer(kb)
        ok = "| 部分 | 数量 | 题数 |\n|---|---|---|\n| 通用层 | 1 章 | 1 |\n"
        self.assertEqual(check_docs.check_roadmap(ok, chs, by), [])
        bad = ok.replace("| 1 |", "| 5 |")
        self.assertTrue(check_docs.check_roadmap(bad, chs, by))


class FactsTermsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_facts_across_wrapped_lines(self):
        md = write(self.tmp, "kb/a.md", "一段话说 H100 的\n带宽是 3.2 TB/s。\n")
        errs = check_facts.check([md], self.tmp)
        self.assertTrue(any("kb/a.md:2" in e for e in errs), errs)

    def test_facts_do_not_cross_list_items_or_code(self):
        md = write(self.tmp, "kb/a.md", "- H100 很快\n- 另一张卡 2.0 TB/s\n\n```\nH100 9 TB/s\n```\n")
        self.assertEqual(check_facts.check([md], self.tmp), [])

    def test_terms_scan_github_and_contributing(self):
        write(self.tmp, ".github/ISSUE_TEMPLATE/a.md", "请写判定器的名字\n")
        write(self.tmp, "CONTRIBUTING.md", "## 术语\n\n| 评分器 | 判定器 |\n\n## 其他\n\n编排者\n")
        write(self.tmp, ".review/x.md", "判定器\n")
        errs = check_terms.check(self.tmp)
        self.assertEqual(len(errs), 2, errs)
        self.assertTrue(any(e.startswith(".github/") for e in errs))
        self.assertTrue(any(e.startswith("CONTRIBUTING.md:7") for e in errs))


class SnippetTest(unittest.TestCase):
    def parse(self, text: str):
        return run_snippets.parse(Path("x.md"), textwrap.dedent(text))

    def test_fences(self):
        blocks, errs, warns = self.parse("""\
            ```python
            assert 1
            ```

            ```python no-run
            boom(
            ```

            ````markdown
            ```python
            nested()
            ```
            ````

            ```py
            x = 1
            ```

            ```Python
            y = 1
            ```

            ~~~python
            assert 2
            ~~~
            """)
        self.assertEqual([b.code for b in blocks], ["assert 1", "assert 2"])
        self.assertEqual(errs, [])
        self.assertEqual(len(warns), 2, warns)

    def test_inline_triple_backticks_are_not_fences(self):
        blocks, errs, _ = self.parse("标成 ```` ```python ```` 的代码块\n")
        self.assertEqual((blocks, errs), ([], []))

    def test_unterminated(self):
        _, errs, _ = self.parse("```python\nassert 1\n")
        self.assertTrue(errs and "没有结束标记" in errs[0])

    def test_has_assert(self):
        self.assertTrue(run_snippets.has_assert("def f():\n    assert 1\n"))
        self.assertFalse(run_snippets.has_assert("print('assert')\n"))

    def test_run_isolated(self):
        ok, msg = run_snippets.run("import sys, os\nassert '' not in sys.path\n"
                                   "assert os.getcwd() not in sys.path\nassert __name__ == '__main__'\n")
        self.assertTrue(ok, msg)
        ok, msg = run_snippets.run("assert 1 == 2, 'boom'\n")
        self.assertFalse(ok)
        self.assertIn("boom", msg)


class HookTest(unittest.TestCase):
    """隐私钩子：不区分大小写，提交说明和作者也查。"""

    @unittest.skipUnless(shutil.which("git"), "需要 git")
    def test_privacy_hooks(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
                   "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                   "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}

            def sh(*args, **kw):
                return subprocess.run(args, cwd=tmp, env={**env, **kw}, capture_output=True, text=True)
            sh("git", "init", "-q")
            shutil.copytree(ROOT / "tools" / "hooks", tmp / "tools" / "hooks")
            (tmp / ".privacy-words.txt").write_text("# 注释\nSecretCo\n", encoding="utf-8")
            (tmp / "a.txt").write_text("hello secretco\n", encoding="utf-8")
            sh("git", "add", "a.txt")
            self.assertEqual(sh("sh", "tools/hooks/pre-commit").returncode, 1)
            (tmp / "a.txt").write_text("hello\n", encoding="utf-8")
            sh("git", "add", "a.txt")
            self.assertEqual(sh("sh", "tools/hooks/pre-commit").returncode, 0)
            msg = tmp / "msg"
            msg.write_text("fix for SECRETCO\n", encoding="utf-8")
            self.assertEqual(sh("sh", "tools/hooks/commit-msg", str(msg)).returncode, 1)
            msg.write_text("# SecretCo 在注释里不算\nclean\n", encoding="utf-8")
            self.assertEqual(sh("sh", "tools/hooks/commit-msg", str(msg)).returncode, 0)
            self.assertEqual(sh("sh", "tools/hooks/commit-msg", str(msg),
                                GIT_AUTHOR_NAME="secretco-dev").returncode, 1)
            sh("git", "commit", "-q", "-m", "body mentions secretco")
            self.assertEqual(sh("sh", "tools/hooks/pre-commit", "--all").returncode, 1)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
