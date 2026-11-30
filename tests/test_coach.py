import contextlib
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "interview-coach" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

import coach  # noqa: E402
import validate  # noqa: E402
from kb import KB, parse_questions  # noqa: E402

D = dt.date(2026, 12, 1)  # 周二


def run(*argv) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coach.main(list(argv))
    return buf.getvalue()


def run_json(*argv):
    return json.loads(run(*argv, "--json"))


class ScheduleTest(unittest.TestCase):
    def test_zero_next_day(self):
        it = coach.schedule({}, 0, D, None)
        self.assertEqual(it["due"], "2026-12-02")
        self.assertEqual(it["streak"], 0)

    def test_one_three_days(self):
        self.assertEqual(coach.schedule({}, 1, D, None)["due"], "2026-12-04")

    def test_two_doubles_then_weekly_then_retire(self):
        it, day, intervals = {}, D, []
        for _ in range(4):
            it = coach.schedule(it, 2, day, None)
            if it["retired"]:
                break
            intervals.append(it["interval"])
            day = dt.date.fromisoformat(it["due"])
        self.assertEqual(intervals, [2, 4, 7])
        self.assertTrue(it["retired"])
        self.assertIsNone(it["due"])

    def test_failure_resets_streak(self):
        it = coach.schedule({}, 2, D, None)
        it = coach.schedule(it, 2, D, None)
        it = coach.schedule(it, 1, D, None)
        self.assertEqual(it["streak"], 0)
        self.assertEqual(it["interval"], 3)

    def test_capped_before_interview(self):
        it = {"interval": 30, "streak": 1}
        it = coach.schedule(it, 2, D, "2026-12-10")
        self.assertEqual(it["due"], "2026-12-09")

    def test_same_day_repeat_does_not_advance(self):
        # 同一天连记 4 次 2 分，不能因此退出复习
        it = {}
        for _ in range(4):
            it = coach.schedule(it, 2, D, None)
        self.assertFalse(it["retired"])
        self.assertEqual((it["streak"], it["due"], it["reps"]), (1, "2026-12-03", 4))

    def test_same_day_lower_score_still_applies(self):
        it = coach.schedule({}, 2, D, None)
        it = coach.schedule(it, 0, D, None)
        self.assertEqual((it["streak"], it["last_score"], it["due"]), (0, 0, "2026-12-02"))
        # 当天 0 分后又答到 1 分：比当天已记的高，不改排期
        again = coach.schedule(it, 1, D, None)
        self.assertEqual((again["last_score"], again["due"]), (0, "2026-12-02"))

    def test_next_day_counts_again(self):
        it = coach.schedule({}, 2, D, None)
        it = coach.schedule(it, 2, D + dt.timedelta(days=2), None)
        self.assertEqual((it["streak"], it["interval"]), (2, 4))

    def test_old_item_without_last_field(self):
        # 旧版 state.json 里的条目可能没有 last 字段，按普通作答处理
        it = coach.schedule({"reps": 3, "streak": 2, "interval": 4, "last_score": 2}, 2, D, None)
        self.assertEqual((it["streak"], it["interval"]), (3, 7))

    def test_assisted_caps_at_one(self):
        it = coach.schedule({"streak": 2, "interval": 4, "reps": 2, "last_score": 2,
                             "last": "2026-11-20"}, 2, D, None, assisted=True)
        self.assertEqual((it["last_score"], it["streak"], it["interval"]), (1, 0, 3))

    def test_due_reason(self):
        day = dt.date(2026, 12, 6)
        self.assertEqual(coach.due_reason({"due": "2026-12-06"}, day), "新题，第一次练")
        r = coach.due_reason({"due": "2026-12-02", "reps": 2, "last_score": 1, "assisted": True}, day)
        self.assertEqual(r, "上次 1 分；上次靠提示答出；已逾期 4 天")
        r = coach.due_reason({"due": "2026-12-06", "reps": 1, "last_score": 0, "priority": True}, day)
        self.assertTrue(r.startswith("真实面试被问到"))


class ParseTest(unittest.TestCase):
    def test_parse_fields_and_sections(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "q.md"
            p.write_text(
                "# t\n\n## core-x-001 标题一\n- level: 2\n- tags: [core, harness]\n\n"
                "**一句话答案**：答案一。\n\n**要点**：\n- a\n\n**追问链**：\n1. 追问\n\n"
                "```\n## core-x-999 代码块里的不算\n```\n"
                "## core-x-002 标题二\n- level: 1\n- tags: [core]\n\n**一句话答案**：答案二\n",
                encoding="utf-8")
            qs, errs = parse_questions(p)
            self.assertEqual(errs, [])
            self.assertEqual([q.id for q in qs], ["core-x-001", "core-x-002"])
            self.assertEqual(qs[0].level, 2)
            self.assertEqual(qs[0].tags, ["core", "harness"])
            self.assertEqual(qs[0].answer, "答案一。")
            self.assertIn("追问", qs[0].followups)


class RepoTest(unittest.TestCase):
    def test_repo_validates(self):
        kb = KB(ROOT)
        errs = kb.errors + validate.check_questions(kb) + validate.check_links() + validate.check_scores() + validate.check_skills()
        self.assertEqual(errs, [])


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["AIKB_HOME"] = self.tmp.name
        os.environ.pop("AIKB_KB", None)

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("AIKB_HOME", None)

    def init(self, *extra):
        run("init", "--tracks", "training,harness", "--daily-minutes", "180",
            "--start", D.isoformat(), "--interview", "2027-01-20", *extra)

    def test_plan_order_and_rest_days(self):
        self.init("--weak", "core/12-rl-basics", "--skip", "core/01-llm-foundations")
        plan = run_json("plan", "--date", D.isoformat())["plan"]
        ids = [p["chapter"] for p in plan]
        self.assertNotIn("core/01-llm-foundations", ids)
        # 前置章节排在其他通用章节之前
        self.assertLess(ids.index("core/11-post-training-basics"), ids.index("core/06-memory"))
        # 通用层在垂类之前；主方向先出现
        first_track = next(i for i, c in enumerate(ids) if not c.startswith("core/"))
        self.assertTrue(all(c.startswith("core/") for c in ids[:first_track]))
        self.assertTrue(ids[first_track].startswith("training/"))
        rl = next(p for p in plan if p["chapter"] == "core/12-rl-basics")
        # 弱项按章节时长的 1.5 倍排；时长从 core.json 读
        base = KB(ROOT).chapters["core/12-rl-basics"].minutes
        self.assertEqual(rl["minutes"], int(base * 1.5))
        for p in plan:
            for key in ("start", "end"):
                self.assertNotEqual(dt.date.fromisoformat(p[key]).weekday(), 6)

    def test_plan_warns_when_too_late(self):
        run("init", "--tracks", "training,harness,evaluation,inference", "--daily-minutes", "60",
            "--start", D.isoformat(), "--interview", "2026-12-20")
        res = run_json("plan", "--date", D.isoformat())
        self.assertTrue(res["warnings"])

    def test_full_flow(self):
        self.init()
        run("plan", "--date", D.isoformat())
        today = run_json("today", "--date", D.isoformat())
        self.assertTrue(today["new"])
        self.assertEqual(today["reviews"], [])
        self.assertIsNotNone(today["coding"])

        out = run("learned", "core/02-agent-architecture", "--date", D.isoformat())
        n = len(KB(ROOT).chapters["core/02-agent-architecture"].questions)
        self.assertIn(f"{n} 道新题", out)
        nxt = run_json("next", "--date", D.isoformat())["next"]
        self.assertEqual(nxt["id"], "core-agent-001")
        self.assertNotIn("answer", nxt)

        run("record", "core-agent-001", "0", "--date", D.isoformat())
        run("record", "core-agent-002", "1", "--date", D.isoformat())
        run("record", "core-agent-003", "2", "--date", D.isoformat())
        state = json.loads((Path(self.tmp.name) / "state.json").read_text())
        self.assertEqual(state["items"]["core-agent-001"]["due"], "2026-12-02")
        self.assertEqual(state["items"]["core-agent-002"]["due"], "2026-12-04")
        self.assertEqual(state["items"]["core-agent-003"]["due"], "2026-12-03")
        log = (Path(self.tmp.name) / "log.jsonl").read_text().splitlines()
        self.assertEqual(len(log), 3)

        later = run_json("today", "--date", "2026-12-02")
        ids = [r["id"] for r in later["reviews"]]
        self.assertIn("core-agent-001", ids)
        self.assertNotIn("core-agent-002", ids)
        # 没练过的新题和 0 分题在前面
        self.assertEqual(later["reviews"][0]["id"], "core-agent-001")

        stats = run_json("stats", "--date", "2026-12-02")
        ch = next(c for c in stats["chapters"] if c["chapter"] == "core/02-agent-architecture")
        self.assertEqual((ch["tried"], ch["solid"], ch["weak"]), (3, 1, 1))

    def test_record_same_day_and_assisted(self):
        self.init()
        for _ in range(4):
            out = run("record", "core-agent-001", "2", "--date", D.isoformat())
        self.assertIn("今天已练过", out)
        state = json.loads((Path(self.tmp.name) / "state.json").read_text())
        it = state["items"]["core-agent-001"]
        self.assertFalse(it["retired"])
        self.assertEqual(it["streak"], 1)
        out = run("record", "core-agent-002", "2", "--assisted", "--date", D.isoformat())
        self.assertIn("记 1 分", out)
        self.assertIn("有提示", out)
        state = json.loads((Path(self.tmp.name) / "state.json").read_text())
        self.assertTrue(state["items"]["core-agent-002"]["assisted"])
        log = [json.loads(x) for x in (Path(self.tmp.name) / "log.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), 5)
        self.assertEqual(log[-1]["score"], 1)
        self.assertTrue(log[-1]["assisted"])
        # 下次复习时理由里写明上次靠提示；独立答对后标记清掉
        nxt = run_json("next", "--date", "2026-12-04")["next"]
        self.assertEqual(nxt["id"], "core-agent-002")
        self.assertIn("上次靠提示答出", nxt["reason"])
        run("record", "core-agent-002", "2", "--date", "2026-12-04")
        state = json.loads((Path(self.tmp.name) / "state.json").read_text())
        self.assertNotIn("assisted", state["items"]["core-agent-002"])
        reviews = run_json("today", "--date", "2026-12-06")["reviews"]
        self.assertTrue(all(r["reason"] for r in reviews))

    def test_debrief_priority(self):
        self.init()
        run("debrief", "--text", "讲讲 MoE 路由", "--score", "0", "--company", "某公司",
            "--date", D.isoformat())
        run("learned", "core/02-agent-architecture", "--date", D.isoformat())
        today = run_json("today", "--date", "2026-12-02")
        self.assertEqual(today["reviews"][0]["id"], "custom-001")
        self.assertTrue(today["reviews"][0]["priority"])

    def test_rest_day_has_no_new(self):
        self.init()
        run("plan", "--date", D.isoformat())
        sunday = run_json("today", "--date", "2026-12-06")
        self.assertTrue(sunday["rest_day"])
        self.assertEqual(sunday["new"], [])
        self.assertIsNotNone(sunday["mock"])

    def test_mock_prefers_track(self):
        self.init()
        qs = run_json("mock", "--track", "training", "-n", "4")["questions"]
        self.assertEqual(len(qs), 4)
        self.assertTrue(qs[0]["id"].startswith("train-"))

    def test_design_in_plan_and_mock(self):
        self.init()
        plan = run_json("plan", "--date", D.isoformat())["plan"]
        ids = [p["chapter"] for p in plan]
        designs = [c for c in ids if c.startswith("design/")]
        # 只排和所选方向（training、harness）相关的设计题，并且排在最后
        self.assertIn("design/01-enterprise-kb-qa", designs)
        kb = KB(ROOT)
        for c in designs:
            self.assertTrue({"training", "harness"} & set(kb.chapters[c].tags), c)
        expected = {c for c in kb.design_order if {"training", "harness"} & set(kb.chapters[c].tags)}
        self.assertEqual(set(designs), expected)
        self.assertTrue(all(c.startswith("design/") for c in ids[ids.index(designs[0]):]))
        res = run_json("mock", "--design", "--track", "harness")
        self.assertTrue(res["design"]["chapter"].startswith("design/"))
        self.assertTrue(res["design"]["questions"])

    def test_design_suggested_on_rest_day(self):
        self.init()
        run("plan", "--date", D.isoformat())
        run("learned", "design/01-enterprise-kb-qa", "--date", D.isoformat())
        sunday = run_json("today", "--date", "2026-12-06")
        self.assertEqual(sunday["design"]["chapter"], "design/01-enterprise-kb-qa")

    def test_schema_version(self):
        self.init()
        run("plan", "--date", D.isoformat())
        f = Path(self.tmp.name) / "state.json"
        st = json.loads(f.read_text())
        self.assertEqual(st["schema"], coach.SCHEMA)
        st["schema"] = coach.SCHEMA + 1
        f.write_text(json.dumps(st))
        with self.assertRaises(SystemExit):
            run("today", "--date", D.isoformat())

    def test_bad_inputs(self):
        with self.assertRaises(SystemExit):
            run("init", "--tracks", "nope", "--daily-minutes", "100")
        self.init()
        with self.assertRaises(SystemExit):
            run("record", "core-agent-001", "3")
        with self.assertRaises(SystemExit):
            run("record", "no-such-001", "1")


class ReportTest(unittest.TestCase):
    """mock-report、stats 薄弱章节、export 周报。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        os.environ["AIKB_HOME"] = self.tmp.name
        os.environ.pop("AIKB_KB", None)
        run("init", "--tracks", "training,harness", "--daily-minutes", "180",
            "--start", D.isoformat(), "--interview", "2027-01-20")
        run("learned", "core/02-agent-architecture", "core/12-rl-basics", "--date", D.isoformat())

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("AIKB_HOME", None)

    def rec(self, qid, score, date, *extra):
        run("record", qid, str(score), "--date", date, *extra)

    def test_mock_report_sessions_and_compare(self):
        self.assertIsNone(run_json("mock-report", "--date", D.isoformat())["report"])
        # 第一场：没带 --session，按日期分；同一题记两次取最后一次
        self.rec("core-agent-002", 0, "2026-12-01", "--source", "mock", "--note", "没讲代价")
        self.rec("core-agent-002", 1, "2026-12-01", "--source", "mock", "--note", "讲了一半")
        self.rec("core-rl-002", 0, "2026-12-01", "--source", "mock")
        self.rec("core-agent-001", 2, "2026-12-01")  # 日常练习不算进模拟
        # mock 给出的场次标识：同一天第二场带后缀
        self.assertEqual(run_json("mock", "-n", "2", "--date", "2026-12-01")["session"], "2026-12-01-2")
        self.assertEqual(run_json("mock", "-n", "2", "--date", "2026-12-06")["session"], "2026-12-06")
        self.rec("core-agent-002", 2, "2026-12-06", "--source", "mock", "--session", "s2")
        self.rec("core-rl-002", 1, "2026-12-06", "--source", "mock", "--session", "s2", "--note", "推导卡住")
        self.rec("core-rl-003", 0, "2026-12-06", "--source", "mock", "--session", "s2")

        first = run_json("mock-report", "--session", "2026-12-01")
        r = first["report"]
        self.assertEqual([q["id"] for q in r["questions"]], ["core-agent-002", "core-rl-002"])
        self.assertEqual(r["questions"][0]["score"], 1)
        self.assertEqual(r["questions"][0]["note"], "讲了一半")
        self.assertIsNone(first["previous"])

        res = run_json("mock-report", "--date", "2026-12-07")  # 默认取最近一场
        r = res["report"]
        self.assertEqual(r["session"], "s2")
        self.assertEqual((r["total"], r["max"], r["avg"]), (3, 6, 1.0))
        self.assertEqual(r["questions"][1]["chapter"], "core/12-rl-basics")
        self.assertEqual(r["questions"][1]["note"], "推导卡住")
        ch = {c["chapter"]: c for c in r["by_chapter"]}
        self.assertEqual((ch["core/12-rl-basics"]["n"], ch["core/12-rl-basics"]["avg"]), (2, 0.5))
        self.assertEqual(sum(x["n"] for x in r["by_level"]), 3)
        prev = res["previous"]
        self.assertEqual(prev["session"], "2026-12-01")
        self.assertEqual(prev["avg_delta"], 0.5)
        self.assertIn({"id": "core-agent-002", "before": 1, "after": 2}, prev["same_questions"])

        text = run("mock-report", "--session", "s2")
        self.assertIn("| 1 | core-agent-002 |", text)
        self.assertIn("和上一场 2026-12-01", text)
        self.assertEqual(len(run_json("mock-report", "--list")["sessions"]), 2)
        with self.assertRaises(SystemExit):
            run("mock-report", "--session", "nope")

    def test_stats_weak_chapters(self):
        # agent 章：3 题全 0 分；rl 章：练了 2 题，都 2 分
        for q in ("core-agent-001", "core-agent-002", "core-agent-003"):
            self.rec(q, 0, "2026-12-01")
        self.rec("core-rl-001", 2, "2026-12-01")
        self.rec("core-rl-002", 2, "2026-12-01")
        st = run_json("stats", "--date", "2026-12-01")
        # 已有字段都在
        for k in ("chapters", "practice_days", "streak", "due_today", "weakest"):
            self.assertIn(k, st)
        weak = st["weak_chapters"]
        self.assertEqual([w["chapter"] for w in weak], ["core/02-agent-architecture", "core/12-rl-basics"])
        w = weak[0]
        kb = KB(ROOT)
        n = len(kb.chapters["core/02-agent-architecture"].questions)
        # 40×零分率 1 + 20×未覆盖 (n-3)/n + 0 + 20×到期 (n-3)/n：0 分题排到明天，其余新题今天到期
        self.assertAlmostEqual(w["score"], round(40 + 40 * (n - 3) / n, 1))
        self.assertEqual(w["overdue"], n - 3)
        self.assertEqual(w["zero_rate"], 1.0)
        self.assertEqual(w["first"][0], "core-agent-001")
        self.assertLessEqual(len(w["first"]), 3)
        # 没学没练的章节不参与，chapters[].weakness 为 null
        chs = {c["chapter"]: c for c in st["chapters"]}
        self.assertEqual(chs["core/02-agent-architecture"]["weakness"], w["score"])
        self.assertIsNone(chs["core/06-memory"]["weakness"])
        self.assertIn("最该补的章节", run("stats", "--date", "2026-12-01"))

        # 退步：rl 章前两次 2 分，后两次 0 分，趋势为负、分数上升
        before = weak[1]["score"]
        self.rec("core-rl-001", 0, "2026-12-03")
        self.rec("core-rl-002", 0, "2026-12-03")
        rl = next(x for x in run_json("stats", "--date", "2026-12-03")["weak_chapters"]
                  if x["chapter"] == "core/12-rl-basics")
        self.assertEqual(rl["trend"], -2.0)
        self.assertGreater(rl["score"], before)

    def test_export_week(self):
        self.rec("core-agent-001", 0, "2026-12-01")
        self.rec("core-agent-002", 2, "2026-12-02", "--source", "mock")
        self.rec("core-agent-003", 1, "2026-12-06")
        self.rec("core-agent-004", 2, "2026-12-08")  # 下一周，不算
        run("debrief", "--text", "讲讲 MoE", "--score", "0", "--date", "2026-12-03")
        res = run_json("export", "--week", "2026-12-03", "--date", "2026-12-10")
        self.assertEqual((res["week_start"], res["week_end"]), ("2026-11-30", "2026-12-06"))
        self.assertEqual(res["practice_days"], 4)
        self.assertEqual(res["answers"], 4)
        self.assertEqual(res["scores"], {"0": 2, "1": 1, "2": 1})
        self.assertEqual(res["interview_records"], 1)
        self.assertEqual(res["mock_sessions"], 1)
        self.assertEqual({x["chapter"] for x in res["learned"]},
                         {"core/02-agent-architecture", "core/12-rl-basics"})
        self.assertTrue(res["weak_chapters"])
        self.assertEqual(res["next_week"]["start"], "2026-12-07")
        md = res["markdown"]
        self.assertTrue(md.startswith("# 学习周报 2026-11-30 至 2026-12-06"))
        for sec in ("## 新学章节", "## 薄弱章节", "## 下周"):
            self.assertIn(sec, md)
        # 不写日期：按 --date 所在周
        self.assertEqual(run_json("export", "--week", "--date", "2026-12-09")["week_start"], "2026-12-07")
        self.assertEqual(run_json("export", "--date", "2026-12-09")["week_start"], "2026-12-07")
        # --out 写到指定文件；不允许写进仓库
        dest = self.home / "out" / "week.md"
        dest.parent.mkdir()
        self.assertIn("周报已写入", run("export", "--week", "2026-12-03", "--out", str(dest)))
        self.assertIn("## 薄弱章节", dest.read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            run("export", "--out", str(ROOT / "weekly.md"))
        self.assertFalse((ROOT / "weekly.md").exists())

    def test_old_state_and_log_compatible(self):
        # 旧数据：state.json 没有 schema 字段，log 没有 session 字段
        (self.home / "state.json").write_text(json.dumps({
            "learned": {"core/02-agent-architecture": "2026-12-01"},
            "items": {"core-agent-001": {"due": "2026-12-02", "interval": 1, "streak": 0, "reps": 1,
                                         "last_score": 0, "last": "2026-12-01"}}}), encoding="utf-8")
        (self.home / "log.jsonl").write_text(
            json.dumps({"date": "2026-12-01", "qid": "core-agent-001", "score": 0, "source": "mock",
                        "note": ""}) + "\n", encoding="utf-8")
        st = run_json("stats", "--date", "2026-12-02")
        self.assertEqual(st["weak_chapters"][0]["chapter"], "core/02-agent-architecture")
        self.assertEqual(run_json("mock-report", "--date", "2026-12-02")["report"]["session"], "2026-12-01")
        self.assertEqual(run_json("export", "--date", "2026-12-02")["answers"], 1)

if __name__ == "__main__":
    unittest.main()
