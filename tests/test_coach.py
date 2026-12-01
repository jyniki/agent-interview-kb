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


def att(date, score, source="drill", **kw):
    return {"type": "attempt", "date": date, "qid": "q", "score": score, "source": source, **kw}


def play(*events, interview=None):
    """在一道题上依次应用作答，返回最终状态。"""
    it = coach.Item("q", due=D)
    iv = dt.date.fromisoformat(interview) if interview else None
    for e in events:
        coach.apply_attempt(it, e, iv)
    return it


class ScheduleTest(unittest.TestCase):
    def test_zero_next_day(self):
        it = play(att("2026-12-01", 0))
        self.assertEqual((it.due, it.streak), (dt.date(2026, 12, 2), 0))

    def test_one_three_days(self):
        self.assertEqual(play(att("2026-12-01", 1)).due, dt.date(2026, 12, 4))

    def test_two_doubles_then_weekly_then_retire(self):
        it, day, intervals = coach.Item("q", due=D), D, []
        for _ in range(4):
            coach.apply_attempt(it, att(day.isoformat(), 2), None)
            if it.retired:
                break
            intervals.append(it.interval)
            day = it.due
        self.assertEqual(intervals, [2, 4, 7])
        self.assertTrue(it.retired)
        self.assertIsNone(it.due)

    def test_failure_resets_streak(self):
        it = play(att("2026-12-01", 2), att("2026-12-03", 2), att("2026-12-07", 1))
        self.assertEqual((it.streak, it.interval), (0, 3))

    def test_capped_before_interview(self):
        it = play(att("2026-12-01", 2), att("2026-12-03", 2), att("2026-12-07", 2), interview="2026-12-10")
        self.assertEqual(it.due, dt.date(2026, 12, 9))

    def test_same_day_repeat_does_not_advance(self):
        it = play(*[att("2026-12-01", 2)] * 4)
        self.assertFalse(it.retired)
        self.assertEqual((it.streak, it.due, it.reps), (1, dt.date(2026, 12, 3), 4))

    def test_same_day_lower_score_applies_then_higher_does_not(self):
        it = play(att("2026-12-01", 2), att("2026-12-01", 0), att("2026-12-01", 1))
        self.assertEqual((it.streak, it.last_score, it.due), (0, 0, dt.date(2026, 12, 2)))

    def test_assisted_caps_at_one(self):
        it = play(att("2026-12-01", 2), att("2026-12-03", 2), att("2026-12-07", 2, assisted=True))
        self.assertEqual((it.last_score, it.streak, it.interval, it.assisted), (1, 0, 3, True))
        it = play(att("2026-12-01", 2, assisted=True), att("2026-12-04", 2))
        self.assertFalse(it.assisted)

    def test_interview_priority_until_two_in_practice(self):
        it = play(att("2026-12-01", 2, "interview"))
        self.assertTrue(it.priority)
        self.assertEqual(it.due, dt.date(2026, 12, 2))  # 面试题答得再好也第二天复习
        it = play(att("2026-12-01", 0, "interview"), att("2026-12-02", 1))
        self.assertTrue(it.priority)
        it = play(att("2026-12-01", 0, "interview"), att("2026-12-02", 2))
        self.assertFalse(it.priority)

    def test_replay_orders_by_date(self):
        # 补记更早日期的作答：按日期重放，和按时间顺序记的结果一样
        kb = KB(ROOT)
        late = [att("2026-12-03", 2) | {"qid": "core-agent-001"}, att("2026-12-01", 2) | {"qid": "core-agent-001"}]
        st = coach.replay(kb, late, None)
        it = st.items["core-agent-001"]
        self.assertEqual((it.streak, it.interval, it.due), (2, 4, dt.date(2026, 12, 7)))

    def test_due_reason(self):
        day = dt.date(2026, 12, 6)
        self.assertEqual(coach.due_reason(coach.Item("q", due=day), day), "新题，第一次练")
        it = play(att("2026-11-30", 2, assisted=True))
        self.assertEqual(coach.due_reason(it, day), "上次 1 分；上次靠提示答出；已逾期 3 天")
        it = play(att("2026-12-05", 0, "interview"))
        self.assertTrue(coach.due_reason(it, day).startswith("真实面试被问到"))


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
        errs = kb.errors + validate.check_questions(kb) + validate.check_links() + validate.check_scores() + validate.check_skills() + validate.check_svgs()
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
        self.assertEqual(res["order"], "priority")

    def test_plan_puts_high_weight_primary_before_interview(self):
        # 每天 90 分钟、面试 6 周后，默认顺序会把 training 全排到面试之后
        run("init", "--tracks", "training,evaluation", "--daily-minutes", "90", "--start", D.isoformat(),
            "--interview", "2027-01-15", "--weak", "core/12-rl-basics")
        res = run_json("plan", "--date", D.isoformat())
        self.assertEqual(res["order"], "priority")
        before = [p["chapter"] for p in res["plan"] if p["end"] < "2027-01-15"]
        kb = KB(ROOT)
        top = [c for c in kb.tracks["training"]["chapter_ids"] if kb.chapters[c].weight >= 3]
        self.assertIn(top[0], before)                       # 主方向最高频的章节排进了面试前
        for c in kb.tracks["training"]["prerequisites"]:
            self.assertIn(c, before)                        # 方向前置仍在最前
        self.assertEqual(set(res["after_interview"]),
                         {p["chapter"] for p in res["plan"]} - set(before))
        self.assertIn("面试日 2027-01-15 前能学", res["warnings"][0])
        # 排得完时保持默认顺序
        run("init", "--tracks", "training", "--daily-minutes", "600", "--start", D.isoformat(),
            "--interview", "2027-06-01", "--force")
        self.assertEqual(run_json("plan", "--date", D.isoformat())["order"], "default")

    def test_plan_what_if_does_not_save(self):
        self.init()
        run("plan", "--date", D.isoformat())
        saved = json.loads((Path(os.environ["AIKB_HOME"]) / "plan.json").read_text(encoding="utf-8"))
        base = run_json("plan", "--date", D.isoformat(), "--dry-run")["plan"]
        fast = run_json("plan", "--date", D.isoformat(), "--dry-run", "--daily-minutes", "600")["plan"]
        self.assertLess(fast[-1]["end"], base[-1]["end"])
        skipped = run_json("plan", "--date", D.isoformat(), "--dry-run", "--skip", "core/01-llm-foundations")["plan"]
        self.assertNotIn("core/01-llm-foundations", [x["chapter"] for x in skipped])
        # 画像和已保存的计划都没变
        self.assertEqual(run_json("profile")["daily_minutes"], 180)
        self.assertEqual(json.loads((Path(os.environ["AIKB_HOME"]) / "plan.json").read_text(encoding="utf-8")), saved)
        with self.assertRaises(SystemExit):
            run("plan", "--daily-minutes", "600")          # 不加 --dry-run 不允许
        with self.assertRaises(SystemExit):
            run("plan", "--dry-run", "--skip", "core/99-nope")

    def test_paths_are_absolute(self):
        self.init()
        run("plan", "--date", D.isoformat())
        n = run_json("today", "--date", D.isoformat())["new"][0]
        self.assertTrue(Path(n["readme"]).is_absolute() and Path(n["readme"]).exists())
        where = run_json("show", "core-agent-001")["where"]
        f, line = where.rsplit(":", 1)
        self.assertTrue(Path(f).is_absolute() and Path(f).exists() and line.isdigit())

    def test_today_shows_daily_share(self):
        self.init()  # 每天 180 分钟 → 新学 108 分钟
        run("plan", "--date", D.isoformat())
        first = run_json("plan", "--date", D.isoformat(), "--dry-run")["plan"][0]
        n = run_json("today", "--date", D.isoformat())["new"][0]
        self.assertEqual(n["chapter"], first["chapter"])
        self.assertEqual(n["today_minutes"], min(108, first["minutes"]))
        self.assertEqual(n["day_of"][0], 1)
        self.assertIn(f"今天约 {n['today_minutes']} 分钟", run("today", "--date", D.isoformat()))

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
        st = coach.load_state(KB(ROOT), coach.read_json(coach.PROFILE))
        self.assertEqual(st.items["core-agent-001"].due, dt.date(2026, 12, 2))
        self.assertEqual(st.items["core-agent-002"].due, dt.date(2026, 12, 4))
        self.assertEqual(st.items["core-agent-003"].due, dt.date(2026, 12, 3))
        self.assertEqual(sorted(p.name for p in Path(self.tmp.name).iterdir()),
                         ["events.jsonl", "plan.json", "profile.json"])
        self.assertEqual(len(coach.read_events()), 4)  # learned + 3 次作答

        later = run_json("today", "--date", "2026-12-02")
        ids = [r["id"] for r in later["reviews"]]
        self.assertIn("core-agent-001", ids)
        self.assertNotIn("core-agent-002", ids)
        # 没练过的新题和 0 分题在前面
        self.assertEqual(later["reviews"][0]["id"], "core-agent-001")

        stats = run_json("stats", "--date", "2026-12-02")
        ch = next(c for c in stats["chapters"] if c["chapter"] == "core/02-agent-architecture")
        self.assertEqual((ch["tried"], ch["solid"], ch["weak"]), (3, 1, 1))

    def state(self):
        return coach.load_state(KB(ROOT), coach.read_json(coach.PROFILE))

    def test_record_same_day_and_assisted(self):
        self.init()
        for _ in range(4):
            out = run("record", "core-agent-001", "2", "--date", D.isoformat())
        self.assertIn("今天已练过", out)
        it = self.state().items["core-agent-001"]
        self.assertFalse(it.retired)
        self.assertEqual((it.streak, it.reps), (1, 4))
        out = run("record", "core-agent-002", "2", "--assisted", "--date", D.isoformat())
        self.assertIn("记 1 分", out)
        self.assertIn("有提示", out)
        self.assertTrue(self.state().items["core-agent-002"].assisted)
        last = coach.read_events()[-1]
        self.assertEqual((last["score"], last["assisted"]), (2, True))  # 日志存原始得分，重放时封顶
        nxt = run_json("next", "--date", "2026-12-04")["next"]
        self.assertEqual(nxt["id"], "core-agent-002")
        self.assertIn("上次靠提示答出", nxt["reason"])
        run("record", "core-agent-002", "2", "--date", "2026-12-04")
        self.assertFalse(self.state().items["core-agent-002"].assisted)
        self.assertTrue(all(r["reason"] for r in run_json("today", "--date", "2026-12-06")["reviews"]))

    def test_backdated_record_and_undo(self):
        self.init()
        run("record", "core-agent-001", "2", "--date", "2026-12-03")
        out = run("record", "core-agent-001", "2", "--date", "2026-12-01")
        self.assertIn("补记", out)
        it = self.state().items["core-agent-001"]
        self.assertEqual((it.streak, it.due), (2, dt.date(2026, 12, 7)))
        out = run("undo", "core-agent-001")
        self.assertIn("已撤销 2026-12-01", out)
        it = self.state().items["core-agent-001"]
        self.assertEqual((it.streak, it.due), (1, dt.date(2026, 12, 5)))
        run("debrief", "--text", "讲讲 MoE", "--score", "0", "--date", D.isoformat())
        self.assertIn("custom-001", self.state().custom)
        run("undo")
        self.assertEqual(self.state().custom, {})          # 只为这次作答建的自记题一起删掉
        self.assertNotIn("custom-001", self.state().items)
        run("undo")
        with self.assertRaises(SystemExit):
            run("undo")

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

    def test_corrupt_event_log_stops(self):
        self.init()
        run("record", "core-agent-001", "2", "--date", D.isoformat())
        with open(Path(self.tmp.name) / "events.jsonl", "a", encoding="utf-8") as f:
            f.write("{坏行\n")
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
        with self.assertRaises(SystemExit):
            run("debrief", "--text", "x", "--score", "5")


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

    def mock(self, date):
        return run_json("mock", "-n", "3", "--date", date)["session"]

    def test_mock_report_sessions_and_compare(self):
        self.assertIsNone(run_json("mock-report", "--date", D.isoformat())["report"])
        s1 = self.mock("2026-12-01")
        self.assertEqual(s1, "2026-12-01")
        # 第一场：同一题记两次取最后一次
        self.rec("core-agent-002", 0, "2026-12-01", "--mock", s1, "--note", "没讲代价")
        self.rec("core-agent-002", 1, "2026-12-01", "--mock", s1, "--note", "讲了一半")
        self.rec("core-rl-002", 0, "2026-12-01", "--mock", s1)
        self.rec("core-agent-001", 2, "2026-12-01")  # 日常练习不算进模拟
        # 同一天第二场带后缀；组卷时就占用场次，不用等记分
        self.assertEqual(self.mock("2026-12-01"), "2026-12-01-2")
        self.assertEqual(self.mock("2026-12-01"), "2026-12-01-3")
        s2 = self.mock("2026-12-06")
        self.assertEqual(s2, "2026-12-06")
        self.rec("core-agent-002", 2, "2026-12-06", "--mock", s2)
        self.rec("core-rl-002", 1, "2026-12-06", "--mock", s2, "--note", "推导卡住")
        self.rec("core-rl-003", 0, "2026-12-06", "--mock", s2)
        # 不存在的场次直接报错，不会凭空多出一场
        with self.assertRaises(SystemExit):
            self.rec("core-rl-003", 0, "2026-12-06", "--mock", "2099-01-01")

        first = run_json("mock-report", "--session", s1)
        r = first["report"]
        self.assertEqual([q["id"] for q in r["questions"]], ["core-agent-002", "core-rl-002"])
        self.assertEqual(r["questions"][0]["score"], 1)
        self.assertEqual(r["questions"][0]["note"], "讲了一半")
        self.assertIsNone(first["previous"])

        res = run_json("mock-report", "--date", "2026-12-07")  # 默认取最近一场
        r = res["report"]
        self.assertEqual(r["session"], s2)
        self.assertEqual((r["total"], r["max"], r["avg"]), (3, 6, 1.0))
        self.assertEqual(r["questions"][1]["chapter"], "core/12-rl-basics")
        self.assertEqual(r["questions"][1]["note"], "推导卡住")
        ch = {c["chapter"]: c for c in r["by_chapter"]}
        self.assertEqual((ch["core/12-rl-basics"]["n"], ch["core/12-rl-basics"]["avg"]), (2, 0.5))
        self.assertEqual(sum(x["n"] for x in r["by_level"]), 3)
        prev = res["previous"]
        self.assertEqual(prev["session"], s1)
        self.assertEqual(prev["avg_delta"], 0.5)
        self.assertIn({"id": "core-agent-002", "before": 1, "after": 2}, prev["same_questions"])

        text = run("mock-report", "--session", s2)
        self.assertIn("| 1 | core-agent-002 |", text)
        self.assertIn(f"和上一场 {s1}", text)
        self.assertEqual(len(run_json("mock-report", "--list")["sessions"]), 2)  # 没记分的场次不列
        with self.assertRaises(SystemExit):
            run("mock-report", "--session", "nope")

    def test_mock_report_lists_unscored(self):
        res = run_json("mock", "-n", "3", "--date", "2026-12-01")
        qids = [q["id"] for q in res["questions"]]
        self.rec(qids[0], 2, "2026-12-01", "--mock", res["session"])
        rep = run_json("mock-report", "--session", res["session"])["report"]
        self.assertEqual([q["id"] for q in rep["unscored"]], qids[1:])
        self.assertIn("还没记分的题", run("mock-report", "--session", res["session"]))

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
        s1 = run_json("mock", "-n", "2", "--date", "2026-12-02")["session"]
        self.rec("core-agent-002", 2, "2026-12-02", "--mock", s1)
        self.rec("core-agent-003", 1, "2026-12-06")
        self.rec("core-agent-004", 2, "2026-12-08")  # 下一周，不算
        run("debrief", "--text", "讲讲 MoE", "--score", "0", "--date", "2026-12-03")
        res = run_json("export", "--week", "2026-12-03", "--date", "2026-12-10")
        self.assertEqual((res["week_start"], res["week_end"]), ("2026-11-30", "2026-12-06"))
        self.assertEqual(res["practice_days"], 4)
        self.assertEqual(res["answers"], 4)
        self.assertEqual(res["scores"], {"0": 2, "1": 1, "2": 1})
        self.assertEqual(res["by_source"]["interview"], 1)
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
        self.assertIn("新到期", dest.read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            run("export", "--out", str(ROOT / "weekly.md"))
        self.assertFalse((ROOT / "weekly.md").exists())
