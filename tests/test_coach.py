import contextlib
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "interview-coach" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

import coach  # noqa: E402
import validate  # noqa: E402
from kb import KB, anchor_lines, parse_questions  # noqa: E402

D = dt.date(2026, 12, 1)  # 周二
TODAY = "2026-12-31"      # 测试里的“今天”：晚于用到的记录日期，早于面试前回顾窗口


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
    def test_domain_browsing_needs_no_profile(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, AIKB_HOME=tmp):
            rows = run_json("topics", "--domain", "services")
            self.assertTrue(rows)
            self.assertFalse(list(Path(tmp).iterdir()))
            for row in rows:
                self.assertEqual(Path(row['readme']).parent.parent.name, 'services')
                self.assertTrue(Path(row['readme']).is_file())
                self.assertTrue(row['questions'])

    def test_public_practice_is_read_only_and_uses_existing_exercises(self):
        kb = KB(ROOT)
        with patch.object(coach, 'home', side_effect=AssertionError('不应访问个人资料')):
            groups = run_json('practice')
            self.assertIn('pi', groups['harness'])
            first = run_json('practice', 'pi')
            self.assertEqual(first['mode'], 'architecture')
            self.assertNotIn('followup', first)
            self.assertNotIn('exercise', first)
            self.assertNotIn('review', first)
            singleton = {'team-agents': {'super-agent': kb.practice_groups()['team-agents']['super-agent']}}
            with patch.object(KB, 'practice_groups', return_value=singleton):
                single = run_json('practice', 'team-agents', '--score', '1')
            self.assertEqual(single['mode'], 'architecture')
            self.assertEqual(single['projects'], ['super-agent'])
            frameworks = run_json('practice', 'frameworks')
            self.assertNotIn('.md)', frameworks['prompt'])
            self.assertIn('等待确认时进程重启', frameworks['prompt'])
            pair = run_json('practice', 'hindsight', '--compare', 'mem0', '--score', '2')
            self.assertEqual(pair['mode'], 'compare')
            self.assertEqual(pair['projects'], ['hindsight', 'mem0'])
            self.assertEqual(pair['readme'], run_json('practice', 'memory')['readme'])
            for item in [pair, single]:
                q = kb.questions[item['exercise']['id']]
                self.assertEqual(item['exercise']['title'], q.title)
                self.assertEqual(item['review'], q.review())
            prompts = {run_json('practice', 'pi', '--score', str(n))['followup'] for n in range(3)}
            self.assertEqual(len(prompts), 3)
            self.assertIn('配套练习', run('practice', 'pi', '--score', '0'))

    def test_practice_rejects_unrelated_or_unknown_projects(self):
        for args in [('pi', '--compare', 'codex'), ('pi', '--compare', 'pi'),
                     ('memory', '--compare', 'mem0'), ('../README.md',), ('--score', '1')]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run('practice', *args)

    def test_practice_link_targets_the_selected_question(self):
        kb = KB(ROOT)
        q = kb.questions['harness-loop-010']
        anchor = next(a for a, line in anchor_lines(q.file).items() if line == q.line)
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / 'demo.md'
            page.write_text(f'[正文]({q.file.parent}/README.md) [练习]({q.file}#{anchor})')
            self.assertEqual(kb.practice_question([page]), q)
            page.write_text(f'[正文]({q.file.parent}/README.md)')
            self.assertEqual(kb.practice_question([page]).chapter, q.chapter)
            page.write_text('[外部](https://example.org/questions.md)')
            self.assertIsNone(kb.practice_question([page]))

    def test_repo_validates(self):
        kb = KB(ROOT)
        errs = kb.errors + validate.check_questions(kb) + validate.check_links() + validate.check_scores() + validate.check_skills() + validate.check_svgs()
        self.assertEqual(errs, [])


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["AIKB_HOME"] = self.tmp.name
        os.environ["AIKB_TODAY"] = TODAY
        os.environ.pop("AIKB_KB", None)

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("AIKB_HOME", None)
        os.environ.pop("AIKB_TODAY", None)

    def init(self, *extra):
        run("init", "--tracks", "training,harness", "--daily-minutes", "180",
            "--start", D.isoformat(), "--interview", "2027-01-20", *extra)

    def test_first_diagnosis_can_precede_personal_plan(self):
        questions = run_json("diagnose", "-n", "3")["questions"]
        self.assertEqual(len({q["chapter"] for q in questions}), 3)
        self.assertTrue(all(q["chapter"].startswith("core/") for q in questions))
        self.assertFalse((Path(self.tmp.name) / "profile.json").exists())
        self.assertTrue(all("answer" not in q for q in questions))
        self.assertTrue(any(row["chapter"].startswith("design/") for row in run_json("plan", "--list")))

    def test_web_and_terminal_diagnosis_cover_the_same_topics(self):
        intro = (ROOT / "kb/paths/self-test.md").read_text(encoding="utf-8").split("## 专项练习")[0]
        questions = run_json("diagnose", "-n", "5")["questions"]
        self.assertEqual(len(questions), 5)
        for question in questions:
            self.assertIn("questions.md#" + question["id"] + "-", intro)

    def test_mock_without_profile_and_scoped_review(self):
        exam = run_json("mock", "--track", "harness", "-n", "4")
        self.assertEqual(len({q["chapter"] for q in exam["questions"]}), 4)
        exam = run_json("mock", "--chapters", "core/04,harness/01,core/04", "-n", "4")
        qs = exam["questions"]
        self.assertEqual(sorted(q["chapter"] for q in qs), sorted(exam["chapters"] * 2))
        self.assertEqual(len(set(q["id"] for q in qs)), 4)
        for q, score in zip(qs, [1, 2, 0]):
            run("record", q["id"], str(score), "--mock", exam["session"], "--note", "漏掉重试条件")
        report = run_json("mock-report", "--session", exam["session"])["report"]
        review = report["review_queue"]
        self.assertEqual([q["id"] for q in review], [qs[2]["id"], qs[0]["id"]])
        self.assertIn("README.md:", review[0]["review"]["where"])
        self.assertEqual(report["unscored"][0]["id"], qs[3]["id"])
        self.assertFalse((Path(self.tmp.name) / "profile.json").exists())

    def test_scoped_mock_never_backfills_from_other_chapters(self):
        exam = run_json("mock", "--chapters", "harness/09", "-n", "60")
        self.assertTrue(exam["note"])
        self.assertTrue(all(q["chapter"].startswith("harness/09-") for q in exam["questions"]))
        with self.assertRaises(SystemExit):
            run("mock", "--chapters", "core/04", "--track", "training")
        self.assertEqual(len(run_json("mock-report", "--list")["sessions"]), 1)

    def test_mock_cannot_be_scored_before_it_exists(self):
        self.init()
        exam = run_json("mock", "-n", "1", "--date", "2026-12-03")
        with self.assertRaises(SystemExit):
            run("record", exam["questions"][0]["id"], "1", "--mock", exam["session"], "--date", "2026-12-02")
        self.assertEqual(run_json("mock-report", "--list")["sessions"][0]["n"], 0)

    def test_private_home_must_stay_outside_knowledge_root(self):
        root = Path(self.tmp.name) / "public"
        root.mkdir()
        os.environ["AIKB_KB"] = str(root)
        for dest in (root, root / "profile", root / "notes" / ".." / "private"):
            with self.subTest(dest=dest), self.assertRaises(SystemExit):
                os.environ["AIKB_HOME"] = str(dest)
                coach.home()
        self.assertEqual(list(root.iterdir()), [])
        os.environ["AIKB_HOME"] = str(root.with_name("public-backup"))
        self.assertTrue(coach.home().is_dir())

    def test_link_to_knowledge_root_cannot_receive_user_data(self):
        alias = Path(self.tmp.name) / "redirect"
        try:
            alias.symlink_to(ROOT, target_is_directory=True)
        except OSError:
            self.skipTest("目录软链接不可用")
        os.environ["AIKB_HOME"] = str(alias / "kb")
        with self.assertRaises(SystemExit):
            coach.home()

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

    def test_review_only_after_revealing_the_answer(self):
        for qid in ("core-agent-001", "code-model-001"):
            with self.subTest(qid=qid):
                question = run_json("show", qid)
                self.assertFalse({"review", "body", "answer", "followups"} & question.keys())
                review = run_json("show", qid, "--answer")["review"]
                filename, line = review["where"].rsplit(":", 1)
                path = Path(filename)
                self.assertTrue(path.is_absolute() and path.is_file())
                if qid.startswith("code-"):
                    self.assertEqual(path.name, qid + ".py")
                else:
                    self.assertEqual(path.name, "README.md")
                    heading = path.read_text(encoding="utf-8").splitlines()[int(line) - 1]
                    self.assertRegex(heading, r"^#{2,} ")
                    self.assertIn("组成部分", heading)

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
        st = coach.load_state(KB(ROOT), coach.read_json(coach.PROFILE), coach.today())
        self.assertEqual(st.items["core-agent-001"].due, dt.date(2026, 12, 2))
        self.assertEqual(st.items["core-agent-002"].due, dt.date(2026, 12, 4))
        # 学完当天答对不算连续达标，第二天再练
        self.assertEqual((st.items["core-agent-003"].due, st.items["core-agent-003"].streak),
                         (dt.date(2026, 12, 2), 0))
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
        return coach.load_state(KB(ROOT), coach.read_json(coach.PROFILE), coach.today())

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
        os.environ["AIKB_TODAY"] = TODAY
        os.environ.pop("AIKB_KB", None)
        run("init", "--tracks", "training,harness", "--daily-minutes", "180",
            "--start", D.isoformat(), "--interview", "2027-01-20")
        run("learned", "core/02-agent-architecture", "core/12-rl-basics", "--date", D.isoformat())

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("AIKB_HOME", None)
        os.environ.pop("AIKB_TODAY", None)

    def rec(self, qid, score, date, *extra):
        run("record", qid, str(score), "--date", date, *extra)

    def mock(self, date, qids=None):
        """组一场模拟面试。给了 qids 时直接写组卷事件，让测试用固定的题，不依赖抽题结果。"""
        if qids is None:
            return run_json("mock", "-n", "3", "--date", date)["session"]
        st = coach.load_state(KB(ROOT), coach.read_json(coach.PROFILE), coach.today())
        sid = coach.suggest_session(st, dt.date.fromisoformat(date))
        coach.append_event({"type": "mock", "date": date, "session": sid, "track": None, "qids": list(qids)})
        return sid

    def test_mock_report_sessions_and_compare(self):
        self.assertIsNone(run_json("mock-report", "--date", D.isoformat())["report"])
        s1 = self.mock("2026-12-01", ["core-agent-002", "core-rl-002"])
        self.assertEqual(s1, "2026-12-01")
        # 第一场：同一题记两次取最后一次
        self.rec("core-agent-002", 0, "2026-12-01", "--mock", s1, "--note", "没讲代价")
        self.rec("core-agent-002", 1, "2026-12-01", "--mock", s1, "--note", "讲了一半")
        self.rec("core-rl-002", 0, "2026-12-01", "--mock", s1)
        self.rec("core-agent-001", 2, "2026-12-01")  # 日常练习不算进模拟
        # 同一天第二场带后缀；组卷时就占用场次，不用等记分
        self.assertEqual(self.mock("2026-12-01"), "2026-12-01-2")
        self.assertEqual(self.mock("2026-12-01"), "2026-12-01-3")
        s2 = self.mock("2026-12-06", ["core-agent-002", "core-rl-002", "core-rl-003"])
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
        listed = run_json("mock-report", "--list")["sessions"]
        self.assertEqual(len(listed), 4)                      # 没记分的场次也列出
        self.assertEqual([x["n"] for x in listed], [2, 0, 0, 3])
        self.assertIsNone(listed[1]["avg"])
        with self.assertRaises(SystemExit):
            run("mock-report", "--session", "nope")

    def test_record_mock_rejects_question_outside_session(self):
        res = run_json("mock", "-n", "2", "--date", "2026-12-01")
        inside = res["questions"][0]["id"]
        outside = next(q for q in ("core-agent-001", "core-llm-001", "core-rl-001")
                       if q not in [x["id"] for x in res["questions"]])
        self.rec(inside, 2, "2026-12-01", "--mock", res["session"])
        with self.assertRaises(SystemExit):
            self.rec(outside, 2, "2026-12-01", "--mock", res["session"])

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
        s1 = self.mock("2026-12-02", ["core-agent-002"])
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


class FixesTest(unittest.TestCase):
    """0.4.0 修复的问题，每项一个测试。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        os.environ["AIKB_HOME"] = self.tmp.name
        os.environ["AIKB_TODAY"] = TODAY
        os.environ.pop("AIKB_KB", None)
        self.kb = KB(ROOT)

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("AIKB_HOME", None)
        os.environ.pop("AIKB_TODAY", None)

    def init(self, *extra, interview="2027-01-20"):
        run("init", "--tracks", "training,harness", "--daily-minutes", "180",
            "--start", D.isoformat(), "--interview", interview, *extra)

    def fails(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            run(*argv)
        return cm.exception.code, err.getvalue()

    def events(self, *rows):
        with open(self.home / "events.jsonl", "a", encoding="utf-8") as f:
            for r in rows:
                f.write((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n")

    def state(self, day=None):
        return coach.load_state(self.kb, coach.read_json(coach.PROFILE), day or coach.today())

    # 1
    def test_skip_track_and_core_expand(self):
        self.init("--skip", "harness,core/01-llm-foundations")
        prof = run_json("profile")
        self.assertTrue(set(self.kb.tracks["harness"]["chapter_ids"]) <= set(prof["skip"]))
        ids = [p["chapter"] for p in run_json("plan", "--date", D.isoformat())["plan"]]
        self.assertFalse(any(c.startswith("harness/") for c in ids))
        self.assertNotIn("core/01-llm-foundations", ids)
        dry = [p["chapter"] for p in run_json("plan", "--dry-run", "--skip", "core", "--date", D.isoformat())["plan"]]
        self.assertFalse(any(c.startswith("core/") for c in dry))
        self.assertTrue(any(c.startswith("harness/") for c in dry))
        code, err = self.fails("profile", "set", "--skip", "nope")
        self.assertIn("nope", err)
        self.fails("plan", "--dry-run", "--skip", "trainingx")

    # 2
    def test_custom_id_not_reused_after_undo(self):
        self.init()
        run("debrief", "--text", "讲讲 MoE", "--score", "0", "--date", D.isoformat())
        run("record", "custom-001", "1", "--date", "2026-12-02")
        run("undo")
        run("undo")                                # custom-001 的作答全撤销
        self.assertNotIn("custom-001", self.state().custom)
        out = run("debrief", "--text", "讲讲 KV cache", "--score", "1", "--date", "2026-12-03")
        self.assertIn("custom-002", out)
        it = self.state().items["custom-002"]
        self.assertEqual(it.reps, 1)
        # 旧版本 undo 删掉了题面事件，只剩作答里的题号：也要跳过
        self.events(att("2026-12-04", 0, "interview") | {"qid": "custom-007"})
        out = run("debrief", "--text", "第三题", "--score", "0", "--date", "2026-12-05")
        self.assertIn("custom-008", out)
        self.assertEqual(coach.next_custom_id([{"type": "mock", "qids": ["custom-010"]}]), "custom-011")

    # 3
    def test_rest_weekdays_validation(self):
        code, err = self.fails("init", "--tracks", "training", "--daily-minutes", "100",
                               "--rest-weekdays", "0,1,2,3,4,5,6")
        self.assertIn("至少留一天", err)
        code, err = self.fails("init", "--tracks", "training", "--daily-minutes", "100", "--rest-weekdays", "a")
        self.assertIn("0 到 6", err)
        self.fails("init", "--tracks", "training", "--daily-minutes", "100", "--rest-weekdays", "9")
        self.assertFalse((self.home / "profile.json").exists())
        run("init", "--tracks", "training", "--daily-minutes", "100", "--rest-weekdays", "5,6,5")
        self.assertEqual(run_json("profile")["rest_weekdays"], [5, 6])
        run("init", "--tracks", "training", "--daily-minutes", "100", "--rest-weekdays", "", "--force")
        self.assertEqual(run_json("profile")["rest_weekdays"], [])

    # 4
    def test_bad_event_lines_named_with_line_number(self):
        self.init()
        bad = [
            {"type": "attempt", "date": "2026-12-01", "score": 1, "source": "drill"},
            att("2026-13-01", 1) | {"qid": "core-agent-001"},
            att("2026-12-01", "2") | {"qid": "core-agent-001"},
            att("2026-12-01", 3) | {"qid": "core-agent-001"},
            {"type": "learned", "date": "2026-12-01"},
            {"type": "mock", "date": "2026-12-01", "track": "training"},
            att("2026-12-01", 1, "mock") | {"qid": "core-agent-001"},
        ]
        for i, row in enumerate(bad):
            (self.home / "events.jsonl").write_text(
                json.dumps({"type": "learned", "date": "2026-12-01", "chapter": "core/12-rl-basics"}) + "\n"
                + json.dumps(row) + "\n", encoding="utf-8")
            code, err = self.fails("today", "--date", D.isoformat())
            self.assertIn("events.jsonl 第 2 行", err, row)
            self.assertIn("doctor", err)
            self.assertNotIn("Traceback", err)

    def test_doctor_reports_all(self):
        self.init()
        run("record", "core-agent-001", "2", "--date", D.isoformat())
        self.events("{坏行", {"type": "attempt", "date": "2026-12-02", "qid": "core-agent-001", "score": 5,
                             "source": "drill"}, {"type": "learned", "date": "2026-02-30", "chapter": "x"})
        prof = json.loads((self.home / "profile.json").read_text(encoding="utf-8"))
        prof["rest_weekdays"] = [0, 1, 2, 3, 4, 5, 6]
        (self.home / "profile.json").write_text(json.dumps(prof), encoding="utf-8")
        (self.home / "plan.json").write_text("{", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            coach.main(["doctor", "--json"])
        self.assertEqual(cm.exception.code, 1)
        res = json.loads(buf.getvalue())
        text = "\n".join(res["problems"])
        for want in ("第 2 行", "第 3 行", "第 4 行", "rest_weekdays", "plan.json"):
            self.assertIn(want, text)
        (self.home / "events.jsonl").write_text("", encoding="utf-8")
        (self.home / "plan.json").unlink()
        run("profile", "set", "--rest-weekdays", "6")
        self.assertIn("没有发现问题", run("doctor"))

    # 5
    def test_retired_resurface_before_interview(self):
        self.init(interview="2027-03-01")
        run("learned", "core/02-agent-architecture", "--date", D.isoformat())
        qids = [q.id for q in self.kb.chapters["core/02-agent-architecture"].questions]
        rows = []
        for q in qids:                             # 先在学完次日起每题连续 4 次 2 分，全部停复习
            for d in ("2026-12-02", "2026-12-04", "2026-12-08", "2026-12-15"):
                rows.append(att(d, 2) | {"qid": q})
        self.events(*rows)
        os.environ["AIKB_TODAY"] = "2027-03-01"
        self.assertTrue(all(self.state(dt.date(2027, 2, 20)).items[q].retired for q in qids))
        start = dt.date(2027, 3, 1) - dt.timedelta(days=coach.RESURFACE_DAYS)
        st = self.state(start)
        self.assertTrue(all(not st.items[q].retired and st.items[q].resurfaced for q in qids))
        due_first = [q for q in qids if st.items[q].is_due(start)]
        self.assertLess(len(due_first), len(qids))          # 错开到窗口里的几天
        last = start + dt.timedelta(days=coach.RESURFACE_DAYS - 1)
        self.assertTrue(all(self.state(last).items[q].is_due(last) for q in qids))
        # 每天列出的数量仍受复习上限控制
        run("profile", "set", "--daily-minutes", "30")
        t = run_json("today", "--date", last.isoformat())
        self.assertLess(len(t["reviews"]), len(qids))
        self.assertEqual(len(t["reviews"]) + t["review_overflow"], len(qids))
        self.assertIn("面试前回顾", t["reviews"][0]["reason"])
        # 回顾时答对：重新停复习，不会再浮上来
        run("record", qids[0], "2", "--date", last.isoformat())
        self.assertTrue(self.state(last).items[qids[0]].retired)
        # 窗口外不变
        self.assertTrue(self.state(start - dt.timedelta(days=1)).items[qids[1]].retired)

    # 6
    def test_learning_day_two_does_not_count(self):
        self.init()
        run("learned", "core/02-agent-architecture", "--date", D.isoformat())
        out = run("record", "core-agent-001", "2", "--date", D.isoformat())
        self.assertIn("学完当天答对不算连续达标", out)
        it = self.state().items["core-agent-001"]
        self.assertEqual((it.streak, it.due), (0, dt.date(2026, 12, 2)))
        run("record", "core-agent-001", "2", "--date", "2026-12-02")
        it = self.state().items["core-agent-001"]
        self.assertEqual((it.streak, it.due), (1, dt.date(2026, 12, 4)))
        # 学完前诊断时答的不受影响
        run("record", "core-rl-001", "2", "--date", D.isoformat())
        self.assertEqual(self.state().items["core-rl-001"].streak, 1)

    # 7
    def test_today_minutes_when_chapters_share_a_day(self):
        self.init()
        plan = run_json("plan", "--date", D.isoformat())["plan"]
        budget = coach.new_budget(run_json("profile"))
        for p in plan:
            self.assertEqual(sum(p["days"].values()), p["minutes"])
            self.assertEqual((min(p["days"]), max(p["days"])), (p["start"], p["end"]))
        shared = next(d for d in sorted({d for p in plan for d in p["days"]})
                      if sum(1 for p in plan if d in p["days"]) >= 2)
        t = run_json("today", "--date", shared)
        self.assertGreaterEqual(len(t["new"]), 2)
        want = {p["chapter"]: p["days"][shared] for p in plan if shared in p["days"]}
        self.assertEqual({n["chapter"]: n["today_minutes"] for n in t["new"]}, want)
        self.assertLessEqual(sum(want.values()), budget)
        # 同一天学完前一章后，后一章只给它当天分到的分钟
        first = t["new"][0]["chapter"]
        run("learned", first, "--date", shared)
        t2 = run_json("today", "--date", shared)
        self.assertEqual({n["chapter"]: n["today_minutes"] for n in t2["new"]},
                         {c: m for c, m in want.items() if c != first})

    def test_today_behind_counts_from_today(self):
        self.init()
        plan = run_json("plan", "--date", D.isoformat())["plan"]
        long = next(p for p in plan if len(p["days"]) > 1)
        days = sorted(long["days"])
        for p in plan[:plan.index(long)]:
            run("learned", p["chapter"], "--date", D.isoformat())
        # 按计划：第 2 天
        t = run_json("today", "--date", days[1])["new"][0]
        self.assertEqual((t["chapter"], t["day_of"][0]), (long["chapter"], 2))
        self.assertEqual(t["today_minutes"], long["days"][days[1]])
        # 落后：计划结束日过了还没学完，从今天算第 1 天
        late = (dt.date.fromisoformat(long["end"]) + dt.timedelta(days=3))
        late = coach.next_study_day(run_json("profile"), late)
        t = run_json("today", "--date", late.isoformat())
        self.assertGreater(t["behind_days"], 0)
        n = t["new"][0]
        self.assertEqual((n["chapter"], n["day_of"][0]), (long["chapter"], 1))
        self.assertEqual(n["today_minutes"], min(long["minutes"], coach.new_budget(run_json("profile"))))

    # 8
    def test_mock_uses_learned_chapters(self):
        self.init()
        run("learned", "core/02-agent-architecture", "training/01-trajectory-data", "--date", D.isoformat())
        res = run_json("mock", "-n", "4", "--date", D.isoformat())
        chs = {self.kb.questions[q["id"]].chapter for q in res["questions"]}
        self.assertTrue(chs <= {"core/02-agent-architecture", "training/01-trajectory-data"})
        self.assertIsNone(res["note"])
        res = run_json("mock", "-n", "40", "--date", D.isoformat())
        self.assertIn("还没学的章节", res["note"])
        run("debrief", "--text", "讲讲 MoE", "--score", "0", "--date", D.isoformat())
        res = run_json("mock", "-n", "3", "--date", D.isoformat())
        self.assertEqual(res["questions"][0]["id"], "custom-001")
        # 设计题：没学过的设计题只在全都没学时用，并说明
        d = run_json("mock", "--design", "--track", "harness", "--date", D.isoformat())
        self.assertIn("还没学", d["note"])
        run("learned", "design/02-coding-agent", "--date", D.isoformat())
        d = run_json("mock", "--design", "--track", "harness", "--date", D.isoformat())
        self.assertEqual((d["design"]["chapter"], d["note"]), ("design/02-coding-agent", None))
        self.fails("mock", "-n", "0")

    # 9
    def test_show_custom_and_mock_list_unscored(self):
        self.init()
        run("debrief", "--text", "讲讲 MoE 路由", "--score", "0", "--note", "没讲负载均衡", "--date", D.isoformat())
        s = run_json("show", "custom-001", "--answer")
        self.assertEqual((s["title"], s["answer"], s["note"], s["custom"]), ("讲讲 MoE 路由", None, "没讲负载均衡", True))
        self.assertIn("没有评分参考", run("show", "custom-001", "--answer"))
        self.fails("show", "custom-099")
        sid = run_json("mock", "-n", "2", "--date", D.isoformat())["session"]
        lst = run_json("mock-report", "--list")["sessions"]
        self.assertEqual([(x["session"], x["n"], x["avg"]) for x in lst], [(sid, 0, None)])
        self.assertIn("已记分 0/2", run("mock-report", "--list"))
        r = run_json("mock-report", "--session", sid)["report"]
        self.assertEqual((r["questions"], r["avg"], len(r["unscored"])), ([], None, 2))
        self.assertIn("还没有记分", run("mock-report", "--session", sid))
        self.assertIsNone(run_json("mock-report")["report"])

    # 10
    def test_profile_set_changes_only_given_fields(self):
        self.init("--weak", "core/12-rl-basics", "--background", "3 年推荐")
        before = run_json("profile")
        run("profile", "set", "--interview", "2027-02-10", "--daily-minutes", "120")
        after = run_json("profile")
        self.assertEqual((after["interview"], after["daily_minutes"]), ("2027-02-10", 120))
        for k in ("tracks", "primary", "weak", "background", "rest_weekdays", "start"):
            self.assertEqual(after[k], before[k], k)
        run("profile", "set", "--tracks", "evaluation")
        self.assertEqual(run_json("profile")["primary"], "evaluation")
        self.fails("profile", "set")
        self.fails("profile", "set", "--interview", "2026-11-01")     # 早于开始日期
        run("profile", "set", "--interview", "")
        self.assertIsNone(run_json("profile")["interview"])
        code, err = self.fails("init", "--tracks", "training", "--daily-minutes", "100")
        self.assertIn("profile set", err)

    # 11
    def test_stats_keeps_learned_chapters_outside_tracks(self):
        self.init()
        run("learned", "training/01-trajectory-data", "--date", D.isoformat())
        run("profile", "set", "--tracks", "evaluation")
        chs = [c["chapter"] for c in run_json("stats", "--date", D.isoformat())["chapters"]]
        self.assertEqual(chs[-1], "training/01-trajectory-data")

    # 12
    def test_future_dates_rejected_and_replay_consistent(self):
        self.init()
        for argv in (("record", "core-agent-001", "2"), ("debrief", "--text", "x", "--score", "1"),
                     ("learned", "core/02-agent-architecture")):
            code, err = self.fails(*argv, "--date", "2027-01-01")
            self.assertIn("晚于今天", err)
        self.assertEqual(coach.read_events(), [])
        run("learned", "core/02-agent-architecture", "--date", "2026-12-05")
        # 学完日之前：today、stats、next 都看不到这一章的题
        self.assertEqual(run_json("today", "--date", "2026-12-03")["reviews"], [])
        self.assertEqual(run_json("stats", "--date", "2026-12-03")["due_today"], 0)
        self.assertIsNone(run_json("next", "--date", "2026-12-03")["next"])
        self.assertGreater(run_json("stats", "--date", "2026-12-05")["due_today"], 0)

    # 13
    def test_interview_date_checks(self):
        code, err = self.fails("init", "--tracks", "training", "--daily-minutes", "100",
                               "--start", "2026-12-10", "--interview", "2026-12-01")
        self.assertIn("早于开始日期", err)
        run("init", "--tracks", "training", "--daily-minutes", "100", "--start", "2026-11-01",
            "--interview", "2026-12-01")
        run("plan", "--date", "2026-11-01")
        t = run_json("today", "--date", "2026-12-03")
        self.assertTrue(any("已过" in n and "profile set --interview" in n for n in t["notes"]))
        p = run_json("plan", "--date", "2026-12-03", "--dry-run")
        self.assertTrue(any("已过" in w for w in p["warnings"]))
        self.assertEqual(p["order"], "default")

    # 14
    def test_streak_counts_from_yesterday(self):
        self.init()
        for d in ("2026-12-01", "2026-12-02", "2026-12-03"):
            run("record", "core-agent-001", "1", "--date", d)
        st = run_json("stats", "--date", "2026-12-04")
        self.assertEqual((st["streak"], st["practiced_today"]), (3, False))
        self.assertIn("今天还没练", run("stats", "--date", "2026-12-04"))
        self.assertEqual(run_json("stats", "--date", "2026-12-03")["streak"], 3)
        self.assertEqual(run_json("stats", "--date", "2026-12-05")["streak"], 0)

    # 15
    def test_lock_and_record_without_line_index(self):
        self.init()
        with coach.locked():
            with coach.locked():                   # 可重入
                coach.append_event({"type": "learned", "date": "2026-12-01", "chapter": "core/12-rl-basics"})
        self.assertEqual(len(coach.read_events()), 1)
        # 日志里有补记的旧日期，行号和重放顺序不一致，摘要仍对应这次作答
        run("record", "core-rl-001", "0", "--date", "2026-12-03")
        out = run("record", "core-rl-002", "2", "--date", "2026-12-02")
        self.assertTrue(out.startswith("core-rl-002 记 2 分"))
        self.assertEqual(list(self.home.iterdir()) and sorted(p.name for p in self.home.iterdir()),
                         ["events.jsonl", "profile.json"])

    # 16
    def test_debrief_score_required(self):
        self.init()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run("debrief", "--text", "x")

    # 17
    def test_pause_shifts_plan_without_behind(self):
        self.init()
        plan = run_json("plan", "--date", D.isoformat())["plan"]
        out = run("pause", "--from", "2026-12-02", "--to", "2026-12-08", "--date", D.isoformat())
        self.assertIn("计划已从", out)
        saved = json.loads((self.home / "plan.json").read_text(encoding="utf-8"))["chapters"]
        for p in saved:
            self.assertFalse(any("2026-12-02" <= d <= "2026-12-08" for d in p["days"]), p["chapter"])
        self.assertGreater(saved[-1]["end"], plan[-1]["end"])
        t = run_json("today", "--date", "2026-12-05")
        self.assertTrue(t["paused"])
        self.assertEqual((t["new"], t["reviews"]), ([], []))
        t = run_json("today", "--date", "2026-12-09")
        self.assertEqual(t["behind_days"], 0)
        self.assertTrue(t["new"])
        self.assertEqual(run_json("pause")["pauses"], [{"from": "2026-12-02", "to": "2026-12-08"}])
        self.fails("pause", "--from", "2026-12-08", "--to", "2026-12-02")
        run("pause", "--clear")
        self.assertEqual(run_json("profile")["pauses"], [])

    def test_export_all_backup(self):
        self.init()
        run("plan", "--date", D.isoformat())
        run("record", "core-agent-001", "2", "--date", D.isoformat())
        dest = self.home / "bak" / "all.json"
        dest.parent.mkdir()
        self.assertIn("已备份到", run("export", "--all", "--out", str(dest)))
        data = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(data["profile"]["daily_minutes"], 180)
        self.assertTrue(data["plan"]["chapters"])
        self.assertEqual(len(data["events"]), 1)
        self.fails("export", "--all", "--out", str(ROOT / "backup.json"))
        self.assertFalse((ROOT / "backup.json").exists())
        self.fails("export", "--all")

    # 18
    def test_shared_helpers(self):
        prof = {"tracks": ["harness", "training"], "primary": "training", "daily_minutes": 100}
        self.assertEqual(coach.track_order(prof), ["training", "harness"])
        self.assertEqual(coach.new_budget(prof), 60)
        self.assertEqual(coach.new_budget({"daily_minutes": 20}), 15)


# ---------- 项目模式 ----------

CHAIN_LEVEL = """{n}. 第 {n} 层问题？
   - 看什么：看点 {n}
   - 过关：过关 {n}
   - 卡点：卡点 {n}
   - 对应：[core-agent-001](../core/02-agent-architecture/questions.md)
"""


def chain_md(cid, group, needs, levels=3, kind="normal", title="起点问题"):
    body = "".join(CHAIN_LEVEL.format(n=i) for i in range(1, levels + 1))
    return (f"## {cid} {title}\n- group: {group}\n- kind: {kind}          # normal 或 counter\n"
            f"- needs: [{', '.join(needs)}]\n- dims: [取舍, 复盘]\n\n{body}\n")


GOOD_CHAINS = ("# 项目追问链\n\n说明。\n\n| 链号 | 组 |\n|---|---|\n| chain-serve-01 | serve |\n\n"
               + chain_md("chain-serve-01", "serve", ["架构", "并发与状态"])
               + chain_md("chain-serve-02", "serve", ["架构"], levels=4)
               + chain_md("chain-serve-90", "serve", ["架构"], kind="counter")
               + chain_md("chain-rag-01", "rag", ["工具与数据"])
               + chain_md("chain-exec-01", "exec", ["目标"], levels=5))


def make_docx(path: Path, paras):
    """paras: [(样式或 None, 文本)]。只写 word/document.xml，够解析用。"""
    import zipfile
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    style = '<w:pPr><w:pStyle w:val="{}"/></w:pPr>'
    ps = "".join("<w:p>" + (style.format(st) if st else "") + f"<w:r><w:t>{tx}</w:t></w:r></w:p>"
                 for st, tx in paras)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", f'<?xml version="1.0"?><w:document xmlns:w="{w}"><w:body>{ps}</w:body></w:document>')


class ChainParseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("AIKB_CHAINS", None)

    def parse(self, text):
        from kb import parse_chains
        f = self.dir / "chains.md"
        f.write_text(text, encoding="utf-8")
        return parse_chains(f)

    def test_good_fixture(self):
        chains, errs = self.parse(GOOD_CHAINS)
        self.assertEqual(errs, [])
        self.assertEqual([c.id for c in chains],
                         ["chain-serve-01", "chain-serve-02", "chain-serve-90", "chain-rag-01", "chain-exec-01"])
        c = chains[0]
        self.assertEqual((c.group, c.kind, c.needs, c.dims), ("serve", "normal", ["架构", "并发与状态"], ["取舍", "复盘"]))
        d = c.to_dict()
        self.assertEqual(len(d["levels"]), 3)
        self.assertEqual(d["levels"][1]["pass"], "过关 2")
        self.assertIn("](", d["levels"][0]["refs"])

    def test_malformed_errors_have_file_line(self):
        bad = (chain_md("chain-serve-01", "serve", ["架构"], levels=2)                 # 层数不够
               + chain_md("chain-foo-01", "foo", ["架构"])                              # 组不认识
               + chain_md("chain-rag-02", "serve", ["不存在的字段"])                     # group 不一致、needs 不认识
               + chain_md("chain-rag-03", "rag", ["架构"], kind="counter")              # 反方链序号
               + "## chain-exec-02 缺子项\n- group: exec\n- kind: normal\n- needs: [目标]\n- dims: [口径]\n\n"
                 "1. 问\n   - 看什么：a\n   - 过关：b\n   - 对应：无\n2. 问\n   - 看什么：a\n   - 过关：b\n"
                 "   - 卡点：c\n   - 对应：[x](y.md)\n4. 问\n   - 看什么：a\n   - 过关：b\n   - 卡点：c\n   - 对应：纯文字\n"
               + "## chain-exec-01 正常\n" + chain_md("chain-exec-01", "exec", ["目标"]).split("\n", 1)[1]
               + chain_md("chain-exec-01", "exec", ["目标"]))                          # 重复链号
        chains, errs = self.parse(bad)
        text = "\n".join(errs)
        self.assertEqual([c.id for c in chains], ["chain-exec-01"])
        for want in ("应有 3 到 5 层", "链号格式不对", "和链号里的组 rag 不一致", "needs", "反方链", "缺少子项：卡点",
                     "层号应从 1 起连续", "对应应至少有一个", "缺口", "链号重复"):
            self.assertIn(want, text)
        self.assertTrue(all("chains.md:" in e for e in errs))

    def test_kb_exposes_chains_and_errors(self):
        os.environ["AIKB_CHAINS"] = str(self.dir / "none.md")
        self.assertEqual(KB(ROOT).chains, [])
        self.parse(GOOD_CHAINS.replace("   - 卡点：卡点 1\n", "", 1))
        os.environ["AIKB_CHAINS"] = str(self.dir / "chains.md")
        kb = KB(ROOT)
        self.assertEqual(len(kb.chains), 4)
        self.assertTrue(any("缺少子项：卡点" in e for e in kb.errors))


class ShortIdTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["AIKB_HOME"] = self.tmp.name
        os.environ["AIKB_TODAY"] = TODAY

    def tearDown(self):
        self.tmp.cleanup()
        for k in ("AIKB_HOME", "AIKB_TODAY"):
            os.environ.pop(k, None)

    def test_learn_and_practice_with_short_id(self):
        run("init", "--tracks", "harness", "--daily-minutes", "90")
        with self.assertRaises(SystemExit):
            run("learned", "core/02", "core/0")
        self.assertEqual(coach.read_events(), [])
        run("learned", "core/02", "core/02-agent-architecture")
        self.assertEqual([e["chapter"] for e in coach.read_events()], ["core/02-agent-architecture"])
        q = run_json("next", "--chapter", "core/02")["next"]
        self.assertEqual(q["id"], "core-agent-001")
        self.assertNotIn("answer", q)

    def test_chapter_prefix_accepted(self):
        run("init", "--tracks", "harness", "--daily-minutes", "90", "--strong", "core/07,harness",
            "--weak", "core/12", "--skip", "core/14")
        p = run_json("profile")
        self.assertEqual(p["strong"], ["core/07-rag-search", "harness"])
        self.assertEqual(p["weak"], ["core/12-rl-basics"])
        self.assertEqual(p["skip"], ["core/14-embedding-retrieval"])
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            run("profile", "set", "--strong", "core/0")      # 前缀不唯一就报错
        self.assertNotIn("Traceback", err.getvalue())


class ProjectTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.home = self.dir / "home"
        os.environ["AIKB_HOME"] = str(self.home)
        os.environ["AIKB_TODAY"] = TODAY
        os.environ.pop("AIKB_KB", None)
        (self.dir / "chains.md").write_text(GOOD_CHAINS, encoding="utf-8")
        os.environ["AIKB_CHAINS"] = str(self.dir / "chains.md")

    def tearDown(self):
        self.tmp.cleanup()
        for k in ("AIKB_HOME", "AIKB_TODAY", "AIKB_CHAINS"):
            os.environ.pop(k, None)

    def fails(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            run(*argv)
        self.assertNotIn("Traceback", err.getvalue())
        return cm.exception.code, err.getvalue()

    def pfile(self, name="p1"):
        return json.loads((self.home / "projects" / f"{name}.json").read_text(encoding="utf-8"))

    def fill(self, name="p1", fields=("目标", "架构", "并发与状态", "工具与数据")):
        for f in fields:
            run("project", "set", name, "--field", f, "--value", f"{f}的内容", "--source", "interview", "--confirmed")

    def git(self, d, *args):
        import subprocess
        subprocess.run(["git", "-C", str(d), "-c", "user.name=t", *args], check=True, capture_output=True)

    def test_name_validation(self):
        for bad in ("../x", "a/b", "a\\b", "", "a b", "x" * 65, ".hidden"):
            self.assertEqual(self.fails("project", "add", bad)[0], 2)
        run("project", "add", "工单助手_v2-1")
        self.assertTrue((self.home / "projects" / "工单助手_v2-1.json").exists())
        self.assertIn("已存在", self.fails("project", "add", "工单助手_v2-1")[1])

    def test_audit_fixes(self):
        # 已确认的值不被另一来源的说法顶掉，但冲突照样报
        run("project", "add", "p1")
        run("project", "set", "p1", "--field", "主指标", "--value", "31%", "--source", "repo", "--basis", "b", "--confirmed")
        run("project", "set", "p1", "--field", "主指标", "--value", "约 35%", "--source", "resume")
        f = self.pfile()["fields"]["主指标"]
        self.assertEqual((f["value"], f["source"], f["confirmed"], f["basis"]), ("31%", "repo", True, "b"))
        self.assertEqual(run_json("project", "check", "p1")["unresolved_conflicts"], 1)
        # 加 --confirmed 才换掉确认值
        run("project", "set", "p1", "--field", "主指标", "--value", "约 35%", "--source", "resume", "--confirmed")
        self.assertEqual(self.pfile()["fields"]["主指标"]["source"], "resume")
        # drill 的链接是绝对路径
        self.fill()
        d = run_json("project", "drill", "p1")
        refs = " ".join(lv["refs"] for lv in d["chain"]["levels"])
        self.assertNotIn("](../", refs)
        # 备份里有项目事实表
        out = self.dir / "backup.json"
        run("export", "--all", "--out", str(out))
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertIn("p1", data["projects"])
        self.assertEqual(data["projects"]["p1"]["fields"]["目标"]["value"], "目标的内容")

    def test_review_fixes(self):
        # 名字末尾带换行、只差大小写的名字都拒绝
        self.assertEqual(self.fails("project", "add", "evil\n")[0], 2)
        run("project", "add", "Foo")
        self.assertIn("不区分大小写", self.fails("project", "add", "foo")[1])
        # 值变了，旧的冲突解释要清掉
        run("project", "add", "p1")
        run("project", "set", "p1", "--field", "主指标", "--value", "30%", "--source", "resume")
        run("project", "set", "p1", "--field", "主指标", "--value", "12%", "--source", "interview", "--basis", "b")
        run("project", "set", "p1", "--field", "主指标", "--explain", "简历写的是峰值")
        run("project", "set", "p1", "--field", "主指标", "--value", "99%", "--source", "repo", "--basis", "b")
        chk = run_json("project", "check", "p1")
        c = [x for x in chk["problems"] if x["kind"] == "conflict"][0]
        self.assertFalse(c["explained"])
        self.assertEqual(chk["unresolved_conflicts"], 1)
        # 重新读简历时不给 --section，保留原来的段落名
        r = self.dir / "cv.md"
        r.write_text("# 简历\n## 项目一\n- a\n", encoding="utf-8")
        run("project", "set", "p1", "--resume", str(r), "--section", "项目一")
        r.write_text("# 简历\n## 项目一\n- b\n", encoding="utf-8")
        run("project", "set", "p1", "--resume", str(r))
        self.assertEqual(self.pfile()["resume"]["section"], "项目一")

    def test_scan_redacts_and_skips_more_secrets(self):
        repo = self.dir / "repo"
        (repo / "keys").mkdir(parents=True)
        fake_key = "sk-" + "x" * 16
        (repo / "README.md").write_text(f"# demo\nOPENAI_API_KEY={fake_key}\n", encoding="utf-8")
        for name in ("id_ed25519", ".netrc", "keys/service-account-prod.json", ".aws_credentials"):
            (repo / name).write_text("secret-value", encoding="utf-8")
        run("project", "add", "p1", "--repo", str(repo))
        out = run("project", "scan", "p1", "--json")
        self.assertNotIn(fake_key, out)
        self.assertNotIn("secret-value", out)
        skipped = json.loads(out)["repo"]["skipped_secrets"]
        for name in ("id_ed25519", ".netrc", ".aws_credentials"):
            self.assertIn(name, skipped)

    def test_docx_with_doctype_rejected(self):
        import zipfile
        f = self.dir / "cv.docx"
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>')
        run("project", "add", "p1", "--resume", str(f))
        res = json.loads(run("project", "scan", "p1", "--json"))
        self.assertIn("DOCTYPE", json.dumps(res["resume"], ensure_ascii=False))

    def test_add_set_show_rm(self):
        run("project", "add", "p1")
        self.assertIn("--source", self.fails("project", "set", "p1", "--field", "架构", "--value", "x")[1])
        self.assertIn("字段之一", self.fails("project", "set", "p1", "--field", "瞎写", "--value", "x", "--source", "repo")[1])
        self.assertIn("不能标为已确认", self.fails("project", "set", "p1", "--field", "架构", "--confirmed")[1])
        res = run_json("project", "set", "p1", "--field", "主指标", "--value", "约 31%", "--source", "resume")
        self.assertFalse(res["confirmed"])
        self.assertTrue(res["notes"])
        run("project", "set", "p1", "--field", "主指标", "--basis", "关闭工单 ÷ 全部工单，三个月", "--confirmed")
        f = run_json("project", "show", "p1")["fields"]["主指标"]
        self.assertEqual((f["value"], f["source"], f["confirmed"]), ("约 31%", "resume", True))
        self.assertEqual(set(run_json("project", "show", "p1")["fields"]), set(coach.FACT_FIELDS))
        # 已确认时，另一来源的不同说法只记下来比对，确认值和口径不变
        res = run_json("project", "set", "p1", "--field", "主指标", "--value", "约 30%", "--source", "repo")
        self.assertEqual((res["value"], res["basis"]), ("约 31%", "关闭工单 ÷ 全部工单，三个月"))
        # 未确认的字段改值，旧口径清空
        run("project", "set", "p1", "--field", "成本", "--value", "每单 3 次调用", "--source", "interview", "--basis", "b")
        res = run_json("project", "set", "p1", "--field", "成本", "--value", "每单 4 次调用", "--source", "repo")
        self.assertEqual(res["basis"], "")
        self.assertEqual(run_json("project", "list")["projects"][0]["name"], "p1")
        self.assertIn("--yes", self.fails("project", "rm", "p1")[1])
        run("project", "rm", "p1", "--yes")
        self.assertEqual(run_json("project", "list")["projects"], [])

    def test_resume_md_and_docx_metadata_only(self):
        cv = self.dir / "cv.md"
        cv.write_text("# 某人\n\n## 项目经历\n\n### 智能工单助手\n- 负责工具层\n- 独特句子甲乙丙\n\n### 别的项目\n- 无关\n",
                      encoding="utf-8")
        run("project", "add", "p1", "--resume", str(cv))
        r = run_json("project", "scan", "p1")["resume"]
        self.assertIn("智能工单助手", [s["title"] for s in r["sections"]])
        self.assertIn("还没指定", r["note"])
        run("project", "set", "p1", "--resume", str(cv), "--section", "工单")
        r = run_json("project", "scan", "p1")["resume"]
        self.assertIn("独特句子甲乙丙", r["section_text"])
        self.assertNotIn("无关", r["section_text"])
        raw = (self.home / "projects" / "p1.json").read_text(encoding="utf-8")
        self.assertNotIn("独特句子甲乙丙", raw)
        meta = self.pfile()["resume"]
        self.assertEqual(set(meta), {"path", "sha256", "read_at", "section"})
        self.assertEqual(len(meta["sha256"]), 64)
        # docx
        dx = self.dir / "cv.docx"
        make_docx(dx, [("Heading1", "项目经历"), ("Heading2", "推荐系统"), (None, "docx里的独特句子"),
                       ("Heading2", "其他"), (None, "别的")])
        run("project", "add", "p2", "--resume", str(dx), "--section", "推荐系统")
        r = run_json("project", "scan", "p2")["resume"]
        self.assertEqual(r["section_text"], "docx里的独特句子")
        self.assertNotIn("docx里的独特句子", (self.home / "projects" / "p2.json").read_text(encoding="utf-8"))
        # pdf：不解析，提示
        pdf = self.dir / "cv.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        run("project", "add", "p3", "--resume", str(pdf))
        r = run_json("project", "scan", "p3")["resume"]
        self.assertIsNone(r["section_text"])
        self.assertIn("不解析 PDF", r["note"])

    def test_resume_refused_inside_repo_or_missing(self):
        self.assertIn("知识库仓库", self.fails("project", "add", "p1", "--resume", str(ROOT / "README.md"))[1])
        self.assertIn("不存在", self.fails("project", "add", "p1", "--resume", str(self.dir / "nope.md"))[1])
        bad = self.dir / "cv.exe"
        bad.write_text("x", encoding="utf-8")
        self.assertIn("只支持", self.fails("project", "add", "p1", "--resume", str(bad))[1])
        self.assertIn("不存在", self.fails("project", "add", "p1", "--repo", str(self.dir / "nope"))[1])
        self.assertFalse((self.home / "projects" / "p1.json").exists())

    def test_repo_scan_readonly(self):
        repo = self.dir / "repo"
        for sub in ("src", "tests", "evals", ".github/workflows", "node_modules/pkg"):
            (repo / sub).mkdir(parents=True)
        marker = self.dir / "executed"
        (repo / "src" / "main.py").write_text(f"open({str(marker)!r}, 'w')\n", encoding="utf-8")
        (repo / "setup.py").write_text(f"open({str(marker)!r}, 'w')\n", encoding="utf-8")
        (repo / ".env").write_text("TOKEN=秘密值\n", encoding="utf-8")
        (repo / "deploy.pem").write_text("秘密值\n", encoding="utf-8")
        (repo / "README.md").write_text("# Demo\n\n一个演示仓库。\n", encoding="utf-8")
        (repo / "requirements.txt").write_text("requests==2.31\n# 注释\nhttpx>=0.27\n", encoding="utf-8")
        (repo / "package.json").write_text('{"dependencies": {"react": "18"}, "devDependencies": {"vite": "5"}}',
                                           encoding="utf-8")
        (repo / ".github/workflows/ci.yml").write_text("on: push\n", encoding="utf-8")
        (repo / "tests" / "test_a.py").write_text("", encoding="utf-8")
        (repo / "evals" / "run_eval.py").write_text("", encoding="utf-8")
        (repo / "node_modules/pkg/test_x.py").write_text("", encoding="utf-8")
        hook = repo / ".git" / "hooks"
        self.git(repo, "init", "-q")
        hook.mkdir(parents=True, exist_ok=True)
        (hook / "post-checkout").write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
        self.git(repo, "config", "user.email", "me@example.com")
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-qm", "mine")
        (repo / "x.txt").write_text("x", encoding="utf-8")
        self.git(repo, "add", "x.txt")
        self.git(repo, "-c", "user.email=other@example.com", "commit", "-qm", "other")
        run("project", "add", "p1", "--repo", str(repo))
        meta = self.pfile()["repo"]
        self.assertEqual(set(meta), {"path", "head", "read_at"})
        self.assertEqual(len(meta["head"]), 40)
        out_text = run("project", "scan", "p1", "--json")
        r = json.loads(out_text)["repo"]
        self.assertFalse(marker.exists())
        self.assertNotIn("秘密值", out_text)
        self.assertEqual(sorted(r["skipped_secrets"]), [".env", "deploy.pem"])
        self.assertNotIn(".env", r["tree"])
        self.assertFalse(any("node_modules" in x for x in r["tree"] + r["tests"]))
        self.assertEqual(r["deps"]["requirements.txt"], ["requests", "httpx"])
        self.assertEqual(r["deps"]["package.json"], ["react", "vite"])
        self.assertIn("tests/test_a.py", r["tests"])
        self.assertIn("evals/run_eval.py", r["evals"])
        self.assertEqual(r["ci"], [".github/workflows/ci.yml"])
        self.assertEqual(r["readme"]["file"], "README.md")
        g = r["git"]
        self.assertEqual((g["commits"], g["mine"], g["others"], g["changed"]), (2, 1, 1, False))
        self.assertLessEqual(r["bytes_read"], coach.REPO_TOTAL_CAP)
        # 不是 git 仓库
        plain = self.dir / "plain"
        plain.mkdir()
        run("project", "add", "p2", "--repo", str(plain))
        g = run_json("project", "scan", "p2")["repo"]["git"]
        self.assertFalse(g["is_repo"])
        self.assertIn("不是 git 仓库", g["note"])

    def test_check(self):
        cv = self.dir / "cv.md"
        cv.write_text("## 项目\n- a\n", encoding="utf-8")
        repo = self.dir / "repo"
        repo.mkdir()
        self.git(repo, "init", "-q")
        (repo / "a.txt").write_text("a", encoding="utf-8")
        self.git(repo, "add", "-A")
        self.git(repo, "-c", "user.email=me@example.com", "commit", "-qm", "a")
        run("project", "add", "p1", "--resume", str(cv), "--repo", str(repo))
        run("project", "set", "p1", "--field", "架构", "--value", "多 Agent 协作", "--source", "resume")
        run("project", "set", "p1", "--field", "架构", "--value", "单 Agent 加路由", "--source", "repo", "--confirmed")
        run("project", "set", "p1", "--field", "主指标", "--value", "31%", "--source", "repo", "--confirmed")
        run("project", "set", "p1", "--field", "目标", "--value", "处理工单", "--source", "interview")
        res = run_json("project", "check", "p1")
        kinds = {(x["kind"], x["field"]) for x in res["problems"]}
        self.assertIn(("conflict", "架构"), kinds)
        self.assertIn(("no_basis", "主指标"), kinds)
        self.assertIn(("unconfirmed", "目标"), kinds)
        self.assertIn(("empty", "成本"), kinds)
        self.assertNotIn(("unconfirmed", "架构"), kinds)
        self.assertEqual(res["unresolved_conflicts"], 1)
        self.assertFalse(any(k in ("resume_changed", "repo_changed") for k, _ in kinds))
        # 写了解释仍列出，但算已解释
        run("project", "set", "p1", "--field", "架构", "--explain", "简历篇幅有限，面试里主动说明")
        self.assertEqual(run_json("project", "check", "p1")["unresolved_conflicts"], 0)
        # 简历和仓库变了
        cv.write_text("## 项目\n- b\n", encoding="utf-8")
        (repo / "b.txt").write_text("b", encoding="utf-8")
        self.git(repo, "add", "-A")
        self.git(repo, "-c", "user.email=me@example.com", "commit", "-qm", "b")
        kinds = {x["kind"] for x in run_json("project", "check", "p1")["problems"]}
        self.assertTrue({"resume_changed", "repo_changed"} <= kinds)
        run("project", "set", "p1", "--resume", str(cv))
        run("project", "set", "p1", "--repo", str(repo))
        kinds = {x["kind"] for x in run_json("project", "check", "p1")["problems"]}
        self.assertFalse({"resume_changed", "repo_changed"} & kinds)
        run("project", "check", "p1")      # 有问题时退出码仍是 0，不抛 SystemExit

    def test_drill_selection(self):
        run("project", "add", "p1")
        res = run_json("project", "drill", "p1")
        self.assertIsNone(res["chain"])
        self.assertEqual(res["missing"][0]["field"], "架构")
        self.fill(fields=("架构",))
        # 只有 needs 全部确认的链可选；没有问题时按最久没练的顺序
        ids = set()
        for _ in range(3):
            c = run_json("project", "drill", "p1")["chain"]
            ids.add(c["id"])
            run("project", "record", "p1", "--chain", c["id"], "--depth", str(len(c["levels"])),
                "--scores", "取舍=2")
        self.assertEqual(ids, {"chain-serve-02", "chain-serve-90"})   # 两条轮换，serve-01 还缺并发与状态
        self.fill()
        # 事实表问题最多的组优先：给 rag 组的字段（工具与数据）制造冲突
        run("project", "set", "p1", "--field", "工具与数据", "--value", "别的说法", "--source", "resume", "--confirmed")
        self.assertEqual(run_json("project", "drill", "p1")["chain"]["group"], "rag")
        # 上次停在半路：换同组另一条链
        run("project", "record", "p1", "--chain", "chain-serve-01", "--depth", "1", "--scores", "口径=0")
        res = run_json("project", "drill", "p1")
        self.assertEqual(res["chain"]["group"], "serve")
        self.assertNotEqual(res["chain"]["id"], "chain-serve-01")
        self.assertIn("停在第 2 层", res["reason"])
        self.assertIn("架构", res["facts"])
        self.assertEqual(set(res["chain"]["levels"][0]), {"no", "question", "look", "pass", "stuck", "refs"})
        # 同组没有别的可选链：再练同一条
        run("project", "record", "p1", "--chain", "chain-rag-01", "--depth", "0", "--scores", "复盘=0")
        self.assertEqual(run_json("project", "drill", "p1")["chain"]["id"], "chain-rag-01")
        # --group
        self.assertEqual(run_json("project", "drill", "p1", "--group", "exec")["chain"]["id"], "chain-exec-01")
        self.assertEqual(self.fails("project", "drill", "p1", "--group", "nope")[0], 2)

    def test_record_validation_schema_and_undo(self):
        run("project", "add", "p1")
        self.assertIn("没有追问链", self.fails("project", "record", "p1", "--chain", "chain-serve-77",
                                              "--depth", "1", "--scores", "口径=1")[1])
        self.assertIn("0 到 3", self.fails("project", "record", "p1", "--chain", "chain-serve-01",
                                            "--depth", "4", "--scores", "口径=1")[1])
        for bad in ("口径=3", "颜值=1", "口径", "口径=1,口径=2"):
            self.assertEqual(self.fails("project", "record", "p1", "--chain", "chain-serve-01",
                                        "--depth", "1", "--scores", bad)[0], 2)
        self.assertEqual(self.fails("project", "record", "nobody", "--chain", "chain-serve-01",
                                    "--depth", "1", "--scores", "口径=1")[0], 2)
        self.assertEqual(self.fails("project", "record", "p1", "--chain", "chain-serve-01", "--depth", "1",
                                    "--scores", "口径=1", "--date", "2027-06-01")[0], 2)
        run("record", "core-agent-001", "2", "--date", "2026-12-01")
        e = run_json("project", "record", "p1", "--chain", "chain-serve-01", "--depth", "2",
                     "--scores", "口径=1,取舍=2,贡献=0,复盘=1", "--note", "说不出分母")
        self.assertEqual({k: e[k] for k in ("type", "name", "chain", "depth", "levels")},
                         {"type": "project", "name": "p1", "chain": "chain-serve-01", "depth": 2, "levels": 3})
        self.assertEqual(e["scores"], {"口径": 1, "取舍": 2, "贡献": 0, "复盘": 1})
        rows = coach.read_events()
        self.assertEqual(coach.event_problems(rows[-1]), [])
        # 项目追问不进复习排期
        st = coach.load_state(KB(ROOT), None, coach.today())
        self.assertEqual(set(st.items), {"core-agent-001"})
        self.assertEqual(len(st.projects), 1)
        # undo 不带 --project 只撤作答；--project 撤项目记录
        self.assertIn("已撤销 2026-12-31 p1 chain-serve-01", run("undo", "--project"))
        self.assertEqual([x["type"] for x in coach.read_events()], ["attempt"])
        self.assertIn("没有可以撤销的项目追问记录", self.fails("undo", "--project")[1])
        self.assertEqual(self.fails("undo", "core-agent-001", "--project")[0], 2)

    def test_doctor_accepts_project_events_and_flags_bad(self):
        run("project", "add", "p1")
        run("project", "record", "p1", "--chain", "chain-serve-01", "--depth", "3", "--scores", "口径=2")
        self.assertIn("没有发现问题", run("doctor"))
        with open(self.home / "events.jsonl", "a", encoding="utf-8") as f:
            for bad in ({"type": "project", "date": "2026-12-02", "name": "../x", "chain": "chain-serve-01",
                         "depth": 1, "scores": {"口径": 1}},
                        {"type": "project", "date": "2026-12-02", "name": "p1", "chain": "serve-1",
                         "depth": -1, "scores": {"口径": 5}},
                        {"type": "project", "date": "2026-12-02", "name": "p1", "chain": "chain-serve-01",
                         "depth": 9, "levels": 3, "scores": {}},
                        {"type": "project", "date": "2026-12-02", "name": "p1", "chain": "chain-serve-55",
                         "depth": 1, "scores": {"复盘": 1}}):
                f.write(json.dumps(bad, ensure_ascii=False) + "\n")
        (self.home / "projects" / "p2.json").write_text('{"name": "别的", "fields": {"瞎写": {}}}', encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            coach.main(["doctor", "--json"])
        self.assertEqual(cm.exception.code, 1)
        text = "\n".join(json.loads(buf.getvalue())["problems"])
        for want in ("第 2 行", "第 3 行", "第 4 行", "chain-serve-55", "p2.json", "name", "depth", "scores"):
            self.assertIn(want, text)
        self.assertNotIn("第 5 行", text)          # 链号格式对、只是找不到，单独报
        self.assertEqual(self.fails("stats")[0], 2)  # 坏行让其他命令停下

    def test_week_and_stats_project_section(self):
        run("project", "add", "p1")
        rec = lambda chain, depth, scores, date: run("project", "record", "p1", "--chain", chain, "--depth", depth,
                                                     "--scores", scores, "--date", date)
        rec("chain-serve-01", "1", "口径=0,取舍=1", "2026-12-01")
        rec("chain-serve-02", "1", "口径=2", "2026-12-02")
        rec("chain-serve-01", "3", "取舍=2,复盘=1", "2026-12-03")
        rec("chain-rag-01", "0", "复盘=0", "2026-11-25")     # 上一周，不算
        res = run_json("export", "--week", "2026-12-03", "--date", "2026-12-10")
        p = res["projects"]
        self.assertEqual(len(p), 1)
        x = p[0]
        self.assertEqual((x["name"], x["attempts"], x["full"], x["stopped"], x["common_stop_level"]),
                         ("p1", 3, 1, 2, 2))
        self.assertEqual(x["avg"], {"口径": 1.0, "取舍": 1.5, "复盘": 1.0})
        self.assertIn("## 项目追问", res["markdown"])
        self.assertIn("最常停在第 2 层", res["markdown"])
        empty = run_json("export", "--week", "2026-11-10", "--date", "2026-12-10")
        self.assertIn("本周没有项目追问记录", empty["markdown"])
        self.assertEqual(run_json("stats")["projects"][0]["attempts"], 4)
