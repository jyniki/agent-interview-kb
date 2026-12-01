#!/usr/bin/env python3
"""interview-coach 的确定性部分：画像、计划、每日任务、作答记录与复习排期。

只用 Python 标准库。用户数据放在 $AIKB_HOME（默认 ~/.agent-interview-kb/），不写进知识库仓库：

  profile.json   学习画像
  plan.json      新学计划
  events.jsonl   事件日志：学完章节、每次作答、自己记下的面试题。唯一的事实来源

每道题的复习状态不落盘，每次运行都从事件日志按日期重放算出（见 replay）。所以排期规则改了，
历史记录按新规则重算；补记更早日期的作答，会插到正确的位置；记错了用 undo 删掉，排期随之还原。

子命令一览（详细参数用 -h 查看）：
  init         写入学习画像
  profile      查看画像
  diagnose     抽诊断题
  plan         排新学顺序和日期
  today        生成当天任务
  learned      标记章节学完，本章题目进入复习队列
  next         取下一道要练的题（不含答案）
  show         显示题目；加 --answer 显示评分参考
  record       记录一次作答
  debrief      记录真实面试被问到的题
  undo         撤销最后一次作答记录
  mock         组一套模拟面试题
  mock-report  汇总一场模拟面试，并和上一场对比
  stats        掌握情况与薄弱章节
  export       导出 Markdown 周报
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb import KB, TRACKS, Question  # noqa: E402

PROFILE = "profile.json"
PLAN = "plan.json"
EVENTS = "events.jsonl"
EVENT_TYPES = ("learned", "attempt", "custom", "mock")
SOURCES = ("drill", "mock", "interview")

REVIEW_MINUTES = 5          # 每道复习题按 5 分钟估
NEW_SHARE = 0.6             # 学习日里新学内容占的时间比例
REVIEW_SHARE = 0.3          # 学习日里复习占的比例，其余给手撕
REST_REVIEW_SHARE = 0.6     # 复习日里复习占的比例，其余给模拟或设计题
WEEKLY = 7
RETIRE_AFTER = 4            # 连续达标 4 次（含每周一次那轮）后停止复习
WEAK_TOP = 5                # stats 和周报里列出的薄弱章节数
WEAK_FIRST = 3              # 每章列出的“先练”题数
TREND_WINDOW = 5            # 趋势：最近 5 次作答对比再往前 5 次


# ---------- 通用 ----------

def die(msg: str, code: int = 2):
    print(f"错误：{msg}", file=sys.stderr)
    sys.exit(code)


def parse_date(s: str | None) -> dt.date:
    if not s:
        return dt.date.today()
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        die(f"日期格式应为 YYYY-MM-DD：{s}")


def iso(d: dt.date | None) -> str | None:
    return d.isoformat() if d else None


def csv(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def out(data, as_json: bool, render) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2) if as_json else render(data))


# ---------- 存储 ----------

def home() -> Path:
    p = Path(os.environ.get("AIKB_HOME", "~/.agent-interview-kb")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_json(name: str, default=None):
    f = home() / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default


def write_json(name: str, data) -> None:
    write_text(home() / name, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_events() -> list[dict]:
    """按文件顺序读事件。有坏行就停下报出行号：静默跳过会丢掉作答记录。"""
    f = home() / EVENTS
    if not f.exists():
        return []
    rows = []
    for no, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            die(f"{f}:{no} 不是合法的 JSON，请手动修复这一行。")
        if not isinstance(e, dict) or e.get("type") not in EVENT_TYPES or not e.get("date"):
            die(f"{f}:{no} 不是合法的事件：{line[:80]}")
        rows.append(e)
    return rows


def append_event(e: dict) -> None:
    with open(home() / EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")


def write_events(rows: list[dict]) -> None:
    write_text(home() / EVENTS, "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows))


def load_profile() -> dict:
    p = read_json(PROFILE)
    if p is None:
        die("还没有学习画像。先运行 init（见 references/intake.md）。")
    return p


def load_plan() -> list[dict]:
    return (read_json(PLAN) or {}).get("chapters", [])


# ---------- 复习状态：从事件日志重放 ----------

@dataclass
class Item:
    """一道题的复习状态。由 replay 算出，不落盘。"""
    qid: str
    due: dt.date | None
    reps: int = 0              # 作答次数，含当天重复
    streak: int = 0            # 连续达标（2 分）次数
    interval: int = 0          # 上次排的间隔天数
    last_score: int | None = None
    last: dt.date | None = None    # 最近一次计入排期的作答日期
    retired: bool = False      # 连续达标 RETIRE_AFTER 次后停止复习
    priority: bool = False     # 真实面试被问到，答到 2 分前排在最前
    assisted: bool = False     # 最近一次计入排期的作答靠提示答出

    @property
    def tried(self) -> bool:
        return self.reps > 0

    def is_due(self, day: dt.date) -> bool:
        return not self.retired and self.due is not None and self.due <= day


@dataclass
class State:
    items: dict[str, Item] = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)   # 每条带有效得分 score 和 counted
    learned: dict[str, str] = field(default_factory=dict)  # 章节 → 第一次学完的日期
    custom: dict[str, dict] = field(default_factory=dict)  # custom-NNN → 题目原文
    mocks: dict[str, dict] = field(default_factory=dict)   # 场次 → 组卷事件（日期、方向、题号）


def apply_attempt(it: Item, e: dict, interview: dt.date | None) -> tuple[int, bool]:
    """按一次作答更新复习状态，返回（有效得分，是否计入排期）。规则见 references/scoring.md。

    - 有提示才答出（assisted）：得分最高按 1 记。
    - 同一天再答同一题：得分不低于当天已记的结果时不计入排期，只加作答次数。
      当天隔几分钟再答对只说明还记得刚看过的内容，隔天能答出才算一次独立回忆。得分更低照常生效。
    - 真实面试被问到（source = interview）：标为优先，第二天复习，直到某次练习答到 2 分。
    """
    day = dt.date.fromisoformat(e["date"])
    score = min(e["score"], 1) if e.get("assisted") else e["score"]
    it.reps += 1
    counted = not (it.last == day and it.last_score is not None and score >= it.last_score)
    if counted:
        it.last_score, it.last, it.assisted, it.retired = score, day, bool(e.get("assisted")), False
        if score == 0:
            it.streak, it.interval = 0, 1
        elif score == 1:
            it.streak, it.interval = 0, 3
        else:
            it.streak += 1
            if it.streak >= RETIRE_AFTER:
                it.retired = True
            elif it.streak >= 3:
                it.interval = WEEKLY
            else:
                it.interval = max(2, it.interval * 2)
            if e["source"] != "interview":
                it.priority = False
        if it.retired:
            it.due = None
        else:
            it.due = day + dt.timedelta(days=it.interval)
            # 面试之后再复习没有意义：最晚排在面试前一天
            if interview and day < interview - dt.timedelta(days=1) < it.due:
                it.due = interview - dt.timedelta(days=1)
    if e["source"] == "interview":
        it.priority, it.retired, it.due = True, False, day + dt.timedelta(days=1)
    return score, counted


def replay(kb: KB, events: list[dict], interview: dt.date | None) -> State:
    """按日期重放事件（同一天保持写入顺序），算出全部复习状态。"""
    st = State()
    order = sorted(range(len(events)), key=lambda i: events[i]["date"])
    for i in order:
        e = events[i]
        day = dt.date.fromisoformat(e["date"])
        if e["type"] == "learned":
            st.learned.setdefault(e["chapter"], e["date"])
            ch = kb.chapters.get(e["chapter"])
            for q in (ch.questions if ch else []):
                st.items.setdefault(q.id, Item(q.id, due=day))
        elif e["type"] == "custom":
            st.custom[e["qid"]] = e
        elif e["type"] == "mock":
            st.mocks[e["session"]] = e
        else:
            it = st.items.setdefault(e["qid"], Item(e["qid"], due=day))
            score, counted = apply_attempt(it, e, interview)
            st.attempts.append({**e, "score": score, "counted": counted, "index": i})
    return st


def load_state(kb: KB, profile: dict | None, until: dt.date | None = None) -> State:
    events = read_events()
    if until:
        events = [e for e in events if e["date"] <= until.isoformat()]
    iv = (profile or {}).get("interview")
    return replay(kb, events, dt.date.fromisoformat(iv) if iv else None)


# ---------- 画像 ----------

def cmd_init(a, kb: KB):
    if (home() / PROFILE).exists() and not a.force:
        die(f"{home() / PROFILE} 已存在。要覆盖请加 --force；覆盖画像不会删除作答记录。")
    tracks = csv(a.tracks)
    if not tracks or any(t not in TRACKS for t in tracks):
        die(f"--tracks 需从 {', '.join(TRACKS)} 中选，收到：{a.tracks}")
    primary = a.primary or tracks[0]
    if primary not in tracks:
        die("--primary 必须是 --tracks 之一")
    for opt in ("weak", "strong", "skip"):
        for x in csv(getattr(a, opt)):
            if x not in kb.chapters and x not in TRACKS and x != "core":
                die(f"--{opt} 里的 {x} 不是章节 ID 或方向名。章节 ID 用 `plan --list` 查看。")
    if not 30 <= a.daily_minutes <= 720:
        die("--daily-minutes 应在 30 到 720 之间")
    profile = {
        "tracks": tracks,
        "primary": primary,
        "daily_minutes": a.daily_minutes,
        "rest_weekdays": [int(x) for x in csv(a.rest_weekdays)],
        "start": parse_date(a.start).isoformat(),
        "interview": parse_date(a.interview).isoformat() if a.interview else None,
        "weak": csv(a.weak),
        "strong": csv(a.strong),
        "skip": csv(a.skip),
        "background": a.background or "",
    }
    write_json(PROFILE, profile)
    print(f"已写入 {home() / PROFILE}")
    print(json.dumps(profile, ensure_ascii=False, indent=2))


def cmd_profile(a, kb: KB):
    print(json.dumps(load_profile(), ensure_ascii=False, indent=2))


def level_of(profile: dict, cid: str) -> str:
    """章节对这个用户属于 weak / strong / normal。可以按章节 ID 或方向名标注。"""
    group = cid.split("/", 1)[0]
    for key in ("weak", "strong"):
        if cid in profile[key] or group in profile[key]:
            return key
    return "normal"


# ---------- 计划 ----------

def chapter_sequence(profile: dict, kb: KB) -> list[str]:
    """新学顺序：先通用层（方向前置的章节排前面），再按主方向优先交替排各方向章节，最后是设计题。"""
    skip = set(profile["skip"])
    prereq: list[str] = []
    for t in profile["tracks"]:
        for c in kb.tracks[t].get("prerequisites", []):
            if c not in prereq:
                prereq.append(c)
    core = [c for c in prereq + [c for c in kb.core_order if c not in prereq] if c not in skip]
    lists = {t: [c for c in kb.tracks[t]["chapter_ids"] if c not in skip] for t in profile["tracks"]}
    order = [profile["primary"]] + [t for t in profile["tracks"] if t != profile["primary"]]
    tracks_seq: list[str] = []
    while any(lists.values()):               # 主方向每轮排 2 章，其他方向每轮 1 章
        for t in order:
            for _ in range(2 if t == profile["primary"] else 1):
                if lists[t]:
                    tracks_seq.append(lists[t].pop(0))
    picked = set(profile["tracks"])
    design = [c for c in kb.design_order if c not in skip and picked & set(kb.chapters[c].tags)]
    return core + tracks_seq + design


def priority_sequence(profile: dict, kb: KB) -> list[str]:
    """面试前排不完时用的顺序：方向前置的通用章节 → 各方向 weight 3 的章节（主方向在前）
    → 其余通用章节 → 其余方向章节 → 设计题。weight 是 track.json 里的面试出现频率。"""
    full = chapter_sequence(profile, kb)
    prereq = {c for t in profile["tracks"] for c in kb.tracks[t].get("prerequisites", [])}
    order = [profile["primary"]] + [t for t in profile["tracks"] if t != profile["primary"]]
    rank_track = {t: i for i, t in enumerate(order)}

    def key(cid: str):
        group = cid.split("/", 1)[0]
        ch = kb.chapters[cid]
        if group == "core":
            tier = 0 if cid in prereq else 2
        elif group == "design":
            tier = 4
        else:
            tier = 1 if ch.weight >= 3 else 3
        return (tier, rank_track.get(group, 0) if tier in (1, 3) else 0, full.index(cid))

    return sorted(full, key=key)


def chapter_minutes(profile: dict, kb: KB, cid: str) -> int:
    m = kb.chapters[cid].minutes
    lv = level_of(profile, cid)
    return max(30, m // 2) if lv == "strong" else int(m * 1.5) if lv == "weak" else m


def is_rest(profile: dict, day: dt.date) -> bool:
    return day.weekday() in profile["rest_weekdays"]


def study_days(profile: dict, a: dt.date, b: dt.date) -> int:
    """a 到 b（含两端）之间的学习日天数，复习日不算。b 早于 a 时为 0。"""
    return sum(1 for i in range((b - a).days + 1) if not is_rest(profile, a + dt.timedelta(days=i)))


def next_study_day(profile: dict, day: dt.date) -> dt.date:
    while is_rest(profile, day):
        day += dt.timedelta(days=1)
    return day


def schedule_chapters(profile: dict, kb: KB, start: dt.date, seq: list[str]) -> list[dict]:
    """按每天新学预算把章节排到日期上。一章跨多天时 start/end 是首尾两天，daily 是每天分到的分钟。"""
    budget = max(15, int(profile["daily_minutes"] * NEW_SHARE))
    plan = []
    day, left = next_study_day(profile, start), budget
    for cid in seq:
        need = total = chapter_minutes(profile, kb, cid)
        first = day
        while True:
            use = min(need, left)
            need, left = need - use, left - use
            if need <= 0:
                break
            day, left = next_study_day(profile, day + dt.timedelta(days=1)), budget
        ch = kb.chapters[cid]
        plan.append({"chapter": cid, "title": ch.title, "start": first.isoformat(), "end": day.isoformat(),
                     "minutes": total, "level": level_of(profile, cid), "ready": ch.ready})
        if left <= 10:
            day, left = next_study_day(profile, day + dt.timedelta(days=1)), budget
    return plan


def build_plan(profile: dict, kb: KB, start: dt.date, learned: dict) -> tuple[list[dict], dict]:
    """排新学计划。返回 (计划, 说明)。

    设了面试日期、按默认顺序排不完时，改用 priority_sequence：先排面试最常考的，
    排到面试日之后的章节列在说明的 after_interview 里，留给用户决定怎么调整。
    """
    todo = [c for c in chapter_sequence(profile, kb) if c not in learned]
    plan = schedule_chapters(profile, kb, start, todo)
    info = {"order": "default", "after_interview": [], "warnings": []}
    if not (profile["interview"] and plan):
        return plan, info
    iv = dt.date.fromisoformat(profile["interview"])
    last = dt.date.fromisoformat(plan[-1]["end"])
    if last >= iv:
        plan = schedule_chapters(profile, kb, start, [c for c in priority_sequence(profile, kb) if c not in learned])
        info["order"] = "priority"
        info["after_interview"] = [p["chapter"] for p in plan if dt.date.fromisoformat(p["end"]) >= iv]
        before = len(plan) - len(info["after_interview"])
        info["warnings"].append(
            f"按每天 {profile['daily_minutes']} 分钟排不完：面试日 {iv} 前能学 {before} 章，"
            f"另有 {len(info['after_interview'])} 章排到面试之后。已改成先学面试最常考的章节"
            "（方向前置的通用章节 → 各方向高频章节，主方向在前 → 其余）。"
            "要排进更多，可以增加每天时长，或把已掌握的章节加入 --skip。")
    elif (iv - last).days < 7:
        info["warnings"].append(f"新学在 {last} 结束，离面试只剩 {(iv - last).days} 天做全量复习和模拟，偏紧。")
    return plan, info


def cmd_plan(a, kb: KB):
    if a.list:
        print("\n".join(f"{c}\t{kb.chapters[c].title}\t{'有题' if kb.chapters[c].ready else '待补'}"
                        for c in kb.chapters))
        return
    profile = load_profile()
    state = load_state(kb, profile)
    if a.daily_minutes or a.skip is not None:
        # 试算：临时换掉每天时长或跳过的章节，只显示结果，不保存，也不改画像
        if not a.dry_run:
            die("--daily-minutes 和 --skip 只用于试算，要和 --dry-run 一起用；确定后用 init --force 改画像。")
        profile = dict(profile)
        if a.daily_minutes:
            profile["daily_minutes"] = a.daily_minutes
        if a.skip is not None:
            bad = [x for x in csv(a.skip) if x not in kb.chapters]
            if bad:
                die(f"--skip 里的 {', '.join(bad)} 不是章节 ID。")
            profile["skip"] = csv(a.skip)
    start = parse_date(a.start) if a.start else max(parse_date(profile["start"]), parse_date(a.date))
    plan, info = build_plan(profile, kb, start, state.learned)
    warnings = info["warnings"]
    if not a.dry_run:
        write_json(PLAN, {"chapters": plan, "order": info["order"]})

    def render(d):
        lines = [f"# 学习计划（{len(d['plan'])} 章，{d['plan'][0]['start'] if d['plan'] else '-'} 起）", "",
                 "| 开始 | 结束 | 章节 | 分钟 | 程度 | 内容 |", "|---|---|---|---|---|---|"]
        for p in d["plan"]:
            lv = {"weak": "弱项", "strong": "强项", "normal": "一般"}[p["level"]]
            lines.append(f"| {p['start']} | {p['end']} | {p['chapter']} {p['title']} | {p['minutes']} | "
                         f"{lv} | {'有题' if p['ready'] else '待补'} |")
        if d["after_interview"]:
            lines.append(f"\n排到面试之后的章节：{', '.join(d['after_interview'])}")
        lines += [f"\n> 注意：{w}" for w in d["warnings"]]
        return "\n".join(lines)

    out({"plan": plan, "order": info["order"], "after_interview": info["after_interview"], "warnings": warnings},
        a.json, render)


# ---------- 复习队列 ----------

def due_rows(state: State, day: dt.date, coding: bool = False) -> list[Item]:
    """今天到期的题：面试真题在前，然后上次得分低的在前（新题最后），再按到期早晚。"""
    rows = [it for it in state.items.values() if it.is_due(day) and it.qid.startswith("code-") == coding]
    rows.sort(key=lambda it: (not it.priority, it.last_score if it.tried else 3, it.due))
    return rows


def due_reason(it: Item, day: dt.date) -> str:
    """一句话说明这道题为什么今天要练，和 due_rows 的排序依据一致。"""
    parts = ["真实面试被问到，优先练"] if it.priority else []
    if not it.tried:
        parts.append("新题，第一次练")
    else:
        parts.append(f"上次 {it.last_score} 分")
        if it.assisted:
            parts.append("上次靠提示答出")
        if it.streak:
            parts.append(f"已连续达标 {it.streak} 次")
    late = (day - it.due).days if it.due else 0
    if late > 0:
        parts.append(f"已逾期 {late} 天")
    return "；".join(parts)


def describe(kb: KB, state: State, qid: str) -> dict:
    q = kb.questions.get(qid)
    if q is not None:
        return {"id": qid, "title": q.title, "where": f"{kb.abspath(q.file)}:{q.line}",
                "chapter": q.chapter, "level": q.level}
    c = state.custom.get(qid)
    title = c["text"] if c else "（题目已从知识库删除）"
    return {"id": qid, "title": title, "where": "真实面试题（自己整理答案）" if c else "",
            "chapter": None, "level": None}


def review_entry(kb: KB, state: State, it: Item, day: dt.date) -> dict:
    return {**describe(kb, state, it.qid), "last_score": it.last_score, "due": iso(it.due),
            "priority": it.priority, "reason": due_reason(it, day)}


def pick_coding(kb: KB, state: State, day: dt.date) -> dict | None:
    due = due_rows(state, day, coding=True)
    q = kb.questions[due[0].qid] if due else next((q for q in kb.coding if q.id not in state.items), None)
    if q is None:
        return None
    return {"id": q.id, "title": q.title, "where": f"{kb.abspath(q.file)}:{q.line}", "new": q.id not in state.items}


def lowest_score(kb: KB, state: State, cid: str) -> int:
    """章节里各题上次得分的最小值；没练过的题按 -1 算，好让没练过的章节排前面。"""
    sc = [state.items[q.id].last_score if q.id in state.items and state.items[q.id].tried else -1
          for q in kb.chapters[cid].questions]
    return min(sc) if sc else -1


def pick_design(kb: KB, profile: dict, state: State) -> dict | None:
    """复习日推荐一道设计题：只在与所选方向相关、已学完的设计题里选，优先没练过和上次得分低的。"""
    picked = set(profile["tracks"])
    cands = [c for c in kb.design_order if c in state.learned and picked & set(kb.chapters[c].tags)]
    if not cands:
        return None
    cid = min(cands, key=lambda c: (lowest_score(kb, state, c), state.learned[c]))
    ch = kb.chapters[cid]
    return {"chapter": cid, "title": ch.title, "readme": kb.abspath(ch.path / "README.md"), "minutes": ch.minutes}


# ---------- 每日任务 ----------

def cmd_today(a, kb: KB):
    profile = load_profile()
    plan = load_plan()
    state = load_state(kb, profile)
    day = parse_date(a.date)
    rest = is_rest(profile, day)
    daily = profile["daily_minutes"]
    result = {"date": day.isoformat(), "weekday": "一二三四五六日"[day.weekday()], "rest_day": rest,
              "new": [], "behind_days": 0, "reviews": [], "review_overflow": 0, "coding": None,
              "mock": None, "design": None, "notes": []}
    pending = [p for p in plan if p["chapter"] not in state.learned]
    if not plan:
        result["notes"].append("还没有计划：先运行 plan。")
    elif not pending:
        result["notes"].append("计划里的章节都学完了，进入全量复习和模拟阶段。")
    elif not rest:
        budget = left = max(15, int(daily * NEW_SHARE))
        mode_of = {"weak": "先看本章示例和推导，再合书作答",
                   "strong": "快速过一遍，直接闭卷做题",
                   "normal": "精读后合书口述要点，再做题"}
        for p in pending:
            if dt.date.fromisoformat(p["start"]) > day and result["new"]:
                break
            days = study_days(profile, dt.date.fromisoformat(p["start"]), dt.date.fromisoformat(p["end"]))
            # 第几天：按计划日期算；落后时计划开始日已过，从今天算第 1 天
            nth = max(1, min(days, study_days(profile, dt.date.fromisoformat(p["start"]), day)))
            today_min = min(left, p["minutes"])
            result["new"].append({**p, "mode": mode_of[p["level"]], "today_minutes": today_min,
                                  "day_of": [nth, days],
                                  "readme": kb.abspath(kb.chapters[p["chapter"]].path / "README.md")})
            left -= today_min
            if left <= 0 or dt.date.fromisoformat(p["end"]) > day:
                break
        result["behind_days"] = max(0, (day - dt.date.fromisoformat(pending[0]["start"])).days)
        if result["behind_days"] > 3:
            result["notes"].append(f"比计划落后 {result['behind_days']} 天，建议运行 `plan` 从今天重排。")

    cap = max(3, int(daily * (REST_REVIEW_SHARE if rest else REVIEW_SHARE) / REVIEW_MINUTES))
    if not pending:
        cap = max(cap, int(daily * 0.7 / REVIEW_MINUTES))
    due = due_rows(state, day)
    result["reviews"] = [review_entry(kb, state, it, day) for it in due[:cap]]
    result["review_overflow"] = max(0, len(due) - cap)
    if rest:
        result["mock"] = "做一次 30-45 分钟模拟面试：运行 `mock`，流程见 references/mock.md。"
        result["design"] = pick_design(kb, profile, state)
    else:
        result["coding"] = pick_coding(kb, state, day)
    if profile["interview"]:
        left = (dt.date.fromisoformat(profile["interview"]) - day).days
        if left >= 0:
            result["notes"].append(f"距面试 {left} 天。")

    def render(d):
        L = [f"# {d['date']}（周{d['weekday']}）{'复习日' if d['rest_day'] else '学习日'}", ""]
        if d["new"]:
            L.append("## 新学")
            for n in d["new"]:
                tag = "" if n["ready"] else "（本章题目待补：读 README 里的资料，学完口述要点）"
                nth, days = n["day_of"]
                span = f"，本章共 {n['minutes']} 分钟，第 {nth}/{days} 天" if days > 1 else ""
                L += [f"- {n['chapter']} {n['title']}：今天约 {n['today_minutes']} 分钟{span}。{n['mode']}。{tag}",
                      f"  - 原文：{n['readme']}"]
            L += ["- 学完运行 `learned <章节ID>`，本章题目会进入复习队列，当天先练一轮。", ""]
        L.append(f"## 复习（{len(d['reviews'])} 题）")
        if not d["reviews"]:
            L.append("- 今天没有到期的题。")
        for r in d["reviews"]:
            L.append(f"- {'【面试真题】' if r['priority'] else ''}{r['id']} {r['title']}（{r['reason']}）")
        if d["review_overflow"]:
            L.append(f"- 另有 {d['review_overflow']} 题已到期，时间够就继续 `next`。")
        L.append("")
        if d["coding"]:
            c = d["coding"]
            L += ["## 手撕", f"- {c['id']} {c['title']}（{'新题' if c['new'] else '到期复习'}）：{c['where']}", ""]
        if d["mock"]:
            L += ["## 模拟面试", f"- {d['mock']}"]
            if d["design"]:
                g = d["design"]
                L.append(f"- 或者限时 {g['minutes']} 分钟白板一道设计题：{g['chapter']} {g['title']}"
                         f"（{g['readme']}），流程见 references/design.md。")
            L.append("")
        L += [f"> {n}" for n in d["notes"]]
        return "\n".join(L).rstrip()

    out(result, a.json, render)


def cmd_learned(a, kb: KB):
    profile = read_json(PROFILE)
    state = load_state(kb, profile)
    day = parse_date(a.date)
    for cid in a.chapters:
        if cid not in kb.chapters:
            die(f"没有章节 {cid}。用 `plan --list` 查看章节 ID。")
    for cid in a.chapters:
        n = sum(1 for q in kb.chapters[cid].questions if q.id not in state.items)
        append_event({"type": "learned", "date": day.isoformat(), "chapter": cid})
        state = load_state(kb, profile)
        print(f"{cid} 已标记学完；{n} 道新题进入复习队列，今天到期。")


# ---------- 练习 ----------

def cmd_next(a, kb: KB):
    state = load_state(kb, read_json(PROFILE))
    day = parse_date(a.date)
    skip = set(csv(a.exclude))
    rows = [it for it in due_rows(state, day) + (due_rows(state, day, coding=True) if a.coding else [])
            if it.qid not in skip and (not a.chapter or describe(kb, state, it.qid)["chapter"] == a.chapter)]
    if not rows:
        out({"next": None}, a.json, lambda d: "今天到期的题都练完了。")
        return
    it = rows[0]
    d = {**describe(kb, state, it.qid), "last_score": it.last_score, "reason": due_reason(it, day),
         "remaining": len(rows) - 1}
    out({"next": d}, a.json, lambda x: f"{x['next']['id']} {x['next']['title']}\n位置：{x['next']['where']}\n"
                                       f"为什么是这题：{x['next']['reason']}\n今天还剩 {x['next']['remaining']} 题")


def cmd_show(a, kb: KB):
    q = kb.questions.get(a.qid)
    if q is None:
        die(f"没有题目 {a.qid}")
    data = {"id": q.id, "title": q.title, "level": q.level, "tags": q.tags,
            "where": f"{kb.abspath(q.file)}:{q.line}", "chapter": q.chapter}
    if a.answer:
        data.update(answer=q.answer, followups=q.followups, body=q.body)
    out(data, a.json, lambda d: f"{d['id']} {d['title']}\n难度：{d['level']}  位置：{d['where']}"
                                + (f"\n\n{d['body']}" if "body" in d else ""))


def summarize_record(kb: KB, profile: dict | None, e: dict) -> str:
    """写入一条作答事件，并用一句话说明它对排期的影响。"""
    before = load_state(kb, profile)
    old = copy.copy(before.items.get(e["qid"]))
    index = len(read_events())
    append_event(e)
    state = load_state(kb, profile)
    it = state.items[e["qid"]]
    att = next(x for x in state.attempts if x["index"] == index)
    nxt = "不再安排复习" if it.retired else f"下次 {it.due}"
    notes = []
    if e.get("assisted") and e["score"] > att["score"]:
        notes.append("有提示，按 1 分记")
    if not att["counted"]:
        notes.append("今天已练过，这次不加连续达标、不推迟复习")
    if any(x["date"] > e["date"] for x in before.attempts if x["qid"] == e["qid"]):
        notes.append(f"按 {e['date']} 补记，之后的记录已按日期重算")
    if old and old.priority and not it.priority:
        notes.append("面试真题已答到 2 分，回到普通排期")
    tail = "；" + "；".join(notes) if notes else ""
    return f"{e['qid']} 记 {att['score']} 分，{nxt}（连续达标 {it.streak} 次）{tail}。"


def check_score(score: int) -> None:
    if score not in (0, 1, 2):
        die("得分只能是 0、1、2")


def cmd_record(a, kb: KB):
    profile = read_json(PROFILE)
    state = load_state(kb, profile)
    if a.qid not in kb.questions and a.qid not in state.custom:
        die(f"没有题目 {a.qid}")
    check_score(a.score)
    e = {"type": "attempt", "date": parse_date(a.date).isoformat(), "qid": a.qid, "score": a.score,
         "source": "mock" if a.mock else "drill"}
    if a.assisted:
        e["assisted"] = True
    if a.mock:
        if a.mock not in state.mocks:
            known = "、".join(sorted(state.mocks)[-3:]) or "无"
            die(f"没有模拟面试场次 {a.mock}。场次由 mock 组卷时给出（最近的：{known}）；先运行 mock。")
        e["session"] = a.mock
    if a.note:
        e["note"] = a.note
    print(summarize_record(kb, profile, e))


def cmd_debrief(a, kb: KB):
    profile = read_json(PROFILE)
    state = load_state(kb, profile)
    day = parse_date(a.date).isoformat()
    check_score(a.score)
    if a.qid:
        if a.qid not in kb.questions and a.qid not in state.custom:
            die(f"没有题目 {a.qid}")
        qid = a.qid
    else:
        qid = f"custom-{len(state.custom) + 1:03d}"
        append_event({"type": "custom", "date": day, "qid": qid, "text": a.text})
    e = {"type": "attempt", "date": day, "qid": qid, "score": a.score, "source": "interview"}
    for k in ("company", "note"):
        if getattr(a, k):
            e[k] = getattr(a, k)
    print(summarize_record(kb, profile, e))


def cmd_undo(a, kb: KB):
    """删掉最后写入的一条作答（可限定题号）。只为它建的自记题也一起删掉。"""
    events = read_events()
    idx = next((i for i in range(len(events) - 1, -1, -1) if events[i]["type"] == "attempt"
                and (not a.qid or events[i]["qid"] == a.qid)), None)
    if idx is None:
        die(f"没有可以撤销的作答记录{'：' + a.qid if a.qid else ''}。")
    e = events.pop(idx)
    if e["qid"].startswith("custom-") and not any(x["type"] == "attempt" and x["qid"] == e["qid"] for x in events):
        events = [x for x in events if not (x["type"] == "custom" and x["qid"] == e["qid"])]
    write_events(events)
    profile = read_json(PROFILE)
    it = load_state(kb, profile).items.get(e["qid"])
    if it is None:
        now = "这道题已不在复习队列里"
    elif it.retired:
        now = "现在不再安排复习"
    else:
        now = f"现在下次复习是 {it.due}（连续达标 {it.streak} 次）"
    print(f"已撤销 {e['date']} {e['qid']} 记的 {e['score']} 分；{now}。")


# ---------- 模拟面试 ----------

def mock_sessions(attempts: list[dict]) -> list[tuple[str, list[dict]]]:
    """把模拟面试作答按场次分组。同一场同一题记了多次时取最后一次。按每场第一条记录的日期排序。"""
    groups: dict[str, list[dict]] = {}
    for e in attempts:
        if e["source"] == "mock":
            groups.setdefault(e["session"], []).append(e)
    res = []
    for sid, es in groups.items():
        last: dict[str, dict] = {}
        for e in es:
            last.pop(e["qid"], None)
            last[e["qid"]] = e
        res.append((sid, list(last.values())))
    res.sort(key=lambda g: (g[1][0]["date"], g[0]))
    return res


def suggest_session(state: State, day: dt.date) -> str:
    """给新一场模拟面试起场次标识：当天第一场用日期，之后是 日期-2、日期-3 ……"""
    used = set(state.mocks)
    base, n = day.isoformat(), 2
    if base not in used:
        return base
    while f"{base}-{n}" in used:
        n += 1
    return f"{base}-{n}"


def cmd_mock(a, kb: KB):
    profile = load_profile()
    state = load_state(kb, profile)
    track = a.track or profile["primary"]
    if track not in TRACKS:
        die(f"--track 需从 {', '.join(TRACKS)} 中选")
    if a.design:
        cands = [c for c in kb.design_order if track in kb.chapters[c].tags]
        if not cands:
            die(f"{track} 方向还没有设计题。")
        cid = min(cands, key=lambda c: lowest_score(kb, state, c))
        ch = kb.chapters[cid]
        data = {"track": track, "design": {"chapter": cid, "title": ch.title, "minutes": ch.minutes,
                                           "readme": kb.abspath(ch.path / "README.md"),
                                           "questions": [describe(kb, state, q.id) for q in ch.questions]}}
        out(data, a.json, lambda d: f"# 设计题模拟：{d['design']['title']}（限时 {d['design']['minutes']} 分钟）\n"
                                    f"题目与评分参考：{d['design']['readme']}\n流程见 references/design.md。")
        return
    weight = {q.id: kb.chapters[q.chapter].weight for q in kb.all_questions() if q.chapter}
    pool_core = [q for c in kb.core_order for q in kb.chapters[c].questions]
    pool_track = [q for c in kb.tracks[track]["chapter_ids"] for q in kb.chapters[c].questions]
    tagged = [q for q in pool_core if track in q.tags]

    def key(q: Question):
        # 没练过、上次分低的在前；同分时面试出现频率高（weight 大）的章节在前，再按难度从高到低
        it = state.items.get(q.id)
        return (it.last_score if it and it.tried else -1, -weight.get(q.id, 1), -(q.level or 1))

    picked: list[Question] = []
    for pool, k in ((pool_track, math.ceil(a.n * 0.5)), (tagged, math.ceil(a.n * 0.3)), (pool_core, a.n)):
        for q in sorted(pool, key=key):
            if len(picked) >= a.n or k <= 0:
                break
            if q not in picked:
                picked.append(q)
                k -= 1
    day = parse_date(a.date)
    session = suggest_session(state, day)
    append_event({"type": "mock", "date": day.isoformat(), "session": session, "track": track,
                  "qids": [q.id for q in picked]})
    data = {"track": track, "session": session,
            "questions": [describe(kb, state, q.id) for q in picked], "note": None}
    notes = []
    if not pool_track:
        notes.append(f"{track} 方向还没有题目，这套题全部来自通用层。")
    if len(picked) < a.n:
        notes.append(f"题库里可用的题只有 {len(picked)} 道，少于要求的 {a.n} 道。")
    data["note"] = "".join(notes) or None
    out(data, a.json, lambda d: "\n".join(
        [f"# 模拟面试：{d['track']}（{len(d['questions'])} 题，场次 {d['session']}）"]
        + [f"{i}. {q['id']} {q['title']}" for i, q in enumerate(d["questions"], 1)]
        + [f"\n复盘记分时用 `record <题号> <得分> --mock {d['session']}`。"]
        + ([f"\n> {d['note']}"] if d["note"] else [])))


def _dist(rows: list[dict], key: str) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r["score"])
    return [{key: k, "n": len(sc), "sum": sum(sc), "avg": round(sum(sc) / len(sc), 2),
             "zeros": sc.count(0), "ones": sc.count(1), "twos": sc.count(2)} for k, sc in groups.items()]


def summarize_mock(kb: KB, state: State, sid: str, entries: list[dict]) -> dict:
    rows = []
    for i, e in enumerate(entries, 1):
        d = describe(kb, state, e["qid"])
        ch = d["chapter"]
        rows.append({"no": i, "id": e["qid"], "title": d["title"], "chapter": ch,
                     "chapter_title": kb.chapters[ch].title if ch in kb.chapters else "",
                     "level": d["level"], "score": e["score"], "note": e.get("note", ""), "date": e["date"]})
    total = sum(r["score"] for r in rows)
    planned = state.mocks.get(sid, {}).get("qids", [])
    done = {r["id"] for r in rows}
    unscored = [describe(kb, state, q) for q in planned if q not in done]
    return {"session": sid, "date": rows[0]["date"], "questions": rows, "unscored": unscored,
            "total": total, "max": 2 * len(rows),
            "avg": round(total / len(rows), 2),
            "by_chapter": _dist([{**r, "chapter": r["chapter"] or "（知识库外）"} for r in rows], "chapter"),
            "by_level": sorted(_dist([{**r, "level": r["level"] or 0} for r in rows], "level"),
                               key=lambda x: x["level"])}


def cmd_mock_report(a, kb: KB):
    state = load_state(kb, read_json(PROFILE))
    day = parse_date(a.date)
    sessions = mock_sessions(state.attempts)
    if a.list:
        data = {"sessions": [{"session": sid, "date": es[0]["date"], "n": len(es),
                              "avg": round(sum(e["score"] for e in es) / len(es), 2)} for sid, es in sessions]}
        out(data, a.json, lambda d: "\n".join(f"- {x['session']}（{x['date']}）{x['n']} 题，平均 {x['avg']}"
                                              for x in d["sessions"]) or "还没有模拟面试记录。")
        return
    if a.session:
        idx = next((i for i, (sid, _) in enumerate(sessions) if sid == a.session), None)
        if idx is None:
            die(f"没有模拟面试场次 {a.session}。用 `mock-report --list` 查看。")
    else:
        cands = [i for i, (_, es) in enumerate(sessions) if es[0]["date"] <= day.isoformat()]
        if not cands:
            out({"report": None, "previous": None}, a.json,
                lambda d: "还没有模拟面试记录（record 时加 --mock <场次>）。")
            return
        idx = cands[-1]
    cur = summarize_mock(kb, state, *sessions[idx])
    prev = summarize_mock(kb, state, *sessions[idx - 1]) if idx > 0 else None
    cmp_ = None
    if prev:
        pscore = {r["id"]: r["score"] for r in prev["questions"]}
        pch = {c["chapter"]: c["avg"] for c in prev["by_chapter"]}
        cmp_ = {"session": prev["session"], "date": prev["date"], "avg": prev["avg"],
                "avg_delta": round(cur["avg"] - prev["avg"], 2),
                "same_questions": [{"id": r["id"], "before": pscore[r["id"]], "after": r["score"]}
                                   for r in cur["questions"] if r["id"] in pscore],
                "chapters": [{"chapter": c["chapter"], "before": pch[c["chapter"]], "after": c["avg"],
                              "delta": round(c["avg"] - pch[c["chapter"]], 2)}
                             for c in cur["by_chapter"] if c["chapter"] in pch]}

    def render(d):
        r = d["report"]
        L = [f"# 模拟面试汇总：{r['session']}（{r['date']}）",
             f"共 {len(r['questions'])} 题，总分 {r['total']}/{r['max']}，平均 {r['avg']}。", "",
             "| # | 题号 | 题目 | 章节 | 难度 | 得分 | 卡住的点 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {q['no']} | {q['id']} | {q['title']} | {q['chapter'] or '-'} | {q['level'] or '-'} | "
              f"{q['score']} | {q['note'] or '-'} |" for q in r["questions"]]
        for name, rows, k in (("按章节", r["by_chapter"], "chapter"), ("按难度", r["by_level"], "level")):
            L += ["", f"{name}：", "", f"| {'章节' if k == 'chapter' else '难度'} | 题数 | 平均 | 0/1/2 分 |",
                  "|---|---|---|---|"]
            L += [f"| {c[k] or '-'} | {c['n']} | {c['avg']} | {c['zeros']}/{c['ones']}/{c['twos']} |" for c in rows]
        if r["unscored"]:
            L += ["", "组卷时出了、但还没记分的题：" + "、".join(f"{q['id']} {q['title']}" for q in r["unscored"])]
        p_ = d["previous"]
        L.append("")
        if not p_:
            L.append("这是第一场模拟面试，没有可对比的上一场。")
        else:
            L.append(f"和上一场 {p_['session']}（{p_['date']}）比：平均 {p_['avg']} → {r['avg']}"
                     f"（{p_['avg_delta']:+.2f}）。")
            L += [f"- 重复题 {q['id']}：{q['before']} → {q['after']}" for q in p_["same_questions"]]
            L += [f"- 章节 {c['chapter']}：{c['before']} → {c['after']}（{c['delta']:+.2f}）" for c in p_["chapters"]]
        return "\n".join(L)

    out({"report": cur, "previous": cmp_}, a.json, render)


def cmd_diagnose(a, kb: KB):
    profile = load_profile()
    state = load_state(kb, profile)
    picked = []
    for c in [c for c in chapter_sequence(profile, kb) if kb.chapters[c].ready]:
        picked.append(min(kb.chapters[c].questions, key=lambda q: abs((q.level or 2) - 2)))
        if len(picked) >= a.n:
            break
    out({"questions": [describe(kb, state, q.id) for q in picked]}, a.json,
        lambda d: "\n".join(f"- {q['chapter']}：{q['id']} {q['title']}" for q in d["questions"])
        or "知识库里还没有可用的诊断题。")


# ---------- 统计与薄弱章节 ----------

def chapter_weakness(kb: KB, state: State, profile: dict | None, day: dt.date) -> list[dict]:
    """给已学或已练过的章节算薄弱度（0-100，越高越该补），按分数从高到低返回。

    薄弱度 = 40 × 零分率 + 20 × 未覆盖率 + 20 × 退步幅度 + 20 × 到期积压率
      零分率     = 上次得 0 分的题数 / 已练题数
      未覆盖率   = 1 - 已练题数 / 本章题数
      退步幅度   = max(0, 再往前 5 次平均分 - 最近 5 次平均分) / 2；计入排期的作答不足 10 次时
                   前一半对比后一半，不足 2 次记 0。当天的重复作答不算
      到期积压率 = min(1, 到期未复习题数 / 本章题数)
    零分率权重最高：答不出比没覆盖更需要补。分数相同时按学习顺序。
    没学也没练过的章节不参与排序（那是计划进度问题，不是薄弱）。
    """
    order = chapter_sequence(profile, kb) if profile else []
    order += [c for c in kb.chapters if c not in order]
    hist: dict[str, list[int]] = {}
    for e in state.attempts:
        q = kb.questions.get(e["qid"])
        if q is not None and q.chapter and e["counted"]:
            hist.setdefault(q.chapter, []).append(e["score"])
    rows = []
    for pos, cid in enumerate(order):
        ch = kb.chapters[cid]
        items = {q.id: state.items.get(q.id) for q in ch.questions}
        tried = [it for it in items.values() if it and it.tried]
        if not ch.questions or (cid not in state.learned and not tried):
            continue
        total = len(ch.questions)
        zeros = sum(1 for it in tried if it.last_score == 0)
        zero_rate = zeros / len(tried) if tried else 0.0
        uncovered = 1 - len(tried) / total
        sc = hist.get(cid, [])
        recent, prior = sc[-TREND_WINDOW:], sc[-2 * TREND_WINDOW:-TREND_WINDOW]
        if not prior and len(sc) >= 2:
            half = len(sc) // 2
            prior, recent = sc[:half], sc[half:]
        trend = sum(recent) / len(recent) - sum(prior) / len(prior) if prior and recent else 0.0
        overdue = [qid for qid, it in items.items() if it and it.is_due(day)]
        score = 40 * zero_rate + 20 * uncovered + 20 * max(0.0, -trend) / 2 + 20 * min(1.0, len(overdue) / total)

        def rank(qid):
            it = items[qid]
            if it is None or not it.tried:
                r = 3 if not (it and it.is_due(day)) else 1
            elif it.last_score == 0:
                r = 0
            elif it.is_due(day):
                r = 1
            elif it.last_score == 1:
                r = 2
            else:
                r = 9                      # 已达标且没到期，不推荐
            return (r, iso(it.due) if it and it.due else "9999-12-31")

        rows.append({"chapter": cid, "title": ch.title, "score": round(score, 1), "total": total,
                     "tried": len(tried), "zeros": zeros, "zero_rate": round(zero_rate, 2),
                     "coverage": round(1 - uncovered, 2), "trend": round(trend, 2), "overdue": len(overdue),
                     "first": [q for q in sorted(items, key=rank) if rank(q)[0] < 9][:WEAK_FIRST], "_pos": pos})
    rows.sort(key=lambda r: (-r["score"], r["_pos"]))
    for r in rows:
        r.pop("_pos")
    return rows


def render_weak(w: dict) -> str:
    trend = f"，趋势 {w['trend']:+.2f}" if w["trend"] else ""
    return (f"- {w['chapter']} {w['title']}：{w['score']}（0 分 {w['zeros']}/{w['tried']}，"
            f"覆盖 {w['tried']}/{w['total']}，到期 {w['overdue']}{trend}）先练 {'、'.join(w['first']) or '-'}")


def cmd_stats(a, kb: KB):
    profile = read_json(PROFILE)
    day = parse_date(a.date)
    state = load_state(kb, profile, until=day)
    weak = chapter_weakness(kb, state, profile, day)
    score_of = {w["chapter"]: w["score"] for w in weak}
    rows = []
    for cid in (chapter_sequence(profile, kb) if profile else list(kb.chapters)):
        ch = kb.chapters[cid]
        if not ch.questions:
            continue
        tried = [state.items[q.id] for q in ch.questions if q.id in state.items and state.items[q.id].tried]
        rows.append({"chapter": cid, "title": ch.title, "total": len(ch.questions), "tried": len(tried),
                     "solid": sum(1 for it in tried if it.last_score == 2),
                     "weak": sum(1 for it in tried if it.last_score == 0),
                     "retired": sum(1 for it in tried if it.retired),
                     "learned": state.learned.get(cid), "weakness": score_of.get(cid)})
    days = {e["date"] for e in state.attempts}
    streak, d = 0, day
    while d.isoformat() in days:
        streak, d = streak + 1, d - dt.timedelta(days=1)
    worst = sorted((it for it in state.items.values() if it.tried and it.last_score < 2),
                   key=lambda it: (it.last_score, it.streak))[:5]
    data = {"chapters": rows, "practice_days": len(days), "streak": streak,
            "due_today": len(due_rows(state, day)),
            "weakest": [{**describe(kb, state, it.qid), "last_score": it.last_score} for it in worst],
            "weak_chapters": weak[:WEAK_TOP]}

    def render(d):
        L = [f"练习 {d['practice_days']} 天，连续 {d['streak']} 天；今天到期 {d['due_today']} 题。", "",
             "| 章节 | 题数 | 已练 | 达标 | 0 分 | 已停复习 | 学完日期 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['chapter']} | {r['total']} | {r['tried']} | {r['solid']} | {r['weak']} | {r['retired']} | "
              f"{r['learned'] or '-'} |" for r in d["chapters"]]
        if d["weakest"]:
            L += ["", "最需要补的题："] + [f"- {w['id']} {w['title']}（上次 {w['last_score']} 分）" for w in d["weakest"]]
        if d["weak_chapters"]:
            L += ["", "最该补的章节（薄弱度 0-100，越高越该补）："] + [render_weak(w) for w in d["weak_chapters"]]
        return "\n".join(L)

    out(data, a.json, render)


# ---------- 周报 ----------

def week_report(kb: KB, profile: dict | None, anchor: dt.date, today: dt.date) -> dict:
    mon = anchor - dt.timedelta(days=anchor.weekday())
    sun = mon + dt.timedelta(days=6)
    nmon, nsun = sun + dt.timedelta(days=1), sun + dt.timedelta(days=7)
    as_of = min(sun, today)
    state = load_state(kb, profile, until=as_of)
    week = [e for e in state.attempts if mon.isoformat() <= e["date"]]
    scores = [e["score"] for e in week]
    src = {k: sum(1 for e in week if e["source"] == k) for k in SOURCES}
    live = [it for it in state.items.values() if not it.retired and it.due]
    return {
        "week_start": mon.isoformat(), "week_end": sun.isoformat(),
        "practice_days": len({e["date"] for e in week}),
        "answers": len(week), "distinct_questions": len({e["qid"] for e in week}),
        "scores": {str(s): scores.count(s) for s in (0, 1, 2)},
        "by_source": src, "mock_sessions": len({e["session"] for e in week if e["source"] == "mock"}),
        "learned": [{"chapter": c, "title": kb.chapters[c].title if c in kb.chapters else "", "date": d}
                    for c, d in sorted(state.learned.items(), key=lambda x: x[1]) if d >= mon.isoformat()],
        "weak_chapters": chapter_weakness(kb, state, profile, as_of)[:WEAK_TOP],
        "next_week": {"start": nmon.isoformat(), "end": nsun.isoformat(),
                      "due": sum(1 for it in live if nmon <= it.due <= nsun),
                      "overdue_now": sum(1 for it in live if it.due < nmon)},
    }


def render_week(d: dict) -> str:
    s, n, src = d["scores"], d["answers"], d["by_source"]
    rate = f"，达标率 {s['2'] * 100 // n}%" if n else ""
    L = [f"# 学习周报 {d['week_start']} 至 {d['week_end']}", "", "## 概况", "",
         f"- 练习天数：{d['practice_days']} 天",
         f"- 作答：{n} 次（{d['distinct_questions']} 道题），0 分 {s['0']}、1 分 {s['1']}、2 分 {s['2']}{rate}",
         f"- 来源：日常练习 {src['drill']}、模拟面试 {src['mock']}（{d['mock_sessions']} 场）、"
         f"真实面试复盘 {src['interview']}", "", "## 新学章节", ""]
    L += [f"- {x['date']} {x['chapter']} {x['title']}" for x in d["learned"]] or ["- 本周没有新学章节。"]
    L += ["", "## 薄弱章节", ""]
    L += [render_weak(w) for w in d["weak_chapters"]] or ["- 还没有可评估的章节。"]
    nw = d["next_week"]
    L += ["", "## 下周", "", f"- {nw['start']} 至 {nw['end']} 新到期 {nw['due']} 题。"]
    if nw["overdue_now"]:
        L.append(f"- 另外，截至 {nw['start']} 之前到期、还没复习的有 {nw['overdue_now']} 题，下周先清掉。")
    return "\n".join(L) + "\n"


def cmd_export(a, kb: KB):
    today = parse_date(a.date)
    data = week_report(kb, read_json(PROFILE), parse_date(a.week) if a.week else today, today)
    md = render_week(data)
    if a.out:
        dest = Path(a.out).expanduser().resolve()
        if dest == kb.root.resolve() or kb.root.resolve() in dest.parents:
            die(f"周报含个人学习数据，不要写进知识库仓库：{dest}")
        if not dest.parent.is_dir():
            die(f"目录不存在：{dest.parent}")
        dest.write_text(md, encoding="utf-8")
        data["out"] = str(dest)
    if a.json:
        print(json.dumps({**data, "markdown": md}, ensure_ascii=False, indent=2))
    else:
        print(f"周报已写入 {data['out']}" if a.out else md, end="\n" if a.out else "")


# ---------- 入口 ----------

def main(argv=None):
    p = argparse.ArgumentParser(prog="coach.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--date", help="按这一天计算，默认今天（YYYY-MM-DD）")
        sp.add_argument("--json", action="store_true", help="输出 JSON")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("init", cmd_init, "写入学习画像")
    sp.add_argument("--tracks", required=True, help=f"逗号分隔，可选 {','.join(TRACKS)}")
    sp.add_argument("--primary", help="主方向，默认 --tracks 的第一个")
    sp.add_argument("--daily-minutes", type=int, required=True, help="每天可用分钟数")
    sp.add_argument("--rest-weekdays", default="6", help="复习日（不学新内容），0=周一…6=周日，逗号分隔；传空串表示没有")
    sp.add_argument("--start", help="开始日期，默认今天")
    sp.add_argument("--interview", help="预计面试日期")
    sp.add_argument("--weak", help="弱项：章节 ID 或方向名，逗号分隔")
    sp.add_argument("--strong", help="强项：章节 ID 或方向名，逗号分隔")
    sp.add_argument("--skip", help="已掌握、不用学的章节 ID，逗号分隔")
    sp.add_argument("--background", help="一句话背景（只存本地）")
    sp.add_argument("--force", action="store_true", help="覆盖已有画像（不影响作答记录）")

    add("profile", cmd_profile, "查看画像")

    sp = add("diagnose", cmd_diagnose, "抽诊断题")
    sp.add_argument("-n", type=int, default=8)

    sp = add("plan", cmd_plan, "排新学计划")
    sp.add_argument("--start", help="从这天开始排，默认今天和画像开始日期中较晚的")
    sp.add_argument("--dry-run", action="store_true", help="只显示，不保存")
    sp.add_argument("--daily-minutes", type=int, help="试算：临时换成这个每天分钟数（要加 --dry-run）")
    sp.add_argument("--skip", help="试算：临时换成这些跳过的章节，逗号分隔（要加 --dry-run）")
    sp.add_argument("--list", action="store_true", help="列出全部章节 ID")

    add("today", cmd_today, "生成当天任务")

    sp = add("learned", cmd_learned, "标记章节学完")
    sp.add_argument("chapters", nargs="+")

    sp = add("next", cmd_next, "取下一道要练的题")
    sp.add_argument("--chapter")
    sp.add_argument("--exclude", help="跳过这些题号，逗号分隔")
    sp.add_argument("--coding", action="store_true", help="包括手撕题")

    sp = add("show", cmd_show, "显示题目")
    sp.add_argument("qid")
    sp.add_argument("--answer", action="store_true", help="显示评分参考（作答之后才用）")

    sp = add("record", cmd_record, "记录一次作答")
    sp.add_argument("qid")
    sp.add_argument("score", type=int)
    sp.add_argument("--assisted", action="store_true", help="给过提示或示范后才答出：最高记 1 分，不加连续达标")
    sp.add_argument("--mock", metavar="场次", help="模拟面试里的作答，写 mock 给出的场次标识")
    sp.add_argument("--note", help="卡住的点")

    sp = add("debrief", cmd_debrief, "记录真实面试被问到的题")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--qid", help="知识库里对应的题号")
    g.add_argument("--text", help="知识库里没有时，写下题目原文")
    sp.add_argument("--score", type=int, default=1, help="当时答得怎样，0/1/2，默认 1")
    sp.add_argument("--company", help="公司或轮次（只存本地）")
    sp.add_argument("--note")

    sp = add("undo", cmd_undo, "撤销最后一次作答记录")
    sp.add_argument("qid", nargs="?", help="只撤销这道题最后一次的记录")

    sp = add("mock", cmd_mock, "组模拟面试题")
    sp.add_argument("--track")
    sp.add_argument("--design", action="store_true", help="改为抽一道系统设计整题")
    sp.add_argument("-n", type=int, default=6)

    sp = add("mock-report", cmd_mock_report, "汇总一场模拟面试的得分")
    sp.add_argument("--session", help="场次标识，默认 --date 当天或之前最近的一场")
    sp.add_argument("--list", action="store_true", help="列出全部模拟面试场次")

    add("stats", cmd_stats, "掌握情况统计")

    sp = add("export", cmd_export, "导出 Markdown 周报")
    sp.add_argument("--week", nargs="?", const="", metavar="YYYY-MM-DD",
                    help="导出这一天所在的周（周一到周日）；不写日期时用 --date 或今天")
    sp.add_argument("--out", help="写到这个文件；不写时打印到标准输出")

    a = p.parse_args(argv)
    kb = KB()
    if kb.errors:
        print("知识库有格式问题（运行 tools/validate.py 查看）：" + kb.errors[0], file=sys.stderr)
    a.fn(a, kb)


if __name__ == "__main__":
    main()
