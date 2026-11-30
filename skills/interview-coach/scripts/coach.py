#!/usr/bin/env python3
"""interview-coach 的确定性部分：画像、排计划、每日任务、记录作答、按掌握程度排复习。

只用 Python 标准库。用户数据放在 $AIKB_HOME（默认 ~/.agent-interview-kb/），不写进知识库仓库。

子命令一览（详细参数用 -h 查看）：
  init      写入学习画像
  profile   查看画像
  diagnose  抽诊断题
  plan      排新学顺序和日期
  today     生成当天任务
  learned   标记章节学完，把本章题目放进复习队列
  next      取下一道要练的题（不含答案）
  show      显示题目；加 --answer 显示评分参考
  record    记录一次作答得分并重排
  debrief   记录真实面试被问到的题
  mock      按方向组一套模拟面试题
  mock-report  汇总一场模拟面试的得分，并和上一场对比
  stats     掌握情况统计（含薄弱章节排序）
  export    导出 Markdown 周报
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb import KB, TRACKS, Question  # noqa: E402

PROFILE = "profile.json"
STATE = "state.json"
LOG = "log.jsonl"
REVIEW_MINUTES = 5          # 每道复习题按 5 分钟估
NEW_SHARE = 0.6             # 学习日里新学内容占的时间比例
REVIEW_SHARE = 0.3          # 学习日里复习占的比例，其余给手撕
REST_REVIEW_SHARE = 0.6     # 复习日里复习占的比例，其余给模拟或设计题
WEEKLY = 7
RETIRE_AFTER = 4            # 连续达标 4 次（含每周一次那轮）后停止复习


# ---------- 存储 ----------

def home() -> Path:
    p = Path(os.environ.get("AIKB_HOME", "~/.agent-interview-kb")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(name: str, default=None):
    f = home() / name
    if not f.exists():
        return default
    return json.loads(f.read_text(encoding="utf-8"))


def write_json(name: str, data) -> None:
    f = home() / name
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(f)


def append_log(entry: dict) -> None:
    with open(home() / LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_log() -> list[dict]:
    """读 log.jsonl，按日期排序（同一天保持写入顺序）。坏行跳过。"""
    f = home() / LOG
    rows = []
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if isinstance(e, dict) and e.get("date"):
                rows.append(e)
    rows.sort(key=lambda e: e["date"])
    return rows


def load_profile() -> dict:
    p = read_json(PROFILE)
    if p is None:
        die("还没有学习画像。先运行 init（见 references/intake.md）。")
    return p


SCHEMA = 1  # 用户数据格式版本；格式变化时递增并在 load_state 里迁移


def load_state() -> dict:
    s = read_json(STATE, {})
    v = s.get("schema", SCHEMA)
    if v > SCHEMA:
        die(f"{home() / STATE} 的格式版本是 {v}，比脚本支持的 {SCHEMA} 新。请先 git pull 更新知识库。")
    s["schema"] = SCHEMA
    s.setdefault("plan", [])
    s.setdefault("learned", {})
    s.setdefault("items", {})
    s.setdefault("custom", {})
    return s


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


def csv(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def out(data, as_json: bool, render) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(render(data))


# ---------- 画像 ----------

def cmd_init(a, kb: KB):
    if (home() / PROFILE).exists() and not a.force:
        die(f"{home() / PROFILE} 已存在。要覆盖请加 --force；覆盖画像不会删除作答记录。")
    tracks = csv(a.tracks)
    bad = [t for t in tracks if t not in TRACKS]
    if bad or not tracks:
        die(f"--tracks 需从 {', '.join(TRACKS)} 中选，收到：{a.tracks}")
    primary = a.primary or tracks[0]
    if primary not in tracks:
        die("--primary 必须是 --tracks 之一")
    known_ids = set(kb.chapters)
    for opt in ("weak", "strong", "skip"):
        for x in csv(getattr(a, opt)):
            if x not in known_ids and x not in TRACKS and x != "core":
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
        "created": dt.date.today().isoformat(),
    }
    write_json(PROFILE, profile)
    print(f"已写入 {home() / PROFILE}")
    print(json.dumps(profile, ensure_ascii=False, indent=2))


def cmd_profile(a, kb: KB):
    print(json.dumps(load_profile(), ensure_ascii=False, indent=2))


def level_of(profile: dict, kb: KB, cid: str) -> str:
    """章节对这个用户属于 weak / strong / normal。可以按章节 ID 或方向名标注。"""
    group = cid.split("/", 1)[0]
    for key in ("weak", "strong"):
        marks = profile.get(key, [])
        if cid in marks or group in marks:
            return key
    return "normal"


# ---------- 计划 ----------

def chapter_sequence(profile: dict, kb: KB) -> list[str]:
    """新学顺序：先通用层（方向前置的章节排前面），再按主方向优先交替排各方向章节。"""
    skip = set(profile.get("skip", []))
    prereq: list[str] = []
    for t in profile["tracks"]:
        for c in kb.tracks[t].get("prerequisites", []):
            if c not in prereq:
                prereq.append(c)
    core = prereq + [c for c in kb.core_order if c not in prereq]
    core = [c for c in core if c not in skip]

    lists = {t: [c for c in kb.tracks[t]["chapter_ids"] if c not in skip] for t in profile["tracks"]}
    order = [profile["primary"]] + [t for t in profile["tracks"] if t != profile["primary"]]
    tracks_seq: list[str] = []
    # 主方向每轮排 2 章，其他方向每轮 1 章
    while any(lists.values()):
        for t in order:
            take = 2 if t == profile["primary"] else 1
            for _ in range(take):
                if lists[t]:
                    tracks_seq.append(lists[t].pop(0))
    picked = set(profile["tracks"])
    design = [c for c in kb.design_order if c not in skip and picked & set(kb.chapters[c].tags)]
    return core + tracks_seq + design


def chapter_minutes(profile: dict, kb: KB, cid: str) -> int:
    m = kb.chapters[cid].minutes
    lv = level_of(profile, kb, cid)
    if lv == "strong":
        return max(30, m // 2)
    if lv == "weak":
        return int(m * 1.5)
    return m


def is_rest(profile: dict, day: dt.date) -> bool:
    return day.weekday() in profile.get("rest_weekdays", [])


def build_plan(profile: dict, kb: KB, start: dt.date, learned: dict) -> tuple[list[dict], list[str]]:
    budget = max(15, int(profile["daily_minutes"] * NEW_SHARE))
    seq = [c for c in chapter_sequence(profile, kb) if c not in learned]
    plan, warnings = [], []
    day, left = start, budget
    while is_rest(profile, day):
        day += dt.timedelta(days=1)
    for cid in seq:
        need = chapter_minutes(profile, kb, cid)
        first = day
        while True:
            use = min(need, left)
            need -= use
            left -= use
            if need <= 0:
                break
            day += dt.timedelta(days=1)
            while is_rest(profile, day):
                day += dt.timedelta(days=1)
            left = budget
        ch = kb.chapters[cid]
        plan.append({
            "chapter": cid,
            "title": ch.title,
            "start": first.isoformat(),
            "end": day.isoformat(),
            "minutes": chapter_minutes(profile, kb, cid),
            "level": level_of(profile, kb, cid),
            "ready": ch.ready,
        })
        if left <= 10:
            day += dt.timedelta(days=1)
            while is_rest(profile, day):
                day += dt.timedelta(days=1)
            left = budget
    if profile.get("interview") and plan:
        iv = dt.date.fromisoformat(profile["interview"])
        last = dt.date.fromisoformat(plan[-1]["end"])
        if last >= iv:
            late = [p["chapter"] for p in plan if dt.date.fromisoformat(p["end"]) >= iv]
            warnings.append(
                f"按每天 {profile['daily_minutes']} 分钟，新学要排到 {last}，晚于面试日 {iv}。"
                f"有 {len(late)} 章排不进：{', '.join(late)}。"
                "可以增加每天时长、把已掌握的章节加入 --skip，或把非主方向章节放到面试后。"
            )
        elif (iv - last).days < 7:
            warnings.append(f"新学在 {last} 结束，离面试只剩 {(iv - last).days} 天做全量复习和模拟，偏紧。")
    return plan, warnings


def cmd_plan(a, kb: KB):
    if a.list:
        rows = [f"{cid}\t{kb.chapters[cid].title}\t{'有题' if kb.chapters[cid].ready else '待补'}"
                for cid in kb.chapters]
        print("\n".join(rows))
        return
    profile = load_profile()
    state = load_state()
    start = parse_date(a.start) if a.start else max(parse_date(profile["start"]), parse_date(a.date))
    plan, warnings = build_plan(profile, kb, start, state["learned"])
    if not a.dry_run:
        state["plan"] = plan
        state["plan_made"] = parse_date(a.date).isoformat()
        write_json(STATE, state)

    def render(d):
        lines = [f"# 学习计划（{len(d['plan'])} 章，{d['plan'][0]['start'] if d['plan'] else '-'} 起）", ""]
        lines.append("| 开始 | 结束 | 章节 | 分钟 | 程度 | 内容 |")
        lines.append("|---|---|---|---|---|---|")
        for p in d["plan"]:
            lines.append(f"| {p['start']} | {p['end']} | {p['chapter']} {p['title']} | {p['minutes']} | "
                         f"{ {'weak': '弱项', 'strong': '强项', 'normal': '一般'}[p['level']] } | "
                         f"{'有题' if p['ready'] else '待补'} |")
        for w in d["warnings"]:
            lines.append(f"\n> 注意：{w}")
        return "\n".join(lines)

    out({"plan": plan, "warnings": warnings}, a.json, render)


# ---------- 复习排期 ----------

def schedule(item: dict, score: int, day: dt.date, interview: str | None,
             assisted: bool = False) -> dict:
    """按得分更新一道题的复习状态。规则见 references/scoring.md。

    同一天再次作答：得分不低于当天已记的结果时，不加连续达标、不推迟复习。
    当天隔几分钟再答对，只说明还记得刚看过的内容，不是隔天的独立回忆。
    得分更低时照常生效（当天就忘了也是证据）。
    assisted：有提示才答出来，得分最高记 1，不加连续达标。
    """
    item = dict(item)
    if assisted:
        score = min(score, 1)
    same_day = bool(item.get("reps")) and item.get("last") == day.isoformat()
    if same_day and score >= item.get("last_score", 0):
        item["reps"] = item.get("reps", 0) + 1
        return item
    item["reps"] = item.get("reps", 0) + 1
    item["last_score"] = score
    item["last"] = day.isoformat()
    item["retired"] = False
    if score <= 0:
        item["streak"], item["interval"] = 0, 1
    elif score == 1:
        item["streak"], item["interval"] = 0, 3
    else:
        item["streak"] = item.get("streak", 0) + 1
        prev = item.get("interval", 0)
        if item["streak"] >= RETIRE_AFTER:
            item["retired"] = True
        elif item["streak"] >= 3:
            item["interval"] = WEEKLY
        else:
            item["interval"] = max(2, prev * 2)
    if score == 2:
        item.pop("priority", None)  # 面试真题答到达标后，回到普通排期
    if item["retired"]:
        item["due"] = None
        return item
    due = day + dt.timedelta(days=item["interval"])
    if interview:
        iv = dt.date.fromisoformat(interview)
        # 面试前最后一天之后就没有意义了：最晚排在面试前一天
        if day < iv - dt.timedelta(days=1) < due:
            due = iv - dt.timedelta(days=1)
    item["due"] = due.isoformat()
    return item


def ensure_item(state: dict, qid: str, due: dt.date) -> dict:
    it = state["items"].get(qid)
    if it is None:
        it = {"due": due.isoformat(), "interval": 0, "streak": 0, "reps": 0}
        state["items"][qid] = it
    return it


def due_items(state: dict, day: dt.date) -> list[tuple[str, dict]]:
    rows = [(q, it) for q, it in state["items"].items()
            if not it.get("retired") and it.get("due") and dt.date.fromisoformat(it["due"]) <= day]
    # 面试真题优先，然后是上次得分低的，再按到期早晚（逾期越久越靠前）
    rows.sort(key=lambda r: (0 if r[1].get("priority") else 1,
                             r[1].get("last_score", -1) if r[1].get("reps") else 3,
                             r[1]["due"]))
    return rows


def due_reason(it: dict, day: dt.date) -> str:
    """一句话说明这道题为什么今天要练，和 due_items 的排序依据一致。"""
    parts = []
    if it.get("priority"):
        parts.append("真实面试被问到，优先练")
    if not it.get("reps"):
        parts.append("新题，第一次练")
    else:
        parts.append(f"上次 {it.get('last_score')} 分")
        if it.get("assisted"):
            parts.append("上次靠提示答出")
        if it.get("streak"):
            parts.append(f"已连续达标 {it['streak']} 次")
    late = (day - dt.date.fromisoformat(it["due"])).days
    if late > 0:
        parts.append(f"已逾期 {late} 天")
    return "；".join(parts)


# ---------- 每日任务 ----------

def describe(kb: KB, qid: str, state: dict) -> dict:
    q = kb.questions.get(qid)
    if q is None:
        c = state["custom"].get(qid)
        if c:
            return {"id": qid, "title": c["text"], "where": "真实面试题（自己整理答案）", "chapter": None}
        return {"id": qid, "title": "（题目已从知识库删除）", "where": "", "chapter": None}
    return {"id": qid, "title": q.title, "where": f"{kb.rel(q.file)}:{q.line}",
            "chapter": q.chapter, "level": q.level}


def pick_coding(kb: KB, state: dict, day: dt.date) -> dict | None:
    if not kb.coding:
        return None
    items = state["items"]
    due = [q for q in kb.coding if q.id in items and not items[q.id].get("retired")
           and items[q.id].get("due") and dt.date.fromisoformat(items[q.id]["due"]) <= day]
    fresh = [q for q in kb.coding if q.id not in items]
    q = (due or fresh or [None])[0]
    if q is None:
        return None
    return {"id": q.id, "title": q.title, "where": f"{kb.rel(q.file)}:{q.line}", "new": q.id not in items}


def pick_design(kb: KB, profile: dict, state: dict) -> dict | None:
    """复习日推荐一道设计题：只在与所选方向相关、已学完的设计题里选，优先没练过和上次得分低的。"""
    picked = set(profile["tracks"])
    cands = [c for c in kb.design_order if c in state["learned"] and picked & set(kb.chapters[c].tags)]
    if not cands:
        return None

    def key(cid):
        scores = [state["items"].get(q.id, {}).get("last_score", -1) for q in kb.chapters[cid].questions]
        return (min(scores) if scores else -1, state["learned"][cid])

    cid = sorted(cands, key=key)[0]
    ch = kb.chapters[cid]
    return {"chapter": cid, "title": ch.title, "readme": kb.rel(ch.path / "README.md"),
            "minutes": ch.minutes}


def cmd_today(a, kb: KB):
    profile = load_profile()
    state = load_state()
    day = parse_date(a.date)
    rest = is_rest(profile, day)
    daily = profile["daily_minutes"]
    result = {"date": day.isoformat(), "weekday": "一二三四五六日"[day.weekday()], "rest_day": rest,
              "new": [], "behind_days": 0, "reviews": [], "review_overflow": 0, "coding": None,
              "mock": None, "notes": []}

    if not state["plan"]:
        result["notes"].append("还没有计划：先运行 plan。")
    elif not rest:
        pending = [p for p in state["plan"] if p["chapter"] not in state["learned"]]
        if pending:
            budget = int(daily * NEW_SHARE)
            for p in pending:
                if dt.date.fromisoformat(p["start"]) > day and result["new"]:
                    break
                mode = {"weak": "先看本章示例和推导，再合书作答",
                        "strong": "快速过一遍，直接闭卷做题",
                        "normal": "精读后合书口述要点，再做题"}[p["level"]]
                result["new"].append({**p, "mode": mode,
                                      "readme": kb.rel(kb.chapters[p["chapter"]].path / "README.md")})
                budget -= p["minutes"]
                if budget <= 0 or dt.date.fromisoformat(p["end"]) > day:
                    break
            planned = dt.date.fromisoformat(pending[0]["start"])
            result["behind_days"] = max(0, (day - planned).days)
            if result["behind_days"] > 3:
                result["notes"].append(f"比计划落后 {result['behind_days']} 天，建议运行 `plan` 从今天重排。")
        else:
            result["notes"].append("计划里的章节都学完了，进入全量复习和模拟阶段。")

    share = REST_REVIEW_SHARE if rest else REVIEW_SHARE
    cap = max(3, int(daily * share / REVIEW_MINUTES))
    if not state["plan"] or not [p for p in state["plan"] if p["chapter"] not in state["learned"]]:
        cap = max(cap, int(daily * 0.7 / REVIEW_MINUTES))
    due = [r for r in due_items(state, day) if not r[0].startswith("code-")]
    result["reviews"] = [{**describe(kb, q, state), "last_score": it.get("last_score"),
                          "due": it["due"], "priority": bool(it.get("priority")),
                          "reason": due_reason(it, day)} for q, it in due[:cap]]
    result["review_overflow"] = max(0, len(due) - cap)
    if not rest:
        result["coding"] = pick_coding(kb, state, day)
    else:
        result["mock"] = "做一次 30-45 分钟模拟面试：运行 `mock`，流程见 references/mock.md。"
        d = pick_design(kb, profile, state)
        if d:
            result["design"] = d
    if profile.get("interview"):
        left = (dt.date.fromisoformat(profile["interview"]) - day).days
        if left >= 0:
            result["notes"].append(f"距面试 {left} 天。")

    def render(d):
        L = [f"# {d['date']}（周{d['weekday']}）{'复习日' if d['rest_day'] else '学习日'}", ""]
        if d["new"]:
            L.append("## 新学")
            for n in d["new"]:
                tag = "" if n["ready"] else "（本章题目待补：读 README 里的资料，学完口述要点）"
                L.append(f"- {n['chapter']} {n['title']}，约 {n['minutes']} 分钟。{n['mode']}。{tag}")
                L.append(f"  - 原文：{n['readme']}")
            L.append("- 学完运行 `learned <章节ID>`，本章题目会进入复习队列，当天先练一轮。")
            L.append("")
        L.append(f"## 复习（{len(d['reviews'])} 题）")
        if not d["reviews"]:
            L.append("- 今天没有到期的题。")
        for r in d["reviews"]:
            star = "【面试真题】" if r["priority"] else ""
            L.append(f"- {star}{r['id']} {r['title']}（{r['reason']}）")
        if d["review_overflow"]:
            L.append(f"- 另有 {d['review_overflow']} 题已到期，时间够就继续 `next`。")
        L.append("")
        if d["coding"]:
            c = d["coding"]
            L.append("## 手撕")
            L.append(f"- {c['id']} {c['title']}（{'新题' if c['new'] else '到期复习'}）：{c['where']}")
            L.append("")
        if d["mock"]:
            L.append("## 模拟面试")
            L.append(f"- {d['mock']}")
            if d.get("design"):
                g = d["design"]
                L.append(f"- 或者限时 {g['minutes']} 分钟白板一道设计题：{g['chapter']} {g['title']}（{g['readme']}），流程见 references/design.md。")
            L.append("")
        for n in d["notes"]:
            L.append(f"> {n}")
        return "\n".join(L).rstrip()

    if result.get("design") is None:
        result.pop("design", None)
    out(result, a.json, render)


def cmd_learned(a, kb: KB):
    state = load_state()
    day = parse_date(a.date)
    for cid in a.chapters:
        if cid not in kb.chapters:
            die(f"没有章节 {cid}。用 `plan --list` 查看章节 ID。")
        state["learned"][cid] = day.isoformat()
        n = 0
        for q in kb.chapters[cid].questions:
            if q.id not in state["items"]:
                ensure_item(state, q.id, day)
                n += 1
        print(f"{cid} 已标记学完；{n} 道新题进入复习队列，今天到期。")
    write_json(STATE, state)


def cmd_next(a, kb: KB):
    state = load_state()
    day = parse_date(a.date)
    skip = set(csv(a.exclude))
    rows = [r for r in due_items(state, day) if r[0] not in skip]
    if a.chapter:
        rows = [r for r in rows if (kb.questions.get(r[0]) and kb.questions[r[0]].chapter == a.chapter)]
    if not a.coding:
        rows = [r for r in rows if not r[0].startswith("code-")]
    if not rows:
        out({"next": None}, a.json, lambda d: "今天到期的题都练完了。")
        return
    qid, it = rows[0]
    d = describe(kb, qid, state)
    d.update({"last_score": it.get("last_score"), "remaining": len(rows) - 1,
              "reason": due_reason(it, day)})
    out({"next": d}, a.json,
        lambda x: f"{x['next']['id']} {x['next']['title']}\n位置：{x['next']['where']}\n"
                  f"为什么是这题：{x['next']['reason']}\n今天还剩 {x['next']['remaining']} 题")


def cmd_show(a, kb: KB):
    q = kb.questions.get(a.qid)
    if q is None:
        die(f"没有题目 {a.qid}")
    data = {"id": q.id, "title": q.title, "level": q.level, "tags": q.tags,
            "where": f"{kb.rel(q.file)}:{q.line}", "chapter": q.chapter}
    if a.answer:
        data["answer"] = q.answer
        data["followups"] = q.followups
        data["body"] = q.body

    def render(d):
        s = f"{d['id']} {d['title']}\n难度：{d['level']}  位置：{d['where']}"
        if "body" in d:
            s += "\n\n" + d["body"]
        return s

    out(data, a.json, render)


def cmd_record(a, kb: KB):
    if a.qid not in kb.questions and not a.qid.startswith("custom-"):
        die(f"没有题目 {a.qid}")
    if a.score not in (0, 1, 2):
        die("得分只能是 0、1、2")
    profile = read_json(PROFILE, {}) or {}
    state = load_state()
    day = parse_date(a.date)
    it = ensure_item(state, a.qid, day)
    assisted = bool(getattr(a, "assisted", False))
    same_day = bool(it.get("reps")) and it.get("last") == day.isoformat()
    new = schedule(it, a.score, day, profile.get("interview"), assisted=assisted)
    if assisted and new.get("last") == day.isoformat():
        new["assisted"] = True
    elif new.get("last") == day.isoformat():
        new.pop("assisted", None)
    if a.source == "interview":
        new["priority"] = True
        new["due"] = (day + dt.timedelta(days=1)).isoformat()
        new["retired"] = False
    state["items"][a.qid] = new
    write_json(STATE, state)
    score = min(a.score, 1) if assisted else a.score
    entry = {"date": day.isoformat(), "qid": a.qid, "score": score,
             "source": a.source, "note": a.note or ""}
    if assisted:
        entry["assisted"] = True
    if getattr(a, "session", None):
        entry["session"] = a.session
    append_log(entry)
    nxt = "不再安排复习" if new.get("retired") else f"下次 {new['due']}"
    notes = []
    if assisted and a.score > score:
        notes.append("有提示，按 1 分记")
    if same_day and new.get("last") == day.isoformat() and new.get("due") == it.get("due") \
            and new.get("streak") == it.get("streak"):
        notes.append("今天已练过，这次不加连续达标、不推迟复习")
    tail = f"；{'；'.join(notes)}" if notes else ""
    print(f"{a.qid} 记 {score} 分，{nxt}（连续达标 {new.get('streak', 0)} 次）{tail}。")


def cmd_debrief(a, kb: KB):
    state = load_state()
    day = parse_date(a.date)
    if a.qid:
        if a.qid not in kb.questions:
            die(f"没有题目 {a.qid}")
        qid = a.qid
    else:
        qid = f"custom-{len(state['custom']) + 1:03d}"
        state["custom"][qid] = {"text": a.text, "company": a.company or "", "date": day.isoformat()}
    write_json(STATE, state)
    a2 = argparse.Namespace(qid=qid, score=a.score, date=a.date, source="interview",
                            note=(a.note or "") + (f"｜{a.company}" if a.company else ""))
    cmd_record(a2, kb)


def cmd_mock(a, kb: KB):
    profile = load_profile()
    state = load_state()
    track = a.track or profile["primary"]
    if track not in TRACKS:
        die(f"--track 需从 {', '.join(TRACKS)} 中选")
    if getattr(a, "design", False):
        cands = [c for c in kb.design_order if track in kb.chapters[c].tags]
        if not cands:
            die(f"{track} 方向还没有设计题。")
        def dkey(cid):
            sc = [state["items"].get(q.id, {}).get("last_score", -1) for q in kb.chapters[cid].questions]
            return min(sc) if sc else -1
        cid = sorted(cands, key=dkey)[0]
        ch = kb.chapters[cid]
        data = {"track": track, "design": {"chapter": cid, "title": ch.title, "minutes": ch.minutes,
                "readme": kb.rel(ch.path / "README.md"),
                "questions": [describe(kb, q.id, state) for q in ch.questions]}}
        out(data, a.json, lambda d: f"# 设计题模拟：{d['design']['title']}（限时 {d['design']['minutes']} 分钟）\n"
            f"题目与评分参考：{d['design']['readme']}\n流程见 references/design.md。")
        return
    pool_core = [q for c in kb.core_order for q in kb.chapters[c].questions]
    pool_track = [q for c in kb.tracks[track]["chapter_ids"] for q in kb.chapters[c].questions]
    tagged = [q for q in pool_core if track in q.tags]

    def score_key(q: Question):
        it = state["items"].get(q.id, {})
        # 没练过、上次分低的排前面；难度高的排前面
        return (it.get("last_score", -1) if it.get("reps") else -1, -(q.level or 1))

    picked: list[Question] = []
    for pool, k in ((pool_track, math.ceil(a.n * 0.5)), (tagged, math.ceil(a.n * 0.3)), (pool_core, a.n)):
        for q in sorted(pool, key=score_key):
            if len(picked) >= a.n or k <= 0:
                break
            if q not in picked:
                picked.append(q)
                k -= 1
    data = {"track": track, "questions": [describe(kb, q.id, state) for q in picked],
            "session": suggest_session(parse_date(a.date))}
    notes = []
    if not pool_track:
        notes.append(f"{track} 方向还没有题目，这套题全部来自通用层。")
    if len(picked) < a.n:
        notes.append(f"题库里可用的题只有 {len(picked)} 道，少于要求的 {a.n} 道。")
    if notes:
        data["note"] = "".join(notes)
    out(data, a.json, lambda d: "\n".join(
        [f"# 模拟面试：{d['track']}（{len(d['questions'])} 题，场次 {d['session']}）"] +
        [f"{i}. {q['id']} {q['title']}" for i, q in enumerate(d["questions"], 1)] +
        [f"\n复盘记分时用 `record <题号> <得分> --source mock --session {d['session']}`。"] +
        ([f"\n> {d['note']}"] if d.get("note") else [])))


def cmd_diagnose(a, kb: KB):
    profile = load_profile()
    chapters = [c for c in chapter_sequence(profile, kb) if kb.chapters[c].ready]
    picked = []
    for c in chapters:
        qs = sorted(kb.chapters[c].questions, key=lambda q: abs((q.level or 2) - 2))
        if qs:
            picked.append(qs[0])
        if len(picked) >= a.n:
            break
    state = load_state()
    out({"questions": [describe(kb, q.id, state) for q in picked]}, a.json,
        lambda d: "\n".join(f"- {q['chapter']}：{q['id']} {q['title']}" for q in d["questions"])
        or "知识库里还没有可用的诊断题。")


def cmd_stats(a, kb: KB):
    state = load_state()
    day = parse_date(a.date)
    profile = read_json(PROFILE, {}) or {}
    rows = []
    for cid in (chapter_sequence(profile, kb) if profile else list(kb.chapters)):
        ch = kb.chapters[cid]
        if not ch.questions:
            continue
        its = [state["items"].get(q.id) for q in ch.questions]
        tried = [i for i in its if i and i.get("reps")]
        rows.append({
            "chapter": cid, "title": ch.title, "total": len(ch.questions), "tried": len(tried),
            "solid": sum(1 for i in tried if i.get("last_score") == 2),
            "weak": sum(1 for i in tried if i.get("last_score") == 0),
            "retired": sum(1 for i in tried if i.get("retired")),
            "learned": state["learned"].get(cid),
        })
    log = read_log()
    days = {e["date"] for e in log}
    weak_rows = chapter_weakness(kb, state, profile, day, [e for e in log if e["date"] <= day.isoformat()])
    by_id = {w["chapter"]: w["score"] for w in weak_rows}
    for r in rows:
        r["weakness"] = by_id.get(r["chapter"])
    streak, d = 0, day
    while d.isoformat() in days:
        streak += 1
        d -= dt.timedelta(days=1)
    worst = sorted(((q, it) for q, it in state["items"].items() if it.get("reps")),
                   key=lambda r: (r[1].get("last_score", 3), r[1].get("streak", 0)))[:5]
    data = {"chapters": rows, "practice_days": len(days), "streak": streak,
            "due_today": len(due_items(state, day)),
            "weakest": [{**describe(kb, q, state), "last_score": it.get("last_score")} for q, it in worst
                        if it.get("last_score", 2) < 2],
            "weak_chapters": weak_rows[:WEAK_TOP]}

    def render(d):
        L = [f"练习 {d['practice_days']} 天，连续 {d['streak']} 天；今天到期 {d['due_today']} 题。", "",
             "| 章节 | 题数 | 已练 | 达标 | 0 分 | 已停复习 | 学完日期 |", "|---|---|---|---|---|---|---|"]
        for r in d["chapters"]:
            L.append(f"| {r['chapter']} | {r['total']} | {r['tried']} | {r['solid']} | {r['weak']} | "
                     f"{r['retired']} | {r['learned'] or '-'} |")
        if d["weakest"]:
            L += ["", "最需要补的题："] + [f"- {w['id']} {w['title']}（上次 {w['last_score']} 分）"
                                          for w in d["weakest"]]
        if d["weak_chapters"]:
            L += ["", "最该补的章节（薄弱度 0-100，越高越该补）："]
            L += [render_weak(w) for w in d["weak_chapters"]]
        return "\n".join(L)

    out(data, a.json, render)


# ---------- 薄弱章节 ----------

WEAK_TOP = 5          # stats 和周报里列出的薄弱章节数
WEAK_FIRST = 3        # 每章列出的“先练”题数
TREND_WINDOW = 5      # 趋势：最近 5 次作答对比再往前 5 次


def chapter_weakness(kb: KB, state: dict, profile: dict, day: dt.date, log: list[dict]) -> list[dict]:
    """给已学或已练过的章节算薄弱度（0-100，越高越该补），按分数从高到低返回。

    薄弱度 = 40 × 零分率 + 20 × 未覆盖率 + 20 × 退步幅度 + 20 × 到期积压率
      零分率     = 上次得 0 分的题数 / 已练题数（没练过的章节记 0）
      未覆盖率   = 1 - 已练题数 / 本章题数
      退步幅度   = max(0, 再往前 5 次平均分 - 最近 5 次平均分) / 2；作答不足 10 次时用前一半对比后一半，
                   不足 2 次记 0。作答次数来自 log.jsonl（含日常、模拟、真实面试），只算 --date 当天及以前
      到期积压率 = min(1, 到期未复习题数 / 本章题数)；到期指 due ≤ 当天且未停止复习
    零分率权重最高：答不出比没覆盖更需要补。分数相同时按学习顺序。
    没学也没练过的章节不参与排序（那是计划进度问题，不是薄弱）。
    """
    order = chapter_sequence(profile, kb) if profile else list(kb.chapters)
    order += [c for c in kb.chapters if c not in order]
    hist: dict[str, list[int]] = {}
    for e in log:
        q = kb.questions.get(e.get("qid", ""))
        if q is not None and q.chapter and e.get("score") in (0, 1, 2):
            hist.setdefault(q.chapter, []).append(e["score"])
    rows = []
    for pos, cid in enumerate(order):
        ch = kb.chapters[cid]
        if not ch.questions:
            continue
        items = {q.id: state["items"].get(q.id) for q in ch.questions}
        tried = {k: v for k, v in items.items() if v and v.get("reps")}
        if cid not in state["learned"] and not tried:
            continue
        total = len(ch.questions)
        zeros = sum(1 for v in tried.values() if v.get("last_score") == 0)
        zero_rate = zeros / len(tried) if tried else 0.0
        uncovered = 1 - len(tried) / total
        sc = hist.get(cid, [])
        recent, prior = sc[-TREND_WINDOW:], sc[-2 * TREND_WINDOW:-TREND_WINDOW]
        if not prior and len(sc) >= 2:  # 不足 2 × 5 次时，前一半对比后一半
            half = len(sc) // 2
            prior, recent = sc[:half], sc[half:]
        trend = (sum(recent) / len(recent) - sum(prior) / len(prior)) if prior and recent else 0.0
        decline = max(0.0, -trend) / 2
        overdue_ids = [k for k, v in items.items() if v and not v.get("retired") and v.get("due")
                       and dt.date.fromisoformat(v["due"]) <= day]
        overdue_rate = min(1.0, len(overdue_ids) / total)
        score = 40 * zero_rate + 20 * uncovered + 20 * decline + 20 * overdue_rate

        def first_key(qid):
            v = items[qid] or {}
            due = v.get("due") or "9999-12-31"
            is_due = bool(v.get("due")) and not v.get("retired") and dt.date.fromisoformat(due) <= day
            if v.get("reps") and v.get("last_score") == 0:
                rank = 0
            elif is_due:
                rank = 1
            elif v.get("reps") and v.get("last_score") == 1:
                rank = 2
            elif not v.get("reps"):
                rank = 3
            else:
                rank = 9  # 已达标且没到期，不推荐
            return (rank, due)

        first = [q for q in sorted(items, key=first_key) if first_key(q)[0] < 9][:WEAK_FIRST]
        rows.append({
            "chapter": cid, "title": ch.title, "score": round(score, 1),
            "total": total, "tried": len(tried), "zeros": zeros,
            "zero_rate": round(zero_rate, 2), "coverage": round(1 - uncovered, 2),
            "trend": round(trend, 2), "overdue": len(overdue_ids),
            "first": first, "_pos": pos,
        })
    rows.sort(key=lambda r: (-r["score"], r["_pos"]))
    for r in rows:
        r.pop("_pos")
    return rows


def render_weak(w: dict) -> str:
    trend = f"，趋势 {w['trend']:+.2f}" if w["trend"] else ""
    first = "、".join(w["first"]) or "-"
    return (f"- {w['chapter']} {w['title']}：{w['score']}（0 分 {w['zeros']}/{w['tried']}，"
            f"覆盖 {w['tried']}/{w['total']}，到期 {w['overdue']}{trend}）先练 {first}")


# ---------- 模拟面试汇总 ----------

def mock_sessions(log: list[dict]) -> list[tuple[str, list[dict]]]:
    """把 source == mock 的记录分场。有 session 字段按它分，没有按日期分。
    同一场同一题记了多次时取最后一次。按每场第一条记录的日期排序。"""
    groups: dict[str, list[dict]] = {}
    for e in log:
        if e.get("source") != "mock":
            continue
        groups.setdefault(e.get("session") or e["date"], []).append(e)
    out_ = []
    for sid, es in groups.items():
        last: dict[str, dict] = {}
        for e in es:
            last.pop(e.get("qid"), None)
            last[e.get("qid")] = e
        out_.append((sid, list(last.values())))
    out_.sort(key=lambda g: (g[1][0]["date"], g[0]))
    return out_


def suggest_session(day: dt.date) -> str:
    """给新一场模拟面试起标识：当天第一场用日期，之后是 日期-2、日期-3 ……"""
    used = {sid for sid, _ in mock_sessions(read_log())}
    base = day.isoformat()
    if base not in used:
        return base
    n = 2
    while f"{base}-{n}" in used:
        n += 1
    return f"{base}-{n}"


def _dist(rows: list[dict], key: str) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r["score"])
    res = []
    for k, sc in groups.items():
        res.append({key: k, "n": len(sc), "sum": sum(sc), "avg": round(sum(sc) / len(sc), 2),
                    "zeros": sc.count(0), "ones": sc.count(1), "twos": sc.count(2)})
    return res


def summarize_mock(kb: KB, state: dict, sid: str, entries: list[dict]) -> dict:
    rows = []
    for i, e in enumerate(entries, 1):
        d = describe(kb, e["qid"], state)
        ch = d.get("chapter")
        rows.append({"no": i, "id": e["qid"], "title": d["title"], "chapter": ch,
                     "chapter_title": kb.chapters[ch].title if ch in kb.chapters else "",
                     "level": d.get("level"), "score": e["score"], "note": e.get("note", ""),
                     "date": e["date"]})
    total = sum(r["score"] for r in rows)
    by_ch = _dist([{**r, "chapter": r["chapter"] or "（知识库外）"} for r in rows], "chapter")
    by_lv = sorted(_dist([{**r, "level": r["level"] or 0} for r in rows], "level"), key=lambda x: x["level"])
    return {"session": sid, "date": rows[0]["date"] if rows else None, "questions": rows,
            "total": total, "max": 2 * len(rows),
            "avg": round(total / len(rows), 2) if rows else 0.0,
            "by_chapter": by_ch, "by_level": by_lv}


def cmd_mock_report(a, kb: KB):
    state = load_state()
    day = parse_date(a.date)
    sessions = mock_sessions(read_log())
    if a.list:
        data = {"sessions": [{"session": sid, "date": es[0]["date"], "n": len(es),
                              "avg": round(sum(e["score"] for e in es) / len(es), 2)} for sid, es in sessions]}
        out(data, a.json, lambda d: "\n".join(
            f"- {x['session']}（{x['date']}）{x['n']} 题，平均 {x['avg']}" for x in d["sessions"])
            or "还没有模拟面试记录。")
        return
    if a.session:
        idx = next((i for i, (sid, _) in enumerate(sessions) if sid == a.session), None)
        if idx is None:
            die(f"没有模拟面试场次 {a.session}。用 `mock-report --list` 查看。")
    else:
        cands = [i for i, (_, es) in enumerate(sessions) if es[0]["date"] <= day.isoformat()]
        if not cands:
            out({"report": None}, a.json, lambda d: "还没有模拟面试记录（record 时加 --source mock）。")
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
    data = {"report": cur, "previous": cmp_}

    def render(d):
        r = d["report"]
        L = [f"# 模拟面试汇总：{r['session']}（{r['date']}）",
             f"共 {len(r['questions'])} 题，总分 {r['total']}/{r['max']}，平均 {r['avg']}。", "",
             "| # | 题号 | 题目 | 章节 | 难度 | 得分 | 卡住的点 |", "|---|---|---|---|---|---|---|"]
        for q in r["questions"]:
            L.append(f"| {q['no']} | {q['id']} | {q['title']} | {q['chapter'] or '-'} | "
                     f"{q['level'] or '-'} | {q['score']} | {q['note'] or '-'} |")
        L += ["", "按章节：", "", "| 章节 | 题数 | 平均 | 0/1/2 分 |", "|---|---|---|---|"]
        for c in r["by_chapter"]:
            L.append(f"| {c['chapter']} | {c['n']} | {c['avg']} | {c['zeros']}/{c['ones']}/{c['twos']} |")
        L += ["", "按难度：", "", "| 难度 | 题数 | 平均 | 0/1/2 分 |", "|---|---|---|---|"]
        for c in r["by_level"]:
            L.append(f"| {c['level'] or '-'} | {c['n']} | {c['avg']} | {c['zeros']}/{c['ones']}/{c['twos']} |")
        p_ = d["previous"]
        L.append("")
        if not p_:
            L.append("这是第一场模拟面试，没有可对比的上一场。")
        else:
            L.append(f"和上一场 {p_['session']}（{p_['date']}）比：平均 {p_['avg']} → {r['avg']}"
                     f"（{p_['avg_delta']:+.2f}）。")
            for q in p_["same_questions"]:
                L.append(f"- 重复题 {q['id']}：{q['before']} → {q['after']}")
            for c in p_["chapters"]:
                L.append(f"- 章节 {c['chapter']}：{c['before']} → {c['after']}（{c['delta']:+.2f}）")
        return "\n".join(L)

    out(data, a.json, render)


# ---------- 周报 ----------

def week_report(kb: KB, state: dict, profile: dict, anchor: dt.date, today: dt.date) -> dict:
    mon = anchor - dt.timedelta(days=anchor.weekday())
    sun = mon + dt.timedelta(days=6)
    nmon, nsun = sun + dt.timedelta(days=1), sun + dt.timedelta(days=7)
    log = read_log()
    week = [e for e in log if mon.isoformat() <= e["date"] <= sun.isoformat()]
    scores = [e.get("score") for e in week]
    src = {k: sum(1 for e in week if e.get("source", "drill") == k) for k in ("drill", "mock", "interview")}
    learned = sorted(((d, c) for c, d in state["learned"].items()
                      if mon.isoformat() <= d <= sun.isoformat()))
    as_of = min(sun, today)
    upto = [e for e in log if e["date"] <= as_of.isoformat()]
    weak = chapter_weakness(kb, state, profile, as_of, upto)[:WEAK_TOP]
    live = [it for it in state["items"].values() if not it.get("retired") and it.get("due")]
    next_due = sum(1 for it in live if nmon.isoformat() <= it["due"] <= nsun.isoformat())
    overdue = sum(1 for it in live if it["due"] < nmon.isoformat())
    mocks = {e.get("session") or e["date"] for e in week if e.get("source") == "mock"}
    return {
        "week_start": mon.isoformat(), "week_end": sun.isoformat(),
        "practice_days": len({e["date"] for e in week}),
        "answers": len(week), "distinct_questions": len({e.get("qid") for e in week}),
        "scores": {"0": scores.count(0), "1": scores.count(1), "2": scores.count(2)},
        "by_source": src, "mock_sessions": len(mocks),
        "learned": [{"chapter": c, "title": kb.chapters[c].title if c in kb.chapters else "", "date": d}
                    for d, c in learned],
        "interview_records": src["interview"],
        "weak_chapters": weak,
        "next_week": {"start": nmon.isoformat(), "end": nsun.isoformat(), "due": next_due,
                      "overdue_now": overdue},
    }


def render_week(d: dict) -> str:
    s = d["scores"]
    n = d["answers"]
    rate = f"，达标率 {s['2'] * 100 // n}%" if n else ""
    L = [f"# 学习周报 {d['week_start']} 至 {d['week_end']}", "",
         "## 概况", "",
         f"- 练习天数：{d['practice_days']} 天",
         f"- 作答：{n} 次（{d['distinct_questions']} 道题），0 分 {s['0']}、1 分 {s['1']}、2 分 {s['2']}{rate}",
         f"- 来源：日常练习 {d['by_source']['drill']}、模拟面试 {d['by_source']['mock']}"
         f"（{d['mock_sessions']} 场）、真实面试复盘 {d['interview_records']}",
         "", "## 新学章节", ""]
    L += [f"- {x['date']} {x['chapter']} {x['title']}" for x in d["learned"]] or ["- 本周没有新学章节。"]
    L += ["", "## 薄弱章节", ""]
    L += [render_weak(w) for w in d["weak_chapters"]] or ["- 还没有可评估的章节。"]
    nw = d["next_week"]
    L += ["", "## 下周", "",
          f"- {nw['start']} 至 {nw['end']} 到期 {nw['due']} 题。"]
    if nw["overdue_now"]:
        L.append(f"- 另有 {nw['overdue_now']} 题在下周一之前就已到期，先清掉这些。")
    return "\n".join(L) + "\n"


def cmd_export(a, kb: KB):
    profile = read_json(PROFILE, {}) or {}
    state = load_state()
    today = parse_date(a.date)
    anchor = parse_date(a.week) if a.week else today
    data = week_report(kb, state, profile, anchor, today)
    md = render_week(data)
    if a.out:
        dest = Path(a.out).expanduser().resolve()
        try:
            dest.relative_to(kb.root.resolve())
            die(f"周报含个人学习数据，不要写进知识库仓库：{dest}")
        except ValueError:
            pass
        if not dest.parent.is_dir():
            die(f"目录不存在：{dest.parent}")
        dest.write_text(md, encoding="utf-8")
        data["out"] = str(dest)
        if not a.json:
            print(f"周报已写入 {dest}")
            return
    if a.json:
        print(json.dumps({**data, "markdown": md}, ensure_ascii=False, indent=2))
    else:
        print(md, end="")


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
    sp.add_argument("--force", action="store_true")

    add("profile", cmd_profile, "查看画像")

    sp = add("diagnose", cmd_diagnose, "抽诊断题")
    sp.add_argument("-n", type=int, default=8)

    sp = add("plan", cmd_plan, "排新学计划")
    sp.add_argument("--start", help="从这天开始排，默认今天和画像开始日期中较晚的")
    sp.add_argument("--dry-run", action="store_true", help="只显示，不保存")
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

    sp = add("record", cmd_record, "记录得分")
    sp.add_argument("qid")
    sp.add_argument("score", type=int)
    sp.add_argument("--note", help="卡住的点")
    sp.add_argument("--source", choices=("drill", "mock", "interview"), default="drill")
    sp.add_argument("--assisted", action="store_true",
                    help="给过提示或示范后才答出：最高记 1 分，不加连续达标")
    sp.add_argument("--session", help="模拟面试场次标识（用 mock 输出的 session）；不写时按日期分场")

    sp = add("debrief", cmd_debrief, "记录真实面试题")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--qid", help="知识库里对应的题号")
    g.add_argument("--text", help="知识库里没有时，写下题目原文")
    sp.add_argument("--score", type=int, default=1, help="当时答得怎样，0/1/2，默认 1")
    sp.add_argument("--company", help="公司或轮次（只存本地）")
    sp.add_argument("--note")

    sp = add("mock", cmd_mock, "组模拟面试题")
    sp.add_argument("--track")
    sp.add_argument("--design", action="store_true", help="改为抽一道系统设计整题")
    sp.add_argument("-n", type=int, default=6)

    add("stats", cmd_stats, "掌握情况统计")

    sp = add("mock-report", cmd_mock_report, "汇总一场模拟面试的得分")
    sp.add_argument("--session", help="场次标识，默认 --date 当天或之前最近的一场")
    sp.add_argument("--list", action="store_true", help="列出全部模拟面试场次")

    sp = add("export", cmd_export, "导出 Markdown 周报")
    sp.add_argument("--week", nargs="?", const="", metavar="YYYY-MM-DD",
                    help="导出这一天所在的周（周一到周日）；不写日期时用 --date 或今天")
    sp.add_argument("--out", help="写到这个文件；不写时打印到标准输出")

    a = p.parse_args(argv)
    kb = KB()
    if kb.errors and a.cmd not in ("profile",):
        print("知识库有格式问题（运行 tools/validate.py 查看）：" + kb.errors[0], file=sys.stderr)
    a.fn(a, kb)


if __name__ == "__main__":
    main()
