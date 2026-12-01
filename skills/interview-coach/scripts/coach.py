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
  profile      查看画像；profile set 只改给出的字段
  pause        暂停一段时间（休假），计划顺延，不算落后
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
  export       导出 Markdown 周报，或用 --all 导出全部数据的 JSON 备份
  doctor       检查 events.jsonl、profile.json、plan.json，列出全部问题

"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import fcntl
except ImportError:              # Windows
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb import KB, TRACKS, Question  # noqa: E402

PROFILE = "profile.json"
PLAN = "plan.json"
EVENTS = "events.jsonl"
LOCK = ".lock"
EVENT_TYPES = ("learned", "attempt", "custom", "mock")
SOURCES = ("drill", "mock", "interview")
GROUPS = ("core", "design") + TRACKS   # --weak/--strong/--skip 可以写的整组名

REVIEW_MINUTES = 5          # 每道复习题按 5 分钟估
NEW_SHARE = 0.6             # 学习日里新学内容占的时间比例
REVIEW_SHARE = 0.3          # 学习日里复习占的比例，其余给手撕
REST_REVIEW_SHARE = 0.6     # 复习日里复习占的比例，其余给模拟或设计题
WEEKLY = 7
RETIRE_AFTER = 4            # 连续达标 4 次（含每周一次那轮）后停止复习
RESURFACE_DAYS = 7          # 面试前 7 天起，已停复习的题重新到期一次
WEAK_TOP = 5                # stats 和周报里列出的薄弱章节数
WEAK_FIRST = 3              # 每章列出的“先练”题数
TREND_WINDOW = 5            # 趋势：最近 5 次作答对比再往前 5 次
CUSTOM_RE = re.compile(r"^custom-(\d+)$")


# ---------- 通用 ----------

def die(msg: str, code: int = 2):
    print(f"错误：{msg}", file=sys.stderr)
    sys.exit(code)


def today() -> dt.date:
    """系统日期。环境变量 AIKB_TODAY（YYYY-MM-DD）只给测试用。"""
    env = os.environ.get("AIKB_TODAY")
    return dt.date.fromisoformat(env) if env else dt.date.today()


def to_date(s) -> dt.date | None:
    """严格解析 YYYY-MM-DD，不合法返回 None。"""
    if not isinstance(s, str) or len(s) != 10:
        return None
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def parse_date(s: str | None) -> dt.date:
    if not s:
        return today()
    d = to_date(s)
    if d is None:
        die(f"日期格式应为 YYYY-MM-DD：{s}")
    return d


def not_future(d: dt.date) -> dt.date:
    """写入记录的日期不能晚于今天：未来日期会让 today 和 stats 对不上。"""
    if d > today():
        die(f"日期 {d} 晚于今天 {today()}，不能记还没发生的事。补记以前的作答才用 --date。")
    return d


def iso(d: dt.date | None) -> str | None:
    return d.isoformat() if d else None


def csv(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def out(data, as_json: bool, render) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2) if as_json else render(data))


def track_order(profile: dict) -> list[str]:
    """所选方向，主方向在前。"""
    return [profile["primary"]] + [t for t in profile["tracks"] if t != profile["primary"]]


def new_budget(profile: dict) -> int:
    """学习日里每天的新学分钟数。"""
    return max(15, int(profile["daily_minutes"] * NEW_SHARE))


# ---------- 存储 ----------

def home() -> Path:
    p = Path(os.environ.get("AIKB_HOME", "~/.agent-interview-kb")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


_lock_depth = 0


@contextlib.contextmanager
def locked():
    """建议性文件锁：两个会话同时写 events.jsonl 时排队。

    POSIX 上锁数据目录本身（fcntl.flock），不多出文件；Windows 上用 msvcrt 锁 .lock 文件；
    都不可用时照常执行。
    """
    global _lock_depth
    if _lock_depth:
        _lock_depth += 1
        try:
            yield
        finally:
            _lock_depth -= 1
        return
    fd, f, held = None, None, None
    try:
        if fcntl is not None:
            fd = os.open(str(home()), os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_EX)
            held = "fcntl"
        elif msvcrt is not None:
            f = open(home() / LOCK, "a+")
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            held = "msvcrt"
    except OSError:
        held = None
    _lock_depth = 1
    try:
        yield
    finally:
        _lock_depth = 0
        with contextlib.suppress(OSError):
            if held == "fcntl":
                fcntl.flock(fd, fcntl.LOCK_UN)
            elif held == "msvcrt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        if fd is not None:
            os.close(fd)
        if f is not None:
            f.close()


def write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_json(name: str, default=None):
    f = home() / name
    if not f.exists():
        return default
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        die(f"{f} 不是合法的 JSON（{e}）。运行 `doctor` 查看；不要让脚本覆盖前先备份。")


def write_json(name: str, data) -> None:
    write_text(home() / name, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def event_problems(e) -> list[str]:
    """一条事件的格式问题。空列表表示合法。"""
    if not isinstance(e, dict):
        return ["不是 JSON 对象"]
    t = e.get("type")
    if t not in EVENT_TYPES:
        return [f"type 应为 {'/'.join(EVENT_TYPES)} 之一，收到 {t!r}"]
    errs = []
    if to_date(e.get("date")) is None:
        errs.append(f"date 应为合法的 YYYY-MM-DD，收到 {e.get('date')!r}")

    def need_str(k):
        if not isinstance(e.get(k), str) or not e[k].strip():
            errs.append(f"{t} 事件缺少 {k}")

    if t == "learned":
        need_str("chapter")
    elif t == "custom":
        need_str("qid")
        need_str("text")
    elif t == "mock":
        need_str("session")
        q = e.get("qids")
        if not isinstance(q, list) or not q or not all(isinstance(x, str) and x for x in q):
            errs.append("mock 事件的 qids 应为非空的题号列表")
    else:
        need_str("qid")
        sc = e.get("score")
        if isinstance(sc, bool) or not isinstance(sc, int) or sc not in (0, 1, 2):
            errs.append(f"score 应为整数 0、1、2，收到 {sc!r}")
        if e.get("source") not in SOURCES:
            errs.append(f"source 应为 {'/'.join(SOURCES)} 之一，收到 {e.get('source')!r}")
        elif e["source"] == "mock":
            need_str("session")
        if "assisted" in e and not isinstance(e["assisted"], bool):
            errs.append("assisted 应为 true 或 false")
    return errs


def scan_events() -> tuple[list[dict], list[str]]:
    """读事件并检查格式，返回 (合法的事件, 问题列表)。问题带行号。"""
    f = home() / EVENTS
    if not f.exists():
        return [], []
    rows, problems = [], []
    for no, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            problems.append(f"{EVENTS} 第 {no} 行：不是合法的 JSON：{line[:80]}")
            continue
        errs = event_problems(e)
        if errs:
            problems.append(f"{EVENTS} 第 {no} 行：{'；'.join(errs)}：{line[:80]}")
        else:
            rows.append(e)
    return rows, problems


def read_events() -> list[dict]:
    """按文件顺序读事件。有坏行就停下报出行号：静默跳过或自动改写都会弄丢作答记录。"""
    rows, problems = scan_events()
    if problems:
        more = f"（另有 {len(problems) - 1} 处）" if len(problems) > 1 else ""
        die(f"{problems[0]}{more}\n提示：运行 `doctor` 列出全部问题。脚本不会自动修复，"
            f"请对照提示手动改好或删掉这一行（文件：{home() / EVENTS}），改前先备份。")
    return rows


def append_event(e: dict) -> None:
    with locked():
        with open(home() / EVENTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def write_events(rows: list[dict]) -> None:
    write_text(home() / EVENTS, "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows))


def load_profile() -> dict:
    p = read_json(PROFILE)
    if p is None:
        die("还没有学习画像。先运行 init（见 references/intake.md）。")
    p.setdefault("pauses", [])
    return p


def read_profile() -> dict | None:
    return load_profile() if (home() / PROFILE).exists() else None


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
    resurfaced: bool = False   # 已停复习，面试前 RESURFACE_DAYS 天重新到期

    @property
    def tried(self) -> bool:
        return self.reps > 0

    def is_due(self, day: dt.date) -> bool:
        return not self.retired and self.due is not None and self.due <= day


@dataclass
class State:
    items: dict[str, Item] = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)   # 每条带有效得分 score、counted、learning_day
    learned: dict[str, str] = field(default_factory=dict)  # 章节 → 第一次学完的日期
    custom: dict[str, dict] = field(default_factory=dict)  # custom-NNN → 题目原文
    mocks: dict[str, dict] = field(default_factory=dict)   # 场次 → 组卷事件（日期、方向、题号）


def apply_attempt(it: Item, e: dict, interview: dt.date | None, learning_day: bool = False) -> tuple[int, bool]:
    """按一次作答更新复习状态，返回（有效得分，是否计入排期）。规则见 references/scoring.md。

    - 有提示才答出（assisted）：得分最高按 1 记。
    - 同一天再答同一题：得分不低于当天已记的结果时不计入排期，只加作答次数。
      当天隔几分钟再答对只说明还记得刚看过的内容，隔天能答出才算一次独立回忆。得分更低照常生效。
    - 学完章节当天（learning_day）答到 2 分：不加连续达标，第二天再练一次。
    - 真实面试被问到（source = interview）：标为优先，第二天复习，直到某次练习答到 2 分。
    """
    day = dt.date.fromisoformat(e["date"])
    score = min(e["score"], 1) if e.get("assisted") else e["score"]
    it.reps += 1
    counted = not (it.last == day and it.last_score is not None and score >= it.last_score)
    if counted:
        it.last_score, it.last, it.assisted, it.retired = score, day, bool(e.get("assisted")), False
        it.resurfaced = False
        if score == 0:
            it.streak, it.interval = 0, 1
        elif score == 1:
            it.streak, it.interval = 0, 3
        else:
            if learning_day and e["source"] != "interview":
                it.interval = 1            # 刚读完原文答对不算独立回忆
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


def replay(kb: KB, events: list[dict], interview: dt.date | None, day: dt.date | None = None) -> State:
    """按日期重放事件（同一天保持写入顺序），算出全部复习状态。

    给了 day 且在面试前 RESURFACE_DAYS 天内时，做一次面试前回顾：窗口开始前就已停复习的题重新到期。
    """
    st = State()
    first_learned: dict[str, str] = {}
    for e in events:
        if e["type"] == "learned" and e["date"] < first_learned.get(e["chapter"], "9999-12-31"):
            first_learned[e["chapter"]] = e["date"]
    order = sorted(range(len(events)), key=lambda i: events[i]["date"])
    for i in order:
        e = events[i]
        d = dt.date.fromisoformat(e["date"])
        if e["type"] == "learned":
            st.learned.setdefault(e["chapter"], e["date"])
            ch = kb.chapters.get(e["chapter"])
            for q in (ch.questions if ch else []):
                st.items.setdefault(q.id, Item(q.id, due=d))
        elif e["type"] == "custom":
            st.custom[e["qid"]] = e
        elif e["type"] == "mock":
            st.mocks[e["session"]] = {**e, "index": i}
        else:
            it = st.items.setdefault(e["qid"], Item(e["qid"], due=d))
            q = kb.questions.get(e["qid"])
            lday = bool(q and q.chapter and first_learned.get(q.chapter) == e["date"])
            score, counted = apply_attempt(it, e, interview, lday)
            st.attempts.append({**e, "score": score, "counted": counted, "learning_day": lday, "index": i})
    # 自记题只为作答而建：作答被撤销后题目不再显示，但事件留着，题号不会被复用
    st.custom = {q: c for q, c in st.custom.items() if q in st.items}
    if interview and day and interview - dt.timedelta(days=RESURFACE_DAYS) <= day < interview:
        # 窗口开始前就已停复习的题重新到期，按停复习的先后错开到窗口的前 RESURFACE_DAYS - 1 天，
        # 再由 today 的复习上限控制每天列出的数量
        start = interview - dt.timedelta(days=RESURFACE_DAYS)
        old = sorted((it for it in st.items.values() if it.retired and (it.last is None or it.last < start)),
                     key=lambda it: (it.last or start, it.qid))
        for k, it in enumerate(old):
            it.retired, it.resurfaced = False, True
            it.due = start + dt.timedelta(days=k % max(1, RESURFACE_DAYS - 1))
    return st


def interview_of(profile: dict | None) -> dt.date | None:
    iv = (profile or {}).get("interview")
    return dt.date.fromisoformat(iv) if iv else None


def load_state(kb: KB, profile: dict | None, day: dt.date) -> State:
    """重放到 day 为止（含）的事件。所有命令都按同一个截止日重放，结果才一致。"""
    events = [e for e in read_events() if e["date"] <= day.isoformat()]
    return replay(kb, events, interview_of(profile), day)


def next_custom_id(events: list[dict]) -> str:
    """自记题号取日志里出现过的最大编号 + 1。撤销后不复用，免得新题接上旧题的历史。"""
    n = 0
    for e in events:
        for q in [e.get("qid")] + list(e.get("qids") or []):
            m = CUSTOM_RE.match(q) if isinstance(q, str) else None
            if m:
                n = max(n, int(m.group(1)))
    return f"custom-{n + 1:03d}"


# ---------- 画像 ----------

PROFILE_FIELDS = ("tracks", "primary", "daily_minutes", "rest_weekdays", "start", "interview",
                  "weak", "strong", "skip", "background")


def expand_chapters(kb: KB, values: list[str], opt: str) -> list[str]:
    """把章节 ID、方向名、core、design 展开成章节 ID（保持顺序、去重）。不认识的值报错。"""
    res: list[str] = []
    for x in values:
        if x in kb.chapters:
            ids = [x]
        elif x in kb.tracks:
            ids = kb.tracks[x]["chapter_ids"]
        elif x == "core":
            ids = kb.core_order
        elif x == "design":
            ids = kb.design_order
        else:
            die(f"--{opt} 里的 {x} 不是章节 ID，也不是 {'/'.join(GROUPS)} 之一。章节 ID 用 `plan --list` 查看。")
        res += [c for c in ids if c not in res]
    return res


def parse_rest(s: str) -> list[int]:
    days = []
    for x in csv(s):
        if not x.isdigit() or not 0 <= int(x) <= 6:
            die(f"--rest-weekdays 只能写 0 到 6 的整数（0=周一 … 6=周日），逗号分隔，收到：{s}")
        if int(x) not in days:
            days.append(int(x))
    if len(days) >= 7:
        die("--rest-weekdays 不能把一周 7 天都设成复习日，至少留一天学新内容。")
    return sorted(days)


def check_profile(p: dict, kb: KB) -> None:
    if not p["tracks"] or any(t not in TRACKS for t in p["tracks"]):
        die(f"--tracks 需从 {', '.join(TRACKS)} 中选，收到：{','.join(p['tracks']) or '空'}")
    if p["primary"] not in p["tracks"]:
        die("--primary 必须是 --tracks 之一")
    if not 30 <= p["daily_minutes"] <= 720:
        die("--daily-minutes 应在 30 到 720 之间")
    if p["interview"] and p["interview"] < p["start"]:
        die(f"面试日期 {p['interview']} 早于开始日期 {p['start']}。")


def apply_profile_args(p: dict, a, kb: KB) -> list[str]:
    """把命令行里给出的字段写进画像 p，返回改了哪些字段。没给的字段不动。"""
    changed = []
    if a.tracks is not None:
        p["tracks"] = csv(a.tracks)
        changed.append("tracks")
        if a.primary is None and p.get("primary") not in p["tracks"]:
            p["primary"] = p["tracks"][0] if p["tracks"] else None
            changed.append("primary")
    if a.primary is not None:
        p["primary"] = a.primary
        changed.append("primary")
    if a.daily_minutes is not None:
        p["daily_minutes"] = a.daily_minutes
        changed.append("daily_minutes")
    if a.rest_weekdays is not None:
        p["rest_weekdays"] = parse_rest(a.rest_weekdays)
        changed.append("rest_weekdays")
    if a.start is not None:
        p["start"] = parse_date(a.start).isoformat()
        changed.append("start")
    if a.interview is not None:
        p["interview"] = parse_date(a.interview).isoformat() if a.interview.strip() else None
        changed.append("interview")
    for opt in ("weak", "strong"):
        v = getattr(a, opt)
        if v is not None:
            vals = csv(v)
            expand_chapters(kb, vals, opt)        # 只校验；方向名原样保存，按整组算强弱
            p[opt] = vals
            changed.append(opt)
    if a.skip is not None:
        p["skip"] = expand_chapters(kb, csv(a.skip), "skip")
        changed.append("skip")
    if a.background is not None:
        p["background"] = a.background
        changed.append("background")
    return changed


def cmd_init(a, kb: KB):
    if (home() / PROFILE).exists() and not a.force:
        die(f"{home() / PROFILE} 已存在。只改个别字段用 `profile set`；要整份重写请加 --force（不会删除作答记录）。")
    p = {"tracks": [], "primary": None, "daily_minutes": 0, "rest_weekdays": [6],
         "start": today().isoformat(), "interview": None, "weak": [], "strong": [], "skip": [],
         "background": "", "pauses": []}
    if a.rest_weekdays is None:
        a.rest_weekdays = "6"
    apply_profile_args(p, a, kb)
    check_profile(p, kb)
    write_json(PROFILE, p)
    print(f"已写入 {home() / PROFILE}")
    print(json.dumps(p, ensure_ascii=False, indent=2))


def cmd_profile(a, kb: KB):
    p = load_profile()
    given = [f for f in PROFILE_FIELDS if getattr(a, f, None) is not None]
    if a.action != "set":
        if given:
            die("要修改画像请用 `profile set --字段 值`。")
        print(json.dumps(p, ensure_ascii=False, indent=2))
        return
    if not given:
        die("profile set 至少要给一个字段，例如 --interview 2027-02-01。")
    changed = apply_profile_args(p, a, kb)
    check_profile(p, kb)
    write_json(PROFILE, p)
    print(f"已更新 {', '.join(dict.fromkeys(changed))}。改了方向、时长、复习日或跳过的章节后，运行 `plan` 重排。")
    print(json.dumps(p, ensure_ascii=False, indent=2))


def paused(profile: dict, day: dt.date) -> dict | None:
    d = day.isoformat()
    return next((x for x in profile.get("pauses", []) if x["from"] <= d <= x["to"]), None)


def cmd_pause(a, kb: KB):
    p = load_profile()
    if a.clear:
        p["pauses"] = []
        msg = "已清除全部暂停。"
    elif a.from_ or a.to:
        if not (a.from_ and a.to):
            die("--from 和 --to 要一起给。")
        f, t = parse_date(a.from_), parse_date(a.to)
        if t < f:
            die(f"--to {t} 早于 --from {f}。")
        p["pauses"] = sorted(p.get("pauses", []) + [{"from": f.isoformat(), "to": t.isoformat()}],
                             key=lambda x: x["from"])
        msg = f"已暂停 {f} 至 {t}：这几天不排新学，不算落后。"
    else:
        out({"pauses": p.get("pauses", [])}, a.json, lambda d: "\n".join(
            f"- {x['from']} 至 {x['to']}" for x in d["pauses"]) or "没有暂停。")
        return
    write_json(PROFILE, p)
    if (home() / PLAN).exists():
        day = parse_date(a.date)
        start = max(parse_date(p["start"]), day)
        state = load_state(kb, p, day)
        plan, info = build_plan(p, kb, start, state.learned, day)
        write_json(PLAN, {"chapters": plan, "order": info["order"]})
        msg += f"计划已从 {start} 起重排。"
    print(msg)


def level_of(profile: dict, cid: str) -> str:
    """章节对这个用户属于 weak / strong / normal。可以按章节 ID 或方向名标注。"""
    group = cid.split("/", 1)[0]
    for key in ("weak", "strong"):
        if cid in profile[key] or group in profile[key]:
            return key
    return "normal"


# ---------- 计划 ----------

def skip_set(profile: dict, kb: KB) -> set[str]:
    """画像里的 skip。旧画像可能存了方向名，这里也展开。"""
    res = set()
    for x in profile.get("skip", []):
        res |= {x} if x in kb.chapters else set(kb.tracks[x]["chapter_ids"]) if x in kb.tracks else \
            set(kb.core_order) if x == "core" else set(kb.design_order) if x == "design" else set()
    return res


def chapter_sequence(profile: dict, kb: KB) -> list[str]:
    """新学顺序：先通用层（方向前置的章节排前面），再按主方向优先交替排各方向章节，最后是设计题。"""
    skip = skip_set(profile, kb)
    prereq: list[str] = []
    for t in profile["tracks"]:
        for c in kb.tracks[t].get("prerequisites", []):
            if c not in prereq:
                prereq.append(c)
    core = [c for c in prereq + [c for c in kb.core_order if c not in prereq] if c not in skip]
    lists = {t: [c for c in kb.tracks[t]["chapter_ids"] if c not in skip] for t in profile["tracks"]}
    tracks_seq: list[str] = []
    while any(lists.values()):               # 主方向每轮排 2 章，其他方向每轮 1 章
        for t in track_order(profile):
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
    pos = {c: i for i, c in enumerate(full)}
    prereq = {c for t in profile["tracks"] for c in kb.tracks[t].get("prerequisites", [])}
    rank_track = {t: i for i, t in enumerate(track_order(profile))}

    def key(cid: str):
        group = cid.split("/", 1)[0]
        if group == "core":
            tier = 0 if cid in prereq else 2
        elif group == "design":
            tier = 4
        else:
            tier = 1 if kb.chapters[cid].weight >= 3 else 3
        return (tier, rank_track.get(group, 0) if tier in (1, 3) else 0, pos[cid])

    return sorted(full, key=key)


def chapter_minutes(profile: dict, kb: KB, cid: str) -> int:
    m = kb.chapters[cid].minutes
    lv = level_of(profile, cid)
    return max(30, m // 2) if lv == "strong" else int(m * 1.5) if lv == "weak" else m


def is_rest(profile: dict, day: dt.date) -> bool:
    """不排新学的日子：每周的复习日，加上暂停的日子。"""
    return day.weekday() in profile["rest_weekdays"] or paused(profile, day) is not None


def study_days(profile: dict, a: dt.date, b: dt.date) -> int:
    """a 到 b（含两端）之间的学习日天数，复习日和暂停的日子不算。b 早于 a 时为 0。"""
    return sum(1 for i in range((b - a).days + 1) if not is_rest(profile, a + dt.timedelta(days=i)))


def next_study_day(profile: dict, day: dt.date) -> dt.date:
    for _ in range(3700):
        if not is_rest(profile, day):
            return day
        day += dt.timedelta(days=1)
    die("十年内找不到学习日：检查画像的 rest_weekdays 和 pauses（运行 `doctor`）。")


def schedule_chapters(profile: dict, kb: KB, start: dt.date, seq: list[str]) -> list[dict]:
    """按每天新学预算把章节排到日期上。

    days 是这一章每天分到的分钟数（{"2026-12-03": 60, ...}）；start/end 是首尾两天。
    一天学完一章还剩 10 分钟以上时，下一章从同一天开始。
    """
    budget = new_budget(profile)
    plan = []
    day, left = next_study_day(profile, start), budget
    for cid in seq:
        need = total = chapter_minutes(profile, kb, cid)
        days: dict[str, int] = {}
        while need > 0:
            use = min(need, left)
            days[day.isoformat()] = days.get(day.isoformat(), 0) + use
            need, left = need - use, left - use
            if need > 0:
                day, left = next_study_day(profile, day + dt.timedelta(days=1)), budget
        ch = kb.chapters[cid]
        plan.append({"chapter": cid, "title": ch.title, "start": min(days), "end": max(days),
                     "minutes": total, "days": days, "level": level_of(profile, cid), "ready": ch.ready})
        if left <= 10:
            day, left = next_study_day(profile, day + dt.timedelta(days=1)), budget
    return plan


def interview_note(profile: dict, day: dt.date) -> str | None:
    iv = interview_of(profile)
    if iv and iv < day:
        return (f"面试日 {iv} 已过。还有下一场就用 `profile set --interview YYYY-MM-DD` 改日期；"
                "面完了就用 `debrief` 记下被问到的题。")
    return None


def build_plan(profile: dict, kb: KB, start: dt.date, learned: dict, day: dt.date) -> tuple[list[dict], dict]:
    """排新学计划。返回 (计划, 说明)。

    设了面试日期、按默认顺序排不完时，改用 priority_sequence：先排面试最常考的，
    排到面试日之后的章节列在说明的 after_interview 里，留给用户决定怎么调整。
    面试日已过时不按面试日排，只给提示。
    """
    todo = [c for c in chapter_sequence(profile, kb) if c not in learned]
    plan = schedule_chapters(profile, kb, start, todo)
    info = {"order": "default", "after_interview": [], "warnings": []}
    passed = interview_note(profile, day)
    if passed:
        info["warnings"].append(passed)
        return plan, info
    iv = interview_of(profile)
    if not (iv and plan):
        return plan, info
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
    day = parse_date(a.date)
    state = load_state(kb, profile, day)
    if a.daily_minutes or a.skip is not None:
        # 试算：临时换掉每天时长或跳过的章节，只显示结果，不保存，也不改画像
        if not a.dry_run:
            die("--daily-minutes 和 --skip 只用于试算，要和 --dry-run 一起用；确定后用 `profile set` 改画像。")
        profile = dict(profile)
        if a.daily_minutes:
            profile["daily_minutes"] = a.daily_minutes
        if a.skip is not None:
            profile["skip"] = expand_chapters(kb, csv(a.skip), "skip")
    start = parse_date(a.start) if a.start else max(parse_date(profile["start"]), day)
    plan, info = build_plan(profile, kb, start, state.learned, day)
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

    out({"plan": plan, "order": info["order"], "after_interview": info["after_interview"],
         "warnings": info["warnings"]}, a.json, render)


# ---------- 复习队列 ----------

def due_rows(state: State, day: dt.date, coding: bool = False) -> list[Item]:
    """今天到期的题：面试真题在前，然后上次得分低的在前（新题最后），再按到期早晚。"""
    rows = [it for it in state.items.values() if it.is_due(day) and it.qid.startswith("code-") == coding]
    rows.sort(key=lambda it: (not it.priority, it.last_score if it.tried else 3, it.due))
    return rows


def due_reason(it: Item, day: dt.date) -> str:
    """一句话说明这道题为什么今天要练，和 due_rows 的排序依据一致。"""
    parts = ["真实面试被问到，优先练"] if it.priority else []
    if it.resurfaced:
        parts.append("已停复习，面试前回顾一次")
    if not it.tried:
        parts.append("新题，第一次练")
    else:
        parts.append(f"上次 {it.last_score} 分")
        if it.assisted:
            parts.append("上次靠提示答出")
        if it.streak:
            parts.append(f"已连续达标 {it.streak} 次")
    late = (day - it.due).days if it.due and not it.resurfaced else 0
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
            "priority": it.priority, "resurfaced": it.resurfaced, "reason": due_reason(it, day)}


def pick_coding(kb: KB, state: State, day: dt.date) -> dict | None:
    due = due_rows(state, day, coding=True)
    q = kb.questions.get(due[0].qid) if due else next((q for q in kb.coding if q.id not in state.items), None)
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

MODE_OF = {"weak": "先看本章示例和推导，再合书作答",
           "strong": "快速过一遍，直接闭卷做题",
           "normal": "精读后合书口述要点，再做题"}


def plan_days(profile: dict, kb: KB, plan: list[dict]) -> list[dict]:
    """旧版 plan.json 没有 days 字段：按保存的起始日重新分配一遍。"""
    if all("days" in p for p in plan) or not plan:
        return plan
    return schedule_chapters(profile, kb, dt.date.fromisoformat(plan[0]["start"]),
                             [p["chapter"] for p in plan if p["chapter"] in kb.chapters])


def today_new(profile: dict, kb: KB, pending: list[dict], day: dt.date) -> tuple[list[dict], int]:
    """今天的新学内容和落后的学习日天数。

    没落后时按计划里每章每天分到的分钟（days）取今天的部分，第几天按计划算。
    落后（有没学完的章节计划结束日已过）或今天没排但提前学完了，把没学完的章节从今天起
    按每天预算重新分配，第几天从今天算第 1 天。保存的计划不改，落后多时提示用户重排。
    落后天数 = 最早一章计划结束日之后、今天之前的学习日数，再加 1。暂停和复习日不算。
    """
    key = day.isoformat()
    ends = [p["end"] for p in pending if p["end"] < key]
    behind = study_days(profile, dt.date.fromisoformat(min(ends)) + dt.timedelta(days=1),
                        day - dt.timedelta(days=1)) + 1 if ends else 0
    todays = [p for p in pending if key in p["days"]]
    if behind or not todays:
        shifted = schedule_chapters(profile, kb, day, [p["chapter"] for p in pending])
        meta = {p["chapter"]: p for p in pending}
        todays = [{**meta[s["chapter"]], "days": s["days"]} for s in shifted if key in s["days"]]
    res = []
    for p in todays:
        days = sorted(p["days"])
        res.append({**p, "mode": MODE_OF[p["level"]], "today_minutes": p["days"][key],
                    "day_of": [days.index(key) + 1, len(days)],
                    "readme": kb.abspath(kb.chapters[p["chapter"]].path / "README.md")})
    return res, behind


def cmd_today(a, kb: KB):
    profile = load_profile()
    plan = load_plan()
    day = parse_date(a.date)
    state = load_state(kb, profile, day)
    rest = is_rest(profile, day)
    pause = paused(profile, day)
    daily = profile["daily_minutes"]
    result = {"date": day.isoformat(), "weekday": "一二三四五六日"[day.weekday()], "rest_day": rest,
              "paused": pause is not None, "new": [], "behind_days": 0, "reviews": [], "review_overflow": 0,
              "coding": None, "mock": None, "design": None, "notes": []}
    due = due_rows(state, day)
    if pause:
        result["review_overflow"] = len(due)
        result["notes"].append(f"{pause['from']} 至 {pause['to']} 暂停中，今天不安排任务。"
                               f"到期 {len(due)} 题，回来后先清。提前结束暂停用 `pause --clear`。")
        out(result, a.json, lambda d: f"# {d['date']}（周{d['weekday']}）暂停\n\n" + "\n".join(
            f"> {n}" for n in d["notes"]))
        return
    pending = [p for p in plan_days(profile, kb, plan) if p["chapter"] not in state.learned
               and p["chapter"] in kb.chapters]
    if not plan:
        result["notes"].append("还没有计划：先运行 plan。")
    elif not pending:
        result["notes"].append("计划里的章节都学完了，进入全量复习和模拟阶段。")
    elif not rest:
        result["new"], result["behind_days"] = today_new(profile, kb, pending, day)
        if result["behind_days"] > 3:
            result["notes"].append(f"比计划落后 {result['behind_days']} 个学习日，建议运行 `plan` 从今天重排。")

    cap = max(3, int(daily * (REST_REVIEW_SHARE if rest else REVIEW_SHARE) / REVIEW_MINUTES))
    if not pending:
        cap = max(cap, int(daily * 0.7 / REVIEW_MINUTES))
    result["reviews"] = [review_entry(kb, state, it, day) for it in due[:cap]]
    result["review_overflow"] = max(0, len(due) - cap)
    if rest:
        result["mock"] = "做一次 30-45 分钟模拟面试：运行 `mock`，流程见 references/mock.md。"
        result["design"] = pick_design(kb, profile, state)
    else:
        result["coding"] = pick_coding(kb, state, day)
    iv = interview_of(profile)
    if iv and iv >= day:
        result["notes"].append(f"距面试 {(iv - day).days} 天。")
        if (iv - day).days <= RESURFACE_DAYS and any(it.resurfaced for it in due):
            result["notes"].append("面试前回顾：已停复习的题重新排进复习，每天按上限列出。")
    elif iv:
        result["notes"].append(interview_note(profile, day))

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
    profile = read_profile()
    day = not_future(parse_date(a.date))
    for cid in a.chapters:
        if cid not in kb.chapters:
            die(f"没有章节 {cid}。用 `plan --list` 查看章节 ID。")
    with locked():
        state = load_state(kb, profile, today())
        known = set(state.items)
        when = "今天" if day == today() else day.isoformat()
        for cid in dict.fromkeys(a.chapters):
            if cid in state.learned:
                print(f"{cid} 在 {state.learned[cid]} 已经标记学完，这次不重复记录。")
                continue
            new = [q.id for q in kb.chapters[cid].questions if q.id not in known]
            known |= set(new)
            append_event({"type": "learned", "date": day.isoformat(), "chapter": cid})
            print(f"{cid} 已标记学完；{len(new)} 道新题进入复习队列，{when}到期。")


# ---------- 练习 ----------

def cmd_next(a, kb: KB):
    day = parse_date(a.date)
    state = load_state(kb, read_profile(), day)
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
    if q is not None:
        data = {"id": q.id, "title": q.title, "level": q.level, "tags": q.tags,
                "where": f"{kb.abspath(q.file)}:{q.line}", "chapter": q.chapter, "custom": False}
        if a.answer:
            data.update(answer=q.answer, followups=q.followups, body=q.body)
    else:
        state = load_state(kb, read_profile(), parse_date(a.date))
        c = state.custom.get(a.qid)
        if c is None:
            die(f"没有题目 {a.qid}")
        notes = [e.get("note") for e in state.attempts if e["qid"] == a.qid and e.get("note")]
        data = {"id": a.qid, "title": c["text"], "level": None, "tags": [],
                "where": "真实面试题（自己整理答案）", "chapter": None, "custom": True,
                "note": notes[-1] if notes else None}
        if a.answer:
            data.update(answer=None, followups=None, body=None)

    def render(d):
        s = f"{d['id']} {d['title']}\n难度：{d['level'] or '-'}  位置：{d['where']}"
        if d.get("custom"):
            s += f"\n记下的备注：{d['note'] or '无'}"
            if a.answer:
                s += "\n\n这是自己记下的面试题，知识库里没有评分参考，和用户一起整理要点。"
        elif d.get("body"):
            s += f"\n\n{d['body']}"
        return s

    out(data, a.json, render)


def summarize_record(kb: KB, profile: dict | None, e: dict, pre: dict | None = None) -> str:
    """写入一条作答事件（pre 是先写的自记题事件），并用一句话说明它对排期的影响。

    读日志、写入、重放都在锁里完成；重放后按对象本身找到这次的作答，不靠文件行号。
    """
    with locked():
        events = read_events()
        until = today()
        iv = interview_of(profile)
        before = replay(kb, [x for x in events if x["date"] <= until.isoformat()], iv, until)
        old = before.items.get(e["qid"])
        old_priority = bool(old and old.priority)
        if pre is not None:
            pre["qid"] = e["qid"] = next_custom_id(events)
            append_event(pre)
            events.append(pre)
        append_event(e)
        events.append(e)
    shown = [x for x in events if x["date"] <= until.isoformat()]
    state = replay(kb, shown, iv, until)
    it = state.items[e["qid"]]
    att = next(x for x in state.attempts if shown[x["index"]] is e)
    nxt = "不再安排复习" if it.retired else f"下次 {it.due}"
    notes = []
    if e.get("assisted") and e["score"] > att["score"]:
        notes.append("有提示，按 1 分记")
    if not att["counted"]:
        notes.append("今天已练过，这次不加连续达标、不推迟复习")
    elif att["learning_day"] and att["score"] == 2 and e["source"] != "interview":
        notes.append("学完当天答对不算连续达标，明天再练一次")
    if any(x["date"] > e["date"] for x in before.attempts if x["qid"] == e["qid"]):
        notes.append(f"按 {e['date']} 补记，之后的记录已按日期重算")
    if old_priority and not it.priority:
        notes.append("面试真题已答到 2 分，回到普通排期")
    tail = "；" + "；".join(notes) if notes else ""
    return f"{e['qid']} 记 {att['score']} 分，{nxt}（连续达标 {it.streak} 次）{tail}。"


def check_score(score: int) -> None:
    if score not in (0, 1, 2):
        die("得分只能是 0、1、2")


def cmd_record(a, kb: KB):
    profile = read_profile()
    day = not_future(parse_date(a.date))
    check_score(a.score)
    state = load_state(kb, profile, today())
    if a.qid not in kb.questions and a.qid not in state.custom:
        die(f"没有题目 {a.qid}")
    e = {"type": "attempt", "date": day.isoformat(), "qid": a.qid, "score": a.score,
         "source": "mock" if a.mock else "drill"}
    if a.assisted:
        e["assisted"] = True
    if a.mock:
        if a.mock not in state.mocks:
            known = "、".join(sorted(state.mocks)[-3:]) or "无"
            die(f"没有模拟面试场次 {a.mock}。场次由 mock 组卷时给出（最近的：{known}）；先运行 mock。")
        planned = state.mocks[a.mock].get("qids") or []
        if planned and a.qid not in planned:
            die(f"{a.qid} 不在模拟面试 {a.mock} 的题目里（这场出的是：{'、'.join(planned)}）。"
                "记错了场次或题号；这题如果是平时练的，去掉 --mock。")
        e["session"] = a.mock
    if a.note:
        e["note"] = a.note
    print(summarize_record(kb, profile, e))


def cmd_debrief(a, kb: KB):
    profile = read_profile()
    day = not_future(parse_date(a.date)).isoformat()
    check_score(a.score)
    pre = None
    if a.qid:
        state = load_state(kb, profile, today())
        if a.qid not in kb.questions and a.qid not in state.custom:
            die(f"没有题目 {a.qid}")
        qid = a.qid
    else:
        if not a.text.strip():
            die("--text 不能为空。")
        qid = None                       # 在锁里分配，免得两个会话拿到同一个题号
        pre = {"type": "custom", "date": day, "qid": None, "text": a.text}
    e = {"type": "attempt", "date": day, "qid": qid, "score": a.score, "source": "interview"}
    for k in ("company", "note"):
        if getattr(a, k):
            e[k] = getattr(a, k)
    print(summarize_record(kb, profile, e, pre))


def cmd_undo(a, kb: KB):
    """删掉最后写入的一条作答（可限定题号）。自记题的题面事件保留，题号不会被后来的题复用。"""
    with locked():
        events = read_events()
        idx = next((i for i in range(len(events) - 1, -1, -1) if events[i]["type"] == "attempt"
                    and (not a.qid or events[i]["qid"] == a.qid)), None)
        if idx is None:
            die(f"没有可以撤销的作答记录{'：' + a.qid if a.qid else ''}。")
        e = events.pop(idx)
        write_events(events)
    profile = read_profile()
    it = replay(kb, events, interview_of(profile), today()).items.get(e["qid"])
    if it is None:
        now = "这道题已不在复习队列里"
    elif it.retired:
        now = "现在不再安排复习"
    else:
        now = f"现在下次复习是 {it.due}（连续达标 {it.streak} 次）"
    print(f"已撤销 {e['date']} {e['qid']} 记的 {e['score']} 分；{now}。")


# ---------- 模拟面试 ----------

def mock_sessions(state: State) -> list[tuple[str, list[dict]]]:
    """全部模拟面试场次：组卷时记下的场次，加上只有作答记录的场次（旧数据）。

    同一场同一题记了多次时取最后一次。按组卷日期（没有组卷事件时按第一条记录）和写入顺序排序。
    """
    groups: dict[str, list[dict]] = {sid: [] for sid in state.mocks}
    for e in state.attempts:
        if e["source"] == "mock":
            groups.setdefault(e["session"], []).append(e)
    res = []
    for sid, es in groups.items():
        last: dict[str, dict] = {}
        for e in es:
            last.pop(e["qid"], None)
            last[e["qid"]] = e
        m = state.mocks.get(sid)
        key = (m["date"], m["index"]) if m else (es[0]["date"], es[0]["index"])
        res.append((key, sid, list(last.values())))
    res.sort(key=lambda g: (g[0], g[1]))
    return [(sid, es) for _, sid, es in res]


def session_date(state: State, sid: str, entries: list[dict]) -> str:
    m = state.mocks.get(sid)
    return m["date"] if m else entries[0]["date"]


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
    if a.n < 1:
        die("-n 至少是 1。")
    day = parse_date(a.date)
    state = load_state(kb, profile, day)
    track = a.track or profile["primary"]
    if track not in TRACKS:
        die(f"--track 需从 {', '.join(TRACKS)} 中选")
    learned = set(state.learned)
    if a.design:
        cands = [c for c in kb.design_order if track in kb.chapters[c].tags]
        if not cands:
            die(f"{track} 方向还没有设计题。")
        done = [c for c in cands if c in learned]
        note = None if done else f"{track} 方向的设计题都还没学，这道题先当预习：做完再 `learned`。"
        cid = min(done or cands, key=lambda c: lowest_score(kb, state, c))
        ch = kb.chapters[cid]
        data = {"track": track, "design": {"chapter": cid, "title": ch.title, "minutes": ch.minutes,
                                           "readme": kb.abspath(ch.path / "README.md"),
                                           "questions": [describe(kb, state, q.id) for q in ch.questions]},
                "note": note}
        out(data, a.json, lambda d: f"# 设计题模拟：{d['design']['title']}（限时 {d['design']['minutes']} 分钟）\n"
                                    f"题目与评分参考：{d['design']['readme']}\n流程见 references/design.md。"
                                    + (f"\n\n> {d['note']}" if d["note"] else ""))
        return
    weight = {q.id: kb.chapters[q.chapter].weight for q in kb.all_questions() if q.chapter}
    pool_core = [q for c in kb.core_order for q in kb.chapters[c].questions]
    pool_track = [q for c in kb.tracks[track]["chapter_ids"] for q in kb.chapters[c].questions]
    tagged = [q for q in pool_core if track in q.tags]

    def key(qid: str):
        # 没练过、上次分低的在前；同分时面试出现频率高（weight 大）的章节在前，再按难度从高到低
        it = state.items.get(qid)
        q = kb.questions.get(qid)
        return (not (it and it.priority), it.last_score if it and it.tried else -1,
                -weight.get(qid, 1), -((q.level if q else None) or 1))

    def ok(q: Question) -> bool:
        it = state.items.get(q.id)
        return q.chapter in learned or bool(it and it.priority)

    # 真实面试问过、还没答到 2 分的题和自记的面试题排在最前，最多占三分之一
    special = sorted((it.qid for it in state.items.values() if (it.priority or it.qid in state.custom)
                      and not it.qid.startswith("code-")), key=key)[:max(1, a.n // 3)]
    picked: list[str] = list(special[:a.n])
    for pool, k in (([q for q in pool_track if ok(q)], math.ceil(a.n * 0.5)),
                    ([q for q in tagged if ok(q)], math.ceil(a.n * 0.3)),
                    ([q for q in pool_core if ok(q)], a.n)):
        for qid in sorted((q.id for q in pool), key=key):
            if len(picked) >= a.n or k <= 0:
                break
            if qid not in picked:
                picked.append(qid)
                k -= 1
    from_learned = len(picked)
    for pool in (pool_track, tagged, pool_core):   # 已学的不够：从还没学的章节补，先方向再通用
        for qid in sorted((q.id for q in pool), key=key):
            if len(picked) >= a.n:
                break
            if qid not in picked:
                picked.append(qid)
    not_future(day)
    with locked():
        state = load_state(kb, profile, day)
        session = suggest_session(state, day)
        append_event({"type": "mock", "date": day.isoformat(), "session": session, "track": track,
                      "qids": picked})
    notes = []
    if not pool_track:
        notes.append(f"{track} 方向还没有题目，这套题全部来自通用层。")
    if from_learned < len(picked):
        notes.append(f"已学章节里可用的题只有 {from_learned} 道，另从还没学的章节补了 "
                     f"{len(picked) - from_learned} 道；这些题答不上很正常，复盘时不必按 0 分打击信心。")
    if len(picked) < a.n:
        notes.append(f"题库里可用的题只有 {len(picked)} 道，少于要求的 {a.n} 道。")
    data = {"track": track, "session": session,
            "questions": [describe(kb, state, q) for q in picked], "note": "".join(notes) or None}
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
    return {"session": sid, "date": session_date(state, sid, entries), "questions": rows, "unscored": unscored,
            "total": total, "max": 2 * len(rows),
            "avg": round(total / len(rows), 2) if rows else None,
            "by_chapter": _dist([{**r, "chapter": r["chapter"] or "（知识库外）"} for r in rows], "chapter"),
            "by_level": sorted(_dist([{**r, "level": r["level"] or 0} for r in rows], "level"),
                               key=lambda x: x["level"])}


def cmd_mock_report(a, kb: KB):
    day = parse_date(a.date)
    state = load_state(kb, read_profile(), day)
    sessions = mock_sessions(state)
    if a.list:
        data = {"sessions": [{"session": sid, "date": session_date(state, sid, es), "n": len(es),
                              "planned": len(state.mocks.get(sid, {}).get("qids", [])),
                              "avg": round(sum(e["score"] for e in es) / len(es), 2) if es else None}
                             for sid, es in sessions]}
        out(data, a.json, lambda d: "\n".join(
            f"- {x['session']}（{x['date']}）已记分 {x['n']}/{x['planned'] or x['n']} 题"
            + (f"，平均 {x['avg']}" if x["avg"] is not None else "") for x in d["sessions"])
            or "还没有模拟面试记录。")
        return
    if a.session:
        idx = next((i for i, (sid, _) in enumerate(sessions) if sid == a.session), None)
        if idx is None:
            die(f"没有模拟面试场次 {a.session}。用 `mock-report --list` 查看。")
    else:
        cands = [i for i, (_, es) in enumerate(sessions) if es]
        if not cands:
            out({"report": None, "previous": None}, a.json,
                lambda d: "还没有记过分的模拟面试（record 时加 --mock <场次>）。")
            return
        idx = cands[-1]
    cur = summarize_mock(kb, state, *sessions[idx])
    prev_idx = next((i for i in range(idx - 1, -1, -1) if sessions[i][1]), None)
    prev = summarize_mock(kb, state, *sessions[prev_idx]) if prev_idx is not None else None
    cmp_ = None
    if prev and cur["questions"]:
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
        if not r["questions"]:
            L = [f"# 模拟面试汇总：{r['session']}（{r['date']}）", "这一场还没有记分。"]
            if r["unscored"]:
                L.append("组卷时出的题：" + "、".join(f"{q['id']} {q['title']}" for q in r["unscored"]))
            L.append(f"复盘记分时用 `record <题号> <得分> --mock {r['session']}`。")
            return "\n".join(L)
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
            L.append("这是第一场记过分的模拟面试，没有可对比的上一场。")
        else:
            L.append(f"和上一场 {p_['session']}（{p_['date']}）比：平均 {p_['avg']} → {r['avg']}"
                     f"（{p_['avg_delta']:+.2f}）。")
            L += [f"- 重复题 {q['id']}：{q['before']} → {q['after']}" for q in p_["same_questions"]]
            L += [f"- 章节 {c['chapter']}：{c['before']} → {c['after']}（{c['delta']:+.2f}）" for c in p_["chapters"]]
        return "\n".join(L)

    out({"report": cur, "previous": cmp_}, a.json, render)


def cmd_diagnose(a, kb: KB):
    profile = load_profile()
    state = load_state(kb, profile, parse_date(a.date))
    picked = []
    for c in [c for c in chapter_sequence(profile, kb) if kb.chapters[c].ready]:
        picked.append(min(kb.chapters[c].questions, key=lambda q: abs((q.level or 2) - 2)))
        if len(picked) >= a.n:
            break
    out({"questions": [describe(kb, state, q.id) for q in picked]}, a.json,
        lambda d: "\n".join(f"- {q['chapter']}：{q['id']} {q['title']}" for q in d["questions"])
        or "知识库里还没有可用的诊断题。")


# ---------- 统计与薄弱章节 ----------

def stats_order(profile: dict | None, kb: KB, state: State) -> list[str]:
    """stats 的章节顺序：当前计划顺序，后面补上学过但已不在当前方向里的章节。"""
    order = chapter_sequence(profile, kb) if profile else list(kb.chapters)
    extra = sorted((c for c in state.learned if c in kb.chapters and c not in order), key=lambda c: state.learned[c])
    return order + extra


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
    order = stats_order(profile, kb, state)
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


def practice_streak(days: set[str], day: dt.date) -> int:
    """连续练习天数。今天还没练时从昨天往回数，不因为今天还没开始就清零。"""
    d = day if day.isoformat() in days else day - dt.timedelta(days=1)
    n = 0
    while d.isoformat() in days:
        n, d = n + 1, d - dt.timedelta(days=1)
    return n


def cmd_stats(a, kb: KB):
    profile = read_profile()
    day = parse_date(a.date)
    state = load_state(kb, profile, day)
    weak = chapter_weakness(kb, state, profile, day)
    score_of = {w["chapter"]: w["score"] for w in weak}
    rows = []
    for cid in stats_order(profile, kb, state):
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
    worst = sorted((it for it in state.items.values() if it.tried and it.last_score < 2),
                   key=lambda it: (it.last_score, it.streak))[:5]
    data = {"chapters": rows, "practice_days": len(days), "streak": practice_streak(days, day),
            "practiced_today": day.isoformat() in days,
            "due_today": len(due_rows(state, day)),
            "weakest": [{**describe(kb, state, it.qid), "last_score": it.last_score} for it in worst],
            "weak_chapters": weak[:WEAK_TOP]}

    def render(d):
        tail = "" if d["practiced_today"] or not d["streak"] else "（今天还没练）"
        L = [f"练习 {d['practice_days']} 天，连续 {d['streak']} 天{tail}；今天到期 {d['due_today']} 题。", "",
             "| 章节 | 题数 | 已练 | 达标 | 0 分 | 已停复习 | 学完日期 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['chapter']} | {r['total']} | {r['tried']} | {r['solid']} | {r['weak']} | {r['retired']} | "
              f"{r['learned'] or '-'} |" for r in d["chapters"]]
        if d["weakest"]:
            L += ["", "最需要补的题："] + [f"- {w['id']} {w['title']}（上次 {w['last_score']} 分）" for w in d["weakest"]]
        if d["weak_chapters"]:
            L += ["", "最该补的章节（薄弱度 0-100，越高越该补）："] + [render_weak(w) for w in d["weak_chapters"]]
        return "\n".join(L)

    out(data, a.json, render)


# ---------- 周报与备份 ----------

def week_report(kb: KB, profile: dict | None, anchor: dt.date, today: dt.date) -> dict:
    mon = anchor - dt.timedelta(days=anchor.weekday())
    sun = mon + dt.timedelta(days=6)
    nmon, nsun = sun + dt.timedelta(days=1), sun + dt.timedelta(days=7)
    as_of = min(sun, today)
    state = load_state(kb, profile, as_of)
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


def out_path(kb: KB, s: str, what: str) -> Path:
    dest = Path(s).expanduser().resolve()
    if dest == kb.root.resolve() or kb.root.resolve() in dest.parents:
        die(f"{what}含个人学习数据，不要写进知识库仓库：{dest}")
    if not dest.parent.is_dir():
        die(f"目录不存在：{dest.parent}")
    return dest


def cmd_export(a, kb: KB):
    if a.all:
        if a.week is not None:
            die("--all 和 --week 不能一起用。")
        if not a.out:
            die("--all 要和 --out <文件> 一起用。")
        dest = out_path(kb, a.out, "备份")
        data = {"exported_at": dt.datetime.now().isoformat(timespec="seconds"), "version": 1,
                "profile": read_json(PROFILE), "plan": read_json(PLAN), "events": read_events()}
        write_text(dest, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        res = {"out": str(dest), "events": len(data["events"])}
        out(res, a.json, lambda d: f"已备份到 {d['out']}（{d['events']} 条事件，含画像和计划）")
        return
    day = parse_date(a.date)
    data = week_report(kb, read_profile(), parse_date(a.week) if a.week else day, day)
    md = render_week(data)
    if a.out:
        dest = out_path(kb, a.out, "周报")
        dest.write_text(md, encoding="utf-8")
        data["out"] = str(dest)
    if a.json:
        print(json.dumps({**data, "markdown": md}, ensure_ascii=False, indent=2))
    else:
        print(f"周报已写入 {data['out']}" if a.out else md, end="\n" if a.out else "")


# ---------- 自检 ----------

def json_problems(name: str) -> tuple[object, list[str]]:
    f = home() / name
    if not f.exists():
        return None, []
    try:
        return json.loads(f.read_text(encoding="utf-8")), []
    except ValueError as e:
        return None, [f"{name}：不是合法的 JSON（{e}）"]


def profile_problems(p, kb: KB) -> list[str]:
    if not isinstance(p, dict):
        return [f"{PROFILE}：应为 JSON 对象"]
    errs = []
    for k in ("tracks", "primary", "daily_minutes", "rest_weekdays", "start", "weak", "strong", "skip"):
        if k not in p:
            errs.append(f"{PROFILE}：缺少 {k}")
    if errs:
        return errs
    if not isinstance(p["tracks"], list) or not p["tracks"] or any(t not in TRACKS for t in p["tracks"]):
        errs.append(f"{PROFILE}：tracks 应从 {', '.join(TRACKS)} 中选，收到 {p['tracks']!r}")
    elif p["primary"] not in p["tracks"]:
        errs.append(f"{PROFILE}：primary {p['primary']!r} 不在 tracks 里")
    if isinstance(p["daily_minutes"], bool) or not isinstance(p["daily_minutes"], int) \
            or not 30 <= p["daily_minutes"] <= 720:
        errs.append(f"{PROFILE}：daily_minutes 应为 30 到 720 的整数，收到 {p['daily_minutes']!r}")
    rw = p["rest_weekdays"]
    if not isinstance(rw, list) or any(isinstance(x, bool) or x not in range(7) for x in rw):
        errs.append(f"{PROFILE}：rest_weekdays 应为 0 到 6 的整数列表，收到 {rw!r}")
    elif len(set(rw)) >= 7:
        errs.append(f"{PROFILE}：rest_weekdays 把 7 天都设成了复习日")
    for k in ("start", "interview"):
        if p.get(k) is not None and to_date(p[k]) is None:
            errs.append(f"{PROFILE}：{k} 应为 YYYY-MM-DD，收到 {p[k]!r}")
    if to_date(p.get("start")) and to_date(p.get("interview")) and p["interview"] < p["start"]:
        errs.append(f"{PROFILE}：interview {p['interview']} 早于 start {p['start']}")
    for k in ("weak", "strong", "skip"):
        bad = [x for x in p[k] if x not in kb.chapters and x not in GROUPS] if isinstance(p[k], list) else [p[k]]
        if bad:
            errs.append(f"{PROFILE}：{k} 里有不认识的章节或方向：{', '.join(map(str, bad))}")
    for x in p.get("pauses", []):
        if not (isinstance(x, dict) and to_date(x.get("from")) and to_date(x.get("to")) and x["from"] <= x["to"]):
            errs.append(f"{PROFILE}：pauses 里有不合法的区间：{x!r}")
    return errs


def plan_problems(pl, kb: KB) -> list[str]:
    if not isinstance(pl, dict) or not isinstance(pl.get("chapters"), list):
        return [f"{PLAN}：应为带 chapters 列表的 JSON 对象"]
    errs = []
    for i, c in enumerate(pl["chapters"], 1):
        if not isinstance(c, dict) or c.get("chapter") not in kb.chapters:
            errs.append(f"{PLAN}：第 {i} 章不是知识库里的章节：{(c or {}).get('chapter') if isinstance(c, dict) else c!r}")
            continue
        if to_date(c.get("start")) is None or to_date(c.get("end")) is None:
            errs.append(f"{PLAN}：{c['chapter']} 的 start/end 不是合法日期")
        days = c.get("days")
        if days is not None and not (isinstance(days, dict) and all(to_date(k) for k in days)):
            errs.append(f"{PLAN}：{c['chapter']} 的 days 不合法")
    if errs:
        errs.append(f"{PLAN} 可以直接重新生成：运行 `plan`。")
    return errs


def cmd_doctor(a, kb: KB):
    events, problems = scan_events()
    known_custom = {e["qid"] for e in events if e["type"] == "custom"}
    sessions = {e["session"] for e in events if e["type"] == "mock"}
    for e in events:
        if e["type"] == "custom" and not CUSTOM_RE.match(e["qid"]):
            problems.append(f"{EVENTS}：自记题号 {e['qid']} 不是 custom-NNN 格式")
    seen = [e["qid"] for e in events if e["type"] == "custom"]
    dup = sorted({q for q in seen if seen.count(q) > 1})
    if dup:
        problems.append(f"{EVENTS}：自记题号重复：{', '.join(dup)}（旧版本 undo 后复用了题号）")
    for e in events:
        if e["type"] == "attempt" and e["qid"].startswith("custom-") and e["qid"] not in known_custom:
            problems.append(f"{EVENTS}：作答 {e['date']} {e['qid']} 找不到对应的自记题")
        if e["type"] == "attempt" and e["source"] == "mock" and e["session"] not in sessions:
            problems.append(f"{EVENTS}：作答 {e['date']} {e['qid']} 的场次 {e['session']} 没有组卷记录（旧数据，可以忽略）")
    future = [e for e in events if e["date"] > today().isoformat()]
    if future:
        problems.append(f"{EVENTS}：有 {len(future)} 条记录的日期晚于今天（最晚 {max(e['date'] for e in future)}），"
                        "这些记录到那天才会计入")
    prof, errs = json_problems(PROFILE)
    problems += errs
    if prof is not None:
        problems += profile_problems(prof, kb)
    pl, errs = json_problems(PLAN)
    problems += errs
    if pl is not None:
        problems += plan_problems(pl, kb)
    res = {"home": str(home()), "events": len(events), "problems": problems, "ok": not problems}
    out(res, a.json, lambda d: (f"检查 {d['home']}：{d['events']} 条合法事件，没有发现问题。" if d["ok"] else
                                f"检查 {d['home']}：发现 {len(d['problems'])} 个问题。\n"
                                + "\n".join(f"- {x}" for x in d["problems"])
                                + "\n脚本不会自动修复。改 events.jsonl 前先备份，或先 `export --all --out <文件>`。"))
    if problems:
        sys.exit(1)


# ---------- 入口 ----------

def add_profile_fields(sp, init: bool) -> None:
    sp.add_argument("--tracks", required=init, help=f"逗号分隔，可选 {','.join(TRACKS)}")
    sp.add_argument("--primary", help="主方向，默认 --tracks 的第一个")
    sp.add_argument("--daily-minutes", type=int, required=init, help="每天可用分钟数，30 到 720")
    sp.add_argument("--rest-weekdays", help="复习日（不学新内容），0=周一…6=周日，逗号分隔；"
                                            "传空串表示没有；至少留一天学习日" + ("；默认 6" if init else ""))
    sp.add_argument("--start", help="开始日期" + ("，默认今天" if init else ""))
    sp.add_argument("--interview", help="预计面试日期" + ("" if init else "；传空串表示清除"))
    sp.add_argument("--weak", help="弱项：章节 ID 或方向名（core、design、training 等），逗号分隔")
    sp.add_argument("--strong", help="强项：章节 ID 或方向名，逗号分隔")
    sp.add_argument("--skip", help="已掌握、不用学的章节 ID 或方向名，逗号分隔；方向名展开成章节 ID 保存")
    sp.add_argument("--background", help="一句话背景（只存本地）")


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
    add_profile_fields(sp, init=True)
    sp.add_argument("--force", action="store_true", help="整份重写已有画像（不影响作答记录）；只改个别字段用 profile set")

    sp = add("profile", cmd_profile, "查看画像；profile set 只改给出的字段")
    sp.add_argument("action", nargs="?", choices=["show", "set"], default="show")
    add_profile_fields(sp, init=False)

    sp = add("pause", cmd_pause, "暂停一段时间：不排新学、不算落后，计划顺延")
    sp.add_argument("--from", dest="from_", metavar="YYYY-MM-DD", help="暂停开始日")
    sp.add_argument("--to", metavar="YYYY-MM-DD", help="暂停结束日（含）")
    sp.add_argument("--clear", action="store_true", help="清除全部暂停")

    sp = add("diagnose", cmd_diagnose, "抽诊断题")
    sp.add_argument("-n", type=int, default=8)

    sp = add("plan", cmd_plan, "排新学计划")
    sp.add_argument("--start", help="从这天开始排，默认今天和画像开始日期中较晚的")
    sp.add_argument("--dry-run", action="store_true", help="只显示，不保存")
    sp.add_argument("--daily-minutes", type=int, help="试算：临时换成这个每天分钟数（要加 --dry-run）")
    sp.add_argument("--skip", help="试算：临时换成这些跳过的章节 ID 或方向名，逗号分隔（要加 --dry-run）")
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
    sp.add_argument("--score", type=int, required=True, help="用户自己判断当时答得怎样：0/1/2")
    sp.add_argument("--company", help="公司或轮次（只存本地）")
    sp.add_argument("--note")

    sp = add("undo", cmd_undo, "撤销最后一次作答记录")
    sp.add_argument("qid", nargs="?", help="只撤销这道题最后一次的记录")

    sp = add("mock", cmd_mock, "组模拟面试题")
    sp.add_argument("--track")
    sp.add_argument("--design", action="store_true", help="改为抽一道系统设计整题")
    sp.add_argument("-n", type=int, default=6)

    sp = add("mock-report", cmd_mock_report, "汇总一场模拟面试的得分")
    sp.add_argument("--session", help="场次标识，默认 --date 当天或之前最近一场记过分的")
    sp.add_argument("--list", action="store_true", help="列出全部模拟面试场次，含还没记分的")

    add("stats", cmd_stats, "掌握情况统计")

    sp = add("export", cmd_export, "导出 Markdown 周报，或全部数据的 JSON 备份")
    sp.add_argument("--week", nargs="?", const="", metavar="YYYY-MM-DD",
                    help="导出这一天所在的周（周一到周日）；不写日期时用 --date 或今天")
    sp.add_argument("--all", action="store_true", help="把画像、计划和全部事件写成一个 JSON 备份（要加 --out）")
    sp.add_argument("--out", help="写到这个文件；不写时打印到标准输出。不允许写进知识库仓库")

    add("doctor", cmd_doctor, "检查数据文件，列出全部问题；有问题时退出码为 1")

    a = p.parse_args(argv)
    kb = KB()
    if kb.errors:
        print("知识库有格式问题（运行 tools/validate.py 查看）：" + kb.errors[0], file=sys.stderr)
    a.fn(a, kb)


if __name__ == "__main__":
    main()
