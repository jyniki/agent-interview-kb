#!/usr/bin/env python3
"""interview-coach 的确定性部分：画像、计划、每日任务、作答记录与复习排期。

只用 Python 标准库。用户数据放在 $AIKB_HOME（默认 ~/.agent-interview-kb/），不写进知识库仓库：

  profile.json   学习画像
  plan.json      新学计划
  events.jsonl   事件日志：学完章节、每次作答、自己记下的面试题、项目追问记录。唯一的事实来源
  projects/      项目事实表，每个项目一个 <名字>.json（只存事实和简历、仓库的元数据，不存原文）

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
  doctor       检查 events.jsonl、profile.json、plan.json、projects/，列出全部问题
  practice     按公开项目练架构和同类选型，无须画像
  project      项目模式：事实表（add/list/show/set/scan/check/rm）和项目追问（drill/record）

"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter
from fnmatch import fnmatch
from xml.etree import ElementTree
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
from kb import (CHAIN_GROUPS, CHAIN_ID_RE, DIMS, FACT_FIELDS, KB, NUMERIC_FIELDS, TRACKS,  # noqa: E402
                Question, kb_root)

PROFILE = "profile.json"
PLAN = "plan.json"
EVENTS = "events.jsonl"
LOCK = ".lock"
EVENT_TYPES = ("learned", "attempt", "custom", "mock", "project")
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
    p = Path(os.environ.get("AIKB_HOME") or "~/.agent-interview-kb").expanduser().resolve()
    if any(p.is_relative_to(root) for root in knowledge_roots(kb_root())):
        die("AIKB_HOME 不能指向知识库内部。请改用仓库外的目录，或取消设置以使用默认目录。")
    p.mkdir(parents=True, exist_ok=True)
    return p


def knowledge_roots(active: Path) -> set[Path]:
    """使用外部知识库时，仍保护安装脚本所在的知识库。"""
    roots = {active.resolve()}
    installed = Path(__file__).resolve().parents[3]
    if (installed / "kb" / "paths" / "core.json").is_file():
        roots.add(installed)
    return roots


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

    if t == "project":
        return errs + project_event_problems(e)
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
    projects: list[dict] = field(default_factory=list)     # 项目追问记录，不进复习排期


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
        elif e["type"] == "project":
            st.projects.append({**e, "index": i})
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


def resolve_chapter(kb: KB, value: str) -> str:
    if value in kb.chapters:
        return value
    matches = [cid for cid in kb.chapters if cid.startswith(value.rstrip("-") + "-")]
    if len(matches) == 1:
        return matches[0]
    die(f"没有章节 {value}。用 `plan --list` 查看章节 ID。")


def expand_chapters(kb: KB, values: list[str], opt: str) -> list[str]:
    """把章节 ID、方向名、core、design 展开成章节 ID（保持顺序、去重）。不认识的值报错。"""
    res: list[str] = []
    for x in values:
        if "/" in x:
            ids = [resolve_chapter(kb, x)]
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
            # core/07 这样的章节前缀换成完整章节 ID，level_of 按 ID 匹配
            p[opt] = [x if x in kb.chapters or x in GROUPS else expand_chapters(kb, [x], opt)[0] for x in vals]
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
    if not a.json:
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
    if not a.json:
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
    out({"pauses": p["pauses"], "message": msg}, a.json, lambda _: msg)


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
    → 其余通用章节 → 其余方向章节 → 设计题。weight 是 方向配置里的学习优先级。"""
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
                     "minutes": total, "days": days, "level": level_of(profile, cid)})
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

    设了面试日期、按默认顺序排不完时，改用 priority_sequence：先排学习优先级高的，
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
            f"另有 {len(info['after_interview'])} 章排到面试之后。已改成按学习优先级排课"
            "（方向前置的通用章节 → 各方向优先级高的章节，主方向在前 → 其余）。"
            "要排进更多，可以增加每天时长，或把已掌握的章节加入 --skip。")
    elif (iv - last).days < 7:
        info["warnings"].append(f"新学在 {last} 结束，离面试只剩 {(iv - last).days} 天做全量复习和模拟，偏紧。")
    return plan, info


def cmd_topics(a, kb: KB):
    """直接查询公开技术章节，无须学习画像。"""
    rows = []
    for ch in kb.chapters.values():
        if ch.id.startswith('design/'):
            continue
        domain = ch.path.parent.name
        if a.domain and a.domain != domain:
            continue
        rows.append(dict(domain=domain, chapter=ch.id, title=ch.title,
                         readme=str(ch.path / 'README.md'),
                         questions=[q.id for q in ch.questions]))
    if not rows:
        die("未找到该领域，请用 topics 查看所有领域。")
    rows.sort(key=lambda row: row['domain'])
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(f"{row['domain']}  {row['chapter']}  {row['title']}  {len(row['questions'])} 题")
            print(f"  {row['readme']}")


def cmd_practice(a, kb: KB):
    """从公开项目页组口试，不进入个人项目事实表或写入复习记录。"""
    groups = kb.practice_groups()
    if not groups:
        die("知识库中未找到项目解析。")
    if not a.target:
        if a.compare or a.score is not None:
            die("请指定要练习的项目或分类。")
        rows = {group: list(members) for group, members in groups.items()}
        return out(rows, a.json, lambda d: "\n".join(f"{g}：{', '.join(ids)}" for g, ids in d.items()))

    def lookup(name):
        matches = [p for g, members in groups.items() for slug, p in members.items()
                   if name in (slug, f"{g}/{slug}")]
        if len(matches) != 1:
            die(f"无法唯一定位 {name}，请用 practice 查看分类，再指定 分类/项目。")
        return matches[0]

    if a.target in groups:
        if a.compare:
            die("比较两个具体项目时请指定两个项目名，例如 practice pi --compare deepseek-harness。")
        pages = list(groups[a.target].values())
    else:
        pages = [lookup(a.target)]
        if a.compare:
            other = lookup(a.compare)
            if other == pages[0] or other.parent != pages[0].parent:
                die("请选择同一分类下两个不同的项目。")
            pages.append(other)
    comparison = len(pages) > 1
    source = pages[0].with_name('README.md') if comparison else pages[0]
    if not source.is_file():
        die(f"该分类缺少对比页：{kb.rel(source)}")
    text = source.read_text(encoding='utf-8')
    titles = [page.read_text(encoding='utf-8').splitlines()[0].removeprefix('# ') for page in pages]
    labels = [re.split(r'：|: | · | — ', title, 1)[0] for title in titles]
    names = '、'.join(labels)
    if comparison:
        # 只取以项目为列的对比表，跳过列出项目名和版本号的导读表。
        tables = re.finditer(r'(?m)^(\|.*)\n\|[ :|-]+\| *\n((?:\|.*(?:\n|$))+)', text)
        rows = next((m[2] for m in tables if all(label in m[1] for label in labels)), '')
        focus = '、'.join(line.split('|')[1].strip() for line in rows.splitlines()[:3])
        prompt = f"从 {names} 中选择一个方案。给出同一项任务及其约束，比较实现路径和维护成本，再解释你的选择。"
        if focus:
            prompt += f"可以围绕这几点展开：{focus}。"
    else:
        prompt = f"{titles[0]}。选一项典型任务，说明请求从哪里进入，哪些组件执行操作，任务状态和最终结果由谁保存。"
    data = dict(mode='compare' if comparison else 'architecture', category=pages[0].parent.name,
                projects=[p.stem for p in pages], prompt=prompt, readme=kb.abspath(source))
    if a.score is not None:
        q = kb.practice_question(([source] if comparison else []) + pages)
        if not q:
            die("项目没有关联到可练习的知识章或设计题，请检查正文链接。")
        review = q.review() or dict(title=kb.chapters[q.chapter].title,
                                    where=kb.abspath(q.file.with_name('README.md')))
        if a.score == 0:
            followup = "先读主讲小节，合上材料后回答配套练习。"
        elif a.score == 1:
            asks = re.findall(r'^(?:## |\*\*)(?:(?:系统设计|面试)追问：)?([^*\n]+？)(?:\*\*|$)', text, re.M)
            followup = asks[-1] if asks else (
                "保留同一项任务，换成另一个方案后，哪些接口和数据需要迁移？" if comparison else
                "任务已经执行，结果却还没送达。恢复后凭什么判断能否重试？")
        else:
            followup = ("改变哪一项约束会让你改选其他方案？设计一次能验证这个判断的对照。" if comparison else
                        f"假设 {names} 已经完成操作，但客户端收不到响应。你会检查哪些证据，怎样验证恢复方案？")
        data.update(score=a.score, followup=followup, review=review,
                    exercise=dict(id=q.id, title=q.title, where=f"{kb.abspath(q.file)}:{q.line}"))

    def render(d):
        if 'exercise' not in d:
            return d['prompt']
        exercise, review = d['exercise'], d['review']
        return (f"{d['followup']}\n配套练习：{exercise['id']} {exercise['title']}\n  {exercise['where']}"
                f"\n复习：{review['title']}\n  {review['where']}\n项目解析：{d['readme']}")

    out(data, a.json, render)


def cmd_plan(a, kb: KB):
    if a.list:
        rows = [{"chapter": ch.id, "title": ch.title, "count": len(ch.questions)}
                for ch in kb.chapters.values()]
        out(rows, a.json, lambda data: "\n".join(
            f"{row['chapter']}\t{row['title']}\t{row['count']} 题" for row in data))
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
                 "| 开始 | 结束 | 章节 | 分钟 | 程度 |", "|---|---|---|---|---|"]
        for p in d["plan"]:
            lv = {"weak": "弱项", "strong": "强项", "normal": "一般"}[p["level"]]
            lines.append(f"| {p['start']} | {p['end']} | {p['chapter']} {p['title']} | {p['minutes']} | "
                         f"{lv} |")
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
    if errors := plan_problems({"chapters": plan}, kb):
        die(f"{errors[0]}。请运行 plan 重新排期。")
    pending = [p for p in plan if p["chapter"] not in state.learned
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
                nth, days = n["day_of"]
                span = f"，本章共 {n['minutes']} 分钟，第 {nth}/{days} 天" if days > 1 else ""
                L += [f"- {n['chapter']} {n['title']}：今天约 {n['today_minutes']} 分钟{span}。{n['mode']}。",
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
    chapters = [resolve_chapter(kb, cid) for cid in a.chapters]
    with locked():
        state = load_state(kb, profile, today())
        known = set(state.items)
        when = "今天" if day == today() else day.isoformat()
        for cid in dict.fromkeys(chapters):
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
    chapter = resolve_chapter(kb, a.chapter) if a.chapter else None
    state = load_state(kb, read_profile(), day)
    skip = set(csv(a.exclude))
    rows = [it for it in due_rows(state, day) + (due_rows(state, day, coding=True) if a.coding else [])
            if it.qid not in skip and (not chapter or describe(kb, state, it.qid)["chapter"] == chapter)]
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
            data.update(answer=q.answer, followups=q.followups, body=q.body, review=q.review())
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
            if d["review"]:
                s += f"\n\n复习位置：{d['review']['where']}"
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
        if e["date"] < state.mocks[a.mock]["date"]:
            die("作答日期不能早于本场组卷日期。")
        planned = state.mocks[a.mock]["qids"]
        if a.qid not in planned:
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
    """删掉最后写入的一条作答（可限定题号）。自记题的题面事件保留，题号不会被后来的题复用。
    加 --project 时改为删掉最后一条项目追问记录（可限定项目名）。"""
    if a.project is not None:
        if a.qid:
            die("题号和 --project 不能一起用：撤销作答写题号，撤销项目追问记录写 --project [名字]。")
        with locked():
            events = read_events()
            idx = next((i for i in range(len(events) - 1, -1, -1) if events[i]["type"] == "project"
                        and (not a.project or events[i]["name"] == a.project)), None)
            if idx is None:
                die(f"没有可以撤销的项目追问记录{'：' + a.project if a.project else ''}。")
            e = events.pop(idx)
            write_events(events)
        print(f"已撤销 {e['date']} {e['name']} {e['chain']} 答到第 {e['depth']} 层的记录。")
        return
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
    """按组卷时间排列。同一场的同一题取最后一次作答。"""
    groups = {sid: {} for sid in state.mocks}
    for attempt in state.attempts:
        if attempt["source"] != "mock":
            continue
        sid, qid = attempt["session"], attempt["qid"]
        if sid not in groups or qid not in state.mocks[sid]["qids"]:
            die(f"作答 {qid} 与场次 {sid} 的组卷记录不一致。请运行 doctor 检查。")
        groups[sid][qid] = attempt
    return [(sid, [groups[sid][qid] for qid in exam["qids"] if qid in groups[sid]])
            for sid, exam in state.mocks.items()]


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
    profile = read_profile()
    if a.n < 1:
        die("-n 至少是 1。")
    day = parse_date(a.date)
    state = load_state(kb, profile, day)
    chapters = []
    if a.chapters is not None:
        if a.design or a.track:
            die("--chapters 仅用于指定章节的口试，不能同时指定 --track 或 --design。")
        chapters = list(dict.fromkeys(resolve_chapter(kb, cid) for cid in csv(a.chapters)))
        if not chapters:
            die("请用 --chapters 指定章节，例如 core/04,harness/01。")
        track = None
    else:
        track = a.track or (profile and profile["primary"])
        if track not in TRACKS:
            die(f"请用 --track 指定方向（{', '.join(TRACKS)}），或用 --chapters 指定章节。")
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
    def key(qid: str):
        # 没练过、上次分低的在前；同分时学习优先级高的章节在前，再按难度从高到低
        it = state.items.get(qid)
        q = kb.questions.get(qid)
        return (not (it and it.priority), it.last_score if it and it.tried else -1,
                -weight.get(qid, 1), -((q.level if q else None) or 1))

    def ok(q: Question) -> bool:
        it = state.items.get(q.id)
        return q.chapter in learned or bool(it and it.priority)

    def select(pool, limit):
        # 每轮每章至多取一道，避免按题号排序时同一章节占满整场。
        groups = {}
        for q in sorted(pool, key=lambda q: key(q.id)):
            if q.id not in picked:
                groups.setdefault(q.chapter, []).append(q.id)
        for i in range(max(map(len, groups.values()), default=0)):
            for group in groups.values():
                if limit <= 0 or len(picked) >= a.n:
                    return
                if i < len(group):
                    picked.append(group[i])
                    limit -= 1

    picked: list[str] = []
    if chapters:
        # 明确指定的范围优先于画像、已学标记和自记题。
        select((q for c in chapters for q in kb.chapters[c].questions), a.n)
    else:
        pool_core = [q for c in kb.core_order for q in kb.chapters[c].questions]
        pool_track = [q for c in kb.tracks[track]["chapter_ids"] for q in kb.chapters[c].questions]
        tagged = [q for q in pool_core if track in q.tags]
        special = sorted((it.qid for it in state.items.values() if (it.priority or it.qid in state.custom)
                          and not it.qid.startswith("code-")), key=key)
        picked += special[:max(1, a.n // 3)]
        for pool, limit in ((pool_track, math.ceil(a.n * 0.5)), (tagged, math.ceil(a.n * 0.3)), (pool_core, a.n)):
            select(filter(ok, pool), limit)
        from_learned = len(picked)
        for pool in (pool_track, tagged, pool_core):
            select(pool, a.n)
    if not picked:
        die("所选范围没有可练习的题目。")
    not_future(day)
    with locked():
        state = load_state(kb, profile, day)
        session = suggest_session(state, day)
        append_event({"type": "mock", "date": day.isoformat(), "session": session, "track": track,
                      "qids": picked})
    notes = []
    if not chapters and not pool_track:
        notes.append(f"{track} 方向还没有题目，这套题全部来自通用层。")
    if not chapters and from_learned < len(picked):
        notes.append(f"已学章节里可用的题只有 {from_learned} 道，另从还没学的章节补了 "
                     f"{len(picked) - from_learned} 道，复盘时将未学内容单列。")
    if len(picked) < a.n:
        notes.append(f"所选范围可用的题只有 {len(picked)} 道，少于要求的 {a.n} 道。")
    data = {"track": track, "chapters": chapters, "session": session,
            "questions": [describe(kb, state, q) for q in picked], "note": "".join(notes) or None}
    out(data, a.json, lambda d: "\n".join(
        [f"# 模拟面试：{d['track'] or '、'.join(chapters)}（{len(d['questions'])} 题，场次 {d['session']}）"]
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
    planned = state.mocks[sid]["qids"]
    done = {r["id"] for r in rows}
    unscored = [describe(kb, state, q) for q in planned if q not in done]
    review = []
    for row in sorted(rows, key=lambda r: r["score"]):
        if row["score"] < 2:
            question = kb.questions.get(row["id"])
            review.append({"id": row["id"], "score": row["score"], "note": row["note"],
                           "review": question.review() if question else None})
    return {"session": sid, "date": state.mocks[sid]["date"], "questions": rows, "unscored": unscored,
            "review_queue": review,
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
        data = {"sessions": [{"session": sid, "date": state.mocks[sid]["date"], "n": len(es),
                              "planned": len(state.mocks[sid]["qids"]),
                              "avg": round(sum(e["score"] for e in es) / len(es), 2) if es else None}
                             for sid, es in sessions]}
        out(data, a.json, lambda d: "\n".join(
            f"- {x['session']}（{x['date']}）已记分 {x['n']}/{x['planned']} 题"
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
        if r["review_queue"]:
            L += ["", "## 优先重答"]
            for item in r["review_queue"]:
                target = item["review"]
                label = item["note"] or "先口述答案，再核对遗漏的条件"
                L.append(f"- {item['id']}（{item['score']} 分）　{label}")
                if target:
                    L.append(f"  {target['title']} · {target['where']}")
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
    if a.n < 1:
        die("-n 至少是 1。")
    profile = read_profile()
    state = load_state(kb, profile, parse_date(a.date))
    picked = []
    if not profile:
        # 与网页首次自测共用原题，不在代码中复制题面或答案。
        for qid in ("core-agent-002", "core-tool-012", "core-prompt-006", "core-rag-007", "harness-loop-003"):
            if qid in kb.questions and len(picked) < a.n:
                picked.append(kb.questions[qid])
    used = {q.chapter for q in picked}
    for c in chapter_sequence(profile, kb) if profile else kb.core_order:
        if len(picked) >= a.n:
            break
        if c in used:
            continue
        if not kb.chapters[c].questions:
            continue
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
            "weak_chapters": weak[:WEAK_TOP], "projects": project_summary(kb, state.projects)}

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
        if d["projects"]:
            L += ["", "项目追问（全部记录）："] + [render_project_summary(x) for x in d["projects"]]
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
        "projects": project_summary(kb, [e for e in state.projects if mon.isoformat() <= e["date"]]),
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
    L += ["", "## 项目追问", ""]
    L += [render_project_summary(x) for x in d.get("projects", [])] or ["- 本周没有项目追问记录。"]
    nw = d["next_week"]
    L += ["", "## 下周", "", f"- {nw['start']} 至 {nw['end']} 新到期 {nw['due']} 题。"]
    if nw["overdue_now"]:
        L.append(f"- 另外，截至 {nw['start']} 之前到期、还没复习的有 {nw['overdue_now']} 题，下周先清掉。")
    return "\n".join(L) + "\n"


def out_path(kb: KB, s: str, what: str) -> Path:
    dest = Path(s).expanduser().resolve()
    if inside_kb(kb, dest):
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
        projects = {}
        for n in project_names():
            try:
                projects[n] = json.loads(project_path(n).read_text(encoding="utf-8"))
            except ValueError:
                die(f"项目 {n} 的事实表不是合法的 JSON，先运行 `doctor` 查看。")
        data = {"exported_at": dt.datetime.now().isoformat(timespec="seconds"), "version": 2,
                "profile": read_json(PROFILE), "plan": read_json(PLAN), "events": read_events(),
                "projects": projects}
        write_text(dest, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        res = {"out": str(dest), "events": len(data["events"]), "projects": len(projects)}
        out(res, a.json, lambda d: f"已备份到 {d['out']}（{d['events']} 条事件、{d['projects']} 个项目事实表，"
                                   "含画像和计划）")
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


# ---------- 项目模式：事实表与项目追问 ----------
#
# 事实表每个项目一个文件 $AIKB_HOME/projects/<名字>.json：
#   {"name", "created", "updated",
#    "fields": {字段: {"value", "source", "confirmed", "basis", "explain", "history": [{"source", "value", "date"}]}},
#    "resume": {"path", "sha256", "read_at", "section"} 或 null,
#    "repo": {"path", "head", "read_at"} 或 null}
# 只存用户确认过的事实和简历、仓库的元数据，不存简历原文，也不存仓库内容。
# history 是这个字段在各来源下写过的值（最多 HISTORY_MAX 条），project check 用它找来源冲突。
# 项目追问记录写进 events.jsonl（type = project），不进题目的复习排期。

PROJECTS = "projects"
FACT_SOURCES = ("repo", "resume", "interview")
NAME_RE = re.compile(r"^[A-Za-z0-9_\-㐀-䶿一-鿿]{1,64}$")
HISTORY_MAX = 20
RESUME_TYPES = (".md", ".markdown", ".txt", ".docx", ".pdf")
RESUME_MAX_BYTES = 2 * 1024 * 1024          # 简历文件最大 2 MB
DOCX_XML_MAX = 8 * 1024 * 1024               # docx 里 document.xml 解压后最大 8 MB
SECTION_TEXT_MAX = 8000                      # scan 输出里简历段落最多返回的字符数
REPO_FILE_CAP = 64 * 1024                    # 扫仓库时每个文件最多读 64 KB
REPO_TOTAL_CAP = 1024 * 1024                 # 一次扫描总共最多读 1 MB
REPO_WALK_MAX = 5000                         # 最多遍历的文件和目录数
REPO_TREE_DEPTH = 2
REPO_TREE_MAX = 200
GIT_TIMEOUT = 10
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "env", ".env", "build", "dist", "target", "out",
             "__pycache__", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next",
             ".gradle", ".idea", "site-packages", ".eggs", "vendor", "coverage", ".cache"}
SECRET_PATTERNS = (".env*", "*.pem", "*.key", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
                   "*credentials*", "*secret*", "*.p12", "*.pfx", "*.keystore", "*.jks",
                   "service-account*.json", ".npmrc", ".pypirc", ".netrc", ".git-credentials",
                   ".htpasswd", "*.kdbx")
TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "testing"}
EVAL_DIRS = {"eval", "evals", "evaluation", "evaluations", "benchmark", "benchmarks", "bench"}
TEST_FILE_RE = re.compile(r"^(test_.+\.py|.+_test\.(py|go|rs)|.+\.(test|spec)\.[jt]sx?)$")
CI_FILES = (".gitlab-ci.yml", "Jenkinsfile", ".travis.yml", "azure-pipelines.yml", "bitbucket-pipelines.yml",
            ".drone.yml")
CI_DIRS = (".github/workflows", ".circleci", ".buildkite")
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        die(f"项目名只能用字母、数字、汉字、- 和 _，最长 64 个字符，不能带路径分隔符：{name!r}")
    return name


def projects_dir() -> Path:
    d = home() / PROJECTS
    d.mkdir(exist_ok=True)
    return d


def project_path(name: str) -> Path:
    return projects_dir() / f"{check_name(name)}.json"


def empty_field() -> dict:
    return {"value": "", "source": "", "confirmed": False, "basis": "", "explain": "", "history": []}


def load_project(name: str) -> dict:
    f = project_path(name)
    if not f.exists():
        known = "、".join(project_names()) or "无"
        die(f"没有项目 {name}（已有：{known}）。先运行 `project add {name}`。")
    try:
        p = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        die(f"{f} 不是合法的 JSON（{e}）。运行 `doctor` 查看。")
    errs = project_problems(p, f.stem)
    if errs:
        die(f"{f}：{errs[0]}。运行 `doctor` 查看全部问题。")
    for k in FACT_FIELDS:
        p["fields"].setdefault(k, empty_field())
    return p


def save_project(p: dict) -> None:
    p["updated"] = today().isoformat()
    write_text(project_path(p["name"]), json.dumps(p, ensure_ascii=False, indent=2) + "\n")


def project_names() -> list[str]:
    d = home() / PROJECTS
    return sorted(f.stem for f in d.glob("*.json")) if d.is_dir() else []


def inside_kb(kb: KB, path: Path) -> bool:
    return any(path.is_relative_to(root) for root in knowledge_roots(kb.root))


def resume_meta(kb: KB, s: str, section: str | None) -> dict:
    f = Path(s).expanduser().resolve()
    if inside_kb(kb, f):
        die(f"简历是个人资料，不要放进知识库仓库：{f}")
    if not f.is_file():
        die(f"简历文件不存在：{f}")
    if f.suffix.lower() not in RESUME_TYPES:
        die(f"简历只支持 {'、'.join(RESUME_TYPES)}，收到 {f.suffix or '无扩展名'}。其他格式先导出成文本。")
    if f.stat().st_size > RESUME_MAX_BYTES:
        die(f"简历文件超过 {RESUME_MAX_BYTES // 1024 // 1024} MB：{f}")
    return {"path": str(f), "sha256": file_sha256(f), "read_at": today().isoformat(), "section": section or ""}


def file_sha256(f: Path) -> str:
    import hashlib
    return hashlib.sha256(f.read_bytes()).hexdigest()


def repo_meta(s: str) -> dict:
    d = Path(s).expanduser().resolve()
    if not d.is_dir():
        die(f"代码仓库目录不存在：{d}")
    return {"path": str(d), "head": git_info(d, summary=False).get("head"), "read_at": today().isoformat()}


def cmd_project_add(a, kb: KB):
    check_name(a.name)
    p = {"name": a.name, "created": today().isoformat(), "updated": today().isoformat(),
         "fields": {k: empty_field() for k in FACT_FIELDS}, "resume": None, "repo": None}
    if a.section and not a.resume:
        die("--section 要和 --resume 一起用。")
    if a.resume:
        p["resume"] = resume_meta(kb, a.resume, a.section)
    if a.repo:
        p["repo"] = repo_meta(a.repo)
    with locked():
        clash = [n for n in project_names() if n.lower() == a.name.lower()]
        if clash:
            same = clash[0] == a.name
            die(f"项目 {clash[0]} 已存在。" + ("" if same else "项目名不区分大小写（有的系统上文件名不区分）。")
                + "改字段用 `project set`，看内容用 `project show`。")
        save_project(p)
    out({"name": a.name, "path": str(project_path(a.name)), "resume": p["resume"], "repo": p["repo"]}, a.json,
        lambda d: f"已建项目 {d['name']}（{d['path']}）。下一步运行 `project scan {d['name']}` 找线索，"
                  "再逐项和用户确认后 `project set`。")


def field_view(p: dict, k: str) -> dict:
    f = p["fields"][k]
    return {"value": f["value"], "source": f["source"], "confirmed": f["confirmed"], "basis": f["basis"],
            "explain": f.get("explain", "")}


def cmd_project_list(a, kb: KB):
    rows = []
    for n in project_names():
        p = load_project(n)
        fs = p["fields"].values()
        rows.append({"name": n, "updated": p.get("updated"), "filled": sum(1 for f in fs if f["value"].strip()),
                     "confirmed": sum(1 for f in fs if f["value"].strip() and f["confirmed"]),
                     "total": len(FACT_FIELDS), "resume": bool(p.get("resume")), "repo": bool(p.get("repo"))})
    out({"projects": rows}, a.json, lambda d: "\n".join(
        f"- {r['name']}：已填 {r['filled']}/{r['total']}，已确认 {r['confirmed']}，更新于 {r['updated']}"
        for r in d["projects"]) or "还没有项目。用 `project add <名字>` 新建。")


def cmd_project_show(a, kb: KB):
    p = load_project(a.name)
    data = {"name": p["name"], "created": p.get("created"), "updated": p.get("updated"),
            "fields": {k: field_view(p, k) for k in FACT_FIELDS}, "resume": p.get("resume"), "repo": p.get("repo")}

    def render(d):
        L = [f"# 项目 {d['name']} 的事实表", "", "| 字段 | 内容 | 来源 | 已确认 | 口径或依据 |", "|---|---|---|---|---|"]
        for k, f in d["fields"].items():
            L.append(f"| {k} | {f['value'] or '-'} | {f['source'] or '-'} | {'是' if f['confirmed'] else '否'} | "
                     f"{f['basis'] or '-'} |")
        if d["resume"]:
            r = d["resume"]
            L.append(f"\n简历：{r['path']}（段落 {r['section'] or '未指定'}，读取于 {r['read_at']}）")
        if d["repo"]:
            r = d["repo"]
            L.append(f"仓库：{r['path']}（HEAD {r['head'] or '不是 git 仓库'}，读取于 {r['read_at']}）")
        return "\n".join(L)

    out(data, a.json, render)


def cmd_project_set(a, kb: KB):
    meta_mode = a.resume is not None or a.repo is not None or a.section is not None
    field_mode = any(x is not None for x in (a.field, a.value, a.source, a.basis, a.explain)) or a.confirmed
    if meta_mode and field_mode:
        die("一次只做一件事：改字段用 --field/--value/--source/--basis/--confirmed，"
            "换简历或仓库用 --resume [--section] 或 --repo。")
    if not meta_mode and not field_mode:
        die("project set 要给 --field 和要改的内容，或者 --resume / --repo。")
    with locked():
        p = load_project(a.name)
        if meta_mode:
            msg = []
            if a.resume is not None:
                old_section = (p.get("resume") or {}).get("section", "")
                p["resume"] = resume_meta(kb, a.resume, a.section if a.section is not None else old_section)
                msg.append(f"简历已记为 {p['resume']['path']}（只存路径、sha256 和段落名）")
            elif a.section is not None:
                if not p.get("resume"):
                    die("还没有简历：用 --resume <文件> --section <段名>。")
                p["resume"]["section"] = a.section
                msg.append(f"简历段落改为 {a.section}")
            if a.repo is not None:
                p["repo"] = repo_meta(a.repo)
                msg.append(f"仓库已记为 {p['repo']['path']}（只存路径和 HEAD）")
            save_project(p)
            res = {"name": a.name, "resume": p.get("resume"), "repo": p.get("repo")}
            out(res, a.json, lambda d: "；".join(msg) + "。")
            return
        if a.field not in FACT_FIELDS:
            die(f"--field 应为事实表字段之一：{'、'.join(FACT_FIELDS)}；收到 {a.field!r}")
        f = p["fields"][a.field]
        notes = []
        if a.value is not None:
            if a.source not in FACT_SOURCES:
                die(f"改值时要写 --source，取 {'/'.join(FACT_SOURCES)} 之一（从仓库核对的写 repo，"
                    "从简历抄的写 resume，用户口述的写 interview）。")
            changed = a.value.strip() != f["value"].strip()
            if a.value.strip():
                f["history"] = (f["history"] + [{"source": a.source, "value": a.value.strip(),
                                                 "date": today().isoformat()}])[-HISTORY_MAX:]
            if f["confirmed"] and changed and not a.confirmed and a.source != f["source"]:
                # 已确认的事实不被另一个来源的说法顶掉：只记进各来源的说法，用来找冲突
                save_project(p)
                res = {"name": a.name, "field": a.field, **field_view(p, a.field), "notes": [
                    f"{a.field} 已有确认过的值（来源 {f['source']}），这次只记下 {a.source} 的说法用来比对；"
                    "要换掉确认值，加 --confirmed"]}
                out(res, a.json, lambda d: f"{d['field']} 记下了 {a.source} 的说法，确认值不变。"
                                           + "".join(f"\n> {n}" for n in d["notes"]))
                return
            f["value"], f["source"], f["confirmed"] = a.value.strip(), a.source, bool(a.confirmed)
            if changed and a.basis is None and f["basis"]:
                f["basis"] = ""
                notes.append("值变了，旧的口径已清空，请重新写 --basis")
            if changed and a.explain is None and f.get("explain"):
                f["explain"] = ""
                notes.append("值变了，之前对冲突写的解释已清空；还有冲突的话要重新解释")
        elif a.source is not None:
            die("--source 只在改值时用，要和 --value 一起给。")
        if a.basis is not None:
            f["basis"] = a.basis.strip()
        if a.explain is not None:
            f["explain"] = a.explain.strip()
        if a.confirmed and a.value is None:
            if not f["value"]:
                die(f"{a.field} 还是空的，不能标为已确认。")
            f["confirmed"] = True
        if a.field in NUMERIC_FIELDS and f["value"] and not f["basis"]:
            notes.append(f"{a.field} 是数字字段，还缺口径（分子、分母、时间范围、来源）")
        save_project(p)
    res = {"name": a.name, "field": a.field, **field_view(p, a.field), "notes": notes}
    out(res, a.json, lambda d: f"{d['field']} 已更新（来源 {d['source'] or '-'}，"
                               f"{'已确认' if d['confirmed'] else '未确认'}）。" + "".join(f"\n> {n}" for n in d["notes"]))


def cmd_project_rm(a, kb: KB):
    f = project_path(a.name)
    if not f.exists():
        die(f"没有项目 {a.name}。")
    if not a.yes:
        die(f"删除项目 {a.name} 的事实表不能撤销。确认要删就加 --yes；events.jsonl 里的追问记录会保留。")
    with locked():
        f.unlink()
    out({"removed": a.name}, a.json, lambda d: f"已删除项目 {d['removed']} 的事实表；追问记录仍在事件日志里。")


# ---- scan：简历 ----

SECRET_TEXT_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[abpr]-[A-Za-z0-9\-]{10,}"
    r"|(?i:(?:api[_-]?key|secret|token|password|passwd)\s*[:=]\s*)\S+)")


def redact(line: str) -> str:
    """回给 agent 的文本里，把看起来像密钥的片段换成 [已隐去]。只是兜底，不保证认出所有密钥。"""
    return SECRET_TEXT_RE.sub("[已隐去]", line)


def docx_lines(f: Path) -> list[str]:
    """从 .docx 取段落文本。标题样式的段落转成 Markdown 标题行，方便按段落名找项目。"""
    try:
        with zipfile.ZipFile(f) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > DOCX_XML_MAX:
                raise ValueError("document.xml 太大")
            raw = z.read(info)
            if b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw.upper():
                raise ValueError("document.xml 里有 DOCTYPE 或实体声明，正常的 Word 文件不会有")
            root = ElementTree.fromstring(raw)
    except (zipfile.BadZipFile, KeyError, ValueError, ElementTree.ParseError) as e:
        raise ValueError(f"读不了这个 .docx（{e}）") from None
    lines = []
    for para in root.iter(W_NS + "p"):
        text = "".join(t.text or "" for t in para.iter(W_NS + "t")).strip()
        if not text:
            continue
        style = para.find(f"{W_NS}pPr/{W_NS}pStyle")
        sv = style.get(W_NS + "val", "") if style is not None else ""
        m = re.search(r"(?:heading|标题)\s*(\d)", sv, re.I)
        if m or sv.lower() == "title":
            lines.append("#" * (int(m.group(1)) if m else 1) + " " + text)
        else:
            lines.append(text)
    return lines


def resume_sections(lines: list[str]) -> list[dict]:
    """标题行：Markdown 标题，或整行加粗的短行（按三级标题算）。"""
    res = []
    for i, ln in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", ln)
        b = re.match(r"^\*\*(.{1,60}?)\*\*[:：]?\s*$", ln.strip())
        if m:
            res.append({"title": m.group(2).strip(), "level": len(m.group(1)), "line": i + 1})
        elif b:
            res.append({"title": b.group(1).strip(), "level": 3, "line": i + 1})
    return res


def section_text(lines: list[str], secs: list[dict], want: str) -> tuple[dict | None, str]:
    key = want.casefold().strip()
    hit = next((s for s in secs if s["title"].casefold() == key), None) or \
        next((s for s in secs if key in s["title"].casefold()), None)
    if hit is None:
        return None, ""
    end = next((s["line"] - 1 for s in secs if s["line"] > hit["line"] and s["level"] <= hit["level"]), len(lines))
    return hit, "\n".join(lines[hit["line"]:end]).strip()[:SECTION_TEXT_MAX]


def scan_resume(meta: dict) -> dict:
    f = Path(meta["path"])
    res = {"path": str(f), "type": f.suffix.lower(), "section": meta.get("section") or None,
           "stored_sha256": meta.get("sha256"), "sha256": None, "changed": None, "sections": [],
           "section_found": None, "section_text": None, "note": None}
    if not f.is_file():
        res["note"] = "简历文件已不在原位置。用 `project set <名字> --resume <新路径>` 重新指定。"
        return res
    res["sha256"] = file_sha256(f)
    res["changed"] = res["sha256"] != meta.get("sha256")
    if res["type"] == ".pdf":
        res["note"] = ("脚本不解析 PDF。请直接读这个 PDF 文件取项目段落，或请用户导出成 .txt / .md / .docx 后用 "
                       "`project set <名字> --resume <文件>` 换掉。")
        return res
    try:
        lines = docx_lines(f) if res["type"] == ".docx" else \
            f.read_bytes()[:RESUME_MAX_BYTES].decode("utf-8", errors="replace").splitlines()
    except ValueError as e:
        res["note"] = str(e)
        return res
    secs = resume_sections(lines)
    res["sections"] = [{"title": s["title"], "level": s["level"]} for s in secs]
    if res["section"]:
        hit, text = section_text(lines, secs, res["section"])
        res["section_found"] = hit is not None
        res["section_text"] = text if hit else None
        if hit is None:
            res["note"] = f"简历里没找到段落 {res['section']}，候选见 sections；用 `project set --section` 改。"
    else:
        res["note"] = ("还没指定项目段落：从 sections 里和用户确认是哪一段，再用 "
                       "`project set <名字> --resume <文件> --section <段名>`。")
        if not secs:
            res["section_text"] = "\n".join(lines)[:SECTION_TEXT_MAX]
            res["note"] = "简历里没有可识别的标题，section_text 是全文开头，请和用户确认项目在哪一段。"
    if res["changed"]:
        res["note"] = ((res["note"] or "") + " 简历在上次读取后改过：和用户核对受影响的字段，确认后用 "
                       "`project set <名字> --resume <文件>` 记下新版本。").strip()
    return res


# ---- scan：代码仓库（只读） ----

def is_secret(name: str) -> bool:
    low = name.lower()
    return any(fnmatch(low, pat) for pat in SECRET_PATTERNS)


def git(d: Path, *args: str) -> str | None:
    """只读地跑一条 git 命令。关掉 hooks、fsmonitor、签名校验和分页，避免执行仓库里的配置或代码。"""
    cmd = ["git", "--no-pager", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
           "-c", "log.showSignature=false", "-c", "core.untrackedCache=false", "-C", str(d), *args]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_PAGER": "cat"}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=GIT_TIMEOUT, env=env, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info(d: Path, summary: bool = True) -> dict:
    if git(d, "rev-parse", "--is-inside-work-tree") != "true":
        return {"is_repo": False, "head": None, "note": "这个目录不是 git 仓库（或没装 git），没有提交记录可看。"}
    head = git(d, "rev-parse", "HEAD")
    top = git(d, "rev-parse", "--show-toplevel")
    info = {"is_repo": True, "head": head, "toplevel": top, "note": None}
    if top and Path(top).resolve() != d.resolve():
        info["note"] = (f"这个目录本身不是仓库根，git 信息来自上层仓库 {top}；"
                        "提交统计是整个上层仓库的，不一定都和这个项目有关。")
    if not summary:
        return info
    if head is None:
        info.update(commits=0, mine=None, others=None, email=None, note="仓库还没有提交。")
        return info
    email = (git(d, "config", "user.email") or "").strip()
    authors = (git(d, "log", "--format=%ae", "HEAD") or "").splitlines()
    info.update(commits=len(authors), email=email or None)
    if email:
        mine = sum(1 for x in authors if x.strip().lower() == email.lower())
        info.update(mine=mine, others=len(authors) - mine)
    else:
        info.update(mine=None, others=None, note="没配置 user.email，分不出哪些提交是自己的。")
    return info


class ReadBudget:
    def __init__(self):
        self.used = 0
        self.truncated = False

    def read(self, f: Path) -> str:
        left = REPO_TOTAL_CAP - self.used
        if left <= 0:
            self.truncated = True
            return ""
        with open(f, "rb") as fh:
            data = fh.read(min(REPO_FILE_CAP, left))
        self.used += len(data)
        if len(data) == REPO_FILE_CAP:
            self.truncated = True
        return data.decode("utf-8", errors="replace")


def dep_names(name: str, text: str) -> list[str]:
    """依赖文件里只取包名，不取版本和其他内容。"""
    names: list[str] = []
    if name == "package.json":
        try:
            j = json.loads(text)
        except ValueError:
            return []
        for k in ("dependencies", "devDependencies", "peerDependencies"):
            if isinstance(j.get(k), dict):
                names += list(j[k])
    elif name == "pyproject.toml":
        sect, in_list = "", False
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith("["):
                sect, in_list = s.strip("[]").strip(), False
                continue
            if sect == "project" and re.match(r"^(dependencies|optional-dependencies)\s*=", s):
                in_list = "[" in s and "]" not in s.split("=", 1)[1]
                names += re.findall(r"[\"']([A-Za-z0-9_.\-]+)", s.split("=", 1)[1])
                continue
            if in_list:
                if s.startswith("]"):
                    in_list = False
                else:
                    names += re.findall(r"^[\"']([A-Za-z0-9_.\-]+)", s)
            elif re.search(r"dependencies", sect) and "=" in s and not s.startswith("#"):
                k = s.split("=", 1)[0].strip().strip("\"'")
                if k and k.lower() != "python":
                    names.append(k)
    else:                                            # requirements*.txt
        for ln in text.splitlines():
            m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9_.\-]*)", ln)
            if m and not ln.strip().startswith(("#", "-")):
                names.append(m.group(1))
    return list(dict.fromkeys(names))


def scan_repo(meta: dict) -> dict:
    d = Path(meta["path"])
    res = {"path": str(d), "tree": [], "readme": None, "deps": {}, "tests": [], "evals": [], "ci": [],
           "skipped_secrets": [], "git": None, "truncated": False, "bytes_read": 0, "note": None}
    if not d.is_dir():
        res["note"] = "仓库目录已不在原位置。用 `project set <名字> --repo <新路径>` 重新指定。"
        return res
    budget, seen = ReadBudget(), 0
    for cur, dirs, files in os.walk(d, followlinks=False):
        rel_dir = Path(cur).relative_to(d)
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.endswith(".egg-info")
                         and not (Path(cur) / x).is_symlink())
        for x in dirs:
            rp = (rel_dir / x).as_posix()
            if depth < REPO_TREE_DEPTH and len(res["tree"]) < REPO_TREE_MAX:
                res["tree"].append(rp + "/")
            if x.lower() in TEST_DIRS:
                res["tests"].append(rp + "/")
            if x.lower() in EVAL_DIRS:
                res["evals"].append(rp + "/")
        for x in sorted(files):
            seen += 1
            rp = (rel_dir / x).as_posix()
            if is_secret(x):
                res["skipped_secrets"].append(rp)
                continue
            if depth < REPO_TREE_DEPTH and len(res["tree"]) < REPO_TREE_MAX:
                res["tree"].append(rp)
            if TEST_FILE_RE.match(x):
                res["tests"].append(rp)
            elif "eval" in x.lower() and x.lower().endswith((".py", ".ts", ".js", ".json", ".jsonl", ".yaml", ".yml")):
                res["evals"].append(rp)
            if rel_dir.as_posix() in CI_DIRS or rp in CI_FILES:
                res["ci"].append(rp)
        seen += len(dirs)
        if seen >= REPO_WALK_MAX:
            res["truncated"] = True
            dirs[:] = []
            break
    top = sorted(p.name for p in d.iterdir() if p.is_file() and not p.is_symlink())
    readme = next((x for x in top if x.lower().startswith("readme")), None)
    if readme:
        lines = [redact(ln) for ln in budget.read(d / readme).splitlines() if ln.strip()][:10]
        res["readme"] = {"file": readme, "first_lines": lines}
    for x in top:
        if x in ("pyproject.toml", "package.json") or re.match(r"^requirements.*\.txt$", x):
            res["deps"][x] = dep_names(x if not x.startswith("requirements") else "requirements", budget.read(d / x))
    for k in ("tests", "evals", "ci"):
        res[k] = res[k][:50]
    res["git"] = git_info(d)
    res["git"]["stored_head"] = meta.get("head")
    res["git"]["changed"] = res["git"]["head"] != meta.get("head")
    res["truncated"] = res["truncated"] or budget.truncated
    res["bytes_read"] = budget.used
    return res


def scan_clues(repo: dict | None, resume: dict | None) -> list[dict]:
    """把扫描结果对到事实表字段上，给 agent 一个和用户逐项确认的清单。只是线索，不是事实。"""
    clues = []
    if repo and repo.get("git"):
        g = repo["git"]
        if g.get("mine") is not None:
            clues.append({"field": "我的部分", "from": "repo",
                          "text": f"共 {g['commits']} 次提交，{g['email']} 的 {g['mine']} 次，其他人 {g['others']} 次"})
    if repo and (repo.get("readme") or repo.get("tree")):
        clues.append({"field": "架构", "from": "repo", "text": "看 README 开头和目录结构，请用户用一句话说结构和关键设计"})
    if repo and repo.get("deps"):
        names = sorted({n for v in repo["deps"].values() for n in v})[:30]
        clues.append({"field": "工具与数据", "from": "repo", "text": "依赖：" + "、".join(names)})
    if repo and repo.get("evals"):
        clues.append({"field": "离线评测", "from": "repo", "text": "评测相关：" + "、".join(repo["evals"][:10])})
    if repo and repo.get("tests"):
        clues.append({"field": "出过的问题", "from": "repo", "text": f"有 {len(repo['tests'])} 处测试，可以问哪次问题补了回归测试"})
    if resume and resume.get("section_text"):
        clues.append({"field": "*", "from": "resume", "text": "section_text 里的每一行都对一个字段，抄进来时来源写 resume、先不确认"})
    return clues


def cmd_project_scan(a, kb: KB):
    p = load_project(a.name)
    if not p.get("resume") and not p.get("repo"):
        die(f"项目 {a.name} 还没有简历或仓库。用 `project set {a.name} --resume <文件>` 或 `--repo <目录>` 指定；"
            "都没有就直接访谈填表。")
    resume = scan_resume(p["resume"]) if p.get("resume") else None
    repo = scan_repo(p["repo"]) if p.get("repo") else None
    data = {"name": a.name, "resume": resume, "repo": repo, "clues": scan_clues(repo, resume),
            "note": "这些只是线索：逐项和用户确认后再 `project set`，访谈不能省。scan 不写事实表。"}

    def render(d):
        L = [f"# 项目 {d['name']} 的扫描线索", ""]
        if d["resume"]:
            r = d["resume"]
            L += [f"## 简历 {r['path']}", f"- 段落候选：{'、'.join(s['title'] for s in r['sections']) or '无'}"]
            if r["section_text"]:
                L += ["- 项目段落：", "", r["section_text"], ""]
            if r["note"]:
                L.append(f"> {r['note']}")
            L.append("")
        if d["repo"]:
            r = d["repo"]
            L += [f"## 仓库 {r['path']}", f"- 目录结构（前 {REPO_TREE_DEPTH} 层，最多 {REPO_TREE_MAX} 项）：{'、'.join(r['tree'][:30]) or '空'}",
                  f"- README：{(r['readme'] or {}).get('file') or '没有'}",
                  f"- 依赖：{'；'.join(f'{k}: {len(v)} 个' for k, v in r['deps'].items()) or '没找到依赖文件'}",
                  f"- 测试：{len(r['tests'])} 处；评测：{len(r['evals'])} 处；CI：{'、'.join(r['ci']) or '没有'}",
                  f"- 跳过的敏感文件：{'、'.join(r['skipped_secrets']) or '无'}"]
            g = r["git"] or {}
            if g.get("is_repo"):
                L.append(f"- git：HEAD {g.get('head')}，共 {g.get('commits')} 次提交，"
                         f"自己 {g.get('mine') if g.get('mine') is not None else '-'}、"
                         f"其他人 {g.get('others') if g.get('others') is not None else '-'}")
            if g.get("note") or r["note"]:
                L.append(f"> {g.get('note') or r['note']}")
            L.append("")
        L += ["## 线索"] + [f"- {c['field']}（{c['from']}）：{c['text']}" for c in d["clues"]] + ["", f"> {d['note']}"]
        return "\n".join(L)

    out(data, a.json, render)


# ---- check ----

def field_conflict(f: dict) -> dict | None:
    """各来源最近一次写的值不一样就是冲突。"""
    latest: dict[str, str] = {}
    for h in f.get("history", []):
        latest[h["source"]] = h["value"]
    if len({re.sub(r"\s+", "", v) for v in latest.values()}) > 1:
        return latest
    return None


def project_issues(kb: KB, p: dict, live: bool = True) -> list[dict]:
    """事实表的问题清单。live 为真时重新算简历的 sha256 和仓库的 HEAD，和上次读取时比。"""
    res = []
    for k in FACT_FIELDS:
        f = p["fields"][k]
        if not f["value"].strip():
            res.append({"kind": "empty", "field": k, "message": f"{k} 还空着"})
            continue
        if not f["confirmed"]:
            res.append({"kind": "unconfirmed", "field": k, "message": f"{k} 还没确认（来源 {f['source']}）"})
        if k in NUMERIC_FIELDS and not f["basis"].strip():
            res.append({"kind": "no_basis", "field": k, "message": f"{k} 是数字字段，缺口径（分子、分母、时间范围、来源）"})
        c = field_conflict(f)
        if c:
            ex = f.get("explain", "")
            res.append({"kind": "conflict", "field": k, "values": c, "explained": bool(ex),
                        "message": f"{k} 各来源说法不一样：" + "；".join(f"{s}：{v}" for s, v in c.items())
                                   + (f"（已写解释：{ex}）" if ex else "")})
    if live and p.get("resume"):
        r = p["resume"]
        f = Path(r["path"])
        if not f.is_file():
            res.append({"kind": "resume_missing", "field": None, "message": f"简历文件不见了：{r['path']}"})
        elif file_sha256(f) != r["sha256"]:
            res.append({"kind": "resume_changed", "field": None,
                        "message": f"简历在 {r['read_at']} 读取后改过，受影响的字段要重新核对"})
    if live and p.get("repo"):
        r = p["repo"]
        d = Path(r["path"])
        if not d.is_dir():
            res.append({"kind": "repo_missing", "field": None, "message": f"仓库目录不见了：{r['path']}"})
        else:
            head = git_info(d, summary=False).get("head")
            if head != r.get("head"):
                res.append({"kind": "repo_changed", "field": None,
                            "message": f"仓库 HEAD 在 {r['read_at']} 读取后变了（{(r.get('head') or '无')[:12]} → "
                                       f"{(head or '无')[:12]}），受影响的字段要重新核对"})
    return res


def cmd_project_check(a, kb: KB):
    p = load_project(a.name)
    issues = project_issues(kb, p)
    counts = dict(Counter(x["kind"] for x in issues))
    data = {"name": a.name, "problems": issues, "counts": counts,
            "unresolved_conflicts": sum(1 for x in issues if x["kind"] == "conflict" and not x["explained"]),
            "ok": not issues}
    out(data, a.json, lambda d: f"项目 {d['name']} 的事实表没有问题。" if d["ok"] else
        f"项目 {d['name']} 的事实表有 {len(d['problems'])} 个问题：\n" + "\n".join(f"- {x['message']}" for x in d["problems"]))


# ---- drill / record ----

def chain_levels(kb: KB, e: dict) -> int | None:
    c = kb.chain(e["chain"])
    return len(c.levels) if c else e.get("levels")


def cmd_project_drill(a, kb: KB):
    p = load_project(a.name)
    if not kb.chains:
        die("知识库里还没有项目追问链（kb/method/project-chains.md 不存在或没有合法的链）。")
    if a.group and a.group not in CHAIN_GROUPS:
        die(f"--group 应为 {'/'.join(CHAIN_GROUPS)} 之一。")
    pool = [c for c in kb.chains if not a.group or c.group == a.group]
    ok_field = {k for k in FACT_FIELDS if p["fields"][k]["value"].strip() and p["fields"][k]["confirmed"]}
    ready = [c for c in pool if all(n in ok_field for n in c.needs)]
    if not ready:
        miss = Counter(n for c in pool for n in c.needs if n not in ok_field)
        data = {"name": a.name, "chain": None, "missing": [{"field": k, "chains": n} for k, n in miss.most_common()]}
        out(data, a.json, lambda d: "还没有能用的追问链：每条链要求的事实表字段都得有内容并且确认过。先补这些字段（括号里是"
                                    "用到这个字段的链数）：" + "、".join(f"{m['field']}（{m['chains']}）" for m in d["missing"]))
        return
    day = parse_date(a.date)
    events = [e for e in replay(kb, [x for x in read_events() if x["date"] <= day.isoformat()], None).projects
              if e["name"] == a.name]
    events.sort(key=lambda e: (e["date"], e["index"]))
    last_seen = {}
    for e in events:
        last_seen[e["chain"]] = (e["date"], e["index"])
    order = {c.id: i for i, c in enumerate(kb.chains)}

    def recency(c):
        return (c.id in last_seen, last_seen.get(c.id, ("", -1)), order[c.id])

    pick, reason = None, ""
    last = events[-1] if events else None
    if last and (chain_levels(kb, last) or 0) > last["depth"]:
        prev = kb.chain(last["chain"])
        same = [c for c in ready if prev and c.group == prev.group and c.id != prev.id]
        if same:
            pick = min(same, key=recency)
            reason = f"上次 {last['chain']} 停在第 {last['depth'] + 1} 层，换同组的另一条链再练这一块"
        elif prev and prev in ready:
            pick, reason = prev, f"上次 {last['chain']} 停在第 {last['depth'] + 1} 层，同组没有别的链，再练一遍"
    if pick is None:
        bad = {x["field"] for x in project_issues(kb, p, live=False) if x["field"]}
        score = {g: len(bad & {n for c in kb.chains if c.group == g for n in c.needs}) for g in CHAIN_GROUPS}
        top = max((score[c.group] for c in ready), default=0)
        if top > 0:
            cands = [c for c in ready if score[c.group] == top]
            pick = min(cands, key=recency)
            reason = f"{pick.group} 组相关的事实表字段问题最多（{top} 个），先练这一组"
        else:
            pick = min(ready, key=recency)
            reason = "按最久没练的顺序轮换" if pick.id in last_seen else "这条链还没练过"
    facts = {k: field_view(p, k) for k in pick.needs}
    data = {"name": a.name, "chain": pick.to_dict(), "reason": reason, "facts": facts,
            "record": f"project record {a.name} --chain {pick.id} --depth <答到第几层> --scores 口径=?,取舍=?,贡献=?,复盘=?"}

    def render(d):
        c = d["chain"]
        L = [f"# {c['id']} {c['title']}（{c['group']}，{len(c['levels'])} 层，主要看 {'、'.join(c['dims'])}）",
             f"选这条的原因：{d['reason']}", "", "一次只问一层，不要提前说过关标准。", ""]
        for lv in c["levels"]:
            L += [f"{lv['no']}. {lv['question']}", f"   - 看什么：{lv['look']}", f"   - 过关：{lv['pass']}",
                  f"   - 卡点：{lv['stuck']}", f"   - 对应：{lv['refs']}"]
        L += ["", "相关事实（用户确认过的）："]
        L += [f"- {k}：{f['value']}" + (f"（口径：{f['basis']}）" if f["basis"] else "") for k, f in d["facts"].items()]
        L += ["", f"问完记录：`{d['record']}`"]
        return "\n".join(L)

    out(data, a.json, render)


def parse_scores(s: str) -> dict:
    res = {}
    for part in csv(s):
        k, sep, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if not sep or k not in DIMS:
            die(f"--scores 写成 口径=1,取舍=2,贡献=0,复盘=1，维度取 {'、'.join(DIMS)}；收到 {part!r}")
        if v not in ("0", "1", "2"):
            die(f"{k} 的分只能是 0、1、2，收到 {v!r}")
        if k in res:
            die(f"--scores 里 {k} 写了两次")
        res[k] = int(v)
    if not res:
        die("--scores 至少要给一个维度的分。")
    return res


def cmd_project_record(a, kb: KB):
    day = not_future(parse_date(a.date))
    load_project(a.name)
    c = kb.chain(a.chain)
    if c is None:
        die(f"没有追问链 {a.chain}。链号以 `project drill` 给出的为准。")
    n = len(c.levels)
    if not 0 <= a.depth <= n:
        die(f"--depth 是答到第几层（0 到 {n}），{a.chain} 共 {n} 层；收到 {a.depth}。")
    e = {"type": "project", "date": day.isoformat(), "name": a.name, "chain": a.chain, "depth": a.depth,
         "levels": n, "scores": parse_scores(a.scores)}
    if a.note:
        e["note"] = a.note
    append_event(e)
    stop = "答完整条链" if a.depth == n else f"停在第 {a.depth + 1} 层"
    sc = "，".join(f"{k} {v}" for k, v in e["scores"].items())
    out(e, a.json, lambda d: f"已记录 {a.name} {a.chain}：{stop}（共 {n} 层），{sc}。项目追问不进题目的复习排期。")


def project_event_problems(e: dict) -> list[str]:
    errs = []
    if not isinstance(e.get("name"), str) or not NAME_RE.fullmatch(e["name"]):
        errs.append(f"project 事件的 name 不合法：{e.get('name')!r}")
    if not isinstance(e.get("chain"), str) or not CHAIN_ID_RE.fullmatch(e["chain"]):
        errs.append(f"project 事件的 chain 应为 chain-<组>-NN，收到 {e.get('chain')!r}")
    dep, lv = e.get("depth"), e.get("levels")
    if isinstance(dep, bool) or not isinstance(dep, int) or dep < 0:
        errs.append(f"project 事件的 depth 应为不小于 0 的整数，收到 {dep!r}")
    if lv is not None and (isinstance(lv, bool) or not isinstance(lv, int) or lv < 1):
        errs.append(f"project 事件的 levels 应为正整数，收到 {lv!r}")
    elif isinstance(lv, int) and isinstance(dep, int) and not isinstance(dep, bool) and dep > lv:
        errs.append(f"project 事件的 depth {dep} 大于层数 {lv}")
    sc = e.get("scores")
    if not isinstance(sc, dict) or not sc:
        errs.append("project 事件的 scores 应为非空对象，如 {\"口径\": 1}")
    else:
        for k, v in sc.items():
            if k not in DIMS or isinstance(v, bool) or v not in (0, 1, 2):
                errs.append(f"project 事件的 scores 里 {k}={v!r} 不合法（维度取 {'、'.join(DIMS)}，分取 0/1/2）")
    if "note" in e and not isinstance(e["note"], str):
        errs.append("project 事件的 note 应为字符串")
    return errs


def project_problems(p, stem: str) -> list[str]:
    if not isinstance(p, dict):
        return ["应为 JSON 对象"]
    errs = []
    if p.get("name") != stem:
        errs.append(f"name {p.get('name')!r} 和文件名 {stem} 不一致")
    fields = p.get("fields")
    if not isinstance(fields, dict):
        return errs + ["缺少 fields 对象"]
    for k, f in fields.items():
        if k not in FACT_FIELDS:
            errs.append(f"fields 里有不认识的字段 {k}")
            continue
        if not isinstance(f, dict) or not isinstance(f.get("value"), str) or not isinstance(f.get("basis", ""), str) \
                or not isinstance(f.get("confirmed"), bool) or f.get("source") not in ("",) + FACT_SOURCES:
            errs.append(f"字段 {k} 应为 {{value: 字符串, source: repo/resume/interview, confirmed: 布尔, basis: 字符串}}")
            continue
        f.setdefault("basis", "")
        f.setdefault("explain", "")
        hist = f.setdefault("history", [])
        if not isinstance(hist, list) or not all(isinstance(h, dict) and h.get("source") in FACT_SOURCES
                                                 and isinstance(h.get("value"), str) for h in hist):
            errs.append(f"字段 {k} 的 history 不合法")
    for key, need in (("resume", ("path", "sha256", "read_at")), ("repo", ("path", "read_at"))):
        v = p.get(key)
        if v is not None and not (isinstance(v, dict) and all(isinstance(v.get(x), str) for x in need)):
            errs.append(f"{key} 应为 null 或带 {', '.join(need)} 的对象")
    return errs


def project_file_problems() -> list[str]:
    errs = []
    for n in project_names():
        f = home() / PROJECTS / f"{n}.json"
        if not NAME_RE.fullmatch(n):
            errs.append(f"{PROJECTS}/{f.name}：文件名不是合法的项目名")
            continue
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except ValueError as e:
            errs.append(f"{PROJECTS}/{f.name}：不是合法的 JSON（{e}）")
            continue
        errs += [f"{PROJECTS}/{f.name}：{x}" for x in project_problems(p, n)]
    return errs


def project_summary(kb: KB, rows: list[dict]) -> list[dict]:
    """按项目汇总追问记录：次数、各维度平均分、答完整条链和中途停下的次数、最常停在第几层。"""
    by: dict[str, list[dict]] = {}
    for e in rows:
        by.setdefault(e["name"], []).append(e)
    res = []
    for name, es in sorted(by.items()):
        avg = {}
        for k in DIMS:
            v = [e["scores"][k] for e in es if k in e["scores"]]
            if v:
                avg[k] = round(sum(v) / len(v), 2)
        full = [e for e in es if chain_levels(kb, e) is not None and e["depth"] >= chain_levels(kb, e)]
        stops = Counter(e["depth"] + 1 for e in es if e not in full)
        common = min(stops, key=lambda x: (-stops[x], x)) if stops else None
        res.append({"name": name, "attempts": len(es), "avg": avg, "full": len(full), "stopped": len(es) - len(full),
                    "common_stop_level": common, "chains": sorted({e["chain"] for e in es})})
    return res


def render_project_summary(x: dict) -> str:
    avg = "、".join(f"{k} {v}" for k, v in x["avg"].items()) or "-"
    stop = f"，最常停在第 {x['common_stop_level']} 层" if x["common_stop_level"] else ""
    return (f"- {x['name']}：追问 {x['attempts']} 次，平均 {avg}；答完整条链 {x['full']} 次，"
            f"中途停下 {x['stopped']} 次{stop}")


def add_project_parser(sub) -> None:
    pp = sub.add_parser("project", help="项目模式：事实表和项目追问，流程见 references/project.md")
    ps = pp.add_subparsers(dest="pcmd", required=True)

    def add(name, fn, help_):
        sp = ps.add_parser(name, help=help_)
        sp.add_argument("--date", help="按这一天计算，默认今天（YYYY-MM-DD）")
        sp.add_argument("--json", action="store_true", help="输出 JSON")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("add", cmd_project_add, "新建项目事实表")
    sp.add_argument("name")
    sp.add_argument("--resume", help="简历文件（.md/.txt/.docx/.pdf），不能在知识库仓库里；只存路径和 sha256")
    sp.add_argument("--section", help="简历里这个项目所在的段落名")
    sp.add_argument("--repo", help="项目的代码仓库目录；只存路径和 HEAD")

    add("list", cmd_project_list, "列出全部项目")
    sp = add("show", cmd_project_show, "显示事实表")
    sp.add_argument("name")

    sp = add("set", cmd_project_set, "改一个字段，或换简历、仓库")
    sp.add_argument("name")
    sp.add_argument("--field", help=f"字段：{'、'.join(FACT_FIELDS)}")
    sp.add_argument("--value", help="字段内容；改值时要写 --source，不加 --confirmed 就记为未确认")
    sp.add_argument("--source", help="repo / resume / interview")
    sp.add_argument("--basis", help="口径或依据；数字字段必须写分子、分母、时间范围、来源")
    sp.add_argument("--confirmed", action="store_true", help="用户核对过、能为它负责；不给 --value 时确认现有值")
    sp.add_argument("--explain", help="来源冲突保留不改时，写好的解释")
    sp.add_argument("--resume", help="换简历文件（重新记 sha256）")
    sp.add_argument("--section", help="简历段落名")
    sp.add_argument("--repo", help="换仓库目录（重新记 HEAD）")

    sp = add("scan", cmd_project_scan, "只读扫描简历和仓库，返回线索，不写事实表")
    sp.add_argument("name")
    sp = add("check", cmd_project_check, "列出事实表的问题")
    sp.add_argument("name")
    sp = add("drill", cmd_project_drill, "选一条追问链")
    sp.add_argument("name")
    sp.add_argument("--group", help=f"只从这一组选：{'/'.join(CHAIN_GROUPS)}")
    sp = add("record", cmd_project_record, "记录一次项目追问")
    sp.add_argument("name")
    sp.add_argument("--chain", required=True, help="链号，如 chain-serve-01")
    sp.add_argument("--depth", type=int, required=True, help="答到第几层（0 表示第 1 层就卡住）")
    sp.add_argument("--scores", required=True, help="口径=1,取舍=2,贡献=0,复盘=1，可以只给一部分")
    sp.add_argument("--note", help="卡住的点")
    sp = add("rm", cmd_project_rm, "删除项目事实表（要加 --yes）")
    sp.add_argument("name")
    sp.add_argument("--yes", action="store_true", help="确认删除")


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
        if not (isinstance(days, dict) and days and all(
                to_date(k) and type(v) is int and v > 0 for k, v in days.items())):
            errs.append(f"{PLAN}：{c['chapter']} 的 days 不合法")
    if errs:
        errs.append(f"{PLAN} 可以直接重新生成：运行 `plan`。")
    return errs


def cmd_doctor(a, kb: KB):
    events, problems = scan_events()
    known_custom = {e["qid"] for e in events if e["type"] == "custom"}
    sessions = {e["session"]: e for e in events if e["type"] == "mock"}
    for e in events:
        if e["type"] == "custom" and not CUSTOM_RE.match(e["qid"]):
            problems.append(f"{EVENTS}：自记题号 {e['qid']} 不是 custom-NNN 格式")
    seen = [e["qid"] for e in events if e["type"] == "custom"]
    dup = sorted({q for q in seen if seen.count(q) > 1})
    if dup:
        problems.append(f"{EVENTS}：自记题号重复：{', '.join(dup)}")
    for e in events:
        if e["type"] == "attempt" and e["qid"].startswith("custom-") and e["qid"] not in known_custom:
            problems.append(f"{EVENTS}：作答 {e['date']} {e['qid']} 找不到对应的自记题")
        if e["type"] == "attempt" and e["source"] == "mock":
            exam = sessions.get(e["session"])
            if not exam or e["qid"] not in exam["qids"] or e["date"] < exam["date"]:
                problems.append(f"{EVENTS}：{e['date']} 的作答 {e['qid']} 与场次 {e['session']} 不一致")
    known_chains = {c.id for c in kb.chains}
    for e in events:
        if e["type"] == "project" and known_chains and e["chain"] not in known_chains:
            problems.append(f"{EVENTS}：项目追问 {e['date']} {e['name']} 的链号 {e['chain']} 在追问链文件里找不到")
    problems += project_file_problems()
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

    sp = add("topics", cmd_topics, "按技术领域查阅正文和练习，不需要初始化")
    sp.add_argument("--domain", help="领域目录名，例如 services、context、data")

    sp = add("practice", cmd_practice, "公开项目架构与选型口试，不读写学习记录")
    sp.add_argument("target", nargs="?", help="项目名或分类名；省略时列出全部项目")
    sp.add_argument("--compare", metavar="项目", help="对比同类项目，例如 practice pi --compare deepseek-harness")
    sp.add_argument("--score", type=int, choices=(0, 1, 2), help="作答后按自评选择复习、追问或反例")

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
    sp.add_argument("--project", nargs="?", const="", metavar="名字",
                    help="改为撤销最后一条项目追问记录；写了名字只撤销这个项目的")

    sp = add("mock", cmd_mock, "组模拟面试题")
    sp.add_argument("--track")
    sp.add_argument("--chapters", help="只从指定章节抽题，逗号分隔，例如 core/04,harness/01")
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

    add_project_parser(sub)

    a = p.parse_args(argv)
    kb = KB()
    if kb.errors:
        print("知识库有格式问题（运行 tools/validate.py 查看）：" + kb.errors[0], file=sys.stderr)
    a.fn(a, kb)


if __name__ == "__main__":
    main()
