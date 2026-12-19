"""读取知识库：章节目录、题目、方向定义、项目追问链。只用标准库。

知识库根目录的确定顺序：环境变量 AIKB_KB → 本文件所在仓库（解析软链接后）。
追问链文件默认是 kb/method/project-chains.md；环境变量 AIKB_CHAINS 只给测试用。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

TRACKS = ("training", "harness", "evaluation", "inference")
TAGS = ("core",) + TRACKS
QID_RE = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*-\d{3}$")
HEADING_RE = re.compile(r"^## (\S+)\s+(.+?)\s*$")
FIELD_RE = re.compile(r"^- (level|tags):\s*(.+?)\s*$")
# questions.md 把答案折叠在 <details> 里，方便在 GitHub 上先闭卷作答；解析时跳过这些包装行
WRAPPER_RE = re.compile(r"^\s*(<details>|</details>|<summary>.*</summary>|<details><summary>.*</summary>)\s*$")
ANSWER_KEY = "**一句话答案**"

# ---- 项目追问链（格式见 kb/method/project-chains.md 开头的说明） ----
CHAIN_FILE = Path("kb") / "method" / "project-chains.md"
CHAIN_GROUPS = ("exec", "route", "context", "fault", "rag", "serve")
CHAIN_KINDS = ("normal", "counter")
CHAIN_ID_RE = re.compile(r"^chain-([a-z]+)-(\d{2})$")
CHAIN_HEAD_RE = re.compile(r"^## (chain-\S*)\s*(.*?)\s*$")
CHAIN_META_RE = re.compile(r"^- (group|kind|needs|dims)[:：]\s*(.*?)\s*$")
CHAIN_LEVEL_RE = re.compile(r"^(\d+)\.\s+(.*?)\s*$")
CHAIN_ITEM_RE = re.compile(r"^\s+- ([^:：\s]+)[:：]\s*(.*?)\s*$")
CHAIN_GAP_RE = re.compile(r"^>\s*缺口[:：]\s*(.*?)\s*$")
LEVEL_KEYS = ("看什么", "过关", "卡点", "对应")
DIMS = ("口径", "取舍", "贡献", "复盘")
FACT_FIELDS = ("目标", "用户与规模", "架构", "并发与状态", "工具与数据", "我的部分", "别人的部分",
               "主指标", "对照", "离线评测", "成本", "出过的问题", "遗留问题", "为什么这样选")
NUMERIC_FIELDS = ("用户与规模", "主指标", "对照", "离线评测", "成本")
CHAIN_MIN_LEVELS, CHAIN_MAX_LEVELS = 3, 5
FOLLOWUP_KEY = "**追问链**"


HTML_ID_RE = re.compile(r"<a\s[^>]*?\b(?:id|name)\s*=\s*[\"']([^\"']+)[\"']", re.I)


def anchor_lines(md: Path) -> dict[str, int]:
    """标题和显式锚点对应的行号。教练和链接检查共用同一套规则。"""
    seen: dict = {}
    out = {}
    in_code = False
    for no, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"^\s{0,3}(```|~~~)", line):
            in_code = not in_code
        if in_code:
            continue
        for name in HTML_ID_RE.findall(line):
            out.setdefault(name, no)
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        slug = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        out[slug if n == 0 else f"{slug}-{n}"] = no
        seen[slug] = n + 1
    return out


def kb_root() -> Path:
    env = os.environ.get("AIKB_KB")
    if env:
        return Path(env).expanduser().resolve()
    # scripts/ → interview-coach/ → skills/ → 仓库根
    return Path(__file__).resolve().parents[3]


@dataclass
class Question:
    id: str
    title: str
    file: Path
    line: int
    level: int | None = None
    tags: list[str] = field(default_factory=list)
    body: str = ""
    chapter: str | None = None

    @property
    def answer(self) -> str:
        return _section(self.body, ANSWER_KEY)

    @property
    def followups(self) -> str:
        return _section(self.body, FOLLOWUP_KEY)

    @property
    def review_link(self) -> tuple[str, str] | None:
        """从折叠答案里读取复习入口，只接受本章小节或本题实现。"""
        points = _section(self.body, "**要点**")
        links = re.findall(r"(?<!!)\[([^\[\]\n]+)\]\((?:\./)?([^\s)]+)\)", points)
        if self.id.startswith("code-"):
            return next((link for link in links if link[1] == f"solutions/{self.id}.py"), None)
        sections = [link for link in links if re.fullmatch(r"README\.md#.+", link[1])]
        return next((link for link in sections if link[0].startswith("正文")),
                    sections[0] if sections else None)

    def review(self) -> dict | None:
        link = self.review_link
        if not link:
            return None
        title, target = link
        name, _, anchor = target.partition("#")
        path = (self.file.parent / name).resolve()
        if not path.is_file():
            return None
        line = anchor_lines(path).get(unquote(anchor).lower()) if anchor else 1
        if line:
            return {"title": title, "where": f"{path}:{line}"}
        return None


def _section(body: str, key: str) -> str:
    """取 **键**：之后到下一个 **xx**： 之前的文本。"""
    idx = body.find(key)
    if idx < 0:
        return ""
    rest = body[idx + len(key):].lstrip("：: ")
    m = re.search(r"\n\*\*[^*\n]+\*\*[：:]", rest)
    return (rest[: m.start()] if m else rest).strip()


def parse_questions(path: Path) -> tuple[list[Question], list[str]]:
    """解析一个 questions.md。返回 (题目列表, 格式错误列表)。"""
    questions: list[Question] = []
    errors: list[str] = []
    cur: Question | None = None
    body: list[str] = []
    in_code = False

    def flush():
        if cur is not None:
            cur.body = "\n".join(body).strip()
            questions.append(cur)

    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if raw.startswith("```"):
            in_code = not in_code
        m = HEADING_RE.match(raw) if not in_code else None
        if m and QID_RE.match(m.group(1)):
            flush()
            cur, body = Question(m.group(1), m.group(2), path, no), []
            continue
        if m and raw.startswith("## ") and re.search(r"-\d{3}$", m.group(1)):
            errors.append(f"{path}:{no} 题号格式不对：{m.group(1)}")
        if cur is None:
            continue
        if not in_code and WRAPPER_RE.match(raw):
            continue
        f = FIELD_RE.match(raw)
        if f and not body:
            key, val = f.groups()
            if key == "level":
                cur.level = int(val) if val.isdigit() else -1
            else:
                cur.tags = [t.strip() for t in val.strip("[]").split(",") if t.strip()]
            continue
        body.append(raw)
    flush()
    return questions, errors


@dataclass
class Level:
    no: int
    question: str
    line: int
    items: dict[str, str] = field(default_factory=dict)   # 看什么 / 过关 / 卡点 / 对应


@dataclass
class Chain:
    id: str
    title: str
    file: Path
    line: int
    group: str = ""
    kind: str = ""
    needs: list[str] = field(default_factory=list)
    dims: list[str] = field(default_factory=list)
    levels: list[Level] = field(default_factory=list)
    gap: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "group": self.group, "kind": self.kind,
                "needs": self.needs, "dims": self.dims, "gap": self.gap or None,
                "levels": [{"no": lv.no, "question": lv.question, "look": lv.items.get("看什么", ""),
                            "pass": lv.items.get("过关", ""), "stuck": lv.items.get("卡点", ""),
                            "refs": self._abs_links(lv.items.get("对应", ""))} for lv in self.levels]}

    def _abs_links(self, text: str) -> str:
        """链文件里的链接是相对 kb/method 的，转给 agent 时换成绝对路径，在任何目录下都能打开。"""
        def fix(m):
            target, frag = m.group(2), m.group(3) or ""
            if re.match(r"^[a-z]+:", target) or target.startswith("/"):
                return m.group(0)
            return f"[{m.group(1)}]({(self.file.parent / target).resolve()}{frag})"
        return re.sub(r"\[([^\]]*)\]\(([^)#\s]+)(#[^)\s]*)?\)", fix, text)


def _meta_list(val: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,，、]", val.strip().strip("[]")) if x.strip()]


def _chain_problems(c: Chain, meta: dict, where: str) -> list[str]:
    errs = []
    m = CHAIN_ID_RE.match(c.id)
    if not m or m.group(1) not in CHAIN_GROUPS:
        return [f"{where} 链号格式不对：{c.id}（应为 chain-<组>-NN，组取 {'/'.join(CHAIN_GROUPS)}）"]
    if not c.title:
        errs.append(f"{where} 缺少起点标题")
    for k in ("group", "kind", "needs", "dims"):
        if k not in meta:
            errs.append(f"{where} 缺少 - {k}: 行")
    if "group" in meta and c.group != m.group(1):
        errs.append(f"{where} group 是 {c.group!r}，和链号里的组 {m.group(1)} 不一致")
    if "kind" in meta:
        if c.kind not in CHAIN_KINDS:
            errs.append(f"{where} kind 应为 normal 或 counter，收到 {c.kind!r}")
        elif (c.kind == "counter") != (int(m.group(2)) >= 90):
            errs.append(f"{where} 反方链（counter）用 90 起的序号，普通链用 90 以下：{c.id} 是 {c.kind}")
    if "needs" in meta:
        bad = [x for x in c.needs if x not in FACT_FIELDS]
        if bad or not c.needs:
            errs.append(f"{where} needs 应为非空的事实表字段列表，不认识：{'、'.join(bad) or '空'}")
    if "dims" in meta:
        bad = [x for x in c.dims if x not in DIMS]
        if bad or not c.dims:
            errs.append(f"{where} dims 应从 {'、'.join(DIMS)} 中选，不认识：{'、'.join(bad) or '空'}")
    n = len(c.levels)
    if not CHAIN_MIN_LEVELS <= n <= CHAIN_MAX_LEVELS:
        errs.append(f"{where} 应有 {CHAIN_MIN_LEVELS} 到 {CHAIN_MAX_LEVELS} 层，现在 {n} 层")
    no_link = False
    for i, lv in enumerate(c.levels, 1):
        lw = f"{c.file}:{lv.line} {c.id} 第 {lv.no} 层"
        if lv.no != i:
            errs.append(f"{lw} 层号应从 1 起连续，这里应为 {i}")
        if not lv.question:
            errs.append(f"{lw} 缺少问题")
        miss = [k for k in LEVEL_KEYS if not lv.items.get(k, "").strip()]
        if miss:
            errs.append(f"{lw} 缺少子项：{'、'.join(miss)}")
        ref = lv.items.get("对应", "").strip()
        if ref:
            if ref.startswith("无"):
                no_link = True
            elif "](" not in ref:
                errs.append(f"{lw} 对应应至少有一个指向题号或小节的链接，确实没有写“无”")
    if no_link and not c.gap:
        errs.append(f"{where} 有一层的对应写了“无”，链末尾要用 `> 缺口：…` 说明")
    return errs


def parse_chains(path: Path) -> tuple[list[Chain], list[str]]:
    """解析追问链文件。返回 (链列表, 格式错误列表)；格式错误带 文件:行号。有错的链不放进列表。"""
    chains: list[Chain] = []
    errors: list[str] = []
    cur: Chain | None = None
    meta: dict = {}
    last: tuple | None = None      # 续行追加到哪里：(层, 子项键或 None)
    in_code = False

    def finish():
        if cur is None:
            return
        errs = _chain_problems(cur, meta, f"{cur.file}:{cur.line} {cur.id}")
        errors.extend(errs)
        if not errs:
            chains.append(cur)

    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if raw.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if raw.startswith("#"):
            finish()
            cur, meta, last = None, {}, None
            m = CHAIN_HEAD_RE.match(raw)
            if m:
                cur = Chain(m.group(1), m.group(2), path, no)
            elif re.match(r"^##\s*chain", raw):
                errors.append(f"{path}:{no} 链标题格式不对：{raw.strip()[:60]}")
            continue
        if cur is None or not raw.strip():
            continue
        mm = CHAIN_META_RE.match(raw)
        if mm and not cur.levels:
            key, val = mm.group(1), re.sub(r"\s+#.*$", "", mm.group(2)).strip()
            meta[key] = val
            if key in ("group", "kind"):
                setattr(cur, key, val)
            else:
                setattr(cur, key, _meta_list(val))
            continue
        ml = CHAIN_LEVEL_RE.match(raw)
        if ml:
            cur.levels.append(Level(int(ml.group(1)), ml.group(2), no))
            last = (cur.levels[-1], None)
            continue
        mg = CHAIN_GAP_RE.match(raw)
        if mg:
            cur.gap = mg.group(1)
            last = None
            continue
        mi = CHAIN_ITEM_RE.match(raw)
        if mi and cur.levels:
            key = mi.group(1)
            if key not in LEVEL_KEYS:
                errors.append(f"{path}:{no} {cur.id} 不认识的子项 {key}（应为 {'、'.join(LEVEL_KEYS)}）")
                continue
            lv = cur.levels[-1]
            if key in lv.items:
                errors.append(f"{path}:{no} {cur.id} 第 {lv.no} 层的 {key} 写了两次")
            lv.items[key] = mi.group(2)
            last = (lv, key)
            continue
        if raw[:1].isspace() and last is not None:      # 换行续写
            lv, key = last
            if key is None:
                lv.question = (lv.question + " " + raw.strip()).strip()
            else:
                lv.items[key] = (lv.items[key] + " " + raw.strip()).strip()
    finish()
    seen: dict[str, Chain] = {}
    for c in list(chains):
        if c.id in seen:
            errors.append(f"链号重复 {c.id}：{seen[c.id].file}:{seen[c.id].line} 与 {c.file}:{c.line}")
            chains.remove(c)
        else:
            seen[c.id] = c
    return chains, errors


@dataclass
class Chapter:
    id: str          # 如 core/01-agent-architecture、training/03-grpo-family
    title: str
    minutes: int
    weight: int = 1
    tags: list[str] = field(default_factory=list)   # 设计题用：相关方向
    path: Path | None = None
    questions: list[Question] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return bool(self.questions)


def chapter_dir(root: Path, spec: dict) -> Path:
    group, name = spec['id'].split('/', 1)
    if group == 'design':
        return root / 'kb' / 'design' / name
    domain = spec['domain']
    number, _, slug = name.partition('-')
    if not (number.isdigit() and re.fullmatch('[a-z][a-z0-9-]*', slug)
            and re.fullmatch('[a-z][a-z0-9-]*', domain)):
        raise ValueError(f"无效领域或章名：{domain} / {name}")
    return root / 'kb' / 'domains' / domain / slug


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class KB:
    def __init__(self, root: Path | None = None):
        self.root = root or kb_root()
        self.chapters: dict[str, Chapter] = {}
        self.core_order: list[str] = []
        self.design_order: list[str] = []
        self.tracks: dict[str, dict] = {}
        self.questions: dict[str, Question] = {}
        self.coding: list[Question] = []
        self.errors: list[str] = []
        self.chains: list[Chain] = []
        self._load()
        self._load_chains()

    def _load_chains(self):
        """追问链文件不存在时 chains 为空列表。"""
        env = os.environ.get("AIKB_CHAINS")
        f = Path(env).expanduser() if env else self.root / CHAIN_FILE
        if f.is_file():
            self.chains, errs = parse_chains(f)
            self.errors.extend(errs)

    def chain(self, cid: str) -> Chain | None:
        return next((c for c in self.chains if c.id == cid), None)

    def _add_chapter(self, spec: dict) -> str:
        cid = spec["id"]
        ch = Chapter(cid, spec["title"], int(spec.get("minutes", 90)), int(spec.get("weight", 1)),
                     list(spec.get("tags", [])))
        ch.path = chapter_dir(self.root, spec)
        if not (ch.path / "README.md").exists():
            self.errors.append(f"章节 {cid} 缺少 {ch.path / 'README.md'}")
        qfile = ch.path / "questions.md"
        if qfile.exists():
            qs, errs = parse_questions(qfile)
            self.errors.extend(errs)
            for q in qs:
                q.chapter = cid
            ch.questions = qs
        self.chapters[cid] = ch
        return cid

    def _load(self):
        core = load_json(self.root / "kb" / "paths" / "core.json")
        self.core_order = [self._add_chapter(s) for s in core["chapters"]]
        for t in TRACKS:
            tf = self.root / "kb" / "paths" / f"{t}.json"
            if not tf.exists():
                self.errors.append(f"缺少方向定义 {tf}")
                continue
            spec = load_json(tf)
            spec["chapter_ids"] = [self._add_chapter(s) for s in spec["chapters"]]
            for pre in spec.get("prerequisites", []):
                if pre not in self.core_order:
                    self.errors.append(f"{tf} 引用了不存在的前置章节 {pre}")
            self.tracks[t] = spec
        df = self.root / "kb" / "design" / "design.json"
        if df.exists():
            self.design_order = [self._add_chapter(s) for s in load_json(df)["chapters"]]
            for cid in self.design_order:
                bad = [t for t in self.chapters[cid].tags if t not in TAGS]
                if bad or not self.chapters[cid].tags:
                    self.errors.append(f"{df} 里 {cid} 的 tags 不合法：{self.chapters[cid].tags}")
        cfile = self.root / "kb" / "coding" / "questions.md"
        if cfile.exists():
            self.coding, errs = parse_questions(cfile)
            self.errors.extend(errs)
        for q in self.all_questions():
            if q.id in self.questions:
                other = self.questions[q.id]
                self.errors.append(f"题号重复 {q.id}：{other.file}:{other.line} 与 {q.file}:{q.line}")
            self.questions[q.id] = q

    def practice_groups(self) -> dict[str, dict[str, Path]]:
        """只在进入公开项目口试时扫描正文。单项目类别无需比较页。"""
        groups = {}
        for page in sorted((self.root / "kb/practice").glob("*/*.md")):
            if page.name != "README.md":
                groups.setdefault(page.parent.name, {})[page.stem] = page
        return groups

    def practice_question(self, pages: list[Path]) -> Question | None:
        """优先使用项目直接指定的练习，其次从它引用的章节中选题。"""
        chapters = {ch.path.resolve(): ch for ch in self.chapters.values() if ch.questions}
        related = {}
        for page in pages:
            text = page.read_text(encoding="utf-8")
            for link in re.findall(r"(?<!!)\[[^\n\]]+\]\(([^\s)]+\.md(?:#[^\s)]+)?)\)", text):
                target, _, anchor = link.partition('#')
                if Path(target).name not in ('README.md', 'questions.md') or '://' in target:
                    continue
                dest = (page.parent / unquote(target)).resolve()
                ch = chapters.get(dest.parent)
                if ch is None:
                    continue
                if anchor and dest.name == 'questions.md':
                    line = anchor_lines(dest).get(unquote(anchor).lower())
                    for q in ch.questions:
                        if q.line == line:
                            return q
                related[ch.id] = ch
        # 多个页面共同引用的主题或同一章的题目只保留一份。
        names = [p.stem.replace('-', ' ') for p in pages if p.name != 'README.md']
        def rank(q):
            mentions = sum(bool(re.search(r'\b' + re.escape(name) + r'\b', q.body, re.I)) for name in names)
            return mentions, not q.chapter.startswith('design/'), q.level == 2
        return max((q for ch in related.values() for q in ch.questions), key=rank, default=None)

    def all_questions(self):
        for ch in self.chapters.values():
            yield from ch.questions
        yield from self.coding

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    def abspath(self, path: Path) -> str:
        """给 agent 看的文件路径：绝对路径，在任何工作目录下都能直接打开。"""
        return str(path.resolve())
