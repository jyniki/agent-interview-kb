'''code-model-016：手写约束解码的 logits 掩码。

题目：给定正则描述的有限状态机和词表（token 是多字符串），每步算出合法 token 集合，
把其余 logits 置为 −inf；一个 token 可能跨越多次状态转移。

做法：
- 正则 → Thompson NFA → 子集构造得到 DFA（字符级）；删掉到不了接受态的状态（死状态）。
- 预计算索引：对每个 DFA 状态 s、每个 token，逐字符走转移；中途掉进死状态就不合法，走完停在 s'，
  记 index[s][token] = s'（Outlines 的做法：运行时查表，不再逐 token 扫词表）。
- EOS 只在接受态合法。空字符串 token 不合法（不推进状态，会无限循环）。
- 每步：mask = index[state] 的 key 集合；logits[~mask] = −inf；采样后 state = index[state][token]。
复杂度：预计算 O(|S|·Σ|token|)；运行时每步 O(合法 token 数)。
'''
import re

import numpy as np

# ---------------- 正则 → NFA（支持字面量、\ 转义、[a-z0-9] 字符类、( | )、* + ?）


class _Parser:
    def __init__(self, pattern):
        self.s, self.i = pattern, 0
        self.trans = []                           # trans[state] = list of (charset 或 None 表示 ε, 目标)

    def new(self):
        self.trans.append([])
        return len(self.trans) - 1

    def edge(self, a, chars, b):
        self.trans[a].append((chars, b))

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else None

    def parse(self):
        start, end = self.alt()
        if self.i != len(self.s):
            raise ValueError(f"正则在位置 {self.i} 处多出字符")
        return start, end

    def alt(self):
        s, e = self.concat()
        while self.peek() == "|":
            self.i += 1
            s2, e2 = self.concat()
            ns, ne = self.new(), self.new()
            for a, b in ((ns, s), (ns, s2), (e, ne), (e2, ne)):
                self.edge(a, None, b)
            s, e = ns, ne
        return s, e

    def concat(self):
        s = e = self.new()
        while self.peek() not in (None, "|", ")"):
            s2, e2 = self.repeat()
            self.edge(e, None, s2)
            e = e2
        return s, e

    def repeat(self):
        s, e = self.atom()
        while self.peek() in ("*", "+", "?"):
            op = self.s[self.i]; self.i += 1
            ns, ne = self.new(), self.new()
            self.edge(ns, None, s); self.edge(e, None, ne)
            if op in ("*", "?"):
                self.edge(ns, None, ne)
            if op in ("*", "+"):
                self.edge(e, None, s)
            s, e = ns, ne
        return s, e

    def atom(self):
        c = self.peek()
        if c == "(":
            self.i += 1
            s, e = self.alt()
            if self.peek() != ")":
                raise ValueError("括号不配对")
            self.i += 1
            return s, e
        if c == "[":
            j = self.s.index("]", self.i)
            body, chars = self.s[self.i + 1:j], set()
            k = 0
            while k < len(body):
                if k + 2 < len(body) and body[k + 1] == "-":
                    chars |= {chr(x) for x in range(ord(body[k]), ord(body[k + 2]) + 1)}; k += 3
                else:
                    chars.add(body[k]); k += 1
            self.i = j + 1
            return self._lit(frozenset(chars))
        if c == "\\":
            self.i += 2
            return self._lit(frozenset(self.s[self.i - 1]))
        self.i += 1
        return self._lit(frozenset(c))

    def _lit(self, chars):
        a, b = self.new(), self.new()
        self.edge(a, chars, b)
        return a, b


def compile_dfa(pattern):
    '''返回 (delta, start, accept)：delta[s] = {字符: 下一状态}，只保留能到达接受态的状态。'''
    P = _Parser(pattern)
    n_start, n_end = P.parse()

    def closure(states):
        st, seen = list(states), set(states)
        while st:
            for chars, b in P.trans[st.pop()]:
                if chars is None and b not in seen:
                    seen.add(b); st.append(b)
        return frozenset(seen)

    alphabet = set().union(*(c for row in P.trans for c, _ in row if c is not None))
    d0 = closure({n_start})
    ids, delta, todo = {d0: 0}, [{}], [d0]
    while todo:
        cur = todo.pop()
        for ch in alphabet:
            nxt = closure({b for a in cur for chars, b in P.trans[a] if chars is not None and ch in chars})
            if not nxt:
                continue
            if nxt not in ids:
                ids[nxt] = len(delta); delta.append({}); todo.append(nxt)
            delta[ids[cur]][ch] = ids[nxt]
    accept = {i for d, i in ids.items() if n_end in d}
    # 删掉死状态：到不了接受态的状态即使字符合法，也会把生成带进死胡同
    live, changed = set(accept), True
    while changed:
        changed = False
        for s, row in enumerate(delta):
            if s not in live and any(t in live for t in row.values()):
                live.add(s); changed = True
    delta = [{c: t for c, t in row.items() if t in live} if s in live else {} for s, row in enumerate(delta)]
    return delta, 0, accept, live


EOS = "<eos>"


def walk(delta, state, tok):
    '''按字符走完一个 token；任一步没有转移就返回 None。一个 token 可以跨越多次转移。'''
    if tok == "":
        return None
    for ch in tok:
        state = delta[state].get(ch)
        if state is None:
            return None
    return state


def build_index(delta, accept, live, vocab):
    '''index[s] = {token 下标: 走完后的状态}；EOS 只在接受态出现，映射到 -1。'''
    index = {}
    for s in live:
        row = {}
        for j, tok in enumerate(vocab):
            if tok == EOS:
                if s in accept:
                    row[j] = -1
            else:
                t = walk(delta, s, tok)
                if t is not None:
                    row[j] = t
        index[s] = row
    return index


def mask_logits(logits, index, state):
    allowed = np.zeros(len(logits), dtype=bool)
    allowed[list(index[state])] = True
    return np.where(allowed, logits, -np.inf), allowed


def generate(index, start, vocab, rng, max_tokens=200, bias=None):
    state, out = start, []
    for _ in range(max_tokens):
        logits = rng.normal(size=len(vocab)) * 2 + (0 if bias is None else bias)
        masked, allowed = mask_logits(logits, index, state)
        assert allowed.any(), "可达状态没有任何合法 token"
        p = np.exp(masked - masked.max()); p /= p.sum()
        j = int(rng.choice(len(vocab), p=p))
        assert allowed[j]
        if vocab[j] == EOS:
            return "".join(out), True
        out.append(vocab[j])
        state = index[state][j]
    return "".join(out), False


PATTERN = r'\{"name":"[a-z]+","age":(0|[1-9][0-9]*),"ok":(true|false)\}'
VOCAB = ['{', '}', '"', ':', ',', 'a', 'b', 'z', 'ab', 'name', '"name":"', '","age":', ',"ok":', '"ok"',
         '0', '1', '9', '12', '00', '01', '1,', '0,"', 'true', 'false', 'tr', 'ue}', 'e}', 't', 'r', 'u',
         'e', 'f', 'l', 's', 'n', 'm', 'g', 'o', 'k', '{"', '":', '"age"', '9}', 'a b', '', EOS]
delta, start, accept, live = compile_dfa(PATTERN)
index = build_index(delta, accept, live, VOCAB)
J = {t: i for i, t in enumerate(VOCAB)}

# 1) DFA 和 Python re 对一批字符串的判定一致
for s in ['{"name":"ab","age":0,"ok":true}', '{"name":"z","age":120,"ok":false}',
          '{"name":"","age":1,"ok":true}', '{"name":"a","age":01,"ok":true}',
          '{"name":"a","age":1,"ok":tru}', '{"name":"a","age":1,"ok":true}}']:
    st = walk(delta, start, s)
    assert (st is not None and st in accept) == bool(re.fullmatch(PATTERN, s)), s

# 2) 一个 token 跨越多次转移：'","age":' 一步走 8 个字符；'ue}' 跨过值的结束和对象的结束
s_name = walk(delta, start, '{"name":"ab')
assert J['","age":'] in index[s_name] and J['name'] not in index[walk(delta, start, '{"name":"ab","')]
s_tr = walk(delta, start, '{"name":"a","age":1,"ok":tr')
assert index[s_tr][J['ue}']] in accept
# 跨过数字结束再进入下一个字段：'1,' 在 age 位置合法；'0,"' 也合法
s_age = walk(delta, start, '{"name":"a","age":')
assert J['1,'] in index[s_age] and J['0,"'] in index[s_age]
# 前导零：'0' 合法，'00'、'01' 不合法（第二个字符没有转移）
assert J['0'] in index[s_age] and J['00'] not in index[s_age] and J['01'] not in index[s_age]
# 数字之后：还能接数字、'9}' 不合法（下一个字段还没写）
s_d = walk(delta, start, '{"name":"a","age":1')
assert J['12'] in index[s_d] and J['9}'] not in index[s_d] and J[','] in index[s_d]

# 3) EOS 只在接受态合法；接受态之后什么都不能接
s_end = walk(delta, start, '{"name":"a","age":1,"ok":true}')
assert s_end in accept and set(index[s_end]) == {J[EOS]}
assert all(J[EOS] not in index[s] for s in live if s not in accept)
# 空字符串 token 永远不合法（否则不推进状态，可能一直采到它）；含字母表外字符（空格）的 token 也不合法
assert all(J[''] not in row and J['a b'] not in row for row in index.values())

# 4) 掩码：非法 logits 置为 −inf，合法的保持原值；预计算索引和逐 token 扫描结果一致
rng = np.random.default_rng(0)
for s in live:
    lg = rng.normal(size=len(VOCAB))
    m, allowed = mask_logits(lg, index, s)
    brute = np.array([(t == EOS and s in accept) or (t != EOS and walk(delta, s, t) is not None) for t in VOCAB])
    assert (allowed == brute).all()
    assert np.all(np.isneginf(m[~allowed])) and np.allclose(m[allowed], lg[allowed])

# 5) 随机 logits 代替模型：只要采到 EOS 结束，输出一定 fullmatch 正则；换几个种子
bias = np.array([1.5 if t in ('}', 'ue}', 'e}', 'true', 'false', '","age":', ',"ok":', EOS) else 0.0 for t in VOCAB])
finished = 0
for seed in range(300):
    text, done = generate(index, start, VOCAB, np.random.default_rng(seed), bias=bias)
    if done:
        finished += 1
        assert re.fullmatch(PATTERN, text), text
assert finished > 250

# 6) max_tokens 截断不归文法管：截得太短，输出是合法前缀，但不完整
text, done = generate(index, start, VOCAB, np.random.default_rng(1), max_tokens=3)
assert not done and not re.fullmatch(PATTERN, text) and walk(delta, start, text) is not None

# 7) token 级死状态：正则 'a(b|c)d' 配上词表 ['a', 'ab', 'cd', EOS]：
#    字符级看 'ab' 合法，但词表里没有单独的 'd'，走到 'ab' 之后没有 token 能继续，生成会卡住。
#    预计算后要检查每个可达状态至少有一个合法 token；做法是反复删掉“通向无出路状态”的 token
def prune(index):
    changed = True
    while changed:
        changed = False
        for s, row in index.items():
            for j, t in list(row.items()):
                if t != -1 and not index[t]:
                    del row[j]; changed = True
    return index


d2, s2, acc2, live2 = compile_dfa('a(b|c)d')
vocab2 = ['a', 'ab', 'cd', EOS]
idx2 = build_index(d2, acc2, live2, vocab2)
s_ab = walk(d2, s2, 'ab')
assert 1 in idx2[s2] and idx2[s_ab] == {}             # 'ab' 合法，但走进去就卡住
idx2 = prune(idx2)
assert set(idx2[s2]) == {0}                            # 只剩 'a'，之后 'cd' 能走到结束
text, done = generate(idx2, s2, vocab2, np.random.default_rng(0))
assert done and text == "acd"
# 正则本身的死状态在编译时删掉：'ab|cx*y' 里 'c' 之后接 'z' 没有路径
d3, s3, acc3, live3 = compile_dfa('ab|cx*y')
assert walk(d3, s3, 'cz') is None and walk(d3, s3, 'cxxy') in acc3 and walk(d3, s3, 'ab') in acc3
assert walk(d3, s3, 'cxx') not in acc3
