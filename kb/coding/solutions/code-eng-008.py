"""code-eng-008 Trace 采样器：头部采样与尾部采样。

头部采样：只看 trace_id 的哈希，h < rate·2^64 就留。同一条 Trace 在每个服务、每个 Span 上结论相同，
不需要任何状态；同一个 trace_id 在 rate 变大时只会从“丢”变“留”（单调）。

尾部采样：按 trace_id 缓冲 Span，Trace 结束（根 Span 到达）或等待超过 decision_wait 时做决定：
出错的必留，时长（最早开始到最晚结束）超过阈值的必留，其余按头部采样的哈希规则按比例留。
- 缓冲上限 max_traces：满了驱逐最老的 Trace，驱逐时按已有 Span 立即决定，不悄悄丢；
- 超时未结束：到 decision_wait 就按已有数据决定，并把这个 trace_id 的决定记进有上限的 decision cache，
  晚到的 Span 沿用之前的决定；cache 也满了，晚到的 Span 按头部采样规则决定（结论仍与 trace_id 一致）。

复杂度：每个 Span O(1) 均摊；决定一条 Trace O(该 Trace 的 Span 数)；空间 O(max_traces·平均 Span 数 + cache_size)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import hashlib
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Optional


def trace_hash(trace_id: str) -> int:
    """trace_id → [0, 2^64)。用稳定哈希，不用 Python 的 hash()：它按进程加盐，各服务算出来不一样。"""
    return int.from_bytes(hashlib.sha256(trace_id.encode()).digest()[:8], "big")


def keep_head(trace_id: str, rate: float) -> bool:
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    return trace_hash(trace_id) < int(rate * 2 ** 64)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: Optional[str]
    start: float
    end: float
    error: bool = False


@dataclass
class _Buf:
    spans: list = field(default_factory=list)
    first_seen: float = 0.0
    done: bool = False


class TailSampler:
    def __init__(self, *, slow_s: float, base_rate: float, decision_wait: float, max_traces: int,
                 cache_size: int, clock: Callable[[], float], export: Callable[[list], None]):
        self.slow_s, self.base_rate = slow_s, base_rate
        self.decision_wait, self.max_traces = decision_wait, max_traces
        self.cache_size = cache_size
        self.clock, self.export = clock, export
        self.buf: "OrderedDict[str, _Buf]" = OrderedDict()   # 按首次到达排序，队头最老
        self.decided: "OrderedDict[str, bool]" = OrderedDict()
        self.stats = {"evicted": 0, "timeout": 0, "late_kept": 0, "late_dropped": 0}

    # ---- 决定规则
    def decide(self, trace_id: str, spans: list) -> bool:
        if any(s.error for s in spans):
            return True
        dur = max(s.end for s in spans) - min(s.start for s in spans)
        if dur > self.slow_s:
            return True
        return keep_head(trace_id, self.base_rate)

    def _finish(self, trace_id: str, reason: str) -> None:
        b = self.buf.pop(trace_id)
        keep = self.decide(trace_id, b.spans)
        if keep:
            self.export(list(b.spans))
        if reason != "root":
            self.stats[reason] += 1
        if self.cache_size > 0:
            self.decided[trace_id] = keep
            self.decided.move_to_end(trace_id)
            while len(self.decided) > self.cache_size:
                self.decided.popitem(last=False)

    # ---- 入口
    def on_span(self, span: Span) -> None:
        self.tick()
        tid = span.trace_id
        if tid in self.decided:                                  # 决定之后才到的 Span：沿用决定
            keep = self.decided[tid]
            if keep:
                self.export([span])
            self.stats["late_kept" if keep else "late_dropped"] += 1
            return
        if tid not in self.buf:
            while len(self.buf) >= self.max_traces:              # 满了：驱逐最老的，按已有数据先决定
                self._finish(next(iter(self.buf)), "evicted")
            self.buf[tid] = _Buf(first_seen=self.clock())
        b = self.buf[tid]
        b.spans.append(span)
        if span.parent_id is None:                               # 根 Span 结束，整条 Trace 结束
            self._finish(tid, "root")

    def tick(self) -> None:
        """处理超时：首个 Span 到达后超过 decision_wait 还没结束，按已有数据决定。"""
        now = self.clock()
        while self.buf:
            tid, b = next(iter(self.buf.items()))
            if now - b.first_seen < self.decision_wait:
                break
            self._finish(tid, "timeout")

    def flush(self) -> None:
        """关闭时：缓冲里剩下的 Trace 全部按已有数据决定，不丢。"""
        while self.buf:
            self._finish(next(iter(self.buf)), "timeout")


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_trace(tid: str, t0: float, n_child: int, dur: float, error_at: Optional[int] = None) -> list:
    """一条 Trace：n_child 个子 Span 先结束，根 Span 最后结束（真实上报顺序）。"""
    spans = [Span(tid, f"{tid}-c{i}", f"{tid}-root", t0 + i * 0.01, t0 + i * 0.01 + 0.005, error=(i == error_at))
             for i in range(n_child)]
    spans.append(Span(tid, f"{tid}-root", None, t0, t0 + dur))
    return spans


if __name__ == "__main__":
    import math

    # ---------------- 头部采样
    # 1) 同一 trace_id 结论一致：多个“服务”各自判断，结果相同
    ids = [f"trace-{i}" for i in range(20_000)]
    for tid in ids[:200]:
        assert len({keep_head(tid, 0.1) for _ in range(3)}) == 1
    # 2) 比例：N 条里留下的比例 ~ Binomial(N, r)/N，容差取 5 个标准差
    N, r = len(ids), 0.1
    kept = sum(keep_head(t, r) for t in ids)
    assert abs(kept / N - r) < 5 * math.sqrt(r * (1 - r) / N)
    # 3) 单调：rate 从 1% 升到 10%，1% 时留下的全部还在（各服务配置不同时仍是同一批 Trace 的子集）
    small = {t for t in ids if keep_head(t, 0.01)}
    big = {t for t in ids if keep_head(t, 0.10)}
    assert small <= big and len(small) < len(big)
    # 4) 边界：0 一条不留，1 全留
    assert not any(keep_head(t, 0.0) for t in ids[:100]) and all(keep_head(t, 1.0) for t in ids[:100])
    # 5) 不用 Python 的 hash()：它按进程随机加盐。这里只检查我们的哈希是确定的常数
    assert trace_hash("abc") == int(hashlib.sha256(b"abc").hexdigest()[:16], 16)

    # ---------------- 尾部采样：基本规则
    def new_sampler(**kw):
        clock, out = FakeClock(), []
        cfg = dict(slow_s=30.0, base_rate=0.0, decision_wait=60.0, max_traces=100, cache_size=100)
        cfg.update(kw)
        return TailSampler(clock=clock, export=out.extend, **cfg), clock, out

    s, clock, out = new_sampler()
    for sp in make_trace("ok", 0, 3, 2.0):
        s.on_span(sp)
    for sp in make_trace("err", 0, 3, 2.0, error_at=1):
        s.on_span(sp)
    for sp in make_trace("slow", 0, 3, 45.0):
        s.on_span(sp)
    got = {sp.trace_id for sp in out}
    assert got == {"err", "slow"}                       # base_rate = 0：只留出错和慢的
    # 留下的 Trace 是完整的：所有 Span 都在，不缺子 Span
    assert sum(sp.trace_id == "err" for sp in out) == 4 and not s.buf
    # 子 Span 出错、根 Span 正常，也算出错（要看整条 Trace，不能只看根）
    # 时长 = 最早开始到最晚结束；阈值是严格大于
    s, clock, out = new_sampler()
    for sp in make_trace("edge", 0, 1, 30.0):
        s.on_span(sp)
    assert out == []

    # 正常 Trace 按 base_rate 留，且和头部采样同一个哈希规则（同一 trace_id 两种采样结论一致）
    s, clock, out = new_sampler(base_rate=0.2)
    for i, tid in enumerate(ids[:5000]):
        for sp in make_trace(tid, 0, 1, 1.0):
            s.on_span(sp)
    tail_kept = {sp.trace_id for sp in out}
    assert tail_kept == {t for t in ids[:5000] if keep_head(t, 0.2)}

    # ---------------- 超时未结束
    # 根 Span 一直没到（长任务或进程崩溃）：到 decision_wait 按已有 Span 决定；出错的仍然留下
    s, clock, out = new_sampler(decision_wait=30.0)
    spans = make_trace("long", 0, 3, 300.0, error_at=0)
    for sp in spans[:-1]:
        s.on_span(sp)
    clock.t = 29.9; s.tick()
    assert "long" in s.buf and out == []
    clock.t = 30.0; s.tick()
    assert "long" not in s.buf and s.stats["timeout"] == 1 and len(out) == 3
    # 晚到的根 Span 沿用之前的决定（decision cache），不会另起一条只有根的 Trace
    clock.t = 300.0
    s.on_span(spans[-1])
    assert len(out) == 4 and s.stats["late_kept"] == 1 and not s.buf
    # 被决定丢弃的 Trace，晚到的 Span 也丢
    s, clock, out = new_sampler(decision_wait=30.0)
    sp_ok = make_trace("fast-ok", 0, 2, 5.0)
    s.on_span(sp_ok[0]); clock.t = 31; s.tick()
    s.on_span(sp_ok[1]); s.on_span(sp_ok[2])
    assert out == [] and s.stats["late_dropped"] == 2 and not s.buf
    # 超时前慢的 Trace：按已有 Span 的时长判断。没到的根 Span 才知道真正时长，所以这里不算慢——这是尾部采样的局限
    s, clock, out = new_sampler(decision_wait=30.0)
    lg = make_trace("long-ok", 0, 2, 300.0)
    s.on_span(lg[0]); clock.t = 30; s.tick()
    assert out == []

    # decision cache 为 0（OTel 默认）：晚到的 Span 拿不到决定，会被当成新 Trace 重新缓冲、重新决定
    s, clock, out = new_sampler(decision_wait=5.0, cache_size=0)
    spans = make_trace("long2", 0, 2, 10.0, error_at=0)    # 10 秒的任务，decision_wait 只有 5 秒
    s.on_span(spans[0]); clock.t = 5; s.tick()
    s.on_span(spans[1]); s.on_span(spans[2])           # 新一轮缓冲：这两个 Span 没有错误，也不慢
    assert [sp.span_id for sp in out] == ["long2-c0"]  # 后半段丢了：长任务的后半段消失
    # cache 有上限：只记最近的决定，超出的按 LRU 挤掉
    s, clock, out = new_sampler(decision_wait=1.0, cache_size=2)
    for tid in ("a", "b", "c"):
        s.on_span(Span(tid, tid + "-c", tid + "-root", 0, 0.1, error=True))
    clock.t = 2; s.tick()
    assert list(s.decided) == ["b", "c"]

    # ---------------- 缓冲上限
    # 超过 max_traces：驱逐最老的 Trace，驱逐时按已有 Span 立即决定（出错的照样留），不悄悄丢
    s, clock, out = new_sampler(max_traces=3)
    s.on_span(Span("t0", "t0-c", "t0-root", 0, 0.1, error=True))
    for tid in ("t1", "t2", "t3"):
        s.on_span(Span(tid, tid + "-c", tid + "-root", 0, 0.1))
    assert len(s.buf) == 3 and "t0" not in s.buf and s.stats["evicted"] == 1
    assert [sp.trace_id for sp in out] == ["t0"]
    # 同一条 Trace 的新 Span 不触发驱逐
    s.on_span(Span("t1", "t1-c2", "t1-root", 0, 0.1))
    assert s.stats["evicted"] == 1 and len(s.buf["t1"].spans) == 2
    # 缓冲大小 = 到达率 × decision_wait（Little 定律）：每秒 10 条、等 30 秒，稳态约 300 条在缓冲里
    s, clock, out = new_sampler(decision_wait=30.0, max_traces=10_000)
    peak = 0
    for i in range(1000):
        clock.t = i / 10
        s.on_span(Span(f"x{i}", f"x{i}-c", f"x{i}-root", clock.t, clock.t + 0.1))
        peak = max(peak, len(s.buf))
    assert 299 <= peak <= 301

    # ---------------- 关闭时排空
    s, clock, out = new_sampler()
    s.on_span(Span("z", "z-c", "z-root", 0, 0.1, error=True))
    s.flush()
    assert not s.buf and [sp.trace_id for sp in out] == ["z"]

    # ---------------- 端到端：章节 5.2 的比例。错误 0.5%、慢 1%、其余 1%，留下约 2.485%
    rng = random.Random(7)
    s, clock, out = new_sampler(base_rate=0.01, max_traces=1000, cache_size=0)
    N2, n_err = 100_000, 0
    for i in range(N2):
        u = rng.random()
        err = u < 0.005
        dur = 45.0 if 0.005 <= u < 0.015 else 8.0
        n_err += err
        for sp in make_trace(f"e{i}", 0, 1, dur, error_at=0 if err else None):
            s.on_span(sp)
    kept_ids = {sp.trace_id for sp in out}
    frac = len(kept_ids) / N2
    exp = 0.005 + 0.01 + 0.01 * 0.985
    assert abs(frac - exp) < 5 * math.sqrt(exp * (1 - exp) / N2)
    assert sum(1 for sp in out if sp.error) == n_err       # 错误 100% 留存
    # 用留下的 Trace 算错误率会严重偏高：约 20%，真实 0.5%
    assert 0.15 < n_err / len(kept_ids) < 0.25
