"""code-eng-010 异步批处理调度器：凑满 max_batch 或最老的请求等满 max_wait，二者先到就发一批。

接口：
- `await sched.submit(x, timeout=None)` 返回这个请求自己的结果；
- `process_batch(xs) -> list` 是批处理函数（例如一次模型前向），返回和 xs 等长、一一对应的结果，
  某一项是 Exception 实例表示只有这一项失败；整个函数抛异常表示整批失败；
- `await sched.close()` 停止接收新请求，把队列里剩下的立即发完（不再等 max_wait），然后退出。

要点：
- 等待从最老的那个请求到达时算起，不是从调度器空闲时算起；
- 请求超时或被调用方取消：还在队列里就移出，不占批的位置；已经发出去的批照样算完，结果丢弃；
- 每个请求一个 Future，结果按位置回填，回填前检查 Future 是否已经结束（被取消的不能 set_result）；
- 批处理函数抛异常，调度器本身不能挂，后面的请求继续服务。

测试用虚拟时间的事件循环：select 不真的等待，而是把时钟直接拨到下一个定时器。结果确定，不依赖机器速度。

复杂度：submit O(1)；取消时从队列移除 O(队列长度)；每批组装 O(max_batch)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional


@dataclass(eq=False)
class _Req:
    x: Any
    fut: asyncio.Future
    t: float


class BatchScheduler:
    def __init__(self, process_batch: Callable[[list], Awaitable[list]], *, max_batch: int, max_wait: float):
        if max_batch < 1 or max_wait < 0:
            raise ValueError("max_batch ≥ 1，max_wait ≥ 0")
        self.process_batch = process_batch
        self.max_batch, self.max_wait = max_batch, max_wait
        self._q: deque = deque()
        self._wake = asyncio.Event()
        self._closing = False
        self._worker = asyncio.get_running_loop().create_task(self._run())
        self.batches: list = []                       # (发出时间, 输入列表)，测试用

    async def submit(self, x: Any, timeout: Optional[float] = None) -> Any:
        if self._closing:
            raise RuntimeError("调度器已关闭")
        loop = asyncio.get_running_loop()
        req = _Req(x, loop.create_future(), loop.time())
        self._q.append(req)
        self._wake.set()
        try:
            if timeout is None:
                return await req.fut
            return await asyncio.wait_for(req.fut, timeout)   # 超时时 wait_for 会取消 req.fut
        finally:
            if req.fut.cancelled():
                try:
                    self._q.remove(req)               # 还没发出：移出队列，不占批的位置
                except ValueError:
                    pass                              # 已经在飞行中的批里：结果回来时会被丢弃

    async def close(self) -> None:
        self._closing = True
        self._wake.set()
        await self._worker

    async def _wait_wake(self, timeout: Optional[float]) -> bool:
        self._wake.clear()
        try:
            await asyncio.wait_for(self._wake.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            while not self._q and not self._closing:
                await self._wait_wake(None)
            if not self._q:                           # 关闭且已排空
                return
            # 凑批：直到满 max_batch、最老的请求等满 max_wait，或开始关闭
            while self._q and len(self._q) < self.max_batch and not self._closing:
                remaining = self._q[0].t + self.max_wait - loop.time()
                if remaining <= 0:
                    break
                # 等待期间队首可能已取消，醒来后按当前队首重新计算剩余等待时间。
                await self._wait_wake(remaining)
            if not self._q:                           # 等待期间全被取消了
                continue
            batch = [self._q.popleft() for _ in range(min(self.max_batch, len(self._q)))]
            await self._dispatch(batch, loop.time())

    async def _dispatch(self, batch: list, now: float) -> None:
        xs = [r.x for r in batch]
        self.batches.append((now, xs))
        try:
            results = await self.process_batch(xs)
            if len(results) != len(batch):
                raise RuntimeError(f"批处理返回 {len(results)} 个结果，期望 {len(batch)} 个")
        except Exception as exc:                      # 整批失败：每个请求都拿到这个异常，调度器继续
            results = [exc] * len(batch)
        for r, res in zip(batch, results):
            if r.fut.done():                          # 调用方已经超时或取消
                continue
            if isinstance(res, BaseException):
                r.fut.set_exception(res)
            else:
                r.fut.set_result(res)


# ---------------- 虚拟时间的事件循环（测试用）

def virtual_loop() -> asyncio.AbstractEventLoop:
    """select 不阻塞：没有就绪事件时，把时钟拨到下一个定时器。没有定时器又没有就绪任务就是死锁，直接报错。"""
    import selectors

    class _Sel(selectors.DefaultSelector):
        def select(self, timeout=None):
            ready = super().select(0)
            if ready:
                return ready
            if timeout is None:
                raise RuntimeError("死锁：没有就绪任务，也没有定时器")
            loop._vt += timeout
            return []

    class _Loop(asyncio.SelectorEventLoop):
        def __init__(self):
            self._vt = 0.0
            super().__init__(_Sel())

        def time(self):
            return self._vt

    loop = _Loop()
    return loop


def run(coro):
    loop = virtual_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


if __name__ == "__main__":
    MS = 1e-3

    def make_proc(cost=0.0, fail_on=(), raise_on=None, wrong_len=False):
        calls = []

        async def proc(xs):
            calls.append(list(xs))
            if cost:
                await asyncio.sleep(cost)
            if raise_on is not None and raise_on in xs:
                raise ValueError(f"整批失败：{raise_on}")
            if wrong_len:
                return [x * 10 for x in xs][:-1]
            return [ValueError(f"坏输入 {x}") if x in fail_on else x * 10 for x in xs]
        return proc, calls

    async def at(t, coro):
        """在虚拟时间 t 发起一个请求。"""
        loop = asyncio.get_running_loop()
        await asyncio.sleep(max(0.0, t - loop.time()))
        return await coro

    # 1) 凑满 max_batch 立刻发，不等 max_wait
    async def t1():
        proc, calls = make_proc()
        s = BatchScheduler(proc, max_batch=4, max_wait=10 * MS)
        res = await asyncio.gather(*(s.submit(i) for i in range(4)))
        await s.close()
        return res, s.batches
    res, batches = run(t1())
    assert res == [0, 10, 20, 30] and len(batches) == 1 and batches[0] == (0.0, [0, 1, 2, 3])

    # 2) 凑不满：最老的请求等满 max_wait 就发
    async def t2():
        proc, _ = make_proc()
        s = BatchScheduler(proc, max_batch=8, max_wait=10 * MS)
        res = await asyncio.gather(s.submit(1), s.submit(2))
        await s.close()
        return res, s.batches
    res, batches = run(t2())
    assert res == [10, 20] and len(batches) == 1 and abs(batches[0][0] - 10 * MS) < 1e-9

    # 3) 等待从最老的请求到达时算起：0、3、6、9 ms 到达的进第一批（10 ms 发），12 ms 的进第二批（22 ms 发）
    async def t3():
        proc, _ = make_proc()
        s = BatchScheduler(proc, max_batch=10, max_wait=10 * MS)
        res = await asyncio.gather(*(at(i * 3 * MS, s.submit(i)) for i in range(5)))
        await s.close()
        return res, s.batches
    res, batches = run(t3())
    assert res == [0, 10, 20, 30, 40]
    assert [xs for _, xs in batches] == [[0, 1, 2, 3], [4]]
    assert abs(batches[0][0] - 10 * MS) < 1e-9 and abs(batches[1][0] - 22 * MS) < 1e-9

    # 4) 一次来的比 max_batch 多：切成多批；每个请求拿回自己的结果（不串位）。
    #    批处理耗时 5 ms，期间到的请求排队；第三批的最老请求已经等过 max_wait，批一空出来就发
    async def t4():
        proc, calls = make_proc(cost=5 * MS)
        s = BatchScheduler(proc, max_batch=4, max_wait=10 * MS)
        res = await asyncio.gather(*(s.submit(i) for i in range(10)))
        await s.close()
        return res, s.batches
    res, batches = run(t4())
    assert res == [i * 10 for i in range(10)]
    assert [len(xs) for _, xs in batches] == [4, 4, 2]
    assert [round(t / MS, 6) for t, _ in batches] == [0, 5, 10]

    # 5) 批内单个请求失败：只有它抛异常，同批其他请求正常
    async def t5():
        proc, _ = make_proc(fail_on={2})
        s = BatchScheduler(proc, max_batch=4, max_wait=1 * MS)
        res = await asyncio.gather(*(s.submit(i) for i in range(4)), return_exceptions=True)
        await s.close()
        return res
    res = run(t5())
    assert res[0] == 0 and res[1] == 10 and res[3] == 30 and isinstance(res[2], ValueError)

    # 6) 整批抛异常：这一批的请求都拿到异常；调度器不挂，下一批照常
    async def t6():
        proc, _ = make_proc(raise_on=1)
        s = BatchScheduler(proc, max_batch=2, max_wait=1 * MS)
        first = await asyncio.gather(s.submit(0), s.submit(1), return_exceptions=True)
        second = await asyncio.gather(s.submit(5), s.submit(6))
        await s.close()
        return first, second
    first, second = run(t6())
    assert all(isinstance(e, ValueError) for e in first) and second == [50, 60]
    # 返回长度不对：按整批失败处理，不能把结果错配给别的请求
    async def t6b():
        proc, _ = make_proc(wrong_len=True)
        s = BatchScheduler(proc, max_batch=3, max_wait=1 * MS)
        res = await asyncio.gather(*(s.submit(i) for i in range(3)), return_exceptions=True)
        await s.close()
        return res
    assert all(isinstance(e, RuntimeError) for e in run(t6b()))

    # 7) 超时取消：还在队列里的请求超时后移出，不进批，批处理函数看不到它
    async def t7():
        proc, calls = make_proc()
        s = BatchScheduler(proc, max_batch=8, max_wait=10 * MS)
        res = await asyncio.gather(s.submit(1, timeout=5 * MS), s.submit(2), return_exceptions=True)
        await s.close()
        return res, calls, s.batches
    res, calls, batches = run(t7())
    assert isinstance(res[0], asyncio.TimeoutError) and res[1] == 20
    assert calls == [[2]]
    # 最老的请求被移出后，等待改从下一个最老的算起：请求 2 也是 0 ms 到的，所以还是 10 ms 发
    assert abs(batches[0][0] - 10 * MS) < 1e-9

    # 8) 全部被取消：不发空批
    async def t8():
        proc, calls = make_proc()
        s = BatchScheduler(proc, max_batch=8, max_wait=10 * MS)
        task = asyncio.ensure_future(s.submit(1))
        await asyncio.sleep(2 * MS)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await asyncio.sleep(20 * MS)
        await s.close()
        return calls, len(s._q)
    calls, left = run(t8())
    assert calls == [] and left == 0

    # 9) 已经发出去的批里，有请求超时：批照样算完，结果丢弃，不对已取消的 Future set_result
    async def t9():
        proc, calls = make_proc(cost=20 * MS)
        s = BatchScheduler(proc, max_batch=2, max_wait=1 * MS)
        res = await asyncio.gather(s.submit(1, timeout=5 * MS), s.submit(2), return_exceptions=True)
        await s.close()
        return res, calls
    res, calls = run(t9())
    assert isinstance(res[0], asyncio.TimeoutError) and res[1] == 20 and calls == [[1, 2]]

    # 10) 关闭时排空：队列里剩下的立即发，不等 max_wait；关闭后再提交报错
    async def t10():
        proc, _ = make_proc()
        s = BatchScheduler(proc, max_batch=2, max_wait=100 * MS)
        tasks = [asyncio.ensure_future(s.submit(i)) for i in range(5)]
        await asyncio.sleep(0)                        # 让 5 个请求入队
        await s.close()
        res = await asyncio.gather(*tasks)
        try:
            await s.submit(9)
            raise AssertionError("关闭后应该拒绝新请求")
        except RuntimeError:
            pass
        return res, s.batches, s._worker.done()
    res, batches, done = run(t10())
    assert res == [0, 10, 20, 30, 40] and done
    assert [len(xs) for _, xs in batches] == [2, 2, 1] and all(t == 0.0 for t, _ in batches)

    # 11) 边界：max_batch = 1 不等待；max_wait = 0 有多少发多少
    async def t11(mb, mw):
        proc, _ = make_proc()
        s = BatchScheduler(proc, max_batch=mb, max_wait=mw)
        await asyncio.gather(*(s.submit(i) for i in range(3)))
        await s.close()
        return s.batches
    assert [(t, xs) for t, xs in run(t11(1, 10 * MS))] == [(0.0, [0]), (0.0, [1]), (0.0, [2])]
    assert all(t == 0.0 for t, _ in run(t11(8, 0.0)))
    try:
        run(t11(0, 1.0))
        raise AssertionError
    except ValueError:
        pass

    # 12) 确定性：同一个场景跑两遍，批的组成和发出时间完全一样
    assert run(t3())[1] == run(t3())[1] and run(t4())[1] == run(t4())[1]

    # 队首超时退出，第二项晚 4 ms 入队。原定时器到期时它只等了 6 ms。
    async def delayed_head():
        proc, calls = make_proc()
        s = BatchScheduler(proc, max_batch=8, max_wait=10 * MS)
        result = await asyncio.gather(s.submit(1, timeout=5 * MS),
                                      at(4 * MS, s.submit(2)), return_exceptions=True)
        await s.close()
        assert isinstance(result[0], asyncio.TimeoutError) and result[1] == 20
        assert calls == [[2]] and abs(s.batches[0][0] - 14 * MS) < 1e-9

    run(delayed_head())
