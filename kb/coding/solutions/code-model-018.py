"""code-model-018 手写分页 KV Cache 的块表：分配、追加、fork（写时复制）、释放，并按块表做 decode 注意力。

题目：物理 KV 池形状 (num_blocks, block_size, d)，K、V 各一份。实现
- allocate(seq, prompt_kv)：按 prompt 长度分配刚好够的块并写入；
- append(seq, k, v)：追加一个 token，尾块满了才分配新块；尾块被共享时先写时复制；
- fork(src, dst)：新序列共享 src 的全部块，引用计数加 1，不拷贝；
- free(seq)：引用计数减 1，归零的块回到空闲表；
- attend(seq, q)：按块表把逻辑位置翻译成物理位置做注意力，结果要和连续存放的 KV 一致。

做法（PagedAttention，Kwon 等，SOSP 2023，第 4.2 到 4.4 节；本库的精读见 kb/papers/11-pagedattention-vllm.md）：
- 块表 table[seq] 是物理块号列表，lens[seq] 是已填 token 数。位置 p 在 (table[p // B], p % B)。
- 引用计数 ref[block]。写一个块之前，ref > 1 就分配新块、拷贝已填部分、旧块 ref − 1（写时复制）。
- 只有尾块会被写，所以写时复制最多拷一块；前面写满的块永远只读，可以一直共享。
- 空闲块不够时抛 OutOfBlocks，调用方（调度器）决定抢占谁；分配失败不能留下半改的状态。

复杂度：append O(1)（写时复制时 O(B·d)）；fork O(块数)；attend O(T·d)。
浪费：每条序列最多浪费一个尾块里的 B − 1 个槽位。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


class OutOfBlocks(RuntimeError):
    pass


class PagedKV:
    def __init__(self, num_blocks: int, block_size: int, d: int):
        if num_blocks < 0 or block_size < 1 or d < 1:
            raise ValueError("块数量非负，块长与向量维度必须为正")
        self.B = block_size
        self.K = np.zeros((num_blocks, block_size, d))
        self.V = np.zeros((num_blocks, block_size, d))
        self.free_list = list(range(num_blocks))[::-1]        # 栈：pop() 取最小号，便于测试
        self.ref = np.zeros(num_blocks, dtype=int)
        self.table: dict[str, list[int]] = {}
        self.lens: dict[str, int] = {}
        self.copies = 0                                        # 写时复制次数，测试用

    # ---------- 物理块 ----------
    def _alloc(self) -> int:
        if not self.free_list:
            raise OutOfBlocks("没有空闲块")
        b = self.free_list.pop()
        self.ref[b] = 1
        return b

    def _release(self, b: int) -> None:
        self.ref[b] -= 1
        assert self.ref[b] >= 0
        if self.ref[b] == 0:
            self.free_list.append(b)

    def num_free(self) -> int:
        return len(self.free_list)

    # ---------- 序列操作 ----------
    def allocate(self, seq: str, k: np.ndarray, v: np.ndarray) -> None:
        if seq in self.table:
            raise ValueError("序列已分配，必须先释放")
        k, v = np.asarray(k, dtype=self.K.dtype), np.asarray(v, dtype=self.V.dtype)
        if k.ndim != 2 or k.shape[1] != self.K.shape[-1] or k.shape != v.shape:
            raise ValueError("初始 K 和 V 形状均应为 (T, d)")
        T = len(k)
        need = -(-T // self.B)                                 # ceil
        if need > self.num_free():
            raise OutOfBlocks(f"需要 {need} 块，只剩 {self.num_free()}")   # 先检查，失败不改状态
        blocks = [self._alloc() for _ in range(need)]
        for p in range(T):
            b, off = blocks[p // self.B], p % self.B
            self.K[b, off], self.V[b, off] = k[p], v[p]
        self.table[seq], self.lens[seq] = blocks, T

    def append(self, seq: str, k: np.ndarray, v: np.ndarray) -> None:
        blocks, p = self.table[seq], self.lens[seq]
        k, v = np.asarray(k, dtype=self.K.dtype), np.asarray(v, dtype=self.V.dtype)
        if k.shape != (self.K.shape[-1],) or v.shape != k.shape:
            raise ValueError("新增 K 和 V 形状均应为 (d,)")
        off = p % self.B
        if off == 0:                                           # 尾块满了（或还没有块）：新块
            blocks.append(self._alloc())
        elif self.ref[blocks[-1]] > 1:                         # 尾块被共享：写时复制
            new = self._alloc()
            old = blocks[-1]
            self.K[new, :off], self.V[new, :off] = self.K[old, :off], self.V[old, :off]
            self._release(old)
            blocks[-1] = new
            self.copies += 1
        b = blocks[-1]
        self.K[b, off], self.V[b, off] = k, v
        self.lens[seq] = p + 1

    def fork(self, src: str, dst: str) -> None:
        if dst in self.table:
            raise ValueError("目标序列已存在")
        self.table[dst] = list(self.table[src])               # 复制的是块号列表，不是 KV
        self.lens[dst] = self.lens[src]
        for b in self.table[dst]:
            self.ref[b] += 1

    def free(self, seq: str) -> None:
        for b in self.table.pop(seq):
            self._release(b)
        del self.lens[seq]

    # ---------- 读 ----------
    def gather(self, seq: str):
        """按块表把逻辑位置 0..T-1 翻译成物理位置。真实 kernel 不拼接，逐块读；这里拼出来便于对拍。"""
        T, blocks = self.lens[seq], self.table[seq]
        pos = np.arange(T)
        phys_b = np.asarray(blocks, dtype=np.intp)[pos // self.B]
        off = pos % self.B
        return self.K[phys_b, off], self.V[phys_b, off]

    def attend(self, seq: str, q: np.ndarray) -> np.ndarray:
        """decode 一步：q (d,) 对该序列全部历史做注意力，按块累加（在线 softmax，见 code-model-017）。"""
        T, blocks = self.lens[seq], self.table[seq]
        if T == 0:
            raise ValueError("空序列没有可供注意力读取的位置")
        m, l, acc = -np.inf, 0.0, np.zeros_like(q)
        for i, b in enumerate(blocks):
            n = min(self.B, T - i * self.B)                    # 尾块只读已填部分
            s = self.K[b, :n] @ q / np.sqrt(len(q))
            m_new = max(m, s.max())
            alpha = np.exp(m - m_new) if np.isfinite(m) else 0.0
            p = np.exp(s - m_new)
            l = alpha * l + p.sum()
            acc = alpha * acc + p @ self.V[b, :n]
            m = m_new
        return acc / l


def dense_attend(K, V, q):
    s = K @ q / np.sqrt(len(q))
    p = np.exp(s - s.max())
    return (p / p.sum()) @ V


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, d = 4, 8
    kv = PagedKV(num_blocks=12, block_size=B, d=d)

    # 1) prompt 长 6：分配 ceil(6/4) = 2 块，尾块浪费 2 个槽位
    pk, pv = rng.normal(size=(6, d)), rng.normal(size=(6, d))
    kv.allocate("A", pk, pv)
    assert kv.table["A"] == [0, 1] and kv.lens["A"] == 6 and kv.num_free() == 10

    # 2) 追加 2 个 token 填满尾块，不分配；第 3 个才分配新块
    ref_k, ref_v = [pk], [pv]
    for t in range(3):
        k, v = rng.normal(size=d), rng.normal(size=d)
        kv.append("A", k, v)
        ref_k.append(k[None]); ref_v.append(v[None])
        assert len(kv.table["A"]) == (2 if t < 2 else 3)
    dense_k, dense_v = np.concatenate(ref_k), np.concatenate(ref_v)

    # 3) 地址翻译：拼回来的 KV 和连续存放的一致；按块注意力和连续注意力一致
    gk, gv = kv.gather("A")
    assert np.array_equal(gk, dense_k) and np.array_equal(gv, dense_v)
    q = rng.normal(size=d)
    assert np.allclose(kv.attend("A", q), dense_attend(dense_k, dense_v, q), atol=1e-12)

    # 4) fork：并行采样共享全部块，不拷贝；引用计数变 2，空闲块不变
    free_before = kv.num_free()
    kv.fork("A", "A2")
    assert kv.table["A2"] == kv.table["A"] and all(kv.ref[b] == 2 for b in kv.table["A"])
    assert kv.num_free() == free_before and kv.copies == 0

    # 5) 写时复制：A2 往共享的尾块写，只复制尾块；前面写满的块继续共享
    k2, v2 = rng.normal(size=d), rng.normal(size=d)
    kv.append("A2", k2, v2)
    assert kv.copies == 1 and kv.table["A2"][:2] == kv.table["A"][:2]
    assert kv.table["A2"][2] != kv.table["A"][2]
    assert kv.ref[kv.table["A"][2]] == 1 and kv.ref[kv.table["A"][0]] == 2
    # A 的内容没被 A2 的写入污染；A2 = A 的历史 + 新 token
    assert np.array_equal(kv.gather("A")[0], dense_k)
    assert np.array_equal(kv.gather("A2")[0], np.vstack([dense_k, k2]))
    # A 再往自己的尾块写：ref 已经是 1，不再复制
    kv.append("A", rng.normal(size=d), rng.normal(size=d))
    assert kv.copies == 1

    # 6) 释放：A 释放后共享块的 ref 回到 1，只有 A 独占的尾块回到空闲表
    n_free = kv.num_free()
    kv.free("A")
    assert kv.num_free() == n_free + 1 and all(kv.ref[b] == 1 for b in kv.table["A2"])
    kv.free("A2")
    assert kv.num_free() == 12 and kv.ref.sum() == 0          # 全部归还，没有泄漏

    # 7) 块不够：分配失败不改任何状态，调度器可以抢占后重试
    kv.allocate("big", rng.normal(size=(40, d)), rng.normal(size=(40, d)))   # 10 块
    snapshot = (kv.num_free(), kv.ref.copy(), dict(kv.lens))
    try:
        kv.allocate("C", rng.normal(size=(9, d)), rng.normal(size=(9, d)))  # 要 3 块，只剩 2
        raise AssertionError("应该抛 OutOfBlocks")
    except OutOfBlocks:
        pass
    assert kv.num_free() == snapshot[0] and np.array_equal(kv.ref, snapshot[1]) and kv.lens == snapshot[2]

    # 8) 浪费上界：连续预分配到最大长度 vs 分页，每条序列最多浪费 B-1 个槽位
    lens = rng.integers(1, 200, 100)
    paged_slots = int(sum(-(-n // B) * B for n in lens))
    assert paged_slots - lens.sum() <= 100 * (B - 1)
    assert paged_slots < 100 * 200                             # 按最大长度预留要 20,000 个槽位
    # 9) 重名、形状不一致或写时复制空间不足，均不得改变已存在的序列与引用计数。
    pool = PagedKV(1, B, d)
    with np.testing.assert_raises(ValueError):
        pool.allocate("bad", pk[:1], pv[:0])
    pool.allocate("left", pk[:1], pv[:1])
    pool.fork("left", "right")
    with np.testing.assert_raises(ValueError):
        pool.allocate("left", pk[:0], pv[:0])
    with np.testing.assert_raises(ValueError):
        pool.fork("left", "right")
    with np.testing.assert_raises(ValueError):
        pool.append("right", pk[1], pv[1, :-1])
    with np.testing.assert_raises(OutOfBlocks):
        pool.append("right", pk[1], pv[1])
    assert pool.ref.tolist() == [2] and pool.lens == {"left": 1, "right": 1}
    pool.free("left")
    pool.append("right", pk[1], pv[1])
    assert np.array_equal(pool.gather("right")[0], pk[:2])
    pool.free("right")
    assert pool.num_free() == 1
    pool.allocate("empty", pk[:0], pv[:0])
    assert pool.gather("empty")[0].shape == (0, d)
    with np.testing.assert_raises(ValueError):
        pool.attend("empty", q)
    print("code-model-018 全部通过")
