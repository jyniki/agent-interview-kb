"""code-eng-009 LFU 缓存：get(key) 和 put(key, value) 都是 O(1)，淘汰访问次数最少的项，同频率时淘汰最久未用的。

结构：
- key → 节点（key、value、freq）；
- freq → 这个频率的节点组成的双向链表（OrderedDict 充当，表头最久未用、表尾最近使用）；
- min_freq：当前最小频率。访问一个节点时 freq + 1、移到新频率链表的表尾；
  如果它是 min_freq 链表里的最后一个，min_freq + 1。新插入的节点 freq = 1，min_freq 重置为 1。
  淘汰时从 freq_map[min_freq] 的表头删。min_freq 只会在“访问”时 +1、在“插入”时变成 1，所以不用扫描。

追问链的改法：
- 缓存污染：老热点的计数很大，访问模式变了也不降级。DecayLFU 每过 period 次操作把所有计数减半
  （懒执行：记一个全局“纪元”，节点被访问时按落后的纪元数右移计数），新热点能追上来；
- 新项总在 min_freq = 1，刚放进来就容易被下一个新项挤掉。

复杂度：get / put O(1)；DecayLFU 的减半懒执行，每次访问 O(1)；每个纪元第一次淘汰时补齐所有节点，O(n)，
每 period 次操作最多一次，period ≥ capacity 时均摊 O(1)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import Any, Hashable


class _Node:
    __slots__ = ("key", "value", "freq")

    def __init__(self, key, value):
        self.key, self.value, self.freq = key, value, 1


class LFUCache:
    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("capacity 不能为负")
        self.capacity = capacity
        self.nodes: dict = {}
        self.freq_map: "defaultdict[int, OrderedDict]" = defaultdict(OrderedDict)
        self.min_freq = 0

    def __len__(self) -> int:
        return len(self.nodes)

    def _touch(self, node: _Node) -> None:
        bucket = self.freq_map[node.freq]
        del bucket[node.key]
        if not bucket:
            del self.freq_map[node.freq]          # 空桶要删，否则 freq_map 越来越大
            if self.min_freq == node.freq:
                self.min_freq += 1
        node.freq += 1
        self.freq_map[node.freq][node.key] = node  # 新频率链表的表尾 = 这个频率里最近使用

    def get(self, key: Hashable, default: Any = None) -> Any:
        node = self.nodes.get(key)
        if node is None:
            return default
        self._touch(node)
        return node.value

    def put(self, key: Hashable, value: Any) -> None:
        if self.capacity == 0:
            return
        node = self.nodes.get(key)
        if node is not None:                       # 更新也算一次访问
            node.value = value
            self._touch(node)
            return
        if len(self.nodes) >= self.capacity:       # 先淘汰，再插入：新项 freq = 1，不能把自己淘汰掉
            self._evict()
        node = _Node(key, value)
        self.nodes[key] = node
        self.freq_map[1][key] = node
        self.min_freq = 1

    def _evict(self) -> None:
        bucket = self.freq_map[self.min_freq]
        key, _ = bucket.popitem(last=False)        # 同频率里最久未用的
        if not bucket:
            del self.freq_map[self.min_freq]
        del self.nodes[key]

    def freq(self, key) -> int:
        return self.nodes[key].freq

    def _check(self) -> None:
        assert len(self.nodes) <= self.capacity
        assert sum(len(b) for b in self.freq_map.values()) == len(self.nodes)
        assert all(b for b in self.freq_map.values())
        for f, b in self.freq_map.items():
            assert all(n.freq == f for n in b.values())
        if self.nodes:
            assert self.min_freq == min(self.freq_map)


class DecayLFU(LFUCache):
    """每 period 次操作，所有计数右移一位（减半，至少为 1）。懒执行：节点被访问或淘汰前补齐。"""

    def __init__(self, capacity: int, period: int):
        super().__init__(capacity)
        self.period, self.ops, self.epoch = period, 0, 0
        self.node_epoch: dict = {}

    def _tick(self) -> None:
        self.ops += 1
        if self.ops % self.period == 0:
            self.epoch += 1

    def _catch_up(self, node: _Node) -> None:
        lag = self.epoch - self.node_epoch[node.key]
        if lag:
            bucket = self.freq_map[node.freq]
            del bucket[node.key]
            if not bucket:
                del self.freq_map[node.freq]
            node.freq = max(1, node.freq >> lag)
            self.freq_map[node.freq][node.key] = node   # 放到表尾：衰减不改变“最近用过”的含义，这里简化
            self.node_epoch[node.key] = self.epoch

    def _refresh_all(self) -> None:
        """淘汰前把所有落后的节点补齐，再重算 min_freq。只在纪元变化后的第一次淘汰执行。"""
        if getattr(self, "_refreshed", -1) == self.epoch:
            return
        # 按原来的频率从小到大、桶内从旧到新处理，保持同频率内的先后顺序
        for f in sorted(self.freq_map):
            for node in list(self.freq_map.get(f, {}).values()):
                self._catch_up(node)
        self.min_freq = min(self.freq_map) if self.freq_map else 0
        self._refreshed = self.epoch

    def get(self, key, default=None):
        self._tick()
        node = self.nodes.get(key)
        if node is None:
            return default
        self._catch_up(node)
        self.min_freq = min(self.freq_map)
        self._touch(node)
        return node.value

    def put(self, key, value):
        self._tick()
        if self.capacity == 0:
            return
        node = self.nodes.get(key)
        if node is not None:
            self._catch_up(node)
            self.min_freq = min(self.freq_map)
            node.value = value
            self._touch(node)
            return
        if len(self.nodes) >= self.capacity:
            self._refresh_all()
            bucket = self.freq_map[self.min_freq]
            old, _ = bucket.popitem(last=False)
            if not bucket:
                del self.freq_map[self.min_freq]
            del self.nodes[old]
            del self.node_epoch[old]
        node = _Node(key, value)
        self.nodes[key] = node
        self.node_epoch[key] = self.epoch
        self.freq_map[1][key] = node
        self.min_freq = 1


if __name__ == "__main__":
    import random

    # 1) 基本语义（LeetCode 460 的例子）
    c = LFUCache(2)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) == 1                  # freq: 1→2, 2→1
    c.put(3, 3)                           # 淘汰 key 2（频率最低）
    assert c.get(2) is None and c.get(3) == 3
    c.put(4, 4)                           # 1、3 频率都是 2，1 更久没用 → 淘汰 1
    assert c.get(1) is None and c.get(3) == 3 and c.get(4) == 4
    c._check()

    # 2) 同频率淘汰最久未用的；get 也会刷新“最近使用”
    c = LFUCache(3)
    for k in "abc":
        c.put(k, k)
    c.get("a"); c.get("b"); c.get("c")    # 都是 2，a 最久
    c.put("d", "d")
    assert "a" not in c.nodes and set(c.nodes) == {"b", "c", "d"}

    # 3) put 已存在的 key：更新值、计数 +1，不淘汰任何项
    c = LFUCache(2)
    c.put("x", 1); c.put("y", 1); c.put("x", 2)
    assert len(c) == 2 and c.get("x") == 2 and c.freq("x") == 3
    # 4) 新项进来时先淘汰再插入：新项 freq = 1 但不会把自己淘汰；min_freq 重置为 1
    c.put("z", 1)
    assert "y" not in c.nodes and "z" in c.nodes and c.min_freq == 1
    # 5) min_freq 跟着访问上升：唯一的 freq=1 节点被访问后，min_freq 变成 2
    c = LFUCache(2)
    c.put("a", 1); c.get("a"); c.put("b", 1); c.get("b")
    assert c.min_freq == 2
    c._check()
    # 6) 容量 0：put 什么都不存，get 不报错；容量为负报错
    c = LFUCache(0)
    c.put(1, 1)
    assert c.get(1) is None and len(c) == 0
    try:
        LFUCache(-1)
        raise AssertionError
    except ValueError:
        pass
    # 7) 缓存 None 值：用 default 区分“未命中”和“值是 None”
    c = LFUCache(1)
    c.put("n", None)
    miss = object()
    assert c.get("n", miss) is None and c.get("m", miss) is miss
    # 8) 空桶要删：反复访问一个 key，freq_map 里只剩一个桶
    c = LFUCache(1)
    c.put("k", 0)
    for _ in range(100):
        c.get("k")
    assert list(c.freq_map) == [101]

    # 9) 和暴力实现对拍：每次淘汰 (freq, 最近一次访问时间) 最小的
    for seed in range(5):
        rng = random.Random(seed)
        cap = rng.randint(1, 5)
        c = LFUCache(cap)
        ref, t = {}, 0                    # key → [value, freq, last_used]
        for _ in range(3000):
            k = rng.randrange(10)
            t += 1
            if rng.random() < 0.5:
                got = c.get(k)
                if k in ref:
                    ref[k][1] += 1; ref[k][2] = t
                    assert got == ref[k][0]
                else:
                    assert got is None
            else:
                v = rng.random()
                c.put(k, v)
                if k in ref:
                    ref[k][0] = v; ref[k][1] += 1; ref[k][2] = t
                else:
                    if len(ref) >= cap:
                        victim = min(ref, key=lambda x: (ref[x][1], ref[x][2]))
                        del ref[victim]
                    ref[k] = [v, 1, t]
            assert set(ref) == set(c.nodes)
        c._check()

    # 10) O(1)：淘汰不扫描。用一个不允许迭代的桶验证：淘汰只碰 min_freq 那一个桶的表头
    c = LFUCache(1000)
    for i in range(1000):
        c.put(i, i)
        for _ in range(i % 7):
            c.get(i)
    touched = []
    class Spy(defaultdict):
        def __getitem__(self, k):
            touched.append(k)
            return super().__getitem__(k)
    spy = Spy(OrderedDict); spy.update(c.freq_map); c.freq_map = spy
    c.put("new", 0)
    assert touched == [1, 1] and 0 not in c.nodes      # 只访问 freq=1 的桶：淘汰一次、插入一次

    # 11) 缓存污染：老热点计数很大，访问模式变了也不降级
    def pollution(cache):
        for _ in range(1000):
            cache.get("old") if "old" in cache.nodes else cache.put("old", 0)
        hits = 0
        for i in range(3000):                 # 访问模式变了：新热点 n0、n1、n2 轮流访问，正好占满 3 个位置
            k = f"n{i % 3}"
            if cache.get(k) is not None:
                hits += 1
            else:
                cache.put(k, 1)
        return hits

    plain = LFUCache(3)
    hits_plain = pollution(plain)
    assert "old" in plain.nodes               # 老热点霸占一个位置，再也不访问也不会被淘汰
    decay = DecayLFU(3, period=100)
    hits_decay = pollution(decay)
    assert "old" not in decay.nodes           # 计数每 100 次操作减半，老热点降级后被淘汰
    assert hits_plain == 0                    # 剩 2 个位置给 3 个轮流访问的 key：每次都没命中
    assert hits_decay > 2000
    decay._check()
    # 衰减版本在不触发衰减时语义和 LFU 一样
    d = DecayLFU(2, period=10 ** 9)
    d.put(1, 1); d.put(2, 2); d.get(1); d.put(3, 3)
    assert d.get(2) is None and d.get(1) == 1 and d.get(3) == 3
