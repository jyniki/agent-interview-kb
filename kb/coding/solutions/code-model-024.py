"""code-model-024 手写按全局范数裁剪梯度，并和逐张量裁剪、按值裁剪对比。

题目：输入一组梯度张量 grads（list of ndarray，形状各不相同）和 max_norm。
- clip_by_global_norm(grads, max_norm, eps)：把所有张量当成一个长向量算 L2 范数 N，
  每个张量乘同一个系数 s = min(1, max_norm / (N + eps))，返回裁剪后的梯度和裁剪前的 N。
- clip_per_tensor：每个张量各自按自己的范数裁剪。
- clip_by_value：每个元素截到 [−c, c]。

做法（混合精度下“先除回 loss scale 再裁剪”见 kb/domains/training/training-systems 第 6.3 节）：
- N = sqrt(Σ_t ||g_t||²)，先在每个张量上求平方和，再加起来开方；不要把每个张量的范数直接相加。
- 所有张量乘同一个 s，整体梯度方向不变，只缩短长度；裁剪后 ||g|| = min(N, max_norm·N/(N+eps)) ≤ max_norm。
- 逐张量裁剪改变了各张量之间的相对大小，整体方向变了；按值裁剪连单个张量内部的方向都会变。
- 有 inf 或 nan 时 N 不是有限值，应当跳过这一步，而不是乘一个 nan 的系数。
- 分布式时每卡只有部分梯度：各卡先算本地平方和，all-reduce 求和后再开方。

复杂度：O(参数总数)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def global_norm(grads):
    return float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads)))


def clip_by_global_norm(grads, max_norm, eps=1e-6):
    if not (np.isfinite(max_norm) and max_norm >= 0 and np.isfinite(eps) and eps >= 0):
        raise ValueError("max_norm 和 eps 应为有限非负数")
    n = global_norm(grads)
    if not np.isfinite(n):
        return None, n                                    # 调用方跳过这一步更新
    s = 1.0 if n == 0 else min(1.0, max_norm / (n + eps))
    return [g * s for g in grads], n


def clip_per_tensor(grads, max_norm, eps=1e-6):
    return [g * min(1.0, max_norm / (np.linalg.norm(g) + eps)) for g in grads]


def clip_by_value(grads, c):
    return [np.clip(g, -c, c) for g in grads]


def flat(grads):
    return np.concatenate([g.ravel() for g in grads])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # 一大一小两层：第一层梯度大得多
    grads = [rng.normal(size=(16, 8)) * 5.0, rng.normal(size=(8,)) * 0.1, rng.normal(size=(4, 4, 2))]
    max_norm = 1.0

    # 1) 全局范数 = 拼成一个向量后的 L2 范数，不是各张量范数之和
    n = global_norm(grads)
    assert np.isclose(n, np.linalg.norm(flat(grads)))
    assert n < sum(np.linalg.norm(g) for g in grads)

    # 2) 裁剪后范数 ≤ max_norm，方向不变（余弦为 1，且是正的倍数）
    clipped, n0 = clip_by_global_norm(grads, max_norm)
    assert n0 == n and n > max_norm
    assert global_norm(clipped) <= max_norm
    assert np.isclose(global_norm(clipped), max_norm, rtol=1e-5)
    assert np.isclose(cos(flat(clipped), flat(grads)), 1.0)
    ratios = [c / g for c, g in zip(clipped, grads)]
    assert all(np.allclose(r, ratios[0].ravel()[0]) for r in ratios)   # 所有张量同一个系数
    assert 0 < ratios[0].ravel()[0] < 1

    # 3) 范数没超阈值时原样返回
    small = [g * 1e-3 for g in grads]
    out, _ = clip_by_global_norm(small, max_norm)
    assert all(np.array_equal(a, b) for a, b in zip(out, small))

    # 4) 逐张量裁剪：每个张量都 ≤ max_norm，但总范数可以超过 max_norm，整体方向也变了
    pt = clip_per_tensor(grads, max_norm)
    assert all(np.linalg.norm(g) <= max_norm + 1e-9 for g in pt)
    assert global_norm(pt) > max_norm
    assert cos(flat(pt), flat(grads)) < 0.99
    #    小梯度的那一层相对被放大了：它在总梯度里的占比变大
    share = lambda gs: np.linalg.norm(gs[1]) / global_norm(gs)
    assert share(pt) > share(grads) * 2

    # 5) 按值裁剪：单个张量内部的方向也变了，范数没有保证
    cv = clip_by_value(grads, 0.5)
    assert cos(flat(cv), flat(grads)) < 0.99
    assert np.abs(flat(cv)).max() <= 0.5
    assert cos(cv[0].ravel(), grads[0].ravel()) < 0.99

    # 6) 线性：梯度整体放大 k 倍，裁剪结果不变（只要超过阈值）
    big, _ = clip_by_global_norm([g * 100 for g in grads], max_norm)
    assert all(np.allclose(a, b, rtol=1e-4) for a, b in zip(big, clipped))

    # 7) 分布式：每卡只有一部分张量，本地平方和 all-reduce 后再开方，和单机一致
    local_sq = [sum(float((g ** 2).sum()) for g in grads[:2]), float((grads[2] ** 2).sum())]
    assert np.isclose(np.sqrt(sum(local_sq)), n)
    assert not np.isclose(sum(np.sqrt(x) for x in local_sq), n)      # 各卡范数直接相加是错的

    # 8) 出现 inf/nan：返回 None，调用方跳过这一步
    bad = [g.copy() for g in grads]
    bad[1][0] = np.inf
    out, nb = clip_by_global_norm(bad, max_norm)
    assert out is None and not np.isfinite(nb)

    # 9) loss scaling 下要先除回 scale 再裁剪：否则范数被放大 S 倍，对真实梯度的阈值缩成 max_norm/S，裁得过小
    S = 1024.0
    scaled = [g * S for g in grads]
    wrong, _ = clip_by_global_norm(scaled, max_norm)
    wrong = [g / S for g in wrong]                        # 裁剪后才除回
    assert global_norm(wrong) < max_norm / S * 1.01       # 被裁得过小
    right, _ = clip_by_global_norm([g / S for g in scaled], max_norm)
    assert np.isclose(global_norm(right), max_norm, rtol=1e-5)
    print("code-model-024 全部通过")

    zero, n0 = clip_by_global_norm([np.zeros(3)], 1., eps=0)
    assert n0 == 0 and not zero[0].any()
    with np.testing.assert_raises(ValueError):
        clip_by_global_norm(grads, -1)
