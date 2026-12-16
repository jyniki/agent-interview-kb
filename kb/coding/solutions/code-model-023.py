"""code-model-023 手写数值安全的 softmax、log-softmax 和从 logits 计算 KL 散度。

题目：输入 logits (..., V)。
- softmax(z)、log_softmax(z)：logits 在 1e4 量级时也不溢出。
- kl_from_logits(z_p, z_q)：KL(p ‖ q) = Σ p (log p − log q)，p = softmax(z_p)，q = softmax(z_q)。
- kl_probs(p, q)：直接给概率时，p = 0 的项按 0 log 0 = 0 处理；p > 0 而 q = 0 时 KL 为 +inf。

做法（softmax 减最大值见 kb/domains/foundations/llm-foundations 第 10 节；KL 在 RL 里的估计见 kb/domains/training/rl-basics 第 6.2 节）：
- softmax(z) = softmax(z − max z)，平移不改结果，exp 的参数都 ≤ 0，不会上溢。
- logsumexp(z) = m + log Σ exp(z − m)，m = max z。log_softmax = z − logsumexp(z)，不先算 softmax 再取 log，
  否则很小的概率下溢成 0，log 0 = −inf。
- 从 logits 算 KL 全程用 log_softmax，不经过概率再取 log。
- KL 不对称：KL(p ‖ q) 惩罚 p 有而 q 没有的质量（前向，覆盖所有模式），KL(q ‖ p) 反之（反向，抓主要模式）。

复杂度：O(V)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def logsumexp(z, axis=-1):
    m = z.max(axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)                  # 整行 −inf 时避免 −inf − (−inf)
    return (m + np.log(np.exp(z - m).sum(axis, keepdims=True))).squeeze(axis)


def softmax(z, axis=-1):
    return np.exp(log_softmax(z, axis))


def log_softmax(z, axis=-1):
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis, keepdims=True)
    if not np.isfinite(m).all():
        raise ValueError("每行至少应有一个合法候选，不能包含 NaN 或正无穷")
    shifted = z - m
    return shifted - np.log(np.exp(shifted).sum(axis, keepdims=True))


def kl_from_logits(z_p, z_q, axis=-1):
    lp, lq = log_softmax(z_p, axis), log_softmax(z_q, axis)
    support = np.isfinite(lp)
    # p 的有限 logit 可能在 exp 后下溢为零，先识别 q 缺失的支撑点。
    missing = support & np.isneginf(lq)
    delta = np.where(support, lp, 0.) - np.where(support & ~missing, lq, 0.)
    finite_terms = np.exp(lp) * delta
    return np.where(missing, np.inf, finite_terms).sum(axis)


def kl_probs(p, q, axis=-1):
    """0·log(0/q) = 0；p > 0 且 q = 0 时为 +inf。"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    return terms.sum(axis)


def naive_softmax(z):
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def naive_kl(z_p, z_q):
    p, q = naive_softmax(z_p), naive_softmax(z_q)
    return (p * np.log(p / q)).sum(-1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # 1) 小 logits：和朴素实现一致
    z = rng.normal(size=(4, 10))
    z2 = rng.normal(size=(4, 10))
    assert np.allclose(softmax(z), naive_softmax(z))
    assert np.allclose(log_softmax(z), np.log(naive_softmax(z)))
    assert np.allclose(logsumexp(z), np.log(np.exp(z).sum(-1)))
    assert np.allclose(kl_from_logits(z, z2), naive_kl(z, z2))

    # 2) 大 logits：朴素实现 exp 溢出成 inf、得到 nan；安全版本有限且正确
    big = np.array([[1000.0, 999.0, 0.0], [-1000.0, -1001.0, -2000.0]])
    with np.errstate(over="ignore", invalid="ignore"):
        assert np.isnan(naive_softmax(big[:1])).any()
    p = softmax(big)
    assert np.isfinite(p).all() and np.allclose(p.sum(-1), 1)
    e = 1 / (1 + np.exp(-1.0))
    assert np.allclose(p[0, :2], [e, 1 - e]) and np.allclose(p, softmax(big - 1000))
    assert np.isfinite(logsumexp(big)).all()
    assert np.isclose(logsumexp(big)[0], 1000 + np.log(1 + np.exp(-1.0)))

    # 3) log_softmax 不经过 softmax 再取 log：概率下溢为 0 的项仍有有限的 log 概率
    zz = np.array([0.0, -800.0])
    with np.errstate(divide="ignore"):
        assert np.isneginf(np.log(softmax(zz))[1])         # 先 softmax 再 log：−inf
    assert np.isclose(log_softmax(zz)[1], -800.0)          # 直接算：−800

    # 4) 平移不变：logits 整体加常数，softmax 和 KL 都不变
    assert np.allclose(softmax(z + 50), softmax(z))
    assert np.allclose(kl_from_logits(z + 3, z2 - 7), kl_from_logits(z, z2))
    # 大 logits 的 KL 也有限，且等于平移回小尺度后的结果
    assert np.isfinite(kl_from_logits(z * 1e3, z2 * 1e3)).all()
    assert np.allclose(kl_from_logits(z * 50 + 1e4, z2), kl_from_logits(z * 50, z2))

    # 5) 性质：KL ≥ 0，p = q 时为 0
    assert (kl_from_logits(z, z2) >= 0).all()
    assert np.allclose(kl_from_logits(z, z), 0)

    # 6) 零概率：p 的 0 项不贡献；p > 0 而 q = 0 时 KL = inf
    p0 = np.array([0.5, 0.5, 0.0])
    q0 = np.array([0.4, 0.4, 0.2])
    assert np.isclose(kl_probs(p0, q0), np.log(0.5 / 0.4))
    assert np.isinf(kl_probs(q0, p0))
    assert np.isfinite(kl_probs(p0, q0))

    # 7) 不对称：p 是两个峰、中间几乎为 0；用单峰的 q 去近似它
    p = np.array([0.5, 1e-4, 0.5 - 1e-4])
    cover = np.array([0.3, 0.4, 0.3])                      # 铺开，盖住两个峰，也把质量放在了中间
    peaked = np.array([0.98, 0.01, 0.01])                  # 只抓一个峰
    assert not np.isclose(kl_probs(p, cover), kl_probs(cover, p))
    #   前向 KL(p‖q)：p 有质量而 q 小的地方罚得重，偏爱覆盖所有峰的 q（mean-seeking）
    assert kl_probs(p, cover) < kl_probs(p, peaked)
    #   反向 KL(q‖p)：q 有质量而 p 几乎为 0 的地方罚得重，偏爱只抓一个峰的 q（mode-seeking）
    assert kl_probs(peaked, p) < kl_probs(cover, p)

    # 8) 整行被屏蔽为 −inf 的 logsumexp 不产生 nan（只得到 −inf）
    with np.errstate(divide="ignore"):
        lse = logsumexp(np.full((1, 3), -np.inf))
    assert np.isneginf(lse).all()
    print("code-model-023 全部通过")

    with np.errstate(invalid="raise", divide="raise"):
        masked = np.array([0., -np.inf])
        assert kl_from_logits(masked, masked) == 0.
        assert np.isposinf(kl_from_logits(np.array([0., -1000.]), masked))
        assert np.isclose(kl_from_logits(masked, np.array([0., 0.])), np.log(2))
        with np.testing.assert_raises(ValueError):
            softmax(np.full(3, -np.inf))
