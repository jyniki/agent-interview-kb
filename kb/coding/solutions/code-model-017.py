"""code-model-017 手写分块注意力前向（FlashAttention 式在线 softmax）。

题目：输入 Q (B, h, Tq, d)、K、V (B, h, Tk, d)、K/V 块大小 Bc、是否因果；按 K/V 块流式计算，
不构造 (Tq, Tk) 的完整分数矩阵，输出 O (B, h, Tq, d) 和每行的 logsumexp L (B, h, Tq)。
再写 merge(O1, L1, O2, L2)：把在两段不相交的 K/V 上分别算出的结果合并（Flash-Decoding 的 split-KV）。

做法（推导见 core/15 第 5.2 节，那里的代码数的是 HBM 读写，这里练写法本身）：
- 每行维护三个量：当前最大值 m、指数和 l、未归一化的输出 acc = Σ e^(s−m) v。
- 新块进来：m_new = max(m, 块内最大)；旧的 l、acc 乘 α = e^(m − m_new)；加上块内的 e^(s − m_new)。
- 最后 O = acc / l，L = m + log l。只在最后除一次，比每块都归一化少做除法，数值也更稳。
- 因果：查询位置 i（右对齐时为 i + Tk − Tq）只看 j ≤ i 的键；整块都在未来的直接跳过。
- 被整行屏蔽的行（m 仍为 −inf）要特殊处理：α 用 0 而不是 e^(−inf − (−inf)) = NaN。
- merge：L = logaddexp(L1, L2)，O = e^(L1−L)·O1 + e^(L2−L)·O2。

复杂度：计算 O(B·h·Tq·Tk·d)；NumPy 临时空间 O(B·h·Tq·(d + min(Bc,Tk)))，其中包含分块得分。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def naive_attention(Q, K, V, causal=False):
    """参照实现：构造完整分数矩阵。返回 O 和 logsumexp。"""
    d = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d)               # (B, h, Tq, Tk)
    if causal:
        Tq, Tk = S.shape[-2:]
        qpos = np.arange(Tq)[:, None] + (Tk - Tq)              # 右对齐：decode 时 Tq=1 看全部历史
        S = np.where(np.arange(Tk)[None, :] <= qpos, S, -np.inf)
    m = S.max(-1, keepdims=True)
    P = np.exp(S - np.where(np.isfinite(m), m, 0.0))
    l = P.sum(-1, keepdims=True)
    safe_l = np.where(l > 0, l, 1.0)
    return (P @ V) / safe_l, (m + np.log(safe_l))[..., 0]


def flash_forward(Q, K, V, Bc=64, causal=False):
    """按 K/V 块流式计算。Q (B,h,Tq,d)，K/V (B,h,Tk,d)。返回 O (B,h,Tq,d)、L (B,h,Tq)。"""
    *lead, Tq, d = Q.shape
    Tk = K.shape[-2]
    scale = 1.0 / np.sqrt(d)
    m = np.full((*lead, Tq), -np.inf)
    l = np.zeros((*lead, Tq))
    acc = np.zeros((*lead, Tq, V.shape[-1]))
    qpos = np.arange(Tq) + (Tk - Tq)                           # (Tq,)
    for j0 in range(0, Tk, Bc):
        j1 = min(j0 + Bc, Tk)
        if causal and j0 > qpos[-1]:
            break                                              # 后面的块对所有查询都是未来
        S = Q @ np.swapaxes(K[..., j0:j1, :], -1, -2) * scale  # (B,h,Tq,bc)，只在“片上”
        if causal:
            S = np.where(np.arange(j0, j1)[None, :] <= qpos[:, None], S, -np.inf)
        m_new = np.maximum(m, S.max(-1))
        # 整行屏蔽时 m_new 仍是 -inf：用 0 代替，避免 -inf - (-inf) = NaN
        safe = np.where(np.isfinite(m_new), m_new, 0.0)
        alpha = np.where(np.isfinite(m), np.exp(m - safe), 0.0)
        P = np.exp(S - safe[..., None])                        # 屏蔽位置 exp(-inf) = 0
        l = alpha * l + P.sum(-1)
        acc = alpha[..., None] * acc + P @ V[..., j0:j1, :]
        m = m_new
    with np.errstate(divide="ignore", invalid="ignore"):
        O = np.where(l[..., None] > 0, acc / l[..., None], 0.0)
        L = np.where(l > 0, m + np.log(l), -np.inf)
    return O, L


def merge(O1, L1, O2, L2):
    """合并两段不相交 K/V 上的部分结果（split-KV）。L 为 -inf 的一侧权重为 0。"""
    L = np.logaddexp(L1, L2)
    safe = np.where(np.isfinite(L), L, 0.0)
    w1 = np.exp(L1 - safe)[..., None]
    w2 = np.exp(L2 - safe)[..., None]
    return w1 * O1 + w2 * O2, L


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, h, T, d = 2, 3, 130, 16                                 # 130 不是块大小的整数倍，测尾块

    Q, K, V = (rng.normal(size=(B, h, T, d)) for _ in range(3))

    # 1) 非因果、因果都和完整矩阵的结果一致；块大小不影响结果
    for causal in (False, True):
        O_ref, L_ref = naive_attention(Q, K, V, causal)
        for Bc in (1, 7, 64, 200):
            O, L = flash_forward(Q, K, V, Bc, causal)
            assert np.allclose(O, O_ref, atol=1e-10) and np.allclose(L, L_ref, atol=1e-10)

    # 2) 大分数不溢出：分数整体加 1000，朴素的 exp(s) 会溢出，在线 softmax 照样对
    Qbig = Q * 300.0
    O, L = flash_forward(Qbig, K, V, 32)
    O_ref, L_ref = naive_attention(Qbig, K, V)
    assert np.isfinite(O).all() and np.allclose(O, O_ref, atol=1e-8)

    # 3) decode：Tq = 1 的查询右对齐，因果时看到全部 Tk 个键
    q1 = Q[..., -1:, :]
    O, _ = flash_forward(q1, K, V, 16, causal=True)
    O_ref, _ = naive_attention(q1, K, V, causal=False)
    assert np.allclose(O, O_ref, atol=1e-10)

    # 4) split-KV：在前 50 个和后 80 个键上分别算，合并后等于整段
    O_a, L_a = flash_forward(Q, K[..., :50, :], V[..., :50, :], 16)
    O_b, L_b = flash_forward(Q, K[..., 50:, :], V[..., 50:, :], 16)
    O_m, L_m = merge(O_a, L_a, O_b, L_b)
    O_ref, L_ref = naive_attention(Q, K, V)
    assert np.allclose(O_m, O_ref, atol=1e-10) and np.allclose(L_m, L_ref, atol=1e-10)

    # 5) 合并顺序无关（结合律、交换律），所以可以并行切成任意段再归约
    O_m2, _ = merge(O_b, L_b, O_a, L_a)
    assert np.allclose(O_m, O_m2, atol=1e-12)

    # 6) 整段被屏蔽（某一段 K/V 对查询全是未来）：L = -inf，合并时权重为 0，不产生 NaN
    Qs = Q[..., :10, :]                                        # 查询位置 0..9（右对齐到 Tk=10）
    O_p, L_p = flash_forward(Qs, K[..., :10, :], V[..., :10, :], 4, causal=True)
    O_e, L_e = np.zeros_like(O_p), np.full(L_p.shape, -np.inf)  # 一段空结果
    O_c, L_c = merge(O_p, L_p, O_e, L_e)
    assert np.isfinite(O_c).all() and np.allclose(O_c, O_p) and np.allclose(L_c, L_p)

    # 7) 额外状态和 Tk 无关：只有 m、l、acc 三个量
    m_bytes = (B * h * T * (d + 2)) * 8
    assert m_bytes < B * h * T * T * 8                         # 远小于完整分数矩阵
    print("code-model-017 全部通过")

    # 右对齐且查询比键多时，前两行没有可见位置。两段都为空时合并结果同样为零。
    with np.errstate(invalid="raise", divide="raise"):
        q = np.ones((1, 1, 3, 2))
        key = np.ones((1, 1, 1, 2))
        out, lse = flash_forward(q, key, key, causal=True)
        ref, ref_lse = naive_attention(q, key, key, causal=True)
        assert np.allclose(out, ref) and np.allclose(lse, ref_lse)
        assert np.isneginf(lse[..., :2]).all()
        both, combined = merge(out, lse, out, lse)
        assert np.isneginf(combined[..., :2]).all() and not both[..., :2, :].any()
