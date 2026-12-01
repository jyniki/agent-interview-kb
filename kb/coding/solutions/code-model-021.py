"""code-model-021 手写 MLA 的 KV 压缩：下投影到潜向量、只缓存潜向量和解耦 RoPE 键、用时上投影，以及吸收技巧。

题目：隐藏状态 H (T, d)，n_h 个头，头维 d_h，潜向量维 d_c，RoPE 维 d_R。
- c_t = W_DKV h_t (d_c,)：只缓存它。
- k^C_{t,i} = W_UK,i c_t、v_{t,i} = W_UV,i c_t：每个头的 K、V，用时再算。
- 解耦 RoPE：q^R_{t,i} = RoPE(W_QR,i h_t) (d_R,)，k^R_t = RoPE(W_KR h_t) (d_R,)，所有头共享，也要缓存。
- 打分 s_{t,j,i} = (q^C_{t,i}·k^C_{j,i} + q^R_{t,i}·k^R_j) / sqrt(d_h + d_R)，因果 softmax，输出 o = W_O [o_1; ...; o_nh]。
- 吸收：q^C·(W_UK c) = (W_UKᵀ q^C)·c，打分直接和缓存的 c 点积；W_UV 并进 W_O，不展开 V。

记号和数字与 kb/tracks/inference/01-kv-cache-memory 第 4.3、4.4 节一致：
DeepSeek-V2 是 60 层、128 头、d_c = 512、d_R = 64、d_h = 128，每 token 缓存 60 × (512 + 64) × 2 B = 69,120 B。
为了简洁，查询侧不做低秩压缩（DeepSeek-V2 的 q_lora_rank 只省训练激活，不影响 KV Cache）。

复杂度：每 token 缓存 d_c + d_R 个元素；吸收后 decode 每步打分 O(n_h·T·(d_c + d_R))，不需要展开 (n_h, T, d_h) 的 K、V。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def rope(x, pos, base=10000.0):
    """x (..., T, r)，r 为偶数；相邻两维一组旋转。"""
    r = x.shape[-1]
    theta = base ** (-np.arange(0, r, 2) / r)            # (r/2,)
    ang = pos[:, None] * theta[None, :]                   # (T, r/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def init(rng, d, n_h, d_h, d_c, d_R):
    s = 1 / np.sqrt(d)
    return {
        "W_DKV": rng.normal(size=(d, d_c)) * s,           # 下投影
        "W_UK": rng.normal(size=(n_h, d_c, d_h)) / np.sqrt(d_c),
        "W_UV": rng.normal(size=(n_h, d_c, d_h)) / np.sqrt(d_c),
        "W_Q": rng.normal(size=(n_h, d, d_h)) * s,        # 不带位置的查询
        "W_QR": rng.normal(size=(n_h, d, d_R)) * s,       # 每个头一份 RoPE 查询
        "W_KR": rng.normal(size=(d, d_R)) * s,            # 所有头共享的 RoPE 键
        "W_O": rng.normal(size=(n_h, d_h, d)) / np.sqrt(n_h * d_h),
    }


def softmax_causal(s, q_pos, k_pos):
    s = np.where(k_pos[None, :] <= q_pos[:, None], s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(-1, keepdims=True)


def mla_naive(H, P):
    """展开成多头 K、V 再做注意力（训练时的写法）。H (T, d) → (T, d)。"""
    T = H.shape[0]
    pos = np.arange(T, dtype=float)
    C = H @ P["W_DKV"]                                    # (T, d_c)
    K = np.einsum("tc,hck->htk", C, P["W_UK"])            # (n_h, T, d_h)
    V = np.einsum("tc,hck->htk", C, P["W_UV"])
    kR = rope(H @ P["W_KR"], pos)                         # (T, d_R)
    q = np.einsum("td,hdk->htk", H, P["W_Q"])             # (n_h, T, d_h)
    qR = rope(np.einsum("td,hdr->htr", H, P["W_QR"]), pos)
    scale = 1 / np.sqrt(q.shape[-1] + qR.shape[-1])
    s = (q @ K.transpose(0, 2, 1) + qR @ kR.T) * scale    # (n_h, T, T)
    a = softmax_causal(s, pos, pos)
    o = a @ V                                             # (n_h, T, d_h)
    return np.einsum("htk,hkd->td", o, P["W_O"])


def absorb(P):
    """预先合并：W_O 吸收 W_UV，得到每个头 (d_c, d) 的矩阵。W_UK 在查询侧按头乘上去。"""
    return np.einsum("hck,hkd->hcd", P["W_UV"], P["W_O"])


class MLACache:
    """decode：每 token 只存 c (d_c,) 和已旋转的 k^R (d_R,)。"""

    def __init__(self):
        self.C, self.KR = [], []

    def step(self, h, t, P, W_OV):
        c = h @ P["W_DKV"]
        kR = rope((h @ P["W_KR"])[None], np.array([float(t)]))[0]
        self.C.append(c); self.KR.append(kR)
        C, KR = np.stack(self.C), np.stack(self.KR)       # (t+1, d_c)、(t+1, d_R)
        q = np.einsum("d,hdk->hk", h, P["W_Q"])           # (n_h, d_h)
        qR = rope(np.einsum("d,hdr->hr", h, P["W_QR"])[:, None], np.array([float(t)]))[:, 0]
        q_lat = np.einsum("hck,hk->hc", P["W_UK"], q)     # 吸收 W_UK：查询投到 d_c 维
        scale = 1 / np.sqrt(q.shape[-1] + qR.shape[-1])
        s = (q_lat @ C.T + qR @ KR.T) * scale             # (n_h, t+1)，没有展开 K
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s); a /= a.sum(-1, keepdims=True)
        ctx = a @ C                                       # (n_h, d_c)：在潜空间加权求和
        return np.einsum("hc,hcd->d", ctx, W_OV)          # W_UV 已并进 W_O


def kv_bytes_per_token(layers, d_c, d_R, bytes_per=2):
    return layers * (d_c + d_R) * bytes_per


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    T, d, n_h, d_h, d_c, d_R = 9, 64, 4, 16, 24, 8
    P = init(rng, d, n_h, d_h, d_c, d_R)
    H = rng.normal(size=(T, d))

    # 1) 吸收前后打分相等：q·(W_UK c) = (W_UKᵀ q)·c
    C = H @ P["W_DKV"]
    q = np.einsum("td,hdk->htk", H, P["W_Q"])
    K = np.einsum("tc,hck->htk", C, P["W_UK"])
    q_lat = np.einsum("hck,htk->htc", P["W_UK"], q)
    assert np.allclose(q @ K.transpose(0, 2, 1), q_lat @ C.T)

    # 2) 只缓存 (c, k^R) 的 decode 循环，和展开多头 K、V 的整段因果前向逐位置一致
    ref = mla_naive(H, P)
    W_OV = absorb(P)
    cache = MLACache()
    out = np.stack([cache.step(H[t], t, P, W_OV) for t in range(T)])
    assert np.allclose(out, ref, atol=1e-10)
    # 缓存里每 token 只有 d_c + d_R 个数，远少于 MHA 的 2·n_h·d_h
    assert np.stack(cache.C).shape == (T, d_c) and np.stack(cache.KR).shape == (T, d_R)
    assert d_c + d_R < 2 * n_h * d_h

    # 3) 输出侧吸收：Σ_j a_j W_UV c_j = W_UV Σ_j a_j c_j，再和 W_O 合成一个 (d_c, d) 矩阵
    a = rng.dirichlet(np.ones(T), size=n_h)               # (n_h, T)
    V = np.einsum("tc,hck->htk", C, P["W_UV"])
    o_naive = np.einsum("hk,hkd->d", np.einsum("ht,htk->hk", a, V), P["W_O"])
    o_abs = np.einsum("hc,hcd->d", a @ C, W_OV)
    assert np.allclose(o_naive, o_abs)

    # 4) RoPE 直接加在 k^C 上就吸收不了：k_j = R(j) W_UK c_j，R(j) 随键位置变
    pos = np.arange(T, dtype=float)
    K_rot = rope(K, pos)
    s_rot = q @ K_rot.transpose(0, 2, 1)
    assert not np.allclose(s_rot, q_lat @ C.T)
    # 解耦后位置信息只在 q^R·k^R 上：整体平移位置，这一项不变（只依赖相对距离）
    kR0 = rope(H @ P["W_KR"], pos)
    qR0 = rope(np.einsum("td,hdr->htr", H, P["W_QR"]), pos)
    kR5 = rope(H @ P["W_KR"], pos + 5)
    qR5 = rope(np.einsum("td,hdr->htr", H, P["W_QR"]), pos + 5)
    assert np.allclose(qR0 @ kR0.T, qR5 @ kR5.T)

    # 5) DeepSeek-V2 的每 token KV（和 inference/01 第 4.4 节一致）
    mla = kv_bytes_per_token(60, 512, 64)
    mha = 2 * 128 * 128 * 60 * 2
    assert mla == 69_120 and mha == 3_932_160
    assert round(576 / 32_768 * 100, 1) == 1.8            # 约为 MHA 的 1.8%
    assert (512 + 64) / 128 == 4.5                        # 每层 4.5 d_h，相当于 2.25 组 GQA

    # 6) 错误示范：按 config 的 num_key_value_heads = 128 套 GQA 公式，K 按 128+64 维、V 按 128 维展开
    wrong = 60 * 128 * (128 + 64 + 128) * 2
    assert round(wrong / mla) == 71                       # 高估约 71 倍
    print("code-model-021 全部通过")
