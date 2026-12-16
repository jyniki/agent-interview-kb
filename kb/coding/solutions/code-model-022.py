"""code-model-022 手写完整的 GQA 注意力前向：Q/K/V 投影、分组、因果 mask、softmax、输出投影。

题目：输入 x (B, T, d)，n_h 个查询头、n_kv 个 KV 头，头维 d_h = d / n_h。
权重 W_q (d, n_h·d_h)、W_k (d, n_kv·d_h)、W_v (d, n_kv·d_h)、W_o (n_h·d_h, d)。输出 (B, T, d)。

做法（原理见 kb/domains/foundations/llm-foundations 第 3.5、3.6 节，KV 头复制见 code-model-012）：
- 投影后 reshape 成 (B, T, n, d_h) 再转置成 (B, n, T, d_h)。
- 分组：每个 KV 头服务连续的 rep = n_h / n_kv 个查询头。把 Q reshape 成 (B, n_kv, rep, T, d_h)，
  直接和 (B, n_kv, T, d_h) 的 K 广播相乘，不复制 K、V。
- 打分除以 sqrt(d_h)，因果 mask 挡住 j > i，softmax 先减最大值。
- 头拼回 (B, T, n_h·d_h)，乘 W_o。
- n_kv = n_h 是 MHA，n_kv = 1 是 MQA。

复杂度：计算 O(B·n_h·T²·d_h + B·T·d²)；KV 只有 n_kv 个头，比 MHA 少 rep 倍。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def softmax(s):
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(-1, keepdims=True)


def causal_mask(T):
    return np.triu(np.ones((T, T), bool), 1)              # True 是要挡掉的未来位置


def split_heads(y, n, d_h):
    B, T, _ = y.shape
    return y.reshape(B, T, n, d_h).transpose(0, 2, 1, 3)  # (B, n, T, d_h)


def gqa_forward(x, W_q, W_k, W_v, W_o, n_h, n_kv, causal=True):
    """分组计算：不复制 K、V。"""
    B, T, d = x.shape
    assert n_h % n_kv == 0
    d_h, rep = W_q.shape[1] // n_h, n_h // n_kv
    q = split_heads(x @ W_q, n_h, d_h).reshape(B, n_kv, rep, T, d_h)
    k = split_heads(x @ W_k, n_kv, d_h)                   # (B, n_kv, T, d_h)
    v = split_heads(x @ W_v, n_kv, d_h)
    s = np.einsum("bgrtd,bgsd->bgrts", q, k) / np.sqrt(d_h)
    if causal:
        s = np.where(causal_mask(T), -np.inf, s)
    o = np.einsum("bgrts,bgsd->bgrtd", softmax(s), v)     # (B, n_kv, rep, T, d_h)
    o = o.reshape(B, n_h, T, d_h).transpose(0, 2, 1, 3).reshape(B, T, n_h * d_h)
    return o @ W_o


def gqa_forward_repeat(x, W_q, W_k, W_v, W_o, n_h, n_kv, causal=True):
    """对照写法：先把 K、V 头 repeat_interleave 到 n_h 个，再跑普通 MHA。"""
    B, T, d = x.shape
    d_h, rep = W_q.shape[1] // n_h, n_h // n_kv
    q = split_heads(x @ W_q, n_h, d_h)
    k = np.repeat(split_heads(x @ W_k, n_kv, d_h), rep, axis=1)
    v = np.repeat(split_heads(x @ W_v, n_kv, d_h), rep, axis=1)
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d_h)
    if causal:
        s = np.where(causal_mask(T), -np.inf, s)
    o = softmax(s) @ v
    return o.transpose(0, 2, 1, 3).reshape(B, T, n_h * d_h) @ W_o


def mha_loop(x, W_q, W_k, W_v, W_o, n_h):
    """最朴素的 MHA：逐头循环。要求 K、V 也是 n_h 个头。"""
    B, T, d = x.shape
    d_h = W_q.shape[1] // n_h
    outs = []
    for i in range(n_h):
        sl = slice(i * d_h, (i + 1) * d_h)
        q, k, v = x @ W_q[:, sl], x @ W_k[:, sl], x @ W_v[:, sl]
        s = q @ k.transpose(0, 2, 1) / np.sqrt(d_h)
        s = np.where(causal_mask(T), -np.inf, s)
        outs.append(softmax(s) @ v)
    return np.concatenate(outs, -1) @ W_o


def make(rng, d, n_h, n_kv):
    d_h = d // n_h
    s = 1 / np.sqrt(d)
    return (rng.normal(size=(d, n_h * d_h)) * s, rng.normal(size=(d, n_kv * d_h)) * s,
            rng.normal(size=(d, n_kv * d_h)) * s, rng.normal(size=(n_h * d_h, d)) * s)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, T, d, n_h = 2, 7, 32, 8
    x = rng.normal(size=(B, T, d))

    # 1) 分组计算和“先复制 KV 再做 MHA”完全一致，对各种 n_kv 都成立
    for n_kv in (1, 2, 4, 8):
        W = make(rng, d, n_h, n_kv)
        y = gqa_forward(x, *W, n_h, n_kv)
        assert y.shape == (B, T, d)
        assert np.allclose(y, gqa_forward_repeat(x, *W, n_h, n_kv), atol=1e-12)

    # 2) n_kv = n_h 时就是 MHA：和逐头循环的结果一致
    W = make(rng, d, n_h, n_h)
    assert np.allclose(gqa_forward(x, *W, n_h, n_h), mha_loop(x, *W, n_h), atol=1e-12)

    # 3) n_kv = 1 时就是 MQA：等价于把唯一的 K、V 头横向复制 n_h 份后跑 MHA
    W_q, W_k, W_v, W_o = make(rng, d, n_h, 1)
    W_k_full, W_v_full = np.tile(W_k, (1, n_h)), np.tile(W_v, (1, n_h))
    assert np.allclose(gqa_forward(x, W_q, W_k, W_v, W_o, n_h, 1),
                       mha_loop(x, W_q, W_k_full, W_v_full, W_o, n_h), atol=1e-12)

    # 4) 一般的 GQA 等价于“组内 K、V 权重相同”的 MHA：KV 头 g 的权重复制给查询头 g·rep … g·rep+rep−1
    n_kv = 2
    W_q, W_k, W_v, W_o = make(rng, d, n_h, n_kv)
    d_h, rep = d // n_h, n_h // n_kv
    expand = lambda Wm: np.concatenate([Wm[:, (j // rep) * d_h:(j // rep + 1) * d_h] for j in range(n_h)], 1)
    assert np.allclose(gqa_forward(x, W_q, W_k, W_v, W_o, n_h, n_kv),
                       mha_loop(x, W_q, expand(W_k), expand(W_v), W_o, n_h), atol=1e-12)
    # 用 tile 顺序（[0, 1, 0, 1, …]）展开就对不上
    assert not np.allclose(gqa_forward(x, W_q, W_k, W_v, W_o, n_h, n_kv),
                           mha_loop(x, W_q, np.tile(W_k, (1, rep)), np.tile(W_v, (1, rep)), W_o, n_h))

    # 5) 因果：改最后一个 token 不影响前面位置的输出；第 0 个位置只看自己
    x2 = x.copy(); x2[:, -1] = rng.normal(size=(B, d)) * 5
    y1 = gqa_forward(x, W_q, W_k, W_v, W_o, n_h, n_kv)
    y2 = gqa_forward(x2, W_q, W_k, W_v, W_o, n_h, n_kv)
    assert np.allclose(y1[:, :-1], y2[:, :-1]) and not np.allclose(y1[:, -1], y2[:, -1])
    v0 = split_heads(x @ W_v, n_kv, d_h)[:, :, 0]          # (B, n_kv, d_h)
    o0 = np.repeat(v0, rep, axis=1).reshape(B, n_h * d_h) @ W_o
    assert np.allclose(y1[:, 0], o0)

    # 6) 不加 mask 时和 mask 版本不同（确认 mask 真的起作用）
    assert not np.allclose(gqa_forward(x, W_q, W_k, W_v, W_o, n_h, n_kv, causal=False), y1)

    # 7) 参数和 KV 大小：K、V 投影是 MHA 的 n_kv/n_h
    assert W_k.size * n_h // n_kv == d * d
    kv_per_token = 2 * n_kv * d_h
    assert kv_per_token * rep == 2 * n_h * d_h

    # 8) 数值稳定：输入放大 100 倍不出 nan
    assert np.isfinite(gqa_forward(x * 100, W_q, W_k, W_v, W_o, n_h, n_kv)).all()
    print("code-model-022 全部通过")
