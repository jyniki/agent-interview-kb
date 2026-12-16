"""code-model-020 手写标准 FFN 和 SwiGLU FFN，并推出 SwiGLU 的隐藏宽度为什么约是 8/3·d。

题目：输入 x (B, T, d)。
- ffn(x)：两层，x W_1 (d, 4d) 过激活，再乘 W_2 (4d, d)。
- swiglu(x)：三个矩阵，(SiLU(x W_gate) ⊙ x W_up) W_down，W_gate、W_up 是 (d, h)，W_down 是 (h, d)。
- 让两者参数量相等，求 h。

推导（原理见 kb/domains/foundations/llm-foundations 第 5.3 节）：
- 标准 FFN 参数 2·d·4d = 8d²（不计偏置）。
- SwiGLU 参数 3·d·h。令 3dh = 8d²，得 h = 8d/3 ≈ 2.67d，也就是 4d 的 2/3。
- 每 token 前向 FLOPs 约 2 × 参数量，所以参数相等时计算量也相等（逐元素的 SiLU 和乘法是 O(h)，可忽略）。
- 实际模型还会乘一个系数并取整到某个倍数，例如 Llama 3 8B：4096 → 10922 → ×1.3 → 取整到 1024 的倍数 = 14336。

复杂度：每 token O(d·h)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def silu(z):
    return z / (1.0 + np.exp(-z))                         # z · sigmoid(z)


def gelu_tanh(z):
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))


def ffn(x, W1, W2, act=gelu_tanh):
    return act(x @ W1) @ W2                               # (B,T,d)·(d,4d) → (B,T,4d) → (B,T,d)


def swiglu(x, W_gate, W_up, W_down):
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down       # 两个 (B,T,h) 逐元素相乘，再投回 d


def swiglu_hidden(d, multiplier=1.0, multiple_of=1):
    """Llama 式的宽度：先取 2/3·4d，再乘系数，最后向上取整到 multiple_of 的倍数。"""
    h = int(2 * 4 * d / 3)
    h = int(multiplier * h)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)


def n_params(*mats):
    return sum(m.size for m in mats)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, T, d = 2, 5, 96                                    # d 取 3 的倍数，8d/3 正好是整数
    x = rng.normal(size=(B, T, d))

    # 1) 形状
    W1, W2 = rng.normal(size=(d, 4 * d)) * 0.05, rng.normal(size=(4 * d, d)) * 0.05
    h = 8 * d // 3
    Wg, Wu = rng.normal(size=(d, h)) * 0.05, rng.normal(size=(d, h)) * 0.05
    Wd = rng.normal(size=(h, d)) * 0.05
    assert ffn(x, W1, W2).shape == (B, T, d)
    assert (x @ Wg).shape == (B, T, h) and swiglu(x, Wg, Wu, Wd).shape == (B, T, d)

    # 2) 参数量相等：2·d·4d = 3·d·h ⇒ h = 8d/3
    assert n_params(W1, W2) == 8 * d * d
    assert n_params(Wg, Wu, Wd) == 3 * d * h == 8 * d * d
    assert h == 2 * (4 * d) // 3                          # 即 4d 的 2/3
    # 如果不缩宽度、直接用 h = 4d，参数量多 50%
    assert 3 * d * 4 * d / (8 * d * d) == 1.5

    # 3) FLOPs 也相等：每个矩阵乘 2·m·n·k，逐元素部分只有 O(h)
    flops_ffn = 2 * d * 4 * d * 2
    flops_swiglu = 2 * d * h * 3
    assert flops_ffn == flops_swiglu

    # 4) Llama 3 8B 的 14336 怎么来
    assert swiglu_hidden(4096) == 10922
    assert swiglu_hidden(4096, multiplier=1.3, multiple_of=1024) == 14336

    # 5) 门控的作用：gate 分支为很大的负数时整条通道关掉；up 分支为 0 时同样输出 0
    xg = rng.normal(size=(1, 1, d))
    big_neg = np.full((1, 1, h), -50.0)
    assert np.allclose(silu(big_neg), 0, atol=1e-18)
    assert np.allclose(swiglu(xg, Wg, np.zeros((d, h)), Wd), 0)
    # SiLU 不是单调的：在 z ≈ −1.28 处有最小值，负半轴不是全 0（和 ReLU 不同）
    zs = np.linspace(-5, 0, 50001)
    zmin = zs[np.argmin(silu(zs))]
    assert abs(zmin + 1.278) < 1e-2 and silu(zmin) < 0

    # 6) 逐 token 独立：FFN 不混合位置，改一个 token 只影响它自己的输出
    x2 = x.copy(); x2[:, 2] += 1.0
    out1, out2 = swiglu(x, Wg, Wu, Wd), swiglu(x2, Wg, Wu, Wd)
    assert np.allclose(np.delete(out1, 2, axis=1), np.delete(out2, 2, axis=1))
    assert not np.allclose(out1[:, 2], out2[:, 2])

    # 7) 常见错误：gate 和 up 用同一个矩阵，等价于 x·W ⊙ SiLU(x·W)，表达力变差，参数也对不上
    same = silu(x @ Wg) * (x @ Wg)
    assert not np.allclose(same @ Wd, swiglu(x, Wg, Wu, Wd))
    print("code-model-020 全部通过")
