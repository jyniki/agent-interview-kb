"""code-model-019 手写 LayerNorm、BatchNorm（训练与推理两种模式）和 RMSNorm 的前向。

题目：输入 x (B, T, D)。
- layernorm(x, g, b)：每个 token 在 D 维上减均值、除标准差，再乘 g、加 b。
- BatchNorm：每个通道在 (B, T) 上求统计量。训练时用当前 batch 的统计量，并用动量更新 running_mean / running_var；
  推理时只用 running 统计量。
- rmsnorm(x, g)：每个 token 除以 sqrt(mean(x²) + eps)，再乘 g；不减均值，没有偏置。

做法（原理见 kb/domains/foundations/llm-foundations 第 5.2 节和第 5.4 节）：
- 归一化轴：LN、RMSNorm 都是 axis = -1，统计量只来自这一个 token；BN 是 axis = (0, 1)，统计量来自整个 batch。
- BN 训练时归一化用有偏方差，running_var 用无偏方差更新（PyTorch 的口径）。
- 推理时 BN 退化成一个固定的逐通道仿射变换，单条样本的输出和 batch 里的其他样本无关。
- 变长序列：LN、RMSNorm 按 token 算，padding 位置的值影响不到真实 token；BN 的统计量要么混进 padding，要么要按 mask 求。
- RMSNorm 省掉的是减均值那一次归约，不是“大部分 FLOPs”：归一化每 token O(D)，矩阵乘每 token O(D²)。

复杂度：三者都是 O(B·T·D)。

运行：文件末尾的自测在 `__main__` 保护块里，直接 python3 运行即执行全部断言；被 import 时没有副作用。
"""

from __future__ import annotations

import numpy as np


def layernorm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)                        # (B, T, 1)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)         # 有偏方差
    return (x - mu) / np.sqrt(var + eps) * g + b


def rmsnorm(x, g, eps=1e-6):
    ms = (x * x).mean(-1, keepdims=True)                  # 只有这一次归约
    return x / np.sqrt(ms + eps) * g


class BatchNorm:
    """通道维是最后一维 D，统计量在其余所有维上求。"""

    def __init__(self, D, momentum=0.1, eps=1e-5):
        self.g, self.b = np.ones(D), np.zeros(D)
        self.running_mean, self.running_var = np.zeros(D), np.ones(D)
        self.momentum, self.eps = momentum, eps

    def __call__(self, x, training, mask=None):
        axes = tuple(range(x.ndim - 1))
        if training:
            if mask is None:
                mu, var = x.mean(axes), x.var(axes)
                n = x.size // x.shape[-1]
            else:                                         # mask (B, T)：只统计真实 token
                m = mask[..., None].astype(float)
                n = m.sum()
                mu = (x * m).sum(axes) / n
                var = (((x - mu) ** 2) * m).sum(axes) / n
            unbiased = var * n / (n - 1)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * unbiased
        else:
            mu, var = self.running_mean, self.running_var
        return (x - mu) / np.sqrt(var + self.eps) * self.g + self.b


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, T, D = 4, 6, 8
    x = rng.normal(size=(B, T, D)) * 3 + 2
    ones, zeros = np.ones(D), np.zeros(D)

    # 1) 归一化轴：LN 后每个 token 均值 0、方差 1；BN 后每个通道在 (B, T) 上均值 0、方差 1
    y = layernorm(x, ones, zeros, eps=0)
    assert np.allclose(y.mean(-1), 0) and np.allclose(y.var(-1), 1)
    bn = BatchNorm(D, eps=0)
    z = bn(x, training=True)
    assert np.allclose(z.mean((0, 1)), 0) and np.allclose(z.var((0, 1)), 1)
    assert not np.allclose(z.mean(-1), 0)                 # BN 不保证每个 token 居中
    # RMSNorm：g = 1 时每个 token 的 mean(y²) = 1
    r = rmsnorm(x, ones, eps=0)
    assert np.allclose((r * r).mean(-1), 1)

    # 2) BN 训练模式：一条样本的输出依赖同 batch 的其他样本；推理模式不依赖
    bn = BatchNorm(D)
    x2 = x.copy()
    x2[1:] = rng.normal(size=(B - 1, T, D)) * 10
    a = bn(x, training=True)[0]
    b2 = bn(x2, training=True)[0]
    assert not np.allclose(a, b2)
    assert np.allclose(bn(x, training=False)[0], bn(x2, training=False)[0])
    assert np.allclose(bn(x[:1], training=False), bn(x, training=False)[:1])   # 推理时 batch 大小无关

    # 3) running 统计量：多个 batch 之后收敛到总体均值和方差（running_var 用无偏方差）
    mu_true, sd_true = rng.normal(size=D), rng.uniform(0.5, 2.0, D)
    bn = BatchNorm(D, momentum=0.1)
    for _ in range(300):
        bn(rng.normal(size=(32, 16, D)) * sd_true + mu_true, training=True)
    assert np.allclose(bn.running_mean, mu_true, atol=0.05)
    assert np.allclose(bn.running_var, sd_true ** 2, rtol=0.1)
    # 推理时是固定的逐通道仿射：y = x·s + t
    s = bn.g / np.sqrt(bn.running_var + bn.eps)
    t = bn.b - bn.running_mean * s
    assert np.allclose(bn(x, training=False), x * s + t)

    # 4) 变长序列：padding 位置填什么都不影响真实 token 的 LN、RMSNorm 输出
    lens = np.array([6, 4, 2, 5])
    mask = np.arange(T)[None, :] < lens[:, None]           # (B, T)
    xp = np.where(mask[..., None], x, 0.0)
    xq = np.where(mask[..., None], x, 1e3)                  # padding 换成别的值
    g, beta = rng.uniform(0.5, 1.5, D), rng.normal(size=D)
    assert np.allclose(layernorm(xp, g, beta)[mask], layernorm(xq, g, beta)[mask])
    assert np.allclose(rmsnorm(xp, g)[mask], rmsnorm(xq, g)[mask])
    # 序列截短也不变：LN 只看这一个 token
    assert np.allclose(layernorm(x[:, :3], g, beta), layernorm(x, g, beta)[:, :3])
    # BN 训练时 padding 会混进统计量；按 mask 求统计量才和只用真实 token 的结果一致
    bn1, bn2, bn3 = BatchNorm(D), BatchNorm(D), BatchNorm(D)
    assert not np.allclose(bn1(xp, True)[mask], bn2(xq, True)[mask])
    ref = BatchNorm(D)(x[mask][None], True)[0]              # 只把真实 token 拼起来
    assert np.allclose(bn3(xq, True, mask=mask)[mask], ref)

    # 5) LN 对整体平移和缩放都不变；RMSNorm 只对缩放不变；均值为 0 时两者相同
    assert np.allclose(layernorm(5 * x + 7, g, zeros), layernorm(x, g, zeros))
    assert np.allclose(rmsnorm(5 * x, g), rmsnorm(x, g))
    assert not np.allclose(rmsnorm(x + 7, g), rmsnorm(x, g))
    x0 = x - x.mean(-1, keepdims=True)
    assert np.allclose(layernorm(x0, g, zeros, eps=0), rmsnorm(x0, g, eps=0))

    # 6) RMSNorm 省的是一次归约，不是整体 FLOPs 的大头
    #    LN 每 token：求均值、减均值、平方、求方差、除、乘 g、加 b，约 7D 次运算，2 次归约
    #    RMSNorm：平方、求均值、除、乘 g，约 4D 次运算，1 次归约
    D_real = 4096
    ln_ops, rms_ops = 7 * D_real, 4 * D_real
    matmul_flops = 2 * 12 * D_real ** 2                     # 一个块约 12D² 参数，每参数 2 FLOPs
    assert (ln_ops - rms_ops) / matmul_flops < 1e-4         # 对整块计算量的影响可以忽略
    reductions = {"layernorm": 2, "rmsnorm": 1}
    assert reductions["layernorm"] - reductions["rmsnorm"] == 1
    # 参数：LN 有 g、b 共 2D 个，RMSNorm 只有 g 共 D 个

    # 7) 数值稳定：eps 在开方里面，全零输入不出 nan
    assert np.isfinite(rmsnorm(np.zeros((1, 1, D)), ones)).all()
    assert np.isfinite(layernorm(np.full((1, 1, D), 3.0), ones, zeros)).all()
    print("code-model-019 全部通过")
