'''code-model-015：手写投机解码的接受规则。

题目：输入草稿 token x (γ,)、草稿分布 q (γ, V)、目标分布 p (γ+1, V)（目标模型一次前向得到的 γ+1 个位置），
输出本轮产出的 token 列表，长度 1 到 γ+1。

规则（Leviathan 等 2.3 节、算法 1）：
- 从位置 1 起逐个检验：r ~ U(0, 1)，r < p_i(x_i)/q_i(x_i) 就接受，即接受概率 min(1, p/q)；
- 第一次拒绝：从修正分布 norm(max(0, p_i − q_i)) 采一个 token，丢掉后面的草稿，本轮结束；
- γ 个全部接受：从 p_{γ+1} 再采一个（bonus token）。
p、q 都是做完温度、top-k、top-p 之后实际采样用的分布。
复杂度：每轮 O(γ·V)；空间 O(V)。
'''
import numpy as np


def sample(dist, rng):
    '''按概率向量采一个下标。用 cdf 和 searchsorted，dist 不必严格归一化。'''
    c = np.cumsum(dist)
    return int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), len(dist) - 1))


def residual(p, q):
    '''修正分布 norm(max(0, p − q))。数值上全为 0（p ≈ q 却被拒）时退回 p。'''
    r = np.maximum(p - q, 0.0)
    s = r.sum()
    return r / s if s > 1e-12 else p


def verify(draft, q, p, rng):
    '''返回 (产出的 token 列表, 接受的草稿数)。'''
    gamma = len(draft)
    assert q.shape[0] == gamma and p.shape[0] == gamma + 1
    out = []
    for i, x in enumerate(draft):
        qx, px = q[i, x], p[i, x]
        # qx = 0 说明草稿不是从记录的 q 采的；按 p/q = ∞ 处理会把 p 里概率为 0 的 token 放进来，所以只在 px > 0 时接受
        if rng.random() * qx < px:          # 等价于 r < p/q，避开除以 0
            out.append(int(x))
            continue
        out.append(sample(residual(p[i], q[i]), rng))
        return out, i
    out.append(sample(p[gamma], rng))       # 全部接受：bonus token
    return out, gamma


def verify_wrong_resample_p(draft, q, p, rng):
    '''错误写法：拒绝后直接从 p 重采。'''
    out = []
    for i, x in enumerate(draft):
        if rng.random() < min(1.0, p[i, x] / q[i, x]):
            out.append(int(x)); continue
        out.append(sample(p[i], rng))
        return out, i
    out.append(sample(p[len(draft)], rng))
    return out, len(draft)


def one_hot(i, V):
    v = np.zeros(V); v[i] = 1.0
    return v


# ---------------- 单个位置：精确计算输出分布 = p
p1 = np.array([0.10, 0.30, 0.05, 0.40, 0.15])
q1 = np.array([0.30, 0.20, 0.25, 0.20, 0.05])          # 在 0、2 上高估，在 1、3、4 上低估
acc = np.minimum(1.0, p1 / q1)
beta = (q1 * acc).sum()
assert np.isclose(beta, np.minimum(p1, q1).sum())      # β = Σ min(p, q)
assert np.isclose(np.maximum(p1 - q1, 0).sum(), 1 - beta)   # 修正分布的归一化常数是 1 − β
assert np.isclose(beta, 1 - 0.5 * np.abs(p1 - q1).sum())    # β = 1 − TV(p, q)
exact = q1 * acc + (1 - beta) * residual(p1, q1)
assert np.allclose(exact, p1)                          # 接受路径 min(p, q) + 拒绝路径 p − min(p, q)
# 两种错误写法偏离 p
wrong1 = q1 * acc + (1 - beta) * p1                    # 拒绝后从 p 重采
wrong2 = q1 * np.minimum(1, q1 / p1) + (1 - (q1 * np.minimum(1, q1 / p1)).sum()) * residual(p1, q1)
assert not np.allclose(wrong1, p1) and wrong1[0] > p1[0]   # 偏向 q 高估的 token
assert not np.allclose(wrong2, p1)

# ---------------- 整段序列：大量采样验证联合分布 = 目标模型自回归采样
# 目标和草稿都是二元模型：P[a] 是上一个 token 为 a 时的下一个 token 分布
V, GAMMA, L = 4, 3, 2
P = np.array([[0.50, 0.20, 0.20, 0.10],
              [0.10, 0.60, 0.10, 0.20],
              [0.25, 0.25, 0.25, 0.25],
              [0.05, 0.15, 0.30, 0.50]])
Q = np.array([[0.20, 0.40, 0.20, 0.20],
              [0.30, 0.30, 0.30, 0.10],
              [0.70, 0.10, 0.10, 0.10],
              [0.25, 0.25, 0.25, 0.25]])
START = 0


def spec_generate(n, rng, rule=verify, gamma=GAMMA):
    '''从前缀 [START] 起用投机解码生成 n 个 token。每轮：草稿自回归猜 γ 个，目标算 γ+1 个位置。'''
    seq = [START]
    while len(seq) - 1 < n:
        ctx, draft, qs = seq[-1], [], []
        for _ in range(gamma):
            qs.append(Q[ctx]); x = sample(Q[ctx], rng); draft.append(x); ctx = x
        ps = [P[seq[-1]]] + [P[x] for x in draft]       # 目标在 prefix + x_1..x_i 上的分布
        out, _ = rule(np.array(draft), np.array(qs), np.array(ps), rng)
        seq.extend(out)
    return tuple(seq[1:n + 1])


exact_joint = np.zeros((V,) * L)                        # 目标模型直接采样时长度 L 的精确概率
for a in range(V):
    for b in range(V):
        exact_joint[a, b] = P[START, a] * P[a, b]
e = exact_joint.ravel()
S = 40_000
# 容差按样本量推：每格频率的标准差 σ = √(e(1−e)/S)；16 格各用 4.5σ，单格误报概率约 7e-6。
# χ²（自由度 15）的 0.1% 分位约 37.7，取 40。
sigma = np.sqrt(e * (1 - e) / S)
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    counts = np.zeros(V ** L)
    for _ in range(S):
        a, b = spec_generate(L, rng)
        counts[a * V + b] += 1
    freq = counts / S
    assert np.all(np.abs(freq - e) < 4.5 * sigma), (seed, np.abs(freq - e) / sigma)
    chi2 = ((counts - S * e) ** 2 / (S * e)).sum()
    assert chi2 < 40, (seed, chi2)

# 错误写法在同样的样本量下明显偏离
rng = np.random.default_rng(0)
counts = np.zeros(V ** L)
for _ in range(S):
    a, b = spec_generate(L, rng, rule=verify_wrong_resample_p)
    counts[a * V + b] += 1
assert ((counts - S * e) ** 2 / (S * e)).sum() > 10 * 40

# ---------------- 边界
rng = np.random.default_rng(3)
# 1) 每轮产出 1 到 γ+1 个；接受 n 个时产出 n+1 个
for _ in range(2000):
    qs = Q[rng.integers(V, size=GAMMA)]
    draft = np.array([sample(row, rng) for row in qs])
    ps = P[rng.integers(V, size=GAMMA + 1)]
    out, n = verify(draft, qs, ps, rng)
    assert 1 <= len(out) <= GAMMA + 1 and len(out) == n + 1
    assert out[:n] == draft[:n].tolist()               # 被接受的就是草稿本身
# 2) p = q：一定全部接受，并多采一个 bonus token
out, n = verify(np.array([1, 2, 3]), P[[0, 1, 2]], P[[0, 1, 2, 3]], rng)
assert n == 3 and len(out) == 4 and out[:3] == [1, 2, 3]
# 3) p(x) = 0：一定拒绝，修正分布不会采到 x
p_zero = np.array([[0.0, 0.5, 0.5, 0.0], [0.25] * 4])
q_any = np.array([[0.7, 0.1, 0.1, 0.1]])
for _ in range(200):
    out, n = verify(np.array([0]), q_any, p_zero, rng)
    assert n == 0 and len(out) == 1 and out[0] in (1, 2)
# 4) 第一次拒绝后丢掉后面的草稿：位置 1 被拒，即使位置 2 的草稿 p/q 很高也不再检验
p_rej = np.array([[0.0, 1.0, 0, 0], [1.0, 0, 0, 0], [0.25] * 4])
q_rej = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
out, n = verify(np.array([0, 0]), q_rej, p_rej, rng)
assert out == [1] and n == 0
# 5) 温度 0：p、q 都是 one-hot。草稿等于目标 argmax 就接受，否则换成目标的 argmax 并停止
out, n = verify(np.array([2]), one_hot(2, V)[None], np.stack([one_hot(2, V), one_hot(3, V)]), rng)
assert out == [2, 3] and n == 1
out, n = verify(np.array([1]), one_hot(1, V)[None], np.stack([one_hot(2, V), one_hot(3, V)]), rng)
assert out == [2] and n == 0
# 6) q(x) = 0（记录的 q 和实际采样用的不一致）时不除以 0，也不接受 p(x) = 0 的 token
out, n = verify(np.array([3]), np.array([[0.5, 0.5, 0, 0]]), p_zero, rng)
assert n == 0 and out[0] in (1, 2)
# 7) 接受率口径：按位置检验数算是 α，按草稿提出数算会偏低
alpha = np.minimum(p1, q1).sum()
acc_n = judged = proposed = 0
for _ in range(20_000):
    draft = np.array([sample(q1, rng) for _ in range(4)])
    _, n = verify(draft, np.tile(q1, (4, 1)), np.tile(p1, (5, 1)), rng)
    acc_n += n; proposed += 4; judged += n + (n < 4)
# 接受数/检验数 是 α 的估计；它的标准误不超过 √(α(1−α)/检验数)，取 5 倍
assert abs(acc_n / judged - alpha) < 5 * np.sqrt(alpha * (1 - alpha) / judged)
assert acc_n / proposed < alpha - 0.1
