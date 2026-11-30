'''code-model-014：手写 MoE 路由与负载均衡。

题目：输入 hidden (T, h)、门控权重 W_g (h, E)、top-k、capacity factor CF；
输出每个 token 的专家下标 (T, k) 与门控权重 (T, k)、被丢弃的分配和 token、Switch 式辅助损失 α·N·Σ f_i·P_i。

做法：
- p = softmax(x·W_g)，取 top-k。k = 1 用未归一化的 p（Switch）；k ≥ 2 在选中的 k 个里重新归一化（GShard）。
- 容量 C = ceil(CF · k · T / E)。按 GShard 的顺序排位：先给所有 token 的第 1 选择排位，再排第 2 选择；
  专家满了，后到的分配被丢弃。k 个分配全被丢的 token，MoE 层输出就是残差。
- f_i = 分给专家 i 的分配数 / (k·T)（容量截断之前的路由结果，不可导）；P_i = p_i 的批内平均（可导）；
  loss = α · E · Σ f_i·P_i。均匀时等于 α，和 E 无关。
复杂度：时间 O(T·E·h + T·E log E)，排位 O(T·k)；空间 O(T·E)。
'''
import math

import numpy as np


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def capacity(T, E, k, cf):
    '''每个专家的缓冲区大小 C = ceil(CF·k·T/E)。cf 为 None 表示不设容量。'''
    if cf is None:
        return None
    return int(math.ceil(cf * k * T / E))


def route(x, W_g, k, cf=None, normalize=None):
    '''返回 dict：
    idx (T, k)    每个 token 选中的专家，按概率从大到小
    gate (T, k)   门控权重；被丢弃的分配置 0（不在剩下的专家里重新归一化）
    keep (T, k)   这个分配有没有排进容量
    dropped_tokens  k 个分配全被丢弃的 token 下标
    probs (T, E)  路由概率；load (E,) 每个专家收到的分配数（截断前）；C 容量
    '''
    T, E = x.shape[0], W_g.shape[1]
    if not 1 <= k <= E:
        raise ValueError("k 必须在 1 到 E 之间")
    if normalize is None:
        normalize = k > 1                          # top-1 归一化后门控恒为 1，路由器拿不到梯度
    p = softmax(x @ W_g)                           # (T, E)
    idx = np.argsort(-p, axis=1, kind="stable")[:, :k]   # 并列时取下标小的，结果确定
    g = np.take_along_axis(p, idx, axis=1)
    if normalize:
        g = g / g.sum(axis=1, keepdims=True)
    C = capacity(T, E, k, cf)
    count = np.zeros(E, dtype=int)
    keep = np.zeros((T, k), dtype=bool)
    for j in range(k):                             # 先排所有 token 的第 j 选择
        for t in range(T):                         # token 顺序决定谁先占位
            e = idx[t, j]
            if C is None or count[e] < C:
                keep[t, j] = True
                count[e] += 1
    gate = np.where(keep, g, 0.0)
    return {"idx": idx, "gate": gate, "keep": keep, "probs": p, "C": C,
            "load": np.bincount(idx.ravel(), minlength=E),
            "dropped_tokens": np.where(~keep.any(axis=1))[0]}


def aux_loss(probs, idx, alpha=1e-2):
    '''Switch 式辅助损失。f 来自 top-k 选择（不可导，截断前），P 是路由概率的批内平均。'''
    T, E = probs.shape
    k = idx.shape[1]
    f = np.bincount(idx.ravel(), minlength=E) / (k * T)
    P = probs.mean(axis=0)
    return alpha * E * float((f * P).sum()), f, P


def aux_grad(logits, k, alpha=1e-2):
    '''对路由 logits 的解析梯度：f 当常数，∂L/∂z_{t,j} = (αE/T)·p_{t,j}·(f_j − Σ_i f_i p_{t,i})。'''
    T, E = logits.shape
    p = softmax(logits)
    idx = np.argsort(-p, axis=1, kind="stable")[:, :k]
    f = np.bincount(idx.ravel(), minlength=E) / (k * T)
    return alpha * E / T * p * (f - (p * f).sum(axis=1, keepdims=True))


def moe_forward(x, W_g, experts, k, cf=None):
    '''y = x + Σ_kept gate·E_i(x)。experts[i] = (W1, W2)，专家是两层 ReLU FFN。'''
    r = route(x, W_g, k, cf)
    y = x.copy()
    for t in range(x.shape[0]):
        for j in range(k):
            if r["keep"][t, j]:
                W1, W2 = experts[r["idx"][t, j]]
                y[t] += r["gate"][t, j] * (np.maximum(x[t] @ W1, 0) @ W2)
    return y, r


rng = np.random.default_rng(0)
T, h, f_dim, E, k = 32, 16, 32, 8, 2
x = rng.normal(size=(T, h))
W_g = rng.normal(size=(h, E))
experts = [(rng.normal(size=(h, f_dim)) / 4, rng.normal(size=(f_dim, h)) / 4) for _ in range(E)]

# 1) 形状与门控：k=2 时选中的两个门控在专家内归一化，和为 1；按概率从大到小
r = route(x, W_g, k)
assert r["idx"].shape == (T, k) and r["gate"].shape == (T, k)
assert np.allclose(r["gate"].sum(axis=1), 1.0)
assert np.all(np.take_along_axis(r["probs"], r["idx"], 1)[:, 0] >= np.take_along_axis(r["probs"], r["idx"], 1)[:, 1])
assert all(len(set(row)) == k for row in r["idx"].tolist())          # 同一个 token 的 k 个专家互不相同

# 2) top-1 不重新归一化：门控是原始 p，路由器才有梯度；强行归一化则恒为 1
r1 = route(x, W_g, 1)
assert np.allclose(r1["gate"][:, 0], r1["probs"].max(axis=1)) and (r1["gate"] < 1).all()
assert np.allclose(route(x, W_g, 1, normalize=True)["gate"], 1.0)

# 3) 不设容量：MoE 层等于逐 token 的加权和，没有丢弃
y, r = moe_forward(x, W_g, experts, k)
t = 5
ref = x[t] + sum(r["gate"][t, j] * (np.maximum(x[t] @ experts[r["idx"][t, j]][0], 0) @ experts[r["idx"][t, j]][1])
                 for j in range(k))
assert np.allclose(y[t], ref) and r["keep"].all() and len(r["dropped_tokens"]) == 0

# 4) 容量公式：C = ceil(CF·k·T/E)，向上取整
assert capacity(32, 8, 2, 1.0) == 8 and capacity(32, 8, 2, 1.25) == 10 and capacity(30, 8, 1, 1.0) == 4
# 丢弃的分配数 = 各专家超出容量的部分之和；每个专家保留数不超过 C
rc = route(x, W_g, k, cf=1.0)
assert (~rc["keep"]).sum() == np.maximum(rc["load"] - rc["C"], 0).sum() > 0
kept_load = np.bincount(rc["idx"][rc["keep"]], minlength=E)
assert (kept_load <= rc["C"]).all()
# 被丢弃分配的门控置 0，剩下的不重新归一化
assert np.all(rc["gate"][~rc["keep"]] == 0)
assert np.allclose(rc["gate"][rc["keep"]], route(x, W_g, k)["gate"][rc["keep"]])

# 5) 排位顺序：所有 token 的第 1 选择先排，再排第 2 选择。直接给定 logits：
#    token 0 首选 0、次选 1；token 1、2 都首选 1。专家 1 容量 2
W_id = np.eye(4)
xs = np.array([[5.0, 4.0, 0, 0],    # token 0：首选 0，次选 1
               [4.0, 5.0, 0, 0],    # token 1：首选 1，次选 0
               [0, 5.0, 0, 4.0]])   # token 2：首选 1，次选 3
ro = route(xs, W_id, 2, cf=1.0)                          # C = ceil(1.0·2·3/4) = 2
assert ro["C"] == 2
# 专家 1 被 token 1、2 的第 1 选择占满；token 0 的序号最小，它的第 2 选择照样被丢
assert ro["keep"].tolist() == [[True, False], [True, True], [True, True]]
assert np.bincount(ro["idx"][ro["keep"]], minlength=4).tolist() == [2, 2, 0, 1]

# 6) k 个分配全被丢的 token：输出就是残差 x 本身
y1, r1c = moe_forward(x, W_g, experts, 1, cf=E / T)        # C = 1：每个专家只收第一个来的 token
assert r1c["C"] == 1 and len(r1c["dropped_tokens"]) > 0
for v in r1c["dropped_tokens"]:
    assert np.allclose(y1[v], x[v])
# CF 很小、C = 0 时所有 token 都被丢，输出等于输入
y0, r0 = moe_forward(x, W_g, experts, 2, cf=0.0)
assert r0["C"] == 0 and len(r0["dropped_tokens"]) == T and np.allclose(y0, x)

# 7) 有容量时 token 的输出依赖同批其他 token：把占位的那个 token 换走，被丢的 token 就进来了
v = int(r1c["dropped_tokens"][0])
e = r1c["idx"][v, 0]
owner = int(np.where((r1c["idx"][:, 0] == e) & r1c["keep"][:, 0])[0][0])
x2 = x.copy()
while route(x2, W_g, 1)["idx"][owner, 0] == e:
    x2[owner] = rng.normal(size=h)
y2, _ = moe_forward(x2, W_g, experts, 1, cf=E / T)
assert np.allclose(x2[v], x[v]) and not np.allclose(y2[v], y1[v])

# 8) 辅助损失：均匀路由时恰好等于 α，和专家数无关
for n_exp in (4, 8, 16):
    logits = 3.0 * np.eye(n_exp)                       # T = E，每个专家各当一次首选；P 按对称性均匀
    L, f, P = aux_loss(softmax(logits), np.argsort(-logits, 1, kind="stable")[:, :1], alpha=0.01)
    assert np.allclose(f, 1 / n_exp) and np.allclose(P, 1 / n_exp) and abs(L - 0.01) < 1e-12
# 全部塌缩到一个专家：f → (1, 0, …)，P → (1, 0, …)，损失 → α·E
collapse = np.zeros((64, 8)); collapse[:, 0] = 30.0
L, _, _ = aux_loss(softmax(collapse), np.zeros((64, 1), dtype=int))
assert abs(L - 0.01 * 8) < 1e-9
# top-k 时 f 的分母是 k·T，Σf = 1
L2, f2, _ = aux_loss(r["probs"], r["idx"])
assert abs(f2.sum() - 1) < 1e-12
# E·Σ f_i² = 1 + CV(f)²：f·P 是这个不可导目标的可导替身
assert abs(E * (f2 ** 2).sum() - (1 + f2.var() / f2.mean() ** 2)) < 1e-12

# 9) 解析梯度和数值梯度一致（f 在微小扰动下不变）；负载高于平均的专家 logit 被往下压
z = rng.normal(size=(T, E)) + np.array([2.0, 1.0, 0, 0, 0, 0, 0, 0])
gz = aux_grad(z, k)
eps, num = 1e-6, np.zeros_like(z)
for i in range(T):
    for j in range(E):
        zp, zm = z.copy(), z.copy()
        zp[i, j] += eps; zm[i, j] -= eps
        ip = np.argsort(-softmax(zp), 1, kind="stable")[:, :k]
        im = np.argsort(-softmax(zm), 1, kind="stable")[:, :k]
        num[i, j] = (aux_loss(softmax(zp), ip)[0] - aux_loss(softmax(zm), im)[0]) / (2 * eps)
assert np.allclose(gz, num, atol=1e-8)
_, fz, _ = aux_loss(softmax(z), np.argsort(-softmax(z), 1, kind="stable")[:, :k])
assert gz[:, 0].sum() > 0 and fz[0] == fz.max()                  # 最热的专家：梯度为正，梯度下降压低它
assert all(gz[:, j].sum() <= 0 for j in range(E) if fz[j] == 0)  # 没 token 的专家：被往上抬

# 10) 边界：k > E 报错
try:
    route(x, W_g, E + 1)
    raise AssertionError("k > E 应该报错")
except ValueError:
    pass
