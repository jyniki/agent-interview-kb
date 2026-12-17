# 手撕题

> `code-model-` 是模型题，`code-eng-` 是工程题。先独立写出实现和边界用例，再展开答案，对照要点和参考代码。
> 在本目录运行 `python3 solutions/code-model-001.py` 可执行第一题的示例和断言。其他题将文件名换成对应题号即可。

## code-model-001 手写因果多头自注意力。输入 x 的形状为 (B,T,D)，四个投影矩阵均为 (D,D)，头数 h 整除 D，返回 (B,T,D)
- level: 1
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：Q、K、V 线性投影后拆成 h 个头，每头算 softmax(QKᵀ/√d_k + mask)V，拼接后再做一次输出投影。

**要点**：
- 形状：输入 (B, T, D) → 投影 → reshape 成 (B, h, T, d_k)，d_k = D/h。
- 缩放因子 √d_k，防止点积过大导致 softmax 饱和。
- 因果 mask：上三角位置填 −inf（或很大的负数），再 softmax。
- 最后 transpose 回 (B, T, h, d_k) 并 reshape 成 (B, T, D)。
- [参考实现 · code-model-001.py](solutions/code-model-001.py)

**追问链**：
1. 改成 GQA 要动哪里？→ K、V 的头数变少，计算前把每个 KV 头重复给对应的一组 Q 头。
2. 加 KV Cache 怎么改？→ 单步解码只有一个新查询，若缓存只含合法前缀和当前 token，可省因果掩码。批内有填充、缓存有未写入位置或一次验证多个 token 时，仍需屏蔽无效位置。

**易错点**：
- reshape 前忘了 transpose，导致头和序列维度错位。

</details>

## code-model-002 手写 GRPO。给出按问题连续分组的奖励 (N,)、组大小 G、新旧策略对数概率和有效位置掩码 (N,T)，返回组内优势与按有效 token 平均的裁剪损失。组内用总体标准差
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：按问题分组算 `(r − mean) / (std + eps)`，广播到每个 token；loss 用 clip 目标，乘 response mask，按 token 求和后除以总 token 数。

**要点**：
- 输入：rewards (B·G,)、新旧策略的 logprob (B·G, T)、response_mask (B·G, T)。
- 优势：reshape 成 (B, G) 求组内均值和标准差，再 reshape 回来并扩展到 T 维。
- ratio = exp(logp_new − logp_old)；loss = −min(ratio·A, clip(ratio)·A)。
- 聚合：`(loss * mask).sum() / mask.sum()` 是 token 级（DAPO 做法）；GRPO 原文是先按每条回答平均再按组平均。
- KL 项：`exp(ref − new) − (ref − new) − 1`，同样乘 mask。
- [参考实现 · code-model-002.py](solutions/code-model-002.py)

**追问链**：
1. 怎么改成 Dr. GRPO？→ 优势不除 std；聚合分母换成固定常数。
2. 多轮工具调用时 mask 怎么构造？→ 只有模型生成的 token 为 1，工具返回、prompt 都为 0。

**易错点**：
- std 为 0 时没加 eps，产生 NaN。

</details>

## code-model-003 手写 LoRA。输入 x、冻结权重 W (out,in)、秩 r 和缩放参数 α，初始化低秩矩阵，实现前向并返回合并后的权重
- level: 1
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：冻结原权重 W，旁路加两个低秩矩阵 A (r×in)、B (out×r)，输出为 Wx + (α/r)·BAx；B 初始化为 0。

**要点**：
- B 初始化为 0，保证训练开始时输出与原模型一致。
- 缩放 α/r，让不同 r 下的学习率尺度相近。
- 合并：推理时可把 (α/r)·BA 加回 W，不增加延迟。
- [参考实现 · code-model-003.py](solutions/code-model-003.py)

**追问链**：
1. 为什么 A 不能也初始化为 0？→ A、B 都为 0 时两者梯度都为 0，训练不起来。
2. 多 LoRA 服务怎么做？→ 底座共享，每个请求按 adapter ID 选 A、B，批内不同 adapter 分组计算。

**易错点**：
- 忘了冻结原权重。

</details>

## code-model-004 手写 DPO。给出同一批偏好对的策略和参考模型对数概率，胜者和败者各一组，形状均为 (B,)。输入缩放系数 β，输出每对样本的损失
- level: 1
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：loss = −log σ(β·[(logπ(y_w) − logπ_ref(y_w)) − (logπ(y_l) − logπ_ref(y_l))])。

**要点**：
- logπ(y) 对回答位置的 logprob 求和。若填充位置为 −inf，用 `where(mask, logp, 0)` 先选出有效值，直接乘零会产生 NaN。
- 参考模型冻结，可以离线预先算好 logprob。
- 用 `F.logsigmoid` 保证数值稳定。
- [参考实现 · code-model-004.py](solutions/code-model-004.py)

**追问链**：
1. β 变大变小有什么影响？→ β 来自 RLHF 目标里的 KL 系数。β 越大，KL 约束越强，策略越贴近参考模型；β 越小，策略可以偏离参考模型更远去拟合偏好数据，也更容易过拟合。
2. 长度偏差从哪来？→ logπ 是求和，长回答的绝对值更大，偏好对里 chosen 往往更长，模型会学到“变长”。

**易错点**：
- 用 mean 代替 sum 却不说明，改变了目标的含义。

</details>

## code-eng-001 实现最小 Agent Loop。输入模型、工具注册表、初始消息和最大步数，返回最终结果与停止原因。工具调用须按 ID 关联结果并处理参数错误
- level: 1
- tags: [core, harness]

<details><summary>答案</summary>

**一句话答案**：循环调用模型，若输出工具调用就执行并把结果追加到消息，若输出最终答案就返回；设最大步数和异常处理。

**要点**：
- 消息列表是状态；每步把 assistant 消息和 tool 结果都追加进去。
- 工具注册表：名字 → 函数和参数 schema；参数先校验再执行。
- 终止：模型给出最终答案、达到最大步数、预算耗尽。
- 工具异常不要让循环崩溃，把错误信息作为工具结果返回给模型。
- [参考实现 · code-eng-001.py](solutions/code-eng-001.py)

**追问链**：
1. 支持并行工具调用要改哪里？→ 模型一次返回多个调用时并发执行，按调用 ID 把结果对应回去。
2. 怎么检测死循环？→ 记录最近若干次（工具名, 参数）的哈希，重复出现时提示模型或终止。

**易错点**：
- 工具结果没带上调用 ID，多个调用时模型无法对应。

</details>

## code-eng-002 实现令牌桶限流器。输入桶容量 C、每秒补充速率 r，初始满桶。实现 try_acquire(n)，返回布尔值，失败时不扣减令牌
- level: 1
- tags: [harness, inference]

<details><summary>答案</summary>

**一句话答案**：桶容量 C、速率 r；每次请求先按距上次的时间补充 token（不超过 C），够就扣减放行，不够就拒绝或等待。

**要点**：
- 惰性补充：不用定时器，请求到来时按时间差计算。
- 线程安全：补充和扣减要在同一把锁内。
- 按 token 数限流（LLM 场景）时，扣减量是请求的预估 token 数。
- [参考实现 · code-eng-002.py](solutions/code-eng-002.py)

**追问链**：
1. 分布式下怎么做？→ 用 Redis 加 Lua 脚本，保证补充和扣减原子执行。
2. 和漏桶的区别？→ 令牌桶允许突发（最多 C），漏桶以恒定速率输出。

**易错点**：
- 用整数秒计算时间差，精度不够。

</details>

## code-model-005 手写 RoPE：给 q、k 加旋转位置编码，输入 (B, h, T, d)、位置 (T,)
- level: 2
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：按 θ_i = base^(−2i/d) 算每对维度的频率，角度为位置×θ_i；把 q、k 的每两维看成复数乘 e^(i·mθ)，即 x1·cos − x2·sin、x1·sin + x2·cos。

**要点**：
- 频率：i = 0…d/2−1，`inv_freq = base ** (-arange(0, d, 2) / d)`，base 原文为 10000。论文写作 θ_i = 10000^(−2(i−1)/d)，i 从 1 开始，两者一致。
- 角度表 `ang = pos[:, None] * inv_freq[None]`，形状 (T, d/2)；cos、sin 可以预计算并缓存。
- 论文式 34 的高效写法：`R·x = x ⊙ cos + rotate(x) ⊙ sin`，原文配对是相邻两维 (x1, x2)、(x3, x4)…，rotate 把每对变成 (−x2, x1)。
- 很多开源实现把前一半和后一半配对（rotate_half：`cat(-x[d/2:], x[:d/2])`），cos、sin 也要按同样方式拼成 (T, d)。两种配对数学等价，但权重必须和训练时一致。
- 只作用在 q、k 上，不作用在 v 上；旋转是正交变换，向量长度不变。
- 验证方法：位置 (m, n) 和 (m+c, n+c) 的 q·k 相等，说明内积只依赖相对距离。
- [参考实现 · code-model-005.py](solutions/code-model-005.py)

**追问链**：
1. 解码时用了 KV Cache，新 token 的 RoPE 怎么算？→ 连续前缀未淘汰时可用缓存长度作为下一个位置。窗口淘汰后需按模型的位置规则跟踪实际位置。k 在写入缓存前就旋转好，缓存里存的是旋转后的 k，之后不再重算。
2. Position Interpolation 在代码里改哪一行？→ 把位置下标除以扩展倍数 s 再乘频率，等价于角度整体缩小 s 倍；NTK 类做法改的是 base。
3. 为什么说低维转得快、高维转得慢？→ θ_i 随 i 指数变小，i 小的维度对每个位置转过的角度大，编码局部位置；i 大的维度周期很长，编码远距离。

**易错点**：
- 相邻配对的 cos、sin 和 rotate_half 的配对混用。实测混用后内积不再只依赖相对距离，模型输出会悄悄变差而不报错。
- prefill 和 decode 的位置不连续，例如 decode 时位置从 0 重新数，或比缓存长度差一。位置整体从 1 开始本身不是 bug：所有位置平移同一个常数，内积只看相对距离，结果不变。

</details>

## code-model-006 手写 RMSNorm，输入 (B, T, D)
- level: 1
- tags: [core, training, inference]

<details><summary>答案</summary>

**一句话答案**：在最后一维算均方根 sqrt(mean(x²) + eps)，用它除 x，再乘可学习的缩放 g (D,)；不减均值，也没有偏置。

**要点**：
- `y = x / sqrt(mean(x**2, dim=-1, keepdim=True) + eps) * g`，g 初始化为 1。
- 和 LayerNorm 比：LayerNorm 先减均值再除标准差，并有偏置 β；RMSNorm 去掉了中心化和偏置，少一次规约，计算更省。
- eps 放在开方里面，常见取值 1e-6 或 1e-5。
- 混合精度下常把 x 转成 FP32 算方差，归一化后再转回原精度，最后乘 g。
- 验证：g 全为 1 时，输出每个位置的 mean(y²) 约等于 1。
- [参考实现 · code-model-006.py](solutions/code-model-006.py)

**追问链**：
1. Pre-Norm 和 Post-Norm 的区别？→ Pre-Norm 是 `x + f(norm(x))`，残差主干不经过归一化，深层训练更稳；Post-Norm 是 `norm(x + f(x))`，深了需要 warmup 等技巧。
2. 为什么在 FP16 下直接算会出问题？→ x² 求和可能溢出或丢精度，所以先升到 FP32 算统计量。

**易错点**：
- 在 batch 或序列维度上求均值，变成了 BatchNorm 的口径。
- keepdim 没留，广播时形状对不上。

</details>

## code-model-007 手写带 KV Cache 的批量贪心解码。输入模型、左填充的 prompt、最大新增长度和 EOS，返回每条序列的完整 token 列表，保留输入和首次生成的 EOS
- level: 2
- tags: [core, inference]

<details><summary>答案</summary>

**一句话答案**：预填充时缓存各层的 K、V。每步取最后一个位置的最大 logit 对应的 token，逐行更新结束标记，直到全部生成 EOS 或达到长度上限。

**要点**：
- 每层各有一份 K、V，形状为 `(B, n_kv, T_cache, d_h)`。新位置的 Q 只在当前步使用，后续只需要缓存 K、V。
- 预填充需要因果掩码与填充掩码。单步解码只有一个新位置，无需额外遮挡未来位置，仍须屏蔽左侧填充位置。
- 位置编号应延续预填充时的约定。示例使用标准 RoPE，同一行的有效位置整体平移不改变相对距离，所以可沿用包含左填充的缓存长度。使用绝对位置嵌入时，应按各行有效长度计算。
- 这里保留原始输入中的左填充，并假设填充标识只用于占位。长度上限为零时原样返回。需要生成时，每行至少有一个有效输入。

```text
if max_new == 0: return copy(prompt_ids)
out = prompt_ids 的逐行副本
finished = 每行一个 False
logits, cache = model(prompt_ids, cache=None)
for step in range(max_new):
    nxt = argmax(logits[:, -1], axis=-1)
    仅向未结束的行追加 nxt，若新 token 为 EOS 则将该行标为结束
    if all(finished) or step + 1 == max_new: break
    feed = where(finished, pad_id, nxt)
    logits, cache = model(feed[:, None], cache=cache)
return out
```

- 验证：逐步 decode 的每一步输出，应和把完整序列一次性带因果 mask 前向的对应位置相同。
- [参考实现 · code-model-007.py](solutions/code-model-007.py)

**追问链**：
1. 为什么 decode 阶段受显存带宽限制？→ 每步只算一个 token，算量小，却要读全部权重和整份 KV Cache。
2. 缓存预先分配和每步 concat 有什么差别？→ 每步 concat 会反复分配和拷贝，开销随长度增长；预分配最大长度后按下标写入更省，但浪费显存，这是 PagedAttention 要解决的问题。
3. 批里一条先结束了怎么办？→ 用 finished 标记，后续步骤给它填 pad 并忽略输出；服务端用连续批处理把它的位置让给新请求。

**易错点**：
- decode 时位置编码从 0 开始。
- 输出 EOS 后没停，或者把 EOS 之后的 pad 也算进结果。

</details>

## code-model-008 手写 top-k / top-p 采样：输入 logits (B, V)、temperature、k、p，输出下一个 token
- level: 1
- tags: [core, inference]

<details><summary>答案</summary>

**一句话答案**：先按温度缩放，再做 top-k。按剩余概率降序取达到 p 的最短前缀，最后归一化采样并返回原词表中的下标。

**要点**：
- 温度必须有限且非负。正温度极小时先减去行内最大值再除温度，保证最大项为零，避免正数除以极小值产生正无穷。
- 阈值式 top-k 屏蔽严格小于第 k 大值的项，并列时可能保留多于 k 项。本题约定 `k=0` 或 `k≥V` 时不截断。
- top-p 在 top-k 的剩余候选上计算，`0≤p≤1`。相同分数按原下标排序，`p=0` 只保留首项，`p=1` 不再截断。

```text
z, idx = stable_sort(scaled_logits, descending=True)
weights = exp(z - z[..., :1])
cumulative = cumsum(weights, axis=-1)
keep[..., 0] = True
keep[..., 1:] = cumulative[..., :-1] < p * cumulative[..., -1:]
把未保留的项设为 -inf，再按 idx 还原原始下标
```

- 直接比较前一项的累计权重和目标质量，可以保留首次达到阈值的 token，避免用累计和减去当前概率造成额外的舍入误差。
- 例：概率 [0.5, 0.3, 0.15, 0.05]、p = 0.7，保留前两个，重新归一化为 [0.625, 0.375]。
- 温度为零时取 argmax。若整行都被屏蔽，应先报告没有合法候选。用均匀随机数 u∈[0,1) 从累计分布采样时，选累计概率严格大于 u 的首项，避免 u=0 时选中零概率项。
- [参考实现 · code-model-008.py](solutions/code-model-008.py)

**追问链**：
1. top-p 相比 top-k 好在哪？→ 保留集合大小随分布形状变化：分布集中时保留少数候选，分布平坦时通常需要更多候选。top-k 的目标数量固定，但阈值处可能并列。
2. 温度放在截断前后有区别吗？→ 有。温度改变分布形状，top-p 的保留集合会跟着变；常见实现是先温度后截断。
3. 批量实现时排序太贵怎么办？→ 若原本就要求 top-k，可先压缩到保留的实际候选再做 top-p。单独要求 top-p 时，额外加 top-k 可能改变采样分布。

**易错点**：
- 直接删掉累计概率首次超过 p 的项，可能使保留总量不足甚至没有候选。阈值式 top-k 可能保留多于 k 项，因为第 k 大的值可能并列。
- 截断后忘了按原下标还原，采到的 token id 是排序后的位置。

</details>

## code-model-009 手写 PPO 的 clip 策略 loss 和价值 loss：输入新旧 logprob、优势、新旧价值、回报目标、mask，形状都是 (B, T)
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：ratio 为新旧概率比，策略 loss 取 −min(ratio·A, clip(ratio)·A)；价值 loss 为 (V−R)²，可对 V 做 clip；都按 mask 平均。

**要点**：
- 论文式 7：L^CLIP = E[min(r·Â, clip(r, 1−ε, 1+ε)·Â)]，要最大化，所以代码里取负号当 loss；论文建议 ε = 0.2。
- 论文式 9：总目标 L^CLIP − c1·L^VF + c2·S，L^VF = (V_θ(s_t) − V_t^targ)²，S 是熵。写成 loss 就是 `pg_loss + c1 * v_loss - c2 * entropy`。
- 价值 clip 是常见开源实现的做法，不是论文式 9 的内容：`v_clip = v_old + clip(v - v_old, -ε_v, ε_v)`，`v_loss = 0.5 * max((v - R)², (v_clip - R)²)`。
- 回报目标 R = A + V_old（GAE 算出来的），在 rollout 时算好，更新时是常数。
- 优势常在整个 batch 的有效 token 上做均值方差归一化。参考实现默认开启。若只有一个有效位置，中心化后优势为零。单独验证裁剪时可关闭归一化，例如概率比为 1.5、优势为 1、ε 为 0.2 时，策略损失为 −1.2。
- 验证：A > 0 且 ratio > 1+ε 时策略 loss 对 logp_new 的梯度为 0；A > 0 且 ratio < 1−ε 时梯度不为 0。
- 常加监控：`clipfrac = mean(|ratio − 1| > ε)` 和近似 KL。
- [参考实现 · code-model-009.py](solutions/code-model-009.py)

**追问链**：
1. 为什么要取 min，而不是只 clip？→ min 让目标成为未 clip 目标的下界：朝有利方向走太远时被截断，变坏的方向保留梯度，可以纠正回来。
2. 为什么 ratio 用 logprob 相减再 exp？→ 直接用概率相除数值不稳，概率很小时会下溢。
3. LLM 的 PPO 里 KL 放在哪？→ 常见做法是把每个 token 的 KL 惩罚加进奖励，再算 GAE；GRPO 则把 KL 直接放进 loss。

**易错点**：
- logp_old 没有 detach，或者每个 epoch 都重新计算，ratio 恒为 1。
- 回报目标在更新时用当前价值重新算，目标随参数移动。

</details>

## code-model-010 手写 GAE：输入 rewards、values、next_values、dones、truncated，形状 (T,)，输出优势和回报目标
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：从后往前递推 δ_t = r_t + γV(s_{t+1}) − V(s_t)，A_t = δ_t + γλA_{t+1}；终止时不自举且切断递推，截断时仍自举但切断递推；R = A + V。

**要点**：
- 公式来自 GAE 论文：δ_t = r_t + γV(s_{t+1}) − V(s_t)，Â_t = Σ_l (γλ)^l δ_{t+l}。PPO 论文式 11、12 是长度为 T 的截断版本，最后一步用 V(s_T) 自举。
- 递推骨架：

```
last = 0
for t in reversed(range(T)):
    delta = r[t] + gamma * next_v[t] * (1 - done[t]) - v[t]
    last  = delta + gamma * lam * (1 - done[t]) * (1 - trunc[t]) * last
    A[t]  = last
R = A + v
```

- 终止（done）：环境真的结束了，没有未来回报，δ 里不自举，递推也在这里切断。
- 截断（时间上限、rollout 片段末尾）：环境没结束，δ 里仍要用最后观测的 V(s_{t+1}) 自举；递推在 episode 边界处切断，不把下一个 episode 的优势传回来。
- 片段末尾的 next_v 用最后一个观测的价值估计，不填 0。
- 验证：λ = 0 时 A_t = δ_t；λ = 1 且无边界时 A_t 等于折扣回报（末尾自举）减 V(s_t)。
- [参考实现 · code-model-010.py](solutions/code-model-010.py)

**追问链**：
1. λ 怎么影响偏差和方差？→ λ 接近 0 只看一步，方差低，V 不准时有偏；λ 接近 1 接近蒙特卡洛回报，无偏但方差高。PPO 论文 MuJoCo 实验用 γ = 0.99、λ = 0.95。
2. LLM 只在最后一个 token 有奖励时怎么用？→ 每个 token 是一步，奖励放在最后一个有效 token 上，其他步奖励为 0（加了 KL 惩罚时每步还有 −β·KL）；pad 位置要 mask 掉。
3. 截断也当 done 处理有什么后果？→ 把“还没结束”当成“没有未来回报”，价值被系统性低估，时间上限附近的状态学到错误的估值。

**易错点**：
- 用 values[t+1] 当 next_value，episode 边界处拿到了下一个 episode 的第一个状态。
- 优势归一化之后再算 R = A + V，回报目标被改变了。

</details>

## code-model-011 手写 BPE 训练：输入词频表 {词: 次数} 和合并次数 n，输出合并规则列表。相邻对次数相同时优先选第二项为独立词尾标记的对，再取字典序最小的一对
- level: 2
- tags: [core]

<details><summary>答案</summary>

**一句话答案**：把每个词拆成字符序列加词尾标记；每轮按词频统计所有相邻对的出现次数，取最高频的一对合并成新符号，在所有词里替换，记下这条规则，重复 n 轮。

**要点**：
- 初始化：`vocab = {tuple(w) + ('</w>',): c}`，词尾标记区分词中和词尾的同一片段。
- 每轮统计：遍历每个词的相邻对，计数加上该词的词频，不是加 1。
- 替换：从左到右扫描，遇到最佳对就合并并跳过两个位置，否则保留一个。
- 编码新文本时按学到的合并顺序依次应用，顺序就是优先级。
- 例：{low: 5, lower: 2, newest: 6, widest: 3}，平局规则取“计数最高 → 词尾优先 → 字典序最小”。首轮 (t, </w>)、(e, s)、(s, t) 各 9 次，(w, e) 只有 8 次，词尾优先选出 (t, </w>)；第二轮 (e, s) 与 (s, t</w>) 各 9 次，按字典序选 (e, s)；第三轮合并 (es, t</w>)，得到 est</w>。换成“先合并靠左的对”之类的平局规则，第二、三轮会变成经典写法里的 (s, t</w>)、(e, st</w>)，结果符号相同但规则列表不同。平局规则必须写死，否则同一份词频会得到不同的合并序列。
- 没有相邻对可合并时提前结束。
- [参考实现 · code-model-011.py](solutions/code-model-011.py)

**追问链**：
1. 每轮全量重新统计太慢怎么办？→ 维护对计数和“对 → 出现在哪些词”的倒排索引，合并后只更新受影响的词和相邻对。
2. 字节级 BPE 改了什么？→ 初始符号从字符换成 256 个字节，任何字符串都能编码；通常先用正则预分词，防止跨空格、跨标点合并。
3. 词表大小怎么取舍？→ 更大的词表通常能缩短序列，也会增大嵌入层与输出层。实际延迟取决于两部分开销，低频 token 还可能缺少训练样本。

**易错点**：
- 重叠的对计数和替换口径不一致：“aaaa” 里 (a, a) 统计出 3 次，实际只能合并 2 次。
- 替换时用字符串 replace，把 “a b” 误合并进别的符号里。

</details>

## code-model-012 手写 GQA 的 KV 头复制：K、V 形状 (B, n_kv, T, d)，复制成 (B, n_q, T, d)
- level: 1
- tags: [core, inference]

<details><summary>答案</summary>

**一句话答案**：每个 KV 头服务连续的 rep = n_q/n_kv 个 Q 头：在头维度用 repeat_interleave 把每个 KV 头连续复制 rep 次，Q 头 j 对应 KV 头 j // rep。

**要点**：
- 前提 n_q 能被 n_kv 整除，组大小 `rep = n_q // n_kv`。
- 写法：`k[:, :, None].expand(B, n_kv, rep, T, d).reshape(B, n_q, T, d)`，等价于 `repeat_interleave(k, rep, dim=1)`；expand 不拷贝内存，reshape 时才物化。
- 缓存里只存 n_kv 个头，复制只在算注意力时做，省下的就是 KV Cache 的 n_q/n_kv 倍。
- rep = 1 是 MHA，n_kv = 1 是 MQA。
- 更省的做法不复制：把 Q reshape 成 (B, n_kv, rep, T, d)，和 K 直接广播相乘。
- [参考实现 · code-model-012.py](solutions/code-model-012.py)

**追问链**：
1. 为什么不用 `repeat`（tile）？→ tile 得到的顺序是 [0, 1, 0, 1]，Q 头和 KV 头的对应关系错了，和预训练权重不匹配。
2. 已有 MHA 权重怎么转成 GQA？→ GQA 论文的做法是把同组的 K、V 头做均值池化，再用约 5% 的预训练计算量继续训练。

**易错点**：
- 在 T 维度上复制。
- 在写入缓存之前复制，KV Cache 没有省下来。

</details>

## code-model-013 手写带 loss mask 的交叉熵：输入 logits (B, T, V)、input_ids (B, T)、每个 token 的角色，只在 assistant token 上算 loss
- level: 1
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：logits 去掉最后一位、labels 去掉第一位做错位；非 assistant 位置的 label 置为 −100；交叉熵只在有效 token 上求和，再除以有效 token 数。

**要点**：
- 错位：位置 t 的 logits 预测 t+1 的 token，`logits[:, :-1]` 对 `labels[:, 1:]`，mask 也按目标 token 对齐取 `[:, 1:]`。
- mask 规则：system、user、工具结果为 0；assistant 的回复、思考和工具调用为 1，结束符也为 1，否则模型学不会停。
- 先把标签转成有符号整数，再对不参与监督的位置写入 −100。移位后按有效目标求交叉熵。若该批没有有效目标，返回损失 0 和有效数 0，合并批次时跳过。
- 公式：loss = −Σ m_t·log p(x_t | x_<t) / Σ m_t。
- mask 从 chat template 渲染时的角色区间得到，不要靠在 token 序列里搜角色字符串。
- 数值稳定：用 log_softmax，不要先 softmax 再取 log。
- [参考实现 · code-model-013.py](solutions/code-model-013.py)

**追问链**：
1. 梯度累积时按 micro-batch 平均有什么问题？→ 每个 micro-batch 的有效 token 数不同，先各自平均再平均，会改变 token 的权重；要按全局有效 token 数归一化。
2. packing 之后要注意什么？→ 阻止跨样本注意力，并排除跨样本的首标签。仅重置位置编号不能保证隔离，除非内核据此重建边界。按 token 平均时长样本权重更大。
3. 多轮样本只算最后一轮会怎样？→ 前面几轮 assistant 回复浪费了；主流做法是所有 assistant 轮都算。

**易错点**：
- 没做错位，模型在学“复制当前 token”。
- 结束符被 mask 掉，推理时一直往下写。

</details>

## code-eng-003 实现带抖动的指数退避重试：retry(fn, max_attempts, base, cap)
- level: 1
- tags: [harness]

<details><summary>答案</summary>

**一句话答案**：第 i 次尝试失败后，从 0 到 min(cap, base·2^(i−1)) 均匀取等待时间。只重试可恢复且可安全重复的请求。

**要点**：
- 退避上限 cap 防止等待无限增长；Full Jitter 让并发客户端的重试时间错开，避免同时重试打垮下游。
- 只重试可重试错误：超时、429、5xx、连接错误；参数错误、401、403 直接抛出。
- 服务端给了 Retry-After 时优先用它。
- 每次调用前先检查截止时间。若等待后已无法在截止时间前启动，立即返回。同步重试器不能中断正在执行的函数，底层调用还需设置超时。
- 最后一次失败要抛出原始异常，并带上尝试次数，方便排查。
- [参考实现 · code-eng-003.py](solutions/code-eng-003.py)

**追问链**：
1. 为什么加抖动？→ 不加抖动时，同一时刻失败的客户端会在同一时刻重试，形成一波波同步的流量尖峰；加抖动把重试摊开。
2. 多层都重试会怎样？→ 次数相乘放大负载，五层各试三次，底层负载是 243 倍；只在一层重试，并用重试预算限制重试占比。
3. 超时了能直接重试吗？→ 超时不等于没执行。有副作用的调用要带幂等键，下游不支持幂等就先查询是否已执行。

**易错点**：
- 对所有异常都重试，包括参数错误。
- 用 `time.sleep` 阻塞异步事件循环，应该用 `await asyncio.sleep`。

</details>

## code-eng-004 实现 LRU 缓存：get(key) 和 put(key, value) 都是 O(1)，容量满时淘汰最久未使用的项
- level: 1
- tags: [harness, inference]

<details><summary>答案</summary>

**一句话答案**：哈希表存 key → 双向链表节点，链表按访问时间排序；get 命中就把节点移到表头，put 时更新或插入表头，超出容量就删表尾节点并从哈希表移除。

**要点**：
- 用头尾哨兵节点，插入和删除不用判断空链表。
- get 也算“使用”，要移动节点；put 已存在的 key 时更新值并移动，不增加计数。
- 淘汰时要同时删链表节点和哈希表里的 key，所以节点里要存 key。
- Python 里可以用 `OrderedDict` 的 `move_to_end` 和 `popitem(last=False)`，面试一般要求手写链表。
- 多线程使用时 get 也会改链表，读写都要加锁。
- [参考实现 · code-eng-004.py](solutions/code-eng-004.py)

**追问链**：
1. 要支持 TTL 怎么改？→ 节点存过期时间，get 时发现过期就删除并当作未命中；再加定期清理，防止过期项占着容量。
2. 按字节而不是按条数限制容量？→ 记录每项大小和总大小，put 后循环淘汰表尾直到总大小不超过上限；单项超过上限时直接拒绝缓存。
3. LRU 有什么缺点？→ 一次大范围扫描会把热点数据全挤出去；LRU-K、2Q 等方案要求访问多次才进入热区。

**易错点**：
- 节点里没存 key，淘汰时无法从哈希表删除。
- capacity 为 0 时 put 后没有立即淘汰。

</details>

## code-eng-005 实现流式工具调用增量的拼接与解析：输入 OpenAI 兼容格式的 单个回复选项的 chunk 流，输出完整的工具调用列表
- level: 2
- tags: [harness, inference]

<details><summary>答案</summary>

**一句话答案**：按 index 累积每个工具调用：id 出现时记下，name、arguments 按片段拼接；流结束（finish_reason 为 tool_calls）后再整体解析 JSON 并校验。

**要点**：
- 按 `index` 聚合，不按 id：后续分片通常只带 index 和 arguments 片段，不再带 id。
- 一次回复可能有多个并行调用，每个 index 一份缓冲，输出时按 index 排序。若工具名分成两个相同的 `go` 片段，增量模式应拼成 `gogo`。仅协议明确重复全量字段时才按整值去重。
- arguments 分片不是合法 JSON，不能逐片解析；需要提前展示时用容错的增量解析器，执行工具一定等完整参数。
- 同一条流里文本 content 和 tool_calls 可能都出现，要分开累积。
- 解析失败或不符合 schema 时，不要崩溃，把错误作为工具结果返回给模型，让它重新生成调用。
- 流在 finish_reason 之前中断，缓冲里的调用视为不完整，不能执行。
- [参考实现 · code-eng-005.py](solutions/code-eng-005.py)

**追问链**：
1. 服务端怎么从模型原始文本解析出工具调用？→ 按模型的标记（如 `<tool_call>`）识别；流式时要扣住可能是半个起始标签的后缀，不能先当普通文本吐出去。
2. 参数为空字符串怎么办？→ 当作 `{}` 处理，再按 schema 检查必填字段。
3. 怎么测试这段代码？→ 把一个完整调用随机切成多段、多个调用交错下发，断言拼接结果和原始调用一致；再测截断和非法 JSON。

**易错点**：
- 用 `=` 覆盖 arguments 而不是 `+=` 拼接。
- 每个 chunk 都尝试 `json.loads` 并在失败时报错。

</details>

## code-eng-006 实现按工具描述做 top-k 检索选工具：select_tools(query, tools, k)，每个工具有名字、描述和参数 schema
- level: 2
- tags: [harness]

<details><summary>答案</summary>

**一句话答案**：按权限筛选工具，再按查询与工具描述的相关性取前 k 项。常驻工具与搜索工具也必须通过权限检查。

**要点**：
- 索引文本用“名字 + 描述 + 参数说明”，不只用名字；工具更新时重建对应向量。
- 相似度：向量归一化后点积即余弦；工具数很多时用向量库或 `argpartition` 取 top-k，不必全排序。
- 已授权的常驻工具不占检索名额。单独传入的搜索工具适用相同的访问规则，搜索结果也应按当前权限过滤。
- 权限过滤在交给模型之前做，不让模型看到无权使用的工具。
- 可以和 BM25 混合：工具名、专有名词用关键词检索更准。
- 输出顺序尽量稳定，比如按工具名排序，减少前缀缓存失效。
- [参考实现 · code-eng-006.py](solutions/code-eng-006.py)

**追问链**：
1. 检索漏召回怎么办？→ 保留一个“搜索工具”的工具，模型发现缺工具时可以自己搜；同时单独统计检索召回率。
2. 怎么评测这一层？→ 构造“请求 → 应该用的工具”标注集，看 recall@k；不要只看端到端成功率，否则分不清是没检索到还是检索到了没选对。
3. 多轮对话时 query 用什么？→ 只用最后一句容易丢上下文，常用最近几轮拼接或让模型改写出当前意图。

**易错点**：
- 先取 top-k 再做权限过滤，过滤后剩下的工具太少。
- 向量没归一化就用点积当余弦相似度。

</details>

## code-eng-007 实现简单的语义缓存：lookup(query) 和 store(query, answer)，嵌入相似度达到阈值就命中
- level: 2
- tags: [harness, inference]

<details><summary>答案</summary>

**一句话答案**：存 (嵌入, 回答, 租户, 过期时间)；查询时嵌入 query，只在同租户、未过期的条目里找余弦相似度最高的一条，达到阈值才返回；含工具调用或有副作用的回答不写入。

**要点**：
- 缓存键由租户、所需权限和规范化后的文本组成。先检查租户、调用者权限、过期时间和实体是否匹配，再对合格项比较相似度。增加一个实体不匹配的高分候选时，合格答案及其分数都应保持不变。
- 写入前过滤：不缓存带工具调用、有副作用、未通过校验的回答。
- 命中只更新访问顺序，不延长 TTL。先移除过期项，再按 LRU 淘汰。写入和返回时保留独立副本，防止调用者修改已缓存的答案。
- 相似但不同的风险：“查询订单A21的信息”和“查询订单A22的信息”可能向量很近，应先核对订单编号。示例只抽取常见编号和带引号的文本，实际服务还需按业务字段校验对象与访问范围。
- 阈值按误报率定：在真实流量样本上标注“该命中 / 不该命中”，再选阈值，不能按命中率定。
- 条目多时用向量库做近似最近邻，不要线性扫描。
- [参考实现 · code-eng-007.py](solutions/code-eng-007.py)

**追问链**：
1. 为什么 Agent 里语义缓存适用面小？→ 每轮上下文都不同，适合的只有无状态、事实稳定的单轮问答；多轮任务更该依赖前缀缓存。
2. 语义缓存和前缀缓存的区别？→ 正确实现的前缀缓存复用相同前缀的计算，仍需按模型版本和适配器区分缓存键。语义缓存在网关跳过整次调用，相似不等于相同，会答错。
3. 缓存了一条错误回答怎么办？→ 支持按条删除，并且只缓存通过校验或被用户认可的回答。

**易错点**：
- 只看相似度，不看租户和过期时间。
- 拿最相似的一条就返回，忘了和阈值比较。

</details>

## code-model-014 手写 MoE 路由与负载均衡：输入 hidden (T, h)、门控权重 (h, E)、top-k、capacity factor，输出每个 token 的专家与权重 (T, k)、被丢弃的 token 和 Switch 辅助损失
- level: 2
- tags: [training, inference]

<details><summary>答案</summary>

**一句话答案**：softmax 后取 top-k，容量 C = ⌈CF·k·T/E⌉。按路由优先级分配，只丢超容量的分配。负载损失按截断前的分配计算。

**要点**：
- 路由概率 p = softmax(x·W_g)，形状 (T, E)；top-k 得到下标 (T, k)。
- 门控值：top-1 用未归一化的 p_i（Switch）；top-2 在选中的两个里归一化（GShard）。top-1 若也归一化，门控恒为 1，主任务损失传不到路由器，路由器只剩辅助损失的梯度，学不到“哪个专家更适合这个 token”。
- 排位按 GShard 算法 1：先给所有 token 的第 1 选择占位，再排第 2 选择；专家满了，后到的分配被丢弃，门控置 0。k 个分配全被丢的 token，输出就是残差 x。
- f_i 是分到专家 i 的分配比例（按 argmax 或 top-k 计，不可导），P_i 是 p_i 的批内平均（可导）。均匀时 Σ f_i·P_i = 1/E，乘 E 后损失恰好是 α，和专家数无关。
- 梯度只经过 P：∂L/∂z_{t,j} = (αE/T)·p_{t,j}·(f_j − Σ_i f_i·p_{t,i})，负载高于加权平均的专家 logit 被往下压。
- [参考实现 · code-model-014.py](solutions/code-model-014.py)

**追问链**：
1. 为什么用 f·P 而不是 f²？→ E·Σ f_i² = 1 + CV(f)²，是想压的目标，但 f 来自 argmax 不可导；把其中一个 f 换成可导的 P 得到替身，GShard 用平均门控做的是同一个替换。
2. CF 怎么取？→ CF 越大丢得越少，但缓冲区按 C 分配，空位照样占显存、参与计算；均匀随机路由下 CF = 1 仍会丢几个百分点，ST-MoE 推荐训练 top-2、CF = 1.25，评估时可调大。
3. 有容量上限时同一条样本放进不同 batch 输出会变吗？→ 会。是否被丢取决于排在前面的同专家 token；评估和推理用更大的 CF 或不丢弃的实现。
4. 不想用辅助损失怎么办？→ DeepSeek-V3 的偏置法：每步按整批负载给过载专家的偏置减 γ、欠载的加 γ，偏置只影响“选谁”，门控值仍用原始分数。

**易错点**：
- 若题设要求保留原权重，丢弃部分分配后重新归一化会改变剩余专家的贡献。
- f 按容量截断之后的分配统计，过载专家的负载被低估，辅助损失压不下它。
- 容量用 T/E 而忘了乘 k，top-2 时缓冲区只有一半。

</details>

## code-model-015 手写投机解码的接受规则：输入草稿 token (γ,)、草稿分布 q (γ, V)、目标分布 p (γ+1, V)，输出本轮产出的 token
- level: 2
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：按 min(1,p/q) 接受。首次拒绝时从归一化的正残差 (p−q)₊ 重采并丢弃后缀。全接受时再从目标模型采一个 token。

**要点**：
- 实现：r ~ U(0, 1)，r·q(x) < p(x) 就接受，避开除以 0；每轮产出 1 到 γ+1 个 token。
- 证明：接受路径贡献 q·min(1, p/q) = min(p, q)；拒绝总概率是 1 − β，β = Σ min(p, q)，修正分布归一化常数恰好也是 1 − β，拒绝路径贡献 p − min(p, q)；两项相加为 p。
- 关键事实：修正分布不依赖被拒的是哪个草稿 token，所以拒绝后不能从 p 重采。
- 第一次拒绝后，后面的草稿以错误的前缀为条件，目标在那些位置算的 p 也一样，只能丢掉。
- p、q 都是温度、top-k、top-p 调整之后实际采样用的分布；温度 0 时规则退化成比对 argmax。
- 验证方法：小词表、二元模型做目标和草稿，生成几万条长度为 2 的序列，每格频率和目标自回归的精确概率比较，容差按 √(e(1−e)/S) 推。
- [参考实现 · code-model-015.py](solutions/code-model-015.py)

**追问链**：
1. 接受概率 β 和两个分布什么关系？→ β = Σ min(p, q) = 1 − TV(p, q)，草稿越接近目标接受越多。
2. 引擎报的接受率只有 0.59，真实 α 是 0.8，为什么？→ 分母用了草稿提出数，第一次拒绝之后的草稿根本没被检验；应按“接受数 / 检验数”算，或直接看每轮平均产出。
3. 为什么开投机后贪心输出也可能和不开时不同？→ 分布等价是数学保证，计算图和 batch 不同带来数值差异，贪心时一个 token 变了后面全分叉；比较统计量，不要逐 token 比单次输出。
4. 拒绝后 KV Cache 怎么处理？→ 目标和草稿的缓存都截断到实际接受的长度；全部接受时草稿还没处理 x_γ 和 bonus token，下一轮先补上。

**易错点**：
- 拒绝后直接从 p 重采，输出偏向草稿高估的 token。
- 接受概率写反成 min(1, q/p)。
- 记录的 q 不是草稿实际采样用的分布（草稿做了 top-k 或不同温度），贪心测试发现不了。

</details>

## code-model-016 手写约束解码的 logits 掩码：输入正则描述的有限状态机和多字符 token 词表，每步输出合法 token 集合并把其余 logits 置为 −inf
- level: 3
- tags: [inference, harness]

<details><summary>答案</summary>

**一句话答案**：正则编译成字符级 DFA 并删掉死状态；对每个状态逐字符走完每个 token，全程有转移才合法，记下终点状态做成索引；运行时查表置 −inf，EOS 只在接受态合法。

**要点**：
- 正则 → NFA → 子集构造 DFA；删掉到不了接受态的状态，否则字符合法也会走进死胡同。
- 一个 token 跨越多次转移：逐字符走 `δ(s, c)`，任一步没有转移就不合法，走完停在 s'，记 index[s][token] = s'。
- 预计算索引（Outlines 的做法）：运行时每步只查表，不再逐 token 扫词表，平均 O(1)。
- EOS 只在接受态合法；接受态之后没有别的 token 可接时，只剩 EOS。空字符串 token 不推进状态，要排除。
- token 级死状态：字符级可达，但词表里没有 token 能继续（例如只有 `ab` 没有单独的 `d`）；预处理时反复删掉通向无出路状态的 token，保证每个可达状态至少有一个合法 token。
- 采样后用采到的 token 推进状态；只要生成以 EOS 结束，输出一定完全匹配正则。
- [参考实现 · code-model-016.py](solutions/code-model-016.py)

**追问链**：
1. JSON 任意嵌套能用 FSM 吗？→ 不能，FSM 记不住任意深的括号，需要栈（下推自动机）；schema 固定时可以展开成有限深度的正则。
2. XGrammar 怎么把 PDA 的掩码也做快？→ 只看栈顶就能判定的上下文无关 token 预先算好按栈顶缓存，要看更深栈的上下文相关 token 运行时再跑 PDA，后者不到 1%。
3. 开了约束还解析失败，可能是什么原因？→ max_tokens 截断不归文法管；工具调用 auto 模式下没设 strict，根本没加约束。
4. 和投机解码一起用要注意什么？→ 草稿 token 也要过文法检查；验证失败回退时文法状态要同步回滚，否则下一轮从错误状态出发。

**易错点**：
- 只检查 token 第一个字符，多字符 token 走到一半非法也放行。
- EOS 在任何状态都合法，模型提前结束得到半截 JSON。
- 没删死状态，生成走进没有出路的状态后掩码全为 −inf，softmax 得到 NaN。

</details>

## code-eng-008 实现 Trace 采样器：头部采样 keep_head(trace_id, rate) 和尾部采样 on_span(span)，处理缓冲上限和超时未结束的 Trace
- level: 2
- tags: [harness, evaluation]

<details><summary>答案</summary>

**一句话答案**：头部按 trace_id 的稳定哈希决定，同一 Trace 处处一致；尾部缓冲到根 Span 结束或超时再决定，出错或慢的必留、其余按比例；缓冲满驱逐最老的并当场决定。

**要点**：
- 哈希用 sha256 这类稳定函数，不用 Python 的 `hash()`：它按进程加盐，各服务算出的结果不同。
- 头部采样无状态、可在 SDK 里做；同一 trace_id 在 rate 变大时只会从丢变留，不同服务独立用不同采样率时可能得到残缺 Trace。要保持同一决定，应传播上游采样结果。
- 尾部决定看整条 Trace：任一 Span 出错就算出错；时长是最早开始到最晚结束，不是根 Span 自己的字段。
- 超时：首个 Span 到达后超过 decision_wait 还没结束，按已有 Span 决定。决定记进有上限的 decision cache，晚到的 Span 沿用之前的决定。
- 缓冲上限 max_traces：满了驱逐最老的 Trace，驱逐前先按已有数据决定，出错的照样留，不悄悄丢。
- 缓冲里同时有约“到达率 × decision_wait”条 Trace（Little 定律），按它配 max_traces。
- 关闭时 flush：缓冲里剩下的全部按已有数据决定。
- [参考实现 · code-eng-008.py](solutions/code-eng-008.py)

**追问链**：
1. 一个 5 分钟的 Agent 任务，decision_wait 30 秒，会怎样？→ 30 秒时就做了决定；decision cache 为 0（OTel Collector 默认）时，后面的 Span 被当成新 Trace 重新判断，后半段常被丢；长任务拆成多个 Trace 并用 Span Link 连起来，或调大两者并核算内存。
2. 用尾部采样留下的 Trace 算错误率有什么问题？→ 真实错误率 0.5%，错误全留、其余只留 1%（先不算必留的慢请求），算出来约 0.5/(0.5 + 99.5×1%) ≈ 33%，慢请求全留时会低一些；比例和总量从指标算，必须用 Trace 时按保留率倒数加权。
3. 头部和尾部能叠加吗？→ 能，先头部保护管道，再尾部；代价是头部丢掉的错误尾部救不回来，只适合流量极大、错误率由指标监控的服务。

**易错点**：
- 按 span_id 或随机数决定，同一 Trace 的 Span 有的留有的丢，查出来的树不完整。
- 只看根 Span 的状态码，子 Span 里的工具错误被漏掉。
- 缓冲满时直接丢新来的 Span，不做决定。

</details>

## code-eng-009 实现 LFU 缓存：get(key) 和 put(key, value) 都是 O(1)，淘汰访问次数最少的项，同频率时淘汰最久未用的
- level: 2
- tags: [harness, inference]

<details><summary>答案</summary>

**一句话答案**：key → 节点，频率 → 按最近使用排序的链表，再记 min_freq；访问时移到 freq+1 链表表尾，旧桶空了且是 min_freq 就加一；淘汰取 min_freq 链表表头；插入时置 1。

**要点**：
- 每个频率一条双向链表（Python 可用 `OrderedDict`），表头最久未用；同频率内就是一个 LRU。
- min_freq 只在两处变：访问时它的桶空了就加一；插入新项时置为 1。所以淘汰不用扫描。
- put 已存在的 key：更新值并算一次访问，不淘汰。put 新 key 且已满：先淘汰再插入，新项 freq = 1，不能把自己淘汰掉。
- 空桶要从频率表里删掉，否则表越来越大，min_freq 也会算错。
- capacity 为 0 时 put 不存任何东西。
- 测试：和“淘汰 (freq, 最近访问时间) 最小者”的暴力实现随机对拍。
- [参考实现 · code-eng-009.py](solutions/code-eng-009.py)

**追问链**：
1. LFU 比 LRU 好在哪、差在哪？→ 一次大范围扫描冲不掉高频项（LRU 的缺点）；但老热点计数很大，访问模式变了也不降级，长期占着位置，即缓存污染；新项总在频率 1，刚进来就容易被下一个新项挤掉。
2. 缓存污染怎么改？→ 计数衰减：每隔固定操作数把所有计数减半，懒执行，节点被访问或淘汰前按落后的纪元数右移；或只统计最近一个窗口的访问次数。
3. 新项太容易被挤掉怎么办？→ 新项给一个初始计数，或像 W-TinyLFU 那样先进一个小 LRU 窗口，只有估计频率高于被淘汰者时才进入主区，频率用 Count-Min Sketch 近似并定期减半。

**易错点**：
- 淘汰时扫描所有项找最小频率，变成 O(n)。
- 访问后忘了在旧桶空时更新 min_freq，下次淘汰从空桶里取。
- 同频率不按最近使用排序，退化成任意淘汰。

</details>

## code-eng-010 实现异步批处理调度器：submit(x) 返回自己的结果，凑满 max_batch 或最老的请求等满 max_wait 秒就发一批，用 asyncio
- level: 3
- tags: [inference, harness]

<details><summary>答案</summary>

**一句话答案**：请求带 Future 入队；后台任务等到满 max_batch 或最老请求等满 max_wait 就取一批调用批处理函数，按位置回填结果；单项失败只给它异常，超时的移出队列，关闭时立即排空。

**要点**：
- 等待时间按秒传入，例如 10 毫秒应传 0.010。剩余时间等于最早请求的到达时刻加等待预算，再减去当前时刻。用 `asyncio.wait_for` 等待新请求或超时。定时器到期后重新检查当前队首。若原队首已取消，后来的请求可能还没等满。
- 每个请求一个 Future；批处理返回和输入等长的列表，第 i 个结果回填第 i 个 Future。某一项是异常就 set_exception，其他照常。
- 批处理函数整个抛异常：这一批都拿到异常，后台任务不能退出；返回长度不对也按整批失败，不能错配。
- 超时或取消：还在队列里的从队列移除，不占批的位置；已发出的批照样算完，回填前检查 `fut.done()`，不对已取消的 Future set_result。
- 关闭：拒绝新请求，队列里剩下的立即发完（不等 max_wait），再等后台任务结束。
- 测试用虚拟时钟的事件循环，没有就绪任务时直接把时间拨到下一个定时器，结果确定、不依赖机器速度。
- [参考实现 · code-eng-010.py](solutions/code-eng-010.py)

**追问链**：
1. max_batch 和 max_wait 怎么定？→ max_wait 是给延迟的预算，仅限制主动等待凑批的时间，上一批处理尚未完成时可能额外排队；max_batch 按显存和吞吐拐点定；高负载时批总是满的，max_wait 不起作用。
2. 这种请求级攒批和 LLM 推理引擎的连续批处理有什么不同？→ 攒批整批跑到最后一个结束才返回，早结束的空占位置、新请求要等前一批；连续批处理按迭代调度，每步都能加入新请求、移出结束的请求。
3. 批处理函数是同步的阻塞调用怎么办？→ 用 `run_in_executor` 放到线程池，不能直接在协程里调用，否则阻塞整个事件循环，所有请求的等待都不准。
4. 怎么做背压？→ 队列设上限，满了 submit 直接拒绝或等待，不让队列无限增长把延迟拖垮。

**易错点**：
- 用 `time.sleep` 或从调度器空闲时开始计时，等待时间不对。
- 被取消的请求仍留在队列里，被发给批处理函数白算一次。
- 给已取消的 Future set_result，抛 `InvalidStateError` 把后台任务打挂。

</details>

## code-model-017 手写分块注意力前向（FlashAttention 式在线 softmax）：输入 Q (B, h, Tq, d)、K、V (B, h, Tk, d)、块大小 Bc、是否因果，不构造完整分数矩阵，输出 O 和每行 logsumexp，并写出两段 K/V 结果的合并
- level: 3
- tags: [inference, core]

<details><summary>答案</summary>

**一句话答案**：每行记最大值 m、指数和 l、未归一化输出 acc；新块来时旧 l、acc 乘 e^(m−m_new) 再加块内贡献，最后 O = acc/l、L = m + log l；两段按 L 加权合并。

**要点**：
- 推导和 HBM 读写的计数见 [core/15 第 5.2 节](../domains/foundations/gpu-performance/README.md#52-分块与在线-softmax) 和第 5.4 节，这里不重复；本题练的是带 batch、多头、因果和合并的写法。
- 更新式：m_new = max(m, max_j s_j)，α = e^(m − m_new)，l ← α·l + Σ e^(s − m_new)，acc ← α·acc + Σ e^(s − m_new)·v。
- 只在最后除一次 l。每块都归一化也对，但多做除法，还要额外保存上一块的 l 来反归一化。
- 因果 mask 要右对齐：查询 i 的绝对位置是 i + Tk − Tq，decode（Tq = 1）时看到全部历史。同时按查询和键分块时，可跳过整个位于未来的块。参考实现只对键分块，不能据此承诺计算量减半。
- 若没有可见的键，约定输出为零向量、L 为 −inf。若待合并的两段都为空，先将计算权重用的减数替换成有限数，再求指数，避免 −inf − (−inf)。
- 合并（split-KV，Flash-Decoding 的做法）：L = logaddexp(L1, L2)，O = e^(L1−L)·O1 + e^(L2−L)·O2。合并满足交换律和结合律，可以任意切段并行再归约。
- 验证：对任意块大小（含 1 和大于 Tk）和朴素实现逐元素一致；分数整体放大几百倍时不溢出。
- [参考实现 · code-model-017.py](solutions/code-model-017.py)

**追问链**：
1. 为什么要输出 logsumexp L？→ 反向重算 P 时要用它（FlashAttention 只存 O 和 L，不存 P）；split-KV 合并也只需要 O 和 L。
2. decode 时 Tq = 1，按 Q 分块没有并行度，怎么办？→ 沿 Tk 切成多段，每段独立算出 (O, L)，再用 merge 归约，就是 Flash-Decoding。
3. 每块都做 softmax 再求平均，为什么不对？→ 各块的归一化分母不同，直接平均权重错了；必须按各块的指数和（即 e^L）加权。
4. 块大小影响结果吗？→ 不影响数学结果，只影响片上内存占用和 HBM 读写次数；浮点误差会有很小差异。

**易错点**：
- 只更新 l 忘了用 α 修正 acc，结果在块数大于 1 时才错，单块测试发现不了。
- 因果 mask 左对齐，decode 时查询只看到第 0 个键。
- 用 e^s 而不是 e^(s − m)，分数大时溢出成 inf。

</details>

## code-model-018 手写分页 KV Cache 的块表：物理池 (num_blocks, block_size, d)，实现 allocate、append、fork、free 和按块表做 decode 注意力，fork 后写入要写时复制
- level: 3
- tags: [inference]

<details><summary>答案</summary>

**一句话答案**：块表存物理块号和已填长度，位置 p 在 (table[p//B], p%B)；尾块满才分配；fork 只复制块号、引用计数加 1；写共享尾块前先复制；free 时计数归零才回收。

**要点**：
- 原理见 [论文精读：PagedAttention 与 vLLM](../papers/11-pagedattention-vllm.md) 第 2.3、2.4 节。
- 数据结构：free_list（空闲物理块）、ref[block]（引用计数）、table[seq]（物理块号列表）、lens[seq]（已填 token 数）。
- allocate：分配 ⌈T / B⌉ 块。先检查序列名、K/V 的形状和可用块数。`allocate` 与 `fork` 都应拒绝覆盖已有序列，否则旧块的引用计数可能无法归零。
- append：`p % B == 0` 时分配新块；否则尾块 ref > 1 就写时复制：分配新块、拷贝前 `p % B` 个槽位、旧块 ref − 1、块表指向新块，然后再写。
- 只有尾块会被写，所以一次写时复制最多拷一块；前面写满的块永远只读，可以一直共享。
- attend：逐块读，尾块只读已填的 `T − i·B` 个槽位；块间用在线 softmax 合并（同 code-model-017），结果要和连续存放的 KV 一致。
- 验证：分叉后对其中一条序列追加，另一条的内容保持不变。若写时复制空间不足，两条序列都应保留原状。全部释放后，空闲块数回到总数，引用计数全为零。
- [参考实现 · code-model-018.py](solutions/code-model-018.py)

**追问链**：
1. 块大小怎么选？→ 块小，尾部浪费少、共享粒度细，但块表长、kernel 读取效率低；块大反之。论文实验 16 到 128 之间较好，vLLM 默认 16。
2. 空闲块不够时怎么办？→ 抛给调度器：抢占某些序列，整组换出到 CPU 或丢掉后重算；分配函数自己不决定牺牲谁。
3. 束搜索比并行采样省得多，为什么？→ 并行采样只共享 prompt；束搜索的候选之间还共享各自的公共前缀，被淘汰候选的块引用计数归零就回收。
4. 前缀缓存怎么接到这套结构上？→ 按“前缀内容哈希 → 物理块”建索引，新请求命中就 fork 那些块；写满的块才能共享，尾块不进索引。

**易错点**：
- fork 时拷贝了 KV 而不是块号，显存翻倍，写时复制也没有意义。
- 写共享尾块前不看引用计数，一个采样的新 token 污染了另一个采样。
- free 时直接回收块而不看引用计数，另一条序列还在读的块被分配给别人。
- attend 读满整个尾块，把没填的槽位（全零或旧数据）也算进 softmax。

</details>

## code-model-019 手写 LayerNorm、BatchNorm（训练与推理两种模式）和 RMSNorm 的前向，输入 (B, T, D)，说明各自在哪些轴上求统计量
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：LN、RMSNorm 在每个 token 的 D 维上求统计量，BN 在 (B, T) 上按通道求；BN 训练用 batch 统计量，推理用 running 值；LN 逐 token，适合变长序列。

**要点**：
- 原理见 [LLM 与 Transformer 基础第 5.2 节](../domains/foundations/llm-foundations/README.md#52-rmsnorm) 和 [第 5.4 节](../domains/foundations/llm-foundations/README.md#54-实现归一化swiglupre-ln-和-post-ln)。
- LN：`mu = x.mean(-1)`，`var = x.var(-1)`，`(x − mu) / sqrt(var + eps) * g + b`。
- RMSNorm：`x / sqrt(mean(x²) + eps) * g`，不减均值，没有偏置。省掉的是减均值那一次归约；归一化每 token 只有 O(D)，矩阵乘是 O(D²)，所以省不了整体 FLOPs 的大头。
- BN：axis = (0, 1)。训练时归一化用有偏方差，running_var 用无偏方差按动量更新；推理时是固定的逐通道仿射 `x·s + t`。
- 变长序列：LN 和 RMSNorm 都只看当前 token，别的位置填什么 padding 都影响不到它。BN 训练时 padding 会混进统计量，要按 mask 求；batch 小或序列长度差异大时统计量也不稳。
- 验证：LN 后每 token 均值 0、方差 1；BN 推理时单条样本的输出和 batch 里其他样本无关；改 padding 的值，真实 token 的 LN 输出不变。
- [参考实现 · code-model-019.py](solutions/code-model-019.py)

**追问链**：
1. 为什么 Transformer 不用 BN？→ BN 依赖 batch 统计量，变长序列要处理 padding，小 batch 和自回归推理时统计量不稳，训练和推理行为也不一致；LN 逐 token 计算，没有这些问题。
2. RMSNorm 去掉减均值为什么效果不掉？→ 原论文的假设是 LN 起作用的主要是重新缩放，重新居中可以去掉；均值为 0 时两者完全相同。
3. BN 推理时能并进前一层吗？→ 能。推理时它是固定的仿射变换，可以把 s、t 乘进前面卷积或线性层的权重和偏置。
4. 混合精度下怎么算？→ 先转 FP32 算均值和方差，归一化后转回原精度再乘 g，避免 BF16 平方求和丢精度。

**易错点**：
- LN 写成在 batch 或序列维上求均值，变成了 BN 的口径。
- BN 推理时还用当前 batch 的统计量，单条请求的输出随同批请求变化。
- 说“RMSNorm 受 padding 干扰更小”：LN 和 RMSNorm 都是逐 token 的，都不受别的位置的 padding 影响。
- eps 放在开方外面：全零输入时前向得到 0/(0+eps) = 0，看起来正常，但反向里 sqrt 在 0 处导数是无穷大，乘 0 后梯度出 nan。

</details>

## code-model-020 手写标准两层 FFN 和 SwiGLU FFN，输入 (B, T, d)，推出 SwiGLU 隐藏宽度取约 8/3·d 才能和 d_ff = 4d 的 FFN 参数量相同
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：FFN 两个矩阵，参数 2·d·4d = 8d²；SwiGLU 三个矩阵，参数 3·d·h；令 3dh = 8d² 得 h = 8d/3，FLOPs 也随之相等。

**要点**：
- 原理见 [LLM 与 Transformer 基础第 5.3 节](../domains/foundations/llm-foundations/README.md#53-swiglu)，参数量的账见 [第 5.5 节](../domains/foundations/llm-foundations/README.md#55-参数量估算每层约-12d²)。
- 形状：W_gate、W_up 是 (d, h)，W_down 是 (h, d)；中间两个 (B, T, h) 逐元素相乘，最后投回 (B, T, d)。
- SiLU(z) = z · sigmoid(z)。gate 分支学一个门，up 分支提供被门控的值。
- 每 token 前向 FLOPs 约等于 2 × 参数量，逐元素的 SiLU 和乘法只有 O(h)，所以参数相等时计算量也相等。
- 实际宽度还会乘系数并取整：Llama 3 8B 是 4096 → 2/3·4d = 10922 → ×1.3 → 取整到 1024 的倍数，得 14336。
- 验证：参数量 3·d·(8d/3) == 8d²；改一个位置的输入只影响该位置的输出（FFN 不混合位置）。
- [参考实现 · code-model-020.py](solutions/code-model-020.py)

**追问链**：
1. 不缩宽度直接用 h = 4d 会怎样？→ 参数和计算都多 50%，和基线比较就不公平了。
2. 为什么取整到 256 或 1024 的倍数？→ 让矩阵乘的形状对齐 GPU 的分块和张量并行切分，kernel 效率更高。
3. SwiGLU 和 GeGLU 的区别？→ 只换门的激活函数，SiLU 换成 GELU；三矩阵结构和宽度缩放一样。
4. FFN 参数占一层的多少？→ 两矩阵、MHA、d_ff = 4d 时 FFN 8d²、注意力 4d²，约占三分之二；GQA 让注意力变小后占比更高。

**易错点**：
- gate 和 up 共用一个矩阵，变成了 SiLU(xW) ⊙ xW，参数量也对不上。
- 把 SiLU 放到 up 分支上或放在相乘之后。
- 只说“2/3”不说推导：3 个矩阵代替 2 个，宽度要乘 2/3 才能让 3dh = 2·d·4d。

</details>

## code-model-021 手写 MLA 的 KV 压缩：隐藏状态下投影到潜向量 c_KV，只缓存潜向量和解耦 RoPE 键，用时上投影成 K、V，并用吸收技巧在 decode 时不展开 K、V
- level: 3
- tags: [inference, core]

<details><summary>答案</summary>

**一句话答案**：只缓存 d_c 维潜向量和共享的 d_R 维 RoPE 键；打分改写成 (W_UKᵀ q)·c，W_UV 并进 W_O；RoPE 放在 k^C 上会破坏吸收，所以要解耦。

**要点**：
- 原理和记号见 [KV Cache 与显存估算第 4.3 节](../domains/inference/kv-cache-memory/README.md#43-mla缓存潜向量用吸收避免展开)，DeepSeek-V2 的数字见 [第 4.4 节](../domains/inference/kv-cache-memory/README.md#44-用-deepseek-v2-的-config-算一遍)；结构对比见 [LLM 与 Transformer 基础第 3.5 节](../domains/foundations/llm-foundations/README.md#35-mhamqagqa参数和-kv-对比)。
- 缓存：每 token 每层 d_c + d_R 个元素。DeepSeek-V2 是 60 × (512 + 64) × 2 B = 69,120 B，约为 MHA 口径的 1.8%。
- 打分 = q^C_i·k^C_{j,i} + q^R_i·k^R_j，除以 sqrt(d_h + d_R)。k^R 所有头共享，q^R 每个头一份。
- 吸收：`q_lat = W_UKᵀ q`（n_h, d_c），`s = q_lat @ C.T + qR @ KR.T`；输出 `ctx = a @ C`，再乘合并好的 `W_UV·W_O`。
- RoPE 加在 k^C 上时 k_j = R(j) W_UK c_j，R(j) 随键位置变，没有一个固定矩阵能吸收进查询侧。
- 验证：只缓存 (c, k^R) 的 decode 循环和展开多头 K、V 的整段因果前向逐位置一致；k^C 加 RoPE 后吸收的打分对不上。
- [参考实现 · code-model-021.py](solutions/code-model-021.py)

**追问链**：
1. 为什么 config 里 num_key_value_heads = 128 不能直接套 GQA 公式？→ MLA 缓存的是一份共享的潜向量，不是 128 个头的 K、V；按头展开会高估约 71 倍。
2. 吸收以后 decode 还要多少计算？→ 打分在 d_c + d_R 维上做，每头每个历史 token 一次点积；省掉了每步展开全部历史 K、V 的矩阵乘。
3. MLA 在张量并行下有什么问题？→ 潜向量不按头切，纯 TP 时每卡都存全部序列的同一份 KV；常用注意力部分的数据并行来解决。
4. 训练时也要吸收吗？→ 不需要。训练是整段并行，展开 K、V 的计算可以摊到所有查询上；吸收主要为 decode 省读写和计算。

**易错点**：
- 把 RoPE 加在上投影得到的 k^C 上，吸收不成立。
- 只缓存 c，忘了缓存 k^R，decode 时没法算位置项。
- 缩放仍用 sqrt(d_h)，没有算上 d_R 维。
- decode 时每步把全部历史 c 展开成多头 K、V，显存省了，计算和读写又加回来了。

</details>

## code-model-022 手写完整的 GQA 注意力前向：输入 x (B, T, d)、n_h 个查询头、n_kv 个 KV 头，含 Q/K/V 投影、分组、因果 mask、softmax 和输出投影
- level: 2
- tags: [core, inference]

<details><summary>答案</summary>

**一句话答案**：投影拆头，Q 按 (n_kv, rep) 分组和 K 广播相乘，缩放、挡未来、softmax，乘 V 后拼头乘 W_o；n_kv = n_h 即 MHA，n_kv = 1 即 MQA。

**要点**：
- 原理见 [LLM 与 Transformer 基础第 3.5 节](../domains/foundations/llm-foundations/README.md#35-mhamqagqa参数和-kv-对比) 和 [第 3.6 节](../domains/foundations/llm-foundations/README.md#36-实现缩放因果-mask-和-gqa)；KV 头复制单独练见 code-model-012，KV 大小见 [KV Cache 与显存估算第 4.2 节](../domains/inference/kv-cache-memory/README.md#42-gqa-和-mqakv-头怎么复制)。
- 权重形状：W_q (d, n_h·d_h)，W_k、W_v (d, n_kv·d_h)，W_o (n_h·d_h, d)。
- 拆头：`(B, T, n·d_h) → (B, T, n, d_h) → (B, n, T, d_h)`；拼回时反过来。
- 分组：查询头 j 用 KV 头 j // rep。分组写法不复制 K、V；先 repeat_interleave 再跑 MHA 结果完全一致。
- 因果 mask 用 `triu(ones, 1)`，只挡 j > i。
- 验证：分组计算和复制 KV 的写法一致；n_kv = n_h 时和逐头循环的 MHA 一致；n_kv = 1 时等于把唯一的 K、V 头复制给所有查询头；改最后一个 token 不影响前面位置。
- [参考实现 · code-model-022.py](solutions/code-model-022.py)

**追问链**：
1. GQA 省的是什么？→ KV Cache 和 decode 时 KV 的读取量，都是 MHA 的 n_kv/n_h；打分的计算量不变。
2. 怎么接 KV Cache？→ 缓存里存投影后、复制前的 (B, n_kv, T, d_h)，decode 时 Q 只有 1 个位置，mask 不需要。
3. 张量并行时 KV 头怎么切？→ 按 KV 头分给各卡，每卡带上对应的那组查询头；n_kv 小于卡数时 KV 头要在卡间复制。
4. 为什么除以 sqrt(d_h)？→ 分量独立、方差 1 时点积方差是 d_h，缩放后回到 1，softmax 不容易饱和。

**易错点**：
- 用 tile 展开 KV 头，顺序变成 [0, 1, 0, 1]，和预训练权重的分组对不上。
- reshape 前忘了 transpose，把 T 和头维混在一起。
- mask 把对角线也挡掉，第 0 行全是 −inf，softmax 出 nan。
- 缩放用 sqrt(d) 而不是 sqrt(d_h)。

</details>

## code-model-023 手写数值安全的 softmax、log-softmax 和从 logits 计算 KL(p‖q)，logits 在 1e3 量级时不溢出，并处理零概率
- level: 2
- tags: [core, training]

<details><summary>答案</summary>

**一句话答案**：先减最大值，log_softmax = z − logsumexp(z)；KL 用 log_softmax 算 Σ p(log p − log q)；p = 0 项记 0，p 有 q 无时为 inf。

**要点**：
- 减最大值的做法见 [LLM 与 Transformer 基础第 10 节](../domains/foundations/llm-foundations/README.md#10-工程细节与常见坑)；RL 里的 KL 估计见 [强化学习入门第 6.2 节](../domains/training/rl-basics/README.md#62-kl-怎么估计)，前向和反向 KL 的区别见 [轨迹数据第 3.7 节](../domains/training/trajectory-data/README.md#37-on-policy-蒸馏为什么用反向-kl)。
- 平移不变：softmax(z) = softmax(z − c)，减去 max 后 exp 的参数都 ≤ 0，不会上溢。
- log_softmax 不能写成 log(softmax(z))：小概率下溢成 0，log 得 −inf，KL 里出现 0·(−inf) = nan。
- KL(p‖q) ≥ 0，p = q 时为 0；整体平移 logits 不改变 KL。
- 不对称：前向 KL(p‖q) 在 p 有质量而 q 小的地方罚得重，偏向覆盖所有模式；反向 KL(q‖p) 在 q 有质量而 p 小的地方罚得重，偏向抓主要模式。
- 验证：小 logits 下和朴素实现一致；logits ±1000 时朴素版本出 nan，安全版本有限且正确；交换 p、q 结果不同。
- [参考实现 · code-model-023.py](solutions/code-model-023.py)

**追问链**：
1. 整行 logits 都是 −inf（全被 mask）怎么办？→ 最大值也是 −inf，减完是 nan；只把 max 替换成 0 还不够，exp 后整行是 0，归一化时 0/0 仍是 nan。本题把这种输入视为无有效分布，直接报错。部分位置为 −inf 时，p 为零的项不贡献 KL，p 有正质量但 q 为零的项贡献正无穷。
2. 交叉熵和 KL 什么关系？→ CE(p, q) = H(p) + KL(p‖q)；p 是固定标签分布时最小化交叉熵就是最小化前向 KL。
3. RL 训练里为什么不直接算完整的 KL？→ 词表大、每步都算全分布成本高，常用采样 token 上的 k1 或 k3 估计量；要完整 KL 时用 log_softmax 逐 token 求和。
4. 蒸馏用前向还是反向 KL？→ 前向 KL 让学生覆盖教师所有模式，容量不够时会把质量铺到教师没有的地方；反向 KL 让学生集中在主要模式上，生成更“尖”。

**易错点**：
- 先 softmax 再取 log，长尾 token 下溢成 −inf。
- 只在 softmax 里减最大值，logsumexp 却直接 log(sum(exp(z)))。
- 把 KL(p‖q) 的方向写反，说不清谁是采样分布。
- 零概率项用 p·log(p/q) 直接算，0·log 0 得 nan。

</details>

## code-model-024 手写按全局范数裁剪梯度：输入一组形状不同的梯度张量和 max_norm，返回裁剪后的梯度和裁剪前的全局范数，并和逐张量裁剪、按值裁剪对比
- level: 2
- tags: [training]

<details><summary>答案</summary>

**一句话答案**：N = sqrt(Σ 各张量平方和)，所有张量乘同一个 min(1, max_norm/(N+eps))，方向不变；逐张量裁剪改变张量间比例，按值裁剪连张量内方向都改。

**要点**：
- 混合精度下的顺序见 [RL 训练框架、并行与显存估算第 6.3 节](../domains/training/training-systems/README.md#63-loss-scaling把激活梯度搬进-fp16-的范围)：先除回 loss scale，再裁剪。
- N 是把所有张量拼成一个向量后的 L2 范数，不是各张量范数之和。
- 若 N + eps 不超过阈值，缩放系数为 1。N 为零时直接保留零梯度。阈值和 eps 都应为非负有限数。
- N 是 inf 或 nan 时跳过这一步更新，不要乘一个 nan 的系数污染权重。
- 分布式：每卡只有部分梯度（ZeRO、TP），先算本地平方和，all-reduce 求和后再开方；各卡范数直接相加是错的。
- 验证：裁剪后余弦相似度为 1、所有张量的缩放系数相同、范数 ≤ max_norm；逐张量裁剪后总范数可以超过 max_norm。
- [参考实现 · code-model-024.py](solutions/code-model-024.py)

**追问链**：
1. 为什么在 RL 训练里常看梯度范数？→ 梯度范数尖峰常是训练要崩的信号；裁剪只能限制单步幅度，持续尖峰要查数据、奖励和精度问题。
2. 裁剪和学习率有什么关系？→ 触发裁剪时，相当于这一步的有效学习率乘了 s；大部分步都被裁剪，说明 max_norm 设小了或学习率太大。
3. Adam 下裁剪还有用吗？→ Adam 按二阶矩归一化，单步更新幅度本来受限，但突发的大梯度会污染动量和二阶矩，裁剪仍能保护优化器状态。
4. 为什么返回裁剪前的范数？→ 用来监控和告警，也用来判断是否出现 inf 要跳过这一步。

**易错点**：
- 在除回 loss scale 之前裁剪，范数被放大 S 倍，相当于对真实梯度的阈值缩小成 max_norm/S，几乎每步都被裁得过小。
- 每个张量单独算系数，写成了逐张量裁剪。
- 分布式时只用本卡的范数，各卡系数不同，参数副本不一致。
- 当 eps 和范数同时为零时，未单独处理零梯度会导致除零。

</details>
