# 04 DAPO：大规模长 CoT RL 的四个工程改进

> 论文：DAPO: An Open-Source LLM Reinforcement Learning System at Scale
> 作者：Qiying Yu（第一作者、项目负责人）、Zheng Zhang、Ruofei Zhu 等（ByteDance Seed、清华 AIR、香港大学）
> arXiv：[2503.14476](https://arxiv.org/abs/2503.14476)，v1 2025-03-18，v2 2025-05-20（本文核对 v2）
> 相关章节：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md#4-dapo四个工程改进)、[training/04 Agentic RL](../tracks/training/04-agentic-rl/README.md#5-异步-rollout-与长尾)
> 相关方向：training

四项技术各自为什么有效、和 Dr. GRPO 的分母差在哪，知识章 [training/03 第 4 节](../tracks/training/03-grpo-family/README.md#4-dapo四个工程改进) 已经推导过，这里只给结论和链接。精读负责原文细节：式 1 到式 13 的原样写法、算法 1 的缓冲逻辑、4.1 节的超参数、每张图在说什么、论文没讲清的地方。

## 1 解决什么问题

DeepSeek-R1 报告了大规模 RL 的效果，但没有公开足够的训练细节，社区复现普遍遇到困难（第 1 节）。作者在 Qwen2.5-32B 基座上直接跑朴素 GRPO，效果明显达不到 DeepSeek 报告的同基座 R1-Zero 式训练。分析后归结为几个问题：

| 问题 | 现象 | 对应技术 |
|---|---|---|
| 熵塌缩 | 策略熵随训练快速下降，同一组的回答几乎一样，探索不足（图 2b） | Clip-Higher（3.1 节） |
| 有效样本变少 | 全对的题越来越多，这些组优势为 0，batch 里有梯度的题不断减少（图 3b） | Dynamic Sampling（3.2 节） |
| 样本级 loss 不适合长 CoT | 长回答里每个 token 的权重变小，好的长推理学不到，坏的长回答（乱码、重复）罚不动（图 4） | Token-Level Policy Gradient Loss（3.3 节） |
| 截断带来奖励噪声 | 超长被截断的回答统一给惩罚，推理正确只是太长的回答也被罚（图 5） | Overlong Reward Shaping（3.4 节） |

论文的目标是开源一套完整的大规模 RL 系统：算法、基于 verl 的训练代码和数据集。名字是 Decoupled Clip and Dynamic sAmpling Policy Optimization 的缩写，只点了前两项技术。

## 2 方法

### 2.0 符号表

| 符号 | 含义 |
|---|---|
| (q, a)、D | 问题和标准答案、训练集 |
| o_i、\|o_i\|、o_{i,t} | 第 i 个回答、它的 token 数、它的第 t 个 token |
| G | 每题采样的回答数（4.1 节取 16） |
| π_θ、π_θold | 被训练的策略、采样用的旧策略（算法 1 第 3 行同步） |
| r_{i,t}(θ) | token 级重要性比率 π_θ(o_{i,t}\|q,o_{i,<t}) / π_θold(o_{i,t}\|q,o_{i,<t})（式 6、式 9） |
| R_i、Â_{i,t} | 第 i 个回答的奖励；组内标准化优势，同一回答的所有 token 相同（式 9） |
| ε、ε_low、ε_high | PPO/GRPO 的对称 clip 范围；DAPO 解耦后的下、上 clip 范围 |
| L_max、L_cache | 软超长惩罚的最大长度和缓冲区长度（式 13） |
| N、n_b、µ | 算法 1 的目标缓冲大小、当前缓冲大小、每步的更新轮数 |

### 2.1 第 2 节：PPO、GRPO 与两个前置决定

PPO（式 1）是带 clip 的代理目标，优势用 GAE（式 2、式 3）。GRPO 去掉价值函数，优势改成组内标准化（式 4），目标是式 5：

```text
J_GRPO(θ) = E[(q,a)~D, {o_i}~π_θold(·|q)]
    (1/G) Σ_{i=1..G} (1/|o_i|) Σ_{t=1..|o_i|} ( min( r_{i,t}(θ) Â_{i,t}, clip(r_{i,t}(θ), 1−ε, 1+ε) Â_{i,t} ) − β D_KL(π_θ‖π_ref) )   （式 5）
```

原文细节：式 4 的分子写成小写 r_i − mean({R_i})，和分母的 R_i、式 9 的 R_i 不一致，按上下文是笔误（HTML 的 LaTeX 源与 PDF 一致）。DAPO 版的式 5 把 KL 写在逐 token 的求和里面，和 DeepSeekMath 式 3 一致，见 [02 DeepSeekMath](02-deepseekmath-grpo.md)。2.2 节末尾专门强调 GRPO“在样本级计算目标”：先在每条回答内平均，再在回答之间平均，这为 3.3 节埋了伏笔。

- **去掉 KL 项**（2.3 节）：训练长 CoT 推理模型时，模型分布本来就会大幅偏离初始模型，RLHF 里防止偏离的 KL 约束没有必要。
- **规则奖励**（2.4 节，式 7）：避免奖励模型被 hack，直接用可验证任务的最终正确性：

```text
R(ŷ, y) = 1    若 is_equivalent(ŷ, y)
        = −1   否则                                                            （式 7）
```

`y` 是标准答案，`ŷ` 是模型预测的答案。奖励取 ±1 而不是 0/1，在组内标准化后两者给出相同的优势（推导：Â 对奖励的仿射变换不变）。

### 2.2 第 3 节开头：DAPO 目标（式 8、式 9）

```text
J_DAPO(θ) = E[(q,a)~D, {o_i}~π_θold(·|q)]
    (1 / Σ_{i=1..G} |o_i|) Σ_{i=1..G} Σ_{t=1..|o_i|}
        min( r_{i,t}(θ) Â_{i,t} , clip(r_{i,t}(θ), 1−ε_low, 1+ε_high) Â_{i,t} )
s.t. 0 < |{ o_i | is_equivalent(a, o_i) }| < G                                  （式 8）

r_{i,t}(θ) = π_θ(o_{i,t} | q, o_{i,<t}) / π_θold(o_{i,t} | q, o_{i,<t})
Â_{i,t}    = (R_i − mean({R_i}_{i=1..G})) / std({R_i}_{i=1..G})                （式 9）
```

和 GRPO 式 5 相比改了四处：clip 上下界解耦、加了采样约束、分母从“每条回答各自的长度”改成“整组的总 token 数”、去掉 KL。优势仍是组内标准化，保留了除以 std。式 10、式 11、式 12 是同一个目标，原文分别用红色高亮 ε_low/ε_high、约束条件、分母和双重求和，对应 3.1、3.2、3.3 节。

约束条件以“答对的个数”计数，不看整形后的奖励。所以加了 3.4 节的长度惩罚后，“全对但长度不同”的组奖励不全相同、优势不为 0，仍会被约束丢掉（推导，第 7.3 段代码验证）。论文没有讨论这个情况。

![DAPO 在 GRPO 目标上改的四处：Clip-Higher 针对熵塌缩，把 clip 上下界解耦成 ε_low = 0.2、ε_high = 0.28；Dynamic Sampling 针对全对或全错的组没有梯度，要求 0 < 答对个数 < G 并过采样填满 batch；Token-level loss 针对长回答的 token 权重小，把分母从每条回答的长度改成整组的总 token 数；Overlong Reward Shaping 针对截断样本统一受罚，先屏蔽截断样本的 loss，再在缓冲区内线性加长度惩罚；下方三张小图分别是低概率 token 从 0.01 涨到 0.5 在 ε_high = 0.2 和 0.28 时要 22 步和 16 步，一组 4 条回答里 12,000 token 的乱码在样本级下每个 token 的惩罚只有 600 token 错误回答的 1/20，以及软超长惩罚在 16,384 到 20,480 之间从 0 线性降到 −1；底部是训练配置和消融的累加顺序](assets/dapo-changes.svg)

### 2.3 Clip-Higher（3.1 节、式 10）

**现象**：用朴素 PPO 或 GRPO 时策略熵快速下降（图 2b），同一组的回答几乎一样。

**分析**：优势为正时，clip 在 r > 1 + ε 处把梯度截为 0，等价于每个 rollout 步内新概率最多到 π_θold·(1+ε)（clip 四种情况的推导见 [training/03 第 4.1 节](../tracks/training/03-grpo-family/README.md#41-clip-higher为什么只调大上界)）。原文例子：ε = 0.2（“大多数算法的默认值”）时，旧概率 0.01 的 token 最多升到 0.012，旧概率 0.9 的 token 上界是 1.08，等于不受限，可以直接涨到 0.999。所以高概率的“利用”token 很容易继续变大，低概率的“探索”token 很难被提上来。实测被上 clip 截断的 token 平均概率低于 0.2（图 3a），支持这个判断。

**推导**：上限按比例算，绝对涨幅是 ε·π_θold。一个持续拿正优势的 token，从 p_0 涨到 p_target 至少要 ⌈log(p_target/p_0) / log(1+ε_high)⌉ 个 rollout 步（假设每步都顶到上限、其他 token 不影响它）。0.01 → 0.5：ε_high = 0.2 要 22 步，0.28 要 16 步。第 7.1 段代码验证。

**做法**：只调大 ε_high，ε_low 保持不变，因为加大 ε_low 会把负优势 token 的概率压到 0，让采样空间塌缩。论文取 ε_low = 0.2、ε_high = 0.28（4.1 节）。图 2 显示加了之后熵上升、生成更多样。论文没有给 ε_high 的扫描结果，0.28 怎么选出来的未说明。

### 2.4 Dynamic Sampling（3.2 节、式 11、算法 1）

**现象**：某组 G 个回答全对时奖励相同，优势为 0，梯度为 0；图 3b 显示准确率为 1 的题的比例在训练中持续上升。原文的说法是有效题数下降会“缩小 batch 梯度的幅度、增大噪声敏感度”。

**推导**：通过率 p 的题出现零优势组的概率是 p^G + (1−p)^G，全 batch 的零优势比例 z 是它对 p 的分布取期望。不过滤时有梯度的题数约 (1−z)·N；过滤时每步要采约 N/(1−z) 道题。token 级聚合下零优势组的 token 仍在分母里，有效梯度再按它们的 token 占比缩小（知识章 [第 4.2 节](../tracks/training/03-grpo-family/README.md#4-dapo四个工程改进)）。第 7.2 段代码验证。

**做法**：过采样，过滤掉准确率为 0 或 1 的题，“训练前一直采，直到 batch 填满准确率既不是 0 也不是 1 的样本”，保持每个 batch 的题数一致。算法 1 的流程：

```text
for step = 1..M:
    采 batch D_b；π_θold ← π_θ；每题采 G 个回答并算奖励；按式 11 过滤后放进缓冲
    if n_b < N: continue          ← 不清空缓冲，回到开头接着采
    对缓冲里每个回答算 Â_{i,t}（式 9）；for iteration = 1..µ: 最大化式 8
```

原文细节：算法 1 输入里 “reward” 拼成 “reawrd”；第 5 行奖励写成小写 r_i；N 和 µ 在正文没有给数值（未能核对具体取值）。continue 回到开头会再执行一次 π_θold ← π_θ，但 θ 在这期间没更新，所以缓冲里的样本都来自同一个策略版本。缓冲满了之后多出的样本怎么处理、何时清空，算法 1 没有写。

**效率**：论文认为这不一定降低训练效率：同步 RL 系统里、生成阶段不流水的话，生成时间主要由长尾样本决定，多采一些题影响不大（长尾的量化见 [training/04 第 5.1 节](../tracks/training/04-agentic-rl/README.md#51-同步训练的长尾损失)）。图 6 是“在一个基线设置上”加和不加动态采样的对比。

### 2.5 Token-Level Policy Gradient Loss（3.3 节、式 12）

GRPO 先在每条回答内对 token 求平均，再在回答之间平均，每条回答权重相同，回答 i 里每个 token 的权重是 1/(G·|o_i|)。原文指出两个后果：高质量的长回答里与推理相关的模式学不到；过长的回答常伴随乱码和重复，样本级 loss 罚不动，导致熵和回答长度“不健康地”上涨（图 4a、4b）。

式 12 把分母换成 Σ_i |o_i|，每个 token 权重都是 1/Σ|o_i|，回答的总权重正比于长度。原文两句结论：长序列对整体梯度的影响更大；从单个 token 看，某个生成模式只要会提高或降低奖励，不论出现在多长的回答里，都被同等地推高或压低。

三种聚合（GRPO、DAPO、Dr. GRPO）的权重表、跨 batch 时 DAPO 分母随机带来的偏差、梯度累积时该除以全局 token 数，知识章 [第 4.3 节](../tracks/training/03-grpo-family/README.md#4-dapo四个工程改进) 和 6.3 节代码已经验证，这里不重复。精读补两点（推导，第 7.3 段代码验证）：

- 一组 G = 4、两对两错、错误一方里有一条 12,000 token 的乱码时，样本级下乱码每个 token 的惩罚只有 600 token 错误回答的 1/20；token 级下两者相同。
- 式 12 的分母在期望里面、按题计算，每道题总权重相同；实现里常见的整 mini-batch token 平均会让题与题之间也按 token 数加权，见知识章 4.3 节末尾。

### 2.6 Overlong Reward Shaping（3.4 节、式 13）

默认做法是给截断样本惩罚性奖励。原文认为这会引入噪声：推理过程合理、只是太长的回答也被罚，模型会对“自己的推理是否有效”产生困惑。

先做 **Overlong Filtering**：屏蔽被截断样本的 loss，论文发现这一步就明显稳定了训练、提升了效果（图 5，同时画了 AIME 准确率和熵）。再加 **Soft Overlong Punishment**（式 13）：

```text
R_length(y) = 0                                   若 |y| ≤ L_max − L_cache
            = ((L_max − L_cache) − |y|) / L_cache  若 L_max − L_cache < |y| ≤ L_max
            = −1                                  若 L_max < |y|                  （式 13）
```

`L_max` 是允许的最大长度，`L_cache` 是缓冲区长度。缓冲区内惩罚从 0 线性降到 −1，加到规则正确性奖励上。按 4.1 节的数字，“期望最大长度”16,384 是 L_max − L_cache，L_cache = 4,096，生成上限 20,480 就是 L_max（推导：16,384 + 4,096 = 20,480）。由此：

- 函数在两个分界点连续，缓冲区内斜率 −1/4,096。生成上限等于 L_max 时第三段实际取不到，截断回答长度正好是 L_max，由第二段给出 −1。
- 加上惩罚后一条正确回答的奖励在 [0, 1] 之间，一条错误回答在 [−2, −1] 之间，答对总比答错好（推导）。

原文没有说清的地方：表 1 里 Overlong Filtering 和 Soft Overlong Punishment 都在最终配置中，但两者同时启用时被截断样本是被 mask 还是拿 −1 的长度惩罚，正文没有交代。

工具调用场景里，截断原因要区分：长度上限造成的截断可以借鉴这套处理，工具超时造成的截断是环境问题，见 [training/04 第 2 节](../tracks/training/04-agentic-rl/README.md#2-多轮-rollout-与环境交互)。

### 2.7 数据集（3.5 节、附录 A）

数学答案形式多样（表达式、公式、数字），规则解析容易出错。作者从网页和竞赛官网抓取并人工标注，再仿照 AIME 把答案改写成整数：例如答案形如 (a+√b)/c，就让 LLM 改题，使期望答案变为 a+b+c。得到 DAPO-Math-17K，共 1.7 万道题，每题配一个整数答案。
附录 A 给了改写流程：用 CoT 加四个固定步骤（提取答案格式、改写题面、解改写后的题、给出整数答案），每步配 few-shot 示例或详细说明。例子：原答案 11 − 2√6，改写成“答案形如 k − m√n，求 k + m + n”，新答案 19。作者说多数情况下改写的格式和质量令人满意，没有给出改写错误率。

### 2.8 训练配置（4.1 节）

| 项 | 值 |
|---|---|
| 框架 | verl，基线为朴素 GRPO，优势用组内奖励归一化 |
| 优化器 | AdamW，恒定学习率 1e-6，前 20 个 rollout 步线性 warm-up |
| rollout | prompt batch 512，每题 16 个回答 |
| 训练 | mini-batch 512，即每个 rollout 步 16 次梯度更新 |
| 长度 | 期望最大长度 16,384，缓冲区 4,096，生成上限 20,480 |
| clip | ε_low = 0.2，ε_high = 0.28 |
| 评测 | AIME 重复 32 次取 avg@32，温度 1.0，top-p 0.7 |

“mini-batch 512，即 16 次更新”只有按回答计数才对得上：512 题 × 16 个回答 = 8,192 条，8,192 / 512 = 16（推导，原文没有写单位）。每个 rollout 步有 16 次梯度更新，所以 clip 在这里真的起作用，r 会离开 1；这和 DeepSeekMath 每次探索只更新一次不同。图 1 的横轴是梯度更新步数。

## 3 关键实验结论

- **逐项叠加都有提升**（表 1），叠加顺序是 Overlong Filtering → Clip-Higher → Soft Overlong Punishment → Token-level Loss → Dynamic Sampling。论文报告完整 DAPO 用 R1-Zero 同基座训练一半的步数就超过了它（图 1、4.2 节）。表 1 是单次累加消融，没有每项单独去掉的对照，也没有多种子误差。
- **Clip-Higher 抬高了熵**（图 2），生成更多样。**Overlong Filtering 稳定训练并提升效果**（图 5）。**Token-level loss 直接收益较小，但让训练更稳**，长度增长更健康（4.2 节；图 4：不用时熵和长度出现不健康的上涨）。
- **Dynamic Sampling 让收敛更快**（图 6）：要多采样，但训练步数更少，总时间没有明显增加；论文没有给每步实际多采了多少题。
- **训练动态的监控经验**（4.3 节、图 7）：回答长度（7a）要和验证集准确率一起看，它可能长时间停滞甚至下降；训练集奖励（7b）通常稳定上升，但和验证集准确率相关性不大，说明会过拟合训练集；熵（7c）太低失去探索、太高出现乱码和重复，生成概率（7d）正好相反，保持熵缓慢上升有利于性能。
- **反思行为逐渐出现**（4.4 节、表 2）。训练早期几乎没有检查和回溯，后期出现；附录 B 表 3 是另一个例子（模型发现解出的人数不是整数后换方法重算）。

## 4 局限与后续工作

论文本身没有单独的局限一节。从论文内容可以看到的边界：

- 只在数学任务上验证，作者说可以迁移到其他任务（4.1 节），但没有实验；答案被改写成整数，不代表开放答案的场景。
- 消融是逐项累加，没有交互分析；ε_high、L_cache 没有扫描。去掉 KL 后对漂移的约束只剩 clip，靠 4.3 节的监控兜底。
- 仍然保留了按 std 归一化的优势，[05 Dr. GRPO](05-dr-grpo.md) 认为这会带来难度偏差。
- 动态采样要过采样，在生成成本高或异步系统里，代价需要重新评估；它的效率论证依赖“同步、生成不流水”。
- 仍用 token 级重要性比率。[06 GSPO](06-gspo.md) 认为 token 级比率在长序列和 MoE 上噪声大，改成序列级。

和 Dr. GRPO 的对比是常考点：两者都处理长度带来的偏差。DAPO 用整组总 token 数做分母，Dr. GRPO 用一个固定常数（如生成长度上限）做分母，两种做法都让 token 的权重不再取决于它所在回答的长度。DAPO 保留 std 归一化，Dr. GRPO 去掉。跨 batch 时 DAPO 的分母是随机量，期望梯度不是策略梯度的常数倍，详见 [training/03 第 3 节](../tracks/training/03-grpo-family/README.md#3-dr-grpo去掉两处归一化)。

## 5 面试常见追问

1. 为什么只调大上 clip，不调大下 clip？→ 上 clip 限制的是正优势 token 的概率上涨，绝对涨幅 ε·π_old，对低概率 token 限制最严，调大它给探索留空间；下 clip 限制负优势 token 的概率下降，调大会把这些 token 压到接近 0，采样空间塌缩。
2. Clip-Higher 只在什么条件下起作用？→ 只在 r 能离开 1 时：同一批数据要更新多次（4.1 节每个 rollout 步 16 次）。每批只更新一次时 r ≡ 1，clip 永不触发。
3. 动态采样会不会让训练变慢？→ 要多采样，期望约 N/(1−z) 道题；但同步系统里生成时间由长尾样本主导，多几道题影响小；而且每步都是有效梯度，收敛需要的步数更少（图 6）。
4. 不做动态采样，零优势组的害处只是“这组没梯度”吗？→ 还有两点：有效题数随机，梯度方差变大；token 级分母里仍有这些组的 token，把其他组的梯度一起缩小，等效学习率随训练下降。
5. token 级 loss 和样本级 loss 的区别？→ 样本级每个 token 权重 `1/(G|o_i|)`，长的错误回答罚得轻；token 级都是 `1/Σ|o_i|`。和 Dr. GRPO 的区别在跨 batch：DAPO 分母随长度变，Dr. GRPO 是常数。
6. 为什么去掉 KL？→ 长 CoT 推理训练中，模型分布本来就要大幅偏离初始模型，KL 约束反而限制能力提升。代价是失去对漂移的约束，需要靠 clip、监控熵和长度来保证稳定。
7. 截断样本为什么不能直接给负奖励？→ 推理正确但写得太长的回答也会被罚，模型分不清是推理错了还是太长了，引入奖励噪声。先屏蔽截断样本的 loss，再用缓冲区内的线性惩罚，把“别写太长”作为单独、平滑的信号。
8. 式 13 的三个分段怎么对应 4.1 节的数字？→ L_max = 20,480，L_max − L_cache = 16,384；16,384 以内不罚，之后每多 4,096 个 token 罚满 −1；生成上限等于 L_max，第三段实际取不到。
9. 加了长度惩罚后动态采样的过滤条件还对吗？→ 式 11 按是否答对计数，全对但长度不同的组优势不为 0 却被丢掉；如果想保留这部分长度信号，过滤要改成按整形后奖励是否全等判断。
10. 训练时该监控什么？→ 回答长度（配合验证集准确率）、训练奖励、熵、生成概率（图 7）。熵快速下降说明塌缩，熵暴涨常伴随乱码和重复；训练奖励上升而验证集不动说明过拟合。

## 6 读原文时重点看哪里

- **第 2 节，式 1 到式 7**：2.2 节末尾“GRPO 在样本级计算目标”，2.3 节去掉 KL 的理由；注意式 4 分子的小写 r_i。
- **式 8 到式 12**：同一个目标，每加一项技术高亮一处变化（HTML 版是红色）。
- **3.1 到 3.3 节**：Clip-Higher 的上界例子与图 2、图 3a；准确率为 1 的题占比（图 3b）与动态采样效果（图 6）；token 级 loss 对熵和长度的影响（图 4）。
- **3.4 节、式 13 和图 5**：超长过滤和软惩罚；对照 4.1 节的长度数字读式 13。
- **算法 1**：缓冲区不满 N 就继续采。
- **4.1 节、表 1**：完整超参数和逐项叠加的消融。
- **4.3 节和图 7**：训练监控的四个指标，工程上最实用的一节。
- **附录 A**：答案改写成整数的 prompt 流程。

## 7 最小复现

每段可独立运行，都不涉及神经网络：7.1 把一个 token 和“其余所有 token”看作二分类，π = sigmoid(z)；7.2 用 Beta 分布模拟题目难度；7.3 用手造的长度和奖励。

### 7.1 Clip-Higher：低概率 token 每个 rollout 步的上升空间

验证 3.1 节的例子（0.01 → 0.012、0.9 不受限），ε_high = 0.28 时的单步上限，2.3 节推导的“涨到 0.5 需要的 rollout 步数”，以及调大 ε_low 时负优势 token 被压到接近 0。简化：一个 rollout 步内用小步长梯度上升到 clip 触发为止，代替 16 次 mini-batch 更新。

```python
import numpy as np

def surrogate_grad_r(r, A, eps_low, eps_high):
    """式 10 单个 token 的 min(r·A, clip(r, 1−ε_low, 1+ε_high)·A) 对 r 的导数：没被 clip 时是 A，被 clip 时是 0"""
    clipped = (A > 0 and r > 1 + eps_high) or (A < 0 and r < 1 - eps_low)
    return 0.0 if clipped else A

def one_rollout_step(p_old, A, eps_low, eps_high, lr=5e-4, iters=10**6):
    """一个 rollout 步内对同一批数据做多次梯度更新（4.1 节每步 16 次，这里取到收敛）。
    简化：只看这一个 token，其余 token 合成一类，p = sigmoid(z)；∂r/∂z = r·(1 − p)"""
    z = np.log(p_old / (1 - p_old))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-z)); r = p / p_old
        g = surrogate_grad_r(r, A, eps_low, eps_high)
        if g == 0.0:
            break
        z += lr * g * r * (1 - p)
    return 1 / (1 + np.exp(-z))

# 1) 3.1 节的例子：ε = 0.2 时上界 π_old·(1+ε)，0.01 → 0.012，0.9 → 1.08（超过 1，等于不受限）
assert np.isclose(0.01 * 1.2, 0.012) and np.isclose(0.9 * 1.2, 1.08)
p_lo = one_rollout_step(0.01, +1, 0.2, 0.2)
assert 0.012 <= p_lo < 0.012 * (1 + 2e-3)                    # 梯度停在比率刚过 1+ε 的地方
p_hi = one_rollout_step(0.9, +1, 0.2, 0.2, lr=1.0, iters=20000)
assert p_hi > 0.999                                          # 高概率 token 一步之内就能接近 1，clip 从不触发
# ε_high = 0.28：低概率 token 的单步上限变成 0.0128
assert 0.0128 <= one_rollout_step(0.01, +1, 0.2, 0.28) < 0.0128 * (1 + 2e-3)

# 2) 一个持续正优势的低概率 token，要几个 rollout 步才能升到 0.5（推导：≈ log(50)/log(1+ε_high)）
def steps_to(p0, target, eps_high):
    p, k = p0, 0
    while p < target:
        p = one_rollout_step(p, +1, 0.2, eps_high); k += 1
    return k
k20, k28 = steps_to(0.01, 0.5, 0.2), steps_to(0.01, 0.5, 0.28)
assert k20 == int(np.ceil(np.log(50) / np.log(1.2)))         # 22
assert k28 == int(np.ceil(np.log(50) / np.log(1.28)))        # 16
assert k28 < k20

# 3) 下界：负优势 token 每步最多降到 π_old·(1−ε_low)。ε_low 调大，几步就压到接近 0（3.1 节末尾的理由）
def shrink(p0, eps_low, steps=10):
    p = p0
    for _ in range(steps):
        p = one_rollout_step(p, -1, eps_low, 0.28)
    return p
assert np.isclose(shrink(0.3, 0.2), 0.3 * 0.8 ** 10, rtol=1e-2)   # ≈ 0.032
assert shrink(0.3, 0.8) < 0.3 * 0.2 ** 10 * 1.01                    # ≈ 3e-8，采样时基本不会再出现
print("0.01 升到 0.5 的 rollout 步数：ε_high=0.2 →", k20, "，ε_high=0.28 →", k28)
print("10 步负优势后 0.3 → ε_low=0.2:", f"{shrink(0.3, 0.2):.4f}", " ε_low=0.8:", f"{shrink(0.3, 0.8):.1e}")
```

输出：
```text
0.01 升到 0.5 的 rollout 步数：ε_high=0.2 → 22 ，ε_high=0.28 → 16
10 步负优势后 0.3 → ε_low=0.2: 0.0322  ε_low=0.8: 3.1e-08
```

这里给的是 clip 允许的最大涨幅，16 次 mini-batch 更新在真实系统里未必能顶到上限。

### 7.2 Dynamic Sampling：过滤后的有效 batch 与采样代价

验证 2.4 节推导的零优势比例 z = E[p^G + (1−p)^G]、过滤后缓冲里每组优势非零、每步要采约 N/(1−z) 道题，以及不过滤时零优势组的 token 怎样稀释 token 级分母。简化：题目通过率 p 服从 Beta 分布（参数是假设的，“后期”对应图 3b 全对题变多），回答之间独立；每轮生成 64 道题，凑满 512 道有效题为止。蒙特卡洛的容差按样本量取 5 倍标准误，种子 0 到 3 都通过。

```python
import numpy as np
from math import lgamma, exp

G, N = 16, 512                        # 4.1 节：每题 16 个回答，prompt batch 512
n_gen = 64                            # 假设：每轮生成 64 道题，凑不满就再来一轮

def zero_frac(a, b):
    """通过率 p ~ Beta(a, b) 时，一组 G 个回答全对或全错的概率 z = E[p^G + (1−p)^G]（Beta-二项分布的两端）"""
    lB = lambda x, y: lgamma(x) + lgamma(y) - lgamma(x + y)
    return exp(lB(a + G, b) - lB(a, b)) + exp(lB(a, b + G) - lB(a, b))

def dynamic_sampling_step(rng, a, b):
    """算法 1 第 2–8 行：采题、每题 G 个回答、丢掉全对或全错的组、放进缓冲，缓冲不满 N 就继续采。
    简化：每题的通过率 p 从 Beta(a, b) 抽，奖励按式 7 取 ±1。返回 (这一步采了多少道题, 缓冲里的 N 组奖励)"""
    buf, drawn = [], 0
    while len(buf) < N:
        k = rng.binomial(G, rng.beta(a, b, size=n_gen))      # 每题答对的个数
        drawn += n_gen
        buf += [np.r_[np.ones(kk), -np.ones(G - kk)] for kk in k[(k > 0) & (k < G)]]   # 式 11 的约束
    return drawn, buf[:N]

adv = lambda R: (R - R.mean()) / R.std()                    # 式 9

rng = np.random.default_rng(0)
# 训练早期和后期的通过率分布：后期多数题已经全对（对应图 3b 准确率为 1 的题占比上升）
for name, (a, b) in {"早期": (1.0, 3.0), "后期": (6.0, 0.4)}.items():
    z = zero_frac(a, b)
    # 1) 闭式 z 与蒙特卡洛一致。20 万道题，比例的标准差 sqrt(z(1−z)/S)，容差 5 倍
    S = 200_000
    k = rng.binomial(G, rng.beta(a, b, size=S))
    assert abs(np.mean((k == 0) | (k == G)) - z) < 5 * np.sqrt(z * (1 - z) / S)

    steps = [dynamic_sampling_step(rng, a, b) for _ in range(200)]
    drawn = np.array([d for d, _ in steps])
    # 2) 缓冲里每组的优势都不为零；除以 std 后组内优势和为 0、平方均值为 1
    A = np.array([adv(R) for R in steps[0][1]])
    assert len(A) == N and np.all(np.abs(A).sum(1) > 0)
    assert np.allclose(A.sum(1), 0) and np.allclose((A ** 2).mean(1), 1)
    # 3) 每步要采的题数约为 N/(1−z)，按轮采最多多出 n_gen 道。200 步的均值，容差取 5 倍标准误
    se = drawn.std() / np.sqrt(len(drawn))
    assert N / (1 - z) - 5 * se < drawn.mean() < N / (1 - z) + n_gen + 5 * se
    print(f"{name}: z = {z:.3f}，不过滤时有梯度的题 ≈ {(1 - z) * N:.0f}/{N}，"
          f"过滤后每步平均采 {drawn.mean():.0f} 道题（N/(1−z) = {N / (1 - z):.0f}）")

# 4) 不过滤时，token 级 loss 的分母里还有零优势组的 token：有效梯度按它们的 token 占比缩小
lengths = rng.integers(200, 2000, size=(N, G))
zero = np.zeros(N, bool); zero[rng.permutation(N)[:int(0.6 * N)]] = True   # 60% 的题全对或全错
scale = lengths[~zero].sum() / lengths.sum()
assert abs(scale - (~zero).mean()) < 0.02      # 长度与是否全对无关时，缩放 ≈ 有效题占比；比例标准差约 0.003
print(f"60% 零优势组、不过滤时，有梯度 token 在分母里只占 {scale:.3f}")
```

输出：
```text
早期: z = 0.159，不过滤时有梯度的题 ≈ 431/512，过滤后每步平均采 640 道题（N/(1−z) = 609）
后期: z = 0.586，不过滤时有梯度的题 ≈ 212/512，过滤后每步平均采 1270 道题（N/(1−z) = 1237）
60% 零优势组、不过滤时，有梯度 token 在分母里只占 0.402
```

后期一半以上的组是零优势组，不过滤时一个 512 题的 batch 只有约 212 道题有梯度；过滤后每步要采约 2.4 倍的题。这个倍数在生成占大头的系统里就是额外的生成量，论文的“影响不大”依赖同步、长尾主导的假设。

### 7.3 token 级与样本级聚合、软超长惩罚

验证 2.5 节乱码长回答在两种聚合下的每 token 惩罚，式 13 与 4.1 节数字的对应、连续性和斜率，以及 2.2 节指出的“全对但长度不同”的组被式 11 丢掉。简化：只看第一次更新前（r = 1，clip 不起作用），每个 token 的梯度系数就是 token 权重 × 优势。

```python
import numpy as np

# 一组 G = 4（3.3 节的情形）：两条正确、一条错误的短回答、一条超长的乱码回答，奖励按式 7 取 ±1
L = np.array([800, 3000, 600, 12000])                # 每条回答的 token 数（假设）
R = np.array([1., 1., -1., -1.])
A = (R - R.mean()) / R.std()                        # 式 9：这里是 [1, 1, −1, −1]
G = len(L)

# 第一次更新前 r = 1，clip 不起作用，目标对每个 token 的 log π 的导数就是 token 权重 × 优势
w_sample = 1 / (G * L)                              # 式 5：(1/G)·(1/|o_i|)
w_token = np.full(G, 1 / L.sum())                   # 式 12：1/Σ|o_i|
coef_sample, coef_token = w_sample * A, w_token * A

# 1) 样本级：每条回答的总权重都是 1/G，乱码回答每个 token 的惩罚只有错误短回答的 600/12000 = 1/20
assert np.allclose(w_sample * L, 1 / G)
assert np.isclose(coef_sample[3] / coef_sample[2], 600 / 12000)
# 2) token 级：每个 token 的系数绝对值相同，回答的总权重正比于长度，乱码回答占错误一方总权重的 12000/12600
assert np.allclose(np.abs(coef_token), 1 / L.sum())
assert np.isclose((w_token * L)[3] / (w_token * L)[2:].sum(), 12000 / 12600)
# 3) 样本级下每条回答总权重相同，组内优势和为 0，所以“回答总权重 × 优势”加起来是 0；
#    token 级下长回答占的比重更大，这一组错误一方更长，加起来为负，净信号偏向压低
assert np.isclose((w_sample * L * A).sum(), 0)
assert (w_token * L * A).sum() < 0
print("每 token 系数(×1e-4) 样本级:", np.round(coef_sample * 1e4, 3), " token 级:", np.round(coef_token * 1e4, 3))

# 4) 式 13 的软超长惩罚。4.1 节：期望最大长度 16,384、缓冲区 4,096、生成上限 20,480，所以 L_max = 20,480
def r_length(n, L_max=20480, L_cache=4096):
    if n <= L_max - L_cache:
        return 0.0
    if n <= L_max:
        return ((L_max - L_cache) - n) / L_cache
    return -1.0
assert r_length(16384) == 0.0 and r_length(16384 + 1024) == -0.25 and r_length(20480) == -1.0
# 生成上限就是 L_max，第三段 |y| > L_max 实际取不到；被截断的回答长度恰为 L_max，由第二段给出 −1
xs = np.arange(16000, 20481)
ys = np.array([r_length(x) for x in xs])
assert np.all(np.diff(ys) <= 0) and np.allclose(np.diff(ys[xs > 16384]), -1 / 4096)
# 分段函数在两个端点连续
assert np.isclose(r_length(16385), -1 / 4096) and np.isclose(r_length(20480), r_length(20481))

# 5) 推导：惩罚加到正确性奖励上之后，“全对但长度不同”的组奖励不再相同，优势也不再为 0；
#    但式 11 的约束只看是否答对，这样的组仍会被动态采样丢掉
lens = np.array([15000, 17408, 18432, 20000])
R_all_correct = 1 + np.array([r_length(n) for n in lens])        # [1, 0.75, 0.5, 0.1171875]
assert R_all_correct.std() > 0
correct = np.ones(len(lens), bool)                                # 4 条 is_equivalent 都为真
kept = 0 < correct.sum() < len(lens)
assert not kept
print("全对组的整形后奖励:", R_all_correct, " 被式 11 保留:", kept)
```

输出：
```text
每 token 系数(×1e-4) 样本级: [ 3.125  0.833 -4.167 -0.208]  token 级: [ 0.61  0.61 -0.61 -0.61]
全对组的整形后奖励: [1.        0.75      0.5       0.1171875]  被式 11 保留: False
```

## 8 资料

- Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)，arXiv 2503.14476，v1 2025-03-18，v2 2025-05-20。核对用 [v2 PDF](https://arxiv.org/pdf/2503.14476v2) 与 [HTML](https://arxiv.org/html/2503.14476)，2026-11-30 打开：第 1 节、2.1 到 2.4 节式 1 到式 7、第 3 节式 8 到式 13、算法 1、3.5 节、4.1 到 4.4 节、表 1、表 2、图 1 到图 7 的图注、附录 A、附录 B。式 4、式 8 到式 13 的符号按 HTML 里的 LaTeX 源核对。表 1 的具体数字未写入本文。项目页 [dapo-sia.github.io](https://dapo-sia.github.io/)、训练框架 [verl](https://github.com/volcengine/verl) 均为论文首页给出
- 知识章：[training/03 GRPO 及其变体](../tracks/training/03-grpo-family/README.md#4-dapo四个工程改进)（四项技术的推导、三种聚合的权重表与代码、软超长惩罚代码、Dr. GRPO 对比）、[training/04 Agentic RL](../tracks/training/04-agentic-rl/README.md#5-异步-rollout-与长尾)（长尾与异步 rollout、工具超时截断）
