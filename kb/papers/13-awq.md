# 13 AWQ：按激活找显著通道的权重量化

> 论文：AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration（v6 PDF 标题为 “…for On-Device LLM Compression and Acceleration”）
> 作者：Ji Lin、Jiaming Tang（两人为算法共同负责人）、Haotian Tang、Shang Yang（系统共同负责人）、Wei-Ming Chen、Wei-Chen Wang、Guangxuan Xiao、Xingyu Dang、Chuang Gan、Song Han（MIT、上海交大、NVIDIA 等）
> arXiv：[2306.00978](https://arxiv.org/abs/2306.00978)，v1 2023-06-01（本文核对 v6，2026-04-25，MLSys 2024 版）
> 相关章节：[inference/04 量化](../tracks/inference/04-quantization/README.md#5-ptqgptq-与-awq)、[inference/06 端侧推理](../tracks/inference/06-on-device/README.md)
> 相关方向：inference

## 1 解决什么问题

论文的出发点是端侧部署：本地运行能减少云端成本、离线可用、保护隐私，但模型太大，设备资源有限。低位宽的只量化权重（weight-only）能大幅降低显存占用，但难做好：

| 做法 | 缺陷 |
|---|---|
| QAT（训练时量化） | 训练成本高，难以扩展到大模型 |
| PTQ 的朴素做法：逐组四舍五入（RTN） | 低位宽时精度损失大 |
| GPTQ：用二阶信息做误差补偿 | 重构过程可能过拟合校准集，在分布外领域扭曲学到的特征（图 8）；对部分模型（如 LLaMA-7B、OPT-66B）需要重排技巧才好用 |

论文关注 W4A16 这类只量化权重的设置（另一类是 W8A8，权重和激活都量化到 INT8），理由是它既降低显存门槛，又能加速访存受限的逐 token 生成（第 2 节）。

论文的两部分贡献要分开看：第 3 节的 AWQ 是量化算法，决定权重量化成什么；第 4 节的 TinyChat 是推理系统，把 4 位权重省下的访存变成实测速度。面试里常把两者混在一起问。

## 2 方法

### 2.0 符号表

| 符号 | 含义（原文位置） |
|---|---|
| `w`、`w` | 一组（group）权重、组里的一个元素（3.2 节）；`y = wx` |
| `N` | 量化位数（式 1） |
| `Δ`、`Δ'` | 由组内绝对值最大值决定的量化因子；缩放后新的量化因子（式 1、式 3） |
| `Round(·)`、`RoundErr(·)` | 取整；取整误差，按 `Δ` 为单位（3.2 节） |
| `s`；`W`、`X` | 标量缩放（3.2 节），加粗时是逐输入通道的缩放向量（式 4）；原 FP16 权重、校准集缓存的该层输入（式 4） |
| `Q(·)`、`L(s)` | 权重量化函数，如 INT3/INT4、组大小 128；量化后层输出与原输出的差（式 4） |
| `s_X` | 每个输入通道激活的平均幅度（式 5） |
| `α` | 式 5 的唯一超参数，`α ∈ [0, 1]` |

### 2.1 观察：只保护 1% 的显著权重就够了（3.1 节、表 1）

INT3、组大小 128 量化 OPT-1.3B/6.7B/13B，保留一小部分输入通道（0.1%、1%、3%）为 FP16，其余量化，看 WikiText-2 困惑度：

- 按**权重大小**（L2 范数）选通道保留 FP16，提升和随机选差不多；
- 按**激活大小**选通道，只保留 0.1% 到 1% 的通道就能大幅改善困惑度。论文报告 OPT-6.7B 上 RTN 是 23.54，按激活保留 1% 是 11.39，按权重保留 1% 是 22.37。

论文的解释（假设）：输入特征幅度大的通道通常更重要，保留对应权重就保留了这些特征，这就是“activation-aware”。为什么按权重范数选没用（推导）：通道 j 对输出误差的贡献是 `e_j · x_j`，舍入误差 `e_j` 的量级由组的 `Δ` 决定，和 `w_j` 自己多大关系不大，`x_j` 的幅度却在通道间差很多（第 7 节代码 2）。

**问题**（原文小标题 “Limitations”）：混合精度不增加多少总比特数，但系统实现困难、对硬件不友好。

### 2.2 用缩放代替混合精度（3.2 节，式 1 到式 3）

量化函数（式 1）：

```text
Q(w) = Δ · Round(w / Δ),   Δ = max(|w|) / 2^(N−1)                     （式 1）
```

一个细节（推导）：按式 1，组内绝对值最大的那个正数会映到 `2^(N−1)`，超出有符号 N 位整数的上界 `2^(N−1) − 1`，所以式 1 是用来分析的理想形式。官方实现（`awq/quantize/quantizer.py`）默认用带零点的非对称量化，`scales = (max − min) / (2^N − 1)`；对称分支的注释写着 “we actually never used this”。

对组里一个权重 `w` 乘 `s > 1`、对输入 `x` 除以 `s`，数学上等价，量化后不同（式 2）：

```text
Q(w·s) · (x/s) = Δ' · Round(w·s / Δ') · x · (1/s)                      （式 2）
```

误差写成（式 3）：

```text
Err(Q(w) x)        = Δ  · RoundErr(w / Δ)     · x
Err(Q(w·s)(x/s))   = Δ' · RoundErr(w·s / Δ')  · x · (1/s)                （式 3）
```

推导每一步（推导，把论文的三个经验判断标成假设）：

```text
第 1 步  Q(w)x − wx = Δ·[Round(w/Δ) − w/Δ]·x                    记 RoundErr(z) = |Round(z) − z| ∈ [0, 0.5]
第 2 步  Q(w·s)(x/s) − wx = Δ'·[Round(ws/Δ') − ws/Δ']·x/s        x/s 和 w·s 相乘时 s 消掉，只剩舍入误差带的 1/s
第 3 步  假设 1：RoundErr 近似 U[0, 0.5]，期望 0.25，与 s 无关    → 两式里的 E[RoundErr] 相同
         假设 2：只放大一个元素通常不改组最大值                  → Δ' ≈ Δ
         假设 3：Δ 和 x 用 FP16 表示，本身没有量化误差
第 4 步  E|新误差| / E|旧误差| = (Δ'/Δ) · (1/s)                   s > 1 且 Δ' ≈ Δ 时小于 1
```

论文原文只写了第 3、4 步的结论。第 1、2 步和下面两点是展开（推导，第 7 节代码 1 验证）：假设 2 不成立的组里，被放大的显著权重自己成了组最大值，正好落在格点上、误差为 0，所以实测误差比**小于**表 2 第 3 行的 `E[Δ'/Δ]/s`；同组的非显著权重误差按 `Δ'/Δ` 被放大，这是 s 不能无限大的原因。

**验证**（表 2，OPT-6.7B，INT3-g128，1% 显著通道乘 s）：

| | s = 1 | s = 1.25 | s = 1.5 | s = 2 | s = 4 |
|---|---|---|---|---|---|
| Δ' ≠ Δ 的比例 | 0% | 2.8% | 4.4% | 8.2% | 21.2% |
| 平均 Δ'/Δ | 1 | 1.005 | 1.013 | 1.038 | 1.213 |
| 平均 Δ'/Δ · 1/s | 1 | 0.804 | 0.676 | 0.519 | 0.303 |
| Wiki-2 困惑度（论文报告） | 23.54 | 12.87 | 12.48 | 11.92 | 12.36 |

s < 2 时 Δ 变化的组不到 5%；s 继续增大，显著通道的相对误差继续变小，但非显著通道的误差被 `Δ'/Δ` 放大，最好的困惑度出现在 s = 2。所以保护显著通道时还要同时考虑非显著通道。

![AWQ 用缩放代替混合精度：第一部分是一层 y = W X 的等价变换，显著通道的权重乘 s 再按组量化、输入同比例除以 s，结果和原式数学上等价，量化后显著权重的误差比约为 (Δ′/Δ) · (1/s)，但被放大的权重成了组最大值时 Δ′ 变大，同组非显著权重的误差也跟着放大；第二部分是表 2，OPT-6.7B 的 INT3-g128 量化只给 1% 显著通道乘 s，s 从 1 到 1.25、1.5、2、4，Δ′ 变了的组从 0% 升到 21.2%，显著通道的误差比从 1 降到 0.303，困惑度从 RTN 的 23.54 降到 s = 2 时最好的 11.92，s = 4 又回升到 12.36；第三部分是自动搜索，令 s = s_X^α 只搜一个 α，以及部署时把 diag(s)⁻¹ 并进前一个算子，不多一次乘法；底部对比按权重 L2 范数选 1% 通道保留 FP16 困惑度 22.37，按激活选是 11.39](assets/awq-scaling.svg)

### 2.3 自动搜索缩放因子（3.2 节，式 4、式 5）

对每一层，找让量化后输出最接近原输出的逐输入通道缩放：

```text
s* = argmin_s L(s)
L(s) = ‖ Q(W · diag(s)) (diag(s)^(−1) · X) − W X ‖                      （式 4）
```

`X` 从一小份预训练数据里的校准集缓存，论文的理由是不过拟合特定任务；`diag(s)^(−1) · X` 通常能融合进前一个算子。量化函数不可导，不能直接反向传播；论文试过近似梯度的方法（STE、LSQ 一类），说收敛仍不稳定。

所以按“显著性由激活决定”定一个很小的搜索空间：

```text
s = s_X^α,   α* = argmin_α L(s_X^α)                                     （式 5）
```

`α = 0` 不缩放（就是 RTN），`α = 1` 是搜索空间里最激进的缩放。5.1 节写明 α 的网格大小是 20。之后再做权重裁剪，最小化量化的 MSE。

**目标函数为什么在中间取最小（推导）**。设输入通道相互独立、舍入误差在 `[−Δ'/2, Δ'/2]` 上均匀，对一行权重：

```text
E[(Σ_j e_j x_j / s_j)²] = Σ_组 (Δ'_组² / 12) · Σ_{j∈组} E[x_j²] / s_j²
```

`α` 变大时，`1/s_j²` 把激活大的通道的贡献压下去；但 `Δ'_组` 由组内 `|w_j s_j|` 的最大值决定，也跟着变大，所有通道一起受影响。两项相争，最优 α 落在中间。这个近似式不是论文给的，第 7 节代码 2 用它和真实目标对比，两者的最优 α 很接近。

**官方实现的细节**（`awq/quantize/auto_scale.py`、`auto_clip.py`、`pre_quant.py`，2026-11-30 查阅 main 分支，最新提交 2025-07-17）。论文没写，读代码才知道：

- `s_X` 是 `x.abs().mean(0)`，即每个通道 |x| 的均值；α 取 `{0, 0.05, …, 0.95}`，不含 1。
- 每个 s 都除以 `√(max(s) · min(s))` 归一化。整体乘一个常数不影响量化结果（Δ 同比例变），归一化只是把数值放在 1 附近。
- 误差 `L` 不是单个线性层的输出，而是一个模块的输出 MSE：q/k/v 三个投影共享一个 s（它们的输入都是同一个 LayerNorm 的输出），误差看整个注意力模块；gate/up 共享一个 s，误差看整个 MLP。
- s 并进前一个算子：前面是 LayerNorm/RMSNorm 时除它的权重（和偏置）；前面是线性层时除它的输出通道（如 v_proj → o_proj、up_proj → down_proj）；前面是 GELU 这类激活时插一个 `ScaledActivation`。Llama 的 o_proj 只在 v_proj 和 o_proj 形状相同时才缩放，GQA 模型跳过。
- 裁剪：每组把最大值缩到 `(1 − i/20)` 倍，`i = 0, …, 9`（最多缩到 0.55 倍），每组独立选输出 MSE 最小的；q/k 投影不裁剪，注释说因为后面接 QKᵀ 矩阵乘，难以精确裁剪。
- 逐块处理，下一块的输入用这一块 FP16 的输出算（`inps = layer(inps)` 在缩放和裁剪之前），和 GPTQ 用已量化前缀的输出不同。校准用 `pile-val-backup` 验证集，`entry.py` 里 128 个样本、每段 512 token。

**优点**（3.2 节末）：不做回归（如 GPTQ 的重构），也不做反向传播；只统计每个通道的平均激活幅度，对校准集依赖小、不易过拟合（图 8）、需要的数据更少，能保住校准集分布以外的知识。

### 2.4 TinyChat：把省下的显存变成速度（第 4 节）

**为什么只量化权重能加速端侧生成**（4.1 节、图 3，batch 为 1，FasterTransformer 的 FP16 实现）。4.1 节正文写的是 LLaMA-7B，图 3 标题写的是 Llama-2-7B，原文前后不一。推导在 [inference/04 第 4.2 节](../tracks/inference/04-quantization/README.md#42-用算术强度推一遍) 和 [inference/06 第 2.2 节](../tracks/inference/06-on-device/README.md#22-延迟decode-在端侧是带宽瓶颈)，这里只列原文的数：

- 生成阶段比上下文阶段慢得多：论文报告生成 20 个 token 要 310 ms，处理 200 token 的 prompt 只要 10 ms；
- 4090 峰值算力 165 TFLOPS、带宽 1 TB/s，算术强度低于 165 就受访存限制；FP16 生成阶段的算术强度约为 1；
- 权重访存比激活访存多几个数量级（图 3c）。权重量化到 4 位，算术强度约提高到 4，峰值 4 TFLOPS。

**难点**：W8A8 存储和计算用同一种精度，反量化可以放进 kernel 的收尾（epilogue）；W4A16 存储和计算精度不同，反量化必须放进主计算循环。TinyChat 的做法（4.2 节）：

- **即时反量化**：硬件没有 INT4 乘 FP16 的指令，要先反量化；把反量化融合进矩阵乘 kernel，避免把反量化后的权重写回 DRAM，矩阵乘矩阵和矩阵乘向量都这样做。
- **SIMD 感知的权重打包**：反量化一个 4 位权重要 1 次移位、1 次按位与、1 次 FMA，而真正的计算只有 1 次 FMA。ARM 上把 32 个 4 位权重按 w0, w16, w1, w17, …, w15, w31 重排进 128 位寄存器，3 条 SIMD 指令就能解出全部 32 个权重（图 4），常规顺序 w0, w1, …, w31 则每个权重要 3 条标量指令；论文报告最多 1.2 倍加速。一般规则：2^n 位寄存器里相邻打包的两个权重下标差 2^n/8。GPU 上按 w{0,2,4,6,1,3,5,7} 每 8 个打包。
- **kernel 融合**：LayerNorm 全部算子融合成一个 kernel；QKV 投影融合，位置编码即时计算；预分配 KV Cache，在注意力 kernel 内更新。4090 上每个 FP16 kernel 约 0.01 ms，和 kernel 启动开销相当，所以减少 kernel 数直接带来加速，对 Falcon、StarCoder 这类前向实现低效的模型尤其有用。GPU 上只实现注意力、LayerNorm、线性投影这些必需的 kernel；CPU 上把整张计算图下沉到 C++。

## 3 关键实验结论

实验设置（5.1 节）：只量化权重、分组量化，组大小默认 128；主要看 INT4 和 INT3；校准集取自 Pile 的一小部分，避免过拟合特定下游领域；α 网格大小 20；主要用 WikiText-2 困惑度评估。基线是 RTN（组大小 128 时已经很强）和 GPTQ（含重排版本 GPTQ-R）。ZeroQuant、AdaRound、BRECQ 依赖反向传播、难以扩展到大模型，且不比 GPTQ 好，没有纳入。

只写结论方向，以及论文报告的系统指标：

- **缩放和混合精度效果相当**（表 3）：OPT 1.3B 到 30B，INT3-g128 下 AWQ 稳定好于 RTN，好于固定 s = 2，和保留 1% FP16 的混合精度相当，但对硬件友好。
- **LLaMA、Llama-2 各个规模上好于 RTN 和 GPTQ**（表 4，INT3 和 INT4，7B 到 70B），包括带重排的 GPTQ。
- **不同架构也有效**（表 5）：Mistral（GQA）和 Mixtral（MoE）。
- **指令微调模型**（图 5）：Vicuna 7B、13B 的 INT3-g128 量化，在 80 个问题上用 GPT-4 对比量化版和 FP16 版；两种顺序都测（论文发现 GPT-4 偏向给先出现的回答打高分），共 160 次试次，AWQ 好于 RTN 和 GPTQ。
- **多模态模型**（表 6、表 7、图 6、图 7）：只量化 OpenFlamingo-9B 的语言部分，0 到 32-shot 的 COCO 描述上都好于 RTN 和 GPTQ；VILA-7B/13B 的 INT4-g128 在 11 个视觉语言评测上无损。论文称这是首个 VLM 低位宽量化研究。
- **代码和数学**（表 8）：CodeLlama-7B-Instruct 的 MBPP 与 Llama-2 的 GSM8K，INT4-g128 下和 FP16 相当，好于已有方法。
- **和 GPTQ 正交**（表 9）：INT2-g64 时 RTN 完全失效，AWQ 加 GPTQ 比单用 GPTQ 进一步缩小差距。
- **校准数据更省**（5.3 节、图 8a）：论文报告校准集比 GPTQ 小 10 倍（16 条序列对 192 条）就能达到更好的困惑度。
- **对校准集分布更稳健**（图 8b）：OPT-6.7B INT3-g128，取 Pile 的 PubMed Abstracts 和 Enron Emails 两个子集交叉校准与评测（评测各用 1k 样本，与校准不重叠）；校准和评测分布不同时，AWQ 困惑度只变差 0.5 到 0.6，GPTQ 变差 2.3 到 4.9。
- **系统加速**（5.4 节，论文报告）：测速协议照 exllama，batch 为 1、prompt 4 个 token、生成 200 个 token、取延迟中位数。4090 上对 Llama-2、MPT、Falcon 比 Huggingface FP16 快 2.7 到 3.9 倍；Llama-2-7B 先靠 FP16 kernel 融合从 52 到 62 token/s，再靠量化线性层多 3.1 倍；引言和结论汇总为桌面和移动 GPU 上 3.2 到 3.3 倍，摘要写的是 3 倍以上。Jetson Orin 上比已有系统快 1.2 到 3.0 倍，比 llama.cpp 最多快 1.7 倍，比 AutoGPTQ 至少快 2.6 倍；VILA 在 Orin 上约 3 倍（表 10）。Raspberry Pi 4B 上 7B 模型 0.7 token/s。论文还报告可以在 64GB 的 Jetson Orin 上部署 Llama-2-70B，在 8GB 显存的笔记本 RTX 4070 上运行 Llama-2-13B，而 FP16 连 7B 都放不下。

## 4 局限与后续工作

论文没有单独的局限一节。3.1 节的 “Limitations” 小标题说的是混合精度的硬件问题，是动机，不是 AWQ 的局限。从论文内容能看到的边界：

- **只量化权重**。加速来自 batch 小、访存受限的生成阶段；Prefill 和大 batch 时更接近计算受限，W4A16 的收益会变小，见 [inference/04 第 4 节](../tracks/inference/04-quantization/README.md#4-量化什么在哪个阶段加速)。要在计算受限时加速，需要 W8A8（如 SmoothQuant）或 FP8。论文对所有 LLM 的测速都是 batch 为 1。
- **不处理 KV Cache**。长上下文时 KV 显存可能超过权重，需要 KV 量化，见 [inference/04 第 7 节](../tracks/inference/04-quantization/README.md#7-kv-cache-量化)。
- **评估以困惑度为主**。5.1 节的理由是困惑度能稳定反映模型性能；但困惑度接近不代表多步推理和工具调用能力不变。后续研究发现量化对推理和 Agent 能力的影响随任务难度变化，见 [inference/04 第 8 节](../tracks/inference/04-quantization/README.md#8-量化对-agent-能力的影响)。
- **误差分析是近似的**：`Δ' ≈ Δ` 和 `RoundErr` 均匀分布都是经验假设，所以需要搜索 α，而不是直接给出最优缩放。
- **搜索空间窄、逐模块贪心**：所有通道共用一个 α，只用一阶统计量 `s_X`，不看通道间相关性（GPTQ 用的 Hessian 非对角元），也不看误差在后面各层的传播。搜索空间窄是它不易过拟合的原因之一。能和 GPTQ 叠加是另一回事：AWQ 只做等价缩放、不改舍入方式，GPTQ 改的是缩放后权重的舍入和误差补偿，两步作用在不同环节，所以可以先缩放再用 GPTQ 量化（表 9）。

相关工作的对比见 [inference/04 第 5.5 节](../tracks/inference/04-quantization/README.md#55-gptq-和-awq-对比)。AWQ 的“用等价缩放把量化难度转移”和 SmoothQuant 思路相近：SmoothQuant 把激活的离群值难度搬到权重上，让两者都能用 INT8；AWQ 放大显著权重通道，让它们的相对量化误差变小。两者的 s 都写成激活统计量的 α 次方，但 SmoothQuant 的 α 是手调的迁移强度，AWQ 的 α 按输出误差逐层搜。

## 5 面试常见追问

1. 为什么只量化权重，却要看激活来找重要权重？→ 输出误差是“权重误差乘以输入”。舍入误差的量级由组的 Δ 决定，和权重自己多大关系不大；输入幅度大的通道把误差放大得最多。表 1 里按权重大小选通道和随机选差不多，按激活大小选只保留 0.1% 到 1% 就有明显改善。
2. 缩放为什么能减小误差？→ 权重乘 s、输入除以 s，数学等价。缩放后的误差 `Δ'·RoundErr·x/s`，在 `Δ'` 基本不变、`RoundErr` 期望不变时，相对误差约缩小为 1/s。s 太大时组内最大值变大，`Δ'` 变大，同组其他通道的误差被放大，所以要搜索。表 2 里 s = 2 最好。
3. 表 2 第 3 行的 `Δ'/Δ · 1/s` 是显著权重的真实误差比吗？→ 只是上界。Δ 变了的组里，放大后的显著权重自己成了组最大值，正好落在格点上，误差为 0，真实误差比更小（第 7 节代码 1）。
4. α 是什么？怎么定？→ 缩放因子 `s = s_X^α` 的指数，s_X 是通道平均激活幅度。α = 0 不缩放，α = 1 最激进。对每层在 [0, 1] 上网格搜索（论文网格大小 20，官方代码是 0 到 0.95），目标是量化后模块输出和原输出的 MSE 最小。
5. 为什么不直接对 s 做梯度下降？→ Round 不可导；论文说近似梯度的方法收敛不稳定。一维网格搜索每层只要 20 次前向，稳定、对数据需求少。
6. AWQ 和 GPTQ 的区别？→ GPTQ 逐列量化，用 Hessian 逆把误差补偿到未量化的列，做的是重构，依赖校准数据、有过拟合风险；AWQ 只统计激活幅度并做等价缩放，舍入本身还是 RTN，不做重构也不反传，校准数据少、对分布更稳健。两者可以结合，INT2-g64 时一起用效果更好。
7. AWQ 和“保留 1% FP16”比，各有什么代价？→ 混合精度要两种数据类型和不规则访存，kernel 难写；AWQ 全是统一的 INT 格式，s 并进前一个算子，运行时零开销。表 3 里两者精度相当。
8. 缩放因子 `diag(s)^(−1)` 作用在输入上，推理时会多一次乘法吗？→ 不会。并进前一个 LayerNorm 的 γ、β，或前一个线性层的输出通道；前面是 GELU 时官方实现插一个缩放激活。共享同一个输入的 q/k/v 必须用同一个 s。
9. W4A16 为什么在端侧能加速？大 batch 服务时呢？→ batch 为 1 的生成阶段算术强度约为 1，严重访存受限，权重读取占主导，权重压到 4 位，权重访存降为 1/4。大 batch 或 Prefill 时更接近计算受限，INT4 权重还要反量化回 FP16 再算，收益变小甚至变慢，这时 W8A8 或 FP8 更合适。
10. W4A16 的 kernel 为什么比 W8A8 难写？→ W8A8 用 INT8 存也用 INT8 算，反量化放在收尾；W4A16 存 INT4、算 FP16，反量化必须在主循环里，每个权重多 3 条指令，所以要 SIMD 感知打包和 kernel 融合。
11. 为什么说 AWQ 对校准集不敏感？→ 只用校准集算每个通道的平均 |x|，这是一阶统计量，换个领域的数据通道排序变化不大；GPTQ 的重构用到二阶统计量并直接改权重值，更容易贴合校准分布。图 8b 的交叉校准实验是证据。

## 6 读原文时重点看哪里

- **图 2**：RTN、保留 1% FP16、缩放三种做法的对比，一张图讲清动机和方法。注意图里 OPT-6.7B INT3-g128 的困惑度写的是 43.2 → 13.0，表 1 到表 3 同一设置的 RTN 是 23.54、AWQ 是 11.39，原文没解释差别。
- **表 1**：按激活、按权重、随机选通道保留 FP16 的对比。
- **3.2 节，式 1 到式 5 和表 2**：误差分析的三个经验判断、s = 2 最好的原因、搜索目标和搜索空间。
- **表 3**：AWQ 与 RTN、混合精度的对比。3.2 节正文说 OPT 上的消融在“表 5”，对应结果实际在表 3，表 5 是 Mistral/Mixtral 的结果。
- **4.1 节、图 3 和 4.2 节、图 4**：生成阶段的屋顶线分析；即时反量化、SIMD 感知打包、kernel 融合。
- **5.1 节、图 8**：量化设置和基线；校准集大小和分布稳健性的对比，支撑“不过拟合校准集”。
- **5.4 节、图 9、图 10、表 10**：TinyChat 的速度对比。第 1 节写 4070 上 13B 是 30 token/s，5.4 节写 33 token/s。
- **官方代码** `_search_module_scale`（`auto_scale.py`）和 `auto_clip_layer`（`auto_clip.py`）：论文没写的归一化、模块级误差、裁剪范围。

## 7 最小复现

三段代码只用 numpy，固定随机种子，可独立运行，换种子 1 到 5 都通过。量化 kernel 和 [inference/04 第 5.4 节](../tracks/inference/04-quantization/README.md#54-实现awq-式通道缩放) 的同类代码相互独立；那里用 INT4、手动放大显著通道，这里用论文表 1 到表 3 的 INT3-g128，重点放在式 3 的逐项验证和式 5 目标函数的形状。

**代码 1：式 3 的误差比和表 2 的三行统计量**。简化假设：权重 i.i.d. 标准正态；每组只有 1 个“显著”元素被放大（论文是 1% 的通道，一组 128 个里约 1 个）；`x` 是公共因子，取 1。用式 1 原样（不截断）。样本是 20 万个组，均值检查的容差取 5 倍标准误；“RoundErr 期望不随 s 变”本身是近似，容差按实测偏差取 3%。

```python
import numpy as np

rng = np.random.default_rng(0)
N, g, G = 3, 128, 200_000             # INT3、组大小 128、20 万个组（每行一组）
W = rng.normal(size=(G, g))
sal = 1                               # 每组第 1 个元素当显著权重；x 是公共因子，取 1

def quant(w):
    """式 1 原样：Δ = max|w| / 2^(N−1)，Round 后不截断。"""
    delta = np.abs(w).max(axis=1, keepdims=True) / 2 ** (N - 1)
    return delta * np.round(w / delta), delta[:, 0]

q0, d0 = quant(W)
e0 = np.abs(q0 - W)

# 1) 经验判断 1：RoundErr ~ U[0, 0.5]，均值 0.25。组最大值落在格点上、误差为 0，排除。方差 1/48，容差 5 倍标准误
z = (e0 / d0[:, None])[np.abs(W) < np.abs(W).max(axis=1, keepdims=True)]
assert abs(z.mean() - 0.25) < 5 * np.sqrt(1 / 48 / z.size)
assert abs(np.mean(z < 0.25) - 0.5) < 5 * np.sqrt(0.25 / z.size)

others = np.r_[0:sal, sal + 1:g]
print(f"RoundErr 均值 {z.mean():.4f}")
print("   s   Δ'≠Δ   E[Δ'/Δ]  E[Δ'/Δ]/s  显著误差比  Δ不变组内×s  非显著误差比")
for s in (1.25, 1.5, 2.0, 4.0, 8.0):
    Ws = W.copy(); Ws[:, sal] *= s
    qs, ds = quant(Ws)
    e_sal = np.abs(qs[:, sal] / s - W[:, sal])           # 式 3：Q(w·s)·(x/s) 与 w·x 之差
    r = ds / d0
    same = np.isclose(ds, d0)
    pred = np.mean(r / s)                                 # 表 2 第 3 行的统计量
    meas = e_sal.mean() / e0[:, sal].mean()
    cond = e_sal[same].mean() / e0[same, sal].mean() * s  # Δ 不变的组里，误差比应正好是 1/s
    other = np.abs(qs[:, others] - W[:, others]).mean() / e0[:, others].mean()
    print(f"{s:5}  {1 - same.mean():5.1%}  {r.mean():7.3f}  {pred:9.3f}  {meas:10.3f}  {cond:11.3f}  {other:12.3f}")
    # 2) Δ' = Δ 时误差比 ≈ 1/s（RoundErr 均值不随 s 变）。INT3 只有几个格子，这是近似，实测偏差 < 2%，容差取 3%
    assert abs(cond - 1) < 0.03
    # 3) 非显著权重的误差被 Δ'/Δ 放大。s = 8 时 Δ' 超过 2Δ，多数权重落进 0 那一格、RoundErr 不再均匀，只查方向
    assert other > 1 and (s > 4 or abs(other / r.mean() - 1) < 0.02)
    # 4) 实测比不超过 E[Δ'/Δ]/s：Δ 变了的组，显著权重自己成了组最大值，落在格点上、误差为 0
    assert meas < pred
    assert np.all(e_sal[~same] < 1e-12)
```

运行输出：
```text
RoundErr 均值 0.2501
   s   Δ'≠Δ   E[Δ'/Δ]  E[Δ'/Δ]/s  显著误差比  Δ不变组内×s  非显著误差比
 1.25   3.0%    1.004      0.803       0.783        1.005         1.004
  1.5   6.8%    1.014      0.676       0.629        0.991         1.014
  2.0  16.6%    1.056      0.528       0.423        0.995         1.055
  4.0  48.4%    1.417      0.354       0.132        0.987         1.405
  8.0  72.5%    2.434      0.304       0.035        1.006         2.220
```

读法：“Δ 不变组内 × s” 一列约等于 1，说明 Δ' = Δ 时误差比就是 1/s（假设 1 成立）；“显著误差比”始终低于 `E[Δ'/Δ]/s`，差的部分来自 Δ 变了的组里显著权重误差为 0；“非显著误差比”跟着 `E[Δ'/Δ]` 涨。这个玩具里 Δ 变化的比例比表 2 高（s = 2 时 16.6% 对 8.2%），因为每组只有 128 个正态样本、组最大值离被放大的元素不远；真实模型的组里常有离群权重撑着最大值。

**代码 2：表 1 的现象、式 4 和式 5 的网格搜索、裁剪**。简化假设：一个线性层，输入通道相互独立，约 1% 通道激活大 8 倍；误差看单层输出（官方实现看整个模块）；对称量化，为了不越界取 `Δ = max|w| / (2^(N−1) − 1)`。断言检查：按激活选 1% 明显好、按权重和随机差不多；α = 0 等于 RTN；最优 α 在 (0, 0.5)；α 太大误差回升；s 整体乘常数不改结果；第 2.3 节的近似式与真实目标的最优 α 相差不超过 3 个格点；裁剪进一步降低误差。

```python
import numpy as np

rng = np.random.default_rng(0)
N, g = 3, 128                                         # INT3-g128，论文表 1 到表 3 的设置
QMAX = 2 ** (N - 1) - 1
d_out, d_in, m = 512, 1024, 2048                      # 层 Y = W X，W: (d_out, d_in)，X: (d_in, m)
W = rng.normal(size=(d_out, d_in)) * 0.02
a = np.exp(rng.normal(0, 0.5, size=d_in))             # 每个输入通道的激活尺度
a[rng.choice(d_in, size=d_in // 100, replace=False)] *= 8   # 约 1% 通道激活大 8 倍
X = rng.normal(size=(d_in, m)) * a[:, None]
Y = W @ X

def quant(Wm, mx=None):
    """逐组对称量化。式 1 的 Δ = max|w| / 2^(N−1) 会把 +max 映到 2^(N−1)，超出有符号 N 位范围；
    这里按官方对称分支取 Δ = max|w| / (2^(N−1) − 1)，整数落在 [−(2^(N−1) − 1), 2^(N−1) − 1]。mx 给定时按裁剪后的最大值。"""
    Wg = Wm.reshape(d_out, -1, g)
    mx = np.abs(Wg).max(-1, keepdims=True) if mx is None else mx
    d = mx / QMAX
    q = np.round(np.clip(Wg, -mx, mx) / d)
    return (q * d).reshape(d_out, d_in)

def L(Wq, Xin=X):
    """式 4 的目标（取均方）：‖Q(W·diag(s))(diag(s)⁻¹·X) − WX‖²"""
    return float(np.mean((Wq @ Xin - Y) ** 2))

s_X = np.abs(X).mean(1)                               # 每个输入通道的平均激活幅度（官方 get_act_scale）
k = d_in // 100
def keep_fp16(idx):
    Wq = quant(W); Wq[:, idx] = W[:, idx]; return L(Wq)
rtn = L(quant(W))
e_act = keep_fp16(np.argsort(-s_X)[:k])
e_w = keep_fp16(np.argsort(-np.linalg.norm(W, axis=0))[:k])
e_rand = keep_fp16(rng.choice(d_in, k, replace=False))

# 1) 表 1 的结论：按激活选 1% 保留 FP16 明显好；按权重 L2 范数选和随机选差不多
assert e_act < 0.8 * rtn and e_act < 0.8 * e_w
assert abs(e_w - e_rand) < 0.1 * rtn

# 2) 式 5：s = s_X^α，α 在 {0, 0.05, …, 0.95} 上网格搜索；按官方实现归一化 s / √(max s · min s)
def s_of(alpha):
    s = s_X ** alpha
    return s / np.sqrt(s.max() * s.min())
grid = np.arange(20) / 20
errs = np.array([L(quant(W * s_of(al)), X / s_of(al)[:, None]) for al in grid])
best = grid[errs.argmin()]
assert np.isclose(errs[0], rtn)                       # α = 0 不缩放，就是 RTN
assert 0 < best < 0.5 and errs.min() < 0.9 * rtn
assert errs[-1] > errs.min()                          # α 太大，非显著通道的误差上来
# 归一化不改结果（推导）：s 整体乘常数 c，Δ 也乘 c，Round 的输入不变。取 c = 4 保证浮点运算精确
s_b = s_of(best)
assert np.isclose(L(quant(W * s_b * 4), X / (s_b * 4)[:, None]), errs.min())

# 3) 第 2.3 节的近似式（推导）：E[(Σ e_j x_j / s_j)²] = Σ_组 Δ'²/12 · Σ_{j∈组} E[x_j²] / s_j²
Ex2 = (X ** 2).mean(1)
def proxy(s):
    d = np.abs((W * s).reshape(d_out, -1, g)).max(-1) / QMAX
    return float(np.sum(d ** 2 / 12 * (Ex2 / s ** 2).reshape(-1, g).sum(1)) / d_out)
prox = np.array([proxy(s_of(al)) for al in grid])
assert abs(grid[prox.argmin()] - best) <= 0.15         # 近似式和真实目标的最优 α 相近
assert np.corrcoef(prox, errs)[0, 1] > 0.5

# 4) 3.2 节的权重裁剪（按官方 auto_clip：每组最大值缩到 (1 − i/20)，i = 0..9，取该组输出 MSE 最小）
s = s_of(best); Ws, Xs = W * s, X / s[:, None]
Wg = Ws.reshape(d_out, -1, g); Xg = Xs.reshape(-1, g, m)
mx0 = np.abs(Wg).max(-1, keepdims=True)
best_mx, best_e = mx0.copy(), np.full(mx0.shape, np.inf)
for i in range(10):
    mx = mx0 * (1 - i / 20)
    q = np.round(np.clip(Wg, -mx, mx) / (mx / QMAX)) * (mx / QMAX)
    e = (np.einsum('ogk,gkm->ogm', q - Wg, Xg) ** 2).mean(-1, keepdims=True)
    upd = e < best_e; best_e[upd], best_mx[upd] = e[upd], mx[upd]
e_clip = L(quant(Ws, best_mx), Xs)
assert e_clip < errs.min()

assert np.allclose((W * s) @ (X / s[:, None]), Y)        # 5) 不量化时缩放不改输出

print(f"RTN {rtn:.4e}")
print(f"1% FP16：按激活 {e_act:.4e}  按权重 {e_w:.4e}  随机 {e_rand:.4e}")
print(f"AWQ 缩放 α*={best:.2f} {errs.min():.4e}  再加裁剪 {e_clip:.4e}")
print("α = 0, 0.1, …, 0.9 时 L(α)/RTN：", np.round(errs[::2] / rtn, 3))
print(f"近似式的最优 α = {grid[prox.argmin()]:.2f}")
```

运行输出：
```text
RTN 9.3815e-02
1% FP16：按激活 5.3868e-02  按权重 9.3352e-02  随机 9.3246e-02
AWQ 缩放 α*=0.25 6.3408e-02  再加裁剪 4.1164e-02
α = 0, 0.1, …, 0.9 时 L(α)/RTN： [1.    0.788 0.687 0.682 0.75  0.899 1.128 1.428 1.778 2.157]
近似式的最优 α = 0.25
```

这个例子里 AWQ 缩放的误差仍高于 1% FP16，加裁剪后才低于它；论文表 3 的 OPT 实验中两者接近。玩具实验只验证机制，误差数字不用来比方法优劣。

**代码 3：缩放并进前一个算子，以及图 4 的 SIMD 打包**。简化假设：LayerNorm 带 γ、β；打包只模拟 128 位寄存器里的字节操作，用 numpy 的逐元素运算代表一条 SIMD 指令。

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) diag(s)⁻¹ 并进前一个算子（官方 scale_ln_fcs、scale_fc_fc），运行时不多一次乘法
d, m, d_ff = 64, 32, 96
h = rng.normal(size=(m, d))
gamma, beta = rng.normal(size=d), rng.normal(size=d)
W1 = rng.normal(size=(d_ff, d))                                 # nn.Linear 的权重形状 (out, in)
s = np.exp(rng.normal(size=d))
def layernorm(h, gamma, beta):
    return (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5) * gamma + beta
assert np.allclose(layernorm(h, gamma, beta) @ W1.T,
                   layernorm(h, gamma / s, beta / s) @ (W1 * s).T)   # LN 的 γ、β 除以 s，下一层按输入通道乘 s
W2, s2 = rng.normal(size=(d, d_ff)), np.exp(rng.normal(size=d_ff))
assert np.allclose((h @ W1.T) @ W2.T, (h @ (W1 / s2[:, None]).T) @ (W2 * s2).T)   # 前一层是线性层：按它的输出通道除

# 2) 4.2 节、图 4：128 位寄存器装 32 个 4 位权重，离线按 w0, w16, w1, w17, …, w15, w31 排
w = rng.integers(0, 16, size=32, dtype=np.uint8)
packed = (w[:16] | (w[16:] << 4)).astype(np.uint8)              # 第 i 个字节：低 4 位 w_i，高 4 位 w_{i+16}
assert np.array_equal(np.stack([packed & 0x0F, packed >> 4], 1).ravel()[:4], [w[0], w[16], w[1], w[17]])
low, high = packed & 0x0F, (packed >> 4) & 0x0F                  # 1 条 AND；1 条移位 + 1 条 AND
assert np.array_equal(np.r_[low, high], w)                       # 3 条指令解出 32 个，顺序就是原顺序
print("融合等价、SIMD 打包解包检查通过")
```

运行输出：
```text
融合等价、SIMD 打包解包检查通过
```

## 8 资料

- Ji Lin 等，[AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)，arXiv 2306.00978，v1 2023-06-01，v6 2026-04-25（MLSys 2024）。核对用 [v6 PDF](https://arxiv.org/pdf/2306.00978v6) 与 [v6 HTML](https://arxiv.org/html/2306.00978v6)（式 1 到式 5 的 LaTeX 取自 HTML），2026-11-30 打开。
- 官方实现 [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq)，main 分支最新提交 2025-07-17，2026-11-30 查阅 `awq/quantize/auto_scale.py`、`auto_clip.py`、`quantizer.py`、`pre_quant.py`、`awq/entry.py`、`awq/utils/calib_data.py`。
- 知识章：[inference/04 第 5 节](../tracks/inference/04-quantization/README.md#5-ptqgptq-与-awq)（GPTQ 推导、AWQ 机制、两者对比）；[inference/04 第 4 节](../tracks/inference/04-quantization/README.md#4-量化什么在哪个阶段加速)（算术强度）；[inference/06](../tracks/inference/06-on-device/README.md)（端侧约束与运行时）。
