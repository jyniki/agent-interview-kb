# 09 SWE-bench：用真实 GitHub issue 评测代码能力

> 论文：SWE-bench: Can Language Models Resolve Real-World GitHub Issues?
> 作者：Carlos E. Jimenez、John Yang（两人为共同一作）、Alexander Wettig、Shunyu Yao、Kexin Pei、Ofir Press、Karthik Narasimhan（Princeton、University of Chicago）
> arXiv：[2310.06770](https://arxiv.org/abs/2310.06770)，v1 2023-10-10（本文核对 v3，ICLR 2024 版）
> 相关章节：[core/09 评测与 Benchmark](../core/09-evaluation/README.md#7-主流-benchmark-测什么)、[evaluation/04 主流 Benchmark](../tracks/evaluation/04-benchmarks/README.md#3-swe-bench-系列同一套判法补不同的缺口)、[harness/07 Coding Agent](../tracks/harness/07-coding-agent/README.md)
> 相关方向：evaluation、harness

本文不写任何模型在 SWE-bench 上的分数。论文里的分数是 2023 年的模型，早已过时；面试考的是任务怎么构造、怎么判对错、有什么局限。

## 1 解决什么问题

论文的判断：现有 Benchmark 已经饱和，反映不出模型能力的前沿。好的 Benchmark 既要足够难，又要容易验证。代码任务的优点是可以跑单元测试来验证，但当时的标准 HumanEval 大多是几行代码就能解决的独立小题。

真实软件工程不是这样：修一个 bug 可能要在大仓库里找位置、理解不同文件里函数的相互作用、在复杂代码中发现一个小错误。SWE-bench 想评测的就是这种能力。

论文自述的贡献（第 1 节）：2,294 道题的 SWE-bench；约 1.9 万条 issue-PR 的训练集 SWE-bench-train；在它上面微调的 SWE-Llama 7B、13B。这篇的“方法”主要是数据构造和判定规则，没有训练目标式子，所以第 2.0 到 2.3 节把构造与判定写成集合式子，后面的推导都从这几个式子出发。

## 2 方法

### 2.0 符号表

| 符号 | 含义（论文原文的定义位置） |
|---|---|
| `C` | base commit 时的代码库快照，由 `repo` 和 `base_commit` 两个字段确定（附录 A.1、A.2） |
| `P` | 题面：PR 关联的所有 issue 的标题和正文，加上 PR 第一个 commit 之前的评论（附录 A.1） |
| `δ` | 标准补丁（gold patch）：PR 改动里不属于测试文件的部分（附录 A.2） |
| `T` | 测试补丁：PR 改动里路径含 test、testing 等关键词的部分；也指这些文件里的全部测试（附录 A.1、A.2） |
| `δ̂` | 模型生成的补丁（附录 A.4） |
| `log_pre`、`log_post`、`log_δ̂` | 只打 `T`、再打上 `δ`、打上 `T` 和 `δ̂` 之后的测试日志（附录 A.3、A.4） |
| `s(t)`；`F2P`、`P2P` | 仓库专用解析器给测试 t 的状态（pass 或 fail，附录 A.3）；FAIL_TO_PASS、PASS_TO_PASS 两个测试列表（附录 A.3、表 9） |

### 2.1 三阶段构造流程（2.1 节、图 2、附录 A.1）

| 阶段 | 做法 | 留下的 |
|---|---|---|
| I 选仓库、爬 PR | 12 个流行的开源 Python 仓库，约 9 万个 PR。选流行仓库是因为维护更好、贡献规范清晰、测试覆盖更好 | 所有 PR，每个带 base commit |
| II 按属性过滤 | 保留已合并、解决了某个 GitHub issue、并且改了测试文件的 PR（改测试说明作者可能加了检查 issue 是否解决的测试） | 候选任务 |
| III 按执行过滤 | 应用 PR 的测试部分，分别记录应用 PR 其他部分前后的测试结果；去掉没有任何一个测试从失败变成通过的实例，去掉安装或运行出错的实例 | 2,294 个任务 |

附录 A.1、A.2 补充的细节：仓库取自 2023 年 8 月下载量前 5,000 的 PyPI 库中的前 100 个，确认许可证后用 GitHub API 抓全部 PR；“解决了 issue”指 PR 的标题、正文或 commit message 里有 `#` 加数字的引用，且前一个词属于 closes、fixes、resolves 这类关键词；题面只收 PR 第一个 commit 之前写的 issue 评论，防止泄漏答案，PR 评论区同一时间之前的文字存成 `hints_text`，论文实验没有用；每个仓库建 GitHub 镜像，保留原 commit 哈希，避免原仓库改写历史后 base commit 消失。

附录表 10 给出每个阶段的数量：93,139 个 PR，转换成候选后剩 11,407 个，执行验证后剩 2,294 个。附录 A.3 说执行验证这一步通常去掉约一半候选；各仓库的最终题数从 flask 的 11 题到 django 的 850 题（图 3、表 10），第 7.3 节的代码用到这组数。

### 2.2 任务定义（2.2 节）

输入是 issue 文本和 base commit 时的完整代码库，输出是一个说明改哪些行的 patch 文件。用 unix 的 `patch` 程序打上补丁，运行任务关联的测试；补丁能打上且所有测试通过才算解决，指标是解决的任务比例。下面的 F2P、P2P 列表在构造时得到，定义见第 2.3 节。附录 A.4 和图 8 的评测流程：

```
1. 清掉改动，checkout 到 base commit
2. 激活该任务版本对应的执行环境
3. 运行安装命令
4. 打上测试补丁 T
5. 打上模型生成的补丁 δ̂
6. 第 5 步失败时，自动修补 δ̂（去掉多余的上下文行、重算 hunk 头）再试一次
7. 运行测试脚本，得到日志
```

这是论文附录 A.4 的顺序（先打测试补丁，再打模型补丁）。现行官方 harness 的顺序不同：先打模型补丁，再 `git checkout base_commit <测试文件>` 重置测试补丁涉及的文件，然后打测试补丁，见 [evaluation/04 第 3.1 节](../tracks/evaluation/04-benchmarks/README.md#31-原版怎么建题怎么判)。第 1 到 4 步在构造时验证过，不会失败；补丁仍然打不上或测试命令失败，直接记 0 分。成功的话，把日志解析成“测试 → 状态”的映射，FAIL_TO_PASS 和 PASS_TO_PASS 里的测试必须全部出现并且通过；缺失或非通过都算失败。写成式子：

```text
resolved_i(δ̂) = 1[δ̂ 打得上] · Π_{t ∈ F2P_i ∪ P2P_i} 1[s_δ̂(t) = pass]      （缺失的 t 记 fail）
得分 = (1/N) Σ_i resolved_i(δ̂_i)
```

FAIL_TO_PASS 检查 issue 是否被解决，PASS_TO_PASS 检查原有功能没被破坏。从这两个式子和第 2.3 节的构造规则能直接推出几件事（推导，第 7.1 节用代码逐条检查）：

1. **空补丁一定得 0 分**。`δ̂` 为空时 `s_δ̂ = s_pre`，F2P 里每个测试在 `s_pre` 下都是 fail，而 `|F2P| ≥ 1`，所以乘积为 0。构造时“至少一个 fail-to-pass”这一条，正是为了让不改代码拿不到分。
2. **标准补丁得 1 分**，前提是测试结果可复现：`s_δ = s_post`，F2P 和 P2P 在 `s_post` 下全是 pass。flaky 测试会破坏这个前提，论文没有讨论测试的不确定性。
3. **F2F、P2F 不进判定**。标准补丁之后仍然失败的测试，模型修好了也不加分，没修好也不扣分。
4. **删测试不能作弊**。缺失按失败算，所以让 F2P 里的测试不运行或从日志里消失，结果是 0。但 `T` 是在 `δ̂` 之前打上的，`δ̂` 理论上可以改测试文件；论文没有说是否检查这一点，[harness/07 第 4.5 节](../tracks/harness/07-coding-agent/README.md#45-测试当判断依据测试不全时放过什么拒绝什么)讨论了 Agent 改测试的风险。

**补丁格式**。2.2 节说用 unix 的 `patch` 打补丁，附录 D.3 的提示词让模型生成“能直接用 git apply 打上的补丁”。两者对上下文行和 hunk 头的容忍度不同，第 6 步的自动修补就是为了吸收这类格式错误。附录表 14 统计了各设置下打上的补丁里有多少是修补后才打上的，论文报告在 19.83% 到 69.41% 之间，所以评测脚本的修补逻辑本身会影响分数。

### 2.3 执行过滤与测试结果结构（附录 A.3）

**执行环境按版本建**。按题建环境最容易装上，但要大量手工；按仓库最新版建又太粗，旧版本的依赖装不上。论文取折中：每个仓库的每个发布版本（`version` 字段）手工建一个 conda 环境，依据是该版本最新一道题的 README 和 CONTRIBUTING。

**验证引擎**对每道候选题：(a) 清掉改动、checkout base commit；(b) 运行安装命令；(c) 打上 `T`；(d) 跑测试脚本得到 `log_pre`；(e) 打上 `δ`；(f) 再跑一次得到 `log_post`。测试命令是仓库的测试框架（如 pytest、tox）后面接 `T` 里的文件路径。任何一步失败，候选题就丢掉。

**检查日志**。把两份日志解析成 `s_pre`、`s_post`，再按下面三条决定去留（式子是按 A.3 的文字写出来的）：

```text
保留  ⇔  所有步骤成功
        ∧  log_pre 里没有 ImportError、AttributeError
        ∧  |F2P| ≥ 1

F2P = { t ∈ T : s_pre(t) = fail ∧ s_post(t) = pass }
P2P = { t ∈ T : s_pre(t) = pass ∧ s_post(t) = pass }
F2F、P2F 同理，存下来但评测时不用（附录 A.5）
```

第二条的理由（附录 A.1）：有的测试调用了 `δ` 才引入的函数或类。名字是作者随手起的，题面里通常不写，这种题人也做不出来，修复前的日志里就表现为 ImportError 或 AttributeError。第三条保证 `δ` 非平凡：至少有一个测试能区分修复前后。

四个列表缓存成每道题的测试结果结构，评测时不用再跑 `δ`。表 9 列出一道题的 14 个字段，`FAIL_TO_PASS`、`PASS_TO_PASS`、`env_install_commit` 都在里面。

![SWE-bench 怎么构造题、怎么判对错：第一部分是三阶段过滤，从 12 个流行 Python 仓库爬到 93,139 个 PR，按已合并、解决了 issue、改了测试文件过滤剩 11,407 个，按执行过滤剩 2,294 个；第二部分是构造时跑两次测试得到的四个列表，修复前失败、修复后通过的是 F2P，用来检查 issue 修好没有，修复前后都通过的是 P2P，用来检查没破坏原功能，F2F 和 P2F 不用，保留一道题还要求修复前的日志里没有 ImportError、AttributeError 且 F2P 至少一个；第三部分是评测的 7 步，checkout、激活环境、安装、打测试补丁、打模型补丁、打不上就修补、跑测试，补丁打得上且 F2P 和 P2P 全过才算解决，缺失的测试算失败，所以空补丁一定 0 分；第四部分是 BM25 在 13k、27k、50k 上下文上限下相对 oracle 文件的三种召回，上限越大召回越高但效果反而下降；底部是中位数的题有多大](assets/swe-bench-flow.svg)

### 2.4 数据集的特点（2.3 节、表 1、附录 A.5）

2.3 节列的六个特点：真实任务（用户提交的 issue 和解决方案）；可持续更新（流程能用到任何 Python 仓库，几乎不需要人工，可以只用模型训练截止后的 issue）；输入长（issue 平均 195 词，代码库通常有数千个文件）；评测稳健（每题至少一个 FAIL_TO_PASS 测试，40% 的题至少两个，另有中位数 51 个测试检查原有功能）；跨上下文编辑（参考补丁平均改 1.7 个文件、3.0 个函数、32.8 行）；解法开放（允许和参考 PR 不同的解法）。表 1 的均值（最大值）是微平均，不按仓库分组：issue 195.1 词（4,477）；代码库非测试文件 3,010 个（5,890）、非测试行 438K（886K）；标准补丁改 32.8 行（5,888）、1.7 个文件（31）、3 个函数（36）；fail-to-pass 测试 9.1 个（1,633），测试总数 120.8 个（9,459）。

均值被长尾拉高。附录 A.5 按图 9 的累积分布给出中位数：issue 140 词，代码库接近 1,900 个文件、400K 行，标准补丁通常只改一个文件里的一个函数、约 15 行，只有 1 个 fail-to-pass 测试和 51 个 pass-to-pass 测试。所以“典型题”比均值看上去小得多，而中位数只有 1 个 fail-to-pass 测试，意味着多数题的“修好没有”只靠一个测试判断。附录 A.5 的表 13 统计了 issue 的标签，大多数和 bug 修复有关，也有功能请求等其他类型。附录 A.6 另有一个开发集：225 题，来自 6 个不和测试集重叠的仓库，只收 2019-01-01 之后的题，每题平均 19.9 个（中位数 2 个）fail-to-pass 测试，用于调超参数。

### 2.5 SWE-bench Lite（2.4 节、附录 A.7）

完整评测耗时、费钱，于是抽了 300 个更独立、侧重功能性 bug 修复的任务。论文 v3 称覆盖原有 12 个仓库中的 11 个，但 HF 上发布的 test split 含全部 12 个仓库（合计 300 题），引用时以发布的数据集为准。核对的 v3 里，2.4 节说完整过滤条件在附录 A.7，但 A.7 的正文只有一句话、在句中断掉，过滤条件以 SWE-bench 官网为准，整理在 [evaluation/04 第 3.2 节](../tracks/evaluation/04-benchmarks/README.md#32-变体判法基本不变改题从哪来怎么过滤)。

### 2.6 训练集和 SWE-Llama（第 3 节、附录 B.1）

- **SWE-bench-train**：从另外 37 个 Python 仓库收集约 1.9 万对 issue-PR，不要求 PR 改测试。训练仓库和评测仓库不重叠，避免数据污染。
- **SWE-Llama 7B、13B**：基于 CodeLlama-Python，输入为指令、issue 和相关代码文件，目标是生成参考补丁。去掉超过 30,000 token 的样本后约 1 万条。

附录 B.1 的超参数：LoRA r = 16、α = 16、dropout 0.05，作用于每个注意力子层的 q、k、v、o 投影；学习率 6e-4，每步 32 条序列，最多 4 个 epoch；每 50 步存一次 checkpoint，按留出的 100 条样本的验证 loss 选；用 DeepSpeed Ulysses 和 FlashAttention 支持长上下文。论文报告 7B 在 4 张 A100 上训 20 小时，13B 在 8 张 A100 上训 47 小时。训练时的上下文是 oracle 文件（第 5 节），这一点决定了第 3 节说的分布偏移。

### 2.7 怎么给模型上下文（第 4 节、附录 D）

代码库太大放不进上下文，论文用两种检索方式：

| 方式 | 做法 | 说明 |
|---|---|---|
| 稀疏检索 | BM25 按 issue 检索文件，在 13k、27k、50k 三种上下文上限内尽量多放；每个模型在放得下的上限里取最好的结果报告 | 稠密检索不适合：查询和文档都很长，又是用自然语言检索代码 |
| oracle 检索 | 直接给参考补丁改过的文件（附录 D.1：从标准补丁里取路径，排除测试文件） | 只用于分析，不现实：工程师事先不知道要改哪些文件；也不一定完整 |

附录 D.1：建索引时把文件路径拼在文件内容前面，让 issue 里直接提到的文件名能被检到。论文没有给 BM25 的 k1、b，也没有说用什么分词器、按什么顺序“尽量多放”（排到放不下就停，还是跳过大文件继续放）。表 4 提醒 token 数不是统一口径：Llama 分词后的序列平均比 GPT-4 分词长 42%。

**召回的三个口径**。表 3 给出 BM25 相对 oracle 文件的召回，列名是 Avg、All、Any，正文没有逐列定义。按 4.1 节的两句话可以把它们对上（推导）：设第 i 题的 oracle 文件集合为 `O_i`，上限 L 下检索到的集合为 `R_i(L)`，

```text
r_i(L) = |O_i ∩ R_i(L)| / |O_i|
Avg = mean_i r_i(L)          All = mean_i 1[r_i(L) = 1]          Any = mean_i 1[r_i(L) > 0]
```

论文报告的值（表 3，Avg / All / Any）：13k 为 29.58 / 26.09 / 34.77，27k 为 44.41 / 39.83 / 51.27，50k 为 51.06 / 45.90 / 58.38。4.1 节说 27k 下“约 40% 的题 BM25 检到了 oracle 文件的超集”，对应 All = 39.83；“近一半的题一个 oracle 文件都没检到”，对应 100 − Any = 48.73。两句话和这个解读一致。

由定义还能推出（推导）：逐题有 `1[r = 1] ≤ r ≤ 1[r > 0]`，所以 All ≤ Avg ≤ Any，表 3 每行都满足；如果检索按同一个排序从前往后填，`L₁ < L₂` 时 `R(L₁) ⊆ R(L₂)`，三个口径都随上限单调不降，表 3 也满足。但上下文里 oracle 文件所占的比例会下降，多放进来的主要是不用改的代码。第 3 节“召回升高、效果反而下降”的现象，用这个比例解释最直接。第 7.2 节在一个虚构仓库上检查这几点。表 4 是另一个角度：oracle 上下文能完整放进各上限的题的比例，16,385 token 时 58.1%，32,768 时 84.1%，100,000 时 96.4%。上下文短的模型在 oracle 设置下也天然吃亏。**输入格式与推理**（4.2 节、附录 D.2、D.3）：输入依次是任务说明、issue 文本、检索到的文件（含 README 等文档）、一个示例补丁和生成指令。每题只生成一个补丁，全部用贪心解码，按 Pass@1 的惯例。附录 D.3 说提示词多几行少几行对结果影响不大，第 5 节列出的几个实验除外。

## 3 关键实验结论

论文的实验只是“最简单直接的方法”的基线：检索加单次生成补丁，不是 Agent。以下只写结论方向。

- **当时的模型只能解决最简单的 issue**。这是论文提出这个 Benchmark 的主要论据。
- **检索器很关键**：oracle 检索下效果明显好于 BM25（附录表 18）。
- **不同仓库难度不同**（图 4、附录表 19），但不同模型在仓库间的趋势相似；同时，不同模型解决的题目重合度并不高。部分仓库的 issue 带图片：matplotlib 32%、seaborn 10% 的题 issue 里嵌了图片，全体只有 2%，可能需要多模态或工具。
- **上下文越长越难**（图 5）。即使加大 BM25 的上下文上限能提高召回，效果反而下降（表 2），因为模型在大量无关代码中定位不到要改的地方。只保留被修改行附近 ±15 行的“oracle-collapsed”设置效果更好（表 6）。
- **难度和 issue 日期基本无关**（表 7、附录 C.4 表 21）。表 7 按 2023 年前后切分，多数模型差别不大；表 21 按年份切成 6 段，也看不到一致的趋势。作者认为模型不太可能靠“背出更新版本的仓库”作弊。注意这只是当时的观察，后来的研究给出了相反的证据，见第 4 节。
- **微调模型对上下文分布变化敏感**。SWE-Llama 用 oracle 上下文训练，换成 BM25 上下文就表现很差，因为它学会了“上下文里的每个文件都要改”。
- **生成 patch 比生成整个文件容易**。让模型重写整个文件效果更差；只看输入较短的一半题，结论也不变。
- **模型的补丁更短、更简单**（表 8）。能打上的模型补丁总行数不到参考补丁的一半，很少改多个文件。附录 C.6 表 24 把打不上的补丁也算进去，长度就接近参考补丁了。这说明“能打上的补丁更短”有选择效应：长补丁更容易打不上，被筛掉后剩下的自然偏短，不能据此说模型只会写短补丁；但也不能从长度推出打不上的原因就是格式出错。
- **没解决的题大多一个 F2P 都没过**（附录 C.5、表 22、表 23）。把能打上但没解决的补丁按 F2P、P2P 的通过情况分成 Resolved、Breaking Resolved、Partially Resolved、Work in Progress、No-Op、Regression 六类。多数落在 No-Op 和 Regression（一个 F2P 都没过），其中 60% 到 70% 是 No-Op。作者据此认为让模型能跑现有测试、再决定继续改还是提交，会有帮助。
- **GPT-4 只评了 25% 的随机子集**（574 题，附录 C.3、表 20）。作者在同一子集上重算其他模型，结果与全集一致，说明子集不偏易也不偏难。
- **定性分析**（5.1 节、附录 F）。5.1 节的例子是 sphinx-doc__sphinx-8713：oracle 输入共 1,558 行、20,882 token；模型改对了函数，却让它总是按 `napoleon_use_param = True` 的分支走，没有先检查配置，被一个专门在该配置为 False 时比较输出的测试抓住。总体上，模型倾向写原始的 Python 代码，不利用第三方库和代码库其他部分；“贪心”地只解决眼前问题，不顾代码风格和约束（如相对导入还是绝对导入）。参考补丁常做结构性改进，顺带预防未来的问题。

## 4 局限与后续工作

论文第 7 节自己承认的：

- 只有 Python，希望把收集流程扩展到更多语言和领域。
- 实验只是最简单的基线，鼓励后续研究 Agent 方法、工具增强的模型等。
- 只用执行测试评判不足以保证质量：模型生成的代码常常不如人写的全面、高效、可读。

后续工作和争议（详见 [evaluation/04 第 3 节和第 7 节](../tracks/evaluation/04-benchmarks/README.md#7-污染与饱和)）：

| 问题 | 后续工作 |
|---|---|
| 全量评测太贵 | SWE-bench Lite（本文 2.4 节） |
| 很多题本身有问题：题面不清，测试会拒绝正确解 | SWE-bench Verified：人工标注后保留 500 题，改用 Docker 环境 |
| 只有 Python | SWE-bench Multilingual |
| 题面几乎全是文字 | SWE-bench Multimodal |
| 题目老、靠人工构造环境 | SWE-bench-Live：自动从新 issue 建题和镜像 |
| 任务短、公开题有污染 | SWE-Bench Pro：长程多文件任务，带保留集和私有商业集 |
| 记忆而非推理 | The SWE-Bench Illusion：只给 issue 文本，模型就能说出 bug 所在文件 |
| 测试有缺陷、模型复述标准补丁 | OpenAI 2026-02 停止报告 Verified 分数，见 [core/09 第 7 节](../core/09-evaluation/README.md#7-主流-benchmark-测什么) |

Agent 方法今天已经是 SWE-bench 上的主流做法，相关的 Harness 设计见 [harness/07 Coding Agent](../tracks/harness/07-coding-agent/README.md)；把 SWE-bench 式环境用于 RL 训练见 [training/04 第 7 节](../tracks/training/04-agentic-rl/README.md#7-coding-agent-的-rl) 和 [training/06 训练环境](../tracks/training/06-environments/README.md)。

## 5 面试常见追问

1. SWE-bench 怎么判一个任务被解决？→ 打上模型补丁后运行测试，FAIL_TO_PASS（检查 issue 被修复）和 PASS_TO_PASS（检查没破坏原有功能）两类测试全部出现并通过才算。补丁打不上或测试命令失败记 0 分；FAIL_TO_FAIL、PASS_TO_FAIL 不参与判定。
2. 为什么构造时要求 PR 改过测试，并且至少有一个测试从失败变通过？→ 改过测试说明有检查 issue 是否解决的测试；fail-to-pass 测试保证这个检查确实能区分修复前后，空补丁因此必得 0 分。没有它就无法自动判定对错。
3. 为什么要去掉修复前日志里有 ImportError、AttributeError 的题？→ 这类测试通常调用了标准补丁才引入的新函数或类，名字题面里不写，人也猜不到。去掉它们是在排除“测试太窄”的一种特例，但只能挡住名字层面的，挡不住行为细节上的过窄。
4. 这种判法还有什么问题？→ 测试可能太窄，拒绝功能正确的其他实现；也可能不全，错误补丁也能通过。中位数只有 1 个 fail-to-pass 测试；flaky 测试会让标准补丁自己都不稳定。论文第 7 节也说只靠执行测试不足以保证质量。Verified 的人工审核和 OpenAI 后来的审计都发现了大量测试问题。
5. oracle 检索和 BM25 检索的差别说明了什么？→ 定位要改的文件是主要难点之一。加大 BM25 上限时检索集合是嵌套的，召回只升不降，但上下文里 oracle 文件的占比下降，效果反而变差，说明模型在长上下文里定位能力差。这也是后来 Agent 用搜索、读文件、跑测试逐步定位的原因。
6. 表 3 的 Avg、All、Any 分别是什么？→ 逐题 oracle 文件的召回比例的平均、全部检到的题的比例、至少检到一个的题的比例，必有 All ≤ Avg ≤ Any。4.1 节“约 40% 是超集”是 27k 的 All，“近一半一个都没检到”是 100 − Any。
7. 为什么 SWE-Llama 在 BM25 上下文下表现很差？→ 训练时用 oracle 上下文，学到“上下文里的文件都要改”；BM25 上下文里多数文件不用改，训练和测试分布不一致。工程上的启示是训练时的检索分布要和部署时一致。
8. 报 SWE-bench 分数时置信区间怎么算？→ 全集 2,294 题、各仓库题数固定，总分的标准误按分层算，比当独立同分布略小。单个仓库题数差距很大（flask 11 题、django 850 题），按仓库比较要用 Wilson 区间，小仓库的差异基本不显著。django 一个仓库占 37% 的权重，总分主要反映前三大仓库。见第 7.3 节和 [evaluation/01 第 6 节](../tracks/evaluation/01-eval-design/README.md#6-统计显著性与样本量)。
9. 怎么判断 SWE-bench 上的分数有没有污染？→ 题目和补丁都在 GitHub 上公开。论文当时按 2023 年前后、按年份切分都没看到差别；后来的诊断任务（只给题面看模型能否说出文件路径、复述补丁）发现了记忆迹象。对策是按时间切分（Live）、保留集（Pro）、私有评测集。
10. 只用 SWE-bench 分数评估自己的 Coding Agent 够吗？→ 不够。它只覆盖公开 Python 仓库的已知 issue，测试有缺陷，混有记忆成分；还要看私有代码库、其他语言、长程任务，以及成本、步数、补丁质量。见 [core/09 第 7 节](../core/09-evaluation/README.md#7-主流-benchmark-测什么) 的建议。

## 6 读原文时重点看哪里

- **图 1、图 2、2.2 节**：任务的输入输出、三阶段构造流程、任务定义和判定规则。
- **2.3 节、表 1、附录 A.5 与图 9**：数据集特点，均值、最大值和中位数。
- **2.4 节、附录 A.7**：Lite 子集；v3 的 A.7 正文不完整。
- **第 4.1 节、表 2、表 3、表 4、附录 D**：BM25 与 oracle 检索、召回的三个口径、检索与提示词细节。
- **第 5 节、图 4 到图 6、表 6 到表 8、附录 F**：仓库差异、上下文长度、oracle-collapsed、时间切分、补丁规模、sphinx-8713 等案例。
- **第 7 节**：局限；**附录 A.1 到 A.4、图 8、表 9、表 10**：构造细节、测试结果结构、各阶段数量和完整的评测流程。
- **附录 B.1**：SWE-Llama 的 LoRA 超参数；**附录 C.5、表 22、表 23；C.6、表 24**：没解决的补丁按 F2P、P2P 分六类；把打不上的补丁也算进去的规模对比。

## 7 最小复现

三段代码只用标准库和 numpy，固定随机种子，可独立运行，都不涉及任何模型和真实分数。

### 7.1 F2P、P2P 的构造与判定

验证第 2.2、2.3 节的式子和推论 1、2、4：构造时的三条去留规则，评测时“缺失按失败”，空补丁必得 0 分；再穷举 F2P、P2P 的通过组合，检查表 22 的六类里 Resolved 与 A.4 的判定逐一等价。简化假设：日志已解析成“测试 → 状态”，测试结果确定、不 flaky。

```python
import itertools

PASS, FAIL = "PASSED", "FAILED"

def build_instance(log_pre, log_post):
    """附录 A.3：返回 (是否保留, 测试结果结构)。log_pre 只打了 T，log_post 又打了 δ。"""
    if any(s in ("ImportError", "AttributeError") for s in log_pre.values()):
        return False, None                       # 测试引用了 δ 才引入的名字
    res = {f"{a}_TO_{b}": [] for a in ("FAIL", "PASS") for b in ("FAIL", "PASS")}
    for t in sorted(set(log_pre) | set(log_post)):
        a, b = ("PASS" if log.get(t) == PASS else "FAIL" for log in (log_pre, log_post))
        res[f"{a}_TO_{b}"].append(t)
    return len(res["FAIL_TO_PASS"]) >= 1, res

def resolved(res, log):
    """附录 A.4：F2P ∪ P2P 里的测试都要出现且通过，缺失按失败算。"""
    return all(log.get(t) == PASS for t in res["FAIL_TO_PASS"] + res["PASS_TO_PASS"])

def outcome(kf, nf, kp, np_):
    """附录 C.5 表 22：F2P 通过 全部/部分/零个 × P2P 是否全部通过。"""
    f = "all" if kf == nf else ("none" if kf == 0 else "partial")
    if kp == np_:
        return {"all": "Resolved", "partial": "Partially Resolved", "none": "No-Op"}[f]
    return {"all": "Breaking Resolved", "partial": "Work in Progress", "none": "Regression"}[f]

# 虚构的一道题：a、b 检查 issue；c、d 是原有功能；e 修复前后都失败
log_pre = {"a": FAIL, "b": FAIL, "c": PASS, "d": PASS, "e": FAIL}
log_post = {"a": PASS, "b": PASS, "c": PASS, "d": PASS, "e": FAIL}
keep, res = build_instance(log_pre, log_post)
assert keep and res["FAIL_TO_PASS"] == ["a", "b"] and res["PASS_TO_PASS"] == ["c", "d"]
assert res["FAIL_TO_FAIL"] == ["e"]                          # F2F 不进判定
assert resolved(res, log_post)                               # 推论 2：标准补丁得 1 分（e 仍失败也不影响）
assert not resolved(res, log_pre)                            # 推论 1：空补丁的日志就是 log_pre，得 0 分
assert not resolved(res, {**log_post, "d": FAIL})            # 修好 issue 但改坏原有功能
assert not resolved(res, {t: s for t, s in log_post.items() if t != "b"})   # 推论 4：测试缺失按失败算
assert not build_instance(log_post, log_post)[0]             # 没有 fail-to-pass，丢弃
assert not build_instance({**log_pre, "a": "AttributeError"}, log_post)[0]

# 表 22 的六类覆盖所有组合，且其中的 Resolved 与 A.4 的判定逐一等价
for nf, npp in [(1, 0), (1, 3), (3, 0), (3, 3)]:
    f2p, p2p = [f"f{i}" for i in range(nf)], [f"p{i}" for i in range(npp)]
    r = {"FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p}
    for bits in itertools.product([PASS, FAIL], repeat=nf + npp):
        log = dict(zip(f2p + p2p, bits))
        k = [sum(log[t] == PASS for t in g) for g in (f2p, p2p)]
        assert (outcome(k[0], nf, k[1], npp) == "Resolved") == resolved(r, log)
print("改坏 d：", outcome(2, 2, 1, 2), "；只修好 a：", outcome(1, 2, 2, 2), "；空补丁：", outcome(0, 2, 2, 2))
```

输出：
```text
改坏 d： Breaking Resolved ；只修好 a： Partially Resolved ；空补丁： No-Op
```

### 7.2 BM25 召回随上下文上限的变化

验证第 2.7 节的推导：All ≤ Avg ≤ Any（模拟和表 3 都满足）；同一排序按前缀填充时检索集合嵌套，逐题召回单调不降；同时上下文里 oracle 文件的 token 占比下降。简化假设：虚构仓库 400 个文件，词是整数 id，文件长度对数正态并截到 12k；issue 由 oracle 文件的主题词、Zipf 噪声词和 30% 概率的文件路径组成；BM25 的 k1 = 0.9、b = 0.4 是 Pyserini 的默认值，论文没有写用了哪组参数。召回的绝对值只取决于这些虚构设定，不要和表 3 比大小。换种子 1、2、3、7、11 结论都成立。

```python
import numpy as np

rng = np.random.default_rng(0)
V, N_FILES, N_TASKS = 3000, 400, 300                 # 词表、仓库文件数、题数（都是虚构的小规模）
k1, b = 0.9, 0.4                                      # BM25 参数：论文没写，这里取 Pyserini 的默认值（假设）

# 虚构仓库：每个文件有 30 个“主题”词，内容的 30% 来自主题词、其余是 Zipf 分布的公共词；长度对数正态
topics = [rng.choice(V, 30, replace=False) for _ in range(N_FILES)]
lengths = np.minimum(rng.lognormal(7.0, 0.8, N_FILES).astype(int) + 50, 12_000)   # 每个文件的 token 数，均值约 1500；截到 12k，保证 13k 上限至少放得下一个文件
tf = np.zeros((N_FILES, V + N_FILES))
for f in range(N_FILES):
    own = rng.choice(topics[f], int(lengths[f] * 0.3))
    common = rng.zipf(1.3, lengths[f] - len(own)) % V
    np.add.at(tf[f], np.concatenate([own, common]), 1)
    tf[f, V + f] += 1                                 # 文件路径 token：附录 D.1 把文件路径拼在内容前面
dl = tf.sum(1)
n_t = (tf > 0).sum(0)
idf = np.log(1 + (N_FILES - n_t + 0.5) / (n_t + 0.5))
W = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / dl.mean())[:, None])   # 每个 (文件, 词) 的 BM25 项

def retrieve(query, limit):
    """按 BM25 分数从高到低放文件，放到下一个放不下为止（“尽量多放”的一种实现，假设）。"""
    order = np.argsort(-W[:, np.unique(query)].sum(1), kind="stable")
    fits = np.cumsum(lengths[order]) <= limit
    return set(order[: np.argmin(fits) if not fits.all() else len(order)].tolist())

# 每道题 1 到 3 个 oracle 文件；issue 里每个 oracle 文件混进 3 个主题词，30% 的题提到一个文件路径，其余是噪声
limits = {"13k": 13_000, "27k": 27_000, "50k": 50_000}
rec = {k: [] for k in limits}; share = {k: [] for k in limits}; sets = {k: [] for k in limits}
for _ in range(N_TASKS):
    oracle = set(rng.choice(N_FILES, rng.integers(1, 4), replace=False).tolist())
    q = np.concatenate([rng.choice(topics[f], 3) for f in oracle] + [rng.zipf(1.3, 150) % V])
    if rng.random() < 0.3:
        q = np.append(q, V + min(oracle))
    for k, L in limits.items():
        got = retrieve(q, L)
        rec[k].append(len(oracle & got) / len(oracle))
        share[k].append(lengths[list(oracle & got)].sum() / lengths[list(got)].sum())
        sets[k].append(got)

r = {k: np.array(v) for k, v in rec.items()}
m = {k: (100 * r[k].mean(), 100 * (r[k] == 1).mean(), 100 * (r[k] > 0).mean(), 100 * np.mean(share[k])) for k in limits}
for k, (avg, all_, any_, sh) in m.items():
    print(f"{k}: Avg {avg:5.1f}  All {all_:5.1f}  Any {any_:5.1f}  上下文里 oracle 文件的 token 占比 {sh:4.1f}%")

# 1) 表 3 的三个口径：逐题有 1[全中] ≤ 命中比例 ≤ 1[至少中一个]，所以平均后 All ≤ Avg ≤ Any
for avg, all_, any_, _ in m.values():
    assert all_ <= avg <= any_
paper = {"13k": (29.58, 26.09, 34.77), "27k": (44.41, 39.83, 51.27), "50k": (51.06, 45.90, 58.38)}   # 表 3（论文报告）
assert all(all_ <= avg <= any_ for avg, all_, any_ in paper.values())
# 2) 同一个排序按前缀填充：上限越大，检索集合是前一个的超集，所以每道题的召回都单调不降
assert all(a <= b_ <= c for a, b_, c in zip(sets["13k"], sets["27k"], sets["50k"]))
assert np.all(r["13k"] <= r["27k"]) and np.all(r["27k"] <= r["50k"])
assert all(m["13k"][i] <= m["27k"][i] <= m["50k"][i] for i in range(3))
# 3) 召回升高的同时，上下文里 oracle 文件的占比下降：多放进来的主要是无关代码（第 5 节对表 2 的解释）
assert m["13k"][3] > m["27k"][3] > m["50k"][3]
# 4) 4.1 节的两句话是表 3 的另一种读法：27k 下约 40% 是超集（All 列），近一半一个都没中（100 − Any）
assert round(paper["27k"][1]) == 40 and 45 < 100 - paper["27k"][2] < 50
```

输出：
```text
13k: Avg  18.9  All   8.7  Any  33.0  上下文里 oracle 文件的 token 占比 11.8%
27k: Avg  28.6  All  14.3  Any  46.7  上下文里 oracle 文件的 token 占比  5.8%
50k: Avg  35.2  All  17.3  Any  55.7  上下文里 oracle 文件的 token 占比  3.4%
```

### 7.3 按仓库分层的解决率与置信区间

用附录表 10 的各仓库题数，验证：各仓库题数固定时总分的标准误是分层标准误 `√(Σ w_r² p_r(1 − p_r)/n_r)`，比当独立同分布算的 `√(P(1 − P)/N)` 小，差的正好是全方差公式里的仓库间项（推导）；小仓库的 Wilson 区间很宽，正态近似的覆盖率偏低；总分权重集中在大仓库。各仓库的解决率是虚构的。模拟 R = 20,000 次，标准差估计的相对误差约 `1/√(2R) ≈ 0.005`，容差取 0.03；覆盖率按二项分布精确求和，不靠模拟。换种子 1、5、9 结论不变。

```python
import numpy as np
from math import comb, sqrt

# 附录表 10 的各仓库最终题数（论文报告），合计 2,294
n = {"astropy": 95, "django": 850, "flask": 11, "matplotlib": 184, "pylint": 57, "pytest": 119,
     "requests": 44, "scikit-learn": 229, "seaborn": 22, "sphinx": 187, "sympy": 386, "xarray": 110}
cnt = np.array(list(n.values())); N = cnt.sum(); w = cnt / N
assert N == 2294
p = np.array([.30, .55, .45, .25, .20, .35, .50, .40, .30, .25, .20, .30])   # 虚构的各仓库解决率，不对应任何模型
P = w @ p

# 1) 各仓库题数固定，总分方差只剩层内部分；全方差公式里的仓库间项不计入
se_strat = sqrt(np.sum(w**2 * p * (1 - p) / cnt))
se_naive = sqrt(P * (1 - P) / N)
assert np.isclose(P * (1 - P), w @ (p * (1 - p)) + w @ (p - P) ** 2)
rng = np.random.default_rng(0)
R = 20_000
sims = rng.binomial(cnt, p, size=(R, len(cnt))).sum(1) / N
assert se_strat < se_naive and abs(sims.std() / se_strat - 1) < 0.03   # 标准差估计的相对误差约 1/√(2R) ≈ 0.005
print(f"总体 {P:.4f}；分层标准误 {se_strat:.4f}，当独立同分布算 {se_naive:.4f}，模拟 {sims.std():.4f}")

# 2) 单个仓库：Wilson 区间（推导见 evaluation/01 第 6.2 节），覆盖率按二项分布精确求和
def wilson(k, m, z=1.959964):
    ph, c = k / m, z * z / m
    mid, half = (ph + c / 2) / (1 + c), z * sqrt(ph * (1 - ph) / m + c / (4 * m)) / (1 + c)
    return mid - half, mid + half

def wald(k, m, z=1.959964):
    ph = k / m; h = z * sqrt(ph * (1 - ph) / m); return ph - h, ph + h

def coverage(ci, m, q):
    return sum(comb(m, k) * q**k * (1 - q) ** (m - k) for k in range(m + 1) if ci(k, m)[0] <= q <= ci(k, m)[1])

for repo in ("flask", "seaborn", "django"):
    m, q = n[repo], p[list(n).index(repo)]; lo, hi = wilson(round(q * m), m)
    print(f"{repo:8s} {round(q * m)}/{m}  Wilson [{lo:.2f}, {hi:.2f}]  覆盖率 Wilson {coverage(wilson, m, q):.3f} / 正态近似 {coverage(wald, m, q):.3f}")
assert wilson(5, 11)[1] - wilson(5, 11)[0] > 0.5            # flask 11 题：区间宽过 0.5
assert wilson(468, 850)[1] - wilson(468, 850)[0] < 0.07
assert coverage(wald, 11, 0.05) < 0.6 and coverage(wilson, 11, 0.05) > 0.89   # 小样本、低解决率时正态近似失效

# 3) flask 与 seaborn 差 15 个点，差的标准误约 0.18，连 1 倍标准误都不到
assert 0.15 / sqrt(.45 * .55 / 11 + .30 * .70 / 22) < 1
# 4) 总分被大仓库主导：django 占 37.1%，前三大仓库占 63.9%
top3 = np.sort(w)[-3:].sum()
assert np.isclose(w[1], 850 / 2294) and np.isclose(top3, (850 + 386 + 229) / 2294)
print(f"django 权重 {w[1]:.1%}，前三大仓库 {top3:.1%}；11 题、q=0.05 时覆盖率 Wilson {coverage(wilson, 11, .05):.3f} / 正态近似 {coverage(wald, 11, .05):.3f}")
```

输出：
```text
总体 0.3824；分层标准误 0.0097，当独立同分布算 0.0101，模拟 0.0097
flask    5/11  Wilson [0.21, 0.72]  覆盖率 Wilson 0.971 / 正态近似 0.874
seaborn  7/22  Wilson [0.16, 0.53]  覆盖率 Wilson 0.941 / 正态近似 0.918
django   468/850  Wilson [0.52, 0.58]  覆盖率 Wilson 0.947 / 正态近似 0.951
django 权重 37.1%，前三大仓库 63.9%；11 题、q=0.05 时覆盖率 Wilson 0.898 / 正态近似 0.430
```

分层标准误只比独立同分布小约 4%，因为虚构的仓库间差异不大；仓库间差异越大，两者差得越多。这里的“置信区间”只反映题目抽样的不确定性，同一批题上重复运行的波动和评分器误判另算，见 [evaluation/04 第 2.4 节](../tracks/evaluation/04-benchmarks/README.md#24-评分器有误判时真实差距被压缩多少)。

## 8 资料

- Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, Karthik Narasimhan. [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) arXiv 2310.06770，v1 2023-10-10，v3 2024-11-11（ICLR 2024）。核对用 [v3 PDF](https://arxiv.org/pdf/2310.06770v3) 与 [v3 HTML](https://arxiv.org/html/2310.06770v3)，2026-11-30 打开：第 2 到 5、7 节，表 1 到 4、9、10、14、18、20 到 22，附录 A.1 到 A.7、B.1、C.3 到 C.7、D.1 到 D.3。
- 知识章：[evaluation/04 第 3 节](../tracks/evaluation/04-benchmarks/README.md#3-swe-bench-系列同一套判法补不同的缺口)（变体与 Lite 过滤条件、已知局限）、[evaluation/04 第 2.3 节](../tracks/evaluation/04-benchmarks/README.md#23-测试太窄太宽太松三种漏洞的机制)（测试的三种漏洞）、[evaluation/01 第 6 节](../tracks/evaluation/01-eval-design/README.md#6-统计显著性与样本量)（Wilson 区间、分层）、[harness/07](../tracks/harness/07-coding-agent/README.md)（Agent 方法）。
