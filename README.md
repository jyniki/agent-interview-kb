# Agent 系统原理与面试实践

从一次图书馆预约开始，沿着请求查清模型怎样选择工具、运行时怎样记录进度、系统怎样确认任务完成。再用同一批失败样本比较两个版本，判断应该改检索、改程序，还是训练模型。

**[系统总览](kb/overview.md) · [入门与进阶](kb/00-roadmap.md) · [岗位路径](kb/tracks/README.md) · [四关自测](kb/first-practice.md) · [学习教练](skills/interview-coach/README.md)**

![Agent 技术全景。十二个领域按执行、数据、服务、模型和验证职责组织。](assets/atlas.svg)

## 从一次预约开始

图书馆助手发出了预约请求，服务重启后只找到一条发送日志。读者只想预约一次，查询接口暂时不可用。能直接重发吗？

<details><summary>先口述恢复方案，再展开判断条件</summary>

第一次请求可能已经成功。先把结果标为待确认，避免用户再次提交。如果首次请求带有业务键、服务端保证同键同内容去重、记录仍有效，才可以依赖这个键重试。事后新建的键无法单独证明两次请求属于同一笔预约。

[运行六种恢复情形的对照实验](kb/overview.md#实验相同的日志两种预约结果) · [查看这道题的评分依据](kb/first-practice.md#第一关预约到底成功了吗)

</details>

同一个案例还有三个问题。换了模型和检索器，改进归谁？总分提高，哪些题反而退步？两项延迟分别达标，用户体验一定达标吗？[继续练习](kb/first-practice.md)。

## 按任务选内容

| 想做的事 | 从这里开始 |
|---|---|
| 查一项机制 | [按技术领域查阅](kb/overview.md#技术领域) · [论文实验与原始证据](kb/papers/README.md) |
| 估算模型需要的显存 | [KV Cache 容量推导](kb/domains/inference/kv-cache-memory/README.md) · [基础模型配置与显存估算](https://github.com/jyniki/awesome-base-llm) |
| 设计系统并检验取舍 | [九道系统设计题](kb/design/README.md) · [编程题与参考实现](kb/coding/README.md) |
| 练习表达和连续追问 | [模拟面试与复盘](kb/method/04-mock-and-debrief.md) · [用自己的项目练习](kb/method/project-chains.md) |

全库有 50 个知识章节和 9 道系统设计整题。题库共 632 道题，包括 530 道知识题、68 道设计追问和 34 道编程题。[查看各方向的分布](kb/00-roadmap.md#内容状态)。

## 使用学习教练

直接阅读网页就能试答。需要保存进度时，可以让教练按可用时间排课，记录哪道题漏了什么条件，到期后再抽出来练习。

| 想试什么 | 可以这样问 | 查看示例 |
|---|---|---|
| 制定计划 | 每天有一小时，主攻运行时，今天读到哪里？ | [首章怎样分到五天](skills/interview-coach/README.md#安排每天的学习) |
| 复习错题 | 昨天那道超时题，再考我一次。 | [得分如何改变复习日期](skills/interview-coach/README.md#复习昨天的错题) |
| 模拟面试 | 组四道工程题，一次一问，最后再评分。 | [查看四题复盘](skills/interview-coach/README.md#完成一场模拟面试) |
| 项目追问 | 我的检索系统命中了 32 道题，接着追问我。 | [从指标追问到方案取舍](skills/interview-coach/README.md#项目深挖) |

![虚构演示。复习时根据当天的实际得分重新计算下一次到期日。](assets/coach-review.svg)

下载仓库后，用 Python 3.10 或更高版本在根目录运行以下命令。第一条只给题面，第二条展示追问与复习位置。

```bash
python3 skills/interview-coach/scripts/coach.py show harness-ctx-004
python3 skills/interview-coach/scripts/coach.py show harness-ctx-004 --answer
```

[安装与使用](skills/interview-coach/README.md) · [个人记录的位置](skills/interview-coach/README.md#你的数据在哪) · [贡献指南](CONTRIBUTING.md)

## 许可

- 正文和配图（`kb/` 下的知识章、题目、设计题、论文精读、面试方法、手撕题清单，以及 `kb/` 和根目录 `assets/` 下的 SVG 图）：[CC BY-SA 4.0](LICENSE-content)。
- 代码：[MIT](LICENSE)。包括 `skills/`、`tools/`、`tests/` 下的脚本，`kb/` 正文里的代码块，以及 `kb/coding/solutions/*.py`。
