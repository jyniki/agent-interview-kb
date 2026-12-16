# Agent 系统原理与面试实践

从一项可以复现的任务出发，学习如何组织模型、工具与数据，怎样确认任务完成，以及如何用失败样本改进下一版。

**[系统总览](kb/overview.md) · [入门与进阶](kb/00-roadmap.md) · [岗位路径](kb/tracks/README.md) · [四关自测](kb/first-practice.md) · [学习教练](skills/interview-coach/README.md)**

![Agent 技术全景。十二个领域按执行、数据、服务、模型和验证职责组织。](assets/atlas.svg)

## 从一次预约开始

图书馆助手发出了预约请求，服务重启后只找到一条发送日志。读者只想预约一次，查询接口暂时不可用。能直接重发吗？

<details><summary>先口述恢复方案，再展开判断条件</summary>

第一次请求可能已经成功。先把结果标为待确认，避免用户再次提交。如果首次请求带有业务键、服务端保证同键同内容去重、记录仍有效，才可以依赖这个键重试。事后新建的键无法单独证明两次请求属于同一笔预约。

[运行对照实验](kb/overview.md#一次在线请求) · [查看这道题的评分依据](kb/first-practice.md#第一关预约到底成功了吗)

</details>

同一个案例还有三个问题。换了模型和检索器，改进归谁？总分提高，哪些题反而退步？两项延迟分别达标，用户体验一定达标吗？[继续练习](kb/first-practice.md)。

## 按需要选内容

| 想做的事 | 从这里开始 |
|---|---|
| 查一项机制 | [按技术领域查阅](kb/overview.md#技术领域) · [论文实验与原始证据](kb/papers/README.md) |
| 设计系统并检验取舍 | [九道系统设计题](kb/design/README.md) · [编程题与参考实现](kb/coding/README.md) |
| 练习表达和连续追问 | [模拟面试与复盘](kb/method/04-mock-and-debrief.md) · [用自己的项目练习](kb/method/project-chains.md) |

全库有 50 个知识章节和 9 道系统设计整题。题库共 632 道题，包括 530 道知识题、68 道设计追问和 34 道编程题。[查看各方向的分布](kb/00-roadmap.md#内容状态)。

## 使用学习教练

网页可以直接阅读、作答和展开评分。要在本地查题或记录错题，从仓库根目录运行下面的命令。第一条只给题面，第二条展示追问与复习位置。

```bash
python3 skills/interview-coach/scripts/coach.py show harness-ctx-004
python3 skills/interview-coach/scripts/coach.py show harness-ctx-004 --answer
```

例如，“重试可能重复预约”说明你看到了风险。继续解释原有业务键何时有效，才能判断下一步能做什么。安装教练后，可以让它只问一题，或按指定方向完成一场模拟面试再统一复盘。

[安装与使用](skills/interview-coach/README.md) · [个人记录的位置](skills/interview-coach/README.md#你的数据在哪) · [贡献指南](CONTRIBUTING.md)

## 许可

- 正文和配图（`kb/` 下的知识章、题目、设计题、论文精读、面试方法、手撕题清单，以及 `kb/` 和根目录 `assets/` 下的 SVG 图）：[CC BY-SA 4.0](LICENSE-content)。
- 代码：[MIT](LICENSE)。包括 `skills/`、`tools/`、`tests/` 下的脚本，`kb/` 正文里的代码块，以及 `kb/coding/solutions/*.py`。
