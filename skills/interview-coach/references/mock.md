# 模拟面试

## 组卷

```bash
python3 <skill目录>/scripts/coach.py mock --track harness -n 4 --json
```

用用户选定的方向和题量替换示例。省略方向时采用画像的主方向。保存返回的 `session`，同一天可以有多场面试。先报实际题数和反馈时机。若 `note` 说明补入了未学章节，复盘时将这些内容单列。白板整题按[设计题流程](design.md)进行。

## 面试过程

每次只提出一道主问。用户答完后，用 `show <题号> --answer --json` 查看评分依据，从回答中选择值得追问的判断。比如对方提出缓存检索结果时，可以接着问文档更新后如何处理已有答案。用户已经说清条件，就转到下一题。中途不展示答案、不评价、不记分。

## 逐题复盘

按[三档得分](scoring.md#三档得分)重新核对实际回答。每题指出决定得分的依据和复习小节。自记题没有标准答案时，先与用户核对答案依据。只记录实际完成的题目。

```bash
python3 <skill目录>/scripts/coach.py record <题号> <得分> --mock <场次> --note "遗漏的条件"
python3 <skill目录>/scripts/coach.py mock-report --session <场次> --json
```

忘记场次时用 `mock-report --list` 查找，重新组卷会产生新场次。`report.unscored` 表示未记分的题，缺分时注明报告只覆盖已评分部分。`previous` 为空表示没有上一场成绩。两次组卷难度可能不同，优先比较同一题和同一章节，指出一个可以再次验证的薄弱点。模拟得分不能推算录用概率。
