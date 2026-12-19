# 初次使用

先确认用户是想了解一个技术问题、诊断基础，还是希望保存个人学习计划。前两项不要求先填资料。

## 诊断基础

```bash
python3 <skill目录>/scripts/coach.py diagnose -n 5 --json
```

没有画像时先取网页自测的五题，依次覆盖架构、工具、上下文、检索和任务验收，已有画像时按个人路径取题。一次一题，答完后按[评分依据](scoring.md)指出缺失的条件。只做摸底不写入作答记录。用户希望保留练习结果时，再逐题 `record`。某道题算错一个数字，不足以断定整个方向都需要重学。

## 生成个人计划

需要目标方向和每天可用的分钟数。用户已经给出两项时可直接开始。方向不确定时，根据想解决的任务参考[岗位路径](../../../kb/paths/README.md#按岗位备考)。多个方向可用 `--primary` 指定主方向。

```bash
python3 <skill目录>/scripts/coach.py init --tracks harness,evaluation --daily-minutes 60
python3 <skill目录>/scripts/coach.py plan --json
```

开始日默认今天，面试日可以留空。用户明确了日期，再加 `--start` 和 `--interview`，格式为 `YYYY-MM-DD`。`--rest-weekdays` 从周一的 0 数到周日的 6，默认周日只复习。`--strong`、`--weak`、`--skip` 按用户实际掌握情况填写，编号从 `plan --list` 取得。

有画像时用 `profile set` 更新需要改的项。按[排期说明](planning.md)解释安排，指出第一项具体的阅读或练习任务。
