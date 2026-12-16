# 排计划

## 生成

```bash
python3 <skill目录>/scripts/coach.py plan --json
```

脚本的排法：

- **顺序**：先通用层（所选方向的前置章节排最前），再排垂类章节；主方向每轮排 2 章，其他方向每轮 1 章，交替进行。
- **面试前排不完时**：脚本自动改成按学习优先级排课：方向前置的通用章节 → 各方向优先级高的章节（`weight` 3，主方向在前）→ 其余通用章节 → 其余方向章节 → 设计题。输出里 `order` 为 `priority`，排到面试之后的章节列在 `after_interview`。
- **时长**：每章有预估分钟数；弱项 ×1.5，强项减半（最少 30 分钟）；跳过的章节不排。
- **每天的新学时间**：画像里每天分钟数的 60%，其余留给复习和手撕。复习日和暂停的日子不排新学。一章学完当天还剩 10 分钟以上时，下一章从同一天开始。每章的 `days` 记下每天分到的分钟，`today` 按它取当天的量。
- 设了面试日期但已经过了：不按面试日排，`warnings` 里提示改日期或复盘。
- 已经 `learned` 的章节不会重排。

## 怎样读计划

先给出首个任务和当天可用时间。需要总表时再按章节展示日期、时长和学习方式。根据 `warnings` 的实际内容说明时间冲突。`after_interview` 列出面试前无法完成的章节。

用户考虑缩小范围时，可用 `plan --dry-run --daily-minutes 60` 或 `plan --dry-run --skip core/01` 比较两种安排。试算不修改已有计划。确定后用 `profile set` 保存变更，再运行 `plan`。

## 重排

用户落后超过 3 个学习日，`today` 会提示重排。直接运行 `plan`，它会从今天起把没学完的章节重新排；复习队列不受影响。

只想看效果不保存：`plan --dry-run`。

## 中途调整

改面试日期、每天时长、复习日、方向、强弱项或跳过的章节，用 `profile set`，只改给出的字段，其余保持不变：

```bash
python3 <skill目录>/scripts/coach.py profile set --interview 2027-02-10 --daily-minutes 120
```

可用的字段和 `init` 相同：`--tracks`、`--primary`、`--daily-minutes`、`--rest-weekdays`、`--start`、`--interview`（传空串清除）、`--weak`、`--strong`、`--skip`、`--background`。改了 `--tracks` 而原主方向不在新方向里时，主方向改成新方向的第一个。改完运行 `plan` 重排。换方向后，以前学过的章节仍在 `stats` 表格末尾列出。

## 暂停

用户要休假、出差几天：

```bash
python3 <skill目录>/scripts/coach.py pause --from 2026-12-20 --to 2026-12-27
```

暂停的日子不排新学，`today` 只给提示，也不算落后。已有计划时会从今天起自动重排。`pause` 不带参数列出全部暂停，`pause --clear` 清除。复习题照常到期，回来后先清。
