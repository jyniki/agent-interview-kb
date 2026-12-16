# 每日任务

```bash
python3 <skill目录>/scripts/coach.py today --json
```

用 `new` 中的 `readme` 和 `today_minutes` 告诉用户今天从哪里读、读多久。`minutes` 是整章时长，`day_of` 是当前进度。若 `paused` 为真，只说明恢复日期与积压情况。若 `notes` 提示落后或面试日期已过，按[排期说明](planning.md)处理。

有到期题时，结合 `reviews` 的排序理由挑出首题，说明 `review_overflow` 中还有多少题。`coding` 是编程建议，`mock` 与 `design` 是复习日的备选练习。按用户可用时间选择一项。定时触发时只列任务，用户回来后再开始提问。

## 怎样学习

1. 弱项从例子和推导开始，熟悉的章节可直接闭卷练习。请用户独立解释一个关键条件。
2. 用户确认整章读完后，运行 `learned <章节ID>`。当天只读到一半时保留原计划。
3. 按[闭卷练习](drill.md)一次取一道题。编程题请用户给出实现与边界用例，再核对参考代码。

## 周报

```bash
python3 <skill目录>/scripts/coach.py export --week
```

默认本周，查看其他周可在 `--week` 后传入日期。用 `stats` 查[薄弱章节](scoring.md#薄弱章节排序)，给出一个具体的复练任务。把下周新增到期题和此前未完成的题分开报告。用户需要保存周报时，加 `--out <仓库外路径>`。
