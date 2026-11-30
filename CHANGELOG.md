# 更新记录

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。题号和章节 ID 的变动会单独列出，因为它们影响用户的学习记录。

## [0.2.0] - 2026-11-30

首个打 tag 的版本。

### 知识库
- 知识章 47 章：通用层 16 章，training、harness、evaluation、inference 四个方向 31 章。每章写成技术文档：从定义推导、可运行的最小实现、数值例子、常见坑（现象、原因、排查、处理）和对比取舍，共 306 段代码。
- 系统设计整题 8 道（`kb/design/`），每道带估算、深挖、评分要点和追问题。
- 手撕题 26 道（`kb/coding/`）：模型侧 16 道、工程侧 10 道，每道附可运行的参考实现。
- 论文精读 13 篇（`kb/papers/`），从相关章节的资料列表链接过来。
- 面试方法 4 篇（`kb/method/`）：答题框架、项目讲法、行为题、模拟与复盘。
- 共 542 道题。论文、文档和数字都对照原文核对过，变化快的官方文档标注了查阅日期；正文不写模型的 Benchmark 分数。

### 学习教练 skill `interview-coach`
- 建立画像、按方向和时间排计划、每日任务、闭卷练习、模拟面试（含设计题）、真实面试复盘、按掌握程度排复习。
- `mock-report`：按场汇总模拟面试的逐题得分、按章节和难度的分布，并和上一场对比。
- `stats` 给出 0-100 的章节薄弱度和每章先练的题；`export --week` 导出 Markdown 周报。
- 用户数据存在仓库外（默认 `~/.agent-interview-kb/`），`state.json` 带格式版本号 `schema`。

### 维护设施
- `tools/validate.py`：检查题目格式、字段顺序、一句话答案 100 字上限、链接与锚点、模型分数。
- `tools/check_facts.py`、`tools/check_docs.py`、`tools/check_terms.py`：跨章共用数字、json 与正文的计数和时长、术语叫法。
- `tools/run_snippets.py`：逐段运行知识库里的 Python 代码块和手撕题参考实现（各自独立的子进程，只允许标准库和 numpy）。
- `tools/check_links.py`：检查外部链接，CI 每周运行一次。
- 单元测试、CI、隐私检查钩子、安装脚本、issue 与 PR 模板。
