# 配图工具

知识库里结构复杂、要标数字的图做成 SVG，放在各章的 `assets/` 目录，正文用 Markdown 图片语法引用。约定见 [CONTRIBUTING 的“知识章写法 · 图”](../../CONTRIBUTING.md#知识章写法)。

| 文件 | 用途 |
|---|---|
| `svgkit.py` | 画图用的小工具：组件框、分组框、胶囊条、折线箭头、标签，配色和 architecture-diagram skill 一致 |
| `build.py` | 生成图的脚本，每张图一个函数。`--check` 比对仓库里的 SVG 和生成结果，CI 会跑 |
| `render.sh` | 用本机的 Chrome 把 SVG 渲染成 2 倍 PNG，写到 `/tmp/kb-diagrams/`，用来检查文字有没有压线、超框 |

## 加一张图

1. 在 `build.py` 里加一个函数，用 `@fig("图名", "章节目录")` 注册，例如 `@fig("kv-ranges", "tracks/inference/08-long-context-serving")`。
2. 运行 `python3 tools/diagrams/build.py 图名`，SVG 写到该章的 `assets/图名.svg`。
3. 运行 `tools/diagrams/render.sh 那个 SVG`，打开 PNG 看版面。
4. 在正文里引用，替代文字写一句完整说明。图里的每个数字都要在正文里出现过。
5. `python3 tools/validate.py` 会检查 SVG 是合法 XML、不含脚本和外部资源、被文档引用、替代文字不为空。

## 两批图

- `build.py` 里的图（论文精读和面试方法篇）改图时改函数再生成，不要手改 SVG，否则 `--check` 会报不一致。
- 其余 17 张（首页、知识章、设计题）是第一次画的，没有生成脚本，SVG 本身就是源文件。要改可以直接编辑 SVG，也可以把它移进 `build.py` 重写。
