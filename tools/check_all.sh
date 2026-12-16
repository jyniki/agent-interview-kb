#!/bin/sh
# 提交前的全部校验，CI 跑的也是这一个脚本。
#
# 用法：tools/check_all.sh [--fast] [--changed]
#   --fast     跳过代码示例（run_snippets.py 要跑几分钟）
#   --changed  代码示例只跑相对 origin/main 改过的文件
# 环境变量 PYTHON 可指定解释器，默认 python3。
# 每一步都会跑完，最后汇总；有任何一步失败，退出码为 1。
set -u

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 1
py=${PYTHON:-python3}
fast=0
snip_args=""
for a in "$@"; do
  case "$a" in
    --fast) fast=1 ;;
    --changed) snip_args="--changed" ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "未知参数：$a" >&2; exit 2 ;;
  esac
done

failed=""
step() {
  name=$1
  shift
  echo "== $name"
  if "$@"; then
    :
  else
    failed="$failed
  $name"
  fi
}

step "题目格式与站内链接" "$py" tools/validate.py
step "共用数字" "$py" tools/check_facts.py
step "文档一致性" "$py" tools/check_docs.py
step "术语" "$py" tools/check_terms.py
step "配图与生成脚本一致" "$py" tools/diagrams/build.py --check
step "单元测试" "$py" -m unittest discover -s tests
if [ "$fast" -eq 0 ]; then
  # shellcheck disable=SC2086
  step "代码示例" "$py" tools/run_snippets.py $snip_args
else
  echo "== 代码示例：已跳过（--fast）"
fi

if [ -n "$failed" ]; then
  echo "校验未通过：$failed" >&2
  exit 1
fi
echo "全部校验通过。"
