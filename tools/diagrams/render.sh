#!/bin/sh
# 把 SVG 渲染成 2 倍 PNG，肉眼检查文字是否压线、超框。PNG 写到 /tmp/kb-diagrams/，不进仓库。
# 用法：tools/diagrams/render.sh 路径/图.svg ...
# 需要本机装有 Google Chrome（或用 CHROME 环境变量指定可执行文件）。
C=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
mkdir -p /tmp/kb-diagrams
for f0 in "$@"; do
  f=$(cd "$(dirname "$f0")" && pwd)/$(basename "$f0")
  w=$(sed -n 's/.*<svg[^>]* width="\([0-9]*\)".*/\1/p' "$f" | head -1)
  h=$(sed -n 's/.*<svg[^>]* height="\([0-9]*\)".*/\1/p' "$f" | head -1)
  out="/tmp/kb-diagrams/$(basename "$f" .svg).png"
  "$C" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
    --window-size="$w,$h" --screenshot="$out" "file://$f" >/dev/null 2>&1
  echo "$out"
done
