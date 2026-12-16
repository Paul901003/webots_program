#!/usr/bin/env bash
# home_selfcheck_3090_v3.sh — ＝v2，修：v2 把整段指令塞進 bash -c 雙引號字串，內層引號沒跳脫 → 語法錯誤（3090 第 2 次）。改成容器內執行 home_selfcheck_inner.sh＋參數。★ 新檔 2026-12-15。不動手臂。
# 用法（3090 主機）：bash r7/home_selfcheck_3090_v3.sh <名> "<起點6軸>" "<段1目標>" ...
set -euo pipefail
[ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
RR=/home/cho/webots_program_arm/llm_label/real_robot
bash $RR/r7/p2/real_r7_p2_docker_v2.sh bash $RR/r7/home_selfcheck_inner.sh "$@"
