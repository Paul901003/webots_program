#!/usr/bin/env bash
# home_selfcheck_3090.sh — 在 3090 容器內開 move_group（planning_realcam_f1214b_nodup）→ real_home_selfcheck.py 檢查回 HOME 路線 → 關 move_group（★ 新檔 2026-12-15）。不動手臂。
# 用法（3090 主機）：bash r7/home_selfcheck_3090.sh <名> "<起點6軸>" "<段1目標>" ...   （度，逗號分隔；＝real_safe_home_v4 --dry 印的目前與各段）
set -euo pipefail
[ "$(hostname)" = "neaf-3090" ] || { echo "不是 neaf-3090，停"; exit 1; }
NAME="$1"; shift; RR=/home/cho/webots_program_arm/llm_label/real_robot
WP=""; for w in "$@"; do WP="$WP \"$w\""; done
bash $RR/r7/p2/real_r7_p2_docker_v2.sh bash -c "
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
pgrep -x move_group && { echo '容器內已有 move_group，停'; exit 1; }
mkdir -p $RR/runs/home_check; L=$RR/runs/home_check/mg_$NAME.log
setsid ros2 launch /home/cho/webots_program_arm/llm_label/moveit/planning_realcam_f1214b_nodup_launch.py > \$L 2>&1 < /dev/null & MG=\$!
for i in \$(seq 90); do grep -q 'You can start planning now' \$L && break; sleep 1; done
grep -q 'You can start planning now' \$L || { echo 'move_group 90 s 內沒就緒'; kill -INT -- -\$MG; exit 1; }
rc=0; /usr/bin/python3 $RR/real_home_selfcheck.py --wp $WP --out $RR/runs/home_check/$NAME.json || rc=\$?
kill -INT -- -\$MG; sleep 5; pgrep -x move_group && echo 'move_group 殘留' || echo 'move_group 已關'
exit \$rc"
