#!/usr/bin/env bash
# home_selfcheck_inner.sh — 容器內（或任何有 ROS Jazzy＋ros2_ws 的機器）執行：開 move_group（planning_realcam_f1214b_nodup）→ real_home_selfcheck.py → 依 PID 關 move_group。★ 新檔 2026-12-15。不動手臂。
# 用法：bash home_selfcheck_inner.sh <名> "<起點6軸>" "<段1目標>" ...
set -o pipefail   # 不用 -u：ROS setup.bash 會用未設定的變數
NAME="$1"; shift
A=/home/cho/webots_program_arm/llm_label; RR=$A/real_robot; LF=$A/moveit/planning_realcam_f1214b_nodup_launch.py
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
pgrep -x move_group >/dev/null && { echo "已有 move_group，停"; exit 1; }
for f in $LF $A/moveit/ur5e_2f140_realcam_f1214b_nodup.urdf.xacro; do [ -f "$f" ] || { echo "缺 $f，停"; exit 1; }; done
[ -e "$RR/runs/home_check/$NAME.json" ] && { echo "已有 $NAME.json，換名"; exit 1; }
mkdir -p $RR/runs/home_check; L=$RR/runs/home_check/mg_$NAME.log
setsid ros2 launch $LF > "$L" 2>&1 < /dev/null & MG=$!
for i in $(seq 90); do
  grep -q 'You can start planning now' "$L" && break
  kill -0 $MG 2>/dev/null || { echo "launch 結束了："; tail -5 "$L"; exit 1; }
  sleep 1
done
if ! grep -q 'You can start planning now' "$L"; then echo "move_group 90 s 內沒就緒"; kill -INT -- -$MG; exit 1; fi
echo "move_group 就緒（第 $i 秒）"
W=(); for w in "$@"; do W+=("--wp=$w"); done
/usr/bin/python3 $RR/real_home_selfcheck.py "${W[@]}" --out $RR/runs/home_check/$NAME.json; rc=$?
kill -INT -- -$MG; sleep 5
if pgrep -x move_group >/dev/null; then echo "move_group 殘留"; else echo "move_group 已關"; fi
exit $rc
