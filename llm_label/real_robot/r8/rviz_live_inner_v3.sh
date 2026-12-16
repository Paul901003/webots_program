#!/usr/bin/env bash
# rviz_live_inner_v3.sh — ＝rviz_live_inner_v2.sh，唯一差別：發布程式換 rviz_live_pub_v2.py（log 加時間），並記 rviz2 啟動時間（★ 新檔 2026-12-16，SPEC §7.12；v2 不動）。
# 原說明：rviz_live_inner_v2.sh — ＝rviz_live_inner.sh，唯一差別：關閉時連子程序一起關（★ 新檔 2026-12-16，v1 不動）。
#   v1 只殺 ros2 run 包裝程序，底下真正的 robot_state_publisher 會留著（本機 r8_20261216_050829 關 RViz 後殘留 pid 268615；本機重現：包裝被殺後子程序改掛 systemd）。
#   改法：每個背景程序用 setsid 開成自己的群組，關閉時對整個群組送 INT → 最多 5 s → KILL，最後確認群組都沒了。
# 原說明：rviz_live_inner.sh — R8d RViz（SPEC_R8c_home_return.md §7.3；★ 新檔 2026-12-16）＝rviz_show_inner.sh，差別：第 0 s 就開（run 目錄可尚未建立），
# 發布程式換 rviz_live_pub.py（檔案出現才補實例／規劃／回家路徑）；第 2 個參數＝REAL_HOME_DEG（JSON）。用法：bash rviz_live_inner.sh <run> '<REAL_HOME_DEG>'
set -o pipefail
RUN=$(readlink -f "$1"); D=$(dirname "$(readlink -f "$0")"); A=/home/cho/webots_program_arm/llm_label
export REAL_HOME_DEG="$2"
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=62
[ -n "${DISPLAY:-}" ] || { echo "沒有 DISPLAY，停"; exit 1; }
URDF=$(xacro $A/moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro) || { echo "xacro 失敗"; exit 1; }
PIDS=()
cleanup() { trap '' INT TERM; trap - EXIT; for p in "${PIDS[@]}"; do kill -INT -- -"$p" 2>/dev/null; done
  for i in $(seq 50); do L=0; for p in "${PIDS[@]}"; do pgrep -g "$p" > /dev/null && L=1; done; [ $L -eq 0 ] && break; sleep 0.1; done
  for p in "${PIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done; sleep 0.3
  L=""; for p in "${PIDS[@]}"; do pgrep -g "$p" > /dev/null && L="$L $(pgrep -g "$p" | tr '\n' ' ')"; done
  [ -n "$L" ] && echo "!!! RViz 殘留 pid：$L" || echo "RViz 已關（含子程序，已確認無殘留）"; }
trap cleanup EXIT INT TERM
setsid ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" > /dev/null 2>&1 & PIDS+=($!)
setsid /usr/bin/python3 $D/rviz_live_pub_v2.py "$RUN" & PIDS+=($!)
echo "$(date +%T.%3N) [inner] 啟動 rviz2"; setsid rviz2 -d $D/r8_instances.rviz > /dev/null 2>&1 & PIDS+=($!)
while kill -0 ${PIDS[2]} 2>/dev/null; do sleep 0.5; done
