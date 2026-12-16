#!/usr/bin/env bash
# rviz_live_inner.sh — R8d RViz（SPEC_R8c_home_return.md §7.3；★ 新檔 2026-12-16）＝rviz_show_inner.sh，差別：第 0 s 就開（run 目錄可尚未建立），
# 發布程式換 rviz_live_pub.py（檔案出現才補實例／規劃／回家路徑）；第 2 個參數＝REAL_HOME_DEG（JSON）。用法：bash rviz_live_inner.sh <run> '<REAL_HOME_DEG>'
set -o pipefail
RUN=$(readlink -f "$1"); D=$(dirname "$(readlink -f "$0")"); A=/home/cho/webots_program_arm/llm_label
export REAL_HOME_DEG="$2"
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=62
[ -n "${DISPLAY:-}" ] || { echo "沒有 DISPLAY，停"; exit 1; }
URDF=$(xacro $A/moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro) || { echo "xacro 失敗"; exit 1; }
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 2; for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null; done; echo "RViz 已關"; }
trap cleanup EXIT INT TERM
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" > /dev/null 2>&1 & PIDS+=($!)
/usr/bin/python3 $D/rviz_live_pub.py "$RUN" & PIDS+=($!)
rviz2 -d $D/r8_instances.rviz > /dev/null 2>&1 & PIDS+=($!)
wait ${PIDS[2]}
