#!/usr/bin/env bash
# rviz_show_inner.sh — R8 三維實例 RViz（SPEC_R8 §4.2）。★ 新檔 2026-12-15。在容器內（或有 ROS Jazzy＋DISPLAY 的機器）執行；Ctrl-C／被結束時一併關掉三個程序。
# robot_state_publisher（URDF＝ur5e_2f140_realcam_f1214b_bracket.urdf.xacro）＋rviz_instances_pub.py＋rviz2。ROS_DOMAIN_ID 固定 62（與規劃 move_group 的 60 隔開）。
# 用法：bash rviz_show_inner.sh <run>
set -o pipefail
RUN=$(readlink -f "$1"); D=$(dirname "$(readlink -f "$0")"); A=/home/cho/webots_program_arm/llm_label
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=62
[ -n "${DISPLAY:-}" ] || { echo "沒有 DISPLAY，停"; exit 1; }
URDF=$(xacro $A/moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro) || { echo "xacro 失敗"; exit 1; }
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 2; for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null; done; echo "RViz 已關"; }
trap cleanup EXIT INT TERM
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" > /dev/null 2>&1 & PIDS+=($!)
/usr/bin/python3 $D/rviz_instances_pub.py "$RUN" & PIDS+=($!)
rviz2 -d $D/r8_instances.rviz > /dev/null 2>&1 & PIDS+=($!)
wait ${PIDS[2]}
