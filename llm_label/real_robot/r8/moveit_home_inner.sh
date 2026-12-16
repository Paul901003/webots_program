#!/usr/bin/env bash
# moveit_home_inner.sh — SPEC_R8c §3（★ 新檔 2026-12-16）。容器內：(1) 開 move_group（bracket_v2）→ real_moveit_home_plan.py 寫 <od>/plan.json → 關 move_group；
# (2) 規劃成功則開 robot_state_publisher＋rviz_home_pub.py＋rviz2（ROS_DOMAIN_ID 62），直到 <od>/rviz_close 出現或 RViz 被關。
# 用法：bash moveit_home_inner.sh <od>
set -o pipefail
OD=$(readlink -f "$1"); D=$(dirname "$(readlink -f "$0")"); A=/home/cho/webots_program_arm/llm_label; TD=$A/experiments/task_design_20261115
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
(cd $TD && LLM_RRTC_RANGE=0.2 ./run_with_move_group_range_bracket_v2.sh $OD/mg /home/cho/.pyenv/versions/webots_visual_hull/bin/python3 $A/real_robot/real_moveit_home_plan.py $OD) || { echo "規劃程序失敗"; exit 1; }
python3 -c "import json,sys;sys.exit(0 if json.load(open('$OD/plan.json'))['ok'] else 1)" || { echo "沒有找到回家路徑"; exit 2; }
export ROS_DOMAIN_ID=62
[ -n "${DISPLAY:-}" ] || { echo "沒有 DISPLAY，停"; exit 1; }
URDF=$(xacro $A/moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro) || { echo "xacro 失敗"; exit 1; }
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 2; for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null; done; echo "RViz 已關"; }
trap cleanup EXIT INT TERM
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$URDF" > /dev/null 2>&1 & PIDS+=($!)
/usr/bin/python3 $D/rviz_home_pub.py "$OD" & PIDS+=($!)
rviz2 -d $D/r8_instances.rviz > /dev/null 2>&1 & PIDS+=($!)
touch $OD/rviz_ready
while [ ! -e $OD/rviz_close ] && kill -0 ${PIDS[2]} 2>/dev/null; do sleep 0.5; done
