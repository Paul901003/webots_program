#!/bin/bash
# ursim_run.sh — 容器內：起 UR 驅動（連 URSim）→ 開機、放煞車、送程式 → exec_traj_ursim.py → 關驅動（SPEC_ursim_exec.md §2–§3；使用者 2026-11-26「好」）。★ 新檔。
# 用法（容器內）：ursim_run.sh <tag> [exec_traj_ursim.py 其他參數…]
# URSim 要先在主機用 start_ursim.sh 起好（IP $URSIM_IP）。log：llm_label/real_robot/runs/ursim_<tag>_driver.log（已存在則停）。
TAG=${1:?tag}; shift
R=/home/cho/webots_program_arm/llm_label/real_robot
LOG=$R/runs/ursim_${TAG}_driver.log
mkdir -p $R/runs
[ -e "$LOG" ] && { echo "[FAIL] $LOG 已存在"; exit 1; }
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=61
set -u
URSIM_IP="${URSIM_IP:?需用指令傳入 URSIM_IP}"
setsid ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=$URSIM_IP headless_mode:=true launch_rviz:=false > "$LOG" 2>&1 < /dev/null &
LPID=$!
cleanup() {
  kill -INT -- -"$LPID" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 "$LPID" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$LPID" 2>/dev/null && kill -KILL -- -"$LPID" 2>/dev/null
  echo "驅動已關閉 $(date +%T)"
}
trap cleanup EXIT
call() {   # 呼叫 Trigger 服務，失敗就停
  local out; out=$(timeout 20 ros2 service call "$1" std_srvs/srv/Trigger 2>&1)
  echo "$1 → $(echo "$out" | grep -oE "success=(True|False)[^)]*" | head -1)"
  echo "$out" | grep -q "success=True" || { echo "[FAIL] $1"; echo "$out" | tail -5; exit 1; }
}
echo "== 等驅動（最多 90 s）"
for _ in $(seq 1 45); do
  ros2 action list 2>/dev/null | grep -q scaled_joint_trajectory_controller/follow_joint_trajectory && break
  kill -0 "$LPID" 2>/dev/null || { echo "[FAIL] 驅動結束了"; tail -30 "$LOG"; exit 1; }
  sleep 2
done
ros2 action list 2>/dev/null | grep -q scaled_joint_trajectory_controller/follow_joint_trajectory || { echo "[FAIL] 沒有 action server"; tail -30 "$LOG"; exit 1; }
echo "== 驅動就緒；controller："; ros2 control list_controllers 2>/dev/null | grep -E "scaled_joint|joint_state"
echo "== 開機、放煞車、送程式"
call /dashboard_client/power_on
call /dashboard_client/brake_release
for _ in $(seq 1 30); do
  M=$(timeout 10 ros2 service call /dashboard_client/get_robot_mode ur_dashboard_msgs/srv/GetRobotMode 2>&1 | grep -oE "mode=[0-9-]+" | head -1)
  [ "$M" = "mode=7" ] && break; sleep 1     # 7＝RUNNING（ur_dashboard_msgs/RobotMode）
done
echo "robot_mode: $M"; [ "$M" = "mode=7" ] || { echo "[FAIL] 手臂未進入 RUNNING"; exit 1; }
call /io_and_status_controller/resend_robot_program
sleep 3
grep -nE "Robot connected to reverse interface|Robot requested program|Sent program" "$LOG" | tail -3
echo "== 送軌跡 $(date +%T)"
python3.12 $R/exec_traj_ursim.py --tag "$TAG" "$@"
RC=$?
echo "exec rc=$RC"
exit $RC
