#!/bin/bash
# real_r3b_run.sh — 容器內：起 UR 驅動（連實體 UR5e）→ 確認 RUNNING → resend_robot_program → real_jog.py → 關驅動。★ 新檔。
# 從 ursim_run.sh 複製，差異：robot_ip 實機、reverse_ip 3090 有線網卡、不自動 power_on/brake_release（實機要在教導器上開機放煞車，
# 程式只檢查 robot_mode=7，不是就停）、log 名 real_<tag>_driver.log、改呼叫 real_jog.py。
# SPEC_stage5_real_robot.md §4 R3、§8；使用者 2026-12-10「在實機旁邊了 照建議」。⚠ 含實驗室 IP：只在本機 commit，不 push。
# 用法（容器內）：real_r3b_run.sh <tag> --mode wrist3|home [real_jog.py 其他參數…]
TAG=${1:?tag}; shift
R=/home/cho/webots_program_arm/llm_label/real_robot
LOG=$R/runs/real_${TAG}_driver.log
mkdir -p $R/runs
[ -e "$LOG" ] && { echo "[FAIL] $LOG 已存在"; exit 1; }
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=61
set -u
ROBOT_IP=${UR_IP:?請先設定環境變數 UR_IP}
REVERSE_IP=${REVERSE_IP:?請先設定環境變數 REVERSE_IP（3090 接手臂網卡的 IP）}
setsid ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=$ROBOT_IP reverse_ip:=$REVERSE_IP headless_mode:=true launch_rviz:=false > "$LOG" 2>&1 < /dev/null &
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
M=$(timeout 10 ros2 service call /dashboard_client/get_robot_mode ur_dashboard_msgs/srv/GetRobotMode 2>&1 | grep -oE "mode=[0-9-]+" | head -1)
echo "robot_mode: $M"; [ "$M" = "mode=7" ] || { echo "[FAIL] 手臂不是 RUNNING（7）：請在教導器上開機、放煞車後重跑"; exit 1; }
call /io_and_status_controller/resend_robot_program
sleep 3
grep -nE "Robot connected to reverse interface|Robot requested program|Sent program|calibration" "$LOG" | tail -5
grep -q "Robot connected to reverse interface" "$LOG" || { echo "[FAIL] 手臂沒有連回 reverse interface（檢查 reverse_ip／防火牆）"; tail -20 "$LOG"; exit 1; }
echo "== real_jog $(date +%T)"
python3.12 $R/real_jog.py --tag "$TAG" "$@"
RC=$?
echo "jog rc=$RC"
exit $RC
