#!/usr/bin/env bash
# collcheck_inner.sh — 開指定 launch 的 move_group → real_traj_collcheck.py → 依 PID 關（★ 新檔 2026-12-15，SPEC_R7 §17.4）。不動手臂。可在本機或 3090 容器內跑。
# 用法：bash collcheck_inner.sh <launch 檔名（在 llm_label/moveit/）> <segs.json> <out.json>   （validate_lvsf_totg_range 類 launch 需 LLM_LVSF／LLM_TOTG_PATH_TOL／LLM_RRTC_RANGE，本檔給預設 0.005／0.1／0.2）
set -o pipefail   # 不用 -u：ROS setup.bash 會用未設定的變數
A=/home/cho/webots_program_arm/llm_label; LF=$A/moveit/$1; SEGS=$2; OUT=$3
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export LLM_LVSF=${LLM_LVSF:-0.005} LLM_TOTG_PATH_TOL=${LLM_TOTG_PATH_TOL:-0.1} LLM_RRTC_RANGE=${LLM_RRTC_RANGE:-0.2}
pgrep -x move_group >/dev/null && { echo "已有 move_group，停"; exit 1; }
[ -f "$LF" ] || { echo "缺 $LF，停"; exit 1; }; [ -f "$SEGS" ] || { echo "缺 $SEGS，停"; exit 1; }; [ -e "$OUT" ] && { echo "已有 $OUT，換名"; exit 1; }
mkdir -p "$(dirname "$OUT")"; L="${OUT%.json}.mg.log"
setsid ros2 launch "$LF" > "$L" 2>&1 < /dev/null & MG=$!
for i in $(seq 90); do
  grep -q 'You can start planning now' "$L" && break
  kill -0 $MG 2>/dev/null || { echo "launch 結束了："; tail -5 "$L"; exit 1; }
  sleep 1
done
if ! grep -q 'You can start planning now' "$L"; then echo "move_group 90 s 內沒就緒"; kill -INT -- -$MG; exit 1; fi
echo "move_group 就緒（第 $i 秒，$1）"
/usr/bin/python3 $A/real_robot/real_traj_collcheck.py --segs "$SEGS" --out "$OUT" --launch "$1"; rc=$?
kill -INT -- -$MG; sleep 5
if pgrep -x move_group >/dev/null; then echo "move_group 殘留"; else echo "move_group 已關"; fi
exit $rc
