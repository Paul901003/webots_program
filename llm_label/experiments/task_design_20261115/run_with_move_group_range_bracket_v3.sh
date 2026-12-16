#!/bin/bash
# run_with_move_group_range_bracket_v3.sh（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §7.11）＝v2，唯一差別：關閉改為直接 SIGKILL 整個 launch 群組。
#   依據：v2 送 SIGINT 後 move_group 在關閉途中 segfault（runs/ 下 22 個 run 有 21 個），程序要約 14–16 s 才結束（r8_20261216_053817：SIGINT 05:39:33.0 → 結束 05:39:48.7），
#   卡住 Ctrl-C 後的清理；關閉時指令（規劃程序）已結束，move_group 無需保存任何東西。v2 不動。
# run_with_move_group_range_bracket_v2.sh（★ 新檔 2026-12-15）＝run_with_move_group_range_bracket.sh，加：就緒後讀回 move_group 的 robot_description／SRDF，斷言含支架（URDF ≥2 次、SRDF 13 次）且無 camera↔wrist_2 免碰撞，不符就停（move_group log 不含模型內容，無法事後查證）。
# 原說明：run_with_move_group_range_bracket.sh（★ 新檔 2026-12-15，SPEC_R7_one_command.md §17.5）＝run_with_move_group_range.sh，只把 launch 換成 planning_realcam_bracket_v2_validate_lvsf_totg_range_launch.py（實機相機＋支架包絡；SRDF v2）。實機規劃用。以下原說明：
# run_with_move_group_range.sh — ＝run_with_move_group.sh，只換 launch 為 …_range_launch.py（LLM_RRTC_RANGE 必填）並印出 RRTConnect range。★ 新檔。
# run_with_move_group.sh — 每次實驗新開 move_group、跑完一定關掉（使用者 2026-11-19「跑完一次實驗就應該把東西關一關」）。★ 新檔。
# 用法：./run_with_move_group.sh <log 前綴> <指令...>
#   1. 先確認沒有殘留的 move_group（有就 raise，不自動關別人開的）。
#   2. 啟動 move_group（同 official：planning_camfix_nodup_validate_lvsf_totg_range_launch.py、LLM_LVSF=3.6e-4、LLM_TOTG_PATH_TOL=0.01、ROS_DOMAIN_ID=60），
#      log 寫 <前綴>_move_group.log；等「You can start planning now」（最多 120 s）。
#   3. 讀回兩個參數斷言（同 screen_formal.check_mg）。
#   4. 跑指令（stdout/stderr 照原樣）；記 move_group 啟動時間與 PID 到 <前綴>_move_group.meta。
#   5. trap EXIT：關掉 ros2 launch（SIGINT，最多 20 s，再 SIGKILL），並確認沒有 move_group 殘留。
PFX=${1:?log 前綴}; shift
[ $# -ge 1 ] || { echo "缺指令"; exit 2; }
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
set -u   # ROS setup.bash 不相容 set -u，source 之後才開
export ROS_DOMAIN_ID=60 LLM_LVSF=3.6e-4 LLM_TOTG_PATH_TOL=0.01
: "${LLM_RRTC_RANGE:?必填}"
if pgrep -x move_group >/dev/null; then echo "[FAIL] 已有 move_group 在跑（$(pgrep -x move_group | tr '\n' ' ')），不沿用、不自動關"; exit 1; fi
MGLOG="${PFX}_move_group.log"; META="${PFX}_move_group.meta"
for f in "$MGLOG" "$META"; do [ -e "$f" ] && { echo "[FAIL] $f 已存在"; exit 1; }; done
setsid ros2 launch /home/cho/webots_program_arm/llm_label/moveit/planning_realcam_bracket_v2_validate_lvsf_totg_range_launch.py > "$MGLOG" 2>&1 < /dev/null &
LPID=$!
cleanup() {
  TK=$(date +%s.%N); kill -KILL -- -"$LPID" 2>/dev/null   # v3：直接 SIGKILL 整個 launch 群組（見檔頭）
  for _ in $(seq 1 50); do pgrep -x move_group >/dev/null || break; sleep 0.1; done
  echo "關閉耗時 $(python3 -c "import time;print(round(time.time()-$TK,2))") s"
  if pgrep -x move_group >/dev/null; then echo "[WARN] move_group 仍在：$(pgrep -x move_group)"; else echo "move_group 已關閉"; fi
  echo "stopped $(date '+%F %T')" >> "$META"
}
trap cleanup EXIT
for _ in $(seq 1 60); do grep -q "You can start planning now" "$MGLOG" && break; kill -0 "$LPID" 2>/dev/null || break; sleep 2; done
grep -q "You can start planning now" "$MGLOG" || { echo "[FAIL] move_group 未就緒（見 $MGLOG）"; exit 1; }
P3=$(ros2 param get /move_group ompl.planner_configs.RRTConnect.range); echo "RRTConnect range: $P3"
P1=$(ros2 param get /move_group ompl.ur5e_arm.longest_valid_segment_fraction); P2=$(ros2 param get /move_group ompl.totg.path_tolerance)
echo "$P1" | grep -q 0.00036 && echo "$P2" | grep -q 0.01 || { echo "[FAIL] 參數不符：$P1 / $P2"; exit 1; }
NB=$(ros2 param get /move_group robot_description | grep -o camera_bracket_link | wc -l); NS=$(ros2 param get /move_group robot_description_semantic | grep -o camera_bracket_link | wc -l)
NC=$(ros2 param get /move_group robot_description_semantic | grep -o 'link1="camera_link" link2="wrist_2_link"' | wc -l)
echo "模型檢查：robot_description 含 camera_bracket_link ${NB} 次、SRDF ${NS} 次、SRDF camera↔wrist_2 免碰撞 ${NC} 條"
[ "$NB" -ge 2 ] && [ "$NS" -eq 13 ] && [ "$NC" -eq 0 ] || { echo "[FAIL] move_group 不是實機相機＋支架模型（bracket_v2）"; exit 1; }
echo "started $(date '+%F %T') launch_pid=$LPID move_group_pid=$(pgrep -x move_group) params: $P1 | $P2" > "$META"
echo "move_group 已就緒（pid $(pgrep -x move_group)）"
"$@"
RC=$?
echo "指令結束 rc=$RC"
exit $RC
