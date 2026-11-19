#!/bin/bash
# 正式篩題 v2run01：新候選（candidates_formal_v2）只篩沒篩過的 key，每格最多 60 題、湊滿 20 即停（使用者 2026-11-17「好」）
cd /home/cho/webots_program_arm/llm_label/experiments/task_design_20261115
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=60
for c in "nb|both_clear|N4" "nb|both_clear|N6" "occb|both_clear|N4" "occb|both_clear|N5" "occb|both_clear|N6" "stkb|B_covered|N4" "stkb|both_clear|N4" "stkb|B_covered|N5" "stkb|both_clear|N6"; do
  tag=$(echo "$c" | tr '|' '_')
  echo "=== $c $(date +%T)"
  ./screen_formal_v2.py --cells "$c" --k 20 --max 60 --out "v2run01_${tag}.json" < /dev/null > "logs/screen_v2/v2run01_${tag}.log" 2>&1
  rc=$?; grep -c "correct=" "logs/screen_v2/v2run01_${tag}.log"; [ $rc -eq 0 ] || { echo "FAIL $c rc=$rc"; exit 1; }
done
echo ALLDONE
