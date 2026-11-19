#!/bin/bash
# 正式篩題 run02：每格一次、每次最多 60 題、湊滿 20 題 correct 即停（使用者 2026-11-16「好」）
cd /home/cho/webots_program_arm/llm_label/experiments/task_design_20261115
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=60
i=0
while read c; do
  i=$((i+1)); tag=$(echo "$c" | tr '|' '_')
  echo "=== $i $c $(date +%T)"
  ./screen_formal.py --cells "$c" --k 20 --max 60 --out "run02_${tag}.json" < /dev/null > "logs/run02_${tag}.log" 2>&1
  rc=$?; grep -c "correct=True" "logs/run02_${tag}.log"; [ $rc -eq 0 ] || { echo "FAIL $c rc=$rc"; exit 1; }
done < logs/cells_nonempty.txt
echo ALLDONE
