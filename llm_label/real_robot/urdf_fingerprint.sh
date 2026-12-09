#!/bin/bash
# urdf_fingerprint.sh — 一致性檢查第 0 步（SPEC_real_robot_consistency.md）：展開檢查器用的 xacro，印 URDF 全文 sha256 與每個 mesh 檔 sha256。★ 新檔。
# 本機與 3090 容器各跑一次，比對輸出。不啟動 move_group。
# 用法：urdf_fingerprint.sh <輸出目錄>（寫 <輸出目錄>/robot.urdf 與 fingerprint.txt；輸出目錄須不存在）
set -e
OUT=${1:?輸出目錄}
[ -e "$OUT" ] && { echo "[FAIL] $OUT 已存在"; exit 1; }
mkdir -p "$OUT"
source /opt/ros/jazzy/setup.bash
source /home/cho/webots_program/ros2_ws/install/setup.bash
XACRO=/home/cho/webots_program_arm/llm_label/moveit/ur5e_2f140_camfix_nodup.urdf.xacro
xacro "$XACRO" > "$OUT/robot.urdf"
{
  echo "host $(hostname)"
  echo "ur_description $(ros2 pkg prefix ur_description)"
  echo "urdf_sha256 $(sha256sum "$OUT/robot.urdf" | cut -d' ' -f1)"
  n=0
  for uri in $(grep -o 'filename="[^"]*"' "$OUT/robot.urdf" | sed 's/filename="//;s/"$//' | sort -u); do
    case "$uri" in
      package://*) rest=${uri#package://}; pkg=${rest%%/*}; rel=${rest#*/}; path="$(ros2 pkg prefix --share "$pkg")/$rel";;
      file://*) path=${uri#file://};;
      *) path=$uri;;
    esac
    [ -f "$path" ] || { echo "[FAIL] mesh 不存在：$uri → $path"; exit 1; }
    echo "mesh $uri $(sha256sum "$path" | cut -d' ' -f1)"
    n=$((n+1))
  done
  echo "n_mesh $n"
} > "$OUT/fingerprint.txt"
cat "$OUT/fingerprint.txt"
