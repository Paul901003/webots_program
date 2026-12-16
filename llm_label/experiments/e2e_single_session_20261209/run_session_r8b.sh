#!/bin/bash
# run_session_r8b.sh — e2e_session_r8b.py 的啟動殼（★ 新檔 2026-12-16，SPEC_R8b_overlap_timeline.md §2.2）：＝run_session_r8.sh，只換主程式。在容器內執行。
# 用法：run_session_r8b.sh <場> <inp run（v5 邊拍邊寫）> <run 目錄> --task-spec <spec.json> --llm-ready <檔>
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
exec /usr/bin/python3 "$(dirname "$0")/e2e_session_r8b.py" "$@"
