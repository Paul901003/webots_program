#!/bin/bash
# run_session_real.sh — e2e_session_real.py 的啟動殼（★ 新檔 2026-12-14，SPEC_R6b_session_real.md）：同 run_session_v2.sh，source ROS2 Jazzy＋ros2_ws 後執行。
# 用法：run_session_real.sh <場> <inp run（real_r6_to_pipeline_v4 輸出）> <run 目錄> [--strace]
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
exec /usr/bin/python3 "$(dirname "$0")/e2e_session_real.py" "$@"
