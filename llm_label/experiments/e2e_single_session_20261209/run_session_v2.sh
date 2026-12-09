#!/bin/bash
# run_session_v2.sh — e2e_session_v2.py 的啟動殼（★ 新檔 2026-12-09）：source ROS2 Jazzy＋ros2_ws 後執行。
# 用法：run_session_v2.sh <場> <key 前 10 碼> <run 目錄> [--strace] [--from-captures DIR]
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
exec /usr/bin/python3 "$(dirname "$0")/e2e_session_v2.py" "$@"
