#!/bin/bash
# run_session.sh — e2e_session.py 的啟動殼：source ROS2 Jazzy＋ros2_ws 後執行（★ 新檔 2026-12-09）。用法：run_session.sh <場> <key 前 10 碼> <run 目錄> [--strace]
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
exec /usr/bin/python3 "$(dirname "$0")/e2e_session.py" "$@"
