#!/bin/bash
# run_demo_real.sh — webots_demo_real.py 的啟動殼（★ 新檔 2026-12-14，SPEC_R6b_session_real.md §4）：source ROS2 Jazzy＋ros2_ws 後執行。
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
exec /usr/bin/python3 "$(dirname "$0")/webots_demo_real.py" "$@"
