#!/bin/bash
# run_session_r8h.sh — e2e_session_r8h.py 的啟動殼（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §7.15）：＝run_session_r8g.sh，只換主程式。在容器內執行。
# 用法：run_session_r8h.sh '<REAL_HOME_DEG json>' <場> <inp run> <run 目錄> --task-spec <spec.json> --llm-ready <檔>
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
export REAL_HOME_DEG="$1"; shift
exec /usr/bin/python3 "$(dirname "$0")/e2e_session_r8h.py" "$@"
