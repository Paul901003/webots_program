#!/bin/bash
# run_session_r8c.sh — e2e_session_r8c.py 的啟動殼（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §1.3）：＝run_session_r8b.sh，差別：第 1 個參數＝REAL_HOME_DEG（JSON 6 角度），export 給整條鏈。
# 用法：run_session_r8c.sh '<REAL_HOME_DEG json>' <場> <inp run> <run 目錄> --task-spec <spec.json> --llm-ready <檔>
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
export REAL_HOME_DEG="$1"; shift
exec /usr/bin/python3 "$(dirname "$0")/e2e_session_r8c.py" "$@"
