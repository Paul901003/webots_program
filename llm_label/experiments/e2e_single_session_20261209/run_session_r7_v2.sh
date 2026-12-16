#!/bin/bash
# run_session_r7_v2.sh — e2e_session_r7_v2.py 的啟動殼（★ 新檔 2026-12-15，SPEC_R7_one_command.md §16）：＝run_session_real.sh，只換主程式。在容器內執行。
# 用法：run_session_r7.sh <場> <inp run> <run 目錄> --instruction "Put the <A> on the <B>."
source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
export PYENV_VERSION=system
exec /usr/bin/python3 "$(dirname "$0")/e2e_session_r7_v2.py" "$@"
