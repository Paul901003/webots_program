#!/bin/bash
# wait_go.sh — 等旗標檔出現才 exec 後面的指令（★ 新檔 2026-12-09，SPEC_stage4_runtime_flow.md）。
# 用途：move_group 在流程一開始就由 run_with_move_group_range.sh 啟動，規劃程式等感知做完（旗標）才開始；指令結束時 move_group 照原腳本關閉。
# 旗標內容若是 ABORT 就直接結束（rc 3），讓 move_group 照樣被關。用法：wait_go.sh <旗標檔> <指令...>
F=${1:?旗標檔}; shift
while [ ! -e "$F" ]; do sleep 0.1; done
grep -q ABORT "$F" && { echo "wait_go：收到 ABORT"; exit 3; }
echo "wait_go：開始 $(date '+%T.%N')"
exec "$@"
