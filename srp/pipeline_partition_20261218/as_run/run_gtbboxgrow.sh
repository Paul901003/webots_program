#!/bin/bash
# 新 hull 上重建 GT 長框(2026-12-18 使用者同意規格):4 支同時、每 50 場重開程式(防記憶體累積)。
cd /home/cho/webots_program
L=data/eval/srp_formal_logs/gtbboxgrow_bgonly
xargs -n 50 -P 4 sh -c '/usr/bin/time -f "BATCH maxrss_kb %M wall %e" srp/stage4_probe/gt_bbox_grow_labels_bgonly.py "$@"' _ < $L/todo.txt > $L/full.log 2>&1
echo "EXIT $?" >> $L/full.log
