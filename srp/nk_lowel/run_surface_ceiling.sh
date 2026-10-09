#!/bin/bash
# run_surface_ceiling.sh — (B) 實例參照值全量,三組各一次(參照值與 root 無關)。
# ★ 新檔(2026-10-10)。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_ceiling; mkdir -p "$LOG"
echo "===== (B) 參照值全量 開始 $(date '+%F %T') ====="
for Gp in stkb occb nb; do
  echo "----- $Gp  $(date +%T) -----"
  HULL_ROOT_NAME=srp_hull_mv2_v12_am1 $PY srp/stage2_instances/eval_surface_ceiling.py \
      --group "$Gp" >"$LOG/$Gp.log" 2>&1
  rc=$?; echo "  exit=$rc"
  if [ "$rc" -ne 0 ]; then grep -E "Error|raise|Traceback|FAIL" -A2 "$LOG/$Gp.log" | head -8
  else grep -E "^分母:|^排除項:|^★|^\| (Recall@|Precision@|SQ|RQ|PQ)|總耗時" "$LOG/$Gp.log"; fi
done
echo "===== (B) 參照值全部完成 $(date '+%F %T') ====="
