#!/bin/bash
# run_geom3d_full.sh — 跑 eval_geom3d.py 的全量(stkb held-out 1268 場 × 3 個 root)。
# ★ 新檔(2026-10-06)。試點 50 場已驗證:三個 root 的斷言 F 皆 50/50 場通過。
# 指標:逐物體 precision/recall/F @tau(T&T 定義的逐物體延伸)+ 逐物體 RMSE + 量化下限。
#       ★不算 3D IoU(殼對實心不相容,理由見 eval_geom3d.py 檔首)。
#       ★找到率/過切/沒分開由既有的 match_eval_v2 回答,本腳本不重複。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_geom3d
mkdir -p "$LOG"
SCF=srp/nk_lowel/scenes_stkb_heldout1268.txt
N=$(wc -l < $SCF)
echo "===== geom3d 全量($N 場 × 3 root)開始 $(date '+%F %T') ====="
for R in srp_hull_divB_t0_FULL99 srp_hull_divB_t60_FULL99 srp_hull_divB_t101_GBMtest70; do
  echo "----- $R  $(date +%T) -----"
  HULL_ROOT_NAME=srp_hull_mv2_v12_am1 $PY srp/stage2_instances/eval_geom3d.py \
      --root "$R" --scenes "$SCF" --check-match >"$LOG/$R.log" 2>&1
  rc=$?
  echo "  exit=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "  [FAIL] 看 $LOG/$R.log"; grep -E "Error|raise|Traceback" -A2 "$LOG/$R.log" | head -8
  else
    grep -E "斷言 F|分母:|^\| (2\.5|5\.0|10\.0|20\.0) \||^\| 代表群|量化下限|總耗時" "$LOG/$R.log"
  fi
done
echo "===== 全部完成 $(date '+%F %T') ====="
