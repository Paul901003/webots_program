#!/bin/bash
# run_eval_surface.sh — eval_surface.py 全量:3 組 × 3 方法。
# ★ 新檔(2026-10-09)。(A) 幾何(T&T 雙向最近鄰)+ (B) 實例(PanSt3R 最近鄰標籤傳遞),
#   各算「全部表面」與「可見表面」兩版,並報可見佔比。不報 AP(需信心分數)。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_surface; mkdir -p "$LOG"
echo "===== eval_surface 全量 開始 $(date '+%F %T') ====="
run() {  # $1=root  $2=場景清單
  echo "----- $1  $(date +%T) -----"
  HULL_ROOT_NAME=srp_hull_mv2_v12_am1 $PY srp/stage2_instances/eval_surface.py \
      --root "$1" --scenes "$2" >"$LOG/$1.log" 2>&1
  rc=$?; echo "  exit=$rc"
  if [ "$rc" -ne 0 ]; then grep -E "Error|raise|Traceback|FAIL" -A2 "$LOG/$1.log" | head -8
  else grep -E "^分母:|^排除項:|^★ 可見佔比|^\| (2\.5|5\.0|10\.0|20\.0) \||^\| (Accuracy|Completeness|Recall@|Precision@|SQ|RQ|PQ)|總耗時" "$LOG/$1.log"; fi
}
S=srp/nk_lowel/scenes_stkb_heldout1268.txt
O=srp/nk_lowel/scenes_occb.txt
N=srp/nk_lowel/scenes_nb.txt
run srp_hull_divB_t0_FULL99       $S
run srp_hull_divB_t60_FULL99      $S
run srp_hull_divB_t101_GBMtest70  $S
run srp_hull_divB_t0_occbGBM30    $O
run srp_hull_divB_t60_occbSP99    $O
run srp_hull_divB_t101_occbGBM70  $O
run srp_hull_divB_t0_nbGBM30      $N
run srp_hull_divB_t60_nbSP99      $N
run srp_hull_divB_t101_nbGBM70    $N
echo "===== eval_surface 全部完成 $(date '+%F %T') ====="
