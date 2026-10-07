#!/bin/bash
# run_geom3d_occb_nb.sh — 對 occb(1640 場)與 nb(1696 場)跑 eval_geom3d.py。
# ★ 新檔(2026-10-07)。stkb held-out 1268 場已跑完(見 RESULT_geom3d.md)。
#
# ⚠ 先講限制:occb 與 nb【沒有堆疊關係】(on 對 = 0),三個 root 的差異主要來自合併多寡,
#   幾何準度大部分反映 hull 本身,預期三個 root 的數字會比 stkb 接近。
#
# 每組三個 root(與 stkb 同結構):未合併基準 / 手工規則最佳 / GBM 最佳
# 前置已確認:hull.npz、vis_index_12v_v2.npz、captures_fast/multi_<組>/<場>/*_pose.json(12 個)、
#            labels/<...>/actual/annotations.json 皆存在。
# 每個 root 跑 --check-match:斷言與 match_eval_v2 的 找到/沒找到/過切 逐場相同。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_geom3d
mkdir -p "$LOG"
echo "===== geom3d occb+nb 開始 $(date '+%F %T') ====="
for G in occb nb; do
  SCF=srp/nk_lowel/scenes_$G.txt
  N=$(wc -l < $SCF)
  echo "######## $G($N 場) $(date +%T) ########"
  for R in srp_hull_divB_t0_${G}GBM30 srp_hull_divB_t60_${G}SP99 srp_hull_divB_t101_${G}GBM70; do
    echo "----- $R  $(date +%T) -----"
    HULL_ROOT_NAME=srp_hull_mv2_v12_am1 $PY srp/stage2_instances/eval_geom3d.py \
        --root "$R" --scenes "$SCF" --check-match >"$LOG/$R.log" 2>&1
    rc=$?
    echo "  exit=$rc"
    if [ "$rc" -ne 0 ]; then
      echo "  [FAIL] 看 $LOG/$R.log"; grep -E "Error|raise|Traceback|FAIL" -A2 "$LOG/$R.log" | head -10
    else
      grep -E "斷言 F|分母:|永遠看不到|^\| (2\.5|5\.0|10\.0|20\.0) \||^\| dP|^\| dQ|^\| 實測|量化下限|總耗時" "$LOG/$R.log"
    fi
  done
done
echo "===== occb+nb 全部完成 $(date '+%F %T') ====="
