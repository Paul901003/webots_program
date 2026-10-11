#!/bin/bash
# run_ladder294.sh — 把 common294 的 294 場補進方法 3/4/5,讓 stkb 評估回到全量 1562 場。
#
# ★ 新檔(2026-10-11)。**不動任何既有 root**:294 場寫進全新後綴 `X` 的 root,
#   既有的 1268 場 root(SC1150 等 15 個)原封不動,其 perscene CSV 也不重算。
#
# 為什麼:common294 原本是開發期的調參母體(手工規則的 SPAN_THR/θ 在上面挑),
#   評估時被排掉。使用者要求不排除 → 五個方法都報 stkb 全量 1562 場。
#   方法 1、2 的 root 本來就有 1562 場,不需補跑;只有方法 3/4/5 的 root 是 1268 場。
#
# ⚠ 方法 1、2 的門檻是在這 294 場上挑的,加回來後數字會偏好看(報告抬頭要寫)。
#
# 其餘一切與 run_ladder45.sh 相同:hull=srp_hull_mv2_v12_am1、
#   src=srp_hull_semcluster_reNNfpSd_am1_stkb、θ=1.01、PROB_THR 0.5~0.9、12 視角。
# 機率來源不變(pair_score_{SC11,SC19,GNL3}_stkb.csv,本就涵蓋全部 1560 場)。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_ladder294
HULL=srp_hull_mv2_v12_am1
S294=srp/nk_lowel/scenes_common294.txt

for T in SC11 SC19 GNL3; do
  echo "===== $T  $(date +%T) ====="
  for PP in 50 60 70 80 90; do
    R="srp_hull_divB_t101_${T}${PP}X"
    echo "  --- PROB_THR=0.$PP → $R  $(date +%T)"
    env OUT_SUFFIX="_${T}${PP}X" BASE_ROOT=srp_hull_semcluster_reNNfpSd_am1_stkb \
        HULL_ROOT_NAME="$HULL" MV2_ROOT=mobilesamv2_fast \
        CAPTURES_ROOT="$PWD/data/captures_fast" SAM_ROOT="$PWD/data/eval/mobilesamv2_fast" \
        PROB_THR="0.$PP" THETAS=1.01 PAIR_SCORE="pair_score_${T}_stkb.csv" \
      $PY srp/stage2_instances/merge_gbm_guard.py $(cat "$S294") \
        >"$LOG/merge_${T}${PP}X.log" 2>&1
    echo "      merge exit=$?  [fail]=$(grep -c '^\[fail\]' "$LOG/merge_${T}${PP}X.log")  場數=$(ls -d data/eval/$R/*_scene* 2>/dev/null | wc -l)"
    env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
        --inst-root "$R" --hull-root "$HULL" >"$LOG/eval_$R.log" 2>&1
    row=$(grep '^| all |' "$LOG/eval_$R.log" || true)
    [ -z "$row" ] && echo "      [FAIL] eval $R" || echo "      [ok] $row"
  done
done
echo "===== 15 個補充 root 完成 $(date +%T) ====="
