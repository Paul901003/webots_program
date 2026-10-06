#!/bin/bash
# run_gbm_step6.sh — 用 stkb 訓練的 GBM 預測某組(nb/occb)每個候選對的機率。
#
# ★ 新檔(2026-10-04)。run_nb_occb.sh 內建的步驟 6 會失敗:它只設一個全域 BASE_ROOT,
#   但訓練配對屬 stkb 場景、測試配對屬 nb/occb 場景,兩者的語意分群 root 不同
#   → FileNotFoundError。gbm_pair_score_heldout.py 已加 --train-base-root/--test-base-root,
#   本腳本用新參數呼叫它。
#
# 輸入:srp/stage2_instances/diag_nest_signal_{base,<組>}_pairs.csv(欄 scene,gid_x,gid_y,same_obj)
#       data/eval/srp_hull_semcluster_reNNfpSd_am1_{stkb,<組>}/<場>/instances.npz 的 labels
#       data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz 的 occupancy
#       data/eval/mobilesamv2_fast 遮罩、data/captures_fast 位姿
# 輸出:srp/stage2_instances/pair_score_gbm_<組>.csv(scene,gid_x,gid_y,same_obj,prob)
# 用法:./run_gbm_step6.sh <nb|occb>
set -u
cd /home/cho/webots_program
G="${1:?需要 nb 或 occb}"
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_nbocc
echo "===== $G 步驟6:GBM 預測(stkb 訓練 → $G 測試)$(date '+%F %T') ====="
env HULL_ROOT_NAME=srp_hull_mv2_v12_am1 \
    BASE_ROOT=srp_hull_semcluster_reNNfpSd_am1_stkb \
    MV2_ROOT=mobilesamv2_fast CAPTURES_ROOT=$PWD/data/captures_fast \
    SAM_ROOT=$PWD/data/eval/mobilesamv2_fast \
  $PY srp/stage2_instances/gbm_pair_score_heldout.py \
    --train-pairs diag_nest_signal_base_pairs.csv \
    --train-base-root srp_hull_semcluster_reNNfpSd_am1_stkb \
    --test-pairs  diag_nest_signal_${G}_pairs.csv \
    --test-base-root srp_hull_semcluster_reNNfpSd_am1_${G} \
    --out pair_score_gbm_${G}.csv 2>&1 | tee "$LOG/${G}_6b_gbm.log"
rc=${PIPESTATUS[0]}
echo "  exit=$rc"
if [ "$rc" -ne 0 ]; then echo "  [FAIL] 步驟6 失敗,不往下跑"; exit 1; fi
N=$(($(wc -l < srp/stage2_instances/pair_score_gbm_${G}.csv)-1))
echo "  ✓ pair_score_gbm_${G}.csv = $N 對"
echo "===== 接著跑步驟7 ====="
exec srp/nk_lowel/run_gbm_step7.sh "$G"
