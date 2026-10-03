#!/bin/bash
# run_nodonut_ab.sh — donut on/off 的 A/B(步驟 3)。★新檔,不動既有 root。
# 假設:semcluster 的過切來自 donut(父遮罩含子遮罩被挖洞)。
# 關聯證據:srp/stage2_instances/RESULT_diag_donut_oversplit.md(過切群來源遮罩 89.8% 是子遮罩 vs 代表群 61.0%)
# 本腳本做因果 A/B:同 hull / 同遮罩 / 同 sem_thr,min_vox,投票,reassign,只差有無 donut。
# ⚠ 絕不設 FORCE_FEAT=1(會覆寫 clip_donut_feats.npy,使既有 donut root 無法重現)。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
SCENES=$(cat srp/nk_lowel/scenes_common294.txt)
NODONUT=srp_hull_semcluster_reNNfpSd_am1_stkb_nodonut
LOG=srp/nk_lowel/logs_nodonut

echo "===== [1] v2 語意分群(donut off),294 場  $(date +%T) ====="
env VOTE=footprint DROP_ARM=1 \
    SAM_ROOT=$PWD/data/eval/mobilesamv2_fast HULL_ROOT=$PWD/data/eval/srp_hull_mv2_v12_am1 \
    CAPTURES_ROOT=$PWD/data/captures_fast ARM_MASK_ROOT=$PWD/data/eval/srp_arm_masks \
    OUT_ROOT=$NODONUT \
    $PY srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop_v2.py $SCENES \
        --n-views 12 --sem-thr 0.4 >"$LOG/semcluster_v2.log" 2>&1
echo "  產出場數: $(ls -d data/eval/$NODONUT/*_scene*/ 2>/dev/null | wc -l) / 294"
echo "  Traceback 數: $(grep -c Traceback "$LOG/semcluster_v2.log")"

echo "===== [2] 評估未合併的 nodonut  $(date +%T) ====="
$PY srp/stage2_instances/match_eval_v2.py --inst-root $NODONUT \
    --hull-root srp_hull_mv2_v12_am1 >"$LOG/eval_nodonut.log" 2>&1 \
  && grep '^| all |' "$LOG/eval_nodonut.log" || echo "  [FAIL]"

echo "===== [3] div 合併 7 個 θ  $(date +%T) ====="
env OUT_SUFFIX="_SW_base_nodonut" BASE_ROOT="$NODONUT" HULL_ROOT_NAME="srp_hull_mv2_v12_am1" \
    MV2_ROOT="mobilesamv2_fast" THETAS=0.2,0.3,0.4,0.5,0.6,0.7,0.8 \
    SAM_ROOT=$PWD/data/eval/mobilesamv2_fast CAPTURES_ROOT=$PWD/data/captures_fast \
    $PY srp/stage2_instances/merge_div_guard.py $SCENES >"$LOG/merge.log" 2>&1
echo "  [fail] 行數: $(grep -c '^\[fail\]' "$LOG/merge.log")"
grep '^\[fail\]' "$LOG/merge.log" | head -3

echo "===== [4] 評估 7 個 divB  $(date +%T) ====="
for T in 20 30 40 50 60 70 80; do
  env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
      --inst-root "srp_hull_divB_t${T}_SW_base_nodonut" --hull-root srp_hull_mv2_v12_am1 \
      >"$LOG/eval_t$T.log" 2>&1 \
    && echo "  [ok] t$T  $(grep '^| all |' "$LOG/eval_t$T.log")" || echo "  [FAIL] t$T"
done
echo "===== 全部完成 $(date +%T) ====="
