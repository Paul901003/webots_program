#!/bin/bash
# run_scenecv_downstream.sh — 與 GNN 同切分的 GBM(11 欄 / 19 欄)跑下游合併 + 物體層級評估。
# ★ 新檔(2026-10-11)。後綴 SCV / SCV19,不覆寫任何既有 root。
# 機率來自 gbm_scenecv.py:外層 GroupKFold(5, groups=scene) 與 GNN 同一組 fold;
#   內層按【場景】切 10% 驗證(rng(seed*1000+fold),與 train.py:182-186 一字相同,
#   實測選中的驗證場數與 GNN 逐 fold 相同);樹數由該驗證集的 loss 最低點決定
#   (11 欄 525~775 棵、19 欄 600~975 棵)。
# 其餘與所有其他方法相同:hull=srp_hull_mv2_v12_am1、
#   src=srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、遮罩=mobilesamv2_fast、
#   12 視角 A-3、θ=1.01、場景母體 4604 場、PROB_THR 掃 0.5~0.9。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_scenecv
HULL=srp_hull_mv2_v12_am1
PPS="50 60 70 80 90"

run_merge() {
  env OUT_SUFFIX="$3" BASE_ROOT="$1" HULL_ROOT_NAME="$HULL" MV2_ROOT=mobilesamv2_fast \
      CAPTURES_ROOT="$PWD/data/captures_fast" SAM_ROOT="$PWD/data/eval/mobilesamv2_fast" \
      PROB_THR="$5" THETAS=1.01 PAIR_SCORE="$4" \
    $PY srp/stage2_instances/merge_gbm_guard.py $(cat "$2") >"$LOG/merge_$3_$5.log" 2>&1
  echo "      exit=$?  [fail]=$(grep -c '^\[fail\]' "$LOG/merge_$3_$5.log")"
  grep -E 'Traceback|Error|raise' "$LOG/merge_$3_$5.log" | head -2
}
run_eval() {
  env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
      --inst-root "$1" --hull-root "$HULL" >"$LOG/eval_$1.log" 2>&1
  local rc=$?; local row; row=$(grep '^| all |' "$LOG/eval_$1.log" || true)
  if [ -z "$row" ]; then echo "      [FAIL] $1  exit=$rc"; else echo "      [ok] $1  $row"; fi
}

echo "===== [1] 拆三個目錄  $(date +%T) ====="
$PY srp/stage2_instances/split_pooled_prob.py --src pair_score_gbm_scenecv.csv \
    --out-prefix pair_score_SCV   2>&1 | tail -4 || exit 1
$PY srp/stage2_instances/split_pooled_prob.py --src pair_score_gbm_scenecv19.csv \
    --out-prefix pair_score_SCV19 2>&1 | tail -4 || exit 1

for M in SCV SCV19; do
  echo "===== [2-$M] 合併 5 門檻 × 3 目錄  $(date +%T) ====="
  for PP in $PPS; do
    echo "  --- $M PROB_THR=0.$PP  $(date +%T)"
    run_merge srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
              "_${M}$PP" "pair_score_${M}_stkb.csv" "0.$PP"
    run_merge srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
              "_occb${M}$PP" "pair_score_${M}_occb.csv" "0.$PP"
    run_merge srp_hull_semcluster_reNNfpSd_am1_nb srp/nk_lowel/scenes_nb.txt \
              "_nb${M}$PP" "pair_score_${M}_nb.csv" "0.$PP"
  done
  echo "===== [3-$M] 評估 15 個 root  $(date +%T) ====="
  for PP in $PPS; do
    for R in "srp_hull_divB_t101_${M}$PP" "srp_hull_divB_t101_occb${M}$PP" "srp_hull_divB_t101_nb${M}$PP"; do
      run_eval "$R"
    done
  done
done
echo "===== 同切分 GBM 下游全部完成 $(date +%T) ====="
