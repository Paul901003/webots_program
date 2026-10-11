#!/bin/bash
# run_gnn_downstream.sh — 三種學習率排程的 GNN 機率,各自跑下游合併 + 物體層級評估。
#
# ★ 新檔(2026-10-10)。不覆寫任何既有 root(後綴 GNNCOS / GNNCON / GNNPLA)。
#
# 為什麼三組一起跑而不挑一個:三者的【邊層級】OOF AUC 只差 0.0033
# (cosine 0.9920 / plateau 0.9915 / const 0.9887),而驗證集(374 場)分不出誰好
# —— 驗證損失與驗證 AUC 兩個準則給的排名都與測試不一致。
# 所以不挑,三組並列,把【物體層級】的散布當作 GNN 端到端能力的不確定度估計。
# ⚠ 不得用本結果回頭挑排程 —— 那是拿測試集選超參。
#
# 唯一變因:配對機率的來源。其餘逐項與 11 欄 / 19 欄那兩次相同:
#   hull=srp_hull_mv2_v12_am1、src=srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、
#   遮罩=mobilesamv2_fast、12 視角 A-3、θ=1.01(守衛失效)、
#   場景母體 4604 場(stkb 已排除 293 場訓練集)、PROB_THR 掃 0.5~0.9。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_gnn_ds
HULL=srp_hull_mv2_v12_am1
PPS="50 60 70 80 90"
declare -A TAG=( [cosine]=GNNCOS [const]=GNNCON [plateau]=GNNPLA )

run_merge() {   # $1=BASE_ROOT $2=場景清單 $3=OUT_SUFFIX $4=PAIR_SCORE $5=PROB_THR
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

for S in cosine const plateau; do
  T=${TAG[$S]}
  echo "===== 排程 $S(後綴 $T)  $(date +%T) ====="
  $PY srp/stage2_instances/split_pooled_prob.py \
      --src "pair_score_gnn_$S.csv" --out-prefix "pair_score_$T" 2>&1 | tail -4 || exit 1
  for PP in $PPS; do
    V=0.$PP
    echo "  --- PROB_THR=$V  $(date +%T)"
    run_merge srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
              "_${T}$PP" "pair_score_${T}_stkb.csv" "$V"
    run_merge srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
              "_occb${T}$PP" "pair_score_${T}_occb.csv" "$V"
    run_merge srp_hull_semcluster_reNNfpSd_am1_nb srp/nk_lowel/scenes_nb.txt \
              "_nb${T}$PP" "pair_score_${T}_nb.csv" "$V"
  done
  for PP in $PPS; do
    for R in "srp_hull_divB_t101_${T}$PP" "srp_hull_divB_t101_occb${T}$PP" "srp_hull_divB_t101_nb${T}$PP"; do
      run_eval "$R"
    done
  done
done
echo "===== GNN 下游全部完成 $(date +%T) ====="
