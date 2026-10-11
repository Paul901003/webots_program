#!/bin/bash
# run_ladder45.sh — 五法比較表的下游:45 個 root(3 個機率來源 × 5 門檻 × 3 目錄)
#
# ★ 新檔(2026-10-11)。全部用新後綴,**不覆寫任何既有 root**。
#
# 要回答的問題:在合併決策這一步,「網路自己從 voxel 學的表示」有沒有贏「手工設計的特徵」?
#
# 三個機率來源(唯一變因 = 一條邊用什麼描述 + 門檻怎麼來):
#   SC11  GBM 11 欄(手工單對純量)     ← pair_score_gbm_scenecv.csv
#   SC19  GBM 19 欄(＋8 手工鄰域聚合)  ← pair_score_gbm_scenecv19.csv
#   GNL3  GNN lr 3e-4(voxel 點雲)      ← pair_score_gnn_lr3e4.csv
#
# ★ 三者協定對齊(這是選 scenecv 版 GBM 而不是 pooled 版的理由):
#   同一組 GroupKFold(5, groups=scene) fold、同一個 rng(seed*1000+fold) 按場景抽 10% 當驗證、
#   同一個母體 29091 對 / 4669 場。pooled 版 GBM 是 sklearn 逐【列】切驗證,
#   同場的邊會跨到驗證集 → 對 GBM 略有利,不可與 GNN 並列比較。
#
# 其餘全部固定:hull=srp_hull_mv2_v12_am1、src=srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、
#   遮罩=mobilesamv2_fast、12 視角 A-3、θ=1.01(守衛失效 → 純 union-find)、
#   場景母體 4604 場(stkb 1268 已排除 293 場 GBM 訓練集 / occb 1640 / nb 1696)、PROB_THR 0.5~0.9。
#
# ⚠ 不在本腳本內的兩法(已在磁碟,不涉及訓練,協定無關,直接沿用):
#   1 不合併 θ=0        : srp_hull_divB_t0_{FULL99,occbGBM30,nbGBM30}
#   2 手工規則 SPAN>0.99 θ=0.60 : srp_hull_divB_t60_{FULL99,occbSP99,nbSP99}
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_ladder45
HULL=srp_hull_mv2_v12_am1
PPS="50 60 70 80 90"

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

for SPEC in "SC11:pair_score_gbm_scenecv.csv" \
            "SC19:pair_score_gbm_scenecv19.csv" \
            "GNL3:pair_score_gnn_lr3e4.csv"; do
  T=${SPEC%%:*}; SRC=${SPEC#*:}
  echo "===== 來源 $SRC(後綴 $T)  $(date +%T) ====="
  $PY srp/stage2_instances/split_pooled_prob.py \
      --src "$SRC" --out-prefix "pair_score_$T" 2>&1 | tail -4 || exit 1
  for PP in $PPS; do
    echo "  --- PROB_THR=0.$PP  $(date +%T)"
    run_merge srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
              "_${T}$PP" "pair_score_${T}_stkb.csv" "0.$PP"
    run_merge srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
              "_occb${T}$PP" "pair_score_${T}_occb.csv" "0.$PP"
    run_merge srp_hull_semcluster_reNNfpSd_am1_nb srp/nk_lowel/scenes_nb.txt \
              "_nb${T}$PP" "pair_score_${T}_nb.csv" "0.$PP"
  done
  for PP in $PPS; do
    for R in "srp_hull_divB_t101_${T}$PP" "srp_hull_divB_t101_occb${T}$PP" \
             "srp_hull_divB_t101_nb${T}$PP"; do
      run_eval "$R"
    done
  done
done
echo "===== 45 個 root 全部完成 $(date +%T) ====="
