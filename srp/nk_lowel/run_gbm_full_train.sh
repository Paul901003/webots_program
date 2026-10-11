#!/bin/bash
# run_gbm_full_train.sh — 把 GBM 11 欄與 19 欄用【訓練完整】的樹數重跑,再跑下游。
#
# ★ 新檔(2026-10-11)。不覆寫任何既有 root(後綴 PLF / PL19F)、不覆寫既有機率檔(後綴 _full)。
#
# 為什麼:max_iter=300 是當初在 stkb 293 場(2171 對)上定的。在現在的 29091 對上【實測訓練不足】——
#   sklearn 的內建早停(early_stopping='auto',n>10000 自動開啟、內部切 10% 驗證、
#   連續 10 次不改善才停)在 max_iter=300 時【沒有觸發】:跑滿 300 棵,且最後 30 棵的
#   內部驗證分數仍 +0.00167 在進步;放寬到 1000 後它自己停在第 550 棵(最佳 @540),
#   驗證分數 -0.1128 → -0.1071。
#   GBM 是對照組,對照組沒訓練完就比,「GNN 贏」的結論站不住。
# ⚠ 這是修設置錯誤,不是調參:棵數由 sklearn 內部早停決定,不看測試分數。
#
# 門檻取 0.5~0.9(5 點),與 19 欄、GNN 一致,便於在同一區間插值比較。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_gbm_full
HULL=srp_hull_mv2_v12_am1
PPS="50 60 70 80 90"
MAXIT=2000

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

echo "===== [1] 重訓 11 欄(max_iter 上限 $MAXIT,交由 sklearn 內建早停)  $(date +%T) ====="
$PY srp/stage2_instances/gbm_pair_score_pooled.py --max-iter $MAXIT --out-tag _full \
    >"$LOG/train11.log" 2>&1
echo "  exit=$?"; grep -E "超參|實際棵數|V0 |Traceback|FAIL" "$LOG/train11.log" | head -5

echo "===== [2] 重訓 19 欄  $(date +%T) ====="
$PY srp/stage2_instances/gbm_pair_score_pooled19.py --max-iter $MAXIT --out-tag _full \
    >"$LOG/train19.log" 2>&1
echo "  exit=$?"; grep -E "超參|實際棵數|V0 |Traceback|FAIL" "$LOG/train19.log" | head -5

echo "===== [3] 拆三個目錄  $(date +%T) ====="
$PY srp/stage2_instances/split_pooled_prob.py --src pair_score_gbm_pooled_full.csv \
    --out-prefix pair_score_PLF   2>&1 | tail -4 || exit 1
$PY srp/stage2_instances/split_pooled_prob.py --src pair_score_gbm_pooled19_full.csv \
    --out-prefix pair_score_PL19F 2>&1 | tail -4 || exit 1

for M in PLF PL19F; do
  echo "===== [4-$M] 合併 5 個門檻 × 3 個目錄  $(date +%T) ====="
  for PP in $PPS; do
    V=0.$PP
    echo "  --- $M PROB_THR=$V  $(date +%T)"
    run_merge srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
              "_${M}$PP" "pair_score_${M}_stkb.csv" "$V"
    run_merge srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
              "_occb${M}$PP" "pair_score_${M}_occb.csv" "$V"
    run_merge srp_hull_semcluster_reNNfpSd_am1_nb srp/nk_lowel/scenes_nb.txt \
              "_nb${M}$PP" "pair_score_${M}_nb.csv" "$V"
  done
  echo "===== [5-$M] 評估 15 個 root  $(date +%T) ====="
  for PP in $PPS; do
    for R in "srp_hull_divB_t101_${M}$PP" "srp_hull_divB_t101_occb${M}$PP" "srp_hull_divB_t101_nb${M}$PP"; do
      run_eval "$R"
    done
  done
done
echo "===== GBM 完整訓練版全部完成 $(date +%T) ====="
