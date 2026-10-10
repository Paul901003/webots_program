#!/bin/bash
# run_nb19_merge.sh — 19 欄鄰域特徵:19 欄(11 單對 + 8 鄰域)的模型 vs C1 的 11 欄模型,
#   量端到端「找到率 / 過切/物體 / 沒分開率」。
#
# ★ 新檔(2026-10-10)。不改任何既有腳本、不覆寫任何既有 root(新後綴 PL19)。
#
# 唯一變因:特徵從 11 欄變 19 欄。其餘逐項與 C1 相同 ——
#   hull=srp_hull_mv2_v12_am1、src=srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、
#   遮罩=mobilesamv2_fast、12 視角 A-3、θ=1.01(守衛失效)、
#   場景母體 4604 場(stkb 已排除 293 場訓練集)、5-fold GroupKFold OOF、無加權(V0)。
#
# 依據:RESULT_feat_ablation_neighbor.md —— 26920 對母體上 11→19 欄配對 AUC
#   0.9752→0.9827(+0.0075,按場 bootstrap 2000 次 95% CI [+0.0054,+0.0097],不含 0)。
#
# 門檻只掃 0.5~0.9(5 個):實測 0.3→0.5 只移動 376 條邊(全部邊的 1.3%),
#   且 C1 兩條曲線要比較的過切/物體 重疊區間(0.066~0.111)從 0.5 起即涵蓋。
#   若跑完發現重疊不足,再補 0.3/0.4。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_nb19
HULL=srp_hull_mv2_v12_am1
PPS="50 60 70 80 90"
mkdir -p "$LOG"

run_merge() {   # $1=BASE_ROOT $2=場景清單 $3=OUT_SUFFIX $4=PAIR_SCORE $5=PROB_THR
  env OUT_SUFFIX="$3" BASE_ROOT="$1" HULL_ROOT_NAME="$HULL" MV2_ROOT=mobilesamv2_fast \
      CAPTURES_ROOT="$PWD/data/captures_fast" SAM_ROOT="$PWD/data/eval/mobilesamv2_fast" \
      PROB_THR="$5" THETAS=1.01 PAIR_SCORE="$4" \
    $PY srp/stage2_instances/merge_gbm_guard.py $(cat "$2") >"$LOG/merge_$3_$5.log" 2>&1
  echo "    exit=$?  [fail]=$(grep -c '^\[fail\]' "$LOG/merge_$3_$5.log")"
  grep -E 'Traceback|Error|raise' "$LOG/merge_$3_$5.log" | head -2
}

run_eval() {    # $1=inst-root
  env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py \
      --inst-root "$1" --hull-root "$HULL" >"$LOG/eval_$1.log" 2>&1
  local rc=$?; local row; row=$(grep '^| all |' "$LOG/eval_$1.log" || true)
  if [ -z "$row" ]; then echo "    [FAIL] $1  exit=$rc(無 all 列)"; else echo "    [ok] $1  $row"; fi
}

echo "===== [1] 建 19 欄特徵表  $(date +%T) ====="
$PY srp/stage2_instances/build_pair_features_nb.py 2>&1 | tail -6 || exit 1

echo "===== [2] 訓練 19 欄模型(5-fold OOF,只跑 V0)  $(date +%T) ====="
$PY srp/stage2_instances/gbm_pair_score_pooled19.py >"$LOG/train19.log" 2>&1
echo "  exit=$?"
grep -E "讀入|允許缺值|V0 |全體|Traceback|FAIL" "$LOG/train19.log" | head -8

echo "===== [3] 拆三個目錄(prefix=pair_score_pl19)  $(date +%T) ====="
$PY srp/stage2_instances/split_pooled_prob.py \
    --src pair_score_gbm_pooled19.csv --out-prefix pair_score_pl19 2>&1 | tail -5 || exit 1

echo "===== [4] 合併 5 個門檻 × 3 個目錄,θ=1.01  $(date +%T) ====="
for PP in $PPS; do
  V=0.$PP
  echo "  --- PROB_THR=$V  $(date +%T)"
  run_merge srp_hull_semcluster_reNNfpSd_am1_stkb srp/nk_lowel/scenes_stkb_heldout1268.txt \
            "_PL19$PP" pair_score_pl19_stkb.csv "$V"
  run_merge srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt \
            "_occbPL19$PP" pair_score_pl19_occb.csv "$V"
  run_merge srp_hull_semcluster_reNNfpSd_am1_nb srp/nk_lowel/scenes_nb.txt \
            "_nbPL19$PP" pair_score_pl19_nb.csv "$V"
done

echo "===== [5] 評估 15 個 root  $(date +%T) ====="
for PP in $PPS; do
  for R in "srp_hull_divB_t101_PL19$PP" "srp_hull_divB_t101_occbPL19$PP" "srp_hull_divB_t101_nbPL19$PP"; do
    run_eval "$R"
  done
done

echo "===== 19 欄版全部完成 $(date +%T) ====="
