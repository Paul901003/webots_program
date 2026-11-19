#!/bin/bash
# run_inst_eval_cv4.sh — 訓練方法比較改用實例層級評估（使用者 2026-11-18 同意規格）。
# ★ 新檔。照 srp/nk_lowel/run_ladder45.sh 的同一條鏈，只換機率來源；全部新後綴 _c4*，不覆寫任何既有 root/檔案。
# 6 組機率（OOF、早停權重）：
#   c4lr1e4 = pair_score_gnn_v2cv3_B_lr1e4_es.csv   lr1e-4 BCE 無pBN
#   c4lr3e4 = pair_score_gnn_v2cv3_B_es.csv         lr3e-4 BCE 無pBN
#   c4lr1e3 = pair_score_gnn_v2cv3_B_lr1e3_es.csv   lr1e-3 BCE 無pBN
#   c4pbn   = pair_score_gnn_v2cv4_pbn_es.csv       lr1e-3 BCE＋pBN
#   c4abce  = pair_score_gnn_v2cv4_abce_es.csv      lr1e-3 α加權BCE＋pBN
#   c4focal = pair_score_gnn_v2cv4_focal_es.csv     lr1e-3 focal＋pBN
# 固定：hull=srp_hull_mv2_v12_am1、src=srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、遮罩 mobilesamv2_fast、
#   12 視角 A-3、θ=1.01、PROB_THR 0.5~0.9、評估 match_eval_v2.py。
# 場景：stkb 全量 1562（nk_lowel/scenes_stkb1562.txt）、occb 1640、nb 1694（排除 nb6_scene0111、nb6_scene0056 → scenes_nb_excl2.txt）。
# 用法：./run_inst_eval_cv4.sh test   （c4lr3e4、p=0.9、stkb 前 20 場，量時間＋流程檢查）
#       ./run_inst_eval_cv4.sh one    （c4lr3e4、p=0.9、三組全量，量時間）
#       ./run_inst_eval_cv4.sh full   （6 組 × 5 門檻 × 3 組）
set -u
MODE=${1:?test|one|full}
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
G5=srp/stage5_gnn
LOG=$G5/logs_inst_eval_cv4; mkdir -p "$LOG"
HULL=srp_hull_mv2_v12_am1
declare -A SRC=([c4lr1e4]=pair_score_gnn_v2cv3_B_lr1e4_es.csv [c4lr3e4]=pair_score_gnn_v2cv3_B_es.csv
                [c4lr1e3]=pair_score_gnn_v2cv3_B_lr1e3_es.csv [c4pbn]=pair_score_gnn_v2cv4_pbn_es.csv
                [c4abce]=pair_score_gnn_v2cv4_abce_es.csv [c4focal]=pair_score_gnn_v2cv4_focal_es.csv)

split() {  # $1=tag：拆成三組（已存在就不重拆，避免 split_pooled_prob 靜默覆寫）
  if [ -f srp/stage2_instances/pair_score_$1_stkb.csv ]; then echo "  拆分檔已存在：$1"; return; fi
  $PY srp/stage2_instances/split_pooled_prob.py --src "${SRC[$1]}" --out-prefix "pair_score_$1" 2>&1 | tail -4
  [ -f srp/stage2_instances/pair_score_$1_stkb.csv ] || { echo "[FAIL] split $1"; exit 1; }
}
run_merge() {   # $1=BASE_ROOT $2=場景清單 $3=OUT_SUFFIX $4=PAIR_SCORE $5=PROB_THR
  local out=data/eval/srp_hull_divB_t101$3
  if [ -e "$out" ]; then echo "[FAIL] $out 已存在，不覆寫"; exit 1; fi
  local t0=$(date +%s)
  env OUT_SUFFIX="$3" BASE_ROOT="$1" HULL_ROOT_NAME="$HULL" MV2_ROOT=mobilesamv2_fast \
      CAPTURES_ROOT="$PWD/data/captures_fast" SAM_ROOT="$PWD/data/eval/mobilesamv2_fast" \
      PROB_THR="$5" THETAS=1.01 PAIR_SCORE="$4" \
    $PY srp/stage2_instances/merge_gbm_guard.py $(cat "$2") >"$LOG/merge$3_$5.log" 2>&1
  local rc=$? nf; nf=$(grep -c '^\[fail\]' "$LOG/merge$3_$5.log")
  local nw; nw=$(ls "$out" 2>/dev/null | wc -l); local ne; ne=$(wc -l < "$2")
  echo "    merge$3 p$5 exit=$rc [fail]=$nf 寫出 $nw/$ne 場 $(( $(date +%s)-t0 ))s"
  if [ $rc -ne 0 ] || [ "$nf" -ne 0 ] || [ "$nw" -ne "$ne" ]; then echo "[FAIL] merge$3"; exit 1; fi
}
run_eval() {
  local t0=$(date +%s)
  env MV2_ROOT=mobilesamv2_fast $PY srp/stage2_instances/match_eval_v2.py --inst-root "$1" --hull-root "$HULL" >"$LOG/eval_$1.log" 2>&1
  local rc=$?; local row; row=$(grep '^| all |' "$LOG/eval_$1.log" || true)
  if [ -z "$row" ]; then echo "    [FAIL] eval $1 exit=$rc"; exit 1; fi
  echo "    [ok] $1 $(( $(date +%s)-t0 ))s  $row"
}
one_set() {  # $1=輸出tag $2=PP $3=stkb清單 $4=是否跑 occb/nb $5=機率tag(預設=$1)
  local P=${5:-$1}
  run_merge srp_hull_semcluster_reNNfpSd_am1_stkb "$3" "_$1$2" "pair_score_${P}_stkb.csv" "0.$2"
  run_eval "srp_hull_divB_t101_$1$2"
  if [ "$4" = 1 ]; then
    run_merge srp_hull_semcluster_reNNfpSd_am1_occb srp/nk_lowel/scenes_occb.txt "_occb$1$2" "pair_score_${P}_occb.csv" "0.$2"
    run_eval "srp_hull_divB_t101_occb$1$2"
    run_merge srp_hull_semcluster_reNNfpSd_am1_nb $G5/scenes_nb_excl2.txt "_nb$1$2" "pair_score_${P}_nb.csv" "0.$2"
    run_eval "srp_hull_divB_t101_nb$1$2"
  fi
}
echo "===== $MODE start $(date '+%F %T') ====="
case $MODE in
  test) split c4lr3e4; one_set c4lr3e4TEST 90 $G5/scenes_stkb_test20.txt 0 c4lr3e4 ;;
  one)  split c4lr3e4; one_set c4lr3e4 90 srp/nk_lowel/scenes_stkb1562.txt 1 ;;
  full) for T in c4lr1e4 c4lr3e4 c4lr1e3 c4pbn c4abce c4focal; do
          split $T
          for PP in 50 60 70 80 90; do
            [ -e data/eval/srp_hull_divB_t101_nb${T}$PP ] && { echo "  略過已完成 $T $PP"; continue; }
            echo "  --- $T p0.$PP $(date +%T)"; one_set $T $PP srp/nk_lowel/scenes_stkb1562.txt 1
          done
        done ;;
esac
echo "ALLDONE_$MODE $(date '+%F %T')"
