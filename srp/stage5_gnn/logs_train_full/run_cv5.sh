#!/bin/bash
# run_cv5.sh — 基準（plateau／lr 1e-4／precise BN／BCE＝v2cv4_pbn_lr1e4）的單一變因補跑（使用者 2026-11-18 同意）：
#   排程 cosine、排程固定 lr、正規化 LayerNorm（ln 無 pBN）。每組 5-fold → p=0.9 實例評估。一次一支。
cd /home/cho/webots_program/srp/stage5_gnn
ulimit -v 40000000
run() {  # $1=train tag $2=inst tag 其餘=train 參數
  local T=$1 I=$2; shift 2
  echo "== $T train start $(date '+%F %T')"
  ./train_cv5.py --mode cv --tag $T --lr 1e-4 "$@" > logs_train_full/$T.log 2>&1 || { echo "FAIL train $T"; exit 1; }
  ./run_inst_eval_cv5.sh full $I || { echo "FAIL inst $I"; exit 1; }
}
run v2cv5_cos_pbn_lr1e4   c5cos   --sched cosine --precise-bn
run v2cv5_const_pbn_lr1e4 c5const --sched const  --precise-bn
run v2cv5_ln_lr1e4        c5ln    --sched plateau --norm ln
echo "ALLDONE_CV5 $(date '+%F %T')"
