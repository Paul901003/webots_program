#!/bin/bash
# run_sg_v2_full.sh — §16.9 全量（使用者 2026-11-17 確認）：A. GT 場景圖 v2（build_sg_gt_v2.py，每 200 場一個新程序；每場 gc）
#   → B. 預測場景圖 v6a（build_sg_pred_v6a.py，每 500 場）→ C. 評估 eval_sg_pred.py --all（pred v6a vs GT v2）。
# 一次一支、ulimit -v 6 GB、失敗即停。master：logs/sg_v2/master.log
cd "$(dirname "$0")/.." || exit 1
M=logs/sg_v2/master.log
run() { ( ulimit -v 6000000; "$@" ); }
split -l 200 -d -a 3 logs/sg_v2/todo_gt.txt logs/sg_v2/gt_
for f in logs/sg_v2/gt_[0-9][0-9][0-9]; do
  run ./build_sg_gt_v2.py $(cat $f) > $f.log 2>&1; rc=$?
  echo "A $(basename $f) $(date +%T) rc=$rc $(grep -c 'nodes=' $f.log)" >> $M
  [ $rc -ne 0 ] && { echo "FAIL A $f" >> $M; exit 1; }
done
split -l 500 -d -a 3 logs/sg_v2/todo_pred.txt logs/sg_v2/pred_
for f in logs/sg_v2/pred_[0-9][0-9][0-9]; do
  run ./build_sg_pred_v6a.py $(cat $f) > $f.log 2>&1; rc=$?
  echo "B $(basename $f) $(date +%T) rc=$rc $(grep -c 'nodes=' $f.log)" >> $M
  [ $rc -ne 0 ] && { echo "FAIL B $f" >> $M; exit 1; }
done
run ./eval_sg_pred.py --all --out v6a_sv_all --pred-root llm_label_sg_pred_gnl390_v6a --gt-root llm_label_sg_gt_v2 > logs/sg_v2/eval.log 2>&1; rc=$?
echo "C eval $(date +%T) rc=$rc" >> $M
[ $rc -ne 0 ] && { echo "FAIL C" >> $M; exit 1; }
echo ALLDONE >> $M
