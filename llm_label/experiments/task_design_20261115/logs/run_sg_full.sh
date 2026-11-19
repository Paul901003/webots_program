#!/bin/bash
# run_sg_full.sh — §16 全量（使用者 2026-11-17 確認）：A. GT 場景圖補齊（build_sg_gt_balanced.py，每 40 場一個新程序，因該檔每場不 gc、每場約增 60–80 MB）
#   → B. 預測場景圖（build_sg_pred_v5.py，每 500 場一段）→ C. 評估（eval_sg_pred.py --all --out v5_all）。
# 一次只跑一支、每支 ulimit -v 6 GB；任一段失敗即停。清單 logs/sg_full/todo_{gt,pred}.txt（已存在的場景不重建）。master log：logs/sg_full/master.log
cd "$(dirname "$0")/.." || exit 1
M=logs/sg_full/master.log
run() { ( ulimit -v 6000000; "$@" ); }
split -l 40 -d -a 3 logs/sg_full/todo_gt.txt logs/sg_full/gt_
for f in logs/sg_full/gt_[0-9][0-9][0-9]; do
  run ./build_sg_gt_balanced.py $(cat $f) > $f.log 2>&1; rc=$?
  echo "A $(basename $f) $(date +%T) rc=$rc $(grep -c 'nodes=' $f.log)" >> $M
  [ $rc -ne 0 ] && { echo "FAIL A $f" >> $M; exit 1; }
done
split -l 500 -d -a 3 logs/sg_full/todo_pred.txt logs/sg_full/pred_
for f in logs/sg_full/pred_[0-9][0-9][0-9]; do
  run ./build_sg_pred_v5.py $(cat $f) > $f.log 2>&1; rc=$?
  echo "B $(basename $f) $(date +%T) rc=$rc $(grep -c 'nodes=' $f.log)" >> $M
  [ $rc -ne 0 ] && { echo "FAIL B $f" >> $M; exit 1; }
done
run ./eval_sg_pred.py --all --out v5_all > logs/sg_full/eval_v5_all.log 2>&1; rc=$?
echo "C eval $(date +%T) rc=$rc" >> $M
[ $rc -ne 0 ] && { echo "FAIL C" >> $M; exit 1; }
echo ALLDONE >> $M
