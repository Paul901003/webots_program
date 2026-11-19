#!/bin/bash
# run_on_full.sh — on 全量（使用者 2026-11-17 確認；前後左右暫不評估）：
#   B. 預測場景圖 build_sg_pred_v5.py（logs/sg_full/todo_pred.txt，每 500 場一段）→ D. on 評估 on_rule_v5_solid.py --mode pred --all --out v5solid_pred_all
#   （GT＝放置紀錄，不需 GT 場景圖）。一次一支、ulimit -v 6 GB、失敗即停。master log：logs/sg_full/master_on.log
cd "$(dirname "$0")/.." || exit 1
M=logs/sg_full/master_on.log
run() { ( ulimit -v 6000000; "$@" ); }
split -l 500 -d -a 3 logs/sg_full/todo_pred.txt logs/sg_full/pred_
for f in logs/sg_full/pred_[0-9][0-9][0-9]; do
  run ./build_sg_pred_v5.py $(cat $f) > $f.log 2>&1; rc=$?
  echo "B $(basename $f) $(date +%T) rc=$rc $(grep -c 'nodes=' $f.log)" >> $M
  [ $rc -ne 0 ] && { echo "FAIL B $f" >> $M; exit 1; }
done
run ./on_rule_v5_solid.py --mode pred --all --out v5solid_pred_all > logs/sg_full/on_v5solid_pred_all.log 2>&1; rc=$?
echo "D on-eval $(date +%T) rc=$rc" >> $M
[ $rc -ne 0 ] && { echo "FAIL D" >> $M; exit 1; }
echo ALLDONE >> $M
