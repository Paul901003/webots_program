#!/bin/bash
# 使用者 2026-11-18「1-4都做 照你建議」：等 D 完成 →（1）四組比較表＋圖 →（2）抖動診斷（A 設定 fold 0、40 epoch）→（3）A/B/C/D 各補 seed 1、2（只跑 5-fold，用於估計種子雜訊）
# 一次只跑一支。（4）損失函數比較要等（1）（3）結果決定排程後另排。
cd /home/cho/webots_program/srp/stage5_gnn
until grep -qE "ALLDONE_D|FAIL" logs_train_full/run_cv3_D_master.log; do sleep 30; done
grep -q FAIL logs_train_full/run_cv3_D_master.log && { echo "D 失敗，停止"; exit 1; }
echo "=== (1) compare $(date +%T)"; ./compare_cv3.py > logs_train_full/compare_ABCD.log 2>&1 && ./plot_cv3.py >> logs_train_full/compare_ABCD.log 2>&1 || { echo FAIL_1; exit 1; }
echo "=== (2) diag $(date +%T)"; ./diag_val_jitter.py --tag A_f0 --epochs 40 > logs_train_full/diag_A_f0.log 2>&1 || { echo FAIL_2; exit 1; }
for s in 1 2; do
  for g in A B C D; do
    case $g in A) A="--lr 3e-4 --sched cosine";; B) A="--lr 3e-4 --sched plateau --plateau-patience 5";; C) A="--lr 1e-4 --sched cosine --clip 1.0";; D) A="--lr 3e-4 --sched cosine --clip 1.0";; esac
    echo "=== (3) ${g} seed ${s} $(date +%T)"
    ./train_cv3.py --mode cv --tag v2cv3_${g}_s${s} --seed $s $A > logs_train_full/cv3_${g}_s${s}.log 2>&1 || { echo "FAIL_3 $g $s"; exit 1; }
    tail -1 logs_train_full/cv3_${g}_s${s}.log
  done
done
echo ALLDONE_Q
