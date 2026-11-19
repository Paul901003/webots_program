#!/bin/bash
# 學習率比較（使用者 2026-11-18「好」）：B 的設定（plateau N=5），lr 1e-3 與 1e-4，各 5-fold（3e-4 已有＝v2cv3_B）；以 5 fold 配對比較
cd /home/cho/webots_program/srp/stage5_gnn
for lr in 1e-3 1e-4; do
  t=v2cv3_B_lr${lr/-/}; echo "=== $t $(date +%T)"
  ./train_cv3.py --mode cv --tag $t --lr $lr --sched plateau --plateau-patience 5 > logs_train_full/cv3_${t}.log 2>&1 || { echo "FAIL $t"; exit 1; }
  tail -1 logs_train_full/cv3_${t}.log
done
echo ALLDONE_LR
