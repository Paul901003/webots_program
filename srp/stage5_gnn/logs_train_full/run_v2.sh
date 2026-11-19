#!/bin/bash
# model_v2（邊特徵配對修正）重訓：5-fold（同 lr3e4 參數）→ 全資料（使用者 2026-11-17「好」）
cd /home/cho/webots_program/srp/stage5_gnn
./train_v2.py --epochs 100 --lr 3e-4 --dim 128 --layers 2 --folds 5 --batch-scenes 16 --seed 0 --val-frac 0.1 --sched cosine --patience 0 --tag lr3e4_v2 --curve-out loss_curve_lr3e4_v2 > logs_train_full/lr3e4_v2.log 2>&1 || { echo FAIL_CV; exit 1; }
./train_full_v2.py --tag lr3e4_full_v2 --ref-tag lr3e4_v2 > logs_train_full/lr3e4_full_v2.log 2>&1 || { echo FAIL_FULL; exit 1; }
echo ALLDONE
