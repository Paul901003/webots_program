#!/bin/bash
# run_pbn_lr3e5.sh — lr3e-5＋precise BN＋BCE（plateau N=5）5-fold → p=0.9 實例評估（使用者 2026-11-18 同意）。一次一支。
cd /home/cho/webots_program/srp/stage5_gnn
ulimit -v 40000000
echo "train start $(date '+%F %T')"
./train_cv4.py --mode cv --tag v2cv4_pbn_lr3e5 --lr 3e-5 --sched plateau --precise-bn > logs_train_full/cv4_pbn_lr3e5.log 2>&1 || { echo "FAIL train"; exit 1; }
echo "train done $(date '+%F %T')"
./run_inst_eval_pbnlr3e5.sh full || { echo "FAIL inst"; exit 1; }
echo "ALLDONE_PBN_LR3E5 $(date '+%F %T')"
