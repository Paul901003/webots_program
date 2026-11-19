#!/bin/bash
# v2 三組訓練設定比較（使用者 2026-11-18「好」）：A 對照 cosine 3e-4、B plateau(N=5) 3e-4、C cosine 1e-4＋裁剪 1.0；各 5-fold＋最終權重，早停 P=10 與全程最佳兩份
cd /home/cho/webots_program/srp/stage5_gnn
run() { echo "=== $1 $(date +%T)"; ./train_cv3.py "${@:2}" > "logs_train_full/$1.log" 2>&1 || { echo "FAIL $1"; exit 1; }; tail -1 "logs_train_full/$1.log"; }
run cv3_A_cv   --mode cv   --tag v2cv3_A --lr 3e-4 --sched cosine
run cv3_A_full --mode full --tag v2cv3_A --lr 3e-4 --sched cosine
run cv3_B_cv   --mode cv   --tag v2cv3_B --lr 3e-4 --sched plateau --plateau-patience 5
run cv3_B_full --mode full --tag v2cv3_B --lr 3e-4 --sched plateau --plateau-patience 5
run cv3_C_cv   --mode cv   --tag v2cv3_C --lr 1e-4 --sched cosine --clip 1.0
run cv3_C_full --mode full --tag v2cv3_C --lr 1e-4 --sched cosine --clip 1.0
echo ALLDONE
