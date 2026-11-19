#!/bin/bash
# 第 4 組 D：cosine 3e-4＋梯度裁剪 1.0（只比 A 多裁剪，用來拆開 C 的兩個變因；使用者 2026-11-18「加D」）。等 run_cv3.sh 結束才開始（一次只跑一支）。
cd /home/cho/webots_program/srp/stage5_gnn
M=logs_train_full/run_cv3_master.log
until grep -qE "ALLDONE|FAIL" $M 2>/dev/null; do sleep 30; done
grep -q FAIL $M && { echo "前面三組失敗，D 不跑"; exit 1; }
run() { echo "=== $1 $(date +%T)"; ./train_cv3.py "${@:2}" > "logs_train_full/$1.log" 2>&1 || { echo "FAIL $1"; exit 1; }; tail -1 "logs_train_full/$1.log"; }
run cv3_D_cv   --mode cv   --tag v2cv3_D --lr 3e-4 --sched cosine --clip 1.0
run cv3_D_full --mode full --tag v2cv3_D --lr 3e-4 --sched cosine --clip 1.0
echo ALLDONE_D
