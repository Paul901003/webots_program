#!/bin/bash
# run_g3_seeds.sh — 確認 G3(lr 3e-4, batch 16)的 0.0621 不是運氣(★ 新檔 2026-10-11)
# 為什麼:12 組掃描裡只有 G3 掉出 baseline 的 seed 區間 [0.0742, 0.0827],但 G3 只跑過 seed 0,
#   而噪音尺度本身也只有 n=2。跑 G3 的 seed 1 / seed 2,看三點是否都低於該區間。
# 切分固定 rng(0)(不吃 --seed)→ 三個 seed 的訓練/驗證場完全相同;測試場不載入。
set -u
cd /home/cho/webots_program
for S in 1 2; do
  echo "===== G3 seed=$S  $(date +%H:%M:%S) ====="
  srp/stage5_gnn/diag_sweep_gnn2.py --only G3 --epochs 100 --seed "$S" --out g3_s"$S" 2>&1 \
    | grep -v "index_reduce\|out = out.index_reduce" | tail -6
  echo "  exit=$?"
done
echo "===== 完成 $(date +%H:%M:%S) ====="
