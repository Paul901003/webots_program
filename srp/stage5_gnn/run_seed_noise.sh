#!/bin/bash
# run_seed_noise.sh — 量「同一設定換 seed 的雜訊」有多大(★ 新檔 2026-10-11)
# 為什麼:要用 12 組 fold-0 掃描的「最低驗證 loss」排序設定,前提是【設定間差異 > seed 雜訊】。
#   第一版掃描的 6 組範圍是 0.0699~0.1036;若換 seed 的擴散就有這麼大,那張表不能用來排序。
# 做法:baseline G1,固定切分(rng(0)),只換 --seed(= 權重初始化 + 批次順序 + x/y 交換),
#   100 epoch、確定性演算法開啟(預設),跑 3 個 seed。完全不碰測試集。
set -u
cd /home/cho/webots_program
for S in 0 1 2; do
  echo "===== seed=$S  $(date +%H:%M:%S) ====="
  srp/stage5_gnn/diag_sweep_gnn2.py --only G1 --epochs 100 --seed "$S" \
      --out seednoise_s"$S" 2>&1 | tail -6
  echo "  exit=$?"
done
echo "===== 全部完成 $(date +%H:%M:%S) ====="
