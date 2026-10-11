#!/bin/bash
# run_gnn_epochs.sh — GNN 最小版:掃 epoch 數(10/30/60),看 OOF AUC 收不收斂。
# ★ 新檔。每組輸出獨立的機率檔與 meta,不互相覆蓋。
# 其餘超參固定:dim=128、layers=2、lr=1e-3(cosine)、batch_scenes=16、seed=0、5-fold GroupKFold。
# 成本依煙霧測試(5 fold × 2 epoch = 0.7 分)推算:10+30+60 = 100 epoch 約 35 分。
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_gnn; mkdir -p "$LOG"
for EP in 10 30 60; do
  echo "===== epochs=$EP  $(date +%T) ====="
  $PY srp/stage5_gnn/train.py --epochs $EP >"$LOG/train_ep$EP.log" 2>&1
  echo "  exit=$?"
  grep -E "參數量|OOF AUC|診斷|FAIL|Traceback" "$LOG/train_ep$EP.log" | head -5
  cp srp/stage2_instances/pair_score_gnn.csv  "srp/stage2_instances/pair_score_gnn_ep$EP.csv"
  cp srp/stage5_gnn/train_meta.json           "srp/stage5_gnn/train_meta_ep$EP.json"
done
echo "===== epoch 掃描完成 $(date +%T) ====="
