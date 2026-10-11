#!/bin/bash
# run_gnn_sched.sh — 比三種學習率排程,★ 三個都【跑滿 60 epoch,不早停】。
# ★ 判讀用【各 fold 的最佳驗證損失】,不碰測試分數 —— 選配置的過程不得使用測試集。
#    (對照:先前「固定 30 epoch」那個 OOF 0.9928 是看著測試 OOF 挑的,屬樂觀偏誤。)
# 使用者指示(2026-10-10):「都直接跑滿觀察訓練和驗證曲線 再跑測試」。
# 不早停的理由:早停會讓三條曲線在不同 epoch 截斷,看不到完整形狀也無法互比。
#   早停要不要用、patience 設多少,等看完三條曲線再決定。
# 三種:
#   cosine  T_max = --epochs = 60(論文設定;★ 不可讓 --epochs 超過 T_max,否則學習率會爬回去)
#   const   固定 1e-3,與早停完全不耦合
#   plateau ReduceLROnPlateau(驗證損失 10 個 epoch 不降就 ×0.5),與早停同一套訊號
# 其餘固定:AdamW lr=1e-3、dim=128、layers=2、batch_scenes=16、seed=0、5-fold GroupKFold、val_frac=0.1
set -u
cd /home/cho/webots_program
PY=/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
LOG=srp/nk_lowel/logs_gnn
for S in cosine const plateau; do
  echo "===== sched=$S  $(date +%T) ====="
  $PY srp/stage5_gnn/train.py --epochs 60 --val-frac 0.1 --patience 0 \
      --sched "$S" --tag "$S" --curve-out "loss_curve_$S" >"$LOG/train_sched_$S.log" 2>&1
  echo "  exit=$?"
  grep -E "早停 @|早停選中|OOF AUC|batch 累積|FAIL|Traceback" "$LOG/train_sched_$S.log" | tail -8
  cp srp/stage2_instances/pair_score_gnn.csv "srp/stage2_instances/pair_score_gnn_$S.csv"
done
echo "===== 三種排程比較完成 $(date +%T) ====="
