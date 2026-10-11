# seednoise_s0 — GNN 超參篩選(fold 0,100 epoch,seed 0)

產生:2026-10-11T09:04:11  腳本:`srp/stage5_gnn/diag_sweep_gnn2.py`
快取:`data/eval/gnn_edge_cache`  邊清單:`srp/stage2_instances/pair_feats_pooled.csv`

母體 29091 對 / 4669 場(正 24643 / 負 4448);
fold 0 訓練 3361 場、驗證 374 場;**測試場完全未使用**。
LR_T_MAX = 100(餘弦退火長度,常數)。裝置 cuda。 seed = 0(只影響初始化與批次順序,切分固定 rng(0))。 確定性演算法 = True。

baseline(G1)= lr 0.001、batch 16、sched cosine、dim 128、norm bn、dropout 0.0、clip 0.0

欄位定義:**最低驗證 loss** = 該設定 100 個 epoch 裡驗證 BCE 的最小值(分母 = 驗證場的全部邊);
**@ep** = 取到最小值的 epoch;**該點訓練 loss** = 同一個 epoch 的訓練 BCE;
**train/val 比** = 該點訓練 loss ÷ 驗證 loss(**越小 = 訓練集被記得越死**);
**spike** = 整條曲線中 val_loss[t] > 2×val_loss[t−1] 的次數(定義沿用第一版);
**負類 recall@0.5** = 驗證集上 y=0(不同物體)被判為「不合併」的比例 = 1 − 誤併率。

| 代號 | 設定 | 最低驗證 loss | @ep | 該點訓練 loss | train/val 比 | spike(>2倍) | 該點驗證 AUC | 該點負類 recall@0.5 | 參數量 M | 耗時 |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | baseline lr1e-3 b16 | **0.0827** | 20 | 0.0688 | 0.83 | **4** | 0.9906 | 0.9104 | 2.29 | 478s |

⚠ 只有 fold 0 → 用來篩掉明顯壞的設定,不定案;選定後需全 5 fold 確認。
⚠ 選 checkpoint 的準則只有驗證 loss;AUC 與負類 recall 只是記錄欄位。
