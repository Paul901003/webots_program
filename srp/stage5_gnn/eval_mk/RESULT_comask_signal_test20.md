# 共同遮罩重疊訊號的分離力(Voronoi 候選邊,OOF 無關、純訊號)

- 產生:`srp/stage5_gnn/eval_mk/diag_comask_signal.py`,2026-11-28T00:54:38;20 場、2203 條邊;耗時 0.5 分;逐邊 `comask_edges_test20.csv`。
- w_i = max_m min(|P_u∩m|/|P_u|, |P_v∩m|/|P_v|)(**我改寫的定義,不是 SAM-guided Graph Cut 原式**);P = z-buffer 最前像素;只計共同可見視角。
- AUC:正例 = 該併(y=1)、負例 = 不該併(y=0);AUC 越接近 1 越能分;n_cv=0 的邊沒有 w,AUC 只算 n_cv≥1。

| 組 | 子集 | 邊(y∈{0,1}) | 該併 | 不該併 | n_cv=0 的邊 | AUC w 平均 | AUC w 最小 | AUC CLIP cosine(同一批邊) |
|---|---|---|---|---|---|---|---|---|
| stkb | 全部邊 | 1313 | 1151 | 162 | 50 | 0.6362 | 0.5882 | 0.6654 |
| stkb | 碎片直接邊 | 34 | 33 | 1 | 2 | 0.5484 | 0.6129 | 0.0323 |
| occb | 全部邊 | 431 | 431 | 0 | 23 | nan | nan | nan |
| occb | 碎片直接邊 | 0 | 0 | 0 | 0 | nan | nan | nan |
| nb | 全部邊 | 459 | 459 | 0 | 13 | nan | nan | nan |
| nb | 碎片直接邊 | 0 | 0 | 0 | 0 | nan | nan | nan |
