# 合併後的碎塊為什麼沒併進主體(new_occ_s0)

- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_cause.py new_occ_s0 srp_hull_semclusterMVSSe2_r640f16_am1 srp_hull_divB_t101_mvssoccL5s0p9 gnn_graph_mvssurf_occ pair_score_v4mvssoccL5s0_pbn_lr1e4`,2026-11-29T02:56:24;4,350 場;物體 = GT 網格歸屬多數決。

| 組 | 碎塊 | 沒有直接邊:圖上到不了主體 | 沒有直接邊:但圖上連得到(≥2 跳) | 有直接邊 | 有直接邊:最大分數≤0.9 | 有直接邊:最大分數>0.9(異常) | 有直接邊:其中有標籤1(該併) | 有直接邊:沒有標籤1(訓練標籤說不該併/無物體) | 碎塊真實 voxel 中位 | 碎塊真實 voxel = 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| stkb | 1376 | 6 | 50 | 1320 | 1320 | 0 | 1065 | 255 | 2 | 0 |
| occb | 61 | 11 | 0 | 50 | 50 | 0 | 50 | 0 | 3 | 0 |
| nb | 77 | 24 | 0 | 53 | 53 | 0 | 53 | 0 | 2 | 0 |
