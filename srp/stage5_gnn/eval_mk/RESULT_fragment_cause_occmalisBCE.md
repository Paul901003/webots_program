# 合併後的碎塊為什麼沒併進主體(occmalisBCE)

- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_cause.py occmalisBCE srp_hull_semclusterMVSSe2_r640f16_am1 srp_hull_divB_t101_occmalisBCEp9 gnn_graph_mvssurf_occ pair_score_occmalisBCE_pbn_lr1e4`,2026-11-29T09:34:16;4,350 場;物體 = GT 網格歸屬多數決。

| 組 | 碎塊 | 沒有直接邊:圖上到不了主體 | 沒有直接邊:但圖上連得到(≥2 跳) | 有直接邊 | 有直接邊:最大分數≤0.9 | 有直接邊:最大分數>0.9(異常) | 有直接邊:其中有標籤1(該併) | 有直接邊:沒有標籤1(訓練標籤說不該併/無物體) | 碎塊真實 voxel 中位 | 碎塊真實 voxel = 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| stkb | 2321 | 6 | 100 | 2215 | 2215 | 0 | 1750 | 465 | 2 | 0 |
| occb | 76 | 11 | 2 | 63 | 63 | 0 | 63 | 0 | 4 | 0 |
| nb | 72 | 24 | 0 | 48 | 48 | 0 | 48 | 0 | 5 | 0 |
