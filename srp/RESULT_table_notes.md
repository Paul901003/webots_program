# 報告兩張總體表 —— 分母 / 基準 / provenance / 排除項

產生者:`srp/gen_report_tables.py`(唯讀,所有數字當場從來源 CSV 重算)

## 表1 `RESULT_table_cluster_mixing.csv` — 語意分群混群程度

- **分母**:群 1725 個 / 實例 1313 個 / GT 物體 1276 個;純度類指標以 `n_labeled`(有 GT 標籤的遮罩數)加權。
- **基準**:舊資料集367場;SAM=mobilesamv2_fast;ROOT=srp_hull_semcluster_clip;SEM_THR=0.40;A-3 12視角;HIT_IOU=0.6;遮罩層;未排除GLOBAL_EXCLUDE
- **provenance**:data/eval/_diag/cluster_purity/*.csv (srp/stage4_probe/cluster_purity_eval.py)
- **量了什麼**:用 GT(modal IoU>0.5)給每張 SAM 遮罩貼 GT 物體標籤後評分群。**遮罩層,不是體素層。**
- **關鍵落差**:遮罩層混群率 123/1725 = 0.071,傳到實例層變 222/1313 = 0.169(分母不同)。
- ⚠ **未排除 GLOBAL_EXCLUDE**(skillet_lid / windex / colored_wood_blocks / dice)。
- ⚠ **舊資料集 367 場,不是平衡資料集**(nb/occb/stkb 共 4898 場);平衡資料集沒有此量測。

## 表2 `RESULT_table_hull_accuracy.csv` — hull 準度(recall@3D-IoU 0.5 / mIoU)

- **分母**:GT 物體 1273 個 / 364 場。
- **基準**:舊資料集364場(無n1);12視角;semcluster未經GNN/GBM合併;3D IoU Hungarian;未排除GLOBAL_EXCLUDE
- **provenance**:data/eval/mv2_eval_summary_iou0.5.csv
- **量了什麼**:預測 instance ↔ GT 物體以 3D IoU 做 Hungarian 最佳配對(`srp/stage2_instances/eval.py`)。`recall` = 配對 IoU ≥ 0.50 的 GT 數 / GT 總數;`precision` = 命中數 / 預測實例數;`mean_iou` = 配對 mIoU;`phantom` = 過檢實例數。
- `recall`/`precision`/`mean_iou` 是**場平均**;`recall_sum_ratio` 欄為總數比,兩者差 <0.01(已斷言)。
- ⚠ **未排除 GLOBAL_EXCLUDE**。
- ⚠ **舊資料集 364 場(無 n1),不是平衡資料集**;平衡資料集沒有任何 3D IoU 評估。
- ⚠ 這是 **semcluster 未經 GNN/GBM 合併**的結果。
- ⚠ **provenance 缺口**:來源彙總檔(2026-08-03)grep 全 repo 找不到產生腳本、per-scene 明細亦不存在 → **無法重建**,也無法確認各方法讀的是哪個 root、是否都已 `fill_solid.py` 填實心。欄位組與 `eval.py` 輸出完全相同是唯一佐證。
