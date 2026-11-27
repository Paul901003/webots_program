# 規格：MVS 標記 hull → 新語意分群 → GNN 重訓（2026-11-26 草稿，待使用者確認）

> 狀態：**未執行**。本檔只寫計畫；每一步開跑前先確認。不覆蓋任何既有 root／檔案，全部寫新 root。

## 0. 範圍與共同規則

- **場景**：平衡資料集 4,898 場 **扣掉** `srp/stage4_probe/unseen_exclude_gt5pct.txt` 的 546 場 → **4,352 場**
  （stkb 1,330、occb 1,636、nb 1,386）。這 546 場**不參與任何計算**：建 hull、分群、訓練、評估、下游任務一律不跑。
  另外 `train_cv4.py` 原本預設排除的 nb6_scene0111、nb6_scene0056 **都不在** 546 場名單內（已 grep 確認）；建議**沿用排除**（→ 實際 4,350 場，見 §8 待決 D1）。
- **視角**：A-3 `selected_view_names(12)`，所有步驟相同。
- **評估排除**：GLOBAL_EXCLUDE（skillet_lid／windex_bottle／colored_wood_blocks／dice）照既有評估程式處理，結果表顯著標註。
- **provenance**：每個新 root 的 npz/json 寫 `build_meta`（上游 root、參數、場景清單檔、排除名單檔、日期）。
- **檢查要斷言樣本數**：每步結束檢查「輸出場數 = 4,352（或沿用排除後 4,350）」，少一場就 raise，不靜默略過。
- **先小後大**：每一步先跑 20 場（stkb/occb/nb 各取前幾場）檢查，再跑全量。

## 1. Stage 1 hull 全量重建（用現行輸入）

- **為什麼**：現有 `srp_hull_mv2_v12_am1` 用的是 8 月的舊手臂剪影；`srp_arm_masks` 9/12、10/04 重產過，
  240 場抽查 12 場差 1–62 voxel（見 memory hull-rebuild-arm-mask-drift）。重建讓 hull 和下游用的剪影一致。
- **拿什麼**：`data/captures_fast`、`data/eval/mobilesamv2_fast`、`data/eval/srp_arm_masks`（現行版）。
- **做什麼**：`run_scene.py --num-views 12 --allow-miss 1`，其餘參數與現有 hull 相同（5 mm、BOX、table_z 0、outside_is_background=True），
  再跑 `add_surface_mask.py`。
- **輸出 root**：`srp_hull_mv2_v12_am1_r2611`（新名，不動舊的）。
- **一致性檢查**：與舊 hull 逐場比 voxel 差；預期只有剪影改過的視角造成的少量減少。任何「新 hull 比舊 hull 多」的場 → raise 查原因。

## 2. MVSAnywhere 全量（r640、固定深度範圍）

- **現況**：只有抽樣 240 場跑過（r640_dr 240 場、r1280_dr 20 場）。**還要跑約 4,112 場**。
- **拿什麼**：`data/captures_fast` 影像與位姿；深度範圍由 §1 新 hull 的 bbox 角點 ±0.05 m 逐視角定（現行 `--depth-range hullbbox`）。
- **做什麼**：`run_mvsanywhere.py <場>... --res r640 --depth-range hullbbox --no-ply`。
- **存法**：使用者已同意存檔；改存 **float16 壓縮**（現行存 float32 .npy，需加一個 opt-in 選項，不改預設）。
- **時間估計**：240 場實測 r640 約 3.8 s/場 → 4,112 場約 **4.3 小時**（先前講的 17 小時是 r1280 的估計，作廢）。
- **一致性檢查**：已跑過的 240 場不重跑；跑新場前先抽 2 場重跑，與舊輸出比對是否逐像素相同（之前驗過輸出是決定性的）。

## 3. MVS 標記 hull 表面

- **做什麼**：`mvs_confirm_hull.py --neigh 0 --mvsa r640_dr`，讀 §1 新 hull、§2 深度：表面 voxel 有 ≥2 個視角的 MVS 點支持即「標記」。
- **輸出 root**：`srp_hull_mvsconfirm0_r640_dr_am1_r2611`。
- **檢查**：build_meta 的 hull_root 必須等於 §1 的 root（分群程式已會 raise）。

## 4. 新語意分群（MVS 標記版 + 新小碎塊規則）

- **基底**：`voxel_sem_cluster_reassign_soliddrop_mvsmark.py`（只讓標記過的 voxel 投票）。
- **改動（使用者已同意）**：小於 MIN_VOX=50 的連通塊：
  - 現行：併進 26 鄰接、**任何語意群**的大實例（相鄰最多者）；沒有相鄰大實例就丟掉。
  - 新規則：只併進 26 鄰接且**同一語意群**的大實例；找不到就**自成一個實例**，不丟。
  - 做法：另開新檔 `voxel_sem_cluster_reassign_soliddrop_mvsmark_keepsmall.py`（或加 opt-in env `SMALL_RULE=samegroup_keep`，預設不變）。
- **其餘參數**：同現行 c4 上游（donut、debias、sem_thr 0.4、footprint 投票、實心遮擋、DROP_ARM=1）。
- **輸出 root**：三組各一：`srp_hull_semclusterMK_am1_r2611_{stkb,occb,nb}`。
- **先驗證（20 場以上）**：照之前 240 場的比較方式，看
  ① 真實 voxel 有沒有被刪（最優先）② 混群比例 ③ 鬼影比例 ④ 漏掉的物體數（現行 9→15 的那幾個有沒有回來）。

## 5. 訓練標籤（pair 的 y）

- **現行**：`build_pair_features.py` 的 y 來自 `diag_nest_signal.obj_of_groups`（群在 12 視角的遮罩 IoU 取最大的 GT 物體）。
- **選項**（見 §8 待決 D2）：
  - (a) 沿用現行 2D 遮罩 IoU；
  - (b) **改用 3D GT-bbox 長框標籤多數決**：群內 voxel 在 `srp_hull_gtbboxgrow_am1` 標籤中最多的物體（排除 overlap/boundary 標籤）。
    ⚠ GT-bbox 標籤是在**舊 hull** 上建的，§1 重建後要**在新 hull 上重建** GT-bbox 標籤（`gt_bbox_grow_labels.py`，新 root `srp_hull_gtbboxgrow_am1_r2611`）。
- **輸出**：新的 `pair_feats_pooled_r2611.csv`（不覆蓋 `pair_feats_pooled.csv`）。

## 6. 邊快取 + 訓練

- `build_edge_dataset.py`：hull 改讀 §1、labels 改讀 §4（需加 env 讓輸入 root 可設，預設不變），新快取目錄 `gnn_edge_cache_r2611`。
- `train_cv4.py --mode cv --tag r2611_pbn_lr1e4 --lr 1e-4 --sched plateau --precise-bn --loss bce`，
  `--exclude` 傳完整排除清單（546 場 + nb6_scene0111 + nb6_scene0056），資料來源改讀 r2611 的 csv／快取（需加參數，預設不變）。
- 其餘超參數同 c4（dim 128、layers 2、batch-scenes 16、folds 5、val-frac 0.1、seed 0、es-patience 10、epochs 100）。

## 7. 合併 + 評估 + 下游

- `merge_gbm_guard.py`：`PAIR_SCORE=pair_score_gnn_r2611_pbn_lr1e4_<es|best>.csv`、`PROB_THR=0.90`、`THETAS=1.01`，
  OUT_SUFFIX `_r2611`。
- 評估：`match_eval_v2.py`（找到／沒找到／過切／沒分開）＋ per-object 四分法（largest_correct／fragment／leak／unassigned）。
- **比較對照組**：現行 c4（`srp_hull_divB_t101_c4pbnlr1e490` 等三組），**但只在同一批 4,350 場上比**，
  分母兩邊相同；並標明 hull 不同（舊剪影 vs 新剪影）。
- 下游：交給 arm session 用 `lift_cases_for_gnn.json` 80 題驗夾取（題目若落在 546 場內 → 剔除並回報剔了幾題）。

## 8. 待使用者決定

- **D1**：nb6_scene0111、nb6_scene0056 繼續排除？（使用者 11-17 決定排除；兩場都不在 546 場名單內）**使用者 11-26 決定：繼續排除。**
- **D2**：訓練標籤用 (a) 2D 遮罩 IoU 還是 (b) 3D GT-bbox 多數決？**使用者 11-26：暫緩，先看 §4 小碎塊規則改完後的混群程度再討論。**（原建議 (b)：2D 遮罩正是混群的來源，
  使用者已否決「只看遮罩」的標籤法；GT-bbox 標籤使用者親自設計並目視確認過。）
- **D3**：§4 先驗證後，若「不刪真實 voxel」或「混群」比現行差，是否停下討論再往下？**使用者 11-26 決定：停下。**

## 9. 時間（估計，待實測）

| 步驟 | 估計 | 依據 |
|---|---|---|
| §1 hull 重建 | 未量 | 需先跑 20 場量 |
| §2 MVS 4,112 場 | 約 4.3 小時 | 240 場實測 3.8 s/場 |
| §3 標記 | 未量 | 需先跑 20 場量 |
| §4 分群 | 未量 | 需先跑 20 場量 |
| §5–§6 特徵／快取／5-fold 訓練 | 未量 | c4 當時的 log 可查 |
