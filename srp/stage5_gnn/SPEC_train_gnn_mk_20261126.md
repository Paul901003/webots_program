# 規格：用「MVS 標記 + 保留小碎塊」語意分群訓練原本的 GNN（2026-11-26，使用者已確認 Q1/Q2）

> 取代 `SPEC_retrain_mvsmark_20261126.md` 的 §1（不重建 hull）與 §4（分群版本已定）。未執行。不覆蓋任何既有檔／root。
> 使用者 11-26：「先用 mvs＋小碎片的 hull 訓練原本的 gnn」；hull／clipidx「用舊的就好」。

## 0. 共同

- 場景：4,898 − `srp/stage4_probe/unseen_exclude_gt5pct.txt` 546 場 − nb6_scene0111、nb6_scene0056 = **4,350 場**
  （stkb 1,330、occb 1,636、nb 1,384）。這 548 場不參與任何步驟。
- hull：**舊的** `srp_hull_mv2_v12_am1`（不重建；已知 240 場抽查 12 場因手臂剪影重產差 1–62 voxel，見 memory hull-rebuild-arm-mask-drift）。
- 每步先跑 20 場檢查再全量；每步結束斷言輸出場數；任何不一致 raise。
- 要改的既有程式一律加 **opt-in 參數／env，預設行為不變**（build_edge_dataset、train.py、run_mvsanywhere、mvs_confirm_hull）。

## 1. MVSAnywhere（剩 4,110 場）

- `run_mvsanywhere.py <場>... --res r640 --depth-range hullbbox --no-ply`，在 `/home/cho/.venvs/mvsa`。
- **磁碟限制（2026-11-26 實測）**：剩 43 GB。現行存 float32 每場 14.7 MB → 4,110 場約 60 GB，**放不下**。
  → 加 opt-in `--save-f16`：存 `depth_<視角>.npz`（float16、壓縮）。先跑 1 場量實際大小再估總量。
  （待決 Q2：若仍太大，改成「跑完 MVS 當場算標記、不存深度」。）
- 時間：240 場實測 3.8 s/場 → 約 4.3 小時。
- 檢查：抽 2 場已跑過的重跑比對（之前驗過輸出決定性）；float16 與 float32 的標記結果逐 voxel 比對（2 場），不同就停。

## 2. MVS 標記

- `mvs_confirm_hull.py --neigh 0 --mvsa r640_dr`（加讀 float16 npz 的 opt-in），輸出加進既有 root `srp_hull_mvsconfirm0_r640_dr_am1`
  （同參數、只多新場景，不改已有 240 場）。

## 3. 語意分群（MVS 標記 + 保留小碎塊）

- `voxel_sem_cluster_reassign_soliddrop_mvsmark_keepsmall.py`，env 同 240 場那次（HULL/SAM/CAPTURES/ARM/MVS_MARK_ROOT），
  輸出加進 `srp_hull_semclusterMKks_r640_am1_{stkb,occb,nb}`。
- 實測 6 s/場；3 組平行跑。

## 4. 候選邊與訓練標籤（原本的做法）

- `diag_nest_signal.py --inst-root srp_hull_semclusterMKks_r640_am1_{g} --hull-root srp_hull_mv2_v12_am1 --scenes <該組場景清單> --tag mk_{g}`
  → `diag_nest_signal_mk_{g}_pairs.csv`（新檔名，不覆蓋）。
- 標籤 y = 原本的 `obj_of_groups`（群在 12 視角遮罩 IoU 最大的 GT 物體；相同 → 該併）。**不改標籤法**（待決 Q1）。
- 新小程式組成 `pair_feats_mk.csv`（scene, group, gid_x, gid_y, y, n_pairs_scene）；GNN 只用這幾欄，不算 11/19 手工特徵。
- 規模估計（240 場 26 鄰接群對，待以實際候選邊確認）：原本每場 5.6–7.5 對 → 新版 31.6–53.7 對，**約 6–7 倍**，全量約 18 萬對。

## 5. 邊快取 + 訓練

- `build_edge_dataset.py`：加 opt-in env（分群 root、pair csv、輸出快取目錄）→ `data/eval/gnn_edge_cache_mk/`。
- `train.py` 的 CACHE／PAIRS 加 env 覆寫（預設不變）；
  `train_cv4.py --mode cv --tag mk_pbn_lr1e4 --lr 1e-4 --sched plateau --precise-bn --loss bce`，其餘同 c4。
- 時間：c4 是 29,074 對 / 2,671 秒；對數 6–7 倍 → **估計 4–6 小時**（未實測）。

## 6. 合併 + 評估

- `merge_gbm_guard.py`：BASE_ROOT = 新分群、PAIR_SCORE = 新 OOF、PROB_THR 0.90、THETAS 1.01、OUT_SUFFIX `_mk`。
- `match_eval_v2.py`（找到／沒找到／過切／沒分開）＋ per-object 四分法；與現行 c4 在**同 4,350 場**比。
- 之後交 arm session 用 `lift_cases_for_gnn.json` 80 題（落在 548 場內的題剔除並回報題數）。

## 7. 待決

- **Q1 標籤**：**使用者 11-26 決定：改用 3D GT-bbox 多數決**（依據 RESULT_compare_pair_labels.md：兩法差異集中在 <50 voxel 小群）。群內長框標籤 1..N 都沒有（只有 0／重疊／邊界）的群 → 相關邊不算進損失；推論與後續任務照常（推論時無 GT，分不出）。嚴重混群的邊先不排除。
  ⚠ 新版有大量 <50 voxel 的小群，2D 遮罩 IoU 對小群可能不準（待驗證假設）。
- **Q2 深度存法**：**float16 壓縮存檔**（3 場實測每場 1.1–1.2 MB、最大誤差 0.49 mm → 4,110 場約 5 GB）。
