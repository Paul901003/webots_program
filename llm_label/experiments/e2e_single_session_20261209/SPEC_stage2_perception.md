# SPEC 段 2：感知（拍好的 12 張 → 最終實例 → 場景圖）（待使用者確認）

上層：SPEC.md（2026-12-09「好」）；段 1 結果見 RESULT.md。使用者 12-09「好」：GNN 先用交叉驗證中負責本場的那一折（fold 1），串通並對齊舊結果後再換最終權重。

## 拿什麼
- 影像＋位姿：段 1 輸出 runs/capture_test2/captures/multi_nb3/nb3_scene0094（12 張，captures_fast 格式）。
- 模型：MobileSAMv2、CLIP、MVSAnywhere（皆同舊管線權重）；GNN `srp/stage5_gnn/ckpt_occmalisBCEmpdp005_pbn_lr1e4_fold1_es.pt`
  （fold 1 由 train_v3_malis.py 同一 GroupKFold(sorted 4350 場) 重算；舊 OOF 分數用的就是 es 權重，見 split_pair_score.py）。

## 做什麼（順序＝舊管線，程式不改，只換輸入輸出位置）
| # | 步驟 | 舊程式（webots_program） | 舊產物 root |
|---|---|---|---|
| 1 | 二維實例遮罩 | mobilesamv2/mobilesamv2_seg.py | mobilesamv2_fast |
| 2 | 手臂剪影 | srp/stage1_hull/arm_silhouette.py | srp_arm_masks |
| 3 | Visual hull（12 視角、allow_miss 1） | srp/stage1_hull/run_scene.py | srp_hull_mv2_v12_am1 |
| 4 | MVS 深度 | srp/stage4_probe/run_mvsanywhere.py | mvsanywhere/<場>/r640_dr |
| 5 | 修正殼 | srp/stage4_probe/mvs_surface_hull.py | srp_hull_mvssurf_r640f16_am1 |
| 6 | 語意分群（含 donut CLIP 特徵） | srp/stage2_instances/voxel_sem_cluster_mvssurf.py（MASK_ERODE=2） | srp_hull_semclusterMVSSe2_r640f16_am1_nb |
| 7 | 建圖 | srp/stage5_gnn/build_graph_mvssurf_occ.py | gnn_graph_mvssurf_occ |
| 8 | GNN 邊打分 | **新寫** score_edges（照 train_v3_malis.predict，讀 ckpt 內 norm） | pair_score_occmalisBCEmpdp005_pbn_lr1e4_nb.csv |
| 9 | 合併 p>0.9 → 長框 → 清 <50 → 重長框 | merge_gbm_guard.py、pred_bbox_grow.py、drop_small_regrow.py | srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_nb |
| 10 | 場景圖 | arm 端 task_design_20261115/build_sg_pred_bbox.py | llm_label_sg_pred_occmalisBCEmpdp005p9_drop50_bbox |

- 所有輸出只寫 `runs/<run>/eval/<同名 root>/`，不碰 data/eval。
- 換位置的方法：有 env 的用 env；寫死路徑的（run_mvsanywhere、mvs_surface_hull、build_graph、pred_bbox_grow、drop_small_regrow 等，已 grep 到）用**新包裝檔**「import 原模組 → 改模組常數」（同 phys_lift_trace_torque.py 做法），原檔不改。
- 建圖第 7 步會讀 GT（gtbboxgrow 標籤、meshowner 純度），只用於訓練標籤／評估，不進模型特徵。包裝檔在 GT 缺時填 −1；本場 GT 用舊的（評估層）。
- 每步記牆鐘時間（實測，不估）。

## 一致性檢查（兩層，先後做）
- **c1 包裝正確性**：用**舊** captures_fast 影像跑同一條包裝鏈 → 每步產物和 data/eval 舊產物逐陣列比（hull/殼/群/圖/分數/最終實例/場景圖）。
  應完全相同；MobileSAMv2、MVS、CLIP 若在 GPU 有非決定性差異，列出差多少、從哪步開始。另斷言：每步讀的檔都在 runs/ 或預定的唯讀模型路徑、樣本數＝12 視角。
- **c2 新影像**：用段 1 新拍的影像跑 → 和舊產物比：hull voxel 差異數、群數、最終實例數與每實例 3D IoU（對舊實例 Hungarian）、場景圖邊是否相同。
  差異只陳述數字；成因若要講，先找證據（例如定位到哪一步開始不同）。

## 不做
- 最終權重（下一步）；LLM 規劃、軌跡檢查、執行（段 3，另寫規格）；其他場景。

## 風險
- 路徑寫死、env 被無聲忽略（記憶「寫死根目錄會靜默截斷視角」踩過兩次）→ c1 的「讀檔位置斷言」就是為這個；若有任一步仍讀到 data/eval，c1 會報錯停止。
- c1 若因 GPU 非決定性無法逐位元相同，就無法用「完全相同」判定包裝正確，改成「差異只出現在非決定性步驟、其後步驟以舊輸入餵入時完全相同」逐步驗。
