# 正式模型架構:occmalisBCEmpdp005(2026-12-04 整理)

> 新檔(使用者 12-04:「補上」)。舊的 `DESIGN_merge_gnn_v3_20261127.md`(v3 設計)不改;本檔描述**現行正式模型**,每項標出程式位置與依據來源。
> 結果數字一律在 `eval_mk/RESULT_formal_model_occmalisBCEmpdp005.md`(由 `eval_mk/gen_formal_model_results.py` 產生),本檔不寫死數字。
> 完整流程一支指令重現:`srp/stage5_gnn/run_formal_pipeline.sh occmalisBCEmpdp005`(驗證紀錄見 `SPEC_mvssurf_pipeline_20261128.md` §6.1)。

## 0. 一句話

12 視角 RGB + 位姿 → visual hull → MVSAnywhere 估深度修正表面 → CLIP 語意分群成很多小群 → **GNN 對相鄰群兩兩打「是否同物體」分數** → 分數 > 0.9 的邊合併 → 長框把 hull 內其餘 voxel 分給實例 → 清掉 < 50 voxel 的實例後重長框。

## 1. 流程與檔案

| 步驟 | 做什麼 | 程式 | 輸出 root(`data/eval/`) | 依據 |
|---|---|---|---|---|
| hull | 12 視角(A-3)MobileSAMv2 前景雕 hull,allow_miss=1 | `srp/stage1_hull/run_scene.py` | `srp_hull_mv2_v12_am1` | CLAUDE.md(am1 定案) |
| 深度 | MVSAnywhere(hero 權重、commit 5bd49bb),每視角當參考、其餘 11 視角當來源,480×640,深度範圍 = hull 外框 | `srp/stage4_probe/run_mvsanywhere.py` | `mvsanywhere/<場>/r640_dr` | 使用者 11-25:估計深度可用、深度相機不可用 |
| 修正殼 | hull occupancy 內任何 voxel,≥2 視角的 MVS 點(float16、前景 = 物體遮罩 − 手臂剪影)落入即為表面;不刪 voxel | `srp/stage4_probe/mvs_surface_hull.py` | `srp_hull_mvssurf_r640f16_am1` | 使用者 11-28「我就是要修正殼」 |
| 分群 A | 甜甜圈遮罩 CLIP 語意分類 → 每個 MVS 點投票到修正殼 voxel(遮罩往內縮 2 像素)→ 同類別 26 連通 | `srp/stage2_instances/voxel_sem_cluster_mvssurf.py`(`MASK_ERODE=2`) | `srp_hull_semclusterMVSSe2_r640f16_am1_{g}` | SPEC §2;使用者 11-30 維持 CLIP 分群 |
| 建圖 | 見 §2 | `srp/stage5_gnn/build_graph_mvssurf_occ.py` | `gnn_graph_mvssurf_occ` | SPEC §4、§6.1 |
| 訓練標籤 | 每群的物體 = GT 長框多數決 | `srp/stage5_gnn/build_node_obj.py` | `gnn_graph_mvssurf_occ_nodeobj` | SPEC §0 |
| 訓練 | 見 §3、§4 | `srp/stage5_gnn/train_v3_malis.py` + `model_v4.py` | `srp/stage5_gnn/{ckpt,loss_curve,train_meta}_occmalisBCEmpdp005_pbn_lr1e4*` | §3、§4 |
| 合併 | 見 §5 | `srp/stage2_instances/merge_gbm_guard.py` | `srp_hull_divB_t101_occmalisBCEmpdp005p9_{g}` | §5 |
| 長框 | 每實例 z 朝上、水平主成分方向的框,照 GT 長框規則長到停 | `srp/stage5_gnn/pred_bbox_grow.py` | `srp_hull_predbboxgrow_occmalisBCEmpdp005p9_{g}` | `SPEC_pred_bbox_grow_20261127.md` |
| 清小實例 | 第一次長框後 < 50 voxel 的實例在合併結果清成無群號 | `srp/stage5_gnn/drop_small_regrow.py` | `srp_hull_divB_t101_occmalisBCEmpdp005p9_drop50_{g}` | 使用者 11-29 |
| 重長框(最終) | 同長框 | `pred_bbox_grow.py` | `srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_{g}` | 同上 |

## 2. 圖(每場一張)

- **節點** = 分群 A 的群。群只含「修正殼上、有群號」的 voxel(建圖時 raise 檢查群 voxel 必在修正殼內)。
- **節點特徵**:
  - 點集:群內 voxel 相對群質心的座標(單位 voxel)→ PointNet 式 SetEncoder(共享 MLP 3→64→128、max-pool、→128)。
  - 2 個純量:log(voxel 數)、群直徑(最遠兩 voxel 距離);以該 fold 訓練場的平均/標準差標準化。
  - **不用 CLIP 向量**(v4;v3 有節點 CLIP 但無法保證零樣本,使用者不採用)。
- **邊** = Voronoi 相鄰:各群沿 **hull 實心 occupancy** 用 grey_dilation 擴張,兩群的區域相接就連邊。
  - 依據:沿修正殼擴張時修正殼會斷開、碎塊到不了主體(`eval_mk/RESULT_fragment_cause_new_s0.md`),11-29 改沿 occupancy。
  - occupancy 只用來決定「誰跟誰相鄰」,不進節點特徵。
- **邊特徵 9 維(對稱)**:|質心位移| x、y、z;兩群 voxel 最短距離;|log 比| 的長度 λ1、面積 λ1λ2、體積 λ1λ2λ3、voxel 數(SPG 式);兩群 CLIP cosine(語意只從這一維進入)。以訓練場平均/標準差標準化。
- **邊標籤**:兩群長框多數決物體相同 1 / 不同 0;任一端無物體 −1、任一端為 GEX 物體 −2(−1/−2 不進損失,推論照樣打分)。

各元件(PointNet、SPG 邊特徵、CLIP 平均方式)的文獻依據見 `DESIGN_merge_gnn_v3_20261127.md` §1–§4;拿掉節點 CLIP 的依據見 `model_v4.py` 檔頭與 `RESEARCH_clip_feature_3d_grouping_20261125.md`。

## 3. 網路(`model_v4.MergeGNN4`,dim 128、5 層)

```
群點集 (P×3) ──SetEncoder──► 128 ┐
2 純量 ───────────────────────────┴─ concat ► Linear(130→128) + BN + ReLU = h⁰
for l in 1..5:   h^l = Dropout_0.05( ReLU( BN( NNConv_l(h^{l-1}, 邊特徵) ) ) )      # 每層參數獨立;mean 聚合
                 NNConv:邊特徵 9 → MLP(9→64→128×128)產生該邊的權重矩陣(ECC 式)
邊分數:  [h_u + h_v,  |h_u − h_v|,  MLP(邊特徵 9→64→64)] (320) → Linear 128 + BN + ReLU → Linear 64 + BN + ReLU → Linear 1 → logit
```

- 對稱:用 h_u + h_v 與 |h_u − h_v|,邊特徵本身也對稱,所以 (u,v) 與 (v,u) 分數相同。
- **訊息傳遞層 dropout 0.05**:每層 NNConv+BN+ReLU 之後;輸出頭不加 dropout。
  - 依據:11-30 正規化試驗(SPEC §6.1):加在 MLP 頭(0.1)變差;加在訊息傳遞層後,損失曲線最低點後回升約減半、最低點 4/5 fold 降低(`eval_mk/fig_loss_mpdp005_vs_s0.png`),物體層級在 seed 範圍內;使用者 11-30 決定納入。
- 層數 5:11-28 在 seed 範圍下唯一明顯較好的候選(`eval_mk/RESULT_merge_threshold_layers.md`、SPEC §5)。
- 正規化 BatchNorm(LayerNorm 試過較差,`eval_mk/RESULT_merge_threshold_norm.md`)。

## 4. 損失與訓練(`train_v3_malis.py`)

- **總損失 = BCE(邊)+ 1 × MALIS**(使用者 11-29:「先把訓練的 loss 改成物體層級的」)。
  - BCE:只算標籤 ∈ {0,1} 的邊。
  - MALIS(Turaga et al. NIPS 2009;BISSG Graph_MALIS 做法):每場依預測分數(detach)由大到小做 Kruskal 最大生成樹;合併兩個連通塊 A、B 的那條邊,負責 A×B **所有節點對**(不只相鄰),每對權重 1;同物體對要求分數高、不同物體對要求分數低(MSE);梯度只到該邊。
  - 為什麼要 MALIS:只用 BCE 時,一條錯邊就能把兩個物體連起來,BCE 只把它當一條邊的錯;MALIS 依它連錯的節點對數加權。occupancy 圖只用 BCE 時 stkb 錯併大增,加 MALIS 後降下來(`eval_mk/RESULT_stage_report_mvssurf.md`)。
- 驗證損失(早停與選權重)用同一組合。
- 5-fold GroupKFold(依場景);每 fold 訓練場抽 10% 當驗證;AdamW lr 1e-4、weight decay 0.01;ReduceLROnPlateau(factor 0.5、patience 5);每批 16 場;最多 100 epoch、早停 patience 10;precise-BN(驗證前用整個訓練集重估 BN 統計);seed 0。
- 推論:每個 fold 的早停權重只對自己的測試場打分 → 4,350 場每條邊都是 out-of-fold 分數。
- **最終權重**(2026-12-06):`--mode full`,全部 4,350 場抽 10% 驗證(435)、3,915 訓練,同早停 → `ckpt_occmalisBCEmpdp005_pbn_lr1e4_full_{es,best}.pt`。交叉驗證用於選設定與評估;最終權重用於部署與新場景。10% 的理由:無法事先確定 epoch 要停在哪裡(使用者 12-06)。

## 5. 合併(`merge_gbm_guard.py`,PROB_THR 0.9、θ 1.01)

- 候選邊 = 圖上所有邊中分數 > 0.9 者;依分數由大到小做 union-find。
- 守衛(兩個「完整群」不可經碎片相連)在 θ = 1.01 時不會觸發(沒有群的完整度 ≥ 1.01),所以實際上就是純 union-find。
- 輸出:每個連通塊一個實例;只改「有群號的修正殼 voxel」的標籤。

## 6. 哪些 voxel 由網路決定、哪些由後處理決定

| voxel | 誰給標籤 |
|---|---|
| 修正殼上、有群號(分群 A 的群) | 網路分數 → 合併決定屬於哪個實例;若該實例第一次長框後 < 50 voxel 被清掉,改由重長框給 |
| 修正殼上、無群號(內縮 2 像素後沒有點投票) | 長框 |
| 不在修正殼(hull 內部、沒有 MVS 點的 voxel、鬼影) | 長框 |

- ⚠ **網路不是只處理真表面**:修正殼的定義是「≥2 視角有 MVS 點落入」,不是「GT 真表面」,所以進網路的群裡也有 GT 鬼影 voxel,也有整群都是鬼影的群。比例與數量見 RESULT §4、§3。
- 長框之後:框內 voxel 依框的歸屬給實例號;落在多個框 = 重疊(N+1)、在框邊界 = 邊界(N+2)、沒被任何框涵蓋 = 0。

## 7. 目前的限制

- seed 0、1、2 都已跑(2026-12-06;比較見 RESULT §5);下游(場景圖、P-P)只用 seed 0。
- 場景圖(arm)對這個模型的評估結果文件尚未產出。
- 零樣本只能在實機用沒見過的物體測(使用者決定;不做物體留出交叉驗證)。
