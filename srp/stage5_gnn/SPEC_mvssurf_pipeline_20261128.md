# 規格:MVS 修正殼 → 分群 → GNN → 長框 → 場景圖,逐段記錄(2026-11-28)

> 狀態:**待使用者確認**。使用者 11-28 決定:用 MVS 修正殼;分群用做法 A(遮罩往內縮 2 像素);**不先定錯誤門檻,每段記連續數值,跑完再用數據看哪個程度會讓下游出錯**;訓練先不排除任何邊,但記錄每條邊兩端群的純度。

## 0. 範圍與共同設定

- 場景:`srp/stage5_gnn/scenes_mk_4350.txt`(4,898 − 死區 546 − nb6_scene0111/0056)。
- 真值(只用於記錄與評估,管線不讀):GT 網格歸屬 `data/eval/srp_hull_meshowner_am1`(0 鬼影、1..N 物體、N+1 接觸面;固定 seed)。
- 訓練標籤:沿用 GT 長框 `srp_hull_gtbboxgrow_am1` 多數決(與 v3/v4 相同,讓網路側只換上游)。
- 不覆蓋任何既有檔;新程式一律新檔或 opt-in 參數(預設不變)。

## 1. 表面:MVS 修正殼(已完成)

- `srp/stage4_probe/mvs_surface_hull.py` → `data/eval/srp_hull_mvssurf_r640f16_am1`,4,350 場已建。
- 規則:hull occupancy 內任何 voxel,≥2 視角 MVS 點落入 = 新殼;不刪 voxel。

## 2. 分群:做法 A(修正殼 + 語意分群,遮罩往內縮 2 像素)

- 程式:`srp/stage2_instances/voxel_sem_cluster_mvssurf.py`,env `MASK_ERODE=2`。
- 輸出:`data/eval/srp_hull_semclusterMVSSe2_r640f16_am1_{stkb,occb,nb}`(100 場已有,補齊其餘 4,250 場)。
- 一致性:群號必在修正殼內(raise);`[err]` 行數必須為 0(該程式 catch 例外只印 `[err]`,跑完逐組 grep)。
- 時間:100 場約 5 分鐘(3 組平行)→ 全量估 3.5 小時;實際以前 100 場量測回報。

## 3. 逐段記錄(正式產物,`data/eval/srp_stage_records_mvssurf/`)

每段一份逐物體 CSV + build_meta(來源 root、時間、程式):

| 欄位 | 定義 |
|---|---|
| scene, group, obj_id, obj_name | |
| real_vox | 該物體在此段 voxel 集合中的真實 voxel 數(GT 網格歸屬 = 該物體) |
| leak_pct | 真實 voxel 落在「主物體 ≠ 自己」的群/實例的比例(連續值,不設門檻) |
| leak_to | 洩漏量最多的那個別人物體 |
| n_parts | 以自己為主物體的群/實例數 |
| largest_share | 最大那個(以自己為主物體)的群/實例佔自己真實 voxel 的比例 |
| found | 是否有任何群/實例以自己為主物體 |

- 段 A(分群後)、段 B(GNN 合併後)、段 C(長框後;長框只加 voxel,真實 voxel 改用長框後的歸屬算)、段 D(場景圖:是否有節點、on 關係對錯,由 arm 端的評估產出後併入)。
- 另存逐群純度:每群主物體佔比、含幾個物體、鬼影佔比。

## 4. 建圖(新檔 `srp/stage5_gnn/build_graph_mvssurf.py`)

- 與 `build_graph_v3.py` 相同,只改兩處:
  1. Voronoi 擴張的範圍由 hull 原殼 `surface` 改成**修正殼**(26 相鄰)。
  2. 群的 CLIP:每個修正殼 voxel 在各視角的遮罩 = 落入的 MVS 點之甜甜圈遮罩號多數(往內縮 2 像素,同分群);群 CLIP = 各 (voxel, 視角) 遮罩特徵依點數加權平均後 L2 正規化(UnScene3D 式,同 v3 的平均方式)。
- 邊標籤 e_y:同 v3(長框多數決)。**另存**每條邊兩端群的 GT 網格純度(主物體佔比)與是否混群,不影響訓練,只供之後對照。
- 輸出:`data/eval/gnn_graph_mvssurf/<場>.npz`。

## 5. 訓練與合併

- 模型:v4(節點無 CLIP,CLIP 只進邊 cosine),5 層(11-28 seed 範圍下唯一明顯較好的候選);**seed 0、1、2 各一次**(量雜訊)。
- 其餘同 v4:5-fold 依場景、lr 1e-4、precise-BN、早停。訓練先不排除任何邊。
- 合併:merge_gbm_guard,p 掃 0.5–0.99 記錄,主要操作點 p0.9(下游沿用)。

## 6. 長框與場景圖

- `pred_bbox_grow.py`(IN_ROOT/OUT_ROOT opt-in)→ `srp_hull_predbboxgrow_mvssurf_v4L5s{0,1,2}p9_{g}`。
- 場景圖與評估交給 arm session(沿用 11-28 交接的長框版建圖規則;同一批場景;實例→物體對應另附 GT 網格歸屬版)。

### 6.1 變更紀錄(11-28~29,使用者逐次同意)

- 11-28 照本規格跑完 §4 沿修正殼建圖 + v4 5 層 BCE,實際輸出名稱為 `srp_hull_predbboxgrow_mvssL5s{0,1,2}p9_{g}`(與上面寫的 `mvssurf_v4L5…` 名稱不同,是同一批)。
  診斷發現修正殼斷開 → 碎塊圖上到不了主體(`RESULT_fragment_cause_new_s0.md`)。
- 11-29 使用者:「先跑一次看有沒有問題」→ 建圖改沿 hull 實心 occupancy(`build_graph_mvssurf_occ.py` → `gnn_graph_mvssurf_occ`),先 100 場檢查、再 seed 0。
- 11-29 使用者:「先把訓練的 loss 改成物體層級的吧」+ 同意 MALIS 規格(所有節點對、每對權重 1)→ `train_v3_malis.py`,BCE + MALIS(λ=1)。
- 11-29 使用者「可以」:seed 1、2 與長框 → **現行交給 arm 的是 `srp_hull_predbboxgrow_occmalisBCE{,s1,s2}p9_{g}`**(seed 0/1/2),取代 `mvssL5s*`。
- 11-29 使用者:「小於 50 的實例重框」→ `drop_small_regrow.py`,交給 arm 的改為 `…p9_drop50_{g}`。
- 11-30 正規化試驗(seed 0):MLP dropout 0.1 變差(stkb 合併後沒找到 122,超出 3 seed 範圍 70–92);weight decay 0.05 無差;
  **訊息傳遞層 dropout 0.05(`GNN_DROPOUT_MP=0.05`)**:驗證損失最低點 4/5 fold 降 0.005–0.009,最低點後回升約減半(`eval_mk/fig_loss_mpdp005_vs_s0.png`),物體層級在 seed 範圍內。
  **使用者 11-30 決定納入**:正式設定 = BCE+MALIS(λ=1)+ 訊息傳遞層 dropout 0.05,其餘不變(MLP 無 dropout、AdamW wd 0.01)。目前只有 seed 0(`occmalisBCEmpdp005`)。
- 12-04 正式模型的完整流程搬進 repo:`srp/stage5_gnn/run_formal_pipeline.sh occmalisBCEmpdp005`(訓練→拆分 `split_pair_score.py`→合併→長框→drop50→重長框,與三段逐段記錄),
  原本在暫存區 run9.sh / run10.sh,參數原樣。驗證:23 場(每組依名稱排序前 7 場 + stkb6_scene0409、stkb6_scene0533)用既有分數重跑拆分之後所有步驟,
  拆分檔 3/3 逐位元組相同;合併、第一次長框、drop50、重長框各 23/23 場所有陣列相同(build_meta 去掉時間與 root 名後也相同);三段記錄的物體列與群列全部相同。
  訓練步驟沒有重跑(約 1.5 小時),只核對指令參數與 `train_meta_occmalisBCEmpdp005_pbn_lr1e4.json` 記錄的參數一致。驗證用的輸出已刪除。
- 12-06 使用者同意:正式設定補跑 seed 1、2(`occmalisBCEmpdp005s1`、`…s2`,run_formal_pipeline.sh 全流程,4,350 場各段 0 錯誤);三 seed 比較在 `eval_mk/RESULT_formal_model_occmalisBCEmpdp005.md` §5。下游仍只用 seed 0。
- 12-06 使用者「訓練」:補最終權重(11-27 換 train_v3 時漏掉 full 模式)。`train_v3_malis.py --mode full`(opt-in,cv 路徑未改),全部 4,350 場抽 10% 驗證;早停 ep28(val 0.0607)。驗證 10% 理由(使用者):無法事先確定 epoch 要停在哪裡。下游方向(使用者 12-06 同意):最終權重 + 新生成場景,規格待寫。

## 7. 報告

- 逐物體跨段表:同一物體在段 A→B→C→D 的 leak_pct / n_parts / found / 場景圖結果。
- 依段歸因:最終出錯的物體,是在哪一段第一次出現問題(例:段 A 已 leak_pct 高 → 歸分群;段 A 正常、段 B 變差 → 歸網路)。
- 用數據畫出 leak_pct 與下游結果的關係,再決定「多少算錯」。

## 8. 與 plan/ 的對照(⚠ 需使用者知悉)

- `plan/pipeline_and_experiments.md` Stage 2:「用精確外參 + voxel 當橋,把各視角的 local SAM ID 焊成 global instance(**幾何一致性,非外觀**)」「**3D 不切割,只標記**」。
  - 修正殼不刪 voxel → 符合「只標記」。
  - **做法 A 用 CLIP 外觀把遮罩分類 → 與「非外觀」不一致**;遮罩身分(SAM ID)目前只在 11-28 的 maskcut 試驗用過(效果小)。這是既有管線早就存在的偏離,本規格不改,只標註。
  - **2026-11-30 使用者決定:維持現行做法(「現在是什麼就是什麼」),不改成 plan 的幾何一致性關聯。**
- D3「GT-instance vs SAM+關聯:關聯誤差傳到下游」、F2「獨立修正」= 本規格第 3、7 節的逐段記錄與歸因。
