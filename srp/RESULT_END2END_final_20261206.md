# 拍攝 → 三維實例分割:最終版全流程(方法、程式、結果出處)

> 新檔(2026-12-06,使用者要求)。`srp/RESULT_END2END.md`(2026-10-12)不改:它的步驟 0–5 仍是現行做法,本檔直接引用;
> 步驟 6–8(舊語意分群、GBM/GNN 合併)已被 11-28 起的 MVS 修正殼管線取代,本檔重寫。
> 原則:每一步列「做什麼／程式／產物 root／結果出處」。
> ★ 維護規則(使用者 2026-12-06):之後每次改動都要對照本檔,找出改了哪一步、新增了什麼,更新本檔(總覽表、對應章節、已知缺口、文末變更紀錄)後與改動一起 commit。
>本檔引用的數字一律標出處檔案;要最新數字請重跑該檔的產生腳本。

## 總覽

| 步驟 | 做什麼 | 現行程式 | 產物(`data/eval/` 或 `data/`) | 方法與結果寫在哪 |
|---|---|---|---|---|
| 0 資料集 | 平衡資料集 nb(散放)/occb(遮擋)/stkb(堆疊),每類 3–6 物體,共 4,898 場 | `srp/scene_gen/gen_nb_balanced.py`、`gen_relation_balanced.py`、`verify_scene_plans.py` | `data/scene_plans/{nb,occb,stkb}_scene_plan.json` | `RESULT_END2END.md` 步驟 0 |
| 1 視角 | A-0~A-3 選 12 視角(拍攝中心 x_offset 0.35 m) | `controllers/ycb_viewpoint_validator/` 等(見 `PIPELINE.md`) | `data/viewpoints/selected_viewpoints_multi_n12_x+035.json` | `RESULT_END2END.md` 步驟 1、`PIPELINE.md` |
| 2 拍攝 | multicam(靜態手臂 mesh + 每視角 FK 姿態),12 視角 RGB + 位姿,**無深度檔** | `controllers/ycb_supervisor_four_view_multi_fast/run_capture_balanced.sh` | `data/captures_fast/multi_<前綴>/<場>/` | `RESULT_END2END.md` 步驟 2 |
| 3 二維實例分割 | MobileSAMv2 class-agnostic 全遮罩;濾背景/地板 | `mobilesamv2/mobilesamv2_seg.py`(入口 `srp/run_full_pipeline_balanced.sh` 第 4/10 步)、`srp/io/masks.py` `kept_object_masks` | `data/eval/mobilesamv2_fast/` | `RESULT_END2END.md` 步驟 3;準確率對照 `REPORT_sam_vs_mobilesamv2.md` |
| 4 手臂剪影 | FK 投影手臂/夾爪 mesh,從前景扣掉 | `srp/stage1_hull/arm_silhouette.py` | `srp_arm_masks` | `RESULT_END2END.md` 步驟 4 |
| 5 Visual hull | 12 視角前景雕 hull,allow_miss = 1 | `srp/stage1_hull/run_scene.py --num-views 12 --allow-miss 1` | `srp_hull_mv2_v12_am1` | `RESULT_END2END.md` 步驟 5、`srp/PIPELINE_HULL.md` |
| 5.5 評估母體 | 4,898 − 畫面外死區 546(紅區 > 5%)− nb6_scene0111/0056 = **4,350 場** | — | `srp/stage5_gnn/scenes_mk_4350.txt` | `SPEC_mvssurf_pipeline_20261128.md` §0 |
| 6 MVS 深度 | MVSAnywhere 從 RGB + 位姿估深度(480×640) | `srp/stage4_probe/run_mvsanywhere.py` | `mvsanywhere/<場>/r640_dr` | 本檔 §6 |
| 7 修正殼 | hull 內 ≥2 視角 MVS 點落入的 voxel = 表面;不刪 voxel | `srp/stage4_probe/mvs_surface_hull.py` | `srp_hull_mvssurf_r640f16_am1` | 本檔 §7 |
| 8 語意分群 | CLIP 語意類別 → MVS 點投票 → 同類別 26 連通 | `srp/stage2_instances/voxel_sem_cluster_mvssurf.py`(`MASK_ERODE=2`) | `srp_hull_semclusterMVSSe2_r640f16_am1_{g}` | 本檔 §8 |
| 9 三維實例分割 | GNN 判相鄰群是否同物體 → 合併 → 長框 → 清掉 <50 後重長框 | `srp/stage5_gnn/run_formal_pipeline.sh occmalisBCEmpdp005` | `srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_{g}` | 本檔 §9 |
| 10 場景圖(下游) | 由最終實例建 on/前後/左右等關係 | arm 端 `llm_label/experiments/task_design_20261115/build_sg_pred_bbox.py`、`eval_sg_pred_bbox.py` | `llm_label_sg_pred_occmalisBCEmpdp005p9_drop50_bbox` | 本檔 §10 |

`{g}` = stkb / occb / nb。真值(只用於評估與訓練標籤,管線不讀):GT 網格歸屬 `srp_hull_meshowner_am1`(0 鬼影、1..N 物體、N+1 接觸)、GT 長框 `srp_hull_gtbboxgrow_am1`。

## 步驟 0–5

沿用 `srp/RESULT_END2END.md` 步驟 0–5,做法未變。該檔的已知缺口仍成立:
- 平衡資料集**沒有任何深度檔**(該檔步驟 2「★ 平衡資料集完全沒有深度檔」);深度只能靠步驟 6 估計。
- MobileSAMv2 的**準確率只在舊 367 場資料集量過**,平衡資料集只量了覆蓋率與遮罩數(該檔步驟 3「準確率(同一份舊資料集)」與「三個誠實的缺口」)。
- FK 手臂剪影只蓋到實際可見夾爪約 1/3(該檔步驟 4)。

## 6. MVS 深度

- 模型:MVSAnywhere(Niantic, CVPR 2025),官方 `mvsanywhere_hero.ckpt`,程式 commit `5bd49bb`,不微調;授權非商業。
- 做法:12 視角(A-3)每個當參考影像、其餘 11 個當來源;`num_refinement_steps=1`;深度搜尋範圍 = hull 外框;輸出 480×640(內參 x、y 分別縮放)。
- 輸入只有 RGB 與位姿,不讀任何深度相機資料(使用者 2026-11-25:估計深度可用)。
- 一致性:4,350 場的 `meta.json` 設定全部相同(權重、commit、解析度、深度範圍、12 視角、來源 11 視角),0 場缺漏(2026-12-04 全掃)。
- 結果:沒有單獨的深度準確率評估(平衡資料集無深度真值可比)。深度的好壞透過步驟 7 的修正殼對 GT 網格間接量。

## 7. 修正殼

- 規則:hull occupancy 內任何 voxel,≥2 個視角的 MVS 點(float16 深度;前景 = 物體遮罩聯集 − 手臂剪影)落入,就是表面。**不刪任何 voxel**(hull 不變,只標記哪些是表面)。
- 為什麼:原本的標記只在 hull 原殼上挑(`mvs_confirm_hull.py`),MVS 看到的真表面若在殼內側就被丟掉;使用者 11-28「我就是要修正殼」。
- 結果(100 場抽樣,真值 GT 網格):`srp/stage4_probe/RESULT_mvs_surface_hull_n100.md`(`eval_mvs_surface_hull.py` 產)。內容:殼 voxel 數、真實/鬼影比例、新增 voxel 的真實比例、每物體表面連通塊數(斷不斷)。
- 全量(4,350 場)的修正殼組成:`srp/stage5_gnn/eval_mk/RESULT_formal_model_occmalisBCEmpdp005.md` §4(按「有群號/無群號/不在修正殼」分,列 GT 物體/鬼影/接觸)。
- ⚠ 修正殼 ≠ 真表面:殼上有一部分是 GT 鬼影(數字見上兩檔)。鬼影來自 MVS 深度誤差還是邊緣離散化:**待驗證**。

## 8. 語意分群

- 做法(分群 A):每個視角的 MobileSAMv2 遮罩挖成甜甜圈(donut 0.8)→ CLIP 特徵分語意類別;每個 MVS 點依它落在哪個遮罩(遮罩往內縮 2 像素,去掉交界滲漏)投票到修正殼 voxel;同類別 26 連通成群。
- 依據與變更:`SPEC_mvssurf_pipeline_20261128.md` §2、§6.1;內縮 2 像素的依據 `srp/stage4_probe/RESULT_mvs_mask_bleed_n100.md`。
- 決定:分群維持 CLIP 外觀分類,不改成 `plan/pipeline_and_experiments.md` Stage 2 的「幾何一致性、非外觀」關聯(使用者 2026-11-30「現在是什麼就是什麼」;偏離 plan 是既有事實,SPEC §8 已標註)。
- 結果:`RESULT_formal_model_occmalisBCEmpdp005.md` §3「分群 A(進網路前)」列(每物體洩漏、碎塊數、全鬼影群);舊/新分群對照 `srp/stage5_gnn/eval_mk/RESULT_stage_report_mvssurf.md`。

## 9. 三維實例分割(正式模型 occmalisBCEmpdp005)

- 架構:`srp/stage5_gnn/DESIGN_formal_model_occmalisBCEmpdp005_20261204.md`(圖、節點/邊特徵、v4 5 層 NNConv + 訊息傳遞層 dropout 0.05、BCE + MALIS 損失、合併 p > 0.9、長框、清掉 <50 後重長框;每項附程式與依據)。
- 架構圖(網頁):合併 GNN 架構對照 https://claude.ai/artifact/Bqd6rFBmmeAnp3FykF3DQv (「正式模型」一節;私人頁面)。
- 重現:`srp/stage5_gnn/run_formal_pipeline.sh occmalisBCEmpdp005`(23 場驗證與正式輸出逐位元組/逐陣列相同,SPEC §6.1)。
- 結果:`srp/stage5_gnn/eval_mk/RESULT_formal_model_occmalisBCEmpdp005.md`(`gen_formal_model_results.py` 產):5-fold 交叉驗證、損失曲線最低點、物體層級四段(分群 → 合併 → 長框 → 最終)、每個 voxel 的標籤由誰決定。
- 與其他方法比較:`srp/stage5_gnn/eval_mk/RESULT_error_scenes_3methods.md`(c4 / BCE+MALIS / 正式模型,最終實例逐場錯誤,附 Webots 指令)。
- 決策紀錄:`SPEC_mvssurf_pipeline_20261128.md` §6.1(建圖改 occupancy、加 MALIS、drop50、正規化試驗與納入 dropout)。
- **最終權重(部署/新場景用,2026-12-06)**:`srp/stage5_gnn/ckpt_occmalisBCEmpdp005_pbn_lr1e4_full_{es,best}.pt`(`train_v3_malis.py --mode full`,`run_formal_pipeline.sh` 的 `full` 步驟)。
  全部 4,350 場以 rng(seed*1000) 抽 10% 當驗證(435 場)、其餘 3,915 場訓練;設定與交叉驗證相同(train_meta 只差 mode);seed 0;早停選 ep28(驗證損失 0.0607,ep38 觸發)。
  驗證比例 10% 的理由(使用者 12-06):無法事先確定 epoch 要停在哪裡,留 10% 驗證以早停決定。
  用途分工:交叉驗證 = 選設定與評估(每場由沒看過它的 fold 預測);最終權重 = 部署與新場景。最終權重沒有測試集,新場景即其測試。
  紀錄:`train_meta_…_full.json`、`loss_curve_…_full.csv`、圖 `eval_mk/fig_loss_occmalisBCEmpdp005_full.png`。
- seed:正式設定已跑 seed 0、1、2(`SEED=<k> run_formal_pipeline.sh occmalisBCEmpdp005s<k>`;測試場相同);三個 seed 的比較(seed 雜訊範圍)見 `RESULT_formal_model_occmalisBCEmpdp005.md` §5。下游(場景圖、P-P)只用 seed 0。
- 限制:零樣本(沒見過的物體)只在實機測,不做物體留出交叉驗證(使用者決定)。

## 10. 場景圖(下游,arm 端)

- 評估摘要:`/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115/eval_sg_pred_runs/bbox_occmalisBCEmpdp005p9_drop50_all_summary.json`(2026-11-30 產;4,350 場,GT 場景圖 `llm_label_sg_gt_v2`,物體對應 = GT 網格歸屬多數決)。尚未寫成 RESULT 文件。
- 下游 P-P(LLM 規劃 + 物理):正式模型規劃 244 題只完成 149 題、物理未跑(2026-12-05 查);舊設定(BCE+MALIS s0)結果在 arm 端 `RESULT_pp_llm_bbox.md`。

## 已知缺口

1. MobileSAMv2 在平衡資料集上的二維準確率未量(只有舊 367 場)。
2. 修正殼對 GT 的評估只有 100 場抽樣版(`RESULT_mvs_surface_hull_n100.md`);全量只有 `RESULT_formal_model…` §4 的組成表,沒有連通塊/新增 voxel 等指標。
3. 修正殼鬼影的成因(MVS 誤差 vs 離散化)未驗證。
4. 下游只用 seed 0(seed 1、2 只到最終實例);場景圖結果未成文;下游 P-P 未完成。
5. 現有下游(場景圖、P-P)用的是交叉驗證輸出、題目從全部場景出;下游改為「最終權重 + 新生成場景(可含訓練沒出現的物品)」的規格尚未寫(使用者 12-06 同意方向)。新場景的邊打分程式(讀最終權重)尚未寫。未見物品候選:GSO 1,033 個模型外框尺寸表 `srp/scene_gen/gso/gso_size_table.csv`(`srp/scene_gen/gso_size_table.py`;對照 38 個可搬 YCB `ycb_movable_size.csv`),尺寸合格(三邊落在 38 個可搬 YCB 範圍內)427 個,依名稱分組 `gso_candidates_grouped.csv`(`gso_group_candidates.py`,關鍵字分組為 Claude 判斷);排除哪些組待使用者決定。

## 變更紀錄

| 日期 | 步驟 | 改了什麼 | commit |
|---|---|---|---|
| 2026-12-06 | 全部 | 建檔 | ca6bb69 |
| 2026-12-06 | — | 加維護規則與本變更紀錄 | 6fb013f |
| 2026-12-06 | 9 | 補跑正式設定 seed 1、2(含長框、重長框、逐段記錄);RESULT_formal §5 加三 seed 比較;缺口 4 改寫 | 126cc8c |
| 2026-12-06 | 9 | 補訓練最終權重(--mode full,10% 驗證);run_formal_pipeline.sh 加 full 步驟;缺口 5 | 2d4eef8 |
| 2026-12-07 | 缺口 5 | 新增 GSO 尺寸表(未見物品候選的前置) | 071676f |
| 2026-12-07 | 缺口 5 | GSO 尺寸合格 427 個依名稱分組 | (本次) |
