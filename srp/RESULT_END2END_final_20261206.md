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
| 11 下游規劃與執行 | P-P:預測場景圖 → Qwen 規劃＋MoveIt 檢查 → Webots 物理;e2e v2 單次開啟流程;實機 | arm 端 `plan_formal_pp_bbox*.py`、`e2e_single_session_20261209/run_session_v2.sh` | `llm_label_plan_formal_pp_bbox_mpdp005_range0p2{,_maxw1285}` | 本檔 §10 |

`{g}` = stkb / occb / nb。真值(只用於評估與訓練標籤,管線不讀):GT 網格歸屬 `srp_hull_meshowner_am1`(0 鬼影、1..N 物體、N+1 接觸)、GT 長框 `srp_hull_gtbboxgrow_am1`。

## 各步驟參考文獻(2026-12-09 補)

只列 repo 內有紀錄可查的出處;「讀到的程度」照各筆記原文。沒有文獻依據的步驟標「自訂」(依據為實測或使用者決定,見各節)。repo 內沒記出處的標「**出處未記,待補**」(不憑記憶補)。

| 步驟 | 用到的方法/模型 | 文獻 | 用在哪一部分 | 閱讀程度/出處紀錄 |
|---|---|---|---|---|
| 1 視角 | A-0~A-3 選視角 | 自訂 | — | `PIPELINE.md` |
| 2 拍攝 | Webots 拍攝 | 自訂 | — | — |
| 3 二維實例分割 | MobileSAMv2(SegEvery,物體感知提示取樣) | MobileSAMv2: Faster Segment Anything to Everything(arXiv 2312.09579);底層 SAM:Kirillov et al., Segment Anything(arXiv 2304.02643) | class-agnostic 全遮罩 | 出處取自 `MobileSAM/README.md` 第 6 行與 BibTeX;論文未記閱讀紀錄 |
| 4 手臂剪影 | FK 投影手臂/夾爪 mesh | 自訂 | — | — |
| 5 Visual hull | 多視角剪影雕刻 | **出處未記,待補** | 硬交集→allow_miss=1 為實測決定(CLAUDE.md) | `plan/visual_hull_carving_spec.md` 未列論文 |
| 6 MVS 深度 | MVSAnywhere | Niantic, CVPR 2025(官方 hero 權重,commit 5bd49bb) | RGB+位姿估深度 | 本檔 §6 |
| 7 修正殼 | MVS 點落入 hull voxel 標為表面 | 自訂(使用者 11-28) | — | `SPEC_mvssurf_pipeline_20261128.md` |
| 8 語意分群 | CLIP 影像特徵(open_clip `ViT-B-32`,`openai` 權重;`srp/stage2_instances/mask_clip_cluster.py:42`) | CLIP 論文**出處未記,待補**;2D 特徵→3D 合成方式的文獻比較:OpenScene(Peng et al., CVPR 2023)、ConceptFusion(RSS 2023)、OpenMask3D(NeurIPS 2023)、UnScene3D(CVPR 2024)、Segment3D、SAI3D、MaskClustering | 遮罩 CLIP 特徵分類、投票到 voxel;甜甜圈/內縮 2 像素為實測決定 | `srp/stage5_gnn/RESEARCH_clip_feature_3d_grouping_20261125.md`(各篇讀到全文/程式碼的程度列於其表) |
| 9 三維實例分割 | 過切群→GNN 判邊→合併 | Hui et al., NeurIPS 2022(superpoint graph cut:鄰域上下文 §3.1.1、邊分數 Eq.(3)、L_edge);Landrieu & Simonovsky, CVPR 2018(SPG:Voronoi 鄰接 §3.2、邊特徵 Table 1、PointNet 嵌入 §3.3、ECC §3.4);Simonovsky & Komodakis 2017(ECC/NNConv,經 Hui、SPG 引用);Turaga et al., NIPS 2009(MALIS,照 BISSG Graph_MALIS 做法);Liu et al., IJCAI 2022(BISSG:過切 superpixel→GNN 學合併;閱讀筆記 `srp/stage5_gnn/NOTES_bissg_20261216.md`,論文全文＋程式碼 commit 1045adb;⚠ MALIS 節點對範圍不同:BISSG 只算相鄰對,我們算所有節點對) | 建圖、節點/邊特徵、訊息傳遞、損失 | `srp/stage5_gnn/DESIGN_merge_gnn_v3_20261127.md`(Hui:正文＋補充 §B;SPG:正文＋附錄 A–D;程式碼皆未讀)、`DESIGN_formal_model_occmalisBCEmpdp005_20261204.md` |
| 9 (上游錯誤調查,未採用) | 分割錯誤偵測/修正 | Zung et al., NIPS 2017(arXiv 1708.02599);SGS-3D(arXiv 2509.05144);Song et al., TNNLS 2022(雜訊標籤綜述) | 未用於正式模型 | `srp/stage5_gnn/RESEARCH_upstream_error_correction_20261126.md` |
| 10 場景圖 | on:質心較高＋質心 xy 在支撐物外框內＋垂直接觸;前後/左右:桌面層、質心差分區 | SceneVerse(Jia et al., ECCV 2024):on 條件 (2) 取自官方 `support.py` 第 34–37 行;方向取自補充 A.2 Algorithm 1 與 `proximity.py` 第 5–44 行;條件 (1)(3) 為自訂 | 預測端 on;前後左右(GT 與預測共用) | arm 端 `on_rule_v6.py`、`sg_dir_sv.py` 檔頭;演變與反例見 arm 端 `TASK_SPEC.md` §16.9 |
| 11 下游規劃 | LLM 規劃迴圈＋檢查器回饋 | SayPlan(Rana et al., CoRL 2023, arXiv 2307.06135):任務與 prompt(附錄 J);LLM³(Wang et al., IROS 2024, arXiv 2403.11552v3):逐動作回饋句型(照其程式碼 `pb_env.py`);模型 Qwen2.5-14B-Instruct(4-bit) | 規劃與回饋 | arm 端 `llm_label/experiments/plan_stkb3_geo_20261022/LITERATURE_NOTES.md`(LLM³ 12-09 補讀 HTML 全文,程式碼這次未讀) |
| 11 下游運動 | MoveIt / OMPL RRTConnect(range 0.2)、直線下探/抬起 | 工具,無方法論文引用 | 夾取只從正上方 θ90(使用者 11-23 定、12-09 維持) | arm 端 `SPEC_grasp_top_only.md` |

## 各步驟結果與限制(2026-12-09 補)

使用者 12-09:「各步驟一定都有結果與限制 這些也都要說明」。每格數字都標出處檔;沒量過的寫「未量」。步驟 0–5 的出處是 `srp/RESULT_END2END.md`(舊檔),其他步驟的出處見各列。

| 步驟 | 結果(數字與出處) | 限制 |
|---|---|---|
| 0 資料集 | 4,898 場(nb 1,696/occb 1,640/stkb 1,562),物體實例 22,576,實際拍到 4,898 場(舊檔步驟 0「規模」) | 只用 YCB;stkb 的 N=3 只有 204 場(各 N 不平均);未見物品測試集尚未定案(缺口 5) |
| 1 視角 | A-2 驗證 39 個候選、通過 34 個、選 12 個(舊檔步驟 1) | el=20 候選全部沒通過,最低仰角 30°;方位角只涵蓋 86°–255°(手臂構不到另一側) |
| 2 拍攝 | 相機位置與規劃的誤差:中位數 0.926 mm,最大 1.466 mm(抽 720 筆,舊檔步驟 2) | 沒有深度檔(設計如此;只能靠步驟 6 估計) |
| 3 二維分割 | 每視角遮罩中位數 19 個,共 1,138,815 個(舊檔步驟 3);準確率 recall@0.5 0.992、meanIoU 0.925 | **準確率只在舊 367 場資料集上量過**;平衡資料集只量了覆蓋率;選 efficientvit_l2 的理由沒有紀錄 |
| 4 手臂剪影 | 4,898 場 × 12 張,沒有缺檔 | FK 剪影只蓋到實際可見夾爪的約 1/3(診斷用自製偵測器,舊檔步驟 4) |
| 5 Visual hull | 驗收 12/12 通過;佔據 voxel 數中位數 16,810(舊檔步驟 5) | 驗收只實作 T1–T7 和 T10,T8、T9 沒有;畫面外死區超過 5% 的 546 場排除(5.5);allow_miss=1 不是每組最佳(CLAUDE.md:occ5、stack3 用 am0 較好) |
| 6 MVS 深度 | 4,350 場設定一致、沒有缺漏 | **深度準確率未量**(沒有深度真值),只能透過步驟 7 間接量;授權只限非商業 |
| 7 修正殼 | 100 場抽樣:新增 voxel 中真實 67.4–70.0%;每物體只有 1 個連通塊的比例 35.5–44.5%(舊版原殼 17.4–40.4%)(`srp/stage4_probe/RESULT_mvs_surface_hull_n100.md`) | 鬼影比例 22.0–25.1%(舊版原殼 10.8–15.6%);只有 100 場抽樣;鬼影成因未驗證(缺口 2、3) |
| 8 語意分群 A | 逐物體:stkb 洩漏 >5% 552/6,375,occb、nb 為 0(`RESULT_formal_model_occmalisBCEmpdp005.md` §3);**逐群跨物體**:stkb 有真實 voxel 的群中 3,202/74,990(4.27%)含 ≥2 物體,其中主物體佔比 <80% 的 524 群;混入 voxel 約佔真實 voxel 1.91%;occb 2 群、nb 0 群(`srp/stage5_gnn/eval_mk/RESULT_A_grouping_cross_object.md`) | **網路只合併不拆**,這些混入之後修不掉;過切嚴重(碎片節點 stkb 68,625、occb 55,414、nb 55,613);全鬼影群 stkb 14,994、occb 12,360、nb 9,857;用 CLIP 外觀分類,偏離 plan Stage 2 的「幾何一致性」 |
| 9 三維實例分割 | OOF AUC 0.9913(5-fold,§1);最終:沒找到 stkb 115/6,375、occb 26/7,360、nb 4/6,127;洩漏 >5% stkb 560、occb 30、nb 4;只有 1 塊的物體 stkb 5,971、occb 7,322、nb 6,105(§3) | stkb 明顯最差;清 <50 會讓 stkb 的沒找到從 86 增到 115;零樣本(沒見過的物品)沒測;seed 之間的差異見 §5 |
| 10 場景圖 | 4,350 場(`eval_sg_pred_runs/bbox_occmalisBCEmpdp005p9_drop50_all_summary.json`):on recall 0.940、precision 0.844、F1 0.890;前後 F1 0.978;左右 F1 0.981;物體找到 19,717/19,862 | **on 的 FP 371 條全部來自碎片節點**(fp_rep 0),碎片實例 351 個;碎片會拿到跟本體不同的關係(§10);還沒寫成 RESULT 文件 |
| 11 下游 | P-P 244 題:成功 149、場景圖錯 61(其中碎片相關 25、名詞對到別的物體 34)、LLM 規劃錯 7、執行失敗 27(§10);e2e v2 c2 三輪成功 | 物理只跑 1 輪;執行失敗中 lift_fail 14 題(物體滑出);夾取只從正上方;回饋不會點名擋路物體;題目來自交叉驗證輸出,還不是新場景;實機只到 R3a |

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
- **3D IoU 一對一評估(2026-12-12,使用者同意規格)**:`eval_mk/eval_iou_gtbbox.py`(`--stage merge|final`)、`eval_mk/gen_iou_gtbbox_result.py` → `eval_mk/RESULT_iou_gtbbox_occmalisBCEmpdp005.md`;數據 `data/eval/srp_iou_gtbbox/`。
  GT = 訓練同一份 `srp_hull_gtbboxgrow_am1`;Hungarian 一對一、門檻 0.5/0.25(取自 ScanNet 官方評估程式;無信心分數故報 recall/precision/F1,不算 AP)。兩段都報(使用者):模型直接(網路合併後,評估 voxel = 有群號者)與後處理完(重長框後,評估 voxel = occupancy;預測重疊給最高成員,同夾取規則)。
  結果(seed 0,IoU 0.5,recall/precision):合併後 stkb 0.9434/0.6690、occb 0.9957/0.9903、nb 0.9993/0.9857;最終 stkb 0.9470/0.9173、occb 0.9957/0.9970、nb 0.9993/0.9969(三個 seed 全表見該檔)。stkb 最終有 1,887,935 個重疊 voxel(占 stkb occupancy 6.45%)依夾取規則改派。
  ⚠ 與上方「沒找到」(GT 網格歸屬、無 IoU 門檻)是不同真值與不同判定,數字不可互換。

## 10. 場景圖(下游,arm 端)

- 評估摘要:`/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115/eval_sg_pred_runs/bbox_occmalisBCEmpdp005p9_drop50_all_summary.json`(2026-11-30 產;4,350 場,GT 場景圖 `llm_label_sg_gt_v2`,物體對應 = GT 網格歸屬多數決)。尚未寫成 RESULT 文件。
- 下游 P-P(LLM 規劃 + 物理):~~正式模型規劃 244 題只完成 149 題、物理未跑(2026-12-05 查)~~ → **2026-12-08 已完成**(下段)。舊設定(BCE+MALIS s0)結果在 arm 端 `RESULT_pp_llm_bbox.md`。
- **P-P 正式結果(2026-12-08)**:arm 端 `llm_label/experiments/task_design_20261115/RESULT_pp_final_maxw1285.md`(`summarize_pp_final_maxw1285.py` 產)。244 題(場景在 4,350 場內;238 題 range0p2＋6 題夾取寬度上限 12.85 cm 重跑);預測場景圖 `occmalisBCEmpdp005p9_drop50`;LLM Qwen2.5-14B-Instruct;物理各 1 輪。
  成功 149、場景圖錯 61、LLM 規劃錯 7、執行失敗 27(歸因順序:場景圖錯 → LLM 規劃錯 → 執行失敗;規則見該程式 docstring)。
- **場景圖錯 61 題拆分(2026-12-09,只讀;arm 端 `task_design_20261115/RESULT_sg_error_fragment.md`,`summarize_sg_error_fragment.py` 產,含逐題表)**:碎片節點(GT 事後判定 node_role=frag)出現在名詞/目標/計畫中 25 題;無碎片但 CLIP 名詞對到另一個物體 34 題;名詞對但描述在預測圖上找不到唯一節點 2 題。碎片=25 為上限(同題可能有其他錯)。有碎片節點的場景 32/209(節點 38/970)。
  機制(讀程式確認):碎片是獨立節點,on 條件 (2)「質心 xy 在支撐物外框內」使上方物體不算壓在碎片上;方向用碎片自己的質心 → 例 stkb3_scene0198、stkb3_scene0009 目標被解析成碎片。使用者 12-09 決定**不改關係規則**(放寬 (2) 會讓並排誤判變多:v4 在 GT 35 組並排反例多判 17 條)。
- ⚠ arm 端 `RESULT_blocker_feedback.md`(12-09,P-P 幾何失敗是否被他物擋住)**未排除場景圖錯的題,數字不可引用**(33 題中 23 題屬場景圖錯);使用者 12-09 決定不重做,夾取維持只從正上方。
- 單次開啟全流程(e2e v2,拍照→感知→規劃→執行→判定,Webots 只開一次):arm 端 `llm_label/experiments/e2e_single_session_20261209/`(`SPEC_stage4_runtime_flow.md`、`run_session_v2.sh`、`RESULT.md` 第四段)。c1 與正式紀錄逐檔相同;c2 整段三輪成功(nb3_scene0094)。使用者 12-09 定案:實機與測試一律用此流程。
- 實機:arm 端 `SPEC_stage5_real_robot.md`。R0(網路/Dashboard)、R1、R2(夾爪 socket,OBJ 2 有物體停下)、R3a(URSim 5.16.1 執行軌跡,`task_design_20261115/SPEC_ursim_exec.md` §9)完成;R3b(實體手臂第一次動)待使用者在現場。

## 已知缺口

1. MobileSAMv2 在平衡資料集上的二維準確率未量(只有舊 367 場)。
2. 修正殼對 GT 的評估只有 100 場抽樣版(`RESULT_mvs_surface_hull_n100.md`);全量只有 `RESULT_formal_model…` §4 的組成表,沒有連通塊/新增 voxel 等指標。
3. 修正殼鬼影的成因(MVS 誤差 vs 離散化)未驗證。
4. 下游只用 seed 0(seed 1、2 只到最終實例);場景圖結果未成文;~~下游 P-P 未完成~~ P-P 12-08 已完成(§10),物理只跑 1 輪。
5. 現有下游(場景圖、P-P)用的是交叉驗證輸出、題目從全部場景出;下游改為「最終權重 + 新生成場景(可含訓練沒出現的物品)」的規格尚未寫(使用者 12-06 同意方向)。新場景的邊打分程式(讀最終權重)尚未寫。未見物品候選:GSO 1,033 個模型外框尺寸表 `srp/scene_gen/gso/gso_size_table.csv`(`srp/scene_gen/gso_size_table.py`;對照 38 個可搬 YCB `ycb_movable_size.csv`),尺寸合格(三邊落在 38 個可搬 YCB 範圍內)427 個,依名稱分組 `gso_candidates_grouped.csv`(`gso_group_candidates.py`,關鍵字分組為 Claude 判斷);排除哪些組待使用者決定。
   12-09 更新:使用者手動刪列後保留 194 個 → `srp/scene_gen/gso/gso_candidates_kept.csv`(來源與規則見 `gso_candidates_kept_meta.json`;刪 233 個)。逐一目視工具(`SPEC_gso_review.md`):`gso_fetch.py` 只下載 194 個的 obj/mtl/貼圖到 `data/assets/gso/`(`fetch_meta.json`),`worlds/gso_review{,2}.wbt` ＋ `controllers/gso_review_sup{,2}/` 把物體放到工作空間中心,`gso_go.sh <序號>` 切換;使用者在 `gso_review.csv` 填 use/note(194 列,12-09 尚未填)。
   **測試資料集尚未定案**。已定方向(12-06):最終權重 full_es＋新生成場景＋涵蓋表,題目只從新場景出;「未見」＝沒參與訓練的物品。未決:涵蓋表維度與每格題數;第一版只用 YCB 或加 GSO(等目視結果);未分組 4 個去留;新場景評分程式未寫。

## 變更紀錄

| 日期 | 步驟 | 改了什麼 | commit |
|---|---|---|---|
| 2026-12-06 | 全部 | 建檔 | ca6bb69 |
| 2026-12-06 | — | 加維護規則與本變更紀錄 | 6fb013f |
| 2026-12-06 | 9 | 補跑正式設定 seed 1、2(含長框、重長框、逐段記錄);RESULT_formal §5 加三 seed 比較;缺口 4 改寫 | 126cc8c |
| 2026-12-06 | 9 | 補訓練最終權重(--mode full,10% 驗證);run_formal_pipeline.sh 加 full 步驟;缺口 5 | 2d4eef8 |
| 2026-12-07 | 缺口 5 | 新增 GSO 尺寸表(未見物品候選的前置) | 071676f |
| 2026-12-07 | 缺口 5 | GSO 尺寸合格 427 個依名稱分組 | 84401aa |
| 2026-12-09 | 全部 | 加「各步驟參考文獻」表(只列 repo 內可查出處,未記者標待補) | 81c6bf0 |
| 2026-12-09 | 10 | P-P 正式結果(12-08)取代「未完成」;場景圖錯 61 題拆分(碎片 25)、不改關係規則;blocker 統計不可引用;e2e v2 與實機 R0–R3a 進度;缺口 4 改寫 | 81c6bf0 |
| 2026-12-09 | 缺口 5 | GSO 194 個保留名單、目視工具與 gso_review.csv;測試集未定案與未決項目 | 81c6bf0 |
| 2026-12-09 | 全部 | 加「各步驟結果與限制」表(0–11 步各一列,數字附出處);新增分群 A 逐群跨物體統計 `eval_mk/RESULT_A_grouping_cross_object.md` | 4139692 |
| 2026-12-12 | 9 | 新增 3D IoU 一對一評估(對訓練用 GT 長框;合併後與最終兩段;三個 seed) | 005423a |
| 2026-12-16 | 9 | 參考文獻補 BISSG(Liu et al., IJCAI 2022)閱讀筆記 `stage5_gnn/NOTES_bissg_20261216.md`;註明 MALIS 節點對範圍與 BISSG 不同 | 與筆記同一 commit |
