# SAM-Graph 式點 prompt 邊分數 vs 全自動遮罩邊分數(stkb 20 場)

> ⚠ **不可當依據(2026-12-17 使用者指出)**:本檔只量「邊分數」對同/異物體的 AUC,是邊層級指標,**不代表 3D 實例分割結果**(合併有傳遞性;97% 算不出分數的邊對實例的影響完全沒量到)。論文本身以實例層級 AP 評估。要判斷此做法有無用,須照論文用法產生實例、再用與正式模型相同的實例層級評估。本檔數字只能描述「邊分數本身的分佈」。

- 產生:`srp/stage5_gnn/samgraph_prompt_edge_summary.py`(2026-12-16T23:54:33);來源 `data/eval/samgraph_prompt_edge_stkb/`(`samgraph_prompt_edge_probe.py`)。
- 場景:stkb3_scene0001, stkb3_scene0003, stkb3_scene0004, stkb3_scene0005, stkb3_scene0006, stkb3_scene0007, stkb3_scene0008, stkb3_scene0009, stkb3_scene0010, stkb3_scene0011, stkb3_scene0012, stkb3_scene0013, stkb3_scene0014, stkb3_scene0015, stkb3_scene0016, stkb3_scene0018, stkb3_scene0019, stkb3_scene0020, stkb3_scene0021, stkb3_scene0022
- build_meta(各場相同,去掉 scene/when):`{"arm": "srp_arm_masks", "auto_masks": "instances.json instances[].masks 原始遮罩檔聯集(非甜甜圈)", "bound_erode": 2, "captures": "captures_fast", "depth": "mvsanywhere/r640_dr", "graph": "gnn_graph_mvssurf_occ", "inst": "srp_hull_semclusterMVSSe2_r640f16_am1_stkb", "k_pts": 5, "min_cc": 100, "mv2_auto": "mobilesamv2_fast", "sam": "MobileSAMv2 efficientvit_l2 + Prompt_guided_Mask_Decoder, 點 prompt, multimask=True, select_mask 同 SAM-Graph", "script": "srp/stage5_gnn/samgraph_prompt_edge_probe.py", "views": ["view_el30_az135", "view_el30_az195", "view_el30_az210", "view_el30_az240", "view_el45_az135", "view_el45_az225", "view_el60_az180", "view_el60_az195", "view_el60_az255", "view_el75_az105", "view_el75_az225", "view_el90"], "w": "max(|A∩B|/|A|,|A∩B|/|B|);prompt c_v=2D距離×iou_a×iou_b;auto c_v=2D距離;沒共同視角=NaN"}`

## 圖例(欄位定義;12-16 使用者指出原表看不懂後補)

- **命名**:「邊分數」= 論文原名 edge weight(圖論用語:圖上這條邊帶的值),內容是同物體分數。本探測只對應論文「直接拿它判斷」的用法(表 3 w/o GNN、附錄 H Graph partition),**不回答**它當 GNN 輸入時的貢獻。
- **一條邊** = 一對相鄰的語意分群實例 (a, b)(`gnn_graph_mvssurf_occ` 的邊)。
- **單視角分數** = 兩實例遮罩 A、B 的重疊像素數 ÷ 較小那張的像素數(= max(|A∩B|/|A|, |A∩B|/|B|)),無單位、0～1;1 = 小的整張落在大的裡面,0 = 不重疊。
- **邊分數(w)** = 兩實例都看得到的視角上,單視角分數的加權平均(各視角的平均係數 c_v——點 prompt:c_v = 2D 距離 × 兩張遮罩 iou_pred;全自動:c_v = 2D 距離)。
- **w_prompt**:A、B 為實例可見區域取 5 點 → MobileSAMv2 點 prompt 新出的遮罩。**w_auto**:A、B 為 instances.json 記的該實例全自動來源遮罩聯集。
- **AUC**(0.5～1):隨機抽一條同物體邊與一條不同物體邊,同物體那條分數較高的機率;0.5 = 亂猜。
- **同物體平均 / 不同物體平均**:該類邊的 w 平均(0～1)。
- **≥0.5 / ≥0.9 欄**:w 達門檻的邊數 / 該類邊總數。
- **NaN**:兩實例沒有任何一個視角都有 ≥100 像素可見區域,依 SAM-Graph 規則不給 prompt,分數算不出來。

## 分母與排除

| 項目 | 邊數 | 同物體 | 不同物體 |
|---|---|---|---|
| e_y ∈ {0,1} 全部 | 3198 | 2825 | 373 |
| 有 w_prompt(兩實例有共同可見視角) | 93 | 53 | 40 |
| w_prompt 與 w_auto 都有 | 88 | 48 | 40 |
| 沒有 w_prompt(NaN) | 3105 | 2772 | 333 |

另外排除:e_y=-1(無物體)0 條、e_y=-2(GEX)0 條。

## AUC(正類 = 同物體)

| 邊集合 | 分數 | 邊數 | AUC |
|---|---|---|---|
| 兩者都有 | w_prompt(加權平均,c=距離×iou×iou) | 88 | 0.8323 |
| 兩者都有 | w_auto(加權平均,c=距離) | 88 | 0.8279 |
| 兩者都有 | w_prompt 不加權平均 | 88 | 0.8281 |
| 兩者都有 | w_auto 不加權平均 | 88 | 0.8299 |
| 全部 e_y∈{0,1},NaN 記 0(論文規則) | w_prompt | 3198 | 0.4563 |
| 全部 e_y∈{0,1},NaN 記 0(論文規則) | w_auto | 3198 | 0.4744 |

## 分佈(兩者都有的邊)

| 分數 | 同物體平均 | 不同物體平均 | 同物體 ≥0.5 | 不同物體 ≥0.5 | 同物體 ≥0.9 | 不同物體 ≥0.9 |
|---|---|---|---|---|---|---|
| w_prompt | 0.959 | 0.668 | 47/48 | 28/40 | 45/48 | 18/40 |
| w_auto | 0.645 | 0.090 | 31/48 | 2/40 | 26/48 | 0/40 |

共同可見視角數(有 w_prompt 的邊):中位數 4、最小 1、最大 12。

## 結論(只限本數據;手寫,2026-12-16)

- 規格:使用者 12-16 同意(對話中「好」);1 場 sanity(stkb3_scene0001 疊圖 `data/eval/samgraph_prompt_edge_stkb/viz/`)後跑前 20 場(依場景名排序,**全是 stkb3**)。
- **能算的邊只有 93/3198(2.9%)**:語意分群實例多數是小碎片,照 SAM-Graph 規則(可見區域 <100 像素不給 prompt)在 12 視角都取不到點,邊分數 NaN。
- 在兩者都能算的 88 條邊上,點 prompt(AUC 0.832)與全自動遮罩(0.828)**區分力相當**;不加權平均也一樣(0.828 / 0.830)。
- 兩者錯在不同方向:點 prompt 對不同物體也常給高分(不同物體 ≥0.9:18/40);全自動遮罩對同物體常給低分(同物體 ≥0.9:26/48)。
- 【待驗證假設】點 prompt 對不同物體給高分,是 MobileSAMv2 把疊在一起的物體當成一個物體出遮罩;未逐案看圖確認。
- 限制:88 條邊、只有 stkb3;不代表 stkb4–6 與全量(stkb 共 1,330 場:stkb3 195、stkb4 344、stkb5 332、stkb6 459)。

## 附:三種尺度分別算分數(2026-12-17,實驗前分析;同樣只描述分佈,不代表實例分割)

- 腳本 `srp/stage5_gnn/samgraph_multiscale_probe.py`(取點/可見區域/模型 import 自 probe,不改);輸出 `data/eval/samgraph_multiscale_stkb/`;同 20 場。
- 分數_k = 兩實例都取尺度 k(decoder multimask 輸出序)遮罩時的 |A∩B| / min(|A|,|B|),0～1;每對 = 可算視角的平均(不加權)。
- 標籤 = 分群 A 實例主物體(meshowner,`A_grouping_groups.csv`);只取兩端都有真實 voxel、至少一個共同可見視角的相鄰對:同物體 53、不同物體 40。
- 輸出序 0/1/2 面積遞增的比例:838 張中 99.3%(所以稱小/中/大)。iou_pred 中位數 0.895 / 0.961 / 0.961。

| 尺度 | 類別 | 對數 | 平均分數 | ≥0.5 | ≥0.9 | ≤0.1 |
|---|---|---|---|---|---|---|
| 小(0) | 同物體 | 53 | 0.172 | 8 | 2 | 35 |
| 小(0) | 不同物體 | 40 | 0.005 | 0 | 0 | 39 |
| 中(1) | 同物體 | 53 | 0.576 | 33 | 18 | 14 |
| 中(1) | 不同物體 | 40 | 0.093 | 2 | 0 | 31 |
| 大(2) | 同物體 | 53 | 0.986 | 53 | 52 | 0 |
| 大(2) | 不同物體 | 40 | 0.751 | 32 | 22 | 4 |

(≥0.5 等欄 = 分數達門檻的對數,分母為該列對數。)
