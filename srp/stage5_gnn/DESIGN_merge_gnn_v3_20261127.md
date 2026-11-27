# 合併 GNN 重新設計(v3)— 每個元件附依據(2026-11-27 草稿,待使用者確認)

> 起因:現行 GNN(model.py / model_v2.py)兩個核心設計沒有依據 —— 邊沿用合併規則的 conn3d(為 GBM precision 設的閘門),
> 邊輸入是自創的「接觸處點雲」(無論文、無消融),保留小碎塊後 54% 碎片沒有候選邊(`eval_mk/` 實測)。
> 規則:每個選擇附出處(論文章節 / 我們的實測);沒依據的標 **待驗證**;使用者確認後才寫程式。
> 閱讀程度:
> - Hui et al. NeurIPS 2022:正文全文 + 補充 §B(本機 pdftotext);程式碼未公開(github.com/fpthink/GraphCut 只有 README)。
> - Landrieu & Simonovsky CVPR 2018(SPG):正文 §1–5 + 附錄 A–D(ar5iv);程式碼未讀。
> - CLIP→3D 的做法:`RESEARCH_clip_feature_3d_grouping_20261125.md`(OpenScene/OpenMask3D/UnScene3D/SAI3D/MaskClustering 全文+程式碼)。
> - plan/pipeline_and_experiments.md §Stage 4:「edge-conditioned message passing(NNConv/TransformerConv)2–3 層」;
>   §Stage 3 節點特徵列「OBB、體積、質心、CLIP embedding」、邊特徵「相對位移、距離、垂直高差、尺寸比…重力對齊」——
>   那是**物體關係** GNN 的規格;本檔是它之前的**合併** GNN,plan 沒有直接規範,但特徵設計對齊同一精神。

## 0. 任務

輸入:語意分群後的群(過切);輸出:每對候選群「是否同一物體」→ 合併。
= Hui 2022 的「edge score → 切邊 → BFS 得實例」(§3.1、§3.2.1),方向相反(他們切、我們併,等價)。
差異:Hui 用監督式語意類別刪掉「不同類別」的邊(Algorithm 1、§3.2.1);我們零樣本,**不能用類別**,只能用 CLIP 特徵的相似度當輸入。

## 1. 圖怎麼建(哪些群之間有邊)

| 選項 | 依據 | 每個群都有鄰居? | 備註 |
|---|---|---|---|
| (a) 現行 conn3d(2D 相鄰 ∧ 3D 6 鄰接) | 我們自己的合併規則閘門(memory merge-decision-geometric-ceiling:無閘門 precision 0.979→0.866,**GBM/手工規則時代**) | 否(54% 碎片無邊) | 淘汰原因見起因 |
| (b) 座標空間 k 近鄰 | Hui §1:「construct the superpoint graph by linking the k-nearest superpoints in the coordinate space」;**主圖的 k 值原文未寫**(k=4 是 §3.1.1 的局部 k-NN 圖) | 是 | 距離用群座標(Hui 用 superpoint 座標 x_u) |
| (c) Voronoi 相鄰 | SPG §3.2、Eq.(2):兩 superpoint 只要 Voronoi 圖上有邊即相鄰;Table 6(d) 不限距離最好(62.1 vs 1 m 61.0) | 是 | 我們的對應:hull 表面 voxel 依最近群分區,分區相鄰即有邊 → **自然跨過沒群號的 voxel** |

**決定(使用者 11-27):(c),距離用「沿 hull 表面走的步數」**(只在表面 voxel 上分區,不跨空氣)。
實測(`eval_mk/diag_voronoi_graph.py`,435 場,合併前群 21,731 個):沒有任何邊的群 170(0.8%);
碎片直連自己物體主群 Voronoi 69%(conn3d 27%)、2 步內 96%;邊 47,395(conn3d 10,322);不同物體邊 2,701(5.7%)。

## 2. 節點特徵

| 項目 | 依據 | 我們怎麼做 |
|---|---|---|
| 幾何形狀 | SPG §3.3:PointNet 嵌入 superpoint 點(位置正規化 + 顏色 + 5 幾何特徵),max-pool 後附直徑;Hui 補充 §B:sparse conv 3D U-Net(32 維)→ superpoint 平均 → ECC | PointNet 吃群的表面 voxel 相對座標(現行即是);加群大小/直徑(SPG) |
| **語意(CLIP)** | 零樣本需求(memory zero-shot-objects);CLIP 合成到 3D 單位的作法見 RESEARCH 筆記:OpenMask3D 每實例取前幾視角裁切平均、UnScene3D 每 segment 平均 | **決定(使用者 11-27):加權平均(UnScene3D 式)**——每群 = 其 voxel 在 `srp_voxel_clipidx_am1` 對到的遮罩 donut CLIP 特徵,依像素數加權平均(OpenMask3D 為整段影片每 10 張取 1、每遮罩取可見點最多的前 5 張:`openmask3d_*.yaml` top_k 5 / frequency 10、`compute_features_scannet200.py#L38`;我們只有 12 視角,不採) |
| 顏色 | SPG 有用 RGB(附錄 A);消融 Table 6(b) 是「幾何特徵」不是顏色,**顏色單獨的貢獻原文沒量** | 先不加(待驗證) |

## 3. 邊特徵(從兩個節點算,任意兩群都可算)

| 項目 | 依據 |
|---|---|
| 質心位移、兩群間最短距離、垂直高差 | SPG Table 1(mean/centroid offset);Hui Eq.(3) 的 d_uv(位移後座標的 L2 距離);plan §Stage 3「相對位移、距離、垂直高差」 |
| 長度/面積/體積/點數比(log) | SPG Table 1(共變異數特徵值);plan「尺寸比」 |
| CLIP 相似度(cosine) | 取代 Hui 的「類別相同才保留邊」(§3.2.1);零樣本只能比相似度 |
| 鄰域上下文(兩端各取 k 個鄰居做 cross-graph attention) | Hui §3.1.1、Eq.(1)(2)。消融 §4.3:k=2/4/8/16 的 AP 為 52.0/52.2/51.4/50.8(k=4 最好);Table 4:只用相鄰兩節點特徵 50.1、加座標空間 50.9、加特徵空間 51.5、兩者 52.2 |

**接觸處點雲**:無依據,**不放**。若要保留,必須做消融證明(現行 vs 拿掉)。

## 4. 節點與邊怎麼交換資訊

- ECC / NNConv:邊特徵產生濾波器調整鄰居訊息。依據:SPG §3.4(GRU+ECC,10 輪)、Hui §3.1(ECC 抽 superpoint 特徵,引用 Simonovsky & Komodakis 2017)、plan §Stage 4(NNConv 2–3 層)。
- 層數:plan 寫 2–3 層;SPG 10 輪是 GRU 迭代。**先 2 層**(與 plan 下限一致),層數列為消融軸。
- 邊分數:MLP([h_u, h_v 的對稱組合, 邊特徵]) → sigmoid(Hui Eq.(3) 形式);x/y 交換不變。

## 5. 損失

- BCE(Hui L_edge)。標籤 = 3D GT-bbox 多數決(使用者 11-26 決定);群無物體 → 邊不進損失。
- Hui 的 geometry-aware loss(L_area + L_feat)是邊側最大增益:Table 5 只有 L_edge 47.8 → 兩者 52.2(AP)。
  需要「每群所屬 GT 物體與其中心」——GT-bbox 標籤可提供。**列為第二步**(先把建圖與特徵做對)。

## 6. 推論

- 現行 merge_gbm_guard(p>0.90 的邊 union-find + 守衛 θ 1.01)。Hui 用 0.5 切邊 + BFS(§3.2.1)。
  p=0.90 是在舊資料上選的,**新資料要在驗證集上重選**,並在可比操作點比(memory tradeoff-metric-need-matched-operating-point)。

## 7. 評估(只看網路能控制的)

1. 邊層級:OOF precision / recall / AUC(同一批候選邊)。
2. 合併前 vs 合併後(同一上游):只計有群號的 voxel,GT-bbox 四分帳的碎片、洩漏變化。
3. 端到端:GT-bbox 四分帳(既有 stack_leak_nosep.label_stats),與 c4 同場比;沒群號另列(屬上游,不算網路)。

## 8. 待使用者決定(1、2 已決定,見上;3、4 依建議先不做,列第二步)

1. 建圖用 (c) Voronoi 相鄰?(先量覆蓋率再定)
2. 節點 CLIP 特徵的合成方式採哪篇的(OpenMask3D 式 / UnScene3D 式)?
3. 邊特徵先用 SPG 幾何 + CLIP 相似度,Hui 的 cross-graph attention 放第二步?
4. geometry-aware loss 放第二步?

## 9. 實作規格(待使用者確認後才寫程式;全部新檔,不改現有程式)

**資料**(全用現成,同 mk 那次):hull `srp_hull_mv2_v12_am1`;合併前群 `srp_hull_semclusterMKks_r640f16_am1_{g}`;
CLIP 索引 `srp_voxel_clipidx_am1`(舊 hull 上建,與 hull 一致)+ 每視角 `mobilesamv2_fast/<場>/<視角>/clip_donut_feats.npy`;
標籤 `srp_hull_gtbboxgrow_am1`;場景 `scenes_mk_4350.txt`。

1. `build_graph_v3.py` → `data/eval/gnn_graph_v3/<場>.npz`(每場一檔)
   - 節點 = 合併前的群。節點點雲 = 群的表面 voxel 相對群質心座標(單位 voxel,同現行)。
   - 節點純量:log(voxel 數)、直徑(最遠兩 voxel 距離,單位 voxel)。
   - 節點 CLIP:群內每個 voxel 的 clipidx 條目(e_first>0 且 e_feat_ok),遮罩特徵先 L2 正規化,依 e_first 像素數加權平均,再 L2 正規化;
     沒有任何條目的群 → 零向量 + 旗標 1。
   - 邊 = 沿表面 Voronoi 相鄰(同 diag_voronoi_graph.py 的分區與平手規則)。
   - 邊特徵(對稱化):|質心位移| x/y/z(3)、兩群 voxel 最短距離(1)、|log 比|:長度 λ1、面積 λ1λ2、體積 λ1λ2λ3(共變異數特徵值)、voxel 數(4)、CLIP cosine(1)= 9 維。
   - 標籤 y = 兩群 GT-bbox 多數決物體相同;任一群無物體 → y = −1(不進損失);GEX → 同現行排除。
   - 一致性:邊表與 diag_voronoi_graph 的 Voronoi 邊數逐場相同(435 場抽查);每群特徵無 NaN。
2. `model_v3.py`:節點 = PointNet(座標)128 維 ⊕ MLP(CLIP 512→64)⊕ 2 純量 → 線性到 128;NNConv(邊 MLP 吃 9 維)2 層、mean 聚合;
   邊分數 = MLP([h_u+h_v, |h_u−h_v|, MLP(邊特徵)]) → sigmoid。
3. `train_v3.py`:5-fold GroupKFold(依場景)、BCE、lr 1e-4、plateau、precise-BN、epochs 100、es-patience 10(同 c4)→ OOF 分數。
4. 合併:merge_gbm_guard.py(候選邊 = 分數檔的 key = 新的 Voronoi 邊),θ 1.01;p 報兩個點:0.5(Hui §3.2.1)與 0.9(c4),不逐格掃。
5. 評估:§7 三項;與 mk(conn3d+接觸點雲)和 c4 同 4,350 場比。
6. 先 20 場跑通(建圖→訓練 2 epoch)再全量。估時:建圖未量;訓練以 mk(約 108k 邊、55 分)推,邊約 4.6 倍 → 待實測。
