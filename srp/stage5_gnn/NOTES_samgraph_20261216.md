# SAM-guided Graph Cut（SAM-Graph）閱讀筆記：3D、多視角 2D 遮罩、過切 → GNN 學合併（2026-12-16）

> 新檔（使用者 12-16 同意規格：「好」）。起因：使用者問「到底有沒有人做 3D、多視角 2D 遮罩、過切後學合併」；我先前回答「沒有」只是「我讀過的裡面沒有」，沒搜尋過。12-16 搜尋一輪找到本篇。
> 標記：**【論文】** 原文（附節／式／表）；**【程式碼】** 官方 repo（附檔案:行號）；**【對照我們】** 以我們的程式碼／文件為事實來源；**【待驗證假設】** 未驗證，不可當結論引用。
> 不寫「要不要改我們模型」的建議、不提實驗（使用者規格）。

## 0. 來源與讀到的程度

| 項目 | 內容 |
|---|---|
| 論文 | Haoyu Guo, He Zhu, Sida Peng, Yuang Wang, Yujun Shen, Ruizhen Hu, Xiaowei Zhou, *SAM-guided Graph Cut for 3D Instance Segmentation*, ECCV 2024 |
| PDF | https://arxiv.org/pdf/2312.08372v3（arXiv v3，2024-08-02），sha256 `156befe39a8203c58c1174718c715278d1b2f4cb325185adf63b8dc6eb95735d`；`pdftotext -layout` 轉文字 1,044 行，**我自己逐行讀完** |
| 論文讀到的程度 | 正文 §1–§6、Discussion、參考文獻、附錄 A–K、表 1–7 全讀。**圖 1–7 的影像沒看**（只讀圖說）。式 (1) 抽出的文字前面沒有負號，照原樣記錄 |
| 程式碼 | https://github.com/zju3dv/SAM-Graph ，commit `b3905720a985359c3652a569c4f76585bdf18245`（2026-09-15，repo 只有這一個 commit），`git clone --depth 1` |
| 程式碼讀到的程度 | 全部 8 支腳本共 661 行**全讀**：`scripts/run.py`、`sam_encoder_feature.py`、`superpoint_projection.py`、`predict_masks.py`、`build_graph_structure.py`、`node_feature.py`、`edge_weights.py`、`render_depth.py`，以及 `README.md`、`requirements.txt` |
| **程式碼沒有釋出的部分** | README TODO 未勾：「Segmentation with / without GNN」「Processing of point clouds」。`run.py:99–111` 的 `graph_segmentation.py` 是註解掉的 TODO，repo 裡沒有這支。所以 **GNN 架構、偽標籤產生、訓練、損失、最終合併都只有論文描述，沒有程式碼可核對** |
| 授權 | repo 標「Project Registration License v1.0」（commit 訊息），授權內容未讀 |

> **用語**:論文的 edge weight 是圖論用語(圖上這條邊帶的值),內容是 0～1 的同物體分數,不是模型裡乘在某處的權重;它有兩種用法:直接過門檻判斷(表 3 w/o GNN、附錄 H),或當 GNN 的 MLP 輸入(附錄 D)。本檔「邊權重」皆指此。

## 1. 四條件判定（條件為 12-16 先定好再搜尋）

| 條件 | 結果 | 原文 |
|---|---|---|
| C1 輸出是 3D 實例 | 符合 | §3：「Given 3D geometry and calibrated multi-view images of a scene, our goal is to obtain its 3D instance segmentation.」 |
| C2 輸入用多視角 2D 遮罩 | 符合 | §1：「The edge weights of the graph are obtained by projecting graph nodes onto multiple views, using the prompt mechanism of SAM to predict multi-view masks, and calculating the intersection of corresponding masks.」 |
| C3 先把 3D 過切成小片段 | 符合 | §3：「We first perform over-segmentation on the 3D geometry to generate a set of superpoints」 |
| C4 合併由訓練過的模型決定 | 符合（論文）；**程式碼未釋出** | §3.3：「we feed the graph model into a graph neural network (GNN) before segmentation … can predict edge affinity scores」；「we apply the same segmentation method based on the predicted affinity scores」 |

## 2. 設定對照

| 項目 | SAM-Graph | 我們（occmalisBCEmpdp005） |
|---|---|---|
| 維度 | 3D | 3D |
| 3D 幾何從哪來 | 現成 mesh／點雲：「through depth cameras/laser scanners … or LiDAR」（§3.1）；ScanNet 用 BundleFusion 重建、ScanNet++ 用 Faro 雷射掃描（§5.1） | 12 視角 MobileSAMv2 前景雕 visual hull（5 mm、allow_miss=1）＋ MVSAnywhere 估計深度修正殼；**不用深度感測器**（CLAUDE.md、`DESIGN_formal…` §1） |
| 視角 | ScanNet 影片幀等（每場視角數論文未寫）；偽標籤要求至少 10 視角同時可見（§4） | 每場 12 視角（A-3 挑選） |
| 過切方式 | **幾何**：mesh 用 ScanNet Segmentator（法向量 + Felzenszwalb graph cut），點雲用 Guinard 2017（附錄 A） | **語意**：甜甜圈遮罩 CLIP 分群 → MVS 點投票 → 同類 26 連通（分群 A） |
| 2D 遮罩怎麼來 | **每個 superpoint 投影到每個視角，取 5 個點當 prompt 跑 SAM**，每個 superpoint 每視角得一張遮罩（§3.2、附錄 B） | MobileSAMv2 **全自動**遮罩（不以 3D 片段當 prompt） |
| 監督 | 無人工 3D 標註；用 CropFormer 2D 遮罩產生的**偽標籤**（§3.3） | 模擬器 GT 長框多數決標籤（`build_node_obj.py`） |
| 訓練資料 | ScanNet200 訓練集 1,201 場；測 ScanNet200 312 場、ScanNet++ 50 場、KITTI-360 61 場（§5.1） | 4,350 場（stkb／occb／nb），5-fold 依場景交叉驗證 |
| 場景 | 室內房間、室外街景 | 桌面雜亂物體（堆疊／遮擋／一般） |
| 評估 | class-agnostic AP（mAP、AP50、AP25），排除地板、牆與未標註區（附錄 F） | 找到／過切／沒分開、3D IoU 一對一 |

## 3. 方法逐步

| 步驟 | 【論文】 | 【程式碼】 |
|---|---|---|
| 過切 | 附錄 A：ScanNet 直接用官方 over-segmentation（KThresh 0.01、segMinVerts 20）；ScanNet++ 用 KThresh 0.2、segMinVerts 500；KITTI-360 用 Guinard（ρ = 0.1） | `run.py:48` 範例資料跑 `segmentator mesh 0.2 50`（segMinVerts **50**，與附錄 A 的 ScanNet++ 500 不同；範例資料是哪個資料集 repo 沒寫） |
| 建圖（誰跟誰相鄰） | §3.1：「Two superpoints are considered as adjacent if their distance is within a predefined threshold.」（值未寫） | `build_graph_structure.py:25–49`：每個 superpoint 隨機取最多 50 個頂點，兩兩最近距離 **< 0.3** 就連邊（單位同 mesh 座標） |
| 投影與可見性 | §3.2：先選兩個 superpoint 都可見的視角，沒有就權重 0；可見性怎麼判斷未寫 | `superpoint_projection.py:139–153`：用 pytorch3d 光柵化 mesh；像素所在三角形的三個頂點必須屬同一 superpoint，否則（superpoint 邊界）當背景。`predict_masks.py:119` 再刪掉 < 100 像素的連通塊。邊權重只在兩個 superpoint 都有 prompt 的視角計算（`edge_weights.py:183–187`） |
| SAM prompt | §3.2、附錄 B：每個投影取 k = 5 個點，用距離轉換從中心往外、避開邊界 | `predict_masks.py:24–41`、L121：同附錄 B；L128–133 `multimask_output=True` 出 3 種尺度 |
| 遮罩選擇 | 附錄 C：偏好最大遮罩，信心差在 0.05 內就選大的 | `edge_weights.py:16–22`：與附錄 C 一致 |
| **邊權重** | §3.2：w = max(\|A∩B\|/\|A\|, \|A∩B\|/\|B\|)；跨視角加權平均，權重 = 兩遮罩 SAM 信心 × 兩 superpoint 投影的 2D 距離，再 L1 正規化 | `edge_weights.py:24–30`（加權平均）、L64–69（IoU、ioa、iob）：權重 = max(ioa, iob) × 2D 距離 × 兩個信心，除以 Σ(2D 距離 × 兩個信心)。與論文一致 |
| 節點特徵 | §3.2：在各視角的投影範圍內隨機取點，插值 SAM encoder 特徵，所有視角平均 | `node_feature.py:28–54`：在**那 5 個 prompt 點**上雙線性插值 SAM encoder 特徵圖（64×64，256 維），點取平均，再對視角取平均 |
| GNN | 附錄 D：5 層 GCN（輸入 256、隱藏 128、輸出 128）＋ 3 層 MLP（輸入 257 = 兩節點 GCN 特徵 + 1 個邊權重，隱藏 128，輸出 1） | **未釋出** |
| 偽標籤 | §3.3、§4：每個視角跑 CropFormer；兩個 superpoint 至少 10 視角同時可見、且每個視角都「同一遮罩」或都「不同遮罩」才當正／負標籤 | **未釋出** |
| 損失 | 式 (1) BCE（偽標籤邊）；式 (2) L_reg = \|w_SAM − 0.5\| · L1(s, w_SAM)（沒有偽標籤的邊，讓預測貼近 SAM 邊權重，w_SAM 越接近 0 或 1 罰越重）；L = L_BCE + L_reg | **未釋出** |
| 訓練 | §4：PyTorch + PyG，ScanNet200 偽標籤訓練 200 epoch，A6000 約 20 分鐘；學習率、optimizer、batch 未寫 | **未釋出** |
| 推論合併 | 附錄 E：親和度低於門檻 → 不連；高於門檻時再看兩點間長度 2 的路徑，「一高一低」的比例超過門檻 → 不連；之後 union-find。兩個門檻值都未寫 | **未釋出** |
| 深度 | 論文沒提感測深度 | README 輸入圖列「sensor depth」，說「depth difference」步驟可選，用在 mesh 有大洞時；repo 沒有這支。`render_depth.py` 存在但 `run.py` 沒呼叫，且 L58 用到 parser 沒定義的 `args.superpoint_projection_path` |

## 4. 結果與消融（全部照原表）

**表 1 三個資料集（mAP / AP50 / AP25）**

| 方法 | ScanNet200 | ScanNet++ | KITTI-360 |
|---|---|---|---|
| Felzenswalb | 4.8 / 9.8 / 27.5 | 8.8 / 16.9 / 36.1 | – |
| Guinard | 2.9 / 8.2 / 33.1 | 4.3 / 10.6 / 32.3 | 9.3 / 18.9 / 39.6 |
| SAM3D (w/o ensemble) | 12.1 / 28.6 / 54.1 | 3.0 / 7.9 / 22.3 | 4.6 / 10.6 / 26.0 |
| SAM3D (w/ ensemble) | 20.9 / 34.8 / 51.4 | 9.3 / 16.6 / 29.5 | 13.0 / 24.2 / 41.1 |
| Ours + NCuts | 15.7 / 31.7 / 59.0 | 10.1 / 18.6 / 34.7 | 19.5 / 30.2 / 45.0 |
| Ours + DBSCAN | 10.3 / 18.6 / 27.8 | 10.5 / 17.2 / 25.0 | 20.5 / 31.4 / 42.1 |
| Ours (w/o GNN) | 19.7 / 37.7 / 61.6 | 13.7 / 25.2 / 43.0 | 22.6 / 36.2 / 48.5 |
| Ours (w/ GNN) | 22.1 / 41.7 / 62.8 | 15.3 / 27.2 / 44.3 | 23.8 / 37.2 / 49.1 |

**表 2 與監督式 Mask3D 比（mAP / AP50 / AP25）**

| 測試集 | 方法 | 訓練資料 | 結果 |
|---|---|---|---|
| ScanNet200 | Mask3D | GT of ScanNet200 | 53.3 / 71.9 / 81.6 |
| ScanNet200 | Mask3D | GT of ScanNetV2 | 45.1 / 62.6 / 70.5 |
| ScanNet200 | Ours (w/o GNN) | – | 19.7 / 37.7 / 61.6 |
| ScanNet200 | Ours (w/ GNN) | Pseudo-GT of ScanNet200 | 22.1 / 41.7 / 62.8 |
| ScanNet++ | Mask3D | GT of ScanNet200 | 4.6 / 10.5 / 22.9 |
| ScanNet++ | Mask3D | GT of ScanNetV2 | 3.7 / 7.9 / 15.6 |
| ScanNet++ | Ours (w/o GNN) | – | 13.7 / 25.2 / 43.0 |
| ScanNet++ | Ours (w/ GNN) | Pseudo-GT of ScanNet200 | 15.3 / 27.2 / 44.3 |
| KITTI-360 | Mask3D | GT of ScanNet200 | 0.2 / 0.9 / 7.0 |
| KITTI-360 | Mask3D | GT of ScanNetV2 | 0.3 / 1.0 / 8.0 |
| KITTI-360 | Ours (w/o GNN) | – | 22.6 / 36.2 / 48.5 |
| KITTI-360 | Ours (w/ GNN) | Pseudo-GT of ScanNet200 | 23.8 / 37.2 / 49.1 |

**表 3 圖切割消融（ScanNet200，mAP / AP50 / AP25）**

| 設定 | 結果 |
|---|---|
| w/o GNN | 19.7 / 37.7 / 61.6 |
| w/o node features | 19.4 / 37.5 / 61.3 |
| w/o edge weights | 10.1 / 21.5 / 42.2 |
| w/o regularization loss | 19.9 / 38.1 / 61.4 |
| our full method | 22.1 / 41.7 / 62.8 |

原文 §5.3：「Node features have a certain impact … while edge weights have a very significant impact, almost playing a dominant role.」

**表 4 prompt 點數 k（ScanNet200）**：k=1 20.3 / 37.7 / 60.7；k=3 21.2 / 38.8 / 61.2；k=5 22.1 / 41.7 / 62.8；k=7 22.0 / 40.1 / 62.1；k=9 21.9 / 39.9 / 62.3。

**表 5 偽標籤最少共同可見視角 n（ScanNet200）**：n=1 20.3 / 38.7 / 61.2；n=5 21.7 / 40.9 / 63.6；n=10 22.1 / 41.7 / 62.8；n=20 20.4 / 39.1 / 62.6；n=30 20.2 / 39.3 / 61.9。

**表 6 偽標籤來源（對 ScanNet200 GT）**

| 來源 | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SAM | 0.892 | 0.934 | 0.888 | 0.911 |
| CropFormer | 0.912 | 0.934 | 0.923 | 0.929 |

**表 7 圖切割方法（mAP / AP50 / AP25）**

| 方法 | ScanNet | ScanNet++ | KITTI-360 |
|---|---|---|---|
| NCuts | 15.7 / 31.7 / 59.0 | 10.1 / 18.6 / 34.7 | 19.5 / 30.2 / 45.0 |
| DBSCAN | 10.3 / 18.6 / 27.8 | 10.5 / 17.2 / 25.0 | 20.5 / 31.4 / 42.1 |
| Graph partition | 19.7 / 37.7 / 61.6 | 13.7 / 25.2 / 43.0 | 22.6 / 36.2 / 48.5 |
| GNN + NCuts | 18.0 / 35.0 / 59.4 | 11.3 / 20.1 / 35.2 | 18.1 / 27.7 / 40.7 |
| GNN + DBSCAN | 11.0 / 19.6 / 29.2 | 10.7 / 17.5 / 25.9 | 21.1 / 32.2 / 43.0 |
| GNN + Graph partition | 22.1 / 41.7 / 62.8 | 15.3 / 27.2 / 44.3 | 23.8 / 37.2 / 49.1 |

**附錄 I（只有文字，沒有數字）**：拿掉 SAM 節點特徵與 SAM 邊權重，改用 PointNet++ 從點雲抽特徵、superpoint 內平均當節點特徵，PointNet++ 與 GNN 一起訓練、同一損失 →「this approach resulted in very poor performance」。

## 5. 對照我們的正式模型

| 訊號／元件 | SAM-Graph | 我們 |
|---|---|---|
| 邊：遮罩包含比例 max(\|A∩B\|/\|A\|, \|A∩B\|/\|B\|) | 有，唯一的邊特徵；表 3 拿掉後 mAP 22.1 → 10.1 | 無（甜甜圈挖洞時算過包含，但沒存、沒進模型；`voxel_sem_cluster_donut.py:75–87`） |
| 邊：幾何 | 無 | 8 維（質心位移 3、最短距離 1、長度／面積／體積／voxel 數 \|log 比\| 4） |
| 邊：語意 | 無（SAM 外觀在節點） | CLIP cosine 1 維 |
| 節點：外觀 | SAM encoder 特徵 256 維，多視角平均 | 無（v4 拿掉節點 CLIP） |
| 節點：幾何 | 無 | 群點集 PointNet + log(voxel 數)、直徑 |
| GNN | 5 層 GCN + 3 層 MLP（附錄 D） | 5 層 NNConv（ECC 式）+ 邊分數 MLP |
| 損失 | BCE（偽標籤邊）+ L_reg（貼近 SAM 邊權重） | BCE + 1 × MALIS（所有節點對） |
| 合併 | 門檻 + 長度 2 路徑檢查 + union-find（門檻值未寫） | p > 0.9 union-find（守衛 θ = 1.01 不觸發） |
| 片段能不能再拆 | 不能（Discussion：「When an object is part of a superpoint, we are unable to segment it out.」） | 不能（`RESULT_END2END_final_20261206.md` L63「8 語意分群 A」列：「網路只合併不拆」） |

- 附錄 I 的「只用 PointNet++ 幾何節點特徵、沒有 SAM 邊權重」是論文唯一一個接近我們節點設計的設定，原文只說很差、沒給數字；它是在 ScanNet200 上、與 PointNet++ 端到端訓練，和我們的設定不同。

## 6. 用在我們資料上的前提（全部是待驗證假設）

1. **【待驗證假設】投影與可見性依賴準確的幾何表面**：程式碼用 mesh 光柵化決定每個像素屬哪個 superpoint（`superpoint_projection.py:139–153`）。我們的 hull 有鬼影 voxel；MaskClustering 那次使用者判斷「表面是準的才能這樣用」（memory maskclustering-needs-accurate-surface）。這個前提在本篇是否同樣成立、影響多大，未驗證。
2. **【待驗證假設】以片段投影當 prompt 跑 SAM**：它的 superpoint 是幾何小塊；我們的群是 CLIP 語意群（可能跨物體、也可能是碎片）。用我們的群投影當 prompt，SAM 出的遮罩是否有意義，未驗證。
3. **【待驗證假設】視角數**：它的偽標籤要求 ≥ 10 視角同時可見（表 5 n=10 最好）；我們每場只有 12 視角，兩群同時可見的視角數分布沒量過。我們有 GT 標籤，不需要偽標籤，但邊權重的多視角平均同樣受視角數影響。
4. **【待驗證假設】2D 距離加權**：它假設近、正面的視角 SAM 比較準（圖 3 圖說：「We assume that SAM achieves better performance on near and frontal views」），論文沒有這項的消融。

## 7. 同一輪搜尋（12-16）的其他候選

| 論文 | 讀到的程度 | C4（合併由訓練過的模型決定） |
|---|---|---|
| SA3DIP（NeurIPS 2024，arXiv 2411.03819） | 子代理讀 arXiv HTML 正文 §1–§5（我沒自己讀） | **不符合**：合併用遮罩直方圖親和度 × 距離衰減、固定門檻 [0.9…0.5] 的 region growing（§3.1、§4.1），沒有訓練過的合併模型 |
| SAM2Object（CVPR 2025） | 只看過搜尋摘要，**未讀** | 不描述 |
| EmbodiedSAM（ICLR 2025） | 只看過搜尋摘要，**未讀**；輸入是串流 RGB-D | 不描述 |

## 8. 本檔沒有回答的

- GNN、偽標籤、訓練、合併的程式碼（未釋出），以及論文沒寫的值：學習率、optimizer、batch、合併的兩個門檻。
- 圖 1–7 的影像內容。
- 補充材料（專案頁連結 `ghy0324.github.io/project_page_assets/sam_graph/supp.pdf`）沒下載；arXiv v3 已含附錄 A–K，補充材料是否另有內容未查。
- 授權條款內容。
