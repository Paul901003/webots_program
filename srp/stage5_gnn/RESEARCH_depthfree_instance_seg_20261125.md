# 不使用深度感測的 3D 實例分割與物體分離：一手來源筆記

- **日期**：2026-11-25
- **問題摘要**：整理只用「多視角 RGB＋相機位姿」或「只用輪廓／遮罩」做 3D 實例分割或物體分離的方法，分三類：
  1. 多物體 shape-from-silhouette（SfS）／visual hull 的去鬼影（ghost／phantom）與物體分離；
  2. NeRF 類、只用 RGB 的 3D 實例分割；
  3. 3D Gaussian Splatting（3DGS）類的實例分割。

  每篇回答以下七項：(a) 輸入，(b) 3D 表示，(c) 2D→3D 提升方式與多視角遮罩不一致的處理，(d) 訓練與 loss、是否零樣本，(e) 過估、鬼影或幾何不準的區域，(f) 物體內部與沒被看到的部分，(g) 稀疏視角。
- **撰寫規則**：只寫原文或官方程式碼明確寫到的內容；原文沒寫的一律標「原文未提」。本筆記不排名、不推薦、不下結論。
- **術語**：「深度」在本筆記分三種，各篇會標明是哪一種：
  - **感測深度**：RGB-D、LiDAR 等感測器量到的深度。
  - **重建深度**：由 RGB 多視角重建後算出的深度，例如 NeRF／3DGS 渲染出的深度、立體匹配、MVS 深度估計器。
  - **幾何深度**：由 visual hull 自身沿射線算出的區間。
- **程式碼版本**：程式碼行號依下列 commit（2026-11-25 shallow clone）：
  - panoptic-lifting `b8ad4f5941ed0158f365d2c19facc86fbae2061e`
  - Contrastive-Lift `1905237a7845e7f0f21aea0331d1d0afabf7420b`
  - gaussian-grouping `0ab60afed3385b717c985af1d30a20f7b0884c89`
  - SegAnyGAussians `2d4c5d77c857c956d747e4775d3d72c4ec5dfe16`
  - garfield `6ac813bdfae1801d609ef3f60ebf173b62d9a743`

---

## 來源清單（URL＋讀到的程度）

| # | 文獻 | URL | 讀到的程度 |
|---|------|-----|-----------|
| 1-1 | Michoud et al., *Largest Silhouette-Equivalent Volume for 3D Shapes Modeling without Ghost Object*, M2SFA2 2008 | https://inria.hal.science/inria-00326774 | 全文 |
| 1-2 | Miller & Hilton, *Safe Hulls*, CVMP 2007（讀的是 Miller 2008 博士論文第 6 章 "Safe Hulls"，論文內註明該章即 CVMP 2007 內容） | https://www.bmva-archive.org.uk/theses/2008/2008-miller.pdf | 全文（論文第 6 章；CVMP 原稿未取得） |
| 1-3 | Guan, Franco, Pollefeys, *Multi-view occlusion reasoning for probabilistic silhouette-based dynamic scene reconstruction*, IJCV 2010（HAL 上為投稿稿 "Manuscript Draft"，可能與正式版有差異） | https://inria.hal.science/inria-00527803 | 全文（投稿稿版本） |
| 1-4 | Chen et al., *A Robust Billboard-based Free-viewpoint Video Synthesizing Algorithm for Sports Scenes*, arXiv 1908.02446 | https://arxiv.org/abs/1908.02446 | 全文 |
| 1-5 | Butt & Servin, *The importance of silhouette optimization in 3D shape reconstruction system from multiple object scenes*, arXiv 2012.10660 | https://arxiv.org/abs/2012.10660 | 全文 |
| 1-6 | Carreira et al., *Lifting Object Detection Datasets into 3D*, arXiv 1503.06465（TPAMI 投稿版） | https://arxiv.org/abs/1503.06465 | 部分全文（§1–§5.3；§6 以後的實驗只看了用到的段落） |
| 1-7 | Chen et al., *A Fast Free-viewpoint Video Synthesis Algorithm for Sports Scenes*, arXiv 1903.11785 | https://arxiv.org/abs/1903.11785 | 只用 grep 看了雜訊過濾段落，不做方法描述 |
| 2-1 | Siddiqui et al., *Panoptic Lifting for 3D Scene Understanding with Neural Fields*, CVPR 2023, arXiv 2212.09802 | https://arxiv.org/abs/2212.09802 ／ https://github.com/nihalsid/panoptic-lifting | 全文＋程式碼（實例 loss 部分） |
| 2-2 | Bhalgat et al., *Contrastive Lift: 3D Object Instance Segmentation by Slow-Fast Contrastive Fusion*, NeurIPS 2023, arXiv 2306.04633 | https://arxiv.org/abs/2306.04633 ／ https://github.com/yashbhalgat/Contrastive-Lift | 全文＋程式碼（實例 loss、分群部分） |
| 2-3 | Liu et al., *Instance Neural Radiance Field (Instance-NeRF)*, ICCV 2023, arXiv 2304.04395 | https://arxiv.org/abs/2304.04395 | 全文（未看程式碼） |
| 2-4 | Tang, Jatavallabhula, Torralba, *Efficient 3D Instance Mapping and Localization with Neural Fields (3DIML)*, arXiv 2403.19797 | https://arxiv.org/abs/2403.19797 | 全文（未看程式碼） |
| 2-5 | Liang et al., *ONeRF: Unsupervised 3D Object Segmentation from Multiple Views*, arXiv 2211.12038 | https://arxiv.org/abs/2211.12038 | 全文（未看程式碼） |
| 2-6 | Fu et al., *Panoptic NeRF: 3D-to-2D Label Transfer for Panoptic Urban Scene Segmentation*, 3DV 2022, arXiv 2203.15224 | https://arxiv.org/abs/2203.15224 | 全文（§3–§4；補充材料只看了 depth 相關段落；未看程式碼） |
| 3-1 | Ye et al., *Gaussian Grouping: Segment and Edit Anything in 3D Scenes*, ECCV 2024, arXiv 2312.00732 | https://arxiv.org/abs/2312.00732 ／ https://github.com/lkeab/gaussian-grouping | 全文＋程式碼（3D 正則 loss） |
| 3-2 | Cen et al., *Segment Any 3D Gaussians (SAGA)*, arXiv 2312.00860 | https://arxiv.org/abs/2312.00860 ／ https://github.com/Jumpat/SegAnyGAussians | 全文＋程式碼（平滑、分群部分） |
| 3-3 | Kim et al., *GARField: Group Anything with Radiance Fields*, CVPR 2024, arXiv 2401.09419 | https://arxiv.org/abs/2401.09419 ／ https://github.com/chungmin99/garfield | 全文＋程式碼（尺度計算、對比 loss） |
| 3-4 | Chacko et al., *Lifting by Gaussians (LBG)*, WACV 2025, arXiv 2502.00173 | https://arxiv.org/abs/2502.00173 | 全文（§3、§5.1；未看程式碼） |
| 補 | Noh et al., *Clutt3R-Seg: Sparse-view 3D Instance Segmentation for Language-grounded Grasping in Cluttered Scenes*, ICRA 2026, arXiv 2602.11660（不屬於三類，但它有稀疏視角與 MaskClustering 的對照，所以收錄） | https://arxiv.org/abs/2602.11660 | 全文（§III、§IV 主要段落；未看程式碼） |

---

## 沒查到／沒讀到的項目

- **Semantic Scholar API**：全部 HTTP 429。共試兩輪：
  - 第一輪：3 組查詢，每組重試 3 次、間隔 8 秒；
  - 第二輪：先等 20 秒，再跑 3 組查詢，每組 3 次、間隔 15 秒；
  - 兩輪全部失敗，沒有拿到任何結果。
- **Google Scholar**：`scholar.google.com` 回 HTTP 403，無法使用。
- **Bogomjakov & Gotsman, *Reduced Depth and Visual Hulls of Complex 3D Scenes*, CGF 2008**（DOI 10.1111/j.1467-8659.2008.01114.x）：只從搜尋結果看到書目，沒有取得全文，不描述方法。Michoud 1-1 §2 提到它「需要深度圖或輪廓對應」，這是 Michoud 的轉述，不是我讀到的原文。
- **Michoud et al., *Towards Removing Ghost-Components from Visual-Hull Estimations*, ICIG 2009**：只看到搜尋結果標題，未取得全文。
- **Yang et al.（Michoud 1-1 的參考文獻 [8]，用大小啟發式加時間濾波去 ghost）**：未取得。
- **Guan et al. 同組的另外兩篇**（*Multi-object shape estimation and tracking from silhouette cues*、*Visual Hull Construction in the Presence of Partial Occlusion* 2006）：只看到搜尋結果標題，未讀。
- **Slembrouck et al. 2015, *Shape-from-Silhouettes Algorithm with Built-in Occlusion Detection and Removal*（VISAPP）**：PDF 已下載但沒有讀，不描述。
- **CVMP 2007 *Safe Hulls* 會議原稿**：未取得。改讀 Miller 博士論文第 6 章，論文中註明該章內容即 CVMP 2007。
- **原文有標程式碼但沒看的**：Instance-NeRF、3DIML、ONeRF、Panoptic NeRF、LBG、Clutt3R-Seg 的程式碼。
- **搜到但沒讀的候選**：
  - CVF 標題清單篩出：SANeRF-HQ、SPIn-NeRF、Interactive Segmentation of Radiance Fields、InstanceGaussian、PanoGS、Trace3D、AG2aussian、Rethinking End-to-End 2D to 3D Scene Segmentation in GS、COB-GS、iSegMan。
  - arXiv 篩出：PCF-Lift (2410.10659)、PLGS (2410.17505)、SA3D (2304.12308)、Ilov3Splat、VoteSplat、InstDrive、FroDO (2005.05125)、SLGaussian、SegSplat、SDI-GS、TSGaussian、FAST3DIS。
  - 這些全部沒讀，不描述。

---

## 搜尋紀錄（關鍵字、來源、找到篇數）

### arXiv API（export.arxiv.org/api/query）

| 查詢 | 總數 | 與主題相關且被讀的 |
|------|------|------|
| `all:"visual hull" AND all:ghost` | 0 | — |
| `all:"visual hull" AND all:phantom` | 0 | — |
| `all:"visual hull" AND all:"multiple objects"` | 0 | — |
| `all:silhouette AND all:"multi-object" AND all:reconstruction` | 1 | （FroDO，未讀） |
| `abs:"ghost objects" AND abs:silhouettes` | 0 | — |
| `all:"shape from silhouette" AND all:occlusion` | 1 | 2012.10660 |
| `all:"space carving" AND all:instance` | 0 | — |
| `id_list=2012.10660,1503.06465,1908.02446`（使用者給的候選） | 3 | 三篇皆讀 |
| `all:"visual hull"` | 29 | 1503.06465、1903.11785 |
| `ti:"visual hull" AND abs:multi` | 0 | — |
| `abs:"visual hull" AND abs:objects` | 11 | （同上） |
| `abs:silhouette AND abs:ghost` | 2 | 皆無關 |
| `ti:"Panoptic Lifting"` | 3 | 2212.09802 |
| `ti:"Contrastive Lift"` | 1 | 2306.04633 |
| `ti:"Instance-NeRF"` | 0 | — |
| `abs:"instance segmentation" AND abs:NeRF AND abs:"multi-view"` | 5 | 2304.04395（Instance-NeRF）、2203.15224 |
| `ti:3DIML` | 0 | — |
| `abs:3DIML` | 1 | 2403.19797 |
| `ti:ONeRF` | 1 | 2211.12038 |
| `ti:"Panoptic NeRF"` | 1 | 2203.15224 |
| `ti:"Gaussian Grouping"` | 3 | 2312.00732 |
| `ti:"Segment Any 3D Gaussians"` | 1 | 2312.00860 |
| `ti:GARField` | 21 | 2401.09419（其餘為同名無關文獻） |
| `abs:"Gaussian Splatting" AND abs:"instance segmentation" AND abs:SAM` | 7 | 2502.00173（LBG） |
| `abs:"sparse view" AND abs:"instance segmentation" AND abs:3D` | 1 | 2602.11660（Clutt3R-Seg） |
| `ti:"instance mask" AND ti:lifting` | 0 | — |
| `abs:"sparse views" AND abs:"Gaussian" AND abs:segmentation` | 19 | 只看標題，未讀 |
| `abs:"few views" AND abs:segmentation AND abs:NeRF` | 2 | 未讀 |
| `ti:"Segment Anything in 3D"` | 5 | 未讀 |
| `abs:"multi-view consistent" AND abs:"instance" AND abs:"SAM" AND abs:"radiance"` | 0 | — |

### CVF Open Access（只看論文標題清單，用 regex 篩）

- **篩選條件**：
  - 第一組：`visual hull|silhouette|space carving`
  - 第二組：(instance|panoptic|grouping|segment) 與 (radiance|nerf|gaussian|neural field|lift) 同時出現
- **結果**：

| 會議 | 論文總數 | 第一組命中 | 第二組命中 |
|------|---------|-----------|-----------|
| CVPR 2023 | 2353 | 1 | 5（含 Panoptic Lifting） |
| CVPR 2024 | 2716 | 1 | 3 |
| ICCV 2023 | 2156 | 0 | 2（含 Instance-NeRF） |
| CVPR 2025 | 2871 | 0 | 6 |
| ICCV 2025 | 2701 | 1 | 6 |

### 一般網頁搜尋（WebSearch）

- `"visual hull" multiple objects occlusion Guan Franco Pollefeys probabilistic` → 找到 Guan IJCV 2010（HAL）與同組另兩篇。
- `"safe hulls" Miller Hilton visual hull phantom` → 找到 Safe Hulls CVMP 2007、Miller 2008 博士論文。
- `visual hull "ghost" OR "phantom" removal multiple people silhouettes reconstruction` → 找到 Michoud 2008（HAL）、Michoud ICIG 2009、Slembrouck 2015。
- `sparse-view 3D instance segmentation RGB only few views SAM Gaussian splatting without depth` → 找到 SLGaussian、SegSplat、SDI-GS、TSGaussian、FAST3DIS（皆未讀）。
- `Bogomjakov Gotsman visual hull ghost objects silhouettes correspondence` → 找到 CGF 2008 書目（未取得全文）。

### 其他來源

- **Semantic Scholar**：全部 429，見上一節。
- **Google Scholar**：403。

---

## 類別一：多物體 SfS／visual hull 的去鬼影與物體分離

### 1-1 Michoud et al. 2008, Largest Silhouette-Equivalent Volume (LSEV) + Real Shape Hull (RSH)【全文】

- **(a) 輸入**
  - 只用二值輪廓加上校正過的相機（§3 Notations；§5「five firewire cameras … 640x480」）。
  - 不用任何深度。原文 §6 強調「does not require any additional information such the number of real objects」。
  - 實驗 5 台相機（§5）；Fig. 6 是兩人場景，用 2 台相機。
- **(b) 3D 表示**
  - Voxel 規則網格：§5.1 用 128³ 網格、4×4×2 m 空間，GPU 實作；Fig. 6 用 64³。
- **(c) 怎麼從輪廓到 3D、怎麼分物體**
  - 先用 LSEV（式 (4)）：點 x 落在影像內的每台相機都必須判前景，即 VS_x = VI_x。
  - 再加至少被 n_min 台相機看到的條件（式 (5)）：LSEV_nmin = {x ∈ LSEV, Card(VI_x) ≥ n_min}，實驗 n_min = 3。
  - 物體分離靠 VH 的連通元件（connex components）：式 (7) 寫成 ∪ CC_j = VH。
  - 輪廓不分物體（單一前景遮罩），所以不涉及多視角遮罩編號不一致的問題。
- **(d) 訓練**：無訓練、非學習式。
- **(e) 鬼影**
  - 定義：Definition 1「A connex component CC_j of VH is a ghost object if CC_j does not contain a real object」。
  - 判準：Proposition 1：若某個輪廓像素 p 的投影只落在唯一一個連通元件 CC_l 上，則 CC_l 不是 ghost。
  - 保留的集合：RSH（式 (8)）＝滿足此條件的連通元件聯集。
  - 實作：把每個連通元件投影到所有影像，若某像素只被一個元件標到，該元件就保留（§4 末）。
  - 保證與限制：
    - 原文稱 RSH 保證不含 ghost。
    - 但「RSH does not guarantee that all the real objects are represented」：一個真物體若在所有視角都同時被其他元件完全遮住，就會被刪（§4）。
  - **判斷單位是整個連通元件**。若 ghost 與真物體相連成同一個元件，原文沒有討論這種情況。
  - 對 Safe Hulls 的比較（以下是 Michoud 的說法）：
    - Safe Hulls 是逐點（1D 區間）判斷，Michoud 是逐 3D 連通元件判斷（§4 末）。
    - Michoud 稱 Safe Hulls 在「物體部分落在另一物體輪廓內」時會刪掉真物體的一部分（Fig. 3(b)）。
- **(f) 內部／沒被看到**
  - RSH 以 VH 連通元件為單位保留。依式 (8) 的定義，保留的是該元件的全部 voxel。
  - 原文未另外討論內部標籤或補全。
- **(g) 稀疏視角**
  - 實驗 5 台相機；Fig. 6 用 2 台相機的兩人場景，原文說 ghost 被正確辨識（Fig. 6 說明）。
  - 沒有定量的視角數掃描。原文未提 12 視角。

### 1-2 Miller & Hilton, Safe Hulls（Miller 2008 博士論文第 6 章）【全文（第 6 章）】

- **(a) 輸入**
  - 輪廓加校正相機（§6.2：S = {S_n}，N 個校正視角）。
  - 用到的「multi-layer depth image」是由 visual hull 自己算出的射線區間（VDVH，§6.2.1），屬於**幾何深度，不是感測深度**。
  - 原文 §6.1 末：「Using the method presented here colour is not required」。
- **(b) 3D 表示**
  - 主要是 VDVH：view-dependent visual hull 的精確射線區間（depthel）。
  - §6.2.3 有一句：「The equivalent process in a volumetric formulation is to test that a voxel is consistent across all silhouettes and that it appears in at least one safe zone」，即 voxel 版等價做法。
- **(c) 分物體**
  - 原文的目的是移除 phantom，不做物體分離或編號，原文未提實例分割。
  - 輪廓不分物體，不涉及遮罩編號問題。
- **(d) 訓練**：無訓練、非學習式。
- **(e) 鬼影（phantom volume）處理**
  - **Theorem 6.1**：投影到 phantom 的像素，其 depthel 必有超過一個區間。
  - **Corollary 6.2**：只有一個區間的 depthel 對應真實體積。
  - 據此把每張影像的前景分成：
    - safe zone：單一區間的像素；
    - unsafe zone：多區間的像素。
  - **Observation 6.1**：「Any point in the visual hull whose projection lies inside a safe zone of a single image does not contain a phantom volume」，只要一台相機判 safe 就夠。
  - Safe hull 的組成：VH depthel 與各相機 safe zone 區間「聯集」的交集（§6.2.3、Fig. 6.3）。
  - 演算法步驟（§6.2.1 末）：(1) 建 VH → (2) 找 safe zone → (3) 至少在一台相機的 safe zone 內才接受。
  - 排除後剩下的 unsafe 部分「contain all phantom volumes and parts of the object which did not project to safe zones」，可以：
    - 直接移除；
    - 再用顏色一致性等方法處理；
    - 以透明方式呈現（§6 前言、§6.2.1）。
  - 原文提到「connected phantom volume」（例如人腿間的「tail」），safe hull 可移除這類與真物體相連的 phantom（§6 前言、Fig. 6.5）。
- **(f) 內部／沒被看到**
  - 原文未討論內部標籤。
  - 原文明說「Theorem 6.1 does not work in the reverse」：多區間不一定是 phantom，例如手臂擋在身體前。這類真實部分若沒有任何相機落在 safe zone，就會被排除（§6.2.1）。
- **(g) 稀疏視角**
  - Setup 1：8 台相機，圓周 45° 基線；Setup 2：8 台相機、180° 弧（§6.3）。
  - 沒有視角數掃描。原文未提 12 視角。

### 1-3 Guan, Franco, Pollefeys, IJCV 2010（HAL 投稿稿）【全文（投稿稿）】

- **(a) 輸入**
  - 多台幾何校正、同步的相機影像（§3、§7「geometrically calibrated camera network」）。
  - 用每台相機各自的外觀（顏色）模型與背景模型，不用感測深度。
  - 實驗：CLUSTER／BENCH 用 8 台 720×480 DV 相機（§5.2）；LAB 資料集有 15 視角與 8 視角的結果（Fig. 13）。
- **(b) 3D 表示**
  - Occupancy grid（voxel）。每個 voxel X 推論標籤 L ∈ {∅, 1…m, U, O}：
    - ∅：空；
    - 1…m：m 個物體；
    - U：未知物體；
    - O：靜態遮擋物（§3）。
- **(c) 2D→3D 與多物體**
  - 每個物體 l 在每台相機 i 有各自的 GMM 外觀模型 C_i^l（§3.2.2、§4.3），因此「物體編號」來自 3D 標籤加上各視角的外觀模型，不是 2D 遮罩編號。
  - 生成式 sensor model：輪廓狀態 S 由「射線上第一個非空 voxel」決定（式 (17)），沒有被佔的射線則為背景（式 (18)）。
  - 後驗用式 (19)–(23) 遞迴邊際化計算。
  - 新物體由 U 標籤偵測，要滿足四條件：從場景邊界進入、體積超過門檻等（§4.3）。
- **(d) 訓練**
  - 無深度學習；外觀 GMM 自動線上學習（§4.3）。
  - 物體是「人」，用圓柱形位置先驗（§4.2）。原文未提零樣本概念。
- **(e) 鬼影**
  - §2.2 原文：ghost 是「free-space regions that also happen to project inside all silhouettes」，且物體越多越容易出現。
  - 原文的做法：「ghosts can naturally be eliminated based on per object silhouette consistency」，因為 ghost 區域的各視角顏色來自不一致的物體外觀模型組合（§2.2、Fig. 2.2(b)）。
  - 原文提到純幾何的多標籤做法 [42] 需要「an arbitrary hard threshold for the number of views」（§2.2）。
  - 限制（§6.4）：兩人外觀相似時「this is a fundamental problem to our scheme」，此時要靠追蹤與位置先驗。
- **(f) 內部／沒被看到**
  - §3.2.2：「Because we wish to model the volume of object l, we discard the influence of G_i^l when G = l」。目的是避免推論偏向物體正面可見表面，改為建模物體體積。
  - 原文未提補全。
- **(g) 稀疏視角**
  - 8 台、15 台相機。CLUSTER 序列 5 人在直徑小於 3 m 的圓內，「none of them are being observed in all views」仍可恢復（§5.2.2）。
  - 沒有視角數掃描；原文未提 12 視角。

### 1-4 Chen et al. 1908.02446（運動場 billboard 自由視點）【全文】

- **(a) 輸入**
  - 背景相減得到的輪廓加校正相機（§III-A、§III-B），不用感測深度。
  - 實驗 5 台寬基線相機（摘要、§I）。
- **(b) 3D 表示**
  - 體素式 visual hull（space carving），再用 marching cubes 轉成網格（§III-B）。
- **(c) 分物體**
  - 「the individual objects are segmented employing a connected components labeling algorithm」，每個連通元件給一個 ID（§III-B）。
  - 用 0／1 階矩算體積與重心（式 (1)(2)）。
  - 投影網格得到每台相機的深度圖（取最近三角形，式 (4)），同時記下標籤，作為 2D 分割（§III-C）。這裡的深度屬於幾何深度。
- **(d) 訓練**：無訓練。
- **(e) 過估／鬼影**
  - 以 voxel 數門檻刪除雜訊：「An object is removed if its number of voxels is less than a minimum threshold T_min or exceeds a maximum threshold T_max」（式 (3)）。
  - 門檻依球員與球的實際大小設定。
  - 原文未提 ghost／phantom 一詞。
- **(f) 內部**：原文未提。
- **(g) 稀疏視角**：5 台相機。原文稱此為「a small number of cameras featuring wide-baseline」（摘要）。

### 1-5 Butt & Servin 2012.10660【全文】

- **(a) 輸入**
  - 4 台固定相機（1 台俯視、3 台環繞，640×480），棋盤格校正（§3.1）。
  - 用影像處理得到輪廓，不用感測深度。
- **(b) 3D 表示**：Voxel 網格；voxel 分三類：外部 0、表面 1、內部 2（§3.4）。
- **(c) 分物體**
  - 前處理：開運算加最大連通元件，只取出「largest object」（§3.2、Fig. 3）。
  - 原文沒有多物體編號。
- **(d) 訓練**：無訓練。
- **(e) 過估**
  - §3.5：用 photo-consistency 的 space carving 逐次挖掉「non-object voxels」，引用 [4]。
  - §4.3 實驗 3：大物體在 3 個視角被部分遮擋，靠第 4 視角重建。
  - 原文未提 ghost／phantom。
- **(f) 內部**：§3.4 有「內部」voxel 分類，§3.6–3.7 用網格算體積並與排水法比較。原文未提補全。
- **(g) 稀疏視角**：4 台相機，沒有視角數掃描。

### 1-6 Carreira et al. 1503.06465（Imprinted visual hull）【部分全文】

- **(a) 輸入**
  - 偵測資料集（PASCAL VOC）每張影像的 GT figure-ground 遮罩，加少量 GT 關鍵點（§3）。
  - 相機由關鍵點經 rigid SfM 估成 scaled orthographic（§4、式 (1)–(4)）。
  - **每張影像是同類別的「不同物體實例」，不是同一場景的多視角。**
- **(b) 3D 表示**：Voxel 二元標記 l_v ∈ {0,1}（§5.2）。
- **(c) 2D→3D**
  - 每個參考實例取樣「三張影像的組合」（自己加兩個代理實例），做 visual hull（§5.1、Fig. 5）。
  - 能量式 (5)：E(L) = Σ l_v C̄(v)，其中 C̄(v) = max_m C_m(v)。
  - 約束式 (6)：參考遮罩每個前景像素的射線上至少一個 voxel 為 1，即「imprinting」。
  - 原文的場景不是多物體場景，不涉及多視角遮罩編號問題。
- **(d) 訓練**：無學習式訓練；每個類別要有關鍵點標註，屬類別相關。
- **(e) 過估／鬼影**
  - §5.2 原文：「Visual hull reconstruction is known to be sensitive to errors in the segmentation and in the viewpoint estimate … can lead to overcarving」。
  - Imprinting 處理的是「過度雕刻」，不是 ghost。原文未提多物體 ghost。
  - 原文另指出 imprinting 有「a prior for thin structures, in depth」（§5.2）。
- **(f) 內部**：原文未提。
- **(g) 稀疏視角**：每個重建只用 3 張（不同實例的）影像（§5.1），與同場景多視角的設定不同。

---

## 類別二：NeRF 類、只用 RGB

### 2-1 Panoptic Lifting (CVPR 2023)【全文＋程式碼】

- **(a) 輸入**
  - 有位姿的 RGB（GT 位姿，或 in-the-wild 用 COLMAP）加上 Mask2Former 產生的 2D panoptic 遮罩（§3.1、§4 Data）。
  - 方法本身不用感測深度。
  - 補充材料 §C 提到用 GT depth 做 scale 校正，那是給**基線 PNF** 的位姿校正用，不是本方法。
- **(b) 3D 表示**
  - TensoRF 密度／顏色場，加兩個小 MLP：語意分佈 κ 與 surrogate ID 分佈 π（§3.2）。
- **(c) 2D→3D 與編號不一致**
  - 每張影像的 2D 實例 ĥ_r 透過單射對應 Π*_R 對到 3D surrogate ID。對應的求法是線性指派（§3.3 式 (6)）：
    Π*_R = argmax_Π Σ_h Σ_{r∈R_h} π_r(Π(h)) / |R_h|
  - 實例 loss（式 (5)）：L_ins = −(1/|R|) Σ w_r log π_r(Π*_R(ĥ_r))。
  - 程式碼：
    - [`trainer/train_panopli_tensorf.py` L188–206](https://github.com/nihalsid/panoptic-lifting/blob/b8ad4f5941ed0158f365d2c19facc86fbae2061e/trainer/train_panopli_tensorf.py#L188-L206) 以 `scipy.optimize.linear_sum_assignment` 對每張影像的平均機率建 cost matrix。
    - L192 只在預測與指派不同時才回傳 loss（「should never reinforce correct labels」）。
  - 另有 segment consistency loss（式 (7)）。
- **(d) 訓練**
  - 逐場景最佳化：λ_con = 1.35，其餘權重為 1；450k iterations，約 10 小時（§3.3）。
  - **類別相關**：Limitations 寫「limited to classes with which the original model was trained」。
  - Test-time augmentation 產生信心值 w_r（§3.1）。
- **(e) 幾何不準／floater**
  - 原文：讓分割 loss 影響密度會造成「cloudy geometry to satisfy conflicting segmentation labels (Fig. 8c)」，因此「we stop gradients from the segmentation branches back to the densities」（§3.3）。
  - 改為渲染有界的機率而不是 logits，避免低密度區用大 logits 產生訊號（§3.3「Logits vs. Probabilities」）。
  - 原文沒有「這塊不屬於任何物體」的判斷；stuff 類別即背景語意類。
- **(f) 內部／沒被看到**：原文未提。監督只透過體渲染在射線上施加。
- **(g) 稀疏視角**
  - 各場景 63–1100 幀，75% 訓練、25% 測試（補充 §D、Tab. 6）。
  - 沒有稀疏視角實驗。

### 2-2 Contrastive Lift (NeurIPS 2023)【全文＋程式碼】

- **(a) 輸入**
  - 有位姿的 RGB 加 2D 實例分割器的標籤 y：Mask2Former，Messy Rooms 用 Detic（§3、§5）。
  - 不用感測深度。
- **(b) 3D 表示**
  - TensoRF 密度／顏色，加 5 層 MLP 的 D 維實例嵌入場 Θ；另有同架構的「slow」場 Θ̃（§3 Architectural details）。
- **(c) 2D→3D 與編號不一致**
  - 不做指派，改用對比學習。§3 原文：「since the object identity labels … are not consistent across images, L_contr is only applied to positive and negative pixel pairs sampled from the same image」。
  - 式 (3)：L_contr，相似度 sim = exp(−γ‖x−x′‖²)。
  - 式 (4)：slow-fast 版。像素隨機分成 Ω₁（fast）與 Ω₂（slow），slow 場以 EMA 更新。
  - 式 (5)：concentration loss，fast 嵌入拉向 slow 場的群中心。
  - 推論：取 100 個隨機視角、10⁵ 像素的渲染嵌入做 HDBSCAN 得群中心，每像素指派到最近的中心（§3）。
  - 程式碼：
    - [`trainer/train_panopli_tensorf.py` L256–309](https://github.com/yashbhalgat/Contrastive-Lift/blob/1905237a7845e7f0f21aea0331d1d0afabf7420b/trainer/train_panopli_tensorf.py#L256-L309)：EMA 動量 0.9（L258）、slow 投影 `detach`（L269）、concentration 與 contrastive loss（L289–309）。
    - [L325–329](https://github.com/yashbhalgat/Contrastive-Lift/blob/1905237a7845e7f0f21aea0331d1d0afabf7420b/trainer/train_panopli_tensorf.py#L325-L329)：EMA 更新。
    - [`inference/render_panopli.py` L236](https://github.com/yashbhalgat/Contrastive-Lift/blob/1905237a7845e7f0f21aea0331d1d0afabf7420b/inference/render_panopli.py#L236)：HDBSCAN。
  - **觀察到的差異**：程式碼 L297 的 concentration 項寫成 `-exp(-dist_sq) * confidences`，與論文式 (5) 的平方誤差形式不同。
- **(d) 訓練**
  - 逐場景 400k iterations；密度只由 L_RGB 訓練（§5 Implementation）。
  - 實例 loss 只需要「同一張圖內是否同一實例」，不需要類別。
  - 實驗用的分割器（Mask2Former／Detic）是有類別的。原文未宣稱零樣本。
- **(e) 幾何不準**
  - 「gradients are stopped from flowing to the density grid」（§5 Implementation）。
  - Limitations：「cannot recover from catastrophic failures, such as entirely missing object classes. It also requires the 3D reconstruction to work reliably」。
  - 原文未提 floater 處理，也沒有「非物體」判斷。
- **(f) 內部**：原文未提。
- **(g) 稀疏視角**
  - Messy Rooms 視角數 M = min(1200, ⌊600×N/25⌉)（§4），N = 25 個物體時為 600 視角。
  - ScanNet、Replica、Hypersim 沿用 Panoptic Lifting 的切分。
  - 沒有稀疏視角實驗。

### 2-3 Instance-NeRF (ICCV 2023)【全文】

- **(a) 輸入**
  - 先有一個用有位姿 RGB 預訓練的 NeRF（§3）。
  - 加 Mask2Former（COCO）的 2D panoptic 遮罩（§3.3.1）。
  - 加 NeRF-RCNN：輸入取樣後的密度與外觀網格（§3.2）。
  - 不用感測深度；正則 loss 用的是 NeRF 渲染深度 D̂（式 (11)），屬於重建深度。
- **(b) 3D 表示**
  - NeRF（hash encoding），加 instance branch Θ_i 輸出與視角無關的實例分佈（Fig. 3、§3.1）。
- **(c) 2D→3D 與編號不一致**
  - 先由 NeRF-RCNN 產生離散 3D 遮罩，投影到各視角。
  - 每個 Mask2Former 2D 遮罩指派給 IoU 最高的投影遮罩；IoU < 0.05 的視為未標記區，不參與訓練（§3.3.1）。
  - 再用 Instance-NeRF 的中間渲染結果餵 CascadePSP 精修，接著重訓（§3.3.2）。
  - Loss：多類別 CE L_i（式 (8)）。
  - 正則 L_r（式 (9)–(11)）：相鄰像素依 NeRF 深度相似度加權，鼓勵同標籤。
- **(d) 訓練**
  - NeRF-RCNN 需要用 3D-FRONT 的 GT 3D 框與 3D 實例遮罩做監督訓練：1016 場景、814 訓練（§3.2、§4.1）。
  - 有類別，非零樣本。
- **(e) 過估／幾何不準**
  - IoU < 0.05 的 2D 遮罩捨棄（§3.3.1）。
  - 原文未提 floater，也沒有「非物體」區判斷。
- **(f) 內部**
  - NeRF-RCNN 輸出「discrete 3D masks」（§3.2），可在任意 3D 點查詢實例（摘要）。
  - 原文未討論內部準確度或補全。
- **(g) 稀疏視角**：原文未提每場景影像數，也沒有稀疏視角實驗。

### 2-4 3DIML (arXiv 2403.19797)【全文】

- **(a) 輸入**
  - 有位姿的 RGB 序列，加通用實例分割（Mask2Former／SAM／GroundedSAM；FastSAM 用在合併與定位）（§III、§IV）。
  - 不用感測深度。
- **(b) 3D 表示**：Nerfacto 加實例標籤 hash grid 與 MLP（§III-B）。
- **(c) 2D→3D 與編號不一致**（InstanceMap，§III-A）
  - NetVLAD 找視覺相近的影像對，LoFTR 算稠密對應點。
  - 對每對影像中的區域 r_u、r_v，若 min(m_ij/|k_i(r_u)|, m_ij/|k_j(r_v)|) > τ_local，就在兩區域之間加邊。
  - 用 Leiden community detection 合併社群。
  - 濾掉出現幀數太少的標籤。
  - 依平均遮罩面積決定繪製順序，處理重疊。
  - InstanceLift：用上述偽標籤以 CE 監督 label NeRF，並阻斷 label→geometry 的梯度（§III-B）。
  - Label Merging：隨機渲染 K 個視角，與 FastSAM 區域比對建冗餘圖，若 2|e_ab|/(deg(v_a)+deg(v_b)) > τ_merge 就合併。
- **(d) 訓練**
  - 逐場景訓練 label NeRF。
  - §V 原文稱方法「class-agnostic」。
- **(e) 幾何不準**
  - 原文寫「NetVLAD and LoFTR don't have 3D information, 3DIML only performs well if each image … contains enough context」（§III-A）。
  - 原文未提 floater，也沒有「非物體」區判斷。
- **(f) 內部**：原文未提。
- **(g) 稀疏視角**
  - 用 Replica-vMap、ScanNet 序列，並排除了「many close-up views of identical objects」的場景（§IV-A）。
  - 限制：極端視角變化時，例如椅子只拍到正面與背面，InstanceMap 無法關聯（§IV-E）。
  - 沒有稀疏視角實驗。

### 2-5 ONeRF (arXiv 2211.12038)【全文】

- **(a) 輸入**
  - 有位姿的多視角 RGB，不用任何人工標註（摘要）。
  - 初始分群用的像素 3D 座標來自「a NeRF model … generate the depth map from each training viewpoints」（§4.1.2），屬於重建深度。
  - GT depth 只用於評估（§4.1.1）。
- **(b) 3D 表示**：每個物體一個獨立 NeRF（摘要、§3.2）。
- **(c) 2D→3D 與多視角**
  - 初始：VGG 特徵加 3D 位置做 K-Means 前景／背景分群（式 (1)–(4)）。
  - 接著做非監督 2D 分割，丟掉面積最小的類，保留預期的 k 個物體（§3.1）。
  - 每個物體 NeRF 用遮罩內 RGB 加 accumulation 遮罩 loss 訓練（式 (5)–(9)）。
  - 遮擋處理：用其他物體 NeRF 的密度加總算 transmittance，得到遮擋後的遮罩（式 (10)–(12)）。
  - 再對 response vector 做 EM 精修（式 (13)–(16)），最終遮罩為 w1·M_re + w2·Â′_a > 0.5（式 (17)）。
  - 交替迭代 NeRF 與遮罩。
- **(d) 訓練**
  - 非監督、逐場景；每個場景另訓練一個分割網路（§4.1.2）。
  - 需要預設物體數 k（§3.1）。
- **(e) 過估**
  - 原文：「As NeRF needs to guarantee 3D consistency, occlusion and incorrect masking in the last step can be handled automatically」（§3.2）。
  - 原文未提 floater，也沒有「非物體」判斷。
- **(f) 內部／沒被看到**
  - §5 Conclusions：「In the future, we will investigate NeRF completion when the pertinent occluded parts of the object were not photographed by any of the input views」，即目前未處理。
- **(g) 稀疏視角**
  - 每場景 30 視角，其中 25 張用於分割與訓練、5 張測試；每場景 2–4 個物體；共 8 個場景（§4.1.1）。
  - 沒有視角數掃描。

### 2-6 Panoptic NeRF (3DV 2022)【全文】

- **(a) 輸入**
  - 稀疏的有位姿 RGB（KITTI-360 立體對）。
  - **人工 3D bounding primitives**：立方體、橢球、拉伸多邊形，帶語意與實例 ID（§3 Problem Formulation）。
  - 2D 語意預測。
  - 另有「a weak depth supervision L_d based on stereo matching」（§4.2；式 (7) 的 D*「pseudo ground truth depth generated by stereo matching」），屬於重建深度，不是感測深度。
- **(b) 3D 表示**：NeRF 加雙語意場：固定 s_β 與學習 s_φ（§4.1）。
- **(c) 2D→3D 與編號**
  - 實例 ID 直接由 3D primitive 決定：固定實例場 t_β，點只被唯一 primitive 包住時為 one-hot（§4.3 式 (8)）。
  - 原文：「the bounding primitives of things rarely overlap with each other」。
- **(d) 訓練**
  - 逐場景。需要人工 3D primitive，因此**不是零樣本**。
  - 總 loss L = λ_Ŝ L²ᴰ_Ŝ + λ_S L²ᴰ_S + λ_s L³ᴰ_s + λ_C L_p + λ_d L_d（§4.2）。
- **(e) 幾何不準**
  - §4.2：「the vanilla NeRF fails to recover reliable geometry in this setting」，因此把 2D 語意 loss 施加在固定語意場 s_β 上，「can only be minimized by updating the density σ」，以此改善密度。
  - 3D 語意 loss L³ᴰ_s 只在「x_i has a unique 3D semantic label and the density σ is above a threshold σ_th」的點上施加（式 (6)）。
  - 射線累積權重 < 1 時判為 sky（§4.1）。
- **(f) 內部**：原文未提。
- **(g) 稀疏視角**
  - 每場景 128 幀連續立體對，平均間距 0.8 m（§5 資料）。原文自稱「sparse」。
  - 這是駕駛場景的前向視角，不是環繞視角。

---

## 類別三：3D Gaussian Splatting 類

### 3-1 Gaussian Grouping (ECCV 2024)【全文＋程式碼】

- **(a) 輸入**
  - 多視角 RGB（3DGS 需要位姿）。
  - 每張影像用 SAM 自動產生遮罩；再用零樣本影片追蹤器 DEVA [7] 把多視角影像當影片傳播與關聯遮罩 ID（§3.2(a)(b)）。
  - 不用感測深度。
- **(b) 3D 表示**：3DGS。每個 Gaussian 加長度 16 的 Identity Encoding，SH degree 0（§3.2(c)）。
- **(c) 2D→3D 與編號不一致**
  - 不用線性指派，而是「treat the multi-view images … as a video sequence with gradually changing views」，交給 DEVA 追蹤；原文稱比線性指派快 60 倍以上（§3.2(b)）。
  - 渲染 E_id = Σ e_i α′_i Π(1−α′_j)（式 (1)），接線性層加 softmax，做 K 類 CE（L_2d）。
  - 3D 正則 L_3d（式 (3)）：取樣點與其 3D 空間 k 近鄰的 Identity 分佈做 KL。
  - 總 loss L = L_rec + λ_2d L_2d + λ_3d L_3d（式 (4)）。
  - 程式碼：
    - [`utils/loss_utils.py` L74–115](https://github.com/lkeab/gaussian-grouping/blob/0ab60afed3385b717c985af1d30a20f7b0884c89/utils/loss_utils.py#L74-L115) `loss_cls_3d`：用 `torch.cdist` 取 top-k 近鄰後算 KL，再除以類別數正規化。
    - 在 [`train.py` L101](https://github.com/lkeab/gaussian-grouping/blob/0ab60afed3385b717c985af1d30a20f7b0884c89/train.py#L101) 以 `gaussians._xyz.detach()` 為座標呼叫。
  - §4.2 稱方法可修正 DEVA 的關聯錯誤（Fig. 5）。
- **(d) 訓練**
  - 逐場景端對端。
  - 遮罩來源 SAM 加 DEVA 不需要類別；開放詞彙查詢時另接 Grounding DINO（Table 3）。
- **(e) 幾何不準**：原文未提 floater 或「非物體」處理。
- **(f) 內部／沒被看到**
  - §3.2(d) 原文：L_3d「allows the 3D Gaussians inside the 3D object, or heavily occluded (not visible in nearly all training views) during the point-based rendering … to be supervised more sufficiently」。
  - 物體移除後，對「invisible in all views」的區域另做 2D inpainting（§4 inpainting 段）。
  - 原文未提實心補全。
- **(g) 稀疏視角**
  - 用 Mip-NeRF 360（9 組中的 7 組）、LERF-Mask、Replica、ScanNet 等（§4）。
  - 原文未提稀疏視角實驗。

### 3-2 SAGA: Segment Any 3D Gaussians【全文＋程式碼】

- **(a) 輸入**
  - 預訓練的 3DGS 加 SAM 自動遮罩（§3.2）。
  - 每個遮罩的 3D 尺度用「the depth predicted by G with the camera pose」計算（§3.2、式 (2)），屬於重建深度，不是感測深度。
- **(b) 3D 表示**
  - 3DGS。每個 Gaussian 有一個 affinity 特徵 f_g ∈ R^D，加上 soft scale gate S(s)：一層線性層接 sigmoid（§3.3）。
- **(c) 2D→3D 與編號不一致**
  - 不關聯遮罩編號，只用同一張影像內的像素對。
  - 依尺度建立像素身分向量 V(s,p)（式 (6)）；遮罩對應 Corr_m = 1(V(s,p1)·V(s,p2))（式 (7)）。
  - Correspondence distillation loss（式 (9)），加特徵範數正則 L_norm = 1 − ‖F(p)‖₂（式 (11)）。
  - 自動分解：在 3D 對 affinity 特徵做 HDBSCAN，只取均勻抽樣 1% 的 Gaussian（§3.5、註 2）。
  - 程式碼：
    - HDBSCAN 見 [`saga_gui.py` L534](https://github.com/Jumpat/SegAnyGAussians/blob/2d4c5d77c857c956d747e4775d3d72c4ec5dfe16/saga_gui.py#L534)。
- **(d) 訓練**
  - 在預訓練 3DGS 上訓練 affinity 特徵 10,000 iterations（附錄 A.2）。
  - 遮罩來自 SAM，不需要類別；開放詞彙另接 CLIP 投票（§3.5）。
- **(e) 過估／雜訊 Gaussian**
  - §3.3「Local Feature Smoothing」：「there are many noisy Gaussians in the 3D space that exhibit unexpectedly high feature similarities with the segmentation target … insufficient training due to small weights in rasterization or incorrect geometry structure learned by 3D-GS」。
  - 對策：訓練中把特徵換成 K 近鄰平均，f_g ← (1/K) Σ_{g′∈KNN(g)} f_g′，K = 16（附錄 A.2）。
  - Ablation（§4.4、Fig. 5）：「outliers are primarily eliminated through local feature smoothing」。
  - 程式碼：
    - [`scene/gaussian_model_ff.py` L338 起](https://github.com/Jumpat/SegAnyGAussians/blob/2d4c5d77c857c956d747e4775d3d72c4ec5dfe16/scene/gaussian_model_ff.py#L338)：`get_smoothed_point_features` 用 `pytorch3d.ops.knn_points`。
    - [`gaussian_renderer/__init__.py` L360](https://github.com/Jumpat/SegAnyGAussians/blob/2d4c5d77c857c956d747e4775d3d72c4ec5dfe16/gaussian_renderer/__init__.py#L360)：渲染時套用。
  - §4.2：3DGS 用大量與物體幾何不對齊的「outlier Gaussians」模擬反射。「Excluding these Gaussians results in empty holes … while including them introduces noise in other views」。
  - 原文沒有「這塊不屬於任何物體」的判斷。
- **(f) 內部**
  - §4.4：特徵範數正則「primarily impacts the Gaussians within objects」，讓內部 Gaussian 的特徵與表面對齊（Fig. 5，門檻 0.95 時物體仍完整）。
  - 原文未提實心補全。
- **(g) 稀疏視角**
  - 資料集為 NVOS（LLFF 子集）、SPIn-NeRF、3D-OVS 等（§4.1）。
  - 原文未提每場景視角數，也沒有稀疏視角實驗。
  - Limitation：小目標若不在 SAM 遮罩中就難以分割（§5）。

### 3-3 GARField (CVPR 2024)【全文＋程式碼】

- **(a) 輸入**
  - 有位姿的影像加 SAM 自動遮罩（§3.1）。
  - 遮罩的 3D 尺度：「partially train a radiance field and render a depth image from each training camera pose」（§3.1），屬於重建深度。
  - 程式碼：
    - [`garfield_pipeline.py` L112–122](https://github.com/chungmin99/garfield/blob/6ac813bdfae1801d609ef3f60ebf173b62d9a743/garfield/garfield_pipeline.py#L112-L122)：`points = origins + directions * depth`，depth 取自模型渲染。
    - [`garfield_datamanager.py` L205–227](https://github.com/chungmin99/garfield/blob/6ac813bdfae1801d609ef3f60ebf173b62d9a743/garfield/garfield_datamanager.py#L205-L227)：先用 3×3 侵蝕遮罩，再算 `extent = (curr_points.std(dim=0) * 2).norm()`；大於 `max_scale` 的遮罩丟棄。
- **(b) 3D 表示**
  - Nerfacto 加獨立的 scale-conditioned affinity field F_g(x, s)：hash grid 加 4 層 MLP，輸出 256 維單位球特徵（§3.2、§3.3）。
  - Affinity 梯度不影響 RGB（§3.3）。
- **(c) 2D→3D 與編號不一致**
  - 只在同一張影像內取像素對。原文：「this loss is only applied among rays sampled from the same image, since masks across different viewpoints have no correspondence」（§3.2.1）。
  - 同群用 L_pull = ‖F_A − F_B‖，不同群用 L_push = ReLU(m − ‖F_A − F_B‖)（§3.2.1）。
  - 衝突遮罩靠尺度條件共存（§3.2）。
  - 尺度監督加密，並加 containment 輔助 loss（§3.2.2）。
  - 程式碼 [`garfield_model.py` L162–243](https://github.com/chungmin99/garfield/blob/6ac813bdfae1801d609ef3f60ebf173b62d9a743/garfield/garfield_model.py#L162-L243)：
    - L184 起用 `torch.kron` 建 block-diagonal 遮罩，只留同一影像的像素對；
    - margin = 1.0；
    - containment 在較大尺度再拉近一次。
  - 分解：在 3D 點或 2D 渲染特徵上以遞減尺度遞迴做 HDBSCAN（§4）。
- **(d) 訓練**
  - 逐場景：NeRF 先訓練 2000 步再開始分群場；SAM 前處理 3–10 分鐘，訓練約 20 分鐘（§3.3）。
  - 不需要類別。
- **(e) 過估／雜訊**
  - 尺度大於 max_scale 的遮罩丟棄（程式碼 L219 註解「likely to be too noisy」）。
  - 補充材料：「spurious background points being grouped together with the object of interest, a behavior which could be remedied by more strongly taking geometric proximity into account」。
  - 原文沒有「非物體」判斷。
- **(f) 內部／沒被看到**
  - 原文未提內部標籤或補全。
  - Limitations：「if an object is only viewed from close up, it may never be grouped together because no input view contained it in full」（§6）。
- **(g) 稀疏視角**
  - 原文未提視角數實驗。
  - 補充材料：「when view coverage is insufficient, different sides of the same object can be grouped separately」（Fig. 11）。

### 3-4 Lifting by Gaussians, LBG (WACV 2025)【全文 §3、§5.1】

- **(a) 輸入**
  - 預訓練的 3DGS（主要用 MiniSplatting）加 SAM 三層級遮罩、CLIP 與 DINO 特徵（§3.2、§4.1）。
  - 原文提到 MiniSplatting 有「depth-based re-initialization」（§4.1），屬於 3DGS 自身的重建深度。
  - 原文未提感測深度。
- **(b) 3D 表示**：3DGS；物體 = Gaussian 集合加語意特徵（§3.2）。
- **(c) 2D→3D 與編號不一致**
  - 每個像素只對應 alpha-blending 權重最大的 Gaussian：i* = argmax_i α′_i Π(1−α′_j)，目的是減少「semantic bleeding」（§3.2）。
  - 逐幀增量合併，依兩個分數：
    - 幾何重疊 φ_geom(i,j) = |G_i^t ∩ G_j^{t−1}| / |G_i^t|；
    - 語意相似 φ_sem = 正規化 cos。
  - 貪婪合併；特徵以 running average 更新（§3.2）。
- **(d) 訓練**：原文稱「requires no per-scene training」（摘要）。不需要類別。
- **(e) 過估／雜訊**
  - 選用的後處理（§3.3）包括：
    - 統計離群點移除；
    - 3D 連通元件分析，用來 split 欠分割片段；
    - 未指派的群依最近鄰距離與重疊比，合併到主要群。
  - 原文沒有「非物體」判斷。
- **(f) 內部**
  - 每像素只取最大權重的 Gaussian，因此只有被選中的 Gaussian 拿到 ID。
  - 原文未討論其餘 Gaussian（例如內部 Gaussian）如何標記。
- **(g) 稀疏視角**
  - 原文未提稀疏視角實驗。
  - Limitation：小物體可能沒被合併捕捉（§5.1）。

---

## 補：Clutt3R-Seg (ICRA 2026)【全文主要段落】

> 不屬於三類。它不用感測深度，但用 MVS 深度估計器（重建深度），且有稀疏視角與 MaskClustering 的對照實驗，因此收錄。

- **(a) 輸入**
  - 有位姿的稀疏 RGB。
  - Grounded SAM，prompt 只用「object」（§III-A）。
  - 點雲來自「a depth estimation model (MVSAnywhere [10])」（§III-A），屬於重建深度。
  - 結論中的限制：「Limitations remain due to predicted depth, which lowers reconstruction quality at stricter thresholds」（§V）。
- **(b) 3D 表示**
  - 5 mm voxel 下採樣點雲，每個 voxel 至少 m = 3 個點（§IV Implementation）。
  - 以距離加法向量 d_ij = α‖x_i−x_j‖ + β(1−⟨n_i,n_j⟩) 聚成 super-voxel（式 (1)）。
- **(c) 2D→3D 與編號不一致**
  - 每個視角建階層實例樹，原則是「at most one proper segment along each root-to-leaf path」，以葉節點當候選（§III-B-1）。
  - 跨視角兩階段分群（Algorithm 1）：
    - 先用空間相似：以 super-voxel 佔有率算加權 Jaccard（式 (2)），τ_spat = 0.5；
    - 再用語意相似：Duoduo CLIP 的 cos（式 (3)），τ_sem = 0.65。
  - 殘餘節點在「父節點的其他後代都是殘餘」時以父節點取代（§III-B-3）。
  - 最後依點覆蓋率加權，多數決投票到 super-voxel（§III-B-4）。
- **(d) 訓練**：原文稱「zero-shot」「training-free」（摘要、§IV）。
- **(e) 過估**
  - 「noise-robust voxel aggregation at 5 mm with a minimum occupancy of m = 3 per voxel」（§IV）。
  - 原文未提 ghost，也沒有「非物體」判斷。
- **(f) 內部／沒被看到**
  - 原文：嚴重遮擋「can prevent recovery of fully hidden objects」（§V）。
  - 原文未提內部補全。
- **(g) 稀疏視角**
  - Table IV（GraspClutter6D），AP25／AP50／AP：

    | 方法（視角數） | AP25 | AP50 | AP |
    |---|---|---|---|
    | Clutt3R-Seg（4 視角） | 69.00 | 16.54 | 2.67 |
    | Clutt3R-Seg（6 視角） | 72.46 | 19.46 | 3.15 |
    | Clutt3R-Seg（8 視角） | 74.34 | 20.79 | 3.41 |
    | MaskClustering（8 視角） | 47.22 | 3.95 | 0.56 |
    | GraphSeg（8 視角） | 30.54 | 6.20 | 1.08 |

  - 原文對 MaskClustering 的說法：「under sparse-view occluded scenes, the small observer set makes containment-based support unreliable」（§IV-B）。
  - 比較時已把各方法的深度後端統一為 MVSAnywhere（§IV-B）。
