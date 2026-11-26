# 多視角 2D 基礎模型特徵 → 3D 點／voxel：合成方式、網路輸入、實例分割目標（文獻筆記）

- **日期**：2026-11-25
- **問題摘要**：整理「把多視角 2D 特徵（CLIP／OpenSeg／LSeg／DINO）或 2D 遮罩提升到 3D 點／voxel，再分群或訓練 3D 網路做（不分類別）實例分割」的方法。每篇回答：(a) 2D 特徵種類與維度；(b) 多視角怎麼合成到每個 3D 點、可見性怎麼判斷、沒被看到的點怎麼處理；(c) 合成後的用途（直接分群／網路輸入／蒸餾目標）與骨幹；(d) 訓練目標、怎麼得到不分類別的實例；(e) 依賴項；(f) 合成方式的消融。
- **撰寫規則**：只寫原文或程式碼裡有的；沒寫的標「原文未提」。由程式碼「推導」出的數學關係會明確標「由程式碼推導」。不排名、不推薦、不下結論。
- **讀取方式**：PDF 由 arXiv 下載後以 `pdftotext` 轉文字閱讀；程式碼為 `git clone --depth 1` 的官方 repo，連結固定在下表 commit。PDF 轉文字時表格欄位會錯位，凡對位有疑慮的表格數字都另外註明。

## 來源清單與讀到的程度

| # | 論文 | 論文來源 | 讀到的程度 | 官方程式碼（固定 commit） |
|---|---|---|---|---|
| 1 | OpenScene (Peng et al., CVPR 2023) | https://arxiv.org/abs/2211.15654 （v2） | **全文**（主文全部；arXiv 版不含補充材料） + **程式碼** | https://github.com/pengsongyou/openscene/tree/0f369bc73d0724ae24b5e46bbada193f8ee9d193 |
| 2 | ConceptFusion (Jatavallabhula et al., RSS 2023) | https://arxiv.org/abs/2302.07241 （v3） | **部分全文**：Sec. IV（方法）、IV 實作細節、V-D（消融）、附錄 A3–A7；Sec. II/III、V-A～C、VI 只瀏覽表格標題，沒有細讀 + **程式碼** | https://github.com/concept-fusion/concept-fusion/tree/4457c1f718a5612c2efc57b93a2dc152fed8a03d ；融合實作在 gradslam 的 `conceptfusion` 分支：https://github.com/gradslam/gradslam/tree/59ca872e3d265ad09f63c4793d011fad67064452 |
| 3 | OpenMask3D (Takmaz et al., NeurIPS 2023) | https://arxiv.org/abs/2306.13631 （v2） | **全文**（Sec. 3、4、附錄 A、B.1、B.2、C） + **程式碼** | https://github.com/OpenMask3D/openmask3d/tree/3bc3fc52693b25668d0e91d55a2ea714544a4749 |
| 4 | UnScene3D (Rozenberszki et al., CVPR 2024) | https://arxiv.org/abs/2303.14541 （v2，含附錄 7.x） | **全文**（主文＋附錄） + **程式碼** | https://github.com/RozDavid/UnScene3D/tree/7719000ceba13f1b83240c3acc29649fd512d41b |
| 5 | Segment3D (Huang et al.；發表會議未查證) | https://arxiv.org/abs/2312.17232 （v1） | **全文**（Sec. 3、4，附錄 A–C；Sec. 1–2 只瀏覽）；程式碼**只 clone，沒有逐行讀** | https://github.com/LeapLabTHU/Segment3D （clone 到的 commit c510d89a66c372c5358384d6d619f713506214db） |
| 6 | SAI3D (Yin et al.；發表會議未查證) | https://arxiv.org/abs/2312.11557 （v2） | **全文**（Sec. 3、4；arXiv 版不含補充材料） + **程式碼** | https://github.com/yd-yin/SAI3D/tree/1d9a6a2393c5005276c28cb9eb95391d799d1279 |
| 7 | MaskClustering (Yan et al.；發表會議未查證) | https://arxiv.org/abs/2401.07745 （v2） | **全文**（Sec. 3、4；arXiv 版不含補充材料） + **程式碼** | https://github.com/PKU-EPIC/MaskClustering/tree/eb2d41c2267cde21966f4340c37b8cf94b05c23c |
| — | Open3DIS (Nguyen et al.) | https://arxiv.org/abs/2312.10671 | **未讀**（只下載 PDF，內容沒有讀，本筆記不描述） | — |

下文程式碼連結的格式是 `<repo>/blob/<commit>/<路徑>#L<行>`。為了方便閱讀，下文用縮寫：
- `OS` = `https://github.com/pengsongyou/openscene/blob/0f369bc73d0724ae24b5e46bbada193f8ee9d193`
- `CF` = `https://github.com/concept-fusion/concept-fusion/blob/4457c1f718a5612c2efc57b93a2dc152fed8a03d`
- `GS` = `https://github.com/gradslam/gradslam/blob/59ca872e3d265ad09f63c4793d011fad67064452`
- `OM` = `https://github.com/OpenMask3D/openmask3d/blob/3bc3fc52693b25668d0e91d55a2ea714544a4749`
- `US` = `https://github.com/RozDavid/UnScene3D/blob/7719000ceba13f1b83240c3acc29649fd512d41b`
- `SA` = `https://github.com/yd-yin/SAI3D/blob/1d9a6a2393c5005276c28cb9eb95391d799d1279`
- `MC` = `https://github.com/PKU-EPIC/MaskClustering/blob/eb2d41c2267cde21966f4340c37b8cf94b05c23c`

## 沒查到的項目

1. **OpenScene 的多視角融合消融**：Sec. 3.1 寫「An ablation study on different fusion strategies are discussed in supplemental」，但 arXiv v2 不含補充材料，我也沒有取得補充材料 → 平均／加權／最大等融合策略的比較結果**沒查到**。
2. **ConceptFusion**：Table VII（3D vs 2.5D）、Table VIII（SAM vs Mask2Former）的數值沒有摘錄；沒細讀的章節裡是否有「多視角融合權重 α」的消融，**沒查到**（已讀章節裡沒有）。
3. **SAI3D、MaskClustering 的補充材料**沒有取得（MaskClustering 的 mask ID 分布計算細節、clustering 完整統計都在補充材料）。
4. **Segment3D**：Stage 2 信心門檻 τc 的數值在已讀內容裡沒有；程式碼沒有逐行核對。
5. **UnScene3D**：self-training 網路的輸入通道（座標／顏色／法向量）原文沒寫，程式碼的 data config 也沒有追到最後的設定值。
6. **Open3DIS**：沒有讀。
7. **體積內部 voxel**：以上七篇已讀的內容都以「表面點雲／網格頂點」當 3D 表示，**沒看到**處理體積內部（不可見）voxel 的描述。

---

## 1. OpenScene（全文＋程式碼）

**(a) 2D 特徵**
- 像素層級（per-pixel）特徵，來自凍結的 2D 開放詞彙分割模型 OpenSeg 或 LSeg：`I_i ∈ R^{H×W×C}`（Sec. 3.1 “Image Feature Extraction”）。
- 維度：OpenSeg 768、LSeg 512（`OS/models/disnet.py#L25-L32`；`OS/scripts/feature_fusion/scannet_openseg.py#L132` 寫 `feat_dim = 768`）。
- 程式碼取 OpenSeg 輸出的 `ppixel_ave_feat`（`regional_pool=True` 預設），再用最近鄰 resize 到 240×320（`OS/scripts/feature_fusion/fusion_util.py#L42-L68`）。

**(b) 多視角合成**
- 公式：`f^2D = φ(f_1,…,f_K)`，φ 是**平均池化（average pooling）**，K 是 point p 被關聯到的視角數（Sec. 3.1 “Fusing Per-Pixel Features”）。
- 程式碼：逐視角累加 `sum_features[mask!=0] += feat_2d_3d[mask!=0]`、`counter += 1`，最後 `feat_bank = sum_features/counter`，是等權平均（`OS/scripts/feature_fusion/scannet_openseg.py#L74-L108`）。
- 投影：針孔模型 `ũ = I_i·E_i·p̃`，直接四捨五入到像素（Sec. 3.1 “2D-3D Pairing”；`fusion_util.py#L117-L121`）。
- 可見性／遮擋：有深度圖的室內資料集（ScanNet、Matterport3D）做遮擋測試（Sec. 3.1）。程式碼的條件是 `|D_sensor(u) − z_p| ≤ 0.25 · D_sensor(u)`（`fusion_util.py#L125-L131`；門檻 `visibility_threshold = 0.25` 在 `scannet_openseg.py#L127`）。另外會捨棄影像邊緣 10 px（`scannet_openseg.py#L130`）。沒有深度時只檢查 `z>0` 且落在影像內（`fusion_util.py#L132-L134`）。
- 沒被看到的點：`counter==0` 的點把分母設成 1e-5，結果是零向量（`scannet_openseg.py#L107-L108`）。存檔時只保留至少被一個視角看到的點（`point_ids`／`mask_full`，`fusion_util.py#L79-L89`），蒸餾 loss 也只算這些點（`OS/run/distill.py#L322`）。3D 網路對所有輸入點都會輸出特徵（Sec. 3.2）。

**(c) 合成後怎麼用**
- 有三種用法（Sec. 3.2–3.4）：
  1. 融合特徵 `F^2D` 直接和 CLIP 文字嵌入算 cosine（“2D Fusion”）。
  2. 當作**蒸餾目標**，訓練只吃 3D 幾何的網路 `E^3D: R^{M×3} → R^{M×C}`（式 (1)）。
  3. 2D／3D 集成：對每個點分別算 `f^2D`、`f^3D` 和 N 個文字提示的 cosine，取最大值較高的那一個（式 (2)、Sec. 3.3）。這一步需要一組文字提示。
- 骨幹：MinkowskiNet18A（Sec. 3.2；`OS/config/scannet/ours_openseg.yaml#L12` `arch_3d: MinkUNet18A`），voxel 2 cm（同檔 `#L7`）。
- 網路輸入只有座標，顏色固定為 (1,1,1)（`input_color: False`，`ours_openseg.yaml#L8`；`OS/dataset/feature_loader.py#L180-L184`）。

**(d) 訓練目標**
- `L = 1 − cos(F^2D, F^3D)`（式 (3)；`OS/run/distill.py#L324-L326`，`loss_type: cosine` 在 `ours_openseg.yaml#L19`）。
- 原文只做語意層級的查詢與分割，沒有產生實例（原文未提實例分割）。OpenMask3D 把 OpenScene 的逐點特徵在實例遮罩內**平均**，當成比較的基準（見 §3(f)）。

**(e) 依賴**
- 3D 網格或點雲＋已知位姿的影像（Fig. 3）。室內遮擋測試要深度圖。
- MinkowskiEngine（`OS/run/distill.py` 用 `SparseTensor`）。
- OpenSeg 以 TensorFlow saved model 載入（`scannet_openseg.py#L152-L158`）。

**(f) 合成方式消融**
- 融合策略（平均以外）的比較放在補充材料 → **沒查到**（見「沒查到的項目」1）。
- Table 4 比較的是「2D Fusion vs 3D Distill vs 2D-3D Ensemble」三種特徵來源，不是多視角合成方式。mIoU／mAcc 如下：
  - ScanNet，OpenSeg：41.4/63.6、46.0/66.3、47.5/70.7。
  - ScanNet，LSeg：50.0/62.7、52.9/63.2、54.2/66.6。
  - Matterport3D，OpenSeg：32.4/45.0、41.3/55.1、42.6/59.2。
  - 對位方法：用 Table 2 已知的 Ensemble 數值核對列順序。
- Table 5：集成時約 70% 的點選用 3D 特徵；類別數 K 從 21 增加到 160 時，選 2D 的比例從 28.56% 升到 32.46%。

---

## 2. ConceptFusion（部分全文＋程式碼）

**(a) 2D 特徵**
- 由**遮罩層級的 CLIP 特徵**組出「pixel-aligned」特徵（Sec. IV-B）：
  - 全域特徵 `f^G = F(X)`：整張影像的 CLIP。
  - 區域特徵 `f^L_i = F(b_i)`：對 class-agnostic 遮罩 `r_i` 的外框 `b_i` 做裁切再過 CLIP。
- 混合方式：
  - 式 (3)：`ϕ_i = cos(f^L_i, f^G)`。
  - 式 (4)：`φ̄_i` = 與其他區域特徵的平均相似度（uniqueness 項）。
  - 式 (5)：`w_i = softmax_i((ϕ_i + φ̄_i)/τ)`，τ=1。
  - 式 (6)：`f^P_i = w_i f^G + (1−w_i) f^L_i`，正規化後指派給遮罩 `r_i` 內的像素。
  - 一個像素可以屬於多個遮罩，累加後再正規化（Sec. IV-B；附錄 A4）。
- 遮罩來源：Mask2Former（每張 100 個提案）或 SAM。用 SAM 時**拿掉式 (4) 的 uniqueness 項**（Sec. IV-D “Implementation details”）。
- 程式碼（SAM 版）：`softmax(cos(global, roi))` → `w·f^G + (1−w)·f^L` → 對遮罩內像素累加並正規化（`CF/examples/extract_conceptfusion_features.py#L159-L205`）。CLIP 用 open_clip `ViT-H-14`（同檔 `#L70`），維度 1024（`#L167` 註解 `(1, 1024)`）。

**(b) 多視角合成**
- 以 PointFusion 式的 surfel 地圖逐幀融合（Sec. IV-A），式 (1)(2)：
  `f^P_{k,t} ← (c̄_k f^P_{k,t−1} + α f^P_{u,v,t}) / (c̄_k + α)`，`c̄_k ← c̄_k + α`。
  權重 `α = exp(−γ²/2σ²)`，γ 是到相機中心的徑向距離，σ = 0.6（Sec. IV-A）。
- 程式碼：`get_alpha` 算 `exp(−‖p‖²/(2σ²))`（`GS/gradslam/slam/fusionutils.py#L15`）。`embedding_fusion_method == "slam"` 分支即上式的信心加權移動平均（`GS/.../fusionutils.py#L748-L766`）。程式另有 `"bayes"` 分支（逐元素相乘，`#L768-L779`），論文沒有提到。
- 可見性／對應：
  - 用深度圖產生 vertex/normal map。
  - 用 PointFusion 的投影資料關聯，以距離 5 cm、法向夾角 20° 的門檻捨棄有雜訊的對應（附錄 A3）。
  - 雜訊深度依 PointFusion 流程過濾（Sec. IV-A）。
  - 全零的特徵向量視為無效，不參與融合（`fusionutils.py#L723-L729`）。
- 沒被看到的點：
  - 新像素如果沒有對應到既有地圖點，就新增為新地圖點（`fusionutils.py#L791-L815`）。
  - 已在地圖上但本幀沒看到的點，特徵維持不變（同函式只更新有對應的點）。

**(c) 合成後怎麼用**
- 直接用：每點特徵和查詢向量算 cosine `s_k = ⟨f_k, q⟩`。查詢可以是文字、點選、影像或音訊。
- 後處理：分數門檻、NMS，以及（可選）分群，得到 3D 感興趣區域（Sec. IV-C）。
- 不訓練 3D 網路（原文未提訓練）。

**(d) 訓練目標**
- 無訓練（zero-shot，Sec. I、IV）。原文未提不分類別的實例分割。

**(e) 依賴**
- RGB-D 序列與位姿。
- ∇SLAM（gradslam `conceptfusion` 分支）的 PointFusion（Sec. IV-D；附錄 A3；`CF/examples/run_feature_fusion_and_save_map.py` 引用 `gradslam.slam.pointfusion`）。
- 室外資料用 LiDAR 加 LegoLOAM（附錄 A3）。

**(f) 合成方式消融**
- Table VI（ScanNet，mAcc / f-mIoU）消融的是**單張影像內**組 pixel-aligned 特徵的方式：
  - 只用 global CLIP：0.35/0.48。
  - Mask2Former＋只用 local CLIP：0.43/0.33。
  - 去掉 uniqueness 項：0.55/0.46。
  - 完整版：0.63/0.58。
- 多視角融合權重 α 的消融：已讀章節沒有（見「沒查到的項目」2）。

---

## 3. OpenMask3D（全文＋程式碼）

**(a) 2D 特徵**
- **遮罩（實例）層級**的 CLIP 影像嵌入。
- CLIP ViT-L/14（336 px），768 維（Sec. 4.1.1 “implementation details”；`OM/openmask3d/configs/openmask3d_inference.yaml#L29`；`OM/openmask3d/mask_features_computation/features_extractor.py#L133`）。

**(b) 多視角合成（合成單位是 3D 實例遮罩，不是逐點）**
- 對每個 3D 遮罩 i 和每個視角 j：
  - `vis(i,j)` = 遮罩內可見點數，`s_ij = vis(i,j) / max_j' vis(i,j')`。
  - 選 top-`k_view` 個視角，`k_view = 5`（Sec. 3.2.1、Sec. 4.1.1）。
  - 程式碼依「可見點投影到的像素數」排序取前 k（`features_extractor.py#L101-L104`）。
- 遮擋判斷：
  - 原文：`w − d > k_threshold` 視為被遮擋，`k_threshold = 0.2`（Sec. 3.2.1、4.1.1）。
  - 程式碼：`|D_sensor − z| ≤ vis_threshold` 才算可見（`features_extractor.py#L66-L69`；`vis_threshold: 0.2` 在 `openmask3d_inference.yaml#L21`）。
- 每個選中的視角：
  - 隨機取 5 個投影點當提示跑 SAM，共 10 輪，留分數最高的 2D 遮罩（Algorithm 1）。
  - 依遮罩裁 L=3 層、外擴比例 `k_exp = 0.1` 的框（Sec. 3.2.2）。
- **k·L 個裁切的 CLIP 特徵做平均**，得到每個遮罩的特徵（Sec. 3.2.3；`features_extractor.py#L173-L179`，先逐裁切 L2 正規化再 `mean`）。
- 每個點的特徵：遮罩內所有點共用該遮罩特徵（附錄 C 視覺化說明）。
- 沒被看到：原文假設每個遮罩至少在一個視角可見（Sec. 3.2.1）。程式碼裡沒有任何裁切的遮罩，特徵維持初始化的零向量（`features_extractor.py#L133`、`#L173`）。

**(c) 合成後怎麼用**
- 直接用：遮罩特徵和文字嵌入算 cosine，指派類別（Sec. 4.1.1 “Class assignment”）。
- 不訓練新的 3D 網路。

**(d) 訓練目標／實例怎麼來**
- 實例遮罩來自**凍結**的 Mask3D mask module（MinkowskiUNet 骨幹＋transformer decoder）。這個 module 在 ScanNet200 上**有標註監督**訓練。OpenMask3D 只丟掉類別預測和信心分數（Sec. 3.1；附錄 A.1）。
- 不連續的遮罩用 DBSCAN（ε = 0.95）再切開（附錄 A.1）。

**(e) 依賴**
- 已知位姿的 RGB-D 序列＋重建點雲（Sec. 3 “Input”）。
- 深度用於遮擋判斷。
- Mask3D（MinkowskiEngine）、SAM、CLIP。

**(f) 合成方式消融**
- Table 6（top-k 視角數，ScanNet200 AP）：k=1：13.6；k=5：15.4；k=10：15.4。
- Table 4（SAM 2D 遮罩／多尺度裁切，AP）：兩者都不用 12.9；只用多尺度 14.3；只用 SAM 14.1；兩者都用 15.4。
- Table 7（Replica，裁切層數與外擴比例）：層數 1/3/5 → AP 11.3/13.1/12.8；外擴 0.05/0.1/0.2 → 12.9/13.1/12.8。
- 和「逐點融合後在遮罩內平均」的比較（OpenScene 特徵＋同一組遮罩，平均方式見 Sec. 4.1.1 “Methods in comparison”、附錄 C）：
  - Table 1（ScanNet200，預測遮罩，AP）：OpenScene 2D Fusion（OpenSeg）11.7、3D Distill 4.8、2D/3D Ens 5.3、2D Fusion（LSeg）6.0；OpenMask3D（CLIP 裁切）15.4。
  - Table 5（GT 遮罩，AP）：OpenScene 2D Fusion（OpenSeg）22.9、（LSeg）11.8；OpenMask3D 29.1。
  - 這兩組比較的 2D 特徵模型不同（OpenSeg／LSeg vs CLIP ViT-L/14），附錄 C 有說明。

---

## 4. UnScene3D（全文＋程式碼）

**(a) 2D 特徵**
- 2D：DINO 自監督特徵（Sec. 3.1.1 引用 [3]）。程式碼預設 `dino_vits8`、stride 4、第 10 層、`descriptors`（key facet），維度 384（`US/pseudo_masks/config/default.yaml#L52-L55`；`US/models/encoders_2d/dino.py#L21-L27`）。屬於 patch 像素層級。
- 3D：CSC 自監督預訓練的 Res16UNet34C 特徵（Sec. 3.3）。

**(b) 多視角合成**
- 原文：「用對應的深度與相機位姿把 2D 特徵 back-project」（Sec. 3.1.1）。**多視角怎麼合成，原文未提。**
- 程式碼：
  1. **投影方式**：`Project2DFeaturesCUDA` 對每個像素沿射線在 **voxel occupancy 格子**中步進，步長 voxel_size/2，深度範圍 0.1–4.0 m。射線碰到的**第一個佔用 voxel** 接收該像素特徵（`US/utils/cuda_utils/project_image_cuda_kernel.cu#L23-L65`；參數在 `US/utils/cuda_utils/raycast_image.py#L19-L28`）。這個投影函式的輸入是 occupancy 和位姿，沒有深度圖參數（`raycast_image.py#L30-L77`）。
  2. **單一視角內**：同一 voxel 收到的多個像素特徵，以命中次數平均（`raycast_image.py#L65-L70`）。
  3. **跨視角**：本視角有命中的 voxel 更新成 `stack(舊值, 本視角值).mean(0)`，初值是零向量（`US/pseudo_masks/unscene3d_pseudo_main.py#L294`、`#L320-L328`；attention 版 `#L300-L313`）。
     - *由程式碼推導*：T 個視角依序更新後，第 t 個視角的權重是 2^−(T−t+1)（越晚處理的視角權重越大），初始零向量也佔 2^−T。之後算相似度前會做 L2 正規化（`#L93`、`#L102-L103`），所以整體尺度不影響結果，各視角間的相對權重則會影響。
- 遮擋：程式碼靠「射線第一個命中的佔用 voxel」隱含處理；原文未說明。
- 再聚合到幾何 primitive：
  - 在網格上用 Felzenszwalb 切成 segment（Sec. 3.1.3）。
  - segment 特徵 = segment 內**非零**特徵的 voxel 取平均。程式另有 `max` 選項，預設 `mean`（`unscene3d_pseudo_main.py#L350-L367`；`default.yaml#L69`）。
- 沒被看到：
  - 全零特徵的 voxel 不參與 segment 平均（`#L361-L364`）。
  - 整個 segment 都沒有特徵時，用相鄰 segment 特徵的平均補；鄰居也全零就用全場景平均（`#L378-L397`）。

**(c) 合成後怎麼用**
- **直接分群**產生初始偽遮罩：在 segment 上做迭代 Normalized Cut（Sec. 3.1.4；附錄 Algorithm 1）。
  - 2D、3D 兩種模態分別算 cosine 相似矩陣 A^2D、A^3D，再取「weighted average」（Sec. 3.1.4）。程式碼是等權 `(A_a + A_b)/2`（`unscene3d_pseudo_main.py#L98-L112`）。
  - 以 τ_cut 二值化：原文為只用幾何 0.55、兩模態 0.65（附錄 7.4）；程式碼預設與腳本都是 0.6（`default.yaml#L64`；`US/pseudo_masks/scripts/unscene3d_dino_2d3d.sh#L3`）。
  - 取第二小特徵向量大於平均值的部分為前景；再依網格連通性只保留含最大激活值的連通塊（Sec. 3.1.4；附錄 Algorithm 1）。
- 2D 特徵**不當網路輸入**：「color features are only used for the initial pseudo mask generation, during self-training iterations and test time only 3D features were used」（Sec. 4，Table 3 討論）。
- self-training 網路：Mask3D 的 transformer 架構，Res16UNet34C 稀疏 voxel UNet（MinkowskiEngine），從零初始化（Sec. 3.3）。

**(d) 訓練目標／不分類別實例**
- 偽遮罩當 mask-head 監督；class head 收斂成前景／背景兩類（Sec. 3.2）。
- Hungarian 配對，loss 為 dice＋BCE 加權組合（Sec. 3.3）。
- 套用 DropLoss：和前一輪標註重疊小於 τ_drop 的預測不反傳（附錄 7.2）。
- 共 4 輪 self-training。每輪加入最有信心的 K 個預測，並以 segment IoU 門檻判斷是否加入（Sec. 3.2；Table 4）。

**(e) 依賴**
- **網格**：graph coarsening 用網格頂點與面邊。Limitations 段寫「We rely on a mesh representation」；ARKitScenes 的 LiDAR 先做 Poisson 重建成網格（Sec. 4）。
- RGB 影像＋位姿（僅產生偽遮罩時用）；MinkowskiEngine；自寫 CUDA raycast。

**(f) 合成方式消融**
- 多視角合成方式：原文未提消融。segment 內 mean vs max：已讀內容沒有比較。
- 模態消融 Table 3（單輪 self-training 後 AP／4 輪後 AP Final）：3D only 9.2/13.3；2D only 9.4/15.7；both 10.4/15.9。初始偽遮罩品質見 Table 12。
- 其他相關消融：
  - Table 6（loss）：baseline 7.2、projection loss 4.7、DropLoss 10.4（單輪 AP）；AP Final 為 14.2/7.2/15.9（對應三種 loss 列）。
  - Table 7：τ_cut 0.40–0.80。
  - 附錄 7.4：連通塊保留方式 Max/Avg/Largest/No Sep 的比較，數值表在文字擷取中沒有對齊，未摘錄。

---

## 5. Segment3D（全文；程式碼未逐行讀）

**(a) 2D 特徵**
- 不用特徵向量，用 **SAM 自動遮罩**（規則格點提示，每張平均約 50 個）當偽標註（Sec. 3.1）。
- 一個像素被多個遮罩覆蓋時，指派給 predicted IoU 最高的那個（附錄 A）。

**(b) 多視角合成**
- Stage 1 **不做跨視角合併**：每張 RGB-D 用深度依式 (1) `P = R^⊤(D_p K^{−1} p̃) − R^⊤ t` 反投影成「部分點雲」。像素與點一對一，所以直接得到每點的遮罩標籤（Sec. 3.1 “Data Preparation”）。
- Stage 2：把預訓練模型套到完整點雲上，產生預測遮罩。信心 `c = c_mask · c_obj`，其中 `c_mask` 是 σ(h) > 0.5 的點的平均信心，`c_obj` 是「object」類機率。取 c 高於 τ_c 的遮罩當監督（Sec. 3.2）。τ_c 數值：已讀內容沒有。
- 可見性：Stage 1 的點都來自該視角深度，所以全部可見。原文未另外討論遮擋。

**(c) 合成後怎麼用**
- 遮罩當 **3D 網路的訓練目標**。
- 架構仿 Mask3D：Minkowski Res16UNet34C 稀疏卷積骨幹＋transformer decoder。150 個 query，位置用 FPS 選取並以 Fourier 位置編碼初始化。query 的 mask 特徵和所有點特徵算 cosine → sigmoid → 以 0.5 二值化（Sec. 3.1 “Model Architecture”；附錄 A）。

**(d) 訓練目標／不分類別實例**
- `L = L_mask + λ_obj L_obj`，`L_mask = λ_dice L_dice + λ_ce L_ce`（式 (2)(3)）。先做 bipartite matching：配到的 query 標「object」，沒配到的標「no object」（Sec. 3.1）。λ_obj、λ_dice、λ_ce = 2、2、5（附錄 A）。
- Stage 2 拿掉 `L_obj`，因為只選高信心遮罩，沒被標的物體不應被判為無效（Sec. 3.2）。
- Stage 2 選出的遮罩用 DBSCAN 切開錯誤合併（附錄 A）。

**(e) 依賴**
- 深度（產生部分點雲）、完整重建點雲（Stage 2）、MinkowskiEngine、SAM；voxel 2 cm（附錄 A）。

**(f) 消融**
- 不涉及特徵合成。
- Table 3：只做 Stage 1 為 AP 7.4／AP50 15.2／AP25 31.2；加上 Stage 2 為 12.0／22.7／37.8。
- Table 4：預訓練加入 ScanNet++ 34k 幀後，AP 12.0 → 13.7。

---

## 6. SAI3D（全文＋程式碼）

**(a) 2D 特徵**
- 不用特徵向量，用 SAM 自動遮罩的**遮罩 ID**。重疊時保留 predicted IoU 最高者，得到不重疊的遮罩（Sec. 3.1）。

**(b) 多視角合成（合成單位是 superpoint 之間的親和度）**
- 3D primitive：用 normal-based graph cut 把點雲過切成 superpoint `Q_i`（Sec. 3.1）。
- 單一視角：統計投影後 primitive `Q^2D_{i,m}` 覆蓋到的遮罩 ID，做成正規化直方圖 `h_{i,m}`。單視角親和度 `A^m_{ij} = h_{i,m}·h_{j,m} / (|h_{i,m}||h_{j,m}|)`（式 (2)）。
- 多視角：加權平均 `A_ij = Σ_m w^m_{ij} A^m_{ij} / Σ_m w^m_{ij}`（式 (3)）。權重 `w^m_{ij}` 是兩個 primitive 在該視角可見比例的乘積（式 (4)）；任一個不可見時 w = 0。
- 程式碼：
  - 逐視角累加 `confidence_sum += seen_i·seen_j`、`similar_sum += sim·seen_i·seen_j`（`SA/helpers/sai3d_utils.py#L283-L338`，乘積在 `#L333`）。
  - `adj = similar_sum / confidence_sum`，再以 `max(adj_ij, adj_ji)` 對稱化（`SA/sai3d_base.py#L388-L401`）。
  - 可見比例只計標籤 > 0 的點，也就是落在 SAM 遮罩外（背景 0）的點視為不可見（`sai3d_base.py#L373`，註解寫「將 mask 中黑色區域也視為被遮擋」）。
- 可見性：
  - 原文：可見比例 = primitive 中可見點的比例，可見比例為 0 的影像捨棄（Sec. 3.2 “Primitive projection”）。
  - 程式碼：投影點在影像內，且 `np.isclose(z, D_sensor, rtol=0.15)`（`sai3d_base.py#L205`、`#L222-L231`；`--thres_dis 0.15` 在 `SA/sai3d.py#L361-L362`）。

**(c) 合成後怎麼用**
- **直接分群**：在 superpoint 圖上做 progressive region growing。
  - 門檻由高到低分階段：程式預設 0.9 → 0.5，分 5 階段（Sec. 3.3；`SA/sai3d.py#L357-L358`、`#L390-L393`）。
  - multi-level 合併準則：候選節點對區域內所有節點的親和度，依圖距離衰減加權求和（Sec. 3.3；`sai3d_base.py#L406-L450`）。
- 無 3D 網路。

**(d) 訓練目標**
- 無訓練（training-free，Sec. 3 開頭）。
- 開放詞彙查詢用 OVSeg 2D 遮罩反投影，與 3D 實例重疊超過 50% 者指派（Sec. 3.4）。

**(e) 依賴**
- 點雲、已知位姿的 RGB-D（深度用於可見性），SAM。

**(f) 消融**
- 加權方式（式 (4) vs 等權）的消融：已讀內容沒有。
- Table 5（ScanNetV2，superpoint／multi-level／progressive 的開關）：全關 AP 19.5，全開 AP 30.8。中間各列的 ✓ 在文字擷取中沒有對齊，未摘錄。
- Fig. 8：使用視角比例從 1% 到 20%，SAI3D 的 AP 隨視角增加而上升；在 1% 視角時 AP > 20。

---

## 7. MaskClustering（全文＋程式碼）

**(a) 2D 特徵**
- 分群階段只用 2D 遮罩，不用特徵向量：CropFormer 的 entity-level 遮罩（Sec. 3.1、3.5）。
- 語意特徵：CLIP ViT-H，在實例決定**之後**才計算（Sec. 3.4、3.5）。程式碼用 open_clip `ViT-H-14`／`laion2b_s32b_b79k`（`MC/semantics/get_open-voc_features.py#L101-L107`）。

**(b) 多視角合成**
- 遮罩點雲 `P_{t,i}`：用深度反投影遮罩，再以半徑 3 cm 的 ball query 對到重建點雲（Sec. 3.5；`MC/utils/mask_backprojection.py#L9`、`#L25-L26`）。
- 可見性：
  - 點 p 在第 t 幀可見 ⇔ p ∈ P_t，P_t 是第 t 幀所有遮罩點雲的聯集（Sec. 3.2 “Notations”）。
  - 遮罩在第 t 幀可見 ⇔ 至少 τ_vis = 0.3 的點可見（同節；`MC/configs/scannet.json#L2`）。
- 遮罩對遮罩的 **view consensus rate**：
  - `c = n_supporter / n_observer`（式 (1)），observer 是兩個遮罩都可見的幀。
  - 某幀中存在一個遮罩同時「近似包含」兩者（≥ τ_contain = 0.8），該幀就算 supporter。
  - c ≥ τ_rate = 0.9 時連邊（式 (2)）。
- 迭代分群：observer 數門檻由前 5% 逐步降到 95%，每輪合併連通元件，並以聯集近似更新 F、M（Sec. 3.3）。
- under-segment 過濾：原文 τ_filter = 0.2（Sec. 3.2.3）；程式設定檔為 0.3（`MC/configs/scannet.json#L3`）。
- 實例特徵：
  - 依「遮罩點覆蓋該實例點數的比例」（coverage）排序，取前 5 個遮罩（Sec. 3.4；`MC/utils/post_process.py#L72-L81`、`#L126-L128`）。
  - 每個遮罩的多尺度裁切 CLIP 特徵先平均（`get_open-voc_features.py#L143`），再對 5 個遮罩取平均（`MC/semantics/open-voc_query.py#L38-L40`）。
- 沒被看到的點：實例點雲是所屬遮罩點雲的聯集（Sec. 3.3）。從未落在任何遮罩的點怎麼處理，原文未提。

**(c) 合成後怎麼用**
- 實例由**遮罩圖分群**直接得到；CLIP 特徵只用於開放詞彙語意查詢（Sec. 3.4）。
- 無 3D 網路。後處理用 DBSCAN 切開不連通的點群（Sec. 3.5）。

**(d) 訓練目標**
- 無訓練。

**(e) 依賴**
- 已知位姿的 RGB-D（深度用於反投影）、重建點雲、CropFormer、pytorch3d `ball_query`。

**(f) 消融**
- Table 3（ScanNet200，under-seg 過濾／迭代分群，AP）：兩者都不用 10.0；只用過濾 11.0；只用迭代 11.7；兩者都用 12.0。
- Table 4（分群演算法，AP）：connected component 11.0、clique 11.3、HCS 11.9、不用近似 11.8、本法 12.0。此對位依 PDF 文字擷取的列順序推定，原表排版與 Table 5 交錯。
- Table 5：超參數在給定範圍內 AP 約 11.8–11.9。
- 特徵聚合方式（top-5 平均 vs 其他）：已讀內容沒有消融。

---

## 附：各篇 (b) 合成方式一覽（只列事實）

| 方法 | 合成單位 | 跨視角運算 | 視角權重 | 可見性判斷 | 沒被看到的點 |
|---|---|---|---|---|---|
| OpenScene | 每個 3D 點 | 平均池化（Sec. 3.1） | 等權（程式碼 sum/count） | 深度比對，容許 25% 相對誤差；邊緣 10 px 捨棄 | 特徵為零；不進蒸餾 loss；3D 網路仍對其輸出特徵 |
| ConceptFusion | 每個 surfel 地圖點 | 信心加權移動平均（式 1–2） | α = exp(−γ²/2σ²)，γ 為徑向距離，σ = 0.6 | PointFusion 投影關聯（5 cm／20°），需深度 | 新像素新增地圖點；未觀測點保留舊值 |
| OpenMask3D | 每個 3D 實例遮罩 | top-5 視角 × 3 層裁切的 CLIP 平均 | 等權（所選裁切） | 深度比對，門檻 0.2 | 假設至少一視角可見；程式碼裡為零向量 |
| UnScene3D | 每個 voxel → 每個 segment | 程式碼：逐視角 `mean(舊, 新)`；原文未提 | 由程式碼推導：越晚處理的視角權重越大（2^−k） | 程式碼：像素射線在 occupancy 格的第一個命中 voxel | 零特徵 voxel 不計；空 segment 用鄰居平均或全場景平均補 |
| Segment3D | 單視角部分點雲（不合成） | 無（Stage 2 由網路在完整點雲上預測） | — | 點都來自該視角深度 | — |
| SAI3D | superpoint 對 superpoint 的親和度 | 加權平均（式 3） | 兩者可見比例的乘積（式 4） | 深度 `isclose(rtol=0.15)`；遮罩背景視為不可見 | 可見比例為 0 的視角權重為 0 |
| MaskClustering | 遮罩對遮罩（view consensus） | 支持幀數 / 共同觀測幀數（式 1） | — | 點屬於該幀遮罩點雲聯集（3 cm ball query） | 原文未提 |
