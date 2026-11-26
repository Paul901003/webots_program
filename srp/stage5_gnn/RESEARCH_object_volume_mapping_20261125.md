# 物體層級體積地圖文獻筆記（Fusion++／Voxblox++／Panoptic Multi-TSDFs／POCD／DovSG）

- **日期**：2026-11-25
- **問題摘要**：查一手來源，整理「物體層級體積地圖」與「可移除／移動物體的 3D 場景表示」的作法，逐篇回答：
  (a) 輸入（是否依賴深度）；(b) 每物體體積怎麼表示，內部／未觀測部分怎麼處理；(c) 實例怎麼分配到 voxel（有無訓練、網路、loss）；
  (d) 物體被移走／移動時地圖怎麼更新；(e) 有無處理過估、遮擋、多物體互相遮擋造成的錯誤體積；(f) 原文／程式碼寫明的前提條件。
  背景（只用來判斷能否套用，本筆記不下結論）：我們是免深度、12 視角 RGB＋位姿、SAM 前景遮罩雕出的 5 mm 過估 occupancy。
- **撰寫規則**：每一項事實附出處（論文章節／公式／圖表，或程式碼永久連結＋行號）。原文沒寫的寫「原文未提」。不排名、不推薦、不替我們下結論。

## 來源清單

| # | 來源 | URL | 讀到的程度 |
|---|------|-----|-----------|
| 1 | McCormac et al., *Fusion++: Volumetric Object-Level SLAM*, 3DV 2018（arXiv v2） | https://arxiv.org/abs/1808.08378 | **全文**（正文＋表格；無官方程式碼可讀） |
| 2 | Grinvald et al., *Volumetric Instance-Aware Semantic Mapping and 3D Object Discovery*（Voxblox++）, RA-L 2019（arXiv v2） | https://arxiv.org/abs/1903.00268 | **全文** |
| 2c | Voxblox++ 官方程式碼 `ethz-asl/voxblox-plusplus` @ `e6e259b` | https://github.com/ethz-asl/voxblox-plusplus/tree/e6e259b3474bd34258b3e43337f3754e7c624f46 | **程式碼**（`global_segment_map`、`global_segment_map_node` 的相關檔案；未讀 depth_segmentation、mask_rcnn_ros 子套件） |
| 2v | Voxblox 子模組 `ethz-asl/voxblox` @ `0ceaf9f`（Voxblox++ 釘選的版本） | https://github.com/ethz-asl/voxblox/tree/0ceaf9f8889754cc6edecf3ee67f942a3dbcce8e | **程式碼**（只讀 `integrator_utils.cc` 的 RayCaster） |
| 3 | Schmid et al., *Panoptic Multi-TSDFs*, ICRA 2022（arXiv v2） | https://arxiv.org/abs/2109.10165 | **全文** |
| 3c | 官方程式碼 `ethz-asl/panoptic_mapping` @ `3926396` | https://github.com/ethz-asl/panoptic_mapping/tree/3926396d92f6e3255748ced61f5519c9b102570f | **程式碼**（integration、map_management、planning_interface、submap 相關檔案） |
| 4 | Qian et al., *POCD: Probabilistic Object-Level Change Detection and Volumetric Mapping in Semi-Static Scenes*, RSS 2022（arXiv v2） | https://arxiv.org/abs/2205.01202 | **全文**（正文；**未讀**補充資料 Supplementary Material；未讀程式碼） |
| 5 | Yan et al., *Dynamic Open-Vocabulary 3D Scene Graphs for Long-term Language-Guided Mobile Manipulation*（DovSG）, RA-L 2025（arXiv v6） | https://arxiv.org/abs/2410.11989 | **全文** |
| 5c | DovSG 官方程式碼 `BJHYZJ/DovSG` @ `b355987`（連結取自專案頁 https://bjhyzj.github.io/dovsg-web） | https://github.com/BJHYZJ/DovSG/tree/b355987a1ca586f7756f025820fddc24166d75af | **程式碼**（只讀 `dovsg/controller.py` 的場景更新與夾取相關函式） |

追加理由：POCD 是物體層級 TSDF 地圖＋物體增刪/平面移動的變化偵測，並以 Panoptic Multi-TSDFs 為比較基準；DovSG 是有機械手臂夾取/放置、並在動作後局部更新物體地圖與 scene graph 的系統，且有「物體被移動」的分級評估（Sec. IV）。

## 沒查到的項目

- **Fusion++ 官方程式碼**：論文未給程式碼連結；做了一次網路搜尋，只找到專案頁與第三方摘要，未找到官方 repo。因此 Fusion++ 只有論文層級的事實。
- **Fusion++ 的 Mask R-CNN loss**：原文只寫微調設定（Sec. 4），未寫 loss。
- **POCD 補充資料**（含 Bayesian 後驗完整推導與參數表）未讀；POCD 官方程式碼未查（原文只給資料集 repo `Viky397/TorWICDataset`）。
- **Voxblox++ 的 `depth_segmentation` 與 Mask R-CNN ROS 子套件**程式碼未讀；幾何分割細節只引論文 Sec. III-A。
- 其他候選（Khronos、RoboEXP、TSDF++、MID-Fusion、EM-Fusion、Fehr et al. ICRA 2017）**未讀**，本筆記不描述其方法。RoboEXP 僅在 DovSG 原文 Sec. II-2 被提到。

---

## 1. Fusion++（McCormac et al., 3DV 2018）— 讀到程度：全文（無程式碼）

### (a) 輸入
- RGB-D 影片；Mask R-CNN 在 RGB 上出 2D 實例遮罩（Sec. 1、Sec. 3 開頭）。輸入為 640×480 RGB-D（Sec. 4）。
- **依賴深度**：新物體的 TSDF 位置與大小由遮罩像素以深度圖 D_k 反投影成點雲決定（Sec. 3.1 Eq. 1）；表面以深度圖做 TSDF 融合（Sec. 3.1 *Integration*）；相機追蹤用深度 ICP（Sec. 3.3 Eq. 7–9）。

### (b) 每物體體積表示、內部／未觀測部分
- **每個物體一個獨立 TSDF 體積 V^o**，有自己的 SE(3) 位姿 T_WO（Sec. 3.1）。初始解析度每軸 r_o=64 voxel，體積邊長 s_o = 1.5·‖p90−p10‖∞（以遮罩點雲第 10／90 百分位決定），voxel 大小 v_o = s_o/r_o；解析度上限 128、物體上限 3 m（Sec. 3.1 *Initialisation and resizing*）。
- 地圖**只持久保存物體**；另有一個「用完即丟」的粗背景 TSDF（256³、2 cm voxel）只用於追蹤與遮擋處理（Sec. 1、Sec. 3.3）。
- **表面融合在整個物體體積內進行，不管是否落在遮罩內**；另外用每 voxel 的「前景」Beta 分布（前景/非前景計數 F、N，初始 (1,1)）記錄哪些 voxel 屬於這個物體，E[p] > 0.5 才視為前景（Sec. 3.1 Eq. 2–4、Fig. 3）。只有當深度量測在截斷距離 μ=4v_o 以內才更新計數（Sec. 3.1）。
- **內部填滿／完整形狀估計：原文未提**（方法內沒有）。Sec. 5 把「學習式的過濾與重建（引 ScanComplete [7]）」及「結合 ShapeNet 之類物件資料庫」列為未來可能方向，未實作。
- **「未知」狀態**：原文未提物體體積內的未知/自由區分機制。
- 實驗觀察：YCB-Video 序列中 cracker box 缺一塊，原文歸因於「被另一物體遮擋，加上少數未遮擋幀中前景漏檢」（Sec. 4.2、Fig. 6）。

### (c) 實例怎麼分配到 voxel
- 實例來源是 2D 偵測：Mask R-CNN（ResNet-101 至 conv4_x，tensorpack 實作與權重，**在 NYUv2 上微調**：凍結 COCO 預訓練的 ResNet-101，重設類別相關層，SGD momentum 0.9、30 epoch、lr 0.001）（Sec. 4）。**loss：原文未提**。
- 2D→物體的資料關聯為規則：以目前位姿 raycast 出每物體二值遮罩 M^o，算 a_detect(i,o)=|M^o∩M^i|/|M^i|，取最大且 >0.2 者，否則未分配；同一物體多個偵測取聯集（Sec. 3.2）。偵測前過濾：top-100、離邊界 20 px 外、最大類別機率 >0.5、面積 >50²（Sec. 3.2）。
- voxel 層級的歸屬沒有額外網路，就是上述前景 Beta 計數（Sec. 3.1 Eq. 2–4）。
- 類別機率以多次偵測**平均**融合，不用連乘貝氏（Sec. 3.1 Eq. 5–6）。

### (d) 物體被移走／移動時
- **系統假設靜態環境**，不追蹤移動物體（Sec. 1 第 4 段：「our system currently assumes a static environment」；Sec. 2 與 Rünz & Agapito 的比較段落）。
- 唯一的「移除」機制是**存在機率**：物體應清楚可見（raycast 超過 50² 像素）時，有關聯到偵測就加存在計數，否則加不存在計數；E[p(o)] < 0.1 就刪除該物體，連同 pose graph 中的節點與所有邊（Sec. 3.1 *Existence Probability*）。
- loop closure 只調整物體間的相對位姿，不做物體內部變形（Abstract、Sec. 1）。
- 物體移動被列為未來工作（Sec. 5 最後一段）。空出來的地方怎麼處理：原文未提。

### (e) 過估、遮擋、多物體互遮擋
- 用 10/90 百分位決定物體框，原文目的是對付「遮罩偶爾含遠處背景表面」（Sec. 3.1）。
- raycast 時只看前景 voxel 的零交越，原文指出這會讓「不是前景的遮擋表面擋不住光線」，因此有背景 TSDF 時，若物體交點比背景交點遠 5 cm 以上就改用背景交點（Sec. 3.1 *Raycasting*）。
- 存在機率是為了避免假實例累積（Sec. 3.1）；但原文承認仍會累積「雜訊、只重建一部分的子物體」（Sec. 4.1 末、Sec. 5 第 2 段）。
- 落在真實物體外的錯誤體積（類似鬼影）的專門處理：原文未提。

### (f) 原文寫明的前提
- RGB-D 輸入、靜態場景（Sec. 1）；深度用於物體初始化、TSDF 融合、ICP 追蹤（Sec. 3.1、3.3）。
- 物體融合只在追蹤品質足夠時做：≥50% 像素有效追蹤且 ICP RMSE < 0.03（Sec. 3.1 *Integration*）。
- 新物體初始化要求體積中心距相機 5 m 內，且與既有體積的 3D AABB IoU < 0.5（Sec. 3.1）。

---

## 2. Voxblox++（Grinvald et al., RA-L 2019）— 讀到程度：全文＋程式碼

### (a) 輸入
- RGB-D 串流＋**已知相機位姿**（Sec. I 第 4 段與註腳 1：「localization of the camera is assumed to be given」）。
- **依賴深度**：每幀先對深度圖做幾何分割（法向量凹凸＋深度不連續，得到凸 3D segment）（Sec. III-A），Mask R-CNN 遮罩再用來標類別與合併過度分割的 segment（Sec. III-B）。

### (b) 每物體體積表示、內部／未觀測部分
- **不是每物體一份 TSDF**：整個場景是一個全域 TSDF（Voxblox），額外每 voxel 存 segment label；一個 segment = 被指派該 label 的 voxel 集合，再由 segment–instance 計數 Φ 決定實例（Sec. III-D Eq. 6–7）。
- 程式碼中 label voxel 結構：`label`、`label_confidence`、以及長度 3 的 `label_count` 陣列（[label_voxel.h L13–L17](https://github.com/ethz-asl/voxblox-plusplus/blob/e6e259b3474bd34258b3e43337f3754e7c624f46/global_segment_map/include/global_segment_map/label_voxel.h#L13-L17)）。voxel 的 label 取累計 confidence 最大者（[label_tsdf_integrator.cc L126–L141](https://github.com/ethz-asl/voxblox-plusplus/blob/e6e259b3474bd34258b3e43337f3754e7c624f46/global_segment_map/src/label_tsdf_integrator.cc#L126-L141)）。
- **label 只寫到光線經過且分配了的 voxel**：`integrateVoxel` 沿 RayCaster 走訪的 voxel 更新 TSDF 與 label；若開啟 voxel carving，label voxel 只在 |TSDF| < 3×截斷距離內分配（[label_tsdf_integrator.cc L581–L617](https://github.com/ethz-asl/voxblox-plusplus/blob/e6e259b3474bd34258b3e43337f3754e7c624f46/global_segment_map/src/label_tsdf_integrator.cc#L581-L617)）。官方各設定檔皆 `voxel_carving_enabled: false`（例：[cfg/default.yaml L5–L11](https://github.com/ethz-asl/voxblox-plusplus/blob/e6e259b3474bd34258b3e43337f3754e7c624f46/global_segment_map_node/cfg/default.yaml#L5-L11)，voxel 2 cm、截斷係數 3）。Voxblox 的 RayCaster 在 carving 關閉時，非清除光線只走「量測點 ± 截斷距離」這一段（[voxblox integrator_utils.cc L72–L104](https://github.com/ethz-asl/voxblox/blob/0ceaf9f8889754cc6edecf3ee67f942a3dbcce8e/voxblox/src/integrator/integrator_utils.cc#L72-L104)）。也就是程式碼層級上，label 只存在於觀測表面附近的截斷帶。
- **內部填滿／完整形狀估計：原文未提**。
- **未知 vs 自由**：原文強調體積表示「explicitly distinguishes observed empty space from unknown space」（Sec. I 倒數第 3 段、Sec. II-B 末段；Fig. 4e 顯示 1 m 高切片的已觀測自由空間）。
- 單一實例的輸出：服務 `extract_instances` 把每個實例的 TSDF 與 label voxel 複製到獨立 layer 並存成 PLY 等值面（[controller.cpp L846–L902](https://github.com/ethz-asl/voxblox-plusplus/blob/e6e259b3474bd34258b3e43337f3754e7c624f46/global_segment_map_node/src/controller.cpp#L846-L902)、[label_tsdf_map.cc L138–L203](https://github.com/ethz-asl/voxblox-plusplus/blob/e6e259b3474bd34258b3e43337f3754e7c624f46/global_segment_map/src/label_tsdf_map.cc#L138-L203)）。

### (c) 實例怎麼分配到 voxel
- **系統本身沒有訓練**：Mask R-CNN 用 Matterport 實作與 COCO 預訓練權重（Sec. IV 開頭）；原文未提微調；loss：系統內無（未訓練）。
- 全部是規則式：
  - 2D 區域 r_i 與遮罩 M_k 的重疊 p_{i,k}=|r_i∩M_k|/|r_i|，取最大且 > τ_p 者指派實例與類別（Sec. III-B Eq. 1–3）。
  - 每幀 segment 與地圖 segment 以 3D 重疊點數 Π_{i,j} 關聯，τ_π=20；一個地圖 segment 不能被多個當幀 segment 共用（目的是保留修正欠分割的機會）（Sec. III-C Eq. 4–5）。
  - segment–instance、segment–class 以計數 Φ、Ψ 累加，取 argmax（Sec. III-D Eq. 6–7）。

### (d) 物體被移走／移動時
- **原文未提**物體移除或移動的地圖更新機制。程式碼中找到的物體相關服務是「抽取實例」（上列 controller.cpp L846–L902），未找到移除或移動實例的程式碼（以 `remov|delete|clear|extract` grep `global_segment_map*` 兩個套件）。

### (e) 過估、遮擋、多物體互遮擋
- 原文處理的是**分割層級**錯誤：純幾何分割會把非凸物體過度分割，靠 Mask R-CNN 合併（Sec. I、III-B、Fig. 1 藍圈）；欠分割靠 Sec. III-C 的一對一關聯限制保留修正機會。
- 原文指出定位誤差（累積至 0.5 m）影響重建品質，留待未來量化（Sec. IV-B 末段）。
- 體積過估／鬼影：原文未提。

### (f) 原文寫明的前提
- RGB-D＋已知位姿（Sec. I 註腳 1）；「real-world objects exhibit overall convex surface geometries」是幾何分割的假設（Sec. III-A 第 1 句）。

---

## 3. Panoptic Multi-TSDFs（Schmid et al., ICRA 2022）— 讀到程度：全文＋程式碼

### (a) 輸入
- 深度與彩色影像（例如 RGB-D 感測器）、外部估計的機器人位姿、panoptic 分割（實驗直接用 Detectron2 輸出）（Sec. III 開頭段）。
- **依賴深度**：程式碼的投影式 TSDF integrator 宣告的必要輸入含 `kColorImage`、`kDepthImage`（[projective_tsdf_integrator.cpp L51](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/integration/projective_tsdf_integrator.cpp#L51)）；追蹤時以渲染深度與量測深度誤差 ξ_d=ν 判斷有效（Sec. III-B）。

### (b) 每物體體積表示、內部／未觀測部分
- 世界 = submap 集合；每個 submap 是一個 panoptic 實體（物體實例、背景類別、或自由空間），各自一份 TSDF（Sec. III-A、Fig. 3）。物體是「最小變化單位」（Sec. I、III-A）。
- **只分配含表面資訊的 block（自由空間 submap 除外）**（Sec. III-A 第 3 段）；voxel 大小依類別選，例如小物 2–4 cm、大物 5–10 cm，自由空間固定 30 cm（Sec. III-B）。
- 每 voxel 有**歸屬機率 P_b(v)**（被追蹤的幀中，投影到的像素 label 等於本 submap 的比例，加上 16-bit 近似權重），用來決定哪些表面屬於本 submap（Sec. III-C Eq. 2–4）；不含 |sdf|<δ 且 P_b>0.5 voxel 的 block 會被刪除（Sec. III-C 末；程式碼 [map_manager.cpp L263–L320](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/map_management/map_manager.cpp#L263-L320)）。
- 程式碼中 sdf < −截斷距離的 voxel 不更新（[projective_tsdf_integrator.cpp L174–L176](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/integration/projective_tsdf_integrator.cpp#L174-L176)），截斷距離 δ=2ν（Sec. III-C）。
- **內部填滿／完整形狀估計：原文未提**。
- **未知狀態有保留**：規劃查詢介面的 voxel 狀態列舉為 `kUnknown, kKnownFree, kKnownOccupied, kPersistentOccupied, kExpectedFree, kExpectedOccupied`（[planning_interface.h L19–L26](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/include/panoptic_mapping/tools/planning_interface.h#L19-L26)）。查詢時略過 absent submap；權重 ≤1e-6 視為未觀測；物體 submap 中 distance ≤ voxel_size 判為佔據（[planning_interface.cpp L39–L117](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/tools/planning_interface.cpp#L39-L117)）。原文 Sec. III-E 與 Fig. 7 描述同一套查詢次序（active 最高解析度 → persistent 的最小距離 → 自由空間 → 尚未觀測的 submap 作為預期）。

### (c) 實例怎麼分配到 voxel
- **系統本身沒有訓練**；實驗直接用 Detectron2 的輸出（Sec. III 開頭），原文稱為「non-optimized panoptic segmentation」（Abstract）。loss：系統內無。
- 規則式關聯：把 active submap 的等值面點投影到影像形成渲染遮罩，每個輸入 segment 指派給「同類別且 IoU 最高」的 submap，最低 IoU ξ_IoU=0.1；未關聯者新開 submap；連續 τ_new=3 幀被追蹤才保留，τ_active=5 幀沒偵測到就停用（Sec. III-B）。
- 每次量測整合進所有 active submap；屬於該 submap 的像素正常更新，不屬於的像素只在 sdf>0（表面前方）時當「清除」更新（Sec. III-C；程式碼 [projective_tsdf_integrator.cpp L178–L210](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/integration/projective_tsdf_integrator.cpp#L178-L210)）。

### (d) 物體被移走／移動時
- Inactive submap 凍結，只更新變化狀態 C(S) ∈ {persistent, unobserved, absent}（Sec. III-D）。程式碼列舉另含 `kNew`、`kMatched`（[common.h L70–L76](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/include/panoptic_mapping/common/common.h#L70-L76)）。
- 變化偵測：把 inactive submap 的等值面點內插到與其重疊的 active submap；|sdf|<ξ_sdf=ν 為吻合，sdf<−ξ_sdf 表示與物體相交、sdf>ξ_sdf 表示與自由空間衝突；點以 TSDF 權重加權（Eq. 5，ξ_w=100），超過 τ_abs=20 或 τ_rel=2% 即算衝突/吻合。衝突 → absent；吻合 → persistent（Sec. III-D；程式碼 [tsdf_registrator.cpp L95–L127](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/map_management/tsdf_registrator.cpp#L95-L127)）。
- 停用時若與同類 inactive submap 吻合就合併（Sec. III-D 末；[map_manager.cpp L212–L258](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/map_management/map_manager.cpp#L212-L258)）。
- 「移動」的表示：Fig. 1 說明「capturing new objects … and removing absent objects as a whole」。在讀過的程式碼中，submap 位姿 `setT_M_S` 只在從檔案載入時被呼叫（[submap.cpp L245–L256](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping/src/map/submap.cpp#L245-L256)；repo 內 grep `setT_M_S` 無其他呼叫處），未見把既有 submap 移到新位姿的流程。原文 Sec. III-A 把短期動態的物體追蹤列為未來工作。
- 第三方描述（**出自 POCD 原文 Sec. V-D，不是 Panoptic Multi-TSDFs 原文**）：「Panoptic Multi-TSDFs assumes all objects are static and does not perform explicit object-level association」，玩具車移出原 submap 範圍後重建被侵蝕（POCD Fig. 9）。
- 空出來的地方：查詢時 absent submap 被略過，改由自由空間或其他 submap 決定狀態（planning_interface.cpp L47–L50 與上列 L39–L117）；載入舊地圖時可選擇全部設為 unobserved（`load_submaps_conservative`）或 persistent（[panoptic_mapper.cpp L346–L353](https://github.com/ethz-asl/panoptic_mapping/blob/3926396d92f6e3255748ced61f5519c9b102570f/panoptic_mapping_ros/src/panoptic_mapper.cpp#L346-L353)）。

### (e) 過估、遮擋、多物體互遮擋
- 遮擋或漏檢造成同一物體分成多個 submap：原文說會產生「multiple submaps … describing the same object」，之後在 map management 中過濾/合併（Sec. III-B 末、III-D 末：「connections of components separated by e.g. occlusions or missed detections」）。
- 與其他量測衝突的高誤差觀測可被排除（RIO 實驗，Sec. IV-E：「eliminating high error observations that disagree with other measurements」）。
- 單一大 TSDF（monolithic）的對照：多次觀測被融成一團、移動的桌子只剩一半（Fig. 8 說明）。
- 來自剪影雕刻的體積過估／鬼影：原文未提。

### (f) 原文寫明的前提
- 深度＋彩色、外部位姿、panoptic 分割（Sec. III 開頭）。
- 方法「only assumes semantic consistency of each submap and does not require completeness or accuracy」（Sec. IV-B 末，指分割輸入）。
- 核心假設：「the world typically does not change at random but in a semantically consistent way」（Sec. I、III-A）。
- 時間一致性評估需要完整 GT，因此用模擬 flat dataset（8 個物體移動、5 個新增、4 個移除）（Sec. IV、Fig. 4）。

---

## 4. POCD（Qian et al., RSS 2022）— 讀到程度：全文（正文；補充資料未讀；程式碼未查）

### (a) 輸入
- 彩色＋深度影像序列與外部定位系統提供的 6-DoF 位姿（Sec. III-B）。語意分割用 DeepLabV3，16 類，在 Clearpath 的專有倉庫資料集上訓練（Sec. III-C、Fig. 3）。
- **依賴深度**：每幀轉成語意點雲、去地面、平面投票、歐式分群成觀測（Sec. III-D）；變化量以兩份由點雲建的 TSDF 比較（Sec. IV-A Eq. 2）。

### (b) 每物體體積表示、內部／未觀測部分
- 物體庫中每個物體含：4-DoF 全域位姿、累積點雲 P_i 與其 TSDF 重建 M_i、主軸對齊的 bounding box、語意類別、狀態分布 p(l_i, v_i)（幾何變化 l、靜止分數 v）（Sec. III-B）。輸出為 dense 語意 TSDF 地圖（Sec. III-B）。
- **內部填滿／完整形狀估計、未知狀態：原文未提**。

### (c) 實例怎麼分配
- 語意分割網路有訓練（DeepLabV3），**loss：原文未提**（正文）。原文選語意分割而非實例分割，理由是倉庫中相同外觀且相連的箱子難以做實例分割（Sec. III-C）。
- 實例由歐式分群產生；與物體庫關聯：每對（物體, 觀測）跑 point-to-plane ICP 得相對位姿與 ICP 後離群比例，代價 C(i,j)=λ1‖p_ij‖+λ2|φ_ij|+λ3(1−I[c_i=c_j])，超門檻設無限大，再用 greedy Hungarian（Sec. III-E Eq. 1）。

### (d) 物體被移走／移動時
- 前提：場景變化是物體的新增、移除或**平面運動**（只繞 z 軸）（Sec. III-A 假設 4、Sec. III-B）。
- 變化量 Δ：在兩份 TSDF 非零 voxel 的交集 Ω 上取 TSDF 差絕對值平均，乘 λ_diff，符號取 ICP 平移的相機 z 分量（Sec. IV-A Eq. 2）。應可見卻無對應觀測的物體給偽變化 Δ_max（Sec. III-E、IV-A）。
- 狀態更新：Gaussian(l)×Beta(v) 參數化，Gaussian-Uniform 混合似然＋Bernoulli 靜止類別似然，以動差匹配近似後驗（Sec. IV-B–D Eq. 3–12）。Δ 在 σ/2 以內才把觀測融入物體 TSDF，否則丟棄觀測（Sec. III-F）。
- **移除時哪些 voxel 跟著走**：E[v] 低於 θ_stat 時，「all voxels in map that are associated with the object's TSDF, M_i, are reinitialized」，物體從庫中刪除；新物體再整合進庫與地圖（Sec. III-G）。即移動後的物體以「舊的刪除、新的重建」處理；原文 Sec. V-D 說明 POCD 不做動態物體的增量位姿追蹤，只有足夠信心認定物體已移動才更新。
- 空出來的地方：只寫「reinitialized」，重新初始化後如何填自由空間：原文未提。

### (e) 過估、遮擋、多物體互遮擋
- 原文稱 Δ 的設計「takes camera view angle, potential occlusions, and effects of partial observations into account」（Sec. IV-A 末）。
- 對照：Fehr et al. 的 voxel 層級更新在遮擋下會留下拖影（Sec. V-D、Fig. 9）。
- 已知錯誤：部分箱牆因視野有限被建成多個物體（Sec. V-E）。
- 體積過估／鬼影：原文未提。

### (f) 原文寫明的前提（Sec. III-A 列點）
1. 有界室內環境（倉庫、賣場），物體為剛體；2. 有高階先驗（物體類型、尺寸範圍）；3. 位姿由既有定位系統提供；4. 變化僅為新增、移除、平面運動。另：實作建在 Kimera 上（Sec. V-A）。

---

## 5. DovSG（Yan et al., RA-L 2025）— 讀到程度：全文＋程式碼（controller.py 相關函式）

### (a) 輸入
- RealSense D455 錄的 RGB-D 序列；位姿以 DROID-SLAM 估計，但把其深度預測換成感測器真實深度（Sec. III-A）。
- 每幀 RAM 標籤 → Grounding DINO 框 → SAM-2 遮罩 → CLIP 影像/文字特徵（Sec. III-B1）。
- **依賴深度**：遮罩區域投影成 3D 點雲（Sec. III-B1）；場景變化偵測直接比較量測深度與記憶點的深度（Sec. III-D2 Eq. 10–12）。

### (b) 每物體體積表示、內部／未觀測部分
- 每物體 = 3D 點雲＋視覺特徵＋文字特徵（Sec. III-B），點雲以聯集後降採樣融合（Sec. III-B3 Eq. 7）；建 scene graph 前把每物體點雲 voxel 化（Sec. III-C）。程式碼中每個實例存 voxel index 清單 `ins_obj["indexes"]`（[controller.py L1302–L1320](https://github.com/BJHYZJ/DovSG/blob/b355987a1ca586f7756f025820fddc24166d75af/dovsg/controller.py#L1302-L1320)）。
- **內部填滿／完整形狀估計、未知狀態：原文未提**。

### (c) 實例怎麼分配
- 分割/偵測模型皆現成，**原文未提微調**；關聯為規則：幾何相似度（最近鄰比例，Eq. 3）、CLIP 影像與文字餘弦（Eq. 4–5）加權和（Eq. 6），greedy 指派，低於 δ_sim 新建物體（Sec. III-B2）。
- 有訓練的部分是重定位：ACE 的場景專屬 regression MLP（Sec. III-D1）。loss：原文未提。

### (d) 物體被移走／移動時
- 程式流程：每次 `Pick up` 或 `Place` 動作後，用手腕相機重新拍攝並重定位，再呼叫 `update_scene`（[controller.py L1147–L1163](https://github.com/BJHYZJ/DovSG/blob/b355987a1ca586f7756f025820fddc24166d75af/dovsg/controller.py#L1147-L1163)）。`pick_up()` 本身只送出夾取位姿給手臂，沒有修改記憶（[controller.py L1019–L1049](https://github.com/BJHYZJ/DovSG/blob/b355987a1ca586f7756f025820fddc24166d75af/dovsg/controller.py#L1019-L1049)）。也就是說，地圖不是隨夾爪動作把物體 voxel 搬走，而是靠動作後重新觀測來刪除與新增。
- 刪除規則（原文 Sec. III-D2 Eq. 8–12；程式碼 [controller.py L1203–L1260](https://github.com/BJHYZJ/DovSG/blob/b355987a1ca586f7756f025820fddc24166d75af/dovsg/controller.py#L1203-L1260)）：把所有記憶 voxel 投影到新影像（只留相機前方、影像內），以每像素最小投影深度比較量測深度；量測深度比記憶深 > δ_z，或深 > δ_z′ 且顏色差 > δ_c，就標記刪除。程式碼值：δ_z = 2×resolution、δ_z′ = resolution、δ_c = 0.1；遮罩外（無效深度）的像素不給判斷（L1204–L1206、L1244–L1256）。
- 物體層級：若某物體被標刪除的 voxel 比例 > `delete_rate`（預設 0.5）就整個刪除，否則只移除那些 voxel（[controller.py L58](https://github.com/BJHYZJ/DovSG/blob/b355987a1ca586f7756f025820fddc24166d75af/dovsg/controller.py#L58)、L1315–L1320）。之後以新觀測照 Sec. III-B 流程融合（Sec. III-D3）。
- scene graph 局部更新：找出被刪或點有變動的物體、其父節點與父節點的子節點，刪除相關邊後重算這些物體及新物體的關係（Sec. III-D4）。
- 評估有物體移動：三級修改（Minor Adjustment、Appearance、Positional Shift），每級 4 房間 × 20 個長任務 = 80 次（Sec. IV、Fig. 5、Table I–II）。

### (e) 過估、遮擋、多物體互遮擋
- 原文指出 scene graph 錯誤的主要來源是「同一物體被拆成多個節點」（Sec. IV-5 SGA 討論）；Positional Shift 下殘留的 CLIP 特徵會把機器人導向舊位置（Sec. IV-5 Table II 討論）。
- 體積過估／鬼影、互遮擋的錯誤體積：原文未提。

### (f) 原文寫明的前提／限制
- RGB-D＋重定位；限制寫明：視覺重定位依賴有特徵的紋理/邊緣，特徵稀少或重複時定位會受影響（Sec. V Limitation）。
- 刪除判斷需要量測深度（Eq. 10）。

---

## 跨篇事實對照（只列原文/程式碼寫到的，不做比較評論）

| 項目 | Fusion++ | Voxblox++ | Panoptic Multi-TSDFs | POCD | DovSG |
|------|----------|-----------|----------------------|------|-------|
| 深度 | 需要（Eq. 1、TSDF、ICP） | 需要（幾何分割、TSDF） | 需要（`kDepthImage`） | 需要（點雲、TSDF） | 需要（點雲、Eq. 10） |
| 每物體體積 | 每物體一份 TSDF＋前景 Beta | 全域 TSDF＋每 voxel label | 每實體一份 submap TSDF＋P_b | 每物體點雲＋TSDF | 每物體點雲／voxel index |
| 內部填滿／補全 | 原文未提（列為未來） | 原文未提；label 只在截斷帶（程式碼） | 原文未提；sdf<−δ 不更新（程式碼） | 原文未提 | 原文未提 |
| 未知狀態 | 原文未提 | 有（未知 vs 已觀測自由） | 有（`kUnknown` 等 6 態） | 原文未提 | 原文未提 |
| 實例網路訓練 | Mask R-CNN 在 NYUv2 微調（loss 未提） | COCO 預訓練，未提微調 | Detectron2 直接用 | DeepLabV3 專有資料訓練（loss 未提） | 現成模型，未提微調 |
| 物體移除 | 存在機率 < 0.1 刪除 | 原文未提 | 衝突 → absent | E[v] < θ_stat，相關 voxel 重新初始化 | 動作後重觀測，深度差刪 voxel，>50% 刪物體 |
| 物體移動 | 不支援（靜態假設） | 原文未提 | 未見移動 submap 的流程（程式碼） | 舊的刪除＋新的重建，平面運動假設 | 重觀測後刪除＋重新融合 |
| 過估/鬼影專門處理 | 原文未提 | 原文未提 | 原文未提 | 原文未提 | 原文未提 |
