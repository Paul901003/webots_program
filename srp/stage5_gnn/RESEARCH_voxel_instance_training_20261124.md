# 逐 voxel 實例分割訓練：文獻與程式碼查證筆記

- **日期**：2026-11-24
- **問題摘要**：
  1. PointGroup、SoftGroup、Mask3D、Hui et al. 2022（只看骨幹、逐點輸出、超點特徵）各自的 (a) 輸入、(b) 逐點／逐 voxel 輸出、(c) loss 與權重、(d) 骨幹、(e) 推論時如何從逐點輸出得到實例、(f) 骨幹能否換成 dense `torch.nn.Conv3d` 或 PointNet 系（有無官方消融或文字）。
  2. 有沒有在 visual hull／space carving／silhouette-based reconstruction／過估 occupancy 網格，或多視角無深度條件下，做 3D 實例分割或用學習方法分離物體的研究。
  3. 套用到本專案資料需要滿足的條件（每條附出處）。
- **寫作原則**：只列原文或官方程式碼寫了什麼。原文沒寫的一律標「原文未提」。不排名、不比較優劣、不推薦方案。「套用條件」只列原文或程式碼中寫明的需求，**不推論**在本專案資料上會有什麼結果。

## 讀過的來源與程度

| 來源 | URL | 讀到的程度 |
|---|---|---|
| PointGroup 論文（arXiv 2004.01658v1） | https://arxiv.org/pdf/2004.01658 | **全文**（§1–§4.3、Alg. 1、式 1–8、Table 2–4；S3DIS 逐類別表只掃過） |
| PointGroup 官方程式碼（repo 已更名為 JIA-Lab-research/PointGroup，commit `a41c2cd`） | https://github.com/JIA-Lab-research/PointGroup/tree/a41c2cd22808861f0d4986b2825875c10bb661e5 | **程式碼**：`config/pointgroup_run1_scannet.yaml` 全檔、`model/pointgroup/pointgroup.py` 的網路定義、forward 與 loss 段 |
| SoftGroup 論文（arXiv 2203.01509v1） | https://arxiv.org/pdf/2203.01509 | **全文**（§1–§5、式 1–7、Table 5–8） |
| SoftGroup 官方程式碼（commit `a0b5f99`） | https://github.com/thangvubk/SoftGroup/tree/a0b5f99216440d12e26835ce06809b967b7cef19 | **程式碼**：`configs/softgroup/softgroup_scannet.yaml`、`softgroup/model/softgroup.py` 的 loss／grouping 段、`README.md` 訓練段、`docs/custom_dataset.md` |
| Mask3D 論文（arXiv 2210.03105v2） | https://arxiv.org/pdf/2210.03105 | **全文**（§I–§V、式 1–7、Table IV） |
| Mask3D 官方程式碼（commit `11bd5ff`） | https://github.com/JonasSchult/Mask3D/tree/11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5 | **程式碼**：`conf/` 下 model／matcher／loss／base／indoor 設定、`trainer/trainer.py` 的 loss 權重與 DBSCAN 段、`models/criterion.py` 部分、`scripts/scannet/scannet_val.sh` |
| Hui et al. 2022 主文 | https://proceedings.neurips.cc/paper_files/paper/2022/file/ef0af61ccfba2bf9fad4f4df6dfcb7c3-Paper-Conference.pdf | **全文**（本次重讀 §3、§4.1 實作細節、§4.3 消融） |
| Hui et al. 2022 補充材料 | https://proceedings.neurips.cc/paper_files/paper/2022/file/ef0af61ccfba2bf9fad4f4df6dfcb7c3-Supplemental-Conference.pdf | §B 架構、§D 限制（全讀）；其餘未重讀 |
| Hui et al. 2022 官方程式碼 fpthink/GraphCut（commit `4b06a5e`） | https://github.com/fpthink/GraphCut/tree/4b06a5e9c74567cc8a5a0dc095d6e217d410fe32 | **已下載整個 repo**：只有 `README.md`（一行標題）與 `LICENSE`，**沒有任何程式碼** |
| 第 2 題的候選文獻 | 見第 2 節 | 全部**僅摘要**或只有搜尋結果標題 |

---

## 1. 四篇方法整理

### 1.1 PointGroup（Jiang et al., CVPR 2020）〔全文＋程式碼〕

**(a) 輸入**
- 點集 P，共 N 點；每點有顏色 f_i=(r,g,b) 與座標 p_i=(x,y,z)。（§3.1 第 2 段；Fig. 2 圖說「The set of color f serves as the input feature to the backbone」）
- 程式碼：`input_channel: 3`，`use_coords: True` 時把座標接在顏色後面，輸入通道變成 3+3。（`config/pointgroup_run1_scannet.yaml` L15、L28；`model/pointgroup/pointgroup.py` L143–144、L345–346）
- 點會先 voxelize（voxel size 0.02 m），U-Net 輸出再還原回點。（§3.2；§4.1 Implementation Details；config L16 `scale: 50`）

**(b) 逐點輸出**
- 語意分數 SC ∈ R^{N×Nclass}，取 argmax 得語意標籤 s_i。（§3.2 Semantic Segmentation Branch）
- 偏移向量 o_i ∈ R^3，指向該點所屬實例的質心。（§3.2 Offset Prediction Branch，式 1–2）
- 程式碼：語意頭是一層 `nn.Linear(m, classes)`；偏移頭是 Linear＋norm＋ReLU 再接 `nn.Linear(m, 3)`。（`pointgroup.py` L157–166）
- 另有 ScoreNet，對每個候選群（不是每個點）輸出一個分數。（§3.4，式 4）

**(c) Loss**
- 總 loss：L = L_sem + L_o_dir + L_o_reg + L_c_score（式 8），四項權重都是 1。程式碼 `loss_weight: [1.0, 1.0, 1.0, 1.0]`（config L40；`pointgroup.py` L491–493）。
  - L_sem：交叉熵。（§3.2）
  - L_o_reg：偏移的 L1 回歸，只算落在實例上的點（mask m_i）。目標是 ĉ_i − p_i，ĉ_i 為 GT 實例質心。（式 1–2）
  - L_o_dir：預測偏移與 GT 偏移方向的負 cosine 相似度。（式 3）
  - L_c_score：ScoreNet 的 BCE；目標是 soft label，依候選群與 GT 的最大 IoU 決定：IoU<θ_l=0.25 → 0，IoU>θ_h=0.75 → 1，中間線性內插。（式 5–7）
- 程式碼：score loss 只在 `epoch > prepare_epochs` 之後才加入，`prepare_epochs: 128`（總 `epochs: 384`）。（config L31、L60；`pointgroup.py` L473、L492–493）論文正文沒有寫這個兩段式訓練。

**(d) 骨幹**
- 依 [13]（Graham et al. SSCN）建構的 U-Net，使用 Submanifold Sparse Convolution（SSC）與 Sparse Convolution（SC）。（§3.2）
- 程式碼：`import spconv`，全部用 `spconv.SubMConv3d`／`SparseConv3d`／`SparseInverseConv3d`；U-Net 通道 `[m, 2m, …, 7m]`，`m: 16`。（`pointgroup.py` L8–9、L147–150；config L24）

**(e) 推論時如何得到實例**
- Algorithm 1（BFS 分群）：先把 stuff 類（如 wall）標成已訪問；對每個未訪問點做 BFS，只把**距離 < r 且語意標籤相同**的鄰點加進同一群；群點數 > N_θ 才保留。（§3.3，Alg. 1 第 4–5、13–14、16 行）
- 「Dual-Set」：同一演算法分別在原始座標 P 與位移後座標 Q = P + O 上各跑一次，兩組候選群取聯集。（§3.1、§3.3）
- ScoreNet 給每群打分後做 NMS，IoU 閾值 0.3。（§3.5 Inference）
- 參數：r = 0.03 m、N_θ = 50。（§4.1 Implementation Details）程式碼另有 `cluster_meanActive: 50`、`cluster_shift_meanActive: 300`（ball query 的平均鄰點上限），以及測試時 `TEST_SCORE_THRESH: 0.09`、`TEST_NPOINT_THRESH: 100`。（config L55–58、L68–70）
- 程式碼只對 `semantic_preds > 1` 的點分群，也就是排除 ScanNet 的類別 0、1（wall、floor）。（`pointgroup.py` L283）
- r 的消融（Table 3，ScanNet val，AP/AP50/AP25）：2 cm 0.285/0.501/0.651、3 cm 0.348/0.569/0.713、4 cm 0.337/0.552/0.700、5 cm 0.342/0.552/0.699；文字說 r 太小對點密度敏感，太大會把相鄰的同類物體併成一群。（§4.2.2 Ablation on the Clustering Radius r）
- 座標集消融（Table 2）：只用 P 的 AP 0.283、只用 Q 的 0.328、P 與 Q 都用 0.348。（§4.2.2）

**(f) 骨幹能否換成 dense Conv3d／PointNet 系**
- 文字：「We may use any point feature extraction network to serve as the backbone network」。（§3.2 第一句）
- **沒有**做骨幹替換的消融；dense Conv3d、PointNet 都**原文未提**。

---

### 1.2 SoftGroup（Vu et al., CVPR 2022）〔全文＋程式碼〕

**(a) 輸入**
- N 點，每點有座標與顏色；先 voxelize 成體素網格。（§3.1 第 1 段）
- 程式碼：`with_coords=True` 時把座標接在特徵後面（`softgroup.py` L30、L117–118）。自訂資料集每個場景需要提供 XYZ (N,3)、RGB (N,3)、semantic labels (N,)、instance labels (N,)（`docs/custom_dataset.md` L5–9）。

**(b) 逐點輸出**
- 語意分數 S ∈ R^{N×Nclass}（兩層 MLP），以及指向實例幾何中心的偏移 O ∈ R^{N×3}（兩層 MLP）。（§3.1 Semantic Branch、Offset Branch；程式碼 `softgroup.py` L68–69）
- Top-down 階段對每個 proposal 輸出：類別分數（N_class+1，含背景）、proposal 內逐點 instance mask、mask score（估計與 GT 的 IoU）。（§3.3）

**(c) Loss**
- L = L_semantic + L_offset + L_class + L_mask + L_mask_score，論文寫成等權相加。（式 7）
  - L_semantic：交叉熵（式 1）；L_offset：L1，只算屬於某實例的點（式 2）。
  - L_class：交叉熵；L_mask：BCE，只對正樣本；L_mask_score：ℓ2 回歸，只對正樣本。（式 4–6）
  - 正樣本：與某 GT 實例 IoU > 50% 的 proposal。（§3.3 Learning Targets）
- 程式碼：`parse_losses` 把所有名稱含 `loss` 的項直接相加，沒有另乘權重（`softgroup.py` L278）。各項實作見 L159–169（semantic CE、offset L1）、L223（cls CE）、L235–237（mask BCE）、L248–249（IoU score MSE）。

**(d) 骨幹**
- 以 Submanifold Sparse Convolution [8] 實作的 U-Net 型骨幹。（§3.1）
- 程式碼：`import spconv.pytorch as spconv`（`softgroup.py` L5）；`channels: 32`、`num_blocks: 7`（`softgroup_scannet.yaml` L2–3）。
- **論文與程式碼的出入**：論文 §4.1 寫「trained on 120k iterations with Adam … learning rate 0.001 … cosine annealing」。官方 ScanNet 設定卻是 `lr: 0.004`、`epochs: 128`（yaml L69、L72），而且載入 HAIS 預訓練權重、凍結 `input_conv, unet, output_layer, semantic_linear, offset_linear`（yaml L31、L75）。README 寫「Training on ScanNet doesnot require finetuning the backbone. Just freeze pretrained backbone and train the model」（README L80–81）。

**(e) 推論時如何得到實例**
- Soft grouping：對每個語意類別，取該類分數 > τ 的點子集（一點可以屬於多類），在位移後座標上把距離 < 頻寬 b 的點連起來，形成 proposals；所有類別的 proposals 取聯集。（§3.2）
- 參數：τ = 0.2、b = 0.04 m、voxel 0.02 m。（§4.1）程式碼：`score_thr: 0.2`、`radius: 0.04`、`mean_active: 300`、`npoint_thr: 0.05`（若有 `class_numpoint_mean` 就是相對值，否則是絕對值）、`ignore_classes: [0, 1]`。（yaml L9–18；`softgroup.py` L434–437）
- 每類的點數門檻使用逐類統計的平均實例點數 `class_numpoint_mean`。（yaml L13–16；`softgroup/ops/src/bfs_cluster/bfs_cluster.cpp` L60–76）
- Proposals 再送進 top-down refinement（tiny U-Net → 分類／mask／mask score）。最終信心值是類別分數乘以 mask score。（§3.3 Mask Scoring Branch）
- τ 的消融（Table 6）：None（硬語意）44.3 AP、0.01 → 40.1、0.1 → 45.3、0.2 → 46.0、0.3 → 45.2、0.4 → 44.7、0.5 → 43.9。（§4.4）

**(f) 骨幹能否換成 dense Conv3d／PointNet 系**
- **原文未提**。沒有骨幹替換的消融，也沒有相關文字。

---

### 1.3 Mask3D（Schult et al., ICRA 2023）〔全文＋程式碼〕

**(a) 輸入**
- 彩色點雲 P ∈ R^{N×6}，量化成 M0 個 voxel，每個 voxel 的初始特徵是其內點的平均 RGB。（§III Sparse Feature Backbone）
- 程式碼（indoor）：`add_raw_coordinates: true`、`add_colors: true`、`add_normals: false`、`voxel_size: 0.02`。（`conf/data/indoor.yaml` L13–16、L30）

**(b) 逐 voxel 輸出**
- 不輸出 offset 或逐點 embedding 給分群用。輸出 K 個 instance query；每個 query 經 MLP f_mask 後與全解析度 voxel 特徵 F0 做內積，再經 sigmoid、以 0.5 為閾值，得到逐 voxel 的二值 mask B ∈ {0,1}^{M×K}。（式 1）
- 每個 query 另有一個 C+1 類（含 no-object）的語意分類。（§III Mask Module）
- 程式碼：`mask_embed_head`、`class_embed_head`（`models/mask3d.py` L133–139、L553–554）；`num_queries: 100`、`hidden_dim: 128`。（`conf/model/mask3d.yaml` L5–7）

**(c) Loss**
- 以 Hungarian matching 配對預測與 GT。匹配成本 C = λ_dice·L_dice + λ_BCE·L_BCEmask + λ_cl·L_CEcl，其中 λ_dice = λ_cl = 2.0、λ_BCE = 5.0。（式 4）
- 配對後：L_mask = λ_BCE·L_BCE + λ_dice·L_dice（式 5）；分類用多類交叉熵，未配對的 query 以 no-object 類監督，權重 λ_no-obj = 0.1；每一層 decoder 都算 auxiliary loss 再加總。（式 6 及其前文）
- 程式碼：loss 權重直接取 matcher 的 cost 值，`loss_ce: 2`、`loss_mask: 5`、`loss_dice: 2`（`trainer/trainer.py` L84–88；`conf/matcher/hungarian_matcher.yaml` L14–16）；`eos_coef: 0.1`（`conf/loss/set_criterion.yaml` L4；`models/criterion.py` L127–128）；auxiliary 各層用同樣權重（trainer L90–100）。
- Mask loss 消融（Table IV b，ScanNet val 5 cm）：只用 BCE 27.0、只用 Dice 38.0、兩者都用 40.6 mAP。（§IV-B Mask Loss）

**(d) 骨幹**
- 以 MinkowskiEngine 實作的稀疏卷積 U-Net，具體是 Minkowski Res16UNet34C。（§III Sparse Feature Backbone；§III-A Training Details）
- 程式碼：`models.Res16UNet34C`（`conf/model/mask3d.yaml` L37–38）；`import MinkowskiEngine`（`models/mask3d.py` L4–5）。
- 訓練：600 epochs、AdamW、one-cycle、最大 lr 1e-4；2 cm voxel 一次訓練在 A40 上約 78 小時。（§III-A Training Details）

**(e) 推論時如何得到實例**
- 主要機制：每個 query 直接產生一個 mask，**不經**分群或 NMS。信心值 c = 類別 softmax 分數 × mask 內（>0.5）voxel 的平均 mask 信心。（式 7）
- 論文提到：在 ScanNet 上訓練時，為了省記憶體，會在 graph-based segmentation [15] 產生的 segment 上聚合點特徵再做內積；錯誤合併的實例可用 connected components [14]（[14] 為 Ester et al. 的 DBSCAN）分開。（§III-A Training Details 末段）
- 程式碼：`use_dbscan` 預設為 false（`conf/config_base_instance_segmentation.yaml` L16），但官方 ScanNet 驗證腳本開啟 `use_dbscan=true`、`dbscan_eps=0.95`，並設定 `num_queries=150`、`topk_per_image=500`、`train_on_segments=true`（`scripts/scannet/scannet_val.sh` L4–6、L11–12、L20–25）。DBSCAN 的做法是對每個 query 的 mask 點座標分群，拆成多個 mask（`trainer/trainer.py` L667–700）。
- **論文與程式碼的出入**：論文寫「Our final model uses K = 100」（§IV-B Number of Queries），驗證腳本測試時用 150 個 query。論文 §IV-B 也說明，非參數 query 可在推論時採樣與訓練時不同的數量。
- 限制（原文）：注意力可以看到整個點雲，所以語意與幾何相似、但相隔很遠的兩個物體可能被併成一個實例。（§IV-C）

**(f) 骨幹能否換成 dense Conv3d／PointNet 系**
- 唯一相關的文字在引言：稀疏卷積骨幹「improve over existing PointNets [42, 44] and dense 3D CNNs [36, 43, 60]」（§I 第 2 段）。這是對既有文獻的敘述，**不是**本文的消融。
- 本文沒有骨幹替換的消融。dense Conv3d 或 PointNet 能不能接在 Mask3D 上：**原文未提**。
- 另有實作相關文字：MinkowskiEngine 可以處理每個 batch 點數不同的情形，但 Transformer 需要固定點數，因此作者把 voxel 特徵 pad 後做 mask，超過門檻時改為採樣（sampled cross-attention）。（§III Sampled Cross-Attention）

---

### 1.4 Hui et al., NeurIPS 2022（只看骨幹、逐點輸出、超點特徵）〔主文全文＋補充 §B/§D；官方 repo 無程式碼〕

**(a) 輸入**
- 原始點雲先過切成超點，建立超點圖 G=(V,E)。（§3.1 第 1 段）
- 超點產生方式：ScanNet 用 graph-based segmentation [9]（Felzenszwalb & Huttenlocher），S3DIS 用 SSP+SPG。（§4.1 Implementation details）
- voxel size 0.02 m。（§4.1）
- 點的輸入特徵（是否含 RGB）：**原文未提**。

**(b) 逐點／逐超點輸出**
- 骨幹輸出逐 voxel 特徵，32 維。（補充 §B Superpoint feature extraction）
- 補充 §B：「we use two classification heads based on voxel features and superpoint features to predict the semantic classes, respectively」，也就是 voxel 層與超點層各有一個語意分類頭。
- 超點層的輸出：3D 偏移 O（兩層 MLP）、特徵嵌入 Z（MLP）、邊分數 a_uv。（§3.1.1；補充 §B Edge feature learning network）

**(c) Loss（只列與逐點／超點有關的項）**
- L_joint = L_sem + L_geo + L_ins（式 11），沒有寫權重。
- L_geo = L_area + L_feat + L_edge（式 6）；δ = 0.1、β = 1.5（式 5 後文）。L_area 與 L_feat 的定義見式 4、式 5。
- 各項的權重：**原文未提**（式中直接相加）。

**(d) 骨幹與超點特徵**
- 先用 submanifold sparse convolution [10] 取得點層特徵，再以平均池化初始化超點特徵，接著用 edge-conditioned convolution [32]（Simonovsky & Komodakis, CVPR 2017）取得超點特徵 F。（§3.1 第 1 段）
- 補充 §B：依 [5] 建構由**五個 submanifold convolution block** 組成的 3D U-Net，輸出 32 維；接著「average the voxel features belonging to the same instance to produce the initial superpoint features」（原文此處寫 *instance*，前後文是超點；照錄）；之後用 conditioned edge convolution network 得到 32 維超點特徵。

**(e) 推論（只列與超點相關的部分）**
- 邊分數 > 0.5 即切斷該邊；切邊前先依 soft 語意閾值 θ 切出各類別的子圖，只保留同類節點之間的邊，再用 BFS 找連通元件當作 proposal。（§3.2.1，Algorithm 1；第 3 行排除 wall、floor）
- θ 的數值：本次讀的主文段落中沒有找到。
- 另外：「we follow [3, 37] and use the statistical average instance radius of the specific class to refine the instances」。（§4.1 Implementation details）

**(f) 骨幹能否換成 dense Conv3d／PointNet 系**
- **原文未提**。沒有骨幹替換的消融。現有消融只涵蓋 k、邊嵌入空間、L_area／L_feat 與 bilateral graph attention。（§4.3）

**與既有筆記 `NOTES_hui2022_20261118.md` 的對照**
- 一致：Adam、lr 0.001、cosine annealing；k = 4（主文 §4.3 有 k ∈ {0,2,4,8,16} 的消融，k=4 最佳）；δ = 0.1、β = 1.5；a > 0.5 表示切斷；Table 4／5 的數字。
- **需要更正**：
  1. 舊筆記寫「edge-conditioned convolution [32]（Simonovsky & Komodakis 2017＝PyG NNConv）」。論文只引用 [32]，**沒有提到 PyG 或 NNConv**；「＝PyG NNConv」是筆記作者自己的對應，不是原文內容。
  2. 舊筆記寫「程式碼 github.com/fpthink/GraphCut：未讀」。本次已下載整個 repo（commit `4b06a5e`），裡面**只有 README（一行標題）與 LICENSE，沒有程式碼**，所以沒有官方程式碼可讀。
  3. 舊筆記沒有記到：補充 §B 寫 3D U-Net 由五個 submanifold conv block 組成，而且 voxel 層與超點層各有一個語意分類頭。

---

## 2. Visual hull／space carving／silhouette／過估 occupancy／多視角無深度條件下的 3D 實例分割或學習式物體分離

### 結論
**沒有找到**在 visual hull、space carving、shape-from-silhouette 產生的 occupancy（或其他過估 occupancy 網格）上，用**學習方法**做 3D 實例分割或物體分離的研究。

找到的鄰近文獻分成兩類，都**只讀了摘要或搜尋結果**，所以下面**不描述方法細節**：

**A. 多物體 shape-from-silhouette／去除 ghost（非學習式，從標題與摘要判斷）**

| 文獻 | 來源 | 讀到的程度 |
|---|---|---|
| Butt & Servin, "The importance of silhouette optimization in 3D shape reconstruction system from multiple object scenes", arXiv 2012.10660 (2020) | https://arxiv.org/abs/2012.10660 | 僅摘要。摘要說的是多物體場景中 silhouette 不一致時的前處理，最後用 volumetric SFS 重建，沒有提到實例分割或學習。 |
| Carreira et al., "Lifting Object Detection Datasets into 3D", arXiv 1503.06465 | https://arxiv.org/abs/1503.06465 | 僅摘要。摘要說的是在 visual hull proposals 上最佳化，做逐物體重建；輸入需要類別標籤、GT figure-ground 分割與關鍵點。 |
| "A Robust Billboard-based Free-viewpoint Video Synthesizing Algorithm for Sports Scenes", arXiv 1908.02446 | https://arxiv.org/abs/1908.02446 | 僅摘要。摘要說的是把 space carving 得到的粗模型反投影回各相機，做物體分割與遮擋偵測，沒有提到學習式 3D 實例分割。 |
| "Silhouettes Fusion for 3D Shapes Modeling with Ghost Object Removal"（LIRIS） | https://liris.cnrs.fr/Documents/Liris-3504.pdf | 只有搜尋結果標題與搜尋引擎摘要，PDF 未開。 |
| "Largest Silhouette-Equivalent Volume for 3D Shapes Modeling without Ghost Object" | https://www.researchgate.net/publication/29621516 | 只有搜尋結果標題。 |
| Guan, Franco, Pollefeys, "Multi-object shape estimation and tracking from silhouette cues" | https://www.researchgate.net/publication/29613410 | 只有搜尋結果標題。 |
| "Safe hulls" | https://www.researchgate.net/publication/4317815_Safe_hulls | 只有搜尋結果標題；搜尋摘要說它用 depth 元素，與本專案「不能用深度」的條件不同（未讀原文，待確認）。 |
| Trager et al., "Consistency of Silhouettes", CVPR 2016 | https://openaccess.thecvf.com/content_cvpr_2016/papers/Trager_Consistency_of_Silhouettes_CVPR_2016_paper.pdf | 只有搜尋結果標題。 |

**B. 只用有位姿 RGB（無深度）、把 2D 實例 mask lift 到 3D 的 neural field 方法（不是 visual hull／voxel carving）**

| 文獻 | 來源 | 讀到的程度 |
|---|---|---|
| Panoptic Lifting, arXiv 2212.09802 | https://arxiv.org/abs/2212.09802 | 僅摘要（neural field；以 linear assignment 處理跨視角 2D 實例 ID 不一致） |
| Contrastive Lift, arXiv 2306.04633 | https://arxiv.org/abs/2306.04633 | 僅摘要（neural field；slow-fast clustering 目標） |
| 3DIML, arXiv 2403.19797 | https://arxiv.org/abs/2403.19797 | 僅摘要（由有位姿 RGB 序列學 neural label field） |
| ONeRF, arXiv 2211.12038 | https://arxiv.org/abs/2211.12038 | 僅摘要（無監督、EM、每個物體一個 NeRF） |

上表括號內只是摘要中的說法，不代表方法細節。

### 搜尋過的關鍵字與來源

| 來源 | 關鍵字 | 結果 |
|---|---|---|
| 一般網頁搜尋 | `visual hull instance segmentation learning multi-object separation silhouettes` | 無符合者 |
| 一般網頁搜尋 | `space carving 3D instance segmentation multi-view without depth arXiv` | 無符合者（列出 SAI3D、SAM-guided Graph Cut 等，但它們需要 mesh／點雲） |
| 一般網頁搜尋 | `"visual hull" "instance segmentation" occupancy grid neural network phantom` | 無符合者 |
| 一般網頁搜尋 | `multi-object shape from silhouette ghost objects visual hull phantom volume removal` | 找到 A 類非學習式文獻 |
| 一般網頁搜尋 | `learning to separate objects in voxel occupancy grid from multi-view RGB silhouettes instance` | 無符合者（3D-SIS、MTML、OccuSeg 都需要 RGB-D 或點雲） |
| 一般網頁搜尋 | `Semantic Scholar "space carving" "instance segmentation" voxel deep learning tabletop objects RGB only` | 無符合者 |
| 一般網頁搜尋（限 openaccess.thecvf.com） | `multi-object silhouette visual hull occlusion separation` | 只找到 Trager CVPR 2016 |
| 一般網頁搜尋 | `3D instance segmentation from posed RGB images only no depth lifting 2D masks voxel` | 找到 B 類（3DIML 等） |
| arXiv API（abs 欄位） | `"visual hull" AND "instance segmentation"` | 0 筆 |
| arXiv API | `"space carving" AND "instance segmentation"` | 0 筆 |
| arXiv API | `"visual hull" AND segmentation` | 3 筆（SiCloPe、冠狀動脈重建、1503.06465），都不是 3D 實例分割 |
| arXiv API | `"space carving" AND segmentation` | 2 筆（1908.02446、聲納），都不是學習式 3D 實例分割 |
| arXiv API | `"visual hull" AND "multiple objects"` | 0 筆 |
| arXiv API | `"shape from silhouette" AND segmentation` | 3 筆（含 2012.10660） |
| arXiv API | `silhouette AND "3D instance segmentation"` | 0 筆 |
| arXiv API | `silhouette AND instance AND voxel AND "multi-view"` | 0 筆 |
| arXiv API | `"visual hull" AND ghost` | 0 筆 |
| arXiv API | `"voxel carving" AND instance` | 0 筆 |
| Semantic Scholar API | `visual hull instance segmentation`、`space carving instance segmentation`、`silhouette-based reconstruction instance segmentation`、`visual hull multiple objects learning`、`multi-view 3D instance segmentation without depth voxel` | **全部回傳 HTTP 429（rate limit），沒有取得結果** |
| Google Scholar | — | **沒有查**（沒有可用的自動化介面） |

**搜尋範圍的限制**：Semantic Scholar 與 Google Scholar 實際上沒有查到；arXiv 只搜了摘要欄位。「沒找到」只代表在上述關鍵字與來源中沒有找到，不代表這類研究不存在。

---

## 3. 套用到本專案資料時，原文／程式碼寫明的前提條件

以下只列原文或程式碼**寫明需要**的東西，不推論缺少時會發生什麼。

### PointGroup
1. **需要逐點語意標籤**（GT 給 L_sem，推論時給分群用）：Alg. 1 只連接語意標籤相同的點（§3.3，Alg. 1 第 14 行）；L_sem 為交叉熵（§3.2）。
2. **需要 stuff／背景類的定義**：Alg. 1 第 4–5 行跳過 stuff 類；程式碼只對 `semantic_preds > 1` 分群（`pointgroup.py` L283）。
3. **需要逐點 GT 實例 ID 與實例質心**（L_o_reg、L_o_dir 的目標）：式 1–3；程式碼 `instance_info[:, 0:3]`（實例平均 xyz）（`pointgroup.py` L454–457）。
4. **輸入特徵是逐點 RGB（加座標）**：§3.1；config L15、L28。
5. **骨幹是 spconv 稀疏卷積**：§3.2；`pointgroup.py` L8–9。論文說可以換成任何點特徵網路（§3.2），但沒有做替換實驗。
6. **分群半徑 r 依 voxel／點密度設定**：r=0.03 m 對應 0.02 m voxel（§4.1）；r 太小對密度敏感、太大會併掉相鄰的同類物體（§4.2.2）。

### SoftGroup
1. **需要逐點語意標籤與語意類別數**：`docs/custom_dataset.md` L8、L15–16；soft grouping 逐類別進行（§3.2）。
2. **需要逐點 GT 實例標籤**：`docs/custom_dataset.md` L9；式 2、§3.3 Learning Targets。
3. **需要逐點 RGB**（正規化到 [-1,1]）：`docs/custom_dataset.md` L7、L11。
4. **需要逐類別平均實例點數 `class_numpoint_mean`**（分群點數門檻）：`docs/custom_dataset.md` L18；yaml L13–16。
5. **需要 `ignore_classes`（不分群的類別）**：`docs/custom_dataset.md` L21；yaml L18。
6. **骨幹是 spconv 2.x**：`softgroup.py` L5；README L63。官方 ScanNet 訓練凍結 HAIS 預訓練骨幹（README L80–81；yaml L31、L75）。
7. **grouping 半徑需隨 voxel size 調整**：`docs/custom_dataset.md` L19–20。

### Mask3D
1. **需要逐 voxel 的 GT 實例 mask**（Hungarian matching 與 mask loss 的目標）：式 4–5。
2. **需要語意類別**：每個 query 分類成 C 類或 no-object，分類 loss 參與 matching 與訓練（式 4、式 6；§III Mask Module）；程式碼 `num_targets: 19`（base config）。原文沒有說能否只用單一類別：**原文未提**。
3. **輸入特徵**：平均 RGB（§III），程式碼另外加了原始座標（`indoor.yaml` L13–16）。
4. **骨幹是 MinkowskiEngine**（Res16UNet34C）：§III、§III-A；`models/mask3d.py` L4–5。
5. **ScanNet 官方設定使用 segment**（graph-based segmentation）來聚合特徵：§III-A；`scannet_val.sh` L11–12。
6. **訓練資源**：600 epochs，2 cm voxel 在 A40 上約 78 小時（§III-A）。A40 的顯存大小原文未寫。

### Hui et al. 2022
1. **需要超點過切**（ScanNet 用 Felzenszwalb graph-based segmentation [9]）：§3.1、§4.1。
2. **需要語意類別**：soft 語意閾值切子圖、排除 wall/floor（§3.2.1，Alg. 1）；voxel 層與超點層各有語意分類頭（補充 §B）；以類別統計的平均實例半徑精修實例（§4.1）。
3. **需要每個超點的 GT 實例與實例中心**：L_area、L_feat（式 4–5）。
4. **骨幹是 submanifold sparse conv 3D U-Net（5 block、32 維）**：§3.1；補充 §B。
5. **沒有官方程式碼**：fpthink/GraphCut commit `4b06a5e` 只有 README 與 LICENSE。

### 本專案環境與上述骨幹的對照（只列事實）
- 四篇的骨幹都是稀疏卷積：PointGroup 與 SoftGroup 用 spconv，Mask3D 用 MinkowskiEngine，Hui 2022 用 submanifold sparse conv（論文沒寫是哪個套件）。依任務背景，本專案環境中 spconv、MinkowskiEngine、torchsparse 都無法 import。
- 四篇都**沒有** dense `torch.nn.Conv3d` 或 PointNet 系骨幹的替換實驗。唯一相關的文字是 PointGroup §3.2「We may use any point feature extraction network」，以及 Mask3D §I 對既有文獻的一句敘述。

---

## 4. 沒查到／未確認的項目
- Hui 2022：soft 語意閾值 θ 的數值、輸入點特徵是否含 RGB，在本次讀的段落中沒有找到；補充材料 §C 本次沒有重讀。
- Hui 2022 沒有官方程式碼，無法核對實作。
- （已解決）PointGroup Table 3 的列標已用 `pdftotext -layout` 確認為 2/3/4/5 cm。
- 第 2 題：Semantic Scholar（HTTP 429）與 Google Scholar 實際上沒有查到；A 類的 LIRIS、Guan et al.、Safe hulls、Trager 只看了搜尋結果標題，沒有讀摘要原文。
- 第 2 題 B 類（neural field lifting）只讀了摘要，方法細節未讀。
