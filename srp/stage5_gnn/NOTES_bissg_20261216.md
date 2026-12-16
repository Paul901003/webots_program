# BISSG 閱讀筆記：過切 superpixel → GNN 學合併（2026-12-16）

> 新檔（使用者 12-16 同意：「先查 BISSG」→「好」）。
> 起因：正式模型的 MALIS 損失註明「照 BISSG Graph_MALIS 做法」（`train_v3_malis.py:2`、`DESIGN_formal_model_occmalisBCEmpdp005_20261204.md` §4），但 repo 裡沒有 BISSG 的閱讀紀錄。
> 先前（2026-11-27、11-28）曾由子代理讀過論文文字鏡像與部分程式碼，內容只留在 session 紀錄，沒有落地；本檔重新直接讀原文與程式碼後寫成。
> 標記：**【論文】** 原文（附節／式／表）；**【程式碼】** 官方 repo（附檔案:行號）；**【由程式碼推導】**；**【對照我們】** 以我們的程式碼為事實來源；**【我的推論，未驗證】**。

## 0. 來源與讀到的程度

| 項目 | 內容 |
|---|---|
| 論文 | Xiaoyu Liu, Wei Huang, Yueyi Zhang, Zhiwei Xiong, *Biological Instance Segmentation with a Superpixel-Guided Graph*, IJCAI 2022, pp. 1209–1215 |
| PDF | https://www.ijcai.org/proceedings/2022/0169.pdf（sha256 `8f1b867e1b62b5468fc4f2b0265cd7cae9096784856f0f49e086377fe02aba71`），`pdftotext -layout` 轉文字 |
| 論文讀到的程度 | **全文**（§1–§5、表 1–6、參考文獻）。消融表的打勾欄在 `-layout` 文字中保留為「3」，可逐列對位。**圖 1–6 的影像本身沒看**，圖 6（superpixel 數量）只有文字描述、沒有數字 |
| 程式碼 | https://github.com/liuxy1103/BISSG ，commit `1045adb6a252768168782f7a6bbc5295df6fe14b`（2024-07-02），`git clone --depth 1` |
| 程式碼讀過 | `model/GCNN_model.py`（全檔）、`model/Unet_EGNN.py`（全檔）、`model/loss_egnn.py`（全檔）、`solver.py`（L15–31、L64–75、L110–187、L199–300、L378–430）、`train.py`（L44–53）、`utils/utils_rag_matrix.py`（L38–160、L212–242）、`cython_function/cython_utils.pyx`（`get_adj` L101–142、`target2label` 只看標籤規則） |
| 程式碼沒讀 | `model/unet2d_residual.py`（U-Net 本體）、`model/loss_embedding.py`（discriminative loss）、`graph_partition.py`、`postprocessing.py`、`utils/fragment.py`（watershed）、`model/GAT_model.py`、資料載入 |

## 1. 任務與整體流程【論文 §1、§3、圖 1】

- 任務：生物影像 2D 實例分割（植物葉片 CVPPP、電子顯微鏡 AC3/AC4／CREMI／FIB-25、螢光顯微鏡 BBBC039）。
- **全部是 2D**：EM 資料集雖然是 3D 體積，程式碼逐張 2D 切片處理——`data_EM/dataset.py:121–` 每筆讀一張切片 png；骨幹 `ResidualUNet2D`（`Unet_EGNN.py:28`）；superpixel、RAG、合併都在 2D（`utils_rag_matrix.py:133–138` 只看左右／上下鄰像素）；驗證的 VOI 也是逐張算（`solver.py:272`）。論文沒有跨切片的 3D 合併。（12-16 使用者指出後補查）
- 兩階段，明確以「先過切、再合併」設計：
  - **第一階段**：產生「足夠多」的 superpixel 當節點，「to avoid over-merge」（摘要、§3.1）。
  - **第二階段**：GNN 預測相鄰節點關係，把 superpixel 合併成實例，「solve over-segmentation」（摘要、§4.2 EM 段：「we generate enough superpixels to avoid over-merge in the first stage and then solve over-segmentation in the second stage」）。

## 2. 第一階段：過切與建圖

| 項目 | 【論文】 | 【程式碼】 |
|---|---|---|
| 骨幹 | residual U-Net，一個 encoder、兩個同架構 decoder（上／下分支）（§3.1） | `Unet_EGNN.py:28` `ResidualUNet2D` |
| 上分支 | 預測 affinity map，BCE 監督（§3.1） | — |
| 下分支 | 預測 instance-aware embedding，discriminative loss（De Brabandere 2017）監督（§3.1） | `solver.py:132` `discriminative_loss` |
| 過切 | affinity map → seeded watershed；seed 由 distance transform 產生，用來控制 superpixel 數量（§3.1） | `Unet_EGNN.py:45` `gen_fragment(boundary, radius=2)`；L47–51 去掉 < minsize（預設 10）的塊、強制連通 |
| 節點 | 每個 superpixel 一個節點（§3.1） | — |
| 邊 | 所有相鄰 superpixel（RAG）（§3.1） | `utils_rag_matrix.py:133–138`：上下左右相鄰像素標籤不同即連邊 |
| **節點特徵** | 兩分支 embedding 串接後，在該 superpixel 內取平均；上分支取倒數第二層 embedding（§3.1） | `Unet_EGNN.py:74` 輸入 `cat(out_emb, spix4)`；`utils_rag_matrix.py:98–120`：superpixel 遮罩先**侵蝕 2 次**（< 5 像素則不侵蝕）再取 embedding 平均，**另接 superpixel 重心座標 (y/H, x/W)**。維度 16 + 32 + 2 = 50（`Unet_EGNN.py:31`） |
| **邊特徵** | 兩塊交界線上的平均 affinity 強度 â_ij（§3.1、式 (1)） | `cython_utils.pyx:101–142`：交界平均強度，**另加交界像素數**（除以最大值正規化）；兩者組成 `adj_boundary`（`Unet_EGNN.py:75–81`） |
| 初始邊張量 | A⁰_ij = [1 − â_ij ‖ â_ij]，非邊為 [0‖0]（式 (1)） | `Unet_EGNN.py:92–95` |

- 論文沒寫的：embedding 維度、watershed 參數、superpixel 數量的具體值（只有圖 6）。
- 程式碼與論文的差異（只列事實）：節點特徵多了重心座標；邊特徵多了交界長度；節點遮罩有侵蝕。

## 3. 第二階段：GNN（EGNN，Kim et al. CVPR 2019）

| 項目 | 【論文】 | 【程式碼】 |
|---|---|---|
| 層數 | 3 層 EGNN，「to avoid the over-smoothing issue」（§3.2）；**無層數消融** | `GraphNetwork(..., graph_layers, dropout=0.5)`（`Unet_EGNN.py:31`） |
| 節點更新 | x_i^l = f_n( Σ A_ij0 x_j ‖ Σ A_ij1 x_j ‖ x_i )（式 (2)）：用「不合併」「合併」兩個邊通道分別加權聚合鄰居 | `GCNN_model.py:39–60`：邊權先去對角、L1 正規化後做 bmm；f_n 為 1×1 conv + BN + LeakyReLU；每層前做 LayerNorm（L195–196） |
| 邊更新 | s_ij = f_e(x_i − x_j ‖ â_ij)，sigmoid；A_ij ← [(1 − s_ij) A_ij0 ‖ s_ij A_ij1]，再依 Kim 2019 正規化到 [0,1]（式 (3)） | `GCNN_model.py:118–151`：用 **\|x_i − x_j\|**（L127）串接 2 維 `adj_boundary`（L130）；正規化後加單位矩陣、兩通道和為 1（L141–149）；L202 乘上鄰接矩陣 |
| 輸出 | 各層 A^l 的平均分數用來合併（§3.2） | `solver.py:384` 對層平均 |

## 4. 損失【論文 §3.3、§3.4】

- 邊標籤 δ(i,j)：相鄰且同實例 = 1；不同實例**或不相鄰** = 0（§3.3）。
  - 【程式碼】`cython_utils.target2label`：每個 superpixel 取與 GT 重疊最多的實例；背景節點 0 或非相鄰標 250（忽略）。
- **RA loss**（式 (4)）：不同實例 [2d − ‖x_i − x_j‖]₊²；同實例 [‖x_i − x_j‖ − 2d]₊²；d = 1.5（同 De Brabandere）。作用在**節點特徵**。
  - 【程式碼】`loss_egnn.py:212–251`：`delta_d = 3`（= 2d），兩項各自除以該類對數後相加；權重 **0.1**（L257）。
- **MAS loss**（式 (5)）：L_MAS = Σ_{e_ij ∈ E} (mm(i,j) − δ(i,j))²，mm(i,j) 是 i、j 間 maximin 路徑上的最小分數；用最大生成樹找 maximin 邊。**求和範圍是 e_ij ∈ E（相鄰節點對）**。
  - 【程式碼】`loss_egnn.py:132–205` `Graph_MALIS`：每層用 higra `bpt_canonical` 建最大生成樹（L185），**只對 `adj[i,j]==1` 的相鄰對**（L163–173）找 maximin 邊，`MSELoss`（L152、L202，對節點對取平均），三層相加。
- 每層 EGNN 都用 RA + MAS 監督（§3.4）。
  - 【程式碼】訓練用 `Graph_MALIS`（`solver.py:165`）；`egnn_BCE`（L47–129）存在但訓練迴圈沒呼叫。總損失 = 5×affinity + 1×embedding + 10×GNN（`solver.py:169–170`、`train.py:50–53`）。
- 訓練（§3.4）：第一階段 U-Net 200 epoch（batch 4）；第二階段 GNN 200 epoch（batch 1），**GNN 與 U-Net 下分支 decoder 一起更新**，encoder 與上分支凍結；lr U-Net 1e-4、GNN 1e-3，30 epoch 不降減半；Adam (0.9, 0.99)；一張 TitanXP。

## 5. 推論（合併）

- 【論文】只寫「用各層平均分數合併」（§3.2），沒寫門檻或演算法。
- 【程式碼】`solver.py:378–430` `agglo`：三層平均 → 兩通道 softmax → argmax（合併機率 > 不合併機率才合併）→ 只看相鄰邊 → union-find。
- 【由程式碼推導】只留下分數 > 0.5 的相鄰邊再取連通塊，等價於「兩節點間 maximin 分數 > 0.5 就同實例」；這與訓練時 MAS 監督的量一致。

## 6. 結果與消融【論文 表 1–6】

主結果（測試集）：
- 表 1 CVPPP A1：SBD 91.7、|DiC| 1.4（PFFNet 91.1／—）。
- 表 2 EM（VOI／ARAND，越低越好）：AC3/AC4 0.8181／0.2059（MALA 0.8730／0.2222，LMC 0.8969／0.2397）；FIB-25 1.3450／0.2467；CREMI 0.9141／0.1867。superpixel 階段（VOI-s／ARAND-s）三法相近，差在合併階段。
- 表 3 BBBC039：AJI 0.8680、PQ 0.8629（PFFNet 0.8331）。

消融（全部在 AC3/AC4，VOI／ARAND，單次、無 error bar）：

**表 4 圖特徵**（Embedding1 = 上分支、Embedding2 = 下分支、Affinity = 邊特徵）

| Embedding1 | Embedding2 | Affinity | VOI | ARAND |
|---|---|---|---|---|
| ✓ | | | 1.1223 | 0.2802 |
| | ✓ | | 0.9536 | 0.2405 |
| ✓ | ✓ | | 0.9356 | 0.2366 |
| ✓ | | ✓ | 0.8583 | 0.2305 |
| | ✓ | ✓ | 0.8478 | 0.2245 |
| ✓ | ✓ | ✓ | 0.8181 | 0.2059 |

原文：三部分互補；下分支 embedding 比上分支有用；交界 affinity「contain powerful priors of instances boundaries」。

**表 5 第二階段反傳到 U-Net 哪裡**

| Decoder1（上） | Decoder2（下） | Encoder | VOI | ARAND |
|---|---|---|---|---|
| | | | 0.8359 | 0.2263 |
| ✓ | | | 0.8619 | 0.2264 |
| | ✓ | | 0.8181 | 0.2059 |
| ✓ | ✓ | | 0.8499 | 0.2293 |
| ✓ | ✓ | ✓ | 0.8772 | 0.2348 |

原文：只反傳到下分支最好；反傳到上分支與 encoder 變差，「mainly because the watershed transformation is not directly controlled by the network」。

**表 6 損失**

| RA | MAS | BCE | VOI | ARAND |
|---|---|---|---|---|
| ✓ | | | 0.9498 | 0.2450 |
| | ✓ | | 0.8257 | 0.2153 |
| | | ✓ | 0.8922 | 0.2228 |
| ✓ | | ✓ | 0.8743 | 0.2510 |
| ✓ | ✓ | | 0.8181 | 0.2059 |

原文：只用 MAS 明顯優於只用 BCE；再加 RA 更好。

**圖 6 superpixel 數量**：只有文字——越多越能減少第一階段的錯併；超過 GNN 感受野時效能下降。無數字。

## 7. 對照我們的正式模型（occmalisBCEmpdp005）

【對照我們】欄位的事實來源：`DESIGN_formal_model_occmalisBCEmpdp005_20261204.md`、`model_v4.py`、`train_v3_malis.py`。

| 項目 | BISSG | 我們 |
|---|---|---|
| 過切依據 | 影像 affinity（外觀）→ watershed | CLIP 語意分群 + 3D 26 連通（分群 A） |
| 節點特徵 | **為分割任務學到的外觀 embedding**（兩分支）＋重心座標；下分支與 GNN 一起訓練 | 群點集 PointNet（相對座標）＋ log(voxel 數)、直徑；**無外觀**（v4 拿掉節點 CLIP） |
| 邊特徵 | 交界平均 affinity（外觀）＋交界長度 | 8 維幾何 ＋ 1 維 CLIP cosine |
| 訊息傳遞 | EGNN 3 層，邊特徵逐層更新 | NNConv 5 層，邊特徵固定 |
| 損失 | MAS（相鄰對）＋ 0.1×RA（節點特徵） | BCE ＋ 1×MALIS（**所有節點對**）；無 RA |
| 上游能否一起訓練 | 能（下分支 decoder） | 不能（分群 A 固定） |
| 推論 | 分數 > 0.5 的相鄰邊 union-find | 分數 > 0.9 的邊 union-find |

**MALIS 節點對範圍的差異（兩邊程式碼都可查證）**
- BISSG：式 (5) 求和範圍 e_ij ∈ E；程式碼 `loss_egnn.py:163–173` 只收 `adj[i,j]==1` 的相鄰對，每對一個 maximin 邊、MSE 取平均。
- 我們：`train_v3_malis.py:62–82` 在 Kruskal 合併兩連通塊時，把 A×B **所有**有物體標籤的節點對都記到該邊（pos／neg 計數），每對權重 1（docstring L4–6 記為使用者 11-29 同意）。
- 所以「照 BISSG Graph_MALIS 做法」只在「依預測分數建最大生成樹、MSE、梯度只到 maximin 邊」這幾點成立；節點對範圍和 BISSG 不同（我們的範圍較接近 Turaga 2009 原始 MALIS 的全節點對）。Turaga 2009 原文本次未讀，「較接近」這句**待查證**。

**【我的推論，未驗證】**
- BISSG 的消融（表 4）顯示：拿掉邊上的 affinity（外觀邊界）或只用一個分支的 embedding 都明顯變差。我們的節點沒有外觀、邊只有一維語意，這和 BISSG 的設計差距最大；但 BISSG 是 2D 生物影像、監督式、外觀特徵與任務一起訓練，**不能直接推論**同樣的增減在我們資料上會發生。
- BISSG 的 RA loss 是作用在節點特徵的度量學習；我們沒有對應項。

## 8. 本檔沒有回答的

- U-Net 本體、watershed 的 seed 參數（`utils/fragment.py` 未讀）。
- 圖 6 的數值。
- 測試時是否還有 `postprocessing.merge_func` 等後處理影響最終數字（`solver.py:298` 有呼叫，函式未讀）。
